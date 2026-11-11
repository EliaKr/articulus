#pragma once

// clang-format off
/**
 * @file step.hpp
 * @brief Packed CPU SIMD semi-implicit Euler steps, with their JVPs and VJPs.
 *
 * @details
 * One step is @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$ (the floating
 * base on SE(3), every joint on its own group), with @f$a@f$ the forward dynamics:
 * `aba` with optional body-local wrenches and given contact forces for `step`, and
 * `constrained_aba` with optional body-local wrenches for `constrained_step`, whose optional
 * `applied` forces (a contact set with given forces) enter as @f$\tau+J_a(q)^{\mathsf T}f_a@f$. The derivatives are those
 * of the composition: the dynamics' own JVP/VJP and the integration's, which depends on
 * @f$v'@f$ only.
 *
 * Tangents and cotangents of `q` are in the tangent layout of `v` (each joint's body tangent,
 * as for `aba_vjp`). Outputs may alias the matching inputs (`q_next` with `q`, `v_next` with `v`,
 * `q_bar` with `q_next_bar`, `v_bar` with `v_next_bar`, ...). The VJPs take the step's own
 * `v_next` (they do not recompute it) and recompute the dynamics. Scratch lives in the
 * workspace (`step_storage()`), allocated on the first call.
 *
 * @failure As for `aba` and `constrained_aba`.
 */
// clang-format on

#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>

#include <cstddef>

namespace articulus::simd
{

    namespace detail
    {

        template <ArrayLayout Layout>
        std::size_t step_index(int robot, int coordinate, int dimension, int batch_size)
        {
            if constexpr (Layout == ArrayLayout::robot_major) {
                return static_cast<std::size_t>(robot) * dimension + coordinate;
            } else {
                return static_cast<std::size_t>(coordinate) * batch_size + robot;
            }
        }

        // `function(robot)` for every robot, a pack of them per job.
        template <class T, int Width, class Function>
        void for_each_step_robot(Workspace<T, Width>& workspace, Function&& function)
        {
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(workspace.packed_batch_size(), [&](int packed_robot) {
                const int first = packed_robot * Width;
                const int last = first + Width < batch_size ? first + Width : batch_size;
                for (int robot = first; robot < last; ++robot) {
                    function(robot);
                }
            });
        }

        // y = x + scale z over `count` entries (any of them may alias).
        template <class T> void step_axpy(const T* x, T scale, const T* z, T* y, std::size_t count)
        {
            for (std::size_t entry = 0; entry < count; ++entry) {
                y[entry] = x[entry] + scale * z[entry];
            }
        }

        template <class T> void step_add(const T* x, T* y, std::size_t count)
        {
            for (std::size_t entry = 0; entry < count; ++entry) {
                y[entry] += x[entry];
            }
        }

        // Per robot and joint: gathers the joint's coordinates of each array (`nq` entries of
        // the configurations, `nv` of the tangents), calls `visit(joint, ...)` on them and
        // scatters the outputs. Each joint reads all of its inputs before it writes, so the
        // outputs may alias the inputs.
        template <ArrayLayout Layout, class T, int Width, class Visit>
        void for_each_step_joint(
            const Model<T>& model, Workspace<T, Width>& workspace, Visit&& visit)
        {
            const auto& q_index = model.q_index();
            const auto& v_index = model.v_index();
            for_each_step_robot(workspace, [&](int robot) {
                for (int joint = 0; joint < model.num_bodies(); ++joint) {
                    if (q_index[joint] < 0) {
                        continue;
                    }
                    visit(robot, model.joint_models()[joint], q_index[joint], v_index[joint]);
                }
            });
        }

        // q_next = integrate(q, v, dt).
        template <ArrayLayout Layout, class T, int Width>
        void step_integrate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, T* q_next)
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int batch_size = workspace.batch_size();
            for_each_step_joint<Layout>(
                model, workspace, [&](int robot, const auto& joint, int q_offset, int v_offset) {
                    T joint_q[7];
                    T joint_v[6];
                    T joint_q_next[7];
                    for (int i = 0; i < joint.nq(); ++i) {
                        joint_q[i] = q[step_index<Layout>(robot, q_offset + i, nq, batch_size)];
                    }
                    for (int i = 0; i < joint.nv(); ++i) {
                        joint_v[i] = v[step_index<Layout>(robot, v_offset + i, nv, batch_size)];
                    }
                    joint.integrate(joint_q, joint_v, dt, joint_q_next);
                    for (int i = 0; i < joint.nq(); ++i) {
                        q_next[step_index<Layout>(robot, q_offset + i, nq, batch_size)]
                            = joint_q_next[i];
                    }
                });
        }

        // dq_next = d integrate(q, v, dt) [dq, dv].
        template <ArrayLayout Layout, class T, int Width>
        void step_integrate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            T dt, const T* dq, const T* dv, T* dq_next)
        {
            const int nv = model.nv();
            const int batch_size = workspace.batch_size();
            for_each_step_joint<Layout>(
                model, workspace, [&](int robot, const auto& joint, int, int v_offset) {
                    T joint_v[6];
                    T joint_dq[6];
                    T joint_dv[6];
                    T joint_dq_next[6];
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry
                            = step_index<Layout>(robot, v_offset + i, nv, batch_size);
                        joint_v[i] = v[entry];
                        joint_dq[i] = dq != nullptr ? dq[entry] : T(0);
                        joint_dv[i] = dv[entry];
                    }
                    joint.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
                    for (int i = 0; i < joint.nv(); ++i) {
                        dq_next[step_index<Layout>(robot, v_offset + i, nv, batch_size)]
                            = joint_dq_next[i];
                    }
                });
        }

        // (q_bar, v_bar) = the cotangents of integrate(q, v, dt)'s inputs for q_next_bar.
        template <ArrayLayout Layout, class T, int Width>
        void step_integrate_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            T dt, const T* q_next_bar, T* q_bar, T* v_bar)
        {
            const int nv = model.nv();
            const int batch_size = workspace.batch_size();
            for_each_step_joint<Layout>(
                model, workspace, [&](int robot, const auto& joint, int, int v_offset) {
                    T joint_v[6];
                    T joint_bar[6];
                    T joint_q_bar[6];
                    T joint_v_bar[6];
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry
                            = step_index<Layout>(robot, v_offset + i, nv, batch_size);
                        joint_v[i] = v[entry];
                        joint_bar[i] = q_next_bar != nullptr ? q_next_bar[entry] : T(0);
                    }
                    joint.integrate_vjp(joint_v, dt, joint_bar, joint_q_bar, joint_v_bar);
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry
                            = step_index<Layout>(robot, v_offset + i, nv, batch_size);
                        q_bar[entry] = joint_q_bar[i];
                        v_bar[entry] = joint_v_bar[i];
                    }
                });
        }

        template <class T, int Width>
        std::size_t step_size(const Model<T>& model, const Workspace<T, Width>& workspace)
        {
            return static_cast<std::size_t>(model.nv()) * workspace.batch_size();
        }

        // The integration's VJP, then the velocity cotangent it passes on: v_bar_total =
        // v_next_bar + the integration's, in storage.v_bar, and a_bar = dt v_bar_total.
        template <ArrayLayout Layout, class T, int Width>
        void step_reverse_update(const Model<T>& model, Workspace<T, Width>& workspace, T dt,
            const T* v_next, const T* q_next_bar, const T* v_next_bar)
        {
            auto& storage = workspace.step_storage();
            const std::size_t count = step_size(model, workspace);
            step_integrate_vjp<Layout>(model, workspace, v_next, dt, q_next_bar,
                storage.q_bar.data(), storage.v_bar.data());
            if (v_next_bar != nullptr) {
                step_add(v_next_bar, storage.v_bar.data(), count);
            }
            for (std::size_t entry = 0; entry < count; ++entry) {
                storage.a_bar[entry] = dt * storage.v_bar[entry];
            }
        }

        // q_bar += the integration's, v_bar += v_bar_total (both in storage).
        template <class T, int Width>
        void step_reverse_finish(
            const Model<T>& model, Workspace<T, Width>& workspace, T* q_bar, T* v_bar)
        {
            auto& storage = workspace.step_storage();
            const std::size_t count = step_size(model, workspace);
            step_add(storage.q_bar.data(), q_bar, count);
            step_add(storage.v_bar.data(), v_bar, count);
        }

        template <class T> void validate_step(T dt)
        {
            articulus::detail::require_finite(dt, "step dt");
        }

        template <ArrayLayout Layout, class T, int Width>
        void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T dt, const T* external_forces, const ContactForces<T>* contacts,
            T* q_next, T* v_next)
        {
            validate_step(dt);
            auto& storage = workspace.step_storage();
            T* a = storage.a.data();
            aba_impl<true, Layout>(model, workspace, q, v, tau, external_forces, a, contacts);
            step_axpy(v, dt, a, v_next, step_size(model, workspace));
            step_integrate<Layout>(model, workspace, q, v_next, dt, q_next);
        }

        template <ArrayLayout Layout, class T, int Width>
        void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T dt, const T* external_forces,
            const T* external_force_tangents, const ContactForces<T>* contacts, T* q_next,
            T* v_next, T* dq_next, T* dv_next)
        {
            validate_step(dt);
            auto& storage = workspace.step_storage();
            T* a = storage.a.data();
            T* da = storage.da.data();
            const std::size_t count = step_size(model, workspace);
            aba_jvp_impl<true, Layout>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
                external_force_tangents, a, da, contacts);
            step_axpy(v, dt, a, v_next, count);
            step_axpy(dv, dt, da, dv_next, count);
            step_integrate_jvp<Layout>(model, workspace, v_next, dt, dq, dv_next, dq_next);
            step_integrate<Layout>(model, workspace, q, v_next, dt, q_next);
        }

        template <ArrayLayout Layout, class T, int Width>
        void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
            const T* external_forces, const ContactForces<T>* contacts, T* q_bar, T* v_bar,
            T* tau_bar)
        {
            validate_step(dt);
            step_reverse_update<Layout>(model, workspace, dt, v_next, q_next_bar, v_next_bar);
            auto& storage = workspace.step_storage();
            aba_vjp_impl<true, Layout>(model, workspace, q, v, tau, storage.a_bar.data(),
                external_forces, storage.a.data(), tau_bar, q_bar, v_bar, contacts);
            step_reverse_finish(model, workspace, q_bar, v_bar);
        }

        // tau + J_a(q)^T f_a in storage.tau, or tau itself without applied forces.
        template <ArrayLayout Layout, class T, int Width>
        const T* step_effective_torque(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* tau, const ContactForces<T>* applied)
        {
            if (applied == nullptr) {
                return tau;
            }
            T* effective = workspace.step_storage().tau.data();
            contact_jacobian_transpose_matvec<Layout>(model, workspace, *applied, q, effective);
            step_add(tau, effective, step_size(model, workspace));
            return effective;
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> constrained_step(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
            const T* references, const ContactForces<T>* applied, const T* external_forces)
        {
            validate_step(dt);
            const T* effective = step_effective_torque<Layout>(model, workspace, q, tau, applied);
            T* a = workspace.step_storage().a.data();
            const ConstraintResult<T> result
                = simd::detail::constrained_aba<Layout>(model, workspace, set, q, v, effective,
                    settings, a, lambda, references, ConstraintExternal<T> { external_forces });
            step_axpy(v, dt, a, v_next, step_size(model, workspace));
            step_integrate<Layout>(model, workspace, q, v_next, dt, q_next);
            return result;
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> constrained_step_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
            T* dv_next, T* dlambda, const T* references, const ContactForces<T>* applied,
            const T* external_forces, const T* external_force_tangents)
        {
            validate_step(dt);
            auto& storage = workspace.step_storage();
            const std::size_t count = step_size(model, workspace);
            const T* effective = tau;
            const T* deffective = dtau;
            if (applied != nullptr) {
                T* y = storage.tau.data();
                T* dy = storage.dtau.data();
                contact_jacobian_transpose_matvec_jvp<Layout>(
                    model, workspace, *applied, q, dq, y, dy);
                step_add(tau, y, count);
                if (dtau != nullptr) {
                    step_add(dtau, dy, count);
                }
                effective = y;
                deffective = dy;
            }
            T* a = storage.a.data();
            T* da = storage.da.data();
            const ConstraintResult<T> result
                = simd::detail::constrained_aba_jvp<Layout>(model, workspace, set, q, v, effective,
                    dq, dv, deffective, settings, a, lambda, da, dlambda, references,
                    ConstraintExternal<T> { external_forces, external_force_tangents });
            step_axpy(v, dt, a, v_next, count);
            step_axpy(dv, dt, da, dv_next, count);
            step_integrate_jvp<Layout>(model, workspace, v_next, dt, dq, dv_next, dq_next);
            step_integrate<Layout>(model, workspace, q, v_next, dt, q_next);
            return result;
        }

        template <ArrayLayout Layout, class T, int Width>
        ConstraintResult<T> constrained_step_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
            const T* lambda_bar, const ConstraintSettings<T>& settings, T* lambda, T* q_bar,
            T* v_bar, T* tau_bar, const T* references, const ContactForces<T>* applied,
            const T* external_forces)
        {
            validate_step(dt);
            const T* effective = step_effective_torque<Layout>(model, workspace, q, tau, applied);
            step_reverse_update<Layout>(model, workspace, dt, v_next, q_next_bar, v_next_bar);
            auto& storage = workspace.step_storage();
            const ConstraintResult<T> result
                = simd::detail::constrained_aba_vjp<Layout>(model, workspace, set, q, v, effective,
                    storage.a_bar.data(), lambda_bar, settings, storage.a.data(), lambda, q_bar,
                    v_bar, tau_bar, references, ConstraintExternal<T> { external_forces });
            if (applied != nullptr) {
                // tau_bar is the cotangent of tau + J_a^T f_a as well: its q_bar and f_bar.
                T* applied_q_bar = storage.da.data();
                contact_jacobian_transpose_matvec_vjp<Layout>(
                    model, workspace, *applied, q, tau_bar, storage.dtau.data(), applied_q_bar);
                step_add(applied_q_bar, q_bar, step_size(model, workspace));
            }
            step_reverse_finish(model, workspace, q_bar, v_bar);
            return result;
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief One semi-implicit Euler step of the forward dynamics for every robot:
     * @f$v'=v+\Delta t\,\mathrm{ABA}(q,v,\tau)@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$.
     *
     * @param q,v,tau The state and torques, coordinate-major (`q[coordinate * batch_size + env]`).
     * @param dt The time step.
     * @param q_next,v_next The next state (they may be `q` and `v`).
     */
    // clang-format on
    template <class T, int Width>
    void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, T* q_next, T* v_next)
    {
        detail::step<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dt,
            static_cast<const T*>(nullptr), static_cast<const ContactForces<T>*>(nullptr), q_next,
            v_next);
    }

    // clang-format off
    /** @overload @brief With given contact forces, as `aba`'s (`contacts.forces[entry * batch_size + env]`). */
    // clang-format on
    template <class T, int Width>
    void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const ContactForces<T>& contacts, T* q_next, T* v_next)
    {
        detail::step<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dt,
            static_cast<const T*>(nullptr), &contacts, q_next, v_next);
    }

    // clang-format off
    /**
     * @overload @brief With body-local wrenches, as `aba`'s
     * (`external_forces[(body * 6 + component) * batch_size + env]`), and given contact forces;
     * either may be null.
     */
    // clang-format on
    template <class T, int Width>
    void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next)
    {
        detail::step<ArrayLayout::coordinate_major>(
            model, workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
    }

    // clang-format off
    /**
     * @brief `step` and its tangent: `dq`, `dq_next` in the tangent layout of `v`. With
     * contacts, `contacts.tangents` are the forces' tangents (or null).
     */
    // clang-format on
    template <class T, int Width>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T dt, T* q_next, T* v_next,
        T* dq_next, T* dv_next)
    {
        detail::step_jvp<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dq, dv, dtau,
            dt, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next, dq_next, dv_next);
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T, int Width>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        const ContactForces<T>& contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dq, dv, dtau,
            dt, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), &contacts, q_next,
            v_next, dq_next, dv_next);
    }

    // clang-format off
    /** @overload @brief With body-local wrenches and their tangents (same layout), and contacts; any may be null. */
    // clang-format on
    template <class T, int Width>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T dt, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>* contacts, T* q_next, T* v_next,
        T* dq_next, T* dv_next)
    {
        detail::step_jvp<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dq, dv, dtau,
            dt, external_forces, external_force_tangents, contacts, q_next, v_next, dq_next,
            dv_next);
    }

    // clang-format off
    /**
     * @brief The cotangents of `step`'s inputs for those of its outputs. `v_next` is the step's
     * own output; `q_next_bar` (tangent layout) or `v_next_bar` may be null (zero). With
     * contacts, `contacts.cotangents` receives the forces' cotangents.
     */
    // clang-format on
    template <class T, int Width>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar, T* q_bar,
        T* v_bar, T* tau_bar)
    {
        detail::step_vjp<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, static_cast<const T*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_bar, v_bar, tau_bar);
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T, int Width>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const ContactForces<T>& contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, static_cast<const T*>(nullptr), &contacts, q_bar, v_bar,
            tau_bar);
    }

    // clang-format off
    /**
     * @overload @brief With body-local wrenches and contacts (either null). The wrenches'
     * cotangent is @f$J_i(q)ar	au@f$ per body, the bodies' local velocities at
     * @f$v=ar	au@f$ (`forward_velocities`).
     */
    // clang-format on
    template <class T, int Width>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const T* external_forces, const ContactForces<T>* contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp<ArrayLayout::coordinate_major>(model, workspace, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, external_forces, contacts, q_bar, v_bar, tau_bar);
    }

    // clang-format off
    /**
     * @brief One semi-implicit Euler step of the constrained dynamics for every robot:
     * @f$(a,\lambda)=\mathrm{constrained\_aba}(q,v,\tau+J_a^{\mathsf T}f_a;f_{\mathrm{ext}})@f$, then
     * @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$.
     *
     * @param set The constraints, solved for `lambda` (with `settings.warm_start`, `lambda` is
     * also the initial guess).
     * @param references Baumgarte references, as `constrained_aba`'s (or null).
     * @param applied Optional applied forces: a contact set with given forces, added to `tau`
     * as @f$J_a(q)^{\mathsf T}f_a@f$.
     * @param external_forces Optional body-local wrenches, as `aba`'s.
     */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_step(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const T* external_forces = nullptr)
    {
        return detail::constrained_step<ArrayLayout::coordinate_major>(model, workspace, set, q, v,
            tau, dt, settings, q_next, v_next, lambda, references, applied, external_forces);
    }

    // clang-format off
    /** @brief `constrained_step` and its tangent (`applied->tangents`: the applied forces' tangents, or null; `external_force_tangents`: the wrenches'). */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
        const T* dtau, T dt, const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        T* dq_next, T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr,
        const T* external_force_tangents = nullptr)
    {
        return detail::constrained_step_jvp<ArrayLayout::coordinate_major>(model, workspace, set, q,
            v, tau, dq, dv, dtau, dt, settings, q_next, v_next, lambda, dq_next, dv_next, dlambda,
            references, applied, external_forces, external_force_tangents);
    }

    // clang-format off
    /**
     * @brief The cotangents of `constrained_step`'s inputs for those of `q_next`, `v_next` and
     * `lambda` (any may be null). `lambda` is overwritten with the forces (with
     * `settings.warm_start`, read first as the initial guess); `applied->cotangents` receives
     * the applied forces' cotangents; the wrenches' cotangent is @f$J_i(q)\bar\tau@f$ per body.
     */
    // clang-format on
    template <class T, int Width>
    ConstraintResult<T> constrained_step_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const T* external_forces = nullptr)
    {
        return detail::constrained_step_vjp<ArrayLayout::coordinate_major>(model, workspace, set, q,
            v, tau, dt, v_next, q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar,
            tau_bar, references, applied, external_forces);
    }

    // `simd::robot_major` runs the same steps on robot-major arrays, `q[robot * nq + coordinate]`
    // and `v[robot * nv + coordinate]`, inputs and outputs alike; the body-local wrenches stay in
    // the batch layout, `external_forces[(body * 6 + component) * batch + robot]`.
    namespace robot_major
    {

        template <class T, int Width>
        void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T dt, const T* external_forces, const ContactForces<T>* contacts,
            T* q_next, T* v_next)
        {
            simd::detail::step<ArrayLayout::robot_major>(
                model, workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
        }

        template <class T, int Width>
        void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T dt, const T* external_forces,
            const T* external_force_tangents, const ContactForces<T>* contacts, T* q_next,
            T* v_next, T* dq_next, T* dv_next)
        {
            simd::detail::step_jvp<ArrayLayout::robot_major>(model, workspace, q, v, tau, dq, dv,
                dtau, dt, external_forces, external_force_tangents, contacts, q_next, v_next,
                dq_next, dv_next);
        }

        template <class T, int Width>
        void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
            const T* external_forces, const ContactForces<T>* contacts, T* q_bar, T* v_bar,
            T* tau_bar)
        {
            simd::detail::step_vjp<ArrayLayout::robot_major>(model, workspace, q, v, tau, dt,
                v_next, q_next_bar, v_next_bar, external_forces, contacts, q_bar, v_bar, tau_bar);
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
            const T* references = nullptr, const ContactForces<T>* applied = nullptr,
            const T* external_forces = nullptr)
        {
            return simd::detail::constrained_step<ArrayLayout::robot_major>(model, workspace, set,
                q, v, tau, dt, settings, q_next, v_next, lambda, references, applied,
                external_forces);
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
            T* dv_next, T* dlambda, const T* references = nullptr,
            const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr,
            const T* external_force_tangents = nullptr)
        {
            return simd::detail::constrained_step_jvp<ArrayLayout::robot_major>(model, workspace,
                set, q, v, tau, dq, dv, dtau, dt, settings, q_next, v_next, lambda, dq_next,
                dv_next, dlambda, references, applied, external_forces, external_force_tangents);
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
            const T* lambda_bar, const ConstraintSettings<T>& settings, T* lambda, T* q_bar,
            T* v_bar, T* tau_bar, const T* references = nullptr,
            const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr,
            const T* external_force_tangents = nullptr)
        {
            return simd::detail::constrained_step_vjp<ArrayLayout::robot_major>(model, workspace,
                set, q, v, tau, dt, v_next, q_next_bar, v_next_bar, lambda_bar, settings, lambda,
                q_bar, v_bar, tau_bar, references, applied, external_forces);
        }

    } // namespace robot_major

} // namespace articulus::simd
