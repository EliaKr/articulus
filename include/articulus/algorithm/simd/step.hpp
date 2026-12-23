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
#include <articulus/algorithm/simd/detail/configuration.hpp>

#include <cstddef>

namespace articulus::simd
{

    namespace detail
    {

        inline std::size_t step_index(int robot, int coordinate, int dimension)
        {
            return static_cast<std::size_t>(robot) * dimension + coordinate;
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

        // Parallel per-robot y += x over `nv` coordinates per robot.
        template <class T, int Width>
        void step_add_robots(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* x, T* y)
        {
            const int nv = model.nv();
            for_each_step_robot(workspace, [&](int robot) {
                const std::size_t base = static_cast<std::size_t>(robot) * nv;
                for (int i = 0; i < nv; ++i) {
                    y[base + i] += x[base + i];
                }
            });
        }

        // Vectorized q_next = integrate(q, v, dt) on one lane-wise pack (pack_q_next may alias
        // pack_q).
        template <class T, int Width>
        void step_integrate_pack(
            const Model<T>& model, const T* pack_q, const T* pack_v, T dt, T* pack_q_next)
        {
            using P = Pack<T, Width>;
            const P dt_pack(dt);
            const auto& q_index = model.q_index();
            const auto& v_index = model.v_index();
            const auto& joints = model.joint_models();
            for (int body = 0; body < model.num_bodies(); ++body) {
                const int q_offset = q_index[body];
                if (q_offset < 0) {
                    continue;
                }
                const int v_offset = v_index[body];
                const auto& variant = joints[body].model;
                if (std::holds_alternative<RevoluteJoint<T>>(variant)
                    || std::holds_alternative<PrismaticJoint<T>>(variant)) {
                    const std::size_t qo = static_cast<std::size_t>(q_offset) * Width;
                    const std::size_t vo = static_cast<std::size_t>(v_offset) * Width;
                    (P::load(pack_q + qo) + P::load(pack_v + vo) * dt_pack).store(pack_q_next + qo);
                    continue;
                }
                std::visit(
                    [&](const auto& joint) {
                        P joint_q[7];
                        P joint_v[6];
                        P joint_q_next[7];
                        for (int i = 0; i < joint.nq(); ++i) {
                            joint_q[i]
                                = P::load(pack_q + static_cast<std::size_t>(q_offset + i) * Width);
                        }
                        for (int i = 0; i < joint.nv(); ++i) {
                            joint_v[i]
                                = P::load(pack_v + static_cast<std::size_t>(v_offset + i) * Width);
                        }
                        integrate_joint<T, Width>(joint, joint_q, joint_v, dt_pack, joint_q_next);
                        for (int i = 0; i < joint.nq(); ++i) {
                            joint_q_next[i].store(
                                pack_q_next + static_cast<std::size_t>(q_offset + i) * Width);
                        }
                    },
                    variant);
            }
        }

        // Per robot and joint: gathers the joint's coordinates of each array (`nq` entries of
        // the configurations, `nv` of the tangents), calls `visit(joint, ...)` on them and
        // scatters the outputs. Each joint reads all of its inputs before it writes, so the
        // outputs may alias the inputs.
        template <class T, int Width, class Visit>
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

        // Vectorized q_next = integrate(q, v, dt) over the batch.
        template <class T, int Width>
        void step_integrate(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, T dt, T* q_next)
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int batch_size = workspace.batch_size();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                        batch_size, workspace.pack_block_end(worker) };
                    T* pack_q = const_cast<T*>(block.input(q, nq));
                    const T* pack_v = block.input(v, nv);
                    step_integrate_pack<T, Width>(model, pack_q, pack_v, dt, pack_q);
                    block.store(pack_q, q_next, nq);
                });
        }

        // Fused v_next = v + dt * a and q_next = integrate(q, v_next, dt) in one vectorized pass.
        template <class T, int Width>
        void step_advance(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, T dt, T* q_next, T* v_next)
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int batch_size = workspace.batch_size();
            const Pack<T, Width> dt_pack(dt);
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    PackBlock<T, Width> block { workspace.pack_block(worker), packed_robot * Width,
                        batch_size, workspace.pack_block_end(worker) };
                    T* pack_q = const_cast<T*>(block.input(q, nq));
                    T* pack_v = const_cast<T*>(block.input(v, nv));
                    const T* pack_a = block.input(a, nv);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t off = static_cast<std::size_t>(i) * Width;
                        (Pack<T, Width>::load(pack_v + off)
                            + dt_pack * Pack<T, Width>::load(pack_a + off))
                            .store(pack_v + off);
                    }
                    block.store(pack_v, v_next, nv);
                    step_integrate_pack<T, Width>(model, pack_q, pack_v, dt, pack_q);
                    block.store(pack_q, q_next, nq);
                });
        }

        // Fused v_next = v + dt * a, dv_next = dv + dt * da, q_next = integrate(q, v_next, dt),
        // and dq_next = d integrate(q, v_next, dt) [dq, dv_next] in one parallel pass.
        template <class T, int Width>
        void step_advance_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* a, const T* dq, const T* dv, const T* da, T dt, T* q_next,
            T* v_next, T* dq_next, T* dv_next)
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int batch_size = workspace.batch_size();
            const Pack<T, Width> dt_pack(dt);
            const auto& q_index = model.q_index();
            const auto& v_index = model.v_index();
            const auto& joints = model.joint_models();
            workspace.parallel_for(
                workspace.packed_batch_size(), [&](int packed_robot, int worker) {
                    const int first = packed_robot * Width;
                    PackBlock<T, Width> block { workspace.pack_block(worker), first, batch_size,
                        workspace.pack_block_end(worker) };
                    T* pack_q = const_cast<T*>(block.input(q, nq));
                    T* pack_v = const_cast<T*>(block.input(v, nv));
                    const T* pack_a = block.input(a, nv);
                    T* pack_dv
                        = dv != nullptr ? const_cast<T*>(block.input(dv, nv)) : block.output(nv);
                    const T* pack_da = block.input(da, nv);
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t off = static_cast<std::size_t>(i) * Width;
                        (Pack<T, Width>::load(pack_v + off)
                            + dt_pack * Pack<T, Width>::load(pack_a + off))
                            .store(pack_v + off);
                        (Pack<T, Width>::load(pack_dv + off)
                            + dt_pack * Pack<T, Width>::load(pack_da + off))
                            .store(pack_dv + off);
                    }
                    block.store(pack_v, v_next, nv);
                    block.store(pack_dv, dv_next, nv);
                    step_integrate_pack<T, Width>(model, pack_q, pack_v, dt, pack_q);
                    block.store(pack_q, q_next, nq);

                    const int lanes = block.lanes();
                    for (int lane = 0; lane < lanes; ++lane) {
                        const int robot = first + lane;
                        for (int body = 0; body < model.num_bodies(); ++body) {
                            if (q_index[body] < 0) {
                                continue;
                            }
                            const auto& joint = joints[body];
                            const int v_offset = v_index[body];
                            T joint_v[6] { };
                            T joint_dq[6] { };
                            T joint_dv[6] { };
                            T joint_dq_next[6] { };
                            for (int i = 0; i < joint.nv(); ++i) {
                                const std::size_t entry = step_index(robot, v_offset + i, nv);
                                joint_v[i]
                                    = pack_v[static_cast<std::size_t>(v_offset + i) * Width + lane];
                                joint_dq[i] = dq != nullptr ? dq[entry] : T(0);
                                joint_dv[i] = pack_dv[static_cast<std::size_t>(v_offset + i) * Width
                                    + lane];
                            }
                            joint.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
                            for (int i = 0; i < joint.nv(); ++i) {
                                dq_next[step_index(robot, v_offset + i, nv)] = joint_dq_next[i];
                            }
                        }
                    }
                });
        }

        // dq_next = d integrate(q, v, dt) [dq, dv].
        template <class T, int Width>
        void step_integrate_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            T dt, const T* dq, const T* dv, T* dq_next)
        {
            const int nv = model.nv();
            for_each_step_joint(
                model, workspace, [&](int robot, const auto& joint, int, int v_offset) {
                    T joint_v[6] { };
                    T joint_dq[6] { };
                    T joint_dv[6] { };
                    T joint_dq_next[6] { };
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry = step_index(robot, v_offset + i, nv);
                        joint_v[i] = v[entry];
                        joint_dq[i] = dq != nullptr ? dq[entry] : T(0);
                        joint_dv[i] = dv[entry];
                    }
                    joint.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
                    for (int i = 0; i < joint.nv(); ++i) {
                        dq_next[step_index(robot, v_offset + i, nv)] = joint_dq_next[i];
                    }
                });
        }

        // (q_bar, v_bar) = the cotangents of integrate(q, v, dt)'s inputs for q_next_bar.
        template <class T, int Width>
        void step_integrate_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* v,
            T dt, const T* q_next_bar, T* q_bar, T* v_bar)
        {
            const int nv = model.nv();
            for_each_step_joint(
                model, workspace, [&](int robot, const auto& joint, int, int v_offset) {
                    T joint_v[6] { };
                    T joint_bar[6] { };
                    T joint_q_bar[6] { };
                    T joint_v_bar[6] { };
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry = step_index(robot, v_offset + i, nv);
                        joint_v[i] = v[entry];
                        joint_bar[i] = q_next_bar != nullptr ? q_next_bar[entry] : T(0);
                    }
                    joint.integrate_vjp(joint_v, dt, joint_bar, joint_q_bar, joint_v_bar);
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry = step_index(robot, v_offset + i, nv);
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
        template <class T, int Width>
        void step_reverse_update(const Model<T>& model, Workspace<T, Width>& workspace, T dt,
            const T* v_next, const T* q_next_bar, const T* v_next_bar)
        {
            auto& storage = workspace.step_storage();
            T* const q_bar = storage.q_bar.data();
            T* const v_bar = storage.v_bar.data();
            T* const a_bar = storage.a_bar.data();
            const int nv = model.nv();
            const auto& q_index = model.q_index();
            const auto& v_index = model.v_index();
            const auto& joints = model.joint_models();
            for_each_step_robot(workspace, [&](int robot) {
                for (int body = 0; body < model.num_bodies(); ++body) {
                    if (q_index[body] < 0) {
                        continue;
                    }
                    const auto& joint = joints[body];
                    const int v_offset = v_index[body];
                    T joint_v[6] { };
                    T joint_bar[6] { };
                    T joint_q_bar[6] { };
                    T joint_v_bar[6] { };
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry = step_index(robot, v_offset + i, nv);
                        joint_v[i] = v_next[entry];
                        joint_bar[i] = q_next_bar != nullptr ? q_next_bar[entry] : T(0);
                    }
                    joint.integrate_vjp(joint_v, dt, joint_bar, joint_q_bar, joint_v_bar);
                    for (int i = 0; i < joint.nv(); ++i) {
                        const std::size_t entry = step_index(robot, v_offset + i, nv);
                        q_bar[entry] = joint_q_bar[i];
                        const T vb
                            = joint_v_bar[i] + (v_next_bar != nullptr ? v_next_bar[entry] : T(0));
                        v_bar[entry] = vb;
                        a_bar[entry] = dt * vb;
                    }
                }
            });
        }

        // q_bar += the integration's, v_bar += v_bar_total (both in storage).
        template <class T, int Width>
        void step_reverse_finish(
            const Model<T>& model, Workspace<T, Width>& workspace, T* q_bar, T* v_bar)
        {
            auto& storage = workspace.step_storage();
            const T* const dq = storage.q_bar.data();
            const T* const dv = storage.v_bar.data();
            const int nv = model.nv();
            for_each_step_robot(workspace, [&](int robot) {
                const std::size_t base = static_cast<std::size_t>(robot) * nv;
                for (int i = 0; i < nv; ++i) {
                    if (q_bar != nullptr) {
                        q_bar[base + i] += dq[base + i];
                    }
                    if (v_bar != nullptr) {
                        v_bar[base + i] += dv[base + i];
                    }
                }
            });
        }

        template <class T> void validate_step(T dt)
        {
            articulus::detail::require_finite_nonnegative(dt, "step dt");
        }

        // Fused ABA + v_next = v + dt * a + q_next = integrate(q, v_next, dt) in one pack pass.
        template <bool HasMimic, class T, int Width>
        void step_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, T dt, const T* external_forces,
            const ContactForces<T>* contacts, T* q_next, T* v_next)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            const int nq = model.nq();
            const int nv = model.nv();
            const Pack<T, Width> dt_pack(dt);
            auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    T* pack_q = workspace.pack_block(worker);
                    const T* pack_v = block.input(v, nv);
                    const T* pack_tau = block.input(tau, nv);
                    T* pack_a = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        nullptr, packed_robot, external_forces, nullptr, pack_tau, pack_a };
                    context.slot = worker;
                    block.attach(context);
                    attach_contacts(context, contacts, contact_arrays);
                    if constexpr (HasMimic) {
                        context.mimic_storage = clusters;
                    }
                    articulus::detail::algorithm_core::forward_velocities(context);
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::aba_clustered(
                            context, workspace.root_acceleration(packed_robot));
                    } else {
                        articulus::detail::algorithm_core::aba(
                            context, workspace.root_acceleration(packed_robot));
                    }
                    for (int i = 0; i < nv; ++i) {
                        const std::size_t off = static_cast<std::size_t>(i) * Width;
                        (Pack<T, Width>::load(pack_v + off)
                            + dt_pack * Pack<T, Width>::load(pack_a + off))
                            .store(pack_a + off);
                    }
                    block.store(pack_a, v_next, nv);
                    step_integrate_pack<T, Width>(model, pack_q, pack_a, dt, pack_q);
                    block.store(pack_q, q_next, nq);
                });
        }

        template <class T, int Width>
        void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T dt, const T* external_forces, const ContactForces<T>* contacts,
            T* q_next, T* v_next)
        {
            validate_step(dt);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            const std::size_t robots = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q, robots * model.nq(), "q input");
            articulus::detail::require_buffer(v, robots * model.nv(), "v input");
            articulus::detail::require_buffer(tau, robots * model.nv(), "tau input");
            articulus::detail::require_buffer(q_next, robots * model.nq(), "q_next output");
            articulus::detail::require_buffer(v_next, robots * model.nv(), "v_next output");
#endif
            validate_contacts(model, workspace, contacts);
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                step_pass<true>(
                    model, workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
            } else {
                step_pass<false>(
                    model, workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
            }
        }

        template <class T, int Width>
        void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T dt, const T* external_forces,
            const T* external_force_tangents, const ContactForces<T>* contacts, T* q_next,
            T* v_next, T* dq_next, T* dv_next, const ParameterTangents<T>* param_tangents = nullptr)
        {
            validate_step(dt);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(q_next, batch * model.nq(), "q_next output");
            articulus::detail::require_buffer(v_next, batch * model.nv(), "v_next output");
            articulus::detail::require_buffer(dq_next, batch * model.nv(), "dq_next output");
            articulus::detail::require_buffer(dv_next, batch * model.nv(), "dv_next output");
#endif
            auto& storage = workspace.step_storage();
            T* a = storage.a.data();
            T* da = storage.da.data();
            aba_jvp_impl<true>(model, workspace, q, v, tau, dq, dv, dtau, external_forces,
                external_force_tangents, a, da, contacts, param_tangents);
            step_advance_jvp(
                model, workspace, q, v, a, dq, dv, da, dt, q_next, v_next, dq_next, dv_next);
        }

        // Advance (q_next, v_next) once per robot and (dq_next, dv_next) for `tangents.count`
        // tangents per robot; `da` may alias `dv_next`.
        template <class T, int Width>
        void step_advance_jvp_group(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const TangentGroup<T>& tangents, const T* da, T dt,
            T* q_next, T* v_next, T* dq_next, T* dv_next)
        {
            const int nv = model.nv();
            const int count = tangents.count;
            const auto& q_index = model.q_index();
            const auto& v_index = model.v_index();
            const auto& joints = model.joint_models();
            step_advance(model, workspace, q, v, a, dt, q_next, v_next);
            for_each_step_robot(workspace, [&](int robot) {
                for (int body = 0; body < model.num_bodies(); ++body) {
                    if (q_index[body] < 0) {
                        continue;
                    }
                    const auto& joint = joints[body];
                    const int v_offset = v_index[body];
                    const int dim = joint.nv();
                    T joint_v[6] { };
                    for (int i = 0; i < dim; ++i) {
                        joint_v[i] = v_next[step_index(robot, v_offset + i, nv)];
                    }
                    for (int j = 0; j < count; ++j) {
                        const int row = robot * count + j;
                        T joint_dq[6] { };
                        T joint_dv[6] { };
                        T joint_dq_next[6] { };
                        for (int i = 0; i < dim; ++i) {
                            const std::size_t entry = step_index(row, v_offset + i, nv);
                            const T dv_in = tangents.dv != nullptr ? tangents.dv[entry] : T(0);
                            const T dv_out = dv_in + dt * da[entry];
                            dv_next[entry] = dv_out;
                            joint_dq[i] = tangents.dq != nullptr ? tangents.dq[entry] : T(0);
                            joint_dv[i] = dv_out;
                        }
                        joint.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
                        for (int i = 0; i < dim; ++i) {
                            dq_next[step_index(row, v_offset + i, nv)] = joint_dq_next[i];
                        }
                    }
                }
            });
        }

        template <class T, int Width>
        void step_jvp_group(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
            const T* v, const T* tau, const TangentGroup<T>& tangents, T dt,
            const T* external_forces, const ContactForces<T>* contacts, T* q_next, T* v_next,
            T* dq_next, T* dv_next)
        {
            validate_step(dt);
            articulus::detail::require_tangent_count(tangents.count, "SIMD step_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t group_nv
                = batch * static_cast<std::size_t>(tangents.count) * model.nv();
            articulus::detail::require_buffer(q_next, batch * model.nq(), "q_next output");
            articulus::detail::require_buffer(v_next, batch * model.nv(), "v_next output");
            articulus::detail::require_buffer(dq_next, group_nv, "dq_next output");
            articulus::detail::require_buffer(dv_next, group_nv, "dv_next output");
#endif
            auto& storage = workspace.step_storage();
            T* a = storage.a.data();
            aba_jvp(model, workspace, q, v, tau, tangents, external_forces, a, dv_next, contacts);
            step_advance_jvp_group(
                model, workspace, q, v, a, tangents, dv_next, dt, q_next, v_next, dq_next, dv_next);
        }

        template <class T, int Width>
        void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
            const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
            const T* external_forces, const ContactForces<T>* contacts, T* q_bar, T* v_bar,
            T* tau_bar, ParameterCotangents<T>* param_cotangents = nullptr)
        {
            validate_step(dt);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
            articulus::detail::require_buffer(v_next, batch * model.nv(), "v_next input");
#endif
            step_reverse_update(model, workspace, dt, v_next, q_next_bar, v_next_bar);
            auto& storage = workspace.step_storage();
            detail::aba_vjp_impl<true>(model, workspace, q, v, tau, storage.a_bar.data(),
                external_forces, storage.a.data(), tau_bar, q_bar, v_bar, contacts,
                param_cotangents);
            step_reverse_finish(model, workspace, q_bar, v_bar);
        }

        // tau + J_a(q)^T f_a in storage.tau, or tau itself without applied forces.
        template <class T, int Width>
        const T* step_effective_torque(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* tau, const ContactForces<T>* applied)
        {
            if (applied == nullptr) {
                return tau;
            }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
            articulus::detail::require_buffer(
                tau, static_cast<std::size_t>(workspace.batch_size()) * model.nv(), "tau input");
#endif
            T* effective = workspace.step_storage().tau.data();
            detail::contact_jacobian_transpose_matvec(model, workspace, *applied, q, effective);
            step_add_robots(model, workspace, tau, effective);
            return effective;
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step(const Model<T>& model, Workspace<T, Width>& workspace,
            const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
            const T* references, const ContactForces<T>* applied, const T* external_forces)
        {
            validate_step(dt);
            const T* effective = step_effective_torque(model, workspace, q, tau, applied);
            T* a = workspace.step_storage().a.data();
            const ConstraintResult<T> result
                = simd::detail::constrained_aba(model, workspace, set, q, v, effective, settings, a,
                    lambda, references, ConstraintExternal<T> { external_forces });
            step_advance(model, workspace, q, v, a, dt, q_next, v_next);
            return result;
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step_jvp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
            const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
            T* dv_next, T* dlambda, const T* references, const ContactForces<T>* applied,
            const T* external_forces, const T* external_force_tangents,
            const ParameterTangents<T>* param_tangents = nullptr)
        {
            validate_step(dt);
            auto& storage = workspace.step_storage();
            const T* effective = tau;
            const T* deffective = dtau;
            if (applied != nullptr) {
                T* y = storage.tau.data();
                T* dy = storage.dtau.data();
                detail::contact_jacobian_transpose_matvec_jvp(
                    model, workspace, *applied, q, dq, y, dy, 1, param_tangents);
                step_add_robots(model, workspace, tau, y);
                if (dtau != nullptr) {
                    step_add_robots(model, workspace, dtau, dy);
                }
                effective = y;
                deffective = dy;
            }
            T* a = storage.a.data();
            T* da = storage.da.data();
            const ConstraintResult<T> result = simd::detail::constrained_aba_jvp(model, workspace,
                set, q, v, effective, dq, dv, deffective, settings, a, lambda, da, dlambda,
                references, ConstraintExternal<T> { external_forces, external_force_tangents },
                param_tangents);
            step_advance_jvp(
                model, workspace, q, v, a, dq, dv, da, dt, q_next, v_next, dq_next, dv_next);
            return result;
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step_jvp_group(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, const TangentGroup<T>& group, T dt, const ConstraintSettings<T>& settings,
            T* q_next, T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda,
            const T* references, const ContactForces<T>* applied, const T* external_forces)
        {
            articulus::detail::require_tangent_count(group.count, "simd::constrained_step_jvp");
            validate_step(dt);
            const int count = group.count;
            const std::size_t B = static_cast<std::size_t>(workspace.batch_size());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t bk_nv = B * static_cast<std::size_t>(count) * nv;
            auto& storage = workspace.step_storage();
            const T* effective = tau;
            TangentGroup<T> aba_group = group;
            if (applied != nullptr) {
                T* y = storage.tau.data();
                if (storage.group_dtau.size() < bk_nv) {
                    storage.group_dtau.resize(bk_nv);
                }
                T* deffective = storage.group_dtau.data();
                ContactForces<T> applied_eff = *applied;
                if (group.d_contact_forces != nullptr) {
                    applied_eff.tangents = group.d_contact_forces;
                }
                detail::contact_jacobian_transpose_matvec_jvp(model, workspace, applied_eff, q,
                    group.dq, y, deffective, count,
                    !group.parameters.empty() ? &group.parameters : nullptr);
                if (group.dtau != nullptr) {
                    for (std::size_t idx = 0; idx < bk_nv; ++idx) {
                        deffective[idx] += group.dtau[idx];
                    }
                }
                step_add_robots(model, workspace, tau, y);
                effective = y;
                aba_group.dtau = deffective;
            }
            T* a = storage.a.data();
            if (storage.group_da.size() < bk_nv) {
                storage.group_da.resize(bk_nv);
            }
            T* da_buf = storage.group_da.data();
            const ConstraintResult<T> result = simd::detail::constrained_aba_jvp_group(model,
                workspace, set, q, v, effective, aba_group, settings, a, lambda, da_buf, dlambda,
                references, ConstraintExternal<T> { external_forces, group.d_external_forces });
            step_advance_jvp_group(
                model, workspace, q, v, a, group, da_buf, dt, q_next, v_next, dq_next, dv_next);
            return result;
        }

        template <class T, int Width>
        ConstraintResult<T> constrained_step_vjp(const Model<T>& model,
            Workspace<T, Width>& workspace, const ContactSet<T>& set, const T* q, const T* v,
            const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
            const T* lambda_bar, const ConstraintSettings<T>& settings, T* lambda, T* q_bar,
            T* v_bar, T* tau_bar, const T* references, const ContactForces<T>* applied,
            const T* external_forces, ParameterCotangents<T>* param_cotangents = nullptr)
        {
            validate_step(dt);
            const T* effective = step_effective_torque(model, workspace, q, tau, applied);
            step_reverse_update(model, workspace, dt, v_next, q_next_bar, v_next_bar);
            auto& storage = workspace.step_storage();
            const ConstraintResult<T> result = simd::detail::constrained_aba_vjp(model, workspace,
                set, q, v, effective, storage.a_bar.data(), lambda_bar, settings, storage.a.data(),
                lambda, q_bar, v_bar, tau_bar, references,
                ConstraintExternal<T> { external_forces }, param_cotangents);
            if (applied != nullptr) {
                // tau_bar is the cotangent of tau + J_a^T f_a as well: its q_bar, f_bar, and
                // placement cotangents (accumulated without zeroing constrained_aba's cotangents).
                T* applied_q_bar = q_bar != nullptr ? storage.da.data() : nullptr;
                detail::contact_jacobian_transpose_matvec_vjp(model, workspace, *applied, q,
                    tau_bar, storage.dtau.data(), applied_q_bar, param_cotangents, false);
                if (q_bar != nullptr) {
                    step_add_robots(model, workspace, applied_q_bar, q_bar);
                }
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
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q,v,tau The state and torques, robot-major (`q[env * nq + coordinate]`).
     * @param dt The time step.
     * @param q_next,v_next The next state (they may be `q` and `v`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, T* q_next, T* v_next)
    {
        detail::step(model, workspace, q, v, tau, dt, static_cast<const T*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next);
    }

    // clang-format off
    /**
     * @overload
     * @brief With given contact forces, as `aba`'s (`contacts.forces[env * force_dimension + entry]`).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const ContactForces<T>& contacts, T* q_next, T* v_next)
    {
        detail::step(model, workspace, q, v, tau, dt, static_cast<const T*>(nullptr), &contacts,
            q_next, v_next);
    }

    // clang-format off
    /**
     * @overload
     * @brief With body-local wrenches, as `aba`'s
     * (`external_forces[(env * num_bodies + body) * 6 + component]`), and given contact forces;
     * either may be null.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* external_forces, const ContactForces<T>* contacts, T* q_next,
        T* v_next)
    {
        detail::step(model, workspace, q, v, tau, dt, external_forces, contacts, q_next, v_next);
    }

    // clang-format off
    /**
     * @brief `step` and its tangent: `dq`, `dq_next` in the tangent layout of `v`. With
     * contacts, `contacts.tangents` are the forces' tangents (or null).
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T dt, T* q_next, T* v_next,
        T* dq_next, T* dv_next)
    {
        detail::step_jvp(model, workspace, q, v, tau, dq, dv, dtau, dt,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<const ContactForces<T>*>(nullptr), q_next, v_next, dq_next, dv_next);
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T dt,
        const ContactForces<T>& contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp(model, workspace, q, v, tau, dq, dv, dtau, dt,
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), &contacts, q_next,
            v_next, dq_next, dv_next);
    }

    // clang-format off
    /** @brief With body-local wrenches and their tangents (same layout), and contacts; any may be null. @overload */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau, T dt, const T* external_forces,
        const T* external_force_tangents, const ContactForces<T>* contacts, T* q_next, T* v_next,
        T* dq_next, T* dv_next)
    {
        detail::step_jvp(model, workspace, q, v, tau, dq, dv, dtau, dt, external_forces,
            external_force_tangents, contacts, q_next, v_next, dq_next, dv_next);
    }

    /** @brief Multi-tangent `step_jvp` using a `TangentGroup<T>`. @overload */
    template <class T, int Width = native_width_v<T>>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const TangentGroup<T>& tangents, T dt, const T* external_forces,
        const ContactForces<T>* contacts, T* q_next, T* v_next, T* dq_next, T* dv_next)
    {
        detail::step_jvp_group(model, workspace, q, v, tau, tangents, dt, external_forces, contacts,
            q_next, v_next, dq_next, dv_next);
    }

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const TangentGroup<T>& tangents, T dt, T* q_next, T* v_next, T* dq_next,
        T* dv_next)
    {
        detail::step_jvp_group(model, workspace, q, v, tau, tangents, dt,
            static_cast<const T*>(nullptr), static_cast<const ContactForces<T>*>(nullptr), q_next,
            v_next, dq_next, dv_next);
    }

    /** @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). @overload */
    template <class T, int Width = native_width_v<T>>
    void step_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, const T* dq, const T* dv, const T* dtau,
        const ParameterTangents<T>& param_tangents, T dt, T* q_next, T* v_next, T* dq_next,
        T* dv_next, const T* external_forces = nullptr, const T* external_force_tangents = nullptr,
        const ContactForces<T>* contacts = nullptr)
    {
        detail::step_jvp(model, workspace, q, v, tau, dq, dv, dtau, dt, external_forces,
            external_force_tangents, contacts, q_next, v_next, dq_next, dv_next, &param_tangents);
    }

    // clang-format off
    /**
     * @brief The cotangents of `step`'s inputs for those of its outputs. `v_next` is the step's
     * own output; `q_next_bar` (tangent layout) or `v_next_bar` may be null (zero). With
     * contacts, `contacts.cotangents` receives the forces' cotangents.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar, T* q_bar,
        T* v_bar, T* tau_bar)
    {
        detail::step_vjp(model, workspace, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            static_cast<const T*>(nullptr), static_cast<const ContactForces<T>*>(nullptr), q_bar,
            v_bar, tau_bar);
    }

    // clang-format off
    /** @overload */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const ContactForces<T>& contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp(model, workspace, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            static_cast<const T*>(nullptr), &contacts, q_bar, v_bar, tau_bar);
    }

    // clang-format off
    /**
     * @brief With body-local wrenches and contacts (either null). The wrenches'
     * cotangent is @f$J_i(q)\bar\tau@f$ per body, the bodies' local velocities at
     * @f$v=\bar\tau@f$ (`forward_velocities`).
     * @overload
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const T* external_forces, const ContactForces<T>* contacts, T* q_bar, T* v_bar, T* tau_bar)
    {
        detail::step_vjp(model, workspace, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            external_forces, contacts, q_bar, v_bar, tau_bar);
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). @overload */
    template <class T, int Width = native_width_v<T>>
    void step_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* tau, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar, T* q_bar,
        T* v_bar, T* tau_bar, ParameterCotangents<T>& param_cotangents,
        const T* external_forces = nullptr, const ContactForces<T>* contacts = nullptr)
    {
        detail::step_vjp(model, workspace, q, v, tau, dt, v_next, q_next_bar, v_next_bar,
            external_forces, contacts, q_bar, v_bar, tau_bar, &param_cotangents);
    }

    // clang-format off
    /**
     * @brief One semi-implicit Euler step of the constrained dynamics for every robot:
     * @f$(a,\lambda)=\mathrm{constrained\_aba}(q,v,\tau+J_a^{\mathsf T}f_a;f_{\mathrm{ext}})@f$, then
     * @f$v'=v+\Delta t\,a@f$, @f$q'=\mathrm{integrate}(q,v',\Delta t)@f$.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param set The constraints, solved for `lambda` (with `settings.warm_start`, `lambda` is
     * also the initial guess).
     * @param q Configurations, `q[env * nq + coordinate]`.
     * @param v Velocities, `v[env * nv + coordinate]`.
     * @param tau Applied generalized forces, same layout as `v`.
     * @param dt The time step.
     * @param settings The iteration and the Baumgarte gains, as `constrained_aba`'s.
     * @param q_next Output configurations (may be `q`).
     * @param v_next Output velocities (may be `v`).
     * @param lambda Output contact forces, `lambda[env * set.force_dimension() + i]`; with `settings.warm_start` also
     *        the initial guess.
     * @param references Baumgarte references, as `constrained_aba`'s (or null).
     * @param applied Optional applied forces: a contact set with given forces, added to `tau`
     * as @f$J_a(q)^{\mathsf T}f_a@f$.
     * @param external_forces Optional body-local wrenches, as `aba`'s.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const T* external_forces = nullptr)
    {
        return detail::constrained_step(model, workspace, set, q, v, tau, dt, settings, q_next,
            v_next, lambda, references, applied, external_forces);
    }

    // clang-format off
    /** @brief `constrained_step` and its tangent (`applied->tangents`: the applied forces' tangents, or null; `external_force_tangents`: the wrenches'). */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
        const T* dtau, T dt, const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        T* dq_next, T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr,
        const T* external_force_tangents = nullptr)
    {
        return detail::constrained_step_jvp(model, workspace, set, q, v, tau, dq, dv, dtau, dt,
            settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references, applied,
            external_forces, external_force_tangents);
    }

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau,
        const TangentGroup<T>& group, T dt, const ConstraintSettings<T>& settings, T* q_next,
        T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr)
    {
        return detail::constrained_step_jvp_group(model, workspace, set, q, v, tau, group, dt,
            settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references, applied,
            external_forces);
    }

    /** @brief With optional model parameter tangents (`dq`, `dv`, `dtau` may be null). @overload */
    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, const T* dq, const T* dv,
        const T* dtau, const ParameterTangents<T>& param_tangents, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda, T* dq_next,
        T* dv_next, T* dlambda, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr,
        const T* external_force_tangents = nullptr)
    {
        return detail::constrained_step_jvp(model, workspace, set, q, v, tau, dq, dv, dtau, dt,
            settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, references, applied,
            external_forces, external_force_tangents, &param_tangents);
    }

    // clang-format off
    /**
     * @brief The cotangents of `constrained_step`'s inputs for those of `q_next`, `v_next` and
     * `lambda` (any may be null). `lambda` is overwritten with the forces (with
     * `settings.warm_start`, read first as the initial guess); `applied->cotangents` receives
     * the applied forces' cotangents; the wrenches' cotangent is @f$J_i(q)\bar\tau@f$ per body.
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied = nullptr,
        const T* external_forces = nullptr)
    {
        return detail::constrained_step_vjp(model, workspace, set, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar, references,
            applied, external_forces);
    }

    /** @brief With optional model parameter cotangents (`q_bar`, `v_bar` may be null). @overload */
    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step_vjp(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& set, const T* q, const T* v, const T* tau, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
        const ConstraintSettings<T>& settings, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T>& param_cotangents, const T* references = nullptr,
        const ContactForces<T>* applied = nullptr, const T* external_forces = nullptr)
    {
        return detail::constrained_step_vjp(model, workspace, set, q, v, tau, dt, v_next,
            q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar, references,
            applied, external_forces, &param_cotangents);
    }

} // namespace articulus::simd
