#pragma once

#include <articulus/model/model.hpp>

#include <cstddef>

namespace articulus::detail::algorithm_core
{

    // The configuration derivatives of one robot, on contiguous arrays (a robot-major batch passes
    // each robot's rows). Every backend runs these per robot, so the scalar, SIMD and CUDA results
    // agree to rounding. Tangents and cotangents of a
    // configuration are in each joint's body tangent, in the layout of `v`; joints without
    // coordinates of their own (fixed and mimic joints) are skipped, as by the values. Each joint
    // reads all of its inputs before it writes, so the outputs may alias the matching inputs.
    // Tangent and cotangent inputs may be null (zero), and so may the JVPs' value outputs.
    // Dense outputs are row-major n_v x n_v, entry (r, c) at `[r * nv + c]`.

    // A null source (a tangent or cotangent input left out) reads as zero.
    template <class T>
    ARTICULUS_HD void load_joint_coordinates(
        const T* source, int coordinate, int count, T* destination)
    {
        for (int i = 0; i < count; ++i) {
            destination[i] = source != nullptr ? source[coordinate + i] : T(0);
        }
    }

    template <class T>
    ARTICULUS_HD void store_joint_coordinates(
        T* destination, int coordinate, int count, const T* source)
    {
        for (int i = 0; i < count; ++i) {
            destination[coordinate + i] = source[i];
        }
    }

    // q_next = integrate(q, v, dt) and dq_next = d integrate [dq, dv]; q_next may be null.
    template <class T>
    ARTICULUS_HD void integrate_jvp(const ModelView<T>& model, const T* q, const T* v, T dt,
        const T* dq, const T* dv, T* q_next, T* dq_next)
    {
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            T joint_q[7] { };
            T joint_v[6] { };
            T joint_dq[6] { };
            T joint_dv[6] { };
            T joint_q_next[7] { };
            T joint_dq_next[6] { };
            load_joint_coordinates(v, vi, nv, joint_v);
            load_joint_coordinates(dq, vi, nv, joint_dq);
            load_joint_coordinates(dv, vi, nv, joint_dv);
            const auto& joint_model = model.joint_models[joint];
            if (q_next != nullptr) {
                load_joint_coordinates(q, qi, nq, joint_q);
                joint_model.integrate(joint_q, joint_v, dt, joint_q_next);
            }
            joint_model.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
            if (q_next != nullptr) {
                store_joint_coordinates(q_next, qi, nq, joint_q_next);
            }
            store_joint_coordinates(dq_next, vi, nv, joint_dq_next);
        }
    }

    // (q_bar, v_bar) = the cotangents of integrate(q, v, dt)'s inputs for q_next_bar.
    template <class T>
    ARTICULUS_HD void integrate_vjp(const ModelView<T>& model, const T* v, T dt,
        const T* q_next_bar, T* q_bar, T* v_bar)
    {
        for (int joint = 0; joint < model.njoints; ++joint) {
            if (model.q_index[joint] < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nv = model.joint_nv[joint];
            T joint_v[6] { };
            T joint_bar[6] { };
            T joint_q_bar[6] { };
            T joint_v_bar[6] { };
            load_joint_coordinates(v, vi, nv, joint_v);
            load_joint_coordinates(q_next_bar, vi, nv, joint_bar);
            model.joint_models[joint].integrate_vjp(
                joint_v, dt, joint_bar, joint_q_bar, joint_v_bar);
            store_joint_coordinates(q_bar, vi, nv, joint_q_bar);
            store_joint_coordinates(v_bar, vi, nv, joint_v_bar);
        }
    }

    // v = difference(q_from, q_to) and dv = d difference [dq_from, dq_to]; v may be null.
    template <class T>
    ARTICULUS_HD void difference_jvp(const ModelView<T>& model, const T* q_from,
        const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv)
    {
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            T from[7] { };
            T to[7] { };
            T joint_dq_from[6] { };
            T joint_dq_to[6] { };
            T tangent[6] { };
            T joint_dv[6] { };
            load_joint_coordinates(q_from, qi, nq, from);
            load_joint_coordinates(q_to, qi, nq, to);
            load_joint_coordinates(dq_from, vi, nv, joint_dq_from);
            load_joint_coordinates(dq_to, vi, nv, joint_dq_to);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference_jvp(from, to, joint_dq_from, joint_dq_to, joint_dv);
            if (v != nullptr) {
                joint_model.difference(from, to, tangent);
                store_joint_coordinates(v, vi, nv, tangent);
            }
            store_joint_coordinates(dv, vi, nv, joint_dv);
        }
    }

    // (q_from_bar, q_to_bar) = the cotangents of difference(q_from, q_to)'s inputs for v_bar.
    template <class T>
    ARTICULUS_HD void difference_vjp(const ModelView<T>& model, const T* q_from,
        const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar)
    {
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            T from[7] { };
            T to[7] { };
            T joint_bar[6] { };
            T joint_from_bar[6] { };
            T joint_to_bar[6] { };
            load_joint_coordinates(q_from, qi, nq, from);
            load_joint_coordinates(q_to, qi, nq, to);
            load_joint_coordinates(v_bar, vi, nv, joint_bar);
            model.joint_models[joint].difference_vjp(
                from, to, joint_bar, joint_from_bar, joint_to_bar);
            store_joint_coordinates(q_from_bar, vi, nv, joint_from_bar);
            store_joint_coordinates(q_to_bar, vi, nv, joint_to_bar);
        }
    }

    // q = interpolate(q_from, q_to, alpha) = q_from Exp(alpha d), d = difference(q_from, q_to),
    // and dq = Ad_{Exp(alpha d)^-1} dq_from + alpha J_r(alpha d) dd + d dalpha (J_r(x) x = x);
    // q may be null.
    template <class T>
    ARTICULUS_HD void interpolate_jvp(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq)
    {
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            T from[7] { };
            T to[7] { };
            T joint_dq_from[6] { };
            T joint_dq_to[6] { };
            T tangent[6] { };
            T tangent_dot[6] { };
            T interpolated[7] { };
            T joint_dq[6] { };
            load_joint_coordinates(q_from, qi, nq, from);
            load_joint_coordinates(q_to, qi, nq, to);
            load_joint_coordinates(dq_from, vi, nv, joint_dq_from);
            load_joint_coordinates(dq_to, vi, nv, joint_dq_to);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference(from, to, tangent);
            joint_model.difference_jvp(from, to, joint_dq_from, joint_dq_to, tangent_dot);
            joint_model.integrate_jvp(tangent, alpha, joint_dq_from, tangent_dot, joint_dq);
            for (int i = 0; i < nv; ++i) {
                joint_dq[i] += tangent[i] * dalpha;
            }
            if (q != nullptr) {
                joint_model.integrate(from, tangent, alpha, interpolated);
                store_joint_coordinates(q, qi, nq, interpolated);
            }
            store_joint_coordinates(dq, vi, nv, joint_dq);
        }
    }

    // (q_from_bar, q_to_bar, alpha_bar) = the cotangents of interpolate(q_from, q_to, alpha)'s
    // inputs for q_bar: integrate's VJP at (q_from, d, alpha), then difference's for the
    // cotangent it passes to d, and alpha_bar = <d, q_bar>.
    template <class T>
    ARTICULUS_HD void interpolate_vjp(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar)
    {
        T alpha_cotangent { };
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            T from[7] { };
            T to[7] { };
            T joint_bar[6] { };
            T tangent[6] { };
            T integrated_from_bar[6] { };
            T tangent_bar[6] { };
            T joint_from_bar[6] { };
            T joint_to_bar[6] { };
            load_joint_coordinates(q_from, qi, nq, from);
            load_joint_coordinates(q_to, qi, nq, to);
            load_joint_coordinates(q_bar, vi, nv, joint_bar);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference(from, to, tangent);
            joint_model.integrate_vjp(tangent, alpha, joint_bar, integrated_from_bar, tangent_bar);
            joint_model.difference_vjp(from, to, tangent_bar, joint_from_bar, joint_to_bar);
            for (int i = 0; i < nv; ++i) {
                joint_from_bar[i] += integrated_from_bar[i];
                alpha_cotangent += tangent[i] * joint_bar[i];
            }
            store_joint_coordinates(q_from_bar, vi, nv, joint_from_bar);
            store_joint_coordinates(q_to_bar, vi, nv, joint_to_bar);
        }
        if (alpha_bar != nullptr) {
            *alpha_bar = alpha_cotangent;
        }
    }

    template <class T>
    ARTICULUS_HD void zero_dense(T* matrix, int rows, int columns)
    {
        for (int entry = 0; entry < rows * columns; ++entry) {
            matrix[entry] = T(0);
        }
    }

    // The joint's block of a block-diagonal n_v x n_v matrix, column k = `column(k, unit, out)`
    // for the k-th unit tangent of the joint.
    template <class T, class Column>
    ARTICULUS_HD void store_dense_block(
        T* matrix, int model_nv, int vi, int nv, Column&& column)
    {
        for (int k = 0; k < nv; ++k) {
            T unit[6] { };
            T result[6] { };
            unit[k] = T(1);
            column(unit, result);
            for (int r = 0; r < nv; ++r) {
                matrix[static_cast<std::size_t>((vi + r) * model_nv + vi + k)] = result[r];
            }
        }
    }

    // d q_next / d q and d q_next / d v of integrate(q, v, dt), block-diagonal over the joints.
    template <class T>
    ARTICULUS_HD void integrate_derivatives(const ModelView<T>& model, const T* v, T dt,
        T* dq_next_dq, T* dq_next_dv)
    {
        zero_dense(dq_next_dq, model.nv, model.nv);
        zero_dense(dq_next_dv, model.nv, model.nv);
        for (int joint = 0; joint < model.njoints; ++joint) {
            if (model.q_index[joint] < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nv = model.joint_nv[joint];
            const T zero[6] { };
            T joint_v[6] { };
            load_joint_coordinates(v, vi, nv, joint_v);
            const auto& joint_model = model.joint_models[joint];
            store_dense_block(dq_next_dq, model.nv, vi, nv, [&](const T* unit, T* result) {
                joint_model.integrate_jvp(joint_v, dt, unit, zero, result);
            });
            store_dense_block(dq_next_dv, model.nv, vi, nv, [&](const T* unit, T* result) {
                joint_model.integrate_jvp(joint_v, dt, zero, unit, result);
            });
        }
    }

    // d v / d q_from and d v / d q_to of difference(q_from, q_to), block-diagonal over the joints.
    template <class T>
    ARTICULUS_HD void difference_derivatives(const ModelView<T>& model, const T* q_from,
        const T* q_to, T* dv_dq_from, T* dv_dq_to)
    {
        zero_dense(dv_dq_from, model.nv, model.nv);
        zero_dense(dv_dq_to, model.nv, model.nv);
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            const T zero[6] { };
            T from[7] { };
            T to[7] { };
            load_joint_coordinates(q_from, qi, nq, from);
            load_joint_coordinates(q_to, qi, nq, to);
            const auto& joint_model = model.joint_models[joint];
            store_dense_block(dv_dq_from, model.nv, vi, nv, [&](const T* unit, T* result) {
                joint_model.difference_jvp(from, to, unit, zero, result);
            });
            store_dense_block(dv_dq_to, model.nv, vi, nv, [&](const T* unit, T* result) {
                joint_model.difference_jvp(from, to, zero, unit, result);
            });
        }
    }

    // d q / d q_from and d q / d q_to (n_v x n_v, block-diagonal) and d q / d alpha (n_v) of
    // interpolate(q_from, q_to, alpha).
    template <class T>
    ARTICULUS_HD void interpolate_derivatives(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha)
    {
        zero_dense(dq_dq_from, model.nv, model.nv);
        zero_dense(dq_dq_to, model.nv, model.nv);
        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nq = model.joint_nq[joint];
            const int nv = model.joint_nv[joint];
            const T zero[6] { };
            T from[7] { };
            T to[7] { };
            T tangent[6] { };
            load_joint_coordinates(q_from, qi, nq, from);
            load_joint_coordinates(q_to, qi, nq, to);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference(from, to, tangent);
            store_dense_block(dq_dq_from, model.nv, vi, nv, [&](const T* unit, T* result) {
                T tangent_dot[6] { };
                joint_model.difference_jvp(from, to, unit, zero, tangent_dot);
                joint_model.integrate_jvp(tangent, alpha, unit, tangent_dot, result);
            });
            store_dense_block(dq_dq_to, model.nv, vi, nv, [&](const T* unit, T* result) {
                T tangent_dot[6] { };
                joint_model.difference_jvp(from, to, zero, unit, tangent_dot);
                joint_model.integrate_jvp(tangent, alpha, zero, tangent_dot, result);
            });
            store_joint_coordinates(dq_dalpha, vi, nv, tangent);
        }
    }

} // namespace articulus::detail::algorithm_core
