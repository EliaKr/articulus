#pragma once

#include <articulus/model/model.hpp>

#include <cstddef>

namespace articulus::detail::algorithm_core
{

    // The configuration derivatives of one robot whose coordinate `c` of every array is stored at
    // `array[c * stride]`: stride 1 is an ordinary contiguous configuration, a coordinate-major
    // batch passes its batch size (with the arrays offset to the robot), and a robot-major batch
    // passes 1 (with the arrays offset to the robot's row). Every backend runs these per robot, so
    // the scalar, SIMD and CUDA results agree to rounding. Tangents and cotangents of a
    // configuration are in each joint's body tangent, in the layout of `v`; joints without
    // coordinates of their own (fixed and mimic joints) are skipped, as by the values. Each joint
    // reads all of its inputs before it writes, so the outputs may alias the matching inputs.
    // Tangent and cotangent inputs may be null (zero), and so may the JVPs' value outputs.
    // Dense outputs are row-major n_v x n_v per robot, entry (r, c) at `[(r * nv + c) * stride]`.

    // A null source (a tangent or cotangent input left out) reads as zero.
    template <class T>
    ARTICULUS_HD void load_joint_coordinates(
        const T* source, int coordinate, int count, std::size_t stride, T* destination)
    {
        for (int i = 0; i < count; ++i) {
            destination[i] = source != nullptr
                ? source[static_cast<std::size_t>(coordinate + i) * stride]
                : T(0);
        }
    }

    template <class T>
    ARTICULUS_HD void store_joint_coordinates(
        T* destination, int coordinate, int count, std::size_t stride, const T* source)
    {
        for (int i = 0; i < count; ++i) {
            destination[static_cast<std::size_t>(coordinate + i) * stride] = source[i];
        }
    }

    // q_next = integrate(q, v, dt) and dq_next = d integrate [dq, dv]; q_next may be null.
    template <class T>
    ARTICULUS_HD void integrate_jvp_strided(const ModelView<T>& model, const T* q, const T* v, T dt,
        const T* dq, const T* dv, T* q_next, T* dq_next, std::size_t stride)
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
            load_joint_coordinates(v, vi, nv, stride, joint_v);
            load_joint_coordinates(dq, vi, nv, stride, joint_dq);
            load_joint_coordinates(dv, vi, nv, stride, joint_dv);
            const auto& joint_model = model.joint_models[joint];
            if (q_next != nullptr) {
                load_joint_coordinates(q, qi, nq, stride, joint_q);
                joint_model.integrate(joint_q, joint_v, dt, joint_q_next);
            }
            joint_model.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
            if (q_next != nullptr) {
                store_joint_coordinates(q_next, qi, nq, stride, joint_q_next);
            }
            store_joint_coordinates(dq_next, vi, nv, stride, joint_dq_next);
        }
    }

    // (q_bar, v_bar) = the cotangents of integrate(q, v, dt)'s inputs for q_next_bar.
    template <class T>
    ARTICULUS_HD void integrate_vjp_strided(const ModelView<T>& model, const T* v, T dt,
        const T* q_next_bar, T* q_bar, T* v_bar, std::size_t stride)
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
            load_joint_coordinates(v, vi, nv, stride, joint_v);
            load_joint_coordinates(q_next_bar, vi, nv, stride, joint_bar);
            model.joint_models[joint].integrate_vjp(
                joint_v, dt, joint_bar, joint_q_bar, joint_v_bar);
            store_joint_coordinates(q_bar, vi, nv, stride, joint_q_bar);
            store_joint_coordinates(v_bar, vi, nv, stride, joint_v_bar);
        }
    }

    // v = difference(q_from, q_to) and dv = d difference [dq_from, dq_to]; v may be null.
    template <class T>
    ARTICULUS_HD void difference_jvp_strided(const ModelView<T>& model, const T* q_from,
        const T* q_to, const T* dq_from, const T* dq_to, T* v, T* dv, std::size_t stride)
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
            load_joint_coordinates(q_from, qi, nq, stride, from);
            load_joint_coordinates(q_to, qi, nq, stride, to);
            load_joint_coordinates(dq_from, vi, nv, stride, joint_dq_from);
            load_joint_coordinates(dq_to, vi, nv, stride, joint_dq_to);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference_jvp(from, to, joint_dq_from, joint_dq_to, joint_dv);
            if (v != nullptr) {
                joint_model.difference(from, to, tangent);
                store_joint_coordinates(v, vi, nv, stride, tangent);
            }
            store_joint_coordinates(dv, vi, nv, stride, joint_dv);
        }
    }

    // (q_from_bar, q_to_bar) = the cotangents of difference(q_from, q_to)'s inputs for v_bar.
    template <class T>
    ARTICULUS_HD void difference_vjp_strided(const ModelView<T>& model, const T* q_from,
        const T* q_to, const T* v_bar, T* q_from_bar, T* q_to_bar, std::size_t stride)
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
            load_joint_coordinates(q_from, qi, nq, stride, from);
            load_joint_coordinates(q_to, qi, nq, stride, to);
            load_joint_coordinates(v_bar, vi, nv, stride, joint_bar);
            model.joint_models[joint].difference_vjp(
                from, to, joint_bar, joint_from_bar, joint_to_bar);
            store_joint_coordinates(q_from_bar, vi, nv, stride, joint_from_bar);
            store_joint_coordinates(q_to_bar, vi, nv, stride, joint_to_bar);
        }
    }

    // q = interpolate(q_from, q_to, alpha) = q_from Exp(alpha d), d = difference(q_from, q_to),
    // and dq = Ad_{Exp(alpha d)^-1} dq_from + alpha J_r(alpha d) dd + d dalpha (J_r(x) x = x);
    // q may be null.
    template <class T>
    ARTICULUS_HD void interpolate_jvp_strided(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, const T* dq_from, const T* dq_to, T dalpha, T* q, T* dq,
        std::size_t stride)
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
            load_joint_coordinates(q_from, qi, nq, stride, from);
            load_joint_coordinates(q_to, qi, nq, stride, to);
            load_joint_coordinates(dq_from, vi, nv, stride, joint_dq_from);
            load_joint_coordinates(dq_to, vi, nv, stride, joint_dq_to);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference(from, to, tangent);
            joint_model.difference_jvp(from, to, joint_dq_from, joint_dq_to, tangent_dot);
            joint_model.integrate_jvp(tangent, alpha, joint_dq_from, tangent_dot, joint_dq);
            for (int i = 0; i < nv; ++i) {
                joint_dq[i] += tangent[i] * dalpha;
            }
            if (q != nullptr) {
                joint_model.integrate(from, tangent, alpha, interpolated);
                store_joint_coordinates(q, qi, nq, stride, interpolated);
            }
            store_joint_coordinates(dq, vi, nv, stride, joint_dq);
        }
    }

    // (q_from_bar, q_to_bar, alpha_bar) = the cotangents of interpolate(q_from, q_to, alpha)'s
    // inputs for q_bar: integrate's VJP at (q_from, d, alpha), then difference's for the
    // cotangent it passes to d, and alpha_bar = <d, q_bar>.
    template <class T>
    ARTICULUS_HD void interpolate_vjp_strided(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, const T* q_bar, T* q_from_bar, T* q_to_bar, T* alpha_bar,
        std::size_t stride)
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
            load_joint_coordinates(q_from, qi, nq, stride, from);
            load_joint_coordinates(q_to, qi, nq, stride, to);
            load_joint_coordinates(q_bar, vi, nv, stride, joint_bar);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference(from, to, tangent);
            joint_model.integrate_vjp(tangent, alpha, joint_bar, integrated_from_bar, tangent_bar);
            joint_model.difference_vjp(from, to, tangent_bar, joint_from_bar, joint_to_bar);
            for (int i = 0; i < nv; ++i) {
                joint_from_bar[i] += integrated_from_bar[i];
                alpha_cotangent += tangent[i] * joint_bar[i];
            }
            store_joint_coordinates(q_from_bar, vi, nv, stride, joint_from_bar);
            store_joint_coordinates(q_to_bar, vi, nv, stride, joint_to_bar);
        }
        if (alpha_bar != nullptr) {
            *alpha_bar = alpha_cotangent;
        }
    }

    template <class T>
    ARTICULUS_HD void zero_dense_strided(T* matrix, int rows, int columns, std::size_t stride)
    {
        for (int entry = 0; entry < rows * columns; ++entry) {
            matrix[static_cast<std::size_t>(entry) * stride] = T(0);
        }
    }

    // The joint's block of a block-diagonal n_v x n_v matrix, column k = `column(k, unit, out)`
    // for the k-th unit tangent of the joint.
    template <class T, class Column>
    ARTICULUS_HD void store_dense_block(
        T* matrix, int model_nv, int vi, int nv, std::size_t stride, Column&& column)
    {
        for (int k = 0; k < nv; ++k) {
            T unit[6] { };
            T result[6] { };
            unit[k] = T(1);
            column(unit, result);
            for (int r = 0; r < nv; ++r) {
                matrix[static_cast<std::size_t>((vi + r) * model_nv + vi + k) * stride] = result[r];
            }
        }
    }

    // d q_next / d q and d q_next / d v of integrate(q, v, dt), block-diagonal over the joints.
    // The *_derivatives_strided functions read their inputs `input_stride` apart when it is not
    // 0 (inputs staged apart from the outputs), else `stride` apart like the outputs.
    template <class T>
    ARTICULUS_HD void integrate_derivatives_strided(const ModelView<T>& model, const T* v, T dt,
        T* dq_next_dq, T* dq_next_dv, std::size_t stride, std::size_t input_stride = 0)
    {
        const std::size_t in = input_stride != 0 ? input_stride : stride;
        zero_dense_strided(dq_next_dq, model.nv, model.nv, stride);
        zero_dense_strided(dq_next_dv, model.nv, model.nv, stride);
        for (int joint = 0; joint < model.njoints; ++joint) {
            if (model.q_index[joint] < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int nv = model.joint_nv[joint];
            const T zero[6] { };
            T joint_v[6] { };
            load_joint_coordinates(v, vi, nv, in, joint_v);
            const auto& joint_model = model.joint_models[joint];
            store_dense_block(dq_next_dq, model.nv, vi, nv, stride, [&](const T* unit, T* result) {
                joint_model.integrate_jvp(joint_v, dt, unit, zero, result);
            });
            store_dense_block(dq_next_dv, model.nv, vi, nv, stride, [&](const T* unit, T* result) {
                joint_model.integrate_jvp(joint_v, dt, zero, unit, result);
            });
        }
    }

    // d v / d q_from and d v / d q_to of difference(q_from, q_to), block-diagonal over the joints.
    template <class T>
    ARTICULUS_HD void difference_derivatives_strided(const ModelView<T>& model, const T* q_from,
        const T* q_to, T* dv_dq_from, T* dv_dq_to, std::size_t stride, std::size_t input_stride = 0)
    {
        const std::size_t in = input_stride != 0 ? input_stride : stride;
        zero_dense_strided(dv_dq_from, model.nv, model.nv, stride);
        zero_dense_strided(dv_dq_to, model.nv, model.nv, stride);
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
            load_joint_coordinates(q_from, qi, nq, in, from);
            load_joint_coordinates(q_to, qi, nq, in, to);
            const auto& joint_model = model.joint_models[joint];
            store_dense_block(dv_dq_from, model.nv, vi, nv, stride, [&](const T* unit, T* result) {
                joint_model.difference_jvp(from, to, unit, zero, result);
            });
            store_dense_block(dv_dq_to, model.nv, vi, nv, stride, [&](const T* unit, T* result) {
                joint_model.difference_jvp(from, to, zero, unit, result);
            });
        }
    }

    // d q / d q_from and d q / d q_to (n_v x n_v, block-diagonal) and d q / d alpha (n_v) of
    // interpolate(q_from, q_to, alpha).
    template <class T>
    ARTICULUS_HD void interpolate_derivatives_strided(const ModelView<T>& model, const T* q_from,
        const T* q_to, T alpha, T* dq_dq_from, T* dq_dq_to, T* dq_dalpha, std::size_t stride,
        std::size_t input_stride = 0)
    {
        const std::size_t in = input_stride != 0 ? input_stride : stride;
        zero_dense_strided(dq_dq_from, model.nv, model.nv, stride);
        zero_dense_strided(dq_dq_to, model.nv, model.nv, stride);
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
            load_joint_coordinates(q_from, qi, nq, in, from);
            load_joint_coordinates(q_to, qi, nq, in, to);
            const auto& joint_model = model.joint_models[joint];
            joint_model.difference(from, to, tangent);
            store_dense_block(dq_dq_from, model.nv, vi, nv, stride, [&](const T* unit, T* result) {
                T tangent_dot[6] { };
                joint_model.difference_jvp(from, to, unit, zero, tangent_dot);
                joint_model.integrate_jvp(tangent, alpha, unit, tangent_dot, result);
            });
            store_dense_block(dq_dq_to, model.nv, vi, nv, stride, [&](const T* unit, T* result) {
                T tangent_dot[6] { };
                joint_model.difference_jvp(from, to, zero, unit, tangent_dot);
                joint_model.integrate_jvp(tangent, alpha, zero, tangent_dot, result);
            });
            store_joint_coordinates(dq_dalpha, vi, nv, stride, tangent);
        }
    }

} // namespace articulus::detail::algorithm_core
