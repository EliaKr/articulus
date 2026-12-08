#pragma once

#include <articulus/algorithm/detail/core/configuration_derivatives.hpp>

#include <cstddef>

namespace articulus::detail::algorithm_core
{

    // Compose the semi-implicit Euler step
    //   v_next = v + dt * a
    //   q_next = integrate(q, v_next, dt)
    // and its dense Jacobians with respect to (q, v, tau) from the dynamics acceleration `a`
    // and its dense Jacobians (da_dq, da_dv, da_dtau), all row-major nv x nv.
    //
    // Aliasing:
    //   - `q_next` may alias `q` (only needed when `q_next != nullptr`).
    //   - `v_next` may alias `v` (optional; may be nullptr).
    //   - `dv_next_dq` may alias `da_dq`, `dv_next_dv` may alias `da_dv`, and
    //     `dv_next_dtau` may alias `da_dtau`.
    //   - Any output pointer (`q_next`, `v_next`, `dq_next_*`, `dv_next_*`) may be nullptr.
    //   - Each `da_*` pointer is read only if at least one of its corresponding `dv_next_*`
    //     or `dq_next_*` outputs is non-null.
    template <class T>
    ARTICULUS_HD void step_compose_derivatives(const ModelView<T>& model, const T* q, const T* v,
        const T* a, T dt, const T* da_dq, const T* da_dv, const T* da_dtau, T* q_next, T* v_next,
        T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau)
    {
        const int nv = model.nv;
        const bool need_q = (dq_next_dq != nullptr) || (dv_next_dq != nullptr);
        const bool need_v = (dq_next_dv != nullptr) || (dv_next_dv != nullptr);
        const bool need_tau = (dq_next_dtau != nullptr) || (dv_next_dtau != nullptr);
        const bool need_any_dq
            = (dq_next_dq != nullptr) || (dq_next_dv != nullptr) || (dq_next_dtau != nullptr);

        for (int joint = 0; joint < model.njoints; ++joint) {
            const int qi = model.q_index[joint];
            if (qi < 0) {
                continue;
            }
            const int vi = model.v_index[joint];
            const int jnq = model.joint_nq[joint];
            const int jnv = model.joint_nv[joint];
            const auto& joint_model = model.joint_models[joint];

            T joint_v_next[6] { };
            for (int i = 0; i < jnv; ++i) {
                joint_v_next[i] = v[vi + i] + dt * a[vi + i];
            }
            if (v_next != nullptr) {
                for (int i = 0; i < jnv; ++i) {
                    v_next[vi + i] = joint_v_next[i];
                }
            }
            if (q_next != nullptr) {
                T joint_q[7] { };
                T joint_q_next[7] { };
                load_joint_coordinates(q, qi, jnq, joint_q);
                joint_model.integrate(joint_q, joint_v_next, dt, joint_q_next);
                store_joint_coordinates(q_next, qi, jnq, joint_q_next);
            }

            if (!need_q && !need_v && !need_tau) {
                continue;
            }

            T Jq[6][6] { };
            T Jv[6][6] { };
            const T zero[6] { };
            if (dq_next_dq != nullptr) {
                for (int k = 0; k < jnv; ++k) {
                    T unit[6] { };
                    T col[6] { };
                    unit[k] = T(1);
                    joint_model.integrate_jvp(joint_v_next, dt, unit, zero, col);
                    for (int r = 0; r < jnv; ++r) {
                        Jq[r][k] = col[r];
                    }
                }
            }
            if (need_any_dq) {
                for (int k = 0; k < jnv; ++k) {
                    T unit[6] { };
                    T col[6] { };
                    unit[k] = T(1);
                    joint_model.integrate_jvp(joint_v_next, dt, zero, unit, col);
                    for (int r = 0; r < jnv; ++r) {
                        Jv[r][k] = col[r];
                    }
                }
            }

            for (int c = 0; c < nv; ++c) {
                T dv_q[6] { };
                T dv_v[6] { };
                T dv_tau[6] { };
                for (int k = 0; k < jnv; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(vi + k) * nv + c;
                    if (need_q) {
                        dv_q[k] = dt * da_dq[idx];
                    }
                    if (need_v) {
                        dv_v[k] = ((vi + k == c) ? T(1) : T(0)) + dt * da_dv[idx];
                    }
                    if (need_tau) {
                        dv_tau[k] = dt * da_dtau[idx];
                    }
                }
                for (int r = 0; r < jnv; ++r) {
                    const std::size_t out_idx = static_cast<std::size_t>(vi + r) * nv + c;
                    if (dv_next_dq != nullptr) {
                        dv_next_dq[out_idx] = dv_q[r];
                    }
                    if (dv_next_dv != nullptr) {
                        dv_next_dv[out_idx] = dv_v[r];
                    }
                    if (dv_next_dtau != nullptr) {
                        dv_next_dtau[out_idx] = dv_tau[r];
                    }
                    if (dq_next_dq != nullptr) {
                        T sum = (c >= vi && c < vi + jnv) ? Jq[r][c - vi] : T(0);
                        for (int k = 0; k < jnv; ++k) {
                            sum += Jv[r][k] * dv_q[k];
                        }
                        dq_next_dq[out_idx] = sum;
                    }
                    if (dq_next_dv != nullptr) {
                        T sum = T(0);
                        for (int k = 0; k < jnv; ++k) {
                            sum += Jv[r][k] * dv_v[k];
                        }
                        dq_next_dv[out_idx] = sum;
                    }
                    if (dq_next_dtau != nullptr) {
                        T sum = T(0);
                        for (int k = 0; k < jnv; ++k) {
                            sum += Jv[r][k] * dv_tau[k];
                        }
                        dq_next_dtau[out_idx] = sum;
                    }
                }
            }
        }
    }

} // namespace articulus::detail::algorithm_core
