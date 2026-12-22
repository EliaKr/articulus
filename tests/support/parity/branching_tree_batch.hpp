#pragma once

// Deterministic batched inputs for models::branching_tree<T>() shared across SIMD and CUDA
// derivative, JVP, and VJP parity tests.

#include <articulus/algorithm/configuration.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

#include "../models.hpp"

namespace articulus_test::parity
{

    template <class T> struct ParityBatch
    {
        articulus::Model<T> model;
        int batch_size { 0 };
        int nq { 0 };
        int nv { 0 };
        articulus::BatchState<T> state;
        std::vector<T> dq, dv, da, dtau, x, tau_bar, a_bar, y_bar;

        ParityBatch(articulus::Model<T> model_in, int batch_size_in, bool populate_q = true) :
            model(std::move(model_in)),
            batch_size(batch_size_in),
            nq(model.nq()),
            nv(model.nv()),
            state(model, batch_size_in),
            dq(static_cast<std::size_t>(nv) * batch_size_in),
            dv(dq.size()),
            da(dq.size()),
            dtau(dq.size()),
            x(dq.size()),
            tau_bar(dq.size()),
            a_bar(dq.size()),
            y_bar(dq.size())
        {
            std::vector<T> q0(static_cast<std::size_t>(nq));
            std::vector<T> v_step(static_cast<std::size_t>(nv));
            if (populate_q) {
                articulus::neutral(model, q0.data());
            }
            for (int env = 0; env < batch_size; ++env) {
                if (populate_q) {
                    const T phase = T(env + 1) / T(batch_size + 1);
                    const T amp = (env % 5 == 0) ? T(1.1) : T(0.22);
                    for (int dof = 0; dof < nv; ++dof) {
                        v_step[static_cast<std::size_t>(dof)]
                            = amp * std::sin(T(dof + 1) * T(0.39) + phase * T(2.5));
                    }
                    articulus::integrate(model, q0.data(), v_step.data(), T(1), state.q_of(env));
                }

                T* v_env = state.v_of(env);
                T* a_env = state.a_of(env);
                T* tau_env = state.tau_of(env);
                for (int dof = 0; dof < nv; ++dof) {
                    const std::size_t idx = static_cast<std::size_t>(env) * nv + dof;
                    v_env[dof] = T(0.1) * T((dof * 7 + env * 3) % 11 - 5);
                    a_env[dof] = T(0.2) * T((dof * 5 + env) % 7 - 3);
                    tau_env[dof] = T(0.3) * T((dof * 3 + env * 2) % 9 - 4);
                    dq[idx] = T(0.04) * T((dof * 5 + env * 3) % 9 - 4);
                    dv[idx] = T(0.07) * T((dof * 3 + env * 7) % 11 - 5);
                    da[idx] = T(0.09) * T((dof * 7 + env * 2) % 7 - 3);
                    dtau[idx] = T(0.12) * T((dof * 11 + env * 5) % 13 - 6);
                    x[idx] = T(0.2) * T((dof * 5 + env) % 7 - 3);
                    tau_bar[idx] = T(0.15) * T((dof * 2 + env * 5) % 8 - 4);
                    a_bar[idx] = T(0.25) * T((dof * 11 + env * 7) % 13 - 6);
                    y_bar[idx] = T(0.3) * T((dof * 3 + env * 2) % 9 - 4);
                }
            }
        }

        const T* q_of(int env) const { return state.q_of(env); }
        const T* v_of(int env) const { return state.v_of(env); }
        const T* a_of(int env) const { return state.a_of(env); }
        const T* tau_of(int env) const { return state.tau_of(env); }
        const T* dq_of(int env) const { return dq.data() + static_cast<std::size_t>(env) * nv; }
        const T* dv_of(int env) const { return dv.data() + static_cast<std::size_t>(env) * nv; }
        const T* da_of(int env) const { return da.data() + static_cast<std::size_t>(env) * nv; }
        const T* dtau_of(int env) const { return dtau.data() + static_cast<std::size_t>(env) * nv; }
        const T* x_of(int env) const { return x.data() + static_cast<std::size_t>(env) * nv; }

        const T* tau_bar_of(int env) const
        {
            return tau_bar.data() + static_cast<std::size_t>(env) * nv;
        }

        const T* a_bar_of(int env) const
        {
            return a_bar.data() + static_cast<std::size_t>(env) * nv;
        }

        const T* y_bar_of(int env) const
        {
            return y_bar.data() + static_cast<std::size_t>(env) * nv;
        }
    };

    template <class T> struct BranchingTreeBatch : ParityBatch<T>
    {
        explicit BranchingTreeBatch(int batch_size_in) :
            ParityBatch<T>(models::branching_tree<T>(), batch_size_in, false)
        {
            for (int env = 0; env < this->batch_size; ++env) {
                const T scale = T(env % 9 + 1);
                T* q_env = this->state.q_of(env);
                articulus::neutral(this->model, q_env);
                const auto ball_rotation = articulus::Quaternion<T>::exp(
                    { T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
                const auto free_rotation = articulus::Quaternion<T>::exp(
                    { T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
                q_env[0] = T(0.1) * scale;
                q_env[1] = ball_rotation.w;
                q_env[2] = ball_rotation.x;
                q_env[3] = ball_rotation.y;
                q_env[4] = ball_rotation.z;
                q_env[5] = free_rotation.w;
                q_env[6] = free_rotation.x;
                q_env[7] = free_rotation.y;
                q_env[8] = free_rotation.z;
                q_env[9] = T(0.03) * scale;
                q_env[10] = T(-0.02) * scale;
                q_env[11] = T(0.01) * scale;
                q_env[12] = T(-0.2) * scale;
                q_env[13] = T(0.15) * scale;
            }
        }
    };

} // namespace articulus_test::parity
