#pragma once

// The mimic model the CUDA algorithm families compare against the scalar backend, with seeded
// batched inputs uploaded to a device batch.

#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>

#include "assertions.hpp"
#include "batched_external_forces.hpp"
#include "mimic_model.hpp"

namespace articulus_test::cuda_mimic
{

    template <class T> articulus::Model<T> make_mimic_model(bool floating = false)
    {
        return articulus_test::mimic::make_model<T>(floating);
    }

    // The mimic model, 37 random states drawn lane by lane from one seeded stream (each lane's
    // inputs kept for the scalar reference), an external force on the last body, and a CUDA batch
    // with the state, torques and external forces uploaded.
    template <class T> struct MimicBatch
    {
        static constexpr int batch_size = 37;
        static constexpr T tolerance = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);

        articulus::Model<T> model;
        articulus::BatchState<T> state;
        std::vector<T> external;
        // Batched JVP/VJP directions, coordinate-major.
        std::vector<T> dq_batch, dv_batch, dtau_batch, x_batch, tau_bar_batch, a_bar_batch;
        // One entry per lane.
        std::vector<std::vector<T>> q, v, a, tau, dq, dv, dtau, x, tau_bar, a_bar;
        std::vector<std::vector<articulus::SpatialForce<T>>> external_env;
        articulus::cuda::DeviceModel<T> device_model;
        articulus::cuda::Batch<T> batch;

        explicit MimicBatch(bool floating) :
            model(make_mimic_model<T>(floating)),
            state(model, batch_size),
            external(static_cast<std::size_t>(6) * model.num_bodies() * batch_size),
            device_model(model),
            batch(device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config())
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int bodies = model.num_bodies();
            for (auto* batched :
                { &dq_batch, &dv_batch, &dtau_batch, &x_batch, &tau_bar_batch, &a_bar_batch }) {
                batched->resize(static_cast<std::size_t>(nv) * batch_size);
            }
            std::mt19937_64 rng(3);
            std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
            for (int environment = 0; environment < batch_size; ++environment) {
                std::vector<T> q_env(static_cast<std::size_t>(nq));
                articulus::random_configuration(model, rng, q_env.data());
                std::vector<T> v_env(static_cast<std::size_t>(nv)), a_env(v_env), tau_env(v_env);
                for (int dof = 0; dof < nv; ++dof) {
                    v_env[dof] = uniform(rng);
                    a_env[dof] = uniform(rng);
                    tau_env[dof] = uniform(rng);
                    state.v_of(environment)[dof] = v_env[dof];
                    state.a_of(environment)[dof] = a_env[dof];
                    state.tau_of(environment)[dof] = tau_env[dof];
                }
                for (int coordinate = 0; coordinate < nq; ++coordinate) {
                    state.q_of(environment)[coordinate] = q_env[coordinate];
                }
                std::vector<articulus::SpatialForce<T>> force(static_cast<std::size_t>(bodies));
                force[static_cast<std::size_t>(bodies - 1)]
                    = { { T(0.3), T(-0.2), T(0.1) }, { T(1.0), T(0.5), T(-0.7) } };
                for (int body = 0; body < bodies; ++body) {
                    articulus_test::set_batched_external_force(external, body, batch_size,
                        environment, force[static_cast<std::size_t>(body)]);
                }
                // The JVP/VJP directions are drawn after the lane's primal inputs.
                std::vector<T> dq_env(static_cast<std::size_t>(nv)), dv_env(dq_env),
                    dtau_env(dq_env), x_env(dq_env), tau_bar_env(dq_env), a_bar_env(dq_env);
                for (int dof = 0; dof < nv; ++dof) {
                    dq_env[static_cast<std::size_t>(dof)] = uniform(rng);
                    dv_env[static_cast<std::size_t>(dof)] = uniform(rng);
                    dtau_env[static_cast<std::size_t>(dof)] = uniform(rng);
                    x_env[static_cast<std::size_t>(dof)] = uniform(rng);
                    tau_bar_env[static_cast<std::size_t>(dof)] = uniform(rng);
                    a_bar_env[static_cast<std::size_t>(dof)] = uniform(rng);
                    const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                    dq_batch[idx] = dq_env[static_cast<std::size_t>(dof)];
                    dv_batch[idx] = dv_env[static_cast<std::size_t>(dof)];
                    dtau_batch[idx] = dtau_env[static_cast<std::size_t>(dof)];
                    x_batch[idx] = x_env[static_cast<std::size_t>(dof)];
                    tau_bar_batch[idx] = tau_bar_env[static_cast<std::size_t>(dof)];
                    a_bar_batch[idx] = a_bar_env[static_cast<std::size_t>(dof)];
                }
                q.push_back(q_env);
                v.push_back(v_env);
                a.push_back(a_env);
                tau.push_back(tau_env);
                dq.push_back(dq_env);
                dv.push_back(dv_env);
                dtau.push_back(dtau_env);
                x.push_back(x_env);
                tau_bar.push_back(tau_bar_env);
                a_bar.push_back(a_bar_env);
                external_env.push_back(force);
            }
            batch.upload_state(state);
            batch.upload_tau(state);
            batch.upload_external_forces(external);
        }

        MimicBatch(const MimicBatch&) = delete;
        MimicBatch& operator=(const MimicBatch&) = delete;

        // Writes one lane's scalar result into a coordinate-major batched buffer.
        void scatter(std::vector<T>& batched, const std::vector<T>& lane, int environment) const
        {
            for (std::size_t entry = 0; entry < lane.size(); ++entry) {
                batched[environment * lane.size() + entry] = lane[entry];
            }
        }

        void compare(
            const std::vector<T>& actual, const std::vector<T>& expected, const char* message) const
        {
            for (std::size_t index = 0; index < expected.size(); ++index) {
                expect_near(actual[index], expected[index], tolerance, message);
            }
        }

        static void sync()
        {
            articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA mimic synchronization");
        }
    };

} // namespace articulus_test::cuda_mimic
