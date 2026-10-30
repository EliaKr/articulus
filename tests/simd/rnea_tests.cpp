#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_rnea
{
    using articulus_test::set_batched_external_force;

    template <class T, int Width> void test_dynamics_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int so3 = model.q_index()[3];
        const int se3 = model.q_index()[4];
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> accelerations(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> tau(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> external(static_cast<std::size_t>(model.num_bodies()) * 6 * batch_size);
        std::vector<T> expected_tau(tau.size());
        std::vector<T> expected_accelerations(accelerations.size());
        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.15) * scale;
            q_lane[model.q_index()[2]] = T(-0.04) * scale;
            const auto so3_rotation = articulus::Quaternion<T>::exp(rotation_axis * T(0.2) * scale);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            const auto se3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(-0.12) * scale);
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.08) * scale;
            q_lane[se3 + 5] = T(-0.06) * scale;
            q_lane[se3 + 6] = T(0.05) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = T(0.03) * (T(coordinate) - T(4)) + T(0.002) * scale;
                a_lane[coordinate] = T(-0.02) * (T(coordinate) - T(2)) + T(0.001) * scale;
                tau_lane[coordinate] = T(0.07) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body]
                    = { { T(0.01) * scale * T(body + 1), T(-0.015) * T(body + 1), T(0.02) },
                          { T(-0.012) * scale, T(0.009) * T(body + 1), T(0.006) } };
                set_batched_external_force(
                    external, body, batch_size, environment, external_lane[body]);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = v_lane[coordinate];
                accelerations[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = a_lane[coordinate];
                tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = tau_lane[coordinate];
            }

            std::vector<T> rnea_tau(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                external_lane.data(), rnea_tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = rnea_tau[coordinate];
            }

            std::vector<T> aba_accelerations(static_cast<std::size_t>(nv));
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), external_lane.data(), aba_accelerations.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_accelerations[static_cast<std::size_t>(coordinate) * batch_size
                    + environment] = aba_accelerations[coordinate];
            }
        }

        // Rebuild the generalized-force input after generating the inverse-
        // dynamics reference, since ABA uses an independently prescribed tau.
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = T(0.07) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual_tau(tau.size());
        articulus::simd::rnea(model, workspace, q.data(), v.data(), accelerations.data(),
            external.data(), actual_tau.data());
        const T tolerance = std::is_same_v<T, float> ? T(5e-4) : T(5e-11);
        for (std::size_t index = 0; index < actual_tau.size(); ++index) {
            expect_near(actual_tau[index], expected_tau[index], tolerance, "SIMD RNEA mismatch");
        }

        std::vector<T> actual_accelerations(accelerations.size());
        articulus::simd::aba(model, workspace, q.data(), v.data(), tau.data(), external.data(),
            actual_accelerations.data());
        for (std::size_t index = 0; index < actual_accelerations.size(); ++index) {
            expect_near(actual_accelerations[index], expected_accelerations[index], tolerance,
                "SIMD ABA mismatch");
        }
    }

    // Mimic model: RNEA with an external force on the last body.
    template <class T, int Width> void test_mimic_rnea(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const int nv = model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> rnea(static_cast<std::size_t>(nv) * batch_size);
        articulus::simd::rnea(model, workspace, in.q.data(), in.v.data(), in.a.data(),
            in.external.data(), rnea.data());

        articulus::Workspace<T> scalar_workspace(model);
        std::vector<T> expected(rnea.size());
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> lane(static_cast<std::size_t>(nv));
            articulus::rnea(model, scalar_workspace, in.q_env[environment].data(),
                in.v_env[environment].data(), in.a_env[environment].data(),
                in.external_env[environment].data(), lane.data());
            simd_mimic::scatter(expected, lane, batch_size, environment);
        }
        simd_mimic::expect_batched_near(rnea, expected, "SIMD mimic RNEA");
    }

    TestCases cases()
    {
        return {
            { "dynamics_batch<float, native>",
                [] {
                    test_dynamics_batch<float, articulus::simd::native_width_v<float>>(
                        models::dynamics_chain<float>());
                } },
            { "dynamics_batch<float, 1>",
                [] { test_dynamics_batch<float, 1>(models::dynamics_chain<float>()); } },
            { "dynamics_batch<double, native>",
                [] {
                    test_dynamics_batch<double, articulus::simd::native_width_v<double>>(
                        models::dynamics_chain<double>());
                } },
            { "mimic<float, native>(1)",
                [] { test_mimic_rnea<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_rnea<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_rnea<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_rnea<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] { test_mimic_rnea<float, articulus::simd::native_width_v<float>>(1, true); } },
            { "mimic<double, native>(2, true)",
                [] { test_mimic_rnea<double, articulus::simd::native_width_v<double>>(2, true); } },
        };
    }

} // namespace articulus_test::simd_rnea
