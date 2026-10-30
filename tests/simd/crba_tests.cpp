#include <articulus/algorithm/crba.hpp>
#include <articulus/simd.hpp>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_crba
{

    // The scalar backend is already validated against RNEA (see
    // tests/core/crba_tests.cpp); using it as the oracle here isolates what
    // this test actually needs to check: that the SIMD backend's packed
    // recursion and batched output layout agree with the scalar one, across
    // a batch wide enough to exercise a partial trailing pack (batch_size =
    // Width + 1).
    template <class T, int Width> void test_crba_batch_matches_scalar()
    {
        const articulus::Model<T> model = models::hinge_ball_free_chain<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();

        articulus::BatchState<T> state(model, batch_size);
        articulus::Workspace<T> scalar_workspace(model);
        std::vector<std::vector<T>> expected_M(static_cast<std::size_t>(batch_size));

        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::neutral(model, q.data());
            const auto ball_rotation = articulus::Quaternion<T>::exp(
                { T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
            const auto free_rotation = articulus::Quaternion<T>::exp(
                { T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
            q[0] = T(0.1) * scale;
            q[1] = ball_rotation.w;
            q[2] = ball_rotation.x;
            q[3] = ball_rotation.y;
            q[4] = ball_rotation.z;
            q[5] = free_rotation.w;
            q[6] = free_rotation.x;
            q[7] = free_rotation.y;
            q[8] = free_rotation.z;
            q[9] = T(0.03) * scale;
            q[10] = T(-0.02) * scale;
            q[11] = T(0.01) * scale;
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_at(coordinate)[environment] = q[coordinate];
            }

            std::vector<T> M(static_cast<std::size_t>(nv) * nv);
            articulus::crba(model, scalar_workspace, q.data(), M.data());
            expected_M[static_cast<std::size_t>(environment)] = std::move(M);
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual_M(static_cast<std::size_t>(nv) * nv * batch_size);
        articulus::simd::crba(model, workspace, state.q.data(), actual_M.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    const T actual = actual_M[static_cast<std::size_t>(row * nv + column)
                            * static_cast<std::size_t>(batch_size)
                        + static_cast<std::size_t>(environment)];
                    const T expected = expected_M[static_cast<std::size_t>(environment)]
                                                 [static_cast<std::size_t>(row) * nv + column];
                    expect_near(
                        actual, expected, tolerance, "SIMD CRBA does not match scalar CRBA");
                }
            }
        }
    }

    // Mimic model: The mass matrix and its inverse.
    template <class T, int Width> void test_mimic_crba(int threads, bool floating = false)
    {
        const articulus::Model<T> model = simd_mimic::make_model<T>(floating);
        const int batch_size = Width + 1;
        const std::size_t nv2 = static_cast<std::size_t>(model.nv()) * model.nv();
        const simd_mimic::Inputs<T> in = simd_mimic::make_inputs(model, batch_size);
        articulus::simd::Workspace<T, Width> workspace(model, batch_size, threads);
        std::vector<T> M(nv2 * batch_size), minv(M);
        articulus::simd::crba(model, workspace, in.q.data(), M.data());
        articulus::simd::inverse_mass_matrix(model, workspace, in.q.data(), minv.data());

        articulus::Workspace<T> scalar_workspace(model);
        std::vector<T> expected_M(M.size()), expected_minv(M.size());
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> lane_M(nv2), lane_minv(nv2);
            articulus::crba(model, scalar_workspace, in.q_env[environment].data(), lane_M.data());
            articulus::inverse_mass_matrix(
                model, scalar_workspace, in.q_env[environment].data(), lane_minv.data());
            simd_mimic::scatter(expected_M, lane_M, batch_size, environment);
            simd_mimic::scatter(expected_minv, lane_minv, batch_size, environment);
        }
        simd_mimic::expect_batched_near(M, expected_M, "SIMD mimic CRBA");
        simd_mimic::expect_batched_near(minv, expected_minv, "SIMD mimic Minv");
    }

    TestCases cases()
    {
        return {
            { "crba_batch_matches_scalar<float, native>",
                [] {
                    test_crba_batch_matches_scalar<float, articulus::simd::native_width_v<float>>();
                } },
            { "crba_batch_matches_scalar<double, native>",
                [] {
                    test_crba_batch_matches_scalar<double,
                        articulus::simd::native_width_v<double>>();
                } },
            { "mimic<float, native>(1)",
                [] { test_mimic_crba<float, articulus::simd::native_width_v<float>>(1); } },
            { "mimic<double, native>(1)",
                [] { test_mimic_crba<double, articulus::simd::native_width_v<double>>(1); } },
            { "mimic<double, native>(2)",
                [] { test_mimic_crba<double, articulus::simd::native_width_v<double>>(2); } },
            { "mimic<double, 1>(1)", [] { test_mimic_crba<double, 1>(1); } },
            { "mimic<float, native>(1, true)",
                [] { test_mimic_crba<float, articulus::simd::native_width_v<float>>(1, true); } },
            { "mimic<double, native>(2, true)",
                [] { test_mimic_crba<double, articulus::simd::native_width_v<double>>(2, true); } },
        };
    }

} // namespace articulus_test::simd_crba
