#include <articulus/cuda.hpp>

#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/crba.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

} // namespace

// The scalar backend is already validated against RNEA (see
// tests/core/crba_tests.cpp) and the SIMD backend against the scalar one
// (see tests/simd/crba_tests.cpp); this test isolates what only the CUDA
// backend can get wrong: the device kernel's context/indexing and the
// Batch's mass-matrix download layout, using the scalar backend as the
// oracle. batch_size is not a multiple of a typical block size, to exercise
// a partial trailing block.
template <class T> void test_cuda_crba_matches_scalar()
{
    const articulus::Model<T> model = articulus_test::models::hinge_ball_free_chain<T>();
    constexpr int batch_size = 37;
    const int nq = model.nq();
    const int nv = model.nv();

    articulus::BatchState<T> state(model, batch_size);
    articulus::Workspace<T> scalar_workspace(model);
    std::vector<T> expected_M(static_cast<std::size_t>(nv) * nv * batch_size);

    for (int environment = 0; environment < batch_size; ++environment) {
        const T scale = T(environment + 1);
        std::vector<T> q(static_cast<std::size_t>(nq));
        articulus::neutral(model, q.data());
        const auto ball_rotation
            = articulus::Quaternion<T>::exp({ T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
        const auto free_rotation
            = articulus::Quaternion<T>::exp({ T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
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
            state.q_of(environment)[coordinate] = q[coordinate];
        }

        std::vector<T> M(static_cast<std::size_t>(nv) * nv);
        articulus::crba(model, scalar_workspace, q.data(), M.data());
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                expected_M[(static_cast<std::size_t>(environment) * nv + row) * nv + column]
                    = M[static_cast<std::size_t>(row) * nv + column];
            }
        }
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(state);
    articulus::cuda::crba(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA CRBA synchronization");

    std::vector<T> actual_M(expected_M.size());
    device_batch.download_mass_matrix(actual_M);

    const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-9);
    for (std::size_t index = 0; index < expected_M.size(); ++index) {
        expect_near(actual_M[index], expected_M[index], tolerance, "CUDA CRBA differs from CPU");
    }
}

// Mimic model: The mass matrix and its inverse.
template <class T> void test_cuda_mimic_crba(bool floating = false)
{
    articulus_test::cuda_mimic::MimicBatch<T> m(floating);
    const std::size_t nv2 = static_cast<std::size_t>(m.model.nv()) * m.model.nv();
    articulus::Workspace<T> workspace(m.model);
    std::vector<T> e_M(nv2 * articulus_test::cuda_mimic::MimicBatch<T>::batch_size), e_minv(e_M);
    for (int environment = 0; environment < articulus_test::cuda_mimic::MimicBatch<T>::batch_size;
        ++environment) {
        std::vector<T> M(nv2), minv(nv2);
        articulus::crba(m.model, workspace, m.q[environment].data(), M.data());
        articulus::inverse_mass_matrix(m.model, workspace, m.q[environment].data(), minv.data());
        m.scatter(e_M, M, environment);
        m.scatter(e_minv, minv, environment);
    }
    std::vector<T> M(e_M.size()), minv(e_minv.size());
    articulus::cuda::crba(m.device_model, m.batch);
    m.sync();
    m.batch.download_mass_matrix(M);
    m.compare(M, e_M, "CUDA mimic CRBA differs from CPU");
    articulus::cuda::inverse_mass_matrix(m.device_model, m.batch);
    m.sync();
    m.batch.download_inverse_mass_matrix(minv);
    m.compare(minv, e_minv, "CUDA mimic Minv differs from CPU");
}

// LaunchConfig::matrix_staging: the staged and the direct output paths of CRBA and the inverse
// mass matrix give the same matrices bit for bit (only the order of the writes differs), below
// and above the automatic threshold.
template <class T> void test_cuda_matrix_staging(int batch_size)
{
    const articulus::Model<T> model = articulus_test::models::hinge_ball_free_chain<T>();
    articulus::BatchState<T> state(model, batch_size);
    std::vector<T> q(static_cast<std::size_t>(model.nq()));
    for (int environment = 0; environment < batch_size; ++environment) {
        articulus::neutral(model, q.data());
        q[0] = T(0.07) * T(environment + 1);
        q[9] = T(-0.03) * T(environment + 1);
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            state.q_of(environment)[coordinate] = q[coordinate];
        }
    }
    articulus::cuda::DeviceModel<T> device_model(model);
    const auto run = [&](articulus::cuda::MatrixStaging staging) {
        articulus::cuda::LaunchConfig config = articulus::cuda::LaunchConfig::automatic_config();
        config.matrix_staging = staging;
        articulus::cuda::Batch<T> batch(device_model, batch_size, config);
        batch.upload_state(state);
        const std::size_t entries = static_cast<std::size_t>(model.nv()) * model.nv() * batch_size;
        std::vector<T> M(entries), minv(entries);
        articulus::cuda::crba(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA CRBA synchronization");
        batch.download_mass_matrix(M);
        articulus::cuda::inverse_mass_matrix(device_model, batch);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA Minv synchronization");
        batch.download_inverse_mass_matrix(minv);
        return std::pair { M, minv };
    };
    const auto automatic = run(articulus::cuda::MatrixStaging::automatic);
    for (const auto staging :
        { articulus::cuda::MatrixStaging::staged, articulus::cuda::MatrixStaging::direct }) {
        const auto forced = run(staging);
        for (std::size_t index = 0; index < automatic.first.size(); ++index) {
            expect_near(forced.first[index], automatic.first[index], T(0),
                "CUDA CRBA differs between matrix_staging paths");
            expect_near(forced.second[index], automatic.second[index], T(0),
                "CUDA Minv differs between matrix_staging paths");
        }
    }
}

articulus_test::TestCases cuda_crba_cases()
{
    return {
        { "crba_matches_scalar<float>", [] { test_cuda_crba_matches_scalar<float>(); } },
        { "crba_matches_scalar<double>", [] { test_cuda_crba_matches_scalar<double>(); } },
        { "mimic<float>", [] { test_cuda_mimic_crba<float>(); } },
        { "mimic<double>", [] { test_cuda_mimic_crba<double>(); } },
        { "mimic<float>(floating)", [] { test_cuda_mimic_crba<float>(true); } },
        { "mimic<double>(floating)", [] { test_cuda_mimic_crba<double>(true); } },
        { "matrix_staging<float>(5)", [] { test_cuda_matrix_staging<float>(5); } },
        { "matrix_staging<double>(40)", [] { test_cuda_matrix_staging<double>(40); } },
    };
}
