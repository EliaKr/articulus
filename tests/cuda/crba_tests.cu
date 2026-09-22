#include <articulus/cuda.hpp>

#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/crba.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
using articulus_test::expect_near;

namespace
{

    template <class T> articulus::Model<T> make_test_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(2.0), { T(0.1), T(-0.05), T(0.2) },
                articulus::Mat3<T> {
                    T(0.8), T(0.02), T(0.01), T(0.02), T(0.9), T(0.03), T(0.01), T(0.03), T(1.1) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0.1) } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.05) }), { T(0.4), T(0.1), T(0) } },
            inertia);
        model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(-0.15), T(0.1), T(0.2) }), { T(0.2), T(-0.1), T(0.3) } },
            inertia);
        model.set_gravity({ T(0.7), T(-1.1), T(-9.2) });
        return model;
    }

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
    const articulus::Model<T> model = make_test_model<T>();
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
            state.q_at(coordinate)[environment] = q[coordinate];
        }

        std::vector<T> M(static_cast<std::size_t>(nv) * nv);
        articulus::crba(model, scalar_workspace, q.data(), M.data());
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                expected_M[static_cast<std::size_t>(row * nv + column) * batch_size + environment]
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

void run_cuda_crba_tests()
{
    test_cuda_crba_matches_scalar<float>();
    test_cuda_crba_matches_scalar<double>();
}
