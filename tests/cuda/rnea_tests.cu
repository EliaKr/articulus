#include <articulus/cuda.hpp>

#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
#include "../support/test_runner.hpp"
using articulus_test::expect_near;

namespace
{

} // namespace

template <class T> void test_cuda_rnea_external_forces()
{
    articulus::Model<T> model;
    model.add_root();
    const auto inertia = articulus::SpatialInertia<T>::from_com(
        T(1.5), { T(0.1), -T(0.05), T(0.2) }, articulus::Mat3<T>::identity());
    const int hinge = model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
        articulus::SE3<T>::identity(), inertia);
    const int slider
        = model.add_body("slider", hinge, articulus::JointModel<T>::prismatic({ 1, 0, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), 0, T(0.1) } }, inertia);
    model.set_gravity({ T(0.3), -T(0.4), -T(9.7) });

    constexpr int batch_size = 5;
    articulus::BatchState<T> host_state(model, batch_size);
    std::vector<T> external_forces(
        static_cast<std::size_t>(6) * model.num_bodies() * batch_size);
    for (int environment = 0; environment < batch_size; ++environment) {
        const T scale = T(environment + 1);
        host_state.q_at(0)[environment] = T(0.1) * scale;
        host_state.q_at(1)[environment] = -T(0.15) * scale;
        host_state.v_at(0)[environment] = T(0.2) * scale;
        host_state.v_at(1)[environment] = -T(0.1) * scale;
        host_state.a_at(0)[environment] = -T(0.3) * scale;
        host_state.a_at(1)[environment] = T(0.25) * scale;
        articulus_test::set_batched_external_force(external_forces, hinge, batch_size, environment,
            { { T(0.05) * scale, -T(0.02), T(0.03) }, { T(0.2), -T(0.1) * scale, T(0.04) } });
        articulus_test::set_batched_external_force(external_forces, slider, batch_size, environment,
            { { -T(0.03), T(0.04) * scale, T(0.01) }, { -T(0.1), T(0.08), T(0.02) * scale } });
    }

    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> device_batch(
        device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
    device_batch.upload_state(host_state);
    device_batch.upload_external_forces(external_forces);
    articulus::cuda::rnea(device_model, device_batch);
    articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA RNEA synchronization");
    device_batch.download_tau(host_state);

    articulus::Workspace<T> workspace(model);
    for (int environment = 0; environment < batch_size; ++environment) {
        T q[2] { host_state.q_at(0)[environment], host_state.q_at(1)[environment] };
        T v[2] { host_state.v_at(0)[environment], host_state.v_at(1)[environment] };
        T a[2] { host_state.a_at(0)[environment], host_state.a_at(1)[environment] };
        articulus::SpatialForce<T> environment_forces[3] { };
        for (int body = 0; body < model.num_bodies(); ++body) {
            environment_forces[body]
                = articulus_test::get_batched_external_force(
                    external_forces, body, batch_size, environment);
        }
        T expected_tau[2] { };
        articulus::rnea(model, workspace, q, v, a, environment_forces, expected_tau);
        const T tolerance = std::is_same_v<T, float> ? T(3e-4) : T(3e-12);
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(host_state.tau_at(coordinate)[environment], expected_tau[coordinate],
                tolerance, "CUDA external-force RNEA differs from CPU");
        }
    }
}

articulus_test::TestCases cuda_rnea_cases()
{
    return {
        { "rnea_external_forces<float>", [] { test_cuda_rnea_external_forces<float>(); } },
        { "rnea_external_forces<double>", [] { test_cuda_rnea_external_forces<double>(); } },
    };
}
