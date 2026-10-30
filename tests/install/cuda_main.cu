// Runs RNEA through the installed CUDA backend. The link is the main check; without a device the
// test reports as skipped (CTest SKIP_RETURN_CODE 77).
#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device available: skipping\n");
        return 77;
    }

    articulus::Model<double> model;
    model.add_root();
    const auto inertia = articulus::SpatialInertia<double>::from_com(
        1.0, { 0.5, 0.0, 0.0 }, articulus::Mat3<double>::identity());
    model.add_body("link", 0, articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
        articulus::SE3<double>::identity(), inertia);

    constexpr int robots = 4;
    articulus::BatchState<double> state(model, robots);
    for (int robot = 0; robot < robots; ++robot) {
        state.q[static_cast<std::size_t>(robot)] = 0.1 * robot;
        state.a[static_cast<std::size_t>(robot)] = 1.0;
    }

    articulus::cuda::DeviceModel<double> device_model(model);
    articulus::cuda::Batch<double> batch(device_model, robots);
    batch.upload_state(state);
    articulus::cuda::rnea(device_model, batch);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAILED: CUDA execution\n");
        return 1;
    }
    articulus::BatchState<double> result(model, robots);
    batch.download_tau(result);

    articulus::Workspace<double> workspace(model);
    for (int robot = 0; robot < robots; ++robot) {
        const double q = state.q[static_cast<std::size_t>(robot)], v = 0.0, a = 1.0;
        double tau = 0.0;
        articulus::rnea(model, workspace, &q, &v, &a, &tau);
        if (std::abs(result.tau[static_cast<std::size_t>(robot)] - tau) > 1e-9) {
            std::printf("FAILED: CUDA RNEA differs from the scalar result\n");
            return 1;
        }
    }
    return 0;
}
