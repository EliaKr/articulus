// Structural checks for the CUDA batch objects. This target links the
// production CUDA backend, whose hot-path validation is off by default, so it
// exercises the shipped configuration.
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <iostream>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::structural_cuda
{
    articulus::Model<double> make_model()
    {
        articulus::Model<double> model;
        model.add_root();
        model.add_body("link", 0, articulus::JointModel<double>::revolute({ 0, 0, 1 }),
            articulus::SE3<double>::identity(),
            articulus::SpatialInertia<double>::from_com(
                1.0, { 0.1, 0, 0 }, articulus::Mat3<double>(0.01, 0, 0, 0, 0.02, 0, 0, 0, 0.03)));
        return model;
    }

    void test_batch_construction()
    {
        const auto model = make_model();
        articulus::cuda::DeviceModel<double> device_model(model);

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::Batch<double> batch(device_model, -1); },
            "CUDA batch with a negative batch size");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::cuda::Batch<double> batch(
                    device_model, 4, articulus::cuda::LaunchConfig { -32 });
            },
            "negative threads per block");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::cuda::Batch<double> batch(
                    device_model, 4, articulus::cuda::LaunchConfig { 1 << 20 });
            },
            "threads per block above the device limit");

        // Valid configurations still work, including automatic selection.
        articulus::cuda::Batch<double> automatic(
            device_model, 4, articulus::cuda::LaunchConfig::automatic_config());
        articulus::cuda::Batch<double> fixed(device_model, 4, articulus::cuda::LaunchConfig { 32 });
        expect(fixed.launch_config().threads_per_block == 32, "launch config not stored");
    }

    TestCases cases()
    {
        return {
            { "batch_construction", [] { test_batch_construction(); } },
        };
    }

} // namespace articulus_test::structural_cuda

int main(int argc, char** argv)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cerr << "CUDA device unavailable; skipping\n";
        return 77;
    }
    std::cout << "runtime validation macro: " << ARTICULUS_ENABLE_RUNTIME_VALIDATION << '\n';
    return articulus_test::run_tests("articulus structural tests (CUDA)",
        { { "cuda", &articulus_test::structural_cuda::cases } }, argc, argv);
}
