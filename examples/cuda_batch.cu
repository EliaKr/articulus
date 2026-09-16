#include "robot.hpp"

#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>

int main()
{
    using T = float;
    constexpr int robots = 4096;
    const auto model = articulus::examples::make_chain_model<T>();
    articulus::cuda::DeviceModel<T> device_model(model);
    articulus::cuda::Batch<T> batch(
        device_model, robots, articulus::cuda::LaunchConfig::automatic_config());

    articulus::BatchState<T> input(model, robots);
    for (int robot = 0; robot < robots; ++robot) {
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            input.q_at(coordinate)[robot] = T(0.02) * T(robot % 20 + coordinate + 1);
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            input.v_at(coordinate)[robot] = T(0.01) * T(robot % 7 - coordinate);
            input.a_at(coordinate)[robot] = T(0.02) * T(coordinate + 1);
        }
    }
    batch.upload_state(input);
    articulus::cuda::rnea(device_model, batch);
    const cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        std::cerr << "CUDA execution failed: " << cudaGetErrorString(status) << '\n';
        return EXIT_FAILURE;
    }

    articulus::BatchState<T> output(model, robots);
    batch.download_tau(output);
    std::cout << std::setprecision(7) << "CUDA robots: " << robots
              << ", tau[robot 0, coordinate 0]: " << output.tau_at(0)[0] << '\n';
}
