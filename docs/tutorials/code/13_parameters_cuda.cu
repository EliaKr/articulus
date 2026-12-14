// Tutorial 12, on the GPU: per-robot parameters from device memory. Run from the repository root.
#include "tutorial.hpp"

#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv(), robots = 64;
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    articulus::BatchState<double> state(model, robots);
    for (int robot = 0; robot < robots; ++robot) {
        articulus::random_configuration(model, rng, state.q_of(robot));
        for (int i = 0; i < nv; ++i) {
            state.v_of(robot)[i] = normal(rng);
            state.tau_of(robot)[i] = normal(rng);
        }
    }
    std::vector<double> gravity(3 * robots), damping(nv * robots); // robot-major
    for (int robot = 0; robot < robots; ++robot) {
        gravity[3 * robot + 2] = -9.0 - 1.5 * uniform(rng);
        for (int i = 0; i < nv; ++i) {
            damping[robot * nv + i] = 0.1 * uniform(rng);
        }
    }

    // --8<-- [start:cuda]
    articulus::cuda::DeviceModel<double> device_model(model);
    articulus::cuda::Batch<double> batch(
        device_model, robots, articulus::cuda::LaunchConfig::automatic_config());

    // Device arrays of yours, e.g. drawn on the GPU at every reset
    double *gravity_device, *damping_device;
    cudaMalloc(&gravity_device, sizeof(double) * 3 * robots);
    cudaMalloc(&damping_device, sizeof(double) * nv * robots);
    cudaMemcpy(gravity_device, gravity.data(), sizeof(double) * 3 * robots,
        cudaMemcpyHostToDevice); // stands in for your data
    cudaMemcpy(
        damping_device, damping.data(), sizeof(double) * nv * robots, cudaMemcpyHostToDevice);

    // No host transfer, no synchronization, no checks; ordered on the stream
    cudaStream_t stream = nullptr;
    batch.upload_gravity_device(gravity_device, nullptr, robots, stream); // nullptr: every robot
    batch.upload_damping_device(damping_device, nullptr, robots, stream);

    // A reset of some robots: the rows of gravity_reset are for robots_device[i]
    const std::vector<int> done = { 2, 7, 11 };
    const std::vector<double> gravity_reset(3 * done.size(), -9.81); // x and y too, for brevity
    int* robots_device;
    double* reset_device;
    cudaMalloc(&robots_device, sizeof(int) * done.size());
    cudaMalloc(&reset_device, sizeof(double) * gravity_reset.size());
    cudaMemcpy(robots_device, done.data(), sizeof(int) * done.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(reset_device, gravity_reset.data(), sizeof(double) * gravity_reset.size(),
        cudaMemcpyHostToDevice);
    batch.upload_gravity_device(reset_device, robots_device, static_cast<int>(done.size()), stream);
    // --8<-- [end:cuda]

    batch.upload_state(state);
    batch.upload_tau(state);
    articulus::cuda::aba(device_model, batch, stream);
    cudaDeviceSynchronize();
    articulus::BatchState<double> result(model, robots);
    batch.download_accelerations(result);

    // robots 3 (its own values) and 7 (reset) against the single-robot ABA
    for (int robot : { 3, 7 }) {
        const articulus::Vec3<double> g = robot == 7
            ? articulus::Vec3<double> { -9.81, -9.81, -9.81 }
            : articulus::Vec3<double> { 0.0, 0.0, gravity[3 * robot + 2] };
        const auto single_model = model.with_gravity(g).with_damping(
            { damping.begin() + robot * nv, damping.begin() + (robot + 1) * nv });
        articulus::Workspace<double> workspace(single_model);
        std::vector<double> a(nv), a_batch(result.a_of(robot), result.a_of(robot) + nv);
        articulus::aba(single_model, workspace, state.q_of(robot), state.v_of(robot),
            state.tau_of(robot), a.data());
        tutorial::check(robot == 3 ? "robot 3" : "robot 7, reset", tutorial::allclose(a, a_batch));
    }
    for (double* array : { gravity_device, damping_device, reset_device }) {
        cudaFree(array);
    }
    cudaFree(robots_device);
    return tutorial::exit_code();
}
