// Tutorial 8: many robots on a GPU with CUDA batches. Run from the repository root.
#include "tutorial.hpp"

#include <articulus/algorithm/cuda/rnea_vjp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv();
    const int robots = 4096;
    articulus::BatchState<double> state(model, robots);
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    for (int robot = 0; robot < robots; ++robot) {
        articulus::random_configuration(model, rng, state.q_of(robot));
        for (int i = 0; i < nv; ++i) {
            state.v_of(robot)[i] = normal(rng);
            state.a_of(robot)[i] = normal(rng);
        }
    }

    // --8<-- [start:setup]
    articulus::cuda::DeviceModel<double> device_model(model); // the model, copied to the GPU
    articulus::cuda::Batch<double> batch(
        device_model, robots, articulus::cuda::LaunchConfig::automatic_config());
    // --8<-- [end:setup]

    // --8<-- [start:run]
    batch.upload_state(state); // host -> device
    articulus::cuda::rnea(device_model, batch); // asynchronous: returns immediately
    articulus::cuda::aba(device_model, batch); // reads the tau rnea left on the device
    cudaDeviceSynchronize(); // wait before reading results
    articulus::BatchState<double> result(model, robots);
    batch.download_accelerations(result); // device -> host
    // --8<-- [end:run]

    tutorial::check("aba(rnea(a)) = a", tutorial::allclose(result.a, state.a));

    // --8<-- [start:vjp]
    batch.upload_state(state);
    batch.upload_tau_bar(std::vector<double>(static_cast<std::size_t>(nv) * robots, 1.0));
    articulus::cuda::rnea_vjp(device_model, batch); // one cotangent per robot
    cudaDeviceSynchronize();
    std::vector<double> q_bar;
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar); // (robots, nv), robot-major

    // robot 3's row is what the single-robot function returns
    articulus::Workspace<double> workspace(model);
    articulus::VjpWorkspace<double> vjp(model);
    const std::vector<double> ones(nv, 1.0);
    std::vector<double> tau3(nv), q_bar3(nv), v_bar3(nv), a_bar3(nv);
    articulus::rnea_vjp(model, workspace, vjp, state.q_of(3), state.v_of(3), state.a_of(3),
        ones.data(), tau3.data(), q_bar3.data(), v_bar3.data(), a_bar3.data());
    tutorial::check(
        "robot 3", tutorial::allclose(q_bar3, { q_bar.begin() + 3 * nv, q_bar.begin() + 4 * nv }));
    // --8<-- [end:vjp]

    // --8<-- [start:bind]
    // Device arrays you already own (a simulator's, say): bind them, no upload and no download.
    using articulus::cuda::BatchArray;
    const std::size_t q_size = sizeof(double) * model.nq() * robots,
                      v_size = sizeof(double) * nv * robots;
    double *q_device, *v_device, *a_device, *tau_device;
    cudaMalloc(&q_device, q_size);
    cudaMalloc(&v_device, v_size);
    cudaMalloc(&a_device, v_size);
    cudaMalloc(&tau_device, v_size);
    cudaMemcpy(q_device, state.q.data(), q_size, cudaMemcpyHostToDevice); // stands in for your data
    cudaMemcpy(v_device, state.v.data(), v_size, cudaMemcpyHostToDevice);
    cudaMemcpy(a_device, state.a.data(), v_size, cudaMemcpyHostToDevice);

    batch.bind(BatchArray::q, q_device); // the batch now reads and writes these in place
    batch.bind(BatchArray::v, v_device);
    batch.bind(BatchArray::a, a_device);
    batch.bind(BatchArray::tau, tau_device);
    articulus::cuda::rnea(device_model, batch); // reads q, v, a and writes tau_device
    articulus::cuda::aba(device_model, batch); // reads tau_device and writes a_device
    // After writing new values into a bound input yourself: batch.invalidate_body_state().
    cudaDeviceSynchronize();
    batch.unbind_all(); // back to the batch's own arrays

    std::vector<double> a_back(static_cast<std::size_t>(nv) * robots);
    cudaMemcpy(a_back.data(), a_device, v_size, cudaMemcpyDeviceToHost);
    tutorial::check("in place", tutorial::allclose(a_back, state.a));
    // --8<-- [end:bind]
    for (double* array : { q_device, v_device, a_device, tau_device }) {
        cudaFree(array);
    }
    return tutorial::exit_code();
}
