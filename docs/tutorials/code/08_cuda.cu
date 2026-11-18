// Tutorial 8: many robots on a GPU with CUDA batches. Run from the repository root.
#include <articulus/algorithm/cuda/rnea_vjp.hpp>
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
    batch.upload_state(state);                     // host -> device
    articulus::cuda::rnea(device_model, batch);    // asynchronous: returns immediately
    articulus::cuda::aba(device_model, batch);     // reads the tau rnea left on the device
    cudaDeviceSynchronize();                       // wait before reading results
    articulus::BatchState<double> result(model, robots);
    batch.download_accelerations(result);          // device -> host
    // --8<-- [end:run]

    double error = 0.0;
    for (int robot = 0; robot < robots; ++robot) {
        for (int i = 0; i < nv; ++i) {
            error = std::fmax(error, std::fabs(result.a_of(robot)[i] - state.a_of(robot)[i]));
        }
    }
    std::printf("aba(rnea(a)) = a for every robot: %d\n", error < 1e-8);

    // --8<-- [start:vjp]
    batch.upload_state(state);
    batch.upload_tau_bar(std::vector<double>(static_cast<std::size_t>(nv) * robots, 1.0));
    articulus::cuda::rnea_vjp(device_model, batch);
    cudaDeviceSynchronize();
    std::vector<double> q_bar;
    batch.download(batch.rnea_vjp_q_bar_device(), q_bar); // (robots, nv), robot-major
    // --8<-- [end:vjp]
    return error < 1e-8 ? 0 : 1;
}
