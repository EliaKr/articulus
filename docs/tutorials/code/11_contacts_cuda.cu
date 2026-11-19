// Tutorial 11, on the GPU: contacts and constrained dynamics with CUDA batches. Run from the
// repository root.
#include "tutorial.hpp"

#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv(), robots = 256;
    std::vector<articulus::Contact> feet;
    for (const char* foot : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
        feet.push_back({ model.frame_index(foot), articulus::ContactKind::Point,
            articulus::ReferenceFrame::LocalWorldAligned });
    }
    const articulus::ContactSet<double> contacts(model, feet);
    const int m = contacts.force_dimension();
    articulus::BatchState<double> state(model, robots); // neutral configurations
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    for (int robot = 0; robot < robots; ++robot) {
        for (int i = 0; i < nv; ++i) {
            state.v_of(robot)[i] = 0.1 * normal(rng);
            state.tau_of(robot)[i] = normal(rng);
        }
    }
    articulus::ConstraintSettings<double> settings;

    // --8<-- [start:cuda]
    articulus::cuda::DeviceModel<double> device_model(model);
    articulus::cuda::Batch<double> batch(
        device_model, robots, articulus::cuda::LaunchConfig::automatic_config());
    batch.upload_contacts(contacts); // the set is batch state on the GPU
    batch.upload_state(state); // q, v and a
    batch.upload_tau(state);

    double *a_device, *lambda_device; // the outputs: device arrays of yours, robot-major
    cudaMalloc(&a_device, sizeof(double) * nv * robots);
    cudaMalloc(&lambda_device, sizeof(double) * m * robots);
    articulus::cuda::constrained_aba(device_model, batch, settings, a_device, lambda_device);

    std::vector<int> iterations; // each robot's refinements and final residual
    std::vector<double> residuals, A(nv * robots);
    batch.download_constraint_status(iterations, residuals); // synchronizes
    cudaMemcpy(A.data(), a_device, sizeof(double) * nv * robots, cudaMemcpyDeviceToHost);

    // given forces: from now on rnea and aba include them
    std::vector<double> Lambda_given(m * robots);
    for (double& x : Lambda_given) {
        x = normal(rng);
    }
    batch.upload_contact_forces(Lambda_given);
    articulus::cuda::aba(device_model, batch);
    cudaDeviceSynchronize();
    batch.clear_contacts();
    // --8<-- [end:cuda]

    // robot 5's row is what the single-robot function returns
    articulus::Workspace<double> workspace(model);
    std::vector<double> a(nv), lambda(m);
    articulus::constrained_aba(model, workspace, contacts, state.q_of(5), state.v_of(5),
        state.tau_of(5), settings, a.data(), lambda.data());
    tutorial::check("robot 5", tutorial::allclose(a, { A.begin() + 5 * nv, A.begin() + 6 * nv }));
    tutorial::check("converged", residuals[5] < 1e-8);
    cudaFree(a_device);
    cudaFree(lambda_device);
    return tutorial::exit_code();
}
