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
    // --8<-- [end:cuda]

    // --8<-- [start:bind]
    // No copies: bind device arrays of yours (a simulator's, say) as the state and the given forces
    using articulus::cuda::BatchArray;
    double *q_device, *v_device, *tau_device, *forces_device, *a_bound;
    cudaMalloc(&q_device, sizeof(double) * model.nq() * robots);
    cudaMalloc(&v_device, sizeof(double) * nv * robots);
    cudaMalloc(&tau_device, sizeof(double) * nv * robots);
    cudaMalloc(&forces_device, sizeof(double) * m * robots);
    cudaMalloc(&a_bound, sizeof(double) * nv * robots);
    cudaMemcpy(q_device, state.q.data(), sizeof(double) * model.nq() * robots,
        cudaMemcpyHostToDevice); // stands in for your data
    cudaMemcpy(v_device, state.v.data(), sizeof(double) * nv * robots, cudaMemcpyHostToDevice);
    cudaMemcpy(tau_device, state.tau.data(), sizeof(double) * nv * robots, cudaMemcpyHostToDevice);
    cudaMemcpy(
        forces_device, Lambda_given.data(), sizeof(double) * m * robots, cudaMemcpyHostToDevice);

    batch.bind(BatchArray::q, q_device);
    batch.bind(BatchArray::v, v_device);
    batch.bind(BatchArray::tau, tau_device);
    batch.bind(BatchArray::contact_forces, forces_device); // after upload_contacts
    batch.bind(BatchArray::a, a_bound);
    articulus::cuda::aba(device_model, batch); // reads the bound arrays, writes a_bound
    // the outputs of constrained_aba are your arrays already: a_device, lambda_device
    articulus::cuda::constrained_aba(device_model, batch, settings, a_device, lambda_device);
    // After writing new values into a bound array yourself: batch.invalidate_body_state().
    cudaDeviceSynchronize();
    batch.unbind_all();
    batch.clear_contacts();
    // --8<-- [end:bind]
    std::vector<double> A_bound(nv * robots);
    cudaMemcpy(A_bound.data(), a_bound, sizeof(double) * nv * robots, cudaMemcpyDeviceToHost);

    // robot 5's row is what the single-robot function returns
    articulus::Workspace<double> workspace(model);
    std::vector<double> a(nv), lambda(m);
    articulus::constrained_aba(model, workspace, contacts, state.q_of(5), state.v_of(5),
        state.tau_of(5), settings, a.data(), lambda.data());
    tutorial::check("robot 5", tutorial::allclose(a, { A.begin() + 5 * nv, A.begin() + 6 * nv }));
    tutorial::check("converged", residuals[5] < 1e-8);

    // robot 5 with the given forces, through the bound arrays
    const articulus::ContactForces<double> given { &contacts, Lambda_given.data() + 5 * m };
    const articulus::SpatialForce<double>* no_wrenches = nullptr;
    articulus::aba(model, workspace, state.q_of(5), state.v_of(5), state.tau_of(5), no_wrenches,
        given, a.data());
    tutorial::check("bound arrays",
        tutorial::allclose(a, { A_bound.begin() + 5 * nv, A_bound.begin() + 6 * nv }));
    for (double* array :
        { a_device, lambda_device, q_device, v_device, tau_device, forces_device, a_bound }) {
        cudaFree(array);
    }
    return tutorial::exit_code();
}
