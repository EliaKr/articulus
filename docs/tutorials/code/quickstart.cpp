#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <cstdio>
#include <random>
#include <vector>

int main()
{
    // A robot: Unitree Go2 with a floating base (nq = 19, nv = 18)
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv();
    std::mt19937_64 rng(0);
    std::vector<double> q(model.nq()), v(nv, 0.0), a(nv, 0.0), tau(nv), acc(nv);
    articulus::random_configuration(model, rng, q.data());

    articulus::Workspace<double> workspace(model); // allocated once, reused by every call

    // Kinematics: the front-left foot's Jacobian, column-major J[6 * column + row]
    std::vector<double> J(6 * nv);
    articulus::frame_jacobian(model, workspace, q.data(), model.frame_index("FL_foot"), J.data(),
        articulus::ReferenceFrame::LocalWorldAligned);

    // Dynamics: inverse (RNEA) and forward (ABA)
    articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), acc.data());

    // Gradients of a loss on the accelerations, in one call
    articulus::VjpWorkspace<double> vjp(model);
    std::vector<double> a_bar(nv, 1.0), tau_bar(nv), q_bar(nv), v_bar(nv);
    articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
        acc.data(), tau_bar.data(), q_bar.data(), v_bar.data());

    // Many robots at once on the CPU (SIMD + threads)
    constexpr int robots = 1024;
    articulus::BatchState<double> state(model, robots);
    for (int i = 0; i < robots; ++i) {
        articulus::random_configuration(model, rng, state.q_of(i));
    }
    articulus::simd::Workspace<double> batch_ws(model, robots, 0);
    articulus::simd::rnea(
        model, batch_ws, state.q.data(), state.v.data(), state.a.data(), state.tau.data());
    std::printf("batch (%d, %d), acc[0] = %g, dL/dtau[0] = %g\n", robots, nv, acc[0], tau_bar[0]);
}
