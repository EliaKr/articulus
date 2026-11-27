// Tutorial 11: contacts and constrained dynamics. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <cstdio>
#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nq = model.nq(), nv = model.nv();
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    std::vector<double> q(nq), v(nv), tau(nv, 0.0), M(nv * nv), h(nv);
    articulus::neutral(model, q.data());
    for (double& x : v) {
        x = 0.1 * normal(rng);
    }
    articulus::Workspace<double> workspace(model);
    articulus::crba(model, workspace, q.data(), M.data());
    articulus::nonlinear_effects(model, workspace, q.data(), v.data(), h.data());
    // --8<-- [end:setup]

    // --8<-- [start:set]
    using articulus::ContactKind;
    using articulus::ReferenceFrame;
    std::vector<articulus::Contact> feet;
    for (const char* foot : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
        feet.push_back(
            { model.frame_index(foot), ContactKind::Point, ReferenceFrame::LocalWorldAligned });
    }
    const articulus::ContactSet<double> contacts(model, feet);
    const int m = contacts.force_dimension(); // 12: a 3D force per foot, in world axes
    std::vector<double> Jc(m * nv); // column-major: Jc[column * m + row]
    articulus::contact_jacobian(model, workspace, contacts, q.data(), Jc.data());

    // M a + h - tau, and tau + Jc^T lambda, for the checks below
    // A column-major Jc is Jc^T row-major: tutorial::times(Jc, lambda) is Jc^T lambda.
    const auto residual = [&](const std::vector<double>& a, const std::vector<double>& lambda) {
        std::vector<double> lhs = tutorial::times(M, a), rhs = tutorial::times(Jc, lambda);
        for (int i = 0; i < nv; ++i) {
            lhs[i] += h[i];
            rhs[i] += tau[i];
        }
        return tutorial::allclose(lhs, rhs);
    };
    // --8<-- [end:set]

    // --8<-- [start:given]
    // Forces you give enter the dynamics like external forces: M a + h = tau + Jc^T lambda
    std::vector<double> lambda(m), a(nv), tau_back(nv);
    for (int foot = 0; foot < 4; ++foot) {
        lambda[3 * foot + 2] = 40.0; // 40 N up on each foot
    }
    const articulus::ContactForces<double> forces { &contacts, lambda.data() };
    const articulus::SpatialForce<double>* no_wrenches = nullptr; // external forces add to contacts
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), no_wrenches, forces, a.data());
    tutorial::check("M a + h = tau + Jc^T lambda", residual(a, lambda));
    articulus::rnea(
        model, workspace, q.data(), v.data(), a.data(), no_wrenches, forces, tau_back.data());
    tutorial::check("rnea gives tau back", tutorial::allclose(tau_back, tau));
    // --8<-- [end:given]

    // --8<-- [start:constrained]
    // Forces Articulus solves for, so that the feet do not accelerate
    articulus::ConstraintSettings<double> settings; // the recursive solver, tolerance 1e-10
    const auto result = articulus::constrained_aba(model, workspace, contacts, q.data(), v.data(),
        tau.data(), settings, a.data(), lambda.data());
    tutorial::check("converged", result.residual < 1e-8);
    std::vector<double> r(m);
    articulus::contact_acceleration(
        model, workspace, contacts, q.data(), v.data(), a.data(), r.data());
    tutorial::check("feet do not accelerate", tutorial::allclose(r, std::vector<double>(m, 0.0)));
    tutorial::check("the same equation", residual(a, lambda));
    std::printf("vertical forces: %.3f %.3f %.3f %.3f\n", lambda[2], lambda[5], lambda[8],
        lambda[11]); // small, since with tau = 0 the legs fold
    // --8<-- [end:constrained]

    // --8<-- [start:derivatives]
    std::vector<double> a_bar(nv), lambda_bar(m, 0.0); // cotangents on a and on lambda
    std::vector<double> q_bar(nv), v_bar(nv), tau_bar(nv), a_out(nv), lambda_out(m);
    for (double& x : a_bar) {
        x = normal(rng);
    }
    articulus::VjpWorkspace<double> vjp(model);
    articulus::constrained_aba_vjp(model, workspace, vjp, contacts, q.data(), v.data(), tau.data(),
        a_bar.data(), lambda_bar.data(), settings, a_out.data(), lambda_out.data(), q_bar.data(),
        v_bar.data(), tau_bar.data());

    const double eps = 1e-6;
    std::vector<double> dtau(nv), tau_moved(nv), a_moved(nv), lambda_moved(m), da(nv);
    for (int i = 0; i < nv; ++i) {
        dtau[i] = normal(rng);
        tau_moved[i] = tau[i] + eps * dtau[i];
    }
    articulus::constrained_aba(model, workspace, contacts, q.data(), v.data(), tau_moved.data(),
        settings, a_moved.data(), lambda_moved.data());
    for (int i = 0; i < nv; ++i) {
        da[i] = (a_moved[i] - a[i]) / eps;
    }
    tutorial::check(
        "tau_bar", tutorial::isclose(tutorial::dot(a_bar, da), tutorial::dot(tau_bar, dtau), 1e-4));
    // --8<-- [end:derivatives]

    // --8<-- [start:simd]
    const int robots = 256;
    articulus::BatchState<double> state(model, robots); // neutral configurations
    for (int robot = 0; robot < robots; ++robot) {
        for (int i = 0; i < nv; ++i) {
            state.v_of(robot)[i] = 0.1 * normal(rng);
            state.tau_of(robot)[i] = normal(rng);
        }
    }
    articulus::simd::Workspace<double> batch(model, robots, 0);
    std::vector<double> A(nv * robots), Lambda(m * robots); // robot-major
    const auto batch_result
        = articulus::simd::constrained_aba(model, batch, contacts, state.q.data(), state.v.data(),
            state.tau.data(), settings, A.data(), Lambda.data()); // one set for the batch
    tutorial::check("batch converged", batch_result.residual < 1e-8);

    std::vector<double> Lambda_given(m * robots), A_given(nv * robots);
    for (double& x : Lambda_given) {
        x = normal(rng);
    }
    const articulus::ContactForces<double> given { &contacts, Lambda_given.data() }; // robot-major
    articulus::simd::aba(
        model, batch, state.q.data(), state.v.data(), state.tau.data(), given, A_given.data());

    // robot 5's row is what the single-robot function returns
    articulus::constrained_aba(model, workspace, contacts, state.q_of(5), state.v_of(5),
        state.tau_of(5), settings, a.data(), lambda.data());
    tutorial::check("robot 5", tutorial::allclose(a, { A.begin() + 5 * nv, A.begin() + 6 * nv }));
    // --8<-- [end:simd]
    return tutorial::exit_code();
}
