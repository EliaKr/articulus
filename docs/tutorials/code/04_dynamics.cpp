// Tutorial 4: dynamics. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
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
    std::vector<double> q(nq), v(nv), a(nv);
    articulus::random_configuration(model, rng, q.data());
    for (int i = 0; i < nv; ++i) {
        v[i] = normal(rng);
        a[i] = normal(rng);
    }
    // --8<-- [end:setup]

    // --8<-- [start:rnea_aba]
    articulus::Workspace<double> workspace(model);
    std::vector<double> tau(nv), a2(nv);
    articulus::rnea(
        model, workspace, q.data(), v.data(), a.data(), tau.data()); // the forces that produce a
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(),
        a2.data()); // the accelerations tau produces
    tutorial::check("aba(rnea(a)) = a", tutorial::allclose(a2, a));
    // --8<-- [end:rnea_aba]

    // --8<-- [start:terms]
    std::vector<double> M(nv * nv), Minv(nv * nv), h(nv), g(nv); // matrices row-major
    articulus::crba(model, workspace, q.data(), M.data()); // (nv, nv) mass matrix
    articulus::nonlinear_effects(
        model, workspace, q.data(), v.data(), h.data()); // C(q, v) v + g(q)
    articulus::generalized_gravity(model, workspace, q.data(), g.data()); // g(q)
    std::vector<double> Ma_h = tutorial::times(M, a);
    for (int i = 0; i < nv; ++i) {
        Ma_h[i] += h[i];
    }
    tutorial::check("tau = M a + h", tutorial::allclose(Ma_h, tau));
    articulus::inverse_mass_matrix(
        model, workspace, q.data(), Minv.data()); // from the ABA recursion
    std::vector<double> identity(nv * nv, 0.0);
    for (int i = 0; i < nv; ++i) {
        identity[i * nv + i] = 1.0;
    }
    tutorial::check(
        "Minv M = I", tutorial::allclose(tutorial::matmul(Minv, M), identity, 1e-5, 1e-8));
    // --8<-- [end:terms]

    // --8<-- [start:external]
    std::vector<articulus::SpatialForce<double>> forces(model.num_bodies()); // zero wrenches
    const int base = model.body_index("base");
    forces[base].force.z = 50.0; // 50 N along the base's z axis
    std::vector<double> a_pushed(nv), J_base(6 * nv);
    articulus::aba(
        model, workspace, q.data(), v.data(), tau.data(), forces.data(), a_pushed.data());

    // M a + h = tau + J_base^T F, with the base's Jacobian in its own frame (LOCAL)
    articulus::body_jacobian(
        model, workspace, q.data(), base, J_base.data(), articulus::ReferenceFrame::Local);
    const std::vector<double> F = { 0.0, 0.0, 0.0, 0.0, 0.0, 50.0 }; // (torque, force)
    std::vector<double> lhs = tutorial::times(M, a_pushed);
    std::vector<double> rhs = tutorial::times(J_base, F); // a column-major J is J^T row-major
    for (int i = 0; i < nv; ++i) {
        lhs[i] += h[i];
        rhs[i] += tau[i];
    }
    tutorial::check("M a + h = tau + J^T F", tutorial::allclose(lhs, rhs));
    // --8<-- [end:external]

    // --8<-- [start:simulate]
    articulus::neutral(model, q.data());
    std::fill(v.begin(), v.end(), 0.0);
    std::fill(tau.begin(), tau.end(), 0.0);
    const double dt = 1e-3;
    for (int step = 0; step < 1000; ++step) { // one second of free fall
        articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
        for (int i = 0; i < nv; ++i) {
            v[i] += dt * a[i]; // semi-implicit Euler: velocity first,
        }
        articulus::integrate(model, q.data(), v.data(), dt, q.data()); // then the configuration
    }
    std::printf("base height after 1 s: %.3f\n", q[6]); // about -4.9 m
    // --8<-- [end:simulate]
    return tutorial::exit_code();
}
