// Tutorial 4: dynamics. Run from the repository root.
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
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

    // --8<-- [start:rnea_aba]
    articulus::Workspace<double> workspace(model);
    std::vector<double> tau(nv), a2(nv);
    articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data()); // inverse dynamics
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a2.data()); // forward dynamics
    // --8<-- [end:rnea_aba]

    // --8<-- [start:terms]
    std::vector<double> M(nv * nv), Minv(nv * nv), h(nv), g(nv); // matrices row-major
    articulus::crba(model, workspace, q.data(), M.data());
    articulus::nonlinear_effects(model, workspace, q.data(), v.data(), h.data()); // C v + g
    articulus::generalized_gravity(model, workspace, q.data(), g.data());
    articulus::inverse_mass_matrix(model, workspace, q.data(), Minv.data());
    // --8<-- [end:terms]

    double error = 0.0;
    for (int row = 0; row < nv; ++row) {
        double Ma = h[row];
        for (int column = 0; column < nv; ++column) {
            Ma += M[row * nv + column] * a[column];
        }
        error = std::fmax(error, std::fabs(Ma - tau[row]) + std::fabs(a2[row] - a[row]));
    }
    std::printf("tau = M a + h and aba(rnea(a)) = a: %d\n", error < 1e-8);

    // --8<-- [start:external]
    std::vector<articulus::SpatialForce<double>> forces(model.num_bodies()); // zero wrenches
    forces[model.body_index("base")].force.z = 50.0; // 50 N along the base's z axis
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), forces.data(), a2.data());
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
    return error < 1e-8 ? 0 : 1;
}
