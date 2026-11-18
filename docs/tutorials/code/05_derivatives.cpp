// Tutorial 5: analytical derivatives as dense matrices. Run from the repository root.
#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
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
    std::vector<double> q(nq), v(nv), a(nv), dq(nv);
    articulus::random_configuration(model, rng, q.data());
    for (int i = 0; i < nv; ++i) {
        v[i] = normal(rng);
        a[i] = normal(rng);
        dq[i] = normal(rng);
    }
    articulus::Workspace<double> workspace(model);

    // --8<-- [start:rnea]
    articulus::DerivativeWorkspace<double> derivatives(model); // scratch, reused like Workspace
    std::vector<double> dtau_dq(nv * nv), dtau_dv(nv * nv);   // row-major nv x nv
    articulus::rnea_derivatives(
        model, workspace, derivatives, q.data(), v.data(), a.data(), dtau_dq.data(), dtau_dv.data());
    // --8<-- [end:rnea]

    // --8<-- [start:check]
    // Perturb q along a tangent direction dq with integrate, never as q + eps * dq.
    const double eps = 1e-6;
    std::vector<double> q_moved(nq), tau(nv), tau_moved(nv);
    articulus::integrate(model, q.data(), dq.data(), eps, q_moved.data());
    articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
    articulus::rnea(model, workspace, q_moved.data(), v.data(), a.data(), tau_moved.data());
    double error = 0.0;
    for (int row = 0; row < nv; ++row) {
        double product = 0.0;
        for (int column = 0; column < nv; ++column) {
            product += dtau_dq[row * nv + column] * dq[column];
        }
        error = std::fmax(error, std::fabs((tau_moved[row] - tau[row]) / eps - product));
    }
    std::printf("dtau/dq matches a finite difference: %d\n", error < 1e-4);
    // --8<-- [end:check]

    // --8<-- [start:aba]
    std::vector<double> da_dq(nv * nv), da_dv(nv * nv), da_dtau(nv * nv), acceleration(nv);
    articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(), tau.data(),
        da_dq.data(), da_dv.data(), da_dtau.data(), acceleration.data()); // da/dtau = M^-1
    // --8<-- [end:aba]
    return error < 1e-4 ? 0 : 1;
}
