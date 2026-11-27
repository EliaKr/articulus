// Tutorial 5: analytical derivatives as dense matrices. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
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
    // --8<-- [end:setup]

    // --8<-- [start:rnea]
    articulus::DerivativeWorkspace<double> derivatives(model); // scratch, reused like Workspace
    std::vector<double> dtau_dq(nv * nv), dtau_dv(nv * nv); // row-major nv x nv; dtau/da is crba(q)
    articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
        dtau_dq.data(), dtau_dv.data());
    // --8<-- [end:rnea]

    // --8<-- [start:check]
    // A derivative in q is along a tangent direction dq (nv entries), not along q's own entries:
    // perturb with integrate, never with q + eps * dq.
    const double eps = 1e-6;
    std::vector<double> q_moved(nq), tau(nv), tau_moved(nv);
    articulus::integrate(model, q.data(), dq.data(), eps, q_moved.data());
    articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
    articulus::rnea(model, workspace, q_moved.data(), v.data(), a.data(), tau_moved.data());
    std::vector<double> fd(nv);
    for (int i = 0; i < nv; ++i) {
        fd[i] = (tau_moved[i] - tau[i]) / eps;
    }
    tutorial::check("dtau/dq dq", tutorial::allclose(fd, tutorial::times(dtau_dq, dq), 1e-5, 1e-4));
    // --8<-- [end:check]

    // --8<-- [start:aba]
    std::vector<double> da_dq(nv * nv), da_dv(nv * nv), da_dtau(nv * nv), acceleration(nv);
    articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(), tau.data(),
        da_dq.data(), da_dv.data(), da_dtau.data(), acceleration.data());
    std::vector<double> Minv(nv * nv);
    articulus::inverse_mass_matrix(model, workspace, q.data(), Minv.data());
    tutorial::check("da/dtau = M^-1", tutorial::allclose(da_dtau, Minv));
    // --8<-- [end:aba]

    // --8<-- [start:external]
    // External forces enter linearly: dtau/dF_B = -J_B^T and da/dF_B = M^-1 J_B^T (J_B in LOCAL).
    const int base = model.body_index("base");
    std::vector<double> J_base(6 * nv); // column-major 6 x nv, so J_base^T row-major nv x 6
    articulus::body_jacobian(
        model, workspace, q.data(), base, J_base.data(), articulus::ReferenceFrame::Local);
    std::vector<double> dF(6);
    for (double& x : dF) {
        x = normal(rng);
    }
    const std::vector<double> da_expected = tutorial::times(da_dtau, tutorial::times(J_base, dF));

    // The JVP takes a tangent of the external forces: the change of a along dF, with no matrix
    articulus::JvpWorkspace<double> jvp(model);
    std::vector<articulus::SpatialForce<double>> forces(model.num_bodies()),
        force_tangents(model.num_bodies());
    force_tangents[base] = { { dF[0], dF[1], dF[2] }, { dF[3], dF[4], dF[5] } }; // (torque, force)
    const std::vector<double> zero(nv, 0.0);
    std::vector<double> a_out(nv), da(nv);
    articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), zero.data(),
        zero.data(), zero.data(), forces.data(), force_tangents.data(), a_out.data(), da.data());
    tutorial::check("da/dF dF", tutorial::allclose(da, da_expected));
    // --8<-- [end:external]

    // --8<-- [start:linearize]
    // Linearize one semi-implicit Euler step x+ = f(x, u), with x = (q, v) and u = tau:
    //   v+ = v + dt a(q, v, tau),   q+ = integrate(q, v+, dt)
    const double dt = 0.01;
    std::vector<double> v_next(nv), Dq(nv * nv), Dv(nv * nv);
    for (int i = 0; i < nv; ++i) {
        v_next[i] = v[i] + dt * acceleration[i];
    }
    // d q+/d q and d q+/d v+ (tangent layout)
    articulus::integrate_derivatives(model, q.data(), v_next.data(), dt, Dq.data(), Dv.data());
    std::vector<double> Fq(nv * nv), Fv(nv * nv), Fu(nv * nv); // d v+/d (q, v, tau)
    for (int k = 0; k < nv * nv; ++k) {
        Fq[k] = dt * da_dq[k];
        Fv[k] = dt * da_dv[k] + (k % (nv + 1) == 0 ? 1.0 : 0.0); // I + dt da/dv
        Fu[k] = dt * da_dtau[k];
    }
    const auto DvFq = tutorial::matmul(Dv, Fq), DvFv = tutorial::matmul(Dv, Fv),
               DvFu = tutorial::matmul(Dv, Fu);
    // A = [[Dq + Dv Fq, Dv Fv], [Fq, Fv]], (36, 36); B = [[Dv Fu], [Fu]], (36, 18); row-major
    const int n = 2 * nv;
    std::vector<double> A(n * n), B(n * nv);
    for (int i = 0; i < nv; ++i) {
        for (int j = 0; j < nv; ++j) {
            const int k = i * nv + j;
            A[i * n + j] = Dq[k] + DvFq[k];
            A[i * n + nv + j] = DvFv[k];
            A[(nv + i) * n + j] = Fq[k];
            A[(nv + i) * n + nv + j] = Fv[k];
            B[i * nv + j] = DvFu[k];
            B[(nv + i) * nv + j] = Fu[k];
        }
    }
    // --8<-- [end:linearize]

    // (not shown) check A and B against a finite difference along a random direction
    const auto step
        = [&](const std::vector<double>& q0, const std::vector<double>& v0,
              const std::vector<double>& tau0, std::vector<double>& q1, std::vector<double>& v1) {
              std::vector<double> acc(nv);
              articulus::aba(model, workspace, q0.data(), v0.data(), tau0.data(), acc.data());
              for (int i = 0; i < nv; ++i) {
                  v1[i] = v0[i] + dt * acc[i];
              }
              articulus::integrate(model, q0.data(), v1.data(), dt, q1.data());
          };
    std::vector<double> dx(n), du(nv), q_eps(nq), v_eps(nv), tau_eps(nv);
    for (double& x : dx) {
        x = normal(rng);
    }
    for (double& x : du) {
        x = normal(rng);
    }
    articulus::integrate(model, q.data(), dx.data(), eps, q_eps.data());
    for (int i = 0; i < nv; ++i) {
        v_eps[i] = v[i] + eps * dx[nv + i];
        tau_eps[i] = tau[i] + eps * du[i];
    }
    std::vector<double> q0(nq), v0(nv), q1(nq), v1(nv), fd_step(n);
    step(q, v, tau, q0, v0);
    step(q_eps, v_eps, tau_eps, q1, v1);
    articulus::difference(model, q0.data(), q1.data(), fd_step.data());
    for (int i = 0; i < nv; ++i) {
        fd_step[i] /= eps;
        fd_step[nv + i] = (v1[i] - v0[i]) / eps;
    }
    std::vector<double> linear = tutorial::times(A, dx);
    const std::vector<double> Bdu = tutorial::times(B, du);
    for (int i = 0; i < n; ++i) {
        linear[i] += Bdu[i];
    }
    tutorial::check("A dx + B du", tutorial::allclose(fd_step, linear, 1e-5, 1e-4));
    return tutorial::exit_code();
}
