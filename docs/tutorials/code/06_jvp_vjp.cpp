// Tutorial 6: JVPs and VJPs, derivatives without the matrices. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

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
    const auto random_vector = [&] {
        std::vector<double> x(nv);
        for (double& value : x) {
            value = normal(rng);
        }
        return x;
    };
    std::vector<double> q(nq);
    articulus::random_configuration(model, rng, q.data());
    const std::vector<double> v = random_vector(), a = random_vector();
    articulus::Workspace<double> workspace(model);
    articulus::DerivativeWorkspace<double> derivatives(model);
    std::vector<double> dtau_dq(nv * nv), dtau_dv(nv * nv), M(nv * nv); // dense, for the checks
    articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
        dtau_dq.data(), dtau_dv.data());
    articulus::crba(model, workspace, q.data(), M.data());
    // --8<-- [end:setup]

    // --8<-- [start:jvp]
    const std::vector<double> dq = random_vector(), dv = random_vector(), da = random_vector();
    articulus::JvpWorkspace<double> jvp(model);
    std::vector<double> tau(nv), dtau(nv);
    articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(), dv.data(),
        da.data(), tau.data(), dtau.data()); // tau and its change along (dq, dv, da)

    std::vector<double> dense = tutorial::times(dtau_dq, dq); // the same with the matrices
    const std::vector<double> part_v = tutorial::times(dtau_dv, dv),
                              part_a = tutorial::times(M, da);
    for (int i = 0; i < nv; ++i) {
        dense[i] += part_v[i] + part_a[i];
    }
    tutorial::check("dtau", tutorial::allclose(dtau, dense));
    // --8<-- [end:jvp]

    // --8<-- [start:vjp]
    const std::vector<double> tau_bar = random_vector(); // a cotangent on tau (dL/dtau)
    articulus::VjpWorkspace<double> vjp(model);
    std::vector<double> q_bar(nv), v_bar(nv), a_bar(nv);
    articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar.data(),
        tau.data(), q_bar.data(), v_bar.data(), a_bar.data());
    tutorial::check(
        "q_bar", tutorial::allclose(q_bar, tutorial::transpose_times(dtau_dq, tau_bar))); // dL/dq
    tutorial::check(
        "v_bar", tutorial::allclose(v_bar, tutorial::transpose_times(dtau_dv, tau_bar))); // dL/dv
    tutorial::check(
        "a_bar", tutorial::allclose(a_bar, tutorial::times(M, tau_bar))); // dL/da (M is symmetric)
    // --8<-- [end:vjp]

    // --8<-- [start:adjoint]
    // The JVP and the VJP are each other's transpose: tau_bar . dtau = q_bar . dq + v_bar . dv +
    // a_bar . da
    const double lhs = tutorial::dot(tau_bar, dtau);
    const double rhs
        = tutorial::dot(q_bar, dq) + tutorial::dot(v_bar, dv) + tutorial::dot(a_bar, da);
    tutorial::check("adjoint identity", tutorial::isclose(lhs, rhs));
    // --8<-- [end:adjoint]

    // --8<-- [start:gradient]
    // L = 1/2 |aba(q, v, tau) - a_target|^2: seed aba_vjp with a_bar = dL/da = a - a_target.
    const std::vector<double> a_target = random_vector(), torques = random_vector();
    std::vector<double> acceleration(nv), seed(nv), dL_dtau(nv), dL_dq(nv), dL_dv(nv);
    articulus::aba(model, workspace, q.data(), v.data(), torques.data(), acceleration.data());
    for (int i = 0; i < nv; ++i) {
        seed[i] = acceleration[i] - a_target[i];
    }
    articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), torques.data(), seed.data(),
        acceleration.data(), dL_dtau.data(), dL_dq.data(), dL_dv.data());

    const auto loss = [&](const std::vector<double>& q_, const std::vector<double>& v_,
                          const std::vector<double>& tau_) {
        std::vector<double> acc(nv);
        articulus::aba(model, workspace, q_.data(), v_.data(), tau_.data(), acc.data());
        double sum = 0.0;
        for (int i = 0; i < nv; ++i) {
            sum += 0.5 * (acc[i] - a_target[i]) * (acc[i] - a_target[i]);
        }
        return sum;
    };
    // A finite difference along (eq, ev, etau) against the gradient's dot product with it
    const double eps = 1e-6;
    const std::vector<double> eq = random_vector(), ev = random_vector(), etau = random_vector();
    std::vector<double> q_moved(nq), v_moved(nv), tau_moved(nv);
    articulus::integrate(model, q.data(), eq.data(), eps, q_moved.data());
    for (int i = 0; i < nv; ++i) {
        v_moved[i] = v[i] + eps * ev[i];
        tau_moved[i] = torques[i] + eps * etau[i];
    }
    const double fd = (loss(q_moved, v_moved, tau_moved) - loss(q, v, torques)) / eps;
    const double predicted
        = tutorial::dot(dL_dq, eq) + tutorial::dot(dL_dv, ev) + tutorial::dot(dL_dtau, etau);
    tutorial::check("gradient", tutorial::isclose(fd, predicted, 1e-4));
    // --8<-- [end:gradient]
    return tutorial::exit_code();
}
