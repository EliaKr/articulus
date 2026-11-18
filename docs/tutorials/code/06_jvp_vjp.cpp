// Tutorial 6: JVPs and VJPs, derivatives without the matrices. Run from the repository root.
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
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
    std::vector<double> q(nq), v(nv), a(nv), dq(nv), dv(nv), da(nv), tau_bar(nv);
    articulus::random_configuration(model, rng, q.data());
    for (int i = 0; i < nv; ++i) {
        v[i] = normal(rng);
        a[i] = normal(rng);
        dq[i] = normal(rng);
        dv[i] = normal(rng);
        da[i] = normal(rng);
        tau_bar[i] = normal(rng);
    }
    articulus::Workspace<double> workspace(model);

    // --8<-- [start:jvp]
    articulus::JvpWorkspace<double> jvp(model);
    std::vector<double> tau(nv), dtau(nv);
    articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(), dv.data(),
        da.data(), tau.data(), dtau.data()); // tau and its change along (dq, dv, da)
    // --8<-- [end:jvp]

    // --8<-- [start:vjp]
    articulus::VjpWorkspace<double> vjp(model);
    std::vector<double> q_bar(nv), v_bar(nv), a_bar(nv);
    articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar.data(),
        tau.data(), q_bar.data(), v_bar.data(), a_bar.data()); // dL/dq, dL/dv, dL/da
    // --8<-- [end:vjp]

    // --8<-- [start:adjoint]
    double lhs = 0.0, rhs = 0.0; // tau_bar . dtau = q_bar . dq + v_bar . dv + a_bar . da
    for (int i = 0; i < nv; ++i) {
        lhs += tau_bar[i] * dtau[i];
        rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + a_bar[i] * da[i];
    }
    // --8<-- [end:adjoint]
    std::printf("adjoint identity: %d\n", std::fabs(lhs - rhs) < 1e-9 * std::fabs(lhs));

    // --8<-- [start:gradient]
    // L = 1/2 |aba(q, v, tau) - a_target|^2: seed aba_vjp with a_bar = a - a_target.
    std::vector<double> acceleration(nv), seed(nv), dL_dtau(nv), dL_dq(nv), dL_dv(nv);
    articulus::aba(model, workspace, q.data(), v.data(), tau.data(), acceleration.data());
    for (int i = 0; i < nv; ++i) {
        seed[i] = acceleration[i] - a[i]; // a_target = a
    }
    articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), seed.data(),
        acceleration.data(), dL_dtau.data(), dL_dq.data(), dL_dv.data());
    // --8<-- [end:gradient]
    return std::fabs(lhs - rhs) < 1e-9 * std::fabs(lhs) ? 0 : 1;
}
