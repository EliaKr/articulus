// Tutorial 12: different parameters for every robot of a batch. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/algorithm/derivative_workspace.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/parameter_regressor.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv(), nb = model.num_bodies(), robots = 64;
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    articulus::BatchState<double> state(model, robots);
    for (int robot = 0; robot < robots; ++robot) {
        articulus::random_configuration(model, rng, state.q_of(robot));
        for (int i = 0; i < nv; ++i) {
            state.v_of(robot)[i] = normal(rng);
            state.a_of(robot)[i] = normal(rng);
            state.tau_of(robot)[i] = normal(rng);
        }
    }
    // --8<-- [end:setup]

    // --8<-- [start:shared]
    // The same values for every robot: a new model
    const auto moon = model.with_gravity({ 0.0, 0.0, -1.62 });
    const auto geared = model.with_armature(std::vector<double>(nv, 0.01));
    // --8<-- [end:shared]

    // --8<-- [start:upload]
    articulus::simd::Workspace<double> workspace(model, robots, 0);

    // Every body's inertia, robot by robot: masses +-20%, the rest scaled with them
    std::vector<articulus::SpatialInertia<double>> inertias(robots * nb); // [robot * nb + body]
    std::vector<articulus::Vec3<double>> gravity(robots); // one vector per robot
    std::vector<double> damping(robots * nv); // [robot * nv + coordinate]
    for (int robot = 0; robot < robots; ++robot) {
        for (int body = 0; body < nb; ++body) {
            const double scale = 0.8 + 0.4 * uniform(rng);
            auto inertia = model.inertia()[body];
            inertia.mass *= scale;
            inertia.inertia_com = inertia.inertia_com * scale;
            inertias[robot * nb + body] = inertia;
        }
        gravity[robot] = { 0.0, 0.0, -9.0 - 1.5 * uniform(rng) };
        for (int i = 0; i < nv; ++i) {
            damping[robot * nv + i] = 0.1 * uniform(rng);
        }
    }
    workspace.upload_inertias(inertias);
    workspace.upload_gravity(gravity);
    workspace.upload_damping(damping);

    std::vector<double> A(nv * robots);
    articulus::simd::aba(model, workspace, state.q.data(), state.v.data(), state.tau.data(),
        A.data()); // every robot with its own values
    // --8<-- [end:upload]

    // --8<-- [start:check]
    // Robot 3 is the single-robot ABA of a model with robot 3's values
    const auto robot3
        = model.with_inertias({ inertias.begin() + 3 * nb, inertias.begin() + 4 * nb })
              .with_gravity(gravity[3])
              .with_damping({ damping.begin() + 3 * nv, damping.begin() + 4 * nv });
    articulus::Workspace<double> single(robot3);
    std::vector<double> a(nv);
    articulus::aba(robot3, single, state.q_of(3), state.v_of(3), state.tau_of(3), a.data());
    tutorial::check("robot 3", tutorial::allclose(a, { A.begin() + 3 * nv, A.begin() + 4 * nv }));
    // --8<-- [end:check]

    // --8<-- [start:reset]
    // Episodes end at different times: new values for some robots, the others keep theirs
    const std::vector<int> done = { 2, 7, 11 };
    workspace.upload_gravity(
        done, std::vector<articulus::Vec3<double>>(done.size(), { 0.0, 0.0, -9.81 }));

    workspace.clear_parameter_overrides(); // back to the model's values for every robot
    // --8<-- [end:reset]

    // --8<-- [start:derivatives]
    // The derivatives use each robot's values too
    workspace.upload_gravity(gravity);
    std::vector<double> dtau_dq(nv * nv * robots), dtau_dv(nv * nv * robots);
    articulus::simd::rnea_derivatives(model, workspace, state.q.data(), state.v.data(),
        state.a.data(), dtau_dq.data(), dtau_dv.data());

    const auto robot3_gravity = model.with_gravity(gravity[3]);
    articulus::Workspace<double> scalar(robot3_gravity);
    articulus::DerivativeWorkspace<double> derivatives(robot3_gravity);
    std::vector<double> dq3(nv * nv), dv3(nv * nv);
    articulus::rnea_derivatives(robot3_gravity, scalar, derivatives, state.q_of(3), state.v_of(3),
        state.a_of(3), dq3.data(), dv3.data());
    tutorial::check("derivatives of robot 3",
        tutorial::allclose(dq3, { dtau_dq.begin() + 3 * nv * nv, dtau_dq.begin() + 4 * nv * nv }));
    workspace.clear_parameter_overrides();
    // --8<-- [end:derivatives]

    // --8<-- [start:param_diff]
    // Differentiate with respect to model parameters (matrix-free JVP & VJP)
    std::vector<double> zero_v(robots * nv, 0.0), a_out(robots * nv), da(robots * nv);
    std::vector<double> dm(robots * nb, 0.0), d_eta(robots * nb * 6), dg(robots * 3),
        dd(robots * nv);
    for (int r = 0; r < robots; ++r) {
        for (int b = 1; b < nb; ++b) {
            dm[r * nb + b] = normal(rng);
        }
        for (int i = 0; i < nb * 6; ++i) {
            d_eta[r * nb * 6 + i] = normal(rng);
        }
        for (int i = 0; i < 3; ++i) {
            dg[r * 3 + i] = normal(rng);
        }
        for (int i = 0; i < nv; ++i) {
            dd[r * nv + i] = normal(rng);
        }
    }
    articulus::ParameterTangents<double> pt { };
    pt.mass = dm.data();
    pt.placements = d_eta.data();
    pt.gravity = dg.data();
    pt.damping = dd.data();
    articulus::simd::aba_jvp(model, workspace, state.q.data(), state.v.data(), state.tau.data(),
        zero_v.data(), zero_v.data(), zero_v.data(), pt, a_out.data(), da.data());

    std::vector<double> a_bar(robots * nv), q_bar(robots * nv), v_bar(robots * nv),
        tau_bar(robots * nv);
    for (double& x : a_bar) {
        x = normal(rng);
    }
    std::vector<double> m_bar(robots * nb), eta_bar(robots * nb * 6), g_bar(robots * 3),
        d_bar(robots * nv);
    articulus::ParameterCotangents<double> pc { };
    pc.mass = m_bar.data();
    pc.placements = eta_bar.data();
    pc.gravity = g_bar.data();
    pc.damping = d_bar.data();
    articulus::simd::aba_vjp(model, workspace, state.q.data(), state.v.data(), state.tau.data(),
        a_bar.data(), a_out.data(), tau_bar.data(), q_bar.data(), v_bar.data(), pc);

    double lhs = 0.0, rhs = 0.0;
    for (std::size_t i = 0; i < a_bar.size(); ++i) {
        lhs += a_bar[i] * da[i];
    }
    for (std::size_t i = 0; i < dm.size(); ++i) {
        rhs += m_bar[i] * dm[i];
    }
    for (std::size_t i = 0; i < d_eta.size(); ++i) {
        rhs += eta_bar[i] * d_eta[i];
    }
    for (std::size_t i = 0; i < dg.size(); ++i) {
        rhs += g_bar[i] * dg[i];
    }
    for (std::size_t i = 0; i < dd.size(); ++i) {
        rhs += d_bar[i] * dd[i];
    }
    tutorial::check("parameter JVP/VJP adjoint", std::abs(lhs - rhs) < 1e-9);

    // Dense RNEA inertial torque regressor Y (robots x nv x 10*nb) + gravity Jacobian (robots x nv
    // x 3)
    std::vector<double> Y(robots * nv * nb * 10), Jg(robots * nv * 3);
    articulus::ParameterRegressorOutputs<double> reg_out { };
    reg_out.inertial_params = Y.data();
    reg_out.gravity = Jg.data();
    articulus::simd::joint_torque_regressor(
        model, workspace, state.q.data(), state.v.data(), state.a.data(), reg_out);
    // --8<-- [end:param_diff]
    (void)moon;
    (void)geared;
    return tutorial::exit_code();
}
