// Tutorial 7: many robots on the CPU with SIMD batches. Run from the repository root.
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv();

    // --8<-- [start:state]
    const int robots = 1024;
    articulus::BatchState<double> state(model, robots); // robot-major: q[robot * nq + i]
    std::mt19937_64 rng(0);
    std::normal_distribution<double> normal;
    for (int robot = 0; robot < robots; ++robot) {
        articulus::random_configuration(model, rng, state.q_of(robot));
        for (int i = 0; i < nv; ++i) {
            state.v_of(robot)[i] = normal(rng);
            state.a_of(robot)[i] = normal(rng);
        }
    }
    // --8<-- [end:state]

    // --8<-- [start:batch]
    articulus::simd::Batch<double> batch(model, robots, 0); // 0 threads: one per physical core
    batch.upload_state(state);                              // a host copy
    articulus::simd::rnea(model, batch);                    // tau for every robot
    articulus::simd::aba(model, batch);                     // reads that tau, writes a
    articulus::BatchState<double> result(model, robots);
    batch.download_accelerations(result);
    // --8<-- [end:batch]

    double error = 0.0;
    for (int robot = 0; robot < robots; ++robot) {
        for (int i = 0; i < nv; ++i) {
            error = std::fmax(error, std::fabs(result.a_of(robot)[i] - state.a_of(robot)[i]));
        }
    }
    std::printf("aba(rnea(a)) = a for every robot: %d\n", error < 1e-8);

    // --8<-- [start:view]
    // Arrays you already own: no copy at all, the workspace works on them in place.
    articulus::simd::Workspace<double> workspace(model, robots, 0);
    std::vector<double> M(static_cast<std::size_t>(nv) * nv * robots); // one nv x nv per robot
    articulus::simd::crba(model, workspace, state.q.data(), M.data());
    std::vector<double> tau(nv * robots), tau_bar(nv * robots, 1.0), q_bar(nv * robots),
        v_bar(nv * robots), a_bar(nv * robots);
    articulus::simd::rnea_vjp(model, workspace, state.q.data(), state.v.data(), state.a.data(),
        tau_bar.data(), tau.data(), q_bar.data(), v_bar.data(), a_bar.data());
    // --8<-- [end:view]
    return error < 1e-8 ? 0 : 1;
}
