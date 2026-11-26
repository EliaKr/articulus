// Tutorial 7: many robots on the CPU with SIMD batches. Run from the repository root.
// --8<-- [start:setup]
#include "tutorial.hpp"

#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

int main()
{
    articulus::urdf::UrdfOptions options;
    options.free_floating_base = true;
    const auto model = articulus::urdf::load_file("assets/urdf/go2/go2.urdf", options);
    const int nv = model.nv();
    // --8<-- [end:setup]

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
    batch.upload_state(state); // copies q, v and a into the batch
    articulus::simd::rnea(model, batch); // tau for every robot
    articulus::simd::aba(model, batch); // reads that tau, writes a
    articulus::BatchState<double> result(model, robots);
    batch.download_accelerations(result); // copies a out of the batch
    tutorial::check("aba(rnea(a)) = a", tutorial::allclose(result.a, state.a));
    // --8<-- [end:batch]

    // --8<-- [start:resident]
    // The batch's own arrays, written and read in place: no upload, no download.
    double* q = batch.q_data(); // robot-major, like BatchState::q
    articulus::random_configuration(model, rng, q + 3 * model.nq()); // a new state for robot 3
    articulus::simd::rnea(model, batch);
    const double* tau = batch.tau_data(); // robot 3's torques start at tau + 3 * nv
    std::printf("robot 3: tau[6] = %.4f\n", tau[3 * nv + 6]);
    // --8<-- [end:resident]

    // --8<-- [start:view]
    // Arrays you already own: a BatchView reads and writes them in place.
    articulus::simd::Workspace<double> workspace(model, robots, 0);
    articulus::simd::BatchView<double> view(model, workspace, state); // state.q, .v, .a, .tau
    articulus::simd::rnea(model, view); // reads state.q, .v, .a and writes state.tau
    // --8<-- [end:view]

    // --8<-- [start:workspace]
    // Or no batch object at all: the Workspace overloads take robot-major pointers.
    std::vector<double> a(static_cast<std::size_t>(nv) * robots);
    articulus::simd::aba(
        model, workspace, state.q.data(), state.v.data(), state.tau.data(), a.data());
    tutorial::check("same accelerations", tutorial::allclose(a, state.a));
    // --8<-- [end:workspace]

    // --8<-- [start:derivatives]
    std::vector<double> M(static_cast<std::size_t>(nv) * nv * robots); // one nv x nv per robot
    articulus::simd::crba(model, workspace, state.q.data(), M.data());
    std::vector<double> tau_bar(nv * robots, 1.0), q_bar(nv * robots), v_bar(nv * robots),
        a_bar(nv * robots), tau_out(nv * robots);
    articulus::simd::rnea_vjp(model, workspace, state.q.data(), state.v.data(), state.a.data(),
        tau_bar.data(), tau_out.data(), q_bar.data(), v_bar.data(),
        a_bar.data()); // one cotangent per robot

    // robot 7's row is what the single-robot function returns
    articulus::Workspace<double> single(model);
    articulus::VjpWorkspace<double> vjp(model);
    std::vector<double> tau7(nv), q_bar7(nv), v_bar7(nv), a_bar7(nv);
    articulus::rnea_vjp(model, single, vjp, state.q_of(7), state.v_of(7), state.a_of(7),
        tau_bar.data() + 7 * nv, tau7.data(), q_bar7.data(), v_bar7.data(), a_bar7.data());
    tutorial::check(
        "robot 7", tutorial::allclose(q_bar7, { q_bar.begin() + 7 * nv, q_bar.begin() + 8 * nv }));
    // --8<-- [end:derivatives]

    // --8<-- [start:timing]
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    for (int repeat = 0; repeat < 100; ++repeat) {
        articulus::simd::aba(
            model, workspace, state.q.data(), state.v.data(), state.tau.data(), a.data());
    }
    const double batched = std::chrono::duration<double>(clock::now() - start).count() / 100;
    start = clock::now();
    for (int repeat = 0; repeat < 10; ++repeat) {
        for (int robot = 0; robot < robots; ++robot) {
            articulus::aba(model, single, state.q_of(robot), state.v_of(robot), state.tau_of(robot),
                a.data() + robot * nv);
        }
    }
    const double looped = std::chrono::duration<double>(clock::now() - start).count() / 10;
    std::printf("aba: %.3f us per robot batched, %.3f us in a C++ loop\n", 1e6 * batched / robots,
        1e6 * looped / robots);
    // --8<-- [end:timing]
    return tutorial::exit_code();
}
