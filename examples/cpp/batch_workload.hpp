// The workload shared by the SIMD and CUDA batch examples: N random states of one robot, and the
// scalar reference results for any single robot of the batch.
#pragma once

#include "common.hpp"

#include <random>

namespace articulus::examples
{

    // N random valid configurations with random velocities and accelerations, in the batch layout
    // (coordinate-major, robot fastest: q[coordinate * N + robot]).
    inline BatchState<double> random_states(const Model<double>& model, int robots, unsigned seed)
    {
        BatchState<double> state(model, robots);
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        Vec q(model.nq());
        for (int robot = 0; robot < robots; ++robot) {
            random_configuration(model, rng, q.data());
            for (int c = 0; c < model.nq(); ++c) {
                state.q_at(c)[robot] = q[c];
            }
            for (int c = 0; c < model.nv(); ++c) {
                state.v_at(c)[robot] = uniform(rng);
                state.a_at(c)[robot] = uniform(rng);
            }
        }
        return state;
    }

    // What the scalar algorithms give for one robot of the batch.
    struct Reference
    {
        Vec tau, M, J; // torques (nv), mass matrix (nv x nv, row-major), frame Jacobian (6 x nv,
                       // column-major)
    };

    inline Reference scalar_reference(const Model<double>& model, Workspace<double>& workspace,
        const BatchState<double>& state, int robot, int frame)
    {
        const int nq = model.nq(), nv = model.nv();
        Vec q(nq), v(nv), a(nv);
        for (int c = 0; c < nq; ++c) {
            q[c] = state.q_at(c)[robot];
        }
        for (int c = 0; c < nv; ++c) {
            v[c] = state.v_at(c)[robot];
            a[c] = state.a_at(c)[robot];
        }
        Reference reference { Vec(nv), Vec(nv * nv), Vec(6 * nv) };
        rnea(model, workspace, q.data(), v.data(), a.data(), reference.tau.data());
        crba(model, workspace, q.data(), reference.M.data());
        frame_jacobian(model, workspace, q.data(), frame, reference.J.data());
        return reference;
    }

    // Largest absolute difference between what the batch computed for `robot` and the scalar
    // reference. Batch outputs: tau[c * N + r]; mass matrix M[(i * nv + j) * N + r]; Jacobian J[(6
    // * col + row) * N + r].
    inline double worst_error(const Reference& reference, const Vec& tau, const Vec& M,
        const Vec& J, int robots, int robot)
    {
        double worst = 0;
        for (std::size_t i = 0; i < reference.tau.size(); ++i) {
            worst = std::max(worst, std::abs(tau[i * robots + robot] - reference.tau[i]));
        }
        for (std::size_t i = 0; i < reference.M.size(); ++i) {
            worst = std::max(worst, std::abs(M[i * robots + robot] - reference.M[i]));
        }
        for (std::size_t i = 0; i < reference.J.size(); ++i) {
            worst = std::max(worst, std::abs(J[i * robots + robot] - reference.J[i]));
        }
        return worst;
    }

    // Average wall time of `work()` in microseconds over `repetitions` runs (after one warm-up
    // run).
    template <class Function> double microseconds(int repetitions, Function&& work)
    {
        work();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repetitions; ++i) {
            work();
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                   .count()
            / repetitions;
    }

} // namespace articulus::examples
