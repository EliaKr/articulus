#pragma once

#include <articulus/articulus.hpp>

#include <cstddef>
#include <random>
#include <vector>

namespace articulus_test
{

    // Random states of `batch_size` robots, per robot (scalar reference) and in a BatchState
    // ready for `Batch::upload_state`.
    template <class T> struct CudaBatchState
    {
        std::vector<std::vector<T>> q, v, a;
        articulus::BatchState<T> state;

        CudaBatchState(const articulus::Model<T>& model, int batch_size, unsigned seed) :
            state(model, batch_size)
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            for (int robot = 0; robot < batch_size; ++robot) {
                q.emplace_back(static_cast<std::size_t>(model.nq()));
                v.emplace_back(static_cast<std::size_t>(model.nv()));
                a.emplace_back(static_cast<std::size_t>(model.nv()));
                articulus::random_configuration(model, rng, q.back().data());
                for (int i = 0; i < model.nq(); ++i) {
                    state.q_of(robot)[i] = q.back()[static_cast<std::size_t>(i)];
                }
                for (int i = 0; i < model.nv(); ++i) {
                    v.back()[static_cast<std::size_t>(i)] = static_cast<T>(u(rng));
                    a.back()[static_cast<std::size_t>(i)] = static_cast<T>(u(rng));
                    state.v_of(robot)[i] = v.back()[static_cast<std::size_t>(i)];
                    state.a_of(robot)[i] = a.back()[static_cast<std::size_t>(i)];
                }
            }
        }
    };

} // namespace articulus_test
