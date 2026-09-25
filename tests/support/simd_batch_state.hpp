#pragma once

#include <articulus/articulus.hpp>

#include <cstddef>
#include <random>
#include <vector>

namespace articulus_test
{

    // Random states of `batch_size` robots, both per robot (scalar reference) and packed in the
    // SIMD batch layout (coordinate-major, robot-fastest).
    template <class T> struct SimdBatchState
    {
        int batch_size { };
        std::vector<std::vector<T>> q, v, a;
        std::vector<T> packed_q, packed_v, packed_a;

        SimdBatchState(const articulus::Model<T>& model, int batch, unsigned seed) :
            batch_size(batch),
            packed_q(static_cast<std::size_t>(model.nq()) * batch),
            packed_v(static_cast<std::size_t>(model.nv()) * batch),
            packed_a(packed_v.size())
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            for (int robot = 0; robot < batch; ++robot) {
                q.emplace_back(static_cast<std::size_t>(model.nq()));
                v.emplace_back(static_cast<std::size_t>(model.nv()));
                a.emplace_back(static_cast<std::size_t>(model.nv()));
                articulus::random_configuration(model, rng, q.back().data());
                for (int i = 0; i < model.nv(); ++i) {
                    v.back()[static_cast<std::size_t>(i)] = static_cast<T>(u(rng));
                    a.back()[static_cast<std::size_t>(i)] = static_cast<T>(u(rng));
                }
                for (int i = 0; i < model.nq(); ++i) {
                    packed_q[static_cast<std::size_t>(i) * batch + robot]
                        = q.back()[static_cast<std::size_t>(i)];
                }
                for (int i = 0; i < model.nv(); ++i) {
                    packed_v[static_cast<std::size_t>(i) * batch + robot]
                        = v.back()[static_cast<std::size_t>(i)];
                    packed_a[static_cast<std::size_t>(i) * batch + robot]
                        = a.back()[static_cast<std::size_t>(i)];
                }
            }
        }
    };

} // namespace articulus_test
