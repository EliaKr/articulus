#pragma once

// Backend-agnostic scalar oracles and model-sweep helpers shared by SIMD and CUDA parity tests.

#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include "assertions.hpp"
#include "random_tree_model.hpp"

namespace articulus_test::parity
{

    // Sweeps fixed/floating random trees with and without mimic constraints.
    template <class Callback>
    void for_each_random_tree(const std::string& prefix, Callback&& callback)
    {
        for (const bool floating : { false, true }) {
            for (unsigned seed = 1; seed <= 4; ++seed) {
                const auto tree
                    = random_tree::make_random_tree(50 * seed + (floating ? 3 : 0), floating, 8);
                for (const bool constrained : { false, true }) {
                    const articulus::Model<double> model
                        = random_tree::build_random(tree, constrained);
                    const std::string name = prefix + (floating ? " floating " : " fixed ")
                        + (constrained ? "mimic " : "free ") + std::to_string(seed);
                    callback(model, seed, name);
                }
            }
        }
    }

    // Scalar oracle for batched center-of-mass position, velocity, acceleration, Jacobian, and
    // Jacobian time derivative (all stored robot-major).
    template <class T> struct ComForwardOracle
    {
        int batch_size { 0 };
        int nv { 0 };
        std::vector<articulus::Vec3<T>> com, vcom, acom;
        std::vector<T> jacobian, derivative;

        ComForwardOracle(const articulus::Model<T>& model, const std::vector<std::vector<T>>& q,
            const std::vector<std::vector<T>>& v, const std::vector<std::vector<T>>& a) :
            batch_size(static_cast<int>(q.size())),
            nv(model.nv()),
            com(static_cast<std::size_t>(batch_size)),
            vcom(static_cast<std::size_t>(batch_size)),
            acom(static_cast<std::size_t>(batch_size)),
            jacobian(static_cast<std::size_t>(batch_size) * 3 * nv),
            derivative(static_cast<std::size_t>(batch_size) * 3 * nv)
        {
            articulus::Workspace<T> scalar(model);
            const std::size_t stride = static_cast<std::size_t>(3) * nv;
            for (int robot = 0; robot < batch_size; ++robot) {
                const auto r = static_cast<std::size_t>(robot);
                articulus::center_of_mass(model, scalar, q[r].data(), v[r].data(), a[r].data(),
                    &com[r], &vcom[r], &acom[r]);
                articulus::center_of_mass_jacobian(
                    model, scalar, q[r].data(), jacobian.data() + r * stride);
                articulus::center_of_mass_jacobian_time_derivative(
                    model, scalar, q[r].data(), v[r].data(), derivative.data() + r * stride);
            }
        }

        void verify_jacobians(const std::vector<T>& actual_j, const std::vector<T>& actual_dj,
            T tolerance, const std::string& name) const
        {
            const std::size_t stride = static_cast<std::size_t>(3) * nv;
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::string label = name + " robot " + std::to_string(robot);
                for (std::size_t entry = 0; entry < stride; ++entry) {
                    const std::size_t at = static_cast<std::size_t>(robot) * stride + entry;
                    expect_near(actual_j[at], jacobian[at], tolerance, label + " COM Jacobian");
                    expect_near(actual_dj[at], derivative[at], tolerance,
                        label + " COM Jacobian derivative");
                }
            }
        }
    };

    // Scalar oracle for batched center_of_mass_vjp given packed robot-major q and com_bar.
    template <class T>
    std::vector<T> com_vjp_oracle(const articulus::Model<T>& model, const std::vector<T>& packed_q,
        const std::vector<T>& com_bar, int batch_size)
    {
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> expected(nv * static_cast<std::size_t>(batch_size));
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            const auto r = static_cast<std::size_t>(robot);
            articulus::center_of_mass_vjp(model, scalar, packed_q.data() + r * nq,
                com_bar.data() + r * 3, expected.data() + r * nv);
        }
        return expected;
    }

} // namespace articulus_test::parity
