#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_rnea
{

    void test_one_link_rnea()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            2.0, { 1.0, 0.0, 0.0 }, articulus::Mat3<T>::identity());
        model.add_body("link", 0, articulus::JointModel<T>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.0 } }, inertia);
        articulus::Workspace<T> workspace(model);

        const T q[] = { 0.0 };
        const T v[] = { 0.0 };
        const T a[] = { 0.0 };
        T tau[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a, tau);

        // The joint origin and COM together place the COM one metre along +X,
        // so gravity produces a +Y torque and the required actuator torque is
        // -Y.
        expect_near(tau[0], -19.62, 1e-10, "one-link gravity torque");

        const articulus::SpatialForce<T> external_forces[] = {
            { { 0.0, 0.0, 0.0 }, { 0.0, 0.0, 0.0 } },
            { { 0.0, 3.0, 0.0 }, { 0.0, 0.0, 0.0 } },
        };
        T tau_with_external_force[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a, external_forces, tau_with_external_force);
        expect_near(
            tau_with_external_force[0], -22.62, 1e-10, "one-link external torque contribution");

        T tau_with_null_external_forces[] = { 0.0 };
        articulus::rnea(model, workspace, q, v, a,
            static_cast<const articulus::SpatialForce<T>*>(nullptr), tau_with_null_external_forces);
        expect_near(
            tau_with_null_external_forces[0], tau[0], 1e-10, "null external forces change RNEA");
    }

    // On a random scalar chain: RNEA's static torque is the gravity gradient of the potential
    // energy, and its acceleration columns form a symmetric mass matrix that RNEA applies.
    void test_scalar_chain_rnea_identities()
    {
        using T = double;
        articulus::Model<T> chain = make_scalar_chain();
        std::vector<T> q(chain.nq());
        std::vector<T> v(chain.nv());
        std::vector<T> a(chain.nv());
        Random random(0x5f28d3e1ULL);
        for (int i = 0; i < chain.nq(); ++i) {
            q[i] = random.uniform(-2.0, 2.0);
            v[i] = random.uniform(-1.0, 1.0);
            a[i] = random.uniform(-1.0, 1.0);
        }

        articulus::Workspace<T> workspace(chain);
        chain = chain.with_gravity({ 0.7, -3.2, -9.1 });
        std::vector<T> tau(chain.nv());
        std::fill(v.begin(), v.end(), 0.0);
        std::fill(a.begin(), a.end(), 0.0);
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
        const T energy_epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int coordinate = 0; coordinate < chain.nq(); ++coordinate) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[coordinate] += energy_epsilon;
            q_minus[coordinate] -= energy_epsilon;
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            const T derivative = (potential_energy(chain, plus_workspace, q_plus)
                                     - potential_energy(chain, minus_workspace, q_minus))
                / (2.0 * energy_epsilon);
            expect_near(tau[coordinate], derivative, 3e-6, "RNEA gravity gradient");
        }

        chain = chain.with_gravity({ 0.0, 0.0, 0.0 });
        std::vector<std::vector<T>> mass_matrix(
            chain.nv(), std::vector<T>(static_cast<std::size_t>(chain.nv())));
        for (int column = 0; column < chain.nv(); ++column) {
            std::fill(a.begin(), a.end(), 0.0);
            a[column] = 1.0;
            articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
            for (int row = 0; row < chain.nv(); ++row) {
                mass_matrix[row][column] = tau[row];
            }
        }
        for (int row = 0; row < chain.nv(); ++row) {
            for (int column = 0; column < chain.nv(); ++column) {
                expect_near(mass_matrix[row][column], mass_matrix[column][row], 2e-10,
                    "RNEA mass matrix symmetry");
            }
        }
        std::fill(a.begin(), a.end(), 0.0);
        for (int coordinate = 0; coordinate < chain.nv(); ++coordinate) {
            a[coordinate] = random.uniform(-1.0, 1.0);
        }
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau.data());
        for (int row = 0; row < chain.nv(); ++row) {
            T expected { };
            for (int column = 0; column < chain.nv(); ++column) {
                expected += mass_matrix[row][column] * a[column];
            }
            expect_near(tau[row], expected, 3e-10, "RNEA mass matrix application");
        }
    }

    TestCases cases()
    {
        return {
            { "one_link_rnea", [] { test_one_link_rnea(); } },
            { "scalar_chain_rnea_identities", [] { test_scalar_chain_rnea_identities(); } },
        };
    }

} // namespace articulus_test::scalar_rnea
