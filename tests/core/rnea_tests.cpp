#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>

#include "../support/assertions.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_rnea
{

    template <class T> void test_one_link_rnea()
    {
        const T tol = std::is_same_v<T, float> ? T(1e-4) : T(1e-10);
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            T(2.0), { T(1.0), T(0.0), T(0.0) }, articulus::Mat3<T>::identity());
        model.add_body("link", 0, articulus::JointModel<T>::revolute({ T(0.0), T(1.0), T(0.0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0.0), T(0.0) } },
            inertia);
        articulus::Workspace<T> workspace(model);

        const T q[] = { T(0.0) };
        const T v[] = { T(0.0) };
        const T a[] = { T(0.0) };
        T tau[] = { T(0.0) };
        articulus::rnea(model, workspace, q, v, a, tau);

        // The joint origin and COM together place the COM one metre along +X,
        // so gravity produces a +Y torque and the required actuator torque is
        // -Y.
        expect_near(tau[0], T(-19.62), tol, "one-link gravity torque");

        const articulus::SpatialForce<T> external_forces[] = {
            { { T(0.0), T(0.0), T(0.0) }, { T(0.0), T(0.0), T(0.0) } },
            { { T(0.0), T(3.0), T(0.0) }, { T(0.0), T(0.0), T(0.0) } },
        };
        T tau_with_external_force[] = { T(0.0) };
        articulus::rnea(model, workspace, q, v, a, external_forces, tau_with_external_force);
        expect_near(
            tau_with_external_force[0], T(-22.62), tol, "one-link external torque contribution");

        T tau_with_null_external_forces[] = { T(0.0) };
        articulus::rnea(model, workspace, q, v, a,
            static_cast<const articulus::SpatialForce<T>*>(nullptr), tau_with_null_external_forces);
        expect_near(
            tau_with_null_external_forces[0], tau[0], tol, "null external forces change RNEA");
    }

    // Analytical 2-DoF polar arm (revolute about Z + prismatic along rotated +X, zero gravity):
    //   T = 1/2 (I1 + I2 + m2 * r^2) * omega^2 + 1/2 * m2 * r_dot^2
    //   tau_1 = (I1 + I2 + m2 * r^2) * alpha + 2 * m2 * r * omega * r_dot   (Coriolis torque)
    //   tau_2 = m2 * r_ddot - m2 * r * omega^2                              (centrifugal force)
    template <class T> void test_moving_link_coriolis_centrifugal()
    {
        const T tol = std::is_same_v<T, float> ? T(5e-5) : T(1e-12);
        const T i1 = T(0.5);
        const T i2 = T(0.3);
        const T m2 = T(2.0);

        articulus::Model<T> model;
        model.add_root();
        const int hub = model.add_body("hub", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                T(1.0), { T(0), T(0), T(0) }, articulus::Mat3<T>::identity() * i1));
        model.add_body("slider", hub, articulus::JointModel<T>::prismatic({ T(1), T(0), T(0) }),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                m2, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity() * i2));
        model = model.with_gravity({ T(0), T(0), T(0) });

        articulus::Workspace<T> workspace(model);
        const T theta = T(0.7);
        const T r = T(1.25);
        const T omega = T(1.8);
        const T r_dot = T(-0.9);
        const T q[2] = { theta, r };
        const T v[2] = { omega, r_dot };
        const T zero_a[2] = { T(0), T(0) };
        T tau[2] = { T(0), T(0) };

        articulus::rnea(model, workspace, q, v, zero_a, tau);
        const T expected_coriolis = T(2) * m2 * r * omega * r_dot;
        const T expected_centrifugal = -m2 * r * omega * omega;
        expect_near(tau[0], expected_coriolis, tol, "analytical Coriolis torque");
        expect_near(tau[1], expected_centrifugal, tol, "analytical centrifugal force");

        const T alpha = T(0.6);
        const T r_ddot = T(-1.1);
        const T a[2] = { alpha, r_ddot };
        articulus::rnea(model, workspace, q, v, a, tau);
        const T expected_tau0 = (i1 + i2 + m2 * r * r) * alpha + expected_coriolis;
        const T expected_tau1 = m2 * r_ddot + expected_centrifugal;
        expect_near(tau[0], expected_tau0, tol, "analytical Coriolis + inertial torque");
        expect_near(tau[1], expected_tau1, tol, "analytical centrifugal + inertial force");
    }

    // On a random scalar chain: RNEA's static torque is the gravity gradient of the potential
    // energy, its acceleration columns form a symmetric mass matrix that RNEA applies at both
    // zero and non-zero velocity, and its velocity-dependent Coriolis/centrifugal term scales
    // quadratically with v.
    template <class T> void test_scalar_chain_rnea_identities()
    {
        const T grad_tol = std::is_same_v<T, float> ? T(5e-4) : T(3e-6);
        const T mat_tol = std::is_same_v<T, float> ? T(5e-4) : T(3e-10);
        const articulus::Model<double> chain_d
            = make_scalar_chain().with_gravity({ 0.7, -3.2, -9.1 });
        const articulus::Model<T> chain = chain_d.cast<T>();
        const std::size_t nq = static_cast<std::size_t>(chain.nq());
        const std::size_t nv = static_cast<std::size_t>(chain.nv());
        std::vector<T> q(nq);
        std::vector<T> v(nv);
        std::vector<T> a(nv);
        Random random(0x5f28d3e1ULL);
        for (std::size_t i = 0; i < nq; ++i) {
            q[i] = static_cast<T>(random.uniform(-2.0, 2.0));
            v[i] = static_cast<T>(random.uniform(-1.5, 1.5));
            a[i] = static_cast<T>(random.uniform(-1.0, 1.0));
        }

        const std::vector<T> zero_v(nv, T(0));
        const std::vector<T> zero_a(nv, T(0));
        articulus::Workspace<T> workspace(chain);
        std::vector<T> tau_00(nv);
        articulus::rnea(chain, workspace, q.data(), zero_v.data(), zero_a.data(), tau_00.data());

        std::vector<double> q_d(nq);
        for (std::size_t i = 0; i < nq; ++i) {
            q_d[i] = static_cast<double>(q[i]);
        }
        const double energy_epsilon = articulus::math::constants<double>::finite_difference_step;
        articulus::Workspace<double> plus_workspace(chain_d);
        articulus::Workspace<double> minus_workspace(chain_d);
        for (std::size_t coordinate = 0; coordinate < nq; ++coordinate) {
            std::vector<double> q_plus = q_d;
            std::vector<double> q_minus = q_d;
            q_plus[coordinate] += energy_epsilon;
            q_minus[coordinate] -= energy_epsilon;
            const double derivative = (potential_energy(chain_d, plus_workspace, q_plus)
                                          - potential_energy(chain_d, minus_workspace, q_minus))
                / (2.0 * energy_epsilon);
            expect_near(
                tau_00[coordinate], static_cast<T>(derivative), grad_tol, "RNEA gravity gradient");
        }

        const articulus::Model<T> zero_gravity_chain = chain.with_gravity({ T(0), T(0), T(0) });
        articulus::Workspace<T> zero_g_workspace(zero_gravity_chain);
        std::vector<T> unit_a(nv, T(0));
        std::vector<T> tau(nv);
        std::vector<std::vector<T>> mass_matrix(nv, std::vector<T>(nv));
        for (std::size_t column = 0; column < nv; ++column) {
            std::fill(unit_a.begin(), unit_a.end(), T(0));
            unit_a[column] = T(1);
            articulus::rnea(zero_gravity_chain, zero_g_workspace, q.data(), zero_v.data(),
                unit_a.data(), tau.data());
            for (std::size_t row = 0; row < nv; ++row) {
                mass_matrix[row][column] = tau[row];
            }
        }
        for (std::size_t row = 0; row < nv; ++row) {
            for (std::size_t column = 0; column < nv; ++column) {
                expect_near(mass_matrix[row][column], mass_matrix[column][row], mat_tol,
                    "RNEA mass matrix symmetry");
            }
        }
        articulus::rnea(
            zero_gravity_chain, zero_g_workspace, q.data(), zero_v.data(), a.data(), tau.data());
        std::vector<T> ma(nv, T(0));
        for (std::size_t row = 0; row < nv; ++row) {
            for (std::size_t column = 0; column < nv; ++column) {
                ma[row] += mass_matrix[row][column] * a[column];
            }
            expect_near(tau[row], ma[row], mat_tol, "RNEA mass matrix application");
        }

        // Non-zero velocity checks (with gravity):
        //   rnea(q, v, a) - rnea(q, v, 0) == M(q) * a
        //   rnea(q, 2v, 0) - rnea(q, 0, 0) == 4 * (rnea(q, v, 0) - rnea(q, 0, 0))
        //   rnea(q, -v, 0) == rnea(q, v, 0)
        std::vector<T> tau_va(nv);
        std::vector<T> tau_v0(nv);
        articulus::rnea(chain, workspace, q.data(), v.data(), a.data(), tau_va.data());
        articulus::rnea(chain, workspace, q.data(), v.data(), zero_a.data(), tau_v0.data());

        std::vector<T> two_v(nv);
        std::vector<T> neg_v(nv);
        for (std::size_t i = 0; i < nv; ++i) {
            two_v[i] = T(2) * v[i];
            neg_v[i] = -v[i];
        }
        std::vector<T> tau_2v0(nv);
        std::vector<T> tau_negv0(nv);
        articulus::rnea(chain, workspace, q.data(), two_v.data(), zero_a.data(), tau_2v0.data());
        articulus::rnea(chain, workspace, q.data(), neg_v.data(), zero_a.data(), tau_negv0.data());

        T max_coriolis = T(0);
        for (std::size_t row = 0; row < nv; ++row) {
            expect_near(tau_va[row] - tau_v0[row], ma[row], mat_tol * T(4),
                "RNEA affine acceleration term at non-zero velocity");
            const T coriolis = tau_v0[row] - tau_00[row];
            max_coriolis = std::max(max_coriolis, std::abs(coriolis));
            expect_near(tau_2v0[row] - tau_00[row], T(4) * coriolis, mat_tol * T(16),
                "RNEA Coriolis/centrifugal quadratic velocity scaling");
            expect_near(
                tau_negv0[row], tau_v0[row], mat_tol * T(4), "RNEA Coriolis/centrifugal v -> -v");
        }
        expect(max_coriolis > T(0.5), "non-zero velocity should produce non-trivial Coriolis");
    }

    TestCases cases()
    {
        return {
            { "one_link_rnea<float>", [] { test_one_link_rnea<float>(); } },
            { "one_link_rnea<double>", [] { test_one_link_rnea<double>(); } },
            { "moving_link_coriolis_centrifugal<float>",
                [] { test_moving_link_coriolis_centrifugal<float>(); } },
            { "moving_link_coriolis_centrifugal<double>",
                [] { test_moving_link_coriolis_centrifugal<double>(); } },
            { "scalar_chain_rnea_identities<float>",
                [] { test_scalar_chain_rnea_identities<float>(); } },
            { "scalar_chain_rnea_identities<double>",
                [] { test_scalar_chain_rnea_identities<double>(); } },
        };
    }

} // namespace articulus_test::scalar_rnea
