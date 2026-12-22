#include <articulus/articulus.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/coriolis.hpp>
#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_derivatives
{

    // The models and states of the analytical-derivative tests. One seeded stream draws every
    // value in a fixed order, so each test sees the same states whichever tests run.
    struct DerivativeStates
    {
        // A chain with nonzero gravity and one random state.
        articulus::Model<double> chain;
        std::vector<double> q, v, a, tau;
        // A branching tree (one body with two children) with its own random state: a pure chain
        // can't exercise the backward pass's ancestor-range / subtree-range dual restriction
        // (every pair of joints in a chain is already an ancestor/descendant pair, so a bug that
        // dropped the subtree-range half entirely could still pass a chain-only check).
        articulus::Model<double> branch;
        std::vector<double> branch_q, branch_v, branch_a, branch_tau;
        // A fixed (zero-DoF) body in the middle of a chain.
        articulus::Model<double> fixed_mid;
        std::vector<double> fixed_q;
        // Random external forces on every body of `branch`.
        std::vector<articulus::SpatialForce<double>> branch_external;
    };

    DerivativeStates make_derivative_states()
    {
        using T = double;
        DerivativeStates s;
        s.chain = make_scalar_chain();
        s.chain = s.chain.with_gravity({ 0.7, -3.2, -9.1 });
        const int nv = s.chain.nv();
        const int nq = s.chain.nq();
        Random random(0x8c1a5e93ULL);
        s.q.resize(static_cast<std::size_t>(nq));
        s.v.resize(static_cast<std::size_t>(nv));
        s.a.resize(static_cast<std::size_t>(nv));
        s.tau.resize(static_cast<std::size_t>(nv));
        for (int i = 0; i < nq; ++i) {
            s.q[static_cast<std::size_t>(i)] = random.uniform(-2.0, 2.0);
        }
        for (int i = 0; i < nv; ++i) {
            s.v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            s.a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            s.tau[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
        }

        s.branch = make_scalar_branch();
        const int branch_nv = s.branch.nv();
        s.branch_q.resize(static_cast<std::size_t>(s.branch.nq()));
        for (int i = 0; i < s.branch.nq(); ++i) {
            s.branch_q[static_cast<std::size_t>(i)] = random.uniform(-1.5, 1.5);
        }

        s.fixed_mid.add_root("root");
        const auto add_joint = [&](const char* name, int parent,
                                   const articulus::JointModel<T>& joint) {
            const articulus::Mat3<T> inertia_com { 1.0, 0.02, 0.01, 0.02, 1.2, 0.03, 0.01, 0.03,
                1.4 };
            return s.fixed_mid.add_body(name, parent, joint,
                articulus::SE3<T> { random.rotation(0.7), random.vector(-0.5, 0.5) },
                articulus::SpatialInertia<T>::from_com(0.9, random.vector(-0.2, 0.2), inertia_com));
        };
        const int first = add_joint("first", 0, articulus::JointModel<T>::revolute(random.axis()));
        const int fixed = add_joint("fixed", first, articulus::JointModel<T>::fixed());
        const int second
            = add_joint("second", fixed, articulus::JointModel<T>::revolute(random.axis()));
        add_joint("third", second, articulus::JointModel<T>::prismatic(random.axis()));
        add_joint("side", fixed, articulus::JointModel<T>::revolute(random.axis()));
        s.fixed_q.resize(static_cast<std::size_t>(s.fixed_mid.nq()));
        for (auto& value : s.fixed_q) {
            value = random.uniform(-1.5, 1.5);
        }

        s.branch = s.branch.with_gravity({ -1.1, 0.4, -8.9 });
        s.branch_v.resize(static_cast<std::size_t>(branch_nv));
        s.branch_a.resize(static_cast<std::size_t>(branch_nv));
        s.branch_tau.resize(static_cast<std::size_t>(branch_nv));
        for (int i = 0; i < branch_nv; ++i) {
            s.branch_v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            s.branch_a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            s.branch_tau[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
        }
        s.branch_external.resize(static_cast<std::size_t>(s.branch.num_bodies()));
        for (auto& force : s.branch_external) {
            force.torque = random.vector(-1.0, 1.0);
            force.force = random.vector(-1.0, 1.0);
        }
        return s;
    }

    // Expects the row-major n x n product minv * m to be the identity.
    void expect_inverse(
        const std::vector<double>& minv, const std::vector<double>& m, int n, const char* message)
    {
        for (int row = 0; row < n; ++row) {
            for (int column = 0; column < n; ++column) {
                double sum { };
                for (int k = 0; k < n; ++k) {
                    sum += minv[static_cast<std::size_t>(row) * n + k]
                        * m[static_cast<std::size_t>(k) * n + column];
                }
                expect_near(sum, row == column ? 1.0 : 0.0, 1e-8, message);
            }
        }
    }

    // Analytical (closed-form) derivatives of RNEA, ABA, and the recursive mass-matrix inverse
    // aba_derivatives() reuses, cross-checked against central finite differences of the primal
    // algorithms - an independent oracle from the derivation itself.

    // rnea_derivatives() on the chain against central finite differences of rnea().
    void test_rnea_derivatives_chain()
    {
        using T = double;
        DerivativeStates s = make_derivative_states();
        const auto& chain = s.chain;
        const int nv = chain.nv();
        articulus::Workspace<T> workspace(chain);
        articulus::DerivativeWorkspace<T> derivatives(chain);
        std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::rnea_derivatives(chain, workspace, derivatives, s.q.data(), s.v.data(),
            s.a.data(), dtau_dq.data(), dtau_dv.data());

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = s.q;
            std::vector<T> q_minus = s.q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            articulus::rnea(
                chain, plus_workspace, q_plus.data(), s.v.data(), s.a.data(), tau_plus.data());
            articulus::rnea(
                chain, minus_workspace, q_minus.data(), s.v.data(), s.a.data(), tau_minus.data());

            std::vector<T> v_plus = s.v;
            std::vector<T> v_minus = s.v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_v_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_v_minus(static_cast<std::size_t>(nv));
            articulus::rnea(
                chain, plus_workspace, s.q.data(), v_plus.data(), s.a.data(), tau_v_plus.data());
            articulus::rnea(
                chain, minus_workspace, s.q.data(), v_minus.data(), s.a.data(), tau_v_minus.data());

            for (int row = 0; row < nv; ++row) {
                const T fd_dq = (tau_plus[static_cast<std::size_t>(row)]
                                    - tau_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(dtau_dq[static_cast<std::size_t>(row) * nv + column], fd_dq, 2e-5,
                    "rnea_derivatives dtau_dq");
                const T fd_dv = (tau_v_plus[static_cast<std::size_t>(row)]
                                    - tau_v_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(dtau_dv[static_cast<std::size_t>(row) * nv + column], fd_dv, 2e-5,
                    "rnea_derivatives dtau_dv");
            }
        }
    }

    // inverse_mass_matrix()'s Minv must invert M on the chain, the branching tree (where M has a
    // genuinely zero sibling block that Minv does not), and a chain with a fixed body mid-chain
    // (descendants below it must still see their ancestors' contribution to Minv).
    void test_inverse_mass_matrix_inverts_crba()
    {
        using T = double;
        DerivativeStates s = make_derivative_states();

        // On the chain, M comes from RNEA columns, not CRBA or ABA's own articulated-inertia
        // machinery, so inverse_mass_matrix() is checked against an oracle built by a completely
        // different route. Gravity is nonzero, so each column must subtract the
        // zero-acceleration baseline RNEA(q,0,0) - otherwise every column picks up the same
        // constant gravity-bias term and this is no longer a mass-matrix column at all:
        // M(q)e_j = RNEA(q,v,e_j) - RNEA(q,v,0), not RNEA(q,v,e_j) alone.
        const auto& chain = s.chain;
        const int nv = chain.nv();
        articulus::Workspace<T> workspace(chain);
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> zero_v(static_cast<std::size_t>(nv), T(0));
        std::vector<T> basis(static_cast<std::size_t>(nv));
        std::vector<T> tau_column(static_cast<std::size_t>(nv));
        std::vector<T> tau_baseline(static_cast<std::size_t>(nv));
        articulus::rnea(
            chain, workspace, s.q.data(), zero_v.data(), basis.data(), tau_baseline.data());
        for (int column = 0; column < nv; ++column) {
            std::fill(basis.begin(), basis.end(), T(0));
            basis[static_cast<std::size_t>(column)] = T(1);
            articulus::rnea(
                chain, workspace, s.q.data(), zero_v.data(), basis.data(), tau_column.data());
            for (int row = 0; row < nv; ++row) {
                mass_matrix[static_cast<std::size_t>(row) * nv + column]
                    = tau_column[static_cast<std::size_t>(row)]
                    - tau_baseline[static_cast<std::size_t>(row)];
            }
        }
        std::vector<T> minv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::inverse_mass_matrix(chain, workspace, s.q.data(), minv.data());
        expect_inverse(minv, mass_matrix, nv, "inverse_mass_matrix Minv * M");

        const auto check_crba = [](const articulus::Model<T>& model, const std::vector<T>& q,
                                    const char* message) {
            const int n = model.nv();
            articulus::Workspace<T> model_workspace(model);
            std::vector<T> m(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
            std::vector<T> m_inverse(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
            articulus::crba(model, model_workspace, q.data(), m.data());
            articulus::inverse_mass_matrix(model, model_workspace, q.data(), m_inverse.data());
            expect_inverse(m_inverse, m, n, message);
        };
        check_crba(s.branch, s.branch_q, "inverse_mass_matrix Minv * M (branching tree)");
        check_crba(s.fixed_mid, s.fixed_q, "inverse_mass_matrix Minv * M (fixed body mid-chain)");
    }

    // rnea_derivatives() on the branching tree against central finite differences of rnea(),
    // with a reused DerivativeWorkspace dirtied by an unrelated state and output buffers
    // holding stale values first.
    void test_rnea_derivatives_branching_tree()
    {
        using T = double;
        DerivativeStates s = make_derivative_states();
        const auto& branch = s.branch;
        const int branch_nv = branch.nv();
        articulus::Workspace<T> branch_workspace(branch);
        articulus::DerivativeWorkspace<T> branch_derivatives(branch);
        std::vector<T> branch_dtau_dq(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_dtau_dv(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        // Dirty the reused DerivativeWorkspace with an unrelated state first:
        // rnea_derivatives() only clears the scratch entries it accumulates
        // into, so a stale-state bug would show up as a mismatch on the
        // second call, not the first.
        {
            std::vector<T> other_q = s.branch_q;
            std::vector<T> other_v = s.branch_v;
            std::vector<T> other_a = s.branch_a;
            for (int i = 0; i < branch_nv; ++i) {
                other_q[static_cast<std::size_t>(i)] += 0.9;
                other_v[static_cast<std::size_t>(i)]
                    = -2.0 * other_v[static_cast<std::size_t>(i)] + 0.3;
                other_a[static_cast<std::size_t>(i)] = 1.7 - other_a[static_cast<std::size_t>(i)];
            }
            articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives,
                other_q.data(), other_v.data(), other_a.data(), branch_dtau_dq.data(),
                branch_dtau_dv.data());
            // Outputs are dense: structurally zero entries must be rewritten
            // even when the caller's buffers hold stale values.
            std::fill(branch_dtau_dq.begin(), branch_dtau_dq.end(), 1e30);
            std::fill(branch_dtau_dv.begin(), branch_dtau_dv.end(), -1e30);
        }
        articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives, s.branch_q.data(),
            s.branch_v.data(), s.branch_a.data(), branch_dtau_dq.data(), branch_dtau_dv.data());

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int column = 0; column < branch_nv; ++column) {
            std::vector<T> q_plus = s.branch_q;
            std::vector<T> q_minus = s.branch_q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(branch_nv));
            articulus::Workspace<T> branch_plus_workspace(branch);
            articulus::Workspace<T> branch_minus_workspace(branch);
            articulus::rnea(branch, branch_plus_workspace, q_plus.data(), s.branch_v.data(),
                s.branch_a.data(), tau_plus.data());
            articulus::rnea(branch, branch_minus_workspace, q_minus.data(), s.branch_v.data(),
                s.branch_a.data(), tau_minus.data());

            std::vector<T> v_plus = s.branch_v;
            std::vector<T> v_minus = s.branch_v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_v_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_v_minus(static_cast<std::size_t>(branch_nv));
            articulus::rnea(branch, branch_plus_workspace, s.branch_q.data(), v_plus.data(),
                s.branch_a.data(), tau_v_plus.data());
            articulus::rnea(branch, branch_minus_workspace, s.branch_q.data(), v_minus.data(),
                s.branch_a.data(), tau_v_minus.data());

            for (int row = 0; row < branch_nv; ++row) {
                const T fd_dq = (tau_plus[static_cast<std::size_t>(row)]
                                    - tau_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(branch_dtau_dq[static_cast<std::size_t>(row) * branch_nv + column],
                    fd_dq, 2e-5, "rnea_derivatives dtau_dq (branching tree)");
                const T fd_dv = (tau_v_plus[static_cast<std::size_t>(row)]
                                    - tau_v_minus[static_cast<std::size_t>(row)])
                    / (2.0 * epsilon);
                expect_near(branch_dtau_dv[static_cast<std::size_t>(row) * branch_nv + column],
                    fd_dv, 2e-5, "rnea_derivatives dtau_dv (branching tree)");
            }
        }
    }

    // Euler's theorem: the bias force is quadratic in v, so (dtau/dv) v equals
    // 2 (RNEA(q,v,a) - RNEA(q,0,a)) exactly, with no finite-difference step.
    void test_rnea_derivatives_homogeneity()
    {
        using T = double;
        DerivativeStates s = make_derivative_states();
        const auto& branch = s.branch;
        const int branch_nv = branch.nv();
        articulus::Workspace<T> branch_workspace(branch);
        articulus::DerivativeWorkspace<T> branch_derivatives(branch);
        std::vector<T> branch_dtau_dq(static_cast<std::size_t>(branch_nv) * branch_nv);
        std::vector<T> branch_dtau_dv(static_cast<std::size_t>(branch_nv) * branch_nv);
        articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives, s.branch_q.data(),
            s.branch_v.data(), s.branch_a.data(), branch_dtau_dq.data(), branch_dtau_dv.data());
        std::vector<T> zero_velocity(static_cast<std::size_t>(branch_nv), T(0));
        std::vector<T> tau_full(static_cast<std::size_t>(branch_nv));
        std::vector<T> tau_static(static_cast<std::size_t>(branch_nv));
        articulus::rnea(branch, branch_workspace, s.branch_q.data(), s.branch_v.data(),
            s.branch_a.data(), tau_full.data());
        articulus::rnea(branch, branch_workspace, s.branch_q.data(), zero_velocity.data(),
            s.branch_a.data(), tau_static.data());
        for (int row = 0; row < branch_nv; ++row) {
            T product { };
            for (int column = 0; column < branch_nv; ++column) {
                product += branch_dtau_dv[static_cast<std::size_t>(row) * branch_nv + column]
                    * s.branch_v[static_cast<std::size_t>(column)];
            }
            expect_near(product,
                T(2)
                    * (tau_full[static_cast<std::size_t>(row)]
                        - tau_static[static_cast<std::size_t>(row)]),
                1e-10, "rnea_derivatives dtau_dv homogeneity identity");
        }
    }

    // External forces are constant in each body's own frame; the analytical
    // derivatives must match finite differences of rnea() with them applied.
    void test_rnea_derivatives_external_forces()
    {
        using T = double;
        DerivativeStates s = make_derivative_states();
        const auto& branch = s.branch;
        const int branch_nv = branch.nv();
        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        articulus::Workspace<T> branch_workspace(branch);
        articulus::DerivativeWorkspace<T> branch_derivatives(branch);
        std::vector<T> ext_dq(static_cast<std::size_t>(branch_nv) * branch_nv);
        std::vector<T> ext_dv(static_cast<std::size_t>(branch_nv) * branch_nv);
        articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives, s.branch_q.data(),
            s.branch_v.data(), s.branch_a.data(), s.branch_external.data(), ext_dq.data(),
            ext_dv.data());
        for (int column = 0; column < branch_nv; ++column) {
            std::vector<T> q_plus = s.branch_q, q_minus = s.branch_q;
            std::vector<T> v_plus = s.branch_v, v_minus = s.branch_v;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tq_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tq_minus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tv_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tv_minus(static_cast<std::size_t>(branch_nv));
            articulus::rnea(branch, branch_workspace, q_plus.data(), s.branch_v.data(),
                s.branch_a.data(), s.branch_external.data(), tq_plus.data());
            articulus::rnea(branch, branch_workspace, q_minus.data(), s.branch_v.data(),
                s.branch_a.data(), s.branch_external.data(), tq_minus.data());
            articulus::rnea(branch, branch_workspace, s.branch_q.data(), v_plus.data(),
                s.branch_a.data(), s.branch_external.data(), tv_plus.data());
            articulus::rnea(branch, branch_workspace, s.branch_q.data(), v_minus.data(),
                s.branch_a.data(), s.branch_external.data(), tv_minus.data());
            for (int row = 0; row < branch_nv; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                expect_near(ext_dq[r * branch_nv + column],
                    (tq_plus[r] - tq_minus[r]) / (2.0 * epsilon), 2e-5,
                    "rnea_derivatives dtau_dq with external forces");
                expect_near(ext_dv[r * branch_nv + column],
                    (tv_plus[r] - tv_minus[r]) / (2.0 * epsilon), 2e-5,
                    "rnea_derivatives dtau_dv with external forces");
            }
        }
    }

    // ABA derivatives are not a separate recursion but the chain rule through
    // rnea_derivatives() and inverse_mass_matrix(): check the composed result against finite
    // differences of aba() directly, rather than re-deriving the same chain rule in the test.
    void check_aba_derivatives(const articulus::Model<double>& model, const std::vector<double>& q,
        const std::vector<double>& v, const std::vector<double>& tau, const std::string& suffix)
    {
        using T = double;
        const int nv = model.nv();
        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        articulus::Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(), tau.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_q_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_q_minus(static_cast<std::size_t>(nv));
            articulus::Workspace<T> plus_workspace(model);
            articulus::Workspace<T> minus_workspace(model);
            articulus::aba(
                model, plus_workspace, q_plus.data(), v.data(), tau.data(), a_q_plus.data());
            articulus::aba(
                model, minus_workspace, q_minus.data(), v.data(), tau.data(), a_q_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_v_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_v_minus(static_cast<std::size_t>(nv));
            articulus::aba(
                model, plus_workspace, q.data(), v_plus.data(), tau.data(), a_v_plus.data());
            articulus::aba(
                model, minus_workspace, q.data(), v_minus.data(), tau.data(), a_v_minus.data());

            std::vector<T> tau_plus = tau;
            std::vector<T> tau_minus = tau;
            tau_plus[static_cast<std::size_t>(column)] += epsilon;
            tau_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_tau_minus(static_cast<std::size_t>(nv));
            articulus::aba(
                model, plus_workspace, q.data(), v.data(), tau_plus.data(), a_tau_plus.data());
            articulus::aba(
                model, minus_workspace, q.data(), v.data(), tau_minus.data(), a_tau_minus.data());

            for (int row = 0; row < nv; ++row) {
                expect_near(ddq_dq[static_cast<std::size_t>(row) * nv + column],
                    (a_q_plus[static_cast<std::size_t>(row)]
                        - a_q_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dq" + suffix);
                expect_near(ddq_dv[static_cast<std::size_t>(row) * nv + column],
                    (a_v_plus[static_cast<std::size_t>(row)]
                        - a_v_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dv" + suffix);
                expect_near(ddq_dtau[static_cast<std::size_t>(row) * nv + column],
                    (a_tau_plus[static_cast<std::size_t>(row)]
                        - a_tau_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dtau" + suffix);
            }
        }
    }

    void test_aba_derivatives_chain()
    {
        const DerivativeStates s = make_derivative_states();
        check_aba_derivatives(s.chain, s.q, s.v, s.tau, "");
    }

    void test_aba_derivatives_branching_tree()
    {
        const DerivativeStates s = make_derivative_states();
        check_aba_derivatives(s.branch, s.branch_q, s.branch_v, s.branch_tau, " (branching tree)");
    }

    // aba_derivatives()'s sparse chain-rule step (negated_sparse_products,
    // algorithm/aba_derivatives.hpp) has a hand-written AVX2/FMA fast path for both `float`
    // and `double`; the tests above only ever instantiate T = double,
    // and their chain/branch models are narrower than either fast path's row-block width, so
    // neither fast path's masked tail (the case where a block only partially fills, e.g. the
    // last block of a model whose nv is not a multiple of the block width) was exercised by
    // any existing test. This checks aba_derivatives() in float on a 40-joint chain: wide
    // enough that the float path's 32-row blocking crosses a block boundary (one full block,
    // one partial/masked block), against central finite differences of aba(), plus a
    // Minv * M = I cross-check of ddq_dtau against the same RNEA-column mass-matrix oracle
    // test_inverse_mass_matrix_inverts_crba() uses.
    void test_aba_derivatives_float_wide_chain()
    {
        using T = float;
        constexpr int n = 40;
        articulus::Model<T> chain;
        chain.add_root();
        int parent = 0;
        std::mt19937 rng(0x51de41f2u);
        std::uniform_real_distribution<T> angle(-0.4F, 0.4F);
        for (int i = 0; i < n; ++i) {
            const articulus::Vec3<T> axis = i % 3 == 0
                ? articulus::Vec3<T> { 1, 0, 0 }
                : (i % 3 == 1 ? articulus::Vec3<T> { 0, 1, 0 } : articulus::Vec3<T> { 0, 0, 1 });
            const auto inertia = articulus::SpatialInertia<T>::from_com(T(1) + T(0.1) * T(i),
                { T(0.05), T(0.02), T(0.01) }, articulus::Mat3<T>::identity());
            articulus::SE3<T> placement = articulus::SE3<T>::identity();
            placement.translation = { T(0.1), T(0), T(0.05) };
            parent = chain.add_body("link" + std::to_string(i), parent,
                articulus::JointModel<T>::revolute(axis), placement, inertia);
        }
        chain = chain.with_gravity({ T(0.7), T(-3.2), T(-9.1) });

        const int nv = chain.nv();
        std::vector<T> q(static_cast<std::size_t>(nv));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> tau(static_cast<std::size_t>(nv));
        for (auto& value : q) {
            value = angle(rng);
        }
        for (auto& value : v) {
            value = angle(rng);
        }
        for (auto& value : tau) {
            value = angle(rng);
        }

        articulus::Workspace<T> workspace(chain);
        articulus::DerivativeWorkspace<T> derivatives(chain);
        std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * nv);
        std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * nv);
        std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * nv);
        articulus::aba_derivatives(chain, workspace, derivatives, q.data(), v.data(), tau.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        articulus::Workspace<T> plus_workspace(chain);
        articulus::Workspace<T> minus_workspace(chain);
        std::vector<T> a_plus(static_cast<std::size_t>(nv));
        std::vector<T> a_minus(static_cast<std::size_t>(nv));
        std::vector<T> a_v_plus(static_cast<std::size_t>(nv));
        std::vector<T> a_v_minus(static_cast<std::size_t>(nv));
        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            articulus::aba(
                chain, plus_workspace, q_plus.data(), v.data(), tau.data(), a_plus.data());
            articulus::aba(
                chain, minus_workspace, q_minus.data(), v.data(), tau.data(), a_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            articulus::aba(
                chain, plus_workspace, q.data(), v_plus.data(), tau.data(), a_v_plus.data());
            articulus::aba(
                chain, minus_workspace, q.data(), v_minus.data(), tau.data(), a_v_minus.data());

            for (int row = 0; row < nv; ++row) {
                const T fd_dq = (a_plus[static_cast<std::size_t>(row)]
                                    - a_minus[static_cast<std::size_t>(row)])
                    / (T(2) * epsilon);
                expect_near(ddq_dq[static_cast<std::size_t>(row) * nv + column], fd_dq, T(5e-2),
                    "aba_derivatives ddq_dq (float, wide chain)");
                const T fd_dv = (a_v_plus[static_cast<std::size_t>(row)]
                                    - a_v_minus[static_cast<std::size_t>(row)])
                    / (T(2) * epsilon);
                expect_near(ddq_dv[static_cast<std::size_t>(row) * nv + column], fd_dv, T(5e-2),
                    "aba_derivatives ddq_dv (float, wide chain)");
            }
        }

        // ddq_dtau = Minv: cross-check it inverts the mass matrix built from RNEA columns
        // (M e_j = RNEA(q,0,e_j) - RNEA(q,0,0)), the same oracle
        // test_inverse_mass_matrix_inverts_crba() uses above.
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * nv);
        std::vector<T> zero_v(static_cast<std::size_t>(nv), T(0));
        std::vector<T> basis(static_cast<std::size_t>(nv));
        std::vector<T> tau_column(static_cast<std::size_t>(nv));
        std::vector<T> tau_baseline(static_cast<std::size_t>(nv));
        articulus::rnea(
            chain, workspace, q.data(), zero_v.data(), basis.data(), tau_baseline.data());
        for (int column = 0; column < nv; ++column) {
            std::fill(basis.begin(), basis.end(), T(0));
            basis[static_cast<std::size_t>(column)] = T(1);
            articulus::rnea(
                chain, workspace, q.data(), zero_v.data(), basis.data(), tau_column.data());
            for (int row = 0; row < nv; ++row) {
                mass_matrix[static_cast<std::size_t>(row) * nv + column]
                    = tau_column[static_cast<std::size_t>(row)]
                    - tau_baseline[static_cast<std::size_t>(row)];
            }
        }
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                T sum { };
                for (int k = 0; k < nv; ++k) {
                    sum += ddq_dtau[static_cast<std::size_t>(row) * nv + k]
                        * mass_matrix[static_cast<std::size_t>(k) * nv + column];
                }
                expect_near(sum, row == column ? T(1) : T(0), T(2e-2),
                    "aba_derivatives ddq_dtau (float, wide chain) inverts M");
            }
        }
    }

    template <class T> articulus::Model<T> make_floating_origin_test_model(bool fixed_root_prefix)
    {
        articulus::Model<T> model;
        model.add_root();
        int base_parent = 0;
        if (fixed_root_prefix) {
            const auto tiny_I = articulus::SpatialInertia<T>::from_com(T(0), { T(0), T(0), T(0) },
                articulus::Mat3<T> { T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0), T(0) });
            base_parent = model.add_body("fixed_mount", 0, articulus::JointModel<T>::fixed(),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(-0.2), T(0.05) } },
                tiny_I);
        }
        const auto base_I
            = articulus::SpatialInertia<T>::from_com(T(6.0), { T(0.02), T(-0.01), T(0.03) },
                articulus::Mat3<T> { T(0.08), T(0.002), T(-0.001), T(0.002), T(0.12), T(0.003),
                    T(-0.001), T(0.003), T(0.15) });
        const auto link_I = articulus::SpatialInertia<T>::from_com(T(1.2), { T(0), T(0), T(-0.15) },
            articulus::Mat3<T> {
                T(0.015), T(0.001), T(0), T(0.001), T(0.016), T(0.001), T(0), T(0.001), T(0.004) });
        const int base = model.add_body("base", base_parent, articulus::JointModel<T>::se3(),
            articulus::SE3<T>::identity(), base_I);
        const int hip_l = model.add_body("hip_l", base,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.2), T(0.12), T(-0.05) } },
            link_I);
        const int knee_l = model.add_body("knee_l", hip_l,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } }, link_I);
        const int hip_r = model.add_body("hip_r", base,
            articulus::JointModel<T>::revolute({ T(1), T(0), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(-0.2), T(-0.12), T(-0.05) } },
            link_I);
        const int knee_r = model.add_body("knee_r", hip_r,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } }, link_I);
        model.add_frame("foot_l", knee_l,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } });
        model.add_frame("foot_r", knee_r,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.25) } });
        return model.with_gravity({ T(0), T(0), T(-9.81) });
    }

    template <class T>
    void expect_relative_near(const std::vector<T>& reference, const std::vector<T>& actual,
        double tolerance, const char* label)
    {
        expect_all_near_relative(actual, reference, tolerance, label);
    }

    template <class T> void test_far_from_origin_invariance(bool fixed_root_prefix)
    {
        const articulus::Model<T> model = make_floating_origin_test_model<T>(fixed_root_prefix);
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t nn = static_cast<std::size_t>(nv) * nv;
        std::vector<T> q0(static_cast<std::size_t>(nq), T(0)), v(static_cast<std::size_t>(nv)),
            a(static_cast<std::size_t>(nv)), tau(static_cast<std::size_t>(nv)),
            dq_dir(static_cast<std::size_t>(nv)), dv_dir(static_cast<std::size_t>(nv));
        const auto quat = articulus::Quaternion<T>::exp({ T(0.3), T(-0.4), T(0.5) });
        q0[0] = quat.w;
        q0[1] = quat.x;
        q0[2] = quat.y;
        q0[3] = quat.z;
        q0[7] = T(0.4);
        q0[8] = T(-0.7);
        q0[9] = T(0.3);
        q0[10] = T(-0.5);
        for (int i = 0; i < nv; ++i) {
            v[static_cast<std::size_t>(i)] = T(0.3) * std::sin(T(i + 1));
            a[static_cast<std::size_t>(i)] = T(0.5) * std::cos(T(2 * i + 1));
            tau[static_cast<std::size_t>(i)] = T(1.2) * std::sin(T(3 * i + 2));
            dq_dir[static_cast<std::size_t>(i)] = T(0.2) * std::cos(T(i + 3));
            dv_dir[static_cast<std::size_t>(i)] = T(0.4) * std::sin(T(i + 5));
        }
        std::vector<T> qfar = q0;
        qfar[4] = T(50);
        qfar[5] = T(-80);
        qfar[6] = T(120);

        articulus::Workspace<T> ws(model);
        articulus::DerivativeWorkspace<T> dws(model);
        articulus::JvpWorkspace<T> jws(model);
        const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-13;

        std::vector<T> M0(nn), Mf(nn), Minv0(nn), Minvf(nn), C0(nn), Cf(nn);
        articulus::crba(model, ws, q0.data(), M0.data());
        articulus::crba(model, ws, qfar.data(), Mf.data());
        articulus::inverse_mass_matrix(model, ws, q0.data(), Minv0.data());
        articulus::inverse_mass_matrix(model, ws, qfar.data(), Minvf.data());
        articulus::coriolis_matrix(model, ws, dws, q0.data(), v.data(), C0.data());
        articulus::coriolis_matrix(model, ws, dws, qfar.data(), v.data(), Cf.data());
        expect_relative_near(M0, Mf, tol, "far-from-origin crba");
        expect_relative_near(Minv0, Minvf, tol, "far-from-origin inverse_mass_matrix");
        expect_relative_near(C0, Cf, tol, "far-from-origin coriolis_matrix");

        std::vector<T> dq0(nn), dqf(nn), dv0(nn), dvf(nn);
        articulus::rnea_derivatives(
            model, ws, dws, q0.data(), v.data(), a.data(), dq0.data(), dv0.data());
        articulus::rnea_derivatives(
            model, ws, dws, qfar.data(), v.data(), a.data(), dqf.data(), dvf.data());
        expect_relative_near(dq0, dqf, tol, "far-from-origin rnea_derivatives dtau/dq");
        expect_relative_near(dv0, dvf, tol, "far-from-origin rnea_derivatives dtau/dv");

        std::vector<T> adq0(nn), adqf(nn), adv0(nn), advf(nn), adt0(nn), adtf(nn);
        articulus::aba_derivatives(
            model, ws, dws, q0.data(), v.data(), tau.data(), adq0.data(), adv0.data(), adt0.data());
        articulus::aba_derivatives(model, ws, dws, qfar.data(), v.data(), tau.data(), adqf.data(),
            advf.data(), adtf.data());
        expect_relative_near(adq0, adqf, tol, "far-from-origin aba_derivatives da/dq");
        expect_relative_near(adv0, advf, tol, "far-from-origin aba_derivatives da/dv");
        expect_relative_near(adt0, adtf, tol, "far-from-origin aba_derivatives da/dtau");

        // Contacts in LocalWorldAligned are translation-invariant; contacts in World transform
        // their world-origin torque by p_shift x f under a translation p_shift.
        const articulus::SpatialForce<T>* const none = nullptr;
        articulus::ContactSet<T> lwa_set(model,
            std::vector<articulus::Contact> {
                { model.frame_index("foot_l"), articulus::ContactKind::Point,
                    articulus::ReferenceFrame::LocalWorldAligned },
                { model.frame_index("foot_r"), articulus::ContactKind::Wrench,
                    articulus::ReferenceFrame::LocalWorldAligned },
            });
        std::vector<T> lam(static_cast<std::size_t>(lwa_set.force_dimension()));
        for (std::size_t i = 0; i < lam.size(); ++i) {
            lam[i] = T(2.5) * std::cos(T(i + 1));
        }
        const articulus::ContactForces<T> lwa_forces { &lwa_set, lam.data() };
        std::vector<T> cdq0(nn), cdqf(nn), cdv0(nn), cdvf(nn);
        articulus::rnea_derivatives(model, ws, dws, q0.data(), v.data(), a.data(), none, lwa_forces,
            cdq0.data(), cdv0.data());
        articulus::rnea_derivatives(model, ws, dws, qfar.data(), v.data(), a.data(), none,
            lwa_forces, cdqf.data(), cdvf.data());
        expect_relative_near(cdq0, cdqf, tol, "far-from-origin rnea_derivatives+LWA dtau/dq");
        expect_relative_near(cdv0, cdvf, tol, "far-from-origin rnea_derivatives+LWA dtau/dv");

        std::vector<T> cadq0(nn), cadqf(nn), cadv0(nn), cadvf(nn), cadt0(nn), cadtf(nn);
        articulus::aba_derivatives(model, ws, dws, q0.data(), v.data(), tau.data(), none,
            lwa_forces, cadq0.data(), cadv0.data(), cadt0.data());
        articulus::aba_derivatives(model, ws, dws, qfar.data(), v.data(), tau.data(), none,
            lwa_forces, cadqf.data(), cadvf.data(), cadtf.data());
        expect_relative_near(cadq0, cadqf, tol, "far-from-origin aba_derivatives+LWA da/dq");
        expect_relative_near(cadv0, cadvf, tol, "far-from-origin aba_derivatives+LWA da/dv");

        // World-frame wrench contact: check analytical dtau/dq at qfar against finite differences
        // in double (verifies add_contact_rotation_derivatives adds back the origin shift).
        if constexpr (std::is_same_v<T, double>) {
            articulus::ContactSet<T> world_set(model,
                std::vector<articulus::Contact> {
                    { model.frame_index("foot_r"), articulus::ContactKind::Wrench,
                        articulus::ReferenceFrame::World },
                });
            const std::vector<T> world_lam { 1.5, -0.8, 2.2, 3.0, -1.7, 0.9 };
            const articulus::ContactForces<T> world_forces { &world_set, world_lam.data() };
            std::vector<T> wdq(nn), wdv(nn);
            articulus::rnea_derivatives(model, ws, dws, qfar.data(), v.data(), a.data(), none,
                world_forces, wdq.data(), wdv.data());
            const double eps = 1e-6;
            std::vector<T> q_plus(static_cast<std::size_t>(nq)),
                q_minus(static_cast<std::size_t>(nq)), tau_plus(static_cast<std::size_t>(nv)),
                tau_minus(static_cast<std::size_t>(nv)), delta(static_cast<std::size_t>(nv), T(0));
            for (int col = 0; col < nv; ++col) {
                std::fill(delta.begin(), delta.end(), T(0));
                delta[static_cast<std::size_t>(col)] = eps;
                articulus::integrate(model, qfar.data(), delta.data(), T(1), q_plus.data());
                delta[static_cast<std::size_t>(col)] = -eps;
                articulus::integrate(model, qfar.data(), delta.data(), T(1), q_minus.data());
                articulus::rnea(model, ws, q_plus.data(), v.data(), a.data(), none, world_forces,
                    tau_plus.data());
                articulus::rnea(model, ws, q_minus.data(), v.data(), a.data(), none, world_forces,
                    tau_minus.data());
                for (int row = 0; row < nv; ++row) {
                    const double fd = (tau_plus[static_cast<std::size_t>(row)]
                                          - tau_minus[static_cast<std::size_t>(row)])
                        / (2.0 * eps);
                    expect_near(wdq[static_cast<std::size_t>(row) * nv + col], fd, 1e-5,
                        "far-from-origin World contact rnea_derivatives dtau/dq vs FD");
                }
            }
        }

        // Centroidal map, inertia, rates, dynamics derivatives, and dense JVP/VJP.
        std::vector<T> Ag0(static_cast<std::size_t>(6) * nv), Agf(static_cast<std::size_t>(6) * nv),
            dAg0(static_cast<std::size_t>(6) * nv), dAgf(static_cast<std::size_t>(6) * nv), Ig0(36),
            Igf(36), h0(6), hf(6);
        articulus::centroidal_map(model, ws, q0.data(), Ag0.data());
        articulus::centroidal_map(model, ws, qfar.data(), Agf.data());
        expect_relative_near(Ag0, Agf, tol, "far-from-origin centroidal_map");
        articulus::centroidal_map_time_variation(
            model, ws, q0.data(), v.data(), Ag0.data(), dAg0.data(), Ig0.data(), h0.data());
        articulus::centroidal_map_time_variation(
            model, ws, qfar.data(), v.data(), Agf.data(), dAgf.data(), Igf.data(), hf.data());
        expect_relative_near(Ig0, Igf, tol, "far-from-origin centroidal I_G");
        expect_relative_near(dAg0, dAgf, tol, "far-from-origin centroidal dA_G");
        expect_relative_near(
            h0, hf, std::is_same_v<T, float> ? 5e-5 : 1e-12, "far-from-origin centroidal momentum");

        std::vector<T> Cj0(nn), Cjf(nn), dCj0(nn), dCjf(nn);
        articulus::coriolis_matrix_jvp(model, ws, dws, q0.data(), v.data(), dq_dir.data(),
            dv_dir.data(), Cj0.data(), dCj0.data());
        articulus::coriolis_matrix_jvp(model, ws, dws, qfar.data(), v.data(), dq_dir.data(),
            dv_dir.data(), Cjf.data(), dCjf.data());
        expect_relative_near(dCj0, dCjf, tol, "far-from-origin coriolis_matrix_jvp");

        std::vector<T> Cbar(nn, T(0.1)), qb0(static_cast<std::size_t>(nv)),
            qbf(static_cast<std::size_t>(nv)), vb0(static_cast<std::size_t>(nv)),
            vbf(static_cast<std::size_t>(nv));
        articulus::coriolis_matrix_vjp(
            model, ws, dws, q0.data(), v.data(), Cbar.data(), qb0.data(), vb0.data());
        articulus::coriolis_matrix_vjp(
            model, ws, dws, qfar.data(), v.data(), Cbar.data(), qbf.data(), vbf.data());
        expect_relative_near(qb0, qbf, tol, "far-from-origin coriolis_matrix_vjp q_bar");

        std::vector<T> Abar(static_cast<std::size_t>(6) * nv, T(0.1)),
            cqb0(static_cast<std::size_t>(nv)), cqbf(static_cast<std::size_t>(nv));
        articulus::centroidal_map_vjp(model, ws, dws, q0.data(), Abar.data(), cqb0.data());
        articulus::centroidal_map_vjp(model, ws, dws, qfar.data(), Abar.data(), cqbf.data());
        expect_relative_near(cqb0, cqbf, tol, "far-from-origin centroidal_map_vjp");

        std::vector<T> dhq0(static_cast<std::size_t>(6) * nv),
            dhqf(static_cast<std::size_t>(6) * nv), dhdq0(static_cast<std::size_t>(6) * nv),
            dhdqf(static_cast<std::size_t>(6) * nv), dhdv0(static_cast<std::size_t>(6) * nv),
            dhdvf(static_cast<std::size_t>(6) * nv), dhda0(static_cast<std::size_t>(6) * nv),
            dhdaf(static_cast<std::size_t>(6) * nv);
        articulus::centroidal_dynamics_derivatives(model, ws, q0.data(), v.data(), a.data(),
            dhq0.data(), dhdq0.data(), dhdv0.data(), dhda0.data());
        articulus::centroidal_dynamics_derivatives(model, ws, qfar.data(), v.data(), a.data(),
            dhqf.data(), dhdqf.data(), dhdvf.data(), dhdaf.data());
        expect_relative_near(dhdq0, dhdqf, tol, "far-from-origin centroidal_dynamics_derivatives");
    }

    void test_rnea_derivatives_with_mass_matrix()
    {
        using T = double;
        const auto check_model = [](const articulus::Model<T>& model, const char* label) {
            const int nv = model.nv();
            const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;
            Random random(701);
            std::mt19937 rng(77);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, rng, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
                a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            }
            articulus::Workspace<T> ws(model);
            articulus::DerivativeWorkspace<T> dws(model);
            std::vector<T> dq0(nv2), dv0(nv2), dq1(nv2), dv1(nv2), mass_rnea(nv2), mass_crba(nv2);
            articulus::rnea_derivatives(
                model, ws, dws, q.data(), v.data(), a.data(), dq0.data(), dv0.data());
            articulus::rnea_derivatives(model, ws, dws, q.data(), v.data(), a.data(), dq1.data(),
                dv1.data(), mass_rnea.data());
            articulus::crba(model, ws, q.data(), mass_crba.data());
            for (std::size_t i = 0; i < nv2; ++i) {
                expect_near(dq1[i], dq0[i], 1e-12, label);
                expect_near(dv1[i], dv0[i], 1e-12, label);
                expect_near(mass_rnea[i], mass_crba[i], 1e-11, label);
            }
        };
        check_model(models::branching_tree<T>(), "branching rnea_derivatives mass");
        const auto floating = models::floating_hinge<T>();
        std::vector<T> arm(static_cast<std::size_t>(floating.nv()), T(0.25));
        check_model(floating.with_armature(arm), "floating+armature rnea_derivatives mass");
        articulus::Model<T> mimic;
        mimic.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            T(1.5), { T(0.05), T(-0.02), T(0.1) }, articulus::Mat3<T>::identity() * T(0.04));
        const int b1 = mimic.add_body("b1", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity(), inertia);
        const int b2 = mimic.add_body("b2", b1, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.2), T(0), T(0) } }, inertia);
        mimic.add_mimic_body("m1", b2, articulus::JointModel<T>::revolute({ 1, 0, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0.15), T(0) } }, b1,
            T(-0.7), T(0.1), inertia);
        std::vector<T> m_arm(static_cast<std::size_t>(mimic.nv()), T(0.15));
        check_model(mimic.with_armature(m_arm), "mimic+armature rnea_derivatives mass");
    }

    // Deterministic branched model with two independent fixed-base root joints (both parented
    // directly to world root 0): verifies exact block-diagonal decoupling of M, M^-1, RNEA/ABA
    // dense derivatives, JVP, and VJP.
    void test_independent_fixed_base_root_branches()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia1 = articulus::SpatialInertia<T>::from_com(
            1.6, { 0.04, -0.02, 0.08 }, articulus::Mat3<T>::identity() * 0.05);
        const auto inertia2 = articulus::SpatialInertia<T>::from_com(
            1.1, { -0.03, 0.05, 0.06 }, articulus::Mat3<T>::identity() * 0.03);
        const int l1 = model.add_body("l1", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { -0.3, 0.0, 0.1 } }, inertia1);
        model.add_body("l2", l1, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.0, 0.0, 0.25 } }, inertia2);
        const int r1 = model.add_body("r1", 0, articulus::JointModel<T>::revolute({ 1, 0, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.35, 0.1, 0.0 } }, inertia1);
        model.add_body("r2", r1, articulus::JointModel<T>::prismatic({ 0, 0, 1 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.0, 0.2, 0.0 } }, inertia2);
        model = model.with_gravity({ 0.2, -0.4, -9.81 });

        const int nv = model.nv();
        expect(nv == 4, "independent root branches nv == 4");
        const std::vector<T> q { 0.4, -0.5, 0.3, 0.15 };
        const std::vector<T> v { -0.6, 0.8, 0.5, -0.4 };
        const std::vector<T> tau { 1.2, -0.7, 0.9, 0.4 };

        articulus::Workspace<T> ws(model);
        articulus::DerivativeWorkspace<T> dws(model);
        articulus::JvpWorkspace<T> jws(model);
        std::vector<T> M(16), Minv(16), ddq_dq(16), ddq_dv(16), ddq_dtau(16);
        articulus::crba(model, ws, q.data(), M.data());
        articulus::inverse_mass_matrix(model, ws, q.data(), Minv.data());
        articulus::aba_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), ddq_dq.data(),
            ddq_dv.data(), ddq_dtau.data());

        // Off-diagonal 2x2 blocks between independent root branches must be identically zero.
        for (int i = 0; i < 2; ++i) {
            for (int j = 2; j < 4; ++j) {
                expect_near(M[static_cast<std::size_t>(i * 4 + j)], 0.0, 1e-14,
                    "independent root branches M block-diagonal");
                expect_near(Minv[static_cast<std::size_t>(i * 4 + j)], 0.0, 1e-14,
                    "independent root branches Minv block-diagonal");
                expect_near(ddq_dq[static_cast<std::size_t>(i * 4 + j)], 0.0, 1e-14,
                    "independent root branches ddq_dq block-diagonal");
                expect_near(ddq_dv[static_cast<std::size_t>(i * 4 + j)], 0.0, 1e-14,
                    "independent root branches ddq_dv block-diagonal");
                expect_near(ddq_dtau[static_cast<std::size_t>(i * 4 + j)], 0.0, 1e-14,
                    "independent root branches ddq_dtau block-diagonal");
                expect_near(ddq_dq[static_cast<std::size_t>(j * 4 + i)], 0.0, 1e-14,
                    "independent root branches ddq_dq lower block-diagonal");
            }
        }
        check_aba_derivatives(model, q, v, tau, " (independent root branches)");

        // JVP and VJP match the dense Jacobians.
        const std::vector<T> dq { 0.3, -0.2, 0.5, -0.1 };
        const std::vector<T> dv { -0.4, 0.6, -0.2, 0.3 };
        const std::vector<T> dtau { 0.2, 0.4, -0.5, 0.1 };
        articulus::VjpWorkspace<T> vws(model);
        std::vector<T> a(4), da(4);
        articulus::aba_jvp(model, ws, jws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
            dtau.data(), a.data(), da.data());
        for (int i = 0; i < 4; ++i) {
            T expected = 0.0;
            for (int j = 0; j < 4; ++j) {
                expected += ddq_dq[static_cast<std::size_t>(i * 4 + j)] * dq[j]
                    + ddq_dv[static_cast<std::size_t>(i * 4 + j)] * dv[j]
                    + ddq_dtau[static_cast<std::size_t>(i * 4 + j)] * dtau[j];
            }
            expect_near(da[i], expected, 1e-11, "independent root branches ABA JVP");
        }
        const std::vector<T> a_bar { 0.7, -0.3, 0.4, 0.9 };
        std::vector<T> q_bar(4), v_bar(4), tau_bar(4);
        articulus::aba_vjp(model, ws, vws, q.data(), v.data(), tau.data(), a_bar.data(), a.data(),
            tau_bar.data(), q_bar.data(), v_bar.data());
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < 4; ++i) {
            lhs += a_bar[i] * da[i];
            rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + tau_bar[i] * dtau[i];
        }
        expect_near(lhs, rhs, 1e-12, "independent root branches ABA JVP/VJP pairing");
    }

    // Dirty output buffers (+/- 1e30) for every scalar dense operator: catches any missing
    // zero-fills outside the sparsity pattern.
    void test_dirty_output_buffers_dense_operators()
    {
        using T = double;
        articulus::Model<T> model = models::branching_tree<T>();
        const int tip = model.add_frame("dirty_tip", model.num_bodies() - 1,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.1, -0.05, 0.08 } });
        const articulus::ContactSet<T> set(
            model, { { tip, articulus::ContactKind::Point, articulus::ReferenceFrame::Local } });
        const int nv = model.nv();
        const int m = set.force_dimension();
        const std::size_t N = static_cast<std::size_t>(nv);
        const std::size_t M = static_cast<std::size_t>(m);

        std::mt19937 rng(4242);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        articulus::random_configuration(model, rng, q.data());
        std::vector<T> v(N), a(N), tau(N);
        Random r(4243);
        for (std::size_t i = 0; i < N; ++i) {
            v[i] = r.uniform(-0.8, 0.8);
            a[i] = r.uniform(-0.8, 0.8);
            tau[i] = r.uniform(-0.8, 0.8);
        }

        const auto dirty = [](std::size_t size) {
            std::vector<T> buf(size);
            for (std::size_t i = 0; i < size; ++i) {
                buf[i] = (i % 2 == 0) ? T(1e30) : T(-1e30);
            }
            return buf;
        };
        const auto check_same
            = [](const std::vector<T>& clean, const std::vector<T>& from_dirty, const char* label) {
                  expect(clean.size() == from_dirty.size(), label);
                  for (std::size_t i = 0; i < clean.size(); ++i) {
                      expect_near(from_dirty[i], clean[i], 1e-12, label);
                  }
              };

        articulus::Workspace<T> ws(model);
        articulus::DerivativeWorkspace<T> dws(model);
        articulus::JvpWorkspace<T> jws(model);

        // crba
        {
            std::vector<T> c(N * N, 0.0), d = dirty(N * N);
            articulus::crba(model, ws, q.data(), c.data());
            articulus::crba(model, ws, q.data(), d.data());
            check_same(c, d, "dirty buffer: crba");
        }
        // inverse_mass_matrix
        {
            std::vector<T> c(N * N, 0.0), d = dirty(N * N);
            articulus::inverse_mass_matrix(model, ws, q.data(), c.data());
            articulus::inverse_mass_matrix(model, ws, q.data(), d.data());
            check_same(c, d, "dirty buffer: inverse_mass_matrix");
        }
        // rnea_derivatives (with mass matrix)
        {
            std::vector<T> cq(N * N, 0.0), cv(N * N, 0.0), cm(N * N, 0.0);
            std::vector<T> dq = dirty(N * N), dv = dirty(N * N), dm = dirty(N * N);
            articulus::rnea_derivatives(
                model, ws, dws, q.data(), v.data(), a.data(), cq.data(), cv.data(), cm.data());
            articulus::rnea_derivatives(
                model, ws, dws, q.data(), v.data(), a.data(), dq.data(), dv.data(), dm.data());
            check_same(cq, dq, "dirty buffer: rnea_derivatives dq");
            check_same(cv, dv, "dirty buffer: rnea_derivatives dv");
            check_same(cm, dm, "dirty buffer: rnea_derivatives M");
        }
        // aba_derivatives
        {
            std::vector<T> cq(N * N, 0.0), cv(N * N, 0.0), ct(N * N, 0.0);
            std::vector<T> dq = dirty(N * N), dv = dirty(N * N), dt = dirty(N * N);
            articulus::aba_derivatives(
                model, ws, dws, q.data(), v.data(), tau.data(), cq.data(), cv.data(), ct.data());
            articulus::aba_derivatives(
                model, ws, dws, q.data(), v.data(), tau.data(), dq.data(), dv.data(), dt.data());
            check_same(cq, dq, "dirty buffer: aba_derivatives dq");
            check_same(cv, dv, "dirty buffer: aba_derivatives dv");
            check_same(ct, dt, "dirty buffer: aba_derivatives dtau");
        }
        // body_jacobian, frame_jacobian, and their time derivatives
        {
            std::vector<T> c(6 * N, 0.0), d = dirty(6 * N);
            articulus::body_jacobian(model, ws, q.data(), model.num_bodies() - 1, c.data(),
                articulus::ReferenceFrame::World);
            articulus::body_jacobian(model, ws, q.data(), model.num_bodies() - 1, d.data(),
                articulus::ReferenceFrame::World);
            check_same(c, d, "dirty buffer: body_jacobian");

            std::fill(c.begin(), c.end(), 0.0);
            d = dirty(6 * N);
            articulus::frame_jacobian(
                model, ws, q.data(), tip, c.data(), articulus::ReferenceFrame::LocalWorldAligned);
            articulus::frame_jacobian(
                model, ws, q.data(), tip, d.data(), articulus::ReferenceFrame::LocalWorldAligned);
            check_same(c, d, "dirty buffer: frame_jacobian");

            std::fill(c.begin(), c.end(), 0.0);
            d = dirty(6 * N);
            articulus::body_jacobian_time_derivative(model, ws, q.data(), v.data(),
                model.num_bodies() - 1, c.data(), articulus::ReferenceFrame::Local);
            articulus::body_jacobian_time_derivative(model, ws, q.data(), v.data(),
                model.num_bodies() - 1, d.data(), articulus::ReferenceFrame::Local);
            check_same(c, d, "dirty buffer: body_jacobian_time_derivative");

            std::fill(c.begin(), c.end(), 0.0);
            d = dirty(6 * N);
            articulus::frame_jacobian_time_derivative(
                model, ws, q.data(), v.data(), tip, c.data(), articulus::ReferenceFrame::World);
            articulus::frame_jacobian_time_derivative(
                model, ws, q.data(), v.data(), tip, d.data(), articulus::ReferenceFrame::World);
            check_same(c, d, "dirty buffer: frame_jacobian_time_derivative");
        }
        // coriolis_matrix & centroidal_momentum_matrix
        {
            std::vector<T> c(N * N, 0.0), d = dirty(N * N);
            articulus::coriolis_matrix(model, ws, dws, q.data(), v.data(), c.data());
            articulus::coriolis_matrix(model, ws, dws, q.data(), v.data(), d.data());
            check_same(c, d, "dirty buffer: coriolis_matrix");

            std::vector<T> ca(6 * N, 0.0), da = dirty(6 * N);
            articulus::centroidal_map(model, ws, q.data(), ca.data());
            articulus::centroidal_map(model, ws, q.data(), da.data());
            check_same(ca, da, "dirty buffer: centroidal_map");
        }
        // contact_jacobian, delassus, constrained_aba_derivatives, impulse_dynamics_derivatives
        {
            std::vector<T> cj(M * N, 0.0), dj = dirty(M * N);
            articulus::contact_jacobian(model, ws, set, q.data(), cj.data());
            articulus::contact_jacobian(model, ws, set, q.data(), dj.data());
            check_same(cj, dj, "dirty buffer: contact_jacobian");

            std::vector<T> cg(M * M, 0.0), dg = dirty(M * M);
            articulus::delassus(model, ws, set, q.data(), cg.data());
            articulus::delassus(model, ws, set, q.data(), dg.data());
            check_same(cg, dg, "dirty buffer: delassus");

            articulus::ConstraintSettings<T> cfg;
            cfg.solver = articulus::ConstraintSolver::Direct;
            std::vector<T> ca(N, 0.0), cl(M, 0.0), da_out = dirty(N), dl_out = dirty(M);
            std::vector<T> cadq(N * N, 0.0), cadv(N * N, 0.0), cadt(N * N, 0.0);
            std::vector<T> cldq(M * N, 0.0), cldv(M * N, 0.0), cldt(M * N, 0.0);
            std::vector<T> dadq = dirty(N * N), dadv = dirty(N * N), dadt = dirty(N * N);
            std::vector<T> dldq = dirty(M * N), dldv = dirty(M * N), dldt = dirty(M * N);
            articulus::constrained_aba_derivatives(model, ws, dws, jws, set, q.data(), v.data(),
                tau.data(), cfg, ca.data(), cl.data(), cadq.data(), cadv.data(), cadt.data(),
                cldq.data(), cldv.data(), cldt.data());
            articulus::constrained_aba_derivatives(model, ws, dws, jws, set, q.data(), v.data(),
                tau.data(), cfg, da_out.data(), dl_out.data(), dadq.data(), dadv.data(),
                dadt.data(), dldq.data(), dldv.data(), dldt.data());
            check_same(cadq, dadq, "dirty buffer: constrained_aba_derivatives dadq");
            check_same(cadv, dadv, "dirty buffer: constrained_aba_derivatives dadv");
            check_same(cadt, dadt, "dirty buffer: constrained_aba_derivatives dadtau");
            check_same(cldq, dldq, "dirty buffer: constrained_aba_derivatives dldq");
            check_same(cldv, dldv, "dirty buffer: constrained_aba_derivatives dldv");
            check_same(cldt, dldt, "dirty buffer: constrained_aba_derivatives dldtau");

            std::vector<T> cvp(N, 0.0), cimp(M, 0.0), dvp = dirty(N), dimp = dirty(M);
            std::vector<T> cvdq(N * N, 0.0), cvdv(N * N, 0.0), cidq(M * N, 0.0), cidv(M * N, 0.0);
            std::vector<T> dvdq = dirty(N * N), dvdv = dirty(N * N), didq = dirty(M * N),
                           didv = dirty(M * N);
            articulus::impulse_dynamics_derivatives(model, ws, dws, jws, set, q.data(), v.data(),
                0.25, cfg, cvp.data(), cimp.data(), cvdq.data(), cvdv.data(), cidq.data(),
                cidv.data());
            articulus::impulse_dynamics_derivatives(model, ws, dws, jws, set, q.data(), v.data(),
                0.25, cfg, dvp.data(), dimp.data(), dvdq.data(), dvdv.data(), didq.data(),
                didv.data());
            check_same(cvdq, dvdq, "dirty buffer: impulse_dynamics_derivatives dvdq");
            check_same(cvdv, dvdv, "dirty buffer: impulse_dynamics_derivatives dvdv");
            check_same(cidq, didq, "dirty buffer: impulse_dynamics_derivatives dimpdq");
            check_same(cidv, didv, "dirty buffer: impulse_dynamics_derivatives dimpdv");
        }
        // step_derivatives
        {
            std::vector<T> cqn(static_cast<std::size_t>(model.nq()), 0.0), cvn(N, 0.0);
            std::vector<T> dqn = dirty(static_cast<std::size_t>(model.nq())), dvn = dirty(N);
            std::vector<T> cqq(N * N, 0.0), cqv(N * N, 0.0), cqt(N * N, 0.0);
            std::vector<T> cvq(N * N, 0.0), cvv(N * N, 0.0), cvt(N * N, 0.0);
            std::vector<T> dqq = dirty(N * N), dqv = dirty(N * N), dqt = dirty(N * N);
            std::vector<T> dvq = dirty(N * N), dvv = dirty(N * N), dvt = dirty(N * N);
            articulus::step_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), 0.01,
                cqn.data(), cvn.data(), cqq.data(), cqv.data(), cqt.data(), cvq.data(), cvv.data(),
                cvt.data());
            articulus::step_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), 0.01,
                dqn.data(), dvn.data(), dqq.data(), dqv.data(), dqt.data(), dvq.data(), dvv.data(),
                dvt.data());
            check_same(cqq, dqq, "dirty buffer: step_derivatives dq_dq");
            check_same(cqv, dqv, "dirty buffer: step_derivatives dq_dv");
            check_same(cqt, dqt, "dirty buffer: step_derivatives dq_dtau");
            check_same(cvq, dvq, "dirty buffer: step_derivatives dv_dq");
            check_same(cvv, dvv, "dirty buffer: step_derivatives dv_dv");
            check_same(cvt, dvt, "dirty buffer: step_derivatives dv_dtau");
        }
    }

    // step_derivatives primals and dense Jacobians match step, step_jvp column-by-column, and
    // central finite differences on both fixed-base and floating-base models.
    void test_step_derivatives_vs_jvp_and_fd()
    {
        for (const auto& model :
            { models::branching_tree<double>(), models::floating_hinge<double>() }) {
            const int nq = model.nq(), nv = model.nv();
            const std::size_t N = static_cast<std::size_t>(nv);
            std::mt19937_64 rng(7101);
            std::uniform_real_distribution<double> dist(-0.6, 0.6);
            std::vector<double> q(static_cast<std::size_t>(nq)), v(N), tau(N);
            articulus::random_configuration(model, rng, q.data());
            for (std::size_t i = 0; i < N; ++i) {
                v[i] = dist(rng);
                tau[i] = dist(rng);
            }
            const double dt = 0.015;
            articulus::Workspace<double> ws(model);
            articulus::DerivativeWorkspace<double> dws(model);
            articulus::JvpWorkspace<double> jws(model);

            std::vector<double> qn(static_cast<std::size_t>(nq)), vn(N);
            std::vector<double> qn_ref(static_cast<std::size_t>(nq)), vn_ref(N);
            std::vector<double> dqq(N * N), dqv(N * N), dqt(N * N);
            std::vector<double> dvq(N * N), dvv(N * N), dvt(N * N);
            articulus::step(
                model, ws, q.data(), v.data(), tau.data(), dt, qn_ref.data(), vn_ref.data());
            articulus::step_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), dt,
                qn.data(), vn.data(), dqq.data(), dqv.data(), dqt.data(), dvq.data(), dvv.data(),
                dvt.data());
            expect_all_near_relative(qn, qn_ref, 1e-12, "step_derivatives q_next");
            expect_all_near_relative(vn, vn_ref, 1e-12, "step_derivatives v_next");

            std::vector<double> zeros(N, 0.0), e(N, 0.0);
            std::vector<double> qn_j(static_cast<std::size_t>(nq)), vn_j(N), dqn_j(N), dvn_j(N);
            const double eps = 1e-6;
            std::vector<double> qp(static_cast<std::size_t>(nq)), qm(static_cast<std::size_t>(nq));
            std::vector<double> vp(N), vm(N), taup(N), taum(N);
            std::vector<double> qnp(static_cast<std::size_t>(nq)),
                qnm(static_cast<std::size_t>(nq));
            std::vector<double> vnp(N), vnm(N), dq_fd(N);

            for (int col = 0; col < nv; ++col) {
                std::fill(e.begin(), e.end(), 0.0);
                e[static_cast<std::size_t>(col)] = 1.0;

                // dq column
                articulus::step_jvp(model, ws, jws, q.data(), v.data(), tau.data(), e.data(),
                    zeros.data(), zeros.data(), dt, qn_j.data(), vn_j.data(), dqn_j.data(),
                    dvn_j.data());
                articulus::integrate(model, q.data(), e.data(), eps, qp.data());
                articulus::integrate(model, q.data(), e.data(), -eps, qm.data());
                articulus::step(
                    model, ws, qp.data(), v.data(), tau.data(), dt, qnp.data(), vnp.data());
                articulus::step(
                    model, ws, qm.data(), v.data(), tau.data(), dt, qnm.data(), vnm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dqq[idx], dqn_j[row], 1e-10 * std::max(1.0, std::abs(dqn_j[row])),
                        "step_derivatives dq_dq vs jvp");
                    expect_near(dvq[idx], dvn_j[row], 1e-10 * std::max(1.0, std::abs(dvn_j[row])),
                        "step_derivatives dv_dq vs jvp");
                    const double q_fd = dq_fd[row] / (2.0 * eps);
                    const double v_fd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqq[idx], q_fd, 1e-5 * std::max(1.0, std::abs(q_fd)),
                        "step_derivatives dq_dq vs FD");
                    expect_near(dvq[idx], v_fd, 1e-5 * std::max(1.0, std::abs(v_fd)),
                        "step_derivatives dv_dq vs FD");
                }

                // dv column
                articulus::step_jvp(model, ws, jws, q.data(), v.data(), tau.data(), zeros.data(),
                    e.data(), zeros.data(), dt, qn_j.data(), vn_j.data(), dqn_j.data(),
                    dvn_j.data());
                vp = v;
                vm = v;
                vp[col] += eps;
                vm[col] -= eps;
                articulus::step(
                    model, ws, q.data(), vp.data(), tau.data(), dt, qnp.data(), vnp.data());
                articulus::step(
                    model, ws, q.data(), vm.data(), tau.data(), dt, qnm.data(), vnm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dqv[idx], dqn_j[row], 1e-10 * std::max(1.0, std::abs(dqn_j[row])),
                        "step_derivatives dq_dv vs jvp");
                    expect_near(dvv[idx], dvn_j[row], 1e-10 * std::max(1.0, std::abs(dvn_j[row])),
                        "step_derivatives dv_dv vs jvp");
                    const double q_fd = dq_fd[row] / (2.0 * eps);
                    const double v_fd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqv[idx], q_fd, 1e-5 * std::max(1.0, std::abs(q_fd)),
                        "step_derivatives dq_dv vs FD");
                    expect_near(dvv[idx], v_fd, 1e-5 * std::max(1.0, std::abs(v_fd)),
                        "step_derivatives dv_dv vs FD");
                }

                // dtau column
                articulus::step_jvp(model, ws, jws, q.data(), v.data(), tau.data(), zeros.data(),
                    zeros.data(), e.data(), dt, qn_j.data(), vn_j.data(), dqn_j.data(),
                    dvn_j.data());
                taup = tau;
                taum = tau;
                taup[col] += eps;
                taum[col] -= eps;
                articulus::step(
                    model, ws, q.data(), v.data(), taup.data(), dt, qnp.data(), vnp.data());
                articulus::step(
                    model, ws, q.data(), v.data(), taum.data(), dt, qnm.data(), vnm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dqt[idx], dqn_j[row], 1e-10 * std::max(1.0, std::abs(dqn_j[row])),
                        "step_derivatives dq_dtau vs jvp");
                    expect_near(dvt[idx], dvn_j[row], 1e-10 * std::max(1.0, std::abs(dvn_j[row])),
                        "step_derivatives dv_dtau vs jvp");
                    const double q_fd = dq_fd[row] / (2.0 * eps);
                    const double v_fd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqt[idx], q_fd, 1e-5 * std::max(1.0, std::abs(q_fd)),
                        "step_derivatives dq_dtau vs FD");
                    expect_near(dvt[idx], v_fd, 1e-5 * std::max(1.0, std::abs(v_fd)),
                        "step_derivatives dv_dtau vs FD");
                }
            }
        }
    }

    // constrained_step_derivatives matches constrained_step, constrained_step_jvp column-by-column,
    // and central finite differences for both Direct and Recursive solvers.
    void test_constrained_step_derivatives_vs_jvp_and_fd()
    {
        auto model = models::floating_hinge<double>();
        const int foot = model.add_frame("foot_c", model.num_bodies() - 1,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.0, 0.0, -0.1 } });
        const articulus::ContactSet<double> set(model,
            { { foot, articulus::ContactKind::Point,
                articulus::ReferenceFrame::LocalWorldAligned } });
        const int nq = model.nq(), nv = model.nv(), mc = set.force_dimension();
        const std::size_t N = static_cast<std::size_t>(nv), M = static_cast<std::size_t>(mc);

        std::mt19937_64 rng(7102);
        std::uniform_real_distribution<double> dist(-0.5, 0.5);
        std::vector<double> q(static_cast<std::size_t>(nq)), v(N), tau(N);
        articulus::random_configuration(model, rng, q.data());
        for (std::size_t i = 0; i < N; ++i) {
            v[i] = dist(rng);
            tau[i] = dist(rng);
        }
        const double dt = 0.01;
        articulus::Workspace<double> ws(model);
        articulus::DerivativeWorkspace<double> dws(model);
        articulus::JvpWorkspace<double> jws(model);

        for (const auto solver :
            { articulus::ConstraintSolver::Direct, articulus::ConstraintSolver::Recursive }) {
            articulus::ConstraintSettings<double> settings;
            settings.solver = solver;
            settings.mu = 1e-2;
            settings.tolerance = 1e-13;
            settings.max_iterations = 200;

            std::vector<double> qn(static_cast<std::size_t>(nq)), vn(N), lam(M);
            std::vector<double> qn_ref(static_cast<std::size_t>(nq)), vn_ref(N), lam_ref(M);
            std::vector<double> dqq(N * N), dqv(N * N), dqt(N * N);
            std::vector<double> dvq(N * N), dvv(N * N), dvt(N * N);
            std::vector<double> dlq(M * N), dlv(M * N), dlt(M * N);
            articulus::constrained_step(model, ws, set, q.data(), v.data(), tau.data(), dt,
                settings, qn_ref.data(), vn_ref.data(), lam_ref.data());
            articulus::constrained_step_derivatives(model, ws, dws, jws, set, q.data(), v.data(),
                tau.data(), dt, settings, qn.data(), vn.data(), lam.data(), dqq.data(), dqv.data(),
                dqt.data(), dvq.data(), dvv.data(), dvt.data(), dlq.data(), dlv.data(), dlt.data());
            expect_all_near_relative(qn, qn_ref, 1e-11, "constrained_step_derivatives q_next");
            expect_all_near_relative(vn, vn_ref, 1e-11, "constrained_step_derivatives v_next");
            expect_all_near_relative(lam, lam_ref, 1e-11, "constrained_step_derivatives lambda");

            std::vector<double> zeros(N, 0.0), e(N, 0.0);
            std::vector<double> qn_j(static_cast<std::size_t>(nq)), vn_j(N), lam_j(M);
            std::vector<double> dqn_j(N), dvn_j(N), dlam_j(M);
            const double eps = 1e-6;
            std::vector<double> qp(static_cast<std::size_t>(nq)), qm(static_cast<std::size_t>(nq));
            std::vector<double> qnp(static_cast<std::size_t>(nq)),
                qnm(static_cast<std::size_t>(nq));
            std::vector<double> vnp(N), vnm(N), lamp(M), lamm(M), dq_fd(N);

            for (int col = 0; col < nv; ++col) {
                std::fill(e.begin(), e.end(), 0.0);
                e[static_cast<std::size_t>(col)] = 1.0;

                // dq column vs JVP and FD
                articulus::constrained_step_jvp(model, ws, jws, set, q.data(), v.data(), tau.data(),
                    e.data(), zeros.data(), zeros.data(), dt, settings, qn_j.data(), vn_j.data(),
                    lam_j.data(), dqn_j.data(), dvn_j.data(), dlam_j.data());
                articulus::integrate(model, q.data(), e.data(), eps, qp.data());
                articulus::integrate(model, q.data(), e.data(), -eps, qm.data());
                articulus::constrained_step(model, ws, set, qp.data(), v.data(), tau.data(), dt,
                    settings, qnp.data(), vnp.data(), lamp.data());
                articulus::constrained_step(model, ws, set, qm.data(), v.data(), tau.data(), dt,
                    settings, qnm.data(), vnm.data(), lamm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dqq[idx], dqn_j[row], 1e-9 * std::max(1.0, std::abs(dqn_j[row])),
                        "constrained_step_derivatives dq_dq vs jvp");
                    expect_near(dvq[idx], dvn_j[row], 1e-9 * std::max(1.0, std::abs(dvn_j[row])),
                        "constrained_step_derivatives dv_dq vs jvp");
                    const double q_fd = dq_fd[row] / (2.0 * eps);
                    const double v_fd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqq[idx], q_fd, 2e-5 * std::max(1.0, std::abs(q_fd)),
                        "constrained_step_derivatives dq_dq vs FD");
                    expect_near(dvq[idx], v_fd, 2e-5 * std::max(1.0, std::abs(v_fd)),
                        "constrained_step_derivatives dv_dq vs FD");
                }
                for (int row = 0; row < mc; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dlq[idx], dlam_j[row], 1e-9 * std::max(1.0, std::abs(dlam_j[row])),
                        "constrained_step_derivatives dlam_dq vs jvp");
                    const double l_fd = (lamp[row] - lamm[row]) / (2.0 * eps);
                    expect_near(dlq[idx], l_fd, 2e-5 * std::max(1.0, std::abs(l_fd)),
                        "constrained_step_derivatives dlam_dq vs FD");
                }

                // dv column vs JVP
                articulus::constrained_step_jvp(model, ws, jws, set, q.data(), v.data(), tau.data(),
                    zeros.data(), e.data(), zeros.data(), dt, settings, qn_j.data(), vn_j.data(),
                    lam_j.data(), dqn_j.data(), dvn_j.data(), dlam_j.data());
                for (int row = 0; row < nv; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dqv[idx], dqn_j[row], 1e-9 * std::max(1.0, std::abs(dqn_j[row])),
                        "constrained_step_derivatives dq_dv vs jvp");
                    expect_near(dvv[idx], dvn_j[row], 1e-9 * std::max(1.0, std::abs(dvn_j[row])),
                        "constrained_step_derivatives dv_dv vs jvp");
                }
                for (int row = 0; row < mc; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dlv[idx], dlam_j[row], 1e-9 * std::max(1.0, std::abs(dlam_j[row])),
                        "constrained_step_derivatives dlam_dv vs jvp");
                }

                // dtau column vs JVP
                articulus::constrained_step_jvp(model, ws, jws, set, q.data(), v.data(), tau.data(),
                    zeros.data(), zeros.data(), e.data(), dt, settings, qn_j.data(), vn_j.data(),
                    lam_j.data(), dqn_j.data(), dvn_j.data(), dlam_j.data());
                for (int row = 0; row < nv; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dqt[idx], dqn_j[row], 1e-9 * std::max(1.0, std::abs(dqn_j[row])),
                        "constrained_step_derivatives dq_dtau vs jvp");
                    expect_near(dvt[idx], dvn_j[row], 1e-9 * std::max(1.0, std::abs(dvn_j[row])),
                        "constrained_step_derivatives dv_dtau vs jvp");
                }
                for (int row = 0; row < mc; ++row) {
                    const std::size_t idx = static_cast<std::size_t>(row) * N + col;
                    expect_near(dlt[idx], dlam_j[row], 1e-9 * std::max(1.0, std::abs(dlam_j[row])),
                        "constrained_step_derivatives dlam_dtau vs jvp");
                }
            }
        }
    }

    TestCases cases()
    {
        return {
            { "rnea_derivatives_chain", [] { test_rnea_derivatives_chain(); } },
            { "rnea_derivatives_branching_tree", [] { test_rnea_derivatives_branching_tree(); } },
            { "rnea_derivatives_homogeneity", [] { test_rnea_derivatives_homogeneity(); } },
            { "rnea_derivatives_external_forces", [] { test_rnea_derivatives_external_forces(); } },
            { "rnea_derivatives_with_mass_matrix",
                [] { test_rnea_derivatives_with_mass_matrix(); } },
            { "inverse_mass_matrix_inverts_crba", [] { test_inverse_mass_matrix_inverts_crba(); } },
            { "aba_derivatives_chain", [] { test_aba_derivatives_chain(); } },
            { "aba_derivatives_branching_tree", [] { test_aba_derivatives_branching_tree(); } },
            { "aba_derivatives_float_wide_chain", [] { test_aba_derivatives_float_wide_chain(); } },
            { "independent_fixed_base_root_branches",
                [] { test_independent_fixed_base_root_branches(); } },
            { "dirty_output_buffers_dense_operators",
                [] { test_dirty_output_buffers_dense_operators(); } },
            { "step_derivatives_vs_jvp_and_fd", [] { test_step_derivatives_vs_jvp_and_fd(); } },
            { "constrained_step_derivatives_vs_jvp_and_fd",
                [] { test_constrained_step_derivatives_vs_jvp_and_fd(); } },
            { "far_from_origin_invariance<float>",
                [] { test_far_from_origin_invariance<float>(false); } },
            { "far_from_origin_invariance<double>",
                [] { test_far_from_origin_invariance<double>(false); } },
            { "far_from_origin_invariance_fixed_prefix<float>",
                [] { test_far_from_origin_invariance<float>(true); } },
        };
    }

} // namespace articulus_test::scalar_derivatives
