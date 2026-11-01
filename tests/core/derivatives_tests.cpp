#include <articulus/articulus.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>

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

    TestCases cases()
    {
        return {
            { "rnea_derivatives_chain", [] { test_rnea_derivatives_chain(); } },
            { "rnea_derivatives_branching_tree", [] { test_rnea_derivatives_branching_tree(); } },
            { "rnea_derivatives_homogeneity", [] { test_rnea_derivatives_homogeneity(); } },
            { "rnea_derivatives_external_forces", [] { test_rnea_derivatives_external_forces(); } },
            { "inverse_mass_matrix_inverts_crba", [] { test_inverse_mass_matrix_inverts_crba(); } },
            { "aba_derivatives_chain", [] { test_aba_derivatives_chain(); } },
            { "aba_derivatives_branching_tree", [] { test_aba_derivatives_branching_tree(); } },
            { "aba_derivatives_float_wide_chain", [] { test_aba_derivatives_float_wide_chain(); } },
        };
    }

} // namespace articulus_test::scalar_derivatives
