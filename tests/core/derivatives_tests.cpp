#include <articulus/articulus.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/crba_derivatives.hpp>
#include <articulus/algorithm/crba_jvp.hpp>
#include <articulus/algorithm/crba_mvp.hpp>
#include <articulus/algorithm/crba_vjp.hpp>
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

    // Analytical (closed-form) derivatives of RNEA and ABA, and the
    // recursive mass-matrix inverse aba_derivatives() reuses. Cross-checked
    // against central finite differences of the primal algorithms - an
    // independent oracle from the derivation itself, the same role the
    // existing "RNEA gravity gradient" and "RNEA mass matrix" checks above
    // play for RNEA's own q-derivative and dtau/da.
    void test_analytical_derivatives()
    {
        using T = double;
        articulus::Model<T> chain = make_scalar_chain();
        chain.set_gravity({ 0.7, -3.2, -9.1 });
        const int nv = chain.nv();
        const int nq = chain.nq();

        Random random(0x8c1a5e93ULL);
        std::vector<T> q(static_cast<std::size_t>(nq));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> a(static_cast<std::size_t>(nv));
        std::vector<T> tau(static_cast<std::size_t>(nv));
        for (int i = 0; i < nq; ++i) {
            q[static_cast<std::size_t>(i)] = random.uniform(-2.0, 2.0);
        }
        for (int i = 0; i < nv; ++i) {
            v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            tau[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
        }

        articulus::Workspace<T> workspace(chain);
        articulus::DerivativeWorkspace<T> derivatives(chain);
        std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::rnea_derivatives(chain, workspace, derivatives, q.data(), v.data(), a.data(),
            dtau_dq.data(), dtau_dv.data());

        const T epsilon = articulus::math::constants<T>::finite_difference_step;
        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(nv));
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            articulus::rnea(
                chain, plus_workspace, q_plus.data(), v.data(), a.data(), tau_plus.data());
            articulus::rnea(
                chain, minus_workspace, q_minus.data(), v.data(), a.data(), tau_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_v_plus(static_cast<std::size_t>(nv));
            std::vector<T> tau_v_minus(static_cast<std::size_t>(nv));
            articulus::rnea(
                chain, plus_workspace, q.data(), v_plus.data(), a.data(), tau_v_plus.data());
            articulus::rnea(
                chain, minus_workspace, q.data(), v_minus.data(), a.data(), tau_v_minus.data());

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

        // dtau/da is exactly the mass matrix M (RNEA is linear in a), and
        // crba_derivatives()'s Minv must invert it - reuse the same
        // "mass matrix via RNEA columns" construction the test above uses
        // for M itself, so this checks crba_derivatives() against an
        // oracle built by a completely different route (RNEA, not CRBA or
        // ABA's own articulated-inertia machinery). Gravity is nonzero here
        // (set above, for the derivative checks), so each column must
        // subtract the zero-acceleration baseline RNEA(q,0,0) - otherwise
        // every column picks up the same constant gravity-bias term and
        // this is no longer a mass-matrix column at all: M(q)e_j =
        // RNEA(q,v,e_j) - RNEA(q,v,0), not RNEA(q,v,e_j) alone.
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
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
        std::vector<T> minv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba_derivatives(chain, workspace, q.data(), minv.data());
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                T sum { };
                for (int k = 0; k < nv; ++k) {
                    sum += minv[static_cast<std::size_t>(row) * nv + k]
                        * mass_matrix[static_cast<std::size_t>(k) * nv + column];
                }
                expect_near(sum, row == column ? T(1) : T(0), 1e-8, "crba_derivatives Minv * M");
            }
        }

        // A branching tree, where M has a genuinely zero (sibling) block
        // that Minv does not - see make_scalar_branch().
        articulus::Model<T> branch = make_scalar_branch();
        const int branch_nv = branch.nv();
        std::vector<T> branch_q(static_cast<std::size_t>(branch.nq()));
        for (int i = 0; i < branch.nq(); ++i) {
            branch_q[static_cast<std::size_t>(i)] = random.uniform(-1.5, 1.5);
        }
        articulus::Workspace<T> branch_workspace(branch);
        std::vector<T> branch_M(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_minv(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        articulus::crba(branch, branch_workspace, branch_q.data(), branch_M.data());
        articulus::crba_derivatives(branch, branch_workspace, branch_q.data(), branch_minv.data());
        for (int row = 0; row < branch_nv; ++row) {
            for (int column = 0; column < branch_nv; ++column) {
                T sum { };
                for (int k = 0; k < branch_nv; ++k) {
                    sum += branch_minv[static_cast<std::size_t>(row) * branch_nv + k]
                        * branch_M[static_cast<std::size_t>(k) * branch_nv + column];
                }
                expect_near(sum, row == column ? T(1) : T(0), 1e-8,
                    "crba_derivatives Minv * M (branching tree)");
            }
        }

        // A fixed (zero-DoF) body in the middle of a chain: descendants below
        // it must still see their ancestors' contribution to Minv.
        {
            articulus::Model<T> fixed_mid;
            fixed_mid.add_root("root");
            const auto add_joint
                = [&](const char* name, int parent, const articulus::JointModel<T>& joint) {
                      const articulus::Mat3<T> inertia_com { 1.0, 0.02, 0.01, 0.02, 1.2, 0.03, 0.01,
                          0.03, 1.4 };
                      return fixed_mid.add_body(name, parent, joint,
                          articulus::SE3<T> { random.rotation(0.7), random.vector(-0.5, 0.5) },
                          articulus::SpatialInertia<T>::from_com(
                              0.9, random.vector(-0.2, 0.2), inertia_com));
                  };
            const int first
                = add_joint("first", 0, articulus::JointModel<T>::revolute(random.axis()));
            const int fixed = add_joint("fixed", first, articulus::JointModel<T>::fixed());
            const int second
                = add_joint("second", fixed, articulus::JointModel<T>::revolute(random.axis()));
            const int third
                = add_joint("third", second, articulus::JointModel<T>::prismatic(random.axis()));
            add_joint("side", fixed, articulus::JointModel<T>::revolute(random.axis()));
            (void)third;
            const int fixed_nv = fixed_mid.nv();
            std::vector<T> fixed_q(static_cast<std::size_t>(fixed_mid.nq()));
            for (auto& value : fixed_q) {
                value = random.uniform(-1.5, 1.5);
            }
            articulus::Workspace<T> fixed_workspace(fixed_mid);
            std::vector<T> fixed_M(static_cast<std::size_t>(fixed_nv) * fixed_nv);
            std::vector<T> fixed_minv(static_cast<std::size_t>(fixed_nv) * fixed_nv);
            articulus::crba(fixed_mid, fixed_workspace, fixed_q.data(), fixed_M.data());
            articulus::crba_derivatives(
                fixed_mid, fixed_workspace, fixed_q.data(), fixed_minv.data());
            for (int row = 0; row < fixed_nv; ++row) {
                for (int column = 0; column < fixed_nv; ++column) {
                    T sum { };
                    for (int k = 0; k < fixed_nv; ++k) {
                        sum += fixed_minv[static_cast<std::size_t>(row) * fixed_nv + k]
                            * fixed_M[static_cast<std::size_t>(k) * fixed_nv + column];
                    }
                    expect_near(sum, row == column ? T(1) : T(0), 1e-8,
                        "crba_derivatives Minv * M (fixed body mid-chain)");
                }
            }
        }

        // rnea_derivatives()/aba_derivatives() on the branching tree too -
        // a pure chain can't exercise the backward pass's ancestor-range /
        // subtree-range dual restriction (every pair of joints in a chain
        // is already an ancestor/descendant pair, so a bug that dropped the
        // subtree-range half entirely could still pass a chain-only check).
        branch.set_gravity({ -1.1, 0.4, -8.9 });
        std::vector<T> branch_v(static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_a(static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_tau(static_cast<std::size_t>(branch_nv));
        for (int i = 0; i < branch_nv; ++i) {
            branch_v[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            branch_a[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
            branch_tau[static_cast<std::size_t>(i)] = random.uniform(-1.0, 1.0);
        }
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
            std::vector<T> other_q = branch_q;
            std::vector<T> other_v = branch_v;
            std::vector<T> other_a = branch_a;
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
        articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives, branch_q.data(),
            branch_v.data(), branch_a.data(), branch_dtau_dq.data(), branch_dtau_dv.data());

        for (int column = 0; column < branch_nv; ++column) {
            std::vector<T> q_plus = branch_q;
            std::vector<T> q_minus = branch_q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_minus(static_cast<std::size_t>(branch_nv));
            articulus::Workspace<T> branch_plus_workspace(branch);
            articulus::Workspace<T> branch_minus_workspace(branch);
            articulus::rnea(branch, branch_plus_workspace, q_plus.data(), branch_v.data(),
                branch_a.data(), tau_plus.data());
            articulus::rnea(branch, branch_minus_workspace, q_minus.data(), branch_v.data(),
                branch_a.data(), tau_minus.data());

            std::vector<T> v_plus = branch_v;
            std::vector<T> v_minus = branch_v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> tau_v_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_v_minus(static_cast<std::size_t>(branch_nv));
            articulus::rnea(branch, branch_plus_workspace, branch_q.data(), v_plus.data(),
                branch_a.data(), tau_v_plus.data());
            articulus::rnea(branch, branch_minus_workspace, branch_q.data(), v_minus.data(),
                branch_a.data(), tau_v_minus.data());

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

        // Euler's theorem: the bias force is quadratic in v, so (dtau/dv) v equals
        // 2 (RNEA(q,v,a) - RNEA(q,0,a)) exactly, with no finite-difference step.
        {
            std::vector<T> zero_velocity(static_cast<std::size_t>(branch_nv), T(0));
            std::vector<T> tau_full(static_cast<std::size_t>(branch_nv));
            std::vector<T> tau_static(static_cast<std::size_t>(branch_nv));
            articulus::rnea(branch, branch_workspace, branch_q.data(), branch_v.data(),
                branch_a.data(), tau_full.data());
            articulus::rnea(branch, branch_workspace, branch_q.data(), zero_velocity.data(),
                branch_a.data(), tau_static.data());
            for (int row = 0; row < branch_nv; ++row) {
                T product { };
                for (int column = 0; column < branch_nv; ++column) {
                    product += branch_dtau_dv[static_cast<std::size_t>(row) * branch_nv + column]
                        * branch_v[static_cast<std::size_t>(column)];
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
        {
            std::vector<articulus::SpatialForce<T>> external(
                static_cast<std::size_t>(branch.num_bodies()));
            for (auto& force : external) {
                force.torque = random.vector(-1.0, 1.0);
                force.force = random.vector(-1.0, 1.0);
            }
            std::vector<T> ext_dq(static_cast<std::size_t>(branch_nv) * branch_nv);
            std::vector<T> ext_dv(static_cast<std::size_t>(branch_nv) * branch_nv);
            articulus::rnea_derivatives(branch, branch_workspace, branch_derivatives,
                branch_q.data(), branch_v.data(), branch_a.data(), external.data(), ext_dq.data(),
                ext_dv.data());
            for (int column = 0; column < branch_nv; ++column) {
                std::vector<T> q_plus = branch_q, q_minus = branch_q;
                std::vector<T> v_plus = branch_v, v_minus = branch_v;
                q_plus[static_cast<std::size_t>(column)] += epsilon;
                q_minus[static_cast<std::size_t>(column)] -= epsilon;
                v_plus[static_cast<std::size_t>(column)] += epsilon;
                v_minus[static_cast<std::size_t>(column)] -= epsilon;
                std::vector<T> tq_plus(static_cast<std::size_t>(branch_nv));
                std::vector<T> tq_minus(static_cast<std::size_t>(branch_nv));
                std::vector<T> tv_plus(static_cast<std::size_t>(branch_nv));
                std::vector<T> tv_minus(static_cast<std::size_t>(branch_nv));
                articulus::rnea(branch, branch_workspace, q_plus.data(), branch_v.data(),
                    branch_a.data(), external.data(), tq_plus.data());
                articulus::rnea(branch, branch_workspace, q_minus.data(), branch_v.data(),
                    branch_a.data(), external.data(), tq_minus.data());
                articulus::rnea(branch, branch_workspace, branch_q.data(), v_plus.data(),
                    branch_a.data(), external.data(), tv_plus.data());
                articulus::rnea(branch, branch_workspace, branch_q.data(), v_minus.data(),
                    branch_a.data(), external.data(), tv_minus.data());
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

        std::vector<T> branch_ddq_dq(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_ddq_dv(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        std::vector<T> branch_ddq_dtau(
            static_cast<std::size_t>(branch_nv) * static_cast<std::size_t>(branch_nv));
        articulus::aba_derivatives(branch, branch_workspace, branch_derivatives, branch_q.data(),
            branch_v.data(), branch_tau.data(), branch_ddq_dq.data(), branch_ddq_dv.data(),
            branch_ddq_dtau.data());

        for (int column = 0; column < branch_nv; ++column) {
            std::vector<T> q_plus = branch_q;
            std::vector<T> q_minus = branch_q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_q_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> a_q_minus(static_cast<std::size_t>(branch_nv));
            articulus::Workspace<T> branch_plus_workspace(branch);
            articulus::Workspace<T> branch_minus_workspace(branch);
            articulus::aba(branch, branch_plus_workspace, q_plus.data(), branch_v.data(),
                branch_tau.data(), a_q_plus.data());
            articulus::aba(branch, branch_minus_workspace, q_minus.data(), branch_v.data(),
                branch_tau.data(), a_q_minus.data());

            std::vector<T> v_plus = branch_v;
            std::vector<T> v_minus = branch_v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_v_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> a_v_minus(static_cast<std::size_t>(branch_nv));
            articulus::aba(branch, branch_plus_workspace, branch_q.data(), v_plus.data(),
                branch_tau.data(), a_v_plus.data());
            articulus::aba(branch, branch_minus_workspace, branch_q.data(), v_minus.data(),
                branch_tau.data(), a_v_minus.data());

            std::vector<T> tau_plus = branch_tau;
            std::vector<T> tau_minus = branch_tau;
            tau_plus[static_cast<std::size_t>(column)] += epsilon;
            tau_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_tau_plus(static_cast<std::size_t>(branch_nv));
            std::vector<T> a_tau_minus(static_cast<std::size_t>(branch_nv));
            articulus::aba(branch, branch_plus_workspace, branch_q.data(), branch_v.data(),
                tau_plus.data(), a_tau_plus.data());
            articulus::aba(branch, branch_minus_workspace, branch_q.data(), branch_v.data(),
                tau_minus.data(), a_tau_minus.data());

            for (int row = 0; row < branch_nv; ++row) {
                expect_near(branch_ddq_dq[static_cast<std::size_t>(row) * branch_nv + column],
                    (a_q_plus[static_cast<std::size_t>(row)]
                        - a_q_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dq (branching tree)");
                expect_near(branch_ddq_dv[static_cast<std::size_t>(row) * branch_nv + column],
                    (a_v_plus[static_cast<std::size_t>(row)]
                        - a_v_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dv (branching tree)");
                expect_near(branch_ddq_dtau[static_cast<std::size_t>(row) * branch_nv + column],
                    (a_tau_plus[static_cast<std::size_t>(row)]
                        - a_tau_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dtau (branching tree)");
            }
        }

        // ABA derivatives: not a separate recursion, but the chain rule
        // through rnea_derivatives() and crba_derivatives() above - check
        // the composed result against finite differences of aba() directly,
        // rather than re-deriving the same chain rule in the test.
        std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> ddq_dv(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        std::vector<T> ddq_dtau(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::aba_derivatives(chain, workspace, derivatives, q.data(), v.data(), tau.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());

        for (int column = 0; column < nv; ++column) {
            std::vector<T> q_plus = q;
            std::vector<T> q_minus = q;
            q_plus[static_cast<std::size_t>(column)] += epsilon;
            q_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_q_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_q_minus(static_cast<std::size_t>(nv));
            articulus::Workspace<T> plus_workspace(chain);
            articulus::Workspace<T> minus_workspace(chain);
            articulus::aba(
                chain, plus_workspace, q_plus.data(), v.data(), tau.data(), a_q_plus.data());
            articulus::aba(
                chain, minus_workspace, q_minus.data(), v.data(), tau.data(), a_q_minus.data());

            std::vector<T> v_plus = v;
            std::vector<T> v_minus = v;
            v_plus[static_cast<std::size_t>(column)] += epsilon;
            v_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_v_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_v_minus(static_cast<std::size_t>(nv));
            articulus::aba(
                chain, plus_workspace, q.data(), v_plus.data(), tau.data(), a_v_plus.data());
            articulus::aba(
                chain, minus_workspace, q.data(), v_minus.data(), tau.data(), a_v_minus.data());

            std::vector<T> tau_plus = tau;
            std::vector<T> tau_minus = tau;
            tau_plus[static_cast<std::size_t>(column)] += epsilon;
            tau_minus[static_cast<std::size_t>(column)] -= epsilon;
            std::vector<T> a_tau_plus(static_cast<std::size_t>(nv));
            std::vector<T> a_tau_minus(static_cast<std::size_t>(nv));
            articulus::aba(
                chain, plus_workspace, q.data(), v.data(), tau_plus.data(), a_tau_plus.data());
            articulus::aba(
                chain, minus_workspace, q.data(), v.data(), tau_minus.data(), a_tau_minus.data());

            for (int row = 0; row < nv; ++row) {
                expect_near(ddq_dq[static_cast<std::size_t>(row) * nv + column],
                    (a_q_plus[static_cast<std::size_t>(row)]
                        - a_q_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dq");
                expect_near(ddq_dv[static_cast<std::size_t>(row) * nv + column],
                    (a_v_plus[static_cast<std::size_t>(row)]
                        - a_v_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dv");
                expect_near(ddq_dtau[static_cast<std::size_t>(row) * nv + column],
                    (a_tau_plus[static_cast<std::size_t>(row)]
                        - a_tau_minus[static_cast<std::size_t>(row)])
                        / (2.0 * epsilon),
                    2e-5, "aba_derivatives ddq_dtau");
            }
        }
    }

    // aba_derivatives()'s sparse chain-rule step (negated_sparse_products,
    // algorithm/aba_derivatives.hpp) has a hand-written AVX2/FMA fast path for both `float`
    // and `double`; test_analytical_derivatives() above only ever instantiates T = double,
    // and its chain/branch models are narrower than either fast path's row-block width, so
    // neither fast path's masked tail (the case where a block only partially fills, e.g. the
    // last block of a model whose nv is not a multiple of the block width) was exercised by
    // any existing test. This checks aba_derivatives() in float on a 40-joint chain: wide
    // enough that the float path's 32-row blocking crosses a block boundary (one full block,
    // one partial/masked block), against central finite differences of aba(), plus a
    // Minv * M = I cross-check of ddq_dtau against the same RNEA-column mass-matrix oracle
    // test_analytical_derivatives() uses.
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
        chain.set_gravity({ T(0.7), T(-3.2), T(-9.1) });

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
        // test_analytical_derivatives() uses above.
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
            { "analytical_derivatives", [] { test_analytical_derivatives(); } },
            { "aba_derivatives_float_wide_chain", [] { test_aba_derivatives_float_wide_chain(); } },
        };
    }

} // namespace articulus_test::scalar_derivatives
