#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/indefinite_models.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_mimic
{

    using T = double;
    using articulus::JointModel;
    using articulus::Mat3;
    using articulus::Model;
    using articulus::SE3;
    using articulus::SO3;
    using articulus::SpatialInertia;
    using articulus::Vec3;

    namespace
    {

        constexpr T k1 = -0.7, b1 = 0.2, k2 = 0.5, b2 = 0.1;

        SE3<T> place(T x, T y, T z) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } }; }

        SpatialInertia<T> link(T m, T cx, T cy)
        {
            return SpatialInertia<T>::from_com(m, { cx, cy, 0.05 }, Mat3<T>::identity() * 0.02);
        }

        // Body layout: 1 lead (hinge z), 2 second (hinge y), 3 mimic of 1
        // (hinge x), 4 mimic of 3 (prismatic z; a chain), 5 tip (hinge y).
        // With `constrained == false` the mimic bodies are ordinary joints,
        // which gives the unconstrained reference model.
        Model<T> build(bool constrained)
        {
            Model<T> model;
            model.add_root();
            model.add_body("lead", 0, JointModel<T>::revolute({ 0, 0, 1 }), place(0, 0, 0.1),
                link(1.2, 0.1, 0.0));
            model.add_body("second", 1, JointModel<T>::revolute({ 0, 1, 0 }), place(0.3, 0.05, 0),
                link(0.8, 0.0, 0.1));
            if (constrained) {
                model.add_mimic_body("m1", 2, JointModel<T>::revolute({ 1, 0, 0 }),
                    place(0.1, 0.2, 0.0), 1, k1, b1, link(0.5, 0.05, 0.0));
                model.add_mimic_body("m2", 3, JointModel<T>::prismatic({ 0, 0, 1 }),
                    place(0.0, 0.1, 0.2), 3, k2, b2, link(0.4, 0.0, 0.05));
            } else {
                model.add_body("m1", 2, JointModel<T>::revolute({ 1, 0, 0 }), place(0.1, 0.2, 0.0),
                    link(0.5, 0.05, 0.0));
                model.add_body("m2", 3, JointModel<T>::prismatic({ 0, 0, 1 }), place(0.0, 0.1, 0.2),
                    link(0.4, 0.0, 0.05));
            }
            model.add_body("tip", 4, JointModel<T>::revolute({ 0, 1, 0 }), place(0.2, 0, 0.1),
                link(0.3, 0.1, 0.0));
            model.add_frame("tool", 5, place(0.1, 0.0, 0.05));
            return model;
        }

        // Full (unconstrained) coordinates from the reduced ones: G is
        // 5 x 3 with rows {lead, second, m1, m2, tip}.
        struct Expansion
        {
            T G[5][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { k1, 0, 0 }, { k1 * k2, 0, 0 }, { 0, 0, 1 } };
            T bias[5] = { 0, 0, b1, k2 * b1 + b2, 0 };
        };

        std::vector<T> expand_positions(const T* q)
        {
            const Expansion e;
            std::vector<T> full(5);
            for (int i = 0; i < 5; ++i) {
                full[i] = e.bias[i];
                for (int j = 0; j < 3; ++j) {
                    full[i] += e.G[i][j] * q[j];
                }
            }
            return full;
        }

        std::vector<T> expand_rates(const T* r)
        {
            const Expansion e;
            std::vector<T> full(5, 0.0);
            for (int i = 0; i < 5; ++i) {
                for (int j = 0; j < 3; ++j) {
                    full[i] += e.G[i][j] * r[j];
                }
            }
            return full;
        }

        void expect_motion_near(const articulus::SpatialMotion<T>& x,
            const articulus::SpatialMotion<T>& y, T tolerance, const char* message)
        {
            expect_near(x.angular.x, y.angular.x, tolerance, message);
            expect_near(x.angular.y, y.angular.y, tolerance, message);
            expect_near(x.angular.z, y.angular.z, tolerance, message);
            expect_near(x.linear.x, y.linear.x, tolerance, message);
            expect_near(x.linear.y, y.linear.y, tolerance, message);
            expect_near(x.linear.z, y.linear.z, tolerance, message);
        }

    } // namespace

    void test_dimensions_and_resolution()
    {
        const Model<T> model = build(true);
        expect(model.nq() == 3 && model.nv() == 3, "mimic joints add no public coordinates");
        expect(model.num_mimic_joints() == 2, "two mimic joints");
        const auto& m = model.mimic_joints();
        expect(m[0].body == 3 && m[0].source_body == 1, "first mimic source");
        expect_near(m[0].multiplier, k1, 1e-15, "first multiplier");
        expect_near(m[0].offset, b1, 1e-15, "first offset");
        expect(m[1].body == 4 && m[1].source_body == 1, "mimic chain resolves to the leader");
        expect_near(m[1].multiplier, k1 * k2, 1e-15, "chained multiplier");
        expect_near(m[1].offset, k2 * b1 + b2, 1e-15, "chained offset");

        const T q[] = { 0.4, -0.3, 0.9 };
        const T v[] = { 0.7, 0.2, -0.5 };
        const T a[] = { -0.6, 0.8, 0.1 };
        T mq[2], mv[2], ma[2];
        articulus::mimic_positions(model, q, mq);
        articulus::mimic_velocities(model, v, mv);
        articulus::mimic_accelerations(model, a, ma);
        expect_near(mq[0], k1 * q[0] + b1, 1e-14, "mimic position");
        expect_near(mq[1], k1 * k2 * q[0] + k2 * b1 + b2, 1e-14, "chained mimic position");
        expect_near(mq[1], k2 * mq[0] + b2, 1e-14, "chain equals composition");
        expect_near(mv[1], k1 * k2 * v[0], 1e-14, "mimic velocity");
        expect_near(ma[0], k1 * a[0], 1e-14, "mimic acceleration");

        expect_throws_with<std::invalid_argument>(
            [&] {
                Model<T> bad = build(true);
                bad.add_mimic_body(
                    "x", 0, JointModel<T>::revolute({ 0, 0, 1 }), place(0, 0, 0), 0, 1.0, 0.0);
            },
            "mimic source must be a scalar joint", "the universe is not a valid mimic source");
        expect_throws_with<std::invalid_argument>(
            [&] {
                Model<T> bad = build(true);
                bad.add_mimic_body("x", 0, JointModel<T>::se3(), place(0, 0, 0), 1, 1.0, 0.0);
            },
            "mimic joints must be scalar joints", "mimic joints must be scalar");
    }

    void test_kinematics_match_unconstrained()
    {
        const Model<T> reduced = build(true);
        const Model<T> full = build(false);
        articulus::Workspace<T> wr(reduced), wf(full);

        const T q[] = { 0.4, -0.3, 0.9 };
        const T v[] = { 0.7, 0.2, -0.5 };
        const T a[] = { -0.6, 0.8, 0.1 };
        const auto qf = expand_positions(q);
        const auto vf = expand_rates(v);
        const auto af = expand_rates(a);

        std::vector<SE3<T>> pr(6), pf(6);
        articulus::forward_kinematics(reduced, wr, q, pr.data());
        articulus::forward_kinematics(full, wf, qf.data(), pf.data());
        for (int i = 0; i < 6; ++i) {
            expect_near(pr[i].translation.x, pf[i].translation.x, 1e-13, "pose x");
            expect_near(pr[i].translation.y, pf[i].translation.y, 1e-13, "pose y");
            expect_near(pr[i].translation.z, pf[i].translation.z, 1e-13, "pose z");
            for (int k = 0; k < 9; ++k) {
                expect_near(pr[i].rotation.matrix().v[k], pf[i].rotation.matrix().v[k], 1e-13,
                    "pose rotation");
            }
        }

        std::vector<articulus::SpatialMotion<T>> vr(6), vfull(6), ar(6), afull(6);
        articulus::forward_velocities(reduced, wr, q, v, vr.data());
        articulus::forward_velocities(full, wf, qf.data(), vf.data(), vfull.data());
        articulus::forward_accelerations(reduced, wr, q, v, a, ar.data());
        articulus::forward_accelerations(full, wf, qf.data(), vf.data(), af.data(), afull.data());
        for (int i = 0; i < 6; ++i) {
            expect_motion_near(vr[i], vfull[i], 1e-13, "body velocity");
            expect_motion_near(ar[i], afull[i], 1e-12, "body acceleration");
        }
    }

    void test_rnea_is_projected_full_rnea()
    {
        const Model<T> reduced = build(true);
        const Model<T> full = build(false);
        articulus::Workspace<T> wr(reduced), wf(full);
        const Expansion e;

        const T q[] = { 0.4, -0.3, 0.9 };
        const T v[] = { 0.7, 0.2, -0.5 };
        const T a[] = { -0.6, 0.8, 0.1 };
        const auto qf = expand_positions(q);
        const auto vf = expand_rates(v);
        const auto af = expand_rates(a);

        std::vector<articulus::SpatialForce<T>> external(6);
        external[5] = { { 0.3, -0.2, 0.1 }, { 1.0, 0.5, -0.7 } };
        external[3] = { { -0.1, 0.4, 0.2 }, { 0.3, -0.6, 0.9 } };
        // The reduced model's body indices match the full model's.
        for (const articulus::SpatialForce<T>* forces :
            { static_cast<const articulus::SpatialForce<T>*>(nullptr),
                static_cast<const articulus::SpatialForce<T>*>(external.data()) }) {
            T tau[3] { }, tau_full[5] { };
            articulus::rnea(reduced, wr, q, v, a, forces, tau);
            articulus::rnea(full, wf, qf.data(), vf.data(), af.data(), forces, tau_full);
            for (int j = 0; j < 3; ++j) {
                T projected = 0;
                for (int i = 0; i < 5; ++i) {
                    projected += e.G[i][j] * tau_full[i];
                }
                expect_near(tau[j], projected, 1e-11, "RNEA equals G^T RNEA_full");
            }
        }
    }

    void test_jacobians_are_reduced()
    {
        const Model<T> reduced = build(true);
        const Model<T> full = build(false);
        articulus::Workspace<T> wr(reduced), wf(full), wc(reduced);
        const Expansion e;
        const T q[] = { 0.4, -0.3, 0.9 };
        const auto qf = expand_positions(q);

        for (const auto reference : { articulus::ReferenceFrame::Local,
                 articulus::ReferenceFrame::World, articulus::ReferenceFrame::LocalWorldAligned }) {
            T jr[6 * 3] { }, jf[6 * 5] { };
            articulus::body_jacobian(reduced, wr, q, 5, jr, reference);
            articulus::body_jacobian(full, wf, qf.data(), 5, jf, reference);
            for (int r = 0; r < 6; ++r) {
                for (int j = 0; j < 3; ++j) {
                    T expected = 0;
                    for (int i = 0; i < 5; ++i) {
                        expected += jf[6 * i + r] * e.G[i][j];
                    }
                    expect_near(jr[6 * j + r], expected, 1e-12, "Jacobian equals J_full G");
                }
            }
        }

        // The cached-Jacobian path must agree with the direct path.
        T direct[6 * 3] { }, cached[6 * 3] { };
        articulus::body_jacobian(reduced, wr, q, 5, direct, articulus::ReferenceFrame::World);
        articulus::forward_kinematics(reduced, wc, q);
        articulus::compute_jacobians(reduced, wc);
        articulus::body_jacobian(reduced, wc, 5, cached, articulus::ReferenceFrame::World);
        for (int i = 0; i < 18; ++i) {
            expect_near(direct[i], cached[i], 1e-13, "cached mimic Jacobian");
        }
    }

    // Reduced dense dynamics from the unconstrained full model:
    // M_r = G^T M G and b_r = G^T RNEA_full(q, v, 0).
    void reduced_dense(const Model<T>& full, const T* q, const T* v, T (&M)[3][3], T (&b)[3])
    {
        const Expansion e;
        articulus::Workspace<T> wf(full);
        const auto qf = expand_positions(q);
        const auto vf = expand_rates(v);
        T Mf[25] { };
        articulus::crba(full, wf, qf.data(), Mf);
        const T zero[5] { };
        T bf[5] { };
        articulus::rnea(full, wf, qf.data(), vf.data(), zero, bf);
        for (int i = 0; i < 3; ++i) {
            b[i] = 0;
            for (int k = 0; k < 5; ++k) {
                b[i] += e.G[k][i] * bf[k];
            }
            for (int j = 0; j < 3; ++j) {
                M[i][j] = 0;
                for (int k = 0; k < 5; ++k) {
                    for (int l = 0; l < 5; ++l) {
                        M[i][j] += e.G[k][i] * Mf[k * 5 + l] * e.G[l][j];
                    }
                }
            }
        }
    }

    void solve3(const T (&M)[3][3], const T (&rhs)[3], T (&x)[3])
    {
        T a[3][4];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a[i][j] = M[i][j];
            }
            a[i][3] = rhs[i];
        }
        for (int c = 0; c < 3; ++c) {
            for (int r = c + 1; r < 3; ++r) {
                const T f = a[r][c] / a[c][c];
                for (int k = c; k < 4; ++k) {
                    a[r][k] -= f * a[c][k];
                }
            }
        }
        for (int r = 2; r >= 0; --r) {
            T v = a[r][3];
            for (int k = r + 1; k < 3; ++k) {
                v -= a[r][k] * x[k];
            }
            x[r] = v / a[r][r];
        }
    }

    void test_aba_and_minv_match_reduced_dynamics()
    {
        const Model<T> reduced = build(true);
        const Model<T> full = build(false);
        articulus::Workspace<T> wr(reduced);

        const T q[] = { 0.4, -0.3, 0.9 };
        const T v[] = { 0.7, 0.2, -0.5 };
        const T tau[] = { 1.3, -0.4, 0.6 };

        T M[3][3], b[3];
        reduced_dense(full, q, v, M, b);
        const T rhs[3] = { tau[0] - b[0], tau[1] - b[1], tau[2] - b[2] };
        T expected[3];
        solve3(M, rhs, expected);

        T a[3] { };
        articulus::aba(reduced, wr, q, v, tau, a);
        for (int i = 0; i < 3; ++i) {
            expect_near(a[i], expected[i], 1e-9, "ABA equals (G^T M G)^-1 (tau - G^T h)");
        }

        // ABA inverts RNEA.
        T tau_back[3] { };
        articulus::rnea(reduced, wr, q, v, a, tau_back);
        for (int i = 0; i < 3; ++i) {
            expect_near(tau_back[i], tau[i], 1e-9, "RNEA(ABA) round trip");
        }

        // External forces go through the same reduction.
        std::vector<articulus::SpatialForce<T>> external(6);
        external[5] = { { 0.3, -0.2, 0.1 }, { 1.0, 0.5, -0.7 } };
        external[3] = { { -0.1, 0.4, 0.2 }, { 0.3, -0.6, 0.9 } };
        T a_ext[3] { }, tau_ext[3] { };
        articulus::aba(reduced, wr, q, v, tau, external.data(), a_ext);
        articulus::rnea(reduced, wr, q, v, a_ext, external.data(), tau_ext);
        for (int i = 0; i < 3; ++i) {
            expect_near(tau_ext[i], tau[i], 1e-9, "RNEA(ABA) round trip with external forces");
        }

        T Minv[9] { };
        articulus::inverse_mass_matrix(reduced, wr, q, Minv);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                T product = 0;
                for (int k = 0; k < 3; ++k) {
                    product += M[i][k] * Minv[k * 3 + j];
                }
                expect_near(product, i == j ? 1.0 : 0.0, 1e-9, "Minv inverts G^T M G");
            }
        }
        // Minv reproduces the ABA acceleration from the same generalized force.
        T zero_v[3] { }, a_static[3] { }, tau_static[3] { 0.5, -1.0, 0.25 };
        T b_static[3] { };
        articulus::rnea(reduced, wr, q, zero_v, zero_v, b_static);
        for (int i = 0; i < 3; ++i) {
            tau_static[i] += b_static[i];
        }
        articulus::aba(reduced, wr, q, zero_v, tau_static, a_static);
        for (int i = 0; i < 3; ++i) {
            T expected_a = 0;
            for (int k = 0; k < 3; ++k) {
                expected_a += Minv[i * 3 + k] * (tau_static[k] - b_static[k]);
            }
            expect_near(a_static[i], expected_a, 1e-9, "ABA equals Minv (tau - h)");
        }
    }

    // A tree with a multi-DoF regular joint between a leader and its follower,
    // two overlapping clusters, followers in sibling branches, and a leader
    // that is not an ancestor of its follower.
    Model<T> build_complex(bool constrained)
    {
        Model<T> model;
        model.add_root();
        const auto hinge = [](T x, T y, T z) { return JointModel<T>::revolute({ x, y, z }); };
        const auto follower = [&](const char* name, int parent, const JointModel<T>& joint,
                                  const SE3<T>& pose, int source, T k, T b, T mass) {
            if (constrained) {
                return model.add_mimic_body(
                    name, parent, joint, pose, source, k, b, link(mass, 0.02, 0.03));
            }
            return model.add_body(name, parent, joint, pose, link(mass, 0.02, 0.03));
        };
        model.add_body(
            "j1", 0, hinge(0, 0, 1), place(0, 0, 0.1), link(1.0, 0.1, 0.0)); // 1 leader A
        model.add_body("j2", 1, hinge(0, 1, 0), place(0.2, 0, 0), link(0.9, 0.0, 0.1)); // 2
        model.add_body(
            "j3", 2, JointModel<T>::se3(), place(0.1, 0.1, 0), link(0.7, 0.05, 0.0)); // 3 (6 DoF)
        model.add_body(
            "j4", 3, hinge(1, 0, 0), place(0.1, 0, 0.2), link(0.6, 0.0, 0.05)); // 4 leader B
        follower("f5", 4, JointModel<T>::prismatic({ 0, 0, 1 }), place(0, 0.1, 0.1), 1, 0.8, -0.1,
            0.4); // 5: follows 1 through the 6-DoF joint
        model.add_body("j6", 1, hinge(0, 1, 0), place(-0.2, 0, 0), link(0.8, 0.0, 0.1)); // 6
        follower("f7", 6, hinge(0, 0, 1), place(0, 0.2, 0), 4, -1.3, 0.2,
            0.5); // 7: follows 4 from a sibling branch
        follower("f8", 2, hinge(1, 0, 0), place(0.1, 0, 0.1), 4, 0.6, 0.0,
            0.3); // 8: second follower of 4
        model.add_body("j9", 8, hinge(0, 1, 0), place(0, 0, 0.2), link(0.3, 0.0, 0.05)); // 9
        model.add_frame("tool", 9, place(0.1, 0, 0));
        return model;
    }

    // Generic check of a constrained model against the same model with
    // independent joints (identical body order and names): RNEA, ABA and Minv.
    void check_against_full(const Model<T>& model, const Model<T>& full, const char* name)
    {
        const int n = model.nv();
        const int nf = full.nv();
        std::vector<T> G(static_cast<std::size_t>(nf) * n, 0.0);
        std::vector<int> q_map(static_cast<std::size_t>(model.nq()), -1);
        for (int body = 0; body < model.num_bodies(); ++body) {
            if (model.v_index()[body] >= 0) {
                for (int c = 0; c < model.joint_models()[body].nv(); ++c) {
                    G[static_cast<std::size_t>(full.v_index()[body] + c) * n + model.v_index()[body]
                        + c] = 1.0;
                }
                for (int c = 0; c < model.joint_models()[body].nq(); ++c) {
                    q_map[static_cast<std::size_t>(model.q_index()[body] + c)]
                        = full.q_index()[body] + c;
                }
            }
        }
        for (const auto& m : model.mimic_joints()) {
            G[static_cast<std::size_t>(full.v_index()[m.body]) * n + model.v_index()[m.source_body]]
                = m.multiplier;
        }
        std::mt19937_64 rng(5);
        std::uniform_real_distribution<T> u(-0.6, 0.6);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        articulus::random_configuration(model, rng, q.data());
        std::vector<T> qf(static_cast<std::size_t>(full.nq()), 0.0);
        for (int i = 0; i < model.nq(); ++i) {
            qf[static_cast<std::size_t>(q_map[static_cast<std::size_t>(i)])]
                = q[static_cast<std::size_t>(i)];
        }
        for (const auto& m : model.mimic_joints()) {
            qf[static_cast<std::size_t>(full.q_index()[m.body])]
                = m.multiplier * q[static_cast<std::size_t>(model.q_index()[m.source_body])]
                + m.offset;
        }
        std::vector<T> v(static_cast<std::size_t>(n)), a(static_cast<std::size_t>(n)),
            tau(static_cast<std::size_t>(n));
        for (auto& x : v)
            x = u(rng);
        for (auto& x : a)
            x = u(rng);
        for (auto& x : tau)
            x = u(rng);
        const auto times_G = [&](const std::vector<T>& y) {
            std::vector<T> out(static_cast<std::size_t>(nf), 0.0);
            for (int i = 0; i < nf; ++i)
                for (int j = 0; j < n; ++j)
                    out[static_cast<std::size_t>(i)]
                        += G[static_cast<std::size_t>(i) * n + j] * y[static_cast<std::size_t>(j)];
            return out;
        };
        const auto vf = times_G(v);
        const auto af = times_G(a);
        std::vector<articulus::SpatialForce<T>> external(
            static_cast<std::size_t>(model.num_bodies()));
        external[static_cast<std::size_t>(model.num_bodies() - 1)]
            = { { 0.3, -0.2, 0.1 }, { 1.0, 0.5, -0.7 } };
        external[5] = { { -0.1, 0.4, 0.2 }, { 0.3, -0.6, 0.9 } };

        articulus::Workspace<T> wm(model), wf(full);
        std::vector<T> tau_r(static_cast<std::size_t>(n)), tau_f(static_cast<std::size_t>(nf));
        articulus::rnea(model, wm, q.data(), v.data(), a.data(), external.data(), tau_r.data());
        articulus::rnea(full, wf, qf.data(), vf.data(), af.data(), external.data(), tau_f.data());
        for (int j = 0; j < n; ++j) {
            T projected = 0;
            for (int i = 0; i < nf; ++i)
                projected
                    += G[static_cast<std::size_t>(i) * n + j] * tau_f[static_cast<std::size_t>(i)];
            expect_near(
                tau_r[static_cast<std::size_t>(j)], projected, 1e-9, std::string(name) + " RNEA");
        }
        // ABA is the inverse of RNEA on the constrained manifold ...
        std::vector<T> recovered(static_cast<std::size_t>(n));
        articulus::aba(
            model, wm, q.data(), v.data(), tau_r.data(), external.data(), recovered.data());
        for (int j = 0; j < n; ++j) {
            expect_near(recovered[static_cast<std::size_t>(j)], a[static_cast<std::size_t>(j)],
                1e-8, std::string(name) + " ABA inverts RNEA");
        }
        // Minv inverts G^T M G (M from the independent-joint model).
        {
            std::vector<T> Mf(static_cast<std::size_t>(nf) * nf),
                inverse(static_cast<std::size_t>(n) * n);
            articulus::crba(full, wf, qf.data(), Mf.data());
            articulus::inverse_mass_matrix(model, wm, q.data(), inverse.data());
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    T product = 0;
                    for (int m = 0; m < n; ++m) {
                        T reduced = 0;
                        for (int k = 0; k < nf; ++k) {
                            const T gki = G[static_cast<std::size_t>(k) * n + i];
                            if (gki == 0.0)
                                continue;
                            for (int l = 0; l < nf; ++l) {
                                reduced += gki * Mf[static_cast<std::size_t>(k) * nf + l]
                                    * G[static_cast<std::size_t>(l) * n + m];
                            }
                        }
                        product += reduced * inverse[static_cast<std::size_t>(m) * n + j];
                    }
                    expect_near(product, i == j ? 1.0 : 0.0, 1e-8,
                        std::string(name) + " Minv inverts G^T M G");
                }
            }
        }
        // ... and agrees with Minv (tau - h) for an arbitrary tau.
        std::vector<T> a_tau(static_cast<std::size_t>(n)), zero_a(static_cast<std::size_t>(n), 0.0),
            bias(static_cast<std::size_t>(n)), minv(static_cast<std::size_t>(n) * n);
        articulus::aba(model, wm, q.data(), v.data(), tau.data(), a_tau.data());
        articulus::rnea(model, wm, q.data(), v.data(), zero_a.data(), bias.data());
        articulus::inverse_mass_matrix(model, wm, q.data(), minv.data());
        for (int i = 0; i < n; ++i) {
            T expected = 0;
            for (int k = 0; k < n; ++k)
                expected += minv[static_cast<std::size_t>(i) * n + k]
                    * (tau[static_cast<std::size_t>(k)] - bias[static_cast<std::size_t>(k)]);
            expect_near(a_tau[static_cast<std::size_t>(i)], expected, 1e-8,
                std::string(name) + " ABA equals Minv (tau - h)");
        }
    }

    // CRBA and the analytical derivatives against G^T M G and central finite
    // differences of the (mimic-aware) primal algorithms.
    void check_crba_and_derivatives(const Model<T>& model, const Model<T>& full, const char* name)
    {
        const int n = model.nv();
        const int nf = full.nv();
        std::vector<T> G(static_cast<std::size_t>(nf) * n, 0.0);
        std::vector<int> q_map(static_cast<std::size_t>(model.nq()), -1);
        for (int body = 0; body < model.num_bodies(); ++body) {
            if (model.v_index()[body] >= 0) {
                for (int c = 0; c < model.joint_models()[body].nv(); ++c) {
                    G[static_cast<std::size_t>(full.v_index()[body] + c) * n + model.v_index()[body]
                        + c] = 1.0;
                }
                for (int c = 0; c < model.joint_models()[body].nq(); ++c) {
                    q_map[static_cast<std::size_t>(model.q_index()[body] + c)]
                        = full.q_index()[body] + c;
                }
            }
        }
        for (const auto& m : model.mimic_joints()) {
            G[static_cast<std::size_t>(full.v_index()[m.body]) * n + model.v_index()[m.source_body]]
                = m.multiplier;
        }
        std::mt19937_64 rng(9);
        std::uniform_real_distribution<T> u(-0.6, 0.6);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        articulus::random_configuration(model, rng, q.data());
        std::vector<T> qf(static_cast<std::size_t>(full.nq()), 0.0);
        for (int i = 0; i < model.nq(); ++i) {
            qf[static_cast<std::size_t>(q_map[static_cast<std::size_t>(i)])]
                = q[static_cast<std::size_t>(i)];
        }
        for (const auto& m : model.mimic_joints()) {
            qf[static_cast<std::size_t>(full.q_index()[m.body])]
                = m.multiplier * q[static_cast<std::size_t>(model.q_index()[m.source_body])]
                + m.offset;
        }
        std::vector<T> v(static_cast<std::size_t>(n)), a(static_cast<std::size_t>(n)),
            tau(static_cast<std::size_t>(n));
        for (auto& x : v)
            x = u(rng);
        for (auto& x : a)
            x = u(rng);
        for (auto& x : tau)
            x = u(rng);
        std::vector<articulus::SpatialForce<T>> external(
            static_cast<std::size_t>(model.num_bodies()));
        external[static_cast<std::size_t>(model.num_bodies() - 1)]
            = { { 0.3, -0.2, 0.1 }, { 1.0, 0.5, -0.7 } };

        articulus::Workspace<T> wm(model), wf(full);
        articulus::DerivativeWorkspace<T> dm(model);
        const std::size_t n2 = static_cast<std::size_t>(n) * n;

        // CRBA = G^T M_full G.
        std::vector<T> Mf(static_cast<std::size_t>(nf) * nf), M(n2);
        articulus::crba(full, wf, qf.data(), Mf.data());
        articulus::crba(model, wm, q.data(), M.data());
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                T expected = 0;
                for (int k = 0; k < nf; ++k)
                    for (int l = 0; l < nf; ++l)
                        expected += G[static_cast<std::size_t>(k) * n + i]
                            * Mf[static_cast<std::size_t>(k) * nf + l]
                            * G[static_cast<std::size_t>(l) * n + j];
                expect_near(M[static_cast<std::size_t>(i) * n + j], expected, 1e-10,
                    std::string(name) + " CRBA equals G^T M G");
            }
        }

        const T eps = 1e-6;
        const auto perturb_q = [&](int j, T sign) {
            std::vector<T> tangent(static_cast<std::size_t>(n), 0.0), out(q.size());
            tangent[static_cast<std::size_t>(j)] = 1.0;
            articulus::integrate(model, q.data(), tangent.data(), sign * eps, out.data());
            return out;
        };
        const auto rnea_at = [&](const std::vector<T>& qq, const std::vector<T>& vv) {
            std::vector<T> out(static_cast<std::size_t>(n));
            articulus::rnea(model, wm, qq.data(), vv.data(), a.data(), external.data(), out.data());
            return out;
        };
        const auto aba_at = [&](const std::vector<T>& qq, const std::vector<T>& vv,
                                const std::vector<T>& tt) {
            std::vector<T> out(static_cast<std::size_t>(n));
            articulus::aba(model, wm, qq.data(), vv.data(), tt.data(), external.data(), out.data());
            return out;
        };

        std::vector<T> dtau_dq(n2), dtau_dv(n2);
        articulus::rnea_derivatives(model, wm, dm, q.data(), v.data(), a.data(), external.data(),
            dtau_dq.data(), dtau_dv.data());
        std::vector<T> ddq_dq(n2), ddq_dv(n2), ddq_dtau(n2), a_out(static_cast<std::size_t>(n));
        articulus::aba_derivatives(model, wm, dm, q.data(), v.data(), tau.data(), external.data(),
            ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(), a_out.data());
        const auto a_ref = aba_at(q, v, tau);
        for (int i = 0; i < n; ++i) {
            expect_near(a_out[static_cast<std::size_t>(i)], a_ref[static_cast<std::size_t>(i)],
                1e-10, std::string(name) + " ABA-derivatives primal");
        }
        std::vector<T> minv(n2);
        articulus::inverse_mass_matrix(model, wm, q.data(), minv.data());
        for (std::size_t i = 0; i < n2; ++i) {
            expect_near(ddq_dtau[i], minv[i], 1e-10, std::string(name) + " ddq/dtau is Minv");
        }
        for (int j = 0; j < n; ++j) {
            const auto qp = perturb_q(j, 1), qm = perturb_q(j, -1);
            auto vp = v, vm = v;
            vp[static_cast<std::size_t>(j)] += eps;
            vm[static_cast<std::size_t>(j)] -= eps;
            auto tp = tau, tm = tau;
            tp[static_cast<std::size_t>(j)] += eps;
            tm[static_cast<std::size_t>(j)] -= eps;
            const auto tq_p = rnea_at(qp, v), tq_m = rnea_at(qm, v);
            const auto tv_p = rnea_at(q, vp), tv_m = rnea_at(q, vm);
            const auto aq_p = aba_at(qp, v, tau), aq_m = aba_at(qm, v, tau);
            const auto av_p = aba_at(q, vp, tau), av_m = aba_at(q, vm, tau);
            const auto at_p = aba_at(q, v, tp), at_m = aba_at(q, v, tm);
            for (int i = 0; i < n; ++i) {
                const std::size_t s = static_cast<std::size_t>(i);
                const std::size_t e = s * n + static_cast<std::size_t>(j);
                expect_near(dtau_dq[e], (tq_p[s] - tq_m[s]) / (2 * eps), 2e-5,
                    std::string(name) + " dtau/dq");
                expect_near(dtau_dv[e], (tv_p[s] - tv_m[s]) / (2 * eps), 2e-5,
                    std::string(name) + " dtau/dv");
                expect_near(
                    ddq_dq[e], (aq_p[s] - aq_m[s]) / (2 * eps), 2e-5, std::string(name) + " da/dq");
                expect_near(
                    ddq_dv[e], (av_p[s] - av_m[s]) / (2 * eps), 2e-5, std::string(name) + " da/dv");
                expect_near(ddq_dtau[e], (at_p[s] - at_m[s]) / (2 * eps), 2e-5,
                    std::string(name) + " da/dtau");
            }
        }
    }

    // aba_jvp() for a mimic model: the matrix-free M_y(q)^-1 solve reuses the
    // constraint-embedding factorization (U, D-factor/Dinv, Ub, Ustar, Dstar)
    // the cluster ABA leaves behind, via a second RHS-only pass through the
    // SAME elimination tree (detail/core/aba_jvp_mimic.hpp). Checked against
    // four independent oracles: the primal round trip, the dq = dv = 0 exact
    // case (isolates the matrix-free solve from rnea_jvp entirely, since it
    // must equal Minv.dtau exactly, no finite-difference tolerance needed),
    // the already finite-difference-checked full analytical Jacobian from
    // aba_derivatives(), and a direct central finite difference of aba()
    // (manifold-aware via integrate()), plus the exact RNEA round trip
    // (RNEA(q, v, ABA(q, v, tau)) = tau identically).
    void check_aba_jvp(const Model<T>& model, const char* name)
    {
        const int n = model.nv();
        const int nq = model.nq();
        const int bodies = model.num_bodies();
        std::mt19937_64 rng(23);
        std::uniform_real_distribution<T> u(-0.6, 0.6);
        std::vector<T> q(static_cast<std::size_t>(nq));
        articulus::random_configuration(model, rng, q.data());
        std::vector<T> v(static_cast<std::size_t>(n)), tau(static_cast<std::size_t>(n)),
            dq(static_cast<std::size_t>(n)), dv(static_cast<std::size_t>(n)),
            dtau(static_cast<std::size_t>(n));
        for (auto* values : { &v, &tau, &dq, &dv, &dtau }) {
            for (auto& value : *values) {
                value = u(rng);
            }
        }
        std::vector<articulus::SpatialForce<T>> external(static_cast<std::size_t>(bodies));
        std::vector<articulus::SpatialForce<T>> external_tangent(static_cast<std::size_t>(bodies));
        std::vector<articulus::SpatialForce<T>> zero_external_tangent(
            static_cast<std::size_t>(bodies));
        for (int body = 0; body < bodies; ++body) {
            const std::size_t idx = static_cast<std::size_t>(body);
            external[idx] = { { u(rng), u(rng), u(rng) }, { u(rng), u(rng), u(rng) } };
            external_tangent[idx] = { { u(rng), u(rng), u(rng) }, { u(rng), u(rng), u(rng) } };
        }

        articulus::Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        std::vector<T> a(static_cast<std::size_t>(n)), da(static_cast<std::size_t>(n));
        articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
            dv.data(), dtau.data(), external.data(), external_tangent.data(), a.data(), da.data());

        std::vector<T> a_reference(static_cast<std::size_t>(n));
        articulus::aba(
            model, workspace, q.data(), v.data(), tau.data(), external.data(), a_reference.data());
        for (int row = 0; row < n; ++row) {
            const std::size_t r = static_cast<std::size_t>(row);
            expect_near(a[r], a_reference[r], 1e-12, std::string(name) + " aba_jvp primal a");
        }

        // Oracle 1: dq = dv = dExternal = 0 must give exactly Minv . dtau,
        // independent of rnea_jvp.
        {
            std::vector<T> zero(static_cast<std::size_t>(n), T(0));
            std::vector<T> a_only(static_cast<std::size_t>(n)),
                da_only(static_cast<std::size_t>(n));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), zero.data(),
                zero.data(), dtau.data(), external.data(), zero_external_tangent.data(),
                a_only.data(), da_only.data());
            std::vector<T> minv(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
            articulus::inverse_mass_matrix(model, workspace, q.data(), minv.data());
            for (int row = 0; row < n; ++row) {
                T expected { };
                for (int column = 0; column < n; ++column) {
                    expected += minv[static_cast<std::size_t>(row) * n + column]
                        * dtau[static_cast<std::size_t>(column)];
                }
                expect_near(da_only[static_cast<std::size_t>(row)], expected, 1e-9,
                    std::string(name) + " aba_jvp dq=dv=0 exact Minv . dtau");
            }
        }

        // Oracle 2: the full analytical Jacobian (zero external-force
        // tangent -- aba_derivatives() has no such input).
        {
            articulus::DerivativeWorkspace<T> derivatives(model);
            const std::size_t n2 = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
            std::vector<T> ddq_dq(n2), ddq_dv(n2), ddq_dtau(n2), acc(static_cast<std::size_t>(n));
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), external.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(),
                acc.data());
            std::vector<T> a_zero(static_cast<std::size_t>(n)),
                da_zero_ext(static_cast<std::size_t>(n));
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), external.data(), zero_external_tangent.data(),
                a_zero.data(), da_zero_ext.data());
            for (int row = 0; row < n; ++row) {
                T expected { };
                for (int column = 0; column < n; ++column) {
                    const std::size_t idx
                        = static_cast<std::size_t>(row) * n + static_cast<std::size_t>(column);
                    expected += ddq_dq[idx] * dq[static_cast<std::size_t>(column)]
                        + ddq_dv[idx] * dv[static_cast<std::size_t>(column)]
                        + ddq_dtau[idx] * dtau[static_cast<std::size_t>(column)];
                }
                expect_near(da_zero_ext[static_cast<std::size_t>(row)], expected, 1e-7,
                    std::string(name) + " aba_jvp vs full analytical Jacobian contraction");
            }
        }

        // Oracle 3: central finite difference, with the external-force
        // tangent included. Uses the same step as check_crba_and_derivatives's
        // own finite differences above (1e-6, not the smaller
        // finite_difference_step default): random trees can have large
        // lever arms/condition numbers where the smaller step's cancellation
        // error dominates its (otherwise lower) truncation error.
        {
            const T epsilon = T(1e-6);
            std::vector<T> q_plus(static_cast<std::size_t>(nq)),
                q_minus(static_cast<std::size_t>(nq));
            articulus::integrate(model, q.data(), dq.data(), epsilon, q_plus.data());
            articulus::integrate(model, q.data(), dq.data(), -epsilon, q_minus.data());
            std::vector<T> v_plus(static_cast<std::size_t>(n)),
                v_minus(static_cast<std::size_t>(n));
            std::vector<T> tau_plus(static_cast<std::size_t>(n)),
                tau_minus(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                v_plus[idx] = v[idx] + epsilon * dv[idx];
                v_minus[idx] = v[idx] - epsilon * dv[idx];
                tau_plus[idx] = tau[idx] + epsilon * dtau[idx];
                tau_minus[idx] = tau[idx] - epsilon * dtau[idx];
            }
            std::vector<articulus::SpatialForce<T>> external_plus(static_cast<std::size_t>(bodies)),
                external_minus(static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                const std::size_t idx = static_cast<std::size_t>(body);
                external_plus[idx].torque
                    = external[idx].torque + external_tangent[idx].torque * epsilon;
                external_plus[idx].force
                    = external[idx].force + external_tangent[idx].force * epsilon;
                external_minus[idx].torque
                    = external[idx].torque - external_tangent[idx].torque * epsilon;
                external_minus[idx].force
                    = external[idx].force - external_tangent[idx].force * epsilon;
            }
            std::vector<T> a_plus(static_cast<std::size_t>(n)),
                a_minus(static_cast<std::size_t>(n));
            articulus::aba(model, workspace, q_plus.data(), v_plus.data(), tau_plus.data(),
                external_plus.data(), a_plus.data());
            articulus::aba(model, workspace, q_minus.data(), v_minus.data(), tau_minus.data(),
                external_minus.data(), a_minus.data());
            for (int row = 0; row < n; ++row) {
                const std::size_t r = static_cast<std::size_t>(row);
                const T fd = (a_plus[r] - a_minus[r]) / (T(2) * epsilon);
                expect_near(da[r], fd, 2e-5, std::string(name) + " aba_jvp vs finite difference");
            }
        }

        // Oracle 4: the exact RNEA round trip, with the external-force
        // tangent included.
        {
            std::vector<T> tau_reconstructed(static_cast<std::size_t>(n)),
                dtau_reconstructed(static_cast<std::size_t>(n));
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), external.data(), external_tangent.data(),
                tau_reconstructed.data(), dtau_reconstructed.data());
            for (int row = 0; row < n; ++row) {
                expect_near(dtau_reconstructed[static_cast<std::size_t>(row)],
                    dtau[static_cast<std::size_t>(row)], 1e-8,
                    std::string(name) + " aba_jvp RNEA round trip");
            }
        }
    }

    // inverse_mass_matvec() for a mimic model: dq = dv = 0 collapses
    // aba_jvp's chain rule to exactly M_y(q)^-1 . x, so this is the SAME
    // matrix-free clustered solve check_aba_jvp()'s dq=dv=0 oracle already
    // exercises, but checked directly against the dense inverse_mass_matrix()
    // output (an independent, already-mimic-aware oracle) rather than through
    // aba_jvp.
    void check_inverse_mass_matvec(const Model<T>& model, const char* name)
    {
        const int n = model.nv();
        const int nq = model.nq();
        std::mt19937_64 rng(31);
        std::uniform_real_distribution<T> u(-0.6, 0.6);
        std::vector<T> q(static_cast<std::size_t>(nq));
        articulus::random_configuration(model, rng, q.data());
        std::vector<T> x(static_cast<std::size_t>(n));
        for (auto& value : x) {
            value = u(rng);
        }

        articulus::Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        std::vector<T> z(static_cast<std::size_t>(n));
        articulus::inverse_mass_matvec(model, workspace, jvp, q.data(), x.data(), z.data());

        std::vector<T> minv(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
        articulus::inverse_mass_matrix(model, workspace, q.data(), minv.data());
        for (int row = 0; row < n; ++row) {
            T expected { };
            for (int column = 0; column < n; ++column) {
                expected += minv[static_cast<std::size_t>(row) * n + column]
                    * x[static_cast<std::size_t>(column)];
            }
            expect_near(z[static_cast<std::size_t>(row)], expected, 1e-9,
                std::string(name) + " inverse_mass_matvec vs inverse_mass_matrix()");
        }
    }

    void test_complex_clusters()
    {
        const Model<T> model = build_complex(true);
        const Model<T> full = build_complex(false);
        expect(model.num_mimic_joints() == 3, "three mimic joints");
        expect(model.nv() == 6 + 1 + 1 + 1 + 1 + 1 && full.nv() == model.nv() + 3,
            "complex dimensions");
        check_against_full(model, full, "complex mimic model");
        check_crba_and_derivatives(model, full, "complex mimic model");
        // build_complex's leader B (body 4) has one follower (f8) reached
        // through an ANCESTOR of the leader (body 2, on the path from the
        // root) and another (f7) through a sibling branch (body 6): their
        // lowest common ancestor is body 1, leader A's own joint, not a
        // member of leader B's cluster at all. That is the structural case
        // (an LCA that is neither a cluster body nor even unrelated to
        // another cluster) a simple leader-is-its-own-LCA model can't
        // exercise.
        check_aba_jvp(model, "complex mimic model");
        check_inverse_mass_matvec(model, "complex mimic model");
    }

    using random_tree::build_random;
    using random_tree::make_random_tree;
    using random_tree::RandomTree;

    void test_random_trees()
    {
        int with_mimics = 0;
        for (const bool floating : { false, true }) {
            for (unsigned seed = 1; seed <= 12; ++seed) {
                const RandomTree tree
                    = make_random_tree(100 * seed + (floating ? 7 : 0), floating, 9);
                const Model<T> model = build_random(tree, true);
                const Model<T> full = build_random(tree, false);
                const std::string name = std::string("random tree ")
                    + (floating ? "floating " : "fixed ") + std::to_string(seed);
                expect(model.num_bodies() == full.num_bodies(), name + " bodies");
                if (model.num_mimic_joints() == 0) {
                    continue;
                }
                ++with_mimics;
                expect(model.nv() + model.num_mimic_joints() == full.nv(), name + " dimensions");
                check_against_full(model, full, name.c_str());
                check_crba_and_derivatives(model, full, name.c_str());
                check_aba_jvp(model, name.c_str());
                check_inverse_mass_matvec(model, name.c_str());
            }
        }
        expect(with_mimics >= 20, "the random trees exercise mimic joints");
    }

    void test_cast_keeps_mimics()
    {
        const Model<T> model = build(true);
        const Model<float> single = model.cast<float>();
        expect(single.num_mimic_joints() == 2, "cast keeps mimic joints");
        expect_near(single.mimic_joints()[1].multiplier, static_cast<float>(k1 * k2), 1e-6,
            "cast keeps resolved multiplier");
        expect(single.nq() == 3, "cast keeps public dimensions");
    }

    // A mimic cluster whose pivot is negative: the clustered ABA stops at the cluster (it never
    // solves on a half-factored block) and, with validation, throws; the load-time check names it.
    void test_negative_mimic_cluster_is_rejected()
    {
        const articulus::Model<double> model = indefinite::negative_mimic_cluster<double>();
        articulus::Workspace<double> workspace(model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()), 0.0);
        std::vector<double> zero(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> a(static_cast<std::size_t>(model.nv()));
        expect_throws_as<std::domain_error>(
            [&] { articulus::aba(model, workspace, q.data(), zero.data(), zero.data(), a.data()); },
            "ABA accepted a negative mimic cluster");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::check_joint_space_inertia(model); },
            "check_joint_space_inertia accepted a negative mimic cluster");
    }

    // Deterministic test of mimic joints coupling two disjoint fixed-base branches whose lowest
    // common ancestor is the world root (body 0).
    void test_world_root_lca_mimic()
    {
        const auto hinge
            = [](T x, T y, T z) { return articulus::JointModel<T>::revolute({ x, y, z }); };
        const auto place = [](T x, T y, T z) {
            return articulus::SE3<T> { articulus::SO3<T>::identity(), { x, y, z } };
        };
        const auto link = [](T m, T c, T I) {
            return articulus::SpatialInertia<T>::from_com(
                m, { c, T(0.02), T(-0.01) }, articulus::Mat3<T>::identity() * I);
        };
        const auto build_world_lca = [&](bool coupled) {
            Model<T> model;
            model.add_root();
            // Branch A rooted at world 0
            const int a1 = model.add_body(
                "a1", 0, hinge(0, 0, 1), place(-0.2, 0.0, 0.1), link(1.4, 0.1, 0.05));
            const int a2 = model.add_body(
                "a2", a1, hinge(0, 1, 0), place(0.0, 0.0, 0.25), link(0.9, 0.08, 0.03));
            // Branch B rooted at world 0 (disjoint from Branch A -> LCA is body 0)
            const int b1 = model.add_body(
                "b1", 0, hinge(1, 0, 0), place(0.25, 0.1, 0.0), link(1.2, 0.09, 0.04));
            if (coupled) {
                model.add_mimic_body("b2", b1, hinge(0, 0, 1), place(0.0, 0.2, 0.0), a1, -0.8, 0.15,
                    link(0.7, 0.05, 0.02));
                model.add_mimic_body("a3", a2, hinge(0, 1, 0), place(0.15, 0.0, 0.0), b1, 1.25,
                    -0.1, link(0.6, 0.04, 0.02));
            } else {
                model.add_body(
                    "b2", b1, hinge(0, 0, 1), place(0.0, 0.2, 0.0), link(0.7, 0.05, 0.02));
                model.add_body(
                    "a3", a2, hinge(0, 1, 0), place(0.15, 0.0, 0.0), link(0.6, 0.04, 0.02));
            }
            model.add_body("b3", 4, hinge(0, 1, 0), place(0.0, 0.0, 0.18), link(0.5, 0.03, 0.015));
            return model;
        };

        const Model<T> model = build_world_lca(true);
        const Model<T> full = build_world_lca(false);
        expect(model.num_mimic_joints() == 2, "world-LCA mimic count");
        expect(model.nv() + 2 == full.nv(), "world-LCA dimensions");
        check_against_full(model, full, "world_root_lca");
        check_crba_and_derivatives(model, full, "world_root_lca");
        check_aba_jvp(model, "world_root_lca");
        check_inverse_mass_matvec(model, "world_root_lca");
    }

    // T06: Root-0 LCA mimic cluster analytic oracle. Two root-children prismatic masses m1=1, m2=3
    // with mimic ratio kappa=2 and torque tau=13: M_r = 1 + 4*3 = 13, leader accel = 1,
    // follower accel = 2. With leader armature A1=2: M_r = 15, M_r^-1 = 1/15, leader accel = 13/15.
    void test_root_lca_mimic_analytic()
    {
        using T = double;
        Model<T> model;
        model.add_root();
        const int leader = model.add_body("leader", 0,
            articulus::JointModel<T>::prismatic({ T(1.0), T(0.0), T(0.0) }),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                T(1.0), { T(0.0), T(0.0), T(0.0) }, articulus::Mat3<T>::identity() * T(0.1)));
        model.add_mimic_body("follower", 0,
            articulus::JointModel<T>::prismatic({ T(1.0), T(0.0), T(0.0) }),
            articulus::SE3<T>::identity(), leader, T(2.0), T(0.0),
            articulus::SpatialInertia<T>::from_com(
                T(3.0), { T(0.0), T(0.0), T(0.0) }, articulus::Mat3<T>::identity() * T(0.1)));
        model = model.with_gravity({ T(0.0), T(0.0), T(0.0) });

        const auto check_case = [](const Model<T>& m, T expected_M, T expected_a) {
            articulus::Workspace<T> ws(m);
            const T q[1] = { T(0.0) }, v[1] = { T(0.0) }, tau[1] = { T(13.0) };
            T M[1] = { }, Minv[1] = { }, a[1] = { }, ma[1] = { };
            articulus::crba(m, ws, q, M);
            articulus::inverse_mass_matrix(m, ws, q, Minv);
            articulus::aba(m, ws, q, v, tau, a);
            articulus::mimic_accelerations(m, a, ma);
            expect_near(M[0], expected_M, T(1e-12), "T06 root-LCA M_r");
            expect_near(Minv[0], T(1.0) / expected_M, T(1e-12), "T06 root-LCA M_r^-1");
            expect_near(a[0], expected_a, T(1e-12), "T06 root-LCA leader accel");
            expect_near(ma[0], T(2.0) * expected_a, T(1e-12), "T06 root-LCA follower accel");
        };

        check_case(model, T(13.0), T(1.0));
        check_case(model.with_armature({ T(2.0) }), T(15.0), T(13.0 / 15.0));
    }

    TestCases cases()
    {
        return {
            { "dimensions_and_resolution", [] { test_dimensions_and_resolution(); } },
            { "negative_mimic_cluster_is_rejected",
                [] { test_negative_mimic_cluster_is_rejected(); } },
            { "kinematics_match_unconstrained", [] { test_kinematics_match_unconstrained(); } },
            { "rnea_is_projected_full_rnea", [] { test_rnea_is_projected_full_rnea(); } },
            { "jacobians_are_reduced", [] { test_jacobians_are_reduced(); } },
            { "aba_and_minv_match_reduced_dynamics",
                [] { test_aba_and_minv_match_reduced_dynamics(); } },
            { "complex_clusters", [] { test_complex_clusters(); } },
            { "world_root_lca_mimic", [] { test_world_root_lca_mimic(); } },
            { "root_lca_mimic_analytic", [] { test_root_lca_mimic_analytic(); } },
            { "random_trees", [] { test_random_trees(); } },
            { "cast_keeps_mimics", [] { test_cast_keeps_mimics(); } },
        };
    }

} // namespace articulus_test::scalar_mimic
