#include <articulus/articulus.hpp>

#include <cmath>
#include <vector>

#include "../support/assertions.hpp"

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
            T bias[5] = { 0, 0, b1, k2* b1 + b2, 0 };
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

        expect_throws(
            [&] {
                Model<T> bad = build(true);
                bad.add_mimic_body(
                    "x", 0, JointModel<T>::revolute({ 0, 0, 1 }), place(0, 0, 0), 0, 1.0, 0.0);
            },
            "the universe is not a valid mimic source");
        expect_throws(
            [&] {
                Model<T> bad = build(true);
                bad.add_mimic_body("x", 0, JointModel<T>::se3(), place(0, 0, 0), 1, 1.0, 0.0);
            },
            "mimic joints must be scalar");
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

    void test_unsupported_algorithms_refuse()
    {
        const Model<T> model = build(true);
        articulus::Workspace<T> workspace(model);
        const T q[] = { 0.1, 0.2, 0.3 };
        const T v[] = { 0.0, 0.0, 0.0 };
        T out[9] { };
        expect_throws_as<std::logic_error>(
            [&] { articulus::crba(model, workspace, q, out); }, "CRBA refuses mimic models");
        expect_throws_as<std::logic_error>(
            [&] { articulus::aba(model, workspace, q, v, v, out); }, "ABA refuses mimic models");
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

    void run()
    {
        test_dimensions_and_resolution();
        test_kinematics_match_unconstrained();
        test_rnea_is_projected_full_rnea();
        test_jacobians_are_reduced();
        test_unsupported_algorithms_refuse();
        test_cast_keeps_mimics();
    }

} // namespace articulus_test::scalar_mimic
