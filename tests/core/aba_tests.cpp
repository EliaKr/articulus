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
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/random_scalar_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_aba
{

    // ABA inverts RNEA, without and with external forces, and accepts an empty model.
    void test_aba_inverts_rnea()
    {
        using T = double;
        const articulus::Model<T> model = models::hinge_ball_free_chain_with_frames<T>();
        const auto state = models::hinge_ball_free_state<T>();
        const T* q = state.q.data();
        const T* v = state.v.data();
        const T* a = state.a.data();
        const int ball = 2;
        const int free = 3;
        articulus::Workspace<T> workspace(model);
        std::vector<T> tau(model.nv());
        std::vector<T> recovered_acceleration(model.nv());
        articulus::rnea(model, workspace, q, v, a, tau.data());
        articulus::aba(model, workspace, q, v, tau.data(), recovered_acceleration.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_acceleration[coordinate], a[coordinate], 2e-10,
                "ABA does not invert RNEA");
        }

        std::vector<articulus::SpatialForce<T>> external_forces(model.num_bodies());
        external_forces[ball] = { { 0.2, -0.1, 0.3 }, { -0.4, 0.5, 0.1 } };
        external_forces[free] = { { -0.3, 0.25, 0.15 }, { 0.1, -0.2, 0.6 } };
        articulus::rnea(model, workspace, q, v, a, external_forces.data(), tau.data());
        articulus::aba(model, workspace, q, v, tau.data(), external_forces.data(),
            recovered_acceleration.data());
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            expect_near(recovered_acceleration[coordinate], a[coordinate], 2e-10,
                "ABA external-force inversion");
        }

        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::aba(empty, empty_workspace, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            static_cast<T*>(nullptr));
    }

    void test_aba_positive_definite_edge_cases()
    {
        using T = double;

        const auto run_aba = [](const articulus::Model<T>& model) {
            articulus::Workspace<T> workspace(model);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            std::vector<T> v(static_cast<std::size_t>(model.nv()));
            std::vector<T> tau(static_cast<std::size_t>(model.nv()));
            std::vector<T> a(static_cast<std::size_t>(model.nv()));
            articulus::zero(model, q.data());
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
            return a;
        };

        // A small but still positive-definite joint-space block should remain
        // usable. This exercises the factorization near its scale-aware
        // rejection threshold without relying on a well-conditioned inertia.
        {
            articulus::Model<T> model;
            model.add_root();
            const T small_mass = articulus::math::constants<T>::epsilon * T(1024);
            model.add_body("small_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    small_mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            const std::vector<T> acceleration = run_aba(model);
            expect(acceleration.size() == 3, "small positive-definite ABA dimension");
            for (const T value : acceleration) {
                expect(std::isfinite(value), "small positive-definite ABA returned non-finite");
            }
        }

        // A positive-definite rotational block with one very small principal
        // inertia should also be accepted when it remains above the common
        // numerical threshold.
        {
            articulus::Model<T> model;
            model.add_root();
            const T small_inertia = articulus::math::constants<T>::epsilon * T(1024);
            model.add_body("ill_conditioned_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(
                        small_inertia, T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(2))),
                { }, false);
            const std::vector<T> acceleration = run_aba(model);
            for (const T value : acceleration) {
                expect(std::isfinite(value), "ill-conditioned ABA returned non-finite");
            }
        }

        // The previous generic inverse could accept an indefinite block. ABA
        // must reject it because the articulated-body elimination assumes an
        // SPD joint-space inertia. A negative mass is rejected when the body is
        // added; an indefinite rotational inertia reaches ABA's multi-DoF block.
        {
            articulus::Model<T> model;
            model.add_root();
            expect_throws_with<std::invalid_argument>(
                [&] {
                    model.add_body("negative_translation", 0,
                        articulus::JointModel<T>::translation3(), articulus::SE3<T>::identity(),
                        articulus::SpatialInertia<T>::from_com(
                            T(-1), { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
                },
                "mass", "negative mass accepted by add_body");
            model.add_body("indefinite_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(T(1), { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))),
                { }, false);
            expect_throws_as<std::domain_error>(
                [&] { run_aba(model); }, "indefinite rotational inertia accepted");
        }

        // Check the specialized one-DoF path as well; positivity, not merely
        // invertibility, is required there too.
        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative_rotation", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))),
                { }, false);
            expect_throws_as<std::domain_error>(
                [&] { run_aba(model); }, "negative one-DoF inertia accepted");
        }

        // The tolerance is relative to the size of the body's subtree, so an
        // isolated body with a tiny mass is not singular: it is perfectly
        // conditioned in every unit system.
        {
            articulus::Model<T> model;
            model.add_root();
            const T tiny_mass = articulus::math::constants<T>::epsilon * T(64);
            model.add_body("tiny_translation", 0, articulus::JointModel<T>::translation3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(
                    tiny_mass, { T(0), T(0), T(0) }, articulus::Mat3<T>::identity()));
            const std::vector<T> acceleration = run_aba(model);
            for (const T value : acceleration) {
                expect(std::isfinite(value), "isolated tiny-mass ABA returned non-finite");
            }
        }

        // A block whose smallest pivot is below the scale-aware threshold of
        // its own largest entry is numerically singular, even though every
        // entry is positive: the result would be a huge, meaningless
        // acceleration.
        {
            articulus::Model<T> model;
            model.add_root();
            const T tiny_inertia = articulus::math::constants<T>::epsilon * T(64);
            model.add_body("near_singular_rotation", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(1.0, { T(0), T(0), T(0) },
                    articulus::Mat3<T>(
                        tiny_inertia, T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(2))),
                { }, false);
            expect_throws_as<std::domain_error>(
                [&] { run_aba(model); }, "near-singular joint inertia accepted");
        }
    }

    // A caller that catches the failure must not be able to read stale
    // accelerations: the whole output is NaN when ABA throws.
    template <class T> void test_aba_failure_poisons_output()
    {
        const auto expect_poisoned = [](const articulus::Model<T>& model, const char* label) {
            articulus::Workspace<T> workspace(model);
            std::vector<T> q(static_cast<std::size_t>(model.nq()), T(0));
            std::vector<T> v(static_cast<std::size_t>(model.nv()), T(0));
            std::vector<T> tau(static_cast<std::size_t>(model.nv()), T(0.5));
            std::vector<T> a(static_cast<std::size_t>(model.nv()), T(555));
            expect_throws_as<std::domain_error>(
                [&] { articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data()); },
                std::string(label) + " did not throw");
            for (const T value : a) {
                expect(std::isnan(value), std::string(label) + " left a non-NaN acceleration");
            }
        };

        {
            articulus::Model<T> model;
            model.add_root();
            model.add_body("negative", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(T(1), { T(0), T(0), T(0) },
                    articulus::Mat3<T>(T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(-1))),
                { }, false);
            expect_poisoned(model, "negative one-DoF inertia");
        }
        {
            // The failure is found in the leaf, after the pass has already
            // handled healthier joints; those must not keep plausible values.
            articulus::Model<T> model;
            model.add_root();
            const auto good = articulus::SpatialInertia<T>::from_com(T(1), { T(0.1), T(0), T(0) },
                articulus::Mat3<T>(T(0.02), T(0), T(0), T(0), T(0.03), T(0), T(0), T(0), T(0.04)));
            int parent = model.add_body("first", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(), good);
            parent = model.add_body("massless", parent,
                articulus::JointModel<T>::revolute({ 0, 1, 0 }), articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T> { });
            model.add_body("third", parent, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
                articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
            expect_poisoned(model, "massless middle joint");
        }
    }

    // A light link is valid in every scalar type. The previous absolute floor
    // of 128 epsilon rejected joint-space inertias below about 1.5e-5 in
    // float, which includes ordinary small-link inertias.
    template <class T> void test_aba_light_links()
    {
        for (const double inertia_zz : { 1e-3, 1e-5, 1e-6, 1e-7 }) {
            articulus::Model<T> model;
            model.add_root();
            const T izz = static_cast<T>(inertia_zz);
            model.add_body("light", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(),
                articulus::SpatialInertia<T>::from_com(T(0.05), { T(0), T(0), T(0) },
                    articulus::Mat3<T>(izz, T(0), T(0), T(0), izz, T(0), T(0), T(0), izz)));
            articulus::Workspace<T> workspace(model);
            const T q[1] = { T(0) };
            const T v[1] = { T(0) };
            const T tau[1] = { T(1e-3) };
            T a[1] = { T(0) };
            articulus::aba(model, workspace, q, v, tau, a);
            const T expected = tau[0] / izz;
            const T rel_tol = std::is_same_v<T, float> ? T(1e-4) : T(1e-12);
            expect_near(a[0], expected, std::abs(expected) * rel_tol,
                "light-link ABA acceleration mismatch");
        }
    }

    // Two revolute joints with coincident axes (same line, here z) separated
    // by a massless body have no inertia about the first axis that is
    // independent of the second joint, so
    // the first joint-space inertia is exactly zero in exact arithmetic and
    // round-off-sized in floating point. It must be rejected in every scalar
    // type, for inertias of any magnitude.
    template <class T> void test_aba_singular_collinear_joints()
    {
        for (const double scale : { 1e-3, 1.0, 1e3 }) {
            for (int variant = 0; variant < 8; ++variant) {
                articulus::Model<T> model;
                model.add_root();
                model.add_body("massless", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                    articulus::SE3<T>::identity(), articulus::SpatialInertia<T> { });
                const T s = static_cast<T>(scale) * (T(1) + T(0.07) * static_cast<T>(variant));
                model.add_body("tip", 1, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                    articulus::SE3<T> { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(
                                            T(0.3) + T(0.01) * static_cast<T>(variant))),
                        { T(0), T(0), T(0.3) } },
                    articulus::SpatialInertia<T>::from_com(s, { T(0.1), T(0), T(0) },
                        articulus::Mat3<T>(s * T(0.01), T(0), T(0), T(0), s * T(0.02), T(0), T(0),
                            T(0), s * T(0.03))));
                articulus::Workspace<T> workspace(model);
                const T q[2] = { T(0.3), T(0.4) };
                const T v[2] = { T(0.5), T(-0.2) };
                const T tau[2] = { T(0), T(0) };
                T a[2] = { T(0), T(0) };
                expect_throws_as<std::domain_error>(
                    [&] { articulus::aba(model, workspace, q, v, tau, a); },
                    "singular collinear-joint model accepted");
            }
        }
    }

    // A heavy trunk must not raise the floor for a light child branch: the
    // tolerance follows the joint's own subtree.
    template <class T> void test_aba_tolerance_is_local_to_subtree()
    {
        articulus::Model<T> model;
        model.add_root();
        const int trunk = model.add_body("trunk", 0,
            articulus::JointModel<T>::revolute({ 0, 0, 1 }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(500), { T(0), T(0), T(0) },
                articulus::Mat3<T>(T(50), T(0), T(0), T(0), T(50), T(0), T(0), T(0), T(50))));
        const T izz = T(1e-6);
        model.add_body("finger", trunk, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.5), T(0), T(0) } },
            articulus::SpatialInertia<T>::from_com(T(1e-3), { T(0), T(0), T(0) },
                articulus::Mat3<T>(izz, T(0), T(0), T(0), izz, T(0), T(0), T(0), izz)));
        articulus::Workspace<T> workspace(model);
        const T q[2] = { T(0), T(0) };
        const T v[2] = { T(0), T(0) };
        const T tau[2] = { T(0), T(1e-6) };
        T a[2] = { T(0), T(0) };
        articulus::aba(model, workspace, q, v, tau, a);
        const T rel_tol = std::is_same_v<T, float> ? T(1e-4) : T(1e-12);
        expect_near(a[0], T(0), rel_tol, "heavy trunk acceleration mismatch");
        expect_near(a[1], tau[1] / izz, std::abs(tau[1] / izz) * rel_tol,
            "light child acceleration mismatch");
        T tau_rec[2] = { T(0), T(0) };
        articulus::rnea(model, workspace, q, v, a, tau_rec);
        expect_near(tau_rec[0], tau[0], rel_tol, "light child RNEA(ABA) trunk torque mismatch");
        expect_near(tau_rec[1], tau[1], std::abs(tau[1]) * rel_tol,
            "light child RNEA(ABA) finger torque mismatch");
        expect(model.joint_inertia_tolerance()[2] < model.joint_inertia_tolerance()[1],
            "finger tolerance should be far below the trunk tolerance");
    }

    // A joint-space inertia that is not positive (a massless body on a revolute
    // joint, standalone or on a multi-body chain) must be reported like ABA does:
    // the call throws and every output is NaN, never stale or partly written.
    // Covers inverse_mass_matrix, aba_derivatives, aba_jvp, aba_vjp,
    // inverse_mass_matvec, inverse_mass_matvec_vjp, step, and step_derivatives.
    template <class T> void test_inverse_failure_policy()
    {
        const auto all_nan = [](const std::vector<T>& values, const std::string& label) {
            for (const T value : values) {
                expect(std::isnan(value), label + " left a stale non-NaN value after failing");
            }
        };

        const auto check = [&](const articulus::Model<T>& model, const std::string& tag) {
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t nv2 = nv * nv;
            articulus::Workspace<T> workspace(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::VjpWorkspace<T> vjp(model);
            std::vector<T> q(nq, T(0.3));
            std::vector<T> v(nv, T(0.2));
            std::vector<T> tau(nv, T(0.4));
            std::vector<T> dir(nv, T(0.5));
            const T sentinel = T(7);

            std::vector<T> minv(nv2, sentinel);
            expect_throws_as<std::domain_error>(
                [&] { articulus::inverse_mass_matrix(model, workspace, q.data(), minv.data()); },
                tag + ": Minv accepted a non-positive joint-space inertia");
            all_nan(minv, tag + ": Minv");

            std::vector<T> ddq_dq(nv2, sentinel), ddq_dv(nv2, sentinel), ddq_dtau(nv2, sentinel),
                a(nv, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                        tau.data(), ddq_dq.data(), ddq_dv.data(), ddq_dtau.data(), a.data());
                },
                tag + ": aba_derivatives accepted a non-positive joint-space inertia");
            all_nan(ddq_dq, tag + ": aba_derivatives ddq_dq");
            all_nan(ddq_dv, tag + ": aba_derivatives ddq_dv");
            all_nan(ddq_dtau, tag + ": aba_derivatives ddq_dtau");
            all_nan(a, tag + ": aba_derivatives a");

            std::vector<T> a_jvp(nv, sentinel), da_jvp(nv, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(),
                        dir.data(), dir.data(), dir.data(), a_jvp.data(), da_jvp.data());
                },
                tag + ": aba_jvp accepted a non-positive joint-space inertia");
            all_nan(a_jvp, tag + ": aba_jvp a");
            all_nan(da_jvp, tag + ": aba_jvp da");

            std::vector<T> a_vjp(nv, sentinel), tau_bar(nv, sentinel), q_bar(nv, sentinel),
                v_bar(nv, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(),
                        dir.data(), a_vjp.data(), tau_bar.data(), q_bar.data(), v_bar.data());
                },
                tag + ": aba_vjp accepted a non-positive joint-space inertia");
            all_nan(a_vjp, tag + ": aba_vjp a");
            all_nan(tau_bar, tag + ": aba_vjp tau_bar");
            all_nan(q_bar, tag + ": aba_vjp q_bar");
            all_nan(v_bar, tag + ": aba_vjp v_bar");

            std::vector<T> z(nv, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::inverse_mass_matvec(
                        model, workspace, jvp, q.data(), dir.data(), z.data());
                },
                tag + ": inverse_mass_matvec accepted a non-positive joint-space inertia");
            all_nan(z, tag + ": inverse_mass_matvec z");

            std::vector<T> z_vjp(nv, sentinel), qz_bar(nv, sentinel), xz_bar(nv, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), dir.data(),
                        dir.data(), z_vjp.data(), qz_bar.data(), xz_bar.data());
                },
                tag + ": inverse_mass_matvec_vjp accepted a non-positive joint-space inertia");
            all_nan(z_vjp, tag + ": inverse_mass_matvec_vjp z");
            all_nan(qz_bar, tag + ": inverse_mass_matvec_vjp q_bar");
            all_nan(xz_bar, tag + ": inverse_mass_matvec_vjp x_bar");

            std::vector<T> q_next(nq, sentinel), v_next(nv, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::step(model, workspace, q.data(), v.data(), tau.data(), T(0.01),
                        q_next.data(), v_next.data());
                },
                tag + ": step accepted a non-positive joint-space inertia");
            all_nan(q_next, tag + ": step q_next");
            all_nan(v_next, tag + ": step v_next");

            std::vector<T> sd_qn(nq, sentinel), sd_vn(nv, sentinel);
            std::vector<T> dqq(nv2, sentinel), dqv(nv2, sentinel), dqt(nv2, sentinel);
            std::vector<T> dvq(nv2, sentinel), dvv(nv2, sentinel), dvt(nv2, sentinel);
            expect_throws_as<std::domain_error>(
                [&] {
                    articulus::step_derivatives(model, workspace, derivatives, q.data(), v.data(),
                        tau.data(), T(0.01), sd_qn.data(), sd_vn.data(), dqq.data(), dqv.data(),
                        dqt.data(), dvq.data(), dvv.data(), dvt.data());
                },
                tag + ": step_derivatives accepted a non-positive joint-space inertia");
            all_nan(sd_qn, tag + ": step_derivatives q_next");
            all_nan(sd_vn, tag + ": step_derivatives v_next");
            all_nan(dqq, tag + ": step_derivatives dq_next_dq");
            all_nan(dqv, tag + ": step_derivatives dq_next_dv");
            all_nan(dqt, tag + ": step_derivatives dq_next_dtau");
            all_nan(dvq, tag + ": step_derivatives dv_next_dq");
            all_nan(dvv, tag + ": step_derivatives dv_next_dv");
            all_nan(dvt, tag + ": step_derivatives dv_next_dtau");
        };

        {
            articulus::Model<T> single;
            single.add_root();
            single.add_body("massless", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(0), T(0) } },
                articulus::SpatialInertia<T> { });
            check(single, "single massless joint");
        }
        {
            articulus::Model<T> chain;
            chain.add_root();
            const auto good = articulus::SpatialInertia<T>::from_com(T(1), { T(0.1), T(0), T(0) },
                articulus::Mat3<T>(T(0.02), T(0), T(0), T(0), T(0.03), T(0), T(0), T(0), T(0.04)));
            const int first
                = chain.add_body("first", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                    articulus::SE3<T>::identity(), good);
            chain.add_body("leaf_massless", first, articulus::JointModel<T>::revolute({ 0, 1, 0 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.2), T(0), T(0) } },
                articulus::SpatialInertia<T> { });
            check(chain, "healthy parent + massless leaf");
        }
    }

    TestCases cases()
    {
        return {
            { "aba_inverts_rnea", [] { test_aba_inverts_rnea(); } },
            { "aba_positive_definite_edge_cases", [] { test_aba_positive_definite_edge_cases(); } },
            { "aba_failure_poisons_output<float>",
                [] { test_aba_failure_poisons_output<float>(); } },
            { "aba_failure_poisons_output<double>",
                [] { test_aba_failure_poisons_output<double>(); } },
            { "aba_light_links<float>", [] { test_aba_light_links<float>(); } },
            { "aba_light_links<double>", [] { test_aba_light_links<double>(); } },
            { "aba_singular_collinear_joints<float>",
                [] { test_aba_singular_collinear_joints<float>(); } },
            { "aba_singular_collinear_joints<double>",
                [] { test_aba_singular_collinear_joints<double>(); } },
            { "aba_tolerance_is_local_to_subtree<float>",
                [] { test_aba_tolerance_is_local_to_subtree<float>(); } },
            { "aba_tolerance_is_local_to_subtree<double>",
                [] { test_aba_tolerance_is_local_to_subtree<double>(); } },
            { "inverse_failure_policy<float>", [] { test_inverse_failure_policy<float>(); } },
            { "inverse_failure_policy<double>", [] { test_inverse_failure_policy<double>(); } },
        };
    }

} // namespace articulus_test::scalar_aba
