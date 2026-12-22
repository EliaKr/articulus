// Structural checks must fire in every build, including the default one where
// hot-path validation (ARTICULUS_ENABLE_RUNTIME_VALIDATION) is disabled. This
// target intentionally does not force that macro on: it exercises the shipped
// configuration. A structural error is one in the model or object being set up
// (topology, names, limits, sizes), as opposed to a per-call argument.
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/indefinite_models.hpp"
#include "../support/no_dof_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::structural_core
{
    using articulus::JointModel;
    using articulus::SE3;
    using articulus::SpatialInertia;

    articulus::Model<double> make_chain()
    {
        articulus::Model<double> model;
        model.add_root();
        const int link = model.add_body("link", 0, JointModel<double>::revolute({ 0, 0, 1 }),
            SE3<double>::identity(),
            SpatialInertia<double>::from_com(
                1.0, { 0.1, 0, 0 }, articulus::Mat3<double>(0.01, 0, 0, 0, 0.02, 0, 0, 0, 0.03)));
        model.add_frame("tool", link);
        return model;
    }

    // A rejected mutation must leave the model exactly as it was, so a caller
    // that catches the error can keep using it.
    void expect_model_unchanged_and_usable(articulus::Model<double>& model, int bodies, int frames)
    {
        expect(model.num_bodies() == bodies, "rejected add changed the body count");
        expect(model.num_frames() == frames, "rejected add changed the frame count");
        articulus::Workspace<double> workspace(model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()), 0.0);
        std::vector<double> v(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> a(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> tau(static_cast<std::size_t>(model.nv()), 0.0);
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
        for (const double value : tau) {
            expect(std::isfinite(value), "model unusable after a rejected mutation");
        }
    }

    void test_unknown_names()
    {
        const articulus::Model<double> model = make_chain();
        expect(model.body_index("link") == 1, "known body lookup");
        expect(model.frame_index("tool") == 0, "known frame lookup");
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.body_index("typo"); }, "unknown body name");
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.frame_index("typo"); }, "unknown frame name");
        // A frame name is not a body name and vice versa.
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.body_index("tool"); }, "frame name found as a body");
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.frame_index("link"); }, "body name found as a frame");
    }

    void test_joint_info_index()
    {
        const articulus::Model<double> model = make_chain();
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.joint_info(-1); }, "negative joint_info index");
        expect_throws_as<std::out_of_range>(
            [&] { (void)model.joint_info(model.num_bodies()); }, "joint_info index past the end");
    }

    void test_invalid_parent()
    {
        articulus::Model<double> model = make_chain();
        const auto revolute = JointModel<double>::revolute({ 0, 0, 1 });
        expect_throws_as<std::out_of_range>(
            [&] { model.add_body("far", 7, revolute, SE3<double>::identity()); },
            "parent past the end");
        expect_throws_as<std::out_of_range>(
            [&] { model.add_body("neg", -1, revolute, SE3<double>::identity()); },
            "negative parent");
        expect_throws_as<std::out_of_range>(
            [&] { model.add_body("self", model.num_bodies(), revolute, SE3<double>::identity()); },
            "parent equal to the new body's own index");
        // Every overload must check, not only the JointModel one.
        expect_throws_as<std::out_of_range>(
            [&] { model.add_body("view", 9, revolute.view(), SE3<double>::identity()); },
            "view overload accepted an invalid parent");
        expect_throws_as<std::out_of_range>(
            [&] {
                model.add_body(
                    "typed", 9, articulus::RevoluteJoint<double> { }, SE3<double>::identity());
            },
            "typed-joint overload accepted an invalid parent");
        expect_model_unchanged_and_usable(model, 2, 1);

        articulus::Model<double> empty;
        expect_throws_as<std::out_of_range>(
            [&] { empty.add_body("orphan", 0, revolute, SE3<double>::identity()); },
            "body added to a model without a root");
    }

    void test_duplicate_and_empty_names()
    {
        articulus::Model<double> model = make_chain();
        const auto revolute = JointModel<double>::revolute({ 0, 0, 1 });
        expect_throws_as<std::invalid_argument>(
            [&] { model.add_body("link", 0, revolute, SE3<double>::identity()); },
            "duplicate body name");
        expect_throws_as<std::invalid_argument>(
            [&] { model.add_body("tool", 0, revolute, SE3<double>::identity()); },
            "body named like an existing frame");
        expect_throws_as<std::invalid_argument>(
            [&] { model.add_body("", 0, revolute, SE3<double>::identity()); }, "empty body name");
        expect_throws_as<std::invalid_argument>(
            [&] { model.add_frame("tool", 1); }, "duplicate frame name");
        expect_throws_as<std::invalid_argument>(
            [&] { model.add_frame("link", 1); }, "frame named like an existing body");
        expect_throws_as<std::invalid_argument>(
            [&] { model.add_frame("", 1); }, "empty frame name");
        expect_throws_as<std::out_of_range>(
            [&] { model.add_frame("nowhere", 9); }, "frame attached to a missing body");
        expect_throws_as<std::out_of_range>(
            [&] { model.add_frame("nowhere", -1); }, "frame attached to a negative body");
        expect_model_unchanged_and_usable(model, 2, 1);
        expect(model.body_index("link") == 1, "name lookup damaged by rejected duplicate");
    }

    void test_single_root()
    {
        articulus::Model<double> model = make_chain();
        expect_throws_as<std::logic_error>([&] { model.add_root("second"); }, "second root");
        expect_throws_as<std::logic_error>(
            [&] { model.add_free_floating_base("base"); }, "floating base on a non-empty model");
        expect_model_unchanged_and_usable(model, 2, 1);
    }

    void test_joint_limits_and_dynamics()
    {
        articulus::Model<double> model = make_chain();
        const auto revolute = JointModel<double>::revolute({ 0, 0, 1 });
        const auto add
            = [&](const articulus::JointInfo<double>& info, const JointModel<double>& joint) {
                  model.add_body("candidate", 0, joint, SE3<double>::identity(),
                      SpatialInertia<double> { }, info);
              };
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        const auto limited = [](double lower, double upper) {
            articulus::JointInfo<double> info;
            info.limits.has_position_limits = true;
            info.limits.position_lower = lower;
            info.limits.position_upper = upper;
            return info;
        };
        expect_throws_as<std::invalid_argument>(
            [&] { add(limited(1.0, -1.0), revolute); }, "lower limit above upper limit");
        expect_throws_as<std::invalid_argument>(
            [&] { add(limited(nan, 1.0), revolute); }, "NaN lower limit");
        expect_throws_as<std::invalid_argument>(
            [&] { add(limited(0.0, inf), revolute); }, "infinite upper limit");
        expect_throws_as<std::invalid_argument>(
            [&] { add(limited(-1.0, 1.0), JointModel<double>::so3()); },
            "position limits on a multi-DoF joint");

        articulus::JointInfo<double> info;
        info.limits.has_velocity_limit = true;
        info.limits.velocity = -1.0;
        expect_throws_as<std::invalid_argument>(
            [&] { add(info, revolute); }, "negative velocity limit");
        info = { };
        info.limits.has_effort_limit = true;
        info.limits.effort = nan;
        expect_throws_as<std::invalid_argument>(
            [&] { add(info, revolute); }, "non-finite effort limit");
        info = { };
        info.has_damping = true;
        info.damping = -0.5;
        expect_throws_as<std::invalid_argument>([&] { add(info, revolute); }, "negative damping");
        info = { };
        info.has_friction = true;
        info.friction = inf;
        expect_throws_as<std::invalid_argument>(
            [&] { add(info, revolute); }, "non-finite friction");
        expect_model_unchanged_and_usable(model, 2, 1);
    }

    void test_gravity()
    {
        articulus::Model<double> model = make_chain();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_gravity({ 0.0, nan, -9.81 }); }, "NaN gravity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                (void)model.with_gravity({ std::numeric_limits<double>::infinity(), 0.0, 0.0 });
            },
            "infinite gravity");
        expect(model.gravity().z == -9.81, "rejected gravity was applied");
    }

    // The default build checks no pivot in ABA, but a negative mimic cluster must still give a
    // NaN (never a solve on a half-factored block), and the load-time check must still name it.
    void test_negative_mimic_cluster()
    {
        const articulus::Model<double> model = indefinite::negative_mimic_cluster<double>();
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::check_joint_space_inertia(model); },
            "check_joint_space_inertia accepted a negative mimic cluster");
        articulus::Workspace<double> workspace(model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()), 0.0);
        std::vector<double> zero(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> a(static_cast<std::size_t>(model.nv()), 0.0);
        articulus::aba(model, workspace, q.data(), zero.data(), zero.data(), a.data());
        for (const double value : a) {
            expect(!std::isfinite(value), "ABA of a negative mimic cluster gave a finite result");
        }
    }

    // Contacts on a model without degrees of freedom: every constrained entry point rejects them
    // (the dense solve has no room for the forces), also without runtime validation.
    void test_contacts_without_degrees_of_freedom()
    {
        using articulus::ConstraintSettings;
        const articulus::Model<double> model = no_dof::contact_model<double>();
        const articulus::ContactSet<double> set(model, no_dof::contacts());
        articulus::Workspace<double> workspace(model);
        articulus::JvpWorkspace<double> jvp(model);
        articulus::VjpWorkspace<double> vjp(model);
        articulus::DerivativeWorkspace<double> derivatives(model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()), 0.0);
        std::vector<double> forces(static_cast<std::size_t>(set.force_dimension()), 0.0);
        std::vector<double> G(forces.size() * forces.size(), 0.0);
        double* none = nullptr;
        const ConstraintSettings<double> settings { };
        const auto rejects = [](auto&& call, const char* what) {
            expect_throws_as<std::invalid_argument>(call, std::string(what) + " accepted nv == 0");
        };
        rejects(
            [&] {
                articulus::constrained_aba(
                    model, workspace, set, q.data(), none, none, settings, none, forces.data());
            },
            "constrained_aba");
        rejects(
            [&] {
                articulus::impulse_dynamics(
                    model, workspace, set, q.data(), none, 0.0, settings, none, forces.data());
            },
            "impulse_dynamics");
        rejects(
            [&] { articulus::delassus(model, workspace, set, q.data(), G.data()); }, "delassus");
        rejects(
            [&] {
                articulus::constrained_aba_jvp(model, workspace, jvp, set, q.data(), none, none,
                    none, none, none, settings, none, forces.data(), none, forces.data());
            },
            "constrained_aba_jvp");
        rejects(
            [&] {
                articulus::impulse_dynamics_jvp(model, workspace, jvp, set, q.data(), none, 0.0,
                    none, none, settings, none, forces.data(), none, forces.data());
            },
            "impulse_dynamics_jvp");
        rejects(
            [&] {
                articulus::constrained_aba_vjp(model, workspace, vjp, set, q.data(), none, none,
                    none, forces.data(), settings, none, forces.data(), none, none, none);
            },
            "constrained_aba_vjp");
        rejects(
            [&] {
                articulus::impulse_dynamics_vjp(model, workspace, vjp, set, q.data(), none, 0.0,
                    none, forces.data(), settings, none, forces.data(), none, none);
            },
            "impulse_dynamics_vjp");
        rejects(
            [&] {
                articulus::constrained_aba_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), none, none, settings, none, forces.data(), none, none, none, none,
                    none, none);
            },
            "constrained_aba_derivatives");
        rejects(
            [&] {
                articulus::impulse_dynamics_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), none, 0.0, settings, none, forces.data(), none, none, none, none);
            },
            "impulse_dynamics_derivatives");
        rejects(
            [&] {
                articulus::constrained_step(model, workspace, set, q.data(), none, none, 0.01,
                    settings, q.data(), none, forces.data());
            },
            "constrained_step");
        rejects(
            [&] {
                articulus::constrained_step_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), none, none, 0.01, settings, q.data(), none, forces.data(), none, none,
                    none, none, none, none, none, none, none);
            },
            "constrained_step_derivatives");
        rejects(
            [&] {
                articulus::constrained_step_jvp(model, workspace, jvp, set, q.data(), none, none,
                    none, none, none, 0.01, settings, q.data(), none, forces.data(), none, none,
                    forces.data());
            },
            "constrained_step_jvp");
        rejects(
            [&] {
                articulus::constrained_step_vjp(model, workspace, vjp, set, q.data(), none, none,
                    0.01, none, none, none, forces.data(), settings, forces.data(), none, none,
                    none);
            },
            "constrained_step_vjp");
    }

    // Structural physical-inertia validation must run even when hot-path runtime validation is
    // disabled: negative mass, non-PSD inertia, and triangle-inequality violations are rejected
    // by default, while validate_physical == false bypasses only the physical-realizability checks.
    void test_physical_inertia_validation()
    {
        articulus::Model<double> model = make_chain();
        const auto revolute = JointModel<double>::revolute({ 0, 0, 1 });
        const articulus::JointInfo<double> default_info { };
        const auto valid_inertia = SpatialInertia<double>::from_com(
            1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>(0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1));

        const auto neg_mass = SpatialInertia<double>::from_com(
            -1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>(0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1));
        const auto diag_non_psd = SpatialInertia<double>::from_com(
            1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>(1.0, 0, 0, 0, 1.0, 0, 0, 0, -0.5));
        const auto offdiag_non_psd = SpatialInertia<double>::from_com(
            1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>(0.1, 0.5, 0, 0.5, 0.1, 0, 0, 0, 0.1));
        const auto triangle_violation = SpatialInertia<double>::from_com(
            1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>(1.0, 0, 0, 0, 0.1, 0, 0, 0, 0.1));

        // Negative mass is rejected everywhere, even when validate_physical == false.
        expect_throws_with<std::invalid_argument>(
            [&] {
                model.add_body(
                    "neg_mass", 0, revolute, SE3<double>::identity(), neg_mass, default_info);
            },
            "must not be negative", "add_body accepted negative mass");
        expect_throws_with<std::invalid_argument>(
            [&] {
                model.add_body("neg_mass_bypass", 0, revolute, SE3<double>::identity(), neg_mass,
                    default_info, false);
            },
            "must not be negative", "add_body opt-out accepted negative mass");
        expect_throws_with<std::invalid_argument>([&] { (void)model.with_inertia(1, neg_mass); },
            "must not be negative", "with_inertia accepted negative mass");
        expect_throws_with<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, neg_mass, false); }, "must not be negative",
            "with_inertia opt-out accepted negative mass");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::Model<double> fb;
                fb.add_free_floating_base("base", neg_mass);
            },
            "must not be negative", "add_free_floating_base accepted negative mass");

        // Non-PSD inertias (diagonal and off-diagonal) rejected by default.
        for (const auto& bad : { diag_non_psd, offdiag_non_psd }) {
            expect_throws_with<std::invalid_argument>(
                [&] {
                    model.add_body(
                        "non_psd", 0, revolute, SE3<double>::identity(), bad, default_info);
                },
                "positive semi-definite", "add_body accepted non-PSD inertia");
            expect_throws_with<std::invalid_argument>([&] { (void)model.with_inertia(1, bad); },
                "positive semi-definite", "with_inertia accepted non-PSD inertia");
            std::vector<SpatialInertia<double>> inertias = model.inertia();
            inertias[1] = bad;
            expect_throws_with<std::invalid_argument>([&] { (void)model.with_inertias(inertias); },
                "positive semi-definite", "with_inertias accepted non-PSD inertia");
            expect_throws_with<std::invalid_argument>(
                [&] {
                    articulus::Model<double> fb;
                    fb.add_free_floating_base("base", bad);
                },
                "positive semi-definite", "add_free_floating_base accepted non-PSD inertia");
        }

        // Triangle-inequality violation rejected by default.
        expect_throws_with<std::invalid_argument>(
            [&] {
                model.add_body("bad_tri", 0, revolute, SE3<double>::identity(), triangle_violation,
                    default_info);
            },
            "triangle inequality", "add_body accepted triangle-inequality violation");
        expect_throws_with<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, triangle_violation); }, "triangle inequality",
            "with_inertia accepted triangle-inequality violation");
        {
            std::vector<SpatialInertia<double>> inertias = model.inertia();
            inertias[1] = triangle_violation;
            expect_throws_with<std::invalid_argument>([&] { (void)model.with_inertias(inertias); },
                "triangle inequality", "with_inertias accepted triangle-inequality violation");
        }
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::Model<double> fb;
                fb.add_free_floating_base("base", triangle_violation);
            },
            "triangle inequality", "add_free_floating_base accepted triangle-inequality violation");

        // All rejected mutations leave the original model untouched and usable.
        expect_model_unchanged_and_usable(model, 2, 1);

        // Opt-out bypass (validate_physical == false) accepts non-PSD and triangle-inequality
        // inertias across add_body, add_free_floating_base, with_inertia, and with_inertias.
        {
            articulus::Model<double> bypassed = make_chain();
            const int b1 = bypassed.add_body("non_psd_ok", 1, revolute, SE3<double>::identity(),
                diag_non_psd, default_info, false);
            const int b2 = bypassed.add_body("tri_ok", b1, revolute, SE3<double>::identity(),
                triangle_violation, default_info, false);
            expect(bypassed.inertia()[static_cast<std::size_t>(b1)].inertia_com.v[8] == -0.5,
                "add_body non-PSD bypass did not store inertia");
            expect(bypassed.inertia()[static_cast<std::size_t>(b2)].inertia_com.v[0] == 1.0,
                "add_body triangle bypass did not store inertia");
        }
        {
            const articulus::Model<double> m_psd = model.with_inertia(1, offdiag_non_psd, false);
            expect(m_psd.inertia()[1].inertia_com.v[1] == 0.5,
                "with_inertia non-PSD bypass did not store inertia");
            const articulus::Model<double> m_tri = model.with_inertia(1, triangle_violation, false);
            expect(m_tri.inertia()[1].inertia_com.v[0] == 1.0,
                "with_inertia triangle bypass did not store inertia");

            std::vector<SpatialInertia<double>> inertias = model.inertia();
            inertias[1] = triangle_violation;
            const articulus::Model<double> m_all = model.with_inertias(inertias, false);
            expect(m_all.inertia()[1].inertia_com.v[0] == 1.0,
                "with_inertias triangle bypass did not store inertia");
        }
        {
            articulus::Model<double> fb_psd;
            const int base
                = fb_psd.add_free_floating_base("base", diag_non_psd, default_info, false);
            expect(fb_psd.inertia()[static_cast<std::size_t>(base)].inertia_com.v[8] == -0.5,
                "add_free_floating_base non-PSD bypass did not store inertia");
            articulus::Model<double> fb_tri;
            const int base2
                = fb_tri.add_free_floating_base("base", triangle_violation, default_info, false);
            expect(fb_tri.inertia()[static_cast<std::size_t>(base2)].inertia_com.v[0] == 1.0,
                "add_free_floating_base triangle bypass did not store inertia");
        }
        // Valid inertia is accepted by default.
        const articulus::Model<double> m_ok = model.with_inertia(1, valid_inertia);
        expect(m_ok.inertia()[1].mass == 1.0, "valid inertia rejected");
    }

    void test_batch_state_size()
    {
        const articulus::Model<double> model = make_chain();
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::BatchState<double> state(model, -1); }, "negative batch size");
    }

    TestCases cases()
    {
        return {
            { "unknown_names", [] { test_unknown_names(); } },
            { "joint_info_index", [] { test_joint_info_index(); } },
            { "invalid_parent", [] { test_invalid_parent(); } },
            { "duplicate_and_empty_names", [] { test_duplicate_and_empty_names(); } },
            { "single_root", [] { test_single_root(); } },
            { "joint_limits_and_dynamics", [] { test_joint_limits_and_dynamics(); } },
            { "gravity", [] { test_gravity(); } },
            { "batch_state_size", [] { test_batch_state_size(); } },
            { "negative_mimic_cluster", [] { test_negative_mimic_cluster(); } },
            { "contacts_without_degrees_of_freedom",
                [] { test_contacts_without_degrees_of_freedom(); } },
            { "physical_inertia_validation", [] { test_physical_inertia_validation(); } },
        };
    }

} // namespace articulus_test::structural_core

int main(int argc, char** argv)
{
    std::cout << "runtime validation macro: " << ARTICULUS_ENABLE_RUNTIME_VALIDATION << '\n';
    return articulus_test::run_tests("articulus structural tests (core)",
        { { "core", &articulus_test::structural_core::cases } }, argc, argv);
}
