#include <articulus/articulus.hpp>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_errors
{

    articulus::Model<double> make_model()
    {
        articulus::Model<double> model;
        model.add_root();
        const int body
            = model.add_body("joint", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<double>::identity(),
                articulus::SpatialInertia<double>::from_com(
                    1.0, { }, articulus::Mat3<double>::identity()));
        model.add_frame("tool", body);
        return model;
    }

    void test_null_and_nonfinite_inputs()
    {
        using T = double;
        auto model = make_model();
        articulus::Workspace<T> workspace(model);
        const T q[] = { 0.1 };
        const T v[] = { 0.2 };
        const T a[] = { 0.3 };
        T* output = nullptr;
        T q_output[1] { };
        T v_output[1] { };

        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::forward_kinematics(model, workspace, static_cast<const T*>(nullptr));
            },
            "must not be null", "scalar FK accepts a null configuration");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::forward_velocities(model, workspace, q, static_cast<const T*>(nullptr));
            },
            "must not be null", "scalar velocity FK accepts a null velocity");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::forward_accelerations(
                    model, workspace, q, v, static_cast<const T*>(nullptr));
            },
            "must not be null", "scalar acceleration FK accepts a null acceleration");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::rnea(model, workspace, q, v, a, static_cast<T*>(nullptr)); },
            "must not be null", "scalar RNEA accepts null output storage");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::aba(model, workspace, q, v, static_cast<const T*>(nullptr), output); },
            "must not be null", "scalar ABA accepts null input/output storage");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::integrate(model, q, v, std::numeric_limits<T>::quiet_NaN(), q_output);
            },
            "must be finite", "integration accepts a non-finite timestep");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::integrate(model, static_cast<const T*>(nullptr), v, 0.1, q_output); },
            "must not be null", "integration accepts a null configuration");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::interpolate(model, q, q, std::numeric_limits<T>::infinity(), q_output);
            },
            "must be finite", "interpolation accepts a non-finite parameter");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::difference(model, q, static_cast<const T*>(nullptr), v_output); },
            "must not be null", "difference accepts a null target configuration");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::distance(model, static_cast<const T*>(nullptr), q); },
            "must not be null", "distance accepts a null configuration");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::zero(model, static_cast<T*>(nullptr)); }, "must not be null",
            "zero configuration accepts null output storage");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::neutral(model, static_cast<T*>(nullptr)); }, "must not be null",
            "neutral configuration accepts null output storage");

        std::mt19937 generator(42);
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::random_configuration(model, generator, static_cast<T*>(nullptr)); },
            "must not be null", "random configuration accepts null output storage");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::random_configuration(model, generator, q_output, 0.0); },
            "must be positive", "random configuration accepts a non-positive range");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::is_configuration_valid(model, static_cast<const T*>(nullptr)); },
            "must not be null", "configuration validity accepts a null input");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::is_configuration_valid(model, q, std::numeric_limits<T>::quiet_NaN());
            },
            "must be finite", "configuration validity accepts a non-finite tolerance");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::forward_velocities(model, workspace, q, v,
                    static_cast<articulus::SpatialMotion<T>*>(nullptr),
                    static_cast<articulus::ReferenceFrame>(255));
            },
            "Unknown reference frame", "scalar kinematics accepts an invalid reference frame");

        const T q_nan[] = { std::numeric_limits<T>::quiet_NaN() };
        const T v_inf[] = { std::numeric_limits<T>::infinity() };
        T tau_out[1] { };
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::rnea(model, workspace, q_nan, v, a, tau_out); }, "must be finite",
            "scalar RNEA accepts non-finite configuration");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::aba(model, workspace, q, v_inf, a, tau_out); }, "must be finite",
            "scalar ABA accepts non-finite velocity");
    }

    void test_workspace_state_and_indices()
    {
        using T = double;
        auto model = make_model();
        articulus::Workspace<T> workspace(model);
        const T q[] = { 0.1 };
        const T v[] = { 0.2 };
        const T a[] = { 0.3 };
        T jacobian[6] { };

        expect_throws_as<std::logic_error>([&] { articulus::update_frames(model, workspace); },
            "frame update before FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::update_frame_velocities(model, workspace); },
            "frame velocity update before velocity FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::update_frame_accelerations(model, workspace); },
            "frame acceleration update before acceleration FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::body_jacobian(model, workspace, 1, jacobian); },
            "Jacobian from an uninitialized workspace is not a valid operation");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::body_jacobian(model, workspace, -1, jacobian); },
            "negative body Jacobian index is not rejected as out of range");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::frame_jacobian(model, workspace, 1, jacobian); },
            "invalid frame Jacobian index is not rejected as out of range");

        auto other_model = make_model();
        articulus::Workspace<T> other_workspace(other_model);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::forward_kinematics(model, other_workspace, q); },
            "workspace from another model is accepted");

        articulus::BatchState<T> state(model, 2);
        state.q.pop_back();
        expect_throws_as<std::invalid_argument>(
            [&] { state.validate(); }, "malformed BatchState storage is accepted");
        expect_throws_as<std::invalid_argument>(
            [&] { state.q_of(0); }, "BatchState accessor accepts malformed storage");
        articulus::BatchState<T> valid_state(model, 2);
        expect_throws_as<std::out_of_range>(
            [&] { valid_state.q_of(2); }, "BatchState accepts an invalid environment");

        articulus::Model<T> singular;
        singular.add_root();
        singular.add_body("zero_inertia", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity());
        articulus::Workspace<T> singular_workspace(singular);
        const T singular_q[] = { 0 };
        const T singular_v[] = { 0 };
        const T singular_tau[] = { 0 };
        T singular_a[] = { 0 };
        expect_throws_as<std::domain_error>(
            [&] {
                articulus::aba(
                    singular, singular_workspace, singular_q, singular_v, singular_tau, singular_a);
            },
            "singular ABA inertia is not reported as a domain error");

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::BatchWorkspace<T> invalid_batch_workspace(model, -1); },
            "negative batch workspace size is accepted");

        (void)v;
        (void)a;
    }

    void test_predicates_and_model_metadata()
    {
        using T = double;
        auto model = make_model();
        T q[] = { std::numeric_limits<T>::quiet_NaN() };
        expect(!articulus::is_configuration_valid(model, q),
            "configuration validity should return false for a non-finite value");

        expect_throws_as<std::invalid_argument>(
            [&] { model.add_frame("", 0); }, "empty frame names are accepted");
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_gravity({ 0.0, 0.0, std::numeric_limits<T>::infinity() }); },
            "non-finite gravity is accepted");

        articulus::JointInfo<T> invalid_limits;
        invalid_limits.limits.has_position_limits = true;
        invalid_limits.limits.position_lower = 1.0;
        invalid_limits.limits.position_upper = -1.0;
        articulus::Model<T> invalid_model;
        invalid_model.add_root();
        expect_throws_as<std::invalid_argument>(
            [&] {
                invalid_model.add_body("invalid", 0,
                    articulus::JointModel<T>::revolute({ 0, 0, 1 }), articulus::SE3<T>::identity(),
                    articulus::SpatialInertia<T> { }, invalid_limits);
            },
            "inverted model limits are accepted");
    }

    // Center of mass, its Jacobian and the Jacobian time derivatives: null inputs and outputs,
    // states that were not computed, out-of-range targets, unknown reference frames and a
    // workspace of another model.
    void test_center_of_mass_and_derivative_errors()
    {
        using T = double;
        using articulus::ReferenceFrame;
        using articulus::Vec3;
        auto model = make_model();
        articulus::Workspace<T> workspace(model);
        const T q[] = { 0.1 };
        const T v[] = { 0.2 };
        const T a[] = { 0.3 };
        const T* null_input = nullptr;
        Vec3<T> com, vcom, acom;
        T matrix[6] { };
        const auto bad_reference = static_cast<ReferenceFrame>(255);

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::center_of_mass(model, workspace, null_input, &com); },
            "COM accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::center_of_mass(model, workspace, q, static_cast<Vec3<T>*>(nullptr)); },
            "COM accepts a null position output");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::center_of_mass(model, workspace, q, null_input, &com, &vcom); },
            "COM velocity accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::center_of_mass(
                    model, workspace, q, v, &com, static_cast<Vec3<T>*>(nullptr));
            },
            "COM velocity accepts a null velocity output");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::center_of_mass(model, workspace, q, v, null_input, &com, &vcom, &acom);
            },
            "COM acceleration accepts a null acceleration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::center_of_mass(
                    model, workspace, q, v, a, &com, &vcom, static_cast<Vec3<T>*>(nullptr));
            },
            "COM acceleration accepts a null acceleration output");

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::center_of_mass_jacobian(model, workspace, null_input, matrix); },
            "COM Jacobian accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::center_of_mass_jacobian(model, workspace, q, static_cast<T*>(nullptr));
            },
            "COM Jacobian accepts a null output");
        expect_throws_as<std::logic_error>(
            [&] { articulus::center_of_mass_jacobian(model, workspace, matrix); },
            "COM Jacobian without body poses is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::center_of_mass_jacobian_time_derivative(model, workspace, matrix); },
            "COM Jacobian derivative without velocities is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::center_of_mass_jacobian_time_derivative(
                    model, workspace, q, null_input, matrix);
            },
            "COM Jacobian derivative accepts a null velocity");

        // Poses alone do not make the velocity-dependent results valid.
        articulus::forward_kinematics(model, workspace, q);
        expect_throws_as<std::logic_error>(
            [&] { articulus::center_of_mass_jacobian_time_derivative(model, workspace, matrix); },
            "COM Jacobian derivative with poses only is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::body_jacobian_time_derivative(model, workspace, 1, matrix); },
            "body Jacobian derivative with poses only is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::frame_jacobian_time_derivative(model, workspace, 0, matrix); },
            "frame Jacobian derivative with poses only is not a valid operation");

        articulus::Workspace<T> fresh(model);
        expect_throws_as<std::logic_error>(
            [&] { articulus::body_jacobian_time_derivative(model, fresh, 1, matrix); },
            "body Jacobian derivative from an uninitialized workspace is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::body_jacobian_time_derivative(model, fresh, null_input, v, 1, matrix);
            },
            "body Jacobian derivative accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::body_jacobian_time_derivative(model, fresh, q, null_input, 1, matrix);
            },
            "body Jacobian derivative accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::body_jacobian_time_derivative(
                    model, fresh, q, v, 1, static_cast<T*>(nullptr));
            },
            "body Jacobian derivative accepts a null output");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::body_jacobian_time_derivative(model, fresh, q, v, -1, matrix); },
            "negative body Jacobian derivative index is not rejected as out of range");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::body_jacobian_time_derivative(model, fresh, q, v, 2, matrix); },
            "body Jacobian derivative index past the last body is not rejected");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::frame_jacobian_time_derivative(model, fresh, q, v, 1, matrix); },
            "invalid frame Jacobian derivative index is not rejected as out of range");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::body_jacobian_time_derivative(
                    model, fresh, q, v, 1, matrix, bad_reference);
            },
            "body Jacobian derivative accepts an invalid reference frame");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::frame_jacobian_time_derivative(
                    model, fresh, q, v, 0, matrix, bad_reference);
            },
            "frame Jacobian derivative accepts an invalid reference frame");

        auto other_model = make_model();
        articulus::Workspace<T> other_workspace(other_model);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::center_of_mass(model, other_workspace, q, &com); },
            "COM accepts a workspace from another model");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::body_jacobian_time_derivative(model, other_workspace, q, v, 1, matrix);
            },
            "body Jacobian derivative accepts a workspace from another model");

        // The joint-rate cache: velocities are required, inputs are checked, and the workspace
        // must belong to the model.
        articulus::Workspace<T> rate_workspace(model);
        expect_throws_as<std::logic_error>(
            [&] { articulus::compute_jacobians_time_derivative(model, rate_workspace); },
            "rate cache from an uninitialized workspace is not a valid operation");
        articulus::forward_kinematics(model, rate_workspace, q);
        expect_throws_as<std::logic_error>(
            [&] { articulus::compute_jacobians_time_derivative(model, rate_workspace); },
            "rate cache with poses only is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::compute_jacobians_time_derivative(model, rate_workspace, null_input, v);
            },
            "rate cache accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::compute_jacobians_time_derivative(model, rate_workspace, q, null_input);
            },
            "rate cache accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::compute_jacobians_time_derivative(model, other_workspace, q, v); },
            "rate cache accepts a workspace from another model");
        articulus::compute_jacobians_time_derivative(model, rate_workspace, q, v);
        expect(rate_workspace.has_jacobians() && rate_workspace.has_jacobian_rates(),
            "the rate cache did not build both caches");
        articulus::forward_velocities(model, rate_workspace, q, v);
        expect(!rate_workspace.has_jacobian_rates() && !rate_workspace.has_jacobians(),
            "new velocities do not invalidate the rate cache");

        // The valid calls still work after all the rejections.
        articulus::center_of_mass(model, workspace, q, v, a, &com, &vcom, &acom);
        articulus::center_of_mass_jacobian_time_derivative(model, workspace, matrix);
        articulus::body_jacobian_time_derivative(model, workspace, 1, matrix);
        articulus::frame_jacobian_time_derivative(model, workspace, 0, matrix);

        // Replacing inertias must not leave a positive-mass model with zero total mass.
        expect_throws_as<std::invalid_argument>(
            [&] { (void)model.with_inertia(1, articulus::SpatialInertia<T> { }); },
            "with_inertia allows zeroing out total model mass");
        std::vector<articulus::SpatialInertia<T>> zero_inertias(
            static_cast<std::size_t>(model.num_bodies()));
        expect_throws_as<std::invalid_argument>([&] { (void)model.with_inertias(zero_inertias); },
            "with_inertias allows zeroing out total model mass");

        articulus::Model<T> massless;
        massless.add_root();
        massless.add_body("massless", 0, articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }),
            articulus::SE3<T>::identity());
        articulus::Workspace<T> massless_ws(massless);
        expect_throws_as<std::domain_error>(
            [&] { articulus::center_of_mass(massless, massless_ws, q, &com); },
            "COM accepts a zero-total-mass model");
    }

    // Restitution in [0, 1], dt >= 0 (dt == 0 returns input state), non-finite
    // state inputs rejected under runtime validation, and non-unit/zero quaternions normalized in
    // dynamics while rejected by is_configuration_valid for both SO(3) and SE(3) joints.
    void test_input_policies()
    {
        using T = double;
        const T nan = std::numeric_limits<T>::quiet_NaN();
        const T inf = std::numeric_limits<T>::infinity();

        auto model = make_model();
        articulus::Workspace<T> ws(model);
        const T q[1] = { 0.1 }, v[1] = { 0.2 }, a[1] = { 0.3 }, tau[1] = { 0.4 };
        const T q_nan[1] = { nan }, v_inf[1] = { inf }, a_nan[1] = { nan }, tau_inf[1] = { inf };
        T out[1] { }, qn[1] { }, vn[1] { }, M[1] { };

        // Non-finite q, v, a, tau rejected under runtime validation.
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::rnea(model, ws, q_nan, v, a, out); }, "rnea rejects NaN q");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::rnea(model, ws, q, v_inf, a, out); }, "rnea rejects Inf v");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::rnea(model, ws, q, v, a_nan, out); }, "rnea rejects NaN a");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::aba(model, ws, q_nan, v, tau, out); }, "aba rejects NaN q");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::aba(model, ws, q, v_inf, tau, out); }, "aba rejects Inf v");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::aba(model, ws, q, v, tau_inf, out); }, "aba rejects Inf tau");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::crba(model, ws, q_nan, M); }, "crba rejects NaN q");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::step(model, ws, q_nan, v, tau, 0.01, qn, vn); }, "step rejects NaN q");

        // Negative dt rejected; dt == 0 returns input state.
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::step(model, ws, q, v, tau, -0.01, qn, vn); },
            "must be finite and non-negative", "step rejects negative dt");
        articulus::step(model, ws, q, v, tau, 0.0, qn, vn);
        expect_near(qn[0], q[0], 1e-15, "step(dt=0) preserves q");
        expect_near(vn[0], v[0], 1e-15, "step(dt=0) preserves v");

        // Restitution outside [0, 1] rejected in impulse_dynamics.
        const articulus::ContactSet<T> set(model,
            { { 0, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned } });
        const articulus::ConstraintSettings<T> settings { };
        T imp[3] { };
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::impulse_dynamics(model, ws, set, q, v, -0.1, settings, vn, imp); },
            "must be finite and in [0, 1]", "impulse_dynamics rejects e < 0");
        expect_throws_with<std::invalid_argument>(
            [&] { articulus::impulse_dynamics(model, ws, set, q, v, 1.1, settings, vn, imp); },
            "must be finite and in [0, 1]", "impulse_dynamics rejects e > 1");

        // Non-unit and zero quaternions on SO(3) and SE(3) free joints.
        articulus::Model<T> free_ball;
        const auto inertia = articulus::SpatialInertia<T>::from_com(
            1.5, { 0.02, -0.01, 0.03 }, articulus::Mat3<T>::identity() * 0.05);
        const int base = free_ball.add_free_floating_base("base", inertia);
        free_ball.add_body("ball", base, articulus::JointModel<T>::so3(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.1, 0.0, 0.0 } }, inertia);
        articulus::Workspace<T> fb_ws(free_ball);
        std::vector<T> q_unit(static_cast<std::size_t>(free_ball.nq()));
        std::mt19937_64 rng(991);
        articulus::random_configuration(free_ball, rng, q_unit.data());
        std::vector<T> q_scaled = q_unit;
        for (int k : { 0, 1, 2, 3, 7, 8, 9, 10 }) {
            q_scaled[static_cast<std::size_t>(k)] *= T(2);
        }
        expect(!articulus::is_configuration_valid(free_ball, q_scaled.data()),
            "non-unit quaternions are invalid");
        std::vector<T> q_zero_free = q_unit;
        for (int k = 0; k < 4; ++k) {
            q_zero_free[static_cast<std::size_t>(k)] = T(0);
        }
        expect(!articulus::is_configuration_valid(free_ball, q_zero_free.data()),
            "zero free-joint quaternion is invalid");

        std::vector<T> v_fb(static_cast<std::size_t>(free_ball.nv()), T(0.15));
        std::vector<T> tau_fb(static_cast<std::size_t>(free_ball.nv()), T(0.25));
        std::vector<T> out1(v_fb.size()), out2(v_fb.size());
        articulus::rnea(free_ball, fb_ws, q_unit.data(), v_fb.data(), tau_fb.data(), out1.data());
        articulus::rnea(free_ball, fb_ws, q_scaled.data(), v_fb.data(), tau_fb.data(), out2.data());
        expect_all_near_relative(out2, out1, 1e-12, "RNEA normalizes non-unit quaternions");
        articulus::aba(free_ball, fb_ws, q_unit.data(), v_fb.data(), tau_fb.data(), out1.data());
        articulus::aba(free_ball, fb_ws, q_scaled.data(), v_fb.data(), tau_fb.data(), out2.data());
        expect_all_near_relative(out2, out1, 1e-12, "ABA normalizes non-unit quaternions");

        // Zero quaternion normalizes to identity in RNEA.
        std::vector<T> q_id_free = q_zero_free;
        q_id_free[0] = T(1);
        articulus::rnea(
            free_ball, fb_ws, q_id_free.data(), v_fb.data(), tau_fb.data(), out1.data());
        articulus::rnea(
            free_ball, fb_ws, q_zero_free.data(), v_fb.data(), tau_fb.data(), out2.data());
        expect_all_near_relative(out2, out1, 1e-12, "RNEA normalizes zero quaternion to identity");
    }

    TestCases cases()
    {
        return {
            { "null_and_nonfinite_inputs", [] { test_null_and_nonfinite_inputs(); } },
            { "workspace_state_and_indices", [] { test_workspace_state_and_indices(); } },
            { "predicates_and_model_metadata", [] { test_predicates_and_model_metadata(); } },
            { "center_of_mass_and_derivative_errors",
                [] { test_center_of_mass_and_derivative_errors(); } },
            { "input_policies", [] { test_input_policies(); } },
        };
    }

} // namespace articulus_test::scalar_errors
