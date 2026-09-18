#include <articulus/articulus.hpp>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"

namespace articulus_test::scalar_errors
{

    articulus::Model<double> make_model()
    {
        articulus::Model<double> model;
        model.add_root();
        const int body
            = model.add_body("joint", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<double>::identity());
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

        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::forward_kinematics(model, workspace, static_cast<const T*>(nullptr));
            },
            "scalar FK accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::forward_velocities(model, workspace, q, static_cast<const T*>(nullptr));
            },
            "scalar velocity FK accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::forward_accelerations(
                    model, workspace, q, v, static_cast<const T*>(nullptr));
            },
            "scalar acceleration FK accepts a null acceleration");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::rnea(model, workspace, q, v, a, static_cast<T*>(nullptr)); },
            "scalar RNEA accepts null output storage");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::aba(model, workspace, q, v, static_cast<const T*>(nullptr), output); },
            "scalar ABA accepts null input/output storage");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::integrate(model, q, v, std::numeric_limits<T>::quiet_NaN(), q_output);
            },
            "integration accepts a non-finite timestep");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::integrate(model, static_cast<const T*>(nullptr), v, 0.1, q_output); },
            "integration accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::interpolate(model, q, q, std::numeric_limits<T>::infinity(), q_output);
            },
            "interpolation accepts a non-finite parameter");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::difference(model, q, static_cast<const T*>(nullptr), v_output); },
            "difference accepts a null target configuration");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::distance(model, static_cast<const T*>(nullptr), q); },
            "distance accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::zero(model, static_cast<T*>(nullptr)); },
            "zero configuration accepts null output storage");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::neutral(model, static_cast<T*>(nullptr)); },
            "neutral configuration accepts null output storage");

        std::mt19937 generator(42);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::random_configuration(model, generator, static_cast<T*>(nullptr)); },
            "random configuration accepts null output storage");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::random_configuration(model, generator, q_output, 0.0); },
            "random configuration accepts a non-positive range");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::is_configuration_valid(model, static_cast<const T*>(nullptr)); },
            "configuration validity accepts a null input");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::is_configuration_valid(model, q, std::numeric_limits<T>::quiet_NaN());
            },
            "configuration validity accepts a non-finite tolerance");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::forward_velocities(model, workspace, q, v,
                    static_cast<articulus::SpatialMotion<T>*>(nullptr),
                    static_cast<articulus::ReferenceFrame>(255));
            },
            "scalar kinematics accepts an invalid reference frame");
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
            [&] { state.q_at(0); }, "BatchState accessor accepts malformed storage");
        articulus::BatchState<T> valid_state(model, 2);
        expect_throws_as<std::out_of_range>(
            [&] { valid_state.q_at(model.nq()); }, "BatchState accepts an invalid q index");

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
            [&] { model.set_gravity({ 0.0, 0.0, std::numeric_limits<T>::infinity() }); },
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

    void run()
    {
        test_null_and_nonfinite_inputs();
        test_workspace_state_and_indices();
        test_predicates_and_model_metadata();
    }

} // namespace articulus_test::scalar_errors
