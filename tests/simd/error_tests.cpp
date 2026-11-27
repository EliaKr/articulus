#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/simd.hpp>

#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_errors
{

    void test_buffers_and_parameters()
    {
        using T = float;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> workspace(model, batch_size);
        const std::vector<T> q(model.nq() * batch_size, T(0));
        const std::vector<T> v(model.nv() * batch_size, T(0));
        const std::vector<T> a(model.nv() * batch_size, T(0));
        std::vector<T> tau(model.nv() * batch_size, T(0));
        std::mt19937 generator(42);

        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::forward_kinematics(
                    model, workspace, static_cast<const T*>(nullptr));
            },
            "SIMD FK accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::forward_velocities(
                    model, workspace, q.data(), static_cast<const T*>(nullptr));
            },
            "SIMD velocity FK accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::forward_accelerations(
                    model, workspace, q.data(), v.data(), static_cast<const T*>(nullptr));
            },
            "SIMD acceleration FK accepts a null acceleration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::rnea(
                    model, workspace, q.data(), v.data(), a.data(), static_cast<T*>(nullptr));
            },
            "SIMD RNEA accepts null output storage");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::aba(model, workspace, q.data(), v.data(),
                    static_cast<const T*>(nullptr), tau.data());
            },
            "SIMD ABA accepts null torque storage");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::integrate(model, workspace, q.data(), v.data(),
                    std::numeric_limits<T>::quiet_NaN(), tau.data());
            },
            "SIMD integration accepts a non-finite timestep");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::interpolate(model, workspace, q.data(), q.data(),
                    std::numeric_limits<T>::infinity(), tau.data());
            },
            "SIMD interpolation accepts a non-finite parameter");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::random_configuration(
                    model, workspace, generator, tau.data(), T(0));
            },
            "SIMD random configuration accepts a non-positive range");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::forward_velocities(model, workspace, q.data(), v.data(),
                    static_cast<articulus::SpatialMotion<T>*>(nullptr),
                    static_cast<articulus::ReferenceFrame>(255));
            },
            "SIMD kinematics accepts an invalid reference frame");

        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::update_frames(model, workspace); },
            "SIMD frame update before FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::update_frame_velocities(model, workspace); },
            "SIMD frame velocity update before velocity FK is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::update_frame_accelerations(model, workspace); },
            "SIMD frame acceleration update before acceleration FK is not a valid operation");

        auto other_model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> other_workspace(other_model, batch_size);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::forward_kinematics(model, other_workspace, q.data()); },
            "SIMD workspace from another model is accepted");
    }

    void test_batch_validation_and_download_lifecycle()
    {
        using T = float;
        constexpr int width = 4;
        const auto model = models::revolute_with_tool<T>();

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::Workspace<T, width> invalid(model, 1, -1); },
            "negative SIMD thread count is accepted");
        articulus::simd::Workspace<T, width> workspace(model, 1);
        expect_throws_as<std::invalid_argument>([&] { workspace.parallel_for(-1, [](int) { }); },
            "negative SIMD parallel-for count is accepted");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::BatchView<T, width> invalid(
                    model, 1, nullptr, nullptr, nullptr, nullptr);
            },
            "SIMD BatchView accepts null storage for a non-empty batch");

        articulus::BatchState<T> malformed(model, 2);
        malformed.q.pop_back();
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::BatchView<T, width> invalid(model, malformed); },
            "SIMD BatchView accepts malformed BatchState storage");

        articulus::simd::Batch<T, width> batch(model, 1);
        std::vector<articulus::SE3<T>> poses(model.num_bodies());
        expect_throws_as<std::logic_error>([&] { batch.download_body_poses(poses); },
            "SIMD pose download before FK is not rejected");
        std::vector<articulus::SpatialMotion<T>> velocities(model.num_bodies());
        expect_throws_as<std::logic_error>([&] { batch.download_body_velocities(velocities); },
            "SIMD velocity download before FK is not rejected");
        articulus::BatchState<T> accelerations(model, 1);
        expect_throws_as<std::logic_error>([&] { batch.download_accelerations(accelerations); },
            "SIMD generalized acceleration download before ABA is not rejected");
    }

    // The Batch and BatchView overloads with caller outputs check those outputs and the model,
    // like the workspace overloads.
    void test_batch_overload_outputs()
    {
        using T = float;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = models::revolute_with_tool<T>();
        const auto other = models::revolute_with_tool<T>();
        articulus::simd::Batch<T, width> batch(model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        articulus::simd::BatchView<T, width> view(model, state);
        std::vector<T> matrix(static_cast<std::size_t>(model.nv()) * model.nv() * batch_size);
        T* none = nullptr;
        const auto check = [&](auto& target, const char* what) {
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::crba(model, target, none); },
                std::string(what) + " crba accepts a null M");
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::crba(other, target, matrix.data()); },
                std::string(what) + " crba accepts another model");
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::inverse_mass_matrix(model, target, none); },
                std::string(what) + " inverse_mass_matrix accepts a null Minv");
            expect_throws_as<std::invalid_argument>(
                [&] { articulus::simd::rnea_derivatives(model, target, matrix.data(), none); },
                std::string(what) + " rnea_derivatives accepts a null dtau_dv");
            expect_throws_as<std::invalid_argument>(
                [&] {
                    articulus::simd::aba_derivatives(
                        model, target, matrix.data(), matrix.data(), none);
                },
                std::string(what) + " aba_derivatives accepts a null ddq_dtau");
        };
        check(batch, "Batch");
        check(view, "BatchView");
    }

    // Center of mass, its Jacobian and the Jacobian time derivatives: null inputs and outputs,
    // states that were not computed, out-of-range targets, unknown reference frames and a
    // workspace of another model.
    void test_center_of_mass_and_derivative_errors()
    {
        using T = float;
        using articulus::ReferenceFrame;
        using articulus::Vec3;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> workspace(model, batch_size);
        const std::vector<T> q(model.nq() * batch_size, T(0));
        const std::vector<T> v(model.nv() * batch_size, T(0));
        const std::vector<T> a(model.nv() * batch_size, T(0));
        const T* null_input = nullptr;
        std::vector<Vec3<T>> com(batch_size), vcom(batch_size), acom(batch_size);
        std::vector<T> matrix(static_cast<std::size_t>(6) * model.nv() * batch_size);
        const auto bad_reference = static_cast<ReferenceFrame>(255);
        const auto null_vectors = static_cast<Vec3<T>*>(nullptr);

        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::center_of_mass(model, workspace, null_input, com.data()); },
            "SIMD COM accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::center_of_mass(model, workspace, q.data(), null_vectors); },
            "SIMD COM accepts a null position output");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(
                    model, workspace, q.data(), null_input, com.data(), vcom.data());
            },
            "SIMD COM velocity accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(
                    model, workspace, q.data(), v.data(), com.data(), null_vectors);
            },
            "SIMD COM velocity accepts a null velocity output");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(model, workspace, q.data(), v.data(), null_input,
                    com.data(), vcom.data(), acom.data());
            },
            "SIMD COM acceleration accepts a null acceleration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass(model, workspace, q.data(), v.data(), a.data(),
                    com.data(), vcom.data(), null_vectors);
            },
            "SIMD COM acceleration accepts a null acceleration output");

        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass_jacobian(
                    model, workspace, null_input, matrix.data());
            },
            "SIMD COM Jacobian accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass_jacobian(
                    model, workspace, q.data(), static_cast<T*>(nullptr));
            },
            "SIMD COM Jacobian accepts a null output");
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::center_of_mass_jacobian(model, workspace, matrix.data()); },
            "SIMD COM Jacobian without body poses is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, matrix.data());
            },
            "SIMD COM Jacobian derivative without velocities is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, q.data(), null_input, matrix.data());
            },
            "SIMD COM Jacobian derivative accepts a null velocity");

        // Poses alone do not make the velocity-dependent results valid.
        articulus::simd::forward_kinematics(model, workspace, q.data());
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::center_of_mass_jacobian_time_derivative(
                    model, workspace, matrix.data());
            },
            "SIMD COM Jacobian derivative with poses only is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(model, workspace, 1, matrix.data());
            },
            "SIMD body Jacobian derivative with poses only is not a valid operation");
        expect_throws_as<std::logic_error>(
            [&] {
                articulus::simd::frame_jacobian_time_derivative(model, workspace, 0, matrix.data());
            },
            "SIMD frame Jacobian derivative with poses only is not a valid operation");

        articulus::simd::Workspace<T, width> fresh(model, batch_size);
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::body_jacobian_time_derivative(model, fresh, 1, matrix.data()); },
            "SIMD body Jacobian derivative from an uninitialized workspace is not a valid "
            "operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, null_input, v.data(), 1, matrix.data());
            },
            "SIMD body Jacobian derivative accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), null_input, 1, matrix.data());
            },
            "SIMD body Jacobian derivative accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 1, static_cast<T*>(nullptr));
            },
            "SIMD body Jacobian derivative accepts a null output");
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), -1, matrix.data());
            },
            "negative SIMD body Jacobian derivative index is not rejected as out of range");
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 2, matrix.data());
            },
            "SIMD body Jacobian derivative index past the last body is not rejected");
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::simd::frame_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 1, matrix.data());
            },
            "invalid SIMD frame Jacobian derivative index is not rejected as out of range");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 1, matrix.data(), bad_reference);
            },
            "SIMD body Jacobian derivative accepts an invalid reference frame");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::frame_jacobian_time_derivative(
                    model, fresh, q.data(), v.data(), 0, matrix.data(), bad_reference);
            },
            "SIMD frame Jacobian derivative accepts an invalid reference frame");

        auto other_model = models::revolute_with_tool<T>();
        articulus::simd::Workspace<T, width> other_workspace(other_model, batch_size);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::center_of_mass(model, other_workspace, q.data(), com.data()); },
            "SIMD COM accepts a workspace from another model");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::body_jacobian_time_derivative(
                    model, other_workspace, q.data(), v.data(), 1, matrix.data());
            },
            "SIMD body Jacobian derivative accepts a workspace from another model");

        // The joint-rate cache: velocities are required, inputs are checked, and the workspace
        // must belong to the model.
        articulus::simd::Workspace<T, width> rate_workspace(model, batch_size);
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::compute_jacobians_time_derivative(model, rate_workspace); },
            "SIMD rate cache from an uninitialized workspace is not a valid operation");
        articulus::simd::forward_kinematics(model, rate_workspace, q.data());
        expect_throws_as<std::logic_error>(
            [&] { articulus::simd::compute_jacobians_time_derivative(model, rate_workspace); },
            "SIMD rate cache with poses only is not a valid operation");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, rate_workspace, null_input, v.data());
            },
            "SIMD rate cache accepts a null configuration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, rate_workspace, q.data(), null_input);
            },
            "SIMD rate cache accepts a null velocity");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::simd::compute_jacobians_time_derivative(
                    model, other_workspace, q.data(), v.data());
            },
            "SIMD rate cache accepts a workspace from another model");
        articulus::simd::compute_jacobians_time_derivative(
            model, rate_workspace, q.data(), v.data());
        expect(rate_workspace.has_jacobians() && rate_workspace.has_jacobian_rates(),
            "the SIMD rate cache did not build both caches");
        articulus::simd::forward_velocities(model, rate_workspace, q.data(), v.data());
        expect(!rate_workspace.has_jacobian_rates() && !rate_workspace.has_jacobians(),
            "new SIMD velocities do not invalidate the rate cache");

        // The valid calls still work after all the rejections.
        articulus::simd::center_of_mass(
            model, workspace, q.data(), v.data(), a.data(), com.data(), vcom.data(), acom.data());
        articulus::simd::center_of_mass_jacobian_time_derivative(model, workspace, matrix.data());
        articulus::simd::body_jacobian_time_derivative(model, workspace, 1, matrix.data());
        articulus::simd::frame_jacobian_time_derivative(model, workspace, 0, matrix.data());
    }

    TestCases cases()
    {
        return {
            { "buffers_and_parameters", [] { test_buffers_and_parameters(); } },
            { "batch_validation_and_download_lifecycle",
                [] { test_batch_validation_and_download_lifecycle(); } },
            { "batch_overload_outputs", [] { test_batch_overload_outputs(); } },
            { "center_of_mass_and_derivative_errors",
                [] { test_center_of_mass_and_derivative_errors(); } },
        };
    }

} // namespace articulus_test::simd_errors
