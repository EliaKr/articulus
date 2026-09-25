#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/cuda.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"

namespace
{

    template <class T> articulus::Model<T> make_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const int body = model.add_body("joint", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
            articulus::SE3<T>::identity());
        model.add_frame("tool", body);
        return model;
    }

} // namespace

using articulus_test::expect;
using articulus_test::expect_throws_as;

    // Center of mass, its Jacobian and the Jacobian time derivatives: invalid arguments, results
    // that were not computed (or were invalidated by a new state), and a device model that does
    // not own the batch.
    static void run_center_of_mass_error_tests()
    {
        using T = float;
        using articulus::ReferenceFrame;
        const auto model = make_model<T>();
        articulus::cuda::DeviceModel<T> device_model(model);
        const int batch_size = 2;
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        batch.upload_state(state);
        const auto bad_reference = static_cast<ReferenceFrame>(255);
        const auto sync = [] { articulus::cuda::detail::check(cudaDeviceSynchronize(), "sync"); };

        // Arguments.
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::center_of_mass(device_model, batch, -1, nullptr); },
            "CUDA COM accepts a negative level");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::center_of_mass(device_model, batch, 3, nullptr); },
            "CUDA COM accepts a level past the acceleration");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::cuda::body_jacobian_time_derivative(device_model, batch, 1, bad_reference);
            },
            "CUDA body Jacobian derivative accepts an invalid reference frame");
        expect_throws_as<std::invalid_argument>(
            [&] {
                articulus::cuda::frame_jacobian_time_derivative(
                    device_model, batch, 0, bad_reference);
            },
            "CUDA frame Jacobian derivative accepts an invalid reference frame");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::cuda::body_jacobian_time_derivative(device_model, batch, -1); },
            "CUDA body Jacobian derivative accepts a negative index");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::cuda::body_jacobian_time_derivative(device_model, batch, 2); },
            "CUDA body Jacobian derivative accepts an index past the last body");
        expect_throws_as<std::out_of_range>(
            [&] { articulus::cuda::frame_jacobian_time_derivative(device_model, batch, 1); },
            "CUDA frame Jacobian derivative accepts an invalid index");

        // A batch that belongs to another device model.
        auto other_model = make_model<T>();
        articulus::cuda::DeviceModel<T> other_device_model(other_model);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::center_of_mass(other_device_model, batch); },
            "CUDA COM accepts a batch from another device model");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::center_of_mass_jacobian(other_device_model, batch); },
            "CUDA COM Jacobian accepts a batch from another device model");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::center_of_mass_jacobian_time_derivative(other_device_model, batch); },
            "CUDA COM Jacobian derivative accepts a batch from another device model");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::body_jacobian_time_derivative(other_device_model, batch, 1); },
            "CUDA body Jacobian derivative accepts a batch from another device model");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::frame_jacobian_time_derivative(other_device_model, batch, 0); },
            "CUDA frame Jacobian derivative accepts a batch from another device model");
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::cuda::compute_jacobians_time_derivative(other_device_model, batch); },
            "CUDA rate cache accepts a batch from another device model");

        // Nothing has been computed yet.
        std::vector<T> vector_output(static_cast<std::size_t>(3) * batch_size);
        std::vector<T> com_matrix(static_cast<std::size_t>(3) * model.nv() * batch_size);
        std::vector<T> matrix(static_cast<std::size_t>(6) * model.nv() * batch_size);
        expect_throws_as<std::logic_error>([&] { batch.download_center_of_mass(vector_output); },
            "CUDA COM download before computation is not rejected");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_velocity(vector_output); },
            "CUDA COM velocity download before computation is not rejected");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_acceleration(vector_output); },
            "CUDA COM acceleration download before computation is not rejected");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_jacobian(com_matrix); },
            "CUDA COM Jacobian download before computation is not rejected");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_jacobian_time_derivative(com_matrix); },
            "CUDA COM Jacobian derivative download before computation is not rejected");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_jacobian_time_derivative(matrix); },
            "CUDA Jacobian derivative download before computation is not rejected");

        // Only the requested level is available.
        articulus::cuda::center_of_mass(device_model, batch);
        sync();
        batch.download_center_of_mass(vector_output);
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_velocity(vector_output); },
            "CUDA COM velocity is available after a position-only computation");
        articulus::cuda::center_of_mass_velocity(device_model, batch);
        sync();
        batch.download_center_of_mass_velocity(vector_output);
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_acceleration(vector_output); },
            "CUDA COM acceleration is available after a velocity computation");

        // Downloads reject buffers of the wrong size.
        std::vector<T> short_vector(static_cast<std::size_t>(3) * batch_size - 1);
        expect_throws_as<std::invalid_argument>(
            [&] { batch.download_center_of_mass(short_vector); },
            "CUDA COM download accepts a buffer of the wrong size");
        articulus::cuda::center_of_mass_jacobian(device_model, batch);
        sync();
        std::vector<T> short_matrix(com_matrix.size() - 1);
        expect_throws_as<std::invalid_argument>(
            [&] { batch.download_center_of_mass_jacobian(short_matrix); },
            "CUDA COM Jacobian download accepts a buffer of the wrong size");
        articulus::cuda::body_jacobian_time_derivative(device_model, batch, 1);
        sync();
        std::vector<T> short_derivative(matrix.size() - 1);
        expect_throws_as<std::invalid_argument>(
            [&] { batch.download_jacobian_time_derivative(short_derivative); },
            "CUDA Jacobian derivative download accepts a buffer of the wrong size");

        // The position Jacobian stays valid when only the velocities are computed, and the
        // velocity-dependent results survive until the state changes.
        batch.download_center_of_mass_jacobian(com_matrix);
        batch.download_jacobian_time_derivative(matrix);

        // The joint-rate cache is built from the batch state and dropped with the poses or a new state.
        expect(!batch.has_jacobian_rates(), "CUDA rate cache exists before it was computed");
        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
        sync();
        expect(batch.has_jacobians() && batch.has_jacobian_rates(),
            "CUDA rate cache did not build both caches");
        articulus::cuda::forward_kinematics(device_model, batch);
        expect(!batch.has_jacobian_rates(), "CUDA rate cache survives new poses");
        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
        sync();
        batch.upload_state(state);
        expect(!batch.has_jacobian_rates(), "CUDA rate cache survives a new state");
        articulus::cuda::center_of_mass_velocity(device_model, batch);
        sync();
        articulus::cuda::body_jacobian_time_derivative(device_model, batch, 1);
        sync();
        batch.download_jacobian_time_derivative(matrix);
        articulus::cuda::center_of_mass(device_model, batch);
        sync();

        // New poses invalidate every result, a new state too.
        articulus::cuda::forward_kinematics(device_model, batch);
        expect_throws_as<std::logic_error>([&] { batch.download_center_of_mass(vector_output); },
            "CUDA COM survives a recomputation of the poses");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_jacobian(com_matrix); },
            "CUDA COM Jacobian survives a recomputation of the poses");
        expect_throws_as<std::logic_error>(
            [&] { batch.download_jacobian_time_derivative(matrix); },
            "CUDA Jacobian derivative survives a recomputation of the poses");
        articulus::cuda::center_of_mass_acceleration(device_model, batch);
        sync();
        batch.download_center_of_mass_acceleration(vector_output);
        batch.upload_state(state);
        expect_throws_as<std::logic_error>(
            [&] { batch.download_center_of_mass_acceleration(vector_output); },
            "CUDA COM acceleration survives a new state");
        expect_throws_as<std::logic_error>([&] { batch.download_center_of_mass(vector_output); },
            "CUDA COM survives a new state");
    }

void run_cuda_error_tests()
{
    using T = float;
    const auto model = make_model<T>();
    articulus::cuda::DeviceModel<T> device_model(model);

    articulus_test::expect_throws_as<std::invalid_argument>(
        [&] { articulus::cuda::Batch<T> invalid(device_model, -1); },
        "negative CUDA batch size is accepted");
    articulus_test::expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::Batch<T> invalid(
                device_model, 1, articulus::cuda::LaunchConfig { -1 });
        },
        "invalid CUDA launch configuration is accepted");

    articulus::cuda::Batch<T> batch(device_model, 1);
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::integrate(device_model, batch, static_cast<const T*>(nullptr),
                batch.v_data(), 0.1F, static_cast<T*>(nullptr));
        },
        "CUDA integration accepts null storage");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::integrate(device_model, batch, batch.q_data(), batch.v_data(),
                std::numeric_limits<T>::quiet_NaN(), batch.q_data());
        },
        "CUDA integration accepts a non-finite timestep");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::interpolate(device_model, batch, batch.q_data(), batch.q_data(),
                std::numeric_limits<T>::infinity(), batch.q_data());
        },
        "CUDA interpolation accepts a non-finite parameter");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::difference(device_model, batch, static_cast<const T*>(nullptr),
                batch.q_data(), batch.v_data());
        },
        "CUDA difference accepts null configuration storage");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::distance(
                device_model, batch, batch.q_data(), batch.q_data(), static_cast<T*>(nullptr));
        },
        "CUDA distance accepts null output storage");
    expect_throws_as<std::invalid_argument>(
        [&] { articulus::cuda::zero(device_model, batch, static_cast<T*>(nullptr)); },
        "CUDA zero configuration accepts null output storage");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::random_configuration(device_model, batch, 1, batch.q_data(), T(0));
        },
        "CUDA random configuration accepts a non-positive range");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::is_configuration_valid(
                device_model, batch, batch.q_data(), std::numeric_limits<T>::quiet_NaN(), nullptr);
        },
        "CUDA configuration validity accepts a non-finite tolerance");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::body_jacobian(
                device_model, batch, 0, static_cast<articulus::ReferenceFrame>(255));
        },
        "CUDA Jacobian accepts an invalid reference frame");

    expect_throws_as<std::logic_error>([&] { articulus::cuda::update_frames(device_model, batch); },
        "CUDA frame update before FK is not a valid operation");
    expect_throws_as<std::logic_error>(
        [&] { articulus::cuda::update_frame_velocities(device_model, batch); },
        "CUDA frame velocity update before velocity FK is not a valid operation");
    expect_throws_as<std::logic_error>(
        [&] { articulus::cuda::update_frame_accelerations(device_model, batch); },
        "CUDA frame acceleration update before acceleration FK is not a valid operation");

    std::vector<articulus::SE3<T>> body_poses(model.num_bodies());
    std::vector<articulus::SE3<T>> frame_poses(model.num_frames());
    std::vector<articulus::SpatialMotion<T>> body_velocities(model.num_bodies());
    std::vector<articulus::SpatialMotion<T>> frame_velocities(model.num_frames());
    std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv());
    expect_throws_as<std::logic_error>([&] { batch.download_body_poses(body_poses); },
        "CUDA body-pose download before FK is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_frame_poses(frame_poses); },
        "CUDA frame-pose download before FK is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_body_velocities(body_velocities); },
        "CUDA body-velocity download before FK is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_frame_velocities(frame_velocities); },
        "CUDA frame-velocity download before FK is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_jacobian(jacobian); },
        "CUDA Jacobian download before computation is not rejected");
    articulus::BatchState<T> accelerations(model, 1);
    expect_throws_as<std::logic_error>([&] { batch.download_accelerations(accelerations); },
        "CUDA generalized acceleration download before ABA is not rejected");
    expect_throws_as<std::out_of_range>(
        [&] { articulus::cuda::body_jacobian(device_model, batch, -1); },
        "CUDA body Jacobian accepts an invalid index");
    expect_throws_as<std::out_of_range>(
        [&] { articulus::cuda::frame_jacobian(device_model, batch, 1); },
        "CUDA frame Jacobian accepts an invalid index");

    auto other_model = make_model<T>();
    articulus::cuda::DeviceModel<T> other_device_model(other_model);
    expect_throws_as<std::invalid_argument>(
        [&] { articulus::cuda::forward_kinematics(other_device_model, batch); },
        "CUDA batch from another device model is accepted");

    articulus::BatchState<T> malformed(model, 1);
    malformed.q.pop_back();
    expect_throws_as<std::invalid_argument>(
        [&] { batch.upload_state(malformed); }, "CUDA upload accepts malformed BatchState storage");
    articulus::BatchState<T> wrong_size(model, 2);
    expect_throws_as<std::invalid_argument>(
        [&] { batch.upload_state(wrong_size); }, "CUDA upload accepts a mismatched batch size");
    articulus::BatchState<T> wrong_dimensions(model, 1);
    ++wrong_dimensions.nq;
    wrong_dimensions.q.resize(static_cast<std::size_t>(wrong_dimensions.nq));
    expect_throws_as<std::invalid_argument>([&] { batch.upload_tau(wrong_dimensions); },
        "CUDA torque upload accepts mismatched state dimensions");

    run_center_of_mass_error_tests();
}
