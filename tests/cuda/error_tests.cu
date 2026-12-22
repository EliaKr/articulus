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
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/models.hpp"
#include "../support/no_dof_models.hpp"
#include "../support/test_runner.hpp"

namespace
{

} // namespace

using articulus_test::expect;
using articulus_test::expect_throws_as;
using articulus_test::expect_throws_with;
using articulus_test::verify_vector_near;

// Center of mass, its Jacobian and the Jacobian time derivatives: invalid arguments, results
// that were not computed (or were invalidated by a new state), and a device model that does
// not own the batch.
static void test_center_of_mass_errors()
{
    using T = float;
    using articulus::ReferenceFrame;
    const auto model = articulus_test::models::revolute_with_tool<T>();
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
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::body_jacobian_time_derivative(device_model, batch, 1, bad_reference);
        },
        "Unknown reference frame",
        "CUDA body Jacobian derivative accepts an invalid reference frame");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::frame_jacobian_time_derivative(device_model, batch, 0, bad_reference);
        },
        "Unknown reference frame",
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
    auto other_model = articulus_test::models::revolute_with_tool<T>();
    articulus::cuda::DeviceModel<T> other_device_model(other_model);
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::center_of_mass(other_device_model, batch); },
        "different device model", "CUDA COM accepts a batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::center_of_mass_jacobian(other_device_model, batch); },
        "different device model", "CUDA COM Jacobian accepts a batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::center_of_mass_jacobian_time_derivative(other_device_model, batch);
        },
        "different device model",
        "CUDA COM Jacobian derivative accepts a batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::body_jacobian_time_derivative(other_device_model, batch, 1); },
        "different device model",
        "CUDA body Jacobian derivative accepts a batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::frame_jacobian_time_derivative(other_device_model, batch, 0); },
        "different device model",
        "CUDA frame Jacobian derivative accepts a batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::compute_jacobians_time_derivative(other_device_model, batch); },
        "different device model", "CUDA rate cache accepts a batch from another device model");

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
    expect_throws_as<std::logic_error>([&] { batch.download_center_of_mass_jacobian(com_matrix); },
        "CUDA COM Jacobian download before computation is not rejected");
    expect_throws_as<std::logic_error>(
        [&] { batch.download_center_of_mass_jacobian_time_derivative(com_matrix); },
        "CUDA COM Jacobian derivative download before computation is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_jacobian_time_derivative(matrix); },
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

    // std::vector download overloads resize short/empty buffers safely.
    std::vector<T> short_vector(static_cast<std::size_t>(3) * batch_size - 1);
    batch.download_center_of_mass(short_vector);
    expect(short_vector.size() == static_cast<std::size_t>(3) * batch_size,
        "CUDA COM download did not resize output buffer");
    articulus::cuda::center_of_mass_jacobian(device_model, batch);
    sync();
    std::vector<T> short_matrix(com_matrix.size() - 1);
    batch.download_center_of_mass_jacobian(short_matrix);
    expect(short_matrix.size() == com_matrix.size(),
        "CUDA COM Jacobian download did not resize output buffer");
    articulus::cuda::body_jacobian_time_derivative(device_model, batch, 1);
    sync();
    std::vector<T> short_derivative(matrix.size() - 1);
    batch.download_jacobian_time_derivative(short_derivative);
    expect(short_derivative.size() == matrix.size(),
        "CUDA Jacobian derivative download did not resize output buffer");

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
    expect_throws_as<std::logic_error>([&] { batch.download_center_of_mass_jacobian(com_matrix); },
        "CUDA COM Jacobian survives a recomputation of the poses");
    expect_throws_as<std::logic_error>([&] { batch.download_jacobian_time_derivative(matrix); },
        "CUDA Jacobian derivative survives a recomputation of the poses");
    articulus::cuda::center_of_mass_acceleration(device_model, batch);
    sync();
    batch.download_center_of_mass_acceleration(vector_output);
    batch.upload_state(state);
    expect_throws_as<std::logic_error>(
        [&] { batch.download_center_of_mass_acceleration(vector_output); },
        "CUDA COM acceleration survives a new state");
    expect_throws_as<std::logic_error>(
        [&] { batch.download_center_of_mass(vector_output); }, "CUDA COM survives a new state");
}

static void test_buffers_parameters_and_lifecycle()
{
    using T = float;
    const auto model = articulus_test::models::revolute_with_tool<T>();
    articulus::cuda::DeviceModel<T> device_model(model);

    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::Batch<T> invalid(device_model, -1); }, "cannot be negative",
        "negative CUDA batch size is accepted");
    expect_throws_as<std::invalid_argument>(
        [&] {
            articulus::cuda::Batch<T> invalid(
                device_model, 1, articulus::cuda::LaunchConfig { -1 });
        },
        "invalid CUDA launch configuration is accepted");

    articulus::cuda::Batch<T> batch(device_model, 1);
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::integrate(device_model, batch, static_cast<const T*>(nullptr),
                batch.v_data(), 0.1F, static_cast<T*>(nullptr));
        },
        "buffer is null", "CUDA integration accepts null storage");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::integrate(device_model, batch, batch.q_data(), batch.v_data(),
                std::numeric_limits<T>::quiet_NaN(), batch.q_data());
        },
        "must be finite", "CUDA integration accepts a non-finite timestep");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::interpolate(device_model, batch, batch.q_data(), batch.q_data(),
                std::numeric_limits<T>::infinity(), batch.q_data());
        },
        "must be finite", "CUDA interpolation accepts a non-finite parameter");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::difference(device_model, batch, static_cast<const T*>(nullptr),
                batch.q_data(), batch.v_data());
        },
        "buffer is null", "CUDA difference accepts null configuration storage");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::distance(
                device_model, batch, batch.q_data(), batch.q_data(), static_cast<T*>(nullptr));
        },
        "buffer is null", "CUDA distance accepts null output storage");
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::zero(device_model, batch, static_cast<T*>(nullptr)); },
        "buffer is null", "CUDA zero configuration accepts null output storage");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::random_configuration(device_model, batch, 1, batch.q_data(), T(0));
        },
        "must be finite and positive", "CUDA random configuration accepts a non-positive range");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::is_configuration_valid(
                device_model, batch, batch.q_data(), std::numeric_limits<T>::quiet_NaN(), nullptr);
        },
        "must be finite and non-negative",
        "CUDA configuration validity accepts a non-finite tolerance");
    expect_throws_with<std::invalid_argument>(
        [&] {
            articulus::cuda::body_jacobian(
                device_model, batch, 0, static_cast<articulus::ReferenceFrame>(255));
        },
        "Unknown reference frame", "CUDA Jacobian accepts an invalid reference frame");

    expect_throws_with<std::logic_error>(
        [&] { articulus::cuda::update_frames(device_model, batch); }, "Body poses must be computed",
        "CUDA frame update before FK is not a valid operation");
    expect_throws_as<std::logic_error>(
        [&] { articulus::cuda::update_frame_velocities(device_model, batch); },
        "CUDA frame velocity update before velocity FK is not a valid operation");
    expect_throws_with<std::logic_error>(
        [&] { articulus::cuda::update_frame_accelerations(device_model, batch); },
        "Body accelerations must be computed",
        "CUDA frame acceleration update before acceleration FK is not a valid operation");

    std::vector<articulus::SE3<T>> body_poses(model.num_bodies());
    std::vector<articulus::SE3<T>> frame_poses(model.num_frames());
    std::vector<articulus::SpatialMotion<T>> body_velocities(model.num_bodies());
    std::vector<articulus::SpatialMotion<T>> frame_velocities(model.num_frames());
    std::vector<T> jacobian(static_cast<std::size_t>(6) * model.nv());
    expect_throws_with<std::logic_error>([&] { batch.download_body_poses(body_poses); },
        "No batched body poses", "CUDA body-pose download before FK is not rejected");
    expect_throws_with<std::logic_error>([&] { batch.download_frame_poses(frame_poses); },
        "No batched frame poses", "CUDA frame-pose download before FK is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_body_velocities(body_velocities); },
        "CUDA body-velocity download before FK is not rejected");
    expect_throws_as<std::logic_error>([&] { batch.download_frame_velocities(frame_velocities); },
        "CUDA frame-velocity download before FK is not rejected");
    expect_throws_with<std::logic_error>([&] { batch.download_jacobian(jacobian); },
        "No batched Jacobian", "CUDA Jacobian download before computation is not rejected");
    articulus::BatchState<T> accelerations(model, 1);
    expect_throws_with<std::logic_error>([&] { batch.download_accelerations(accelerations); },
        "No batched generalized accelerations",
        "CUDA generalized acceleration download before ABA is not rejected");
    expect_throws_as<std::out_of_range>(
        [&] { articulus::cuda::body_jacobian(device_model, batch, -1); },
        "CUDA body Jacobian accepts an invalid index");
    expect_throws_as<std::out_of_range>(
        [&] { articulus::cuda::frame_jacobian(device_model, batch, 1); },
        "CUDA frame Jacobian accepts an invalid index");

    auto other_model = articulus_test::models::revolute_with_tool<T>();
    articulus::cuda::DeviceModel<T> other_device_model(other_model);
    expect_throws_with<std::invalid_argument>(
        [&] { articulus::cuda::forward_kinematics(other_device_model, batch); },
        "different device model", "CUDA batch from another device model is accepted");

    articulus::BatchState<T> malformed(model, 1);
    malformed.q.pop_back();
    expect_throws_as<std::invalid_argument>(
        [&] { batch.upload_state(malformed); }, "CUDA upload accepts malformed BatchState storage");
    articulus::BatchState<T> wrong_size(model, 2);
    expect_throws_with<std::invalid_argument>([&] { batch.upload_state(wrong_size); },
        "does not match BatchState", "CUDA upload accepts a mismatched batch size");
    articulus::BatchState<T> wrong_dimensions(model, 1);
    ++wrong_dimensions.nq;
    wrong_dimensions.q.resize(static_cast<std::size_t>(wrong_dimensions.nq));
    expect_throws_with<std::invalid_argument>([&] { batch.upload_tau(wrong_dimensions); },
        "dimensions do not match", "CUDA torque upload accepts mismatched state dimensions");
}

template <class T> static void test_step_and_constrained_errors()
{
    namespace cu = articulus::cuda;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    const T ninf = -inf;
    constexpr double exact_tol = std::is_same_v<T, double> ? 1e-14 : 1e-6;
    constexpr int batch_size = 3;

    auto model = articulus_test::models::branching_tree<T>();
    const int tip = model.add_frame("contact", model.num_bodies() - 1);
    const articulus::ContactSet<T> set(model,
        { { tip, articulus::ContactKind::Point, articulus::ReferenceFrame::LocalWorldAligned } });
    const std::size_t nq = static_cast<std::size_t>(model.nq());
    const std::size_t nv = static_cast<std::size_t>(model.nv());
    const std::size_t m = static_cast<std::size_t>(set.force_dimension());

    cu::DeviceModel<T> device_model(model);
    cu::Batch<T> batch(device_model, batch_size);
    articulus::BatchState<T> state(model, batch_size);
    for (int robot = 0; robot < batch_size; ++robot) {
        articulus::neutral(model, state.q_of(robot));
    }
    std::fill(state.v.begin(), state.v.end(), T(0.15));
    std::fill(state.tau.begin(), state.tau.end(), T(0.25));
    batch.upload_state(state);
    batch.upload_tau(state);

    articulus_test::DeviceArray<T> d_qn(nq * batch_size);
    articulus_test::DeviceArray<T> d_vn(nv * batch_size);
    articulus_test::DeviceArray<T> d_a(nv * batch_size);
    articulus_test::DeviceArray<T> d_da(nv * batch_size);
    articulus_test::DeviceArray<T> d_dqn(nv * batch_size);
    articulus_test::DeviceArray<T> d_dvn(nv * batch_size);
    articulus_test::DeviceArray<T> d_qb(nv * batch_size);
    articulus_test::DeviceArray<T> d_vb(nv * batch_size);
    articulus_test::DeviceArray<T> d_tb(nv * batch_size);
    articulus_test::DeviceArray<T> d_lam(m * batch_size);
    articulus_test::DeviceArray<T> d_dlam(m * batch_size);
    articulus_test::DeviceArray<T> d_G(m * m * batch_size);
    articulus_test::DeviceArray<T> d_mat(nv * nv * batch_size);
    articulus_test::DeviceArray<T> d_dlam_mat(m * nv * batch_size);
    T* none = nullptr;
    const articulus::ConstraintSettings<T> settings { };

    // 1. Constrained operations fail cleanly before upload_contacts.
    expect_throws_with<std::logic_error>(
        [&] { cu::constrained_aba(device_model, batch, settings, d_a.data, d_lam.data); },
        "no contact set attached", "CUDA constrained_aba accepts batch without contacts");
    expect_throws_with<std::logic_error>(
        [&] { cu::impulse_dynamics(device_model, batch, T(0.5), settings, d_vn.data, d_lam.data); },
        "no contact set attached", "CUDA impulse_dynamics accepts batch without contacts");
    expect_throws_with<std::logic_error>([&] { cu::delassus(device_model, batch, d_G.data); },
        "no contact set attached", "CUDA delassus accepts batch without contacts");
    expect_throws_with<std::logic_error>(
        [&] {
            cu::constrained_aba_jvp(
                device_model, batch, settings, d_a.data, d_lam.data, d_da.data, d_dlam.data);
        },
        "no contact set attached", "CUDA constrained_aba_jvp accepts batch without contacts");
    expect_throws_with<std::logic_error>(
        [&] {
            cu::constrained_aba_vjp(device_model, batch, settings, d_da.data, d_dlam.data, d_a.data,
                d_lam.data, d_qb.data, d_vb.data, d_tb.data);
        },
        "no contact set attached", "CUDA constrained_aba_vjp accepts batch without contacts");
    expect_throws_with<std::logic_error>(
        [&] {
            cu::constrained_aba_derivatives(device_model, batch, settings, d_a.data, d_lam.data,
                d_mat.data, none, none, d_dlam_mat.data, none, none);
        },
        "no contact set attached",
        "CUDA constrained_aba_derivatives accepts batch without contacts");
    expect_throws_with<std::logic_error>(
        [&] {
            cu::constrained_step(
                device_model, batch, settings, T(0.01), d_qn.data, d_vn.data, d_lam.data);
        },
        "no contact set attached", "CUDA constrained_step accepts batch without contacts");

    batch.upload_contacts(set);

    // 2. Batch belonging to another DeviceModel rejected across step and constrained APIs.
    auto other_model = articulus_test::models::branching_tree<T>();
    cu::DeviceModel<T> other_device_model(other_model);
    expect_throws_with<std::invalid_argument>(
        [&] { cu::step(other_device_model, batch, T(0.01), d_qn.data, d_vn.data); },
        "different device model", "CUDA step accepts batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] {
            cu::constrained_step(
                other_device_model, batch, settings, T(0.01), d_qn.data, d_vn.data, d_lam.data);
        },
        "different device model", "CUDA constrained_step accepts batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] { cu::constrained_aba(other_device_model, batch, settings, d_a.data, d_lam.data); },
        "different device model", "CUDA constrained_aba accepts batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] {
            cu::impulse_dynamics(
                other_device_model, batch, T(0.5), settings, d_vn.data, d_lam.data);
        },
        "different device model", "CUDA impulse_dynamics accepts batch from another device model");
    expect_throws_with<std::invalid_argument>(
        [&] { cu::delassus(other_device_model, batch, d_G.data); }, "different device model",
        "CUDA delassus accepts batch from another device model");

    // 3. Invalid ConstraintSettings rejected in CUDA constrained_aba.
    {
        auto bad = settings;
        bad.solver = static_cast<articulus::ConstraintSolver>(255);
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "invalid solver", "CUDA constrained_aba accepts invalid solver");

        bad = settings;
        bad.tolerance = T(-1e-6);
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "tolerance must be finite and non-negative",
            "CUDA constrained_aba accepts negative tolerance");

        bad = settings;
        bad.Kp = nan;
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "Kp and Kd must be finite", "CUDA constrained_aba accepts NaN Kp");

        bad = settings;
        bad.max_iterations = -1;
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "max_iterations must not be negative",
            "CUDA constrained_aba accepts negative max_iterations");

        bad = settings;
        bad.mu = T(0);
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "mu must be finite and positive",
            "CUDA recursive constrained_aba accepts non-positive mu");

        bad = settings;
        bad.solver = articulus::ConstraintSolver::Direct;
        bad.mu = T(-1e-4);
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "finite mu >= 0", "CUDA direct constrained_aba accepts negative mu");

        bad = settings;
        bad.mu_decrease = T(1.5);
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "0 < mu_decrease < 1", "CUDA constrained_aba accepts invalid mu_decrease");

        bad = settings;
        bad.mu_stall = nan;
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(device_model, batch, bad, d_a.data, d_lam.data); },
            "mu_stall must be finite", "CUDA constrained_aba accepts NaN mu_stall");
    }

    // 4. Invalid TangentGroup count rejected in constrained_aba_jvp and impulse_dynamics_jvp.
    {
        articulus::TangentGroup<T> zero_group { 0 };
        expect_throws_with<std::invalid_argument>(
            [&] {
                cu::constrained_aba_jvp(device_model, batch, settings, zero_group, d_a.data,
                    d_lam.data, d_da.data, d_dlam.data);
            },
            "tangent count must be >= 1", "CUDA constrained_aba_jvp accepts count == 0");
        expect_throws_with<std::invalid_argument>(
            [&] {
                cu::impulse_dynamics_jvp(device_model, batch, T(0.5), settings, zero_group,
                    d_vn.data, d_lam.data, d_dvn.data, d_dlam.data);
            },
            "tangent count must be >= 1", "CUDA impulse_dynamics_jvp accepts count == 0");
    }

    // 5. Contacts on a nv == 0 model rejected in CUDA constrained_aba.
    {
        const auto no_dof_model = articulus_test::no_dof::contact_model<T>();
        const articulus::ContactSet<T> no_dof_set(no_dof_model, articulus_test::no_dof::contacts());
        cu::DeviceModel<T> no_dof_device(no_dof_model);
        cu::Batch<T> no_dof_batch(no_dof_device, 2);
        no_dof_batch.upload_contacts(no_dof_set);
        expect_throws_with<std::invalid_argument>(
            [&] { cu::constrained_aba(no_dof_device, no_dof_batch, settings, none, none); },
            "degrees of freedom", "CUDA constrained_aba accepts nv == 0");
    }

    // 6. Negative, NaN, and Inf dt rejected across CUDA step and constrained_step families;
    //    dt == 0 preserves input state.
    const auto rejects_bad_dt = [](auto&& call, const char* what) {
        expect_throws_with<std::invalid_argument>(call, "must be finite and non-negative", what);
    };
    for (const T bad_dt : { T(-0.01), nan, inf }) {
        rejects_bad_dt([&] { cu::step(device_model, batch, bad_dt, d_qn.data, d_vn.data); },
            "CUDA step rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::constrained_step(
                    device_model, batch, settings, bad_dt, d_qn.data, d_vn.data, d_lam.data);
            },
            "CUDA constrained_step rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::step_derivatives(device_model, batch, bad_dt, d_qn.data, d_vn.data, d_mat.data,
                    none, none, none, none, none);
            },
            "CUDA step_derivatives rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::constrained_step_derivatives(device_model, batch, settings, bad_dt, d_qn.data,
                    d_vn.data, d_lam.data, d_mat.data, none, none, none, none, none,
                    d_dlam_mat.data, none, none);
            },
            "CUDA constrained_step_derivatives rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::step_jvp(
                    device_model, batch, bad_dt, d_qn.data, d_vn.data, d_dqn.data, d_dvn.data);
            },
            "CUDA step_jvp rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::constrained_step_jvp(device_model, batch, settings, bad_dt, d_qn.data,
                    d_vn.data, d_lam.data, d_dqn.data, d_dvn.data, d_dlam.data);
            },
            "CUDA constrained_step_jvp rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::step_vjp(device_model, batch, bad_dt, d_vn.data, d_dqn.data, d_dvn.data,
                    d_qb.data, d_vb.data, d_tb.data);
            },
            "CUDA step_vjp rejects negative/non-finite dt");
        rejects_bad_dt(
            [&] {
                cu::constrained_step_vjp(device_model, batch, settings, bad_dt, d_vn.data,
                    d_dqn.data, d_dvn.data, d_dlam.data, d_lam.data, d_qb.data, d_vb.data,
                    d_tb.data);
            },
            "CUDA constrained_step_vjp rejects negative/non-finite dt");
    }

    cu::step(device_model, batch, T(0), d_qn.data, d_vn.data);
    verify_vector_near(d_qn.download(), state.q, T(exact_tol), "CUDA step(dt=0) preserves q");
    verify_vector_near(d_vn.download(), state.v, T(exact_tol), "CUDA step(dt=0) preserves v");
    cu::constrained_step(device_model, batch, settings, T(0), d_qn.data, d_vn.data, d_lam.data);
    verify_vector_near(
        d_qn.download(), state.q, T(exact_tol), "CUDA constrained_step(dt=0) preserves q");
    verify_vector_near(
        d_vn.download(), state.v, T(exact_tol), "CUDA constrained_step(dt=0) preserves v");

    // 7. Out-of-range and non-finite restitution rejected in CUDA impulse_dynamics*.
    const auto rejects_bad_restitution = [](auto&& call, const char* what) {
        expect_throws_with<std::invalid_argument>(call, "must be finite and in [0, 1]", what);
    };
    for (const auto solver :
        { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
        articulus::ConstraintSettings<T> solver_settings = settings;
        solver_settings.solver = solver;
        for (const T bad_e : { T(-0.1), T(1.1), nan, inf, ninf }) {
            rejects_bad_restitution(
                [&] {
                    cu::impulse_dynamics(
                        device_model, batch, bad_e, solver_settings, d_vn.data, d_lam.data);
                },
                "CUDA impulse_dynamics rejects invalid restitution");
            rejects_bad_restitution(
                [&] {
                    cu::impulse_dynamics_derivatives(device_model, batch, bad_e, solver_settings,
                        d_vn.data, d_lam.data, d_mat.data, none, d_dlam_mat.data, none);
                },
                "CUDA impulse_dynamics_derivatives rejects invalid restitution");
            rejects_bad_restitution(
                [&] {
                    cu::impulse_dynamics_jvp(device_model, batch, bad_e, solver_settings, d_vn.data,
                        d_lam.data, d_dvn.data, d_dlam.data);
                },
                "CUDA impulse_dynamics_jvp rejects invalid restitution");
            rejects_bad_restitution(
                [&] {
                    cu::impulse_dynamics_vjp(device_model, batch, bad_e, solver_settings,
                        d_dvn.data, d_dlam.data, d_vn.data, d_lam.data, d_qb.data, d_vb.data);
                },
                "CUDA impulse_dynamics_vjp rejects invalid restitution");
        }
    }
}

articulus_test::TestCases cuda_error_cases()
{
    return {
        { "buffers_parameters_and_lifecycle", [] { test_buffers_parameters_and_lifecycle(); } },
        { "center_of_mass_errors", [] { test_center_of_mass_errors(); } },
        { "step_and_constrained_errors_double",
            [] { test_step_and_constrained_errors<double>(); } },
        { "step_and_constrained_errors_float", [] { test_step_and_constrained_errors<float>(); } },
    };
}
