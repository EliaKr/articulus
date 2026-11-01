#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace
{

    template <class T> articulus::Model<T> make_batch_size_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(T(1.4),
            { T(0.08), -T(0.03), T(0.05) },
            { T(0.25), T(0.01), T(0.02), T(0.01), T(0.3), T(0.015), T(0.02), T(0.015), T(0.35) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0.2), T(0.4), T(0.7) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.15))),
                { T(0.3), -T(0.1), T(0.2) } },
            inertia);
        model.add_frame("tool", hinge,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.2))),
                { T(0.12), T(-0.04), T(0.08) } });
        model = model.with_gravity({ T(0.3), -T(0.4), -T(9.7) });
        return model;
    }

    std::vector<int> cuda_batch_sizes()
    {
        // The 63/64/65 cases straddle the default two-warp launch size;
        // the smaller cases exercise zero, one, and short batches.
        return { 0, 1, 2, 31, 32, 33, 63, 64, 65 };
    }

    template <class T>
    std::vector<T> download_values(const T* device_values, std::size_t count, const char* operation)
    {
        std::vector<T> values(count);
        if (count != 0) {
            articulus::cuda::detail::check(
                cudaMemcpy(values.data(), device_values, count * sizeof(T), cudaMemcpyDeviceToHost),
                operation);
        }
        return values;
    }

    template <class T> void test_cuda_batch_size_boundaries()
    {
        const articulus::Model<T> model = make_batch_size_model<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        const int body_count = model.num_bodies();
        const int frame_count = model.num_frames();
        const T tolerance = std::is_same_v<T, float> ? T(8e-4) : T(8e-11);
        articulus::cuda::DeviceModel<T> device_model(model);

        for (const int batch_size : cuda_batch_sizes()) {
            const std::size_t q_count = static_cast<std::size_t>(nq) * batch_size;
            const std::size_t v_count = static_cast<std::size_t>(nv) * batch_size;
            articulus::BatchState<T> input(model, batch_size);
            for (int environment = 0; environment < batch_size; ++environment) {
                const T scale = T(environment + 1);
                input.q_at(0)[environment] = T(0.07) * scale;
                input.v_at(0)[environment] = -T(0.03) + T(0.01) * scale;
                input.a_at(0)[environment] = T(0.02) * scale;
                input.tau_at(0)[environment] = T(0.15) - T(0.02) * scale;
            }
            const std::vector<T> input_tau = input.tau;

            articulus::cuda::Batch<T> batch(
                device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
            batch.upload_state(input);

            std::vector<articulus::SE3<T>> body_poses(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SE3<T>> frame_poses(
                static_cast<std::size_t>(frame_count) * batch_size);
            articulus::cuda::forward_frame_kinematics(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary FK synchronization");
            batch.download_body_poses(body_poses);
            batch.download_frame_poses(frame_poses);

            articulus::cuda::forward_frame_velocities(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary velocity synchronization");
            std::vector<articulus::SpatialMotion<T>> body_velocities(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SpatialMotion<T>> frame_velocities(
                static_cast<std::size_t>(frame_count) * batch_size);
            batch.download_body_velocities(body_velocities);
            batch.download_frame_velocities(frame_velocities);

            articulus::cuda::forward_frame_accelerations(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary acceleration synchronization");
            std::vector<articulus::SpatialMotion<T>> body_accelerations(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SpatialMotion<T>> frame_accelerations(
                static_cast<std::size_t>(frame_count) * batch_size);
            batch.download_body_accelerations(body_accelerations);
            batch.download_frame_accelerations(frame_accelerations);

            articulus::cuda::rnea(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary RNEA synchronization");
            articulus::BatchState<T> rnea_output(model, batch_size);
            batch.download_tau(rnea_output);

            batch.upload_tau(input);
            articulus::cuda::aba(device_model, batch);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary ABA synchronization");
            articulus::BatchState<T> aba_output(model, batch_size);
            batch.download_accelerations(aba_output);

            std::vector<T> body_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
            std::vector<T> frame_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
            articulus::cuda::body_jacobian(
                device_model, batch, 1, articulus::ReferenceFrame::LocalWorldAligned);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary body Jacobian synchronization");
            batch.download_jacobian(body_jacobian);
            articulus::cuda::frame_jacobian(
                device_model, batch, 0, articulus::ReferenceFrame::Local);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary frame Jacobian synchronization");
            batch.download_jacobian(frame_jacobian);

            // Exercise every configuration entry point with the same batch
            // shape. Zero-sized calls intentionally pass null device buffers.
            std::vector<T> q_to = input.q;
            for (int environment = 0; environment < batch_size; ++environment) {
                q_to[static_cast<std::size_t>(environment)] += T(0.11);
            }
            T* device_q_to = articulus::cuda::detail::allocate<T>(q_count);
            T* device_q_next = articulus::cuda::detail::allocate<T>(q_count);
            T* device_interpolated = articulus::cuda::detail::allocate<T>(q_count);
            T* device_distance = articulus::cuda::detail::allocate<T>(batch_size);
            std::uint8_t* device_validity
                = articulus::cuda::detail::allocate<std::uint8_t>(batch_size);
            articulus::cuda::detail::copy_to_device(device_q_to, q_to.data(), q_count);
            articulus::cuda::integrate(
                device_model, batch, batch.q_data(), batch.v_data(), T(0.025), device_q_next);
            articulus::cuda::interpolate(
                device_model, batch, batch.q_data(), device_q_to, T(0.5), device_interpolated);
            articulus::cuda::difference(
                device_model, batch, batch.q_data(), device_q_to, batch.v_data());
            articulus::cuda::distance(
                device_model, batch, batch.q_data(), device_q_to, device_distance);
            articulus::cuda::zero(device_model, batch, batch.q_data());
            articulus::cuda::neutral(device_model, batch, batch.q_data());
            articulus::cuda::random_configuration(device_model, batch, 42, batch.q_data());
            articulus::cuda::is_configuration_valid(
                device_model, batch, batch.q_data(), device_validity);
            articulus::cuda::detail::check(
                cudaDeviceSynchronize(), "CUDA boundary configuration synchronization");

            const std::vector<T> q_next
                = download_values(device_q_next, q_count, "CUDA boundary integrate D2H");
            const std::vector<T> interpolated
                = download_values(device_interpolated, q_count, "CUDA boundary interpolate D2H");
            const std::vector<T> difference
                = download_values(batch.v_data(), v_count, "CUDA boundary difference D2H");
            const std::vector<T> distances
                = download_values(device_distance, batch_size, "CUDA boundary distance D2H");
            std::vector<std::uint8_t> validity(static_cast<std::size_t>(batch_size));
            if (batch_size != 0) {
                articulus::cuda::detail::check(
                    cudaMemcpy(validity.data(), device_validity,
                        static_cast<std::size_t>(batch_size), cudaMemcpyDeviceToHost),
                    "CUDA boundary validity D2H");
            }

            articulus::Workspace<T> reference_workspace(model);
            for (int environment = 0; environment < batch_size; ++environment) {
                T q[1] { input.q_at(0)[environment] };
                T v[1] { input.v_at(0)[environment] };
                T a[1] { input.a_at(0)[environment] };
                T tau[1] { input_tau[environment] };
                std::vector<articulus::SE3<T>> expected_body(static_cast<std::size_t>(body_count));
                std::vector<articulus::SE3<T>> expected_frame(
                    static_cast<std::size_t>(frame_count));
                std::vector<articulus::SpatialMotion<T>> expected_body_velocity(
                    static_cast<std::size_t>(body_count));
                std::vector<articulus::SpatialMotion<T>> expected_frame_velocity(
                    static_cast<std::size_t>(frame_count));
                std::vector<articulus::SpatialMotion<T>> expected_body_acceleration(
                    static_cast<std::size_t>(body_count));
                std::vector<articulus::SpatialMotion<T>> expected_frame_acceleration(
                    static_cast<std::size_t>(frame_count));
                articulus::forward_frame_kinematics(
                    model, reference_workspace, q, expected_body.data(), expected_frame.data());
                articulus::forward_frame_velocities(model, reference_workspace, q, v,
                    expected_body_velocity.data(), expected_frame_velocity.data());
                articulus::forward_frame_accelerations(model, reference_workspace, q, v, a,
                    expected_body_acceleration.data(), expected_frame_acceleration.data());
                T expected_tau[1] { };
                T expected_acceleration[1] { };
                articulus::rnea(model, reference_workspace, q, v, a, expected_tau);
                articulus::aba(model, reference_workspace, q, v, tau, expected_acceleration);

                for (int body = 0; body < body_count; ++body) {
                    articulus_test::expect_pose_near(
                        body_poses[static_cast<std::size_t>(body) * batch_size + environment],
                        expected_body[body], tolerance, "CUDA boundary FK body mismatch");
                    articulus_test::expect_motion_near(
                        body_velocities[static_cast<std::size_t>(body) * batch_size + environment],
                        expected_body_velocity[body], tolerance,
                        "CUDA boundary body velocity mismatch");
                    articulus_test::expect_motion_near(
                        body_accelerations[static_cast<std::size_t>(body) * batch_size
                            + environment],
                        expected_body_acceleration[body], tolerance,
                        "CUDA boundary body acceleration mismatch");
                }
                articulus_test::expect_pose_near(frame_poses[environment], expected_frame[0],
                    tolerance, "CUDA boundary FK frame mismatch");
                articulus_test::expect_motion_near(frame_velocities[environment],
                    expected_frame_velocity[0], tolerance, "CUDA boundary frame velocity mismatch");
                articulus_test::expect_motion_near(frame_accelerations[environment],
                    expected_frame_acceleration[0], tolerance,
                    "CUDA boundary frame acceleration mismatch");
                articulus_test::expect_near(rnea_output.tau_at(0)[environment], expected_tau[0],
                    tolerance, "CUDA boundary RNEA mismatch");
                articulus_test::expect_near(aba_output.a_at(0)[environment],
                    expected_acceleration[0], tolerance, "CUDA boundary ABA mismatch");

                T expected_next[1] { };
                T expected_interpolated[1] { };
                T q_to_environment[1] { q_to[environment] };
                articulus::integrate(model, q, v, T(0.025), expected_next);
                articulus::interpolate(model, q, q_to_environment, T(0.5), expected_interpolated);
                articulus_test::expect_near(q_next[environment], expected_next[0], tolerance,
                    "CUDA boundary integrate mismatch");
                articulus_test::expect_near(interpolated[environment], expected_interpolated[0],
                    tolerance, "CUDA boundary interpolate mismatch");
                articulus_test::expect_near(difference[environment], T(0.11), tolerance,
                    "CUDA boundary difference mismatch");
                articulus_test::expect_near(
                    distances[environment], T(0.11), tolerance, "CUDA boundary distance mismatch");
                articulus_test::expect(
                    validity[environment] == 1, "CUDA boundary random configuration is invalid");
            }

            articulus_test::expect_finite(
                body_jacobian, "CUDA boundary body Jacobian is non-finite");
            articulus_test::expect_finite(
                frame_jacobian, "CUDA boundary frame Jacobian is non-finite");
            articulus_test::expect_finite(q_next, "CUDA boundary integrate output is non-finite");
            articulus_test::expect_finite(
                interpolated, "CUDA boundary interpolation output is non-finite");
            articulus_test::expect_finite(
                difference, "CUDA boundary difference output is non-finite");
            articulus_test::expect_finite(distances, "CUDA boundary distance output is non-finite");

            cudaFree(device_q_to);
            cudaFree(device_q_next);
            cudaFree(device_interpolated);
            cudaFree(device_distance);
            cudaFree(device_validity);
        }
    }

} // namespace

articulus_test::TestCases cuda_batch_cases()
{
    return {
        { "batch_size_boundaries<float>", [] { test_cuda_batch_size_boundaries<float>(); } },
        { "batch_size_boundaries<double>", [] { test_cuda_batch_size_boundaries<double>(); } },
    };
}
