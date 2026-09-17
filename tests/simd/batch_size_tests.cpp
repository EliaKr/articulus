#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_batch_sizes
{

    template <class T> articulus::Model<T> make_model()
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
        model.set_gravity({ T(0.3), -T(0.4), -T(9.7) });
        return model;
    }

    template <int Width> std::vector<int> batch_sizes()
    {
        std::vector<int> result { 0, 1, 2, Width - 1, Width, Width + 1, 2 * Width + 1 };
        result.erase(
            std::remove_if(result.begin(), result.end(), [](int value) { return value < 0; }),
            result.end());
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

    template <class T, int Width> void test_batch_size_boundaries()
    {
        const articulus::Model<T> model = make_model<T>();
        const int nq = model.nq();
        const int nv = model.nv();
        const int body_count = model.num_bodies();
        const int frame_count = model.num_frames();
        const T tolerance = std::is_same_v<T, float> ? T(8e-4) : T(8e-11);

        for (const int batch_size : batch_sizes<Width>()) {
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

            articulus::simd::Batch<T, Width> batch(model, batch_size, 2);
            articulus_test::expect(
                batch.workspace().packed_batch_size() == (batch_size + Width - 1) / Width,
                "SIMD packed batch size is incorrect at a boundary");
            batch.upload_state(input);

            std::vector<articulus::SE3<T>> body_poses(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SE3<T>> frame_poses(
                static_cast<std::size_t>(frame_count) * batch_size);
            articulus::simd::forward_frame_kinematics(
                model, batch, body_poses.data(), frame_poses.data());
            batch.download_body_poses(body_poses);
            batch.download_frame_poses(frame_poses);

            articulus::simd::forward_frame_velocities(model, batch);
            std::vector<articulus::SpatialMotion<T>> body_velocities(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SpatialMotion<T>> frame_velocities(
                static_cast<std::size_t>(frame_count) * batch_size);
            batch.download_body_velocities(body_velocities);
            batch.download_frame_velocities(frame_velocities);

            articulus::simd::forward_frame_accelerations(model, batch);
            std::vector<articulus::SpatialMotion<T>> body_accelerations(
                static_cast<std::size_t>(body_count) * batch_size);
            std::vector<articulus::SpatialMotion<T>> frame_accelerations(
                static_cast<std::size_t>(frame_count) * batch_size);
            batch.download_body_accelerations(body_accelerations);
            batch.download_frame_accelerations(frame_accelerations);

            articulus::simd::rnea(model, batch);
            articulus::BatchState<T> rnea_output(model, batch_size);
            batch.download_tau(rnea_output);

            batch.upload_tau(input);
            articulus::simd::aba(model, batch);
            articulus::BatchState<T> aba_output(model, batch_size);
            batch.download_accelerations(aba_output);

            std::vector<T> q_to = input.q;
            for (int environment = 0; environment < batch_size; ++environment) {
                q_to[static_cast<std::size_t>(environment)] += T(0.11);
            }
            std::vector<T> q_next(q_count);
            std::vector<T> interpolated(q_count);
            std::vector<T> difference(v_count);
            std::vector<T> distances(static_cast<std::size_t>(batch_size));
            articulus::simd::integrate(
                model, batch, input.q.data(), input.v.data(), T(0.025), q_next.data());
            articulus::simd::interpolate(
                model, batch, input.q.data(), q_to.data(), T(0.5), interpolated.data());
            articulus::simd::difference(
                model, batch, input.q.data(), q_to.data(), difference.data());
            articulus::simd::distance(model, batch, input.q.data(), q_to.data(), distances.data());

            std::vector<T> zero_configuration(q_count, T(-3));
            std::vector<T> neutral_configuration(q_count, T(-3));
            std::vector<T> random_configuration(q_count, T(-3));
            std::vector<std::uint8_t> validity(static_cast<std::size_t>(batch_size), 0);
            articulus::simd::zero(model, batch, zero_configuration.data());
            articulus::simd::neutral(model, batch, neutral_configuration.data());
            std::mt19937_64 generator(42);
            articulus::simd::random_configuration(
                model, batch, generator, random_configuration.data());
            articulus::simd::is_configuration_valid(
                model, batch, random_configuration.data(), validity.data());

            // A non-owning view must accept exactly the same boundary sizes and
            // reuse the caller's state/workspace without special cases.
            articulus::BatchState<T> view_state = input;
            articulus::simd::Workspace<T, Width> view_workspace(model, batch_size, 2);
            articulus::simd::BatchView<T, Width> view(model, view_workspace, view_state);
            articulus::simd::forward_kinematics(model, view);
            articulus::simd::update_frames(model, view);

            articulus::Workspace<T> reference_workspace(model);
            for (int environment = 0; environment < batch_size; ++environment) {
                T q[1] { input.q_at(0)[environment] };
                T v[1] { input.v_at(0)[environment] };
                T a[1] { input.a_at(0)[environment] };
                T tau[1] { input.tau_at(0)[environment] };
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
                    expect_pose_near(
                        body_poses[static_cast<std::size_t>(body) * batch_size + environment],
                        expected_body[body], tolerance, "SIMD boundary FK body mismatch");
                    expect_motion_near(
                        body_velocities[static_cast<std::size_t>(body) * batch_size + environment],
                        expected_body_velocity[body], tolerance,
                        "SIMD boundary body velocity mismatch");
                    expect_motion_near(
                        body_accelerations[static_cast<std::size_t>(body) * batch_size
                            + environment],
                        expected_body_acceleration[body], tolerance,
                        "SIMD boundary body acceleration mismatch");
                }
                expect_pose_near(frame_poses[environment], expected_frame[0], tolerance,
                    "SIMD boundary FK frame mismatch");
                expect_motion_near(frame_velocities[environment], expected_frame_velocity[0],
                    tolerance, "SIMD boundary frame velocity mismatch");
                expect_motion_near(frame_accelerations[environment], expected_frame_acceleration[0],
                    tolerance, "SIMD boundary frame acceleration mismatch");
                expect_near(rnea_output.tau_at(0)[environment], expected_tau[0], tolerance,
                    "SIMD boundary RNEA mismatch");
                expect_near(aba_output.a_at(0)[environment], expected_acceleration[0], tolerance,
                    "SIMD boundary ABA mismatch");

                T expected_next[1] { };
                articulus::integrate(model, q, v, T(0.025), expected_next);
                expect_near(q_next[environment], expected_next[0], tolerance,
                    "SIMD boundary integrate mismatch");
                expect_near(difference[environment], T(0.11), tolerance,
                    "SIMD boundary difference mismatch");
                expect_near(
                    distances[environment], T(0.11), tolerance, "SIMD boundary distance mismatch");
                articulus_test::expect(
                    validity[environment] == 1, "SIMD boundary random configuration is invalid");
            }
        }
    }

    void run()
    {
        test_batch_size_boundaries<float, articulus::simd::native_width_v<float>>();
        test_batch_size_boundaries<double, articulus::simd::native_width_v<double>>();
    }

} // namespace articulus_test::simd_batch_sizes
