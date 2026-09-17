#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_errors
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

    void test_buffers_and_parameters()
    {
        using T = float;
        constexpr int width = 4;
        constexpr int batch_size = 3;
        const auto model = make_model<T>();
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

        auto other_model = make_model<T>();
        articulus::simd::Workspace<T, width> other_workspace(other_model, batch_size);
        expect_throws_as<std::invalid_argument>(
            [&] { articulus::simd::forward_kinematics(model, other_workspace, q.data()); },
            "SIMD workspace from another model is accepted");
    }

    void test_batch_validation_and_download_lifecycle()
    {
        using T = float;
        constexpr int width = 4;
        const auto model = make_model<T>();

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

    void run()
    {
        test_buffers_and_parameters();
        test_batch_validation_and_download_lifecycle();
    }

} // namespace articulus_test::simd_errors
