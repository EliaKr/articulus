#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/batch/cuda/layout.hpp>
#include <articulus/cuda.hpp>

#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../support/cuda_mimic_batch.hpp"
#include "../support/frame_kinematics_cases.hpp"
#include "../support/models.hpp"
#include "../support/test_runner.hpp"

namespace
{
    using namespace articulus_test;
    using namespace articulus_test::frame_kinematics_cases;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(5e-3) : T(1e-9); }

    // A device array holding `values`.
    template <class T> struct DeviceArray
    {
        T* data { };
        std::size_t size { };

        explicit DeviceArray(std::size_t count) : size(count)
        {
            data = articulus::cuda::detail::allocate<T>(count);
        }

        explicit DeviceArray(const std::vector<T>& values) : DeviceArray(values.size())
        {
            articulus::cuda::detail::copy_to_device(data, values.data(), values.size());
        }

        DeviceArray(const DeviceArray&) = delete;
        DeviceArray& operator=(const DeviceArray&) = delete;

        ~DeviceArray() { cudaFree(data); }

        std::vector<T> download() const
        {
            std::vector<T> values(size);
            articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
            articulus::cuda::detail::check(
                cudaMemcpy(values.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost),
                "download");
            return values;
        }
    };

    template <class T>
    std::vector<T> to_robot_major(const std::vector<T>& values, int dimension, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                result[static_cast<std::size_t>(robot) * dimension + coordinate]
                    = values[static_cast<std::size_t>(coordinate) * batch + robot];
            }
        }
        return result;
    }

    template <class T>
    Results<T> batch_results(const articulus::cuda::DeviceModel<T>& device_model,
        articulus::cuda::Batch<T>& batch, const articulus::Model<T>& model, const Inputs<T>& in,
        const std::vector<int>& frames, int batch_size, bool robot_major)
    {
        const int count = static_cast<int>(frames.size());
        const int motions = count * 6;
        const auto layout = [&](const std::vector<T>& values, int dimension) {
            return robot_major ? to_robot_major(values, dimension, batch_size) : values;
        };
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        state.v = in.v;
        state.a = in.a;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        batch.upload_dv(in.dv);
        batch.upload_da(in.da);

        const std::size_t entries = static_cast<std::size_t>(motions) * batch_size;
        DeviceArray<T> pose(static_cast<std::size_t>(count) * 12 * batch_size), velocity(entries),
            acceleration(entries), pose_tangent(entries), velocity_tangent(entries),
            acceleration_tangent(entries), pose_bar(layout(in.pose_bar, motions)),
            velocity_bar(layout(in.velocity_bar, motions)),
            acceleration_bar(layout(in.acceleration_bar, motions));
        articulus::cuda::frame_kinematics(device_model, batch, frames, pose.data, velocity.data,
            acceleration.data, robot_major, nullptr);
        articulus::cuda::frame_kinematics_jvp(device_model, batch, frames, pose_tangent.data,
            velocity_tangent.data, acceleration_tangent.data, robot_major, nullptr);
        articulus::cuda::frame_kinematics_vjp(device_model, batch, frames, pose_bar.data,
            velocity_bar.data, acceleration_bar.data, robot_major, nullptr);

        const std::size_t n = static_cast<std::size_t>(model.nv()) * batch_size;
        std::vector<T> q_bar(n), v_bar(n), a_bar(n);
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           n * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        articulus::cuda::detail::check(cudaMemcpy(v_bar.data(), batch.rnea_vjp_v_bar_device(),
                                           n * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        articulus::cuda::detail::check(cudaMemcpy(a_bar.data(), batch.rnea_vjp_a_bar_device(),
                                           n * sizeof(T), cudaMemcpyDeviceToHost),
            "download");

        Results<T> out(model.nv(), batch_size, count);
        const auto back = [&](const std::vector<T>& values, int dimension) {
            if (!robot_major) {
                return values;
            }
            std::vector<T> result(values.size());
            for (int robot = 0; robot < batch_size; ++robot) {
                for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                    result[static_cast<std::size_t>(coordinate) * batch_size + robot]
                        = values[static_cast<std::size_t>(robot) * dimension + coordinate];
                }
            }
            return result;
        };
        out.pose = back(pose.download(), count * 12);
        out.velocity = back(velocity.download(), motions);
        out.acceleration = back(acceleration.download(), motions);
        out.pose_tangent = back(pose_tangent.download(), motions);
        out.velocity_tangent = back(velocity_tangent.download(), motions);
        out.acceleration_tangent = back(acceleration_tangent.download(), motions);
        out.q_bar = q_bar;
        out.v_bar = v_bar;
        out.a_bar = a_bar;
        return out;
    }

    template <class T> void test_matches_scalar(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const std::vector<int> frames { model.num_frames() - 1, model.num_frames() - 2 };
        const Inputs<T> in(model, batch_size, 2);
        const std::vector<articulus::Model<T>> models(static_cast<std::size_t>(batch_size), model);
        const Results<T> expected = scalar_results(models, in, frames, batch_size);
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        expect_results_near(
            batch_results(device_model, batch, model, in, frames, batch_size, false), expected,
            tolerance_of<T>());
        expect_results_near(batch_results(device_model, batch, model, in, frames, batch_size, true),
            expected, tolerance_of<T>());
        // Another list of frames replaces the one on the device.
        const std::vector<int> one { model.num_frames() - 1 };
        const Inputs<T> single(model, batch_size, 1);
        expect_results_near(
            batch_results(device_model, batch, model, single, one, batch_size, false),
            scalar_results(models, single, one, batch_size), tolerance_of<T>());
    }

    template <class T> void test_center_of_mass_vjp(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const Inputs<T> in(model, batch_size, 1);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> com_bar(3 * static_cast<std::size_t>(batch_size)), expected(nv * batch_size);
        for (std::size_t i = 0; i < com_bar.size(); ++i) {
            com_bar[i] = T(0.2) + T(0.1) * T(i % 7);
        }
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), bar(3), out(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(i) * batch_size + robot];
            }
            for (int i = 0; i < 3; ++i) {
                bar[static_cast<std::size_t>(i)]
                    = com_bar[static_cast<std::size_t>(i) * batch_size + robot];
            }
            articulus::center_of_mass_vjp(model, scalar, q.data(), bar.data(), out.data());
            for (std::size_t i = 0; i < nv; ++i) {
                expected[i * batch_size + robot] = out[i];
            }
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        DeviceArray<T> device_bar(com_bar);
        articulus::cuda::center_of_mass_vjp(device_model, batch, device_bar.data, false, nullptr);
        std::vector<T> q_bar(expected.size());
        articulus::cuda::detail::check(cudaDeviceSynchronize(), "synchronize");
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(q_bar[i], expected[i], tolerance_of<T>(), "center of mass VJP");
        }
    }

    template <class T> void test_frame_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const int frame = model.num_frames() - 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 6 * batch_size;
        const Inputs<T> in(model, batch_size, 1);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(entries), expected_dJ(entries), expected_q_bar(nv * batch_size);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 6),
                J(nv * 6), dJ(nv * 6), q_bar(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(i) * batch_size + robot];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[i * batch_size + robot];
            }
            for (std::size_t i = 0; i < nv * 6; ++i) {
                one_bar[i] = bar[i * batch_size + robot];
            }
            articulus::frame_jacobian_jvp(
                model, scalar, q.data(), dq.data(), frame, J.data(), dJ.data());
            articulus::frame_jacobian_vjp(
                model, scalar, q.data(), frame, one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 6; ++i) {
                expected_J[i * batch_size + robot] = J[i];
                expected_dJ[i * batch_size + robot] = dJ[i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                expected_q_bar[i * batch_size + robot] = q_bar[i];
            }
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        const std::vector<T> zeros(entries, T(0));
        DeviceArray<T> J(zeros), dJ(zeros), device_bar(bar);
        articulus::cuda::frame_jacobian_jvp(
            device_model, batch, frame, J.data, dJ.data, false, nullptr);
        articulus::cuda::frame_jacobian_vjp(
            device_model, batch, frame, device_bar.data, false, nullptr);
        const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
        std::vector<T> q_bar(expected_q_bar.size());
        articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                           q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "download");
        for (std::size_t i = 0; i < entries; ++i) {
            expect_near(J_host[i], expected_J[i], tolerance_of<T>(), "device Jacobian");
            expect_near(dJ_host[i], expected_dJ[i], tolerance_of<T>(), "device Jacobian tangent");
        }
        for (std::size_t i = 0; i < q_bar.size(); ++i) {
            expect_near(
                q_bar[i], expected_q_bar[i], tolerance_of<T>(), "device Jacobian cotangent");
        }
    }

    template <class T> void test_center_of_mass_jacobian(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 37;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 3 * batch_size;
        const Inputs<T> in(model, batch_size, 1);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(entries), expected_dJ(entries), expected_q_bar(nv * batch_size);
        std::vector<T> major_J(entries), major_dJ(entries), major_bar(entries);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch_size; ++robot) {
            const std::size_t r = static_cast<std::size_t>(robot);
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 3),
                J(nv * 3), dJ(nv * 3), q_bar(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(i) * batch_size + robot];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[i * batch_size + robot];
            }
            for (std::size_t i = 0; i < nv * 3; ++i) {
                one_bar[i] = bar[i * batch_size + robot];
                major_bar[r * nv * 3 + i] = one_bar[i];
            }
            articulus::center_of_mass_jacobian_jvp(
                model, scalar, q.data(), dq.data(), J.data(), dJ.data());
            articulus::center_of_mass_jacobian_vjp(
                model, scalar, q.data(), one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 3; ++i) {
                expected_J[i * batch_size + robot] = J[i];
                expected_dJ[i * batch_size + robot] = dJ[i];
                major_J[r * nv * 3 + i] = J[i];
                major_dJ[r * nv * 3 + i] = dJ[i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                expected_q_bar[i * batch_size + robot] = q_bar[i];
            }
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        const auto check_layout = [&](bool robot_major, const std::vector<T>& device_seed,
                                      const std::vector<T>& want_J, const std::vector<T>& want_dJ,
                                      const std::vector<T>& want_q_bar) {
            const std::vector<T> zeros(entries, T(0));
            DeviceArray<T> J(zeros), dJ(zeros), device_bar(device_seed);
            articulus::cuda::center_of_mass_jacobian_jvp(
                device_model, batch, J.data, dJ.data, robot_major, nullptr);
            articulus::cuda::center_of_mass_jacobian_vjp(
                device_model, batch, device_bar.data, robot_major, nullptr);
            const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
            std::vector<T> q_bar(want_q_bar.size());
            articulus::cuda::detail::check(cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                                               q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
                "download");
            for (std::size_t i = 0; i < entries; ++i) {
                expect_near(J_host[i], want_J[i], tolerance_of<T>(), "device COM Jacobian");
                expect_near(dJ_host[i], want_dJ[i], tolerance_of<T>(), "device COM tangent");
            }
            for (std::size_t i = 0; i < q_bar.size(); ++i) {
                expect_near(q_bar[i], want_q_bar[i], tolerance_of<T>(), "device COM cotangent");
            }
        };
        // q_bar stays coordinate-major: only the frame arrays follow robot_major.
        check_layout(false, bar, expected_J, expected_dJ, expected_q_bar);
        check_layout(true, major_bar, major_J, major_dJ, expected_q_bar);
    }

    // Two bodies on one batch in turn, since the batch keeps the last body's support, and a frame
    // of the first between them, whose index must not read as the body's.
    template <class T> void test_body_jacobian(const articulus::Model<T>& original)
    {
        const articulus::Model<T> model = with_frames(original);
        constexpr int batch_size = 37;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t entries = nv * 6 * batch_size;
        const Inputs<T> in(model, batch_size, 1);
        std::vector<T> bar(entries);
        for (std::size_t i = 0; i < entries; ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, batch_size);
        articulus::BatchState<T> state(model, batch_size);
        state.q = in.q;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        articulus::Workspace<T> scalar(model);
        for (const int body : { model.num_bodies() - 1, model.num_bodies() / 2 }) {
            std::vector<T> expected_J(entries), expected_dJ(entries),
                expected_q_bar(nv * batch_size), major_J(entries), major_dJ(entries),
                major_bar(entries);
            for (int robot = 0; robot < batch_size; ++robot) {
                const std::size_t r = static_cast<std::size_t>(robot);
                std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 6),
                    J(nv * 6), dJ(nv * 6), q_bar(nv);
                for (int i = 0; i < model.nq(); ++i) {
                    q[static_cast<std::size_t>(i)]
                        = in.q[static_cast<std::size_t>(i) * batch_size + robot];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    dq[i] = in.dq[i * batch_size + robot];
                }
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    one_bar[i] = bar[i * batch_size + robot];
                    major_bar[r * nv * 6 + i] = one_bar[i];
                }
                articulus::body_jacobian_jvp(
                    model, scalar, q.data(), dq.data(), body, J.data(), dJ.data());
                articulus::body_jacobian_vjp(
                    model, scalar, q.data(), body, one_bar.data(), q_bar.data());
                for (std::size_t i = 0; i < nv * 6; ++i) {
                    expected_J[i * batch_size + robot] = J[i];
                    expected_dJ[i * batch_size + robot] = dJ[i];
                    major_J[r * nv * 6 + i] = J[i];
                    major_dJ[r * nv * 6 + i] = dJ[i];
                }
                for (std::size_t i = 0; i < nv; ++i) {
                    expected_q_bar[i * batch_size + robot] = q_bar[i];
                }
            }
            const auto check_layout = [&](bool robot_major, const std::vector<T>& seed,
                                          const std::vector<T>& want_J,
                                          const std::vector<T>& want_dJ) {
                const std::vector<T> zeros(entries, T(0));
                DeviceArray<T> J(zeros), dJ(zeros), frame_J(zeros), device_bar(seed);
                articulus::cuda::frame_jacobian_jvp(device_model, batch, model.num_frames() - 1,
                    frame_J.data, static_cast<T*>(nullptr), robot_major, nullptr);
                articulus::cuda::body_jacobian_jvp(
                    device_model, batch, body, J.data, dJ.data, robot_major, nullptr);
                articulus::cuda::body_jacobian_vjp(
                    device_model, batch, body, device_bar.data, robot_major, nullptr);
                const std::vector<T> J_host = J.download(), dJ_host = dJ.download();
                std::vector<T> q_bar(expected_q_bar.size());
                articulus::cuda::detail::check(
                    cudaMemcpy(q_bar.data(), batch.rnea_vjp_q_bar_device(),
                        q_bar.size() * sizeof(T), cudaMemcpyDeviceToHost),
                    "download");
                for (std::size_t i = 0; i < entries; ++i) {
                    expect_near(J_host[i], want_J[i], tolerance_of<T>(), "device body Jacobian");
                    expect_near(dJ_host[i], want_dJ[i], tolerance_of<T>(), "device body tangent");
                }
                for (std::size_t i = 0; i < q_bar.size(); ++i) {
                    expect_near(
                        q_bar[i], expected_q_bar[i], tolerance_of<T>(), "device body cotangent");
                }
            };
            check_layout(false, bar, expected_J, expected_dJ);
            check_layout(true, major_bar, major_J, major_dJ);
        }
    }

    template <class T> void test_invalid_frame()
    {
        const articulus::Model<T> model = with_frames(models::branching_tree<T>());
        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(device_model, 2);
        DeviceArray<T> pose(24);
        const std::vector<int> bad { model.num_frames() };
        expect_throws_as<std::out_of_range>(
            [&] {
                articulus::cuda::frame_kinematics(device_model, batch, bad, pose.data,
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr), false, nullptr);
            },
            "frame out of range");
    }

} // namespace

articulus_test::TestCases cuda_frame_kinematics_cases()
{
    return {
        { "matches_scalar<double>",
            [] { test_matches_scalar<double>(models::branching_tree<double>()); } },
        { "matches_scalar<float>",
            [] { test_matches_scalar<float>(models::branching_tree<float>()); } },
        { "matches_scalar_mimic<double>",
            [] { test_matches_scalar<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "matches_scalar_mimic_floating<double>",
            [] { test_matches_scalar<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "frame_jacobian<double>",
            [] { test_frame_jacobian<double>(models::branching_tree<double>()); } },
        { "frame_jacobian_mimic<double>",
            [] { test_frame_jacobian<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "frame_jacobian_mimic_floating<double>",
            [] { test_frame_jacobian<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "center_of_mass_jacobian<double>",
            [] { test_center_of_mass_jacobian<double>(models::branching_tree<double>()); } },
        { "center_of_mass_massive_root<double>",
            [] {
                const auto model = models::with_massive_root(models::branching_tree<double>());
                test_center_of_mass_jacobian<double>(model);
                test_center_of_mass_vjp<double>(model);
            } },
        { "center_of_mass_jacobian_mimic<double>",
            [] {
                test_center_of_mass_jacobian<double>(cuda_mimic::make_mimic_model<double>(false));
            } },
        { "center_of_mass_jacobian_mimic_floating<double>",
            [] {
                test_center_of_mass_jacobian<double>(cuda_mimic::make_mimic_model<double>(true));
            } },
        { "body_jacobian<double>",
            [] { test_body_jacobian<double>(models::branching_tree<double>()); } },
        { "body_jacobian_mimic<double>",
            [] { test_body_jacobian<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "body_jacobian_mimic_floating<double>",
            [] { test_body_jacobian<double>(cuda_mimic::make_mimic_model<double>(true)); } },
        { "center_of_mass_vjp<double>",
            [] { test_center_of_mass_vjp<double>(models::branching_tree<double>()); } },
        { "center_of_mass_vjp_mimic<double>",
            [] { test_center_of_mass_vjp<double>(cuda_mimic::make_mimic_model<double>(false)); } },
        { "invalid_frame<double>", [] { test_invalid_frame<double>(); } },
    };
}
