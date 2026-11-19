// jacobian: Jacobians and their time derivatives on the device (the rows of
// host/jacobian.cpp). The "compute" rows of the per-target queries discard the cached poses
// and velocities first, so the support-path kinematics are included like on the host. The
// joint caches built by JacobianTree / JacDotTree cannot be downloaded, so those rows have
// no checksum.

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_jacobian(const Options& options)
    {
        using articulus::ReferenceFrame;
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets& target, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const auto& state = setup.state;
                const std::size_t entries = 6 * setup.nv;
                std::vector<T> jacobian(entries * static_cast<std::size_t>(setup.robots));
                const auto jacobian_checksum = [&] {
                    batch.download_jacobian(jacobian);
                    return setup.robot0(jacobian, entries);
                };
                const auto derivative_checksum = [&] {
                    batch.download_jacobian_time_derivative(jacobian);
                    return setup.robot0(jacobian, entries);
                };
                const auto none = [] { return no_checksum; };

                cuda_rows<T>(
                    options, "JacobianTree",
                    [&] {
                        batch.invalidate_jacobians();
                        articulus::cuda::compute_jacobians(device_model, batch);
                    },
                    [&] {
                        batch.upload_q(state.q.data());
                        articulus::cuda::compute_jacobians(device_model, batch);
                        synchronize("CUDA Jacobian tree");
                    },
                    none);
                for (const auto& [name, reference] :
                    { std::pair { "BodyJac-L", ReferenceFrame::Local },
                        std::pair { "BodyJac-W", ReferenceFrame::LocalWorldAligned } }) {
                    cuda_rows<T>(
                        options, name,
                        [&, reference = reference] {
                            batch.invalidate_body_state();
                            articulus::cuda::body_jacobian(
                                device_model, batch, target.body, reference);
                        },
                        [&, reference = reference] {
                            batch.upload_q(state.q.data());
                            articulus::cuda::body_jacobian(
                                device_model, batch, target.body, reference);
                            batch.download_jacobian(jacobian);
                        },
                        jacobian_checksum);
                }
                for (const auto& [name, reference] :
                    { std::pair { "FrameJac-L", ReferenceFrame::Local },
                        std::pair { "FrameJac-W", ReferenceFrame::LocalWorldAligned } }) {
                    cuda_rows<T>(
                        options, name,
                        [&, reference = reference] {
                            batch.invalidate_body_state();
                            articulus::cuda::frame_jacobian(
                                device_model, batch, target.frame, reference);
                        },
                        [&, reference = reference] {
                            batch.upload_q(state.q.data());
                            articulus::cuda::frame_jacobian(
                                device_model, batch, target.frame, reference);
                            batch.download_jacobian(jacobian);
                        },
                        jacobian_checksum);
                }
                // "-cached": body poses already valid, no support-path FK.
                articulus::cuda::forward_kinematics(device_model, batch);
                synchronize("CUDA cached-Jacobian priming");
                cuda_compute_row<T>(
                    options, "BodyJac-L-cached",
                    [&] {
                        articulus::cuda::body_jacobian(
                            device_model, batch, target.body, ReferenceFrame::Local);
                    },
                    jacobian_checksum);
                cuda_compute_row<T>(
                    options, "FrameJac-L-cached",
                    [&] {
                        articulus::cuda::frame_jacobian(
                            device_model, batch, target.frame, ReferenceFrame::Local);
                    },
                    jacobian_checksum);

                cuda_rows<T>(
                    options, "JacDotTree",
                    [&] {
                        batch.invalidate_body_state();
                        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
                    },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
                        synchronize("CUDA Jacobian-rate tree");
                    },
                    none);
                for (const auto& [name, reference] :
                    { std::pair { "BodyJacDot-L", ReferenceFrame::Local },
                        std::pair { "BodyJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                    cuda_rows<T>(
                        options, name,
                        [&, reference = reference] {
                            batch.invalidate_body_state();
                            articulus::cuda::body_jacobian_time_derivative(
                                device_model, batch, target.body, reference);
                        },
                        [&, reference = reference] {
                            batch.upload_q(state.q.data());
                            batch.upload_v(state.v.data());
                            articulus::cuda::body_jacobian_time_derivative(
                                device_model, batch, target.body, reference);
                            batch.download_jacobian_time_derivative(jacobian);
                        },
                        derivative_checksum);
                }
                for (const auto& [name, reference] :
                    { std::pair { "FrameJacDot-L", ReferenceFrame::Local },
                        std::pair { "FrameJacDot-W", ReferenceFrame::LocalWorldAligned } }) {
                    cuda_rows<T>(
                        options, name,
                        [&, reference = reference] {
                            batch.invalidate_body_state();
                            articulus::cuda::frame_jacobian_time_derivative(
                                device_model, batch, target.frame, reference);
                        },
                        [&, reference = reference] {
                            batch.upload_q(state.q.data());
                            batch.upload_v(state.v.data());
                            articulus::cuda::frame_jacobian_time_derivative(
                                device_model, batch, target.frame, reference);
                            batch.download_jacobian_time_derivative(jacobian);
                        },
                        derivative_checksum);
                }
                // "-cached": poses, velocities and both joint caches are valid.
                batch.invalidate_body_state();
                articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
                synchronize("CUDA cached-derivative priming");
                cuda_compute_row<T>(
                    options, "BodyJacDot-L-cached",
                    [&] {
                        articulus::cuda::body_jacobian_time_derivative(
                            device_model, batch, target.body, ReferenceFrame::Local);
                    },
                    derivative_checksum);
                cuda_compute_row<T>(
                    options, "FrameJacDot-L-cached",
                    [&] {
                        articulus::cuda::frame_jacobian_time_derivative(
                            device_model, batch, target.frame, ReferenceFrame::Local);
                    },
                    derivative_checksum);
            });
    }

} // namespace articulus::benchmarks
