// jvp: the matrix-free forward-mode products on the device (RNEA-jvp, M-matvec, ABA-jvp,
// Minv-matvec, the frame / COM Jacobian tangents and Integrate-, Difference-, Interpolate-jvp),
// with the same directions as the host rows (see host/jvp.cpp). The dense baselines are the
// derivatives family's rows.

#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/cuda/center_of_mass_jvp.hpp>
#include <articulus/algorithm/cuda/configuration_jvp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_jvp.hpp>

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_jvp(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets& targets, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const int nv = static_cast<int>(setup.nv);
                const std::vector<T> dq = make_direction<T>(direction_dq, nv, setup.robots),
                                     dv = make_direction<T>(direction_dv, nv, setup.robots),
                                     da = make_direction<T>(direction_da, nv, setup.robots),
                                     dtau = make_direction<T>(direction_dtau, nv, setup.robots);
                batch.upload_dq(dq);
                batch.upload_dv(dv);
                batch.upload_da(da);
                batch.upload_dtau(dtau);
                std::vector<T> output(setup.nv * static_cast<std::size_t>(setup.robots));
                const auto& state = setup.state;

                // Each product reads the uploaded state; rnea_jvp() overwrites tau and
                // aba_jvp() a, as rnea() and aba() do, so the state is restored before each.
                // "end-to-end" uploads the state and tangents the product reads, then downloads
                // the product.
                const auto row = [&](const char* algorithm, auto&& compute, auto&& result,
                                     auto&& upload_inputs) {
                    setup.upload();
                    const auto checksum = [&] {
                        batch.download(result(), output);
                        return setup.robot0(output, setup.nv);
                    };
                    cuda_compute_row<T>(options, algorithm, compute, checksum);
                    cuda_end_to_end_row<T>(
                        options, algorithm,
                        [&] {
                            upload_inputs();
                            compute();
                            batch.download(result(), output);
                        },
                        checksum);
                };
                row(
                    "RNEA-jvp", [&] { articulus::cuda::rnea_jvp(device_model, batch); },
                    [&] { return batch.rnea_jvp_dtau_device(); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        batch.upload_a(state.a.data());
                        batch.upload_dq(dq);
                        batch.upload_dv(dv);
                        batch.upload_da(da);
                    });
                row(
                    "M-matvec", [&] { articulus::cuda::mass_matvec(device_model, batch); },
                    [&] { return batch.mass_matvec_Mx_device(); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_da(da);
                    });
                row(
                    "ABA-jvp", [&] { articulus::cuda::aba_jvp(device_model, batch); },
                    [&] { return batch.aba_jvp_da_device(); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        batch.upload_tau(state.tau.data());
                        batch.upload_dq(dq);
                        batch.upload_dv(dv);
                        batch.upload_dtau(dtau);
                    });
                row(
                    "Minv-matvec",
                    [&] { articulus::cuda::inverse_mass_matvec(device_model, batch); },
                    [&] { return batch.inverse_mass_matvec_z_device(); },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_dtau(dtau);
                    });

                const std::vector<int> frames { targets.frame };
                const std::size_t entries = static_cast<std::size_t>(6) * setup.robots;
                T* pose_tangent = articulus::cuda::detail::allocate<T>(entries);
                T* velocity_tangent = articulus::cuda::detail::allocate<T>(entries);
                T* acceleration_tangent = articulus::cuda::detail::allocate<T>(entries);
                std::vector<T> frame_output(entries);
                setup.upload();
                cuda_compute_row<T>(
                    options, "Frame-jvp",
                    [&] {
                        articulus::cuda::frame_kinematics_jvp(device_model, batch, frames,
                            pose_tangent, velocity_tangent, acceleration_tangent, nullptr);
                    },
                    [&] {
                        articulus::cuda::detail::check(
                            cudaMemcpy(frame_output.data(), pose_tangent, entries * sizeof(T),
                                cudaMemcpyDeviceToHost),
                            "frame tangent download");
                        return setup.robot0(frame_output, 6);
                    });
                cudaFree(pose_tangent);
                cudaFree(velocity_tangent);
                cudaFree(acceleration_tangent);

                const std::size_t jacobian_entries = setup.nv * 6 * setup.robots;
                T* jacobian_tangent = articulus::cuda::detail::allocate<T>(jacobian_entries);
                std::vector<T> jacobian_output(jacobian_entries);
                setup.upload();
                // The kernel adds into a zeroed array; the host function zeroes its own.
                cuda_compute_row<T>(
                    options, "Frame-J-jvp",
                    [&] {
                        articulus::cuda::detail::check(cudaMemsetAsync(jacobian_tangent, 0,
                                                           jacobian_entries * sizeof(T), nullptr),
                            "cudaMemsetAsync Jacobian tangent");
                        articulus::cuda::frame_jacobian_jvp(device_model, batch, targets.frame,
                            static_cast<T*>(nullptr), jacobian_tangent, nullptr);
                    },
                    [&] {
                        articulus::cuda::detail::check(
                            cudaMemcpy(jacobian_output.data(), jacobian_tangent,
                                jacobian_entries * sizeof(T), cudaMemcpyDeviceToHost),
                            "Jacobian tangent download");
                        return setup.robot0(jacobian_output, setup.nv * 6);
                    });

                setup.upload();
                cuda_compute_row<T>(
                    options, "Body-J-jvp",
                    [&] {
                        articulus::cuda::detail::check(cudaMemsetAsync(jacobian_tangent, 0,
                                                           jacobian_entries * sizeof(T), nullptr),
                            "cudaMemsetAsync body Jacobian tangent");
                        articulus::cuda::body_jacobian_jvp(device_model, batch, targets.body,
                            static_cast<T*>(nullptr), jacobian_tangent, nullptr);
                    },
                    [&] {
                        articulus::cuda::detail::check(
                            cudaMemcpy(jacobian_output.data(), jacobian_tangent,
                                jacobian_entries * sizeof(T), cudaMemcpyDeviceToHost),
                            "body Jacobian tangent download");
                        return setup.robot0(jacobian_output, setup.nv * 6);
                    });
                cudaFree(jacobian_tangent);

                const std::size_t com_entries = setup.nv * 3 * setup.robots;
                T* com_tangent = articulus::cuda::detail::allocate<T>(com_entries);
                std::vector<T> com_output(com_entries);
                setup.upload();
                cuda_compute_row<T>(
                    options, "COM-J-jvp",
                    [&] {
                        articulus::cuda::detail::check(
                            cudaMemsetAsync(com_tangent, 0, com_entries * sizeof(T), nullptr),
                            "cudaMemsetAsync COM Jacobian tangent");
                        articulus::cuda::center_of_mass_jacobian_jvp(
                            device_model, batch, static_cast<T*>(nullptr), com_tangent, nullptr);
                    },
                    [&] {
                        articulus::cuda::detail::check(
                            cudaMemcpy(com_output.data(), com_tangent, com_entries * sizeof(T),
                                cudaMemcpyDeviceToHost),
                            "COM Jacobian tangent download");
                        return setup.robot0(com_output, setup.nv * 3);
                    });
                cudaFree(com_tangent);

                // integrate(q, v, dt) along (dq, dv), difference(q, q1) along (dq, dv) and
                // interpolate(q, q1, alpha) along (dq, dv, 1), q1 = integrate(q, v, 1), as on the
                // host.
                const T dt = T(0.05);
                const T alpha = T(0.3);
                const std::size_t nq_entries
                    = static_cast<std::size_t>(setup.model.nq()) * setup.robots;
                const std::size_t nv_entries = setup.nv * setup.robots;
                const std::vector<T> moved = moved_configuration(setup.model, setup.state);
                T* device_q = articulus::cuda::detail::allocate<T>(nq_entries);
                T* device_moved = articulus::cuda::detail::allocate<T>(nq_entries);
                T* device_v = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_dq = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_dv = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_tangent = articulus::cuda::detail::allocate<T>(nv_entries);
                articulus::cuda::detail::copy_to_device(device_q, setup.state.q.data(), nq_entries);
                articulus::cuda::detail::copy_to_device(device_moved, moved.data(), nq_entries);
                articulus::cuda::detail::copy_to_device(device_v, setup.state.v.data(), nv_entries);
                articulus::cuda::detail::copy_to_device(device_dq, dq.data(), nv_entries);
                articulus::cuda::detail::copy_to_device(device_dv, dv.data(), nv_entries);
                const auto tangent = [&] {
                    articulus::cuda::detail::check(
                        cudaMemcpy(output.data(), device_tangent, nv_entries * sizeof(T),
                            cudaMemcpyDeviceToHost),
                        "configuration tangent download");
                    return setup.robot0(output, setup.nv);
                };
                cuda_compute_row<T>(
                    options, "Integrate-jvp",
                    [&] {
                        articulus::cuda::integrate_jvp(device_model, batch, device_q, device_v, dt,
                            device_dq, device_dv, static_cast<T*>(nullptr), device_tangent);
                    },
                    tangent);
                cuda_compute_row<T>(
                    options, "Difference-jvp",
                    [&] {
                        articulus::cuda::difference_jvp(device_model, batch, device_q, device_moved,
                            device_dq, device_dv, static_cast<T*>(nullptr), device_tangent);
                    },
                    tangent);
                cuda_compute_row<T>(
                    options, "Interpolate-jvp",
                    [&] {
                        articulus::cuda::interpolate_jvp(device_model, batch, device_q,
                            device_moved, alpha, device_dq, device_dv, T(1),
                            static_cast<T*>(nullptr), device_tangent);
                    },
                    tangent);
                for (T* pointer :
                    { device_q, device_moved, device_v, device_dq, device_dv, device_tangent }) {
                    cudaFree(pointer);
                }
            });
    }

} // namespace articulus::benchmarks
