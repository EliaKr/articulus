// vjp: the matrix-free reverse-mode products on the device (RNEA-vjp, ABA-vjp,
// M-matvec-vjp, Minv-matvec-vjp, the frame / COM Jacobian cotangents and Integrate-,
// Difference-, Interpolate-vjp), with the same seeds as the host rows (see host/vjp.cpp; the CRBA
// products take x = da and x = dtau). Every row checks q_bar (q_from_bar for the last two).

#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/cuda/center_of_mass_vjp.hpp>
#include <articulus/algorithm/cuda/configuration_vjp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_vjp.hpp>

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_vjp(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets& targets, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const int nv = static_cast<int>(setup.nv);
                const std::vector<T> da = make_direction<T>(direction_da, nv, setup.robots),
                                     dtau = make_direction<T>(direction_dtau, nv, setup.robots),
                                     tau_bar
                    = make_direction<T>(direction_tau_bar, nv, setup.robots),
                                     a_bar = make_direction<T>(direction_a_bar, nv, setup.robots),
                                     y_bar = make_direction<T>(direction_y_bar, nv, setup.robots);
                batch.upload_da(da);
                batch.upload_dtau(dtau);
                batch.upload_tau_bar(tau_bar);
                batch.upload_a_bar(a_bar);
                batch.upload_inverse_mass_matvec_vjp_y_bar(y_bar);
                std::vector<T> output(setup.nv * static_cast<std::size_t>(setup.robots));
                std::vector<T> cotangents(output);
                const auto& state = setup.state;

                // rnea_vjp() overwrites tau and aba_vjp() a; restore the state before each.
                // "end-to-end" uploads the state, input and cotangent seed the product reads,
                // then downloads every cotangent.
                const auto product_row
                    = [&](const char* algorithm, auto&& compute, auto&& q_bar, auto&& upload_inputs,
                          std::initializer_list<T* (*)(articulus::cuda::Batch<T>&)>
                              other_cotangents) {
                          setup.upload();
                          const auto checksum = [&] {
                              batch.download(q_bar(), output);
                              return setup.robot0(output, setup.nv);
                          };
                          cuda_compute_row<T>(options, algorithm, compute, checksum);
                          cuda_end_to_end_row<T>(
                              options, algorithm,
                              [&] {
                                  upload_inputs();
                                  compute();
                                  batch.download(q_bar(), output);
                                  for (const auto cotangent : other_cotangents) {
                                      batch.download(cotangent(batch), cotangents);
                                  }
                              },
                              checksum);
                      };
                const auto row = [&](const char* algorithm, auto&& compute, auto&& q_bar) {
                    setup.upload();
                    cuda_compute_row<T>(options, algorithm, compute, [&] {
                        batch.download(q_bar(), output);
                        return setup.robot0(output, setup.nv);
                    });
                };
                const auto upload_q = [&] { batch.upload_q(state.q.data()); };
                product_row(
                    "RNEA-vjp", [&] { articulus::cuda::rnea_vjp(device_model, batch); },
                    [&] { return batch.rnea_vjp_q_bar_device(); },
                    [&] {
                        upload_q();
                        batch.upload_v(state.v.data());
                        batch.upload_a(state.a.data());
                        batch.upload_tau_bar(tau_bar);
                    },
                    { [](articulus::cuda::Batch<T>& b) { return b.rnea_vjp_v_bar_device(); },
                        [](articulus::cuda::Batch<T>& b) { return b.rnea_vjp_a_bar_device(); } });
                product_row(
                    "ABA-vjp", [&] { articulus::cuda::aba_vjp(device_model, batch); },
                    [&] { return batch.aba_vjp_q_bar_device(); },
                    [&] {
                        upload_q();
                        batch.upload_v(state.v.data());
                        batch.upload_tau(state.tau.data());
                        batch.upload_a_bar(a_bar);
                    },
                    { [](articulus::cuda::Batch<T>& b) { return b.aba_vjp_v_bar_device(); },
                        [](articulus::cuda::Batch<T>& b) { return b.aba_vjp_tau_bar_device(); } });
                product_row(
                    "M-matvec-vjp", [&] { articulus::cuda::mass_matvec_vjp(device_model, batch); },
                    [&] { return batch.mass_matvec_vjp_q_bar_device(); },
                    [&] {
                        upload_q();
                        batch.upload_da(da);
                        batch.upload_inverse_mass_matvec_vjp_y_bar(y_bar);
                    },
                    { [](articulus::cuda::Batch<T>& b) {
                        return b.mass_matvec_vjp_x_bar_device();
                    } });
                product_row(
                    "Minv-matvec-vjp",
                    [&] { articulus::cuda::inverse_mass_matvec_vjp(device_model, batch); },
                    [&] { return batch.inverse_mass_matvec_vjp_q_bar_device(); },
                    [&] {
                        upload_q();
                        batch.upload_dtau(dtau);
                        batch.upload_inverse_mass_matvec_vjp_y_bar(y_bar);
                    },
                    { [](articulus::cuda::Batch<T>& b) {
                        return b.inverse_mass_matvec_vjp_x_bar_device();
                    } });

                const std::vector<int> frames { targets.frame };
                const std::vector<T> frame_bar
                    = make_direction<T>(direction_tau_bar, 6, setup.robots);
                T* device_bar = articulus::cuda::detail::allocate<T>(frame_bar.size());
                articulus::cuda::detail::copy_to_device(
                    device_bar, frame_bar.data(), frame_bar.size());
                row(
                    "Frame-vjp",
                    [&] {
                        articulus::cuda::frame_kinematics_vjp(device_model, batch, frames,
                            device_bar, device_bar, device_bar, nullptr);
                    },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                cudaFree(device_bar);

                const std::vector<T> jacobian_bar
                    = make_direction<T>(direction_tau_bar, 6 * nv, setup.robots);
                T* device_jacobian_bar = articulus::cuda::detail::allocate<T>(jacobian_bar.size());
                articulus::cuda::detail::copy_to_device(
                    device_jacobian_bar, jacobian_bar.data(), jacobian_bar.size());
                row(
                    "Frame-J-vjp",
                    [&] {
                        articulus::cuda::frame_jacobian_vjp(
                            device_model, batch, targets.frame, device_jacobian_bar, nullptr);
                    },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                row(
                    "Body-J-vjp",
                    [&] {
                        articulus::cuda::body_jacobian_vjp(
                            device_model, batch, targets.body, device_jacobian_bar, nullptr);
                    },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                cudaFree(device_jacobian_bar);

                const std::vector<T> com_bar
                    = make_direction<T>(direction_tau_bar, 3 * nv, setup.robots);
                T* device_com_bar = articulus::cuda::detail::allocate<T>(com_bar.size());
                articulus::cuda::detail::copy_to_device(
                    device_com_bar, com_bar.data(), com_bar.size());
                row(
                    "COM-J-vjp",
                    [&] {
                        articulus::cuda::center_of_mass_jacobian_vjp(
                            device_model, batch, device_com_bar, nullptr);
                    },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                cudaFree(device_com_bar);

                // The cotangents of integrate(q, v, dt), difference(q, q1) and
                // interpolate(q, q1, alpha) for y_bar, q1 = integrate(q, v, 1), as on the host.
                const T dt = T(0.05);
                const T alpha = T(0.3);
                const std::size_t nq_entries
                    = static_cast<std::size_t>(setup.model.nq()) * setup.robots;
                const std::size_t nv_entries = setup.nv * setup.robots;
                const std::vector<T> moved = moved_configuration(setup.model, setup.state);
                T* device_q = articulus::cuda::detail::allocate<T>(nq_entries);
                T* device_moved = articulus::cuda::detail::allocate<T>(nq_entries);
                T* device_v = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_y_bar = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_first = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_second = articulus::cuda::detail::allocate<T>(nv_entries);
                T* device_alpha_bar
                    = articulus::cuda::detail::allocate<T>(static_cast<std::size_t>(setup.robots));
                articulus::cuda::detail::copy_to_device(device_q, setup.state.q.data(), nq_entries);
                articulus::cuda::detail::copy_to_device(device_moved, moved.data(), nq_entries);
                articulus::cuda::detail::copy_to_device(device_v, setup.state.v.data(), nv_entries);
                articulus::cuda::detail::copy_to_device(device_y_bar, y_bar.data(), nv_entries);
                const auto first_bar = [&] {
                    articulus::cuda::detail::check(
                        cudaMemcpy(output.data(), device_first, nv_entries * sizeof(T),
                            cudaMemcpyDeviceToHost),
                        "configuration cotangent download");
                    return setup.robot0(output, setup.nv);
                };
                cuda_compute_row<T>(
                    options, "Integrate-vjp",
                    [&] {
                        articulus::cuda::integrate_vjp(device_model, batch, device_q, device_v, dt,
                            device_y_bar, device_first, device_second);
                    },
                    first_bar);
                cuda_compute_row<T>(
                    options, "Difference-vjp",
                    [&] {
                        articulus::cuda::difference_vjp(device_model, batch, device_q, device_moved,
                            device_y_bar, device_first, device_second);
                    },
                    first_bar);
                cuda_compute_row<T>(
                    options, "Interpolate-vjp",
                    [&] {
                        articulus::cuda::interpolate_vjp(device_model, batch, device_q,
                            device_moved, alpha, device_y_bar, device_first, device_second,
                            device_alpha_bar);
                    },
                    first_bar);
                for (T* pointer : { device_q, device_moved, device_v, device_y_bar, device_first,
                         device_second, device_alpha_bar }) {
                    cudaFree(pointer);
                }
            });
    }

} // namespace articulus::benchmarks
