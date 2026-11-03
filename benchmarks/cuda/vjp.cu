// vjp: the matrix-free reverse-mode products on the device (RNEA-vjp, ABA-vjp,
// M-matvec-vjp, Minv-matvec-vjp), with the same seeds as the host rows (see host/vjp.cpp; the CRBA
// products take x = da and x = dtau). Every row checks q_bar.

#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/cuda/center_of_mass_vjp.hpp>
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
                batch.upload_da(make_direction<T>(direction_da, nv, setup.robots));
                batch.upload_dtau(make_direction<T>(direction_dtau, nv, setup.robots));
                batch.upload_tau_bar(make_direction<T>(direction_tau_bar, nv, setup.robots));
                batch.upload_a_bar(make_direction<T>(direction_a_bar, nv, setup.robots));
                batch.upload_inverse_mass_matvec_vjp_y_bar(
                    make_direction<T>(direction_y_bar, nv, setup.robots));
                std::vector<T> output(setup.nv * static_cast<std::size_t>(setup.robots));

                // rnea_vjp() overwrites tau and aba_vjp() a; restore the state before each.
                const auto row = [&](const char* algorithm, auto&& compute, auto&& q_bar) {
                    setup.upload();
                    cuda_compute_row<T>(options, algorithm, compute, [&] {
                        batch.download(q_bar(), output);
                        return setup.robot0(output, setup.nv);
                    });
                };
                row(
                    "RNEA-vjp", [&] { articulus::cuda::rnea_vjp(device_model, batch); },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                row(
                    "ABA-vjp", [&] { articulus::cuda::aba_vjp(device_model, batch); },
                    [&] { return batch.aba_vjp_q_bar_device(); });
                row(
                    "M-matvec-vjp", [&] { articulus::cuda::mass_matvec_vjp(device_model, batch); },
                    [&] { return batch.mass_matvec_vjp_q_bar_device(); });
                row(
                    "Minv-matvec-vjp",
                    [&] { articulus::cuda::inverse_mass_matvec_vjp(device_model, batch); },
                    [&] { return batch.inverse_mass_matvec_vjp_q_bar_device(); });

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
                            device_bar, device_bar, device_bar, false, nullptr);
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
                        articulus::cuda::frame_jacobian_vjp(device_model, batch, targets.frame,
                            device_jacobian_bar, false, nullptr);
                    },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                row(
                    "Body-J-vjp",
                    [&] {
                        articulus::cuda::body_jacobian_vjp(
                            device_model, batch, targets.body, device_jacobian_bar, false, nullptr);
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
                            device_model, batch, device_com_bar, false, nullptr);
                    },
                    [&] { return batch.rnea_vjp_q_bar_device(); });
                cudaFree(device_com_bar);
            });
    }

} // namespace articulus::benchmarks
