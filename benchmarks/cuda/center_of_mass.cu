// center_of_mass: the rows of host/center_of_mass.cpp on the device. The "compute" rows
// discard the cached poses and velocities first, so the kinematics are included.

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_center_of_mass(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets&, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const auto& state = setup.state;
                const std::size_t robots = static_cast<std::size_t>(setup.robots);
                const std::size_t entries = 3 * setup.nv;
                std::vector<T> com(3 * robots), vcom(3 * robots), acom(3 * robots);
                std::vector<T> matrix(entries * robots);
                const auto download_state = [&] {
                    batch.download_center_of_mass(com);
                    batch.download_center_of_mass_velocity(vcom);
                    batch.download_center_of_mass_acceleration(acom);
                };
                const auto jacobian_checksum = [&] {
                    batch.download_center_of_mass_jacobian(matrix);
                    return setup.robot0(matrix, entries);
                };
                const auto derivative_checksum = [&] {
                    batch.download_center_of_mass_jacobian_time_derivative(matrix);
                    return setup.robot0(matrix, entries);
                };

                cuda_rows<T>(
                    options, "COM",
                    [&] {
                        batch.invalidate_body_state();
                        articulus::cuda::center_of_mass(device_model, batch);
                    },
                    [&] {
                        batch.upload_q(state.q.data());
                        articulus::cuda::center_of_mass(device_model, batch);
                        batch.download_center_of_mass(com);
                    },
                    [&] {
                        batch.download_center_of_mass(com);
                        return setup.robot0(com, 3);
                    });
                cuda_rows<T>(
                    options, "COM-state",
                    [&] {
                        batch.invalidate_body_state();
                        articulus::cuda::center_of_mass_acceleration(device_model, batch);
                    },
                    [&] {
                        batch.upload_state(state);
                        articulus::cuda::center_of_mass_acceleration(device_model, batch);
                        download_state();
                    },
                    [&] {
                        download_state();
                        return setup.robot0(com, 3) + setup.robot0(vcom, 3) + setup.robot0(acom, 3);
                    });
                cuda_rows<T>(
                    options, "COM-Jac",
                    [&] {
                        batch.invalidate_body_state();
                        articulus::cuda::center_of_mass_jacobian(device_model, batch);
                    },
                    [&] {
                        batch.upload_q(state.q.data());
                        articulus::cuda::center_of_mass_jacobian(device_model, batch);
                        batch.download_center_of_mass_jacobian(matrix);
                    },
                    jacobian_checksum);
                cuda_rows<T>(
                    options, "COM-JacDot",
                    [&] {
                        batch.invalidate_body_state();
                        articulus::cuda::center_of_mass_jacobian_time_derivative(
                            device_model, batch);
                    },
                    [&] {
                        batch.upload_q(state.q.data());
                        batch.upload_v(state.v.data());
                        articulus::cuda::center_of_mass_jacobian_time_derivative(
                            device_model, batch);
                        batch.download_center_of_mass_jacobian_time_derivative(matrix);
                    },
                    derivative_checksum);

                // "-cached": poses, velocities and both joint caches are valid.
                batch.invalidate_body_state();
                articulus::cuda::compute_jacobians_time_derivative(device_model, batch);
                synchronize("CUDA cached-derivative priming");
                cuda_compute_row<T>(
                    options, "COM-JacDot-cached",
                    [&] {
                        articulus::cuda::center_of_mass_jacobian_time_derivative(
                            device_model, batch);
                    },
                    derivative_checksum);
            });
    }

} // namespace articulus::benchmarks
