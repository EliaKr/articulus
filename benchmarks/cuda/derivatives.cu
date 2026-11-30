// derivatives: RNEA-deriv (dtau/dq, dtau/dv, dtau/da = M), Minv and ABA-deriv (da/dq, da/dv,
// da/dtau) on the device. The end-to-end rows download every matrix.

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_derivatives(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets&, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const std::size_t matrix = setup.nv * setup.nv;
                std::vector<T> first(matrix * static_cast<std::size_t>(setup.robots)),
                    second(first.size()), third(first.size());

                const auto download_rnea = [&] {
                    batch.download_rnea_derivatives(first, second);
                    batch.download_mass_matrix(third);
                };
                cuda_rows<T>(
                    options, "RNEA-deriv",
                    [&] { articulus::cuda::rnea_derivatives(device_model, batch, true); },
                    [&] {
                        batch.upload_state(setup.state);
                        articulus::cuda::rnea_derivatives(device_model, batch, true);
                        download_rnea();
                    },
                    [&] {
                        download_rnea();
                        return setup.robot0(first, matrix) + setup.robot0(second, matrix)
                            + setup.robot0(third, matrix);
                    });

                cuda_rows<T>(
                    options, "Minv",
                    [&] { articulus::cuda::inverse_mass_matrix(device_model, batch); },
                    [&] {
                        batch.upload_q(setup.state.q.data());
                        articulus::cuda::inverse_mass_matrix(device_model, batch);
                        batch.download_inverse_mass_matrix(first);
                    },
                    [&] {
                        batch.download_inverse_mass_matrix(first);
                        return setup.robot0(first, matrix);
                    });

                const auto download_aba
                    = [&] { batch.download_aba_derivatives(first, second, third); };
                cuda_rows<T>(
                    options, "ABA-deriv",
                    [&] { articulus::cuda::aba_derivatives(device_model, batch); },
                    [&] {
                        batch.upload_q(setup.state.q.data());
                        batch.upload_v(setup.state.v.data());
                        batch.upload_tau(setup.state.tau.data());
                        articulus::cuda::aba_derivatives(device_model, batch);
                        download_aba();
                    },
                    [&] {
                        download_aba();
                        return setup.robot0(first, matrix) + setup.robot0(second, matrix)
                            + setup.robot0(third, matrix);
                    });
            });
    }

} // namespace articulus::benchmarks
