// dynamics: RNEA, ABA and CRBA on the device.

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_dynamics(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets&, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const std::size_t nv = setup.nv;
                BatchState<T> destination(setup.model, setup.robots);
                std::vector<T> mass_matrix(nv * nv * static_cast<std::size_t>(setup.robots));

                cuda_rows<T>(
                    options, "RNEA", [&] { articulus::cuda::rnea(device_model, batch); },
                    [&] {
                        batch.upload_state(setup.state);
                        articulus::cuda::rnea(device_model, batch);
                        batch.download_tau(destination);
                    },
                    [&] {
                        batch.download_tau(destination);
                        return setup.robot0(destination.tau, nv);
                    });

                setup.upload();
                cuda_rows<T>(
                    options, "ABA", [&] { articulus::cuda::aba(device_model, batch); },
                    [&] {
                        batch.upload_q(setup.state.q.data());
                        batch.upload_v(setup.state.v.data());
                        batch.upload_tau(setup.state.tau.data());
                        articulus::cuda::aba(device_model, batch);
                        batch.download_accelerations(destination);
                    },
                    [&] {
                        batch.download_accelerations(destination);
                        return setup.robot0(destination.a, nv);
                    });

                // Position-only: CRBA never reads v, a or tau.
                setup.upload();
                cuda_rows<T>(
                    options, "CRBA", [&] { articulus::cuda::crba(device_model, batch); },
                    [&] {
                        batch.upload_q(setup.state.q.data());
                        articulus::cuda::crba(device_model, batch);
                        batch.download_mass_matrix(mass_matrix);
                    },
                    [&] {
                        batch.download_mass_matrix(mass_matrix);
                        return setup.robot0(mass_matrix, nv * nv);
                    });
            });
    }

} // namespace articulus::benchmarks
