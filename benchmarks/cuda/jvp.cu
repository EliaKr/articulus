// jvp: the matrix-free forward-mode products on the device (RNEA-jvp, M-matvec, ABA-jvp,
// Minv-matvec), with the same directions as the host rows (see host/jvp.cpp). The dense
// baselines are the derivatives family's rows.

#include "common.cuh"
#include "families.cuh"

namespace articulus::benchmarks
{

    void run_cuda_jvp(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets&, std::string_view pose) {
                using T = typename decltype(tag)::type;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& device_model = setup.device_model;
                auto& batch = setup.batch;
                const int nv = static_cast<int>(setup.nv);
                batch.upload_dq(make_direction<T>(direction_dq, nv, setup.robots));
                batch.upload_dv(make_direction<T>(direction_dv, nv, setup.robots));
                batch.upload_da(make_direction<T>(direction_da, nv, setup.robots));
                batch.upload_dtau(make_direction<T>(direction_dtau, nv, setup.robots));
                std::vector<T> output(setup.nv * static_cast<std::size_t>(setup.robots));

                // Each product reads the uploaded state; rnea_jvp() overwrites tau and
                // aba_jvp() a, as rnea() and aba() do, so the state is restored before each.
                const auto row = [&](const char* algorithm, auto&& compute, auto&& result) {
                    setup.upload();
                    cuda_compute_row<T>(options, algorithm, compute, [&] {
                        batch.download(result(), output);
                        return setup.robot0(output, setup.nv);
                    });
                };
                row(
                    "RNEA-jvp", [&] { articulus::cuda::rnea_jvp(device_model, batch); },
                    [&] { return batch.rnea_jvp_dtau_device(); });
                row(
                    "M-matvec", [&] { articulus::cuda::mass_matvec(device_model, batch); },
                    [&] { return batch.mass_matvec_Mx_device(); });
                row(
                    "ABA-jvp", [&] { articulus::cuda::aba_jvp(device_model, batch); },
                    [&] { return batch.aba_jvp_da_device(); });
                row(
                    "Minv-matvec",
                    [&] { articulus::cuda::inverse_mass_matvec(device_model, batch); },
                    [&] { return batch.inverse_mass_matvec_z_device(); });
            });
    }

} // namespace articulus::benchmarks
