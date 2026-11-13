// centroidal: the rows of host/centroidal.cpp on the device. `x` travels in the batch's `a`, and
// the direction of `x` or `a` in its `da`. The 6-vectors are device arrays.

#include "common.cuh"
#include "families.cuh"

#include <cuda_runtime_api.h>

namespace articulus::benchmarks
{

    namespace
    {

        template <class T> struct DeviceVector
        {
            T* data;

            explicit DeviceVector(std::size_t count) :
                data(articulus::cuda::detail::allocate<T>(count))
            { }

            DeviceVector(const std::vector<T>& values) : DeviceVector(values.size())
            {
                articulus::cuda::detail::copy_to_device(data, values.data(), values.size());
            }

            DeviceVector(const DeviceVector&) = delete;
            DeviceVector& operator=(const DeviceVector&) = delete;

            ~DeviceVector() { cudaFree(data); }
        };

        template <class T> std::vector<T> fill(std::size_t count)
        {
            std::vector<T> values(count);
            for (std::size_t i = 0; i < count; ++i) {
                values[i] = T(0.1) + T(0.07) * T(i % 11);
            }
            return values;
        }

        // fill's values of `entries` for every robot, coordinate-major: robot 0 gets what the
        // CPU rows use (whatever the batch size), so the rows of every backend compute the same
        // quantity.
        template <class T> std::vector<T> fill(std::size_t entries, std::size_t robots)
        {
            const std::vector<T> one = fill<T>(entries);
            std::vector<T> values(entries * robots);
            for (std::size_t i = 0; i < entries; ++i) {
                for (std::size_t robot = 0; robot < robots; ++robot) {
                    values[i * robots + robot] = one[i];
                }
            }
            return values;
        }

    } // namespace

    void run_cuda_centroidal(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec&, const Model<double>& model_double,
                const KinematicsTargets&, std::string_view pose) {
                using T = typename decltype(tag)::type;
                namespace cu = articulus::cuda;
                DeviceSetup<T> setup(options, model_double, pose);
                auto& model = setup.device_model;
                auto& batch = setup.batch;
                const auto& state = setup.state;
                const std::size_t robots = static_cast<std::size_t>(setup.robots);
                const std::size_t nv = setup.nv;
                batch.upload_dq(fill<T>(nv, robots));
                batch.upload_dv(fill<T>(nv, robots));
                batch.upload_da(fill<T>(nv, robots));
                batch.upload_tau_bar(fill<T>(nv, robots));
                DeviceVector<T> f(fill<T>(6, robots)), df(fill<T>(6, robots));
                DeviceVector<T> h(6 * robots), dh(6 * robots);
                DeviceVector<T> A(nv * 6 * robots), dA(nv * 6 * robots), dA2(nv * 6 * robots),
                    dA3(nv * 6 * robots);
                DeviceVector<T> C(nv * nv * robots), dC(nv * nv * robots);
                DeviceVector<T> C_bar(fill<T>(nv * nv, robots)), map_bar(fill<T>(nv * 6, robots));
                std::vector<T> host;
                const auto fetch = [&](T* source, std::size_t entries) {
                    host.resize(entries * robots);
                    articulus::cuda::detail::check(
                        cudaMemcpy(
                            host.data(), source, host.size() * sizeof(T), cudaMemcpyDeviceToHost),
                        "benchmark download");
                };
                const auto row
                    = [&](const char* algorithm, auto&& compute, T* out, std::size_t entries) {
                          cuda_rows<T>(
                              options, algorithm, compute,
                              [&, out, entries] {
                                  batch.upload_state(state);
                                  compute();
                                  fetch(out, entries);
                              },
                              [&, out, entries] {
                                  fetch(out, entries);
                                  return setup.robot0(host, entries);
                              });
                      };
                T* tau = batch.tau_data();
                T* tangent = batch.rnea_jvp_dtau_device();
                T* q_bar = batch.rnea_vjp_q_bar_device();

                row("NLE", [&] { cu::nonlinear_effects(model, batch); }, tau, nv);
                row("NLE-jvp", [&] { cu::nonlinear_effects_jvp(model, batch); }, tangent, nv);
                row("NLE-vjp", [&] { cu::nonlinear_effects_vjp(model, batch); }, q_bar, nv);
                row(
                    "Coriolis", [&] { cu::coriolis_matrix(model, batch); }, batch.dtau_dq_device(),
                    nv * nv);
                row("Gravity", [&] { cu::generalized_gravity(model, batch); }, tau, nv);
                row("Gravity-jvp", [&] { cu::generalized_gravity_jvp(model, batch); }, tangent, nv);
                row("Gravity-vjp", [&] { cu::generalized_gravity_vjp(model, batch); }, q_bar, nv);
                row("PE", [&] { cu::potential_energy(model, batch, h.data, false); }, h.data, 1);
                row("KE", [&] { cu::kinetic_energy(model, batch, h.data, false); }, h.data, 1);
                row("KE-grad", [&] { cu::kinetic_energy(model, batch, h.data, true); }, q_bar, nv);
                row(
                    "Coriolis-jvp",
                    [&] { cu::coriolis_matrix_jvp(model, batch, C.data, dC.data, false); }, dC.data,
                    nv * nv);
                row(
                    "Coriolis-vjp",
                    [&] { cu::coriolis_matrix_vjp(model, batch, C_bar.data, false); }, q_bar, nv);
                row("Coriolis-mv", [&] { cu::coriolis_matvec(model, batch); }, tau, nv);
                row("Coriolis-tmv", [&] { cu::coriolis_transpose_matvec(model, batch); }, tau, nv);
                row("Coriolis-mv-jvp", [&] { cu::coriolis_matvec_jvp(model, batch); }, tangent, nv);
                row("Coriolis-mv-vjp", [&] { cu::coriolis_matvec_vjp(model, batch); }, q_bar, nv);
                row(
                    "Coriolis-tmv-jvp", [&] { cu::coriolis_transpose_matvec_jvp(model, batch); },
                    tangent, nv);
                row(
                    "Coriolis-tmv-vjp", [&] { cu::coriolis_transpose_matvec_vjp(model, batch); },
                    q_bar, nv);
                row(
                    "CMM", [&] { cu::centroidal_momentum(model, batch, h.data, false); }, h.data,
                    6);
                row(
                    "CMM-jvp",
                    [&] { cu::centroidal_momentum_jvp(model, batch, h.data, dh.data, false); },
                    dh.data, 6);
                row(
                    "CMM-vjp",
                    [&] { cu::centroidal_momentum_vjp(model, batch, f.data, h.data, false); },
                    q_bar, nv);
                row(
                    "CMM-rate",
                    [&] {
                        cu::centroidal_momentum_time_variation(
                            model, batch, h.data, dh.data, false);
                    },
                    dh.data, 6);
                row(
                    "CMM-rate-jvp",
                    [&] {
                        cu::centroidal_momentum_time_variation_jvp(
                            model, batch, h.data, dh.data, false);
                    },
                    dh.data, 6);
                row(
                    "CMM-rate-vjp",
                    [&] {
                        cu::centroidal_momentum_time_variation_vjp(
                            model, batch, f.data, h.data, false);
                    },
                    q_bar, nv);
                row(
                    "AG",
                    [&] {
                        cu::centroidal_map_columns(model, batch, A.data, static_cast<T*>(nullptr),
                            static_cast<T*>(nullptr), false);
                    },
                    A.data, nv * 6);
                row(
                    "AG-tmv",
                    [&] { cu::centroidal_map_transpose_matvec(model, batch, f.data, false); }, tau,
                    nv);
                row(
                    "AG-tmv-jvp",
                    [&] {
                        cu::centroidal_map_transpose_matvec_jvp(
                            model, batch, f.data, df.data, false);
                    },
                    tangent, nv);
                row(
                    "AG-tmv-vjp",
                    [&] {
                        cu::centroidal_map_transpose_matvec_vjp(
                            model, batch, f.data, h.data, false);
                    },
                    q_bar, nv);
                row(
                    "dAG",
                    [&] {
                        cu::centroidal_map_columns(model, batch, static_cast<T*>(nullptr), dA.data,
                            static_cast<T*>(nullptr), false);
                    },
                    dA.data, nv * 6);
                row(
                    "AG-vjp", [&] { cu::centroidal_map_vjp(model, batch, map_bar.data, false); },
                    q_bar, nv);
                row(
                    "dAG-jvp",
                    [&] {
                        cu::centroidal_map_time_variation_jvp(
                            model, batch, dA.data, dA2.data, false);
                    },
                    dA2.data, nv * 6);
                row(
                    "dAG-vjp",
                    [&] {
                        cu::centroidal_map_time_variation_vjp(model, batch, map_bar.data, false);
                    },
                    q_bar, nv);
                row(
                    "dAG-mv",
                    [&] { cu::centroidal_map_time_variation_matvec(model, batch, h.data, false); },
                    h.data, 6);
                row(
                    "dAG-tmv",
                    [&] {
                        cu::centroidal_map_time_variation_transpose_matvec(
                            model, batch, f.data, false);
                    },
                    tau, nv);
                row(
                    "dAG-mv-jvp",
                    [&] {
                        cu::centroidal_map_time_variation_matvec_jvp(
                            model, batch, h.data, dh.data, false);
                    },
                    dh.data, 6);
                row(
                    "dAG-mv-vjp",
                    [&] {
                        cu::centroidal_map_time_variation_matvec_vjp(
                            model, batch, f.data, h.data, false);
                    },
                    q_bar, nv);
                row(
                    "dAG-tmv-jvp",
                    [&] {
                        cu::centroidal_map_time_variation_transpose_matvec_jvp(
                            model, batch, f.data, df.data, false);
                    },
                    tangent, nv);
                row(
                    "dAG-tmv-vjp",
                    [&] {
                        cu::centroidal_map_time_variation_transpose_matvec_vjp(
                            model, batch, f.data, h.data, false);
                    },
                    q_bar, nv);
                row(
                    "Centroidal-deriv",
                    [&] {
                        cu::centroidal_dynamics_derivatives(
                            model, batch, dA.data, dA2.data, dA3.data, A.data, false);
                    },
                    dA2.data, nv * 6);
            });
    }

} // namespace articulus::benchmarks
