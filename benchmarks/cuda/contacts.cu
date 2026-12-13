// contacts: the rows of host/contacts.cpp on the device, with the set and its forces as batch
// state. Device arrays hold the contact functions' and the constrained dynamics' outputs.

#include "common.cuh"
#include "families.cuh"

#include <cuda_runtime_api.h>

#include <algorithm>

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

        // fill's values of `entries` for every robot, robot-major: robot 0 gets what the
        // CPU rows use, so the rows of every backend compute the same quantity.
        template <class T> std::vector<T> fill(std::size_t entries, std::size_t robots)
        {
            const std::vector<T> one = fill<T>(entries);
            std::vector<T> values(entries * robots);
            for (std::size_t robot = 0; robot < robots; ++robot) {
                std::copy(one.begin(), one.end(), values.begin() + robot * entries);
            }
            return values;
        }

    } // namespace

    void run_cuda_contacts(const Options& options)
    {
        for_each_cuda_case(options,
            [&](auto tag, const ModelSpec& spec, const Model<double>& base,
                const KinematicsTargets&, std::string_view pose) {
                using T = typename decltype(tag)::type;
                namespace cu = articulus::cuda;
                Model<double> with_contacts = base;
                const std::vector<Contact> contacts = add_benchmark_contacts(spec, with_contacts);
                DeviceSetup<T> setup(options, with_contacts, pose);
                auto& model = setup.device_model;
                auto& batch = setup.batch;
                const auto& state = setup.state;
                const ContactSet<T> set(setup.model, contacts);
                const std::size_t robots = static_cast<std::size_t>(setup.robots);
                const std::size_t nv = setup.nv;
                const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
                batch.upload_contacts(set);
                batch.upload_contact_forces(fill<T>(dim, robots));
                batch.upload_contact_force_tangent(fill<T>(dim, robots));
                batch.upload_dq(fill<T>(nv, robots));
                batch.upload_dv(fill<T>(nv, robots));
                batch.upload_da(fill<T>(nv, robots));
                batch.upload_dtau(fill<T>(nv, robots));
                batch.upload_tau_bar(fill<T>(nv, robots));
                batch.upload_a_bar(fill<T>(nv, robots));
                DeviceVector<T> y(nv * robots), dy(nv * robots), r(dim * robots), dr(dim * robots),
                    Jc(dim * nv * robots), y_bar(fill<T>(nv, robots)), r_bar(fill<T>(dim, robots));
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
                                  // The RNEA rows write the batch's torques: the others read them.
                                  batch.upload_state(state);
                                  batch.upload_tau(state);
                                  compute();
                                  fetch(out, entries);
                              },
                              [&, out, entries] {
                                  fetch(out, entries);
                                  return setup.robot0(host, entries);
                              });
                      };
                T* q_bar = batch.rnea_vjp_q_bar_device();

                row("RNEA-contacts", [&] { cu::rnea(model, batch); }, batch.tau_data(), nv);
                row(
                    "RNEA-contacts-jvp", [&] { cu::rnea_jvp(model, batch); },
                    batch.rnea_jvp_dtau_device(), nv);
                row("RNEA-contacts-vjp", [&] { cu::rnea_vjp(model, batch); }, q_bar, nv);
                row(
                    "RNEA-contacts-deriv", [&] { cu::rnea_derivatives(model, batch); },
                    batch.dtau_dq_device(), nv * nv);
                row("ABA-contacts", [&] { cu::aba(model, batch); }, batch.a_data(), nv);
                row(
                    "ABA-contacts-jvp", [&] { cu::aba_jvp(model, batch); },
                    batch.aba_jvp_da_device(), nv);
                row(
                    "ABA-contacts-vjp", [&] { cu::aba_vjp(model, batch); },
                    batch.aba_vjp_q_bar_device(), nv);
                row("Jc", [&] { cu::contact_jacobian(model, batch, Jc.data); }, Jc.data, dim * nv);
                row(
                    "JcT", [&] { cu::contact_jacobian_transpose_matvec(model, batch, y.data); },
                    y.data, nv);
                row(
                    "JcT-jvp",
                    [&] {
                        cu::contact_jacobian_transpose_matvec_jvp(model, batch, y.data, dy.data);
                    },
                    dy.data, nv);
                row(
                    "JcT-vjp",
                    [&] {
                        cu::contact_jacobian_transpose_matvec_vjp(model, batch, y_bar.data, y.data);
                    },
                    q_bar, nv);
                row(
                    "Contact-acc", [&] { cu::contact_acceleration(model, batch, r.data); }, r.data,
                    dim);
                row(
                    "Contact-acc-jvp",
                    [&] { cu::contact_acceleration_jvp(model, batch, r.data, dr.data); }, dr.data,
                    dim);
                row(
                    "Contact-acc-vjp",
                    [&] { cu::contact_acceleration_vjp(model, batch, r_bar.data, r.data); }, q_bar,
                    nv);

                // The constrained dynamics, on the batch's torques; they ignore its contact forces.
                const ConstraintSettings<T> recursive { };
                ConstraintSettings<T> direct { };
                direct.solver = ConstraintSolver::Direct;
                DeviceVector<T> a(nv * robots), lambda(dim * robots), dlambda(dim * robots),
                    v_bar(nv * robots), tau_bar(nv * robots), Dq(nv * nv * robots),
                    Dv(nv * nv * robots), Dtau(nv * nv * robots), Ldq(dim * nv * robots),
                    Ldv(dim * nv * robots), Ldtau(dim * nv * robots), G(dim * dim * robots);
                row(
                    "Constrained-ABA",
                    [&] { cu::constrained_aba(model, batch, recursive, a.data, lambda.data); },
                    lambda.data, dim);
                row(
                    "Constrained-ABA-direct",
                    [&] { cu::constrained_aba(model, batch, direct, a.data, lambda.data); },
                    lambda.data, dim);
                // A simulation loop's steady state: every call starts from the same guess, the
                // converged forces of a cold solve, copied in untimed (on the same stream) so that
                // every call does the same work.
                ConstraintSettings<T> warm { };
                warm.warm_start = true;
                DeviceVector<T> lambda_guess(dim * robots), lambda_warm(dim * robots);
                cu::constrained_aba(model, batch, recursive, a.data, lambda_guess.data);
                const auto reset_guess = [&] {
                    articulus::cuda::detail::check(
                        cudaMemcpyAsync(lambda_warm.data, lambda_guess.data,
                            dim * robots * sizeof(T), cudaMemcpyDeviceToDevice, nullptr),
                        "benchmark warm-start guess");
                };
                const auto warm_solve
                    = [&] { cu::constrained_aba(model, batch, warm, a.data, lambda_warm.data); };
                cuda_rows_prepared<T>(
                    options, "Constrained-ABA-warm", reset_guess, warm_solve,
                    [&] {
                        batch.upload_state(state);
                        batch.upload_tau(state);
                        warm_solve();
                        fetch(lambda_warm.data, dim);
                    },
                    [&] {
                        fetch(lambda_warm.data, dim);
                        return setup.robot0(host, dim);
                    });
                row(
                    "Constrained-ABA-jvp",
                    [&] {
                        cu::constrained_aba_jvp(
                            model, batch, recursive, a.data, lambda.data, dy.data, dlambda.data);
                    },
                    dy.data, nv);
                row(
                    "Constrained-ABA-vjp",
                    [&] {
                        cu::constrained_aba_vjp(model, batch, recursive, y_bar.data, r_bar.data,
                            a.data, lambda.data, y.data, v_bar.data, tau_bar.data);
                    },
                    y.data, nv);
                row(
                    "Constrained-ABA-deriv",
                    [&] {
                        cu::constrained_aba_derivatives(model, batch, recursive, a.data,
                            lambda.data, Dq.data, Dv.data, Dtau.data, Ldq.data, Ldv.data,
                            Ldtau.data);
                    },
                    Dq.data, nv * nv);
                row(
                    "Constrained-deriv-direct",
                    [&] {
                        cu::constrained_aba_derivatives(model, batch, direct, a.data, lambda.data,
                            Dq.data, Dv.data, Dtau.data, Ldq.data, Ldv.data, Ldtau.data);
                    },
                    Dq.data, nv * nv);
                row(
                    "Impulse",
                    [&] {
                        cu::impulse_dynamics(model, batch, T(0), recursive, a.data, lambda.data);
                    },
                    lambda.data, dim);
                row("Delassus", [&] { cu::delassus(model, batch, G.data); }, G.data, dim * dim);
                row(
                    "Impulse-deriv-direct",
                    [&] {
                        cu::impulse_dynamics_derivatives(model, batch, T(0), direct, a.data,
                            lambda.data, Dq.data, Dv.data, Ldq.data, Ldv.data);
                    },
                    Dv.data, nv * nv);
            });
    }

} // namespace articulus::benchmarks
