// simulation: the multi-step rollouts of host/simulation.cpp on the device. "compute"
// resets the rollout on the device; "end-to-end" re-uploads the initial state from the host.

#include "common.cuh"
#include "families.cuh"

#include "../support/contact.hpp"
#include "../support/simulation.hpp"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace articulus::benchmarks
{
    namespace
    {

        // --- Multi-step simulation rollout -------------------------------------
        //
        // cuda::rnea/cuda::aba only operate on a Batch's own resident v/a buffers
        // (there is no raw-pointer overload like the scalar/SIMD backends have),
        // so the zero-velocity/zero-acceleration RNEA call used for gravity
        // compensation (see support/simulation.hpp) has to zero the batch's
        // real v/a, call cuda::rnea, then restore the real v before cuda::aba.
        // Both kernels below are elementwise over the flat, DOF-major,
        // environment-fastest nv*batch_size arrays (BatchState's own layout), so
        // one thread per element is enough; no per-robot tree traversal is
        // needed for either.

        template <class T>
        __global__ void simulation_euler_velocity_kernel(int count, T dt, const T* a, T* v)
        {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index < count) {
                v[index] += dt * a[index];
            }
        }

        // Only valid when nq == nv per coordinate (see support/simulation.hpp):
        // `initial_q`, `q`, `v`, `tau` all share the same nv*batch_size layout.
        template <class T>
        __global__ void simulation_pid_sine_kernel(int count, T amplitude, T omega, T time, T kp,
            T kd, T limit, const T* initial_q, const T* q, const T* v, T* tau)
        {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= count) {
                return;
            }
            const T desired_q = initial_q[index] + amplitude * sin(omega * time);
            const T desired_v = amplitude * omega * cos(omega * time);
            T correction = kp * (desired_q - q[index]) + kd * (desired_v - v[index]);
            correction = correction < -limit ? -limit : (correction > limit ? limit : correction);
            tau[index] += correction;
        }

        constexpr int simulation_block_size = 128;

        int simulation_blocks_for(int count, int block_size)
        {
            return (count + block_size - 1) / block_size;
        }

        template <class T>
        void run_cuda_simulation_model(const Options& options, const SimulationScenario& scenario,
            const articulus::Model<double>& host_model_double, const std::vector<double>& initial_q,
            const std::vector<articulus::SpatialForce<double>>& external_forces)
        {
            const articulus::Model<T> host_model = host_model_double.template cast<T>();
            articulus::cuda::DeviceModel<T> device_model(host_model);
            articulus::cuda::Batch<T> batch(device_model, options.robots, launch_config(options));
            apply_parameter_mode(options, host_model, options.robots, batch);

            const std::size_t nq = static_cast<std::size_t>(host_model.nq());
            const std::size_t nv = static_cast<std::size_t>(host_model.nv());
            const std::size_t robots = static_cast<std::size_t>(options.robots);

            articulus::BatchState<T> source(host_model, options.robots);
            for (int robot = 0; robot < options.robots; ++robot) {
                for (std::size_t c = 0; c < nq; ++c) {
                    source.q_of(robot)[static_cast<int>(c)] = static_cast<T>(initial_q[c]);
                }
                for (std::size_t c = 0; c < nv; ++c) {
                    source.v_of(robot)[static_cast<int>(c)] = T(0);
                }
            }
            batch.upload_state(source);

            if (!external_forces.empty()) {
                std::vector<T> replicated(
                    static_cast<std::size_t>(6) * host_model.num_bodies() * robots);
                // Robot-major: robot r's wrench of body b at (r * bodies + b) * 6, torque first.
                const std::size_t bodies = static_cast<std::size_t>(host_model.num_bodies());
                for (int robot = 0; robot < options.robots; ++robot) {
                    for (std::size_t body = 0; body < bodies; ++body) {
                        const auto& force = external_forces[body];
                        T* wrench = replicated.data()
                            + (static_cast<std::size_t>(robot) * bodies + body) * 6;
                        wrench[0] = T(force.torque.x);
                        wrench[1] = T(force.torque.y);
                        wrench[2] = T(force.torque.z);
                        wrench[3] = T(force.force.x);
                        wrench[4] = T(force.force.y);
                        wrench[5] = T(force.force.z);
                    }
                }
                batch.upload_external_forces(replicated);
            }

            // Device-resident copies of the initial state and reference
            // configuration, so a "compute" reset never leaves the device (an
            // "end-to-end" reset instead re-uploads from the host every time,
            // like the other rows in this file).
            std::vector<T> initial_q_flat(nq * robots);
            for (int robot = 0; robot < options.robots; ++robot) {
                for (std::size_t c = 0; c < nq; ++c) {
                    initial_q_flat[static_cast<std::size_t>(robot) * nq + c]
                        = static_cast<T>(initial_q[c]);
                }
            }
            T* initial_q_device = articulus::cuda::detail::allocate<T>(nq * robots);
            articulus::cuda::detail::copy_to_device(
                initial_q_device, initial_q_flat.data(), nq * robots);
            T* initial_state_q_device = articulus::cuda::detail::allocate<T>(nq * robots);
            T* initial_state_v_device = articulus::cuda::detail::allocate<T>(nv * robots);
            articulus::cuda::detail::check(cudaMemcpy(initial_state_q_device, batch.q_data(),
                                               nq * robots * sizeof(T), cudaMemcpyDeviceToDevice),
                "simulation initial q snapshot");
            articulus::cuda::detail::check(cudaMemcpy(initial_state_v_device, batch.v_data(),
                                               nv * robots * sizeof(T), cudaMemcpyDeviceToDevice),
                "simulation initial v snapshot");
            T* saved_v_device = articulus::cuda::detail::allocate<T>(nv * robots);

            const int nv_count = static_cast<int>(nv * robots);
            const int blocks = simulation_blocks_for(nv_count, simulation_block_size);
            const T amplitude = T(pid_amplitude);
            const T omega = T(2.0 * simulation_pi * pid_frequency);
            const T kp = T(pid_kp);
            const T kd = T(pid_kd);
            const T limit = T(pid_correction_limit);
            const T dt = T(simulation_timestep);
            double time_value = 0.0;

            // Every device call here (including the memcpy/memset) is issued on
            // the default stream, so they execute in issue order without an
            // explicit host-side sync between them -- using the blocking
            // cudaMemcpy/cudaMemset instead of their Async counterparts would
            // force a CPU/GPU synchronization point on *every* step of every
            // rollout and turn this into a host-launch-overhead benchmark
            // instead of a device-throughput one.
            const auto step_once = [&] {
                articulus::cuda::detail::check(
                    cudaMemcpyAsync(saved_v_device, batch.v_data(), nv * robots * sizeof(T),
                        cudaMemcpyDeviceToDevice, nullptr),
                    "simulation save v");
                articulus::cuda::detail::check(
                    cudaMemsetAsync(batch.v_data(), 0, nv * robots * sizeof(T), nullptr),
                    "simulation zero v");
                articulus::cuda::detail::check(
                    cudaMemsetAsync(batch.a_data(), 0, nv * robots * sizeof(T), nullptr),
                    "simulation zero a");
                batch.invalidate_body_state();
                articulus::cuda::rnea(device_model, batch);
                if (scenario.control == SimulationControl::FixedPidSine) {
                    simulation_pid_sine_kernel<T><<<blocks, simulation_block_size>>>(nv_count,
                        amplitude, omega, T(time_value), kp, kd, limit, initial_q_device,
                        batch.q_data(), saved_v_device, batch.tau_data());
                }
                articulus::cuda::detail::check(
                    cudaMemcpyAsync(batch.v_data(), saved_v_device, nv * robots * sizeof(T),
                        cudaMemcpyDeviceToDevice, nullptr),
                    "simulation restore v");
                batch.invalidate_body_state();
                articulus::cuda::aba(device_model, batch);
                simulation_euler_velocity_kernel<T><<<blocks, simulation_block_size>>>(
                    nv_count, dt, batch.a_data(), batch.v_data());
                articulus::cuda::integrate(device_model, batch, dt);
                time_value += simulation_timestep;
            };

            const auto reset_compute = [&] {
                articulus::cuda::detail::check(
                    cudaMemcpyAsync(batch.q_data(), initial_state_q_device, nq * robots * sizeof(T),
                        cudaMemcpyDeviceToDevice, nullptr),
                    "simulation reset q (device)");
                articulus::cuda::detail::check(
                    cudaMemcpyAsync(batch.v_data(), initial_state_v_device, nv * robots * sizeof(T),
                        cudaMemcpyDeviceToDevice, nullptr),
                    "simulation reset v (device)");
                batch.invalidate_body_state();
                time_value = 0.0;
            };
            const auto reset_end_to_end = [&] {
                batch.upload_state(source);
                time_value = 0.0;
            };
            const auto rollout = [&] {
                for (int step = 0; step < options.simulation_steps; ++step) {
                    step_once();
                }
            };

            const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
            articulus::BatchState<T> destination(host_model, options.robots);
            const auto checksum_now = [&] {
                batch.download_state(destination);
                return checksum_all_dof(
                    destination.a, destination.v, destination.tau, options.robots);
            };
            // Times are per step, like the host rows.
            const auto print_rollout
                = [&](const char* mode, double ns_per_rollout, double checksum) {
                      report().row(cuda_backend<T>(), options.robots, mode, algorithm,
                          ns_per_rollout / options.simulation_steps, checksum);
                  };

            const double compute_ns = time_cuda(options, [&] {
                reset_compute();
                rollout();
            });
            print_rollout("compute", compute_ns, checksum_now());

            const double end_to_end_ns = time_end_to_end(options, [&] {
                reset_end_to_end();
                rollout();
            });
            print_rollout("end-to-end", end_to_end_ns, checksum_now());

            cudaFree(initial_q_device);
            cudaFree(initial_state_q_device);
            cudaFree(initial_state_v_device);
            cudaFree(saved_v_device);
        }

    } // namespace

    void run_cuda_simulation(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for (const auto& scenario : selected_scenarios(options.simulation_scenario)) {
                for (const ModelSpec& spec : selected_models(options, true)) {
                    if (spec.floating) {
                        continue;
                    }
                    auto host_model = load_model(spec, options, scenario.free_floating_base);
                    std::vector<std::string> force_frames;
                    if (uses_floating_balance(scenario)) {
                        for (const std::string_view link :
                            external_force_frames(robot_name(spec))) {
                            force_frames.push_back(
                                ensure_articulus_force_frame(host_model, robot_name(spec), link));
                        }
                    }
                    for (const std::string_view pose :
                        simulation_poses(options.pose, robot_name(spec) == "go2")) {
                        BatchState<double> source(host_model, 1);
                        fill_state(host_model, source, pose);
                        std::vector<double> initial_q(static_cast<std::size_t>(host_model.nq()));
                        for (int c = 0; c < host_model.nq(); ++c) {
                            initial_q[static_cast<std::size_t>(c)] = source.q_of(0)[c];
                        }
                        std::vector<SpatialForce<double>> external_forces;
                        if (uses_floating_balance(scenario)) {
                            // Panda has a single contact frame: start directly at the
                            // full-wrench fallback (same heuristic as the host rows).
                            const auto wrenches = solve_static_contact_wrenches(host_model,
                                initial_q.data(), force_frames, robot_name(spec) == "panda");
                            external_forces
                                = combine_frame_external_forces(host_model, force_frames, wrenches);
                        }
                        std::ostringstream details;
                        details << model_details(host_model) << "; semi-implicit Euler, "
                                << options.simulation_steps << " steps of " << simulation_timestep
                                << " s; " << scenario.description;
                        report().begin_section({ std::string(spec.name), std::string(spec.label),
                            std::string(pose), { }, std::string(scenario.name), details.str(),
                            spec.mimic, spec.pinocchio });
                        if (report().wants("SE-Euler-" + std::string(scenario.name))) {
                            run_cuda_simulation_model<T>(
                                options, scenario, host_model, initial_q, external_forces);
                        }
                    }
                }
            }
        });
    }

} // namespace articulus::benchmarks
