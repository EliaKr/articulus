// simulation: multi-step semi-implicit Euler rollouts (RNEA for the control, ABA, integrate)
// of every scenario in support/simulation.hpp, one robot (CPU), every robot in a loop
// (CPU-loop) and batched (SIMD), plus Pinocchio. Times are per step.

#include "families.hpp"

#include "../support/contact.hpp"
#include "../support/models.hpp"
#include "../support/pinocchio.hpp"
#include "../support/simulation.hpp"
#include "../support/state.hpp"

#include <articulus/simd.hpp>

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/spatial.hpp>

#include <Eigen/QR>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace articulus::benchmarks
{
    namespace
    {

        constexpr double timestep = simulation_timestep;
        constexpr double pi = simulation_pi;

        template <class T> struct ArticulusSimulationState
        {
            std::vector<T> initial_q;
            std::vector<T> initial_v;
            std::vector<T> q;
            std::vector<T> v;
            std::vector<T> tau;
            std::vector<T> acceleration;
            std::vector<T> next_v;
            std::vector<T> next_q;
            std::vector<articulus::SpatialForce<T>> external_forces;
            std::vector<T> zero_velocity;
            std::vector<T> zero_acceleration;
            std::vector<T> desired_q;
            std::vector<T> desired_v;
            T time { 0 };
        };

        template <class T>
        ArticulusSimulationState<T> make_articulus_state_from_q(const articulus::Model<T>& model,
            const std::vector<T>& initial_q,
            const std::vector<articulus::SpatialForce<T>>& external_forces)
        {
            ArticulusSimulationState<T> state;
            state.initial_q = initial_q;
            state.initial_v.assign(static_cast<std::size_t>(model.nv()), T(0));
            state.q = state.initial_q;
            state.v = state.initial_v;
            state.tau.assign(static_cast<std::size_t>(model.nv()), T(0));
            state.acceleration.assign(static_cast<std::size_t>(model.nv()), T(0));
            state.next_v.assign(static_cast<std::size_t>(model.nv()), T(0));
            state.next_q.assign(static_cast<std::size_t>(model.nq()), T(0));
            state.external_forces = external_forces;
            state.zero_velocity.assign(static_cast<std::size_t>(model.nv()), T(0));
            state.zero_acceleration.assign(static_cast<std::size_t>(model.nv()), T(0));
            state.desired_q = state.initial_q;
            state.desired_v.assign(static_cast<std::size_t>(model.nv()), T(0));
            return state;
        }

        template <class T> void reset(ArticulusSimulationState<T>& state)
        {
            state.q = state.initial_q;
            state.v = state.initial_v;
            state.time = 0.0;
        }

        template <class T>
        void update_articulus_control(const articulus::Model<T>& model,
            articulus::Workspace<T>& workspace, const SimulationScenario& scenario,
            ArticulusSimulationState<T>& state)
        {
            if (scenario.control == SimulationControl::FixedPidSine) {
                const T omega = T(2.0 * pi * pid_frequency);
                for (std::size_t coordinate = 0; coordinate < state.desired_q.size();
                    ++coordinate) {
                    state.desired_q[coordinate] = state.initial_q[coordinate]
                        + T(pid_amplitude) * std::sin(omega * state.time);
                }
                for (std::size_t coordinate = 0; coordinate < state.desired_v.size();
                    ++coordinate) {
                    state.desired_v[coordinate]
                        = T(pid_amplitude) * omega * std::cos(omega * state.time);
                }
                articulus::rnea(model, workspace, state.q.data(), state.zero_velocity.data(),
                    state.zero_acceleration.data(),
                    state.external_forces.empty() ? nullptr : state.external_forces.data(),
                    state.tau.data());
                for (std::size_t coordinate = 0; coordinate < state.tau.size(); ++coordinate) {
                    const T correction
                        = std::clamp(T(pid_kp) * (state.desired_q[coordinate] - state.q[coordinate])
                                + T(pid_kd) * (state.desired_v[coordinate] - state.v[coordinate]),
                            T(-pid_correction_limit), T(pid_correction_limit));
                    state.tau[coordinate] += correction;
                }
            } else {
                articulus::rnea(model, workspace, state.q.data(), state.zero_velocity.data(),
                    state.zero_acceleration.data(),
                    state.external_forces.empty() ? nullptr : state.external_forces.data(),
                    state.tau.data());
            }
        }

        template <class T>
        void advance_articulus(const articulus::Model<T>& model, articulus::Workspace<T>& workspace,
            const SimulationScenario& scenario, ArticulusSimulationState<T>& state)
        {
            update_articulus_control(model, workspace, scenario, state);
            articulus::aba(model, workspace, state.q.data(), state.v.data(), state.tau.data(),
                state.external_forces.empty() ? nullptr : state.external_forces.data(),
                state.acceleration.data());
            for (std::size_t coordinate = 0; coordinate < state.v.size(); ++coordinate) {
                state.next_v[coordinate]
                    = state.v[coordinate] + T(timestep) * state.acceleration[coordinate];
            }
            articulus::integrate(
                model, state.q.data(), state.next_v.data(), T(timestep), state.next_q.data());
            state.q.swap(state.next_q);
            state.v.swap(state.next_v);
            state.time += T(timestep);
        }

        // Runs the rollout `warmup` times untimed, then `iterations` times timed
        // (each preceded by an untimed reset, so the measured cost is the
        // rollout itself, not the cost of restoring its initial state), and
        // returns nanoseconds per step. The checksum is deliberately not
        // computed in here: every backend instead reads it once, after this
        // returns, from whatever state the *last* timed rollout left behind.
        // Summing a checksum contribution on every one of the `steps * iterations`
        // calls inside the timed region would both perturb the measurement (it's
        // pure bookkeeping, not part of what a real control loop does every
        // step) and only be able to test each step's output in isolation; a
        // single final-state checksum instead reflects whether the whole chain
        // of `steps` accumulated floating-point operations landed in the same
        // place across backends, which is a stricter test.
        template <class Reset, class Step>
        double time_rollout(Reset&& reset_state, Step&& step, int warmup, int iterations, int steps)
        {
            for (int iteration = 0; iteration < warmup; ++iteration) {
                reset_state();
                for (int step_index = 0; step_index < steps; ++step_index) {
                    step();
                }
            }

            double elapsed = 0.0;
            for (int iteration = 0; iteration < iterations; ++iteration) {
                reset_state();
                const auto start = std::chrono::steady_clock::now();
                for (int step_index = 0; step_index < steps; ++step_index) {
                    step();
                }
                elapsed += std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                               .count();
            }
            return elapsed * 1e9 / iterations / steps;
        }

        template <class T>
        double benchmark_articulus(const Options& options, const SimulationScenario& scenario,
            const articulus::Model<T>& model, ArticulusSimulationState<T>& state)
        {
            articulus::Workspace<T> workspace(model);
            const double time = time_rollout([&] { reset(state); },
                [&] { advance_articulus(model, workspace, scenario, state); },
                options.simulation_warmup, options.simulation_iterations, options.simulation_steps);
            // state.v (not state.next_v) holds the final velocity: the last
            // advance_articulus() call already swapped it in.
            const double checksum = checksum_all_dof(state.acceleration, state.v, state.tau, 1);
            const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
            report().row("CPU", 1, "rollout", algorithm, time, checksum);
            return checksum;
        }

        template <class T>
        void benchmark_cpu_loop(const Options& options, const SimulationScenario& scenario,
            const articulus::Model<T>& model, const std::vector<T>& initial_q,
            const std::vector<articulus::SpatialForce<T>>& external_forces)
        {
            articulus::Workspace<T> workspace(model);
            std::vector<ArticulusSimulationState<T>> states;
            states.reserve(static_cast<std::size_t>(options.robots));
            for (int robot = 0; robot < options.robots; ++robot) {
                states.push_back(make_articulus_state_from_q(model, initial_q, external_forces));
            }

            const double time = time_rollout(
                [&] {
                    for (auto& state : states) {
                        reset(state);
                    }
                },
                [&] {
                    for (auto& state : states) {
                        advance_articulus(model, workspace, scenario, state);
                    }
                },
                options.simulation_warmup, options.simulation_iterations, options.simulation_steps);
            // Robot 0, like every other row.
            const auto& first = states.front();
            const double checksum = checksum_all_dof(first.acceleration, first.v, first.tau, 1);
            const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
            report().row("CPU-loop", options.robots, "rollout", algorithm, time, checksum);
        }

        template <class T, int Width>
        double benchmark_simd(const Options& options, const SimulationScenario& scenario,
            const articulus::Model<T>& model, const std::vector<T>& initial_q,
            const std::vector<articulus::SpatialForce<T>>& external_forces)
        {
            const int batch_size = options.robots;
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t stride = static_cast<std::size_t>(batch_size);
            articulus::simd::Workspace<T, Width> workspace(model, batch_size, options.threads);
            apply_parameter_mode(options, model, batch_size, workspace);

            std::vector<T> q(nq * stride);
            std::vector<T> v(nv * stride, T(0));
            std::vector<T> tau(nv * stride);
            std::vector<T> acceleration(nv * stride);
            std::vector<T> next_v(nv * stride);
            std::vector<T> next_q(nq * stride);
            const std::vector<T> zero_v(nv * stride, T(0));
            const std::vector<T> zero_a(nv * stride, T(0));
            std::vector<T> desired_q(nv * stride);
            std::vector<T> desired_v(nv * stride, T(0));

            for (int robot = 0; robot < batch_size; ++robot) {
                for (std::size_t coordinate = 0; coordinate < nq; ++coordinate) {
                    q[coordinate * stride + static_cast<std::size_t>(robot)]
                        = initial_q[coordinate];
                }
            }
            const std::vector<T> initial_q_batch = q;

            std::vector<T> replicated_forces;
            const T* forces_ptr = nullptr;
            if (!external_forces.empty()) {
                replicated_forces.resize(static_cast<std::size_t>(6) * model.num_bodies() * stride);
                for (int body = 0; body < model.num_bodies(); ++body) {
                    const auto& force = external_forces[static_cast<std::size_t>(body)];
                    const std::size_t body_offset = static_cast<std::size_t>(body) * 6 * stride;
                    for (int robot = 0; robot < batch_size; ++robot) {
                        const std::size_t robot_offset = static_cast<std::size_t>(robot);
                        replicated_forces[body_offset + 0 * stride + robot_offset] = force.torque.x;
                        replicated_forces[body_offset + 1 * stride + robot_offset] = force.torque.y;
                        replicated_forces[body_offset + 2 * stride + robot_offset] = force.torque.z;
                        replicated_forces[body_offset + 3 * stride + robot_offset] = force.force.x;
                        replicated_forces[body_offset + 4 * stride + robot_offset] = force.force.y;
                        replicated_forces[body_offset + 5 * stride + robot_offset] = force.force.z;
                    }
                }
                forces_ptr = replicated_forces.data();
            }

            double time_value = 0.0;
            const auto reset_state = [&] {
                q = initial_q_batch;
                std::fill(v.begin(), v.end(), T(0));
                time_value = 0.0;
            };

            const auto step = [&] {
                if (scenario.control == SimulationControl::FixedPidSine) {
                    // Only valid when nq == nv per coordinate, which holds here
                    // because fixed-pid-sine only ever runs on fixed-base,
                    // revolute/prismatic-only models (see benchmark_simulation.hpp).
                    const T omega = T(2.0 * pi * pid_frequency);
                    const T sine = T(std::sin(omega * time_value));
                    const T cosine = T(std::cos(omega * time_value));
                    for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                        const T dq = initial_q_batch[coordinate * stride] + T(pid_amplitude) * sine;
                        const T dv = T(pid_amplitude) * omega * cosine;
                        for (int robot = 0; robot < batch_size; ++robot) {
                            desired_q[coordinate * stride + static_cast<std::size_t>(robot)] = dq;
                            desired_v[coordinate * stride + static_cast<std::size_t>(robot)] = dv;
                        }
                    }
                    articulus::simd::rnea<T, Width>(model, workspace, q.data(), zero_v.data(),
                        zero_a.data(), forces_ptr, tau.data());
                    for (std::size_t i = 0; i < nv * stride; ++i) {
                        const T correction = std::clamp(
                            T(pid_kp) * (desired_q[i] - q[i]) + T(pid_kd) * (desired_v[i] - v[i]),
                            T(-pid_correction_limit), T(pid_correction_limit));
                        tau[i] += correction;
                    }
                } else {
                    articulus::simd::rnea<T, Width>(model, workspace, q.data(), zero_v.data(),
                        zero_a.data(), forces_ptr, tau.data());
                }
                articulus::simd::aba<T, Width>(model, workspace, q.data(), v.data(), tau.data(),
                    forces_ptr, acceleration.data());
                for (std::size_t i = 0; i < nv * stride; ++i) {
                    next_v[i] = v[i] + T(timestep) * acceleration[i];
                }
                articulus::simd::integrate<T, Width>(
                    model, workspace, q.data(), next_v.data(), T(timestep), next_q.data());
                q.swap(next_q);
                v.swap(next_v);
                time_value += timestep;
            };

            const double time = time_rollout(reset_state, step, options.simulation_warmup,
                options.simulation_iterations, options.simulation_steps);
            // Environment 0 is a replica of the same single-robot scenario the
            // scalar/CPU-loop/Pinocchio rows use, so its final-state checksum is
            // directly comparable to theirs (not just to itself).
            const double checksum = checksum_all_dof(acceleration, v, tau, batch_size, 0);
            const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
            report().row("SIMD", options.robots, "rollout", algorithm, time, checksum);
            return checksum;
        }

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
        void advance_pinocchio(const pinocchio::Model& model, pinocchio::Data& data,
            Eigen::VectorXd& q, Eigen::VectorXd& v, const Eigen::VectorXd& tau,
            Eigen::VectorXd& acceleration, Eigen::VectorXd& next_v, Eigen::VectorXd& next_q,
            const std::vector<pinocchio::Force>* external_forces)
        {
            if (external_forces == nullptr) {
                acceleration = pinocchio::aba(model, data, q, v, tau);
            } else {
                acceleration = pinocchio::aba(model, data, q, v, tau, *external_forces);
            }
            next_v.noalias() = v + timestep * acceleration;
            pinocchio::integrate(model, q, timestep * next_v, next_q);
            q.swap(next_q);
            v.swap(next_v);
        }

        pinocchio::Force make_pinocchio_force(const FrameWrench& wrench)
        {
            const Eigen::Vector3d force(wrench[0], wrench[1], wrench[2]);
            const Eigen::Vector3d torque(wrench[3], wrench[4], wrench[5]);
            return { force, torque };
        }

        std::vector<pinocchio::Force> make_pinocchio_external_forces(const pinocchio::Model& model,
            const std::vector<std::string_view>& force_frames,
            const std::vector<FrameWrench>& frame_wrenches)
        {
            if (force_frames.empty()) {
                return { };
            }
            std::vector<pinocchio::Force> external_forces(
                static_cast<std::size_t>(model.njoints), pinocchio::Force::Zero());
            if (force_frames.size() != frame_wrenches.size()) {
                throw std::runtime_error("External-force frame/wrench count mismatch");
            }
            for (std::size_t index = 0; index < force_frames.size(); ++index) {
                const std::string_view force_frame = force_frames[index];
                const auto frame_id = model.getFrameId(std::string(force_frame));
                if (frame_id >= model.nframes) {
                    throw std::runtime_error(
                        "Pinocchio external-force frame not found: " + std::string(force_frame));
                }
                const auto& frame = model.frames[frame_id];
                external_forces[frame.parentJoint]
                    += frame.placement.act(make_pinocchio_force(frame_wrenches[index]));
            }
            return external_forces;
        }

        // Pinocchio-only static-balance solve, used solely to build Pinocchio's
        // own external forces for its own reference row. Articulus's rows (every
        // backend) use the dependency-free articulus::benchmarks::solve_static_
        // contact_wrenches from benchmark_contact.hpp instead, so no Articulus
        // number here depends on Pinocchio/Eigen having solved the same problem.
        std::vector<FrameWrench> solve_pinocchio_static_contact_wrenches(
            const pinocchio::Model& model, const Eigen::VectorXd& q,
            const std::vector<std::string_view>& force_frames, bool full_wrench)
        {
            if (model.nv < 6) {
                throw std::runtime_error("Floating balance requires a free-flyer model");
            }
            const int variables_per_frame = full_wrench ? 6 : 3;
            const int variables = variables_per_frame * static_cast<int>(force_frames.size());
            pinocchio::Data data(model);
            const Eigen::VectorXd zero_velocity = Eigen::VectorXd::Zero(model.nv);
            const Eigen::VectorXd zero_acceleration = Eigen::VectorXd::Zero(model.nv);
            const Eigen::VectorXd no_contact
                = pinocchio::rnea(model, data, q, zero_velocity, zero_acceleration);
            Eigen::MatrixXd contact_effect(6, variables);
            contact_effect.setZero();
            for (std::size_t frame_index = 0; frame_index < force_frames.size(); ++frame_index) {
                const auto frame_id = model.getFrameId(std::string(force_frames[frame_index]));
                if (frame_id >= model.nframes) {
                    throw std::runtime_error("Pinocchio contact frame not found: "
                        + std::string(force_frames[frame_index]));
                }
                const auto& frame = model.frames[frame_id];
                for (int component = 0; component < variables_per_frame; ++component) {
                    FrameWrench unit { };
                    unit[static_cast<std::size_t>(component)] = 1.0;
                    std::vector<pinocchio::Force> external_forces(
                        static_cast<std::size_t>(model.njoints), pinocchio::Force::Zero());
                    external_forces[frame.parentJoint]
                        += frame.placement.act(make_pinocchio_force(unit));
                    const Eigen::VectorXd with_contact = pinocchio::rnea(
                        model, data, q, zero_velocity, zero_acceleration, external_forces);
                    contact_effect.col(static_cast<int>(frame_index) * variables_per_frame
                        + component) = with_contact.head(6) - no_contact.head(6);
                }
            }

            // completeOrthogonalDecomposition(), not colPivHouseholderQr(): with
            // two 6-DoF contacts (12 unknowns, 6 equations -- the full_wrench
            // fallback below), the balance is underdetermined and QR returns an
            // arbitrary particular solution among the equally-valid ones (for
            // Talos specifically, one that put the model's entire weight on a
            // single foot and zero force with all the balancing moment on the
            // other -- a real value uncovered by comparing this checksum against
            // Articulus's own solve_static_contact_wrenches in
            // benchmark_contact.hpp, which resolves the same ambiguity with a
            // minimum-norm solve and lands on the physically sensible symmetric
            // split instead). completeOrthogonalDecomposition() gives the
            // minimum-norm least-squares solution, matching that choice exactly.
            const Eigen::VectorXd solution
                = contact_effect.completeOrthogonalDecomposition().solve(-no_contact.head(6));
            const Eigen::VectorXd residual = contact_effect * solution + no_contact.head(6);
            const double scale = std::max(1.0, no_contact.head(6).norm());
            if (residual.norm() > 1e-8 * scale) {
                if (!full_wrench) {
                    return solve_pinocchio_static_contact_wrenches(model, q, force_frames, true);
                }
                throw std::runtime_error(
                    "Contact frames cannot exactly balance the floating-base gravity wrench");
            }

            std::vector<FrameWrench> result(force_frames.size());
            for (std::size_t frame_index = 0; frame_index < force_frames.size(); ++frame_index) {
                for (int component = 0; component < variables_per_frame; ++component) {
                    result[frame_index][static_cast<std::size_t>(component)]
                        = solution[static_cast<int>(frame_index) * variables_per_frame + component];
                }
            }
            return result;
        }

        Eigen::VectorXd initial_pinocchio_configuration(const articulus::Model<double>& model,
            const pinocchio::Model& pinocchio_model, std::string_view pose)
        {
            articulus::BatchState<double> source(model, 1);
            fill_state(model, source, pose, false);
            Eigen::VectorXd q(pinocchio_model.nq);
            Eigen::VectorXd v(pinocchio_model.nv);
            Eigen::VectorXd a(pinocchio_model.nv);
            Eigen::VectorXd tau(pinocchio_model.nv);
            copy_state_to_pinocchio(model, pinocchio_model, source, q, v, a, tau);
            return q;
        }

        double benchmark_pinocchio(const Options& options, const SimulationScenario& scenario,
            std::string_view label, const articulus::Model<double>& articulus_model,
            const pinocchio::Model& pinocchio_model, std::string_view pose,
            const std::vector<std::string_view>& force_frames,
            const std::vector<FrameWrench>& frame_wrenches)
        {
            check_pinocchio_dimensions(articulus_model, pinocchio_model, label);

            articulus::BatchState<double> source(articulus_model, 1);
            fill_state(articulus_model, source, pose, false);
            Eigen::VectorXd q(pinocchio_model.nq);
            Eigen::VectorXd v(pinocchio_model.nv);
            Eigen::VectorXd initial_acceleration(pinocchio_model.nv);
            Eigen::VectorXd tau(pinocchio_model.nv);
            copy_state_to_pinocchio(
                articulus_model, pinocchio_model, source, q, v, initial_acceleration, tau);
            v.setZero();
            const Eigen::VectorXd initial_q = q;
            const Eigen::VectorXd initial_v = v;

            pinocchio::Data data(pinocchio_model);
            Eigen::VectorXd acceleration(pinocchio_model.nv);
            Eigen::VectorXd next_v(pinocchio_model.nv);
            Eigen::VectorXd next_q(pinocchio_model.nq);
            const auto external_forces
                = make_pinocchio_external_forces(pinocchio_model, force_frames, frame_wrenches);
            const auto* external_forces_ptr = external_forces.empty() ? nullptr : &external_forces;
            const Eigen::VectorXd zero_velocity = Eigen::VectorXd::Zero(pinocchio_model.nv);
            const Eigen::VectorXd zero_acceleration = Eigen::VectorXd::Zero(pinocchio_model.nv);
            Eigen::VectorXd desired_q = initial_q;
            Eigen::VectorXd desired_v = Eigen::VectorXd::Zero(pinocchio_model.nv);
            double simulation_time = 0.0;

            q = initial_q;
            v = initial_v;
            const double time = time_rollout(
                [&] {
                    q = initial_q;
                    v = initial_v;
                    simulation_time = 0.0;
                },
                [&] {
                    if (scenario.control == SimulationControl::FixedPidSine) {
                        const double omega = 2.0 * pi * pid_frequency;
                        for (int coordinate = 0; coordinate < pinocchio_model.nq; ++coordinate) {
                            desired_q[coordinate] = initial_q[coordinate]
                                + pid_amplitude * std::sin(omega * simulation_time);
                        }
                        for (int coordinate = 0; coordinate < pinocchio_model.nv; ++coordinate) {
                            desired_v[coordinate]
                                = pid_amplitude * omega * std::cos(omega * simulation_time);
                        }
                        if (external_forces_ptr == nullptr) {
                            tau = pinocchio::rnea(
                                pinocchio_model, data, q, zero_velocity, zero_acceleration);
                        } else {
                            tau = pinocchio::rnea(pinocchio_model, data, q, zero_velocity,
                                zero_acceleration, *external_forces_ptr);
                        }
                        const Eigen::VectorXd correction
                            = (pid_kp * (desired_q - q) + pid_kd * (desired_v - v))
                                  .cwiseMax(-pid_correction_limit)
                                  .cwiseMin(pid_correction_limit);
                        tau += correction;
                    } else if (external_forces_ptr == nullptr) {
                        tau = pinocchio::rnea(
                            pinocchio_model, data, q, zero_velocity, zero_acceleration);
                    } else {
                        tau = pinocchio::rnea(pinocchio_model, data, q, zero_velocity,
                            zero_acceleration, *external_forces_ptr);
                    }
                    advance_pinocchio(pinocchio_model, data, q, v, tau, acceleration, next_v,
                        next_q, external_forces_ptr);
                    simulation_time += timestep;
                },
                options.simulation_warmup, options.simulation_iterations, options.simulation_steps);
            // Summed over every DOF, this is permutation-invariant with respect
            // to Articulus's own joint ordering (see checksum_all_dof in
            // benchmark_simulation.hpp), so no per-DOF Articulus<->Pinocchio
            // index mapping is needed here. v (not next_v) holds the final
            // velocity: the last advance_pinocchio() call already swapped it in.
            const double checksum
                = acceleration.size() == 0 ? 0.0 : acceleration.sum() + v.sum() + tau.sum();
            const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
            report().row("Pinocchio", 1, "rollout", algorithm, time, checksum);
            return checksum;
        }
#endif

        template <class T>
        void run_scenario(
            const Options& options, const ModelSpec& spec, const SimulationScenario& scenario)
        {
            auto articulus_model
                = load_model(spec, options, scenario.free_floating_base).template cast<T>();
            // Contact forces only act in the floating-balance scenario.
            std::vector<std::string_view> force_links;
            std::vector<std::string> force_frames;
            if (uses_floating_balance(scenario)) {
                force_links = external_force_frames(spec.name);
                for (const std::string_view force_link : force_links) {
                    force_frames.push_back(
                        ensure_articulus_force_frame(articulus_model, spec.name, force_link));
                }
            }
            for (const std::string_view pose : selected_poses(options.pose, spec.name == "go2")) {
                std::vector<FrameWrench> articulus_wrenches;
                std::vector<T> initial_q(static_cast<std::size_t>(articulus_model.nq()));
                {
                    articulus::BatchState<T> source(articulus_model, 1);
                    fill_state(articulus_model, source, pose, false);
                    for (int coordinate = 0; coordinate < articulus_model.nq(); ++coordinate) {
                        initial_q[static_cast<std::size_t>(coordinate)]
                            = source.q_at(coordinate)[0];
                    }
                }
                if (uses_floating_balance(scenario)) {
                    // Panda has a single contact frame, which a force-only (3-DoF)
                    // contact can never balance a full 6-DoF wrench with; start
                    // directly at the full-wrench fallback instead of a doomed
                    // first attempt (same heuristic on both solvers).
                    articulus_wrenches = solve_static_contact_wrenches(
                        articulus_model, initial_q.data(), force_frames, spec.name == "panda");
                }
                const auto articulus_external_forces = combine_frame_external_forces(
                    articulus_model, force_frames, articulus_wrenches);

                auto state = make_articulus_state_from_q(
                    articulus_model, initial_q, articulus_external_forces);
                std::ostringstream details;
                details << model_details(articulus_model) << "; semi-implicit Euler, "
                        << options.simulation_steps << " steps of " << timestep << " s; "
                        << scenario.description;
                report().begin_section({ std::string(spec.name), std::string(spec.label),
                    std::string(pose), { }, std::string(scenario.name), details.str() });
                const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
                if (!report().wants(algorithm)) {
                    continue;
                }
                const double articulus_checksum
                    = benchmark_articulus(options, scenario, articulus_model, state);
                benchmark_cpu_loop(
                    options, scenario, articulus_model, initial_q, articulus_external_forces);
                const double simd_checksum = benchmark_simd<T, articulus::simd::native_width_v<T>>(
                    options, scenario, articulus_model, initial_q, articulus_external_forces);
                report_checksum_match("CPU vs SIMD (robot 0)", articulus_checksum, simd_checksum);

#if defined(ARTICULUS_BENCHMARK_HAS_PINOCCHIO)
                if constexpr (std::is_same_v<T, double>) {
                    if (!want_pinocchio_rows<T>(options)) {
                        continue;
                    }
                    const auto pinocchio_model
                        = make_pinocchio_model(spec, scenario.free_floating_base);
                    std::vector<FrameWrench> pinocchio_wrenches;
                    if (uses_floating_balance(scenario)) {
                        const Eigen::VectorXd pinocchio_initial_q = initial_pinocchio_configuration(
                            articulus_model, pinocchio_model, pose);
                        pinocchio_wrenches
                            = solve_pinocchio_static_contact_wrenches(pinocchio_model,
                                pinocchio_initial_q, force_links, spec.name == "panda");
                    }
                    const double pinocchio_checksum
                        = benchmark_pinocchio(options, scenario, spec.name, articulus_model,
                            pinocchio_model, pose, force_links, pinocchio_wrenches);
                    report_checksum_match(
                        "CPU vs Pinocchio", articulus_checksum, pinocchio_checksum);
                }
#endif
            }
        }

    } // namespace

    void run_simulation(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for (const auto& scenario : selected_scenarios(options.simulation_scenario)) {
                for (const ModelSpec& spec : selected_models(options, true)) {
                    run_scenario<T>(options, spec, scenario);
                }
            }
        });
    }

} // namespace articulus::benchmarks
