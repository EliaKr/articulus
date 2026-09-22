#include "benchmark_assets.hpp"
#include "benchmark_common.hpp"
#include "benchmark_pinocchio.hpp"

#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/spatial.hpp>

#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

    using articulus::benchmarks::BenchmarkOptions;

    constexpr double timestep = 1e-3;
    constexpr double pi = 3.14159265358979323846;
    constexpr double pid_amplitude = 0.01;
    constexpr double pid_frequency = 0.5;
    constexpr double pid_kp = 5.0;
    constexpr double pid_kd = 1.0;
    constexpr double pid_correction_limit = 2.0;

    enum class SimulationControl {
        GravityCompensation,
        FixedPidSine,
        FloatingBalance,
    };

    struct SimulationScenario {
        std::string_view name;
        std::string_view description;
        bool free_floating_base;
        SimulationControl control;
    };

    constexpr std::array<SimulationScenario, 3> simulation_scenarios = {
        SimulationScenario{"fixed-gravity-comp", "fixed base, zero-velocity gravity compensation",
            false, SimulationControl::GravityCompensation},
        SimulationScenario{"fixed-pid-sine", "fixed base, sinusoidal joint-space PID tracking",
            false, SimulationControl::FixedPidSine},
        SimulationScenario{"floating-gravity-comp",
            "floating base, static contact-force balance and gravity compensation", true,
            SimulationControl::FloatingBalance},
    };

    std::vector<std::string_view> external_force_frames(std::string_view asset_name)
    {
        if (asset_name == "a1" || asset_name == "go2") {
            return {"FL_foot", "FR_foot", "RL_foot", "RR_foot"};
        }
        if (asset_name == "g1") {
            return {"left_ankle_roll_link", "right_ankle_roll_link"};
        }
        if (asset_name == "panda") {
            return {"panda_link7"};
        }
        if (asset_name == "talos") {
            return {"left_sole_link", "right_sole_link"};
        }
        throw std::invalid_argument("No external-force target for asset: " + std::string(asset_name));
    }

    using FrameWrench = std::array<double, 6>; // force xyz, torque xyz in the frame

    bool uses_floating_balance(const SimulationScenario& scenario)
    {
        return scenario.control == SimulationControl::FloatingBalance;
    }

    struct ArticulusSimulationState {
        std::vector<double> initial_q;
        std::vector<double> initial_v;
        std::vector<double> q;
        std::vector<double> v;
        std::vector<double> tau;
        std::vector<double> acceleration;
        std::vector<double> next_v;
        std::vector<double> next_q;
        std::vector<articulus::SpatialForce<double>> external_forces;
        std::vector<double> zero_velocity;
        std::vector<double> zero_acceleration;
        std::vector<double> desired_q;
        std::vector<double> desired_v;
        double time{0.0};
    };

    ArticulusSimulationState make_articulus_state(const articulus::Model<double>& model,
        std::string_view pose, const std::vector<articulus::SpatialForce<double>>& external_forces)
    {
        articulus::BatchState<double> source(model, 1);
        articulus::benchmarks::fill_state(model, source, pose);

        ArticulusSimulationState state{
            std::vector<double>(static_cast<std::size_t>(model.nq())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            std::vector<double>(static_cast<std::size_t>(model.nq())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            std::vector<double>(static_cast<std::size_t>(model.nq())),
            external_forces,
            std::vector<double>(static_cast<std::size_t>(model.nv()), 0.0),
            std::vector<double>(static_cast<std::size_t>(model.nv()), 0.0),
            std::vector<double>(static_cast<std::size_t>(model.nq())),
            std::vector<double>(static_cast<std::size_t>(model.nv())),
            0.0,
        };
        for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
            state.q[static_cast<std::size_t>(coordinate)] = source.q_at(coordinate)[0];
        }
        for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
            state.v[static_cast<std::size_t>(coordinate)] = 0.0;
        }
        state.initial_q = state.q;
        state.initial_v = state.v;
        state.desired_q = state.initial_q;
        return state;
    }

    void reset(ArticulusSimulationState& state)
    {
        state.q = state.initial_q;
        state.v = state.initial_v;
        state.time = 0.0;
    }

    void update_articulus_control(const articulus::Model<double>& model,
        articulus::Workspace<double>& workspace, const SimulationScenario& scenario,
        ArticulusSimulationState& state)
    {
        if (scenario.control == SimulationControl::FixedPidSine) {
            const double omega = 2.0 * pi * pid_frequency;
            for (std::size_t coordinate = 0; coordinate < state.desired_q.size(); ++coordinate) {
                state.desired_q[coordinate]
                    = state.initial_q[coordinate] + pid_amplitude * std::sin(omega * state.time);
            }
            for (std::size_t coordinate = 0; coordinate < state.desired_v.size(); ++coordinate) {
                state.desired_v[coordinate] = pid_amplitude * omega * std::cos(omega * state.time);
            }
            articulus::rnea(model, workspace, state.q.data(), state.zero_velocity.data(),
                state.zero_acceleration.data(),
                state.external_forces.empty() ? nullptr : state.external_forces.data(),
                state.tau.data());
            for (std::size_t coordinate = 0; coordinate < state.tau.size(); ++coordinate) {
                const double correction
                    = std::clamp(pid_kp * (state.desired_q[coordinate] - state.q[coordinate])
                            + pid_kd * (state.desired_v[coordinate] - state.v[coordinate]),
                        -pid_correction_limit, pid_correction_limit);
                state.tau[coordinate] += correction;
            }
        }
        else {
            articulus::rnea(model, workspace, state.q.data(), state.zero_velocity.data(),
                state.zero_acceleration.data(),
                state.external_forces.empty() ? nullptr : state.external_forces.data(),
                state.tau.data());
        }
    }

    double advance_articulus(const articulus::Model<double>& model,
        articulus::Workspace<double>& workspace, const SimulationScenario& scenario,
        ArticulusSimulationState& state)
    {
        update_articulus_control(model, workspace, scenario, state);
        articulus::aba(model, workspace, state.q.data(), state.v.data(), state.tau.data(),
            state.external_forces.empty() ? nullptr : state.external_forces.data(),
            state.acceleration.data());
        for (std::size_t coordinate = 0; coordinate < state.v.size(); ++coordinate) {
            state.next_v[coordinate]
                = state.v[coordinate] + timestep * state.acceleration[coordinate];
        }
        articulus::integrate(
            model, state.q.data(), state.next_v.data(), timestep, state.next_q.data());
        const double checksum = state.acceleration.empty()
            ? 0.0
            : state.acceleration.front() + state.next_v.front() + state.tau.front();
        state.q.swap(state.next_q);
        state.v.swap(state.next_v);
        state.time += timestep;
        return checksum;
    }

    template <class Reset, class Step>
    double time_rollout(
        Reset&& reset_state, Step&& step, int warmup, int iterations, int steps, double& checksum)
    {
        for (int iteration = 0; iteration < warmup; ++iteration) {
            reset_state();
            for (int step_index = 0; step_index < steps; ++step_index) {
                step();
            }
        }

        checksum = 0.0;
        double elapsed = 0.0;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            // Reset before starting the clock so the result is the cost of the
            // rollout itself, not the cost of copying its initial state.
            reset_state();
            const auto start = std::chrono::steady_clock::now();
            double rollout_checksum = 0.0;
            for (int step_index = 0; step_index < steps; ++step_index) {
                rollout_checksum += step();
            }
            elapsed += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start)
                           .count();
            checksum += rollout_checksum;
        }
        return elapsed * 1e9 / iterations / steps;
    }

    void benchmark_articulus(const BenchmarkOptions& options, const SimulationScenario& scenario,
        const articulus::Model<double>& model, ArticulusSimulationState& state)
    {
        articulus::Workspace<double> workspace(model);
        double checksum = 0.0;
        const double time = time_rollout(
            [&] { reset(state); },
            [&] { return advance_articulus(model, workspace, scenario, state); },
            options.warmup, options.iterations, options.steps, checksum);
        const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
        articulus::benchmarks::print_result(
            "Articulus", 1, "rollout", algorithm.c_str(), time, checksum);
    }

    void advance_pinocchio(const pinocchio::Model& model, pinocchio::Data& data,
        Eigen::VectorXd& q, Eigen::VectorXd& v, const Eigen::VectorXd& tau,
        Eigen::VectorXd& acceleration, Eigen::VectorXd& next_v, Eigen::VectorXd& next_q,
        const std::vector<pinocchio::Force>* external_forces)
    {
        if (external_forces == nullptr) {
            acceleration = pinocchio::aba(model, data, q, v, tau);
        }
        else {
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
        return {force, torque};
    }

    std::vector<pinocchio::Force> make_pinocchio_external_forces(
        const pinocchio::Model& model, const std::vector<std::string_view>& force_frames,
        const std::vector<FrameWrench>& frame_wrenches)
    {
        if (force_frames.empty()) {
            return {};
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

    std::vector<articulus::SpatialForce<double>> make_articulus_external_forces(
        const articulus::Model<double>& model, const std::vector<std::string>& force_frames,
        const std::vector<FrameWrench>& frame_wrenches)
    {
        if (force_frames.empty()) {
            return {};
        }
        std::vector<articulus::SpatialForce<double>> external_forces(
            static_cast<std::size_t>(model.num_bodies()), articulus::SpatialForce<double>{});
        if (force_frames.size() != frame_wrenches.size()) {
            throw std::runtime_error("External-force frame/wrench count mismatch");
        }
        for (std::size_t index = 0; index < force_frames.size(); ++index) {
            const int frame = model.frame_index(force_frames[index]);
            const auto& frame_model = model.frames()[static_cast<std::size_t>(frame)];
            const FrameWrench& wrench = frame_wrenches[index];
            const articulus::SpatialForce<double> force(
                {wrench[3], wrench[4], wrench[5]}, {wrench[0], wrench[1], wrench[2]});
            external_forces[static_cast<std::size_t>(frame_model.parent_body)]
                += frame_model.Xframe.apply_force_to_parent(force);
        }
        return external_forces;
    }

    std::vector<FrameWrench> solve_static_contact_wrenches(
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
                throw std::runtime_error(
                    "Pinocchio contact frame not found: " + std::string(force_frames[frame_index]));
            }
            const auto& frame = model.frames[frame_id];
            for (int component = 0; component < variables_per_frame; ++component) {
                FrameWrench unit{};
                unit[static_cast<std::size_t>(component)] = 1.0;
                std::vector<pinocchio::Force> external_forces(
                    static_cast<std::size_t>(model.njoints), pinocchio::Force::Zero());
                external_forces[frame.parentJoint]
                    += frame.placement.act(make_pinocchio_force(unit));
                const Eigen::VectorXd with_contact
                    = pinocchio::rnea(model, data, q, zero_velocity, zero_acceleration,
                        external_forces);
                contact_effect.col(static_cast<int>(frame_index) * variables_per_frame + component)
                    = with_contact.head(6) - no_contact.head(6);
            }
        }

        const Eigen::VectorXd solution
            = contact_effect.colPivHouseholderQr().solve(-no_contact.head(6));
        const Eigen::VectorXd residual = contact_effect * solution + no_contact.head(6);
        const double scale = std::max(1.0, no_contact.head(6).norm());
        if (residual.norm() > 1e-8 * scale) {
            if (!full_wrench) {
                return solve_static_contact_wrenches(model, q, force_frames, true);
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
        articulus::benchmarks::fill_state(model, source, pose);
        Eigen::VectorXd q(pinocchio_model.nq);
        Eigen::VectorXd v(pinocchio_model.nv);
        Eigen::VectorXd a(pinocchio_model.nv);
        Eigen::VectorXd tau(pinocchio_model.nv);
        articulus::benchmarks::copy_state_to_pinocchio(
            model, pinocchio_model, source, q, v, a, tau);
        return q;
    }

    void benchmark_pinocchio(const BenchmarkOptions& options, const SimulationScenario& scenario,
        const char* label,
        const articulus::Model<double>& articulus_model, const pinocchio::Model& pinocchio_model,
        std::string_view pose, const std::vector<std::string_view>& force_frames,
        const std::vector<FrameWrench>& frame_wrenches)
    {
        articulus::benchmarks::check_pinocchio_dimensions(
            articulus_model, pinocchio_model, label);

        articulus::BatchState<double> source(articulus_model, 1);
        articulus::benchmarks::fill_state(articulus_model, source, pose);
        Eigen::VectorXd q(pinocchio_model.nq);
        Eigen::VectorXd v(pinocchio_model.nv);
        Eigen::VectorXd initial_acceleration(pinocchio_model.nv);
        Eigen::VectorXd tau(pinocchio_model.nv);
        articulus::benchmarks::copy_state_to_pinocchio(
            articulus_model, pinocchio_model, source, q, v, initial_acceleration, tau);
        v.setZero();
        const Eigen::VectorXd initial_q = q;
        const Eigen::VectorXd initial_v = v;
        const int first_pin_velocity
            = articulus::benchmarks::pinocchio_velocity_index(articulus_model, pinocchio_model, 0);

        pinocchio::Data data(pinocchio_model);
        Eigen::VectorXd acceleration(pinocchio_model.nv);
        Eigen::VectorXd next_v(pinocchio_model.nv);
        Eigen::VectorXd next_q(pinocchio_model.nq);
        const auto external_forces = make_pinocchio_external_forces(
            pinocchio_model, force_frames, frame_wrenches);
        const auto* external_forces_ptr
            = external_forces.empty() ? nullptr : &external_forces;
        const Eigen::VectorXd zero_velocity = Eigen::VectorXd::Zero(pinocchio_model.nv);
        const Eigen::VectorXd zero_acceleration = Eigen::VectorXd::Zero(pinocchio_model.nv);
        Eigen::VectorXd desired_q = initial_q;
        Eigen::VectorXd desired_v = Eigen::VectorXd::Zero(pinocchio_model.nv);
        double simulation_time = 0.0;

        q = initial_q;
        v = initial_v;
        double checksum = 0.0;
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
                        desired_q[coordinate]
                            = initial_q[coordinate]
                            + pid_amplitude * std::sin(omega * simulation_time);
                    }
                    for (int coordinate = 0; coordinate < pinocchio_model.nv; ++coordinate) {
                        desired_v[coordinate]
                            = pid_amplitude * omega * std::cos(omega * simulation_time);
                    }
                    if (external_forces_ptr == nullptr) {
                        tau = pinocchio::rnea(
                            pinocchio_model, data, q, zero_velocity, zero_acceleration);
                    }
                    else {
                        tau = pinocchio::rnea(
                            pinocchio_model, data, q, zero_velocity, zero_acceleration,
                            *external_forces_ptr);
                    }
                    const Eigen::VectorXd correction
                        = (pid_kp * (desired_q - q) + pid_kd * (desired_v - v))
                              .cwiseMax(-pid_correction_limit)
                              .cwiseMin(pid_correction_limit);
                    tau += correction;
                }
                else if (external_forces_ptr == nullptr) {
                    tau = pinocchio::rnea(
                        pinocchio_model, data, q, zero_velocity, zero_acceleration);
                }
                else {
                    tau = pinocchio::rnea(
                        pinocchio_model, data, q, zero_velocity, zero_acceleration,
                        *external_forces_ptr);
                }
                advance_pinocchio(
                    pinocchio_model, data, q, v, tau, acceleration, next_v, next_q,
                    external_forces_ptr);
                simulation_time += timestep;
                return acceleration.size() == 0
                    ? 0.0
                    : acceleration[first_pin_velocity] + v[first_pin_velocity]
                        + tau[first_pin_velocity];
            },
            options.warmup, options.iterations, options.steps, checksum);
        const std::string algorithm = "SE-Euler-" + std::string(scenario.name);
        articulus::benchmarks::print_result(
            "Pinocchio", 1, "rollout", algorithm.c_str(), time, checksum);
    }

    std::string ensure_articulus_force_frame(
        articulus::Model<double>& model, std::string_view asset_name, std::string_view link_name)
    {
        try {
            (void)model.frame_index(std::string(link_name));
            return std::string(link_name);
        }
        catch (const std::out_of_range&) {
            const int body = model.body_index(std::string(link_name));
            const std::string frame_name
                = "articulus_benchmark_force_" + std::string(asset_name) + "_"
                + std::string(link_name);
            model.add_frame(frame_name, body);
            return frame_name;
        }
    }

    void run_urdf_asset(const BenchmarkOptions& options,
        const articulus::benchmarks::UrdfAsset& asset, const SimulationScenario& scenario)
    {
        auto articulus_model = articulus::benchmarks::load_urdf_asset(
            asset, options.merge_fixed_joints, scenario.free_floating_base);
        const auto force_links = external_force_frames(asset.name);
        std::vector<std::string_view> active_force_links;
        std::vector<std::string> force_frames;
        if (uses_floating_balance(scenario)) {
            active_force_links = force_links;
            force_frames.reserve(force_links.size());
            for (const std::string_view force_link : force_links) {
                force_frames.push_back(
                    ensure_articulus_force_frame(articulus_model, asset.name, force_link));
            }
        }
        const auto poses
            = articulus::benchmarks::selected_poses(options, asset.name == "go2");
        for (const std::string_view pose : poses) {
            const auto pinocchio_model = articulus::benchmarks::make_pinocchio_urdf_model(
                articulus::benchmarks::urdf_asset_path(asset), scenario.free_floating_base);
            std::vector<FrameWrench> frame_wrenches;
            if (uses_floating_balance(scenario)) {
                const Eigen::VectorXd initial_q
                    = initial_pinocchio_configuration(articulus_model, pinocchio_model, pose);
                frame_wrenches = solve_static_contact_wrenches(
                    pinocchio_model, initial_q, force_links, asset.name == "panda");
            }
            const auto articulus_external_forces = make_articulus_external_forces(
                articulus_model, force_frames, frame_wrenches);
            auto state
                = make_articulus_state(articulus_model, pose, articulus_external_forces);
            const std::string label = "Simulation " + std::string(asset.name);
            articulus::benchmarks::print_model_header(label.c_str(), articulus_model, pose);
            std::cout << std::defaultfloat << std::setprecision(3)
                      << "semi-implicit Euler: " << options.steps << " steps, dt=" << timestep
                      << " s per step\nscenario: " << scenario.description << "\n";
            benchmark_articulus(options, scenario, articulus_model, state);

            const std::string pinocchio_label = "Pinocchio " + std::string(asset.name);
            benchmark_pinocchio(options, scenario, pinocchio_label.c_str(), articulus_model,
                pinocchio_model, pose, active_force_links, frame_wrenches);
        }
    }

    std::vector<SimulationScenario> selected_scenarios(std::string_view requested)
    {
        if (requested == "all") {
            return {simulation_scenarios.begin(), simulation_scenarios.end()};
        }
        for (const auto& scenario : simulation_scenarios) {
            if (scenario.name == requested) {
                return {scenario};
            }
        }
        throw std::invalid_argument("Unknown simulation scenario: " + std::string(requested));
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        const BenchmarkOptions options = articulus::benchmarks::parse_options(argc, argv);
        for (const auto& scenario : selected_scenarios(options.simulation_scenario)) {
            for (const auto& asset : articulus::benchmarks::urdf_assets) {
                if (articulus::benchmarks::requests_model(options, asset.name)) {
                    run_urdf_asset(options, asset, scenario);
                }
            }
        }
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
