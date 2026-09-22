#pragma once

#include "benchmark_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

    struct BenchmarkOptions
    {
        int robots { 32 };
        int warmup { 100 };
        int iterations { 2000 };
        int steps { 100 };
        std::string model { "all" };
        std::string pose { "standing" };
        std::string simulation_scenario { "all" };
        bool merge_fixed_joints { true };
        bool free_floating_base { false };
        int threads { 1 };
    };

    struct KinematicsTargets
    {
        int body { -1 };
        int frame { -1 };
    };

    template <class T> KinematicsTargets add_benchmark_targets(Model<T>& model)
    {
        int body = model.num_bodies() - 1;
        while (body > 0 && model.v_index()[body] < 0) {
            --body;
        }
        if (body < 0 || model.num_bodies() == 0) {
            throw std::runtime_error("Benchmark model has no body target");
        }
        const SE3<T> frame_pose { SO3<T>(Mat3<T>::rotation_z(T(0.18))),
            { T(0.12), T(-0.04), T(0.08) } };
        return { body, model.add_frame("articulus_benchmark_tool", body, frame_pose) };
    }

    inline int parse_positive(const char* value, const char* name)
    {
        const int result = std::atoi(value);
        if (result <= 0) {
            throw std::invalid_argument(std::string(name) + " must be positive");
        }
        return result;
    }

    inline int parse_thread_count(const char* value)
    {
        const int result = std::atoi(value);
        if (result < 0) {
            throw std::invalid_argument("--threads must be non-negative");
        }
        return result;
    }

    inline bool parse_bool(const char* value, const char* name)
    {
        const std::string result(value);
        if (result == "on" || result == "true" || result == "1") {
            return true;
        }
        if (result == "off" || result == "false" || result == "0") {
            return false;
        }
        throw std::invalid_argument(std::string(name) + " must be on or off");
    }

    inline BenchmarkOptions parse_options(int argc, char** argv)
    {
        BenchmarkOptions options;
        for (int index = 1; index < argc; ++index) {
            const std::string_view argument(argv[index]);
            if (argument == "--robots" && index + 1 < argc) {
                options.robots = parse_positive(argv[++index], "--robots");
            } else if (argument == "--warmup" && index + 1 < argc) {
                options.warmup = parse_positive(argv[++index], "--warmup");
            } else if (argument == "--iterations" && index + 1 < argc) {
                options.iterations = parse_positive(argv[++index], "--iterations");
            } else if (argument == "--steps" && index + 1 < argc) {
                options.steps = parse_positive(argv[++index], "--steps");
            } else if (argument == "--model" && index + 1 < argc) {
                options.model = argv[++index];
                if (options.model != "arm" && options.model != "chain" && options.model != "go2"
                    && options.model != "a1" && options.model != "g1" && options.model != "panda"
                    && options.model != "talos" && options.model != "all") {
                    throw std::invalid_argument(
                        "--model must be arm, a1, g1, go2, panda, talos, or all");
                }
            } else if (argument == "--pose" && index + 1 < argc) {
                options.pose = argv[++index];
                if (options.pose != "neutral" && options.pose != "standing"
                    && options.pose != "crouched" && options.pose != "all") {
                    throw std::invalid_argument(
                        "--pose must be neutral, standing, crouched, or all");
                }
            } else if (argument == "--simulation-scenario" && index + 1 < argc) {
                options.simulation_scenario = argv[++index];
                if (options.simulation_scenario != "all"
                    && options.simulation_scenario != "fixed-gravity-comp"
                    && options.simulation_scenario != "fixed-pid-sine"
                    && options.simulation_scenario != "floating-gravity-comp") {
                    throw std::invalid_argument(
                        "--simulation-scenario must be all, fixed-gravity-comp, fixed-pid-sine, "
                        "or floating-gravity-comp");
                }
            } else if (argument == "--merge-fixed" && index + 1 < argc) {
                options.merge_fixed_joints = parse_bool(argv[++index], "--merge-fixed");
            } else if (argument == "--free-floating-base" && index + 1 < argc) {
                options.free_floating_base = parse_bool(argv[++index], "--free-floating-base");
            } else if (argument == "--threads" && index + 1 < argc) {
                options.threads = parse_thread_count(argv[++index]);
            } else if (argument == "--help") {
                std::cout << "Options: --model arm|a1|g1|go2|panda|talos|all "
                             "--pose neutral|standing|crouched|all --robots N --warmup N "
                             "--iterations N --steps N --simulation-scenario all|"
                             "fixed-gravity-comp|fixed-pid-sine|floating-gravity-comp "
                             "--merge-fixed on|off "
                             "--free-floating-base on|off --threads N (0=automatic)\n";
                std::exit(EXIT_SUCCESS);
            } else {
                throw std::invalid_argument("unknown or incomplete benchmark option");
            }
        }
        return options;
    }

    inline bool requests_arm(const BenchmarkOptions& options)
    {
        return options.model == "arm" || options.model == "chain" || options.model == "all";
    }

    inline bool requests_model(const BenchmarkOptions& options, std::string_view model)
    {
        return options.model == model || options.model == "all";
    }

    inline std::vector<std::string_view> selected_poses(std::string_view pose, bool go2)
    {
        if (!go2) {
            if (pose != "neutral" && pose != "standing" && pose != "all") {
                throw std::invalid_argument(
                    "--pose crouched is only available for the Go2 benchmark");
            }
            return { "neutral" };
        }
        if (pose == "all") {
            return { "neutral", "standing", "crouched" };
        }
        return { pose };
    }

    inline std::vector<std::string_view> selected_poses(const BenchmarkOptions& options, bool go2)
    {
        return selected_poses(options.pose, go2);
    }

    template <class T>
    void set_go2_joint(const Model<T>& model, std::vector<T>& q, const std::string& body, T value)
    {
        const int body_index = model.body_index(body);
        const int qi = model.q_index()[body_index];
        if (qi < 0 || model.joint_models()[body_index].nq() != 1) {
            throw std::runtime_error("Go2 pose references a non-scalar joint: " + body);
        }
        q[static_cast<std::size_t>(qi)] = value;
    }

    template <class T> void configure_pose(const Model<T>& model, std::string_view pose, T* q)
    {
        if (pose == "neutral") {
            model.neutral_configuration(q);
        } else if (pose == "standing" || pose == "crouched") {
            model.zero_configuration(q);
            const T thigh = pose == "standing" ? T(0.8) : T(1.1);
            const T calf = pose == "standing" ? T(-1.5) : T(-2.15);
            std::vector<T> values(q, q + model.nq());
            if (model.num_bodies() > 1 && model.q_index()[1] >= 0
                && model.joint_models()[1].nq() == 7 && model.joint_models()[1].nv() == 6) {
                const int base_q = model.q_index()[1];
                values[static_cast<std::size_t>(base_q + 6)]
                    = pose == "standing" ? T(0.35) : T(0.25);
            }
            for (const char* leg : { "FL", "FR", "RL", "RR" }) {
                set_go2_joint(model, values, std::string(leg) + "_hip", T(0));
                set_go2_joint(model, values, std::string(leg) + "_thigh", thigh);
                set_go2_joint(model, values, std::string(leg) + "_calf", calf);
            }
            std::copy(values.begin(), values.end(), q);
        } else {
            throw std::invalid_argument("Unknown benchmark pose: " + std::string(pose));
        }

        if (!is_configuration_valid(model, q)) {
            throw std::runtime_error(
                "Benchmark pose is not a valid configuration: " + std::string(pose));
        }
    }

    template <class T>
    void fill_state(const Model<T>& model, BatchState<T>& state, std::string_view pose = { })
    {
        for (int robot = 0; robot < state.batch_size; ++robot) {
            const T robot_scale = T(robot + 1) / T(state.batch_size + 1);
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                state.q_at(coordinate)[robot]
                    = T(0.1) * std::sin(T(coordinate + 1) * T(0.7) + robot_scale);
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                state.v_at(coordinate)[robot]
                    = T(0.2) * std::cos(T(coordinate + 1) * T(0.4) - robot_scale);
                state.a_at(coordinate)[robot]
                    = T(0.1) * std::sin(T(coordinate + 1) * T(0.3) + robot_scale);
                state.tau_at(coordinate)[robot]
                    = T(0.15) * std::cos(T(coordinate + 1) * T(0.2) + robot_scale);
            }
        }

        if (!pose.empty()) {
            std::vector<T> pose_q(static_cast<std::size_t>(model.nq()));
            configure_pose(model, pose, pose_q.data());
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                for (int robot = 0; robot < state.batch_size; ++robot) {
                    state.q_at(coordinate)[robot] = pose_q[static_cast<std::size_t>(coordinate)];
                }
            }
        }
    }

    template <class Function>
    double time_host(Function&& function, int warmup, int iterations, double& checksum)
    {
        for (int iteration = 0; iteration < warmup; ++iteration) {
            checksum += function();
        }
        checksum = 0.0;
        const auto start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < iterations; ++iteration) {
            checksum += function();
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * 1e9
            / iterations;
    }

    inline void print_result(const char* backend, int robots, const char* mode,
        const char* algorithm, double ns_per_batch, double checksum)
    {
        std::cout << std::left << std::setw(10) << backend << std::right << std::setw(8) << robots
                  << "  " << std::setw(10) << algorithm << "  " << std::setw(13) << mode << "  "
                  << std::fixed << std::setprecision(2) << std::setw(14) << ns_per_batch
                  << " ns/batch  " << std::setw(14) << ns_per_batch / robots
                  << " ns/robot  checksum=" << checksum << '\n';
    }

    template <class T>
    void print_model_header(const char* label, const Model<T>& model, std::string_view pose)
    {
        std::cout << "\n"
                  << label << " [pose=" << pose << "] (" << model.nv() << " DoF, "
                  << model.num_bodies() << " bodies)\n"
                  << "runtime validation: " << (ARTICULUS_ENABLE_RUNTIME_VALIDATION ? "on" : "off")
                  << '\n'
                  << "backend      robots    algorithm           mode       time\n";
    }

} // namespace articulus::benchmarks
