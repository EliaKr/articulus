#pragma once

// Benchmark inputs: named poses, the batch state every family times, one robot's inputs
// for the scalar rows, and the tangent/cotangent directions of the JVP/VJP rows.
//
// Every value robot r receives depends only on r (and the seed), never on the batch size,
// so robot 0 is identical in the scalar, SIMD, CUDA and Pinocchio rows of every
// process and their checksums compare.

#include "options.hpp"

#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{

    // "nominal" is the neutral configuration, or Go2's standing pose; "random" gives every robot
    // its own random state (see fill_state); "all" is both.
    inline std::vector<std::string_view> selected_poses(std::string_view pose, bool go2)
    {
        const std::string_view nominal = go2 ? "standing" : "neutral";
        if (pose == "nominal") {
            return { nominal };
        }
        if (pose == "all") {
            return { nominal, "random" };
        }
        if (!go2 && (pose == "standing" || pose == "crouched")) {
            throw std::invalid_argument(
                "--pose " + std::string(pose) + " is only available for the Go2 benchmark");
        }
        return { pose };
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

    // One robot's random stream, independent of the batch size.
    inline std::mt19937_64 robot_generator(
        unsigned long long seed, unsigned long long stream, int robot)
    {
        return std::mt19937_64(seed * 0x9E3779B97F4A7C15ULL + stream * 0xBF58476D1CE4E5B9ULL
            + static_cast<unsigned long long>(robot + 1) * 0xD1B54A32D192ED03ULL);
    }

    // The poses a rollout starts from: the selected ones but "random" (rollouts start from a
    // controlled configuration).
    inline std::vector<std::string_view> simulation_poses(std::string_view pose, bool go2)
    {
        std::vector<std::string_view> poses = selected_poses(pose, go2);
        poses.erase(std::remove(poses.begin(), poses.end(), "random"), poses.end());
        return poses;
    }

    // A named pose: every robot gets that configuration and deterministic sinusoidal v/a/tau.
    // "random": every robot gets its own random valid q and v, a, tau uniform in [-1, 1] (from
    // --seed and the robot index only).
    template <class T>
    void fill_state(const Model<T>& model, BatchState<T>& state, std::string_view pose = { })
    {
        if (pose == "random") {
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            for (int robot = 0; robot < state.batch_size; ++robot) {
                auto generator = robot_generator(state_mode().seed, 0, robot);
                random_configuration(model, generator, q.data());
                std::uniform_real_distribution<T> unit(T(-1), T(1));
                for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                    state.q_of(robot)[coordinate] = q[static_cast<std::size_t>(coordinate)];
                }
                for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                    state.v_of(robot)[coordinate] = unit(generator);
                    state.a_of(robot)[coordinate] = unit(generator);
                    state.tau_of(robot)[coordinate] = unit(generator);
                }
            }
            return;
        }

        for (int robot = 0; robot < state.batch_size; ++robot) {
            const T robot_scale = T(robot % 1024 + 1) / T(1025);
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                state.q_of(robot)[coordinate]
                    = T(0.1) * std::sin(T(coordinate + 1) * T(0.7) + robot_scale);
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                state.v_of(robot)[coordinate]
                    = T(0.2) * std::cos(T(coordinate + 1) * T(0.4) - robot_scale);
                state.a_of(robot)[coordinate]
                    = T(0.1) * std::sin(T(coordinate + 1) * T(0.3) + robot_scale);
                state.tau_of(robot)[coordinate]
                    = T(0.15) * std::cos(T(coordinate + 1) * T(0.2) + robot_scale);
            }
        }

        if (!pose.empty()) {
            std::vector<T> pose_q(static_cast<std::size_t>(model.nq()));
            configure_pose(model, pose, pose_q.data());
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                for (int robot = 0; robot < state.batch_size; ++robot) {
                    state.q_of(robot)[coordinate] = pose_q[static_cast<std::size_t>(coordinate)];
                }
            }
        }
    }

    template <class T>
    BatchState<T> make_state(const Model<T>& model, int robots, std::string_view pose)
    {
        BatchState<T> state(model, robots);
        fill_state(model, state, pose);
        return state;
    }

    // q, v, a, tau of every robot, one robot after another (the layout the scalar
    // algorithms take); with one robot, simply that robot's inputs.
    template <class T> struct RobotInputs
    {
        std::vector<T> q, v, a, tau;
    };

    template <class T>
    RobotInputs<T> pack_robots(const Model<T>& model, const BatchState<T>& state, int robots)
    {
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t count = static_cast<std::size_t>(robots);
        RobotInputs<T> inputs { std::vector<T>(nq * count), std::vector<T>(nv * count),
            std::vector<T>(nv * count), std::vector<T>(nv * count) };
        for (int robot = 0; robot < robots; ++robot) {
            const std::size_t r = static_cast<std::size_t>(robot);
            for (std::size_t c = 0; c < nq; ++c) {
                inputs.q[r * nq + c] = state.q_of(robot)[static_cast<int>(c)];
            }
            for (std::size_t c = 0; c < nv; ++c) {
                inputs.v[r * nv + c] = state.v_of(robot)[static_cast<int>(c)];
                inputs.a[r * nv + c] = state.a_of(robot)[static_cast<int>(c)];
                inputs.tau[r * nv + c] = state.tau_of(robot)[static_cast<int>(c)];
            }
        }
        return inputs;
    }

    template <class T> RobotInputs<T> first_robot(const Model<T>& model, const BatchState<T>& state)
    {
        return pack_robots(model, state, 1);
    }

    // The second configuration of the integrate/difference/interpolate rows, robot-major like
    // `state.q`: every robot's q moved by its v, integrate(q, v, 1), by the scalar function, so
    // every backend reads the same values.
    template <class T>
    std::vector<T> moved_configuration(const Model<T>& model, const BatchState<T>& state)
    {
        const RobotInputs<T> rows = pack_robots(model, state, state.batch_size);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t robots = static_cast<std::size_t>(state.batch_size);
        std::vector<T> moved(nq * robots);
        for (std::size_t robot = 0; robot < robots; ++robot) {
            integrate(model, rows.q.data() + robot * nq, rows.v.data() + robot * nv, T(1),
                moved.data() + robot * nq);
        }
        return moved;
    }

    // The independent direction streams of the jvp and vjp families (host and CUDA).
    enum DirectionStream : unsigned
    {
        direction_dq = 1,
        direction_dv = 2,
        direction_da = 3,
        direction_dtau = 4,
        direction_tau_bar = 5,
        direction_a_bar = 6,
        direction_y_bar = 7,
    };

    // A tangent or cotangent direction for the JVP/VJP rows: `count` values per robot,
    // uniform in [-1, 1], robot-major (entry i of robot r at r * count + i).
    // `stream` selects an independent direction; robot r's values depend only on
    // (stream, r), so robot 0 matches the scalar rows' direction.
    template <class T> std::vector<T> make_direction(unsigned stream, int count, int robots)
    {
        std::vector<T> values(static_cast<std::size_t>(count) * robots);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        for (int robot = 0; robot < robots; ++robot) {
            auto generator = robot_generator(0xa17eb1cdULL, stream, robot);
            for (int i = 0; i < count; ++i) {
                values[static_cast<std::size_t>(robot) * count + i]
                    = static_cast<T>(uniform(generator));
            }
        }
        return values;
    }

} // namespace articulus::benchmarks
