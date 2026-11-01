#pragma once

// Go2 loaded by Articulus (fixed joints kept) and by Pinocchio from the same URDF, and the 48
// joint states the Go2 comparisons run on: zero, a nominal stance, both joint-limit edges, then
// random interior configurations with random velocities and accelerations.

#include <articulus/articulus.hpp>

#include <pinocchio/multibody.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <array>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "go2_fixture.hpp"

namespace articulus_test::pinocchio_go2
{

    struct Models
    {
        articulus::Model<double> model;
        pinocchio::Model pin_model;
    };

    inline Models load_models()
    {
        std::ifstream stream(go2_urdf_path());
        if (!stream) {
            throw std::runtime_error("Could not open Go2 test fixture");
        }
        std::ostringstream contents;
        contents << stream.rdbuf();

        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = false;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        Models models { articulus::urdf::load_file(go2_urdf_path(), options), { } };
        pinocchio::urdf::buildModelFromXML(contents.str(), models.pin_model);
        models.model = models.model.with_gravity({ 0.0, 0.0, -9.81 });
        models.pin_model.gravity.linear() = Eigen::Vector3d(0.0, 0.0, -9.81);
        return models;
    }

    // One state in both models' layouts. `q_values` holds the actuated-joint positions in
    // go2_actuated_links order.
    struct State
    {
        std::array<double, 12> q_values;
        std::vector<double> q, v, a;
        std::vector<double> pin_q, pin_v, pin_a;
    };

    inline constexpr unsigned long long seed = 0x6b2f4c19ULL;
    inline constexpr int sampled_configurations = 128;

    inline std::vector<State> make_states(const Models& models)
    {
        using T = double;
        const auto& model = models.model;
        const auto& pin_model = models.pin_model;
        const std::array<T, 12> nominal_q
            = { 0.1, -0.4, -1.2, -0.15, -0.5, -1.3, 0.2, -0.35, -1.1, -0.25, -0.45, -1.0 };
        std::mt19937_64 generator(seed);
        std::uniform_real_distribution<T> velocity_distribution(-3.0, 3.0);
        std::uniform_real_distribution<T> acceleration_distribution(-4.0, 4.0);
        // The states continue the stream the configuration comparison samples its random
        // configurations from.
        std::vector<T> scratch(static_cast<std::size_t>(model.nq()));
        for (int iteration = 0; iteration < sampled_configurations; ++iteration) {
            articulus::random_configuration(model, generator, scratch.data());
        }

        std::vector<State> states;
        for (int iteration = 0; iteration < 48; ++iteration) {
            State state;
            for (std::size_t i = 0; i < state.q_values.size(); ++i) {
                if (iteration == 0) {
                    state.q_values[i] = 0.0;
                } else if (iteration == 1) {
                    state.q_values[i] = nominal_q[i];
                } else if (iteration == 2 || iteration == 3) {
                    const int body = model.body_index(go2_actuated_links[i]);
                    const T limit = iteration == 2 ? model.lower_q_limits()[model.q_index()[body]]
                                                   : model.upper_q_limits()[model.q_index()[body]];
                    state.q_values[i] = limit + (iteration == 2 ? 1e-6 : -1e-6);
                } else {
                    const int body = model.body_index(go2_actuated_links[i]);
                    const int qi = model.q_index()[body];
                    std::uniform_real_distribution<T> q_distribution(
                        model.lower_q_limits()[qi] + 1e-6, model.upper_q_limits()[qi] - 1e-6);
                    state.q_values[i] = q_distribution(generator);
                }
            }
            state.q.assign(static_cast<std::size_t>(model.nq()), T { });
            state.v.assign(static_cast<std::size_t>(model.nv()), T { });
            state.a.assign(static_cast<std::size_t>(model.nv()), T { });
            state.pin_q.assign(static_cast<std::size_t>(pin_model.nq), T { });
            state.pin_v.assign(static_cast<std::size_t>(pin_model.nv), T { });
            state.pin_a.assign(static_cast<std::size_t>(pin_model.nv), T { });
            for (std::size_t i = 0; i < go2_actuated_links.size(); ++i) {
                const int body = model.body_index(go2_actuated_links[i]);
                const pinocchio::JointIndex pin_joint
                    = pin_model.getJointId(std::string(go2_actuated_links[i]) + "_joint");
                const T v_value = iteration == 0 ? 0.0 : velocity_distribution(generator);
                const T a_value = iteration == 0 ? 0.0 : acceleration_distribution(generator);
                state.q[model.q_index()[body]] = state.q_values[i];
                state.v[model.v_index()[body]] = v_value;
                state.a[model.v_index()[body]] = a_value;
                state.pin_q[pin_model.idx_qs[pin_joint]] = state.q_values[i];
                state.pin_v[pin_model.idx_vs[pin_joint]] = v_value;
                state.pin_a[pin_model.idx_vs[pin_joint]] = a_value;
            }
            states.push_back(std::move(state));
        }
        return states;
    }

    inline Eigen::Map<const Eigen::VectorXd> map(const std::vector<double>& values)
    {
        return { values.data(), static_cast<Eigen::Index>(values.size()) };
    }

} // namespace articulus_test::pinocchio_go2
