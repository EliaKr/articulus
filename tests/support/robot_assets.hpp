#pragma once

#include <articulus/algorithm/configuration.hpp>
#include <articulus/io/urdf.hpp>

#include <array>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace articulus_test::robot_assets
{

    struct Asset
    {
        std::string_view name;
        std::string_view relative_path;
        bool free_floating_base;
    };

    inline constexpr std::array<Asset, 2> representative_assets = {
        Asset { "go2", "go2/go2.urdf", true },
        Asset { "panda", "panda/panda.urdf", false },
    };

    inline std::string path(const Asset& asset)
    {
        return std::string(ARTICULUS_ASSET_URDF_DIR) + "/" + std::string(asset.relative_path);
    }

    template <class T> articulus::Model<T> load(const Asset& asset)
    {
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = true;
        options.add_visual_frames = false;
        options.add_collision_frames = false;
        options.allow_mimic_joints = true;
        options.free_floating_base = asset.free_floating_base;
        const articulus::Model<double> parsed = articulus::urdf::load_file(path(asset), options);
        return parsed.template cast<T>();
    }

    template <class T>
    void set_scalar_joint(
        const articulus::Model<T>& model, std::vector<T>& q, std::string_view body_name, T value)
    {
        const int body = model.body_index(std::string(body_name));
        const int qi = model.q_index()[body];
        if (qi < 0 || model.joint_models()[body].nq() != 1) {
            throw std::runtime_error(
                "Asset pose references a non-scalar joint: " + std::string(body_name));
        }
        q[static_cast<std::size_t>(qi)] = value;
    }

    template <class T>
    std::vector<T> representative_configuration(
        const Asset& asset, const articulus::Model<T>& model)
    {
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        if (asset.name == "go2") {
            model.zero_configuration(q.data());
            if (model.num_bodies() <= 1 || model.q_index()[1] < 0
                || model.joint_models()[1].nq() != 7 || model.joint_models()[1].nv() != 6) {
                throw std::runtime_error("Go2 asset did not load with a free-floating base");
            }
            // The free-floating configuration is [quaternion, translation,
            // joints]. Put the base above the ground and use a standing leg
            // posture that remains within the URDF joint limits.
            q[static_cast<std::size_t>(model.q_index()[1] + 6)] = T(0.35);
            for (const char* leg : { "FL", "FR", "RL", "RR" }) {
                set_scalar_joint(model, q, std::string(leg) + "_hip", T(0));
                set_scalar_joint(model, q, std::string(leg) + "_thigh", T(0.8));
                set_scalar_joint(model, q, std::string(leg) + "_calf", T(-1.5));
            }
        } else if (asset.name == "panda") {
            model.neutral_configuration(q.data());
        } else {
            throw std::invalid_argument("Unknown representative asset: " + std::string(asset.name));
        }
        if (!articulus::is_configuration_valid(model, q.data())) {
            throw std::runtime_error(
                "Representative asset configuration is invalid: " + std::string(asset.name));
        }
        return q;
    }

    template <class T, class Generator>
    std::vector<T> random_configuration(
        const articulus::Model<T>& model, Generator& generator, T range = T(0.25))
    {
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        articulus::random_configuration(model, generator, q.data(), range);
        if (!articulus::is_configuration_valid(model, q.data())) {
            throw std::runtime_error("Random asset configuration is invalid");
        }
        return q;
    }

} // namespace articulus_test::robot_assets
