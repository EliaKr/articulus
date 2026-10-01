#pragma once

#include "benchmark_common.hpp"

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
#include <articulus/io/urdf.hpp>
#endif

#include <array>
#include <string>
#include <string_view>

namespace articulus::benchmarks
{

    struct UrdfAsset
    {
        std::string_view name;
        std::string_view relative_path;
    };

    inline constexpr std::array<UrdfAsset, 5> urdf_assets = {
        UrdfAsset { "a1", "a1/a1.urdf" },
        UrdfAsset { "g1", "g1/g1_23dof.urdf" },
        UrdfAsset { "go2", "go2/go2.urdf" },
        UrdfAsset { "panda", "panda/panda.urdf" },
        UrdfAsset { "talos", "talos/talos.urdf" },
    };

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
    inline std::string urdf_asset_path(const UrdfAsset& asset)
    {
        return std::string(ARTICULUS_BENCHMARK_URDF_DIR) + "/" + std::string(asset.relative_path);
    }

    inline Model<double> load_urdf_asset(const UrdfAsset& asset, bool merge_fixed_joints,
        bool free_floating_base = false, bool constrain_mimic = false)
    {
        articulus::urdf::UrdfOptions options;
        options.merge_fixed_joints = merge_fixed_joints;
        options.allow_mimic_joints = true;
        options.constrain_mimic_joints = constrain_mimic;
        options.free_floating_base = free_floating_base;
        return articulus::urdf::load_file(urdf_asset_path(asset), options);
    }

    template <class T>
    inline Model<T> load_urdf_asset_as(const UrdfAsset& asset, bool merge_fixed_joints,
        bool free_floating_base = false, bool constrain_mimic = false)
    {
        return load_urdf_asset(
                   asset, merge_fixed_joints, free_floating_base, constrain_mimic)
            .template cast<T>();
    }
#endif

} // namespace articulus::benchmarks
