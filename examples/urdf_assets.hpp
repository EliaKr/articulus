#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace articulus::examples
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

    inline const UrdfAsset& find_urdf_asset(std::string_view name)
    {
        for (const UrdfAsset& asset : urdf_assets) {
            if (asset.name == name) {
                return asset;
            }
        }
        throw std::invalid_argument("unknown URDF asset: " + std::string(name));
    }

    inline std::string urdf_asset_path(const UrdfAsset& asset)
    {
#if defined(ARTICULUS_EXAMPLE_URDF_DIR)
        return std::string(ARTICULUS_EXAMPLE_URDF_DIR) + "/" + std::string(asset.relative_path);
#else
        return std::string("assets/urdf/") + std::string(asset.relative_path);
#endif
    }

} // namespace articulus::examples
