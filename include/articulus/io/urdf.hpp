#pragma once

// clang-format off
/**
 * @file urdf.hpp
 * @brief Optional TinyXML2-backed URDF model-loading interface.
 *
 * The parser is built as the separate `articulus_urdf` target; the dependency
 * is not part of the header-only core.
 */
// clang-format on

#include <articulus/model/model.hpp>

#include <string>
#include <string_view>

namespace articulus::urdf
{

    struct UrdfOptions
    {
        // Fixed-connected link components are collapsed by default. Every
        // removed link remains available as a frame in the resulting model.
        bool merge_fixed_joints { true };

        // Geometry origins are coordinate frames even though geometry payloads
        // are intentionally outside the current model API.
        bool add_visual_frames { true };
        bool add_collision_frames { true };
        bool add_inertial_frames { false };

        // The core model currently has independent joint coordinates only.
        // When enabled, mimic declarations are accepted and their source
        // relation remains informational; the dependent coordinate is not
        // enforced by the algorithms yet.
        bool allow_mimic_joints { false };

        // Replace the implicit fixed root with an SE(3) free-floating base.
        // An explicit floating joint at the URDF root is preserved and does
        // not cause a second floating joint to be inserted.
        bool free_floating_base { false };
    };

    // URDF loading is intentionally kept outside the dependency-free core. The
    // implementation is linked only when the optional TinyXML2 target is built.
    Model<double> parse(std::string_view xml, const UrdfOptions& options = { });
    Model<double> load_file(const std::string& path, const UrdfOptions& options = { });

} // namespace articulus::urdf
