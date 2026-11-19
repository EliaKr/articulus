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

        // Accept <mimic> tags but treat the dependent joint as an ordinary
        // independent coordinate; the relation stays informational.
        bool allow_mimic_joints { false };

        // Enforce <mimic joint="j" multiplier="k" offset="b"/> as the
        // constraint q = k q_j + b (Model::add_mimic_body): the dependent joint
        // gets no coordinates of its own and algorithms that support mimic
        // joints fold it into its source. Takes precedence over
        // allow_mimic_joints. Only scalar joints can mimic or be mimicked.
        bool constrain_mimic_joints { false };

        // Replace the implicit fixed root with an SE(3) free-floating base.
        // An explicit floating joint at the URDF root is preserved and does
        // not cause a second floating joint to be inserted.
        bool free_floating_base { false };

        // Reject a model whose joint-space inertia is singular, such as a link without
        // <inertial> on a moving joint, for which the dynamics algorithms return NaN (see
        // check_joint_space_inertia). Turn it off to load such a model for kinematics only.
        bool check_inertia { true };
    };

    // URDF loading is intentionally kept outside the dependency-free core. The
    // implementation is linked only when the optional TinyXML2 target is built.
    Model<double> parse(std::string_view xml, const UrdfOptions& options = { });
    Model<double> load_file(const std::string& path, const UrdfOptions& options = { });

} // namespace articulus::urdf
