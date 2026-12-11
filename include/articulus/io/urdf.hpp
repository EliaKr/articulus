#pragma once

// clang-format off
/**
 * @file urdf.hpp
 * @brief Optional TinyXML2-backed URDF model-loading interface.
 *
 * The parser is built as the separate `articulus_io` (`articulus::io`) target; the dependency
 * is not part of the header-only core.
 */
// clang-format on

#include <articulus/model/model.hpp>

#include <string>
#include <string_view>

namespace articulus::urdf
{

    /// Options controlling how a URDF description is converted into a `Model<double>`.
    struct UrdfOptions
    {
        /// Collapse fixed-connected link components by default; every removed link remains
        /// available as a frame in the resulting model.
        bool merge_fixed_joints { true };

        /// Add coordinate frames for `<visual>` origins (geometry payloads stay outside `Model`).
        bool add_visual_frames { true };
        /// Add coordinate frames for `<collision>` origins.
        bool add_collision_frames { true };
        /// Add coordinate frames for `<inertial>` origins.
        bool add_inertial_frames { false };

        /// Accept `<mimic>` tags while treating the dependent joint as an ordinary independent
        /// coordinate (the mimic relation remains informational).
        bool allow_mimic_joints { false };

        /// Enforce `<mimic joint="j" multiplier="k" offset="b"/>` as the constraint
        /// `q = k * q_j + b` (`Model::add_mimic_body`): the dependent joint owns no coordinates
        /// and algorithms fold it into its source. Takes precedence over `allow_mimic_joints`.
        /// Only scalar joints can mimic or be mimicked.
        bool constrain_mimic_joints { false };

        /// Replace the implicit fixed root with an `SE(3)` free-floating base. An explicit
        /// floating joint at the URDF root is preserved without inserting a second one.
        bool free_floating_base { false };

        /// Reject a model whose joint-space inertia is singular (for example, a link without
        /// `<inertial>` on a moving joint, where dynamics return NaN; see
        /// `check_joint_space_inertia`). Turn it off to load such a model for kinematics only.
        bool check_inertia { true };
    };

    /// Parse a URDF XML string into a `Model<double>`.
    ///
    /// Linked only when the optional `articulus::io` TinyXML2 target is built.
    /// @param xml URDF document contents.
    /// @param options Parsing and model-construction options.
    /// @return Constructed `Model<double>`.
    Model<double> parse(std::string_view xml, const UrdfOptions& options = { });

    /// Load and parse a URDF file from disk into a `Model<double>`.
    ///
    /// Linked only when the optional `articulus::io` TinyXML2 target is built.
    /// @param path Filesystem path to the `.urdf` file.
    /// @param options Parsing and model-construction options.
    /// @return Constructed `Model<double>`.
    Model<double> load_file(const std::string& path, const UrdfOptions& options = { });

} // namespace articulus::urdf
