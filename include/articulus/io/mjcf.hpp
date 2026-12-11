#pragma once

// clang-format off
/**
 * @file mjcf.hpp
 * @brief Optional TinyXML2-backed MuJoCo XML (MJCF) model-loading interface.
 *
 * The parser is built alongside the TinyXML2-backed `articulus_urdf` archive
 * (also aliased as `articulus::mjcf`); TinyXML2 is not part of the header-only core.
 */
// clang-format on

#include <articulus/model/model.hpp>

#include <string>
#include <string_view>

namespace articulus::mjcf
{

    /// Options controlling how an MJCF (`<mujoco>`) description is converted into a
    /// `Model<double>`.
    struct MjcfOptions
    {
        /// Collapse fixed-connected body subtrees by default; every removed body remains
        /// available as a named frame in the resulting model.
        bool merge_fixed_joints { true };

        /// Add coordinate frames for `<site>` elements (the MJCF equivalent of sensor/EE frames).
        bool add_site_frames { true };
        /// Add coordinate frames for named `<geom>` elements.
        bool add_geom_frames { false };
        /// Add coordinate frames for explicit `<inertial>` origins.
        bool add_inertial_frames { false };

        /// Accept linear `<equality><joint joint1="m" joint2="s" polycoef="a0 a1 0 0 0"/>`
        /// constraints while keeping the dependent joint as an independent coordinate.
        bool allow_mimic_joints { false };

        /// Enforce linear `<equality><joint>` constraints as mimic joints (`q1 = a1 * q2 + a0`)
        /// via `Model::add_mimic_body`. Takes precedence over `allow_mimic_joints`.
        bool constrain_mimic_joints { false };

        /// Replace a fixed root body with an `SE(3)` free-floating base. An explicit
        /// `<freejoint/>` or `<joint type="free"/>` on the root body is preserved without
        /// inserting a second one.
        bool free_floating_base { false };

        /// Apply non-zero `<joint armature="..."/>` values directly to `Model::armature`.
        bool apply_armature { true };

        /// Apply `<joint damping="..."/>` and `<joint frictionloss="..."/>` directly to the
        /// model's active joint dynamics (using `friction_velocity_scale`). When `false`
        /// (default, matching `UrdfOptions`), they are stored descriptively on `JointInfo` and
        /// can be activated later via `Model::with_joint_info_dynamics`.
        bool apply_joint_dynamics { false };

        /// Smooth Coulomb friction velocity scale (rad/s or m/s) used when `apply_joint_dynamics`
        /// is `true` and at least one joint has `frictionloss > 0`.
        double friction_velocity_scale { 0.05 };

        /// Reject a model whose joint-space inertia is singular (`check_joint_space_inertia`).
        /// Turn off to load kinematics-only models.
        bool check_inertia { true };
    };

    /// Parse an MJCF XML string into a `Model<double>`.
    ///
    /// Note: `<include file="..."/>` tags with relative paths require `load_file` (or an explicit
    /// base directory); `parse` resolves `<include>` paths relative to the current working
    /// directory.
    /// @param xml MJCF document contents.
    /// @param options Parsing and model-construction options.
    /// @return Constructed `Model<double>`.
    Model<double> parse(std::string_view xml, const MjcfOptions& options = { });

    /// Load and parse an MJCF file from disk into a `Model<double>`.
    ///
    /// Resolves `<include file="..."/>` tags relative to the directory of `path`.
    /// @param path Filesystem path to the `.xml` MJCF file.
    /// @param options Parsing and model-construction options.
    /// @return Constructed `Model<double>`.
    Model<double> load_file(const std::string& path, const MjcfOptions& options = { });

} // namespace articulus::mjcf
