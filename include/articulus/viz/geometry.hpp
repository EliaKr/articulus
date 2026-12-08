#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/transform.hpp>

#include <array>
#include <string>
#include <vector>

namespace articulus::viz
{

    /// Primitive or mesh geometry kind for a `VisualShape`.
    enum class ShapeKind
    {
        Mesh, ///< Triangle mesh loaded from `VisualShape::mesh_path`.
        Box, ///< Axis-aligned box with full extents `VisualShape::box_size`.
        Cylinder, ///< Cylinder along local z with `VisualShape::radius` and `VisualShape::length`.
        Cone, ///< Cone along local z (base at `-length/2` with `VisualShape::radius`, apex at
              ///< `+length/2`).
        Sphere ///< Sphere with `VisualShape::radius`.
    };

    /// One `<visual>` or `<collision>` entry from a URDF `<link>`.
    ///
    /// `origin` is the shape's pose relative to its body. Only the fields relevant to `kind`
    /// are populated; the rest keep their defaults.
    struct VisualShape
    {
        ShapeKind kind { ShapeKind::Box }; ///< Geometry kind.
        SE3<double> origin { }; ///< Shape pose relative to its body frame.

        /// Mesh only: absolute on-disk path resolved relative to the URDF file's directory.
        /// `package://` URIs are not resolved and are kept as-is.
        std::string mesh_path;
        Vec3<double> mesh_scale { 1.0, 1.0, 1.0 }; ///< Per-axis scale factor for `ShapeKind::Mesh`.

        Vec3<double> box_size { }; ///< Full extents `(x, y, z)` for `ShapeKind::Box`.
        double radius {
            0.0
        }; ///< Radius for `ShapeKind::Cylinder`, `ShapeKind::Cone` and `ShapeKind::Sphere`.
        double length {
            0.0
        }; ///< Length along local z for `ShapeKind::Cylinder` and `ShapeKind::Cone`.

        /// True when a URDF `<material>` color was resolved (visual geometry only; always
        /// false for collision geometry).
        bool has_color { false };
        std::array<double, 4> color { 1.0, 1.0, 1.0,
            1.0 }; ///< RGBA color with components in `[0, 1]`.
    };

    /// Visual or collision geometry attached to one `Model` body.
    struct BodyVisuals
    {
        int body { -1 }; ///< Body index in the matched `Model`.
        std::string name; ///< URDF link name (equal to the body's name).
        std::vector<VisualShape> shapes; ///< Shapes attached to this body.
    };

    /// Load `<visual>` geometry from a URDF file and match links to bodies of `model` by name.
    ///
    /// Re-scans the URDF for mesh/box/cylinder/sphere elements, their `<origin>` poses, and
    /// `<material>` colors. Links not present in `model` (for example, those merged into a fixed
    /// parent when `merge_fixed_joints` is enabled) are skipped.
    /// @param urdf_path Path to the `.urdf` file.
    /// @param model Model previously loaded from `urdf_path` with `articulus::urdf::load_file`.
    /// @return One `BodyVisuals` entry per matched body.
    std::vector<BodyVisuals> load_urdf_visual_geometry(
        const std::string& urdf_path, const Model<double>& model);

    /// Load `<collision>` geometry from a URDF file and match links to bodies of `model` by name.
    ///
    /// Same as `load_urdf_visual_geometry`, scanning `<collision>` elements instead of `<visual>`
    /// (every shape's `has_color` is false). Useful for inspecting simplified proxy geometry.
    /// @param urdf_path Path to the `.urdf` file.
    /// @param model Model previously loaded from `urdf_path` with `articulus::urdf::load_file`.
    /// @return One `BodyVisuals` entry per matched body.
    std::vector<BodyVisuals> load_urdf_collision_geometry(
        const std::string& urdf_path, const Model<double>& model);

} // namespace articulus::viz
