#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/transform.hpp>

#include <array>
#include <string>
#include <vector>

namespace articulus::viz
{

    enum class ShapeKind
    {
        Mesh,
        Box,
        Cylinder,
        Sphere
    };

    // One <visual> or <collision> entry from a URDF <link>. `origin` is the
    // shape's pose relative to its body. Only the fields relevant to `kind`
    // are populated; the rest keep their defaults.
    struct VisualShape
    {
        ShapeKind kind { ShapeKind::Box };
        SE3<double> origin { };

        // Mesh only: an absolute on-disk path, resolved relative to the URDF
        // file's directory. package:// URIs are not resolved (none of the
        // Articulus fixtures use them); such paths are kept as-is and will
        // simply fail to resolve to a file.
        std::string mesh_path;
        Vec3<double> mesh_scale { 1.0, 1.0, 1.0 };

        Vec3<double> box_size { }; // Box: full extents (URDF <box size="...">)
        double radius { 0.0 }; // Cylinder / Sphere
        double length { 0.0 }; // Cylinder

        // Visual only (URDF <material>, inline <color> or a name resolved
        // against the <robot>'s top-level <material> declarations).
        // Collision geometry never carries one - URDF has no <material>
        // under <collision> - so this stays unset there.
        bool has_color { false };
        std::array<double, 4> color { 1.0, 1.0, 1.0, 1.0 }; // rgba, each in [0, 1]
    };

    // The geometry (visual or collision, depending on which function
    // produced it) attached to one Model body. `body` indexes the same
    // Model this was matched against; `name` is the URDF link name (equal
    // to the body's name, kept here since Model<T> does not expose body
    // names by index).
    struct BodyVisuals
    {
        int body { -1 };
        std::string name;
        std::vector<VisualShape> shapes;
    };

    // Re-scans a URDF file directly for <visual> geometry (mesh/box/cylinder/
    // sphere, each with its <origin>, plus any <material> color) and matches
    // every <link> it finds to the body index `model` assigned it, by link
    // name == body name (the convention articulus::urdf::load_file uses).
    //
    // This is intentionally independent of articulus::urdf::parse: geometry
    // payloads are outside the core Model<T> API by design (see
    // articulus/io/urdf.hpp), so this lives only in the optional viewer
    // target and re-reads the file itself. `model` should therefore be the
    // Model produced by loading `urdf_path` with articulus::urdf::load_file;
    // links that are not present in `model` (e.g. merged into a fixed parent
    // by MergeFixedJoints) are silently skipped.
    std::vector<BodyVisuals> load_urdf_visual_geometry(
        const std::string& urdf_path, const Model<double>& model);

    // Same as load_urdf_visual_geometry, but scans each <link>'s <collision>
    // elements instead of <visual> (URDF <material> does not apply to
    // <collision>, so every shape's has_color is always false here). Useful
    // for sanity-checking the simplified proxy geometry a physics/planning
    // pipeline actually collides against, alongside or instead of the
    // (often much heavier) visual meshes.
    std::vector<BodyVisuals> load_urdf_collision_geometry(
        const std::string& urdf_path, const Model<double>& model);

} // namespace articulus::viz
