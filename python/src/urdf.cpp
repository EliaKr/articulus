#include "model.hpp"

#if defined(ARTICULUS_PYTHON_HAS_URDF)
#include <articulus/io/urdf.hpp>
#endif

namespace articulus_py
{

    void bind_urdf(nb::module_& m, nb::class_<PyModel<double>>& model64)
    {
#if defined(ARTICULUS_PYTHON_HAS_URDF)
        (void)model64;
        const auto options_from
            = [](bool merge_fixed_joints, bool add_visual_frames, bool add_collision_frames,
                  bool add_inertial_frames, bool allow_mimic_joints, bool constrain_mimic_joints,
                  bool free_floating_base, bool check_inertia) {
                  articulus::urdf::UrdfOptions options;
                  options.merge_fixed_joints = merge_fixed_joints;
                  options.add_visual_frames = add_visual_frames;
                  options.add_collision_frames = add_collision_frames;
                  options.add_inertial_frames = add_inertial_frames;
                  options.allow_mimic_joints = allow_mimic_joints;
                  options.constrain_mimic_joints = constrain_mimic_joints;
                  options.free_floating_base = free_floating_base;
                  options.check_inertia = check_inertia;
                  return options;
              };
        // The keyword arguments mirror articulus::urdf::UrdfOptions.
        m.def(
            "parse_urdf",
            [options_from](const std::string& xml, bool merge_fixed_joints, bool add_visual_frames,
                bool add_collision_frames, bool add_inertial_frames, bool allow_mimic_joints,
                bool constrain_mimic_joints, bool free_floating_base, bool check_inertia) {
                return std::make_unique<PyModel<double>>(articulus::urdf::parse(xml,
                    options_from(merge_fixed_joints, add_visual_frames, add_collision_frames,
                        add_inertial_frames, allow_mimic_joints, constrain_mimic_joints,
                        free_floating_base, check_inertia)));
            },
            "xml"_a, nb::kw_only(), "merge_fixed_joints"_a = true, "add_visual_frames"_a = true,
            "add_collision_frames"_a = true, "add_inertial_frames"_a = false,
            "allow_mimic_joints"_a = false, "constrain_mimic_joints"_a = false,
            "free_floating_base"_a = false, "check_inertia"_a = true,
            "Build a float64 Model from URDF text (see UrdfOptions for the keyword arguments).");
        m.def(
            "load_urdf",
            [options_from](const std::string& path, bool merge_fixed_joints, bool add_visual_frames,
                bool add_collision_frames, bool add_inertial_frames, bool allow_mimic_joints,
                bool constrain_mimic_joints, bool free_floating_base, bool check_inertia) {
                return std::make_unique<PyModel<double>>(articulus::urdf::load_file(path,
                    options_from(merge_fixed_joints, add_visual_frames, add_collision_frames,
                        add_inertial_frames, allow_mimic_joints, constrain_mimic_joints,
                        free_floating_base, check_inertia)));
            },
            "path"_a, nb::kw_only(), "merge_fixed_joints"_a = true, "add_visual_frames"_a = true,
            "add_collision_frames"_a = true, "add_inertial_frames"_a = false,
            "allow_mimic_joints"_a = false, "constrain_mimic_joints"_a = false,
            "free_floating_base"_a = false, "check_inertia"_a = true,
            "Load a URDF file into a float64 Model.");
        m.attr("has_urdf") = true;
#else
        (void)model64;
        m.attr("has_urdf") = false;
#endif
    }

} // namespace articulus_py
