#pragma once

// The benchmark models (a 7-DoF arm built in code and the project-local URDF assets), the
// body/frame every kinematics query targets, and the model/pose/precision loops every
// family runs inside.

#include "options.hpp"
#include "report.hpp"
#include "state.hpp"

#include <articulus/articulus.hpp>

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
#include <articulus/io/urdf.hpp>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace articulus::benchmarks
{

    template <class T> Model<T> make_arm_model()
    {
        Model<T> model;
        model.add_root();
        for (int body = 0; body < 7; ++body) {
            const Vec3<T> axis
                = body % 2 == 0 ? Vec3<T> { T(0), T(0), T(1) } : Vec3<T> { T(0), T(1), T(0) };
            const SpatialInertia<T> inertia = SpatialInertia<T>::from_com(
                T(1), { T(0.15), T(0), T(0) }, Mat3<T>::identity() * T(0.01));
            JointInfo<T> joint_info;
            joint_info.name = "link" + std::to_string(body);
            model.add_body("link" + std::to_string(body), body, JointModel<T>::revolute(axis),
                SE3<T> { SO3<T>::identity(), { T(0.3), T(0), T(0) } }, inertia,
                std::move(joint_info));
        }
        model = model.with_gravity({ T(0), T(0), T(-9.81) });
        return model;
    }

    // panda and talos load the mimic-less copies (scripts/benchmarks/strip_mimic.py) that every
    // library in the comparisons loads; the -mimic variants load the originals with their mimic
    // joints enforced. The -floating variants add a free-flyer base (the simulation family
    // skips them: its scenarios choose their own base).
    struct ModelSpec
    {
        std::string_view name;
        std::string_view label;
        std::string_view urdf; // relative to the URDF asset directory; empty for the arm
        bool mimic { false };
        bool floating { false };
        // Pinocchio 4.1 rejects Talos's mimic joints ("The parent joint of the mimic joint is
        // not in the kinematic tree").
        bool pinocchio { true };
    };

    inline constexpr std::array<ModelSpec, 11> model_specs = {
        ModelSpec { "arm", "7-DoF arm", "" },
        ModelSpec { "a1", "a1", "a1/a1.urdf" },
        ModelSpec { "g1", "g1", "g1/g1_23dof.urdf" },
        ModelSpec { "g1-floating", "g1 (floating base)", "g1/g1_23dof.urdf", false, true },
        ModelSpec { "go2", "go2", "go2/go2.urdf" },
        ModelSpec { "go2-floating", "go2 (floating base)", "go2/go2.urdf", false, true },
        ModelSpec { "panda", "panda", "panda/panda_no_mimic.urdf" },
        ModelSpec { "panda-mimic", "panda (mimic joints)", "panda/panda.urdf", true },
        ModelSpec { "talos", "talos", "talos/talos_no_mimic.urdf" },
        ModelSpec {
            "talos-floating", "talos (floating base)", "talos/talos_no_mimic.urdf", false, true },
        ModelSpec { "talos-mimic", "talos (mimic joints)", "talos/talos.urdf", true, false, false },
    };

    inline bool is_urdf(const ModelSpec& spec) { return !spec.urdf.empty(); }

    // The robot a model variant is built from (panda for panda-mimic, go2 for go2-floating), for
    // the per-robot poses, contacts, frames and forces.
    inline std::string_view robot_name(const ModelSpec& spec)
    {
        const std::string_view name = spec.name;
        return name.substr(0, name.find('-'));
    }

    // The selected models. --model all skips the URDF assets when the build has no URDF
    // loader; naming one of them explicitly is an error instead.
    inline std::vector<ModelSpec> selected_models(const Options& options, bool urdf_only = false)
    {
        std::vector<ModelSpec> result;
        for (const ModelSpec& spec : model_specs) {
            const bool named = std::find(options.models.begin(), options.models.end(), spec.name)
                != options.models.end();
            if (!options.models.empty() && !named) {
                continue;
            }
            if (urdf_only && !is_urdf(spec)) {
                continue;
            }
#if !defined(ARTICULUS_BENCHMARK_HAS_URDF)
            if (is_urdf(spec)) {
                if (named) {
                    throw std::runtime_error(
                        "URDF benchmarks are unavailable; configure with ARTICULUS_BUILD_URDF=ON");
                }
                continue;
            }
#endif
            result.push_back(spec);
        }
        return result;
    }

#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
    inline std::string urdf_path(const ModelSpec& spec)
    {
        return std::string(ARTICULUS_BENCHMARK_URDF_DIR) + "/" + std::string(spec.urdf);
    }
#endif

    // --joint-dynamics on: the same armature, damping and friction on every scalar joint, none on
    // a floating base or a ball joint.
    inline Model<double> with_benchmark_joint_dynamics(const Model<double>& model)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<double> armature(nv, 0.0), damping(nv, 0.0), friction(nv, 0.0);
        for (int body = 0; body < model.num_bodies(); ++body) {
            const ModelView<double> view = model.view();
            if (view.joint_nv[body] == 1) {
                const std::size_t coordinate = static_cast<std::size_t>(view.v_index[body]);
                armature[coordinate] = 0.05;
                damping[coordinate] = 0.1;
                friction[coordinate] = 0.1;
            }
        }
        return model.with_armature(armature).with_damping(damping).with_friction(friction, 0.1);
    }

    inline Model<double> load_model_without_joint_dynamics(
        const ModelSpec& spec, const Options& options, bool free_floating_base)
    {
        if (!is_urdf(spec)) {
            return make_arm_model<double>();
        }
#if defined(ARTICULUS_BENCHMARK_HAS_URDF)
        articulus::urdf::UrdfOptions urdf_options;
        urdf_options.merge_fixed_joints = options.merge_fixed_joints;
        urdf_options.constrain_mimic_joints = spec.mimic;
        urdf_options.free_floating_base = free_floating_base;
        return articulus::urdf::load_file(urdf_path(spec), urdf_options);
#else
        (void)options;
        (void)free_floating_base;
        throw std::runtime_error("URDF benchmarks are unavailable");
#endif
    }

    // The double-precision model; families cast it to the precision they run.
    inline Model<double> load_model(
        const ModelSpec& spec, const Options& options, bool free_floating_base)
    {
        Model<double> model = load_model_without_joint_dynamics(spec, options, free_floating_base);
        return options.joint_dynamics ? with_benchmark_joint_dynamics(model) : model;
    }

    inline Model<double> load_model(const ModelSpec& spec, const Options& options)
    {
        return load_model(spec, options, spec.floating);
    }

    // A model's nv values for every robot, in the layout of the uploads.
    template <class T> std::vector<T> values_per_robot(const std::vector<T>& values, int robots)
    {
        std::vector<T> result;
        result.reserve(values.size() * robots);
        for (int robot = 0; robot < robots; ++robot) {
            result.insert(result.end(), values.begin(), values.end());
        }
        return result;
    }

    // --parameters per-robot: `target` (a SIMD workspace or a CUDA batch) gets per-robot inertias
    // and gravity, and any armature, damping and friction, holding the model's own values.
    template <class T, class Target>
    void apply_parameter_mode(
        const Options& options, const Model<T>& model, int robots, Target& target)
    {
        if (!options.per_robot_parameters) {
            return;
        }
        std::vector<SpatialInertia<T>> inertias;
        inertias.reserve(static_cast<std::size_t>(model.num_bodies()) * robots);
        for (int robot = 0; robot < robots; ++robot) {
            inertias.insert(inertias.end(), model.inertia().begin(), model.inertia().end());
        }
        target.upload_inertias(inertias);
        target.upload_gravity(
            std::vector<Vec3<T>>(static_cast<std::size_t>(robots), model.gravity()));
        if (!model.armature().empty()) {
            target.upload_armature(values_per_robot(model.armature(), robots));
        }
        if (!model.damping().empty()) {
            target.upload_damping(values_per_robot(model.damping(), robots));
        }
        if (!model.friction().empty()) {
            target.upload_friction(values_per_robot(model.friction(), robots),
                values_per_robot(model.friction_velocity(), robots));
        }
    }

    // The body and tool frame every kinematics/Jacobian query targets: the last body with
    // a degree of freedom, plus a frame at a fixed offset from it.
    struct KinematicsTargets
    {
        int body { -1 };
        int frame { -1 };
    };

    template <class T> KinematicsTargets add_benchmark_targets(Model<T>& model)
    {
        int body = model.num_bodies() - 1;
        while (body > 0 && model.v_index()[body] < 0) {
            --body;
        }
        if (body < 0 || model.num_bodies() == 0) {
            throw std::runtime_error("Benchmark model has no body target");
        }
        const SE3<T> frame_pose { SO3<T>(Mat3<T>::rotation_z(T(0.18))),
            { T(0.12), T(-0.04), T(0.08) } };
        return { body, model.add_frame("articulus_benchmark_tool", body, frame_pose) };
    }

    // Whether the stacked contact Jacobian of `contacts` at the neutral configuration has full row
    // rank (Gram-Schmidt on its rows, in double whatever the model's precision).
    template <class T>
    bool contacts_independent(const Model<T>& model, const std::vector<Contact>& contacts)
    {
        const Model<double> model_double = model.template cast<double>();
        const ContactSet<double> set(model_double, contacts);
        const std::size_t rows = static_cast<std::size_t>(set.force_dimension());
        const std::size_t nv = static_cast<std::size_t>(model_double.nv());
        std::vector<double> q(static_cast<std::size_t>(model_double.nq()));
        model_double.neutral_configuration(q.data());
        Workspace<double> workspace(model_double);
        std::vector<double> Jc(rows * nv);
        articulus::contact_jacobian(model_double, workspace, set, q.data(), Jc.data());
        std::vector<std::vector<double>> basis;
        for (std::size_t row = 0; row < rows; ++row) {
            std::vector<double> r(nv);
            for (std::size_t column = 0; column < nv; ++column) {
                r[column] = Jc[column * rows + row];
            }
            double norm = 0.0;
            for (const double value : r) {
                norm += value * value;
            }
            const double original = std::sqrt(norm);
            for (const std::vector<double>& b : basis) {
                double dot = 0.0;
                for (std::size_t column = 0; column < nv; ++column) {
                    dot += r[column] * b[column];
                }
                for (std::size_t column = 0; column < nv; ++column) {
                    r[column] -= dot * b[column];
                }
            }
            norm = 0.0;
            for (const double value : r) {
                norm += value * value;
            }
            norm = std::sqrt(norm);
            if (norm <= 1e-8 * original || original == 0.0) {
                return false;
            }
            for (double& value : r) {
                value /= norm;
            }
            basis.push_back(std::move(r));
        }
        return true;
    }

    // The contacts of each benchmark model, in world axes: a point at each quadruped foot, a flat
    // foot (a wrench) at each humanoid sole, a point at an arm's tool. Frames G1 and the arm lack
    // are added to `model`; the arm's point sits off its last link's origin and axes (a point at
    // a joint would not move with it, which leaves the constrained dynamics without a solution).
    // Redundant contacts are refused: with velocity their acceleration constraints conflict, and
    // the forces grow without bound.
    template <class T>
    std::vector<Contact> add_benchmark_contacts(const ModelSpec& spec, Model<T>& model)
    {
        const auto point = [](int frame) {
            return Contact { frame, ContactKind::Point, ReferenceFrame::LocalWorldAligned };
        };
        const auto sole = [](int frame) {
            return Contact { frame, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned };
        };
        // A URDF link's frame, or one at its origin when --merge-fixed off keeps it a body.
        const auto site = [&](const std::string& link) {
            for (int frame = 0; frame < model.num_frames(); ++frame) {
                if (model.frame_name(frame) == link) {
                    return frame;
                }
            }
            return model.add_frame("articulus_benchmark_" + link, model.body_index(link));
        };
        std::vector<Contact> contacts;
        if (robot_name(spec) == "a1" || robot_name(spec) == "go2") {
            for (const char* foot : { "FL_foot", "FR_foot", "RL_foot", "RR_foot" }) {
                contacts.push_back(point(site(foot)));
            }
        } else if (robot_name(spec) == "g1") {
            const SE3<T> sole_pose { SO3<T>::identity(), { T(0.035), T(0), T(-0.03) } };
            for (const char* side : { "left", "right" }) {
                const std::string prefix(side);
                contacts.push_back(sole(model.add_frame(prefix + "_sole_link",
                    model.body_index(prefix + "_ankle_roll_link"), sole_pose)));
            }
        } else if (robot_name(spec) == "talos") {
            for (const char* frame : { "left_sole_link", "right_sole_link" }) {
                contacts.push_back(sole(site(frame)));
            }
        } else if (robot_name(spec) == "panda") {
            contacts.push_back(point(site("panda_ee")));
        } else if (robot_name(spec) == "arm") {
            contacts.push_back(
                point(model.add_frame("articulus_benchmark_contact", model.num_bodies() - 1,
                    SE3<T> { SO3<T>::identity(), { T(0.05), T(0.04), T(-0.12) } })));
        } else {
            throw std::runtime_error("Benchmark model has no contacts: " + std::string(spec.name));
        }
        if (!contacts_independent(model, contacts)) {
            throw std::runtime_error("Benchmark contacts are redundant: " + std::string(spec.name));
        }
        return contacts;
    }

    template <class T> struct PrecisionTag
    {
        using type = T;
    };

    // Calls function(PrecisionTag<T>{}) for each requested scalar type, double first.
    template <class Function> void for_each_precision(const Options& options, Function&& function)
    {
        if (options.precision != Precision::Float) {
            report().set_precision("double");
            function(PrecisionTag<double> { });
        }
        if (options.precision != Precision::Double) {
            report().set_precision("float");
            function(PrecisionTag<float> { });
        }
    }

    template <class T> std::string model_details(const Model<T>& model)
    {
        std::string text = std::to_string(model.nv()) + " DoF, "
            + std::to_string(model.num_bodies()) + " bodies";
        text += "; runtime validation: ";
        text += ARTICULUS_ENABLE_RUNTIME_VALIDATION ? "on" : "off";
        return text;
    }

    template <class T>
    void begin_model_section(const ModelSpec& spec, const Model<T>& model, std::string_view pose)
    {
        report().begin_section({ std::string(spec.name), std::string(spec.label), std::string(pose),
            { }, { }, model_details(model), spec.mimic, spec.pinocchio });
    }

    // Calls function(spec, model, pose) for every selected model and pose, with `model` the
    // double-precision model (benchmark targets added) and the report section already set.
    template <class Function> void for_each_model_pose(const Options& options, Function&& function)
    {
        for (const ModelSpec& spec : selected_models(options)) {
            Model<double> model = load_model(spec, options);
            const KinematicsTargets targets = add_benchmark_targets(model);
            for (const std::string_view pose :
                selected_poses(options.pose, robot_name(spec) == "go2")) {
                begin_model_section(spec, model, pose);
                function(spec, model, targets, pose);
            }
        }
    }

} // namespace articulus::benchmarks
