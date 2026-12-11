#include "model.hpp"

namespace articulus_py
{

    namespace
    {
        template <class T> using Inertia = articulus::SpatialInertia<T>;

        template <class T> nb::object vec3_to_array(const articulus::Vec3<T>& value)
        {
            Owned<T> buffer(3);
            buffer.data()[0] = value.x;
            buffer.data()[1] = value.y;
            buffer.data()[2] = value.z;
            return make_vector(buffer, 3);
        }

        template <class T> nb::object mat3_to_array(const articulus::Mat3<T>& value)
        {
            Owned<T> buffer(9);
            for (int i = 0; i < 9; ++i) {
                buffer.data()[i] = value.v[i];
            }
            return make_matrix(buffer, 3, 3, false);
        }

        template <class T> articulus::Mat3<T> to_mat3(const In2<T>& value, const char* name)
        {
            require(value.shape(0) == 3 && value.shape(1) == 3,
                std::string(name) + " must be a 3x3 matrix");
            const T* m = value.data();
            return { m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8] };
        }

        template <class T>
        articulus::JointInfo<T> make_info(std::optional<std::pair<T, T>> position_limits,
            std::optional<T> velocity_limit, std::optional<T> effort_limit,
            std::optional<T> damping, std::optional<T> friction)
        {
            articulus::JointInfo<T> info;
            if (position_limits) {
                info.limits.has_position_limits = true;
                info.limits.position_lower = position_limits->first;
                info.limits.position_upper = position_limits->second;
            }
            if (velocity_limit) {
                info.limits.has_velocity_limit = true;
                info.limits.velocity = *velocity_limit;
            }
            if (effort_limit) {
                info.limits.has_effort_limit = true;
                info.limits.effort = *effort_limit;
            }
            if (damping) {
                info.has_damping = true;
                info.damping = *damping;
            }
            if (friction) {
                info.has_friction = true;
                info.friction = *friction;
            }
            return info;
        }

        template <class T> nb::list names_of(const articulus::Model<T>& model, bool frames)
        {
            nb::list names;
            if (frames) {
                for (int i = 0; i < model.num_frames(); ++i) {
                    names.append(nb::str(model.frame_name(i).c_str()));
                }
            } else {
                for (int i = 0; i < model.num_bodies(); ++i) {
                    names.append(nb::str(model.body_name(i).c_str()));
                }
            }
            return names;
        }

        template <class T, class Integer> nb::object int_array(const std::vector<Integer>& values)
        {
            Owned<std::int32_t> buffer(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                buffer.data()[i] = static_cast<std::int32_t>(values[i]);
            }
            return make_vector(buffer, values.size());
        }

        // The variant tag of a joint, by name, for callers that need to know whether a body's
        // configuration block needs manifold-aware treatment (e.g. articulus.torch.Configuration):
        // ambient and tangent coordinates coincide 1:1 for every kind except "so3", "se2" and
        // "se3".
        template <class T> const char* joint_kind_name(const articulus::JointModelView<T>& joint)
        {
            return std::visit(
                [](const auto& j) -> const char* {
                    using J = std::decay_t<decltype(j)>;
                    if constexpr (std::is_same_v<J, articulus::FixedJoint<T>>) {
                        return "fixed";
                    } else if constexpr (std::is_same_v<J, articulus::RevoluteJoint<T>>) {
                        return "revolute";
                    } else if constexpr (std::is_same_v<J, articulus::ContinuousRotationJoint<T>>) {
                        return "continuous";
                    } else if constexpr (std::is_same_v<J, articulus::PrismaticJoint<T>>) {
                        return "prismatic";
                    } else if constexpr (std::is_same_v<J, articulus::Translation3Joint<T>>) {
                        return "translation3";
                    } else if constexpr (std::is_same_v<J, articulus::ScrewJoint<T>>) {
                        return "screw";
                    } else if constexpr (std::is_same_v<J, articulus::CylindricalJoint<T>>) {
                        return "cylindrical";
                    } else if constexpr (std::is_same_v<J, articulus::SO2Joint<T>>) {
                        return "so2";
                    } else if constexpr (std::is_same_v<J, articulus::SO3Joint<T>>) {
                        return "so3";
                    } else if constexpr (std::is_same_v<J, articulus::SE2Joint<T>>) {
                        return "se2";
                    } else {
                        static_assert(std::is_same_v<J, articulus::SE3Joint<T>>);
                        return "se3";
                    }
                },
                joint.model);
        }

        template <class T> nb::object real_array(const std::vector<T>& values)
        {
            Owned<T> buffer(values.size());
            std::copy(values.begin(), values.end(), buffer.data());
            return make_vector(buffer, values.size());
        }
    } // namespace

    template <class T> nb::class_<PyModel<T>> bind_model(nb::module_& m, const char* suffix)
    {
        using articulus::JointModel;
        const auto name = [&](const char* base) { return std::string(base) + suffix; };

        nb::class_<Inertia<T>>(m, name("Inertia").c_str(),
            "Rigid-body inertia: mass, center of mass and rotational inertia about the center of "
            "mass, all in the body frame.")
            .def(
                "__init__",
                [](Inertia<T>* self, T mass, const In1<T>& com, const In2<T>& inertia_com) {
                    new (self) Inertia<T>(Inertia<T>::from_com(
                        mass, to_vec3(com, "com"), to_mat3(inertia_com, "inertia_com")));
                },
                "mass"_a, "com"_a, "inertia_com"_a)
            .def(
                "__init__", [](Inertia<T>* self) { new (self) Inertia<T>(); },
                "A massless inertia (zero mass, center and rotational inertia).")
            .def_prop_ro("mass", [](const Inertia<T>& self) { return self.mass; })
            .def_prop_ro("com", [](const Inertia<T>& self) { return vec3_to_array(self.center); })
            .def_prop_ro("inertia_com",
                [](const Inertia<T>& self) { return mat3_to_array(self.inertia_com); });

        nb::class_<JointModel<T>>(m, name("Joint").c_str(),
            "A joint family (revolute, prismatic, SO(3), SE(3), ...). Build one with the static "
            "constructors.")
            .def_static("fixed", [] { return JointModel<T>::fixed(); })
            .def_static(
                "revolute",
                [](const In1<T>& axis) { return JointModel<T>::revolute(to_vec3(axis, "axis")); },
                "axis"_a)
            .def_static(
                "continuous",
                [](const In1<T>& axis) {
                    return JointModel<T>::continuous_rotation(to_vec3(axis, "axis"));
                },
                "axis"_a)
            .def_static(
                "prismatic",
                [](const In1<T>& axis) { return JointModel<T>::prismatic(to_vec3(axis, "axis")); },
                "axis"_a)
            .def_static(
                "screw",
                [](const In1<T>& axis, T pitch) {
                    return JointModel<T>::screw(to_vec3(axis, "axis"), pitch);
                },
                "axis"_a, "pitch"_a)
            .def_static(
                "cylindrical",
                [](const In1<T>& axis) {
                    return JointModel<T>::cylindrical(to_vec3(axis, "axis"));
                },
                "axis"_a)
            .def_static("translation3", [] { return JointModel<T>::translation3(); })
            .def_static("so2", [] { return JointModel<T>::so2(); })
            .def_static("so3", [] { return JointModel<T>::so3(); })
            .def_static("se2", [] { return JointModel<T>::se2(); })
            .def_static("se3", [] { return JointModel<T>::se3(); })
            .def_prop_ro("nq", [](const JointModel<T>& self) { return self.view().nq(); })
            .def_prop_ro("nv", [](const JointModel<T>& self) { return self.view().nv(); });

        using Handle = PyModel<T>;
        nb::class_<Handle> model_class(m, name("Model").c_str(),
            "A rooted tree of bodies and joints (the robot description). Build it with "
            "add_root / add_body / add_frame, or load a URDF. Body 0 is the fixed universe.");
        model_class.def(nb::init<>())
            .def(
                "add_root",
                [](Handle& self, const std::string& body_name) {
                    self.invalidate();
                    return self.model.add_root(body_name);
                },
                "name"_a = "universe", "Add the fixed universe (body 0).")
            .def(
                "add_free_floating_base",
                [](Handle& self, const std::string& body_name,
                    const std::optional<Inertia<T>>& inertia) {
                    self.invalidate();
                    return self.model.add_free_floating_base(
                        body_name, inertia ? *inertia : Inertia<T> { });
                },
                "name"_a = "base", "inertia"_a = nb::none(),
                "Add the universe and a 6-DoF (SE(3)) floating base body; returns its index.")
            .def(
                "add_body",
                [](Handle& self, const std::string& body_name, int parent,
                    const JointModel<T>& joint, const In2<T>& placement,
                    const std::optional<Inertia<T>>& inertia,
                    std::optional<std::pair<T, T>> position_limits, std::optional<T> velocity_limit,
                    std::optional<T> effort_limit, std::optional<T> damping,
                    std::optional<T> friction) {
                    self.invalidate();
                    return self.model.add_body(body_name, parent, joint,
                        to_se3(placement, "placement"), inertia ? *inertia : Inertia<T> { },
                        make_info<T>(
                            position_limits, velocity_limit, effort_limit, damping, friction));
                },
                "name"_a, "parent"_a, "joint"_a, "placement"_a, "inertia"_a = nb::none(),
                nb::kw_only(), "position_limits"_a = nb::none(), "velocity_limit"_a = nb::none(),
                "effort_limit"_a = nb::none(), "damping"_a = nb::none(), "friction"_a = nb::none(),
                "Add a body below `parent` with `joint` and the 4x4 `placement` (child to parent "
                "at the zero configuration); returns its index.")
            .def(
                "add_mimic_body",
                [](Handle& self, const std::string& body_name, int parent,
                    const JointModel<T>& joint, const In2<T>& placement, int source_body,
                    T multiplier, T offset, const std::optional<Inertia<T>>& inertia) {
                    self.invalidate();
                    return self.model.add_mimic_body(body_name, parent, joint,
                        to_se3(placement, "placement"), source_body, multiplier, offset,
                        inertia ? *inertia : Inertia<T> { });
                },
                "name"_a, "parent"_a, "joint"_a, "placement"_a, "source_body"_a, "multiplier"_a,
                "offset"_a, "inertia"_a = nb::none(),
                "Add a scalar joint slaved to the joint of `source_body`: q = multiplier * "
                "q_source + offset. It owns no coordinates.")
            .def(
                "add_frame",
                [](Handle& self, const std::string& frame_name, int parent_body,
                    const std::optional<In2<T>>& placement) {
                    self.invalidate();
                    return self.model.add_frame(frame_name, parent_body,
                        placement ? to_se3(*placement, "placement")
                                  : articulus::SE3<T>::identity());
                },
                "name"_a, "parent_body"_a, "placement"_a = nb::none(),
                "Attach a named frame to a body (4x4 pose in the body frame); returns its index.")
            .def_prop_ro(
                "_topology", [](const Handle& self) { return self.topology; },
                "Private (articulus.torch): counts this model's structural changes, which "
                "invalidate the workspaces sized for it.")
            .def_prop_ro(
                "gravity", [](const Handle& self) { return vec3_to_array(self.model.gravity()); })
            .def(
                "with_gravity",
                [](const Handle& self, const In1<T>& value) {
                    return new Handle(self.model.with_gravity(to_vec3(value, "gravity")));
                },
                "gravity"_a, "A copy of this model with another world gravity vector.")
            .def(
                "with_armature",
                [](const Handle& self, const In1<T>& armature) {
                    return new Handle(self.model.with_armature(
                        std::vector<T>(armature.data(), armature.data() + armature.size())));
                },
                "armature"_a,
                "A copy of this model with rotor inertia: armature[i] is added to entry (i, i) of "
                "the mass matrix.")
            .def(
                "with_damping",
                [](const Handle& self, const In1<T>& damping) {
                    return new Handle(self.model.with_damping(
                        std::vector<T>(damping.data(), damping.data() + damping.size())));
                },
                "damping"_a,
                "A copy of this model with viscous joint friction: the torque of a motion grows by "
                "damping[i] * v[i].")
            .def(
                "with_friction",
                [](const Handle& self, const In1<T>& friction, const In1<T>& velocity_scale) {
                    return new Handle(self.model.with_friction(
                        std::vector<T>(friction.data(), friction.data() + friction.size()),
                        std::vector<T>(
                            velocity_scale.data(), velocity_scale.data() + velocity_scale.size())));
                },
                "friction"_a, "velocity_scale"_a,
                "A copy of this model with smooth Coulomb joint friction: the torque of a motion "
                "grows by friction[i] * v / sqrt(v * v + velocity_scale[i] ** 2). A smaller scale "
                "is closer to true Coulomb friction but stiffer.")
            .def(
                "with_friction",
                [](const Handle& self, const In1<T>& friction, T velocity_scale) {
                    return new Handle(self.model.with_friction(
                        std::vector<T>(friction.data(), friction.data() + friction.size()),
                        velocity_scale));
                },
                "friction"_a, "velocity_scale"_a,
                "with_friction with one velocity scale for every coordinate.")
            .def(
                "with_joint_info_dynamics",
                [](const Handle& self, T friction_velocity_scale) {
                    return new Handle(self.model.with_joint_info_dynamics(friction_velocity_scale));
                },
                "friction_velocity_scale"_a,
                "A copy of this model that applies the damping and friction of its joint metadata "
                "(for example a URDF <dynamics> tag), which are otherwise only descriptive.")
            .def_prop_ro(
                "armature", [](const Handle& self) { return real_array<T>(self.model.armature()); })
            .def_prop_ro(
                "damping", [](const Handle& self) { return real_array<T>(self.model.damping()); })
            .def_prop_ro(
                "friction", [](const Handle& self) { return real_array<T>(self.model.friction()); })
            .def_prop_ro("friction_velocity",
                [](const Handle& self) { return real_array<T>(self.model.friction_velocity()); })
            .def(
                "with_inertia",
                [](const Handle& self, int body, const Inertia<T>& inertia) {
                    return new Handle(self.model.with_inertia(body, inertia));
                },
                "body"_a, "inertia"_a, "A copy of this model with one body's inertia replaced.")
            .def(
                "with_inertias",
                [](const Handle& self, const std::vector<Inertia<T>>& inertias) {
                    return new Handle(self.model.with_inertias(inertias));
                },
                "inertias"_a,
                "A copy of this model with every body's inertia replaced (one per body).")
            .def(
                "with_placement",
                [](const Handle& self, int body, const In2<T>& placement) {
                    return new Handle(
                        self.model.with_placement(body, to_se3(placement, "placement")));
                },
                "body"_a, "placement"_a,
                "A copy of this model with one body's 4x4 fixed placement replaced.")
            .def(
                "with_placement",
                [](const Handle& self, int body, const In1<T>& placement) {
                    require(placement.shape(0) == 7,
                        "placement must be a 4x4 matrix or length-7 [qw,qx,qy,qz,tx,ty,tz]");
                    return new Handle(
                        self.model.with_placement(body, se3_from_quat_trans(placement.data())));
                },
                "body"_a, "placement"_a,
                "A copy of this model with one body's [qw,qx,qy,qz,tx,ty,tz] placement replaced.")
            .def(
                "with_placements",
                [](const Handle& self, const In3<T>& placements) {
                    const std::size_t bodies = static_cast<std::size_t>(self.model.num_bodies());
                    require(placements.shape(0) == bodies && placements.shape(2) == 4
                            && (placements.shape(1) == 4 || placements.shape(1) == 3),
                        "placements must have shape (num_bodies, 4, 4) or (num_bodies, 7)");
                    const std::size_t stride = placements.shape(1) * 4;
                    std::vector<articulus::SE3<T>> poses(bodies);
                    for (std::size_t b = 0; b < bodies; ++b) {
                        const T* m = placements.data() + b * stride;
                        poses[b] = { articulus::SO3<T>(articulus::Mat3<T> {
                                         m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10] }),
                            { m[3], m[7], m[11] } };
                    }
                    return new Handle(self.model.with_placements(poses));
                },
                "placements"_a,
                "A copy of this model with every body's 4x4 fixed placement replaced.")
            .def(
                "with_placements",
                [](const Handle& self, const In2<T>& placements) {
                    const std::size_t bodies = static_cast<std::size_t>(self.model.num_bodies());
                    require(placements.shape(0) == bodies && placements.shape(1) == 7,
                        "placements must have shape (num_bodies, 7) or (num_bodies, 4, 4)");
                    std::vector<articulus::SE3<T>> poses(bodies);
                    for (std::size_t b = 0; b < bodies; ++b) {
                        poses[b] = se3_from_quat_trans(placements.data() + b * 7);
                    }
                    return new Handle(self.model.with_placements(poses));
                },
                "placements"_a,
                "A copy of this model with every body's [qw,qx,qy,qz,tx,ty,tz] placement replaced.")
            .def(
                "placement",
                [](const Handle& self, int body) {
                    const articulus::SE3<T> pose = self.model.placement(body);
                    Owned<T> buffer(16);
                    write_se3(pose, buffer.data());
                    return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<2>>(
                        buffer.data(), { 4, 4 }, buffer.owner, { 4, 1 }));
                },
                "body"_a, "Fixed 4x4 child-to-parent placement of one body at zero joint position.")
            .def_prop_ro(
                "placements",
                [](const Handle& self) {
                    const std::size_t bodies = static_cast<std::size_t>(self.model.num_bodies());
                    Owned<T> buffer(bodies * 16);
                    for (std::size_t b = 0; b < bodies; ++b) {
                        write_se3(
                            self.model.placement(static_cast<int>(b)), buffer.data() + b * 16);
                    }
                    return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<3>>(
                        buffer.data(), { bodies, 4, 4 }, buffer.owner, { 16, 4, 1 }));
                },
                "Fixed 4x4 child-to-parent placements of every body at zero joint position.")
            .def_prop_ro("nq", [](const Handle& self) { return self.model.nq(); })
            .def_prop_ro("nv", [](const Handle& self) { return self.model.nv(); })
            .def_prop_ro("num_bodies", [](const Handle& self) { return self.model.num_bodies(); })
            .def_prop_ro("num_frames", [](const Handle& self) { return self.model.num_frames(); })
            .def_prop_ro("num_mimic_joints",
                [](const Handle& self) { return self.model.num_mimic_joints(); })
            .def_prop_ro(
                "body_names", [](const Handle& self) { return names_of(self.model, false); })
            .def_prop_ro(
                "frame_names", [](const Handle& self) { return names_of(self.model, true); })
            .def(
                "body_index",
                [](const Handle& self, const std::string& body_name) {
                    return self.model.body_index(body_name);
                },
                "name"_a)
            .def(
                "frame_index",
                [](const Handle& self, const std::string& frame_name) {
                    return self.model.frame_index(frame_name);
                },
                "name"_a)
            .def_prop_ro(
                "parents", [](const Handle& self) { return int_array<T>(self.model.parent()); })
            .def_prop_ro(
                "q_index", [](const Handle& self) { return int_array<T>(self.model.q_index()); },
                "First configuration coordinate of every body (-1 for fixed and mimic joints).")
            .def_prop_ro(
                "v_index", [](const Handle& self) { return int_array<T>(self.model.v_index()); },
                "First tangent coordinate of every body (-1 for fixed and mimic joints).")
            .def_prop_ro(
                "joint_kinds",
                [](const Handle& self) {
                    nb::list kinds;
                    for (const auto& joint : self.model.joint_models()) {
                        kinds.append(nb::str(joint_kind_name<T>(joint)));
                    }
                    return kinds;
                },
                "The joint kind of every body: \"fixed\", \"revolute\", \"continuous\", "
                "\"prismatic\", \"translation3\", \"screw\", \"cylindrical\", \"so2\", \"so3\", "
                "\"se2\" or \"se3\".")
            .def_prop_ro("lower_q_limits",
                [](const Handle& self) { return real_array<T>(self.model.lower_q_limits()); })
            .def_prop_ro("upper_q_limits",
                [](const Handle& self) { return real_array<T>(self.model.upper_q_limits()); })
            .def_prop_ro("velocity_limits",
                [](const Handle& self) { return real_array<T>(self.model.velocity_limits()); })
            .def_prop_ro("effort_limits",
                [](const Handle& self) { return real_array<T>(self.model.effort_limits()); })
            .def(
                "inertia",
                [](const Handle& self, int body) {
                    return self.model.inertia().at(
                        static_cast<std::size_t>(body)); // std::out_of_range -> IndexError
                },
                "body"_a)
            .def(
                "joint_name",
                [](const Handle& self, int body) { return self.model.joint_info(body).name; },
                "body"_a)
            .def(
                "mimic_joints",
                [](const Handle& self) {
                    nb::list table;
                    for (const auto& mimic : self.model.mimic_joints()) {
                        table.append(nb::make_tuple(
                            mimic.body, mimic.source_body, mimic.multiplier, mimic.offset));
                    }
                    return table;
                },
                "The mimic table: (body, source_body, multiplier, offset) per mimic joint.")
            .def(
                "independent_copy",
                [](const Handle& self) {
                    return std::make_unique<Handle>(self.model.independent_copy());
                },
                "The same model with every mimic joint turned into an independent joint.")
            .def("copy", [](const Handle& self) { return std::make_unique<Handle>(self.model); })
            .def("__repr__", [suffix](const Handle& self) {
                return "<articulus.Model" + std::string(suffix)
                    + " bodies=" + std::to_string(self.model.num_bodies()) + " nq="
                    + std::to_string(self.model.nq()) + " nv=" + std::to_string(self.model.nv())
                    + " frames=" + std::to_string(self.model.num_frames()) + ">";
            });

        nb::class_<PyWorkspace<T>>(m, name("Workspace").c_str(),
            "Reusable scratch memory for one model. Calls create and reuse a default one per "
            "model; pass your own (one per thread) with the `workspace=` argument.")
            .def(nb::init<Handle&>(), "model"_a, nb::keep_alive<1, 2>())
            .def_prop_ro("has_body_poses",
                [](const PyWorkspace<T>& self) { return self.workspace.has_body_poses(); })
            .def_prop_ro("has_body_velocities",
                [](const PyWorkspace<T>& self) { return self.workspace.has_body_velocities(); })
            .def_prop_ro("has_body_accelerations",
                [](const PyWorkspace<T>& self) { return self.workspace.has_body_accelerations(); })
            .def_prop_ro(
                "has_jacobians",
                [](const PyWorkspace<T>& self) { return self.workspace.has_jacobians(); },
                "Whether the joint Jacobian cache (compute_jacobians) is valid.")
            .def_prop_ro(
                "has_jacobian_rates",
                [](const PyWorkspace<T>& self) { return self.workspace.has_jacobian_rates(); },
                "Whether the cache of joint-column time derivatives is valid.");

        using ContactSetT = articulus::ContactSet<T>;
        nb::class_<ContactSetT>(m, name("ContactSet").c_str(),
            "Contacts at frames, the optional input of the dynamics (`contacts=` with "
            "`contact_forces=`): point forces (3 values) and wrenches (6, torque first), each in "
            "LOCAL, LOCAL_WORLD_ALIGNED or WORLD coordinates. The forces of a set are one array, "
            "each contact's values in the set's order; they are those the environment applies, "
            "so tau = M a + h - Jc^T lambda.")
            .def(
                "__init__",
                [](ContactSetT* self, Handle& h, const nb::iterable& contacts) {
                    std::vector<articulus::Contact> list;
                    for (nb::handle item : contacts) {
                        const nb::tuple entry = nb::cast<nb::tuple>(item);
                        require(entry.size() == 2 || entry.size() == 3,
                            "each contact is (frame, kind) or (frame, kind, reference)");
                        articulus::Contact contact;
                        contact.frame = nb::isinstance<nb::str>(entry[0])
                            ? h.model.frame_index(nb::cast<std::string>(entry[0]))
                            : nb::cast<int>(entry[0]);
                        contact.kind = nb::cast<articulus::ContactKind>(entry[1]);
                        if (entry.size() == 3) {
                            contact.reference = nb::cast<articulus::ReferenceFrame>(entry[2]);
                        }
                        list.push_back(contact);
                    }
                    new (self) ContactSetT(h.model, std::move(list));
                },
                "model"_a, "contacts"_a,
                "contacts: (frame, kind) or (frame, kind, reference) entries; frame is an index "
                "or a name, reference defaults to LOCAL_WORLD_ALIGNED.")
            .def("__len__", &ContactSetT::size)
            .def_prop_ro("size", &ContactSetT::size, "The number of contacts.")
            .def_prop_ro("force_dimension", &ContactSetT::force_dimension,
                "The length of the force array: 3 per point contact, 6 per wrench contact.")
            .def_prop_ro(
                "contacts",
                [](const ContactSetT& self) {
                    nb::list result;
                    for (const articulus::Contact& contact : self.contacts()) {
                        result.append(
                            nb::make_tuple(contact.frame, contact.kind, contact.reference));
                    }
                    return result;
                },
                "The (frame, kind, reference) of each contact.")
            .def_prop_ro(
                "offsets",
                [](const ContactSetT& self) {
                    const auto view = self.view();
                    return std::vector<int>(view.offset, view.offset + view.count);
                },
                "Where each contact's values start in the force array.")
            .def("__repr__", [](const ContactSetT& self) {
                return "<articulus.ContactSet contacts=" + std::to_string(self.size())
                    + " force_dimension=" + std::to_string(self.force_dimension()) + ">";
            });
        return model_class;
    }

    template nb::class_<PyModel<double>> bind_model<double>(nb::module_&, const char*);
    template nb::class_<PyModel<float>> bind_model<float>(nb::module_&, const char*);

    void bind_conversions(nb::class_<PyModel<double>>& model64, nb::class_<PyModel<float>>& model32)
    {
        using Model64 = PyModel<double>;
        using Model32 = PyModel<float>;
        model64.def(
            "to_float32",
            [](const Model64& self) { return std::make_unique<Model32>(self.model.cast<float>()); },
            "A float32 copy of the model with identical topology.");
        model32.def(
            "to_float64",
            [](const Model32& self) {
                return std::make_unique<Model64>(self.model.cast<double>());
            },
            "A float64 copy of the model with identical topology.");
    }

} // namespace articulus_py
