#pragma once

#include <articulus/model/model.hpp>

#include <cmath>

namespace articulus_test
{

    // Branching robot containing every built-in joint type:
    //   SE3 (free-floating base), Revolute (generic axis), ContinuousRotation,
    //   Prismatic (generic axis), Fixed, Screw (nonzero pitch), Cylindrical (generic axis),
    //   SE2 (planar), Translation3, SO3 (spherical), plus 2 frames.
    template <class T> inline articulus::Model<T> make_all_joints_model()
    {
        auto diag = [](T x, T y, T z) -> articulus::Mat3<T> {
            return { x, T(0), T(0), T(0), y, T(0), T(0), T(0), z };
        };

        articulus::Model<T> model;
        const auto base_inertia = articulus::SpatialInertia<T>::from_com(
            T(3.5), { T(0.01), T(-0.02), T(0.03) }, diag(T(0.11), T(0.14), T(0.17)));
        const int base = model.add_free_floating_base("base", base_inertia);

        const auto link_a = articulus::SpatialInertia<T>::from_com(
            T(1.1), { T(0.03), T(-0.01), T(0.02) }, diag(T(0.02), T(0.03), T(0.025)));
        const auto link_b = articulus::SpatialInertia<T>::from_com(
            T(0.8), { T(-0.02), T(0.04), T(-0.01) }, diag(T(0.015), T(0.018), T(0.022)));

        const articulus::Vec3<T> gen_axis_1 = articulus::Vec3<T> { T(1), T(2), T(-1) }.normalized();
        const articulus::Vec3<T> gen_axis_2 = articulus::Vec3<T> { T(-1), T(1), T(3) }.normalized();

        // Branch 1: Revolute (generic) -> Screw -> Cylindrical (generic) -> Fixed -> Frame
        const int b_rev
            = model.add_body("rev", base, articulus::JointModel<T>::revolute(gen_axis_1),
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.3))),
                    { T(0.15), T(0.1), T(0.05) } },
                link_a);
        const int b_screw
            = model.add_body("screw", b_rev, articulus::JointModel<T>::screw(gen_axis_2, T(0.12)),
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.2))),
                    { T(0.1), T(0.05), T(-0.08) } },
                link_b);
        const int b_cyl
            = model.add_body("cyl", b_screw, articulus::JointModel<T>::cylindrical(gen_axis_1),
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.4))),
                    { T(0.08), T(-0.06), T(0.04) } },
                link_a);
        const int b_fix = model.add_body("fixed_tip", b_cyl, articulus::JointModel<T>::fixed(),
            { articulus::SO3<T>::identity(), { T(0.05), T(0.02), T(-0.03) } }, link_b);
        model.add_frame("tip_a", b_fix,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.25))),
                { T(0.04), T(0.01), T(-0.02) } });

        // Branch 2: ContinuousRotation -> SE2 (planar) -> Translation3 -> SO3 (spherical) ->
        // Prismatic
        const int b_cont = model.add_body("cont", base,
            articulus::JointModel<T>::continuous_rotation({ T(0), T(1), T(0) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(-0.35))),
                { T(-0.12), T(0.08), T(0.03) } },
            link_b);
        const int b_se2 = model.add_body("planar", b_cont, articulus::JointModel<T>::se2(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(0.15))),
                { T(0.06), T(0.09), T(-0.05) } },
            link_a);
        const int b_t3 = model.add_body("trans3", b_se2, articulus::JointModel<T>::translation3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(-0.2))),
                { T(0.07), T(-0.04), T(0.06) } },
            link_b);
        const int b_so3 = model.add_body("spherical", b_t3, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.25))),
                { T(-0.05), T(0.05), T(0.09) } },
            link_a);
        const int b_pris
            = model.add_body("prismatic", b_so3, articulus::JointModel<T>::prismatic(gen_axis_2),
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(0.3))),
                    { T(0.03), T(-0.07), T(0.02) } },
                link_b);
        model.add_frame("tip_b", b_pris,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.15))),
                { T(0.02), T(-0.03), T(0.05) } });

        return model;
    }

} // namespace articulus_test
