#pragma once

// Shared zero-DoF and singular-inertia degenerate models used across core, SIMD, CUDA, and
// structural tests.

#include <articulus/articulus.hpp>

#include <string>
#include <vector>

namespace articulus_test::no_dof
{

    // The root alone, with a frame on it: constrained dynamics have no coordinates for the
    // contact forces to act on and reject the pair on every backend.
    template <class T> articulus::Model<T> contact_model()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_frame(
            "contact", 0, articulus::SE3<T>(articulus::SO3<T>::identity(), { T(0), T(0), T(0.1) }));
        return model;
    }

    inline std::vector<articulus::Contact> contacts()
    {
        return { articulus::Contact {
            0, articulus::ContactKind::Point, articulus::ReferenceFrame::World } };
    }

    // 1. Empty model (0 bodies, nq = 0, nv = 0).
    template <class T> articulus::Model<T> empty() { return articulus::Model<T> { }; }

    // 2. Root only (1 massless body, nq = 0, nv = 0).
    template <class T> articulus::Model<T> root_only()
    {
        articulus::Model<T> model;
        model.add_root();
        return model;
    }

    // 3. Root + fixed body with positive mass m = 2 at world COM (0.15, -0.2, 0.5) (nv = 0).
    // With default gravity (0, 0, -9.81), V = -m * g.z * z = +9.81.
    template <class T> constexpr T fixed_mass_value() { return T(2); }

    template <class T> constexpr articulus::Vec3<T> fixed_mass_com_world()
    {
        return { T(0.15), T(-0.2), T(0.5) };
    }

    template <class T> articulus::Model<T> root_plus_fixed_mass()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("fixed_mass", 0, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(-0.2), T(0.5) } },
            articulus::SpatialInertia<T>::from_com(fixed_mass_value<T>(), { T(0.05), T(0), T(0) },
                articulus::Mat3<T>::identity() * T(0.1)));
        return model;
    }

    // 4. Revolute z-joint with a massless link (nv = 1, M = 0, V = 0).
    template <class T> articulus::Model<T> revolute_massless()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("massless_rev", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                T(0), { T(0), T(0), T(0) }, articulus::Mat3<T>::zero()));
        return model;
    }

    // 5. Revolute z-joint with a unit point mass on its axis at z = 0.5 (nv = 1, M = 0).
    // With default gravity (0, 0, -9.81), V = -1 * (-9.81) * 0.5 = +4.905 for any q.
    template <class T> constexpr T point_mass_value() { return T(1); }

    template <class T> constexpr articulus::Vec3<T> point_mass_com_world()
    {
        return { T(0), T(0), T(0.5) };
    }

    template <class T> articulus::Model<T> revolute_point_mass_on_axis()
    {
        articulus::Model<T> model;
        model.add_root();
        model.add_body("point_mass_rev", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(
                point_mass_value<T>(), point_mass_com_world<T>(), articulus::Mat3<T>::zero()));
        return model;
    }

    template <class T> struct DegenerateCase
    {
        std::string name;
        articulus::Model<T> model;
        bool has_positive_mass;
        bool singular_mass_matrix;
        T expected_potential_energy;
        articulus::Vec3<T> expected_com;
    };

    template <class T> std::vector<DegenerateCase<T>> degenerate_cases()
    {
        std::vector<DegenerateCase<T>> out;
        out.push_back({ "empty", empty<T>(), false, false, T(0), { T(0), T(0), T(0) } });
        out.push_back({ "root_only", root_only<T>(), false, false, T(0), { T(0), T(0), T(0) } });
        {
            const articulus::Model<T> m = root_plus_fixed_mass<T>();
            const articulus::Vec3<T> com = fixed_mass_com_world<T>();
            const T expected_v = -fixed_mass_value<T>() * m.gravity().z * com.z;
            out.push_back({ "root_plus_fixed_mass", m, true, false, expected_v, com });
        }
        out.push_back({ "revolute_massless", revolute_massless<T>(), false, true, T(0),
            { T(0), T(0), T(0) } });
        {
            const articulus::Model<T> m = revolute_point_mass_on_axis<T>();
            const articulus::Vec3<T> com = point_mass_com_world<T>();
            const T expected_v = -point_mass_value<T>() * m.gravity().z * com.z;
            out.push_back({ "revolute_point_mass_on_axis", m, true, true, expected_v, com });
        }
        return out;
    }

} // namespace articulus_test::no_dof
