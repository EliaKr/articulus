#pragma once

// The model and seeded states the configuration-derivative tests of every backend share: one body
// per joint type (revolute, prismatic, continuous, SO(2), SO(3), SE(2), SE(3), screw, cylindrical,
// translation), a fixed body and a mimic body (which own no coordinates), with per-robot
// configurations, tangents and cotangents stored robot-major (robot `k`'s entries contiguous).

#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <random>
#include <vector>

namespace articulus_test::configuration_derivatives
{

    template <class T> articulus::Model<T> make_model()
    {
        using articulus::JointModel;
        using articulus::SE3;
        using articulus::SO3;
        using articulus::Vec3;
        const auto place
            = [](T x, T y, T z) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } }; };
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        const int revolute = model.add_body(
            "revolute", parent, JointModel<T>::revolute({ T(0), T(0), T(1) }), place(0.1, 0, 0));
        parent = model.add_body("prismatic", revolute,
            JointModel<T>::prismatic({ T(1), T(0), T(0) }), place(0, 0.1, 0));
        parent = model.add_body("continuous", parent,
            JointModel<T>::continuous_rotation({ T(0), T(1), T(0) }), place(0, 0, 0.1));
        parent = model.add_body("so2", parent, JointModel<T>::so2(), place(0.1, 0, 0));
        parent = model.add_body("so3", parent, JointModel<T>::so3(), place(0, 0.1, 0));
        parent = model.add_body("fixed", parent, JointModel<T>::fixed(), place(0, 0, 0.1));
        parent = model.add_body("se2", parent, JointModel<T>::se2(), place(0.1, 0, 0));
        parent
            = model.add_mimic_body("mimic", parent, JointModel<T>::revolute({ T(1), T(0), T(0) }),
                place(0, 0.1, 0), revolute, T(-0.5), T(0.2));
        parent = model.add_body("se3", parent, JointModel<T>::se3(), place(0, 0, 0.1));
        parent = model.add_body(
            "screw", parent, JointModel<T>::screw({ T(0), T(0), T(1) }, T(0.05)), place(0.1, 0, 0));
        parent = model.add_body("cylindrical", parent,
            JointModel<T>::cylindrical({ T(1), T(0), T(0) }), place(0, 0.1, 0));
        model.add_body("translation", parent, JointModel<T>::translation3(), place(0, 0, 0.1));
        return model;
    }

    // `robots` sets of inputs, robot-major: q_to is q_from moved by a moderate tangent (so the
    // relative rotations stay well inside the branch cut of the logarithm), the tangents and
    // the cotangent standard normal.
    template <class T> struct States
    {
        int robots { };
        int nq { };
        int nv { };
        std::vector<T> q_from;
        std::vector<T> q_to;
        std::vector<T> v;
        std::vector<T> dq_from;
        std::vector<T> dq_to;
        std::vector<T> dv;
        std::vector<T> bar;
    };

    // Generated in double whatever T, so float and double states agree to rounding.
    template <class T> States<T> make_states(int robots, unsigned seed)
    {
        const articulus::Model<double> model = make_model<double>();
        States<T> states;
        states.robots = robots;
        states.nq = model.nq();
        states.nv = model.nv();
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::mt19937_64 generator(seed);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<double> q_from(nq);
        std::vector<double> q_to(nq);
        std::vector<double> step(nv);
        for (int robot = 0; robot < robots; ++robot) {
            articulus::random_configuration(model, generator, q_from.data());
            for (double& value : step) {
                value = 0.5 * normal(generator);
            }
            articulus::integrate(model, q_from.data(), step.data(), 1.0, q_to.data());
            states.q_from.insert(states.q_from.end(), q_from.begin(), q_from.end());
            states.q_to.insert(states.q_to.end(), q_to.begin(), q_to.end());
            for (auto* values :
                { &states.v, &states.dq_from, &states.dq_to, &states.dv, &states.bar }) {
                for (std::size_t i = 0; i < nv; ++i) {
                    values->push_back(static_cast<T>(normal(generator)));
                }
            }
        }
        return states;
    }

    // Robot-major (robots, dims) to coordinate-major (dims, robots) and back.
    template <class T>
    std::vector<T> coordinate_major(const std::vector<T>& rows, int robots, int dims)
    {
        std::vector<T> result(rows.size());
        for (int robot = 0; robot < robots; ++robot) {
            for (int i = 0; i < dims; ++i) {
                result[static_cast<std::size_t>(i) * robots + robot]
                    = rows[static_cast<std::size_t>(robot) * dims + i];
            }
        }
        return result;
    }

    template <class T>
    std::vector<T> robot_major(const std::vector<T>& columns, int robots, int dims)
    {
        std::vector<T> result(columns.size());
        for (int robot = 0; robot < robots; ++robot) {
            for (int i = 0; i < dims; ++i) {
                result[static_cast<std::size_t>(robot) * dims + i]
                    = columns[static_cast<std::size_t>(i) * robots + robot];
            }
        }
        return result;
    }

    // The scalar results of every configuration derivative for each robot, robot-major (dense
    // matrices nv * nv per robot, row-major), the reference of the batched backends.
    template <class T> struct Results
    {
        std::vector<T> q_next;
        std::vector<T> dq_next;
        std::vector<T> integrate_q_bar;
        std::vector<T> integrate_v_bar;
        std::vector<T> dq_next_dq;
        std::vector<T> dq_next_dv;
        std::vector<T> difference;
        std::vector<T> ddifference;
        std::vector<T> difference_from_bar;
        std::vector<T> difference_to_bar;
        std::vector<T> dv_dq_from;
        std::vector<T> dv_dq_to;
        std::vector<T> interpolated;
        std::vector<T> dinterpolated;
        std::vector<T> interpolate_from_bar;
        std::vector<T> interpolate_to_bar;
        std::vector<T> alpha_bar;
        std::vector<T> dq_dq_from;
        std::vector<T> dq_dq_to;
        std::vector<T> dq_dalpha;
    };

    inline constexpr double dt = 0.3;
    inline constexpr double alpha = 0.35;
    inline constexpr double dalpha = 0.7;

    template <class T>
    Results<T> scalar_results(const articulus::Model<T>& model, const States<T>& states)
    {
        const std::size_t nq = static_cast<std::size_t>(states.nq);
        const std::size_t nv = static_cast<std::size_t>(states.nv);
        const std::size_t robots = static_cast<std::size_t>(states.robots);
        Results<T> r;
        for (auto* values : { &r.q_next, &r.interpolated }) {
            values->resize(nq * robots);
        }
        for (auto* values : { &r.dq_next, &r.integrate_q_bar, &r.integrate_v_bar, &r.difference,
                 &r.ddifference, &r.difference_from_bar, &r.difference_to_bar, &r.dinterpolated,
                 &r.interpolate_from_bar, &r.interpolate_to_bar, &r.dq_dalpha }) {
            values->resize(nv * robots);
        }
        for (auto* values : { &r.dq_next_dq, &r.dq_next_dv, &r.dv_dq_from, &r.dv_dq_to,
                 &r.dq_dq_from, &r.dq_dq_to }) {
            values->resize(nv * nv * robots);
        }
        r.alpha_bar.resize(robots);
        for (std::size_t k = 0; k < robots; ++k) {
            const T* q_from = states.q_from.data() + k * nq;
            const T* q_to = states.q_to.data() + k * nq;
            const T* v = states.v.data() + k * nv;
            const T* dq_from = states.dq_from.data() + k * nv;
            const T* dq_to = states.dq_to.data() + k * nv;
            const T* dv = states.dv.data() + k * nv;
            const T* bar = states.bar.data() + k * nv;
            articulus::integrate_jvp(model, q_from, v, T(dt), dq_from, dv, r.q_next.data() + k * nq,
                r.dq_next.data() + k * nv);
            articulus::integrate_vjp(model, q_from, v, T(dt), bar,
                r.integrate_q_bar.data() + k * nv, r.integrate_v_bar.data() + k * nv);
            articulus::integrate_derivatives(model, q_from, v, T(dt),
                r.dq_next_dq.data() + k * nv * nv, r.dq_next_dv.data() + k * nv * nv);
            articulus::difference_jvp(model, q_from, q_to, dq_from, dq_to,
                r.difference.data() + k * nv, r.ddifference.data() + k * nv);
            articulus::difference_vjp(model, q_from, q_to, bar,
                r.difference_from_bar.data() + k * nv, r.difference_to_bar.data() + k * nv);
            articulus::difference_derivatives(model, q_from, q_to,
                r.dv_dq_from.data() + k * nv * nv, r.dv_dq_to.data() + k * nv * nv);
            articulus::interpolate_jvp(model, q_from, q_to, T(alpha), dq_from, dq_to, T(dalpha),
                r.interpolated.data() + k * nq, r.dinterpolated.data() + k * nv);
            articulus::interpolate_vjp(model, q_from, q_to, T(alpha), bar,
                r.interpolate_from_bar.data() + k * nv, r.interpolate_to_bar.data() + k * nv,
                r.alpha_bar[k]);
            articulus::interpolate_derivatives(model, q_from, q_to, T(alpha),
                r.dq_dq_from.data() + k * nv * nv, r.dq_dq_to.data() + k * nv * nv,
                r.dq_dalpha.data() + k * nv);
        }
        return r;
    }

} // namespace articulus_test::configuration_derivatives
