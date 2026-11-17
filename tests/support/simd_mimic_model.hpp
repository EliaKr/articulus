#pragma once

// The mimic model the SIMD algorithm families compare against the scalar backend lane by lane:
// a tree with a 6-DoF joint between a leader and its follower, two overlapping clusters,
// followers in sibling branches, and a leader that is not an ancestor of its follower; plus
// seeded batched inputs and comparison helpers.

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <random>
#include <type_traits>
#include <vector>

#include "assertions.hpp"
#include "batched_external_forces.hpp"

namespace articulus_test::simd_mimic
{
    using articulus_test::set_batched_external_force;

    // A tree with a 6-DoF joint between a leader and its follower, two overlapping clusters,
    // followers in sibling branches, and a leader that is not an ancestor of its follower.
    template <class T> articulus::Model<T> make_model(bool floating = false)
    {
        using articulus::JointModel;
        using articulus::SE3;
        using articulus::SO3;
        using articulus::SpatialInertia;
        using articulus::Vec3;
        const auto place
            = [](T x, T y, T z) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } }; };
        const auto link = [](T m, T cx, T cy) {
            return SpatialInertia<T>::from_com(
                m, { cx, cy, T(0.05) }, articulus::Mat3<T>::identity() * T(0.02));
        };
        articulus::Model<T> model;
        // With a floating base every body index shifts by one and the base carries the tree.
        const int o = floating ? 1 : 0;
        const auto P = [&](int p) { return p == 0 ? o : p + o; };
        if (floating) {
            model.add_free_floating_base("base", link(T(2.0), T(0.05), T(0.0)));
        } else {
            model.add_root();
        }
        model.add_body("j1", P(0), JointModel<T>::revolute({ 0, 0, 1 }), place(0, 0, T(0.1)),
            link(T(1.0), T(0.1), T(0.0)));
        model.add_body("j2", P(1), JointModel<T>::revolute({ 0, 1, 0 }), place(T(0.2), 0, 0),
            link(T(0.9), T(0.0), T(0.1)));
        model.add_body("j3", P(2), JointModel<T>::se3(), place(T(0.1), T(0.1), 0),
            link(T(0.7), T(0.05), T(0.0)));
        model.add_body("j4", P(3), JointModel<T>::revolute({ 1, 0, 0 }), place(T(0.1), 0, T(0.2)),
            link(T(0.6), T(0.0), T(0.05)));
        model.add_mimic_body("f5", P(4), JointModel<T>::prismatic({ 0, 0, 1 }),
            place(0, T(0.1), T(0.1)), 1 + o, T(0.8), T(-0.1), link(T(0.4), T(0.02), T(0.03)));
        model.add_body("j6", P(1), JointModel<T>::revolute({ 0, 1, 0 }), place(T(-0.2), 0, 0),
            link(T(0.8), T(0.0), T(0.1)));
        model.add_mimic_body("f7", P(6), JointModel<T>::revolute({ 0, 0, 1 }), place(0, T(0.2), 0),
            4 + o, T(-1.3), T(0.2), link(T(0.5), T(0.02), T(0.03)));
        model.add_mimic_body("f8", P(2), JointModel<T>::revolute({ 1, 0, 0 }),
            place(T(0.1), 0, T(0.1)), 4 + o, T(0.6), T(0.0), link(T(0.3), T(0.02), T(0.03)));
        model.add_body("j9", P(8), JointModel<T>::revolute({ 0, 1, 0 }), place(0, 0, T(0.2)),
            link(T(0.3), T(0.0), T(0.05)));
        model.add_frame("tool", 9 + o, place(T(0.1), 0, 0));
        model = model.with_gravity({ T(0.4), T(-0.7), T(-9.6) });
        return model;
    }

    // Random batched inputs of the SIMD mimic comparisons, drawn lane by lane from one seeded
    // stream, with each lane's inputs kept for the scalar reference.
    template <class T> struct Inputs
    {
        int batch_size;
        // Batched, robot-major.
        std::vector<T> q, v, a, tau, dq, dv, dtau, x, tau_bar, a_bar, external, external_tangent;
        // One entry per lane.
        std::vector<std::vector<T>> q_env, v_env, a_env, tau_env, dq_env, dv_env, dtau_env, x_env,
            tau_bar_env, a_bar_env;
        std::vector<std::vector<articulus::SpatialForce<T>>> external_env, external_tangent_env;
    };

    template <class T> Inputs<T> make_inputs(const articulus::Model<T>& model, int batch_size)
    {
        const int nq = model.nq();
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        Inputs<T> in;
        in.batch_size = batch_size;
        in.q.resize(static_cast<std::size_t>(nq) * batch_size);
        for (auto* batched :
            { &in.v, &in.a, &in.tau, &in.dq, &in.dv, &in.dtau, &in.x, &in.tau_bar, &in.a_bar }) {
            batched->resize(static_cast<std::size_t>(nv) * batch_size);
        }
        in.external.resize(static_cast<std::size_t>(bodies) * 6 * batch_size);
        in.external_tangent = in.external;

        std::mt19937_64 rng(3);
        std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_env(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, rng, q_env.data());
            std::vector<T> v_env(static_cast<std::size_t>(nv)), a_env(v_env), tau_env(v_env);
            std::vector<T> dq_env(v_env), dv_env(v_env), dtau_env(v_env), x_env(v_env);
            std::vector<T> tau_bar_env(v_env), a_bar_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = uniform(rng);
                a_env[dof] = uniform(rng);
                tau_env[dof] = uniform(rng);
                dq_env[dof] = uniform(rng);
                dv_env[dof] = uniform(rng);
                dtau_env[dof] = uniform(rng);
                x_env[dof] = uniform(rng);
                tau_bar_env[dof] = uniform(rng);
                a_bar_env[dof] = uniform(rng);
            }
            std::vector<articulus::SpatialForce<T>> external_env(static_cast<std::size_t>(bodies));
            external_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(0.3), T(-0.2), T(0.1) }, { T(1.0), T(0.5), T(-0.7) } };
            std::vector<articulus::SpatialForce<T>> external_tangent_env(
                static_cast<std::size_t>(bodies));
            external_tangent_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(-0.1), T(0.2), T(0.05) }, { T(0.2), T(-0.3), T(0.1) } };
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                in.q[static_cast<std::size_t>(environment) * nq + coordinate] = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(environment) * nv + dof;
                in.v[idx] = v_env[dof];
                in.a[idx] = a_env[dof];
                in.tau[idx] = tau_env[dof];
                in.dq[idx] = dq_env[dof];
                in.dv[idx] = dv_env[dof];
                in.dtau[idx] = dtau_env[dof];
                in.x[idx] = x_env[dof];
                in.tau_bar[idx] = tau_bar_env[dof];
                in.a_bar[idx] = a_bar_env[dof];
            }
            for (int body = 0; body < bodies; ++body) {
                set_batched_external_force(in.external, body, batch_size, environment,
                    external_env[static_cast<std::size_t>(body)]);
                set_batched_external_force(in.external_tangent, body, batch_size, environment,
                    external_tangent_env[static_cast<std::size_t>(body)]);
            }
            in.q_env.push_back(q_env);
            in.v_env.push_back(v_env);
            in.a_env.push_back(a_env);
            in.tau_env.push_back(tau_env);
            in.dq_env.push_back(dq_env);
            in.dv_env.push_back(dv_env);
            in.dtau_env.push_back(dtau_env);
            in.x_env.push_back(x_env);
            in.tau_bar_env.push_back(tau_bar_env);
            in.a_bar_env.push_back(a_bar_env);
            in.external_env.push_back(external_env);
            in.external_tangent_env.push_back(external_tangent_env);
        }
        return in;
    }

    template <class T> constexpr T tolerance = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);

    // Writes one lane's scalar result into its block of a robot-major batched buffer.
    template <class T>
    void scatter(
        std::vector<T>& batched, const std::vector<T>& lane, int batch_size, int environment)
    {
        (void)batch_size;
        for (std::size_t entry = 0; entry < lane.size(); ++entry) {
            batched[static_cast<std::size_t>(environment) * lane.size() + entry] = lane[entry];
        }
    }

    template <class T>
    void expect_batched_near(
        const std::vector<T>& actual, const std::vector<T>& expected, const char* message)
    {
        for (std::size_t index = 0; index < actual.size(); ++index) {
            expect_near(actual[index], expected[index], tolerance<T>, message);
        }
    }

} // namespace articulus_test::simd_mimic
