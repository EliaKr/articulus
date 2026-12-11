#pragma once

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>

#include "assertions.hpp"

// The oracle of the per-robot parameter tests: every robot of a batch gets its own inertias and
// gravity, and its results must equal those of a scalar model built with the same values.
namespace articulus_test::per_robot
{

    template <class T>
    articulus::SpatialInertia<T> varied_inertia(
        const articulus::SpatialInertia<T>& nominal, int body, int robot)
    {
        const T scale = T(1) + T(0.09) * T((robot * 3 + body) % 11);
        articulus::Mat3<T> inertia_com = nominal.inertia_com;
        for (int entry = 0; entry < 9; ++entry) {
            inertia_com.v[entry] *= scale;
        }
        const T shift = T(0.01) * T((robot + 2 * body) % 5);
        return articulus::SpatialInertia<T>::from_com(nominal.mass * scale,
            { nominal.center.x + shift, nominal.center.y - shift, nominal.center.z }, inertia_com);
    }

    template <class T> articulus::Vec3<T> varied_gravity(int robot)
    {
        return { T(0.1) * T(robot % 7), T(-0.2) * T(robot % 5), T(-9.0) - T(0.05) * T(robot % 3) };
    }

    template <class T>
    articulus::SE3<T> varied_placement(const articulus::SE3<T>& nominal, int body, int robot)
    {
        if (body == 0) {
            return nominal;
        }
        const T s = T(0.04) * T(((robot * 5 + body * 3) % 9) - 4);
        const T t = T(0.03) * T(((robot * 2 + body * 7) % 7) - 3);
        const articulus::Twist6<T> delta { { s, -T(0.7) * s, T(0.5) * t },
            { t, T(0.6) * s, -T(0.8) * t } };
        return nominal * articulus::SE3<T>::exp(delta);
    }

    template <class T> struct PlacementParameters
    {
        // placements[robot * bodies + body], as upload_placements takes them.
        std::vector<articulus::SE3<T>> placements;
        std::vector<articulus::SpatialInertia<T>> inertias;
        std::vector<articulus::Vec3<T>> gravity;
        std::vector<articulus::Model<T>> models;
    };

    template <class T>
    PlacementParameters<T> make_placement_parameters(
        const articulus::Model<T>& model, int batch, bool also_vary_inertias = false)
    {
        const int bodies = model.num_bodies();
        PlacementParameters<T> parameters;
        parameters.placements.resize(static_cast<std::size_t>(bodies) * batch);
        if (also_vary_inertias) {
            parameters.inertias.resize(static_cast<std::size_t>(bodies) * batch);
        }
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<articulus::SE3<T>> own_placements(static_cast<std::size_t>(bodies));
            std::vector<articulus::SpatialInertia<T>> own_inertias(
                static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                own_placements[static_cast<std::size_t>(body)]
                    = varied_placement(model.placement(body), body, robot);
                parameters.placements[static_cast<std::size_t>(robot) * bodies + body]
                    = own_placements[static_cast<std::size_t>(body)];
                if (also_vary_inertias) {
                    own_inertias[static_cast<std::size_t>(body)]
                        = varied_inertia(model.inertia()[body], body, robot);
                    parameters.inertias[static_cast<std::size_t>(robot) * bodies + body]
                        = own_inertias[static_cast<std::size_t>(body)];
                }
            }
            articulus::Model<T> robot_model = model.with_placements(own_placements);
            if (also_vary_inertias) {
                parameters.gravity.push_back(varied_gravity<T>(robot));
                robot_model = robot_model.with_inertias(own_inertias)
                                  .with_gravity(parameters.gravity.back());
            }
            parameters.models.push_back(std::move(robot_model));
        }
        return parameters;
    }

    template <class T> struct Parameters
    {
        // inertias[robot * bodies + body], as the uploads take them.
        std::vector<articulus::SpatialInertia<T>> inertias;
        std::vector<articulus::Vec3<T>> gravity;
        std::vector<articulus::Model<T>> models;
    };

    template <class T> Parameters<T> make_parameters(const articulus::Model<T>& model, int batch)
    {
        const int bodies = model.num_bodies();
        Parameters<T> parameters;
        parameters.inertias.resize(static_cast<std::size_t>(bodies) * batch);
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<articulus::SpatialInertia<T>> own(static_cast<std::size_t>(bodies));
            for (int body = 0; body < bodies; ++body) {
                own[static_cast<std::size_t>(body)]
                    = varied_inertia(model.inertia()[body], body, robot);
                parameters.inertias[static_cast<std::size_t>(robot) * bodies + body]
                    = own[static_cast<std::size_t>(body)];
            }
            parameters.gravity.push_back(varied_gravity<T>(robot));
            parameters.models.push_back(
                model.with_inertias(own).with_gravity(parameters.gravity.back()));
        }
        return parameters;
    }

    template <class T> T varied_armature(int coordinate, int robot)
    {
        return T(0.05) + T(0.03) * T((robot * 2 + coordinate) % 7);
    }

    template <class T> T varied_damping(int coordinate, int robot)
    {
        return T(0.1) + T(0.04) * T((robot + 3 * coordinate) % 5);
    }

    template <class T> T varied_friction(int coordinate, int robot)
    {
        return T(0.05) + T(0.02) * T((robot * 3 + coordinate) % 6);
    }

    template <class T> T varied_friction_velocity(int coordinate, int robot)
    {
        return T(0.2) + T(0.05) * T((robot + coordinate) % 4);
    }

    // Armature, damping and friction: the same for all robots through the model, or different per
    // robot, in the layout of the uploads: values[robot * nv + coordinate].
    template <class T> struct JointParameters
    {
        std::vector<T> armature, damping, friction, friction_velocity;
        std::vector<articulus::Model<T>> models;
    };

    // The values of robot `robot` on a copy of the model.
    template <class T>
    articulus::Model<T> with_robot_joint_dynamics(const articulus::Model<T>& model, int robot)
    {
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> armature(nv), damping(nv), friction(nv), velocity(nv);
        for (int i = 0; i < model.nv(); ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            armature[k] = varied_armature<T>(i, robot);
            damping[k] = varied_damping<T>(i, robot);
            friction[k] = varied_friction<T>(i, robot);
            velocity[k] = varied_friction_velocity<T>(i, robot);
        }
        return model.with_armature(armature).with_damping(damping).with_friction(
            friction, velocity);
    }

    template <class T>
    JointParameters<T> make_joint_parameters(const articulus::Model<T>& model, int batch)
    {
        JointParameters<T> parameters;
        const std::size_t count = static_cast<std::size_t>(model.nv()) * batch;
        parameters.armature.resize(count);
        parameters.damping.resize(count);
        parameters.friction.resize(count);
        parameters.friction_velocity.resize(count);
        for (int robot = 0; robot < batch; ++robot) {
            for (int i = 0; i < model.nv(); ++i) {
                const std::size_t index = static_cast<std::size_t>(robot) * model.nv() + i;
                parameters.armature[index] = varied_armature<T>(i, robot);
                parameters.damping[index] = varied_damping<T>(i, robot);
                parameters.friction[index] = varied_friction<T>(i, robot);
                parameters.friction_velocity[index] = varied_friction_velocity<T>(i, robot);
            }
            parameters.models.push_back(with_robot_joint_dynamics(model, robot));
        }
        return parameters;
    }

    // Inputs in the batch layout: x[robot * dimension + coordinate].
    template <class T> struct Inputs
    {
        articulus::BatchState<T> state;
        std::vector<T> dq, dv, da, dtau, tau_bar, a_bar;

        Inputs(const articulus::Model<T>& model, int batch) : state(model, batch)
        {
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            for (auto* values : { &dq, &dv, &da, &dtau, &tau_bar, &a_bar }) {
                values->resize(nv * batch);
            }
            std::mt19937_64 rng(11);
            std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            for (int robot = 0; robot < batch; ++robot) {
                articulus::random_configuration(model, rng, q.data());
                for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                    state.q_of(robot)[coordinate] = q[static_cast<std::size_t>(coordinate)];
                }
                for (int dof = 0; dof < model.nv(); ++dof) {
                    state.v_of(robot)[dof] = uniform(rng);
                    state.a_of(robot)[dof] = uniform(rng);
                    state.tau_of(robot)[dof] = uniform(rng);
                    const std::size_t index = static_cast<std::size_t>(robot) * nv + dof;
                    for (auto* values : { &dq, &dv, &da, &dtau, &tau_bar, &a_bar }) {
                        (*values)[index] = uniform(rng);
                    }
                }
            }
        }
    };

    // Every algorithm's output, batch layout (matrices [robot * nv * nv + row * nv + column]).
    template <class T> struct Results
    {
        std::vector<T> tau, a, M, Minv, dtau_dq, dtau_dv, ddq_dq, ddq_dv, ddq_dtau;
        std::vector<T> Mx, z, jvp_dtau, jvp_da;
        std::vector<T> rnea_q_bar, rnea_v_bar, rnea_a_bar, aba_tau_bar, aba_q_bar, aba_v_bar;
        std::vector<T> mass_q_bar, mass_x_bar, inverse_q_bar, inverse_x_bar;
        std::vector<articulus::Vec3<T>> com;

        Results(int nv, int batch)
        {
            const std::size_t vector_size = static_cast<std::size_t>(nv) * batch;
            for (auto* values : { &tau, &a, &Mx, &z, &jvp_dtau, &jvp_da, &rnea_q_bar, &rnea_v_bar,
                     &rnea_a_bar, &aba_tau_bar, &aba_q_bar, &aba_v_bar, &mass_q_bar, &mass_x_bar,
                     &inverse_q_bar, &inverse_x_bar }) {
                values->resize(vector_size);
            }
            for (auto* values : { &M, &Minv, &dtau_dq, &dtau_dv, &ddq_dq, &ddq_dv, &ddq_dtau }) {
                values->resize(vector_size * nv);
            }
            com.resize(static_cast<std::size_t>(batch));
        }
    };

    // Runs the scalar algorithms on each robot's own model.
    template <class T>
    Results<T> scalar_results(const std::vector<articulus::Model<T>>& models, const Inputs<T>& in)
    {
        const int batch = in.state.batch_size;
        const int nq = in.state.nq;
        const int nv = in.state.nv;
        const std::size_t n = static_cast<std::size_t>(nv);
        const articulus::SpatialForce<T>* none = nullptr;
        Results<T> out(nv, batch);
        for (int robot = 0; robot < batch; ++robot) {
            const articulus::Model<T>& model = models[static_cast<std::size_t>(robot)];
            articulus::Workspace<T> workspace(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::VjpWorkspace<T> vjp(model);

            const auto gather = [&](const std::vector<T>& batched, int size) {
                std::vector<T> one(static_cast<std::size_t>(size));
                for (int i = 0; i < size; ++i) {
                    one[static_cast<std::size_t>(i)]
                        = batched[static_cast<std::size_t>(robot) * size + i];
                }
                return one;
            };
            const auto q = gather(in.state.q, nq), v = gather(in.state.v, nv),
                       a = gather(in.state.a, nv), tau = gather(in.state.tau, nv),
                       dq = gather(in.dq, nv), dv = gather(in.dv, nv), da = gather(in.da, nv),
                       dtau = gather(in.dtau, nv), tau_bar = gather(in.tau_bar, nv),
                       a_bar = gather(in.a_bar, nv);
            const auto scatter = [&](const std::vector<T>& one, std::vector<T>& batched) {
                for (std::size_t i = 0; i < one.size(); ++i) {
                    batched[static_cast<std::size_t>(robot) * one.size() + i] = one[i];
                }
            };
            std::vector<T> vector1(n), vector2(n), vector3(n), vector4(n);
            std::vector<T> matrix1(n * n), matrix2(n * n), matrix3(n * n);

            articulus::rnea(model, workspace, q.data(), v.data(), a.data(), vector1.data());
            scatter(vector1, out.tau);
            articulus::aba(model, workspace, q.data(), v.data(), tau.data(), vector1.data());
            scatter(vector1, out.a);
            articulus::crba(model, workspace, q.data(), matrix1.data());
            scatter(matrix1, out.M);
            articulus::inverse_mass_matrix(model, workspace, q.data(), matrix1.data());
            scatter(matrix1, out.Minv);
            articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
                none, matrix1.data(), matrix2.data());
            scatter(matrix1, out.dtau_dq);
            scatter(matrix2, out.dtau_dv);
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), none, matrix1.data(), matrix2.data(), matrix3.data());
            scatter(matrix1, out.ddq_dq);
            scatter(matrix2, out.ddq_dv);
            scatter(matrix3, out.ddq_dtau);
            articulus::mass_matvec(model, workspace, jvp, q.data(), da.data(), vector1.data());
            scatter(vector1, out.Mx);
            articulus::inverse_mass_matvec(
                model, workspace, jvp, q.data(), dtau.data(), vector1.data());
            scatter(vector1, out.z);
            articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                dv.data(), da.data(), none, none, vector1.data(), vector2.data());
            scatter(vector2, out.jvp_dtau);
            articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), dtau.data(), none, none, vector1.data(), vector2.data());
            scatter(vector2, out.jvp_da);
            articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), tau_bar.data(),
                none, vector1.data(), vector2.data(), vector3.data(), vector4.data());
            scatter(vector2, out.rnea_q_bar);
            scatter(vector3, out.rnea_v_bar);
            scatter(vector4, out.rnea_a_bar);
            articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), a_bar.data(),
                none, vector1.data(), vector2.data(), vector3.data(), vector4.data());
            scatter(vector2, out.aba_tau_bar);
            scatter(vector3, out.aba_q_bar);
            scatter(vector4, out.aba_v_bar);
            articulus::mass_matvec_vjp(model, workspace, vjp, q.data(), da.data(), a_bar.data(),
                vector1.data(), vector2.data(), vector3.data());
            scatter(vector2, out.mass_q_bar);
            scatter(vector3, out.mass_x_bar);
            articulus::inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), dtau.data(),
                a_bar.data(), vector1.data(), vector2.data(), vector3.data());
            scatter(vector2, out.inverse_q_bar);
            scatter(vector3, out.inverse_x_bar);
            articulus::center_of_mass(
                model, workspace, q.data(), &out.com[static_cast<std::size_t>(robot)]);
        }
        return out;
    }

    // Relative to the largest expected entry: the varied inertias reach large values in float.
    template <class T>
    void expect_all_near(
        const std::vector<T>& actual, const std::vector<T>& expected, const char* message)
    {
        expect(actual.size() == expected.size(), message);
        T scale = T(1);
        for (const T value : expected) {
            scale = std::max(scale, std::abs(value));
        }
        const T tolerance = scale * (std::is_same_v<T, float> ? T(5e-3) : T(1e-9));
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(actual[i], expected[i], tolerance, message);
        }
    }

    template <class T>
    void expect_results_near(const Results<T>& actual, const Results<T>& expected)
    {
        expect_all_near(actual.tau, expected.tau, "per-robot RNEA");
        expect_all_near(actual.a, expected.a, "per-robot ABA");
        expect_all_near(actual.M, expected.M, "per-robot CRBA");
        expect_all_near(actual.Minv, expected.Minv, "per-robot Minv");
        expect_all_near(actual.dtau_dq, expected.dtau_dq, "per-robot dtau/dq");
        expect_all_near(actual.dtau_dv, expected.dtau_dv, "per-robot dtau/dv");
        expect_all_near(actual.ddq_dq, expected.ddq_dq, "per-robot da/dq");
        expect_all_near(actual.ddq_dv, expected.ddq_dv, "per-robot da/dv");
        expect_all_near(actual.ddq_dtau, expected.ddq_dtau, "per-robot da/dtau");
        expect_all_near(actual.Mx, expected.Mx, "per-robot mass_matvec");
        expect_all_near(actual.z, expected.z, "per-robot inverse_mass_matvec");
        expect_all_near(actual.jvp_dtau, expected.jvp_dtau, "per-robot rnea_jvp");
        expect_all_near(actual.jvp_da, expected.jvp_da, "per-robot aba_jvp");
        expect_all_near(actual.rnea_q_bar, expected.rnea_q_bar, "per-robot rnea_vjp q_bar");
        expect_all_near(actual.rnea_v_bar, expected.rnea_v_bar, "per-robot rnea_vjp v_bar");
        expect_all_near(actual.rnea_a_bar, expected.rnea_a_bar, "per-robot rnea_vjp a_bar");
        expect_all_near(actual.aba_tau_bar, expected.aba_tau_bar, "per-robot aba_vjp tau_bar");
        expect_all_near(actual.aba_q_bar, expected.aba_q_bar, "per-robot aba_vjp q_bar");
        expect_all_near(actual.aba_v_bar, expected.aba_v_bar, "per-robot aba_vjp v_bar");
        expect_all_near(actual.mass_q_bar, expected.mass_q_bar, "per-robot mass_matvec_vjp q_bar");
        expect_all_near(actual.mass_x_bar, expected.mass_x_bar, "per-robot mass_matvec_vjp x_bar");
        expect_all_near(actual.inverse_q_bar, expected.inverse_q_bar,
            "per-robot inverse_mass_matvec_vjp q_bar");
        expect_all_near(actual.inverse_x_bar, expected.inverse_x_bar,
            "per-robot inverse_mass_matvec_vjp x_bar");
        for (std::size_t robot = 0; robot < expected.com.size(); ++robot) {
            const T tolerance = std::is_same_v<T, float> ? T(5e-3) : T(1e-10);
            expect_vec_near(actual.com[robot], expected.com[robot], tolerance, "per-robot COM");
        }
    }

} // namespace articulus_test::per_robot
