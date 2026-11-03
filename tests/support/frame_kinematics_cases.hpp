#pragma once

#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/articulus.hpp>

#include <cstddef>
#include <random>
#include <vector>

#include "assertions.hpp"

// The oracle of the batched frame kinematics tests: every robot must equal the scalar algorithm.
namespace articulus_test::frame_kinematics_cases
{

    template <class T> articulus::Model<T> with_frames(articulus::Model<T> model)
    {
        const int last = model.num_bodies() - 1;
        model.add_frame("near_tip", last,
            { articulus::SO3<T>::exp({ T(0.3), T(-0.2), T(0.5) }), { T(0.1), T(0.05), T(-0.2) } });
        model.add_frame("middle", last / 2,
            { articulus::SO3<T>::exp({ T(-0.4), T(0.1), T(0.2) }), { T(-0.15), T(0.02), T(0.3) } });
        return model;
    }

    template <class T>
    std::vector<T> to_robot_major(const std::vector<T>& values, int dimension, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                result[static_cast<std::size_t>(robot) * dimension + coordinate]
                    = values[static_cast<std::size_t>(coordinate) * batch + robot];
            }
        }
        return result;
    }

    template <class T>
    std::vector<T> to_coordinate_major(const std::vector<T>& values, int dimension, int batch)
    {
        std::vector<T> result(values.size());
        for (int robot = 0; robot < batch; ++robot) {
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                result[static_cast<std::size_t>(coordinate) * batch + robot]
                    = values[static_cast<std::size_t>(robot) * dimension + coordinate];
            }
        }
        return result;
    }

    // Inputs in the batch layout: x[coordinate * batch + robot], frame arrays
    // array[(index * 6 + component) * batch + robot].
    template <class T> struct Inputs
    {
        std::vector<T> q, v, a, dq, dv, da, pose_bar, velocity_bar, acceleration_bar;

        Inputs(const articulus::Model<T>& model, int batch, int frame_count)
        {
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t motions = static_cast<std::size_t>(frame_count) * 6;
            std::mt19937_64 rng(21);
            std::uniform_real_distribution<T> uniform(T(-0.7), T(0.7));
            q.resize(static_cast<std::size_t>(model.nq()) * batch);
            std::vector<T> one(static_cast<std::size_t>(model.nq()));
            for (int robot = 0; robot < batch; ++robot) {
                articulus::random_configuration(model, rng, one.data());
                for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                    q[static_cast<std::size_t>(coordinate) * batch + robot]
                        = one[static_cast<std::size_t>(coordinate)];
                }
            }
            for (auto* values : { &v, &a, &dq, &dv, &da }) {
                values->resize(nv * batch);
                for (T& value : *values) {
                    value = uniform(rng);
                }
            }
            for (auto* values : { &pose_bar, &velocity_bar, &acceleration_bar }) {
                values->resize(motions * batch);
                for (T& value : *values) {
                    value = uniform(rng);
                }
            }
        }
    };

    template <class T> struct Results
    {
        std::vector<T> pose, velocity, acceleration;
        std::vector<T> pose_tangent, velocity_tangent, acceleration_tangent;
        std::vector<T> q_bar, v_bar, a_bar;

        Results(int nv, int batch, int frame_count)
        {
            const std::size_t motions = static_cast<std::size_t>(frame_count) * 6 * batch;
            pose.resize(static_cast<std::size_t>(frame_count) * 12 * batch);
            for (auto* values : { &velocity, &acceleration, &pose_tangent, &velocity_tangent,
                     &acceleration_tangent }) {
                values->resize(motions);
            }
            for (auto* values : { &q_bar, &v_bar, &a_bar }) {
                values->resize(static_cast<std::size_t>(nv) * batch);
            }
        }
    };

    template <class T>
    Results<T> scalar_results(const std::vector<articulus::Model<T>>& models, const Inputs<T>& in,
        const std::vector<int>& frames, int batch)
    {
        const int count = static_cast<int>(frames.size());
        const int nq = models[0].nq();
        const int nv = models[0].nv();
        Results<T> out(nv, batch, count);
        const auto gather = [&](const std::vector<T>& batched, int size, int robot) {
            std::vector<T> one(static_cast<std::size_t>(size));
            for (int i = 0; i < size; ++i) {
                one[static_cast<std::size_t>(i)]
                    = batched[static_cast<std::size_t>(i) * batch + robot];
            }
            return one;
        };
        const auto scatter = [&](const std::vector<T>& one, std::vector<T>& batched, int robot) {
            for (std::size_t i = 0; i < one.size(); ++i) {
                batched[i * batch + robot] = one[i];
            }
        };
        const std::size_t n = static_cast<std::size_t>(nv);
        const std::size_t motions = frames.size() * 6;
        for (int robot = 0; robot < batch; ++robot) {
            const articulus::Model<T>& model = models[static_cast<std::size_t>(robot)];
            articulus::Workspace<T> workspace(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::VjpWorkspace<T> vjp(model);
            const auto q = gather(in.q, nq, robot), v = gather(in.v, nv, robot),
                       a = gather(in.a, nv, robot), dq = gather(in.dq, nv, robot),
                       dv = gather(in.dv, nv, robot), da = gather(in.da, nv, robot);
            const int m = static_cast<int>(motions);
            const auto pose_bar = gather(in.pose_bar, m, robot),
                       velocity_bar = gather(in.velocity_bar, m, robot),
                       acceleration_bar = gather(in.acceleration_bar, m, robot);
            std::vector<T> pose(frames.size() * 12), m1(motions), m2(motions), m3(motions), v1(n),
                v2(n), v3(n);
            articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                frames.data(), count, pose.data(), m1.data(), m2.data());
            scatter(pose, out.pose, robot);
            scatter(m1, out.velocity, robot);
            scatter(m2, out.acceleration, robot);
            articulus::frame_kinematics_jvp(model, workspace, jvp, q.data(), v.data(), a.data(),
                dq.data(), dv.data(), da.data(), frames.data(), count, m1.data(), m2.data(),
                m3.data());
            scatter(m1, out.pose_tangent, robot);
            scatter(m2, out.velocity_tangent, robot);
            scatter(m3, out.acceleration_tangent, robot);
            articulus::frame_kinematics_vjp(model, workspace, vjp, q.data(), v.data(), a.data(),
                frames.data(), count, pose_bar.data(), velocity_bar.data(), acceleration_bar.data(),
                v1.data(), v2.data(), v3.data());
            scatter(v1, out.q_bar, robot);
            scatter(v2, out.v_bar, robot);
            scatter(v3, out.a_bar, robot);
        }
        return out;
    }

    template <class T>
    void expect_results_near(const Results<T>& actual, const Results<T>& expected, T tolerance)
    {
        const auto near = [&](const std::vector<T>& x, const std::vector<T>& y, const char* name) {
            expect(x.size() == y.size(), name);
            for (std::size_t i = 0; i < y.size(); ++i) {
                expect_near(x[i], y[i], tolerance, name);
            }
        };
        near(actual.pose, expected.pose, "pose");
        near(actual.velocity, expected.velocity, "velocity");
        near(actual.acceleration, expected.acceleration, "acceleration");
        near(actual.pose_tangent, expected.pose_tangent, "pose tangent");
        near(actual.velocity_tangent, expected.velocity_tangent, "velocity tangent");
        near(actual.acceleration_tangent, expected.acceleration_tangent, "acceleration tangent");
        near(actual.q_bar, expected.q_bar, "q_bar");
        near(actual.v_bar, expected.v_bar, "v_bar");
        near(actual.a_bar, expected.a_bar, "a_bar");
    }

} // namespace articulus_test::frame_kinematics_cases
