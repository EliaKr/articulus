#pragma once

// Shared robot-asset fixture and scalar oracles for SIMD and CUDA asset parity tests.

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "../assertions.hpp"
#include "../batched_external_forces.hpp"
#include "../robot_assets.hpp"

namespace articulus_test::parity
{

    template <class T> struct AssetKinematicsOutputs
    {
        std::vector<articulus::SE3<T>> body_poses, frame_poses;
        std::vector<articulus::SpatialMotion<T>> body_velocities, world_body_velocities;
        std::vector<articulus::SpatialMotion<T>> frame_velocities, world_frame_velocities;
        std::vector<articulus::SpatialMotion<T>> body_accelerations, world_body_accelerations;
        std::vector<articulus::SpatialMotion<T>> frame_accelerations, world_frame_accelerations;

        AssetKinematicsOutputs(int body_count, int frame_count, int batch_size) :
            body_poses(static_cast<std::size_t>(body_count) * batch_size),
            frame_poses(static_cast<std::size_t>(frame_count) * batch_size),
            body_velocities(body_poses.size()),
            world_body_velocities(body_poses.size()),
            frame_velocities(frame_poses.size()),
            world_frame_velocities(frame_poses.size()),
            body_accelerations(body_poses.size()),
            world_body_accelerations(body_poses.size()),
            frame_accelerations(frame_poses.size()),
            world_frame_accelerations(frame_poses.size())
        { }
    };

    // Loads a repository URDF asset, attaches a tip frame, samples a batch of states + external
    // forces, and provides scalar-oracle verification for kinematics, dynamics, and Jacobians.
    template <class T> struct AssetFixture
    {
        std::string name;
        articulus::Model<T> model;
        int target_body { 0 };
        int target_frame { 0 };
        int batch_size { 0 };
        articulus::BatchState<T> source;
        std::vector<T> external;

        AssetFixture(const robot_assets::Asset& asset, int batch_size_in, std::uint64_t seed) :
            name(asset.name),
            model(robot_assets::load<T>(asset)),
            target_body(model.num_bodies() - 1),
            target_frame(model.add_frame("articulus_test_tip", target_body,
                { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.18))),
                    { T(0.04), T(-0.03), T(0.06) } })),
            batch_size(batch_size_in),
            source(model, batch_size_in),
            external(static_cast<std::size_t>(model.num_bodies()) * 6 * batch_size_in)
        {
            const int nq = model.nq();
            const int nv = model.nv();
            const int body_count = model.num_bodies();
            std::mt19937_64 generator(seed);
            for (int env = 0; env < batch_size; ++env) {
                const std::vector<T> q = env == 0
                    ? robot_assets::representative_configuration(asset, model)
                    : robot_assets::random_configuration(model, generator);
                for (int c = 0; c < nq; ++c) {
                    source.q_of(env)[c] = q[static_cast<std::size_t>(c)];
                }
                const T scale = T(env + 1) / T(batch_size + 1);
                const bool high_velocity = batch_size >= 2 && env == batch_size - 1;
                for (int c = 0; c < nv; ++c) {
                    if (high_velocity) {
                        // Exercise significant Coriolis/centrifugal forces (|v| in [1.5, 3.5]).
                        const T sign = (c % 2 == 0) ? T(1) : T(-1);
                        source.v_of(env)[c]
                            = sign * (T(1.5) + T(2.0) * std::abs(std::sin(T(c + 1) * T(0.73))));
                        source.a_of(env)[c] = T(2.0) * std::cos(T(c + 1) * T(0.41));
                        source.tau_of(env)[c] = T(4.0) * std::sin(T(c + 1) * T(0.29));
                    } else {
                        source.v_of(env)[c] = T(0.025) * std::sin(T(c + 1) * T(0.31) + scale);
                        source.a_of(env)[c] = T(0.018) * std::cos(T(c + 1) * T(0.27) - scale);
                        source.tau_of(env)[c] = T(0.06) * std::sin(T(c + 1) * T(0.19) + scale);
                    }
                }
                const T ext_scale = high_velocity ? T(10) : T(1);
                for (int body = 0; body < body_count; ++body) {
                    set_batched_external_force(external, body, batch_size, env,
                        { { ext_scale * T(0.0008) * scale * T(body + 1),
                              ext_scale * T(-0.0005) * scale, ext_scale * T(0.0003) * T(body + 1) },
                            { ext_scale * T(-0.001) * scale, ext_scale * T(0.0007) * T(body + 1),
                                ext_scale * T(0.0004) } });
                }
                expect(articulus::is_configuration_valid(model, q.data()),
                    name + " asset configuration is invalid");
            }
        }

        std::vector<articulus::SpatialForce<T>> lane_forces(int env) const
        {
            const int body_count = model.num_bodies();
            std::vector<articulus::SpatialForce<T>> forces(static_cast<std::size_t>(body_count));
            for (int body = 0; body < body_count; ++body) {
                forces[static_cast<std::size_t>(body)]
                    = get_batched_external_force(external, body, batch_size, env);
            }
            return forces;
        }

        void verify_kinematics(const AssetKinematicsOutputs<T>& actual, T pose_tolerance,
            T motion_tolerance, const std::string& backend) const
        {
            const int body_count = model.num_bodies();
            const int frame_count = model.num_frames();
            const std::string tag = name + " " + backend;
            articulus::Workspace<T> ws(model);
            std::vector<articulus::SE3<T>> exp_bp(static_cast<std::size_t>(body_count));
            std::vector<articulus::SE3<T>> exp_fp(static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> exp_bv(static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> exp_wbv(static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> exp_fv(static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> exp_wfv(static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> exp_ba(static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> exp_wba(static_cast<std::size_t>(body_count));
            std::vector<articulus::SpatialMotion<T>> exp_fa(static_cast<std::size_t>(frame_count));
            std::vector<articulus::SpatialMotion<T>> exp_wfa(static_cast<std::size_t>(frame_count));

            for (int env = 0; env < batch_size; ++env) {
                const T* q = source.q_of(env);
                const T* v = source.v_of(env);
                const T* a = source.a_of(env);
                articulus::forward_frame_kinematics(model, ws, q, exp_bp.data(), exp_fp.data());
                articulus::forward_frame_velocities(model, ws, q, v, exp_bv.data(), exp_fv.data());
                articulus::forward_frame_velocities(model, ws, q, v, exp_wbv.data(), exp_wfv.data(),
                    articulus::ReferenceFrame::LocalWorldAligned);
                articulus::forward_frame_accelerations(
                    model, ws, q, v, a, exp_ba.data(), exp_fa.data());
                articulus::forward_frame_accelerations(model, ws, q, v, a, exp_wba.data(),
                    exp_wfa.data(), articulus::ReferenceFrame::LocalWorldAligned);

                const auto motion_limit = [&](const articulus::SpatialMotion<T>& m) {
                    const T mag = std::max(
                        { T(1), std::abs(m.angular.x), std::abs(m.angular.y), std::abs(m.angular.z),
                            std::abs(m.linear.x), std::abs(m.linear.y), std::abs(m.linear.z) });
                    return motion_tolerance * mag;
                };
                for (int b = 0; b < body_count; ++b) {
                    const std::size_t idx = static_cast<std::size_t>(env) * body_count + b;
                    expect_pose_near(actual.body_poses[idx], exp_bp[b], pose_tolerance,
                        tag + " body FK mismatch");
                    expect_motion_near(actual.body_velocities[idx], exp_bv[b],
                        motion_limit(exp_bv[b]), tag + " body velocity mismatch");
                    expect_motion_near(actual.world_body_velocities[idx], exp_wbv[b],
                        motion_limit(exp_wbv[b]), tag + " world body velocity mismatch");
                    expect_motion_near(actual.body_accelerations[idx], exp_ba[b],
                        motion_limit(exp_ba[b]), tag + " body acceleration mismatch");
                    expect_motion_near(actual.world_body_accelerations[idx], exp_wba[b],
                        motion_limit(exp_wba[b]), tag + " world body acceleration mismatch");
                }
                for (int f = 0; f < frame_count; ++f) {
                    const std::size_t idx = static_cast<std::size_t>(env) * frame_count + f;
                    expect_pose_near(actual.frame_poses[idx], exp_fp[f], pose_tolerance,
                        tag + " frame FK mismatch");
                    expect_motion_near(actual.frame_velocities[idx], exp_fv[f],
                        motion_limit(exp_fv[f]), tag + " frame velocity mismatch");
                    expect_motion_near(actual.world_frame_velocities[idx], exp_wfv[f],
                        motion_limit(exp_wfv[f]), tag + " world frame velocity mismatch");
                    expect_motion_near(actual.frame_accelerations[idx], exp_fa[f],
                        motion_limit(exp_fa[f]), tag + " frame acceleration mismatch");
                    expect_motion_near(actual.world_frame_accelerations[idx], exp_wfa[f],
                        motion_limit(exp_wfa[f]), tag + " world frame acceleration mismatch");
                }
            }
        }

        void verify_dynamics(const articulus::BatchState<T>& actual_rnea,
            const articulus::BatchState<T>& actual_aba, T tolerance,
            const std::string& backend) const
        {
            const int nv = model.nv();
            const std::string tag = name + " " + backend;
            articulus::Workspace<T> ws(model);
            std::vector<T> exp_tau(static_cast<std::size_t>(nv));
            std::vector<T> exp_a(static_cast<std::size_t>(nv));
            for (int env = 0; env < batch_size; ++env) {
                const auto forces = lane_forces(env);
                articulus::rnea(model, ws, source.q_of(env), source.v_of(env), source.a_of(env),
                    forces.data(), exp_tau.data());
                articulus::aba(model, ws, source.q_of(env), source.v_of(env), source.tau_of(env),
                    forces.data(), exp_a.data());
                for (int c = 0; c < nv; ++c) {
                    const std::size_t k = static_cast<std::size_t>(c);
                    expect_near(actual_rnea.tau_of(env)[c], exp_tau[k],
                        tolerance * std::max(T(1), std::abs(exp_tau[k])), tag + " RNEA mismatch");
                    expect_near(actual_aba.a_of(env)[c], exp_a[k],
                        tolerance * std::max(T(1), std::abs(exp_a[k])), tag + " ABA mismatch");
                }
            }
        }

        void verify_jacobians(const std::vector<T>& actual_body_j,
            const std::vector<T>& actual_frame_j, T tolerance, const std::string& backend) const
        {
            const int nv = model.nv();
            const std::string tag = name + " " + backend;
            articulus::Workspace<T> ws(model);
            std::vector<T> exp_bj(static_cast<std::size_t>(6) * nv);
            std::vector<T> exp_fj(static_cast<std::size_t>(6) * nv);
            for (int env = 0; env < batch_size; ++env) {
                articulus::body_jacobian(model, ws, source.q_of(env), target_body, exp_bj.data(),
                    articulus::ReferenceFrame::LocalWorldAligned);
                articulus::frame_jacobian(model, ws, source.q_of(env), target_frame, exp_fj.data(),
                    articulus::ReferenceFrame::Local);
                for (int col = 0; col < nv; ++col) {
                    for (int row = 0; row < 6; ++row) {
                        const std::size_t local = static_cast<std::size_t>(6 * col + row);
                        const std::size_t idx = static_cast<std::size_t>(env) * 6 * nv + local;
                        expect_near(actual_body_j[idx], exp_bj[local], tolerance,
                            tag + " body Jacobian mismatch");
                        expect_near(actual_frame_j[idx], exp_fj[local], tolerance,
                            tag + " frame Jacobian mismatch");
                    }
                }
            }
        }
    };

} // namespace articulus_test::parity
