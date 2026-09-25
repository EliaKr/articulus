#include <articulus/articulus.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#include "../support/assertions.hpp"
#include "../support/principal_axis_model.hpp"

namespace articulus_test::scalar_spatial
{

    void test_math_constants()
    {
        using namespace articulus::math;
        expect_near(constants<double>::pi, std::acos(-1.0), 0.0, "double pi constant");
        expect_near(
            constants<float>::pi, static_cast<float>(std::acos(-1.0F)), 0.0F, "float pi constant");
        expect(constants<float>::epsilon > constants<double>::epsilon,
            "type-dependent machine epsilon");
        expect(constants<float>::finite_difference_step > constants<double>::finite_difference_step,
            "type-dependent finite-difference step");
        expect(constants<float>::small_angle_squared > constants<double>::small_angle_squared,
            "type-dependent small-angle threshold");
    }

    void test_spatial_math()
    {
        using T = double;
        const articulus::Vec3<T> a { 1.0, 2.0, 3.0 };
        const articulus::Vec3<T> b { -2.0, 1.0, 4.0 };
        const auto c = a.cross(b);
        expect_near(c.x, 5.0, 1e-12, "Vec3 cross x");
        expect_near(c.y, -10.0, 1e-12, "Vec3 cross y");
        expect_near(c.z, 5.0, 1e-12, "Vec3 cross z");

        const auto R = articulus::SO3<T>::exp({ 0.2, -0.1, 0.3 });
        const auto recovered = R.log();
        expect_near(recovered.x, 0.2, 1e-10, "SO3 log x");
        expect_near(recovered.y, -0.1, 1e-10, "SO3 log y");
        expect_near(recovered.z, 0.3, 1e-10, "SO3 log z");

        const articulus::SE3<T> pose { R, { 1.0, 2.0, -0.5 } };
        const auto pose_recovered = articulus::SE3<T>::exp(pose.log());
        const auto error = pose_recovered.inverse() * pose;
        expect_near(error.translation.norm(), 0.0, 1e-10, "SE3 exp/log translation");
        expect_near(error.rotation.log().norm(), 0.0, 1e-10, "SE3 exp/log rotation");

        const auto point = pose.act({ 0.5, -1.0, 2.0 });
        const auto point_recovered = pose.inverse().act(point);
        expect_near((point_recovered - articulus::Vec3<T> { 0.5, -1.0, 2.0 }).norm(), 0.0, 1e-10,
            "SE3 inverse");

        const articulus::SpatialTransform<T> transform
            = articulus::SpatialTransform<T>::from_pose(pose);
        const articulus::SpatialForce<T> child_force { { 0.7, -0.4, 0.2 }, { -1.0, 0.5, 0.3 } };
        const auto parent_force = transform.apply_force_to_parent(child_force);
        const auto expected_force = pose.rotation.matrix() * child_force.force;
        const auto expected_torque
            = pose.rotation.matrix() * child_force.torque + pose.translation.cross(expected_force);
        expect_near((parent_force.force - expected_force).norm(), 0.0, 1e-12,
            "Spatial force transform force");
        expect_near((parent_force.torque - expected_torque).norm(), 0.0, 1e-12,
            "Spatial force transform torque");
    }

    // The ABA inertia kernels exploit symmetry. Check them against the general
    // (unsymmetrized) formulas, and that their results are exactly symmetric.
    template <class T> void check_symmetric_inertia_kernels(double tolerance)
    {
        std::mt19937_64 generator(2718);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        const auto random_vec = [&](double scale) {
            return articulus::Vec3<T> { static_cast<T>(scale * unit(generator)),
                static_cast<T>(scale * unit(generator)), static_cast<T>(scale * unit(generator)) };
        };
        const auto expect_symmetric
            = [](const articulus::SpatialMatrix6<T>& matrix, const char* message) {
                  for (int row = 0; row < 6; ++row) {
                      for (int column = row + 1; column < 6; ++column) {
                          expect(matrix(row, column) == matrix(column, row), message);
                      }
                  }
              };
        for (int trial = 0; trial < 64; ++trial) {
            const T scale = static_cast<T>(1.0 + 0.5 * unit(generator));
            articulus::SpatialMatrix6<T> matrix = articulus::SpatialMatrix6<T>::from_inertia(
                articulus::SpatialInertia<T>::from_com(scale, random_vec(0.3),
                    { T(0.7) * scale, T(0.01), T(0.02), T(0.01), T(0.8) * scale, T(0.03), T(0.02),
                        T(0.03), T(0.9) * scale }));
            // Start from an exactly symmetric matrix and apply rank-one updates.
            for (int row = 0; row < 6; ++row) {
                for (int column = row + 1; column < 6; ++column) {
                    matrix(column, row) = matrix(row, column);
                }
            }
            for (int update = 0; update < 3; ++update) {
                const articulus::SpatialForce<T> column { random_vec(1.0), random_vec(1.0) };
                const T weight = static_cast<T>(-0.2 - 0.1 * std::abs(unit(generator)));
                articulus::SpatialMatrix6<T> naive = matrix;
                const T values[6] = { column.torque.x, column.torque.y, column.torque.z,
                    column.force.x, column.force.y, column.force.z };
                for (int row = 0; row < 6; ++row) {
                    for (int index = 0; index < 6; ++index) {
                        naive(row, index) -= values[row] * weight * values[index];
                    }
                }
                matrix.subtract_rank_one(column, weight);
                for (int row = 0; row < 6; ++row) {
                    for (int index = 0; index < 6; ++index) {
                        expect_near(matrix(row, index), naive(row, index),
                            tolerance * (1.0 + std::abs(static_cast<double>(naive(row, index)))),
                            "rank-one update matches the dense formula");
                    }
                }
                expect_symmetric(matrix, "rank-one update keeps the matrix exactly symmetric");
            }

            const auto rotation = articulus::SO3<T>::exp(random_vec(2.0));
            const articulus::SpatialTransform<T> transform { rotation.matrix(), random_vec(1.5) };
            const auto fast = matrix.transform_symmetric_to_parent(transform);
            const auto reference = matrix.transform_to_parent(transform);
            for (int row = 0; row < 6; ++row) {
                for (int index = 0; index < 6; ++index) {
                    expect_near(fast(row, index), reference(row, index),
                        tolerance * (1.0 + std::abs(static_cast<double>(reference(row, index)))),
                        "symmetric transform matches the general X^T A X");
                }
            }
            expect_symmetric(fast, "symmetric transform result is exactly symmetric");
        }
    }

    void test_symmetric_inertia_kernels()
    {
        check_symmetric_inertia_kernels<double>(1e-12);
        check_symmetric_inertia_kernels<float>(2e-4);
    }

    // Rotations about an exact coordinate axis (or its negation) take a
    // specialised kinematics path selected by a tag set when the joint is built.
    void test_axis_kind_classification()
    {
        using articulus::AxisKind;
        using articulus::Vec3;
        expect(articulus::RevoluteJoint<double> { }.axis_kind == AxisKind::X,
            "default revolute joint is about +X");
        const struct
        {
            Vec3<double> axis;
            AxisKind kind;
        } cases[] = {
            { { 1.0, 0.0, 0.0 }, AxisKind::X },
            { { -1.0, 0.0, 0.0 }, AxisKind::X },
            { { 0.0, 1.0, 0.0 }, AxisKind::Y },
            { { 0.0, -1.0, 0.0 }, AxisKind::Y },
            { { 0.0, 0.0, 1.0 }, AxisKind::Z },
            { { 0.0, 0.0, -1.0 }, AxisKind::Z },
            { { 2.0, 0.0, 0.0 }, AxisKind::X },
            { { 0.0, 0.0, -0.5 }, AxisKind::Z },
            { { 1.0, 1e-12, 0.0 }, AxisKind::Generic },
            { { 1.0, 1.0, 0.0 }, AxisKind::Generic },
            { { 0.3, -0.5, 0.8 }, AxisKind::Generic },
        };
        for (const auto& item : cases) {
            expect(articulus::RevoluteJoint<double>(item.axis).axis_kind == item.kind,
                "revolute axis classification");
            expect(articulus::ContinuousRotationJoint<double>(item.axis).axis_kind == item.kind,
                "continuous rotation axis classification");
            expect(articulus::RevoluteJoint<double>(item.axis).cast<float>().axis_kind == item.kind
                    || item.kind == AxisKind::Generic,
                "axis classification survives a precision cast");
        }
    }

    // The specialised composition must equal the general one (Xtree composed
    // with the axis-angle pose) for every axis sign and a range of angles, and
    // must also agree with the same joint forced onto the general path.
    template <class T> void check_axis_compose_matches_general(double tolerance)
    {
        std::mt19937_64 generator(31415);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        const auto random_vec = [&](double scale) {
            return articulus::Vec3<T> { static_cast<T>(scale * unit(generator)),
                static_cast<T>(scale * unit(generator)), static_cast<T>(scale * unit(generator)) };
        };
        const articulus::Vec3<T> axes[6]
            = { { T(1), T(0), T(0) }, { T(-1), T(0), T(0) }, { T(0), T(1), T(0) },
                  { T(0), T(-1), T(0) }, { T(0), T(0), T(1) }, { T(0), T(0), T(-1) } };
        const T angles[] = { T(-3.0), T(-0.4), T(0), T(0.7), T(2.9) };
        for (const auto& axis : axes) {
            for (const T angle : angles) {
                const articulus::SpatialTransform<T> Xtree {
                    articulus::SO3<T>::exp(random_vec(2.0)).matrix(), random_vec(1.0)
                };
                const articulus::RevoluteJoint<T> joint(axis);
                articulus::RevoluteJoint<T> forced_general = joint;
                forced_general.axis_kind = articulus::AxisKind::Generic;
                const auto fast = joint.compose(Xtree, &angle);
                const auto general
                    = articulus::SpatialTransform<T>::compose(Xtree, joint.pose(&angle));
                const auto forced = forced_general.compose(Xtree, &angle);
                for (int entry = 0; entry < 9; ++entry) {
                    expect_near(fast.E.v[entry], general.E.v[entry], tolerance,
                        "axis-aligned Xup matches the general composition");
                    expect_near(fast.E.v[entry], forced.E.v[entry], tolerance,
                        "axis-aligned Xup matches the forced general path");
                }
                expect_near(fast.r.x, general.r.x, tolerance, "axis-aligned Xup translation x");
                expect_near(fast.r.y, general.r.y, tolerance, "axis-aligned Xup translation y");
                expect_near(fast.r.z, general.r.z, tolerance, "axis-aligned Xup translation z");
            }
        }
    }

    // End to end: a chain with exactly axis-aligned joints (specialised path) and
    // the same chain with every axis tilted by a tiny amount (general path) must
    // give the same poses, dynamics, and Jacobians up to the size of the tilt.
    template <class T> void check_axis_aligned_model_matches_tilted(double tolerance)
    {
        const T tilt = std::is_same_v<T, float> ? T(1e-6) : T(1e-9);
        const articulus::Model<T> aligned = articulus_test::make_principal_axis_model<T>();
        const articulus::Model<T> general = articulus_test::make_principal_axis_model<T>(tilt);
        articulus::Workspace<T> aligned_workspace(aligned);
        articulus::Workspace<T> general_workspace(general);
        const int nq = aligned.nq();
        const int nv = aligned.nv();
        const int bodies = aligned.num_bodies();
        std::mt19937_64 generator(2024);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<T> q(static_cast<std::size_t>(nq));
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> tau(static_cast<std::size_t>(nv));
            for (auto* values : { &q, &v, &a, &tau }) {
                for (auto& value : *values) {
                    value = static_cast<T>(2.5 * unit(generator));
                }
            }
            std::vector<articulus::SE3<T>> poses_a(static_cast<std::size_t>(bodies));
            std::vector<articulus::SE3<T>> poses_g(static_cast<std::size_t>(bodies));
            articulus::forward_kinematics(aligned, aligned_workspace, q.data(), poses_a.data());
            articulus::forward_kinematics(general, general_workspace, q.data(), poses_g.data());
            for (int body = 0; body < bodies; ++body) {
                expect_pose_near(poses_a[static_cast<std::size_t>(body)],
                    poses_g[static_cast<std::size_t>(body)], static_cast<T>(tolerance),
                    "axis-aligned FK matches the general path");
            }

            std::vector<T> tau_a(static_cast<std::size_t>(nv));
            std::vector<T> tau_g(static_cast<std::size_t>(nv));
            articulus::rnea(aligned, aligned_workspace, q.data(), v.data(), a.data(), tau_a.data());
            articulus::rnea(general, general_workspace, q.data(), v.data(), a.data(), tau_g.data());
            std::vector<T> acc_a(static_cast<std::size_t>(nv));
            std::vector<T> acc_g(static_cast<std::size_t>(nv));
            articulus::aba(
                aligned, aligned_workspace, q.data(), v.data(), tau.data(), acc_a.data());
            articulus::aba(
                general, general_workspace, q.data(), v.data(), tau.data(), acc_g.data());
            std::vector<T> jac_a(static_cast<std::size_t>(6) * nv);
            std::vector<T> jac_g(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(aligned, aligned_workspace, q.data(), bodies - 1, jac_a.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            articulus::body_jacobian(general, general_workspace, q.data(), bodies - 1, jac_g.data(),
                articulus::ReferenceFrame::LocalWorldAligned);
            for (int index = 0; index < nv; ++index) {
                const double scale_tau = 1.0 + std::abs(static_cast<double>(tau_g[index]));
                const double scale_acc = 1.0 + std::abs(static_cast<double>(acc_g[index]));
                expect_near(tau_a[index], tau_g[index], tolerance * scale_tau,
                    "axis-aligned RNEA matches the general path");
                expect_near(acc_a[index], acc_g[index], tolerance * scale_acc,
                    "axis-aligned ABA matches the general path");
            }
            for (int index = 0; index < 6 * nv; ++index) {
                expect_near(jac_a[index], jac_g[index], tolerance,
                    "axis-aligned Jacobian matches the general path");
            }
        }
    }

    void test_axis_specialization()
    {
        test_axis_kind_classification();
        check_axis_compose_matches_general<double>(1e-13);
        check_axis_compose_matches_general<float>(5e-6);
        check_axis_aligned_model_matches_tilted<double>(1e-6);
        check_axis_aligned_model_matches_tilted<float>(2e-3);
    }

    void run()
    {
        test_math_constants();
        test_spatial_math();
        test_symmetric_inertia_kernels();
        test_axis_specialization();
    }

} // namespace articulus_test::scalar_spatial
