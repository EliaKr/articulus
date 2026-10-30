#include <articulus/articulus.hpp>

// Replaces the global allocation functions for this executable; keep this the
// only translation unit in it that includes the header.
#include "../support/allocation_counter.hpp"
#include "../support/mixed_joint_model.hpp"
#include "../support/test_runner.hpp"

#include <cstddef>
#include <random>
#include <vector>

namespace articulus_test::scalar_allocations
{

    // The scalar workspace owns every buffer the algorithms need, so after its
    // construction no algorithm call may allocate, including the first one.
    template <class T> void check_scalar_calls_do_not_allocate()
    {
        const articulus::Model<T> model = make_mixed_joint_model<T>();
        articulus::Workspace<T> workspace(model);

        const int nq = model.nq();
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        const int frames = model.num_frames();
        const int last_body = bodies - 1;
        const int last_frame = frames - 1;

        std::vector<T> q(static_cast<std::size_t>(nq));
        std::vector<T> q_to(static_cast<std::size_t>(nq));
        std::vector<T> q_out(static_cast<std::size_t>(nq));
        std::vector<T> v(static_cast<std::size_t>(nv));
        std::vector<T> a(static_cast<std::size_t>(nv));
        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> tangent(static_cast<std::size_t>(nv));
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv);
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * nv);
        std::vector<T> com_derivative(static_cast<std::size_t>(3) * nv);
        std::vector<articulus::SE3<T>> body_poses(static_cast<std::size_t>(bodies));
        std::vector<articulus::SE3<T>> frame_poses(static_cast<std::size_t>(frames));
        std::vector<articulus::SpatialMotion<T>> body_motion(static_cast<std::size_t>(bodies));
        std::vector<articulus::SpatialMotion<T>> frame_motion(static_cast<std::size_t>(frames));
        std::vector<articulus::SpatialForce<T>> external(static_cast<std::size_t>(bodies));

        std::mt19937_64 generator(11);
        articulus::random_configuration(model, generator, q.data());
        articulus::random_configuration(model, generator, q_to.data());
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            v[static_cast<std::size_t>(coordinate)] = T(0.05) * T(coordinate % 5 - 2);
            a[static_cast<std::size_t>(coordinate)] = T(0.03) * T(coordinate % 3 - 1);
            tau[static_cast<std::size_t>(coordinate)] = T(0.02) * T(coordinate % 7 - 3);
        }

        using articulus::ReferenceFrame;
        allocation::Report report;
        int sink = 0;
        for (int iteration = 0; iteration < 3; ++iteration) {
            // Poses.
            report.check("forward_kinematics", [&] {
                articulus::forward_kinematics(model, workspace, q.data(), body_poses.data());
            });
            report.check("update_frames",
                [&] { articulus::update_frames(model, workspace, frame_poses.data()); });
            report.check("forward_frame_kinematics", [&] {
                articulus::forward_frame_kinematics(
                    model, workspace, q.data(), body_poses.data(), frame_poses.data());
            });

            // Velocities and accelerations, in both reference frames.
            for (const ReferenceFrame reference :
                { ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned }) {
                report.check("forward_velocities", [&] {
                    articulus::forward_velocities(
                        model, workspace, q.data(), v.data(), body_motion.data(), reference);
                });
                report.check("update_frame_velocities", [&] {
                    articulus::update_frame_velocities(
                        model, workspace, frame_motion.data(), reference);
                });
                report.check("frame_velocity", [&] {
                    frame_motion[0]
                        = articulus::frame_velocity(model, workspace, last_frame, reference);
                });
                report.check("forward_frame_velocities", [&] {
                    articulus::forward_frame_velocities(model, workspace, q.data(), v.data(),
                        body_motion.data(), frame_motion.data(), reference);
                });
                report.check("forward_accelerations", [&] {
                    articulus::forward_accelerations(model, workspace, q.data(), v.data(), a.data(),
                        body_motion.data(), reference);
                });
                report.check("update_frame_accelerations", [&] {
                    articulus::update_frame_accelerations(
                        model, workspace, frame_motion.data(), reference);
                });
                report.check("frame_acceleration", [&] {
                    frame_motion[0]
                        = articulus::frame_acceleration(model, workspace, last_frame, reference);
                });
                report.check("forward_frame_accelerations", [&] {
                    articulus::forward_frame_accelerations(model, workspace, q.data(), v.data(),
                        a.data(), body_motion.data(), frame_motion.data(), reference);
                });
            }

            // Dynamics, without and with external forces.
            report.check("rnea", [&] {
                articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
            });
            report.check("rnea with external forces", [&] {
                articulus::rnea(
                    model, workspace, q.data(), v.data(), a.data(), external.data(), tau.data());
            });
            report.check("aba", [&] {
                articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
            });
            report.check("aba with external forces", [&] {
                articulus::aba(
                    model, workspace, q.data(), v.data(), tau.data(), external.data(), a.data());
            });
            report.check(
                "crba", [&] { articulus::crba(model, workspace, q.data(), mass_matrix.data()); });

            // Center of mass, its Jacobian and their time derivatives.
            {
                articulus::Vec3<T> com, vcom, acom;
                std::vector<T> com_jacobian(static_cast<std::size_t>(3) * nv);
                report.check("center_of_mass",
                    [&] { articulus::center_of_mass(model, workspace, q.data(), &com); });
                report.check("center_of_mass velocity", [&] {
                    articulus::center_of_mass(model, workspace, q.data(), v.data(), &com, &vcom);
                });
                report.check("center_of_mass acceleration", [&] {
                    articulus::center_of_mass(
                        model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
                });
                report.check("center_of_mass_jacobian", [&] {
                    articulus::center_of_mass_jacobian(
                        model, workspace, q.data(), com_jacobian.data());
                });
                report.check("center_of_mass_jacobian_time_derivative", [&] {
                    articulus::center_of_mass_jacobian_time_derivative(
                        model, workspace, q.data(), v.data(), com_jacobian.data());
                });
            }

            // Jacobians, recomputed from q and from cached poses.
            for (const ReferenceFrame reference :
                { ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned }) {
                // The cached variants need the full set of body poses, which a
                // Jacobian computed from q (support path only) does not leave.
                report.check("compute_jacobians from q",
                    [&] { articulus::compute_jacobians(model, workspace, q.data()); });
                report.check("forward_kinematics",
                    [&] { articulus::forward_kinematics(model, workspace, q.data()); });
                report.check("compute_jacobians cached",
                    [&] { articulus::compute_jacobians(model, workspace); });
                report.check("body_jacobian cached", [&] {
                    articulus::body_jacobian(
                        model, workspace, last_body, jacobian.data(), reference);
                });
                report.check("frame_jacobian cached", [&] {
                    articulus::frame_jacobian(
                        model, workspace, last_frame, jacobian.data(), reference);
                });
                report.check("body_jacobian from q", [&] {
                    articulus::body_jacobian(
                        model, workspace, q.data(), last_body, jacobian.data(), reference);
                });
                report.check("frame_jacobian from q", [&] {
                    articulus::frame_jacobian(
                        model, workspace, q.data(), last_frame, jacobian.data(), reference);
                });
                report.check("body_jacobian_time_derivative", [&] {
                    articulus::body_jacobian_time_derivative(model, workspace, q.data(), v.data(),
                        last_body, jacobian.data(), reference);
                });
                report.check("frame_jacobian_time_derivative", [&] {
                    articulus::frame_jacobian_time_derivative(model, workspace, q.data(), v.data(),
                        last_frame, jacobian.data(), reference);
                });
                report.check("compute_jacobians_time_derivative", [&] {
                    articulus::compute_jacobians_time_derivative(
                        model, workspace, q.data(), v.data());
                });
                report.check("body_jacobian_time_derivative rate-cached", [&] {
                    articulus::body_jacobian_time_derivative(
                        model, workspace, last_body, jacobian.data(), reference);
                });
                report.check("frame_jacobian_time_derivative rate-cached", [&] {
                    articulus::frame_jacobian_time_derivative(
                        model, workspace, last_frame, jacobian.data(), reference);
                });
                report.check("center_of_mass_jacobian_time_derivative rate-cached", [&] {
                    articulus::center_of_mass_jacobian_time_derivative(
                        model, workspace, com_derivative.data());
                });
            }

            // Configuration-space operations.
            report.check("zero", [&] { articulus::zero(model, q_out.data()); });
            report.check("neutral", [&] { articulus::neutral(model, q_out.data()); });
            report.check("integrate",
                [&] { articulus::integrate(model, q.data(), v.data(), T(0.01), q_out.data()); });
            report.check("difference",
                [&] { articulus::difference(model, q.data(), q_to.data(), tangent.data()); });
            report.check("interpolate", [&] {
                articulus::interpolate(model, q.data(), q_to.data(), T(0.25), q_out.data());
            });
            report.check("distance",
                [&] { sink += articulus::distance(model, q.data(), q_to.data()) > T(0) ? 1 : 0; });
            report.check("random_configuration",
                [&] { articulus::random_configuration(model, generator, q_out.data()); });
            report.check("is_configuration_valid",
                [&] { sink += articulus::is_configuration_valid(model, q.data()) ? 1 : 0; });
        }
        (void)sink;
        report.require_none("scalar algorithm calls");
    }

    TestCases cases()
    {
        return {
            { "scalar_calls_do_not_allocate<float>",
                [] {
                    allocation::require_probe_works();
                    check_scalar_calls_do_not_allocate<float>();
                } },
            { "scalar_calls_do_not_allocate<double>",
                [] {
                    allocation::require_probe_works();
                    check_scalar_calls_do_not_allocate<double>();
                } },
        };
    }

} // namespace articulus_test::scalar_allocations
