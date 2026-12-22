#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/center_of_mass_jvp.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_jvp.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
#include <articulus/algorithm/configuration_derivatives.hpp>
#include <articulus/algorithm/configuration_jvp.hpp>
#include <articulus/algorithm/configuration_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/algorithm/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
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
        std::vector<T> v_out(static_cast<std::size_t>(nv));
        std::vector<T> a(static_cast<std::size_t>(nv));
        std::vector<T> tau(static_cast<std::size_t>(nv));
        std::vector<T> tangent(static_cast<std::size_t>(nv));
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv);
        std::vector<T> mass_matrix(static_cast<std::size_t>(nv) * nv);
        std::vector<T> com_derivative(static_cast<std::size_t>(3) * nv);
        std::vector<T> cfg_mat0(static_cast<std::size_t>(nv) * nv);
        std::vector<T> cfg_mat1(static_cast<std::size_t>(nv) * nv);
        std::vector<T> cfg_vec0(static_cast<std::size_t>(nv));
        std::vector<T> cfg_vec1(static_cast<std::size_t>(nv));
        const int frame_list[2] = { 0, last_frame };
        std::vector<T> fk_pose(static_cast<std::size_t>(2) * 12);
        std::vector<T> fk_vel(static_cast<std::size_t>(2) * 6);
        std::vector<T> fk_acc(static_cast<std::size_t>(2) * 6);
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
        T alpha_bar = T(0);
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

            // Velocities, accelerations, and multi-frame kinematics in all three reference frames.
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                report.check("frame_kinematics", [&] {
                    articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                        frame_list, 2, fk_pose.data(), fk_vel.data(), fk_acc.data(), reference);
                });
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
            report.check("step", [&] {
                articulus::step(model, workspace, q.data(), v.data(), tau.data(), T(0.01),
                    q_out.data(), v_out.data());
            });
            report.check("step with external forces", [&] {
                articulus::step(model, workspace, q.data(), v.data(), tau.data(), T(0.01),
                    external.data(), static_cast<const articulus::ContactForces<T>*>(nullptr),
                    q_out.data(), v_out.data());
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
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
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

            // Configuration-space operations and their derivatives, JVPs, and VJPs.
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
            report.check("integrate_derivatives", [&] {
                articulus::integrate_derivatives(
                    model, q.data(), v.data(), T(0.01), cfg_mat0.data(), cfg_mat1.data());
            });
            report.check("difference_derivatives", [&] {
                articulus::difference_derivatives(
                    model, q.data(), q_to.data(), cfg_mat0.data(), cfg_mat1.data());
            });
            report.check("interpolate_derivatives", [&] {
                articulus::interpolate_derivatives(model, q.data(), q_to.data(), T(0.25),
                    cfg_mat0.data(), cfg_mat1.data(), cfg_vec0.data());
            });
            report.check("integrate_jvp", [&] {
                articulus::integrate_jvp(model, q.data(), v.data(), T(0.01), a.data(), tau.data(),
                    q_out.data(), cfg_vec0.data());
            });
            report.check("difference_jvp", [&] {
                articulus::difference_jvp(model, q.data(), q_to.data(), a.data(), tau.data(),
                    tangent.data(), cfg_vec0.data());
            });
            report.check("interpolate_jvp", [&] {
                articulus::interpolate_jvp(model, q.data(), q_to.data(), T(0.25), a.data(),
                    tau.data(), T(0.1), q_out.data(), cfg_vec0.data());
            });
            report.check("integrate_vjp", [&] {
                articulus::integrate_vjp(
                    model, q.data(), v.data(), T(0.01), a.data(), cfg_vec0.data(), cfg_vec1.data());
            });
            report.check("difference_vjp", [&] {
                articulus::difference_vjp(
                    model, q.data(), q_to.data(), a.data(), cfg_vec0.data(), cfg_vec1.data());
            });
            report.check("interpolate_vjp", [&] {
                articulus::interpolate_vjp(model, q.data(), q_to.data(), T(0.25), a.data(),
                    cfg_vec0.data(), cfg_vec1.data(), alpha_bar);
            });
        }
        (void)sink;
        (void)alpha_bar;
        report.require_none("scalar algorithm calls");
    }

    // The inverse mass matrix, the derivatives and the products, on a model with and without
    // mimic joints. Their workspaces are built before the first probe.
    template <class T>
    void check_derivative_calls_do_not_allocate(const articulus::Model<T>& base_model)
    {
        const articulus::Model<T> model = base_model.with_friction(
            std::vector<T>(static_cast<std::size_t>(base_model.nv()), T(0.1)), T(0.5));
        articulus::Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        articulus::AbaFactors<T> aba_factors(workspace);

        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t nb = static_cast<std::size_t>(model.num_bodies());
        const int last_body = model.num_bodies() - 1;
        const int last_frame = model.num_frames() - 1;
        const int frame_list[2] = { 0, last_frame };
        const int body_list[2] = { 0, last_body };

        std::vector<T> q(nq), q_next(nq);
        std::vector<T> v(nv), v_next(nv), a(nv), tau(nv), x(nv), dq(nv);
        std::vector<T> out0(nv), out1(nv), out2(nv), out3(nv);
        std::vector<T> matrix0(nv * nv), matrix1(nv * nv), matrix2(nv * nv);
        std::vector<T> matrix3(nv * nv), matrix4(nv * nv), matrix5(nv * nv);
        std::vector<T> six0(6), six1(6), columns0(nv * 6), columns1(nv * 6);
        std::vector<T> fk_pose(static_cast<std::size_t>(2) * 12);
        std::vector<T> fk_vel(static_cast<std::size_t>(2) * 6);
        std::vector<T> fk_acc(static_cast<std::size_t>(2) * 6);
        std::vector<T> fk_dpose(static_cast<std::size_t>(2) * 6);
        std::vector<T> fk_dvel(static_cast<std::size_t>(2) * 6);
        std::vector<T> fk_dacc(static_cast<std::size_t>(2) * 6);
        std::vector<T> fk_pose_bar(static_cast<std::size_t>(2) * 6, T(0.1));
        std::vector<T> fk_vel_bar(static_cast<std::size_t>(2) * 6, T(0.2));
        std::vector<T> fk_acc_bar(static_cast<std::size_t>(2) * 6, T(0.3));
        std::vector<T> fk_mat0(static_cast<std::size_t>(2) * nv * 6);
        std::vector<T> fk_mat1(static_cast<std::size_t>(2) * nv * 6);
        std::vector<T> fk_mat2(static_cast<std::size_t>(2) * nv * 6);
        std::vector<T> com_jac0(static_cast<std::size_t>(3) * nv);
        std::vector<T> com_jac1(static_cast<std::size_t>(3) * nv);
        std::vector<T> reg_inertial(nv * 10 * nb);
        std::vector<T> reg_placements(nv * 6 * nb);
        std::vector<T> reg_gravity(nv * 3);
        const T com_bar[3] = { T(0.1), T(-0.2), T(0.3) };
        const T vcom_bar[3] = { T(-0.1), T(0.2), T(0.4) };
        const T acom_bar[3] = { T(0.2), T(0.1), T(-0.3) };
        articulus::Vec3<T> com, vcom, acom, dcom, dvcom, dacom;
        articulus::ParameterRegressorOutputs<T> reg_out;
        reg_out.inertial_params = reg_inertial.data();
        reg_out.placements = reg_placements.data();
        reg_out.gravity = reg_gravity.data();
        reg_out.armature = out0.data();
        reg_out.damping = out1.data();
        reg_out.friction = out2.data();

        std::mt19937_64 generator(13);
        articulus::random_configuration(model, generator, q.data());
        for (std::size_t i = 0; i < nv; ++i) {
            v[i] = T(0.05) * T(int(i % 5) - 2);
            a[i] = T(0.03) * T(int(i % 3) - 1);
            tau[i] = T(0.02) * T(int(i % 7) - 3);
            x[i] = T(0.01) * T(int(i % 4) + 1);
            dq[i] = T(0.04) * T(int(i % 3) - 1);
        }

        // Multi-target Jacobian JVP/VJP sizes workspace.frame_chains lazily to the largest target
        // count seen; warm it up once for 2 targets.
        articulus::frame_jacobian_jvp(
            model, workspace, q.data(), dq.data(), frame_list, 2, fk_mat0.data(), fk_mat1.data());

        using articulus::ReferenceFrame;
        const articulus::SpatialForce<T>* const none = nullptr;
        allocation::Report report;
        for (int iteration = 0; iteration < 3; ++iteration) {
            report.check("inverse_mass_matrix", [&] {
                articulus::inverse_mass_matrix(model, workspace, q.data(), matrix0.data());
            });
            report.check("rnea_derivatives", [&] {
                articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    a.data(), none, matrix0.data(), matrix1.data());
            });
            report.check("aba_derivatives", [&] {
                articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau.data(), none, matrix0.data(), matrix1.data(), matrix2.data(), out0.data());
            });
            report.check("aba_derivatives without acceleration", [&] {
                articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau.data(), none, matrix0.data(), matrix1.data(), matrix2.data());
            });
            report.check("step", [&] {
                articulus::step(model, workspace, q.data(), v.data(), tau.data(), T(0.01),
                    q_next.data(), v_next.data());
            });
            report.check("step_derivatives", [&] {
                articulus::step_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau.data(), T(0.01), q_next.data(), v_next.data(), matrix0.data(),
                    matrix1.data(), matrix2.data(), matrix3.data(), matrix4.data(), matrix5.data());
            });
            report.check("step_jvp", [&] {
                articulus::step_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(),
                    dq.data(), x.data(), x.data(), T(0.01), q_next.data(), v_next.data(),
                    out0.data(), out1.data());
            });
            report.check("step_vjp", [&] {
                articulus::step_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), T(0.01),
                    v_next.data(), dq.data(), x.data(), out0.data(), out1.data(), out2.data());
            });
            report.check("aba_keep_factors", [&] {
                articulus::aba_keep_factors(
                    model, workspace, aba_factors, q.data(), v.data(), tau.data(), out0.data());
            });
            report.check("aba_vjp_from_factors", [&] {
                articulus::aba_vjp_from_factors(model, workspace, vjp, aba_factors, q.data(),
                    v.data(), tau.data(), x.data(), out1.data(), out2.data(), out3.data());
            });
            report.check("nonlinear_effects", [&] {
                articulus::nonlinear_effects(model, workspace, q.data(), v.data(), out0.data());
            });
            report.check("coriolis_matrix", [&] {
                articulus::coriolis_matrix(
                    model, workspace, derivatives, q.data(), v.data(), matrix0.data());
            });
            report.check("coriolis_matvec_jvp", [&] {
                articulus::coriolis_matvec_jvp(model, workspace, jvp, q.data(), v.data(), a.data(),
                    dq.data(), x.data(), x.data(), out0.data(), out1.data());
            });
            report.check("centroidal_momentum_time_variation", [&] {
                articulus::centroidal_momentum_time_variation(
                    model, workspace, q.data(), v.data(), a.data(), six0.data(), six1.data());
            });
            report.check("centroidal_map_time_variation", [&] {
                articulus::centroidal_map(model, workspace, q.data(), columns0.data());
                articulus::centroidal_map_time_variation(
                    model, workspace, q.data(), v.data(), columns1.data());
            });
            report.check("generalized_gravity",
                [&] { articulus::generalized_gravity(model, workspace, q.data(), out0.data()); });
            report.check("generalized_gravity_jvp", [&] {
                articulus::generalized_gravity_jvp(
                    model, workspace, q.data(), dq.data(), out0.data(), out1.data());
            });
            report.check("generalized_gravity_vjp", [&] {
                articulus::generalized_gravity_vjp(
                    model, workspace, q.data(), x.data(), out0.data(), out1.data());
            });
            report.check("potential_energy", [&] {
                six0[0] = articulus::potential_energy(model, workspace, q.data(), out0.data());
            });
            report.check("kinetic_energy", [&] {
                six0[0] = articulus::kinetic_energy(
                    model, workspace, q.data(), v.data(), out0.data(), out1.data());
            });
            report.check("centroidal_dynamics_derivatives", [&] {
                articulus::centroidal_dynamics_derivatives(model, workspace, q.data(), v.data(),
                    a.data(), columns0.data(), columns1.data(), columns0.data(), columns1.data());
            });
            report.check("coriolis_matrix_jvp", [&] {
                articulus::coriolis_matrix_jvp(model, workspace, derivatives, q.data(), v.data(),
                    dq.data(), x.data(), matrix0.data(), matrix1.data());
            });
            report.check("coriolis_matrix_vjp", [&] {
                articulus::coriolis_matrix_vjp(model, workspace, derivatives, q.data(), v.data(),
                    matrix2.data(), out0.data(), out1.data());
            });
            report.check("centroidal_map_vjp", [&] {
                articulus::centroidal_map_vjp(
                    model, workspace, derivatives, q.data(), columns0.data(), out0.data());
            });
            report.check("centroidal_map_time_variation_jvp", [&] {
                articulus::centroidal_map_time_variation_jvp(model, workspace, derivatives,
                    q.data(), v.data(), dq.data(), x.data(), columns0.data(), columns1.data());
            });
            report.check("centroidal_map_time_variation_vjp", [&] {
                articulus::centroidal_map_time_variation_vjp(model, workspace, derivatives,
                    q.data(), v.data(), columns0.data(), out0.data(), out1.data());
            });
            report.check("centroidal_map_time_variation_matvec_jvp", [&] {
                articulus::centroidal_map_time_variation_matvec_jvp(model, workspace, jvp, q.data(),
                    v.data(), a.data(), dq.data(), x.data(), x.data(), six0.data(), six1.data());
            });
            report.check("rnea_jvp", [&] {
                articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                    x.data(), x.data(), none, none, out0.data(), out1.data());
            });
            report.check("aba_jvp", [&] {
                articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                    x.data(), x.data(), none, none, out0.data(), out1.data());
            });
            report.check("mass_matvec", [&] {
                articulus::mass_matvec(model, workspace, jvp, q.data(), x.data(), out0.data());
            });
            report.check("inverse_mass_matvec", [&] {
                articulus::inverse_mass_matvec(
                    model, workspace, jvp, q.data(), x.data(), out0.data());
            });
            report.check("rnea_vjp", [&] {
                articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), x.data(),
                    none, out0.data(), out1.data(), out2.data(), out3.data());
            });
            report.check("aba_vjp", [&] {
                articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), x.data(),
                    none, out0.data(), out1.data(), out2.data(), out3.data());
            });
            report.check("mass_matvec_vjp", [&] {
                articulus::mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(), dq.data(),
                    out0.data(), out1.data(), out2.data());
            });
            report.check("inverse_mass_matvec_vjp", [&] {
                articulus::inverse_mass_matvec_vjp(model, workspace, vjp, q.data(), x.data(),
                    dq.data(), out0.data(), out1.data(), out2.data());
            });

            // Frame kinematics derivatives, JVPs, and VJPs across all three reference frames.
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                report.check("frame_kinematics", [&] {
                    articulus::frame_kinematics(model, workspace, q.data(), v.data(), a.data(),
                        frame_list, 2, fk_pose.data(), fk_vel.data(), fk_acc.data(), reference);
                });
                report.check("frame_velocity_derivatives", [&] {
                    articulus::frame_velocity_derivatives(model, workspace, q.data(), v.data(),
                        frame_list, 2, fk_mat0.data(), fk_mat1.data(), fk_vel.data(), reference);
                });
                report.check("frame_acceleration_derivatives", [&] {
                    articulus::frame_acceleration_derivatives(model, workspace, q.data(), v.data(),
                        a.data(), frame_list, 2, fk_mat0.data(), fk_mat1.data(), fk_mat2.data(),
                        fk_acc.data(), reference);
                });
                report.check("frame_kinematics_jvp", [&] {
                    articulus::frame_kinematics_jvp(model, workspace, jvp, q.data(), v.data(),
                        a.data(), dq.data(), x.data(), x.data(), frame_list, 2, fk_dpose.data(),
                        fk_dvel.data(), fk_dacc.data(), fk_pose.data(), fk_vel.data(),
                        fk_acc.data(), reference);
                });
                report.check("frame_kinematics_vjp", [&] {
                    articulus::frame_kinematics_vjp(model, workspace, vjp, q.data(), v.data(),
                        a.data(), frame_list, 2, fk_pose_bar.data(), fk_vel_bar.data(),
                        fk_acc_bar.data(), out0.data(), out1.data(), out2.data(), reference);
                });
                report.check("frame_jacobian_jvp single", [&] {
                    articulus::frame_jacobian_jvp(model, workspace, q.data(), dq.data(), last_frame,
                        fk_mat0.data(), fk_mat1.data(), reference);
                });
                report.check("frame_jacobian_jvp multi", [&] {
                    articulus::frame_jacobian_jvp(model, workspace, q.data(), dq.data(), frame_list,
                        2, fk_mat0.data(), fk_mat1.data(), reference);
                });
                report.check("frame_jacobian_vjp single", [&] {
                    articulus::frame_jacobian_vjp(model, workspace, q.data(), last_frame,
                        fk_mat0.data(), out0.data(), reference);
                });
                report.check("frame_jacobian_vjp multi", [&] {
                    articulus::frame_jacobian_vjp(model, workspace, q.data(), frame_list, 2,
                        fk_mat0.data(), out0.data(), reference);
                });
                report.check("body_jacobian_jvp single", [&] {
                    articulus::body_jacobian_jvp(model, workspace, q.data(), dq.data(), last_body,
                        fk_mat0.data(), fk_mat1.data(), reference);
                });
                report.check("body_jacobian_jvp multi", [&] {
                    articulus::body_jacobian_jvp(model, workspace, q.data(), dq.data(), body_list,
                        2, fk_mat0.data(), fk_mat1.data(), reference);
                });
                report.check("body_jacobian_vjp single", [&] {
                    articulus::body_jacobian_vjp(model, workspace, q.data(), last_body,
                        fk_mat0.data(), out0.data(), reference);
                });
                report.check("body_jacobian_vjp multi", [&] {
                    articulus::body_jacobian_vjp(model, workspace, q.data(), body_list, 2,
                        fk_mat0.data(), out0.data(), reference);
                });
            }

            // Center of mass JVPs and VJPs.
            report.check("center_of_mass_jacobian_jvp", [&] {
                articulus::center_of_mass_jacobian_jvp(
                    model, workspace, q.data(), dq.data(), com_jac0.data(), com_jac1.data());
            });
            report.check("center_of_mass_jvp velocity", [&] {
                articulus::center_of_mass_jvp(model, workspace, jvp, q.data(), v.data(), dq.data(),
                    x.data(), com, vcom, dcom, dvcom);
            });
            report.check("center_of_mass_jvp acceleration", [&] {
                articulus::center_of_mass_jvp(model, workspace, jvp, q.data(), v.data(), a.data(),
                    dq.data(), x.data(), x.data(), com, vcom, acom, dcom, dvcom, dacom);
            });
            report.check("center_of_mass_vjp position", [&] {
                articulus::center_of_mass_vjp(model, workspace, q.data(), com_bar, out0.data());
            });
            report.check("center_of_mass_vjp velocity", [&] {
                articulus::center_of_mass_vjp(model, workspace, q.data(), v.data(), com_bar,
                    vcom_bar, out0.data(), out1.data());
            });
            report.check("center_of_mass_vjp acceleration", [&] {
                articulus::center_of_mass_vjp(model, workspace, vjp, q.data(), v.data(), a.data(),
                    com_bar, vcom_bar, acom_bar, out0.data(), out1.data(), out2.data());
            });
            report.check("center_of_mass_jacobian_vjp", [&] {
                articulus::center_of_mass_jacobian_vjp(
                    model, workspace, q.data(), com_jac0.data(), out0.data());
            });

            // Parameter regressors and Jacobians.
            report.check("joint_torque_regressor inertial", [&] {
                articulus::joint_torque_regressor(
                    model, workspace, q.data(), v.data(), a.data(), reg_inertial.data());
            });
            report.check("joint_torque_regressor full", [&] {
                articulus::joint_torque_regressor(
                    model, workspace, derivatives, q.data(), v.data(), a.data(), reg_out);
            });
            report.check("rnea_gravity_jacobian", [&] {
                articulus::rnea_gravity_jacobian(model, workspace, q.data(), reg_gravity.data());
            });
            report.check("rnea_joint_dynamics_jacobian", [&] {
                articulus::rnea_joint_dynamics_jacobian(
                    model, v.data(), a.data(), out0.data(), out1.data(), out2.data());
            });
        }
        report.require_none("scalar derivative and product calls");
    }

    template <class T> articulus::Model<T> make_mimic_model()
    {
        using articulus::JointModel;
        using articulus::SE3;
        using articulus::SO3;
        using articulus::Vec3;
        const auto place
            = [](T x) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, T(0), T(0) } }; };
        const auto link = articulus::SpatialInertia<T>::from_com(
            T(1), { T(0.1), T(0), T(0) }, articulus::Mat3<T>::identity() * T(0.02));
        articulus::Model<T> model;
        model.add_root();
        const Vec3<T> axis { T(0), T(0), T(1) };
        const int first
            = model.add_body("first", 0, JointModel<T>::revolute(axis), place(T(0)), link);
        const int second
            = model.add_body("second", first, JointModel<T>::revolute(axis), place(T(0.3)), link);
        const int finger = model.add_mimic_body("finger", second, JointModel<T>::revolute(axis),
            place(T(0.2)), second, T(-1), T(0), link);
        model.add_frame("root_marker", 0, place(T(0.05)));
        model.add_frame("tool", finger, place(T(0.1)));
        return model;
    }

    // Every function that takes contacts, with a contact of each coordinates (world-fixed ones
    // turn with their body, which takes the extra passes).
    template <class T> void check_contact_calls_do_not_allocate(const articulus::Model<T>& base)
    {
        using articulus::ContactKind;
        using articulus::ReferenceFrame;
        articulus::Model<T> model = base;
        const int last = model.num_bodies() - 1;
        const int tip = model.add_frame("tip", last,
            articulus::SE3<T> { articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.3) }),
                { T(0.05), T(0.1), T(-0.02) } });
        const int middle = model.add_frame("middle", 1);
        const articulus::ContactSet<T> set(model,
            { { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tip, ContactKind::Wrench, ReferenceFrame::World },
                { middle, ContactKind::Point, ReferenceFrame::Local },
                { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned } });

        articulus::Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t dimension = static_cast<std::size_t>(set.force_dimension());
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> q_next(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(nv), v_next(nv), a(nv), tau(nv), dq(nv), out0(nv), out1(nv), out2(nv),
            out3(nv);
        std::vector<T> matrix0(nv * nv), matrix1(nv * nv), matrix2(nv * nv), matrix3(nv * nv),
            matrix4(nv * nv), matrix5(nv * nv);
        std::vector<T> lambda(dimension), lambda_out(dimension), dlambda(dimension),
            dlambda_out(dimension), lambda_bar(dimension), r(dimension), dr(dimension),
            Jc(dimension * nv);
        std::mt19937_64 generator(17);
        articulus::random_configuration(model, generator, q.data());
        for (std::size_t i = 0; i < nv; ++i) {
            v[i] = T(0.05) * T(int(i % 5) - 2);
            a[i] = T(0.03) * T(int(i % 3) - 1);
            tau[i] = T(0.02) * T(int(i % 7) - 3);
            dq[i] = T(0.04) * T(int(i % 3) - 1);
        }
        for (std::size_t i = 0; i < dimension; ++i) {
            lambda[i] = T(0.3) * T(int(i % 5) - 2);
            dlambda[i] = T(0.1) * T(int(i % 3) - 1);
        }
        const articulus::ContactForces<T> forces { &set, lambda.data() };
        const articulus::ContactForces<T> with_tangents { &set, lambda.data(), dlambda.data() };
        const articulus::ContactForces<T> with_cotangents { &set, lambda.data(), nullptr,
            lambda_bar.data() };

        // The constrained dynamics, with Baumgarte's terms against compatible references (each
        // contact frame's current pose at q) and zero velocity so the redundant 4-contact set is
        // mathematically compatible.
        articulus::ConstraintSettings<T> settings { };
        settings.max_iterations = 4;
        settings.Kp = T(2);
        settings.Kd = T(1);
        std::vector<T> v_zero(nv, T(0));
        std::vector<articulus::SE3<T>> frames(static_cast<std::size_t>(model.num_frames()));
        articulus::forward_frame_kinematics(
            model, workspace, q.data(), static_cast<articulus::SE3<T>*>(nullptr), frames.data());
        std::vector<T> references(static_cast<std::size_t>(set.size()) * 7, T(0));
        for (int contact = 0; contact < set.size(); ++contact) {
            const auto& world = frames[static_cast<std::size_t>(set.contacts()[contact].frame)];
            const auto quat = world.rotation.quaternion();
            const std::size_t off = static_cast<std::size_t>(contact) * 7;
            references[off + 0] = quat.w;
            references[off + 1] = quat.x;
            references[off + 2] = quat.y;
            references[off + 3] = quat.z;
            references[off + 4] = world.translation.x;
            references[off + 5] = world.translation.y;
            references[off + 6] = world.translation.z;
        }
        articulus::ConstraintSettings<T> direct = settings;
        direct.solver = articulus::ConstraintSolver::Direct;
        std::vector<T> constrained0(dimension * nv), constrained1(dimension * nv),
            constrained2(dimension * nv), G(dimension * dimension);

        // The workspace sizes its per-contact and dense scratch on its first constrained calls with
        // a set.
        articulus::constrained_aba(model, workspace, set, q.data(), v_zero.data(), tau.data(),
            settings, out0.data(), lambda.data(), references.data());
        articulus::constrained_aba_derivatives(model, workspace, derivatives, jvp, set, q.data(),
            v_zero.data(), tau.data(), settings, out0.data(), lambda.data(), matrix0.data(),
            matrix1.data(), matrix2.data(), constrained0.data(), constrained1.data(),
            constrained2.data(), references.data());

        const articulus::SpatialForce<T>* const none = nullptr;
        allocation::Report report;
        for (int iteration = 0; iteration < 3; ++iteration) {
            report.check("rnea with contacts", [&] {
                articulus::rnea(
                    model, workspace, q.data(), v.data(), a.data(), none, forces, out0.data());
            });
            report.check("rnea_jvp with contacts", [&] {
                articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), a.data(), dq.data(),
                    dq.data(), dq.data(), none, none, with_tangents, out0.data(), out1.data());
            });
            report.check("rnea_vjp with contacts", [&] {
                articulus::rnea_vjp(model, workspace, vjp, q.data(), v.data(), a.data(), dq.data(),
                    none, with_cotangents, out0.data(), out1.data(), out2.data(), out3.data());
            });
            report.check("rnea_derivatives with contacts", [&] {
                articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    a.data(), none, forces, matrix0.data(), matrix1.data());
            });
            report.check("aba with contacts", [&] {
                articulus::aba(
                    model, workspace, q.data(), v.data(), tau.data(), none, forces, out0.data());
            });
            report.check("aba_jvp with contacts", [&] {
                articulus::aba_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(), dq.data(),
                    dq.data(), dq.data(), none, none, with_tangents, out0.data(), out1.data());
            });
            report.check("aba_vjp with contacts", [&] {
                articulus::aba_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), dq.data(),
                    none, with_cotangents, out0.data(), out1.data(), out2.data(), out3.data());
            });
            report.check("aba_derivatives with contacts", [&] {
                articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau.data(), none, forces, matrix0.data(), matrix1.data(), matrix2.data(),
                    out0.data());
            });
            report.check("step with contacts", [&] {
                articulus::step(model, workspace, q.data(), v.data(), tau.data(), T(0.01), forces,
                    q_next.data(), v_next.data());
            });
            report.check("step_derivatives with contacts", [&] {
                articulus::step_derivatives(model, workspace, derivatives, q.data(), v.data(),
                    tau.data(), T(0.01), none, &forces, q_next.data(), v_next.data(),
                    matrix0.data(), matrix1.data(), matrix2.data(), matrix3.data(), matrix4.data(),
                    matrix5.data());
            });
            report.check("step_jvp with contacts", [&] {
                articulus::step_jvp(model, workspace, jvp, q.data(), v.data(), tau.data(),
                    dq.data(), dq.data(), dq.data(), T(0.01), with_tangents, q_next.data(),
                    v_next.data(), out0.data(), out1.data());
            });
            report.check("step_vjp with contacts", [&] {
                articulus::step_vjp(model, workspace, vjp, q.data(), v.data(), tau.data(), T(0.01),
                    v_next.data(), dq.data(), a.data(), with_cotangents, out0.data(), out1.data(),
                    out2.data());
            });
            report.check("nonlinear_effects with contacts", [&] {
                articulus::nonlinear_effects(
                    model, workspace, q.data(), v.data(), none, forces, out0.data());
            });
            report.check("nonlinear_effects_jvp with contacts", [&] {
                articulus::nonlinear_effects_jvp(model, workspace, jvp, q.data(), v.data(),
                    dq.data(), dq.data(), none, with_tangents, out0.data(), out1.data());
            });
            report.check("nonlinear_effects_vjp with contacts", [&] {
                articulus::nonlinear_effects_vjp(model, workspace, vjp, q.data(), v.data(),
                    dq.data(), none, with_cotangents, out0.data(), out1.data(), out2.data());
            });
            report.check("contact_jacobian",
                [&] { articulus::contact_jacobian(model, workspace, set, q.data(), Jc.data()); });
            report.check("contact_jacobian_transpose_matvec", [&] {
                articulus::contact_jacobian_transpose_matvec(
                    model, workspace, forces, q.data(), out0.data());
            });
            report.check("contact_jacobian_transpose_matvec_jvp", [&] {
                articulus::contact_jacobian_transpose_matvec_jvp(
                    model, workspace, with_tangents, q.data(), dq.data(), out0.data(), out1.data());
            });
            report.check("contact_jacobian_transpose_matvec_vjp", [&] {
                articulus::contact_jacobian_transpose_matvec_vjp(model, workspace, with_cotangents,
                    q.data(), dq.data(), out0.data(), out1.data());
            });
            report.check("contact_acceleration", [&] {
                articulus::contact_acceleration(
                    model, workspace, set, q.data(), v.data(), a.data(), r.data());
            });
            report.check("contact_acceleration_jvp", [&] {
                articulus::contact_acceleration_jvp(model, workspace, jvp, set, q.data(), v.data(),
                    a.data(), dq.data(), dq.data(), dq.data(), r.data(), dr.data());
            });
            report.check("contact_acceleration_vjp", [&] {
                articulus::contact_acceleration_vjp(model, workspace, vjp, set, q.data(), v.data(),
                    a.data(), dlambda.data(), r.data(), out0.data(), out1.data(), out2.data());
            });
            report.check("constrained_aba", [&] {
                articulus::constrained_aba(model, workspace, set, q.data(), v_zero.data(),
                    tau.data(), settings, out0.data(), lambda.data(), references.data());
            });
            report.check("constrained_aba_jvp", [&] {
                articulus::constrained_aba_jvp(model, workspace, jvp, set, q.data(), v_zero.data(),
                    tau.data(), dq.data(), v.data(), a.data(), settings, out0.data(), lambda.data(),
                    out1.data(), dlambda.data(), references.data());
            });
            report.check("constrained_aba_vjp", [&] {
                articulus::constrained_aba_vjp(model, workspace, vjp, set, q.data(), v_zero.data(),
                    tau.data(), a.data(), dlambda.data(), settings, out0.data(), lambda.data(),
                    out1.data(), out2.data(), out3.data(), references.data());
            });
            report.check("constrained_aba_derivatives", [&] {
                articulus::constrained_aba_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), v_zero.data(), tau.data(), settings, out0.data(), lambda.data(),
                    matrix0.data(), matrix1.data(), matrix2.data(), constrained0.data(),
                    constrained1.data(), constrained2.data(), references.data());
            });
            report.check("constrained_step", [&] {
                articulus::constrained_step(model, workspace, set, q.data(), v_zero.data(),
                    tau.data(), T(0.01), settings, q_next.data(), v_next.data(), lambda_out.data(),
                    references.data(), &forces);
            });
            report.check("constrained_step_jvp", [&] {
                articulus::constrained_step_jvp(model, workspace, jvp, set, q.data(), v_zero.data(),
                    tau.data(), dq.data(), v.data(), a.data(), T(0.01), settings, q_next.data(),
                    v_next.data(), lambda_out.data(), out0.data(), out1.data(), dlambda_out.data(),
                    references.data(), &with_tangents);
            });
            report.check("constrained_step_vjp", [&] {
                articulus::constrained_step_vjp(model, workspace, vjp, set, q.data(), v_zero.data(),
                    tau.data(), T(0.01), v_next.data(), dq.data(), a.data(), dlambda.data(),
                    settings, lambda_out.data(), out0.data(), out1.data(), out2.data(),
                    references.data(), &with_cotangents);
            });
            report.check("constrained_step_derivatives", [&] {
                articulus::constrained_step_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), v_zero.data(), tau.data(), T(0.01), settings, q_next.data(),
                    v_next.data(), lambda_out.data(), matrix0.data(), matrix1.data(),
                    matrix2.data(), matrix3.data(), matrix4.data(), matrix5.data(),
                    constrained0.data(), constrained1.data(), constrained2.data(),
                    references.data());
            });
            report.check("impulse_dynamics", [&] {
                articulus::impulse_dynamics(model, workspace, set, q.data(), v.data(), T(0.2),
                    settings, out0.data(), lambda.data());
            });
            report.check("impulse_dynamics_jvp", [&] {
                articulus::impulse_dynamics_jvp(model, workspace, jvp, set, q.data(), v.data(),
                    T(0.2), dq.data(), a.data(), settings, out0.data(), lambda.data(), out1.data(),
                    dlambda.data());
            });
            report.check("impulse_dynamics_vjp", [&] {
                articulus::impulse_dynamics_vjp(model, workspace, vjp, set, q.data(), v.data(),
                    T(0.2), a.data(), dlambda.data(), settings, out0.data(), lambda.data(),
                    out1.data(), out2.data());
            });
            report.check("impulse_dynamics_derivatives", [&] {
                articulus::impulse_dynamics_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), v.data(), T(0.2), settings, out0.data(), lambda.data(),
                    matrix0.data(), matrix1.data(), constrained0.data(), constrained1.data());
            });
            report.check("delassus",
                [&] { articulus::delassus(model, workspace, set, q.data(), G.data()); });
            report.check("constrained_aba direct", [&] {
                articulus::constrained_aba(model, workspace, set, q.data(), v_zero.data(),
                    tau.data(), direct, out0.data(), lambda.data(), references.data());
            });
            report.check("constrained_aba_jvp direct", [&] {
                articulus::constrained_aba_jvp(model, workspace, jvp, set, q.data(), v_zero.data(),
                    tau.data(), dq.data(), v.data(), a.data(), direct, out0.data(), lambda.data(),
                    out1.data(), dlambda.data(), references.data());
            });
            report.check("constrained_aba_vjp direct", [&] {
                articulus::constrained_aba_vjp(model, workspace, vjp, set, q.data(), v_zero.data(),
                    tau.data(), a.data(), dlambda.data(), direct, out0.data(), lambda.data(),
                    out1.data(), out2.data(), out3.data(), references.data());
            });
            report.check("impulse_dynamics_vjp direct", [&] {
                articulus::impulse_dynamics_vjp(model, workspace, vjp, set, q.data(), v.data(),
                    T(0.2), a.data(), dlambda.data(), direct, out0.data(), lambda.data(),
                    out1.data(), out2.data());
            });
            report.check("constrained_step direct", [&] {
                articulus::constrained_step(model, workspace, set, q.data(), v_zero.data(),
                    tau.data(), T(0.01), direct, q_next.data(), v_next.data(), lambda_out.data(),
                    references.data(), &forces);
            });
            report.check("constrained_step_jvp direct", [&] {
                articulus::constrained_step_jvp(model, workspace, jvp, set, q.data(), v_zero.data(),
                    tau.data(), dq.data(), v.data(), a.data(), T(0.01), direct, q_next.data(),
                    v_next.data(), lambda_out.data(), out0.data(), out1.data(), dlambda_out.data(),
                    references.data(), &with_tangents);
            });
            report.check("constrained_step_vjp direct", [&] {
                articulus::constrained_step_vjp(model, workspace, vjp, set, q.data(), v_zero.data(),
                    tau.data(), T(0.01), v_next.data(), dq.data(), a.data(), dlambda.data(), direct,
                    lambda_out.data(), out0.data(), out1.data(), out2.data(), references.data(),
                    &with_cotangents);
            });
            report.check("constrained_step_derivatives direct", [&] {
                articulus::constrained_step_derivatives(model, workspace, derivatives, jvp, set,
                    q.data(), v_zero.data(), tau.data(), T(0.01), direct, q_next.data(),
                    v_next.data(), lambda_out.data(), matrix0.data(), matrix1.data(),
                    matrix2.data(), matrix3.data(), matrix4.data(), matrix5.data(),
                    constrained0.data(), constrained1.data(), constrained2.data(),
                    references.data());
            });
        }
        report.require_none("contact calls");
    }

    template <class T> void check_all()
    {
        allocation::require_probe_works();
        check_scalar_calls_do_not_allocate<T>();
        check_derivative_calls_do_not_allocate<T>(make_mixed_joint_model<T>());
        check_derivative_calls_do_not_allocate<T>(make_mimic_model<T>());
        check_contact_calls_do_not_allocate<T>(make_mixed_joint_model<T>());
        check_contact_calls_do_not_allocate<T>(make_mimic_model<T>());
    }

    TestCases cases()
    {
        return {
            { "scalar_calls_do_not_allocate<float>", [] { check_all<float>(); } },
            { "scalar_calls_do_not_allocate<double>", [] { check_all<double>(); } },
        };
    }

} // namespace articulus_test::scalar_allocations
