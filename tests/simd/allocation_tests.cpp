#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/centroidal_derivatives.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

// Replaces the global allocation functions for this executable; keep this the
// only translation unit in it that includes the header.
#include "../support/allocation_counter.hpp"
#include "../support/mixed_joint_model.hpp"
#include "../support/test_runner.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus_test::simd_allocations
{

    // Everything a SIMD Workspace, Batch or BatchView needs is allocated when
    // it is constructed. After that no algorithm call may allocate on any
    // thread, including the first call and including calls that hand work to the
    // worker pool. The batch size is deliberately not a multiple of the pack
    // width so the trailing partial pack is exercised.
    template <class T> void check_calls_do_not_allocate(int threads, int batch_size)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        using articulus::ReferenceFrame;
        using articulus::SE3;
        using articulus::SpatialMotion;

        const articulus::Model<T> model = make_mixed_joint_model<T>();
        const std::size_t robots = static_cast<std::size_t>(batch_size);
        const std::size_t bodies = static_cast<std::size_t>(model.num_bodies());
        const std::size_t frames = static_cast<std::size_t>(model.num_frames());
        const int last_body = model.num_bodies() - 1;
        const int last_frame = model.num_frames() - 1;

        articulus::simd::Batch<T, width> batch(model, batch_size, threads);
        articulus::BatchState<T> state(model, batch_size);
        articulus::simd::Workspace<T, width> workspace(model, batch_size, threads);
        articulus::simd::BatchView<T, width> view(model, workspace, state);
        if (threads >= 2 && batch.workspace().thread_count() < 2) {
            throw std::runtime_error("the multi-threaded case ran on a single thread");
        }

        // Every output the calls below write to is allocated up front.
        const std::size_t q_count = static_cast<std::size_t>(model.nq()) * robots;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> q_from(q_count);
        std::vector<T> q_to(q_count);
        std::vector<T> q_out(q_count);
        std::vector<T> tangent(nv * robots);
        std::vector<T> cfg_mat0(nv * nv * robots);
        std::vector<T> cfg_mat1(nv * nv * robots);
        std::vector<T> cfg_vec0(nv * robots);
        std::vector<T> cfg_vec1(nv * robots);
        std::vector<T> alpha_bar(robots);
        const int frame_list[2] = { 0, last_frame };
        std::vector<T> fk_pose(robots * 2 * 12);
        std::vector<T> fk_vel(robots * 2 * 6);
        std::vector<T> fk_acc(robots * 2 * 6);
        std::vector<T> distances(robots);
        std::vector<std::uint8_t> valid(robots);
        std::vector<T> jacobian(static_cast<std::size_t>(6) * nv * robots);
        std::vector<T> mass_matrix(nv * nv * robots);
        std::vector<SE3<T>> body_poses(bodies * robots);
        std::vector<SE3<T>> frame_poses(frames * robots);
        std::vector<SpatialMotion<T>> body_motion(bodies * robots);
        std::vector<SpatialMotion<T>> frame_motion(frames * robots);
        std::vector<SpatialMotion<T>> one_frame_motion(robots);
        const std::vector<T> external(static_cast<std::size_t>(6) * bodies * robots);

        std::mt19937_64 generator(7);
        articulus::simd::random_configuration(model, batch, generator, q_from.data());
        articulus::simd::random_configuration(model, batch, generator, q_to.data());
        articulus::simd::neutral(model, batch);
        articulus::simd::neutral(model, view);

        allocation::Report report;
        for (int iteration = 0; iteration < 2; ++iteration) {
            // Poses, with outputs written and read back.
            report.check("forward_kinematics",
                [&] { articulus::simd::forward_kinematics(model, batch, body_poses.data()); });
            report.check("update_frames",
                [&] { articulus::simd::update_frames(model, batch, frame_poses.data()); });
            report.check("forward_frame_kinematics", [&] {
                articulus::simd::forward_frame_kinematics(
                    model, batch, body_poses.data(), frame_poses.data());
            });
            report.check("download_body_poses", [&] { batch.download_body_poses(body_poses); });
            report.check("download_frame_poses", [&] { batch.download_frame_poses(frame_poses); });

            // Center of mass, its Jacobian and the Jacobian time derivatives.
            {
                std::vector<articulus::Vec3<T>> com(robots), vcom(robots), acom(robots);
                std::vector<T> com_jacobian(static_cast<std::size_t>(3) * model.nv() * robots);
                std::vector<T> product0(static_cast<std::size_t>(model.nv()) * robots),
                    product1(product0), wide0(static_cast<std::size_t>(6) * robots), wide1(wide0);
                report.check("nonlinear_effects",
                    [&] { articulus::simd::nonlinear_effects(model, batch, product0.data()); });
                report.check("coriolis_matvec", [&] {
                    articulus::simd::coriolis_matvec(model, batch.workspace(), batch.q_data(),
                        batch.v_data(), batch.a_data(), product0.data());
                });
                report.check("centroidal_momentum_time_variation", [&] {
                    articulus::simd::centroidal_momentum_time_variation(
                        model, batch, wide0.data(), wide1.data());
                });
                report.check("center_of_mass", [&] {
                    articulus::simd::center_of_mass(
                        model, batch, com.data(), vcom.data(), acom.data());
                });
                report.check("center_of_mass_jacobian", [&] {
                    articulus::simd::center_of_mass_jacobian(
                        model, batch.workspace(), batch.q_data(), com_jacobian.data());
                });
                report.check("center_of_mass_jacobian_time_derivative", [&] {
                    articulus::simd::center_of_mass_jacobian_time_derivative(model,
                        batch.workspace(), batch.q_data(), batch.v_data(), com_jacobian.data());
                });
                report.check("body_jacobian_time_derivative", [&] {
                    articulus::simd::body_jacobian_time_derivative(
                        model, batch, last_body, jacobian.data(), ReferenceFrame::Local);
                });
                report.check("frame_jacobian_time_derivative", [&] {
                    articulus::simd::frame_jacobian_time_derivative(
                        model, batch, last_frame, jacobian.data(), ReferenceFrame::World);
                });
                report.check("compute_jacobians_time_derivative",
                    [&] { articulus::simd::compute_jacobians_time_derivative(model, batch); });
                report.check("body_jacobian_time_derivative rate-cached", [&] {
                    articulus::simd::body_jacobian_time_derivative(model, batch.workspace(),
                        last_body, jacobian.data(), ReferenceFrame::Local);
                });
                report.check("center_of_mass_jacobian_time_derivative rate-cached", [&] {
                    articulus::simd::center_of_mass_jacobian_time_derivative(
                        model, batch.workspace(), com_jacobian.data());
                });
            }

            // Velocities, accelerations, and multi-frame kinematics in all three reference frames.
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                report.check("frame_kinematics", [&] {
                    articulus::simd::frame_kinematics(model, batch.workspace(), batch.q_data(),
                        batch.v_data(), batch.a_data(), frame_list, 2, fk_pose.data(),
                        fk_vel.data(), fk_acc.data(), reference);
                });
                report.check("forward_velocities", [&] {
                    articulus::simd::forward_velocities(
                        model, batch, body_motion.data(), reference);
                });
                report.check("update_frame_velocities", [&] {
                    articulus::simd::update_frame_velocities(
                        model, batch, frame_motion.data(), reference);
                });
                report.check("forward_frame_velocities", [&] {
                    articulus::simd::forward_frame_velocities(
                        model, batch, body_motion.data(), frame_motion.data(), reference);
                });
                report.check("frame_velocity", [&] {
                    articulus::simd::frame_velocity(
                        model, batch, last_frame, one_frame_motion.data(), reference);
                });
                report.check("download_body_velocities",
                    [&] { batch.download_body_velocities(body_motion, reference); });
                report.check("download_frame_velocities",
                    [&] { batch.download_frame_velocities(frame_motion, reference); });
                report.check("forward_accelerations", [&] {
                    articulus::simd::forward_accelerations(
                        model, batch, body_motion.data(), reference);
                });
                report.check("update_frame_accelerations", [&] {
                    articulus::simd::update_frame_accelerations(
                        model, batch, frame_motion.data(), reference);
                });
                report.check("forward_frame_accelerations", [&] {
                    articulus::simd::forward_frame_accelerations(
                        model, batch, body_motion.data(), frame_motion.data(), reference);
                });
                report.check("frame_acceleration", [&] {
                    articulus::simd::frame_acceleration(
                        model, batch, last_frame, one_frame_motion.data(), reference);
                });
                report.check("download_body_accelerations",
                    [&] { batch.download_body_accelerations(body_motion, reference); });
                report.check("download_frame_accelerations",
                    [&] { batch.download_frame_accelerations(frame_motion, reference); });
            }

            // Dynamics through Batch, the raw Workspace entry points and BatchView.
            report.check("rnea", [&] { articulus::simd::rnea(model, batch); });
            report.check("aba", [&] { articulus::simd::aba(model, batch); });
            report.check("crba", [&] { articulus::simd::crba(model, batch, mass_matrix.data()); });
            report.check("download_accelerations", [&] { batch.download_accelerations(state); });
            report.check("download_tau", [&] { batch.download_tau(state); });
            report.check("upload_tau", [&] { batch.upload_tau(state); });
            report.check("upload_state", [&] { batch.upload_state(state); });
            report.check("download_state", [&] { batch.download_state(state); });
            report.check("workspace rnea", [&] {
                articulus::simd::rnea(model, batch.workspace(), batch.q_data(), batch.v_data(),
                    batch.a_data(), batch.tau_data());
            });
            report.check("workspace aba", [&] {
                articulus::simd::aba(model, batch.workspace(), batch.q_data(), batch.v_data(),
                    batch.tau_data(), batch.a_data());
            });
            report.check("workspace crba", [&] {
                articulus::simd::crba(model, batch.workspace(), batch.q_data(), mass_matrix.data());
            });
            report.check("view rnea", [&] { articulus::simd::rnea(model, view); });
            report.check("view aba", [&] { articulus::simd::aba(model, view); });
            report.check(
                "view crba", [&] { articulus::simd::crba(model, view, mass_matrix.data()); });
            report.check("upload_external_forces", [&] { batch.upload_external_forces(external); });
            report.check("aba with external forces", [&] { articulus::simd::aba(model, batch); });
            report.check("clear_external_forces", [&] { batch.clear_external_forces(); });
            report.check("view external forces", [&] {
                view.set_external_forces(external.data());
                articulus::simd::aba(model, view);
                view.clear_external_forces();
            });

            // Jacobians: full, per target into a caller buffer, per target into
            // the batch's own buffer, from q and from cached poses.
            report.check(
                "compute_jacobians", [&] { articulus::simd::compute_jacobians(model, batch); });
            report.check("workspace compute_jacobians", [&] {
                articulus::simd::compute_jacobians(model, batch.workspace(), batch.q_data());
            });
            report.check(
                "view compute_jacobians", [&] { articulus::simd::compute_jacobians(model, view); });
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                report.check("forward_kinematics for cached Jacobians",
                    [&] { articulus::simd::forward_kinematics(model, batch); });
                report.check("body_jacobian cached", [&] {
                    articulus::simd::body_jacobian(
                        model, batch, last_body, jacobian.data(), reference);
                });
                report.check("frame_jacobian cached", [&] {
                    articulus::simd::frame_jacobian(
                        model, batch, last_frame, jacobian.data(), reference);
                });
                report.check("body_jacobian into batch buffer",
                    [&] { articulus::simd::body_jacobian(model, batch, last_body, reference); });
                report.check("frame_jacobian into batch buffer",
                    [&] { articulus::simd::frame_jacobian(model, batch, last_frame, reference); });
                report.check("download_jacobian", [&] { batch.download_jacobian(jacobian); });
                report.check("body_jacobian from q", [&] {
                    batch.workspace().invalidate_body_state();
                    articulus::simd::body_jacobian(
                        model, batch, last_body, jacobian.data(), reference);
                });
                report.check("frame_jacobian from q", [&] {
                    batch.workspace().invalidate_body_state();
                    articulus::simd::frame_jacobian(
                        model, batch, last_frame, jacobian.data(), reference);
                });
            }

            // Configuration helpers, all with a trailing partial pack.
            report.check("zero", [&] { articulus::simd::zero(model, batch); });
            report.check("neutral", [&] { articulus::simd::neutral(model, batch); });
            report.check("integrate", [&] { articulus::simd::integrate(model, batch, T(0.001)); });
            report.check(
                "view integrate", [&] { articulus::simd::integrate(model, view, T(0.001)); });
            report.check("difference", [&] {
                articulus::simd::difference(
                    model, batch, q_from.data(), q_to.data(), tangent.data());
            });
            report.check("interpolate", [&] {
                articulus::simd::interpolate(
                    model, batch, q_from.data(), q_to.data(), T(0.25), q_out.data());
            });
            report.check("distance", [&] {
                articulus::simd::distance(
                    model, batch, q_from.data(), q_to.data(), distances.data());
            });
            report.check("random_configuration",
                [&] { articulus::simd::random_configuration(model, batch, generator); });
            report.check("is_configuration_valid", [&] {
                articulus::simd::is_configuration_valid(model, batch, batch.q_data(), valid.data());
            });
            report.check("integrate_derivatives", [&] {
                articulus::simd::integrate_derivatives(model, batch.workspace(), q_from.data(),
                    tangent.data(), T(0.01), cfg_mat0.data(), cfg_mat1.data());
            });
            report.check("difference_derivatives", [&] {
                articulus::simd::difference_derivatives(model, batch.workspace(), q_from.data(),
                    q_to.data(), cfg_mat0.data(), cfg_mat1.data());
            });
            report.check("interpolate_derivatives", [&] {
                articulus::simd::interpolate_derivatives(model, batch.workspace(), q_from.data(),
                    q_to.data(), T(0.25), cfg_mat0.data(), cfg_mat1.data(), cfg_vec0.data());
            });
            report.check("integrate_jvp", [&] {
                articulus::simd::integrate_jvp(model, batch.workspace(), q_from.data(),
                    tangent.data(), T(0.01), tangent.data(), tangent.data(), q_out.data(),
                    cfg_vec0.data());
            });
            report.check("difference_jvp", [&] {
                articulus::simd::difference_jvp(model, batch.workspace(), q_from.data(),
                    q_to.data(), tangent.data(), tangent.data(), cfg_vec0.data(), cfg_vec1.data());
            });
            report.check("interpolate_jvp", [&] {
                articulus::simd::interpolate_jvp(model, batch.workspace(), q_from.data(),
                    q_to.data(), T(0.25), tangent.data(), tangent.data(), T(0.1), q_out.data(),
                    cfg_vec0.data());
            });
            report.check("integrate_vjp", [&] {
                articulus::simd::integrate_vjp(model, batch.workspace(), q_from.data(),
                    tangent.data(), T(0.01), tangent.data(), cfg_vec0.data(), cfg_vec1.data());
            });
            report.check("difference_vjp", [&] {
                articulus::simd::difference_vjp(model, batch.workspace(), q_from.data(),
                    q_to.data(), tangent.data(), cfg_vec0.data(), cfg_vec1.data());
            });
            report.check("interpolate_vjp", [&] {
                articulus::simd::interpolate_vjp(model, batch.workspace(), q_from.data(),
                    q_to.data(), T(0.25), tangent.data(), cfg_vec0.data(), cfg_vec1.data(),
                    alpha_bar.data());
            });
        }

        report.require_none("SIMD algorithm calls with " + std::to_string(threads)
            + " requested thread(s), " + std::to_string(batch_size) + " robots, "
            + std::to_string(batch.workspace().thread_count()) + " worker thread(s)");
    }

    // The inverse mass matrix, the derivatives and the products. Their scratch is allocated by the
    // first call that needs it, so one warm-up round runs before the probes.
    template <class T> void check_derivative_calls_do_not_allocate(int threads, int batch_size)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        const articulus::Model<T> base_model = make_mixed_joint_model<T>();
        const articulus::Model<T> model = base_model.with_friction(
            std::vector<T>(static_cast<std::size_t>(base_model.nv()), T(0.1)), T(0.5));
        articulus::simd::Workspace<T, width> workspace(model, batch_size, threads);
        articulus::simd::AbaFactors<T, width> aba_factors(model, workspace);

        const std::size_t robots = static_cast<std::size_t>(batch_size);
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t nb = static_cast<std::size_t>(model.num_bodies());
        const std::size_t flat = nv * robots;
        const int last_body = model.num_bodies() - 1;
        const int last_frame = model.num_frames() - 1;
        const int frame_list[2] = { 0, last_frame };
        const int body_list[2] = { 0, last_body };

        std::vector<T> q(nq * robots), q_next(nq * robots);
        std::vector<T> v(flat), v_next(flat), a(flat), tau(flat), x(flat), dq(flat);
        std::vector<T> out0(flat), out1(flat), out2(flat), out3(flat);
        std::vector<T> matrix0(nv * flat), matrix1(nv * flat), matrix2(nv * flat);
        std::vector<T> matrix3(nv * flat), matrix4(nv * flat), matrix5(nv * flat);
        std::vector<T> columns0(6 * flat), columns1(6 * flat);
        std::vector<T> fk_pose(robots * 2 * 12), fk_vel(robots * 2 * 6), fk_acc(robots * 2 * 6);
        std::vector<T> fk_dpose(robots * 2 * 6), fk_dvel(robots * 2 * 6), fk_dacc(robots * 2 * 6);
        std::vector<T> fk_pose_bar(robots * 2 * 6, T(0.1));
        std::vector<T> fk_vel_bar(robots * 2 * 6, T(0.2));
        std::vector<T> fk_acc_bar(robots * 2 * 6, T(0.3));
        std::vector<T> fk_mat0(robots * 2 * nv * 6), fk_mat1(robots * 2 * nv * 6),
            fk_mat2(robots * 2 * nv * 6);
        std::vector<T> com(3 * robots), vcom(3 * robots), acom(3 * robots);
        std::vector<T> dcom(3 * robots), dvcom(3 * robots), dacom(3 * robots);
        std::vector<T> com_bar(3 * robots, T(0.1)), vcom_bar(3 * robots, T(0.2)),
            acom_bar(3 * robots, T(0.3));
        std::vector<T> com_jac0(3 * flat), com_jac1(3 * flat);
        std::vector<T> reg_inertial(flat * 10 * nb);
        std::vector<T> reg_placements(flat * 6 * nb);
        std::vector<T> reg_gravity(flat * 3);
        articulus::ParameterRegressorOutputs<T> reg_out;
        reg_out.inertial_params = reg_inertial.data();
        reg_out.placements = reg_placements.data();
        reg_out.gravity = reg_gravity.data();
        reg_out.armature = out0.data();
        reg_out.damping = out1.data();
        reg_out.friction = out2.data();

        std::mt19937_64 generator(17);
        articulus::simd::Batch<T, width> batch(model, batch_size, threads);
        articulus::simd::random_configuration(model, batch, generator, q.data());
        for (std::size_t i = 0; i < flat; ++i) {
            v[i] = T(0.05) * T(int(i % 5) - 2);
            a[i] = T(0.03) * T(int(i % 3) - 1);
            tau[i] = T(0.02) * T(int(i % 7) - 3);
            x[i] = T(0.01) * T(int(i % 4) + 1);
            dq[i] = T(0.04) * T(int(i % 3) - 1);
        }

        using articulus::ReferenceFrame;
        allocation::Report report;
        const auto check = [&](const char* name, auto&& call) {
            call();
            report.check(name, call);
        };
        for (int iteration = 0; iteration < 2; ++iteration) {
            check("inverse_mass_matrix", [&] {
                articulus::simd::inverse_mass_matrix(model, workspace, q.data(), matrix0.data());
            });
            check("rnea_derivatives", [&] {
                articulus::simd::rnea_derivatives(
                    model, workspace, q.data(), v.data(), a.data(), matrix0.data(), matrix1.data());
            });
            check("aba_derivatives", [&] {
                articulus::simd::aba_derivatives(model, workspace, q.data(), v.data(), tau.data(),
                    matrix0.data(), matrix1.data(), matrix2.data(), out0.data());
            });
            check("step", [&] {
                articulus::simd::step(model, workspace, q.data(), v.data(), tau.data(), T(0.01),
                    q_next.data(), v_next.data());
            });
            check("step_derivatives", [&] {
                articulus::simd::step_derivatives(model, workspace, q.data(), v.data(), tau.data(),
                    T(0.01), q_next.data(), v_next.data(), matrix0.data(), matrix1.data(),
                    matrix2.data(), matrix3.data(), matrix4.data(), matrix5.data());
            });
            check("step_jvp", [&] {
                articulus::simd::step_jvp(model, workspace, q.data(), v.data(), tau.data(),
                    dq.data(), x.data(), x.data(), T(0.01), q_next.data(), v_next.data(),
                    out0.data(), out1.data());
            });
            check("step_vjp", [&] {
                articulus::simd::step_vjp(model, workspace, q.data(), v.data(), tau.data(), T(0.01),
                    v_next.data(), dq.data(), x.data(), out0.data(), out1.data(), out2.data());
            });
            check("aba_keep_factors", [&] {
                articulus::simd::aba_keep_factors(
                    model, workspace, aba_factors, q.data(), v.data(), tau.data(), out0.data());
            });
            check("aba_vjp_from_factors", [&] {
                articulus::simd::aba_vjp_from_factors(model, workspace, aba_factors, q.data(),
                    v.data(), tau.data(), x.data(), out1.data(), out2.data(), out3.data());
            });
            check("inverse_mass_matvec_keep_factors", [&] {
                articulus::simd::inverse_mass_matvec_keep_factors(
                    model, workspace, aba_factors, q.data(), x.data(), out0.data());
            });
            check("inverse_mass_matvec_vjp_from_factors", [&] {
                articulus::simd::inverse_mass_matvec_vjp_from_factors(
                    model, workspace, aba_factors, q.data(), dq.data(), out1.data(), out2.data());
            });
            check("step_keep_factors", [&] {
                articulus::simd::step_keep_factors(model, workspace, aba_factors, q.data(),
                    v.data(), tau.data(), T(0.01), q_next.data(), v_next.data());
            });
            check("step_vjp_from_factors", [&] {
                articulus::simd::step_vjp_from_factors(model, workspace, aba_factors, q.data(),
                    v.data(), tau.data(), T(0.01), v_next.data(), dq.data(), x.data(), out0.data(),
                    out1.data(), out2.data());
            });
            check("rnea_jvp", [&] {
                articulus::simd::rnea_jvp(model, workspace, q.data(), v.data(), a.data(), dq.data(),
                    x.data(), x.data(), out0.data(), out1.data());
            });
            check("aba_jvp", [&] {
                articulus::simd::aba_jvp(model, workspace, q.data(), v.data(), tau.data(),
                    dq.data(), x.data(), x.data(), out0.data(), out1.data());
            });
            check("mass_matvec", [&] {
                articulus::simd::mass_matvec(model, workspace, q.data(), x.data(), out0.data());
            });
            check("inverse_mass_matvec", [&] {
                articulus::simd::inverse_mass_matvec(
                    model, workspace, q.data(), x.data(), out0.data());
            });
            check("rnea_vjp", [&] {
                articulus::simd::rnea_vjp(model, workspace, q.data(), v.data(), a.data(), x.data(),
                    out0.data(), out1.data(), out2.data(), out3.data());
            });
            check("aba_vjp", [&] {
                articulus::simd::aba_vjp(model, workspace, q.data(), v.data(), tau.data(), x.data(),
                    out0.data(), out1.data(), out2.data(), out3.data());
            });
            check("mass_matvec_vjp", [&] {
                articulus::simd::mass_matvec_vjp(model, workspace, q.data(), x.data(), dq.data(),
                    out0.data(), out1.data(), out2.data());
            });
            check("inverse_mass_matvec_vjp", [&] {
                articulus::simd::inverse_mass_matvec_vjp(model, workspace, q.data(), x.data(),
                    dq.data(), out0.data(), out1.data(), out2.data());
            });
            check("generalized_gravity_vjp", [&] {
                articulus::simd::generalized_gravity_vjp(
                    model, workspace, q.data(), x.data(), out0.data(), out1.data());
            });
            check("kinetic_energy", [&] {
                articulus::simd::kinetic_energy(
                    model, workspace, q.data(), v.data(), out2.data(), out0.data(), out1.data());
            });
            check("centroidal_dynamics_derivatives", [&] {
                articulus::simd::centroidal_dynamics_derivatives(model, workspace, q.data(),
                    v.data(), a.data(), columns0.data(), columns1.data(), columns0.data(),
                    columns1.data());
            });
            check("coriolis_matrix_jvp", [&] {
                articulus::simd::coriolis_matrix_jvp(model, workspace, q.data(), v.data(),
                    dq.data(), x.data(), matrix0.data(), matrix1.data());
            });
            check("coriolis_matrix_vjp", [&] {
                articulus::simd::coriolis_matrix_vjp(
                    model, workspace, q.data(), v.data(), matrix2.data(), out0.data(), out1.data());
            });
            check("centroidal_map_vjp", [&] {
                articulus::simd::centroidal_map_vjp(
                    model, workspace, q.data(), columns0.data(), out0.data());
            });
            check("centroidal_map_time_variation_jvp", [&] {
                articulus::simd::centroidal_map_time_variation_jvp(model, workspace, q.data(),
                    v.data(), dq.data(), x.data(), columns0.data(), columns1.data());
            });
            check("centroidal_map_time_variation_vjp", [&] {
                articulus::simd::centroidal_map_time_variation_vjp(model, workspace, q.data(),
                    v.data(), columns0.data(), out0.data(), out1.data());
            });

            // Frame kinematics derivatives, JVPs, and VJPs across all three reference frames.
            for (const ReferenceFrame reference : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                check("frame_velocity_derivatives", [&] {
                    articulus::simd::frame_velocity_derivatives(model, workspace, q.data(),
                        v.data(), frame_list, 2, fk_mat0.data(), fk_mat1.data(), fk_vel.data(),
                        reference);
                });
                check("frame_acceleration_derivatives", [&] {
                    articulus::simd::frame_acceleration_derivatives(model, workspace, q.data(),
                        v.data(), a.data(), frame_list, 2, fk_mat0.data(), fk_mat1.data(),
                        fk_mat2.data(), fk_acc.data(), reference);
                });
                check("frame_kinematics_jvp", [&] {
                    articulus::simd::frame_kinematics_jvp(model, workspace, q.data(), v.data(),
                        a.data(), dq.data(), x.data(), x.data(), frame_list, 2, fk_dpose.data(),
                        fk_dvel.data(), fk_dacc.data(), fk_pose.data(), fk_vel.data(),
                        fk_acc.data(), reference);
                });
                check("frame_kinematics_vjp", [&] {
                    articulus::simd::frame_kinematics_vjp(model, workspace, q.data(), v.data(),
                        a.data(), frame_list, 2, fk_pose_bar.data(), fk_vel_bar.data(),
                        fk_acc_bar.data(), out0.data(), out1.data(), out2.data(), reference);
                });
                check("frame_jacobian_jvp single", [&] {
                    articulus::simd::frame_jacobian_jvp(model, workspace, q.data(), dq.data(),
                        last_frame, fk_mat0.data(), fk_mat1.data(), reference);
                });
                check("frame_jacobian_jvp multi", [&] {
                    articulus::simd::frame_jacobian_jvp(model, workspace, q.data(), dq.data(),
                        frame_list, 2, fk_mat0.data(), fk_mat1.data(), reference);
                });
                check("frame_jacobian_vjp single", [&] {
                    articulus::simd::frame_jacobian_vjp(model, workspace, q.data(), last_frame,
                        fk_mat0.data(), out0.data(), reference);
                });
                check("frame_jacobian_vjp multi", [&] {
                    articulus::simd::frame_jacobian_vjp(model, workspace, q.data(), frame_list, 2,
                        fk_mat0.data(), out0.data(), reference);
                });
                check("body_jacobian_jvp single", [&] {
                    articulus::simd::body_jacobian_jvp(model, workspace, q.data(), dq.data(),
                        last_body, fk_mat0.data(), fk_mat1.data(), reference);
                });
                check("body_jacobian_jvp multi", [&] {
                    articulus::simd::body_jacobian_jvp(model, workspace, q.data(), dq.data(),
                        body_list, 2, fk_mat0.data(), fk_mat1.data(), reference);
                });
                check("body_jacobian_vjp single", [&] {
                    articulus::simd::body_jacobian_vjp(model, workspace, q.data(), last_body,
                        fk_mat0.data(), out0.data(), reference);
                });
                check("body_jacobian_vjp multi", [&] {
                    articulus::simd::body_jacobian_vjp(model, workspace, q.data(), body_list, 2,
                        fk_mat0.data(), out0.data(), reference);
                });
            }

            // Center of mass JVPs and VJPs.
            check("center_of_mass_jvp velocity", [&] {
                articulus::simd::center_of_mass_jvp(model, workspace, q.data(), v.data(),
                    static_cast<const T*>(nullptr), dq.data(), x.data(),
                    static_cast<const T*>(nullptr), com.data(), dcom.data(), vcom.data(),
                    dvcom.data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr));
            });
            check("center_of_mass_jvp acceleration", [&] {
                articulus::simd::center_of_mass_jvp(model, workspace, q.data(), v.data(), a.data(),
                    dq.data(), x.data(), x.data(), com.data(), dcom.data(), vcom.data(),
                    dvcom.data(), acom.data(), dacom.data());
            });
            check("center_of_mass_jacobian_jvp", [&] {
                articulus::simd::center_of_mass_jacobian_jvp(
                    model, workspace, q.data(), dq.data(), com_jac0.data(), com_jac1.data());
            });
            check("center_of_mass_vjp position", [&] {
                articulus::simd::center_of_mass_vjp(
                    model, workspace, q.data(), com_bar.data(), out0.data());
            });
            check("center_of_mass_vjp velocity", [&] {
                articulus::simd::center_of_mass_vjp(model, workspace, q.data(), v.data(),
                    com_bar.data(), vcom_bar.data(), out0.data(), out1.data());
            });
            check("center_of_mass_vjp acceleration", [&] {
                articulus::simd::center_of_mass_vjp(model, workspace, q.data(), v.data(), a.data(),
                    com_bar.data(), vcom_bar.data(), acom_bar.data(), out0.data(), out1.data(),
                    out2.data());
            });
            check("center_of_mass_jacobian_vjp", [&] {
                articulus::simd::center_of_mass_jacobian_vjp(
                    model, workspace, q.data(), com_jac0.data(), out0.data());
            });

            // Parameter regressors and Jacobians.
            check("joint_torque_regressor inertial", [&] {
                articulus::simd::joint_torque_regressor(
                    model, workspace, q.data(), v.data(), a.data(), reg_inertial.data());
            });
            check("joint_torque_regressor full", [&] {
                articulus::simd::joint_torque_regressor(
                    model, workspace, q.data(), v.data(), a.data(), reg_out);
            });
            check("rnea_gravity_jacobian", [&] {
                articulus::simd::rnea_gravity_jacobian(
                    model, workspace, q.data(), reg_gravity.data());
            });
            check("rnea_joint_dynamics_jacobian", [&] {
                articulus::simd::rnea_joint_dynamics_jacobian(
                    model, workspace, v.data(), a.data(), out0.data(), out1.data(), out2.data());
            });
        }
        report.require_none("SIMD derivative and product calls");
    }

    // Every SIMD function that takes contacts, with world-fixed contacts that take the extra
    // passes.
    template <class T> void check_contact_calls_do_not_allocate(int threads, int batch_size)
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        using articulus::ContactKind;
        using articulus::ReferenceFrame;
        namespace simd = articulus::simd;
        articulus::Model<T> model = make_mixed_joint_model<T>();
        const int tip = model.add_frame("contact_tip", model.num_bodies() - 1,
            articulus::SE3<T> { articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.3) }),
                { T(0.05), T(0.1), T(-0.02) } });
        const int middle = model.add_frame("contact_middle", 1);
        const articulus::ContactSet<T> set(model,
            { { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tip, ContactKind::Wrench, ReferenceFrame::World },
                { middle, ContactKind::Point, ReferenceFrame::Local },
                { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned } });
        simd::Workspace<T, width> ws(model, batch_size, threads);
        const std::size_t robots = static_cast<std::size_t>(batch_size);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t dimension = static_cast<std::size_t>(set.force_dimension());
        std::vector<T> q(static_cast<std::size_t>(model.nq()) * robots);
        std::vector<T> q_next(static_cast<std::size_t>(model.nq()) * robots);
        std::mt19937_64 generator(11);
        for (std::size_t robot = 0; robot < robots; ++robot) {
            std::vector<T> one(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, generator, one.data());
            for (std::size_t i = 0; i < one.size(); ++i) {
                q[robot * one.size() + i] = one[i];
            }
        }
        std::vector<T> x(nv * robots, T(0.1)), v_next(nv * robots, T(0.1)), o0(nv * robots),
            o1(nv * robots), o2(nv * robots), o3(nv * robots), m0(nv * nv * robots),
            m1(nv * nv * robots), m2(nv * nv * robots), m3(nv * nv * robots), m4(nv * nv * robots),
            m5(nv * nv * robots);
        std::vector<T> lambda(dimension * robots, T(0.3)), dlambda(dimension * robots, T(0.1)),
            lambda_bar(dimension * robots), r(dimension * robots), dr(dimension * robots),
            Jc(dimension * nv * robots);
        const articulus::ContactForces<T> forces { &set, lambda.data() };
        const articulus::ContactForces<T> tangents { &set, lambda.data(), dlambda.data() };
        const articulus::ContactForces<T> cotangents { &set, lambda.data(), nullptr,
            lambda_bar.data() };
        const T* none = nullptr;
        const T* const qd = q.data();
        const T* const xd = x.data();
        // The constrained dynamics, with Baumgarte's terms against references at the origin.
        articulus::ConstraintSettings<T> settings { };
        settings.max_iterations = 4;
        settings.Kp = T(2);
        settings.Kd = T(1);
        std::vector<T> references(static_cast<std::size_t>(set.size()) * 7 * robots, T(0));
        for (std::size_t i = 0; i < static_cast<std::size_t>(set.size()) * robots; ++i) {
            references[i] = T(1);
        }
        articulus::ConstraintSettings<T> direct = settings;
        direct.solver = articulus::ConstraintSolver::Direct;
        std::vector<T> lambda_out(dimension * robots), c0(dimension * nv * robots),
            c1(dimension * nv * robots), c2(dimension * nv * robots),
            G(dimension * dimension * robots);
        simd::ConstrainedAbaFactors<T, width> rec_factors(
            model, set, ws, articulus::ConstraintSolver::Recursive);
        simd::ConstrainedAbaFactors<T, width> dir_factors(
            model, set, ws, articulus::ConstraintSolver::Direct);

        allocation::Report report;
        // The first call of each sizes the lazily built JVP, VJP and derivative scratch.
        const auto check = [&](const char* name, auto&& call) {
            call();
            report.check(name, call);
        };
        for (int iteration = 0; iteration < 2; ++iteration) {
            check("rnea with contacts",
                [&] { simd::rnea(model, ws, qd, xd, xd, none, forces, o0.data()); });
            check("rnea_jvp with contacts", [&] {
                simd::rnea_jvp(
                    model, ws, qd, xd, xd, xd, xd, xd, none, none, tangents, o0.data(), o1.data());
            });
            check("rnea_vjp with contacts", [&] {
                simd::rnea_vjp(model, ws, qd, xd, xd, xd, none, cotangents, o0.data(), o1.data(),
                    o2.data(), o3.data());
            });
            check("rnea_derivatives with contacts", [&] {
                simd::rnea_derivatives(model, ws, qd, xd, xd, none, forces, m0.data(), m1.data());
            });
            check("aba with contacts",
                [&] { simd::aba(model, ws, qd, xd, xd, none, forces, o0.data()); });
            check("aba_jvp with contacts", [&] {
                simd::aba_jvp(
                    model, ws, qd, xd, xd, xd, xd, xd, none, none, tangents, o0.data(), o1.data());
            });
            check("aba_vjp with contacts", [&] {
                simd::aba_vjp(model, ws, qd, xd, xd, xd, none, cotangents, o0.data(), o1.data(),
                    o2.data(), o3.data());
            });
            check("aba_derivatives with contacts", [&] {
                simd::aba_derivatives(model, ws, qd, xd, xd, none, forces, m0.data(), m1.data(),
                    m2.data(), o0.data());
            });
            check("step with contacts", [&] {
                simd::step(model, ws, qd, xd, xd, T(0.01), forces, q_next.data(), v_next.data());
            });
            check("step_derivatives with contacts", [&] {
                simd::step_derivatives(model, ws, qd, xd, xd, T(0.01), none, &forces, q_next.data(),
                    v_next.data(), m0.data(), m1.data(), m2.data(), m3.data(), m4.data(),
                    m5.data());
            });
            check("step_jvp with contacts", [&] {
                simd::step_jvp(model, ws, qd, xd, xd, xd, xd, xd, T(0.01), tangents, q_next.data(),
                    v_next.data(), o0.data(), o1.data());
            });
            check("step_vjp with contacts", [&] {
                simd::step_vjp(model, ws, qd, xd, xd, T(0.01), v_next.data(), xd, xd, cotangents,
                    o0.data(), o1.data(), o2.data());
            });
            check("nonlinear_effects_vjp with contacts", [&] {
                simd::nonlinear_effects_vjp(
                    model, ws, qd, xd, xd, none, cotangents, o0.data(), o1.data(), o2.data());
            });
            report.check(
                "contact_jacobian", [&] { simd::contact_jacobian(model, ws, set, qd, Jc.data()); });
            check("contact_jacobian_transpose_matvec_vjp", [&] {
                simd::contact_jacobian_transpose_matvec_vjp(
                    model, ws, cotangents, qd, xd, o0.data(), o1.data());
            });
            check("contact_acceleration_jvp", [&] {
                simd::contact_acceleration_jvp(
                    model, ws, set, qd, xd, xd, xd, xd, xd, r.data(), dr.data());
            });
            check("contact_acceleration_vjp", [&] {
                simd::contact_acceleration_vjp(model, ws, set, qd, xd, xd, lambda.data(), r.data(),
                    o0.data(), o1.data(), o2.data());
            });
            check("rnea_vjp with contacts only", [&] {
                simd::rnea_vjp(model, ws, qd, xd, xd, xd, cotangents, o0.data(), o1.data(),
                    o2.data(), o3.data());
            });
            check("aba_jvp with contacts only", [&] {
                simd::aba_jvp(model, ws, qd, xd, xd, xd, xd, xd, tangents, o0.data(), o1.data());
            });
            check("constrained_aba", [&] {
                simd::constrained_aba(model, ws, set, qd, xd, xd, settings, o0.data(),
                    lambda_out.data(), references.data());
            });
            check("constrained_aba_jvp", [&] {
                simd::constrained_aba_jvp(model, ws, set, qd, xd, xd, xd, xd, xd, settings,
                    o0.data(), lambda_out.data(), o1.data(), r.data(), references.data());
            });
            check("constrained_aba_vjp", [&] {
                simd::constrained_aba_vjp(model, ws, set, qd, xd, xd, xd, lambda.data(), settings,
                    o0.data(), lambda_out.data(), o1.data(), o2.data(), o3.data(),
                    references.data());
            });
            check("constrained_aba_derivatives", [&] {
                simd::constrained_aba_derivatives(model, ws, set, qd, xd, xd, settings, o0.data(),
                    lambda_out.data(), m0.data(), m1.data(), m2.data(), c0.data(), c1.data(),
                    c2.data(), references.data());
            });
            check("impulse_dynamics", [&] {
                simd::impulse_dynamics(
                    model, ws, set, qd, xd, T(0.2), settings, o0.data(), lambda_out.data());
            });
            check("impulse_dynamics_vjp", [&] {
                simd::impulse_dynamics_vjp(model, ws, set, qd, xd, T(0.2), xd, lambda.data(),
                    settings, o0.data(), lambda_out.data(), o1.data(), o2.data());
            });
            check("impulse_dynamics_derivatives", [&] {
                simd::impulse_dynamics_derivatives(model, ws, set, qd, xd, T(0.2), settings,
                    o0.data(), lambda_out.data(), m0.data(), m1.data(), c0.data(), c1.data());
            });
            check("delassus", [&] { simd::delassus(model, ws, set, qd, G.data()); });
            check("constrained_aba direct", [&] {
                simd::constrained_aba(model, ws, set, qd, xd, xd, direct, o0.data(),
                    lambda_out.data(), references.data());
            });
            check("constrained_aba_vjp direct", [&] {
                simd::constrained_aba_vjp(model, ws, set, qd, xd, xd, xd, lambda.data(), direct,
                    o0.data(), lambda_out.data(), o1.data(), o2.data(), o3.data(),
                    references.data());
            });
            check("constrained_aba_jvp direct", [&] {
                simd::constrained_aba_jvp(model, ws, set, qd, xd, xd, xd, xd, xd, direct, o0.data(),
                    lambda_out.data(), o1.data(), r.data(), references.data());
            });
            check("impulse_dynamics_jvp", [&] {
                simd::impulse_dynamics_jvp(model, ws, set, qd, xd, T(0.2), xd, xd, settings,
                    o0.data(), lambda_out.data(), o1.data(), r.data());
            });
            check("constrained_step", [&] {
                simd::constrained_step(model, ws, set, qd, xd, xd, T(0.01), settings, q_next.data(),
                    v_next.data(), lambda_out.data(), references.data(), &forces);
            });
            check("constrained_step_jvp", [&] {
                simd::constrained_step_jvp(model, ws, set, qd, xd, xd, xd, xd, xd, T(0.01),
                    settings, q_next.data(), v_next.data(), lambda_out.data(), o0.data(), o1.data(),
                    r.data(), references.data(), &tangents);
            });
            check("constrained_step_vjp", [&] {
                simd::constrained_step_vjp(model, ws, set, qd, xd, xd, T(0.01), v_next.data(), xd,
                    xd, lambda.data(), settings, lambda_out.data(), o0.data(), o1.data(), o2.data(),
                    references.data(), &cotangents);
            });
            check("constrained_step_derivatives", [&] {
                simd::constrained_step_derivatives(model, ws, set, qd, xd, xd, T(0.01), settings,
                    q_next.data(), v_next.data(), lambda_out.data(), m0.data(), m1.data(),
                    m2.data(), m3.data(), m4.data(), m5.data(), c0.data(), c1.data(), c2.data(),
                    references.data());
            });
            check("constrained_step direct", [&] {
                simd::constrained_step(model, ws, set, qd, xd, xd, T(0.01), direct, q_next.data(),
                    v_next.data(), lambda_out.data(), references.data(), &forces);
            });
            check("constrained_step_jvp direct", [&] {
                simd::constrained_step_jvp(model, ws, set, qd, xd, xd, xd, xd, xd, T(0.01), direct,
                    q_next.data(), v_next.data(), lambda_out.data(), o0.data(), o1.data(), r.data(),
                    references.data(), &tangents);
            });
            check("constrained_step_vjp direct", [&] {
                simd::constrained_step_vjp(model, ws, set, qd, xd, xd, T(0.01), v_next.data(), xd,
                    xd, lambda.data(), direct, lambda_out.data(), o0.data(), o1.data(), o2.data(),
                    references.data(), &cotangents);
            });
            check("constrained_step_derivatives direct", [&] {
                simd::constrained_step_derivatives(model, ws, set, qd, xd, xd, T(0.01), direct,
                    q_next.data(), v_next.data(), lambda_out.data(), m0.data(), m1.data(),
                    m2.data(), m3.data(), m4.data(), m5.data(), c0.data(), c1.data(), c2.data(),
                    references.data());
            });
            check("constrained_aba_keep_factors", [&] {
                simd::constrained_aba_keep_factors(model, ws, set, rec_factors, qd, xd, xd,
                    settings, o0.data(), lambda_out.data(), references.data());
            });
            check("constrained_aba_vjp_from_factors", [&] {
                simd::constrained_aba_vjp_from_factors(model, ws, set, rec_factors, qd, xd, xd,
                    lambda.data(), settings, o0.data(), o1.data(), o2.data(), references.data());
            });
            check("constrained_step_keep_factors", [&] {
                simd::constrained_step_keep_factors(model, ws, set, rec_factors, qd, xd, xd,
                    T(0.01), settings, q_next.data(), v_next.data(), lambda_out.data(),
                    references.data(), &forces);
            });
            check("constrained_step_vjp_from_factors", [&] {
                simd::constrained_step_vjp_from_factors(model, ws, set, rec_factors, qd, xd,
                    T(0.01), v_next.data(), xd, xd, lambda.data(), settings, o0.data(), o1.data(),
                    o2.data(), references.data(), &cotangents);
            });
            check("impulse_dynamics_keep_factors", [&] {
                simd::impulse_dynamics_keep_factors(model, ws, set, rec_factors, qd, xd, T(0.2),
                    settings, o0.data(), lambda_out.data());
            });
            check("impulse_dynamics_vjp_from_factors", [&] {
                simd::impulse_dynamics_vjp_from_factors(model, ws, set, rec_factors, qd, xd, T(0.2),
                    xd, lambda.data(), settings, o0.data(), o1.data());
            });
            check("constrained_aba_keep_factors direct", [&] {
                simd::constrained_aba_keep_factors(model, ws, set, dir_factors, qd, xd, xd, direct,
                    o0.data(), lambda_out.data(), references.data());
            });
            check("constrained_aba_vjp_from_factors direct", [&] {
                simd::constrained_aba_vjp_from_factors(model, ws, set, dir_factors, qd, xd, xd,
                    lambda.data(), direct, o0.data(), o1.data(), o2.data(), references.data());
            });
            check("constrained_step_keep_factors direct", [&] {
                simd::constrained_step_keep_factors(model, ws, set, dir_factors, qd, xd, xd,
                    T(0.01), direct, q_next.data(), v_next.data(), lambda_out.data(),
                    references.data(), &forces);
            });
            check("constrained_step_vjp_from_factors direct", [&] {
                simd::constrained_step_vjp_from_factors(model, ws, set, dir_factors, qd, xd,
                    T(0.01), v_next.data(), xd, xd, lambda.data(), direct, o0.data(), o1.data(),
                    o2.data(), references.data(), &cotangents);
            });
            check("impulse_dynamics_keep_factors direct", [&] {
                simd::impulse_dynamics_keep_factors(model, ws, set, dir_factors, qd, xd, T(0.2),
                    direct, o0.data(), lambda_out.data());
            });
            check("impulse_dynamics_vjp_from_factors direct", [&] {
                simd::impulse_dynamics_vjp_from_factors(model, ws, set, dir_factors, qd, xd, T(0.2),
                    xd, lambda.data(), direct, o0.data(), o1.data());
            });
        }
        report.require_none(
            "SIMD contact calls with " + std::to_string(threads) + " requested thread(s)");
    }

    template <class T> void check_thread_matrix()
    {
        constexpr int width = articulus::simd::native_width_v<T>;
        check_calls_do_not_allocate<T>(1, 4 * width + 1);
        check_calls_do_not_allocate<T>(2, 4 * width + 1);
        check_calls_do_not_allocate<T>(3, 4 * width + 1);
        // Automatic thread count with enough packs to keep every worker busy.
        check_calls_do_not_allocate<T>(0, 16 * width + 3);
        // More threads requested than there are packs: the pool is capped.
        check_calls_do_not_allocate<T>(64, 2 * width + 1);
        check_derivative_calls_do_not_allocate<T>(1, 4 * width + 1);
        check_derivative_calls_do_not_allocate<T>(3, 4 * width + 1);
        check_contact_calls_do_not_allocate<T>(1, 4 * width + 1);
        check_contact_calls_do_not_allocate<T>(3, 4 * width + 1);
    }

    TestCases cases()
    {
        return {
            { "thread_matrix<float>",
                [] {
                    allocation::require_probe_works();
                    check_thread_matrix<float>();
                } },
            { "thread_matrix<double>",
                [] {
                    allocation::require_probe_works();
                    check_thread_matrix<double>();
                } },
        };
    }

} // namespace articulus_test::simd_allocations
