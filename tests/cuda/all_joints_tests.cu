#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/parity/branching_tree_batch.hpp"
#include "../support/parity/derivatives.hpp"
#include "../support/parity/jvp_vjp.hpp"
#include "../support/test_runner.hpp"

namespace
{

    namespace cu = articulus::cuda;
    using articulus::ReferenceFrame;
    using articulus_test::DeviceArray;
    using articulus_test::expect_all_near_relative;
    using articulus_test::expect_motion_near;
    using articulus_test::expect_pose_near;

    void sync_cuda(const char* label) { cu::detail::check(cudaDeviceSynchronize(), label); }

    template <class T> void test_cuda_all_joints_kinematics_and_jacobians()
    {
        // Non-warp-aligned batch size to exercise partial trailing warps/blocks.
        constexpr int batch_size = 37;
        const articulus_test::parity::ParityBatch<T> in(
            articulus_test::make_all_joints_model<T>(), batch_size);
        const auto& model = in.model;
        const int nv = in.nv;
        const int bodies = model.num_bodies();
        const int frames = model.num_frames();

        const T pose_tol = std::is_same_v<T, float> ? T(3e-3) : T(1e-10);
        const T motion_tol = std::is_same_v<T, float> ? T(5e-3) : T(1e-10);
        const double jac_tol = std::is_same_v<T, float> ? 3e-3 : 1e-10;

        cu::DeviceModel<T> device_model(model);
        cu::Batch<T> batch(device_model, batch_size, cu::LaunchConfig::automatic_config());
        batch.upload_state(in.state);

        // 1. FK, velocities, accelerations (bodies and frames, across reference frames)
        cu::forward_frame_kinematics(device_model, batch);
        sync_cuda("CUDA all_joints FK sync");

        std::vector<articulus::SE3<T>> got_bp, got_fp;
        batch.download_body_poses(got_bp);
        batch.download_frame_poses(got_fp);

        articulus::Workspace<T> ws(model);
        std::vector<articulus::SE3<T>> exp_bp(static_cast<std::size_t>(bodies));
        std::vector<articulus::SE3<T>> exp_fp(static_cast<std::size_t>(frames));
        for (int env = 0; env < batch_size; ++env) {
            articulus::forward_frame_kinematics(
                model, ws, in.q_of(env), exp_bp.data(), exp_fp.data());
            for (int b = 0; b < bodies; ++b) {
                const std::size_t idx = static_cast<std::size_t>(env) * bodies + b;
                expect_pose_near(got_bp[idx], exp_bp[static_cast<std::size_t>(b)], pose_tol,
                    "CUDA all_joints body pose");
            }
            for (int f = 0; f < frames; ++f) {
                const std::size_t idx = static_cast<std::size_t>(env) * frames + f;
                expect_pose_near(got_fp[idx], exp_fp[static_cast<std::size_t>(f)], pose_tol,
                    "CUDA all_joints frame pose");
            }
        }

        cu::forward_frame_velocities(device_model, batch);
        sync_cuda("CUDA all_joints velocity sync");
        std::vector<articulus::SpatialMotion<T>> got_bv, got_fv, got_ba, got_fa;
        std::vector<articulus::SpatialMotion<T>> exp_bv(static_cast<std::size_t>(bodies));
        std::vector<articulus::SpatialMotion<T>> exp_fv(static_cast<std::size_t>(frames));
        std::vector<articulus::SpatialMotion<T>> exp_ba(static_cast<std::size_t>(bodies));
        std::vector<articulus::SpatialMotion<T>> exp_fa(static_cast<std::size_t>(frames));

        for (const ReferenceFrame ref :
            { ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
            batch.download_body_velocities(got_bv, ref);
            batch.download_frame_velocities(got_fv, ref);
            for (int env = 0; env < batch_size; ++env) {
                articulus::forward_frame_velocities(
                    model, ws, in.q_of(env), in.v_of(env), exp_bv.data(), exp_fv.data(), ref);
                for (int b = 0; b < bodies; ++b) {
                    const std::size_t idx = static_cast<std::size_t>(env) * bodies + b;
                    expect_motion_near(got_bv[idx], exp_bv[static_cast<std::size_t>(b)], motion_tol,
                        "CUDA all_joints body velocity");
                }
                for (int f = 0; f < frames; ++f) {
                    const std::size_t idx = static_cast<std::size_t>(env) * frames + f;
                    expect_motion_near(got_fv[idx], exp_fv[static_cast<std::size_t>(f)], motion_tol,
                        "CUDA all_joints frame velocity");
                }
            }
        }

        cu::forward_frame_accelerations(device_model, batch);
        sync_cuda("CUDA all_joints acceleration sync");
        for (const ReferenceFrame ref :
            { ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
            batch.download_body_accelerations(got_ba, ref);
            batch.download_frame_accelerations(got_fa, ref);
            for (int env = 0; env < batch_size; ++env) {
                articulus::forward_frame_accelerations(model, ws, in.q_of(env), in.v_of(env),
                    in.a_of(env), exp_ba.data(), exp_fa.data(), ref);
                for (int b = 0; b < bodies; ++b) {
                    const std::size_t idx = static_cast<std::size_t>(env) * bodies + b;
                    expect_motion_near(got_ba[idx], exp_ba[static_cast<std::size_t>(b)], motion_tol,
                        "CUDA all_joints body acceleration");
                }
                for (int f = 0; f < frames; ++f) {
                    const std::size_t idx = static_cast<std::size_t>(env) * frames + f;
                    expect_motion_near(got_fa[idx], exp_fa[static_cast<std::size_t>(f)], motion_tol,
                        "CUDA all_joints frame acceleration");
                }
            }
        }

        // 2. Body and frame Jacobians + Jacobian time derivatives across all 3 reference frames
        cu::compute_jacobians_time_derivative(device_model, batch);
        sync_cuda("CUDA all_joints jacobian cache sync");

        const std::size_t jac_stride = static_cast<std::size_t>(6) * nv;
        std::vector<T> got_j(jac_stride * batch_size), got_dj(jac_stride * batch_size);
        std::vector<T> exp_j(jac_stride * batch_size), exp_dj(jac_stride * batch_size);

        for (int target = 1; target < bodies + frames; ++target) {
            const bool is_frame = target >= bodies;
            const int index = is_frame ? target - bodies : target;
            for (const ReferenceFrame ref : { ReferenceFrame::Local,
                     ReferenceFrame::LocalWorldAligned, ReferenceFrame::World }) {
                if (is_frame) {
                    cu::frame_jacobian(device_model, batch, index, ref);
                    cu::frame_jacobian_time_derivative(device_model, batch, index, ref);
                } else {
                    cu::body_jacobian(device_model, batch, index, ref);
                    cu::body_jacobian_time_derivative(device_model, batch, index, ref);
                }
                sync_cuda("CUDA all_joints jacobian sync");
                batch.download_jacobian(got_j);
                batch.download_jacobian_time_derivative(got_dj);

                for (int env = 0; env < batch_size; ++env) {
                    const std::size_t off = static_cast<std::size_t>(env) * jac_stride;
                    if (is_frame) {
                        articulus::frame_jacobian(
                            model, ws, in.q_of(env), index, exp_j.data() + off, ref);
                        articulus::frame_jacobian_time_derivative(
                            model, ws, in.q_of(env), in.v_of(env), index, exp_dj.data() + off, ref);
                    } else {
                        articulus::body_jacobian(
                            model, ws, in.q_of(env), index, exp_j.data() + off, ref);
                        articulus::body_jacobian_time_derivative(
                            model, ws, in.q_of(env), in.v_of(env), index, exp_dj.data() + off, ref);
                    }
                }
                const std::string tag = std::string("CUDA all_joints ")
                    + (is_frame ? "frame " : "body ") + std::to_string(index);
                expect_all_near_relative(got_j, exp_j, jac_tol, tag + " Jacobian");
                expect_all_near_relative(got_dj, exp_dj, jac_tol, tag + " dJ/dt");
            }
        }
    }

    template <class T> void test_cuda_all_joints_dynamics_and_derivatives()
    {
        constexpr int batch_size = 37;
        const articulus_test::parity::ParityBatch<T> in(
            articulus_test::make_all_joints_model<T>(), batch_size);
        const auto& model = in.model;
        const int nv = in.nv;
        const articulus_test::parity::DerivativesOracle<T> oracle(model, in.state, batch_size);

        const double tol = std::is_same_v<T, float> ? 3e-3 : 1e-9;

        articulus::Workspace<T> ws(model);
        std::vector<T> ref_tau(static_cast<std::size_t>(nv) * batch_size);
        for (int env = 0; env < batch_size; ++env) {
            articulus::rnea(model, ws, in.q_of(env), in.v_of(env), in.a_of(env),
                ref_tau.data() + static_cast<std::size_t>(env) * nv);
        }

        cu::DeviceModel<T> device_model(model);
        cu::Batch<T> batch(device_model, batch_size, cu::LaunchConfig::automatic_config());
        batch.upload_state(in.state);
        batch.upload_tau(in.state);

        // 1. RNEA
        cu::rnea(device_model, batch);
        sync_cuda("CUDA all_joints RNEA sync");
        std::vector<T> got_tau;
        batch.download(batch.tau_data(), got_tau);
        expect_all_near_relative(got_tau, ref_tau, tol, "CUDA all_joints RNEA");

        // 2. ABA
        batch.upload_state(in.state);
        batch.upload_tau(in.state);
        cu::aba(device_model, batch);
        sync_cuda("CUDA all_joints ABA sync");
        std::vector<T> got_a;
        batch.download(batch.a_data(), got_a);
        expect_all_near_relative(got_a, oracle.acc, tol, "CUDA all_joints ABA");

        // 3. CRBA & Minv
        batch.upload_state(in.state);
        batch.upload_tau(in.state);
        cu::crba(device_model, batch);
        sync_cuda("CUDA all_joints CRBA sync");
        std::vector<T> got_mass(oracle.mass.size()), got_minv(oracle.minv.size());
        batch.download_mass_matrix(got_mass);
        expect_all_near_relative(got_mass, oracle.mass, tol, "CUDA all_joints CRBA");

        cu::inverse_mass_matrix(device_model, batch);
        sync_cuda("CUDA all_joints Minv sync");
        batch.download_inverse_mass_matrix(got_minv);
        expect_all_near_relative(got_minv, oracle.minv, tol, "CUDA all_joints Minv");

        // 4. RNEA derivatives (including mass matrix)
        cu::rnea_derivatives(device_model, batch, true);
        sync_cuda("CUDA all_joints rnea_derivatives sync");
        std::vector<T> got_dq(oracle.dq.size()), got_dv(oracle.dv.size()),
            got_rnea_mass(oracle.mass.size());
        batch.download_rnea_derivatives(got_dq, got_dv);
        batch.download_mass_matrix(got_rnea_mass);
        expect_all_near_relative(got_dq, oracle.dq, tol, "CUDA all_joints dtau/dq");
        expect_all_near_relative(got_dv, oracle.dv, tol, "CUDA all_joints dtau/dv");
        expect_all_near_relative(
            got_rnea_mass, oracle.mass, tol, "CUDA all_joints rnea_derivatives mass");

        // 5. ABA derivatives
        batch.upload_state(in.state);
        batch.upload_tau(in.state);
        cu::aba_derivatives(device_model, batch);
        sync_cuda("CUDA all_joints aba_derivatives sync");
        std::vector<T> got_ddq(oracle.ddq.size()), got_ddv(oracle.ddv.size()),
            got_ddtau(oracle.ddtau.size());
        batch.download_aba_derivatives(got_ddq, got_ddv, got_ddtau);
        batch.download(batch.a_data(), got_a);
        expect_all_near_relative(got_a, oracle.acc, tol, "CUDA all_joints aba_derivatives primal");
        expect_all_near_relative(got_ddq, oracle.ddq, tol, "CUDA all_joints da/dq");
        expect_all_near_relative(got_ddv, oracle.ddv, tol, "CUDA all_joints da/dv");
        expect_all_near_relative(got_ddtau, oracle.ddtau, tol, "CUDA all_joints da/dtau");
    }

    template <class T> void test_cuda_all_joints_jvp_vjp_and_step()
    {
        constexpr int batch_size = 37;
        const articulus_test::parity::ParityBatch<T> in(
            articulus_test::make_all_joints_model<T>(), batch_size);
        const auto& model = in.model;
        const int nq = in.nq;
        const int nv = in.nv;
        const std::size_t n_vec = static_cast<std::size_t>(nv) * batch_size;
        const std::size_t n_mat = static_cast<std::size_t>(nv) * nv * batch_size;

        const double tol = std::is_same_v<T, float> ? 3e-3 : 1e-9;

        cu::DeviceModel<T> device_model(model);
        cu::Batch<T> batch(device_model, batch_size, cu::LaunchConfig::automatic_config());

        // 1. JVP (with external forces + tangents, reusing JvpOracle)
        {
            const articulus_test::parity::JvpOracle<T> oracle(
                in, in.state.a, in.x, in.x, in.dtau, true);
            batch.upload_state(in.state);
            batch.upload_tau(in.state);
            batch.upload_dq(in.dq);
            batch.upload_dv(in.dv);
            batch.upload_da(in.x);
            batch.upload_dtau(in.dtau);
            batch.upload_external_forces(oracle.external);
            batch.upload_external_force_tangent(oracle.external_tangent);

            cu::aba_jvp(device_model, batch);
            sync_cuda("CUDA all_joints aba_jvp sync");
            std::vector<T> a, da;
            batch.download(batch.a_data(), a);
            batch.download(batch.aba_jvp_da_device(), da);
            expect_all_near_relative(a, oracle.a, tol, "CUDA all_joints aba_jvp a");
            expect_all_near_relative(da, oracle.da, tol, "CUDA all_joints aba_jvp da");

            batch.upload_state(in.state);
            batch.upload_tau(in.state);
            cu::rnea_jvp(device_model, batch);
            cu::mass_matvec(device_model, batch);
            cu::inverse_mass_matvec(device_model, batch);
            sync_cuda("CUDA all_joints rnea_jvp/matvec sync");
            std::vector<T> tau, dtau_out, Mx, z;
            batch.download(batch.tau_data(), tau);
            batch.download(batch.rnea_jvp_dtau_device(), dtau_out);
            batch.download(batch.mass_matvec_Mx_device(), Mx);
            batch.download(batch.inverse_mass_matvec_z_device(), z);
            expect_all_near_relative(tau, oracle.tau, tol, "CUDA all_joints rnea_jvp tau");
            expect_all_near_relative(dtau_out, oracle.dtau, tol, "CUDA all_joints rnea_jvp dtau");
            expect_all_near_relative(Mx, oracle.Mx, tol, "CUDA all_joints mass_matvec Mx");
            expect_all_near_relative(z, oracle.z, tol, "CUDA all_joints inverse_mass_matvec z");

            batch.clear_external_forces();
            batch.clear_external_force_tangent();
        }

        // 2. VJP (reusing VjpOracle and MassMatvecVjpOracle)
        {
            const articulus_test::parity::VjpOracle<T> vjp_oracle(in, in.state.a);
            const articulus_test::parity::MassMatvecVjpOracle<T> mv_oracle(in);

            batch.upload_state(in.state);
            batch.upload_tau(in.state);
            batch.upload_tau_bar(in.tau_bar);
            batch.upload_a_bar(in.a_bar);

            cu::aba_vjp(device_model, batch);
            sync_cuda("CUDA all_joints aba_vjp sync");
            std::vector<T> a, tau_bar, q_bar, v_bar;
            batch.download(batch.a_data(), a);
            batch.download(batch.aba_vjp_tau_bar_device(), tau_bar);
            batch.download(batch.aba_vjp_q_bar_device(), q_bar);
            batch.download(batch.aba_vjp_v_bar_device(), v_bar);
            expect_all_near_relative(a, vjp_oracle.a, tol, "CUDA all_joints aba_vjp a");
            expect_all_near_relative(
                tau_bar, vjp_oracle.aba_tau_bar, tol, "CUDA all_joints aba_vjp tau_bar");
            expect_all_near_relative(
                q_bar, vjp_oracle.aba_q_bar, tol, "CUDA all_joints aba_vjp q_bar");
            expect_all_near_relative(
                v_bar, vjp_oracle.aba_v_bar, tol, "CUDA all_joints aba_vjp v_bar");

            batch.upload_state(in.state);
            batch.upload_tau(in.state);
            cu::rnea_vjp(device_model, batch);
            sync_cuda("CUDA all_joints rnea_vjp sync");
            std::vector<T> tau, rq_bar, rv_bar, ra_bar;
            batch.download(batch.tau_data(), tau);
            batch.download(batch.rnea_vjp_q_bar_device(), rq_bar);
            batch.download(batch.rnea_vjp_v_bar_device(), rv_bar);
            batch.download(batch.rnea_vjp_a_bar_device(), ra_bar);
            expect_all_near_relative(tau, vjp_oracle.tau, tol, "CUDA all_joints rnea_vjp tau");
            expect_all_near_relative(
                rq_bar, vjp_oracle.rnea_q_bar, tol, "CUDA all_joints rnea_vjp q_bar");
            expect_all_near_relative(
                rv_bar, vjp_oracle.rnea_v_bar, tol, "CUDA all_joints rnea_vjp v_bar");
            expect_all_near_relative(
                ra_bar, vjp_oracle.rnea_a_bar, tol, "CUDA all_joints rnea_vjp a_bar");

            batch.upload_state(in.state);
            batch.upload_da(in.x);
            batch.upload_inverse_mass_matvec_vjp_y_bar(in.y_bar);
            cu::mass_matvec_vjp(device_model, batch);
            sync_cuda("CUDA all_joints mass_matvec_vjp sync");
            std::vector<T> y, mq_bar, mx_bar;
            batch.download(batch.mass_matvec_Mx_device(), y);
            batch.download(batch.mass_matvec_vjp_q_bar_device(), mq_bar);
            batch.download(batch.mass_matvec_vjp_x_bar_device(), mx_bar);
            expect_all_near_relative(y, mv_oracle.y, tol, "CUDA all_joints mass_matvec_vjp y");
            expect_all_near_relative(
                mq_bar, mv_oracle.q_bar, tol, "CUDA all_joints mass_matvec_vjp q_bar");
            expect_all_near_relative(
                mx_bar, mv_oracle.x_bar, tol, "CUDA all_joints mass_matvec_vjp x_bar");

            batch.upload_dtau(in.x);
            cu::inverse_mass_matvec_vjp(device_model, batch);
            sync_cuda("CUDA all_joints inverse_mass_matvec_vjp sync");
            std::vector<T> z, izq_bar, izx_bar;
            batch.download(batch.inverse_mass_matvec_z_device(), z);
            batch.download(batch.inverse_mass_matvec_vjp_q_bar_device(), izq_bar);
            batch.download(batch.inverse_mass_matvec_vjp_x_bar_device(), izx_bar);
            expect_all_near_relative(
                z, mv_oracle.z, tol, "CUDA all_joints inverse_mass_matvec_vjp z");
            expect_all_near_relative(
                izq_bar, mv_oracle.qz_bar, tol, "CUDA all_joints inverse_mass_matvec_vjp q_bar");
            expect_all_near_relative(
                izx_bar, mv_oracle.xz_bar, tol, "CUDA all_joints inverse_mass_matvec_vjp x_bar");
        }

        // 3. Step, step_jvp, step_vjp, step_derivatives
        {
            const T dt = T(0.01);
            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);
            articulus::DerivativeWorkspace<T> dws(model);

            std::vector<T> ref_qn(static_cast<std::size_t>(nq) * batch_size), ref_vn(n_vec);
            std::vector<T> ref_dqn(n_vec), ref_dvn(n_vec);
            std::vector<T> ref_qb(n_vec), ref_vb(n_vec), ref_tb(n_vec);
            std::vector<T> ref_dqq(n_mat), ref_dqv(n_mat), ref_dqt(n_mat);
            std::vector<T> ref_dvq(n_mat), ref_dvv(n_mat), ref_dvt(n_mat);

            for (int env = 0; env < batch_size; ++env) {
                const std::size_t q_off = static_cast<std::size_t>(env) * nq;
                const std::size_t v_off = static_cast<std::size_t>(env) * nv;
                const std::size_t m_off = static_cast<std::size_t>(env) * nv * nv;
                articulus::step(model, ws, in.q_of(env), in.v_of(env), in.tau_of(env), dt,
                    ref_qn.data() + q_off, ref_vn.data() + v_off);
                std::vector<T> qn_jvp(static_cast<std::size_t>(nq)),
                    vn_jvp(static_cast<std::size_t>(nv));
                articulus::step_jvp(model, ws, jws, in.q_of(env), in.v_of(env), in.tau_of(env),
                    in.dq_of(env), in.dv_of(env), in.dtau_of(env), dt, qn_jvp.data(), vn_jvp.data(),
                    ref_dqn.data() + v_off, ref_dvn.data() + v_off);
                articulus::step_vjp(model, ws, vws, in.q_of(env), in.v_of(env), in.tau_of(env), dt,
                    ref_vn.data() + v_off, in.tau_bar_of(env), in.a_bar_of(env),
                    ref_qb.data() + v_off, ref_vb.data() + v_off, ref_tb.data() + v_off);
                articulus::step_derivatives(model, ws, dws, in.q_of(env), in.v_of(env),
                    in.tau_of(env), dt, qn_jvp.data(), vn_jvp.data(), ref_dqq.data() + m_off,
                    ref_dqv.data() + m_off, ref_dqt.data() + m_off, ref_dvq.data() + m_off,
                    ref_dvv.data() + m_off, ref_dvt.data() + m_off);
            }

            batch.upload_state(in.state);
            batch.upload_tau(in.state);
            batch.upload_dq(in.dq);
            batch.upload_dv(in.dv);
            batch.upload_dtau(in.dtau);

            DeviceArray<T> d_qn(static_cast<std::size_t>(nq) * batch_size), d_vn(n_vec);
            cu::step(device_model, batch, dt, d_qn.data, d_vn.data);
            expect_all_near_relative(d_qn.download(), ref_qn, tol, "CUDA all_joints step q_next");
            expect_all_near_relative(d_vn.download(), ref_vn, tol, "CUDA all_joints step v_next");

            DeviceArray<T> d_dqn(n_vec), d_dvn(n_vec);
            cu::step_jvp(device_model, batch, dt, d_qn.data, d_vn.data, d_dqn.data, d_dvn.data);
            expect_all_near_relative(
                d_qn.download(), ref_qn, tol, "CUDA all_joints step_jvp q_next");
            expect_all_near_relative(
                d_vn.download(), ref_vn, tol, "CUDA all_joints step_jvp v_next");
            expect_all_near_relative(
                d_dqn.download(), ref_dqn, tol, "CUDA all_joints step_jvp dq_next");
            expect_all_near_relative(
                d_dvn.download(), ref_dvn, tol, "CUDA all_joints step_jvp dv_next");

            DeviceArray<T> d_qnb(in.tau_bar), d_vnb(in.a_bar);
            DeviceArray<T> d_qb(n_vec), d_vb(n_vec), d_tb(n_vec);
            cu::step_vjp(device_model, batch, dt, d_vn.data, d_qnb.data, d_vnb.data, d_qb.data,
                d_vb.data, d_tb.data);
            expect_all_near_relative(
                d_qb.download(), ref_qb, tol, "CUDA all_joints step_vjp q_bar");
            expect_all_near_relative(
                d_vb.download(), ref_vb, tol, "CUDA all_joints step_vjp v_bar");
            expect_all_near_relative(
                d_tb.download(), ref_tb, tol, "CUDA all_joints step_vjp tau_bar");

            DeviceArray<T> d_dqq(n_mat), d_dqv(n_mat), d_dqt(n_mat), d_dvq(n_mat), d_dvv(n_mat),
                d_dvt(n_mat);
            cu::step_derivatives(device_model, batch, dt, d_qn.data, d_vn.data, d_dqq.data,
                d_dqv.data, d_dqt.data, d_dvq.data, d_dvv.data, d_dvt.data);
            expect_all_near_relative(
                d_dqq.download(), ref_dqq, tol, "CUDA all_joints step_derivatives dq/dq");
            expect_all_near_relative(
                d_dqv.download(), ref_dqv, tol, "CUDA all_joints step_derivatives dq/dv");
            expect_all_near_relative(
                d_dqt.download(), ref_dqt, tol, "CUDA all_joints step_derivatives dq/dtau");
            expect_all_near_relative(
                d_dvq.download(), ref_dvq, tol, "CUDA all_joints step_derivatives dv/dq");
            expect_all_near_relative(
                d_dvv.download(), ref_dvv, tol, "CUDA all_joints step_derivatives dv/dv");
            expect_all_near_relative(
                d_dvt.download(), ref_dvt, tol, "CUDA all_joints step_derivatives dv/dtau");
        }
    }

} // namespace

articulus_test::TestCases cuda_all_joints_cases()
{
    return {
        { "kinematics_and_jacobians<float>",
            [] { test_cuda_all_joints_kinematics_and_jacobians<float>(); } },
        { "kinematics_and_jacobians<double>",
            [] { test_cuda_all_joints_kinematics_and_jacobians<double>(); } },
        { "dynamics_and_derivatives<float>",
            [] { test_cuda_all_joints_dynamics_and_derivatives<float>(); } },
        { "dynamics_and_derivatives<double>",
            [] { test_cuda_all_joints_dynamics_and_derivatives<double>(); } },
        { "jvp_vjp_and_step<float>", [] { test_cuda_all_joints_jvp_vjp_and_step<float>(); } },
        { "jvp_vjp_and_step<double>", [] { test_cuda_all_joints_jvp_vjp_and_step<double>(); } },
    };
}
