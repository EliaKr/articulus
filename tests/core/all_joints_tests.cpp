#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/all_joints_model.hpp"
#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_all_joints
{
    namespace
    {
        template <class T> std::vector<T> make_configuration_step(int nv, bool large_rotation)
        {
            std::vector<T> v_step(static_cast<std::size_t>(nv));
            if (!large_rotation) {
                for (int i = 0; i < nv; ++i) {
                    v_step[static_cast<std::size_t>(i)] = T(0.18) * std::sin(T(i + 1) * T(0.41));
                }
                return v_step;
            }
            // Large-rotation configuration exercising manifold joints well away from neutral
            // (angles in ~2.2-2.75 rad for SE3, Revolute, Screw, Cylindrical, ContinuousRotation,
            // SE2, and SO3).
            for (int i = 0; i < nv; ++i) {
                v_step[static_cast<std::size_t>(i)] = T(0.45) * std::sin(T(i + 1) * T(0.41));
            }
            // SE3 angular (0..2): ||w|| ~= 2.39 rad
            v_step[0] = T(1.4);
            v_step[1] = T(-1.6);
            v_step[2] = T(1.1);
            // Revolute (6), Screw (7), Cylindrical angle (8), ContinuousRotation (10), SE2 angle
            // (11)
            v_step[6] = T(2.5);
            v_step[7] = T(-2.2);
            v_step[8] = T(2.6);
            v_step[10] = T(-2.75);
            v_step[11] = T(2.3);
            // SO3 (17..19): ||w|| ~= 2.68 rad
            v_step[17] = T(-1.5);
            v_step[18] = T(1.8);
            v_step[19] = T(-1.3);
            return v_step;
        }

        template <class T> void test_all_joints_identities(bool large_rotation = false)
        {
            const auto model = make_all_joints_model<T>();
            const int nq = model.nq();
            const int nv = model.nv();
            const T tol = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);
            const T poison = T(-999);

            std::vector<T> q0(static_cast<std::size_t>(nq));
            std::vector<T> q(static_cast<std::size_t>(nq));
            const std::vector<T> v_step = make_configuration_step<T>(nv, large_rotation);
            std::vector<T> v(static_cast<std::size_t>(nv));
            std::vector<T> a(static_cast<std::size_t>(nv));
            std::vector<T> dq(static_cast<std::size_t>(nv));
            std::vector<T> dv(static_cast<std::size_t>(nv));
            std::vector<T> da(static_cast<std::size_t>(nv));
            std::vector<T> dtau(static_cast<std::size_t>(nv));
            std::vector<T> bar(static_cast<std::size_t>(nv));

            articulus::neutral(model, q0.data());
            for (int i = 0; i < nv; ++i) {
                const T k = T(i + 1);
                v[i] = T(0.11) * std::cos(k * T(0.31));
                a[i] = T(0.09) * std::sin(k * T(0.53));
                dq[i] = T(0.07) * std::cos(k * T(0.23));
                dv[i] = T(0.06) * std::sin(k * T(0.37));
                da[i] = T(0.05) * std::cos(k * T(0.29));
                dtau[i] = T(0.08) * std::sin(k * T(0.19));
                bar[i] = T(0.12) * std::cos(k * T(0.47));
            }
            articulus::integrate(model, q0.data(), v_step.data(), T(1), q.data());

            articulus::Workspace<T> ws(model);
            articulus::DerivativeWorkspace<T> dws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);

            // 1. ABA(RNEA(a)) == a
            std::vector<T> tau(static_cast<std::size_t>(nv));
            std::vector<T> a_rec(static_cast<std::size_t>(nv));
            articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau.data());
            articulus::aba(model, ws, q.data(), v.data(), tau.data(), a_rec.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(a_rec[i], a[i], tol, "all_joints aba(rnea(a)) == a");
            }

            // 2. CRBA: M == M^T, M * a == rnea(q, 0, a) - rnea(q, 0, 0), Minv * M == I
            std::vector<T> M(static_cast<std::size_t>(nv) * nv);
            std::vector<T> Minv(static_cast<std::size_t>(nv) * nv);
            articulus::crba(model, ws, q.data(), M.data());
            articulus::inverse_mass_matrix(model, ws, q.data(), Minv.data());
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < nv; ++j) {
                    expect_near(M[i * nv + j], M[j * nv + i], tol, "all_joints M symmetry");
                    T prod = T(0);
                    for (int k = 0; k < nv; ++k) {
                        prod += Minv[i * nv + k] * M[k * nv + j];
                    }
                    expect_near(prod, i == j ? T(1) : T(0), tol, "all_joints Minv * M == I");
                }
            }

            std::vector<T> zero_v(static_cast<std::size_t>(nv), T(0));
            std::vector<T> tau_a(static_cast<std::size_t>(nv));
            std::vector<T> tau_0(static_cast<std::size_t>(nv));
            articulus::rnea(model, ws, q.data(), zero_v.data(), a.data(), tau_a.data());
            articulus::rnea(model, ws, q.data(), zero_v.data(), zero_v.data(), tau_0.data());
            for (int i = 0; i < nv; ++i) {
                T ma = T(0);
                for (int j = 0; j < nv; ++j) {
                    ma += M[i * nv + j] * a[j];
                }
                expect_near(ma, tau_a[i] - tau_0[i], tol, "all_joints M*a == tau(a) - tau(0)");
            }

            // 3. Dense derivatives vs JVP & VJP duality
            std::vector<T> dtau_dq(static_cast<std::size_t>(nv) * nv);
            std::vector<T> dtau_dv(static_cast<std::size_t>(nv) * nv);
            std::vector<T> dtau_da(static_cast<std::size_t>(nv) * nv);
            articulus::rnea_derivatives(model, ws, dws, q.data(), v.data(), a.data(),
                dtau_dq.data(), dtau_dv.data(), dtau_da.data());

            std::vector<T> da_dq(static_cast<std::size_t>(nv) * nv);
            std::vector<T> da_dv(static_cast<std::size_t>(nv) * nv);
            std::vector<T> da_dtau(static_cast<std::size_t>(nv) * nv);
            std::fill(a_rec.begin(), a_rec.end(), poison);
            articulus::aba_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), da_dq.data(),
                da_dv.data(), da_dtau.data(), a_rec.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(a_rec[i], a[i], tol, "all_joints aba_derivatives primal a");
            }
            for (int i = 0; i < nv * nv; ++i) {
                expect_near(da_dtau[i], Minv[i], tol, "all_joints da/dtau == Minv");
            }

            std::vector<T> rnea_dtau(static_cast<std::size_t>(nv));
            std::fill(tau_a.begin(), tau_a.end(), poison);
            articulus::rnea_jvp(model, ws, jws, q.data(), v.data(), a.data(), dq.data(), dv.data(),
                da.data(), tau_a.data(), rnea_dtau.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(tau_a[i], tau[i], tol, "all_joints rnea_jvp primal tau");
                T ref = T(0);
                for (int j = 0; j < nv; ++j) {
                    ref += dtau_dq[i * nv + j] * dq[j] + dtau_dv[i * nv + j] * dv[j]
                        + dtau_da[i * nv + j] * da[j];
                }
                expect_near(rnea_dtau[i], ref, tol, "all_joints rnea_jvp == dense * tangent");
            }

            std::vector<T> aba_da(static_cast<std::size_t>(nv));
            std::fill(a_rec.begin(), a_rec.end(), poison);
            articulus::aba_jvp(model, ws, jws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                dtau.data(), a_rec.data(), aba_da.data());
            for (int i = 0; i < nv; ++i) {
                expect_near(a_rec[i], a[i], tol, "all_joints aba_jvp primal a");
                T ref = T(0);
                for (int j = 0; j < nv; ++j) {
                    ref += da_dq[i * nv + j] * dq[j] + da_dv[i * nv + j] * dv[j]
                        + da_dtau[i * nv + j] * dtau[j];
                }
                expect_near(aba_da[i], ref, tol, "all_joints aba_jvp == dense * tangent");
            }

            std::vector<T> q_bar(static_cast<std::size_t>(nv));
            std::vector<T> v_bar(static_cast<std::size_t>(nv));
            std::vector<T> a_bar(static_cast<std::size_t>(nv));
            std::fill(tau_a.begin(), tau_a.end(), poison);
            articulus::rnea_vjp(model, ws, vws, q.data(), v.data(), a.data(), bar.data(),
                tau_a.data(), q_bar.data(), v_bar.data(), a_bar.data());
            T lhs = T(0), rhs = T(0);
            for (int i = 0; i < nv; ++i) {
                expect_near(tau_a[i], tau[i], tol, "all_joints rnea_vjp primal tau");
                lhs += bar[i] * rnea_dtau[i];
                rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + a_bar[i] * da[i];
            }
            expect_near(lhs, rhs, tol, "all_joints rnea_vjp duality");

            std::vector<T> tau_bar(static_cast<std::size_t>(nv));
            std::fill(a_rec.begin(), a_rec.end(), poison);
            articulus::aba_vjp(model, ws, vws, q.data(), v.data(), tau.data(), bar.data(),
                a_rec.data(), tau_bar.data(), q_bar.data(), v_bar.data());
            lhs = T(0);
            rhs = T(0);
            for (int i = 0; i < nv; ++i) {
                expect_near(a_rec[i], a[i], tol, "all_joints aba_vjp primal a");
                lhs += bar[i] * aba_da[i];
                rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + tau_bar[i] * dtau[i];
            }
            expect_near(lhs, rhs, tol, "all_joints aba_vjp duality");

            // 4. Center of mass: v_com == J_com * v
            articulus::Vec3<T> com { }, v_com { };
            articulus::center_of_mass(model, ws, q.data(), v.data(), &com, &v_com);
            std::vector<T> jcom(static_cast<std::size_t>(3) * nv);
            articulus::center_of_mass_jacobian(model, ws, q.data(), jcom.data());
            for (int r = 0; r < 3; ++r) {
                T prod = T(0);
                for (int c = 0; c < nv; ++c) {
                    prod += jcom[c * 3 + r] * v[c];
                }
                expect_near(prod, v_com[r], tol, "all_joints v_com == J_com * v");
            }
        }

        // Independent central finite-difference oracle on the manifold for every built-in joint
        // type (SE3, Revolute, ContinuousRotation, Prismatic, Fixed, Screw, Cylindrical, SE2,
        // Translation3, SO3).
        void test_all_joints_finite_differences(bool large_rotation = false)
        {
            const auto model = make_all_joints_model<double>();
            const int nq = model.nq(), nv = model.nv();
            const std::size_t Q = static_cast<std::size_t>(nq), N = static_cast<std::size_t>(nv);
            const double eps = 1e-6;
            const double fd_tol = 2e-5;

            std::vector<double> q0(Q), q(Q), v(N), a(N), tau(N);
            const std::vector<double> v_step = make_configuration_step<double>(nv, large_rotation);
            articulus::neutral(model, q0.data());
            for (int i = 0; i < nv; ++i) {
                const double k = static_cast<double>(i + 1);
                v[i] = 0.14 * std::cos(k * 0.31);
                a[i] = 0.11 * std::sin(k * 0.53);
            }
            articulus::integrate(model, q0.data(), v_step.data(), 1.0, q.data());

            articulus::Workspace<double> ws(model);
            articulus::DerivativeWorkspace<double> dws(model);
            articulus::rnea(model, ws, q.data(), v.data(), a.data(), tau.data());

            // 1. rnea_derivatives & aba_derivatives vs central FD
            std::vector<double> dtau_dq(N * N), dtau_dv(N * N), dtau_da(N * N);
            articulus::rnea_derivatives(model, ws, dws, q.data(), v.data(), a.data(),
                dtau_dq.data(), dtau_dv.data(), dtau_da.data());

            std::vector<double> da_dq(N * N), da_dv(N * N), da_dtau(N * N);
            articulus::aba_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), da_dq.data(),
                da_dv.data(), da_dtau.data());

            // 2. step_derivatives vs central FD
            const double dt = 0.01;
            std::vector<double> qn(Q), vn(N);
            std::vector<double> dqq(N * N), dqv(N * N), dqt(N * N);
            std::vector<double> dvq(N * N), dvv(N * N), dvt(N * N);
            articulus::step_derivatives(model, ws, dws, q.data(), v.data(), tau.data(), dt,
                qn.data(), vn.data(), dqq.data(), dqv.data(), dqt.data(), dvq.data(), dvv.data(),
                dvt.data());

            // 3. Body Jacobian, Frame Jacobian, COM Jacobian vs central FD
            const int target_body = model.num_bodies() - 1;
            const int tip_a = model.frame_index("tip_a");
            const int tip_b = model.frame_index("tip_b");
            std::vector<double> J_body(6 * N), J_tip_a(6 * N), J_tip_b(6 * N), J_com(3 * N);
            articulus::body_jacobian(
                model, ws, q.data(), target_body, J_body.data(), articulus::ReferenceFrame::Local);
            articulus::frame_jacobian(
                model, ws, q.data(), tip_a, J_tip_a.data(), articulus::ReferenceFrame::Local);
            articulus::frame_jacobian(
                model, ws, q.data(), tip_b, J_tip_b.data(), articulus::ReferenceFrame::Local);
            articulus::center_of_mass_jacobian(model, ws, q.data(), J_com.data());

            std::vector<double> e(N, 0.0), qp(Q), qm(Q), vp(N), vm(N), ap(N), am(N), taup(N),
                taum(N);
            std::vector<double> r_p(N), r_m(N), qnp(Q), qnm(Q), vnp(N), vnm(N), dq_fd(N);

            for (int col = 0; col < nv; ++col) {
                std::fill(e.begin(), e.end(), 0.0);
                e[col] = 1.0;

                // Perturb q
                articulus::integrate(model, q.data(), e.data(), eps, qp.data());
                articulus::integrate(model, q.data(), e.data(), -eps, qm.data());

                articulus::rnea(model, ws, qp.data(), v.data(), a.data(), r_p.data());
                articulus::rnea(model, ws, qm.data(), v.data(), a.data(), r_m.data());
                for (int row = 0; row < nv; ++row) {
                    const double fd = (r_p[row] - r_m[row]) / (2.0 * eps);
                    expect_near(dtau_dq[row * nv + col], fd, fd_tol * std::max(1.0, std::abs(fd)),
                        "all_joints dtau/dq FD");
                }

                articulus::aba(model, ws, qp.data(), v.data(), tau.data(), r_p.data());
                articulus::aba(model, ws, qm.data(), v.data(), tau.data(), r_m.data());
                for (int row = 0; row < nv; ++row) {
                    const double fd = (r_p[row] - r_m[row]) / (2.0 * eps);
                    expect_near(da_dq[row * nv + col], fd, fd_tol * std::max(1.0, std::abs(fd)),
                        "all_joints da/dq FD");
                }

                articulus::step(
                    model, ws, qp.data(), v.data(), tau.data(), dt, qnp.data(), vnp.data());
                articulus::step(
                    model, ws, qm.data(), v.data(), tau.data(), dt, qnm.data(), vnm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const double qfd = dq_fd[row] / (2.0 * eps);
                    const double vfd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqq[row * nv + col], qfd, fd_tol * std::max(1.0, std::abs(qfd)),
                        "all_joints step dq/dq FD");
                    expect_near(dvq[row * nv + col], vfd, fd_tol * std::max(1.0, std::abs(vfd)),
                        "all_joints step dv/dq FD");
                }

                // Body/frame local Jacobians vs pose log FD
                articulus::forward_kinematics(model, ws, qp.data());
                articulus::update_frames(model, ws);
                const auto bp_p = ws.pose[target_body];
                const auto fa_p = ws.frame_pose[tip_a];
                const auto fb_p = ws.frame_pose[tip_b];
                articulus::forward_kinematics(model, ws, qm.data());
                articulus::update_frames(model, ws);
                const auto bp_m = ws.pose[target_body];
                const auto fa_m = ws.frame_pose[tip_a];
                const auto fb_m = ws.frame_pose[tip_b];

                auto check_jac_col = [&](const articulus::SE3<double>& pm,
                                         const articulus::SE3<double>& pp,
                                         const std::vector<double>& J, const char* what) {
                    const auto tw = (pm.inverse() * pp).log();
                    const double vals[6] = { tw.angular.x, tw.angular.y, tw.angular.z, tw.linear.x,
                        tw.linear.y, tw.linear.z };
                    for (int k = 0; k < 6; ++k) {
                        const double fd = vals[k] / (2.0 * eps);
                        expect_near(J[col * 6 + k], fd, fd_tol * std::max(1.0, std::abs(fd)), what);
                    }
                };
                check_jac_col(bp_m, bp_p, J_body, "all_joints body_jacobian FD");
                check_jac_col(fa_m, fa_p, J_tip_a, "all_joints frame_jacobian tip_a FD");
                check_jac_col(fb_m, fb_p, J_tip_b, "all_joints frame_jacobian tip_b FD");

                // COM Jacobian vs COM FD
                articulus::Vec3<double> com_p, com_m;
                articulus::center_of_mass(model, ws, qp.data(), &com_p);
                articulus::center_of_mass(model, ws, qm.data(), &com_m);
                const double cfd[3] = { (com_p.x - com_m.x) / (2.0 * eps),
                    (com_p.y - com_m.y) / (2.0 * eps), (com_p.z - com_m.z) / (2.0 * eps) };
                for (int k = 0; k < 3; ++k) {
                    expect_near(J_com[col * 3 + k], cfd[k],
                        fd_tol * std::max(1.0, std::abs(cfd[k])), "all_joints J_com FD");
                }

                // Perturb v (rnea, aba, step)
                vp = v;
                vm = v;
                vp[col] += eps;
                vm[col] -= eps;
                articulus::rnea(model, ws, q.data(), vp.data(), a.data(), r_p.data());
                articulus::rnea(model, ws, q.data(), vm.data(), a.data(), r_m.data());
                for (int row = 0; row < nv; ++row) {
                    const double fd = (r_p[row] - r_m[row]) / (2.0 * eps);
                    expect_near(dtau_dv[row * nv + col], fd, fd_tol * std::max(1.0, std::abs(fd)),
                        "all_joints dtau/dv FD");
                }
                articulus::aba(model, ws, q.data(), vp.data(), tau.data(), r_p.data());
                articulus::aba(model, ws, q.data(), vm.data(), tau.data(), r_m.data());
                for (int row = 0; row < nv; ++row) {
                    const double fd = (r_p[row] - r_m[row]) / (2.0 * eps);
                    expect_near(da_dv[row * nv + col], fd, fd_tol * std::max(1.0, std::abs(fd)),
                        "all_joints da/dv FD");
                }
                articulus::step(
                    model, ws, q.data(), vp.data(), tau.data(), dt, qnp.data(), vnp.data());
                articulus::step(
                    model, ws, q.data(), vm.data(), tau.data(), dt, qnm.data(), vnm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const double qfd = dq_fd[row] / (2.0 * eps);
                    const double vfd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqv[row * nv + col], qfd, fd_tol * std::max(1.0, std::abs(qfd)),
                        "all_joints step dq/dv FD");
                    expect_near(dvv[row * nv + col], vfd, fd_tol * std::max(1.0, std::abs(vfd)),
                        "all_joints step dv/dv FD");
                }

                // Perturb tau (aba, step)
                taup = tau;
                taum = tau;
                taup[col] += eps;
                taum[col] -= eps;
                articulus::aba(model, ws, q.data(), v.data(), taup.data(), r_p.data());
                articulus::aba(model, ws, q.data(), v.data(), taum.data(), r_m.data());
                for (int row = 0; row < nv; ++row) {
                    const double fd = (r_p[row] - r_m[row]) / (2.0 * eps);
                    expect_near(da_dtau[row * nv + col], fd, fd_tol * std::max(1.0, std::abs(fd)),
                        "all_joints da/dtau FD");
                }
                articulus::step(
                    model, ws, q.data(), v.data(), taup.data(), dt, qnp.data(), vnp.data());
                articulus::step(
                    model, ws, q.data(), v.data(), taum.data(), dt, qnm.data(), vnm.data());
                articulus::difference(model, qnm.data(), qnp.data(), dq_fd.data());
                for (int row = 0; row < nv; ++row) {
                    const double qfd = dq_fd[row] / (2.0 * eps);
                    const double vfd = (vnp[row] - vnm[row]) / (2.0 * eps);
                    expect_near(dqt[row * nv + col], qfd, fd_tol * std::max(1.0, std::abs(qfd)),
                        "all_joints step dq/dtau FD");
                    expect_near(dvt[row * nv + col], vfd, fd_tol * std::max(1.0, std::abs(vfd)),
                        "all_joints step dv/dtau FD");
                }
            }

            // 4. Jacobian time derivative & Centroidal map time variation along v vs central FD
            articulus::integrate(model, q.data(), v.data(), eps, qp.data());
            articulus::integrate(model, q.data(), v.data(), -eps, qm.data());
            std::vector<double> dJ_tip(6 * N), Jp(6 * N), Jm(6 * N), dJ_fd(6 * N);
            articulus::frame_jacobian_time_derivative(model, ws, q.data(), v.data(), tip_b,
                dJ_tip.data(), articulus::ReferenceFrame::Local);
            articulus::frame_jacobian(
                model, ws, qp.data(), tip_b, Jp.data(), articulus::ReferenceFrame::Local);
            articulus::frame_jacobian(
                model, ws, qm.data(), tip_b, Jm.data(), articulus::ReferenceFrame::Local);
            for (std::size_t i = 0; i < 6 * N; ++i) {
                dJ_fd[i] = (Jp[i] - Jm[i]) / (2.0 * eps);
            }
            expect_all_near_relative(dJ_tip, dJ_fd, fd_tol, "all_joints frame dJ/dt FD");

            std::vector<double> dAg(6 * N), Ag_p(6 * N), Ag_m(6 * N), dAg_fd(6 * N);
            articulus::centroidal_map_time_variation(model, ws, q.data(), v.data(), dAg.data());
            articulus::centroidal_map(model, ws, qp.data(), Ag_p.data());
            articulus::centroidal_map(model, ws, qm.data(), Ag_m.data());
            for (std::size_t i = 0; i < 6 * N; ++i) {
                dAg_fd[i] = (Ag_p[i] - Ag_m[i]) / (2.0 * eps);
            }
            expect_all_near_relative(dAg, dAg_fd, fd_tol, "all_joints centroidal dA_G/dt FD");
        }
    } // namespace

    TestCases cases()
    {
        return {
            { "identities<float>", [] { test_all_joints_identities<float>(false); } },
            { "identities<double>", [] { test_all_joints_identities<double>(false); } },
            { "identities_large_rotation<float>", [] { test_all_joints_identities<float>(true); } },
            { "identities_large_rotation<double>",
                [] { test_all_joints_identities<double>(true); } },
            { "finite_differences<double>", [] { test_all_joints_finite_differences(false); } },
            { "finite_differences_large_rotation<double>",
                [] { test_all_joints_finite_differences(true); } },
        };
    }

} // namespace articulus_test::scalar_all_joints
