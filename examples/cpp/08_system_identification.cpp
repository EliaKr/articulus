// 08. System identification: linear regressor vs. physically-consistent Log-Cholesky SysID.
//
// Generates noisy trajectory data (q, v, a, tau) on a Panda arm with unknown true joint damping,
// dry friction, and an unknown rigid-body payload attached to `panda_link7` at the `panda_ee`
// offset, then solves the identification problem in two ways:
//   1. Linear Gauss-Newton (known payload offset): recovers damping (7), friction (7), and scalar
//      payload mass (1) in one Cholesky solve via `joint_torque_regressor`.
//   2. Alternative — Physically-consistent Log-Cholesky SysID (unknown full 10-DoF body inertia):
//      drops the known-offset assumption and recovers damping (7), friction (7), and the full
//      10-parameter inertia of the loaded `panda_link7` body on the unconstrained Log-Cholesky
//      SPD manifold (`log_cholesky_to_inertial_params` + `_jvp`), guaranteeing strict physical
//      consistency (positive mass, SPD rotational inertia, triangle inequalities) at every step.
#include "common.hpp"

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace articulus;
using namespace articulus::examples;

namespace
{

    bool solve_spd(const Vec& A, const Vec& b, int n, Vec& x)
    {
        Vec L(n * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i * n + j];
                for (int p = 0; p < j; ++p) {
                    s -= L[i * n + p] * L[j * n + p];
                }
                if (i == j) {
                    if (s <= 1e-18 || !std::isfinite(s)) {
                        return false;
                    }
                    L[i * n + j] = std::sqrt(s);
                } else {
                    L[i * n + j] = s / L[j * n + j];
                }
            }
        }
        Vec y(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double s = b[i];
            for (int p = 0; p < i; ++p) {
                s -= L[i * n + p] * y[p];
            }
            y[i] = s / L[i * n + i];
        }
        x.assign(n, 0.0);
        for (int i = n - 1; i >= 0; --i) {
            double s = y[i];
            for (int p = i + 1; p < n; ++p) {
                s -= L[p * n + i] * x[p];
            }
            x[i] = s / L[i * n + i];
        }
        return true;
    }

    // Standard barycentric parameters of a unit point mass at offset r in a body's local frame:
    // pi_unit = [1, rx, ry, rz, ry^2+rz^2, -rx*ry, rx^2+rz^2, -rx*rz, -ry*rz, rx^2+ry^2].
    std::array<double, 10> unit_point_mass_pi(const Vec3<double>& r)
    {
        return { 1.0, r.x, r.y, r.z, r.y * r.y + r.z * r.z, -r.x * r.y, r.x * r.x + r.z * r.z,
            -r.x * r.z, -r.y * r.z, r.x * r.x + r.y * r.y };
    }

    SpatialInertia<double> add_point_payload(
        const SpatialInertia<double>& base, double mass_pay, const Vec3<double>& r)
    {
        std::array<double, 10> pi_base { };
        inertial_parameters_from_spatial(base, pi_base.data());
        const auto pi_unit = unit_point_mass_pi(r);
        std::array<double, 10> pi_total { };
        for (int i = 0; i < 10; ++i) {
            pi_total[i] = pi_base[i] + mass_pay * pi_unit[i];
        }
        return spatial_from_inertial_parameters(pi_total.data());
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        Args args(argc, argv,
            "Usage: 08_system_identification [--samples 200] [--noise 0.02] [--seed 0]");
        const int samples = args.integer("samples", 200);
        const double noise_std = args.number("noise", 0.02);
        const int seed = args.integer("seed", 0);
        args.finish();

        const Robot robot = load_robot("panda", false);
        const int nq = robot.model.nq(), nv = robot.model.nv(), nb = robot.model.num_bodies();
        const int n_act = 7; // 7 actuated arm joints
        const int ee_frame = robot.model.frame_index("panda_ee");
        const int payload_body = robot.model.frames()[ee_frame].parent_body;
        const Vec3<double> r_ee = robot.model.frames()[ee_frame].Xframe.r;
        const auto pi_unit = unit_point_mass_pi(r_ee);

        // Nominal model carries the known velocity scale v_scale with zero friction/damping
        const double v_scale = 0.05;
        const Model<double> nominal = robot.model.with_friction(Vec(nv, 0.0), v_scale);

        // Ground-truth unknown parameters: damping[7], friction[7], payload_mass (kg)
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        std::uniform_real_distribution<double> damp_dist(0.3, 1.5);
        std::uniform_real_distribution<double> fric_dist(0.2, 1.2);
        Vec true_damp(nv, 0.0), true_fric(nv, 0.0);
        for (int j = 0; j < n_act; ++j) {
            true_damp[j] = damp_dist(rng);
            true_fric[j] = fric_dist(rng);
        }
        const double true_payload = 1.75; // kg attached at panda_ee

        const SpatialInertia<double> loaded_inertia
            = add_point_payload(nominal.inertia()[payload_body], true_payload, r_ee);
        const Model<double> plant = nominal.with_inertia(payload_body, loaded_inertia)
                                        .with_damping(true_damp)
                                        .with_friction(true_fric, v_scale);
        Workspace<double> ws_plant(plant), ws_nom(nominal);

        // Generate exciting sinusoidal trajectory samples and noisy torque measurements
        Vec q_base(nq, 0.0);
        neutral(nominal, q_base.data());
        std::normal_distribution<double> noise_dist(0.0, noise_std);

        std::vector<Vec> qs(samples, Vec(nq)), vs(samples, Vec(nv)), as(samples, Vec(nv)),
            taus_meas(samples, Vec(nv));

        for (int s = 0; s < samples; ++s) {
            const double t = 0.04 * s;
            for (int j = 0; j < n_act; ++j) {
                const double w = 1.2 + 0.35 * j;
                const double amp = 0.85;
                qs[s][j] = q_base[j] + amp * std::sin(w * t + 0.4 * j);
                vs[s][j] = amp * w * std::cos(w * t + 0.4 * j);
                as[s][j] = -amp * w * w * std::sin(w * t + 0.4 * j);
            }
            Vec tau_true(nv, 0.0);
            rnea(plant, ws_plant, qs[s].data(), vs[s].data(), as[s].data(), tau_true.data());
            for (int j = 0; j < nv; ++j) {
                taus_meas[s][j] = tau_true[j] + noise_dist(rng);
            }
        }

        // -----------------------------------------------------------------------------------------
        // Approach 1: Linear Gauss-Newton (known payload offset r_ee)
        //   theta = [damping (7), friction (7), payload_mass (1)]
        // -----------------------------------------------------------------------------------------
        const int k = 2 * n_act + 1;
        const int k_full = 2 * n_act + 10; // [damping (7), friction (7), delta_pi (10)]
        Vec JTJ(k * k, 0.0), JTr(k, 0.0);
        Vec H_lin(k_full * k_full, 0.0), g_lin(k_full, 0.0);
        double r0_sq = 0.0;
        const auto wall0 = std::chrono::steady_clock::now();

        // --8<-- [start:identify]
        Vec tau_nom(nv, 0.0), Y(nv * 10 * nb, 0.0), d_damp(nv, 0.0), d_fric(nv, 0.0);
        ParameterRegressorOutputs<double> reg_out { };
        reg_out.inertial_params = Y.data();
        reg_out.damping = d_damp.data();
        reg_out.friction = d_fric.data();

        for (int s = 0; s < samples; ++s) {
            rnea(nominal, ws_nom, qs[s].data(), vs[s].data(), as[s].data(), tau_nom.data());
            joint_torque_regressor(
                nominal, ws_nom, qs[s].data(), vs[s].data(), as[s].data(), reg_out);
            for (int j = 0; j < n_act; ++j) {
                const double r0 = tau_nom[j] - taus_meas[s][j];
                r0_sq += r0 * r0;
                const double* Y_body = Y.data() + j * (10 * nb) + 10 * payload_body;
                double phi_m = 0.0;
                for (int p = 0; p < 10; ++p) {
                    phi_m += Y_body[p] * pi_unit[p];
                }
                const int idx[3] = { j, n_act + j, 2 * n_act };
                const double val[3] = { d_damp[j], d_fric[j], phi_m };
                for (int a = 0; a < 3; ++a) {
                    JTr[idx[a]] += val[a] * r0;
                    for (int b = 0; b < 3; ++b) {
                        JTJ[idx[a] * k + idx[b]] += val[a] * val[b];
                    }
                }
                // Also accumulate full 24-parameter normal equations for Approach 2 below.
                std::array<double, 12> row_val { };
                std::array<int, 12> row_idx { };
                row_idx[0] = j;
                row_val[0] = d_damp[j];
                row_idx[1] = n_act + j;
                row_val[1] = d_fric[j];
                for (int p = 0; p < 10; ++p) {
                    row_idx[2 + p] = 2 * n_act + p;
                    row_val[2 + p] = Y_body[p];
                }
                for (int a = 0; a < 12; ++a) {
                    g_lin[row_idx[a]] += row_val[a] * r0;
                    for (int b = 0; b < 12; ++b) {
                        H_lin[row_idx[a] * k_full + row_idx[b]] += row_val[a] * row_val[b];
                    }
                }
            }
        }
        Vec rhs(k);
        for (int i = 0; i < k; ++i) {
            JTJ[i * k + i] += 1e-9;
            rhs[i] = -JTr[i];
        }
        Vec theta(k, 0.0);
        const bool ok = solve_spd(JTJ, rhs, k, theta);
        // --8<-- [end:identify]
        const double elapsed_lin_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                  .count();

        // -----------------------------------------------------------------------------------------
        // Approach 2 (Alternative): Physically-consistent Log-Cholesky SysID (unknown full 10-DoF)
        //   xi = [damping (7), friction (7), theta_lc (10)] in R^24 (unconstrained, J(pi) > 0)
        // -----------------------------------------------------------------------------------------
        const auto wall1 = std::chrono::steady_clock::now();
        // --8<-- [start:identify_log_cholesky]
        std::array<double, 10> pi_nom_body { };
        inertial_parameters_from_spatial(nominal.inertia()[payload_body], pi_nom_body.data());

        // Initialize unconstrained Log-Cholesky coordinates from the nominal link inertia.
        Vec xi(k_full, 0.0);
        const bool init_spd
            = inertial_params_to_log_cholesky(pi_nom_body.data(), xi.data() + 2 * n_act);

        auto eval_objective = [&](const Vec& x) -> double {
            std::array<double, 10> pi_cur { };
            log_cholesky_to_inertial_params(x.data() + 2 * n_act, pi_cur.data());
            Vec z(k_full, 0.0);
            for (int i = 0; i < 2 * n_act; ++i) {
                z[i] = x[i];
            }
            for (int p = 0; p < 10; ++p) {
                z[2 * n_act + p] = pi_cur[p] - pi_nom_body[p];
            }
            double val = r0_sq;
            for (int i = 0; i < k_full; ++i) {
                val += 2.0 * g_lin[i] * z[i];
                for (int j = 0; j < k_full; ++j) {
                    val += z[i] * H_lin[i * k_full + j] * z[j];
                }
            }
            return 0.5 * val;
        };

        // Levenberg-Marquardt on the unconstrained Log-Cholesky manifold using analytical JVP.
        double lambda = 1e-3;
        double cost = eval_objective(xi);
        for (int iter = 0; iter < 40; ++iter) {
            std::array<double, 10> pi_cur { };
            log_cholesky_to_inertial_params(xi.data() + 2 * n_act, pi_cur.data());

            // 10x10 Jacobian J_pi = d(pi)/d(theta_lc) via analytical
            // log_cholesky_to_inertial_params_jvp.
            double J_pi[10][10] { };
            for (int c = 0; c < 10; ++c) {
                double e_c[10] { };
                e_c[c] = 1.0;
                double pi_tmp[10] { }, d_pi[10] { };
                log_cholesky_to_inertial_params_jvp(xi.data() + 2 * n_act, e_c, pi_tmp, d_pi);
                for (int r = 0; r < 10; ++r) {
                    J_pi[r][c] = d_pi[r];
                }
            }

            // Linear residual vector z = [d, f_c, pi(theta_lc) - pi_nom], gradient g_z = H_lin*z +
            // g_lin.
            Vec z(k_full, 0.0), g_z(k_full, 0.0);
            for (int i = 0; i < 2 * n_act; ++i) {
                z[i] = xi[i];
            }
            for (int p = 0; p < 10; ++p) {
                z[2 * n_act + p] = pi_cur[p] - pi_nom_body[p];
            }
            for (int i = 0; i < k_full; ++i) {
                double s = g_lin[i];
                for (int j = 0; j < k_full; ++j) {
                    s += H_lin[i * k_full + j] * z[j];
                }
                g_z[i] = s;
            }

            // Pull back gradient and Gauss-Newton Hessian through J = block_diag(I_14, J_pi).
            Vec grad(k_full, 0.0), H_gn(k_full * k_full, 0.0);
            for (int i = 0; i < 2 * n_act; ++i) {
                grad[i] = g_z[i];
            }
            for (int c = 0; c < 10; ++c) {
                double s = 0.0;
                for (int r = 0; r < 10; ++r) {
                    s += J_pi[r][c] * g_z[2 * n_act + r];
                }
                grad[2 * n_act + c] = s;
            }
            // H_gn = J^T H_lin J + lambda * I
            Vec HJ(k_full * k_full, 0.0);
            for (int i = 0; i < k_full; ++i) {
                for (int j = 0; j < 2 * n_act; ++j) {
                    HJ[i * k_full + j] = H_lin[i * k_full + j];
                }
                for (int c = 0; c < 10; ++c) {
                    double s = 0.0;
                    for (int r = 0; r < 10; ++r) {
                        s += H_lin[i * k_full + (2 * n_act + r)] * J_pi[r][c];
                    }
                    HJ[i * k_full + (2 * n_act + c)] = s;
                }
            }
            for (int i = 0; i < 2 * n_act; ++i) {
                for (int j = 0; j < k_full; ++j) {
                    H_gn[i * k_full + j] = HJ[i * k_full + j];
                }
            }
            for (int c = 0; c < 10; ++c) {
                for (int j = 0; j < k_full; ++j) {
                    double s = 0.0;
                    for (int r = 0; r < 10; ++r) {
                        s += J_pi[r][c] * HJ[(2 * n_act + r) * k_full + j];
                    }
                    H_gn[(2 * n_act + c) * k_full + j] = s;
                }
            }
            Vec neg_grad(k_full, 0.0);
            for (int i = 0; i < k_full; ++i) {
                H_gn[i * k_full + i] += lambda;
                neg_grad[i] = -grad[i];
            }

            Vec step(k_full, 0.0);
            if (!solve_spd(H_gn, neg_grad, k_full, step)) {
                lambda *= 10.0;
                continue;
            }
            Vec xi_try(k_full);
            double step_norm = 0.0;
            for (int i = 0; i < k_full; ++i) {
                xi_try[i] = xi[i] + step[i];
                step_norm += step[i] * step[i];
            }
            const double cost_try = eval_objective(xi_try);
            if (cost_try < cost) {
                xi = std::move(xi_try);
                cost = cost_try;
                lambda = std::max(1e-9, lambda * 0.3);
                if (std::sqrt(step_norm) < 1e-8) {
                    break;
                }
            } else {
                lambda *= 10.0;
            }
        }
        const SpatialInertia<double> est_loaded = log_cholesky_to_spatial(xi.data() + 2 * n_act);
        std::array<double, 10> theta_check { };
        const bool est_spd = spatial_to_log_cholesky(est_loaded, theta_check.data());
        // --8<-- [end:identify_log_cholesky]
        const double elapsed_lc_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall1)
                  .count();

        // Metrics for Approach 1 (Linear Gauss-Newton)
        double damp_err = 0.0, damp_norm = 0.0;
        double fric_err = 0.0, fric_norm = 0.0;
        for (int j = 0; j < n_act; ++j) {
            const double dd = theta[j] - true_damp[j];
            const double df = theta[n_act + j] - true_fric[j];
            damp_err += dd * dd;
            damp_norm += true_damp[j] * true_damp[j];
            fric_err += df * df;
            fric_norm += true_fric[j] * true_fric[j];
        }
        const double damp_rel = std::sqrt(damp_err / damp_norm);
        const double fric_rel = std::sqrt(fric_err / fric_norm);
        const double pay_rel = std::abs(theta[2 * n_act] - true_payload) / true_payload;

        // Metrics for Approach 2 (Log-Cholesky full 10-DoF body inertia)
        double lc_damp_err = 0.0, lc_fric_err = 0.0;
        for (int j = 0; j < n_act; ++j) {
            const double dd = xi[j] - true_damp[j];
            const double df = xi[n_act + j] - true_fric[j];
            lc_damp_err += dd * dd;
            lc_fric_err += df * df;
        }
        const double lc_damp_rel = std::sqrt(lc_damp_err / damp_norm);
        const double lc_fric_rel = std::sqrt(lc_fric_err / fric_norm);
        const double lc_mass_rel
            = std::abs(est_loaded.mass - loaded_inertia.mass) / loaded_inertia.mass;
        const Vec3<double> com_diff = est_loaded.center - loaded_inertia.center;
        const double lc_com_err = std::sqrt(
            com_diff.x * com_diff.x + com_diff.y * com_diff.y + com_diff.z * com_diff.z);
        const double lc_rmse = std::sqrt(2.0 * cost / static_cast<double>(samples * n_act));

        std::printf(
            "08. System identification (C++, panda, N=%d, noise=%.3f Nm)\n", samples, noise_std);
        std::printf("  [1] Linear Gauss-Newton (known r_ee, %.2f ms):\n", elapsed_lin_ms);
        std::printf("      damping rel err  = %.4f\n", damp_rel);
        std::printf("      friction rel err = %.4f\n", fric_rel);
        std::printf("      payload mass     = %.4f kg (true %.4f kg, rel err %.4f)\n",
            theta[2 * n_act], true_payload, pay_rel);
        std::printf("  [2] Log-Cholesky SPD SysID (unknown full 10-DoF inertia, %.2f ms):\n",
            elapsed_lc_ms);
        std::printf("      damping rel err  = %.4f\n", lc_damp_rel);
        std::printf("      friction rel err = %.4f\n", lc_fric_rel);
        std::printf("      loaded body mass = %.4f kg (true %.4f kg, rel err %.4f)\n",
            est_loaded.mass, loaded_inertia.mass, lc_mass_rel);
        std::printf("      loaded body CoM  = err %.4f m, torque RMSE = %.4f Nm, SPD = %s\n",
            lc_com_err, lc_rmse, est_spd ? "yes" : "no");

        Report report;
        report.check(ok, "linear Gauss-Newton normal equations solved");
        report.small(damp_rel, 0.03, "linear recovered joint damping relative error");
        report.small(fric_rel, 0.03, "linear recovered joint friction relative error");
        report.small(pay_rel, 0.02, "linear recovered payload mass relative error");
        report.check(init_spd && est_spd, "Log-Cholesky recovered inertia is strictly SPD");
        report.small(lc_damp_rel, 0.03, "Log-Cholesky recovered joint damping relative error");
        report.small(lc_fric_rel, 0.03, "Log-Cholesky recovered joint friction relative error");
        report.small(lc_mass_rel, 0.02, "Log-Cholesky recovered loaded-body mass relative error");
        report.small(lc_com_err, 0.01, "Log-Cholesky recovered loaded-body CoM error (m)");
        report.small(lc_rmse, 2.0 * noise_std + 1e-3, "Log-Cholesky torque RMSE near noise floor");
        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
