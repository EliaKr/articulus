// 08. System identification: recovering joint damping, Coulomb friction, and end-effector payload.
//
// Generates noisy trajectory data (q, v, a, tau) on a Panda arm with unknown true joint damping,
// dry friction, and an unknown rigid-body payload attached to `panda_link7` at the `panda_ee`
// offset, then recovers all 15 parameters via Gauss-Newton using Articulus's analytical dense RNEA
// torque regressor (`joint_torque_regressor`) and joint-dynamics Jacobians.
#include "common.hpp"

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

        // Identify theta = [damping (7), friction (7), payload_mass (1)] via Gauss-Newton
        // using Articulus's analytical dense RNEA torque regressor and joint-dynamics Jacobians.
        const int k = 2 * n_act + 1;
        Vec JTJ(k * k, 0.0), JTr(k, 0.0);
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
        const double elapsed_ms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
                  .count();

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

        std::printf("08. System identification (C++, panda, N=%d, noise=%.3f Nm, %.2f ms)\n",
            samples, noise_std, elapsed_ms);
        std::printf("  damping rel err  = %.4f\n", damp_rel);
        std::printf("  friction rel err = %.4f\n", fric_rel);
        std::printf("  payload mass     = %.4f kg (true %.4f kg, rel err %.4f)\n", theta[2 * n_act],
            true_payload, pay_rel);

        Report report;
        report.check(ok, "Gauss-Newton normal equations solved");
        report.small(damp_rel, 0.03, "recovered joint damping relative error");
        report.small(fric_rel, 0.03, "recovered joint friction relative error");
        report.small(pay_rel, 0.02, "recovered payload mass relative error");
        return report.finish();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
