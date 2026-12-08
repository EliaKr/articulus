// 08. System identification: recovering joint damping, Coulomb friction, and end-effector payload.
//
// Generates noisy trajectory data (q, v, a, tau) on a Panda arm with unknown true joint damping,
// dry friction, and an unknown payload mass attached to `panda_ee`, then recovers all parameters
// via Gauss-Newton on the inverse-dynamics residual r_t(theta) = tau_pred(q_t, v_t, a_t; theta) -
// tau_t.
#include "common.hpp"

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
        const Model<double>& nominal = robot.model;
        const int nq = nominal.nq(), nv = nominal.nv();
        const int n_act = 7; // 7 actuated arm joints
        const int ee_frame = nominal.frame_index("panda_ee");
        const int payload_body = nominal.body_index("panda_link7");

        // Ground-truth unknown parameters: damping[7], friction[7], payload_mass (kg)
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed));
        std::uniform_real_distribution<double> damp_dist(0.3, 1.5);
        std::uniform_real_distribution<double> fric_dist(0.2, 1.2);
        Vec true_damp(nv, 0.0), true_fric(nv, 0.0);
        for (int j = 0; j < n_act; ++j) {
            true_damp[j] = damp_dist(rng);
            true_fric[j] = fric_dist(rng);
        }
        const double v_scale = 0.05;
        const double true_payload = 1.75; // kg on panda_ee

        const Model<double> plant
            = nominal.with_damping(true_damp).with_friction(true_fric, v_scale);
        Workspace<double> ws_plant(plant), ws_nom(nominal);

        // Generate exciting sinusoidal trajectory samples and noisy torque measurements
        Vec q_base(nq, 0.0);
        neutral(nominal, q_base.data());
        std::normal_distribution<double> noise_dist(0.0, noise_std);

        std::vector<Vec> qs(samples, Vec(nq)), vs(samples, Vec(nv)), as(samples, Vec(nv)),
            taus_meas(samples, Vec(nv));
        std::vector<SpatialForce<double>> f_ext(nominal.num_bodies());

        for (int s = 0; s < samples; ++s) {
            const double t = 0.04 * s;
            for (int j = 0; j < n_act; ++j) {
                const double w = 1.2 + 0.35 * j;
                const double amp = 0.85;
                qs[s][j] = q_base[j] + amp * std::sin(w * t + 0.4 * j);
                vs[s][j] = amp * w * std::cos(w * t + 0.4 * j);
                as[s][j] = -amp * w * w * std::sin(w * t + 0.4 * j);
            }
            // Payload weight applied at panda_ee via frame Jacobian (world-aligned gravity force)
            Vec tau_true(nv, 0.0);
            rnea(plant, ws_plant, qs[s].data(), vs[s].data(), as[s].data(), tau_true.data());
            Vec J_ee(6 * nv, 0.0);
            frame_jacobian(nominal, ws_nom, qs[s].data(), ee_frame, J_ee.data(),
                ReferenceFrame::LocalWorldAligned);
            const double mg = true_payload * (-nominal.gravity().z);
            for (int j = 0; j < nv; ++j) {
                // Counteracting downward payload gravity adds +J_z^T * (m g) to required joint
                // torque
                taus_meas[s][j] = tau_true[j] + J_ee[j * 6 + 5] * mg + noise_dist(rng);
            }
        }
        (void)payload_body;

        // Identify theta = [damping (7), friction (7), payload_mass (1)] via Gauss-Newton
        // r_s(theta) = rnea_nominal(q_s, v_s, a_s) + d * v_s + f * tanh(v_s / v_scale)
        //              + J_ee_z^T * (m_pay * g) - tau_meas_s
        const int k = 2 * n_act + 1;
        Vec JTJ(k * k, 0.0), JTr(k, 0.0);
        const auto wall0 = std::chrono::steady_clock::now();

        // --8<-- [start:identify]
        Vec tau_nom(nv, 0.0), J_ee(6 * nv, 0.0);
        const double g_mag = -nominal.gravity().z;
        for (int s = 0; s < samples; ++s) {
            rnea(nominal, ws_nom, qs[s].data(), vs[s].data(), as[s].data(), tau_nom.data());
            frame_jacobian(nominal, ws_nom, qs[s].data(), ee_frame, J_ee.data(),
                ReferenceFrame::LocalWorldAligned);
            for (int j = 0; j < n_act; ++j) {
                const double r0 = tau_nom[j] - taus_meas[s][j];
                const double phi_d = vs[s][j];
                const double phi_f = std::tanh(vs[s][j] / v_scale);
                const double phi_m = J_ee[j * 6 + 5] * g_mag;

                const int idx[3] = { j, n_act + j, 2 * n_act };
                const double val[3] = { phi_d, phi_f, phi_m };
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
