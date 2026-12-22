#pragma once

// Shared physics-law verifiers and batch state helpers for Core, SIMD, and CUDA physics tests.

#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "../assertions.hpp"

namespace articulus_test::parity
{

    template <class T> struct PhysicsTolerances
    {
        static constexpr bool is_double = std::is_same_v<T, double>;

        static constexpr T power_fd_step() { return is_double ? T(1e-6) : T(2e-3); }
        static constexpr double power_rel_tol() { return is_double ? 1e-6 : 3e-2; }
        static constexpr double power_abs_tol() { return is_double ? 0.0 : 5e-2; }
        static constexpr double momentum_tol() { return is_double ? 1e-11 : 1e-3; }
        static constexpr double invariance_rel_tol() { return is_double ? 1e-11 : 5e-4; }
        static constexpr double restitution_tol() { return is_double ? 1e-11 : 5e-4; }
        static constexpr double elastic_direct_rel_tol() { return is_double ? 1e-12 : 5e-4; }
        static constexpr double elastic_recursive_rel_tol() { return is_double ? 1e-10 : 1e-3; }
        static constexpr double min_impact_dissipation_ratio() { return 1e-4; }
        static constexpr double step_mono_tol() { return is_double ? 1e-12 : 5e-4; }
        static constexpr double constrained_step_mono_tol() { return is_double ? 1e-8 : 5e-3; }
        static constexpr double min_step_energy_drop() { return is_double ? 1e-4 : 1e-3; }
    };

    template <class T>
    void sample_batch_state(const articulus::Model<T>& model, int batch_size, unsigned seed,
        std::vector<T>& q, std::vector<T>& v, std::vector<T>& tau, double range = 0.8)
    {
        const int nq = model.nq();
        const int nv = model.nv();
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> dist(-range, range);
        q.resize(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(nq));
        v.resize(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(nv));
        tau.resize(static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(nv));
        for (int r = 0; r < batch_size; ++r) {
            articulus::random_configuration(
                model, rng, q.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(nq));
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<T>(dist(rng));
            tau[i] = static_cast<T>(dist(rng));
        }
    }

    template <class T> double dot_slice(const T* a, const T* b, int n)
    {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return sum;
    }

    template <class T>
    std::vector<double> contact_velocity_slice(const T* Jc_robot, const T* v_robot, int nv, int mc)
    {
        std::vector<double> cv(static_cast<std::size_t>(mc), 0.0);
        for (int c = 0; c < nv; ++c) {
            const double vc = static_cast<double>(v_robot[c]);
            const std::size_t col_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(mc);
            for (int r = 0; r < mc; ++r) {
                cv[static_cast<std::size_t>(r)]
                    += static_cast<double>(Jc_robot[col_off + static_cast<std::size_t>(r)]) * vc;
            }
        }
        return cv;
    }

    // Computes per-robot viscous + smooth Coulomb friction power dissipation and asserts every
    // joint's contribution is non-negative.
    template <class T>
    std::vector<double> joint_dynamics_dissipation(int batch_size, int nv, const std::vector<T>& v,
        const std::vector<T>& damp, const std::vector<T>& fric, const std::vector<T>& scale,
        const std::string& label)
    {
        std::vector<double> dissipation(static_cast<std::size_t>(batch_size), 0.0);
        for (int r = 0; r < batch_size; ++r) {
            const T* vr = v.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(nv);
            double sum = 0.0;
            for (int i = 0; i < nv; ++i) {
                const double vi = static_cast<double>(vr[i]);
                const double di = static_cast<double>(damp[static_cast<std::size_t>(i)]);
                const double fi = static_cast<double>(fric[static_cast<std::size_t>(i)]);
                const double si = static_cast<double>(scale[static_cast<std::size_t>(i)]);
                const double force = di * vi + fi * vi / std::sqrt(vi * vi + si * si);
                expect(vi * force >= 0.0, label + ": joint dynamics only dissipate");
                sum += vi * force;
            }
            dissipation[static_cast<std::size_t>(r)] = sum;
        }
        return dissipation;
    }

    // Verifies dE/dt = v . tau - dissipation along an ABA (or constrained ABA) trajectory via
    // central differences (E_plus - E_minus) / (2 * h).
    template <class T>
    void verify_power_balance(int batch_size, int nv, const std::vector<T>& v,
        const std::vector<T>& tau, const std::vector<T>& E_plus, const std::vector<T>& E_minus, T h,
        double rel_tol, const std::string& label, const std::vector<double>* dissipation = nullptr,
        double abs_tol = 0.0)
    {
        for (int r = 0; r < batch_size; ++r) {
            const auto off = static_cast<std::size_t>(r) * static_cast<std::size_t>(nv);
            const double power = dot_slice(v.data() + off, tau.data() + off, nv);
            const double diss
                = dissipation != nullptr ? (*dissipation)[static_cast<std::size_t>(r)] : 0.0;
            const double expected = power - diss;
            const double dE_dt = (static_cast<double>(E_plus[static_cast<std::size_t>(r)])
                                     - static_cast<double>(E_minus[static_cast<std::size_t>(r)]))
                / (2.0 * static_cast<double>(h));
            const double scale = std::max(1.0, std::abs(power) + std::abs(diss));
            expect_near(
                dE_dt, expected, abs_tol + rel_tol * scale, label + " robot " + std::to_string(r));
        }
    }

    // Verifies centroidal momentum conservation at g = 0 and free-fall momentum rate (0, m * g)
    // and optional COM acceleration (a_com == g) under gravity g. Either dh_zero_g or dh_with_g
    // may be empty to skip that sub-check.
    template <class T>
    void verify_momentum_and_free_fall(int batch_size, const articulus::Vec3<T>& g, T total_mass,
        const std::vector<T>& dh_zero_g, const std::vector<T>& dh_with_g, double tol,
        const std::string& label, const std::vector<articulus::Vec3<T>>* a_com = nullptr)
    {
        const double m = static_cast<double>(total_mass);
        const double gx = static_cast<double>(g.x);
        const double gy = static_cast<double>(g.y);
        const double gz = static_cast<double>(g.z);
        const double g_scale = std::max(1.0, m * std::sqrt(gx * gx + gy * gy + gz * gz));

        for (int r = 0; r < batch_size; ++r) {
            const auto off = static_cast<std::size_t>(r) * 6u;
            const std::string prefix = label + " robot " + std::to_string(r);
            if (!dh_zero_g.empty()) {
                for (int k = 0; k < 6; ++k) {
                    expect_near(static_cast<double>(dh_zero_g[off + static_cast<std::size_t>(k)]),
                        0.0, tol, prefix + " zero-g momentum conservation");
                }
            }
            if (!dh_with_g.empty()) {
                expect_near(static_cast<double>(dh_with_g[off + 0]), 0.0, tol * g_scale,
                    prefix + " angular momentum rate x");
                expect_near(static_cast<double>(dh_with_g[off + 1]), 0.0, tol * g_scale,
                    prefix + " angular momentum rate y");
                expect_near(static_cast<double>(dh_with_g[off + 2]), 0.0, tol * g_scale,
                    prefix + " angular momentum rate z");
                expect_near(static_cast<double>(dh_with_g[off + 3]), m * gx, tol * g_scale,
                    prefix + " linear momentum rate x");
                expect_near(static_cast<double>(dh_with_g[off + 4]), m * gy, tol * g_scale,
                    prefix + " linear momentum rate y");
                expect_near(static_cast<double>(dh_with_g[off + 5]), m * gz, tol * g_scale,
                    prefix + " linear momentum rate z");
            }
            if (a_com != nullptr) {
                const auto& ac = (*a_com)[static_cast<std::size_t>(r)];
                expect_near(static_cast<double>(ac.x), gx, tol * std::max(1.0, std::abs(gx)),
                    prefix + " COM acceleration x");
                expect_near(static_cast<double>(ac.y), gy, tol * std::max(1.0, std::abs(gy)),
                    prefix + " COM acceleration y");
                expect_near(static_cast<double>(ac.z), gz, tol * std::max(1.0, std::abs(gz)),
                    prefix + " COM acceleration z");
            }
        }
    }

    // Verifies impact restitution J_c v+ == -e J_c v, non-vacuous pre-impact contact velocity,
    // strict kinetic energy dissipation T+ < T- - delta (and exact dissipation identity when
    // impulse is provided) for e < 1, and elastic kinetic energy conservation for e == 1.
    template <class T>
    void verify_impact_restitution_and_energy(int batch_size, int nv, int mc, T restitution,
        const std::vector<T>& Jc, const std::vector<T>& v_minus, const std::vector<T>& v_plus,
        const std::vector<T>& T_minus, const std::vector<T>& T_plus, double restitution_tol,
        double elastic_rel_tol, double min_dissipation_ratio, const std::string& label,
        const std::vector<T>* impulse = nullptr)
    {
        const double e = static_cast<double>(restitution);
        const std::size_t jac_stride = static_cast<std::size_t>(nv) * static_cast<std::size_t>(mc);

        for (int r = 0; r < batch_size; ++r) {
            const auto rr = static_cast<std::size_t>(r);
            const std::string prefix = label + " robot " + std::to_string(r);
            const T* Jc_r = Jc.data() + rr * jac_stride;
            const T* vm_r = v_minus.data() + rr * static_cast<std::size_t>(nv);
            const T* vp_r = v_plus.data() + rr * static_cast<std::size_t>(nv);

            const std::vector<double> cv_minus = contact_velocity_slice(Jc_r, vm_r, nv, mc);
            const std::vector<double> cv_plus = contact_velocity_slice(Jc_r, vp_r, nv, mc);

            double cv_norm_sq = 0.0;
            for (int k = 0; k < mc; ++k) {
                cv_norm_sq += cv_minus[static_cast<std::size_t>(k)]
                    * cv_minus[static_cast<std::size_t>(k)];
            }
            const double cv_norm = std::sqrt(cv_norm_sq);
            expect(cv_norm > 1e-3, prefix + ": pre-impact contact velocity must be non-trivial");

            const double cv_bound = restitution_tol * std::max(1.0, cv_norm);
            for (int k = 0; k < mc; ++k) {
                const auto kk = static_cast<std::size_t>(k);
                expect_near(cv_plus[kk], -e * cv_minus[kk], cv_bound,
                    prefix + " restitution J_c v+ = -e J_c v [" + std::to_string(k) + "]");
            }

            const double Tm = static_cast<double>(T_minus[rr]);
            const double Tp = static_cast<double>(T_plus[rr]);
            expect(std::isfinite(Tm) && std::isfinite(Tp), prefix + ": energies must be finite");

            if (e < 1.0) {
                const double delta = min_dissipation_ratio * (1.0 - e * e) * cv_norm_sq;
                expect(Tp < Tm - delta,
                    prefix + ": inelastic impact must strictly dissipate kinetic energy (T-="
                        + std::to_string(Tm) + ", T+=" + std::to_string(Tp)
                        + ", delta=" + std::to_string(delta) + ")");
                if (impulse != nullptr) {
                    const T* imp_r = impulse->data() + rr * static_cast<std::size_t>(mc);
                    double imp_dot_cv = 0.0;
                    for (int k = 0; k < mc; ++k) {
                        imp_dot_cv += static_cast<double>(imp_r[k])
                            * cv_minus[static_cast<std::size_t>(k)];
                    }
                    const double expected_drop = -0.5 * (1.0 - e) * imp_dot_cv;
                    expect(expected_drop > delta,
                        prefix + ": analytical impulse dissipation must exceed delta");
                    expect_near(Tm - Tp, expected_drop, elastic_rel_tol * std::max(1.0, Tm),
                        prefix + ": exact impact energy dissipation");
                }
            } else {
                expect_near(Tp, Tm, elastic_rel_tol * std::max(1.0, Tm),
                    prefix + ": elastic impact conserves kinetic energy");
            }
        }
    }

    // Runs `steps` iterations of `step_and_energy()`, asserting monotonic energy decay (up to
    // `mono_tol`) at every step and strict net dissipation of at least `min_drop` for every robot.
    template <class T, class StepAndEnergyFn>
    std::vector<T> verify_damped_step_decay(int batch_size, int steps,
        const std::vector<T>& start_E, double mono_tol, double min_drop, const std::string& label,
        StepAndEnergyFn&& step_and_energy)
    {
        std::vector<T> prev_E = start_E;
        for (int s = 0; s < steps; ++s) {
            const std::vector<T> E = step_and_energy(s);
            for (int r = 0; r < batch_size; ++r) {
                const auto rr = static_cast<std::size_t>(r);
                const double cur = static_cast<double>(E[rr]);
                const double prev = static_cast<double>(prev_E[rr]);
                expect(std::isfinite(cur), label + " robot " + std::to_string(r) + " non-finite E");
                expect(cur <= prev + mono_tol,
                    label + " robot " + std::to_string(r) + " step " + std::to_string(s)
                        + " energy increased (prev=" + std::to_string(prev)
                        + ", cur=" + std::to_string(cur) + ")");
            }
            prev_E = E;
        }
        for (int r = 0; r < batch_size; ++r) {
            const auto rr = static_cast<std::size_t>(r);
            const double end_val = static_cast<double>(prev_E[rr]);
            const double start_val = static_cast<double>(start_E[rr]);
            expect(end_val < start_val - min_drop,
                label + " robot " + std::to_string(r)
                    + " failed to strictly dissipate energy (start=" + std::to_string(start_val)
                    + ", end=" + std::to_string(end_val) + ")");
        }
        return prev_E;
    }

    // Shifts the world translation coordinates (q[4..6]) of an SE3 floating-base model by `delta`
    // for every robot in a robot-major batch.
    template <class T>
    std::vector<T> shift_floating_base_translation(const articulus::Model<T>& model,
        const std::vector<T>& q, int batch_size, const articulus::Vec3<T>& delta)
    {
        std::vector<T> shifted = q;
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        for (int r = 0; r < batch_size; ++r) {
            const std::size_t off = static_cast<std::size_t>(r) * nq;
            shifted[off + 4] += delta.x;
            shifted[off + 5] += delta.y;
            shifted[off + 6] += delta.z;
        }
        return shifted;
    }

    // Verifies world translation invariance: RNEA, ABA, CRBA, T, and dV/dq are unchanged under a
    // floating-base world translation `delta`, while V shifts by -m g . delta and COM shifts by
    // +delta.
    template <class T>
    void verify_translation_invariance(int batch_size, const articulus::Vec3<T>& g, T total_mass,
        const articulus::Vec3<T>& delta, const std::vector<T>& tau1, const std::vector<T>& tau2,
        const std::vector<T>& a1, const std::vector<T>& a2, const std::vector<T>& M1,
        const std::vector<T>& M2, const std::vector<T>& T1, const std::vector<T>& T2,
        const std::vector<T>& V1, const std::vector<T>& V2, const std::vector<T>& dV1,
        const std::vector<T>& dV2, const std::vector<articulus::Vec3<T>>& com1,
        const std::vector<articulus::Vec3<T>>& com2, double rel_tol, const std::string& label)
    {
        expect_all_near_relative(tau2, tau1, rel_tol, label + " RNEA");
        expect_all_near_relative(a2, a1, rel_tol, label + " ABA");
        expect_all_near_relative(M2, M1, rel_tol, label + " CRBA");
        expect_all_near_relative(T2, T1, rel_tol, label + " kinetic energy");
        expect_all_near_relative(dV2, dV1, rel_tol, label + " potential energy gradient dV/dq");

        const double expected_V_shift = -static_cast<double>(total_mass)
            * (static_cast<double>(g.x) * static_cast<double>(delta.x)
                + static_cast<double>(g.y) * static_cast<double>(delta.y)
                + static_cast<double>(g.z) * static_cast<double>(delta.z));
        for (int r = 0; r < batch_size; ++r) {
            const auto rr = static_cast<std::size_t>(r);
            const double v1 = static_cast<double>(V1[rr]);
            const double v2 = static_cast<double>(V2[rr]);
            const double v_scale
                = std::max(1.0, std::max(std::abs(v1), std::abs(v1 + expected_V_shift)));
            expect_near(v2, v1 + expected_V_shift, rel_tol * v_scale,
                label + " robot " + std::to_string(r) + " potential energy shift");

            const auto& c1 = com1[rr];
            const auto& c2 = com2[rr];
            const double cx = static_cast<double>(c1.x) + static_cast<double>(delta.x);
            const double cy = static_cast<double>(c1.y) + static_cast<double>(delta.y);
            const double cz = static_cast<double>(c1.z) + static_cast<double>(delta.z);
            const double c_scale
                = std::max(1.0, std::max({ std::abs(cx), std::abs(cy), std::abs(cz) }));
            expect_near(static_cast<double>(c2.x), cx, rel_tol * c_scale,
                label + " robot " + std::to_string(r) + " COM shift x");
            expect_near(static_cast<double>(c2.y), cy, rel_tol * c_scale,
                label + " robot " + std::to_string(r) + " COM shift y");
            expect_near(static_cast<double>(c2.z), cz, rel_tol * c_scale,
                label + " robot " + std::to_string(r) + " COM shift z");
        }
    }

    // Packs contact reference poses [w, x, y, z, tx, ty, tz] for Baumgarte stabilization from
    // forward frame kinematics at `q`. Optionally outputs the per-(robot, contact) SE3 poses.
    template <class T>
    std::vector<T> pack_contact_references(const articulus::Model<T>& model,
        const articulus::ContactSet<T>& set, const std::vector<T>& q, int batch_size,
        std::vector<articulus::SE3<T>>* initial_poses = nullptr)
    {
        articulus::Workspace<T> ws(model);
        const auto contacts = set.contacts();
        const std::size_t num_contacts = contacts.size();
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        std::vector<articulus::SE3<T>> frames(static_cast<std::size_t>(model.num_frames()));
        std::vector<T> refs(static_cast<std::size_t>(batch_size) * num_contacts * 7u);
        if (initial_poses != nullptr) {
            initial_poses->resize(static_cast<std::size_t>(batch_size) * num_contacts);
        }
        for (int r = 0; r < batch_size; ++r) {
            const auto rr = static_cast<std::size_t>(r);
            articulus::forward_frame_kinematics(model, ws, q.data() + rr * nq,
                static_cast<articulus::SE3<T>*>(nullptr), frames.data());
            for (std::size_t c = 0; c < num_contacts; ++c) {
                const auto& M = frames[static_cast<std::size_t>(contacts[c].frame)];
                if (initial_poses != nullptr) {
                    (*initial_poses)[rr * num_contacts + c] = M;
                }
                const auto quat = M.rotation.quaternion();
                const std::size_t off = (rr * num_contacts + c) * 7u;
                refs[off + 0] = quat.w;
                refs[off + 1] = quat.x;
                refs[off + 2] = quat.y;
                refs[off + 3] = quat.z;
                refs[off + 4] = M.translation.x;
                refs[off + 5] = M.translation.y;
                refs[off + 6] = M.translation.z;
            }
        }
        return refs;
    }

    // Computes maximum position (and rotation for Wrench contacts) drift across all contacts and
    // robots relative to `initial_poses`.
    template <class T>
    double max_contact_pose_drift(const articulus::Model<T>& model,
        const articulus::ContactSet<T>& set, const std::vector<articulus::SE3<T>>& initial_poses,
        const std::vector<T>& q, int batch_size)
    {
        articulus::Workspace<T> ws(model);
        const auto contacts = set.contacts();
        const std::size_t num_contacts = contacts.size();
        const std::size_t nq = static_cast<std::size_t>(model.nq());
        std::vector<articulus::SE3<T>> frames(static_cast<std::size_t>(model.num_frames()));
        double max_drift = 0.0;
        for (int r = 0; r < batch_size; ++r) {
            const auto rr = static_cast<std::size_t>(r);
            articulus::forward_frame_kinematics(model, ws, q.data() + rr * nq,
                static_cast<articulus::SE3<T>*>(nullptr), frames.data());
            for (std::size_t c = 0; c < num_contacts; ++c) {
                const auto& cur = frames[static_cast<std::size_t>(contacts[c].frame)];
                const auto& ref = initial_poses[rr * num_contacts + c];
                const auto dp = cur.translation - ref.translation;
                const double pos_err
                    = std::sqrt(static_cast<double>(dp.x) * static_cast<double>(dp.x)
                        + static_cast<double>(dp.y) * static_cast<double>(dp.y)
                        + static_cast<double>(dp.z) * static_cast<double>(dp.z));
                max_drift = std::max(max_drift, pos_err);
                if (contacts[c].kind == articulus::ContactKind::Wrench) {
                    const auto w = (ref.rotation.inverse() * cur.rotation).log();
                    const double rot_err
                        = std::sqrt(static_cast<double>(w.x) * static_cast<double>(w.x)
                            + static_cast<double>(w.y) * static_cast<double>(w.y)
                            + static_cast<double>(w.z) * static_cast<double>(w.z));
                    max_drift = std::max(max_drift, rot_err);
                }
            }
        }
        return max_drift;
    }

} // namespace articulus_test::parity
