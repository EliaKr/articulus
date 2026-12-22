#pragma once

// The oracle of the batched constrained-dynamics tests: every constrained function of every robot
// from the scalar routines, each robot on a model of its own, robot-major as in contact_parity.hpp,
// the settings and references the backends run with, and the comparison with its tolerances.

#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "contact_parity.hpp"

namespace articulus_test::constrained_parity
{

    using namespace articulus_test::contact_parity;
    using articulus::ConstraintSettings;

    // Every robot runs the same number of refinements with the same mu, so the packs and the
    // scalar oracle see the same arithmetic (with a tolerance a pack would refine until its
    // last robot has converged, and a pack shares one adaptive mu). On these states the
    // Delassus matrices have condition numbers in the thousands, so float needs many
    // refinements to reach its solution.
    template <class T>
    ConstraintSettings<T> settings_of(
        bool baumgarte, articulus::ConstraintSolver solver = articulus::ConstraintSolver::Recursive)
    {
        ConstraintSettings<T> settings { };
        settings.solver = solver;
        settings.mu = T(1e-3);
        settings.mu_min = settings.mu;
        settings.tolerance = T(0);
        settings.max_iterations = sizeof(T) < 8 ? 200 : 25;
        if (solver == articulus::ConstraintSolver::Direct) {
            // The direct solver refines only singular Delassus matrices, on their residual:
            // a fixed count would grow the roundoff in their null space.
            settings.tolerance = ConstraintSettings<T> { }.tolerance;
        }
        if (baumgarte) {
            settings.Kp = T(3);
            settings.Kd = T(1.5);
        }
        return settings;
    }

    // Robot-major references: a unit quaternion and a position per contact.
    template <class T> std::vector<T> references_of(int batch, int contacts, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> values(static_cast<std::size_t>(batch) * contacts * 7);
        for (std::size_t base = 0; base < values.size(); base += 7) {
            double quaternion[4], norm = 0.0;
            for (double& value : quaternion) {
                value = uniform(rng);
                norm += value * value;
            }
            for (int k = 0; k < 4; ++k) {
                values[base + k] = static_cast<T>(quaternion[k] / std::sqrt(norm));
            }
            for (int k = 4; k < 7; ++k) {
                values[base + k] = static_cast<T>(0.3 * uniform(rng));
            }
        }
        return values;
    }

    struct Case
    {
        std::vector<articulus::Contact> contacts;
        bool baumgarte;
        articulus::ConstraintSolver solver { articulus::ConstraintSolver::Recursive };
    };

    template <class T>
    Results<T> oracle(const std::vector<articulus::Model<T>>& models, const Case& c,
        const ContactInputs<T>& in, const std::vector<T>& references, bool impulses_only = false)
    {
        const Inputs<T>& b = in.base;
        const std::size_t nq = static_cast<std::size_t>(b.nq), nv = static_cast<std::size_t>(b.nv);
        const std::size_t dim = static_cast<std::size_t>(in.dimension);
        const std::size_t count = c.contacts.size();
        const ConstraintSettings<T> settings = settings_of<T>(c.baumgarte, c.solver);
        Results<T> out;
        const auto slot = [&](const char* name, std::size_t entries, int robot) -> T* {
            auto& values = out[name];
            values.resize(entries * b.batch);
            return values.data() + static_cast<std::size_t>(robot) * entries;
        };
        const T e = T(0.3);
        for (int r = 0; r < b.batch; ++r) {
            const std::size_t robot = static_cast<std::size_t>(r);
            const articulus::Model<T>& model = models[robot];
            const articulus::ContactSet<T> set(model, c.contacts);
            articulus::Workspace<T> ws(model);
            articulus::JvpWorkspace<T> jvp(model);
            articulus::VjpWorkspace<T> vjp(model);
            articulus::DerivativeWorkspace<T> derivatives(model);
            const T* q = b.q.data() + robot * nq;
            const T* v = b.v.data() + robot * nv;
            const T* dq = b.dq.data() + robot * nv;
            const T* dv = b.dv.data() + robot * nv;
            const T* bar = b.y_bar.data() + robot * nv;
            const T* tau = in.tau.data() + robot * nv;
            const T* dtau = in.dtau.data() + robot * nv;
            const T* r_bar = in.r_bar.data() + robot * dim;
            const T* refs = c.baumgarte ? references.data() + robot * count * 7 : nullptr;
            if (!impulses_only) {
                articulus::constrained_aba(model, ws, set, q, v, tau, settings, slot("a", nv, r),
                    slot("lambda", dim, r), refs);
                articulus::constrained_aba_jvp(model, ws, jvp, set, q, v, tau, dq, dv, dtau,
                    settings, slot("jvp_a", nv, r), slot("jvp_lambda", dim, r),
                    slot("jvp_da", nv, r), slot("jvp_dlambda", dim, r), refs);
                articulus::constrained_aba_vjp(model, ws, vjp, set, q, v, tau, bar, r_bar, settings,
                    slot("vjp_a", nv, r), slot("vjp_lambda", dim, r), slot("vjp_q", nv, r),
                    slot("vjp_v", nv, r), slot("vjp_tau", nv, r), refs);
                articulus::constrained_aba_derivatives(model, ws, derivatives, jvp, set, q, v, tau,
                    settings, slot("d_a", nv, r), slot("d_lambda", dim, r),
                    slot("da_dq", nv * nv, r), slot("da_dv", nv * nv, r),
                    slot("da_dtau", nv * nv, r), slot("dl_dq", dim * nv, r),
                    slot("dl_dv", dim * nv, r), slot("dl_dtau", dim * nv, r), refs);
            }
            articulus::impulse_dynamics(
                model, ws, set, q, v, e, settings, slot("v_plus", nv, r), slot("impulse", dim, r));
            articulus::impulse_dynamics_jvp(model, ws, jvp, set, q, v, e, dq, dv, settings,
                slot("ijvp_v", nv, r), slot("ijvp_i", dim, r), slot("ijvp_dv", nv, r),
                slot("ijvp_di", dim, r));
            articulus::impulse_dynamics_vjp(model, ws, vjp, set, q, v, e, bar, r_bar, settings,
                slot("ivjp_v", nv, r), slot("ivjp_i", dim, r), slot("ivjp_q", nv, r),
                slot("ivjp_vbar", nv, r));
            articulus::impulse_dynamics_derivatives(model, ws, derivatives, jvp, set, q, v, e,
                settings, slot("id_v", nv, r), slot("id_i", dim, r), slot("dvp_dq", nv * nv, r),
                slot("dvp_dv", nv * nv, r), slot("di_dq", dim * nv, r), slot("di_dv", dim * nv, r));
            articulus::delassus(model, ws, set, q, slot("G", dim * dim, r), T(0.1));
        }
        return out;
    }

    // As expect_results_match in double. In float the errors of the solves are normwise, so
    // each robot's output is compared relative to its largest entry. On these states the
    // Delassus matrices have condition numbers of 3e3 to 5e3, and against a converged double
    // reference both float backends are off by up to 2e-2 in the forces and 4e-2 in the dense
    // derivatives; they agree with each other to 5e-4 and 8e-3.
    template <class T>
    void expect_constrained_match(const Results<T>& expected, const Results<T>& actual, int batch,
        const std::string& label, T float_solve_tolerance = tolerance_of<T>())
    {
        if constexpr (sizeof(T) == 8) {
            // The dense derivatives go through the inverse of the Delassus matrix, which
            // multiplies the last-bit differences of the two backends' M^-1, J_c and RNEA
            // derivatives by its condition number (4e3 on the floating states): they agree to
            // 3e-10 there.
            for (const auto& [name, values] : actual) {
                const auto found = expected.find(name);
                expect(found != expected.end(), label + ": unknown result " + name);
                const bool dense = name.rfind("da_", 0) == 0 || name.rfind("dl_", 0) == 0
                    || name.rfind("dvp_", 0) == 0 || name.rfind("di_", 0) == 0;
                const T tolerance = dense ? T(1e-9) : tolerance_of<T>();
                for (std::size_t i = 0; i < values.size(); ++i) {
                    const T reference = found->second[i];
                    const T scale = T(1) + (reference < T(0) ? -reference : reference);
                    expect_near(values[i], reference, tolerance * scale,
                        label + " " + name + "[" + std::to_string(i) + "]");
                }
            }
        } else {
            for (const auto& [name, values] : actual) {
                const auto found = expected.find(name);
                expect(found != expected.end(), label + ": unknown result " + name);
                expect(found->second.size() == values.size(), label + ": size of " + name);
                const bool dense = name.rfind("da_", 0) == 0 || name.rfind("dl_", 0) == 0
                    || name.rfind("dvp_", 0) == 0 || name.rfind("di_", 0) == 0;
                const T tolerance = dense ? std::max(T(2e-2), float_solve_tolerance)
                                          : float_solve_tolerance;
                const std::size_t entries = values.size() / static_cast<std::size_t>(batch);
                for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch); ++robot) {
                    T scale = T(1);
                    for (std::size_t i = 0; i < entries; ++i) {
                        const T reference = found->second[robot * entries + i];
                        scale = std::max(scale, T(1) + (reference < T(0) ? -reference : reference));
                    }
                    for (std::size_t i = 0; i < entries; ++i) {
                        const std::size_t index = robot * entries + i;
                        expect_near(values[index], found->second[index], tolerance * scale,
                            label + " " + name + "[" + std::to_string(index) + "]");
                    }
                }
            }
        }
    }

    // Contacts the model can hold: a point at the tip, and on a floating model a point or a
    // wrench at the base.
    template <class T>
    Case case_of(const articulus::Model<T>& model, int floating, articulus::ReferenceFrame tip,
        articulus::ReferenceFrame base, bool baumgarte)
    {
        Case c { { { model.frame_index("contact_tip"), ContactKind::Point, tip } }, baumgarte };
        if (floating > 0) {
            c.contacts.push_back({ model.frame_index("contact_middle"),
                floating == 2 ? ContactKind::Wrench : ContactKind::Point, base });
        }
        return c;
    }

} // namespace articulus_test::constrained_parity
