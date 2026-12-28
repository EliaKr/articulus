#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/detail/constrained_factors.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "../support/constrained_parity.hpp"
#include "../support/contact_parity.hpp"
#include "../support/indefinite_models.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_constrained
{

    using namespace articulus_test::contact_parity;
    using namespace articulus_test::constrained_parity;
    using articulus::ConstraintSettings;

    namespace
    {

        // Every batched function, with the dense derivatives.
        template <class T, int Width>
        Results<T> batched(const articulus::Model<T>& model,
            articulus::simd::Workspace<T, Width>& ws, const Case& c, const ContactInputs<T>& in,
            const std::vector<T>& references)
        {
            namespace simd = articulus::simd;
            const Inputs<T>& b = in.base;
            const int batch = b.batch, nv = b.nv, dim = in.dimension;
            const articulus::ContactSet<T> set(model, c.contacts);
            const ConstraintSettings<T> settings = settings_of<T>(c.baumgarte, c.solver);
            const auto &q = b.q, &v = b.v, &dq = b.dq, &dv = b.dv, &bar = b.y_bar, &tau = in.tau,
                       &dtau = in.dtau, &r_bar = in.r_bar;
            const T* refs = c.baumgarte ? references.data() : nullptr;
            Results<T> out;
            const auto slot = [&](const char* name, int size) -> T* {
                auto& values = out[name];
                values.assign(static_cast<std::size_t>(size) * batch, T(0));
                return values.data();
            };
            const T e = T(0.3);
            {
                simd::constrained_aba(model, ws, set, q.data(), v.data(), tau.data(), settings,
                    slot("a", nv), slot("lambda", dim), refs);
                simd::constrained_aba_jvp(model, ws, set, q.data(), v.data(), tau.data(), dq.data(),
                    dv.data(), dtau.data(), settings, slot("jvp_a", nv), slot("jvp_lambda", dim),
                    slot("jvp_da", nv), slot("jvp_dlambda", dim), refs);
                simd::constrained_aba_vjp(model, ws, set, q.data(), v.data(), tau.data(),
                    bar.data(), r_bar.data(), settings, slot("vjp_a", nv), slot("vjp_lambda", dim),
                    slot("vjp_q", nv), slot("vjp_v", nv), slot("vjp_tau", nv), refs);
                simd::constrained_aba_derivatives(model, ws, set, q.data(), v.data(), tau.data(),
                    settings, slot("d_a", nv), slot("d_lambda", dim), slot("da_dq", nv * nv),
                    slot("da_dv", nv * nv), slot("da_dtau", nv * nv), slot("dl_dq", dim * nv),
                    slot("dl_dv", dim * nv), slot("dl_dtau", dim * nv), refs);
                simd::impulse_dynamics(model, ws, set, q.data(), v.data(), e, settings,
                    slot("v_plus", nv), slot("impulse", dim));
                simd::impulse_dynamics_jvp(model, ws, set, q.data(), v.data(), e, dq.data(),
                    dv.data(), settings, slot("ijvp_v", nv), slot("ijvp_i", dim),
                    slot("ijvp_dv", nv), slot("ijvp_di", dim));
                simd::impulse_dynamics_vjp(model, ws, set, q.data(), v.data(), e, bar.data(),
                    r_bar.data(), settings, slot("ivjp_v", nv), slot("ivjp_i", dim),
                    slot("ivjp_q", nv), slot("ivjp_vbar", nv));
                simd::impulse_dynamics_derivatives(model, ws, set, q.data(), v.data(), e, settings,
                    slot("id_v", nv), slot("id_i", dim), slot("dvp_dq", nv * nv),
                    slot("dvp_dv", nv * nv), slot("di_dq", dim * nv), slot("di_dv", dim * nv));
                simd::delassus(model, ws, set, q.data(), slot("G", dim * dim), T(0.1));
            }
            return out;
        }

        template <class T, int Width>
        void compare(const articulus::Model<T>& model, articulus::simd::Workspace<T, Width>& ws,
            const std::vector<articulus::Model<T>>& models, const Case& c, const std::string& label)
        {
            const articulus::ContactSet<T> set(model, c.contacts);
            const int batch = ws.batch_size();
            const ContactInputs<T> in(model, batch, set.force_dimension(), 71);
            const std::vector<T> references
                = references_of<T>(batch, static_cast<int>(c.contacts.size()), 72);
            const Results<T> expected = oracle(models, c, in, references);
            // The direct solver runs its dense solves on whole packs, whose vectorized/FMA
            // arithmetic differs from the scalar oracle's in the last bits: the Delassus matrices'
            // condition (~4e3..6e3 on the floating/branching states) amplifies that up to ~3e-2 on
            // float dense impulse derivatives (double agrees to < 1e-9).
            const T solve_tolerance
                = c.solver == articulus::ConstraintSolver::Direct ? T(4e-2) : tolerance_of<T>();
            expect_constrained_match(
                expected, batched(model, ws, c, in, references), batch, label, solve_tolerance);
        }

        // Entrywise in double; per-robot normwise in float, matching expect_constrained_match:
        // on ill-conditioned float solves, normwise roundoff/FMA differences look inflated on
        // near-zero entries of a robot's force or cotangent vector.
        template <class T>
        void expect_batch_close(const std::vector<T>& actual, const std::vector<T>& expected,
            int batch, T tolerance, const std::string& prefix)
        {
            expect(actual.size() == expected.size(), prefix + ": size mismatch");
            if constexpr (sizeof(T) == 8) {
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    const T scale = T(1) + (expected[i] < T(0) ? -expected[i] : expected[i]);
                    expect_near(actual[i], expected[i], tolerance * scale,
                        prefix + "[" + std::to_string(i) + "]");
                }
            } else {
                const std::size_t entries = actual.size() / static_cast<std::size_t>(batch);
                for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch); ++robot) {
                    T scale = T(1);
                    for (std::size_t i = 0; i < entries; ++i) {
                        const T reference = expected[robot * entries + i];
                        scale = std::max(scale, T(1) + (reference < T(0) ? -reference : reference));
                    }
                    for (std::size_t i = 0; i < entries; ++i) {
                        const std::size_t index = robot * entries + i;
                        expect_near(actual[index], expected[index], tolerance * scale,
                            prefix + "[" + std::to_string(index) + "]");
                    }
                }
            }
        }

    } // namespace

    // floating: 0 for a fixed base, 1 for a point at the base, 2 for a wrench.
    template <class T, int Width> void test_shared(const articulus::Model<T>& base, int floating)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch);
        const std::vector<articulus::Model<T>> models(batch, model);
        compare(model, ws, models,
            case_of(
                model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false),
            "plain");
        compare(model, ws, models,
            case_of(
                model, floating, ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, true),
            "Baumgarte");
        Case direct = case_of(
            model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, true);
        direct.solver = articulus::ConstraintSolver::Direct;
        compare(model, ws, models, direct, "direct");
    }

    // Redundant contacts: a wrench and a point at the base, both in world axes. The cotangent
    // system needs the force cotangent projected, which both backends do, with both solvers.
    template <class T, int Width> void test_redundant(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch);
        const std::vector<articulus::Model<T>> models(batch, model);
        const int middle = model.frame_index("contact_middle");
        for (const auto solver :
            { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
            const Case c { { { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                               { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
                false, solver };
            compare(model, ws, models, c,
                solver == articulus::ConstraintSolver::Direct ? "redundant direct"
                                                              : "redundant recursive");
        }
    }

    template <class T, int Width> void test_per_robot(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        const auto parameters = per_robot::make_parameters(model, batch);
        articulus::simd::Workspace<T, Width> ws(model, batch);
        ws.upload_inertias(parameters.inertias);
        ws.upload_gravity(parameters.gravity);
        compare(model, ws, parameters.models,
            case_of(model, 0, ReferenceFrame::World, ReferenceFrame::Local, true),
            "per-robot inertia and gravity");
    }

    // With the default settings a pack refines, with adaptive mu, until its last robot has
    // converged: every robot's contacts stop accelerating. The branching batch has a robot at a
    // kinematic singularity of its tip (Delassus condition 3.6e8), which double resolves and
    // float cannot; float runs on the floating hinge (condition about 4e3).
    template <class T, int Width> void test_converged(const articulus::Model<T>& base)
    {
        namespace simd = articulus::simd;
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1, nv = model.nv();
        articulus::simd::Workspace<T, Width> ws(model, batch);
        const Case c
            = case_of(model, 0, ReferenceFrame::LocalWorldAligned, ReferenceFrame::Local, false);
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 73);
        const auto &q = in.base.q, &v = in.base.v, &tau = in.tau;
        std::vector<T> a(static_cast<std::size_t>(nv) * batch),
            lambda(static_cast<std::size_t>(dim) * batch), r(lambda.size());
        const ConstraintSettings<T> settings { };
        const auto result = simd::constrained_aba(
            model, ws, set, q.data(), v.data(), tau.data(), settings, a.data(), lambda.data());
        expect(result.residual < settings.tolerance, "the batch converges");
        simd::contact_acceleration(model, ws, set, q.data(), v.data(), a.data(), r.data());
        for (const T value : r) {
            expect_near(value, T(0), settings.tolerance, "every robot's contacts are at rest");
        }
    }

    // Each direct call first on a workspace no constrained call has used, then again on it: the
    // direct paths reserve their own scratch.
    template <class T, int Width> void test_fresh_direct(const articulus::Model<T>& base)
    {
        namespace simd = articulus::simd;
        using Workspace = articulus::simd::Workspace<T, Width>;
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1, nv = model.nv();
        Case c = case_of(model, 0, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        c.solver = articulus::ConstraintSolver::Direct;
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 75);
        const ConstraintSettings<T> settings = settings_of<T>(false, c.solver);
        const auto &q = in.base.q, &v = in.base.v, &tau = in.tau, &dq = in.base.dq,
                   &dv = in.base.dv, &bar = in.base.y_bar, &r_bar = in.r_bar;
        const std::size_t N = static_cast<std::size_t>(nv) * batch,
                          M = static_cast<std::size_t>(dim) * batch;
        const T e = T(0.3);
        // Every output of a call, one after the other in `out`.
        const auto run = [&](const char* name, auto&& call) {
            std::vector<T> fresh, again;
            Workspace ws(model, batch);
            call(ws, fresh);
            call(ws, again);
            expect(fresh.size() == again.size(), name);
            for (std::size_t i = 0; i < fresh.size(); ++i) {
                expect_near(fresh[i], again[i], T(0), name);
            }
        };
        const auto outputs = [](std::vector<T>& out, std::initializer_list<std::size_t> sizes) {
            std::size_t total = 0;
            for (const std::size_t size : sizes) {
                total += size;
            }
            out.assign(total, T(0));
            return out.data();
        };
        run("constrained_aba", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M });
            simd::constrained_aba(
                model, ws, set, q.data(), v.data(), tau.data(), settings, a, a + N);
        });
        run("constrained_aba_jvp", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M, N, M });
            simd::constrained_aba_jvp(model, ws, set, q.data(), v.data(), tau.data(), dq.data(),
                dv.data(), tau.data(), settings, a, a + N, a + N + M, a + 2 * N + M);
        });
        run("constrained_aba_vjp", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M, N, N, N });
            simd::constrained_aba_vjp(model, ws, set, q.data(), v.data(), tau.data(), bar.data(),
                r_bar.data(), settings, a, a + N, a + N + M, a + 2 * N + M, a + 3 * N + M);
        });
        run("constrained_aba_derivatives", [&](Workspace& ws, std::vector<T>& out) {
            const std::size_t S = N * nv, W = M * nv;
            T* a = outputs(out, { N, M, S, S, S, W, W, W });
            T* d = a + N + M;
            simd::constrained_aba_derivatives(model, ws, set, q.data(), v.data(), tau.data(),
                settings, a, a + N, d, d + S, d + 2 * S, d + 3 * S, d + 3 * S + W,
                d + 3 * S + 2 * W);
        });
        run("impulse_dynamics", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M });
            simd::impulse_dynamics(model, ws, set, q.data(), v.data(), e, settings, a, a + N);
        });
        run("impulse_dynamics_jvp", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M, N, M });
            simd::impulse_dynamics_jvp(model, ws, set, q.data(), v.data(), e, dq.data(), dv.data(),
                settings, a, a + N, a + N + M, a + 2 * N + M);
        });
        run("impulse_dynamics_vjp", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M, N, N });
            simd::impulse_dynamics_vjp(model, ws, set, q.data(), v.data(), e, bar.data(),
                r_bar.data(), settings, a, a + N, a + N + M, a + 2 * N + M);
        });
        run("impulse_dynamics_derivatives", [&](Workspace& ws, std::vector<T>& out) {
            const std::size_t S = N * nv, W = M * nv;
            T* a = outputs(out, { N, M, S, S, W, W });
            T* d = a + N + M;
            simd::impulse_dynamics_derivatives(model, ws, set, q.data(), v.data(), e, settings, a,
                a + N, d, d + S, d + 2 * S, d + 2 * S + W);
        });
        run("delassus", [&](Workspace& ws, std::vector<T>& out) {
            simd::delassus(model, ws, set, q.data(), outputs(out, { M * dim }));
        });
    }

    // Warm start: from each robot's solution there is nothing to refine (double;
    // float may take one refinement for its roundoff), and from a perturbed guess every robot gets
    // the cold solution; the same for the impulses.
    template <class T, int Width> void test_warm_start(const articulus::Model<T>& base)
    {
        namespace simd = articulus::simd;
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1, nv = model.nv();
        articulus::simd::Workspace<T, Width> ws(model, batch);
        const Case c
            = case_of(model, 1, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 76);
        // Two converged solves differ in their forces by about the tolerance over the Delassus
        // matrix's smallest eigenvalue: in float on this model (condition about 4e3) up to 3% of
        // the impulses (measured), while the velocities and accelerations agree to 0.5%.
        const T accuracy = sizeof(T) == 8 ? T(1e-7) : T(5e-2);
        const auto close
            = [&](const std::vector<T>& got, const std::vector<T>& want, const char* what) {
                  expect_all_near_relative(got, want, static_cast<double>(accuracy), what);
              };
        {
            const auto &q = in.base.q, &v = in.base.v, &tau = in.tau, &noise = in.r_bar;
            const auto solve = [&](const ConstraintSettings<T>& settings, T* a, T* lambda) {
                return simd::constrained_aba(
                    model, ws, set, q.data(), v.data(), tau.data(), settings, a, lambda);
            };
            const auto impulses
                = [&](const ConstraintSettings<T>& settings, T* v_plus, T* impulse) {
                      return simd::impulse_dynamics(
                          model, ws, set, q.data(), v.data(), T(0.2), settings, v_plus, impulse);
                  };
            ConstraintSettings<T> cold { }, warm { };
            warm.warm_start = true;
            std::vector<T> a(static_cast<std::size_t>(nv) * batch),
                lambda(static_cast<std::size_t>(dim) * batch), a_warm(a.size());
            solve(cold, a.data(), lambda.data());
            std::vector<T> lambda_warm = lambda;
            const auto again = solve(warm, a_warm.data(), lambda_warm.data());
            if (sizeof(T) == 8) {
                expect(again.iterations == 0, "SIMD warm start from the solution: no refinement");
            }
            close(a_warm, a, "SIMD warm start from the solution: accelerations");
            close(lambda_warm, lambda, "SIMD warm start from the solution: forces");
            for (std::size_t i = 0; i < lambda.size(); ++i) {
                lambda_warm[i] = lambda[i] + T(2) * noise[i];
            }
            const auto perturbed = solve(warm, a_warm.data(), lambda_warm.data());
            expect(perturbed.residual < warm.tolerance, "SIMD perturbed warm start converges");
            close(a_warm, a, "SIMD perturbed warm start: accelerations");
            close(lambda_warm, lambda, "SIMD perturbed warm start: forces");

            std::vector<T> v_plus(a.size()), impulse(lambda.size()), v_plus_warm(a.size());
            impulses(cold, v_plus.data(), impulse.data());
            std::vector<T> impulse_warm = impulse;
            const auto impulse_again = impulses(warm, v_plus_warm.data(), impulse_warm.data());
            if (sizeof(T) == 8) {
                expect(impulse_again.iterations == 0, "SIMD warm impulses: no refinement");
            }
            close(v_plus_warm, v_plus, "SIMD warm impulses: velocities");
            close(impulse_warm, impulse, "SIMD warm impulses: impulses");
        }
    }

    // The kept-factor pair (simd/detail/constrained_factors.hpp) must give constrained_aba()'s a
    // and lambda and constrained_aba_vjp()'s cotangents, with the workspace overwritten by another
    // solve between the two halves. With a fixed mu both run the same refinements; with the
    // default (adaptive) settings the kept factors may be at a lower mu than the reference's
    // backward starts from, and both converge to the same cotangents.
    template <class T, int Width>
    void check_kept_factors(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const Case& c,
        const ConstraintSettings<T>& settings, T tolerance, const std::string& label)
    {
        namespace simd = articulus::simd;
        const int batch = ws.batch_size(), nv = model.nv();
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 91);
        const ContactInputs<T> other(model, batch, dim, 92);
        const auto &q = in.base.q, &v = in.base.v, &tau = in.tau;
        const auto &a_bar = in.dtau, &lambda_bar = in.r_bar;
        const std::size_t n = static_cast<std::size_t>(nv) * batch;
        const std::size_t m = static_cast<std::size_t>(dim) * batch;
        std::vector<T> a(n), lambda(m), q_bar(n), v_bar(n), tau_bar(n);
        simd::constrained_aba_vjp(model, ws, set, q.data(), v.data(), tau.data(), a_bar.data(),
            lambda_bar.data(), settings, a.data(), lambda.data(), q_bar.data(), v_bar.data(),
            tau_bar.data());

        using Kept = simd::detail::ConstrainedFactors<T, Width>;
        std::vector<simd::Pack<T, Width>> storage(Kept::packs(model, ws));
        Kept kept(model, ws, storage.data());
        std::vector<T> a_kept(n), lambda_kept(m), a_other(n), lambda_other(m);
        std::vector<T> q_bar_kept(n), v_bar_kept(n), tau_bar_kept(n);
        simd::detail::constrained_aba_keep_factors(model, ws, set, q.data(), v.data(), tau.data(),
            settings, kept, a_kept.data(), lambda_kept.data(), static_cast<const T*>(nullptr));
        simd::constrained_aba(model, ws, set, other.base.q.data(), other.base.v.data(),
            other.tau.data(), settings, a_other.data(), lambda_other.data());
        simd::detail::constrained_aba_vjp_from_factors(model, ws, set, q.data(), v.data(),
            a_kept.data(), lambda_kept.data(), a_bar.data(), lambda_bar.data(), settings, kept,
            q_bar_kept.data(), v_bar_kept.data(), tau_bar_kept.data(),
            static_cast<const T*>(nullptr));
        const auto close
            = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* name) {
                  expect_batch_close(actual, expected, batch, tolerance, label + " kept " + name);
              };
        close(a_kept, a, "a");
        close(lambda_kept, lambda, "lambda");
        close(q_bar_kept, q_bar, "q_bar");
        close(v_bar_kept, v_bar, "v_bar");
        close(tau_bar_kept, tau_bar, "tau_bar");
    }

    // The kept-factor step pair (constrained_step_keep_factors / constrained_step_vjp_from_factors)
    // against constrained_step_vjp, with applied forces (on the contact set itself), body-local
    // wrenches and every cotangent, the workspace reused in between.
    template <class T, int Width>
    void check_kept_step(const articulus::Model<T>& model, articulus::simd::Workspace<T, Width>& ws,
        const Case& c, const ConstraintSettings<T>& settings, T tolerance, const std::string& label)
    {
        namespace simd = articulus::simd;
        const int batch = ws.batch_size(), nv = model.nv(), nq = model.nq();
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 93);
        const ContactInputs<T> other(model, batch, dim, 94);
        const auto &q = in.base.q, &v = in.base.v, &tau = in.tau;
        const std::size_t n = static_cast<std::size_t>(nv) * batch;
        const std::size_t m = static_cast<std::size_t>(dim) * batch;
        std::vector<T> wrenches(static_cast<std::size_t>(model.num_bodies()) * 6 * batch);
        for (std::size_t i = 0; i < wrenches.size(); ++i) {
            wrenches[i] = T(0.1) * static_cast<T>(static_cast<int>(i % 7) - 3);
        }
        const T dt = T(0.01);
        const auto &q_next_bar = in.base.dq, &v_next_bar = in.base.dv, &lambda_bar = in.r_bar;
        std::vector<T> f_bar(m), f_bar_kept(m);
        articulus::ContactForces<T> applied { &set, in.lambda.data(), nullptr, f_bar.data() };
        std::vector<T> q_next(static_cast<std::size_t>(nq) * batch), v_next(n), lambda(m);
        simd::constrained_step(model, ws, set, q.data(), v.data(), tau.data(), dt, settings,
            q_next.data(), v_next.data(), lambda.data(), static_cast<const T*>(nullptr), &applied,
            wrenches.data());
        std::vector<T> lambda_out(m), q_bar(n), v_bar(n), tau_bar(n);
        simd::constrained_step_vjp(model, ws, set, q.data(), v.data(), tau.data(), dt,
            v_next.data(), q_next_bar.data(), v_next_bar.data(), lambda_bar.data(), settings,
            lambda_out.data(), q_bar.data(), v_bar.data(), tau_bar.data(),
            static_cast<const T*>(nullptr), &applied, wrenches.data());

        using Kept = simd::detail::ConstrainedFactors<T, Width>;
        std::vector<simd::Pack<T, Width>> storage(Kept::packs(model, ws));
        Kept kept(model, ws, storage.data());
        std::vector<T> q_next_kept(q_next.size()), v_next_kept(n), lambda_kept(m), a_kept(n);
        simd::detail::constrained_step_keep_factors(model, ws, set, q.data(), v.data(), tau.data(),
            dt, settings, kept, q_next_kept.data(), v_next_kept.data(), lambda_kept.data(),
            static_cast<const T*>(nullptr), &applied, wrenches.data());
        std::copy_n(ws.step_storage().a.data(), n, a_kept.data());
        std::vector<T> a_other(n), lambda_other(m);
        simd::constrained_aba(model, ws, set, other.base.q.data(), other.base.v.data(),
            other.tau.data(), settings, a_other.data(), lambda_other.data());
        std::vector<T> q_bar_kept(n), v_bar_kept(n), tau_bar_kept(n);
        applied.cotangents = f_bar_kept.data();
        simd::detail::constrained_step_vjp_from_factors(model, ws, set, q.data(), v.data(),
            a_kept.data(), lambda_kept.data(), dt, v_next_kept.data(), q_next_bar.data(),
            v_next_bar.data(), lambda_bar.data(), settings, kept, q_bar_kept.data(),
            v_bar_kept.data(), tau_bar_kept.data(), static_cast<const T*>(nullptr), &applied,
            wrenches.data());
        const auto close = [&](const std::vector<T>& actual, const std::vector<T>& expected,
                               const char* name) {
            expect_batch_close(actual, expected, batch, tolerance, label + " kept step " + name);
        };
        close(q_next_kept, q_next, "q_next");
        close(v_next_kept, v_next, "v_next");
        close(lambda_kept, lambda, "lambda");
        close(q_bar_kept, q_bar, "q_bar");
        close(v_bar_kept, v_bar, "v_bar");
        close(tau_bar_kept, tau_bar, "tau_bar");
        close(f_bar_kept, f_bar, "applied forces' cotangent");
    }

    // The kept-factor impulse pair against impulse_dynamics_vjp, the workspace reused in between.
    template <class T, int Width>
    void check_kept_impulses(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const Case& c,
        const ConstraintSettings<T>& settings, T tolerance, const std::string& label)
    {
        namespace simd = articulus::simd;
        const int batch = ws.batch_size(), nv = model.nv();
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 97);
        const ContactInputs<T> other(model, batch, dim, 98);
        const auto &q = in.base.q, &v = in.base.v;
        const auto &v_plus_bar = in.dtau, &impulse_bar = in.r_bar;
        const T e = T(0.3);
        const std::size_t n = static_cast<std::size_t>(nv) * batch;
        const std::size_t m = static_cast<std::size_t>(dim) * batch;
        std::vector<T> v_plus(n), impulse(m), q_bar(n), v_bar(n);
        simd::impulse_dynamics_vjp(model, ws, set, q.data(), v.data(), e, v_plus_bar.data(),
            impulse_bar.data(), settings, v_plus.data(), impulse.data(), q_bar.data(),
            v_bar.data());

        using Kept = simd::detail::ConstrainedFactors<T, Width>;
        std::vector<simd::Pack<T, Width>> storage(Kept::packs(model, ws));
        Kept kept(model, ws, storage.data());
        std::vector<T> v_plus_kept(n), impulse_kept(m), jump(n), v_other(n), i_other(m);
        std::vector<T> q_bar_kept(n), v_bar_kept(n);
        simd::detail::impulse_dynamics_keep_factors(model, ws, set, q.data(), v.data(), e, settings,
            kept, v_plus_kept.data(), impulse_kept.data(), jump.data());
        simd::impulse_dynamics(model, ws, set, other.base.q.data(), other.base.v.data(), e,
            settings, v_other.data(), i_other.data());
        simd::detail::impulse_dynamics_vjp_from_factors(model, ws, set, q.data(), v.data(),
            jump.data(), impulse_kept.data(), e, v_plus_bar.data(), impulse_bar.data(), settings,
            kept, q_bar_kept.data(), v_bar_kept.data());
        const auto close
            = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* name) {
                  expect_batch_close(
                      actual, expected, batch, tolerance, label + " kept impulses " + name);
              };
        close(v_plus_kept, v_plus, "v_plus");
        close(impulse_kept, impulse, "impulse");
        close(q_bar_kept, q_bar, "q_bar");
        close(v_bar_kept, v_bar, "v_bar");
    }

    template <class T, int Width>
    void test_kept_factors(const articulus::Model<T>& base, int floating)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch, 2);
        const T fixed = sizeof(T) == 8 ? T(1e-9) : T(2e-3);
        const T adaptive = sizeof(T) == 8 ? T(1e-6) : T(2e-2);
        const Case plain = case_of(
            model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        const Case baumgarte = case_of(
            model, floating, ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, true);
        check_kept_factors(model, ws, plain, settings_of<T>(false), fixed, "fixed mu");
        check_kept_factors(model, ws, baumgarte, settings_of<T>(true), fixed, "Baumgarte");
        check_kept_factors(model, ws, plain, ConstraintSettings<T> { }, adaptive, "adaptive mu");
        check_kept_step(model, ws, plain, settings_of<T>(false), fixed, "fixed mu");
        check_kept_step(model, ws, plain, ConstraintSettings<T> { }, adaptive, "adaptive mu");
        check_kept_impulses(model, ws, plain, settings_of<T>(false), fixed, "fixed mu");
        check_kept_impulses(model, ws, plain, ConstraintSettings<T> { }, adaptive, "adaptive mu");
    }

    // Direct solver: kept dense factors (DirectFactors) AND VJP-from-solution against the plain
    // direct VJPs for constrained_aba, constrained_step and impulse_dynamics, with the workspace
    // overwritten in between, kept-storage immutability verified, and a mutation check proving
    // backward actually reads the kept factors.
    template <class T, int Width>
    void check_direct_kept_and_solution(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const Case& c,
        const ConstraintSettings<T>& settings, T tolerance, const std::string& label,
        bool check_mutation = false)
    {
        namespace simd = articulus::simd;
        const int batch = ws.batch_size(), nv = model.nv(), nq = model.nq();
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 101);
        const ContactInputs<T> other(model, batch, dim, 102);
        const auto &q = in.base.q, &v = in.base.v, &tau = in.tau;
        const auto &a_bar = in.dtau, &lambda_bar = in.r_bar;
        const std::size_t n = static_cast<std::size_t>(nv) * batch;
        const std::size_t m = static_cast<std::size_t>(dim) * batch;
        const auto close
            = [&](const std::vector<T>& actual, const std::vector<T>& expected, const char* name) {
                  expect_batch_close(actual, expected, batch, tolerance, label + " direct " + name);
              };

        // 1. constrained_aba
        std::vector<T> a(n), lambda(m), q_bar(n), v_bar(n), tau_bar(n);
        simd::constrained_aba_vjp(model, ws, set, q.data(), v.data(), tau.data(), a_bar.data(),
            lambda_bar.data(), settings, a.data(), lambda.data(), q_bar.data(), v_bar.data(),
            tau_bar.data());

        // 1a. From solution (A1)
        std::vector<T> q_sol(n), v_sol(n), tau_sol(n);
        simd::detail::direct_constrained_aba_vjp_from_solution(model, ws, set, q.data(), v.data(),
            a.data(), lambda.data(), a_bar.data(), lambda_bar.data(), settings, q_sol.data(),
            v_sol.data(), tau_sol.data());
        close(q_sol, q_bar, "sol q_bar");
        close(v_sol, v_bar, "sol v_bar");
        close(tau_sol, tau_bar, "sol tau_bar");

        // 1b. From kept dense factors (A3)
        using DirectKept = simd::detail::DirectFactors<T, Width>;
        std::vector<simd::Pack<T, Width>> storage(DirectKept::packs(model, set, ws));
        DirectKept kept(model, set, ws, storage.data());
        std::vector<T> a_kept(n), lambda_kept(m), a_other(n), lambda_other(m);
        std::vector<T> q_kept(n), v_kept(n), tau_kept(n);
        simd::detail::direct_constrained_aba_keep_factors(model, ws, set, q.data(), v.data(),
            tau.data(), settings, kept, a_kept.data(), lambda_kept.data());
        std::vector<simd::Pack<T, Width>> snapshot = storage;
        simd::constrained_aba(model, ws, set, other.base.q.data(), other.base.v.data(),
            other.tau.data(), settings, a_other.data(), lambda_other.data());
        simd::detail::direct_constrained_aba_vjp_from_factors(model, ws, set, q.data(), v.data(),
            a_kept.data(), lambda_kept.data(), a_bar.data(), lambda_bar.data(), settings, kept,
            q_kept.data(), v_kept.data(), tau_kept.data());
        close(a_kept, a, "kept a");
        close(lambda_kept, lambda, "kept lambda");
        close(q_kept, q_bar, "kept q_bar");
        close(v_kept, v_bar, "kept v_bar");
        close(tau_kept, tau_bar, "kept tau_bar");
        // Kept buffer must remain bit-identical (immutable even under singular/refine paths).
        expect(std::memcmp(
                   storage.data(), snapshot.data(), storage.size() * sizeof(simd::Pack<T, Width>))
                == 0,
            label + " direct kept buffer was mutated by backward");
        if (check_mutation && storage.size() > 1) {
            // Corrupt M_factor entry 1 and confirm backward result changes (proves kept is read).
            storage[1] = simd::Pack<T, Width>(T(1000));
            std::vector<T> q_mut(n), v_mut(n), tau_mut(n);
            simd::detail::direct_constrained_aba_vjp_from_factors(model, ws, set, q.data(),
                v.data(), a_kept.data(), lambda_kept.data(), a_bar.data(), lambda_bar.data(),
                settings, kept, q_mut.data(), v_mut.data(), tau_mut.data());
            T max_delta { };
            for (std::size_t i = 0; i < n; ++i) {
                const T d = tau_mut[i] > tau_kept[i] ? tau_mut[i] - tau_kept[i]
                                                     : tau_kept[i] - tau_mut[i];
                if (d > max_delta) {
                    max_delta = d;
                }
            }
            expect(
                max_delta > T(1e-4), label + " direct kept mutation check did not change output");
        }

        // 2. constrained_step
        const T dt = T(0.01);
        std::vector<T> wrenches(static_cast<std::size_t>(model.num_bodies()) * 6 * batch);
        for (std::size_t i = 0; i < wrenches.size(); ++i) {
            wrenches[i] = T(0.1) * static_cast<T>(static_cast<int>(i % 7) - 3);
        }
        std::vector<T> f_bar(m), f_bar_sol(m), f_bar_kept(m);
        articulus::ContactForces<T> applied { &set, in.lambda.data(), nullptr, f_bar.data() };
        std::vector<T> q_next(static_cast<std::size_t>(nq) * batch), v_next(n), lam_step(m);
        simd::constrained_step(model, ws, set, q.data(), v.data(), tau.data(), dt, settings,
            q_next.data(), v_next.data(), lam_step.data(), static_cast<const T*>(nullptr), &applied,
            wrenches.data());
        std::vector<T> a_step(n);
        std::copy_n(ws.step_storage().a.data(), n, a_step.data());
        std::vector<T> lam_step_out(m), qs_bar(n), vs_bar(n), ts_bar(n);
        simd::constrained_step_vjp(model, ws, set, q.data(), v.data(), tau.data(), dt,
            v_next.data(), in.base.dq.data(), in.base.dv.data(), lambda_bar.data(), settings,
            lam_step_out.data(), qs_bar.data(), vs_bar.data(), ts_bar.data(),
            static_cast<const T*>(nullptr), &applied, wrenches.data());
        // 2a. Step from solution
        std::vector<T> qs_sol(n), vs_sol(n), ts_sol(n);
        applied.cotangents = f_bar_sol.data();
        simd::detail::direct_constrained_step_vjp_from_solution(model, ws, set, q.data(), v.data(),
            a_step.data(), lam_step.data(), dt, v_next.data(), in.base.dq.data(), in.base.dv.data(),
            lambda_bar.data(), settings, qs_sol.data(), vs_sol.data(), ts_sol.data(),
            static_cast<const T*>(nullptr), &applied, wrenches.data());
        close(qs_sol, qs_bar, "step sol q_bar");
        close(vs_sol, vs_bar, "step sol v_bar");
        close(ts_sol, ts_bar, "step sol tau_bar");
        close(f_bar_sol, f_bar, "step sol f_bar");
        // 2b. Step from kept dense factors
        std::vector<T> qn_k(q_next.size()), vn_k(n), lam_k(m), ak_step(n);
        applied.cotangents = nullptr;
        simd::detail::direct_constrained_step_keep_factors(model, ws, set, q.data(), v.data(),
            tau.data(), dt, settings, kept, qn_k.data(), vn_k.data(), lam_k.data(),
            static_cast<const T*>(nullptr), &applied, wrenches.data());
        std::copy_n(ws.step_storage().a.data(), n, ak_step.data());
        simd::constrained_aba(model, ws, set, other.base.q.data(), other.base.v.data(),
            other.tau.data(), settings, a_other.data(), lambda_other.data());
        std::vector<T> qs_kept(n), vs_kept(n), ts_kept(n);
        applied.cotangents = f_bar_kept.data();
        simd::detail::direct_constrained_step_vjp_from_factors(model, ws, set, q.data(), v.data(),
            ak_step.data(), lam_k.data(), dt, vn_k.data(), in.base.dq.data(), in.base.dv.data(),
            lambda_bar.data(), settings, kept, qs_kept.data(), vs_kept.data(), ts_kept.data(),
            static_cast<const T*>(nullptr), &applied, wrenches.data());
        close(qn_k, q_next, "step kept q_next");
        close(vn_k, v_next, "step kept v_next");
        close(lam_k, lam_step, "step kept lambda");
        close(qs_kept, qs_bar, "step kept q_bar");
        close(vs_kept, vs_bar, "step kept v_bar");
        close(ts_kept, ts_bar, "step kept tau_bar");
        close(f_bar_kept, f_bar, "step kept f_bar");

        // 3. impulse_dynamics
        const T e = T(0.3);
        std::vector<T> vp(n), imp(m), qi_bar(n), vi_bar(n);
        simd::impulse_dynamics_vjp(model, ws, set, q.data(), v.data(), e, a_bar.data(),
            lambda_bar.data(), settings, vp.data(), imp.data(), qi_bar.data(), vi_bar.data());
        // 3a. Impulses from solution
        std::vector<T> qi_sol(n), vi_sol(n);
        simd::detail::direct_impulse_dynamics_vjp_from_solution(model, ws, set, q.data(), v.data(),
            vp.data(), imp.data(), e, a_bar.data(), lambda_bar.data(), settings, qi_sol.data(),
            vi_sol.data());
        close(qi_sol, qi_bar, "impulse sol q_bar");
        close(vi_sol, vi_bar, "impulse sol v_bar");
        // 3b. Impulses from kept dense factors
        std::vector<T> vp_k(n), imp_k(m), jump_k(n), qi_k(n), vi_k(n);
        simd::detail::direct_impulse_dynamics_keep_factors(model, ws, set, q.data(), v.data(), e,
            settings, kept, vp_k.data(), imp_k.data(), jump_k.data());
        simd::impulse_dynamics(model, ws, set, other.base.q.data(), other.base.v.data(), e,
            settings, a_other.data(), lambda_other.data());
        simd::detail::direct_impulse_dynamics_vjp_from_factors(model, ws, set, q.data(), v.data(),
            jump_k.data(), imp_k.data(), e, a_bar.data(), lambda_bar.data(), settings, kept,
            qi_k.data(), vi_k.data());
        close(vp_k, vp, "impulse kept v_plus");
        close(imp_k, imp, "impulse kept impulse");
        close(qi_k, qi_bar, "impulse kept q_bar");
        close(vi_k, vi_bar, "impulse kept v_bar");
    }

    template <class T, int Width>
    void test_direct_kept_factors(const articulus::Model<T>& base, int floating)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch, 2);
        const T tol = sizeof(T) == 8 ? T(1e-11) : T(2e-4);
        const Case plain = case_of(
            model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        const Case baumgarte = case_of(
            model, floating, ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, true);
        ConstraintSettings<T> direct_default { };
        direct_default.solver = articulus::ConstraintSolver::Direct;
        const ConstraintSettings<T> direct_fixed
            = settings_of<T>(false, articulus::ConstraintSolver::Direct);
        const ConstraintSettings<T> direct_baumgarte
            = settings_of<T>(true, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(model, ws, plain, direct_default, tol, "default", true);
        check_direct_kept_and_solution(model, ws, plain, direct_fixed, tol, "fixed");
        check_direct_kept_and_solution(model, ws, baumgarte, direct_baumgarte, tol, "Baumgarte");
    }

    template <class T, int Width>
    void test_direct_kept_factors_redundant(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch, 2);
        const int middle = model.frame_index("contact_middle");
        const Case c { { { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                           { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
            false };
        const T tol = sizeof(T) == 8 ? T(1e-9) : T(5e-3);
        const ConstraintSettings<T> refine_s
            = settings_of<T>(false, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(model, ws, c, refine_s, tol, "redundant refine");
        ConstraintSettings<T> pseudo_s { };
        pseudo_s.solver = articulus::ConstraintSolver::Direct;
        pseudo_s.mu = T(0);
        check_direct_kept_and_solution(model, ws, c, pseudo_s, tol, "redundant pseudo");
    }

    template <class T, int Width>
    void test_direct_kept_factors_per_robot(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        const auto parameters = per_robot::make_parameters(model, batch);
        articulus::simd::Workspace<T, Width> ws(model, batch, 2);
        ws.upload_inertias(parameters.inertias);
        ws.upload_gravity(parameters.gravity);
        const ConstraintSettings<T> s = settings_of<T>(true, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(model, ws,
            case_of(model, 0, ReferenceFrame::World, ReferenceFrame::Local, true), s,
            sizeof(T) == 8 ? T(1e-11) : T(2e-4), "per-robot");
    }

    template <class T, int Width> void test_kept_factors_redundant(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch);
        const int middle = model.frame_index("contact_middle");
        const Case c { { { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                           { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
            false };
        check_kept_factors(
            model, ws, c, settings_of<T>(false), sizeof(T) == 8 ? T(1e-8) : T(5e-3), "redundant");
        check_kept_impulses(
            model, ws, c, settings_of<T>(false), sizeof(T) == 8 ? T(1e-8) : T(5e-3), "redundant");
    }

    template <class T, int Width> void test_kept_factors_per_robot(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        const auto parameters = per_robot::make_parameters(model, batch);
        articulus::simd::Workspace<T, Width> ws(model, batch);
        ws.upload_inertias(parameters.inertias);
        ws.upload_gravity(parameters.gravity);
        check_kept_factors(model, ws,
            case_of(model, 0, ReferenceFrame::World, ReferenceFrame::Local, true),
            settings_of<T>(true), sizeof(T) == 8 ? T(1e-9) : T(2e-3), "per-robot");
    }

    // Moving-range redundant contacts (2-DoF arm with LWA point on link0 and World wrench on
    // link1): exercises both (dP_f) lambda_f* and -(dQ^T) lambda* across all SIMD solvers, dense
    // derivatives, kept-factor VJPs, and direct-from-solution VJPs against the scalar oracle.
    template <class T, int Width> void test_redundant_moving_range()
    {
        articulus::Model<double> dmodel;
        dmodel.add_root();
        const articulus::SpatialInertia<double> inertia { 1.2, { 0.4, 0.05, -0.02 },
            articulus::Mat3<double>::identity() * 0.15 };
        const int link0 = dmodel.add_body("link0", 0,
            articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
            articulus::SE3<double>::identity(), inertia);
        const int link1 = dmodel.add_body("link1", link0,
            articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.3, 0.05, 0.0 } },
            inertia);
        dmodel.add_frame("tip0", link0,
            articulus::SE3<double> {
                articulus::SO3<double>::exp({ 0.1, -0.2, 0.3 }), { 0.25, -0.05, 0.08 } });
        dmodel.add_frame("tip1", link1,
            articulus::SE3<double> {
                articulus::SO3<double>::exp({ -0.2, 0.15, -0.1 }), { 0.25, 0.1, -0.05 } });
        const articulus::Model<T> model = dmodel.template cast<T>();
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch, 2);
        const std::vector<articulus::Model<T>> models(batch, model);
        const int tip0 = model.frame_index("tip0"), tip1 = model.frame_index("tip1");
        const std::vector<articulus::Contact> contacts {
            { tip0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
            { tip1, ContactKind::Wrench, ReferenceFrame::World },
        };
        const articulus::ContactSet<T> set(model, contacts);
        const std::vector<T> references
            = references_of<T>(batch, static_cast<int>(contacts.size()), 72);
        // On a 2-DoF arm with 9 contact rows, v = 0 makes constrained_aba consistent while nonzero
        // tau + gravity produce nonzero multipliers; impulses are consistent for any v.
        ContactInputs<T> consistent(model, batch, set.force_dimension(), 71);
        std::fill(consistent.base.v.begin(), consistent.base.v.end(), T(0));
        const ContactInputs<T> moving(model, batch, set.force_dimension(), 71);
        for (const auto solver :
            { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
            // settings_of<float> forces 200 iterations with tolerance = 0 for Recursive, which
            // amplifies float null-space roundoff by 200 * eps / mu on a 7-D null space; cover
            // float Recursive below with its default tolerance instead.
            if (sizeof(T) < 8 && solver == articulus::ConstraintSolver::Recursive) {
                continue;
            }
            const Case c { contacts, false, solver };
            const std::string tag = solver == articulus::ConstraintSolver::Direct
                ? "moving redundant direct"
                : "moving redundant recursive";
            const T solve_tol = sizeof(T) == 8
                ? (solver == articulus::ConstraintSolver::Direct ? T(1e-2) : tolerance_of<T>())
                : T(2e-2);
            expect_constrained_match(oracle(models, c, consistent, references),
                batched(model, ws, c, consistent, references), batch, tag + " (v=0)", solve_tol);
            // Also verify impulse_dynamics_{jvp,vjp,derivatives} at full nonzero velocity.
            const auto exp_imp = oracle(models, c, moving, references, true);
            const auto got_imp = batched(model, ws, c, moving, references);
            Results<T> exp_sub, got_sub;
            for (const char* key :
                { "v_plus", "impulse", "ijvp_v", "ijvp_i", "ijvp_dv", "ijvp_di", "ivjp_v", "ivjp_i",
                    "ivjp_q", "ivjp_vbar", "id_v", "id_i", "dvp_dq", "dvp_dv", "di_dq", "di_dv" }) {
                exp_sub[key] = exp_imp.at(key);
                got_sub[key] = got_imp.at(key);
            }
            expect_constrained_match(exp_sub, got_sub, batch, tag + " impulses", solve_tol);
        }
        const Case c { contacts, false };
        const T tol = sizeof(T) == 8 ? T(1e-8) : T(5e-3);
        const ConstraintSettings<T> rec_s
            = sizeof(T) == 8 ? settings_of<T>(false) : ConstraintSettings<T> { };
        check_kept_impulses(model, ws, c, rec_s, tol, "moving redundant");
        // Kept-factor and direct-from-solution dynamics VJPs on a consistent moving-range model:
        // two Wrench contacts on the same 6-DoF floating body (Local + World) stay consistent for
        // arbitrary nonzero v while Q(q) rotates and translates in 6D.
        const articulus::Model<T> fmodel
            = with_contact_frames(models::floating_hinge<double>().template cast<T>());
        articulus::simd::Workspace<T, Width> fws(fmodel, batch, 2);
        const int middle = fmodel.frame_index("contact_middle");
        const Case fc { { { middle, ContactKind::Wrench, ReferenceFrame::Local },
                            { middle, ContactKind::Wrench, ReferenceFrame::World } },
            false };
        check_kept_factors(fmodel, fws, fc, rec_s, tol, "moving redundant");
        const ConstraintSettings<T> refine_s
            = settings_of<T>(false, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(fmodel, fws, fc, refine_s, tol, "moving redundant refine");
        ConstraintSettings<T> pseudo_s { };
        pseudo_s.solver = articulus::ConstraintSolver::Direct;
        pseudo_s.mu = T(0);
        check_direct_kept_and_solution(fmodel, fws, fc, pseudo_s, tol, "moving redundant pseudo");
    }

    // Lanes whose joint-space inertia is not positive definite (with validation) come out NaN in
    // every output: the coordinates (a, v_plus) and the contact forces (lambda, impulses).
    template <class T, int Width> void test_indefinite_inertia_is_poisoned()
    {
        namespace simd = articulus::simd;
        const articulus::Model<T> model = indefinite::indefinite_contact_model<T>();
        const articulus::ContactSet<T> set(model, indefinite::indefinite_contacts());
        const int batch = Width + 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
        articulus::BatchState<T> state(model, batch);
        simd::Workspace<T, Width> ws(model, batch, 1);
        std::vector<T> a(nv * batch, T(555)), lambda(dim * batch, T(555));
        simd::constrained_aba(model, ws, set, state.q.data(), state.v.data(), state.tau.data(),
            ConstraintSettings<T> { }, a.data(), lambda.data());
        std::vector<T> v_plus(nv * batch, T(555)), impulse(dim * batch, T(555));
        simd::impulse_dynamics(model, ws, set, state.q.data(), state.v.data(), T(0),
            ConstraintSettings<T> { }, v_plus.data(), impulse.data());
        for (const auto& [name, values] : { std::pair { "a", &a }, std::pair { "lambda", &lambda },
                 std::pair { "v_plus", &v_plus }, std::pair { "impulse", &impulse } }) {
            for (const T value : *values) {
                expect(std::isnan(value),
                    std::string("SIMD ") + name + " of an indefinite inertia is not NaN");
            }
        }
    }

    template <class T, int Width> void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back({ "indefinite_inertia_is_poisoned" + suffix,
            [] { test_indefinite_inertia_is_poisoned<T, Width>(); } });
        cases.push_back({ "warm_start" + suffix, [] {
                             test_warm_start<T, Width>(
                                 models::floating_hinge<double>().template cast<T>());
                         } });
        cases.push_back({ "fresh_direct" + suffix, [] {
                             test_fresh_direct<T, Width>(
                                 models::branching_tree<double>().template cast<T>());
                         } });
        cases.push_back({ "converged" + suffix, [] {
                             test_converged<T, Width>(sizeof(T) == 8
                                     ? models::branching_tree<double>().template cast<T>()
                                     : models::floating_hinge<double>().template cast<T>());
                         } });
        cases.push_back({ "branching" + suffix, [] {
                             test_shared<T, Width>(
                                 models::branching_tree<double>().template cast<T>(), 0);
                         } });
        cases.push_back({ "floating" + suffix, [] {
                             test_shared<T, Width>(
                                 models::floating_hinge<double>().template cast<T>(), 1);
                         } });
        cases.push_back({ "mimic" + suffix, [] {
                             test_shared<T, Width>(
                                 simd_mimic::make_model<double>().template cast<T>(), 0);
                         } });
        cases.push_back({ "mimic_floating" + suffix, [] {
                             test_shared<T, Width>(
                                 simd_mimic::make_model<double>(true).template cast<T>(), 2);
                         } });
        cases.push_back({ "redundant" + suffix, [] {
                             test_redundant<T, Width>(
                                 models::floating_hinge<double>().template cast<T>());
                         } });
        cases.push_back(
            { "redundant_moving_range" + suffix, [] { test_redundant_moving_range<T, Width>(); } });
        cases.push_back({ "per_robot" + suffix, [] {
                             test_per_robot<T, Width>(
                                 models::branching_tree<double>().template cast<T>());
                         } });
        cases.push_back({ "kept_factors_branching" + suffix, [] {
                             test_kept_factors<T, Width>(
                                 models::branching_tree<double>().template cast<T>(), 0);
                         } });
        cases.push_back({ "kept_factors_floating" + suffix, [] {
                             test_kept_factors<T, Width>(
                                 models::floating_hinge<double>().template cast<T>(), 1);
                         } });
        cases.push_back({ "kept_factors_mimic" + suffix, [] {
                             test_kept_factors<T, Width>(
                                 simd_mimic::make_model<double>().template cast<T>(), 0);
                         } });
        cases.push_back({ "kept_factors_mimic_floating" + suffix, [] {
                             test_kept_factors<T, Width>(
                                 simd_mimic::make_model<double>(true).template cast<T>(), 2);
                         } });
        cases.push_back({ "kept_factors_redundant" + suffix, [] {
                             test_kept_factors_redundant<T, Width>(
                                 models::floating_hinge<double>().template cast<T>());
                         } });
        cases.push_back({ "kept_factors_per_robot" + suffix, [] {
                             test_kept_factors_per_robot<T, Width>(
                                 models::branching_tree<double>().template cast<T>());
                         } });
        cases.push_back({ "direct_kept_branching" + suffix, [] {
                             test_direct_kept_factors<T, Width>(
                                 models::branching_tree<double>().template cast<T>(), 0);
                         } });
        cases.push_back({ "direct_kept_floating" + suffix, [] {
                             test_direct_kept_factors<T, Width>(
                                 models::floating_hinge<double>().template cast<T>(), 1);
                         } });
        cases.push_back({ "direct_kept_mimic" + suffix, [] {
                             test_direct_kept_factors<T, Width>(
                                 simd_mimic::make_model<double>().template cast<T>(), 0);
                         } });
        cases.push_back({ "direct_kept_mimic_floating" + suffix, [] {
                             test_direct_kept_factors<T, Width>(
                                 simd_mimic::make_model<double>(true).template cast<T>(), 2);
                         } });
        cases.push_back({ "direct_kept_redundant" + suffix, [] {
                             test_direct_kept_factors_redundant<T, Width>(
                                 models::floating_hinge<double>().template cast<T>());
                         } });
        cases.push_back({ "direct_kept_per_robot" + suffix, [] {
                             test_direct_kept_factors_per_robot<T, Width>(
                                 models::branching_tree<double>().template cast<T>());
                         } });
    }

    TestCases cases()
    {
        TestCases all;
        add_cases<double, 4>(all, "<double>");
        add_cases<float, 8>(all, "<float>");
        return all;
    }

} // namespace articulus_test::simd_constrained
