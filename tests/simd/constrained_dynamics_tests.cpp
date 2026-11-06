#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "../support/constrained_parity.hpp"
#include "../support/contact_parity.hpp"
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

        // The coordinate-major API (with the dense derivatives), or the robot-major one, returned
        // robot-major.
        template <class T, int Width>
        Results<T> batched(const articulus::Model<T>& model,
            articulus::simd::Workspace<T, Width>& ws, const Case& c, const ContactInputs<T>& in,
            const std::vector<T>& references, bool robot_major)
        {
            namespace simd = articulus::simd;
            namespace major = articulus::simd::robot_major;
            const Inputs<T>& b = in.base;
            const int batch = b.batch, nv = b.nv, dim = in.dimension;
            const int count = static_cast<int>(c.contacts.size());
            const articulus::ContactSet<T> set(model, c.contacts);
            const ConstraintSettings<T> settings = settings_of<T>(c.baumgarte, c.solver);
            const auto layout = [&](const std::vector<T>& values, int entries) {
                return robot_major ? values : to_coordinate_major(values, entries, batch);
            };
            const auto q = layout(b.q, b.nq), v = layout(b.v, nv), dq = layout(b.dq, nv),
                       dv = layout(b.dv, nv), bar = layout(b.y_bar, nv), tau = layout(in.tau, nv),
                       dtau = layout(in.dtau, nv), r_bar = layout(in.r_bar, dim),
                       refs_values = layout(references, count * 7);
            const T* refs = c.baumgarte ? refs_values.data() : nullptr;
            Results<T> raw;
            std::map<std::string, int> entries;
            const auto slot = [&](const char* name, int size) -> T* {
                entries[name] = size;
                auto& values = raw[name];
                values.assign(static_cast<std::size_t>(size) * batch, T(0));
                return values.data();
            };
            const T e = T(0.3);
            if (robot_major) {
                major::constrained_aba(model, ws, set, q.data(), v.data(), tau.data(), settings,
                    slot("a", nv), slot("lambda", dim), refs);
                major::constrained_aba_jvp(model, ws, set, q.data(), v.data(), tau.data(),
                    dq.data(), dv.data(), dtau.data(), settings, slot("jvp_a", nv),
                    slot("jvp_lambda", dim), slot("jvp_da", nv), slot("jvp_dlambda", dim), refs);
                major::constrained_aba_vjp(model, ws, set, q.data(), v.data(), tau.data(),
                    bar.data(), r_bar.data(), settings, slot("vjp_a", nv), slot("vjp_lambda", dim),
                    slot("vjp_q", nv), slot("vjp_v", nv), slot("vjp_tau", nv), refs);
                major::impulse_dynamics(model, ws, set, q.data(), v.data(), e, settings,
                    slot("v_plus", nv), slot("impulse", dim));
                major::impulse_dynamics_jvp(model, ws, set, q.data(), v.data(), e, dq.data(),
                    dv.data(), settings, slot("ijvp_v", nv), slot("ijvp_i", dim),
                    slot("ijvp_dv", nv), slot("ijvp_di", dim));
                major::impulse_dynamics_vjp(model, ws, set, q.data(), v.data(), e, bar.data(),
                    r_bar.data(), settings, slot("ivjp_v", nv), slot("ivjp_i", dim),
                    slot("ivjp_q", nv), slot("ivjp_vbar", nv));
            } else {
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
            Results<T> out;
            for (const auto& [name, values] : raw) {
                out[name] = robot_major ? values : to_robot_major(values, entries[name], batch);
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
            // The direct solver runs its dense solves on whole packs, whose vectorized arithmetic
            // differs from the scalar oracle's in the last bits: the Delassus matrices' condition
            // (4e3 on the floating states) takes that to 2.5e-4 of the float solution and to
            // 4.3e-3 of the impulses' velocity tangent (measured).
            const T solve_tolerance
                = c.solver == articulus::ConstraintSolver::Direct ? T(1e-2) : tolerance_of<T>();
            expect_constrained_match(expected, batched(model, ws, c, in, references, false), batch,
                label + " coordinate", solve_tolerance);
            expect_constrained_match(expected, batched(model, ws, c, in, references, true), batch,
                label + " robot-major", solve_tolerance);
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
        const auto q = to_coordinate_major(in.base.q, in.base.nq, batch),
                   v = to_coordinate_major(in.base.v, nv, batch),
                   tau = to_coordinate_major(in.tau, nv, batch);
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
        namespace major = articulus::simd::robot_major;
        using Workspace = articulus::simd::Workspace<T, Width>;
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1, nv = model.nv();
        Case c = case_of(model, 0, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        c.solver = articulus::ConstraintSolver::Direct;
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, batch, dim, 75);
        const ConstraintSettings<T> settings = settings_of<T>(false, c.solver);
        const auto coordinate = [&](const std::vector<T>& values, int entries) {
            return to_coordinate_major(values, entries, batch);
        };
        const auto q = coordinate(in.base.q, in.base.nq), v = coordinate(in.base.v, nv),
                   tau = coordinate(in.tau, nv), dq = coordinate(in.base.dq, nv),
                   dv = coordinate(in.base.dv, nv), bar = coordinate(in.base.y_bar, nv),
                   r_bar = coordinate(in.r_bar, dim);
        const T* rq = in.base.q.data();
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
        // Robot-major: the same arrays serve as robot-major inputs of the same sizes.
        run("robot-major constrained_aba", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M });
            major::constrained_aba(model, ws, set, rq, v.data(), tau.data(), settings, a, a + N);
        });
        run("robot-major impulse_dynamics_vjp", [&](Workspace& ws, std::vector<T>& out) {
            T* a = outputs(out, { N, M, N, N });
            major::impulse_dynamics_vjp(model, ws, set, rq, v.data(), e, bar.data(), r_bar.data(),
                settings, a, a + N, a + N + M, a + 2 * N + M);
        });
    }

    // Warm start in both layouts: from each robot's solution there is nothing to refine (double;
    // float may take one refinement for its roundoff), and from a perturbed guess every robot gets
    // the cold solution; the same for the impulses.
    template <class T, int Width> void test_warm_start(const articulus::Model<T>& base)
    {
        namespace simd = articulus::simd;
        namespace major = articulus::simd::robot_major;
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
                  T scale(1), error(0);
                  for (std::size_t i = 0; i < want.size(); ++i) {
                      scale = std::max(scale, std::abs(want[i]));
                      error = std::max(error, std::abs(got[i] - want[i]));
                  }
                  expect(error <= accuracy * scale, what);
              };
        for (const bool robot_major : { false, true }) {
            const auto layout = [&](const std::vector<T>& values, int entries) {
                return robot_major ? values : to_coordinate_major(values, entries, batch);
            };
            const auto q = layout(in.base.q, in.base.nq), v = layout(in.base.v, nv),
                       tau = layout(in.tau, nv), noise = layout(in.r_bar, dim);
            const auto solve = [&](const ConstraintSettings<T>& settings, T* a, T* lambda) {
                return robot_major ? major::constrained_aba(model, ws, set, q.data(), v.data(),
                                         tau.data(), settings, a, lambda)
                                   : simd::constrained_aba(model, ws, set, q.data(), v.data(),
                                         tau.data(), settings, a, lambda);
            };
            const auto impulses
                = [&](const ConstraintSettings<T>& settings, T* v_plus, T* impulse) {
                      return robot_major ? major::impulse_dynamics(model, ws, set, q.data(),
                                               v.data(), T(0.2), settings, v_plus, impulse)
                                         : simd::impulse_dynamics(model, ws, set, q.data(),
                                               v.data(), T(0.2), settings, v_plus, impulse);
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

    template <class T, int Width> void add_cases(TestCases& cases, const std::string& suffix)
    {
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
        cases.push_back({ "per_robot" + suffix, [] {
                             test_per_robot<T, Width>(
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
