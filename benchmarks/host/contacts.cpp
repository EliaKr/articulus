// contacts: the dynamics with contact forces, and the contact functions, at contacts in world axes:
// a point at each quadruped foot, a wrench at each humanoid sole, a point at an arm's tool
// (support/models.hpp add_benchmark_contacts).
//
//   RNEA-contacts, -jvp, -vjp, -deriv    rnea with contacts and its derivatives (lambda included)
//   ABA-contacts, -jvp, -vjp             aba with contacts and its derivatives
//   Jc                                   the stacked contact Jacobian
//   JcT, JcT-jvp, JcT-vjp                Jc^T lambda without Jc, and its derivatives
//   Contact-acc, -jvp, -vjp              the contact residual and its derivatives in (q, v, a)
//   Constrained-ABA, -direct             constrained_aba, recursive and direct solvers
//   Constrained-ABA-warm                 the recursive solver warm-started from converged forces
//   Constrained-ABA-jvp, -vjp, -deriv    its derivatives (recursive solver)
//   Constrained-deriv-direct             the dense derivatives with the direct solver's primal
//   Impulse, Delassus                    impulse_dynamics and the Delassus matrix
//   Impulse-deriv-direct                 impulse_dynamics_derivatives, direct solver
//
// There are no Pinocchio rows: Pinocchio takes contact forces as joint wrenches, which the caller
// computes.
//
// With several --threads, CPU-<N>T runs Constrained-ABA, -jvp, -vjp and -deriv over the batch
// (rows.hpp loop_row; "compute" only): each worker owns its workspaces, and every robot's outputs
// go to its slots of batch arrays.

#include "families.hpp"
#include "rows.hpp"

#include "../support/checksum.hpp"
#include "../support/models.hpp"
#include "../support/state.hpp"

#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

namespace articulus::benchmarks
{
    namespace
    {

        template <class T> std::vector<T> fill(std::size_t count)
        {
            std::vector<T> values(count);
            for (std::size_t i = 0; i < count; ++i) {
                values[i] = T(0.1) + T(0.07) * T(i % 11);
            }
            return values;
        }

        // fill's values of `entries` for every robot, robot-major: robot 0 gets what the
        // CPU rows use, so the rows of every backend compute the same quantity.
        template <class T> std::vector<T> fill(std::size_t entries, std::size_t robots)
        {
            const std::vector<T> one = fill<T>(entries);
            std::vector<T> values(entries * robots);
            for (std::size_t robot = 0; robot < robots; ++robot) {
                std::copy(one.begin(), one.end(), values.begin() + robot * entries);
            }
            return values;
        }

        template <class T>
        void cpu_rows(const Options& options, const Model<T>& model, const ContactSet<T>& set,
            const BatchState<T>& state)
        {
            Workspace<T> ws(model);
            JvpWorkspace<T> jvp(model);
            VjpWorkspace<T> vjp(model);
            DerivativeWorkspace<T> derivatives(model);
            const RobotInputs<T> in = first_robot(model, state);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
            const std::vector<T> dq = fill<T>(nv), bar = fill<T>(nv), lambda = fill<T>(dim),
                                 dlambda = fill<T>(dim), r_bar = fill<T>(dim);
            std::vector<T> y(nv), dy(nv), q_bar(nv), v_bar(nv), a_bar(nv), lambda_bar(dim);
            std::vector<T> r(dim), dr(dim), Jc(dim * nv), Dq(nv * nv), Dv(nv * nv);
            const ContactForces<T> forces { &set, lambda.data() };
            const ContactForces<T> tangents { &set, lambda.data(), dlambda.data() };
            const ContactForces<T> cotangents { &set, lambda.data(), nullptr, lambda_bar.data() };
            const SpatialForce<T>* none = nullptr;
            const auto row = [&](const char* algorithm, auto&& compute, const std::vector<T>& out) {
                host_row(options, "CPU", 1, "compute", algorithm, compute,
                    [&] { return checksum_all(out); });
            };
            const T* q = in.q.data();
            const T* v = in.v.data();
            const T* a = in.a.data();
            const T* tau = in.tau.data();

            row(
                "RNEA-contacts",
                [&] { articulus::rnea(model, ws, q, v, a, none, forces, y.data()); }, y);
            row(
                "RNEA-contacts-jvp",
                [&] {
                    articulus::rnea_jvp(model, ws, jvp, q, v, a, dq.data(), dq.data(), dq.data(),
                        none, none, tangents, y.data(), dy.data());
                },
                dy);
            row(
                "RNEA-contacts-vjp",
                [&] {
                    articulus::rnea_vjp(model, ws, vjp, q, v, a, bar.data(), none, cotangents,
                        y.data(), q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar);
            row(
                "RNEA-contacts-deriv",
                [&] {
                    articulus::rnea_derivatives(
                        model, ws, derivatives, q, v, a, none, forces, Dq.data(), Dv.data());
                },
                Dq);
            row(
                "ABA-contacts",
                [&] { articulus::aba(model, ws, q, v, tau, none, forces, y.data()); }, y);
            row(
                "ABA-contacts-jvp",
                [&] {
                    articulus::aba_jvp(model, ws, jvp, q, v, tau, dq.data(), dq.data(), dq.data(),
                        none, none, tangents, y.data(), dy.data());
                },
                dy);
            row(
                "ABA-contacts-vjp",
                [&] {
                    articulus::aba_vjp(model, ws, vjp, q, v, tau, bar.data(), none, cotangents,
                        y.data(), a_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar);
            row("Jc", [&] { articulus::contact_jacobian(model, ws, set, q, Jc.data()); }, Jc);
            row(
                "JcT",
                [&] {
                    articulus::contact_jacobian_transpose_matvec(model, ws, forces, q, y.data());
                },
                y);
            row(
                "JcT-jvp",
                [&] {
                    articulus::contact_jacobian_transpose_matvec_jvp(
                        model, ws, tangents, q, dq.data(), y.data(), dy.data());
                },
                dy);
            row(
                "JcT-vjp",
                [&] {
                    articulus::contact_jacobian_transpose_matvec_vjp(
                        model, ws, cotangents, q, bar.data(), y.data(), q_bar.data());
                },
                q_bar);
            row(
                "Contact-acc",
                [&] { articulus::contact_acceleration(model, ws, set, q, v, a, r.data()); }, r);
            row(
                "Contact-acc-jvp",
                [&] {
                    articulus::contact_acceleration_jvp(model, ws, jvp, set, q, v, a, dq.data(),
                        dq.data(), dq.data(), r.data(), dr.data());
                },
                dr);
            row(
                "Contact-acc-vjp",
                [&] {
                    articulus::contact_acceleration_vjp(model, ws, vjp, set, q, v, a, r_bar.data(),
                        r.data(), q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar);

            const ConstraintSettings<T> recursive { };
            ConstraintSettings<T> direct { };
            direct.solver = ConstraintSolver::Direct;
            std::vector<T> lambda_out(dim), dlambda_out(dim), tau_bar(nv), Ldq(dim * nv),
                Ldv(dim * nv), Ldtau(dim * nv), Dtau(nv * nv), G(dim * dim);
            row(
                "Constrained-ABA",
                [&] {
                    articulus::constrained_aba(
                        model, ws, set, q, v, tau, recursive, y.data(), lambda_out.data());
                },
                lambda_out);
            row(
                "Constrained-ABA-direct",
                [&] {
                    articulus::constrained_aba(
                        model, ws, set, q, v, tau, direct, y.data(), lambda_out.data());
                },
                lambda_out);
            // A simulation loop's steady state: every call starts from the same guess, the
            // converged forces of a cold solve, copied in untimed so that every call does the same
            // work.
            ConstraintSettings<T> warm { };
            warm.warm_start = true;
            std::vector<T> lambda_guess(dim), lambda_warm(dim);
            articulus::constrained_aba(
                model, ws, set, q, v, tau, recursive, y.data(), lambda_guess.data());
            host_row_prepared(
                options, "CPU", 1, "compute", "Constrained-ABA-warm",
                [&] { std::copy(lambda_guess.begin(), lambda_guess.end(), lambda_warm.begin()); },
                [&] {
                    articulus::constrained_aba(
                        model, ws, set, q, v, tau, warm, y.data(), lambda_warm.data());
                },
                [&] { return checksum_all(lambda_warm); });
            row(
                "Constrained-ABA-jvp",
                [&] {
                    articulus::constrained_aba_jvp(model, ws, jvp, set, q, v, tau, dq.data(),
                        dq.data(), dq.data(), recursive, y.data(), lambda_out.data(), dy.data(),
                        dlambda_out.data());
                },
                dy);
            row(
                "Constrained-ABA-vjp",
                [&] {
                    articulus::constrained_aba_vjp(model, ws, vjp, set, q, v, tau, bar.data(),
                        r_bar.data(), recursive, y.data(), lambda_out.data(), q_bar.data(),
                        v_bar.data(), tau_bar.data());
                },
                q_bar);
            row(
                "Constrained-ABA-deriv",
                [&] {
                    articulus::constrained_aba_derivatives(model, ws, derivatives, jvp, set, q, v,
                        tau, recursive, y.data(), lambda_out.data(), Dq.data(), Dv.data(),
                        Dtau.data(), Ldq.data(), Ldv.data(), Ldtau.data());
                },
                Dq);
            row(
                "Constrained-deriv-direct",
                [&] {
                    articulus::constrained_aba_derivatives(model, ws, derivatives, jvp, set, q, v,
                        tau, direct, y.data(), lambda_out.data(), Dq.data(), Dv.data(), Dtau.data(),
                        Ldq.data(), Ldv.data(), Ldtau.data());
                },
                Dq);
            row(
                "Impulse",
                [&] {
                    articulus::impulse_dynamics(
                        model, ws, set, q, v, T(0), recursive, y.data(), lambda_out.data());
                },
                lambda_out);
            row("Delassus", [&] { articulus::delassus(model, ws, set, q, G.data()); }, G);
            row(
                "Impulse-deriv-direct",
                [&] {
                    articulus::impulse_dynamics_derivatives(model, ws, derivatives, jvp, set, q, v,
                        T(0), direct, y.data(), lambda_out.data(), Dq.data(), Dv.data(), Ldq.data(),
                        Ldv.data());
                },
                Dv);
        }

        // One CPU-<N>T worker's private state.
        template <class T> struct ContactWorker
        {
            explicit ContactWorker(const Model<T>& model) :
                ws(model), jvp(model), vjp(model), derivatives(model)
            { }

            Workspace<T> ws;
            JvpWorkspace<T> jvp;
            VjpWorkspace<T> vjp;
            DerivativeWorkspace<T> derivatives;
        };

        template <class T>
        void cpu_loop_rows(const Options& options, const Model<T>& model, const ContactSet<T>& set,
            const BatchState<T>& state)
        {
            if (!wants_loops("CPU-loop")
                || !wants_any({ "Constrained-ABA", "Constrained-ABA-jvp", "Constrained-ABA-vjp",
                    "Constrained-ABA-deriv" })) {
                return;
            }
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nq = static_cast<std::size_t>(model.nq());
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
            const RobotInputs<T> in = pack_robots(model, state, robots);
            const auto slot = [](auto& values, std::size_t per_robot, int r) {
                return values.data() + static_cast<std::size_t>(r) * per_robot;
            };
            const auto q = [&](int r) { return slot(in.q, nq, r); };
            const auto v = [&](int r) { return slot(in.v, nv, r); };
            const auto tau = [&](int r) { return slot(in.tau, nv, r); };
            const ConstraintSettings<T> recursive { };
            std::vector<T> y(nv * count), lambda(dim * count), Dq(nv * nv * count), Dv(Dq),
                Dtau(Dq), Ldq(dim * nv * count), Ldv(Ldq), Ldtau(Ldq);
            // The CPU rows' tangent and cotangents, for every robot.
            const std::vector<T> dq = fill<T>(nv), bar = fill<T>(nv), r_bar = fill<T>(dim);
            std::vector<T> dy(nv * count), dlambda(dim * count), q_bar(nv * count), v_bar(q_bar),
                tau_bar(q_bar);
            const auto worker = [&] { return std::make_unique<ContactWorker<T>>(model); };

            loop_row(
                options, "CPU-loop", "Constrained-ABA", worker,
                [&](ContactWorker<T>& w, int r) {
                    articulus::constrained_aba(model, w.ws, set, q(r), v(r), tau(r), recursive,
                        slot(y, nv, r), slot(lambda, dim, r));
                },
                [&] { return checksum_entries(lambda.data(), dim); });
            loop_row(
                options, "CPU-loop", "Constrained-ABA-jvp", worker,
                [&](ContactWorker<T>& w, int r) {
                    articulus::constrained_aba_jvp(model, w.ws, w.jvp, set, q(r), v(r), tau(r),
                        dq.data(), dq.data(), dq.data(), recursive, slot(y, nv, r),
                        slot(lambda, dim, r), slot(dy, nv, r), slot(dlambda, dim, r));
                },
                [&] { return checksum_entries(dy.data(), nv); });
            loop_row(
                options, "CPU-loop", "Constrained-ABA-vjp", worker,
                [&](ContactWorker<T>& w, int r) {
                    articulus::constrained_aba_vjp(model, w.ws, w.vjp, set, q(r), v(r), tau(r),
                        bar.data(), r_bar.data(), recursive, slot(y, nv, r), slot(lambda, dim, r),
                        slot(q_bar, nv, r), slot(v_bar, nv, r), slot(tau_bar, nv, r));
                },
                [&] { return checksum_entries(q_bar.data(), nv); });
            loop_row(
                options, "CPU-loop", "Constrained-ABA-deriv", worker,
                [&](ContactWorker<T>& w, int r) {
                    articulus::constrained_aba_derivatives(model, w.ws, w.derivatives, w.jvp, set,
                        q(r), v(r), tau(r), recursive, slot(y, nv, r), slot(lambda, dim, r),
                        slot(Dq, nv * nv, r), slot(Dv, nv * nv, r), slot(Dtau, nv * nv, r),
                        slot(Ldq, dim * nv, r), slot(Ldv, dim * nv, r), slot(Ldtau, dim * nv, r));
                },
                [&] { return checksum_entries(Dq.data(), nv * nv); });
        }

        template <class T>
        void simd_rows(const Options& options, const Model<T>& model, const ContactSet<T>& set,
            const BatchState<T>& state)
        {
            if (!report().wants_backend("SIMD")) {
                return;
            }
            constexpr int Width = articulus::simd::native_width_v<T>;
            namespace simd = articulus::simd;
            const int robots = options.robots;
            const std::size_t count = static_cast<std::size_t>(robots);
            const std::size_t nv = static_cast<std::size_t>(model.nv());
            const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
            simd::Workspace<T, Width> ws(model, robots, options.threads);
            apply_parameter_mode(options, model, robots, ws);
            const std::vector<T> dq = fill<T>(nv, count), bar = fill<T>(nv, count),
                                 lambda = fill<T>(dim, count), dlambda = fill<T>(dim, count),
                                 r_bar = fill<T>(dim, count);
            std::vector<T> y(nv * count), dy(y), q_bar(y), v_bar(y), a_bar(y),
                lambda_bar(dim * count), r(dim * count), dr(r), Jc(dim * nv * count),
                Dq(nv * nv * count), Dv(Dq);
            const ContactForces<T> forces { &set, lambda.data() };
            const ContactForces<T> tangents { &set, lambda.data(), dlambda.data() };
            const ContactForces<T> cotangents { &set, lambda.data(), nullptr, lambda_bar.data() };
            const T* none = nullptr;
            const T* q = state.q.data();
            const T* v = state.v.data();
            const T* a = state.a.data();
            const T* tau = state.tau.data();
            const auto row = [&](const char* algorithm, auto&& compute, const std::vector<T>& out,
                                 std::size_t entries) {
                host_row(options, "SIMD", robots, "compute", algorithm, compute,
                    [&, entries] { return checksum_entries(out.data(), entries); });
            };

            row(
                "RNEA-contacts", [&] { simd::rnea(model, ws, q, v, a, none, forces, y.data()); }, y,
                nv);
            row(
                "RNEA-contacts-jvp",
                [&] {
                    simd::rnea_jvp(model, ws, q, v, a, dq.data(), dq.data(), dq.data(), none, none,
                        tangents, y.data(), dy.data());
                },
                dy, nv);
            row(
                "RNEA-contacts-vjp",
                [&] {
                    simd::rnea_vjp(model, ws, q, v, a, bar.data(), none, cotangents, y.data(),
                        q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar, nv);
            row(
                "RNEA-contacts-deriv",
                [&] {
                    simd::rnea_derivatives(model, ws, q, v, a, none, forces, Dq.data(), Dv.data());
                },
                Dq, nv * nv);
            row(
                "ABA-contacts", [&] { simd::aba(model, ws, q, v, tau, none, forces, y.data()); }, y,
                nv);
            row(
                "ABA-contacts-jvp",
                [&] {
                    simd::aba_jvp(model, ws, q, v, tau, dq.data(), dq.data(), dq.data(), none, none,
                        tangents, y.data(), dy.data());
                },
                dy, nv);
            row(
                "ABA-contacts-vjp",
                [&] {
                    simd::aba_vjp(model, ws, q, v, tau, bar.data(), none, cotangents, y.data(),
                        a_bar.data(), q_bar.data(), v_bar.data());
                },
                q_bar, nv);
            row("Jc", [&] { simd::contact_jacobian(model, ws, set, q, Jc.data()); }, Jc, dim * nv);
            row(
                "JcT",
                [&] { simd::contact_jacobian_transpose_matvec(model, ws, forces, q, y.data()); }, y,
                nv);
            row(
                "JcT-jvp",
                [&] {
                    simd::contact_jacobian_transpose_matvec_jvp(
                        model, ws, tangents, q, dq.data(), y.data(), dy.data());
                },
                dy, nv);
            row(
                "JcT-vjp",
                [&] {
                    simd::contact_jacobian_transpose_matvec_vjp(
                        model, ws, cotangents, q, bar.data(), y.data(), q_bar.data());
                },
                q_bar, nv);
            row(
                "Contact-acc",
                [&] { simd::contact_acceleration(model, ws, set, q, v, a, r.data()); }, r, dim);
            row(
                "Contact-acc-jvp",
                [&] {
                    simd::contact_acceleration_jvp(model, ws, set, q, v, a, dq.data(), dq.data(),
                        dq.data(), r.data(), dr.data());
                },
                dr, dim);
            row(
                "Contact-acc-vjp",
                [&] {
                    simd::contact_acceleration_vjp(model, ws, set, q, v, a, r_bar.data(), r.data(),
                        q_bar.data(), v_bar.data(), a_bar.data());
                },
                q_bar, nv);

            const ConstraintSettings<T> recursive { };
            ConstraintSettings<T> direct { };
            direct.solver = ConstraintSolver::Direct;
            std::vector<T> lambda_out(dim * count), dlambda_out(lambda_out), tau_bar(y),
                Ldq(dim * nv * count), Ldv(Ldq), Ldtau(Ldq), Dtau(Dq), G(dim * dim * count);
            row(
                "Constrained-ABA",
                [&] {
                    simd::constrained_aba(
                        model, ws, set, q, v, tau, recursive, y.data(), lambda_out.data());
                },
                lambda_out, dim);
            row(
                "Constrained-ABA-direct",
                [&] {
                    simd::constrained_aba(
                        model, ws, set, q, v, tau, direct, y.data(), lambda_out.data());
                },
                lambda_out, dim);
            // A simulation loop's steady state: every call starts from the same guess, the
            // converged forces of a cold solve, copied in untimed so that every call does the same
            // work.
            ConstraintSettings<T> warm { };
            warm.warm_start = true;
            std::vector<T> lambda_guess(dim * count), lambda_warm(dim * count);
            simd::constrained_aba(
                model, ws, set, q, v, tau, recursive, y.data(), lambda_guess.data());
            host_row_prepared(
                options, "SIMD", robots, "compute", "Constrained-ABA-warm",
                [&] { std::copy(lambda_guess.begin(), lambda_guess.end(), lambda_warm.begin()); },
                [&] {
                    simd::constrained_aba(
                        model, ws, set, q, v, tau, warm, y.data(), lambda_warm.data());
                },
                [&] { return checksum_entries(lambda_warm.data(), dim); });
            row(
                "Constrained-ABA-jvp",
                [&] {
                    simd::constrained_aba_jvp(model, ws, set, q, v, tau, dq.data(), dq.data(),
                        dq.data(), recursive, y.data(), lambda_out.data(), dy.data(),
                        dlambda_out.data());
                },
                dy, nv);
            row(
                "Constrained-ABA-vjp",
                [&] {
                    simd::constrained_aba_vjp(model, ws, set, q, v, tau, bar.data(), r_bar.data(),
                        recursive, y.data(), lambda_out.data(), q_bar.data(), v_bar.data(),
                        tau_bar.data());
                },
                q_bar, nv);
            row(
                "Constrained-ABA-deriv",
                [&] {
                    simd::constrained_aba_derivatives(model, ws, set, q, v, tau, recursive,
                        y.data(), lambda_out.data(), Dq.data(), Dv.data(), Dtau.data(), Ldq.data(),
                        Ldv.data(), Ldtau.data());
                },
                Dq, nv * nv);
            row(
                "Constrained-deriv-direct",
                [&] {
                    simd::constrained_aba_derivatives(model, ws, set, q, v, tau, direct, y.data(),
                        lambda_out.data(), Dq.data(), Dv.data(), Dtau.data(), Ldq.data(),
                        Ldv.data(), Ldtau.data());
                },
                Dq, nv * nv);
            row(
                "Impulse",
                [&] {
                    simd::impulse_dynamics(
                        model, ws, set, q, v, T(0), recursive, y.data(), lambda_out.data());
                },
                lambda_out, dim);
            row("Delassus", [&] { simd::delassus(model, ws, set, q, G.data()); }, G, dim * dim);
            row(
                "Impulse-deriv-direct",
                [&] {
                    simd::impulse_dynamics_derivatives(model, ws, set, q, v, T(0), direct, y.data(),
                        lambda_out.data(), Dq.data(), Dv.data(), Ldq.data(), Ldv.data());
                },
                Dv, nv * nv);
        }

        template <class T>
        void run_model(const Options& options, const ModelSpec& spec,
            const Model<double>& model_double, std::string_view pose)
        {
            Model<T> model = model_double.template cast<T>();
            const std::vector<Contact> contacts = add_benchmark_contacts(spec, model);
            const ContactSet<T> set(model, contacts);
            const BatchState<T> state = make_state(model, options.robots, pose);
            cpu_rows(options, model, set, state);
            cpu_loop_rows(options, model, set, state);
            simd_rows(options, model, set, state);
        }

    } // namespace

    void run_contacts(const Options& options)
    {
        for_each_precision(options, [&](auto tag) {
            using T = typename decltype(tag)::type;
            for_each_model_pose(options,
                [&](const ModelSpec& spec, const Model<double>& model, const KinematicsTargets&,
                    std::string_view pose) { run_model<T>(options, spec, model, pose); });
        });
    }

} // namespace articulus::benchmarks
