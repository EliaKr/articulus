#include <articulus/algorithm/simd/detail/step_factors.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/algorithm/simd/step_derivatives.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../support/constrained_parity.hpp"
#include "../support/contact_parity.hpp"
#include "../support/mixed_joint_model.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_step
{
    using articulus::ContactKind;
    using articulus::ReferenceFrame;
    using articulus_test::constrained_parity::settings_of;

    template <class T> T relative_tolerance()
    {
        return std::is_same_v<T, float> ? T(2e-4) : T(1e-10);
    }

    template <class T>
    void expect_close(const std::string& name, const std::vector<T>& actual,
        const std::vector<T>& expected, T tolerance)
    {
        expect_all_near_relative(actual, expected, static_cast<double>(tolerance), name);
    }

    template <class T> T dot(const std::vector<T>& a, const std::vector<T>& b)
    {
        long double sum = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += static_cast<long double>(a[i]) * b[i];
        }
        return static_cast<T>(sum);
    }

    template <class T> std::vector<T> random_vector(std::size_t size, unsigned seed, T range)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<T> uniform(-range, range);
        std::vector<T> values(size);
        for (T& value : values) {
            value = uniform(rng);
        }
        return values;
    }

    enum class Mode
    {
        plain,
        given_forces,
        constrained,
        constrained_external,
    };

    std::string name_of(Mode mode)
    {
        switch (mode) {
        case Mode::plain:
            return "step";
        case Mode::given_forces:
            return "step with contact forces";
        case Mode::constrained:
            return "constrained_step";
        default:
            return "constrained_step with applied forces";
        }
    }

    // One step family on robot-major arrays, for any mode: `f` are the given forces (the
    // contact forces of step, the external forces of constrained_step), `lambda` the solved
    // ones (constrained modes only).
    template <class T, int Width> struct Family
    {
        using Workspace = articulus::simd::Workspace<T, Width>;

        Mode mode;
        const articulus::Model<T>& model;
        const articulus::ContactSet<T>* given;
        const articulus::ContactSet<T>* constraints;
        articulus::ConstraintSettings<T> settings;
        // Body-local wrenches and their tangents, in the batch layout (null: none).
        const T* wrenches { nullptr };
        const T* wrench_tangents { nullptr };

        bool constrained() const
        {
            return mode == Mode::constrained || mode == Mode::constrained_external;
        }

        bool has_given() const
        {
            return mode == Mode::given_forces || mode == Mode::constrained_external;
        }

        articulus::ContactForces<T> forces(
            const T* f, const T* df = nullptr, T* f_bar = nullptr) const
        {
            return { given, f, df, f_bar };
        }

        void forward(Workspace& ws, const T* q, const T* v, const T* tau, const T* f, T dt,
            T* q_next, T* v_next, T* lambda) const
        {
            const T* none = nullptr;
            namespace simd = articulus::simd;
            const auto contacts = forces(f);
            const auto* external = has_given() ? &contacts : nullptr;
            if (constrained()) {
                simd::constrained_step(model, ws, *constraints, q, v, tau, dt, settings, q_next,
                    v_next, lambda, none, external, wrenches);
            } else if (wrenches != nullptr) {
                simd::step(model, ws, q, v, tau, dt, wrenches, external, q_next, v_next);
            } else if (has_given()) {
                simd::step(model, ws, q, v, tau, dt, contacts, q_next, v_next);
            } else {
                simd::step(model, ws, q, v, tau, dt, q_next, v_next);
            }
        }

        void jvp(Workspace& ws, const T* q, const T* v, const T* tau, const T* f, const T* dq,
            const T* dv, const T* dtau, const T* df, T dt, T* q_next, T* v_next, T* lambda,
            T* dq_next, T* dv_next, T* dlambda) const
        {
            const T* none = nullptr;
            namespace simd = articulus::simd;
            const auto contacts = forces(f, df);
            if (constrained()) {
                simd::constrained_step_jvp(model, ws, *constraints, q, v, tau, dq, dv, dtau, dt,
                    settings, q_next, v_next, lambda, dq_next, dv_next, dlambda, none,
                    has_given() ? &contacts : nullptr, wrenches, wrench_tangents);
            } else if (wrenches != nullptr) {
                simd::step_jvp(model, ws, q, v, tau, dq, dv, dtau, dt, wrenches, wrench_tangents,
                    has_given() ? &contacts : nullptr, q_next, v_next, dq_next, dv_next);
            } else if (has_given()) {
                simd::step_jvp(model, ws, q, v, tau, dq, dv, dtau, dt, contacts, q_next, v_next,
                    dq_next, dv_next);
            } else {
                simd::step_jvp(
                    model, ws, q, v, tau, dq, dv, dtau, dt, q_next, v_next, dq_next, dv_next);
            }
        }

        void vjp(Workspace& ws, const T* q, const T* v, const T* tau, const T* f, T dt,
            const T* v_next, const T* q_next_bar, const T* v_next_bar, const T* lambda_bar,
            T* lambda, T* q_bar, T* v_bar, T* tau_bar, T* f_bar) const
        {
            const T* none = nullptr;
            namespace simd = articulus::simd;
            const auto contacts = forces(f, nullptr, f_bar);
            const auto* external = has_given() ? &contacts : nullptr;
            if (constrained()) {
                simd::constrained_step_vjp(model, ws, *constraints, q, v, tau, dt, v_next,
                    q_next_bar, v_next_bar, lambda_bar, settings, lambda, q_bar, v_bar, tau_bar,
                    none, external, wrenches);
            } else if (wrenches != nullptr) {
                simd::step_vjp(model, ws, q, v, tau, dt, v_next, q_next_bar, v_next_bar, wrenches,
                    external, q_bar, v_bar, tau_bar);
            } else if (has_given()) {
                simd::step_vjp(model, ws, q, v, tau, dt, v_next, q_next_bar, v_next_bar, contacts,
                    q_bar, v_bar, tau_bar);
            } else {
                simd::step_vjp(model, ws, q, v, tau, dt, v_next, q_next_bar, v_next_bar, q_bar,
                    v_bar, tau_bar);
            }
        }

        // The composition of the existing algorithms the step must equal.
        void reference(Workspace& ws, const T* q, const T* v, const T* tau, const T* f, T dt,
            T* q_next, T* v_next, T* lambda) const
        {
            namespace simd = articulus::simd;
            const std::size_t count = static_cast<std::size_t>(model.nv()) * ws.batch_size();
            std::vector<T> a(count), effective(tau, tau + count);
            if (constrained()) {
                if (has_given()) {
                    std::vector<T> y(count);
                    simd::contact_jacobian_transpose_matvec(model, ws, forces(f), q, y.data());
                    for (std::size_t i = 0; i < count; ++i) {
                        effective[i] += y[i];
                    }
                }
                simd::constrained_aba(model, ws, *constraints, q, v, effective.data(), settings,
                    a.data(), lambda, static_cast<const T*>(nullptr), wrenches);
            } else if (has_given()) {
                simd::aba(model, ws, q, v, tau, wrenches, forces(f), a.data());
            } else {
                simd::aba(model, ws, q, v, tau, wrenches, a.data());
            }
            for (std::size_t i = 0; i < count; ++i) {
                v_next[i] = v[i] + dt * a[i];
            }
            simd::integrate(model, ws, q, v_next, dt, q_next);
        }
    };

    // The step against the composition, in place and robot-major; the JVP against central
    // differences (double; q on the manifold); the VJP as the transpose of the JVP.
    template <class T, int Width>
    void test_family(const articulus::Model<T>& model, Mode mode, int threads,
        articulus::ConstraintSolver solver, bool with_wrenches = false)
    {
        namespace simd = articulus::simd;
        const int nq = model.nq();
        const int nv = model.nv();
        const T dt = T(0.01);
        const int tip = model.frame_index("contact_tip");
        const int middle = model.frame_index("contact_middle");
        const articulus::ContactSet<T> given_set(model,
            { { middle, ContactKind::Wrench, ReferenceFrame::Local },
                { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const articulus::ContactSet<T> constraint_set(
            model, { { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Family<T, Width> family { mode, model, &given_set, &constraint_set,
            settings_of<T>(false, solver) };
        const std::string label
            = std::string(name_of(mode)) + (with_wrenches ? " with body wrenches" : "");
        const int fdim = family.has_given() ? given_set.force_dimension() : 0;
        const int ldim = family.constrained() ? constraint_set.force_dimension() : 0;
        for (const int batch : { 1, Width + 1, 3 * Width + 1 }) {
            const per_robot::Inputs<T> in(model, batch);
            simd::Workspace<T, Width> ws(model, batch, threads);
            const std::vector<T>& q = in.state.q;
            const std::vector<T>& v = in.state.v;
            const std::vector<T>& tau = in.state.tau;
            const std::size_t nq_size = static_cast<std::size_t>(nq) * batch;
            const std::size_t nv_size = static_cast<std::size_t>(nv) * batch;
            const std::size_t f_size = static_cast<std::size_t>(fdim) * batch;
            const std::size_t l_size = static_cast<std::size_t>(ldim) * batch;
            const auto f = random_vector<T>(f_size, 21, T(2));
            const auto df = random_vector<T>(f_size, 22, T(1));
            const std::size_t w_size
                = with_wrenches ? static_cast<std::size_t>(model.num_bodies()) * 6 * batch : 0;
            const auto w = random_vector<T>(w_size, 23, T(2));
            const auto dw = random_vector<T>(w_size, 24, T(1));
            family.wrenches = with_wrenches ? w.data() : nullptr;
            family.wrench_tangents = with_wrenches ? dw.data() : nullptr;

            std::vector<T> q_expected(nq_size), v_expected(nv_size), l_expected(l_size);
            family.reference(ws, q.data(), v.data(), tau.data(), f.data(), dt, q_expected.data(),
                v_expected.data(), l_expected.data());
            std::vector<T> q_next(nq_size), v_next(nv_size), lambda(l_size);
            family.forward(ws, q.data(), v.data(), tau.data(), f.data(), dt, q_next.data(),
                v_next.data(), lambda.data());
            expect_close(label + " q_next", q_next, q_expected, relative_tolerance<T>());
            expect_close(label + " v_next", v_next, v_expected, relative_tolerance<T>());
            expect_close(label + " lambda", lambda, l_expected, relative_tolerance<T>());

            std::vector<T> q_in_place = q, v_in_place = v, l_in_place(l_size);
            family.forward(ws, q_in_place.data(), v_in_place.data(), tau.data(), f.data(), dt,
                q_in_place.data(), v_in_place.data(), l_in_place.data());
            expect_close(label + " in place q_next", q_in_place, q_next, relative_tolerance<T>());
            expect_close(label + " in place v_next", v_in_place, v_next, relative_tolerance<T>());

            std::vector<T> jq(nq_size), jv(nv_size), jl(l_size), dq_next(nv_size), dv_next(nv_size),
                dlambda(l_size);
            family.jvp(ws, q.data(), v.data(), tau.data(), f.data(), in.dq.data(), in.dv.data(),
                in.dtau.data(), df.data(), dt, jq.data(), jv.data(), jl.data(), dq_next.data(),
                dv_next.data(), dlambda.data());
            expect_close(label + " jvp q_next", jq, q_next, relative_tolerance<T>());
            expect_close(label + " jvp v_next", jv, v_next, relative_tolerance<T>());
            expect_close(label + " jvp lambda", jl, lambda, relative_tolerance<T>());

            const bool converged
                = !family.constrained() || solver == articulus::ConstraintSolver::Direct;
            if (std::is_same_v<T, double> && converged) {
                const T h = T(1e-6);
                std::vector<T> qp(nq_size), qm(nq_size), vp(nv_size), vm(nv_size), tp(nv_size),
                    tm(nv_size), fp(f_size), fm(f_size);
                simd::integrate(model, ws, q.data(), in.dq.data(), h, qp.data());
                simd::integrate(model, ws, q.data(), in.dq.data(), -h, qm.data());
                for (std::size_t i = 0; i < nv_size; ++i) {
                    vp[i] = v[i] + h * in.dv[i];
                    vm[i] = v[i] - h * in.dv[i];
                    tp[i] = tau[i] + h * in.dtau[i];
                    tm[i] = tau[i] - h * in.dtau[i];
                }
                for (std::size_t i = 0; i < f_size; ++i) {
                    fp[i] = f[i] + h * df[i];
                    fm[i] = f[i] - h * df[i];
                }
                std::vector<T> wp(w_size), wm(w_size);
                for (std::size_t i = 0; i < w_size; ++i) {
                    wp[i] = w[i] + h * dw[i];
                    wm[i] = w[i] - h * dw[i];
                }
                std::vector<T> qnp(nq_size), qnm(nq_size), vnp(nv_size), vnm(nv_size), lp(l_size),
                    lm(l_size);
                family.wrenches = with_wrenches ? wp.data() : nullptr;
                family.forward(ws, qp.data(), vp.data(), tp.data(), fp.data(), dt, qnp.data(),
                    vnp.data(), lp.data());
                family.wrenches = with_wrenches ? wm.data() : nullptr;
                family.forward(ws, qm.data(), vm.data(), tm.data(), fm.data(), dt, qnm.data(),
                    vnm.data(), lm.data());
                family.wrenches = with_wrenches ? w.data() : nullptr;
                std::vector<T> dq_fd(nv_size), dv_fd(nv_size), dl_fd(l_size);
                simd::difference(model, ws, qnm.data(), qnp.data(), dq_fd.data());
                for (std::size_t i = 0; i < nv_size; ++i) {
                    dq_fd[i] /= 2 * h;
                    dv_fd[i] = (vnp[i] - vnm[i]) / (2 * h);
                }
                for (std::size_t i = 0; i < l_size; ++i) {
                    dl_fd[i] = (lp[i] - lm[i]) / (2 * h);
                }
                expect_close(label + " jvp dq_next", dq_next, dq_fd, T(1e-6));
                expect_close(label + " jvp dv_next", dv_next, dv_fd, T(1e-6));
                expect_close(label + " jvp dlambda", dlambda, dl_fd, T(1e-5));
            }

            const auto q_next_bar = random_vector<T>(nv_size, 3, T(1));
            const auto v_next_bar = random_vector<T>(nv_size, 4, T(1));
            const auto lambda_bar = random_vector<T>(l_size, 5, T(1));
            std::vector<T> q_bar(nv_size), v_bar(nv_size), tau_bar(nv_size), f_bar(f_size),
                vjp_lambda(l_size);
            family.vjp(ws, q.data(), v.data(), tau.data(), f.data(), dt, v_next.data(),
                q_next_bar.data(), v_next_bar.data(), lambda_bar.data(), vjp_lambda.data(),
                q_bar.data(), v_bar.data(), tau_bar.data(), f_bar.data());
            expect_close(label + " vjp lambda", vjp_lambda, lambda, relative_tolerance<T>());
            const T forward
                = dot(q_next_bar, dq_next) + dot(v_next_bar, dv_next) + dot(lambda_bar, dlambda);
            T reverse
                = dot(q_bar, in.dq) + dot(v_bar, in.dv) + dot(tau_bar, in.dtau) + dot(f_bar, df);
            if (with_wrenches) {
                // The wrenches enter as tau + J^T w: their pairing is tau_bar . J^T dw, with
                // J^T dw = g(q) - rnea(q, 0, 0; dw).
                const std::vector<T> zero_nv(nv_size, T(0));
                std::vector<T> g(nv_size), with(nv_size);
                simd::rnea(model, ws, q.data(), zero_nv.data(), zero_nv.data(),
                    static_cast<const T*>(nullptr), g.data());
                simd::rnea(
                    model, ws, q.data(), zero_nv.data(), zero_nv.data(), dw.data(), with.data());
                for (std::size_t i = 0; i < nv_size; ++i) {
                    g[i] -= with[i];
                }
                reverse += dot(tau_bar, g);
            }
            expect(std::abs(forward - reverse)
                    <= 100 * relative_tolerance<T>() * std::max(T(1), std::abs(forward)),
                label + " vjp is not the transpose of the jvp: " + std::to_string(forward)
                    + " against " + std::to_string(reverse));

            // The cotangent of v_next alone (a null q_next_bar).

            std::vector<T> zero(nv_size, T(0)), nq_bar(nv_size), nv_bar(nv_size), ntau_bar(nv_size),
                nf_bar(f_size), nl(l_size), zq_bar(nv_size), zv_bar(nv_size), ztau_bar(nv_size),
                zf_bar(f_size), zl(l_size);
            family.vjp(ws, q.data(), v.data(), tau.data(), f.data(), dt, v_next.data(),
                static_cast<const T*>(nullptr), v_next_bar.data(), lambda_bar.data(), nl.data(),
                nq_bar.data(), nv_bar.data(), ntau_bar.data(), nf_bar.data());
            family.vjp(ws, q.data(), v.data(), tau.data(), f.data(), dt, v_next.data(), zero.data(),
                v_next_bar.data(), lambda_bar.data(), zl.data(), zq_bar.data(), zv_bar.data(),
                ztau_bar.data(), zf_bar.data());
            expect_close(
                label + " vjp with a null q_next_bar", nq_bar, zq_bar, relative_tolerance<T>());
        }
    }

    template <class T, int Width> void test_all(int threads)
    {
        using articulus_test::contact_parity::with_contact_frames;
        const std::vector<articulus::Model<T>> models { with_contact_frames(
                                                            make_mixed_joint_model<T>()),
            with_contact_frames(models::hinge_ball_free_chain<T>()),
            with_contact_frames(models::branching_tree<T>()),
            with_contact_frames(simd_mimic::make_model<T>(true)) };
        for (const auto& model : models) {
            for (const Mode mode : { Mode::plain, Mode::given_forces, Mode::constrained,
                     Mode::constrained_external }) {
                test_family<T, Width>(model, mode, threads, articulus::ConstraintSolver::Direct);
                test_family<T, Width>(
                    model, mode, threads, articulus::ConstraintSolver::Direct, true);
            }
            test_family<T, Width>(
                model, Mode::constrained_external, threads, articulus::ConstraintSolver::Recursive);
        }
    }

    // The kept-factorization pair (simd/detail/step_factors.hpp) must give step()'s q_next and
    // v_next and step_vjp()'s cotangents, with the workspace overwritten by another step between
    // the two halves, plain, with given contact forces and with body wrenches.
    template <class T, int Width>
    void test_step_from_factors(const articulus::Model<T>& model, int threads)
    {
        namespace simd = articulus::simd;
        const int nq = model.nq();
        const int nv = model.nv();
        const T dt = T(0.01);
        const articulus::ContactSet<T> set(model,
            { { model.frame_index("contact_middle"), ContactKind::Wrench, ReferenceFrame::Local },
                { model.frame_index("contact_tip"), ContactKind::Point,
                    ReferenceFrame::LocalWorldAligned } });
        for (const int batch : { 1, Width + 1, 3 * Width + 1 }) {
            const per_robot::Inputs<T> in(model, batch);
            simd::Workspace<T, Width> ws(model, batch, threads);
            const std::size_t nq_size = static_cast<std::size_t>(nq) * batch;
            const std::size_t nv_size = static_cast<std::size_t>(nv) * batch;
            const std::size_t f_size = static_cast<std::size_t>(set.force_dimension()) * batch;
            // Another configuration for the step that overwrites the workspace in between.
            std::vector<T> q_other(nq_size);
            simd::integrate(model, ws, in.state.q.data(), in.dq.data(), T(0.5), q_other.data());
            const auto f = random_vector<T>(f_size, 31, T(2));
            const auto w = random_vector<T>(
                static_cast<std::size_t>(model.num_bodies()) * 6 * batch, 32, T(2));
            const auto q_next_bar = random_vector<T>(nv_size, 33, T(1));
            const auto v_next_bar = random_vector<T>(nv_size, 34, T(1));
            for (int variant = 0; variant < 3; ++variant) {
                const std::string label = std::string("kept-factor step ")
                    + (variant == 0        ? "plain"
                            : variant == 1 ? "contacts"
                                           : "wrenches");
                std::vector<T> f_bar(f_size), kept_f_bar(f_size);
                const articulus::ContactForces<T> forces { &set, f.data(), nullptr, f_bar.data() };
                const articulus::ContactForces<T> kept_forces { &set, f.data(), nullptr,
                    kept_f_bar.data() };
                const auto* contacts = variant == 1 ? &forces : nullptr;
                const auto* kept_contacts = variant == 1 ? &kept_forces : nullptr;
                const T* wrenches = variant == 2 ? w.data() : nullptr;

                std::vector<T> q_next(nq_size), v_next(nv_size), q_bar(nv_size), v_bar(nv_size),
                    tau_bar(nv_size);
                simd::detail::step(model, ws, in.state.q.data(), in.state.v.data(),
                    in.state.tau.data(), dt, wrenches, contacts, q_next.data(), v_next.data());
                simd::detail::step_vjp(model, ws, in.state.q.data(), in.state.v.data(),
                    in.state.tau.data(), dt, v_next.data(), q_next_bar.data(), v_next_bar.data(),
                    wrenches, contacts, q_bar.data(), v_bar.data(), tau_bar.data());

                using Factors = simd::detail::AbaFactors<T, Width>;
                std::vector<simd::Pack<T, Width>> storage(Factors::packs(model, ws));
                Factors factors(model, ws, storage.data());
                std::vector<T> kept_q_next(nq_size), kept_v_next(nv_size), a(nv_size),
                    kept_q_bar(nv_size), kept_v_bar(nv_size), kept_tau_bar(nv_size),
                    scratch_q(nq_size), scratch_v(nv_size);
                simd::detail::step_keep_factors(model, ws, factors, in.state.q.data(),
                    in.state.v.data(), in.state.tau.data(), dt, wrenches, kept_contacts,
                    kept_q_next.data(), kept_v_next.data(), a.data());
                simd::detail::step(model, ws, q_other.data(), in.dv.data(), in.dtau.data(), dt,
                    static_cast<const T*>(nullptr),
                    static_cast<const articulus::ContactForces<T>*>(nullptr), scratch_q.data(),
                    scratch_v.data());
                simd::detail::step_vjp_from_factors(model, ws, factors, in.state.q.data(),
                    in.state.v.data(), in.state.tau.data(), a.data(), dt, kept_v_next.data(),
                    q_next_bar.data(), v_next_bar.data(), wrenches, kept_contacts,
                    kept_q_bar.data(), kept_v_bar.data(), kept_tau_bar.data());
                expect_close(label + " q_next", kept_q_next, q_next, relative_tolerance<T>());
                expect_close(label + " v_next", kept_v_next, v_next, relative_tolerance<T>());
                expect_close(label + " q_bar", kept_q_bar, q_bar, relative_tolerance<T>());
                expect_close(label + " v_bar", kept_v_bar, v_bar, relative_tolerance<T>());
                expect_close(label + " tau_bar", kept_tau_bar, tau_bar, relative_tolerance<T>());
                expect_close(
                    label + " contact force bar", kept_f_bar, f_bar, relative_tolerance<T>());
            }
        }
    }

    template <class T, int Width> void test_step_from_factors_models(int threads)
    {
        using articulus_test::contact_parity::with_contact_frames;
        test_step_from_factors<T, Width>(with_contact_frames(make_mixed_joint_model<T>()), threads);
        test_step_from_factors<T, Width>(
            with_contact_frames(models::hinge_ball_free_chain<T>()), threads);
        test_step_from_factors<T, Width>(with_contact_frames(models::branching_tree<T>()), threads);
        test_step_from_factors<T, Width>(
            with_contact_frames(simd_mimic::make_model<T>(true)), threads);
    }

    // simd::step_derivatives and simd::constrained_step_derivatives match scalar lane-by-lane.
    template <class T, int Width> void test_step_derivatives_parity()
    {
        namespace simd = articulus::simd;
        auto model = models::floating_hinge<T>();
        const int foot = model.add_frame("foot_sd", model.num_bodies() - 1,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.1) } });
        const articulus::ContactSet<T> set(
            model, { { foot, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const int batch = 2 * Width + 1;
        const int nq = model.nq(), nv = model.nv(), mc = set.force_dimension();
        const std::size_t N = static_cast<std::size_t>(nv), M = static_cast<std::size_t>(mc);
        const T dt = T(0.01);

        std::mt19937_64 rng(7301);
        std::uniform_real_distribution<T> dist(T(-0.5), T(0.5));
        std::vector<T> q(static_cast<std::size_t>(batch) * nq),
            v(static_cast<std::size_t>(batch) * nv), tau(static_cast<std::size_t>(batch) * nv);
        for (int r = 0; r < batch; ++r) {
            articulus::random_configuration(model, rng, q.data() + r * nq);
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = dist(rng);
            tau[i] = dist(rng);
        }

        simd::Workspace<T, Width> sws(model, batch, 2);
        std::vector<T> qn(q.size()), vn(v.size()), lam(static_cast<std::size_t>(batch) * mc);
        std::vector<T> dqq(batch * N * N), dqv(batch * N * N), dqt(batch * N * N);
        std::vector<T> dvq(batch * N * N), dvv(batch * N * N), dvt(batch * N * N);
        simd::step_derivatives(model, sws, q.data(), v.data(), tau.data(), dt, qn.data(), vn.data(),
            dqq.data(), dqv.data(), dqt.data(), dvq.data(), dvv.data(), dvt.data());

        articulus::Workspace<T> ws(model);
        articulus::DerivativeWorkspace<T> dws(model);
        articulus::JvpWorkspace<T> jws(model);
        std::vector<T> r_qn(q.size()), r_vn(v.size());
        std::vector<T> r_dqq(batch * N * N), r_dqv(batch * N * N), r_dqt(batch * N * N);
        std::vector<T> r_dvq(batch * N * N), r_dvv(batch * N * N), r_dvt(batch * N * N);
        for (int r = 0; r < batch; ++r) {
            articulus::step_derivatives(model, ws, dws, q.data() + r * nq, v.data() + r * nv,
                tau.data() + r * nv, dt, r_qn.data() + r * nq, r_vn.data() + r * nv,
                r_dqq.data() + r * N * N, r_dqv.data() + r * N * N, r_dqt.data() + r * N * N,
                r_dvq.data() + r * N * N, r_dvv.data() + r * N * N, r_dvt.data() + r * N * N);
        }
        const double tol = std::is_same_v<T, float> ? 5e-4 : 1e-10;
        expect_all_near_relative(qn, r_qn, tol, "simd step_derivatives q_next");
        expect_all_near_relative(vn, r_vn, tol, "simd step_derivatives v_next");
        expect_all_near_relative(dqq, r_dqq, tol, "simd step_derivatives dq_dq");
        expect_all_near_relative(dqv, r_dqv, tol, "simd step_derivatives dq_dv");
        expect_all_near_relative(dqt, r_dqt, tol, "simd step_derivatives dq_dtau");
        expect_all_near_relative(dvq, r_dvq, tol, "simd step_derivatives dv_dq");
        expect_all_near_relative(dvv, r_dvv, tol, "simd step_derivatives dv_dv");
        expect_all_near_relative(dvt, r_dvt, tol, "simd step_derivatives dv_dtau");

        articulus::ConstraintSettings<T> settings;
        settings.solver = articulus::ConstraintSolver::Direct;
        std::vector<T> dlq(batch * M * N), dlv(batch * M * N), dlt(batch * M * N);
        std::vector<T> r_lam(lam.size()), r_dlq(batch * M * N), r_dlv(batch * M * N),
            r_dlt(batch * M * N);
        simd::constrained_step_derivatives(model, sws, set, q.data(), v.data(), tau.data(), dt,
            settings, qn.data(), vn.data(), lam.data(), dqq.data(), dqv.data(), dqt.data(),
            dvq.data(), dvv.data(), dvt.data(), dlq.data(), dlv.data(), dlt.data());
        for (int r = 0; r < batch; ++r) {
            articulus::constrained_step_derivatives(model, ws, dws, jws, set, q.data() + r * nq,
                v.data() + r * nv, tau.data() + r * nv, dt, settings, r_qn.data() + r * nq,
                r_vn.data() + r * nv, r_lam.data() + r * mc, r_dqq.data() + r * N * N,
                r_dqv.data() + r * N * N, r_dqt.data() + r * N * N, r_dvq.data() + r * N * N,
                r_dvv.data() + r * N * N, r_dvt.data() + r * N * N, r_dlq.data() + r * M * N,
                r_dlv.data() + r * M * N, r_dlt.data() + r * M * N);
        }
        const double ctol = std::is_same_v<T, float> ? 2e-3 : 1e-9;
        expect_all_near_relative(qn, r_qn, ctol, "simd constrained_step_derivatives q_next");
        expect_all_near_relative(vn, r_vn, ctol, "simd constrained_step_derivatives v_next");
        expect_all_near_relative(lam, r_lam, ctol, "simd constrained_step_derivatives lambda");
        expect_all_near_relative(dqq, r_dqq, ctol, "simd constrained_step_derivatives dq_dq");
        expect_all_near_relative(dqv, r_dqv, ctol, "simd constrained_step_derivatives dq_dv");
        expect_all_near_relative(dqt, r_dqt, ctol, "simd constrained_step_derivatives dq_dtau");
        expect_all_near_relative(dvq, r_dvq, ctol, "simd constrained_step_derivatives dv_dq");
        expect_all_near_relative(dvv, r_dvv, ctol, "simd constrained_step_derivatives dv_dv");
        expect_all_near_relative(dvt, r_dvt, ctol, "simd constrained_step_derivatives dv_dtau");
        expect_all_near_relative(dlq, r_dlq, ctol, "simd constrained_step_derivatives dlam_dq");
        expect_all_near_relative(dlv, r_dlv, ctol, "simd constrained_step_derivatives dlam_dv");
        expect_all_near_relative(dlt, r_dlt, ctol, "simd constrained_step_derivatives dlam_dtau");
    }

    TestCases cases()
    {
        constexpr int float_width = articulus::simd::native_width_v<float>;
        constexpr int double_width = articulus::simd::native_width_v<double>;
        return {
            { "step<double, native>", [] { test_all<double, double_width>(1); } },
            { "step_derivatives<double, native>",
                [] { test_step_derivatives_parity<double, double_width>(); } },
            { "step_derivatives<float, native>",
                [] { test_step_derivatives_parity<float, float_width>(); } },
            { "step_from_factors<double, native, 3 threads>",
                [] { test_step_from_factors_models<double, double_width>(3); } },
            { "step_from_factors<double, 1>", [] { test_step_from_factors_models<double, 1>(1); } },
            { "step_from_factors<float, native>",
                [] { test_step_from_factors_models<float, float_width>(1); } },
            { "step<double, native, 3 threads>", [] { test_all<double, double_width>(3); } },
            { "step<double, 1>", [] { test_all<double, 1>(1); } },
            { "step<float, native>", [] { test_all<float, float_width>(1); } },
        };
    }

} // namespace articulus_test::simd_step
