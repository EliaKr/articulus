#include <articulus/cuda.hpp>

#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "../support/constrained_parity.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/indefinite_models.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/test_runner.hpp"

using namespace articulus_test;
using namespace articulus_test::contact_parity;
using namespace articulus_test::constrained_parity;

namespace
{

    namespace cu = articulus::cuda;

    // Every constrained function on the device, returned robot-major.
    template <class T>
    Results<T> device_results(const cu::DeviceModel<T>& device, cu::Batch<T>& batch,
        const articulus::Model<T>& model, const Case& c, const ContactInputs<T>& in,
        const std::vector<T>& references)
    {
        const Inputs<T>& b = in.base;
        const int size = b.batch, nv = b.nv, dim = in.dimension;
        const auto wait = [] { cu::detail::check(cudaDeviceSynchronize(), "constrained tests"); };
        const articulus::ContactSet<T> set(model, c.contacts);
        articulus::BatchState<T> state(model, size);
        state.q = b.q;
        state.v = b.v;
        state.a = b.a;
        state.tau = in.tau;
        batch.upload_state(state);
        batch.upload_tau(state);
        batch.upload_contacts(set);
        // Forces the batch holds for the inverse dynamics: the constrained dynamics ignore them.
        batch.upload_contact_forces(in.lambda);
        batch.upload_dq(b.dq);
        batch.upload_dv(b.dv);
        batch.upload_dtau(in.dtau);
        const ConstraintSettings<T> settings = settings_of<T>(c.baumgarte, c.solver);
        DeviceArray<T> refs(references), a_bar(b.y_bar), lambda_bar(in.r_bar);
        const T* refs_data = c.baumgarte ? refs.data : nullptr;

        std::map<std::string, DeviceArray<T>> arrays;
        const auto slot = [&](const char* name, int size_per_robot) -> T* {
            auto [it, inserted]
                = arrays.emplace(std::piecewise_construct, std::forward_as_tuple(name),
                    std::forward_as_tuple(static_cast<std::size_t>(size_per_robot) * size));
            return it->second.data;
        };
        const T e = T(0.3);
        cu::constrained_aba(device, batch, settings, slot("a", nv), slot("lambda", dim), refs_data);
        cu::constrained_aba_jvp(device, batch, settings, slot("jvp_a", nv), slot("jvp_lambda", dim),
            slot("jvp_da", nv), slot("jvp_dlambda", dim), refs_data);
        cu::constrained_aba_vjp(device, batch, settings, a_bar.data, lambda_bar.data,
            slot("vjp_a", nv), slot("vjp_lambda", dim), slot("vjp_q", nv), slot("vjp_v", nv),
            slot("vjp_tau", nv), refs_data);
        cu::constrained_aba_derivatives(device, batch, settings, slot("d_a", nv),
            slot("d_lambda", dim), slot("da_dq", nv * nv), slot("da_dv", nv * nv),
            slot("da_dtau", nv * nv), slot("dl_dq", dim * nv), slot("dl_dv", dim * nv),
            slot("dl_dtau", dim * nv), refs_data);
        cu::impulse_dynamics(device, batch, e, settings, slot("v_plus", nv), slot("impulse", dim));
        cu::impulse_dynamics_jvp(device, batch, e, settings, slot("ijvp_v", nv),
            slot("ijvp_i", dim), slot("ijvp_dv", nv), slot("ijvp_di", dim));
        cu::impulse_dynamics_vjp(device, batch, e, settings, a_bar.data, lambda_bar.data,
            slot("ivjp_v", nv), slot("ivjp_i", dim), slot("ivjp_q", nv), slot("ivjp_vbar", nv));
        cu::impulse_dynamics_derivatives(device, batch, e, settings, slot("id_v", nv),
            slot("id_i", dim), slot("dvp_dq", nv * nv), slot("dvp_dv", nv * nv),
            slot("di_dq", dim * nv), slot("di_dv", dim * nv));
        cu::delassus(device, batch, slot("G", dim * dim), T(0.1));
        wait();
        Results<T> out;
        for (auto& [name, array] : arrays) {
            out[name] = array.download();
        }
        // The dense derivatives leave the batch's state as it was.
        std::vector<T> v_after;
        batch.download(batch.v_data(), v_after);
        expect(v_after == state.v, "the dense derivatives restore the batch's velocities");
        batch.clear_contacts();
        return out;
    }

    template <class T>
    void compare(const articulus::Model<T>& model, cu::Batch<T>& batch,
        const cu::DeviceModel<T>& device, const std::vector<articulus::Model<T>>& models,
        const Case& c, const std::string& label)
    {
        const articulus::ContactSet<T> set(model, c.contacts);
        const int size = batch.batch_size();
        const ContactInputs<T> in(model, size, set.force_dimension(), 71);
        const std::vector<T> references
            = references_of<T>(size, static_cast<int>(c.contacts.size()), 72);
        // The direct solver solves the dense Delassus system (condition ~4e3..6e3 on the
        // floating_hinge states; at size=33 robot 26 cancels |ijvp_di| ~ 1.4e3 down to
        // |ijvp_dv| ~ 0.11), so last-bit FMA differences between CUDA and the x86 scalar oracle
        // reach ~2.4e-2 in float on ijvp_dv / dvp_dq (double agrees to < 1e-9).
        const T solve_tolerance = (sizeof(T) < 8 && c.solver == articulus::ConstraintSolver::Direct)
            ? T(3e-2)
            : tolerance_of<T>();
        expect_constrained_match(oracle(models, c, in, references),
            device_results(device, batch, model, c, in, references), size, label, solve_tolerance);
    }

    // floating: 0 for a fixed base, 1 for a point at the base, 2 for a wrench.
    template <class T> void test_shared(const articulus::Model<T>& base, int floating, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const std::vector<articulus::Model<T>> models(size, model);
        compare(model, batch, device, models,
            case_of(
                model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false),
            "plain");
        compare(model, batch, device, models,
            case_of(
                model, floating, ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, true),
            "Baumgarte");
        Case direct = case_of(
            model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, true);
        direct.solver = articulus::ConstraintSolver::Direct;
        compare(model, batch, device, models, direct, "direct");
    }

    template <class T> void test_per_robot(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const auto parameters = per_robot::make_parameters(model, size);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        batch.upload_inertias(parameters.inertias);
        batch.upload_gravity(parameters.gravity);
        compare(model, batch, device, parameters.models,
            case_of(model, 0, ReferenceFrame::World, ReferenceFrame::Local, true),
            "per-robot inertia and gravity");
    }

    // A wrench and a point at the base, both in world axes: redundant contacts.
    template <class T> void test_redundant(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const std::vector<articulus::Model<T>> models(size, model);
        const int middle = model.frame_index("contact_middle");
        for (const auto solver :
            { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
            const Case c { { { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                               { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
                false, solver };
            compare(model, batch, device, models, c,
                solver == articulus::ConstraintSolver::Direct ? "redundant direct"
                                                              : "redundant recursive");
        }
    }

    // The status of every robot, and a call without a set refused.
    template <class T> void test_status(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        const int size = 9;
        cu::Batch<T> batch(device, size);
        const Case c
            = case_of(model, 0, ReferenceFrame::LocalWorldAligned, ReferenceFrame::Local, false);
        const articulus::ContactSet<T> set(model, c.contacts);
        const ContactInputs<T> in(model, size, set.force_dimension(), 74);
        articulus::BatchState<T> state(model, size);
        state.q = in.base.q;
        state.v = in.base.v;
        state.tau = in.tau;
        batch.upload_state(state);
        batch.upload_tau(state);
        DeviceArray<T> a(static_cast<std::size_t>(model.nv()) * size),
            lambda(static_cast<std::size_t>(set.force_dimension()) * size);
        expect_throws_as<std::logic_error>(
            [&] {
                cu::constrained_aba(device, batch, ConstraintSettings<T> { }, a.data, lambda.data);
            },
            "the constrained dynamics need a set");
        batch.upload_contacts(set);
        const ConstraintSettings<T> settings { };
        cu::constrained_aba(device, batch, settings, a.data, lambda.data);
        std::vector<int> iterations;
        std::vector<T> residuals;
        batch.download_constraint_status(iterations, residuals);
        for (int robot = 0; robot < size; ++robot) {
            expect(iterations[static_cast<std::size_t>(robot)] <= settings.max_iterations,
                "within the iteration limit");
            expect(residuals[static_cast<std::size_t>(robot)] >= T(0), "a residual per robot");
        }
    }

    // Warm start from the caller's device array: from each robot's solution no robot refines
    // (double), and from a perturbed guess every robot gets the cold solution; the impulses too.
    template <class T> void test_warm_start(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        const int size = 9, nv = model.nv();
        cu::Batch<T> batch(device, size);
        const Case c
            = case_of(model, 1, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        const articulus::ContactSet<T> set(model, c.contacts);
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, size, dim, 77);
        articulus::BatchState<T> state(model, size);
        state.q = in.base.q;
        state.v = in.base.v;
        state.tau = in.tau;
        batch.upload_state(state);
        batch.upload_tau(state);
        batch.upload_contacts(set);
        const std::vector<T> noise = in.r_bar;
        // Two converged solves differ in their forces by about the tolerance over the Delassus
        // matrix's smallest eigenvalue: in float on this model (condition about 4e3) up to 3% of
        // the impulses (measured), while the velocities and accelerations agree to 0.5%.
        const T accuracy = sizeof(T) == 8 ? T(1e-7) : T(5e-2);
        const auto close
            = [&](const std::vector<T>& got, const std::vector<T>& want, const char* what) {
                  expect_all_near_relative(got, want, static_cast<double>(accuracy), what);
              };
        const auto no_refinement = [&](const char* what) {
            std::vector<int> iterations;
            std::vector<T> residuals;
            batch.download_constraint_status(iterations, residuals);
            for (const int count : iterations) {
                expect(sizeof(T) != 8 || count == 0, what);
            }
        };
        ConstraintSettings<T> cold { }, warm { };
        warm.warm_start = true;
        for (const bool impulses : { false, true }) {
            const std::size_t N = static_cast<std::size_t>(nv) * size,
                              M = static_cast<std::size_t>(dim) * size;
            DeviceArray<T> x(N), forces(M), x_warm(N);
            const auto solve = [&](const ConstraintSettings<T>& settings, T* out, T* values) {
                if (impulses) {
                    cu::impulse_dynamics(device, batch, T(0.2), settings, out, values);
                } else {
                    cu::constrained_aba(device, batch, settings, out, values);
                }
                cu::detail::check(cudaDeviceSynchronize(), "warm start");
            };
            solve(cold, x.data, forces.data);
            const std::vector<T> x_cold = x.download(), forces_cold = forces.download();
            DeviceArray<T> guess(forces_cold);
            solve(warm, x_warm.data, guess.data);
            no_refinement("CUDA warm start from the solution: no refinement");
            close(x_warm.download(), x_cold, "CUDA warm start from the solution: outputs");
            close(guess.download(), forces_cold, "CUDA warm start from the solution: forces");
            std::vector<T> perturbed = forces_cold;
            for (std::size_t i = 0; i < M; ++i) {
                perturbed[i] += T(2) * noise[i];
            }
            DeviceArray<T> moved(perturbed);
            solve(warm, x_warm.data, moved.data);
            close(x_warm.download(), x_cold, "CUDA perturbed warm start: outputs");
            close(moved.download(), forces_cold, "CUDA perturbed warm start: forces");
        }
        batch.clear_contacts();
    }

    // The kept-factor pair (algorithm/cuda/detail/constrained_factors.hpp) must give
    // constrained_aba()'s a and lambda and constrained_aba_vjp()'s cotangents, with the batch's
    // state and workspace overwritten by another solve between the two halves (as the SIMD
    // test_kept_factors: equal with a fixed mu, to the solve's accuracy with an adaptive one).
    template <class T>
    void check_kept_factors(const articulus::Model<T>& model, cu::Batch<T>& batch,
        const cu::DeviceModel<T>& device, const Case& c, const ConstraintSettings<T>& settings,
        T tolerance, const std::string& label)
    {
        const articulus::ContactSet<T> set(model, c.contacts);
        const int size = batch.batch_size(), nv = model.nv(), dim = set.force_dimension();
        const ContactInputs<T> in(model, size, dim, 91);
        const ContactInputs<T> other(model, size, dim, 92);
        const auto upload = [&](const ContactInputs<T>& values) {
            articulus::BatchState<T> state(model, size);
            state.q = values.base.q;
            state.v = values.base.v;
            state.tau = values.tau;
            batch.upload_state(state);
            batch.upload_tau(state);
        };
        batch.upload_contacts(set);
        const std::vector<T> references
            = references_of<T>(size, static_cast<int>(c.contacts.size()), 72);
        DeviceArray<T> refs(references), a_bar(in.dtau), lambda_bar(in.r_bar);
        const T* refs_data = c.baumgarte ? refs.data : nullptr;
        const std::size_t n = static_cast<std::size_t>(nv) * size;
        const std::size_t m = static_cast<std::size_t>(dim) * size;
        DeviceArray<T> a(n), lambda(m), q_bar(n), v_bar(n), tau_bar(n);
        upload(in);
        cu::constrained_aba_vjp(device, batch, settings, a_bar.data, lambda_bar.data, a.data,
            lambda.data, q_bar.data, v_bar.data, tau_bar.data, refs_data);

        DeviceArray<T> kept(cu::detail::aba_factor_layout(batch).entries() + size);
        DeviceArray<T> a_kept(n), lambda_kept(m), a_other(n), lambda_other(m);
        DeviceArray<T> q_bar_kept(n), v_bar_kept(n), tau_bar_kept(n);
        cu::detail::constrained_aba_keep_factors(
            device, batch, settings, a_kept.data, lambda_kept.data, refs_data, kept.data, nullptr);
        upload(other);
        cu::constrained_aba(device, batch, settings, a_other.data, lambda_other.data, refs_data);
        upload(in);
        cu::detail::constrained_aba_vjp_from_factors(device, batch, settings, a_bar.data,
            lambda_bar.data, lambda_kept.data, q_bar_kept.data, v_bar_kept.data, tau_bar_kept.data,
            refs_data, kept.data, nullptr);
        const auto close
            = [&](const DeviceArray<T>& actual, const DeviceArray<T>& expected, const char* name) {
                  const std::vector<T> x = actual.download(), y = expected.download();
                  for (std::size_t i = 0; i < x.size(); ++i) {
                      const T scale = T(1) + std::abs(y[i]);
                      expect_near(x[i], y[i], tolerance * scale,
                          label + " CUDA kept " + name + "[" + std::to_string(i) + "]");
                  }
              };
        close(a_kept, a, "a");
        close(lambda_kept, lambda, "lambda");
        close(q_bar_kept, q_bar, "q_bar");
        close(v_bar_kept, v_bar, "v_bar");
        close(tau_bar_kept, tau_bar, "tau_bar");
        batch.clear_contacts();
    }

    // The kept-factor step pair against constrained_step and constrained_step_vjp, every
    // cotangent, the batch overwritten in between.
    template <class T>
    void check_kept_step(const articulus::Model<T>& model, cu::Batch<T>& batch,
        const cu::DeviceModel<T>& device, const Case& c, const ConstraintSettings<T>& settings,
        T tolerance, const std::string& label)
    {
        const articulus::ContactSet<T> set(model, c.contacts);
        const int size = batch.batch_size(), nv = model.nv(), nq = model.nq();
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, size, dim, 95);
        const ContactInputs<T> other(model, size, dim, 96);
        const auto upload = [&](const ContactInputs<T>& values) {
            articulus::BatchState<T> state(model, size);
            state.q = values.base.q;
            state.v = values.base.v;
            state.tau = values.tau;
            batch.upload_state(state);
            batch.upload_tau(state);
        };
        batch.upload_contacts(set);
        const T dt = T(0.01);
        const std::size_t n = static_cast<std::size_t>(nv) * size;
        const std::size_t m = static_cast<std::size_t>(dim) * size;
        DeviceArray<T> q_next_bar(in.base.dq), v_next_bar(in.base.dv), lambda_bar(in.r_bar);
        DeviceArray<T> q_next(static_cast<std::size_t>(nq) * size), v_next(n), lambda(m);
        DeviceArray<T> lambda_out(m), q_bar(n), v_bar(n), tau_bar(n);
        upload(in);
        cu::constrained_step(device, batch, settings, dt, q_next.data, v_next.data, lambda.data,
            static_cast<const T*>(nullptr));
        upload(in);
        cu::constrained_step_vjp(device, batch, settings, dt, v_next.data, q_next_bar.data,
            v_next_bar.data, lambda_bar.data, lambda_out.data, q_bar.data, v_bar.data, tau_bar.data,
            static_cast<const T*>(nullptr));

        DeviceArray<T> kept(cu::detail::aba_factor_layout(batch).entries() + size);
        DeviceArray<T> q_next_kept(static_cast<std::size_t>(nq) * size), v_next_kept(n),
            lambda_kept(m), a_other(n), lambda_other(m), q_bar_kept(n), v_bar_kept(n),
            tau_bar_kept(n);
        upload(in);
        cu::detail::constrained_step_keep_factors(device, batch, settings, dt, q_next_kept.data,
            v_next_kept.data, lambda_kept.data, static_cast<const T*>(nullptr), kept.data, nullptr);
        upload(other);
        cu::constrained_aba(device, batch, settings, a_other.data, lambda_other.data,
            static_cast<const T*>(nullptr));
        upload(in);
        cu::detail::constrained_step_vjp_from_factors(device, batch, settings, dt, v_next_kept.data,
            q_next_bar.data, v_next_bar.data, lambda_bar.data, lambda_kept.data, q_bar_kept.data,
            v_bar_kept.data, tau_bar_kept.data, static_cast<const T*>(nullptr), kept.data, nullptr);
        const auto close
            = [&](const DeviceArray<T>& actual, const DeviceArray<T>& expected, const char* name) {
                  const std::vector<T> x = actual.download(), y = expected.download();
                  for (std::size_t i = 0; i < x.size(); ++i) {
                      const T scale = T(1) + std::abs(y[i]);
                      expect_near(x[i], y[i], tolerance * scale,
                          label + " CUDA kept step " + name + "[" + std::to_string(i) + "]");
                  }
              };
        close(q_next_kept, q_next, "q_next");
        close(v_next_kept, v_next, "v_next");
        close(lambda_kept, lambda, "lambda");
        close(q_bar_kept, q_bar, "q_bar");
        close(v_bar_kept, v_bar, "v_bar");
        close(tau_bar_kept, tau_bar, "tau_bar");
        batch.clear_contacts();
    }

    // The kept-factor impulse pair against impulse_dynamics_vjp, the batch overwritten in
    // between.
    template <class T>
    void check_kept_impulses(const articulus::Model<T>& model, cu::Batch<T>& batch,
        const cu::DeviceModel<T>& device, const Case& c, const ConstraintSettings<T>& settings,
        T tolerance, const std::string& label)
    {
        const articulus::ContactSet<T> set(model, c.contacts);
        const int size = batch.batch_size(), nv = model.nv(), dim = set.force_dimension();
        const ContactInputs<T> in(model, size, dim, 97);
        const ContactInputs<T> other(model, size, dim, 98);
        const auto upload = [&](const ContactInputs<T>& values) {
            articulus::BatchState<T> state(model, size);
            state.q = values.base.q;
            state.v = values.base.v;
            batch.upload_state(state);
        };
        batch.upload_contacts(set);
        const T e = T(0.3);
        const std::size_t n = static_cast<std::size_t>(nv) * size;
        const std::size_t m = static_cast<std::size_t>(dim) * size;
        DeviceArray<T> v_plus_bar(in.dtau), impulse_bar(in.r_bar);
        DeviceArray<T> v_plus(n), impulse(m), q_bar(n), v_bar(n);
        upload(in);
        cu::impulse_dynamics_vjp(device, batch, e, settings, v_plus_bar.data, impulse_bar.data,
            v_plus.data, impulse.data, q_bar.data, v_bar.data);

        DeviceArray<T> kept(cu::detail::aba_factor_layout(batch).entries() + size);
        DeviceArray<T> v_plus_kept(n), impulse_kept(m), v_other(n), i_other(m), q_bar_kept(n),
            v_bar_kept(n);
        cu::detail::impulse_dynamics_keep_factors(
            device, batch, e, settings, v_plus_kept.data, impulse_kept.data, kept.data, nullptr);
        upload(other);
        cu::impulse_dynamics(device, batch, e, settings, v_other.data, i_other.data);
        upload(in);
        cu::detail::impulse_dynamics_vjp_from_factors(device, batch, e, settings, v_plus_bar.data,
            impulse_bar.data, impulse_kept.data, q_bar_kept.data, v_bar_kept.data, kept.data,
            nullptr);
        const auto close
            = [&](const DeviceArray<T>& actual, const DeviceArray<T>& expected, const char* name) {
                  const std::vector<T> x = actual.download(), y = expected.download();
                  for (std::size_t i = 0; i < x.size(); ++i) {
                      const T scale = T(1) + std::abs(y[i]);
                      expect_near(x[i], y[i], tolerance * scale,
                          label + " CUDA kept impulses " + name + "[" + std::to_string(i) + "]");
                  }
              };
        close(v_plus_kept, v_plus, "v_plus");
        close(impulse_kept, impulse, "impulse");
        close(q_bar_kept, q_bar, "q_bar");
        close(v_bar_kept, v_bar, "v_bar");
        batch.clear_contacts();
    }

    template <class T>
    void test_kept_factors(const articulus::Model<T>& base, int floating, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const T fixed = sizeof(T) == 8 ? T(1e-9) : T(2e-3);
        const T adaptive = sizeof(T) == 8 ? T(1e-6) : T(2e-2);
        const Case plain = case_of(
            model, floating, ReferenceFrame::LocalWorldAligned, ReferenceFrame::World, false);
        const Case baumgarte = case_of(
            model, floating, ReferenceFrame::Local, ReferenceFrame::LocalWorldAligned, true);
        check_kept_factors(model, batch, device, plain, settings_of<T>(false), fixed, "fixed mu");
        check_kept_factors(
            model, batch, device, baumgarte, settings_of<T>(true), fixed, "Baumgarte");
        check_kept_factors(
            model, batch, device, plain, ConstraintSettings<T> { }, adaptive, "adaptive mu");
        check_kept_step(model, batch, device, plain, settings_of<T>(false), fixed, "fixed mu");
        check_kept_step(
            model, batch, device, plain, ConstraintSettings<T> { }, adaptive, "adaptive mu");
        check_kept_impulses(model, batch, device, plain, settings_of<T>(false), fixed, "fixed mu");
        check_kept_impulses(
            model, batch, device, plain, ConstraintSettings<T> { }, adaptive, "adaptive mu");
    }

    // Direct solver: kept dense factors (DirectFactorLayout) AND VJP-from-solution against the
    // plain direct VJPs for constrained_aba, constrained_step and impulse_dynamics, with the batch
    // overwritten in between, kept-buffer immutability check, and mutation check.
    template <class T>
    void check_direct_kept_and_solution(const articulus::Model<T>& model, cu::Batch<T>& batch,
        const cu::DeviceModel<T>& device, const Case& c, const ConstraintSettings<T>& settings,
        T tolerance, const std::string& label, bool check_mutation = false)
    {
        const articulus::ContactSet<T> set(model, c.contacts);
        const int size = batch.batch_size(), nv = model.nv(), nq = model.nq();
        const int dim = set.force_dimension();
        const ContactInputs<T> in(model, size, dim, 101);
        const ContactInputs<T> other(model, size, dim, 102);
        const auto upload = [&](const ContactInputs<T>& values) {
            articulus::BatchState<T> state(model, size);
            state.q = values.base.q;
            state.v = values.base.v;
            state.tau = values.tau;
            batch.upload_state(state);
            batch.upload_tau(state);
        };
        batch.upload_contacts(set);
        const std::vector<T> references
            = references_of<T>(size, static_cast<int>(c.contacts.size()), 72);
        DeviceArray<T> refs(references), a_bar(in.dtau), lambda_bar(in.r_bar);
        const T* refs_data = c.baumgarte ? refs.data : nullptr;
        const std::size_t n = static_cast<std::size_t>(nv) * size;
        const std::size_t m = static_cast<std::size_t>(dim) * size;
        const std::size_t kept_size = cu::detail::direct_factor_layout(device, batch).entries();
        const auto close
            = [&](const DeviceArray<T>& actual, const DeviceArray<T>& expected, const char* name) {
                  const std::vector<T> x = actual.download(), y = expected.download();
                  if constexpr (sizeof(T) == 8) {
                      for (std::size_t i = 0; i < x.size(); ++i) {
                          const T scale = T(1) + std::abs(y[i]);
                          expect_near(x[i], y[i], tolerance * scale,
                              label + " CUDA direct " + name + "[" + std::to_string(i) + "]");
                      }
                  } else {
                      // Normwise per-robot scaling in float: on floating_hinge (size=33),
                      // robots 1 and 7 have ||v_bar|| ~ 9e3 alongside ~0.1 entries, so a single
                      // float ULP (~1e-7 relative) across differently fused kernels is ~1e-3.
                      const std::size_t entries = x.size() / static_cast<std::size_t>(size);
                      for (int robot = 0; robot < size; ++robot) {
                          const std::size_t base = static_cast<std::size_t>(robot) * entries;
                          T scale = T(1);
                          for (std::size_t k = 0; k < entries; ++k) {
                              scale = std::max(scale, T(1) + std::abs(y[base + k]));
                          }
                          for (std::size_t k = 0; k < entries; ++k) {
                              const std::size_t i = base + k;
                              expect_near(x[i], y[i], tolerance * scale,
                                  label + " CUDA direct " + name + "[" + std::to_string(i) + "]");
                          }
                      }
                  }
              };

        // 1. constrained_aba
        DeviceArray<T> a(n), lambda(m), q_bar(n), v_bar(n), tau_bar(n);
        upload(in);
        cu::constrained_aba_vjp(device, batch, settings, a_bar.data, lambda_bar.data, a.data,
            lambda.data, q_bar.data, v_bar.data, tau_bar.data, refs_data);
        // 1a. From solution (A1)
        DeviceArray<T> q_sol(n), v_sol(n), tau_sol(n);
        cu::detail::direct_constrained_aba_vjp_from_solution(device, batch, settings, a_bar.data,
            lambda_bar.data, a.data, lambda.data, q_sol.data, v_sol.data, tau_sol.data, refs_data,
            nullptr);
        close(q_sol, q_bar, "sol q_bar");
        close(v_sol, v_bar, "sol v_bar");
        close(tau_sol, tau_bar, "sol tau_bar");
        // 1b. From kept dense factors (A2)
        DeviceArray<T> kept(kept_size);
        DeviceArray<T> a_kept(n), lambda_kept(m), a_other(n), lambda_other(m);
        DeviceArray<T> q_kept(n), v_kept(n), tau_kept(n);
        upload(in);
        cu::detail::constrained_aba_keep_factors(
            device, batch, settings, a_kept.data, lambda_kept.data, refs_data, kept.data, nullptr);
        const std::vector<T> snapshot = kept.download();
        upload(other);
        cu::constrained_aba(device, batch, settings, a_other.data, lambda_other.data, refs_data);
        upload(in);
        cu::detail::constrained_aba_vjp_from_factors(device, batch, settings, a_bar.data,
            lambda_bar.data, lambda_kept.data, q_kept.data, v_kept.data, tau_kept.data, refs_data,
            kept.data, nullptr);
        close(a_kept, a, "kept a");
        close(lambda_kept, lambda, "kept lambda");
        close(q_kept, q_bar, "kept q_bar");
        close(v_kept, v_bar, "kept v_bar");
        close(tau_kept, tau_bar, "kept tau_bar");
        const std::vector<T> after = kept.download();
        expect(std::memcmp(snapshot.data(), after.data(), snapshot.size() * sizeof(T)) == 0,
            label + " CUDA direct kept buffer was mutated by backward");
        if (check_mutation && kept_size > static_cast<std::size_t>(size) * 2) {
            std::vector<T> corrupted = snapshot;
            for (int r = 0; r < size; ++r) {
                corrupted[static_cast<std::size_t>(size) + r] = T(1000);
            }
            DeviceArray<T> kept_bad(corrupted);
            DeviceArray<T> q_mut(n), v_mut(n), tau_mut(n);
            cu::detail::constrained_aba_vjp_from_factors(device, batch, settings, a_bar.data,
                lambda_bar.data, lambda_kept.data, q_mut.data, v_mut.data, tau_mut.data, refs_data,
                kept_bad.data, nullptr);
            const std::vector<T> ref_t = tau_kept.download(), mut_t = tau_mut.download();
            T max_delta { };
            for (std::size_t i = 0; i < n; ++i) {
                max_delta = std::max(max_delta, std::abs(mut_t[i] - ref_t[i]));
            }
            expect(max_delta > T(1e-4), label + " CUDA direct kept mutation did not change output");
        }

        // 2. constrained_step
        const T dt = T(0.01);
        DeviceArray<T> q_next_bar(in.base.dq), v_next_bar(in.base.dv);
        DeviceArray<T> q_next(static_cast<std::size_t>(nq) * size), v_next(n), lam_step(m);
        DeviceArray<T> lam_step_out(m), qs_bar(n), vs_bar(n), ts_bar(n);
        upload(in);
        cu::constrained_step(
            device, batch, settings, dt, q_next.data, v_next.data, lam_step.data, refs_data);
        upload(in);
        cu::constrained_step_vjp(device, batch, settings, dt, v_next.data, q_next_bar.data,
            v_next_bar.data, lambda_bar.data, lam_step_out.data, qs_bar.data, vs_bar.data,
            ts_bar.data, refs_data);
        // 2a. Step from solution
        DeviceArray<T> qs_sol(n), vs_sol(n), ts_sol(n);
        upload(in);
        cu::detail::direct_constrained_step_vjp_from_solution(device, batch, settings, dt, a.data,
            v_next.data, q_next_bar.data, v_next_bar.data, lambda_bar.data, lam_step.data,
            qs_sol.data, vs_sol.data, ts_sol.data, refs_data, nullptr);
        close(qs_sol, qs_bar, "step sol q_bar");
        close(vs_sol, vs_bar, "step sol v_bar");
        close(ts_sol, ts_bar, "step sol tau_bar");
        // 2b. Step from kept dense factors
        DeviceArray<T> qn_k(static_cast<std::size_t>(nq) * size), vn_k(n), lam_k(m);
        DeviceArray<T> qs_k(n), vs_k(n), ts_k(n);
        upload(in);
        cu::detail::constrained_step_keep_factors(device, batch, settings, dt, qn_k.data, vn_k.data,
            lam_k.data, refs_data, kept.data, nullptr);
        upload(other);
        cu::constrained_aba(device, batch, settings, a_other.data, lambda_other.data, refs_data);
        upload(in);
        cu::detail::constrained_step_vjp_from_factors(device, batch, settings, dt, vn_k.data,
            q_next_bar.data, v_next_bar.data, lambda_bar.data, lam_k.data, qs_k.data, vs_k.data,
            ts_k.data, refs_data, kept.data, nullptr);
        close(qn_k, q_next, "step kept q_next");
        close(vn_k, v_next, "step kept v_next");
        close(lam_k, lam_step, "step kept lambda");
        close(qs_k, qs_bar, "step kept q_bar");
        close(vs_k, vs_bar, "step kept v_bar");
        close(ts_k, ts_bar, "step kept tau_bar");

        // 3. impulse_dynamics
        const T e = T(0.3);
        DeviceArray<T> vp(n), imp(m), qi_bar(n), vi_bar(n);
        upload(in);
        cu::impulse_dynamics_vjp(device, batch, e, settings, a_bar.data, lambda_bar.data, vp.data,
            imp.data, qi_bar.data, vi_bar.data);
        // 3a. Impulses from solution
        DeviceArray<T> qi_sol(n), vi_sol(n);
        cu::detail::direct_impulse_dynamics_vjp_from_solution(device, batch, e, settings,
            a_bar.data, lambda_bar.data, vp.data, imp.data, qi_sol.data, vi_sol.data, nullptr);
        close(qi_sol, qi_bar, "impulse sol q_bar");
        close(vi_sol, vi_bar, "impulse sol v_bar");
        // 3b. Impulses from kept dense factors
        DeviceArray<T> vp_k(n), imp_k(m), qi_k(n), vi_k(n);
        upload(in);
        cu::detail::impulse_dynamics_keep_factors(
            device, batch, e, settings, vp_k.data, imp_k.data, kept.data, nullptr);
        upload(other);
        cu::impulse_dynamics(device, batch, e, settings, a_other.data, lambda_other.data);
        upload(in);
        cu::detail::impulse_dynamics_vjp_from_factors(device, batch, e, settings, a_bar.data,
            lambda_bar.data, imp_k.data, qi_k.data, vi_k.data, kept.data, nullptr);
        close(vp_k, vp, "impulse kept v_plus");
        close(imp_k, imp, "impulse kept impulse");
        close(qi_k, qi_bar, "impulse kept q_bar");
        close(vi_k, vi_bar, "impulse kept v_bar");
        batch.clear_contacts();
    }

    template <class T>
    void test_direct_kept_factors(const articulus::Model<T>& base, int floating, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const T tol = sizeof(T) == 8 ? T(1e-11) : T(5e-4);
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
        check_direct_kept_and_solution(
            model, batch, device, plain, direct_default, tol, "default", true);
        check_direct_kept_and_solution(model, batch, device, plain, direct_fixed, tol, "fixed");
        check_direct_kept_and_solution(
            model, batch, device, baumgarte, direct_baumgarte, tol, "Baumgarte");
    }

    template <class T>
    void test_direct_kept_factors_redundant(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const int middle = model.frame_index("contact_middle");
        const Case c { { { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                           { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
            false };
        const T tol = sizeof(T) == 8 ? T(1e-9) : T(5e-3);
        const ConstraintSettings<T> refine_s
            = settings_of<T>(false, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(model, batch, device, c, refine_s, tol, "redundant refine");
        ConstraintSettings<T> pseudo_s { };
        pseudo_s.solver = articulus::ConstraintSolver::Direct;
        pseudo_s.mu = T(0);
        check_direct_kept_and_solution(model, batch, device, c, pseudo_s, tol, "redundant pseudo");
    }

    template <class T>
    void test_direct_kept_factors_per_robot(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const auto parameters = per_robot::make_parameters(model, size);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        batch.upload_inertias(parameters.inertias);
        batch.upload_gravity(parameters.gravity);
        const ConstraintSettings<T> s = settings_of<T>(true, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(model, batch, device,
            case_of(model, 0, ReferenceFrame::World, ReferenceFrame::Local, true), s,
            sizeof(T) == 8 ? T(1e-11) : T(5e-4), "per-robot");
    }

    template <class T> void test_kept_factors_redundant(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const int middle = model.frame_index("contact_middle");
        const Case c { { { middle, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                           { middle, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
            false };
        check_kept_factors(model, batch, device, c, settings_of<T>(false),
            sizeof(T) == 8 ? T(1e-8) : T(5e-3), "redundant");
        check_kept_impulses(model, batch, device, c, settings_of<T>(false),
            sizeof(T) == 8 ? T(1e-8) : T(5e-3), "redundant");
    }

    template <class T> void test_kept_factors_per_robot(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const auto parameters = per_robot::make_parameters(model, size);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        batch.upload_inertias(parameters.inertias);
        batch.upload_gravity(parameters.gravity);
        check_kept_factors(model, batch, device,
            case_of(model, 0, ReferenceFrame::World, ReferenceFrame::Local, true),
            settings_of<T>(true), sizeof(T) == 8 ? T(1e-9) : T(2e-3), "per-robot");
    }

    // Moving-range redundant contacts (2-DoF arm with LWA point on link0 and World wrench on
    // link1): exercises both (dP_f) lambda_f* and -(dQ^T) lambda* across all CUDA solvers, dense
    // derivatives, kept-factor VJPs, and direct-from-solution VJPs against the scalar oracle.
    template <class T> void test_redundant_moving_range(int size)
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
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        const std::vector<articulus::Model<T>> models(size, model);
        const int tip0 = model.frame_index("tip0"), tip1 = model.frame_index("tip1");
        const std::vector<articulus::Contact> contacts {
            { tip0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
            { tip1, ContactKind::Wrench, ReferenceFrame::World },
        };
        const articulus::ContactSet<T> set(model, contacts);
        const std::vector<T> references
            = references_of<T>(size, static_cast<int>(contacts.size()), 72);
        // On a 2-DoF arm with 9 contact rows, v = 0 makes constrained_aba consistent while nonzero
        // tau + gravity produce nonzero multipliers; impulses are consistent for any v.
        ContactInputs<T> consistent(model, size, set.force_dimension(), 71);
        std::fill(consistent.base.v.begin(), consistent.base.v.end(), T(0));
        const ContactInputs<T> moving(model, size, set.force_dimension(), 71);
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
            const T solve_tol = sizeof(T) == 8 ? tolerance_of<T>() : T(2e-2);
            expect_constrained_match(oracle(models, c, consistent, references),
                device_results(device, batch, model, c, consistent, references), size,
                tag + " (v=0)", solve_tol);
            // Also verify impulse_dynamics_{jvp,vjp,derivatives} at full nonzero velocity.
            const auto exp_imp = oracle(models, c, moving, references, true);
            const auto got_imp = device_results(device, batch, model, c, moving, references);
            Results<T> exp_sub, got_sub;
            for (const char* key :
                { "v_plus", "impulse", "ijvp_v", "ijvp_i", "ijvp_dv", "ijvp_di", "ivjp_v", "ivjp_i",
                    "ivjp_q", "ivjp_vbar", "id_v", "id_i", "dvp_dq", "dvp_dv", "di_dq", "di_dv" }) {
                exp_sub[key] = exp_imp.at(key);
                got_sub[key] = got_imp.at(key);
            }
            expect_constrained_match(exp_sub, got_sub, size, tag + " impulses", solve_tol);
        }
        const Case c { contacts, false };
        const T tol = sizeof(T) == 8 ? T(1e-8) : T(5e-3);
        const ConstraintSettings<T> rec_s
            = sizeof(T) == 8 ? settings_of<T>(false) : ConstraintSettings<T> { };
        check_kept_impulses(model, batch, device, c, rec_s, tol, "moving redundant");
        // Kept-factor and direct-from-solution dynamics VJPs on a consistent moving-range model:
        // two Wrench contacts on the same 6-DoF floating body (Local + World) stay consistent for
        // arbitrary nonzero v while Q(q) rotates and translates in 6D.
        const articulus::Model<T> fmodel
            = with_contact_frames(models::floating_hinge<double>().template cast<T>());
        cu::DeviceModel<T> fdevice(fmodel);
        cu::Batch<T> fbatch(fdevice, size);
        const int middle = fmodel.frame_index("contact_middle");
        const Case fc { { { middle, ContactKind::Wrench, ReferenceFrame::Local },
                            { middle, ContactKind::Wrench, ReferenceFrame::World } },
            false };
        check_kept_factors(fmodel, fbatch, fdevice, fc, rec_s, tol, "moving redundant");
        const ConstraintSettings<T> refine_s
            = settings_of<T>(false, articulus::ConstraintSolver::Direct);
        check_direct_kept_and_solution(
            fmodel, fbatch, fdevice, fc, refine_s, tol, "moving redundant refine");
        ConstraintSettings<T> pseudo_s { };
        pseudo_s.solver = articulus::ConstraintSolver::Direct;
        pseudo_s.mu = T(0);
        check_direct_kept_and_solution(
            fmodel, fbatch, fdevice, fc, pseudo_s, tol, "moving redundant pseudo");
    }

    // A robot whose joint-space inertia is not positive definite (with validation): NaN in every
    // output (a, lambda; the impulse jump and the impulses) and a NaN residual, never a stale
    // value or a status that looks converged.
    template <class T> void test_indefinite_inertia_is_poisoned()
    {
        const articulus::Model<T> model = indefinite::indefinite_contact_model<T>();
        const articulus::ContactSet<T> set(model, indefinite::indefinite_contacts());
        cu::DeviceModel<T> device(model);
        const int size = 3;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const std::size_t dim = static_cast<std::size_t>(set.force_dimension());
        cu::Batch<T> batch(device, size);
        const articulus::BatchState<T> state(model, size);
        batch.upload_state(state);
        batch.upload_tau(state);
        batch.upload_contacts(set);
        const std::vector<T> stale_coordinates(nv * size, T(555)), stale_forces(dim * size, T(555));
        DeviceArray<T> a(stale_coordinates), lambda(stale_forces), v_plus(stale_coordinates),
            impulse(stale_forces);
        const auto expect_failed = [&](const char* what) {
            std::vector<int> iterations;
            std::vector<T> residuals;
            batch.download_constraint_status(iterations, residuals);
            for (const T residual : residuals) {
                expect(std::isnan(residual), std::string(what) + ": the residual is not NaN");
            }
        };
        const auto expect_nan = [](const DeviceArray<T>& values, const char* what) {
            for (const T value : values.download()) {
                expect(
                    std::isnan(value), std::string(what) + " of an indefinite inertia is not NaN");
            }
        };
        cu::constrained_aba(device, batch, ConstraintSettings<T> { }, a.data, lambda.data);
        expect_nan(a, "CUDA a");
        expect_nan(lambda, "CUDA lambda");
        expect_failed("CUDA constrained_aba");
        cu::impulse_dynamics(
            device, batch, T(0), ConstraintSettings<T> { }, v_plus.data, impulse.data);
        expect_nan(v_plus, "CUDA v_plus");
        expect_nan(impulse, "CUDA impulse");
        expect_failed("CUDA impulse_dynamics");
    }

    // Direct CUDA vs scalar parity for constrained_step_jvp (both single-tangent and TangentGroup
    // overloads) across Recursive & Direct solvers, Baumgarte stabilization, and plain/mimic
    // floating models.
    template <class T> void test_constrained_step_jvp()
    {
        constexpr int size = 11;
        constexpr int K = 3;
        const T dt = T(0.01);
        const double tol = std::is_same_v<T, float> ? 8e-3 : 1e-9;

        const auto run_case = [&](const articulus::Model<T>& base_model,
                                  const std::vector<articulus::Contact>& contacts,
                                  articulus::ConstraintSolver solver, bool baumgarte, unsigned seed,
                                  const std::string& label) {
            const articulus::ContactSet<T> set(base_model, contacts);
            const int nq = base_model.nq();
            const int nv = base_model.nv();
            const int mc = set.force_dimension();
            const std::size_t Q = static_cast<std::size_t>(nq);
            const std::size_t N = static_cast<std::size_t>(nv);
            const std::size_t M = static_cast<std::size_t>(mc);

            const ContactInputs<T> in(base_model, size, mc, seed);
            const std::vector<T> refs
                = references_of<T>(size, static_cast<int>(contacts.size()), seed + 77);
            const ConstraintSettings<T> settings = settings_of<T>(baumgarte, solver);

            cu::DeviceModel<T> device(base_model);
            cu::Batch<T> batch(device, size);
            articulus::BatchState<T> state(base_model, size);
            state.q = in.base.q;
            state.v = in.base.v;
            state.tau = in.tau;
            batch.upload_state(state);
            batch.upload_tau(state);
            batch.upload_contacts(set);
            batch.upload_dq(in.base.dq);
            batch.upload_dv(in.base.dv);
            batch.upload_dtau(in.dtau);

            DeviceArray<T> d_refs(refs);
            const T* d_refs_ptr = baumgarte ? d_refs.data : nullptr;

            // 1. Single-tangent constrained_step_jvp
            DeviceArray<T> d_qn(size * Q), d_vn(size * N), d_lam(size * M);
            DeviceArray<T> d_dqn(size * N), d_dvn(size * N), d_dlam(size * M);
            cu::constrained_step_jvp(device, batch, settings, dt, d_qn.data, d_vn.data, d_lam.data,
                d_dqn.data, d_dvn.data, d_dlam.data, d_refs_ptr);

            articulus::Workspace<T> ws(base_model);
            articulus::JvpWorkspace<T> jws(base_model);
            std::vector<T> r_qn(size * Q), r_vn(size * N), r_lam(size * M);
            std::vector<T> r_dqn(size * N), r_dvn(size * N), r_dlam(size * M);
            for (int r = 0; r < size; ++r) {
                const T* ref_r = baumgarte
                    ? refs.data() + static_cast<std::size_t>(r) * contacts.size() * 7
                    : nullptr;
                articulus::constrained_step_jvp(base_model, ws, jws, set, in.base.q.data() + r * Q,
                    in.base.v.data() + r * N, in.tau.data() + r * N, in.base.dq.data() + r * N,
                    in.base.dv.data() + r * N, in.dtau.data() + r * N, dt, settings,
                    r_qn.data() + r * Q, r_vn.data() + r * N, r_lam.data() + r * M,
                    r_dqn.data() + r * N, r_dvn.data() + r * N, r_dlam.data() + r * M, ref_r);
            }
            expect_all_near_relative(d_qn.download(), r_qn, tol, label + " q_next");
            expect_all_near_relative(d_vn.download(), r_vn, tol, label + " v_next");
            expect_all_near_relative(d_lam.download(), r_lam, tol, label + " lambda");
            expect_all_near_relative(d_dqn.download(), r_dqn, tol, label + " dq_next");
            expect_all_near_relative(d_dvn.download(), r_dvn, tol, label + " dv_next");
            expect_all_near_relative(d_dlam.download(), r_dlam, tol, label + " dlambda");

            // 2. TangentGroup constrained_step_jvp
            const std::size_t BK = static_cast<std::size_t>(size) * K;
            std::vector<T> g_dq(BK * N), g_dv(BK * N), g_dtau(BK * N);
            for (int r = 0; r < size; ++r) {
                for (int k = 0; k < K; ++k) {
                    const T scale = T(1) + T(0.35) * T(k);
                    const std::size_t dst = (static_cast<std::size_t>(r) * K + k) * N;
                    const std::size_t src = static_cast<std::size_t>(r) * N;
                    for (std::size_t d = 0; d < N; ++d) {
                        const T sign = ((d + static_cast<std::size_t>(k)) % 2 == 0) ? T(1) : T(-1);
                        g_dq[dst + d] = sign * scale * in.base.dq[src + d];
                        g_dv[dst + d] = scale * in.base.dv[src + d];
                        g_dtau[dst + d] = -sign * scale * in.dtau[src + d];
                    }
                }
            }
            DeviceArray<T> d_gdq(g_dq), d_gdv(g_dv), d_gdtau(g_dtau);
            DeviceArray<T> d_gda(BK * N), d_gdqn(BK * N), d_gdvn(BK * N), d_gdlam(BK * M);
            batch.upload_state(state);
            batch.upload_tau(state);
            const auto tg_dev = articulus::TangentGroup<T>(K)
                                    .with_dq(d_gdq.data)
                                    .with_dv(d_gdv.data)
                                    .with_dtau(d_gdtau.data);
            cu::constrained_step_jvp(device, batch, settings, dt, tg_dev, d_qn.data, d_vn.data,
                d_lam.data, d_gda.data, d_gdqn.data, d_gdvn.data, d_gdlam.data, d_refs_ptr);

            std::vector<T> r_gdqn(BK * N), r_gdvn(BK * N), r_gdlam(BK * M), r_gda(BK * N);
            for (int r = 0; r < size; ++r) {
                const std::size_t g_off = static_cast<std::size_t>(r) * K * N;
                const T* ref_r = baumgarte
                    ? refs.data() + static_cast<std::size_t>(r) * contacts.size() * 7
                    : nullptr;
                const auto tg_r = articulus::TangentGroup<T>(K)
                                      .with_dq(g_dq.data() + g_off)
                                      .with_dv(g_dv.data() + g_off)
                                      .with_dtau(g_dtau.data() + g_off);
                articulus::constrained_step_jvp(base_model, ws, jws, set, in.base.q.data() + r * Q,
                    in.base.v.data() + r * N, in.tau.data() + r * N, tg_r, dt, settings,
                    r_qn.data() + r * Q, r_vn.data() + r * N, r_lam.data() + r * M,
                    r_gdqn.data() + g_off, r_gdvn.data() + g_off,
                    r_gdlam.data() + static_cast<std::size_t>(r) * K * M, ref_r);
                for (std::size_t i = 0; i < static_cast<std::size_t>(K) * N; ++i) {
                    r_gda[g_off + i] = (r_gdvn[g_off + i] - g_dv[g_off + i]) / dt;
                }
            }
            expect_all_near_relative(d_qn.download(), r_qn, tol, label + " TG q_next");
            expect_all_near_relative(d_vn.download(), r_vn, tol, label + " TG v_next");
            expect_all_near_relative(d_lam.download(), r_lam, tol, label + " TG lambda");
            expect_all_near_relative(d_gdqn.download(), r_gdqn, tol, label + " TG dq_next");
            expect_all_near_relative(d_gdvn.download(), r_gdvn, tol, label + " TG dv_next");
            expect_all_near_relative(d_gdlam.download(), r_gdlam, tol, label + " TG dlambda");
            expect_all_near_relative(d_gda.download(), r_gda, tol, label + " TG da");
            batch.clear_contacts();
        };

        const auto floating
            = with_contact_frames(models::floating_hinge<double>().template cast<T>());
        const std::vector<articulus::Contact> floating_contacts = {
            { floating.frame_index("contact_tip"), ContactKind::Point,
                ReferenceFrame::LocalWorldAligned },
            { floating.frame_index("contact_middle"), ContactKind::Point, ReferenceFrame::Local },
        };
        run_case(floating, floating_contacts, articulus::ConstraintSolver::Recursive, false, 7501,
            "cuda constrained_step_jvp floating recursive");
        run_case(floating, floating_contacts, articulus::ConstraintSolver::Direct, true, 7519,
            "cuda constrained_step_jvp floating direct+baumgarte");

        const auto mimic
            = with_contact_frames(cuda_mimic::make_mimic_model<double>(true).template cast<T>());
        const std::vector<articulus::Contact> mimic_contacts = {
            { mimic.frame_index("contact_tip"), ContactKind::Point, ReferenceFrame::World },
            { mimic.frame_index("contact_middle"), ContactKind::Wrench, ReferenceFrame::Local },
        };
        run_case(mimic, mimic_contacts, articulus::ConstraintSolver::Direct, true, 7547,
            "cuda constrained_step_jvp mimic direct+baumgarte");
    }

    template <class T> void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back(
            { "constrained_step_jvp" + suffix, [] { test_constrained_step_jvp<T>(); } });
        cases.push_back({ "indefinite_inertia_is_poisoned" + suffix,
            [] { test_indefinite_inertia_is_poisoned<T>(); } });
        cases.push_back({ "warm_start" + suffix,
            [] { test_warm_start<T>(models::floating_hinge<double>().template cast<T>()); } });
        cases.push_back({ "branching" + suffix,
            [] { test_shared<T>(models::branching_tree<double>().template cast<T>(), 0, 7); } });
        cases.push_back({ "floating" + suffix,
            [] { test_shared<T>(models::floating_hinge<double>().template cast<T>(), 1, 33); } });
        cases.push_back(
            { "mimic" + suffix, [] {
                 test_shared<T>(
                     cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 0, 7);
             } });
        cases.push_back({ "mimic_floating" + suffix,
            [] {
                test_shared<T>(cuda_mimic::make_mimic_model<double>(true).template cast<T>(), 2, 5);
            } });
        cases.push_back({ "per_robot" + suffix,
            [] { test_per_robot<T>(models::branching_tree<double>().template cast<T>(), 7); } });
        cases.push_back({ "redundant" + suffix,
            [] { test_redundant<T>(models::floating_hinge<double>().template cast<T>(), 9); } });
        cases.push_back(
            { "redundant_moving_range" + suffix, [] { test_redundant_moving_range<T>(9); } });
        cases.push_back({ "status" + suffix,
            [] { test_status<T>(models::branching_tree<double>().template cast<T>()); } });
        cases.push_back({ "kept_factors_branching" + suffix, [] {
                             test_kept_factors<T>(
                                 models::branching_tree<double>().template cast<T>(), 0, 7);
                         } });
        cases.push_back({ "kept_factors_floating" + suffix, [] {
                             test_kept_factors<T>(
                                 models::floating_hinge<double>().template cast<T>(), 1, 33);
                         } });
        cases.push_back(
            { "kept_factors_mimic" + suffix, [] {
                 test_kept_factors<T>(
                     cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 0, 7);
             } });
        cases.push_back(
            { "kept_factors_mimic_floating" + suffix, [] {
                 test_kept_factors<T>(
                     cuda_mimic::make_mimic_model<double>(true).template cast<T>(), 2, 5);
             } });
        cases.push_back({ "kept_factors_redundant" + suffix, [] {
                             test_kept_factors_redundant<T>(
                                 models::floating_hinge<double>().template cast<T>(), 9);
                         } });
        cases.push_back({ "kept_factors_per_robot" + suffix, [] {
                             test_kept_factors_per_robot<T>(
                                 models::branching_tree<double>().template cast<T>(), 7);
                         } });
        cases.push_back({ "direct_kept_branching" + suffix, [] {
                             test_direct_kept_factors<T>(
                                 models::branching_tree<double>().template cast<T>(), 0, 7);
                         } });
        cases.push_back({ "direct_kept_floating" + suffix, [] {
                             test_direct_kept_factors<T>(
                                 models::floating_hinge<double>().template cast<T>(), 1, 33);
                         } });
        cases.push_back(
            { "direct_kept_mimic" + suffix, [] {
                 test_direct_kept_factors<T>(
                     cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 0, 7);
             } });
        cases.push_back(
            { "direct_kept_mimic_floating" + suffix, [] {
                 test_direct_kept_factors<T>(
                     cuda_mimic::make_mimic_model<double>(true).template cast<T>(), 2, 5);
             } });
        cases.push_back({ "direct_kept_redundant" + suffix, [] {
                             test_direct_kept_factors_redundant<T>(
                                 models::floating_hinge<double>().template cast<T>(), 9);
                         } });
        cases.push_back({ "direct_kept_per_robot" + suffix, [] {
                             test_direct_kept_factors_per_robot<T>(
                                 models::branching_tree<double>().template cast<T>(), 7);
                         } });
        cases.push_back({ "step_and_constrained_step_derivatives" + suffix,
            [] {
                auto model = models::floating_hinge<double>().template cast<T>();
                const int foot = model.add_frame("foot_csd", model.num_bodies() - 1,
                    articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0), T(-0.1) } });
                const articulus::ContactSet<T> set(
                    model, { { foot, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
                constexpr int size = 11;
                const int nq = model.nq(), nv = model.nv(), mc = set.force_dimension();
                const std::size_t N = static_cast<std::size_t>(nv),
                                  M = static_cast<std::size_t>(mc);
                const T dt = T(0.01);
                const ContactInputs<T> in(model, size, mc, 7401);
                cu::DeviceModel<T> device(model);
                cu::Batch<T> batch(device, size);
                articulus::BatchState<T> state(model, size);
                state.q = in.base.q;
                state.v = in.base.v;
                state.tau = in.tau;
                batch.upload_state(state);
                batch.upload_tau(state);

                DeviceArray<T> d_qn(static_cast<std::size_t>(size) * nq),
                    d_vn(static_cast<std::size_t>(size) * nv),
                    d_lam(static_cast<std::size_t>(size) * mc);
                DeviceArray<T> d_dqq(size * N * N), d_dqv(size * N * N), d_dqt(size * N * N),
                    d_dvq(size * N * N), d_dvv(size * N * N), d_dvt(size * N * N);
                cu::step_derivatives(device, batch, dt, d_qn.data, d_vn.data, d_dqq.data,
                    d_dqv.data, d_dqt.data, d_dvq.data, d_dvv.data, d_dvt.data);

                articulus::Workspace<T> ws(model);
                articulus::DerivativeWorkspace<T> dws(model);
                articulus::JvpWorkspace<T> jws(model);
                std::vector<T> r_qn(static_cast<std::size_t>(size) * nq),
                    r_vn(static_cast<std::size_t>(size) * nv);
                std::vector<T> r_dqq(size * N * N), r_dqv(size * N * N), r_dqt(size * N * N),
                    r_dvq(size * N * N), r_dvv(size * N * N), r_dvt(size * N * N);
                for (int r = 0; r < size; ++r) {
                    articulus::step_derivatives(model, ws, dws, in.base.q.data() + r * nq,
                        in.base.v.data() + r * nv, in.tau.data() + r * nv, dt, r_qn.data() + r * nq,
                        r_vn.data() + r * nv, r_dqq.data() + r * N * N, r_dqv.data() + r * N * N,
                        r_dqt.data() + r * N * N, r_dvq.data() + r * N * N,
                        r_dvv.data() + r * N * N, r_dvt.data() + r * N * N);
                }
                const double tol = std::is_same_v<T, float> ? 1e-3 : 1e-10;
                expect_all_near_relative(
                    d_qn.download(), r_qn, tol, "cuda step_derivatives q_next");
                expect_all_near_relative(
                    d_vn.download(), r_vn, tol, "cuda step_derivatives v_next");
                expect_all_near_relative(
                    d_dqq.download(), r_dqq, tol, "cuda step_derivatives dq_dq");
                expect_all_near_relative(
                    d_dqv.download(), r_dqv, tol, "cuda step_derivatives dq_dv");
                expect_all_near_relative(
                    d_dqt.download(), r_dqt, tol, "cuda step_derivatives dq_dtau");
                expect_all_near_relative(
                    d_dvq.download(), r_dvq, tol, "cuda step_derivatives dv_dq");
                expect_all_near_relative(
                    d_dvv.download(), r_dvv, tol, "cuda step_derivatives dv_dv");
                expect_all_near_relative(
                    d_dvt.download(), r_dvt, tol, "cuda step_derivatives dv_dtau");

                batch.upload_contacts(set);
                batch.upload_state(state);
                batch.upload_tau(state);
                articulus::ConstraintSettings<T> settings;
                settings.solver = articulus::ConstraintSolver::Direct;
                DeviceArray<T> d_dlq(size * M * N), d_dlv(size * M * N), d_dlt(size * M * N);
                cu::constrained_step_derivatives(device, batch, settings, dt, d_qn.data, d_vn.data,
                    d_lam.data, d_dqq.data, d_dqv.data, d_dqt.data, d_dvq.data, d_dvv.data,
                    d_dvt.data, d_dlq.data, d_dlv.data, d_dlt.data);
                std::vector<T> r_lam(static_cast<std::size_t>(size) * mc), r_dlq(size * M * N),
                    r_dlv(size * M * N), r_dlt(size * M * N);
                for (int r = 0; r < size; ++r) {
                    articulus::constrained_step_derivatives(model, ws, dws, jws, set,
                        in.base.q.data() + r * nq, in.base.v.data() + r * nv,
                        in.tau.data() + r * nv, dt, settings, r_qn.data() + r * nq,
                        r_vn.data() + r * nv, r_lam.data() + r * mc, r_dqq.data() + r * N * N,
                        r_dqv.data() + r * N * N, r_dqt.data() + r * N * N,
                        r_dvq.data() + r * N * N, r_dvv.data() + r * N * N,
                        r_dvt.data() + r * N * N, r_dlq.data() + r * M * N,
                        r_dlv.data() + r * M * N, r_dlt.data() + r * M * N);
                }
                const double ctol = std::is_same_v<T, float> ? 5e-3 : 1e-9;
                expect_all_near_relative(
                    d_qn.download(), r_qn, ctol, "cuda constrained_step_derivatives q_next");
                expect_all_near_relative(
                    d_vn.download(), r_vn, ctol, "cuda constrained_step_derivatives v_next");
                expect_all_near_relative(
                    d_lam.download(), r_lam, ctol, "cuda constrained_step_derivatives lambda");
                expect_all_near_relative(
                    d_dqq.download(), r_dqq, ctol, "cuda constrained_step_derivatives dq_dq");
                expect_all_near_relative(
                    d_dqv.download(), r_dqv, ctol, "cuda constrained_step_derivatives dq_dv");
                expect_all_near_relative(
                    d_dqt.download(), r_dqt, ctol, "cuda constrained_step_derivatives dq_dtau");
                expect_all_near_relative(
                    d_dvq.download(), r_dvq, ctol, "cuda constrained_step_derivatives dv_dq");
                expect_all_near_relative(
                    d_dvv.download(), r_dvv, ctol, "cuda constrained_step_derivatives dv_dv");
                expect_all_near_relative(
                    d_dvt.download(), r_dvt, ctol, "cuda constrained_step_derivatives dv_dtau");
                expect_all_near_relative(
                    d_dlq.download(), r_dlq, ctol, "cuda constrained_step_derivatives dlam_dq");
                expect_all_near_relative(
                    d_dlv.download(), r_dlv, ctol, "cuda constrained_step_derivatives dlam_dv");
                expect_all_near_relative(
                    d_dlt.download(), r_dlt, ctol, "cuda constrained_step_derivatives dlam_dtau");
                batch.clear_contacts();
            } });
    }

} // namespace

articulus_test::TestCases cuda_constrained_cases()
{
    TestCases cases;
    add_cases<double>(cases, "<double>");
    add_cases<float>(cases, "<float>");
    return cases;
}
