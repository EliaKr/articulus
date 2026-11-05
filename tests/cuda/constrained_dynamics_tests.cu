#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "../support/constrained_parity.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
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
        const int count = static_cast<int>(c.contacts.size());
        const auto major = [&](const std::vector<T>& values, int entries) {
            return to_coordinate_major(values, entries, size);
        };
        const auto wait = [] { cu::detail::check(cudaDeviceSynchronize(), "constrained tests"); };
        const articulus::ContactSet<T> set(model, c.contacts);
        articulus::BatchState<T> state(model, size);
        state.q = major(b.q, b.nq);
        state.v = major(b.v, nv);
        state.a = major(b.a, nv);
        state.tau = major(in.tau, nv);
        batch.upload_state(state);
        batch.upload_tau(state);
        batch.upload_contacts(set);
        // Forces the batch holds for the inverse dynamics: the constrained dynamics ignore them.
        batch.upload_contact_forces(major(in.lambda, dim));
        batch.upload_dq(major(b.dq, nv));
        batch.upload_dv(major(b.dv, nv));
        batch.upload_dtau(major(in.dtau, nv));
        const ConstraintSettings<T> settings = settings_of<T>(c.baumgarte, c.solver);
        DeviceArray<T> refs(major(references, count * 7)), a_bar(major(b.y_bar, nv)),
            lambda_bar(major(in.r_bar, dim));
        const T* refs_data = c.baumgarte ? refs.data : nullptr;

        std::map<std::string, DeviceArray<T>> arrays;
        std::map<std::string, int> entries;
        const auto slot = [&](const char* name, int size_per_robot) -> T* {
            entries[name] = size_per_robot;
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
            out[name] = to_robot_major(array.download(), entries[name], size);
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
        expect_constrained_match(oracle(models, c, in, references),
            device_results(device, batch, model, c, in, references), size, label);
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
        state.q = to_coordinate_major(in.base.q, in.base.nq, size);
        state.v = to_coordinate_major(in.base.v, model.nv(), size);
        state.tau = to_coordinate_major(in.tau, model.nv(), size);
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
        state.q = to_coordinate_major(in.base.q, in.base.nq, size);
        state.v = to_coordinate_major(in.base.v, nv, size);
        state.tau = to_coordinate_major(in.tau, nv, size);
        batch.upload_state(state);
        batch.upload_tau(state);
        batch.upload_contacts(set);
        const std::vector<T> noise = to_coordinate_major(in.r_bar, dim, size);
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

    template <class T> void add_cases(TestCases& cases, const std::string& suffix)
    {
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
        cases.push_back({ "status" + suffix,
            [] { test_status<T>(models::branching_tree<double>().template cast<T>()); } });
    }

} // namespace

articulus_test::TestCases cuda_constrained_cases()
{
    TestCases cases;
    add_cases<double>(cases, "<double>");
    add_cases<float>(cases, "<float>");
    return cases;
}
