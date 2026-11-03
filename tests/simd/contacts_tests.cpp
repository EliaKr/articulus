#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/contacts_jvp.hpp>
#include <articulus/algorithm/contacts_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <random>
#include <string>
#include <vector>

#include "../support/contact_parity.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_contacts
{

    using namespace articulus_test::contact_parity;

    // The coordinate-major API, returned robot-major.
    template <class T, int Width>
    Results<T> coordinate_major_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const articulus::ContactSet<T>& set,
        const ContactInputs<T>& in)
    {
        namespace simd = articulus::simd;
        const Inputs<T>& b = in.base;
        const int batch = b.batch, nv = b.nv, dim = in.dimension;
        const auto major = [&](const std::vector<T>& values, int entries) {
            return to_coordinate_major(values, entries, batch);
        };
        const auto q = major(b.q, b.nq), v = major(b.v, nv), a = major(b.a, nv),
                   dq = major(b.dq, nv), dv = major(b.dv, nv), da = major(b.da, nv),
                   bar = major(b.y_bar, nv), tau = major(in.tau, nv), dtau = major(in.dtau, nv),
                   lambda = major(in.lambda, dim), dlambda = major(in.dlambda, dim),
                   r_bar = major(in.r_bar, dim);
        Results<T> raw;
        std::map<std::string, int> entries;
        const auto slot = [&](const char* name, int count) -> T* {
            entries[name] = count;
            auto& values = raw[name];
            values.assign(static_cast<std::size_t>(count) * batch, T(0));
            return values.data();
        };
        const T* none = nullptr;
        const articulus::ContactForces<T> forces { &set, lambda.data() };
        const articulus::ContactForces<T> tangents { &set, lambda.data(), dlambda.data() };
        const auto cotangents = [&](const char* name) {
            return articulus::ContactForces<T> { &set, lambda.data(), nullptr, slot(name, dim) };
        };

        simd::rnea(model, ws, q.data(), v.data(), a.data(), none, forces, slot("rnea", nv));
        simd::rnea_jvp(model, ws, q.data(), v.data(), a.data(), dq.data(), dv.data(), da.data(),
            none, none, tangents, slot("rnea_jvp_y", nv), slot("rnea_jvp_dy", nv));
        simd::rnea_vjp(model, ws, q.data(), v.data(), a.data(), bar.data(), none,
            cotangents("rnea_vjp_l"), slot("rnea_vjp_y", nv), slot("rnea_vjp_q", nv),
            slot("rnea_vjp_v", nv), slot("rnea_vjp_a", nv));
        simd::rnea_derivatives(model, ws, q.data(), v.data(), a.data(), none, forces,
            slot("rnea_dq", nv * nv), slot("rnea_dv", nv * nv));
        simd::aba(model, ws, q.data(), v.data(), tau.data(), none, forces, slot("aba", nv));
        simd::aba_jvp(model, ws, q.data(), v.data(), tau.data(), dq.data(), dv.data(), dtau.data(),
            none, none, tangents, slot("aba_jvp_y", nv), slot("aba_jvp_dy", nv));
        simd::aba_vjp(model, ws, q.data(), v.data(), tau.data(), bar.data(), none,
            cotangents("aba_vjp_l"), slot("aba_vjp_y", nv), slot("aba_vjp_tau", nv),
            slot("aba_vjp_q", nv), slot("aba_vjp_v", nv));
        simd::aba_derivatives(model, ws, q.data(), v.data(), tau.data(), none, forces,
            slot("aba_dq", nv * nv), slot("aba_dv", nv * nv), slot("aba_dtau", nv * nv),
            slot("aba_a", nv));
        simd::nonlinear_effects(model, ws, q.data(), v.data(), none, forces, slot("h", nv));
        simd::nonlinear_effects_jvp(model, ws, q.data(), v.data(), dq.data(), dv.data(), none,
            tangents, slot("h_jvp_y", nv), slot("h_jvp_dy", nv));
        simd::nonlinear_effects_vjp(model, ws, q.data(), v.data(), bar.data(), none,
            cotangents("h_vjp_l"), slot("h_vjp_y", nv), slot("h_vjp_q", nv), slot("h_vjp_v", nv));
        simd::contact_jacobian(model, ws, set, q.data(), slot("Jc", dim * nv));
        simd::contact_jacobian_transpose_matvec(model, ws, forces, q.data(), slot("Jtl", nv));
        simd::contact_jacobian_transpose_matvec_jvp(model, ws, tangents, q.data(), dq.data(),
            slot("Jtl_jvp_y", nv), slot("Jtl_jvp_dy", nv));
        simd::contact_jacobian_transpose_matvec_vjp(model, ws, cotangents("Jtl_vjp_l"), q.data(),
            bar.data(), slot("Jtl_vjp_y", nv), slot("Jtl_vjp_q", nv));
        simd::contact_acceleration(model, ws, set, q.data(), v.data(), a.data(), slot("r", dim));
        simd::contact_acceleration_jvp(model, ws, set, q.data(), v.data(), a.data(), dq.data(),
            dv.data(), da.data(), slot("r_jvp_y", dim), slot("r_jvp_dy", dim));
        simd::contact_acceleration_vjp(model, ws, set, q.data(), v.data(), a.data(), r_bar.data(),
            slot("r_vjp_y", dim), slot("r_vjp_q", nv), slot("r_vjp_v", nv), slot("r_vjp_a", nv));

        Results<T> out;
        for (const auto& [name, values] : raw) {
            out[name] = to_robot_major(values, entries[name], batch);
        }
        return out;
    }

    // The robot-major API, which has no dense derivatives and no body wrenches.
    template <class T, int Width>
    Results<T> robot_major_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const articulus::ContactSet<T>& set,
        const ContactInputs<T>& in)
    {
        namespace major = articulus::simd::robot_major;
        const Inputs<T>& b = in.base;
        const int batch = b.batch, nv = b.nv, dim = in.dimension;
        const T *q = b.q.data(), *v = b.v.data(), *a = b.a.data(), *dq = b.dq.data(),
                *dv = b.dv.data(), *da = b.da.data(), *bar = b.y_bar.data(), *tau = in.tau.data(),
                *dtau = in.dtau.data(), *r_bar = in.r_bar.data();
        Results<T> out;
        const auto slot = [&](const char* name, int count) -> T* {
            auto& values = out[name];
            values.assign(static_cast<std::size_t>(count) * batch, T(0));
            return values.data();
        };
        const articulus::ContactForces<T> forces { &set, in.lambda.data() };
        const articulus::ContactForces<T> tangents { &set, in.lambda.data(), in.dlambda.data() };
        const auto cotangents = [&](const char* name) {
            return articulus::ContactForces<T> { &set, in.lambda.data(), nullptr, slot(name, dim) };
        };

        major::rnea(model, ws, q, v, a, forces, slot("rnea", nv));
        major::rnea_jvp(model, ws, q, v, a, dq, dv, da, tangents, slot("rnea_jvp_y", nv),
            slot("rnea_jvp_dy", nv));
        major::rnea_vjp(model, ws, q, v, a, bar, cotangents("rnea_vjp_l"), slot("rnea_vjp_y", nv),
            slot("rnea_vjp_q", nv), slot("rnea_vjp_v", nv), slot("rnea_vjp_a", nv));
        major::aba(model, ws, q, v, tau, forces, slot("aba", nv));
        major::aba_jvp(model, ws, q, v, tau, dq, dv, dtau, tangents, slot("aba_jvp_y", nv),
            slot("aba_jvp_dy", nv));
        major::aba_vjp(model, ws, q, v, tau, bar, cotangents("aba_vjp_l"), slot("aba_vjp_y", nv),
            slot("aba_vjp_tau", nv), slot("aba_vjp_q", nv), slot("aba_vjp_v", nv));
        major::nonlinear_effects(model, ws, q, v, forces, slot("h", nv));
        major::nonlinear_effects_jvp(
            model, ws, q, v, dq, dv, tangents, slot("h_jvp_y", nv), slot("h_jvp_dy", nv));
        major::nonlinear_effects_vjp(model, ws, q, v, bar, cotangents("h_vjp_l"),
            slot("h_vjp_y", nv), slot("h_vjp_q", nv), slot("h_vjp_v", nv));
        major::contact_jacobian(model, ws, set, q, slot("Jc", dim * nv));
        major::contact_jacobian_transpose_matvec(model, ws, forces, q, slot("Jtl", nv));
        major::contact_jacobian_transpose_matvec_jvp(
            model, ws, tangents, q, dq, slot("Jtl_jvp_y", nv), slot("Jtl_jvp_dy", nv));
        major::contact_jacobian_transpose_matvec_vjp(model, ws, cotangents("Jtl_vjp_l"), q, bar,
            slot("Jtl_vjp_y", nv), slot("Jtl_vjp_q", nv));
        major::contact_acceleration(model, ws, set, q, v, a, slot("r", dim));
        major::contact_acceleration_jvp(
            model, ws, set, q, v, a, dq, dv, da, slot("r_jvp_y", dim), slot("r_jvp_dy", dim));
        major::contact_acceleration_vjp(model, ws, set, q, v, a, r_bar, slot("r_vjp_y", dim),
            slot("r_vjp_q", nv), slot("r_vjp_v", nv), slot("r_vjp_a", nv));
        return out;
    }

    template <class T, int Width>
    void compare(const articulus::Model<T>& model, articulus::simd::Workspace<T, Width>& ws,
        const std::vector<articulus::Model<T>>& models, const std::string& label)
    {
        const auto contacts = contacts_of(model);
        const articulus::ContactSet<T> set(model, contacts);
        const int batch = ws.batch_size();
        const ContactInputs<T> in(model, batch, set.force_dimension(), 93);
        const Results<T> expected = scalar_results(models, contacts, in);
        expect_results_match(
            expected, coordinate_major_results(model, ws, set, in), label + " coordinate");
        expect_results_match(
            expected, robot_major_results(model, ws, set, in), label + " robot-major");
    }

    // A batch that is not a multiple of the width, the same parameters for every robot.
    template <class T, int Width> void test_shared(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        articulus::simd::Workspace<T, Width> ws(model, batch);
        compare(model, ws, std::vector<articulus::Model<T>>(batch, model), "shared");
    }

    template <class T, int Width> void test_per_robot(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const int batch = 2 * Width + 1;
        const auto parameters = per_robot::make_parameters(model, batch);
        articulus::simd::Workspace<T, Width> ws(model, batch);
        ws.upload_inertias(parameters.inertias);
        ws.upload_gravity(parameters.gravity);
        compare(model, ws, parameters.models, "per-robot inertia and gravity");
    }

    template <class T, int Width> void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back({ "branching" + suffix,
            [] { test_shared<T, Width>(models::branching_tree<double>().template cast<T>()); } });
        cases.push_back({ "floating" + suffix,
            [] { test_shared<T, Width>(models::floating_hinge<double>().template cast<T>()); } });
        cases.push_back({ "mimic" + suffix,
            [] { test_shared<T, Width>(simd_mimic::make_model<double>().template cast<T>()); } });
        cases.push_back({ "mimic_floating" + suffix, [] {
                             test_shared<T, Width>(
                                 simd_mimic::make_model<double>(true).template cast<T>());
                         } });
        cases.push_back({ "per_robot" + suffix, [] {
                             test_per_robot<T, Width>(
                                 models::branching_tree<double>().template cast<T>());
                         } });
        cases.push_back({ "per_robot_mimic" + suffix, [] {
                             test_per_robot<T, Width>(
                                 simd_mimic::make_model<double>().template cast<T>());
                         } });
    }

    TestCases cases()
    {
        TestCases all;
        add_cases<double, 4>(all, "<double>");
        add_cases<float, 8>(all, "<float>");
        return all;
    }

} // namespace articulus_test::simd_contacts
