#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_jvp.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/centroidal_derivatives.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <string>
#include <vector>

#include "../support/dynamics_product_parity.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_coriolis_centroidal
{

    using namespace articulus_test::product_parity;

    // Every product of the coordinate-major API, returned robot-major for the comparison.
    template <class T, int Width>
    Results<T> coordinate_major_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const Inputs<T>& in)
    {
        namespace simd = articulus::simd;
        const int batch = in.batch;
        const int nv = in.nv;
        const std::vector<T> q_data = to_coordinate_major(in.q, in.nq, batch);
        const auto packed = [&](const std::vector<T>& values, int entries) {
            return to_coordinate_major(values, entries, batch);
        };
        const auto v_data = packed(in.v, nv), a_data = packed(in.a, nv), x_data = packed(in.x, nv),
                   dq_data = packed(in.dq, nv), dv_data = packed(in.dv, nv),
                   dx_data = packed(in.dx, nv), da_data = packed(in.da, nv),
                   bar_data = packed(in.y_bar, nv), f_data = packed(in.f, 6),
                   df_data = packed(in.df, 6), bar6_data = packed(in.bar6, 6);
        const T* q = q_data.data();
        const T* v = v_data.data();
        const T* a = a_data.data();
        const T* x = x_data.data();
        const T* dq = dq_data.data();
        const T* dv = dv_data.data();
        const T* dx = dx_data.data();
        const T* da = da_data.data();
        const T* y_bar = bar_data.data();
        const T* f = f_data.data();
        const T* df = df_data.data();
        const T* bar6 = bar6_data.data();

        std::map<std::string, std::vector<T>> raw;
        std::map<std::string, int> sizes;
        const auto slot = [&](const char* name, int entries) {
            sizes[name] = entries;
            auto& values = raw[name];
            values.assign(static_cast<std::size_t>(entries) * batch, T(0));
            return values.data();
        };

        simd::nonlinear_effects(model, ws, q, v, slot("nle", nv));
        simd::nonlinear_effects_jvp(
            model, ws, q, v, dq, dv, slot("nle_jvp_y", nv), slot("nle_jvp_dy", nv));
        simd::nonlinear_effects_vjp(model, ws, q, v, y_bar, slot("nle_vjp_y", nv),
            slot("nle_vjp_q", nv), slot("nle_vjp_v", nv));
        simd::coriolis_matrix(model, ws, q, v, slot("C", nv * nv));
        simd::coriolis_matvec(model, ws, q, v, x, slot("Cx", nv));
        simd::coriolis_transpose_matvec(model, ws, q, v, x, slot("Ctx", nv));
        simd::coriolis_matvec_jvp(
            model, ws, q, v, x, dq, dv, dx, slot("Cx_jvp_y", nv), slot("Cx_jvp_dy", nv));
        simd::coriolis_transpose_matvec_jvp(
            model, ws, q, v, x, dq, dv, dx, slot("Ctx_jvp_y", nv), slot("Ctx_jvp_dy", nv));
        simd::coriolis_matvec_vjp(model, ws, q, v, x, y_bar, slot("Cx_vjp_y", nv),
            slot("Cx_vjp_q", nv), slot("Cx_vjp_v", nv), slot("Cx_vjp_x", nv));
        simd::coriolis_transpose_matvec_vjp(model, ws, q, v, x, y_bar, slot("Ctx_vjp_y", nv),
            slot("Ctx_vjp_q", nv), slot("Ctx_vjp_v", nv), slot("Ctx_vjp_x", nv));
        simd::centroidal_momentum(model, ws, q, v, slot("h", 6));
        simd::centroidal_map_matvec(model, ws, q, x, slot("Ax", 6));
        simd::centroidal_map_transpose_matvec(model, ws, q, f, slot("Atf", nv));
        simd::centroidal_momentum_jvp(
            model, ws, q, v, dq, dv, slot("h_jvp_y", 6), slot("h_jvp_dy", 6));
        simd::centroidal_map_matvec_jvp(
            model, ws, q, x, dq, dx, slot("Ax_jvp_y", 6), slot("Ax_jvp_dy", 6));
        simd::centroidal_momentum_vjp(
            model, ws, q, v, bar6, slot("h_vjp_q", nv), slot("h_vjp_v", nv), slot("h_vjp_y", 6));
        simd::centroidal_map_matvec_vjp(
            model, ws, q, x, bar6, slot("Ax_vjp_q", nv), slot("Ax_vjp_x", nv), slot("Ax_vjp_y", 6));
        simd::centroidal_map_transpose_matvec_jvp(
            model, ws, q, dq, f, df, slot("Atf_jvp_y", nv), slot("Atf_jvp_dy", nv));
        simd::centroidal_map_transpose_matvec_vjp(model, ws, q, y_bar, f, slot("Atf_vjp_y", nv),
            slot("Atf_vjp_q", nv), slot("Atf_vjp_f", 6));
        simd::centroidal_momentum_time_variation(
            model, ws, q, v, a, slot("tv_h", 6), slot("tv_dh", 6));
        simd::centroidal_momentum_time_variation_jvp(
            model, ws, q, v, a, dq, dv, da, slot("tv_jvp_y", 6), slot("tv_jvp_dy", 6));
        simd::centroidal_momentum_time_variation_vjp(model, ws, q, v, a, bar6, slot("tv_vjp_q", nv),
            slot("tv_vjp_v", nv), slot("tv_vjp_a", nv), slot("tv_vjp_y", 6));
        simd::centroidal_map_time_variation_matvec(model, ws, q, v, x, slot("dAx", 6));
        simd::centroidal_map_time_variation_transpose_matvec(model, ws, q, v, f, slot("dAtf", nv));
        simd::centroidal_map_time_variation_matvec_jvp(
            model, ws, q, v, x, dq, dv, dx, slot("dAx_jvp_y", 6), slot("dAx_jvp_dy", 6));
        simd::centroidal_map_time_variation_matvec_vjp(model, ws, q, v, x, bar6,
            slot("dAx_vjp_q", nv), slot("dAx_vjp_v", nv), slot("dAx_vjp_x", nv),
            slot("dAx_vjp_y", 6));
        simd::centroidal_map_time_variation_transpose_matvec_jvp(
            model, ws, q, v, dq, dv, f, df, slot("dAtf_jvp_y", nv), slot("dAtf_jvp_dy", nv));
        simd::centroidal_map_time_variation_transpose_matvec_vjp(model, ws, q, v, y_bar, f,
            slot("dAtf_vjp_y", nv), slot("dAtf_vjp_q", nv), slot("dAtf_vjp_v", nv),
            slot("dAtf_vjp_f", 6));
        simd::centroidal_map_time_variation(model, ws, q, v, slot("A", nv * 6), slot("dA", nv * 6),
            slot("Ig", 36), slot("map_h", 6));
        simd::centroidal_dynamics_derivatives(model, ws, q, v, a, slot("dh_dq", nv * 6),
            slot("dhdot_dq", nv * 6), slot("dhdot_dv", nv * 6), slot("dhdot_da", nv * 6));
        const auto matrix_bar = packed(in.matrix_bar, nv * nv);
        const auto map_bar = packed(in.map_bar, nv * 6);
        const auto rate_bar = packed(in.rate_bar, nv * 6);
        simd::coriolis_matrix_jvp(
            model, ws, q, v, dq, dv, slot("C_jvp_y", nv * nv), slot("C_jvp_dy", nv * nv));
        simd::coriolis_matrix_vjp(
            model, ws, q, v, matrix_bar.data(), slot("C_vjp_q", nv), slot("C_vjp_v", nv));
        simd::centroidal_map_vjp(model, ws, q, map_bar.data(), slot("A_vjp_q", nv));
        const auto inertia_bar = packed(in.inertia_bar, 36);
        simd::centroidal_map_vjp(
            model, ws, q, map_bar.data(), inertia_bar.data(), slot("AI_vjp_q", nv));
        simd::centroidal_map_jvp(model, ws, q, dq, slot("AI_jvp_A", nv * 6),
            slot("AI_jvp_dA", nv * 6), slot("AI_jvp_I", 36), slot("AI_jvp_dI", 36));
        simd::centroidal_map_time_variation_jvp(
            model, ws, q, v, dq, dv, slot("dA_jvp_y", nv * 6), slot("dA_jvp_dy", nv * 6));
        simd::centroidal_map_time_variation_vjp(
            model, ws, q, v, rate_bar.data(), slot("dA_vjp_q", nv), slot("dA_vjp_v", nv));
        simd::generalized_gravity(model, ws, q, slot("g", nv));
        simd::generalized_gravity_jvp(model, ws, q, dq, slot("g_jvp_y", nv), slot("g_jvp_dy", nv));
        simd::generalized_gravity_vjp(
            model, ws, q, y_bar, slot("g_vjp_y", nv), slot("g_vjp_q", nv));
        simd::potential_energy(model, ws, q, slot("V", 1), slot("V_q", nv));
        simd::kinetic_energy(model, ws, q, v, slot("T", 1), slot("T_q", nv), slot("T_v", nv));

        Results<T> out;
        for (const auto& [name, values] : raw) {
            out[name] = to_robot_major(values, sizes[name], batch);
        }
        return out;
    }

    template <class T, int Width>
    Results<T> robot_major_results(const articulus::Model<T>& model,
        articulus::simd::Workspace<T, Width>& ws, const Inputs<T>& in)
    {
        namespace major = articulus::simd::robot_major;
        const int batch = in.batch;
        const int nv = in.nv;
        const T* q = in.q.data();
        const T* v = in.v.data();
        const T* a = in.a.data();
        const T* x = in.x.data();
        const T* dq = in.dq.data();
        const T* dv = in.dv.data();
        const T* dx = in.dx.data();
        const T* da = in.da.data();
        const T* y_bar = in.y_bar.data();
        const T* f = in.f.data();
        const T* df = in.df.data();
        const T* bar6 = in.bar6.data();
        Results<T> out;
        const auto slot = [&](const char* name, int entries) {
            auto& values = out[name];
            values.assign(static_cast<std::size_t>(entries) * batch, T(0));
            return values.data();
        };
        major::nonlinear_effects(model, ws, q, v, slot("nle", nv));
        major::nonlinear_effects_jvp(
            model, ws, q, v, dq, dv, slot("nle_jvp_y", nv), slot("nle_jvp_dy", nv));
        major::nonlinear_effects_vjp(model, ws, q, v, y_bar, slot("nle_vjp_y", nv),
            slot("nle_vjp_q", nv), slot("nle_vjp_v", nv));
        major::coriolis_matrix(model, ws, q, v, slot("C", nv * nv));
        major::coriolis_matvec(model, ws, q, v, x, slot("Cx", nv));
        major::coriolis_transpose_matvec(model, ws, q, v, x, slot("Ctx", nv));
        major::coriolis_matvec_jvp(
            model, ws, q, v, x, dq, dv, dx, slot("Cx_jvp_y", nv), slot("Cx_jvp_dy", nv));
        major::coriolis_transpose_matvec_jvp(
            model, ws, q, v, x, dq, dv, dx, slot("Ctx_jvp_y", nv), slot("Ctx_jvp_dy", nv));
        major::coriolis_matvec_vjp(model, ws, q, v, x, y_bar, slot("Cx_vjp_y", nv),
            slot("Cx_vjp_q", nv), slot("Cx_vjp_v", nv), slot("Cx_vjp_x", nv));
        major::coriolis_transpose_matvec_vjp(model, ws, q, v, x, y_bar, slot("Ctx_vjp_y", nv),
            slot("Ctx_vjp_q", nv), slot("Ctx_vjp_v", nv), slot("Ctx_vjp_x", nv));
        major::centroidal_momentum(model, ws, q, v, slot("h", 6));
        major::centroidal_map_matvec(model, ws, q, x, slot("Ax", 6));
        major::centroidal_map_transpose_matvec(model, ws, q, f, slot("Atf", nv));
        major::centroidal_momentum_jvp(
            model, ws, q, v, dq, dv, slot("h_jvp_y", 6), slot("h_jvp_dy", 6));
        major::centroidal_momentum_vjp(
            model, ws, q, v, bar6, slot("h_vjp_q", nv), slot("h_vjp_v", nv), slot("h_vjp_y", 6));
        major::centroidal_map_transpose_matvec_jvp(
            model, ws, q, dq, f, df, slot("Atf_jvp_y", nv), slot("Atf_jvp_dy", nv));
        major::centroidal_map_transpose_matvec_vjp(model, ws, q, y_bar, f, slot("Atf_vjp_y", nv),
            slot("Atf_vjp_q", nv), slot("Atf_vjp_f", 6));
        major::centroidal_momentum_time_variation(
            model, ws, q, v, a, slot("tv_h", 6), slot("tv_dh", 6));
        major::centroidal_momentum_time_variation_jvp(
            model, ws, q, v, a, dq, dv, da, slot("tv_jvp_y", 6), slot("tv_jvp_dy", 6));
        major::centroidal_momentum_time_variation_vjp(model, ws, q, v, a, bar6,
            slot("tv_vjp_q", nv), slot("tv_vjp_v", nv), slot("tv_vjp_a", nv), slot("tv_vjp_y", 6));
        major::centroidal_map_time_variation_matvec(model, ws, q, v, x, slot("dAx", 6));
        major::centroidal_map_time_variation_transpose_matvec(model, ws, q, v, f, slot("dAtf", nv));
        major::centroidal_map_time_variation_matvec_jvp(
            model, ws, q, v, x, dq, dv, dx, slot("dAx_jvp_y", 6), slot("dAx_jvp_dy", 6));
        major::centroidal_map_time_variation_matvec_vjp(model, ws, q, v, x, bar6,
            slot("dAx_vjp_q", nv), slot("dAx_vjp_v", nv), slot("dAx_vjp_x", nv),
            slot("dAx_vjp_y", 6));
        major::centroidal_map_time_variation_transpose_matvec_jvp(
            model, ws, q, v, dq, dv, f, df, slot("dAtf_jvp_y", nv), slot("dAtf_jvp_dy", nv));
        major::centroidal_map_time_variation_transpose_matvec_vjp(model, ws, q, v, y_bar, f,
            slot("dAtf_vjp_y", nv), slot("dAtf_vjp_q", nv), slot("dAtf_vjp_v", nv),
            slot("dAtf_vjp_f", 6));
        major::centroidal_map_time_variation(
            model, ws, q, v, slot("A", nv * 6), slot("dA", nv * 6), slot("Ig", 36));
        major::coriolis_matrix_jvp(
            model, ws, q, v, dq, dv, slot("C_jvp_y", nv * nv), slot("C_jvp_dy", nv * nv));
        major::coriolis_matrix_vjp(
            model, ws, q, v, in.matrix_bar.data(), slot("C_vjp_q", nv), slot("C_vjp_v", nv));
        major::centroidal_map_vjp(model, ws, q, in.map_bar.data(), slot("A_vjp_q", nv));
        major::centroidal_map_vjp(
            model, ws, q, in.map_bar.data(), in.inertia_bar.data(), slot("AI_vjp_q", nv));
        major::centroidal_map_jvp(model, ws, q, dq, slot("AI_jvp_A", nv * 6),
            slot("AI_jvp_dA", nv * 6), slot("AI_jvp_I", 36), slot("AI_jvp_dI", 36));
        major::centroidal_map_time_variation_jvp(
            model, ws, q, v, dq, dv, slot("dA_jvp_y", nv * 6), slot("dA_jvp_dy", nv * 6));
        major::centroidal_map_time_variation_vjp(
            model, ws, q, v, in.rate_bar.data(), slot("dA_vjp_q", nv), slot("dA_vjp_v", nv));
        major::generalized_gravity(model, ws, q, slot("g", nv));
        major::generalized_gravity_jvp(model, ws, q, dq, slot("g_jvp_y", nv), slot("g_jvp_dy", nv));
        major::generalized_gravity_vjp(
            model, ws, q, y_bar, slot("g_vjp_y", nv), slot("g_vjp_q", nv));
        major::potential_energy(model, ws, q, slot("V", 1), slot("V_q", nv));
        major::kinetic_energy(model, ws, q, v, slot("T", 1), slot("T_q", nv), slot("T_v", nv));
        major::centroidal_dynamics_derivatives(model, ws, q, v, a, slot("dh_dq", nv * 6),
            slot("dhdot_dq", nv * 6), slot("dhdot_dv", nv * 6), slot("dhdot_da", nv * 6));
        return out;
    }

    template <class T, int Width>
    void compare(const articulus::Model<T>& model, articulus::simd::Workspace<T, Width>& ws,
        const std::vector<articulus::Model<T>>& models, const Inputs<T>& in,
        const std::string& label)
    {
        const Results<T> expected = scalar_results(models, in);
        expect_results_match(
            expected, coordinate_major_results(model, ws, in), label + " coordinate");
        expect_results_match(expected, robot_major_results(model, ws, in), label + " robot-major");
    }

    // A batch that is not a multiple of the width, the same parameters for every robot.
    template <class T, int Width> void test_shared(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const Inputs<T> in(model, batch, 91);
        articulus::simd::Workspace<T, Width> ws(model, batch);
        compare(model, ws, std::vector<articulus::Model<T>>(batch, model), in, "shared");
    }

    template <class T, int Width> void test_per_robot(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const auto parameters = per_robot::make_parameters(model, batch);
        const Inputs<T> in(model, batch, 92);
        articulus::simd::Workspace<T, Width> ws(model, batch);
        ws.upload_inertias(parameters.inertias);
        ws.upload_gravity(parameters.gravity);
        compare(model, ws, parameters.models, in, "per-robot inertia and gravity");
    }

    template <class T, int Width>
    void test_per_robot_joint_dynamics(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const auto parameters = per_robot::make_joint_parameters(model, batch);
        const Inputs<T> in(model, batch, 93);
        articulus::simd::Workspace<T, Width> ws(model, batch);
        ws.upload_armature(parameters.armature);
        ws.upload_damping(parameters.damping);
        ws.upload_friction(parameters.friction, parameters.friction_velocity);
        compare(model, ws, parameters.models, in, "per-robot joint dynamics");
    }

    // External forces, through the workspace and through a batch, as for RNEA.
    template <class T, int Width> void test_external_forces(const articulus::Model<T>& model)
    {
        const int batch = Width + 1;
        const int nv = model.nv();
        const Inputs<T> in(model, batch, 94);
        std::vector<T> forces(static_cast<std::size_t>(model.num_bodies()) * 6 * batch, T(0));
        for (int robot = 0; robot < batch; ++robot) {
            for (int component = 0; component < 6; ++component) {
                forces[(static_cast<std::size_t>(model.num_bodies() - 1) * 6 + component) * batch
                    + robot] = T(0.1) * T(component + 1) * T(robot + 1);
            }
        }
        articulus::simd::Workspace<T, Width> ws(model, batch);
        const auto q = to_coordinate_major(in.q, in.nq, batch);
        const auto v = to_coordinate_major(in.v, nv, batch);
        std::vector<T> zero(v.size(), T(0)), tau(v.size()), h(v.size());
        articulus::simd::rnea(
            model, ws, q.data(), v.data(), zero.data(), forces.data(), tau.data());
        articulus::simd::nonlinear_effects(model, ws, q.data(), v.data(), forces.data(), h.data());
        for (std::size_t i = 0; i < h.size(); ++i) {
            expect_near(h[i], tau[i], tolerance_of<T>(), "external forces as for RNEA");
        }
    }

    template <class T, int Width> void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back({ "branching" + suffix,
            [] { test_shared<T, Width>(models::branching_tree<double>().template cast<T>()); } });
        cases.push_back({ "massive_root" + suffix,
            [] {
                test_shared<T, Width>(
                    models::with_massive_root(models::branching_tree<double>()).template cast<T>());
            } });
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
        cases.push_back({ "per_robot_joint_dynamics" + suffix, [] {
                             test_per_robot_joint_dynamics<T, Width>(
                                 models::floating_hinge<double>().template cast<T>());
                         } });
        cases.push_back({ "external_forces" + suffix, [] {
                             test_external_forces<T, Width>(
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

} // namespace articulus_test::simd_coriolis_centroidal
