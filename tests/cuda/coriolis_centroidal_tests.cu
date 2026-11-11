#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/dynamics_product_parity.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/test_runner.hpp"

using namespace articulus_test;
using namespace articulus_test::product_parity;

namespace
{

    namespace cu = articulus::cuda;

    // Runs every product on the device against the scalar routines, with the 6-vectors and maps
    // on device arrays in both layouts. Coordinate results are coordinate-major in the Batch's own
    // arrays. Both `x` and `a` travel in the batch's `a`, and both `dx` and `da` in its `da`.
    template <class T>
    Results<T> device_results(const cu::DeviceModel<T>& model, cu::Batch<T>& batch,
        const articulus::Model<T>& host_model, const Inputs<T>& in, bool robot_major)
    {
        const int size = in.batch;
        const int nv = in.nv;
        const auto wide = [&](const std::vector<T>& values, int entries) {
            return robot_major ? values : to_coordinate_major(values, entries, size);
        };
        const auto unwide = [&](const std::vector<T>& values, int entries) {
            return robot_major ? values : to_robot_major(values, entries, size);
        };
        const auto wait = [] { cu::detail::check(cudaDeviceSynchronize(), "product tests"); };
        const auto upload = [&](const std::vector<T>& second) {
            wait();
            articulus::BatchState<T> state(host_model, size);
            state.q = to_coordinate_major(in.q, in.nq, size);
            state.v = to_coordinate_major(in.v, nv, size);
            state.a = to_coordinate_major(second, nv, size);
            batch.upload_state(state);
        };
        batch.upload_dq(to_coordinate_major(in.dq, nv, size));
        batch.upload_dv(to_coordinate_major(in.dv, nv, size));
        batch.upload_tau_bar(to_coordinate_major(in.y_bar, nv, size));
        const auto upload_da = [&](const std::vector<T>& values) {
            wait();
            batch.upload_da(to_coordinate_major(values, nv, size));
        };
        DeviceArray<T> f(wide(in.f, 6)), df(wide(in.df, 6)), bar6(wide(in.bar6, 6));
        Results<T> out;
        const auto fetch = [&](const char* name, T* source) {
            wait();
            std::vector<T> values;
            batch.download(source, values);
            out[name] = to_robot_major(values, nv, size);
        };
        const auto y = [&](const char* name) { fetch(name, batch.tau_data()); };
        const auto dy = [&](const char* name) { fetch(name, batch.rnea_jvp_dtau_device()); };
        const auto q_bar = [&](const char* name) { fetch(name, batch.rnea_vjp_q_bar_device()); };
        const auto v_bar = [&](const char* name) { fetch(name, batch.rnea_vjp_v_bar_device()); };
        const auto x_bar = [&](const char* name) { fetch(name, batch.rnea_vjp_a_bar_device()); };
        const auto fetch_wide = [&](const char* name, DeviceArray<T>& array, int entries) {
            out[name] = unwide(array.download(), entries);
        };
        DeviceArray<T> h6(static_cast<std::size_t>(size) * 6),
            dh6(static_cast<std::size_t>(size) * 6);

        upload(in.x);
        upload_da(in.dx);
        cu::nonlinear_effects(model, batch);
        y("nle");
        cu::nonlinear_effects_jvp(model, batch);
        y("nle_jvp_y");
        dy("nle_jvp_dy");
        cu::nonlinear_effects_vjp(model, batch);
        y("nle_vjp_y");
        q_bar("nle_vjp_q");
        v_bar("nle_vjp_v");

        cu::coriolis_matrix(model, batch);
        wait();
        std::vector<T> C(static_cast<std::size_t>(nv) * nv * size);
        cu::detail::check(cudaMemcpy(C.data(), batch.dtau_dq_device(), C.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
            "download C");
        out["C"] = to_robot_major(C, nv * nv, size);

        cu::coriolis_matvec(model, batch);
        y("Cx");
        cu::coriolis_transpose_matvec(model, batch);
        y("Ctx");
        cu::coriolis_matvec_jvp(model, batch);
        y("Cx_jvp_y");
        dy("Cx_jvp_dy");
        cu::coriolis_transpose_matvec_jvp(model, batch);
        y("Ctx_jvp_y");
        dy("Ctx_jvp_dy");
        cu::coriolis_matvec_vjp(model, batch);
        y("Cx_vjp_y");
        q_bar("Cx_vjp_q");
        v_bar("Cx_vjp_v");
        x_bar("Cx_vjp_x");
        cu::coriolis_transpose_matvec_vjp(model, batch);
        y("Ctx_vjp_y");
        q_bar("Ctx_vjp_q");
        v_bar("Ctx_vjp_v");
        x_bar("Ctx_vjp_x");

        cu::centroidal_momentum(model, batch, h6.data, robot_major);
        fetch_wide("h", h6, 6);
        cu::centroidal_map_matvec(model, batch, h6.data, robot_major);
        fetch_wide("Ax", h6, 6);
        cu::centroidal_map_transpose_matvec(model, batch, f.data, robot_major);
        y("Atf");
        cu::centroidal_momentum_jvp(model, batch, h6.data, dh6.data, robot_major);
        fetch_wide("h_jvp_y", h6, 6);
        fetch_wide("h_jvp_dy", dh6, 6);
        cu::centroidal_map_matvec_jvp(model, batch, h6.data, dh6.data, robot_major);
        fetch_wide("Ax_jvp_y", h6, 6);
        fetch_wide("Ax_jvp_dy", dh6, 6);
        cu::centroidal_momentum_vjp(model, batch, bar6.data, h6.data, robot_major);
        q_bar("h_vjp_q");
        v_bar("h_vjp_v");
        fetch_wide("h_vjp_y", h6, 6);
        cu::centroidal_map_matvec_vjp(model, batch, bar6.data, h6.data, robot_major);
        q_bar("Ax_vjp_q");
        x_bar("Ax_vjp_x");
        fetch_wide("Ax_vjp_y", h6, 6);
        cu::centroidal_map_transpose_matvec_jvp(model, batch, f.data, df.data, robot_major);
        y("Atf_jvp_y");
        dy("Atf_jvp_dy");
        cu::centroidal_map_transpose_matvec_vjp(model, batch, f.data, h6.data, robot_major);
        y("Atf_vjp_y");
        q_bar("Atf_vjp_q");
        fetch_wide("Atf_vjp_f", h6, 6);

        upload(in.a);
        upload_da(in.da);
        cu::centroidal_momentum_time_variation(model, batch, h6.data, dh6.data, robot_major);
        fetch_wide("tv_h", h6, 6);
        fetch_wide("tv_dh", dh6, 6);
        cu::centroidal_momentum_time_variation_jvp(model, batch, h6.data, dh6.data, robot_major);
        fetch_wide("tv_jvp_y", h6, 6);
        fetch_wide("tv_jvp_dy", dh6, 6);
        cu::centroidal_momentum_time_variation_vjp(model, batch, bar6.data, h6.data, robot_major);
        q_bar("tv_vjp_q");
        v_bar("tv_vjp_v");
        x_bar("tv_vjp_a");
        fetch_wide("tv_vjp_y", h6, 6);

        upload(in.x);
        upload_da(in.dx);
        cu::centroidal_map_time_variation_matvec(model, batch, h6.data, robot_major);
        fetch_wide("dAx", h6, 6);
        cu::centroidal_map_time_variation_transpose_matvec(model, batch, f.data, robot_major);
        y("dAtf");
        cu::centroidal_map_time_variation_matvec_jvp(model, batch, h6.data, dh6.data, robot_major);
        fetch_wide("dAx_jvp_y", h6, 6);
        fetch_wide("dAx_jvp_dy", dh6, 6);
        cu::centroidal_map_time_variation_matvec_vjp(model, batch, bar6.data, h6.data, robot_major);
        q_bar("dAx_vjp_q");
        v_bar("dAx_vjp_v");
        x_bar("dAx_vjp_x");
        fetch_wide("dAx_vjp_y", h6, 6);
        cu::centroidal_map_time_variation_transpose_matvec_jvp(
            model, batch, f.data, df.data, robot_major);
        y("dAtf_jvp_y");
        dy("dAtf_jvp_dy");
        cu::centroidal_map_time_variation_transpose_matvec_vjp(
            model, batch, f.data, h6.data, robot_major);
        y("dAtf_vjp_y");
        q_bar("dAtf_vjp_q");
        v_bar("dAtf_vjp_v");
        fetch_wide("dAtf_vjp_f", h6, 6);

        const std::size_t map_size = static_cast<std::size_t>(nv) * 6 * size;
        DeviceArray<T> A(map_size), dA(map_size), Ig(static_cast<std::size_t>(36) * size);
        cu::centroidal_map_columns(model, batch, A.data, dA.data, Ig.data, robot_major);
        fetch_wide("A", A, nv * 6);
        fetch_wide("dA", dA, nv * 6);
        fetch_wide("Ig", Ig, 36);

        upload(in.a);
        DeviceArray<T> dh_dq(map_size), dhdot_dq(map_size), dhdot_dv(map_size), dhdot_da(map_size);
        cu::centroidal_dynamics_derivatives(
            model, batch, dh_dq.data, dhdot_dq.data, dhdot_dv.data, dhdot_da.data, robot_major);
        fetch_wide("dh_dq", dh_dq, nv * 6);
        fetch_wide("dhdot_dq", dhdot_dq, nv * 6);
        fetch_wide("dhdot_dv", dhdot_dv, nv * 6);
        fetch_wide("dhdot_da", dhdot_da, nv * 6);

        DeviceArray<T> matrix_bar(wide(in.matrix_bar, nv * nv)), map_bar(wide(in.map_bar, nv * 6)),
            rate_bar(wide(in.rate_bar, nv * 6));
        const std::size_t square = static_cast<std::size_t>(nv) * nv * size;
        DeviceArray<T> C_jvp(square), dC_jvp(square), dA_jvp(map_size), ddA_jvp(map_size);
        cu::coriolis_matrix_jvp(model, batch, C_jvp.data, dC_jvp.data, robot_major);
        fetch_wide("C_jvp_y", C_jvp, nv * nv);
        fetch_wide("C_jvp_dy", dC_jvp, nv * nv);
        cu::coriolis_matrix_vjp(model, batch, matrix_bar.data, robot_major);
        q_bar("C_vjp_q");
        v_bar("C_vjp_v");
        cu::centroidal_map_vjp(model, batch, map_bar.data, robot_major);
        q_bar("A_vjp_q");
        DeviceArray<T> inertia_bar(wide(in.inertia_bar, 36));
        cu::centroidal_map_vjp(model, batch, map_bar.data, inertia_bar.data, robot_major);
        q_bar("AI_vjp_q");
        DeviceArray<T> AI_A(map_size), AI_dA(map_size), AI_I(static_cast<std::size_t>(36) * size),
            AI_dI(static_cast<std::size_t>(36) * size);
        cu::centroidal_map_jvp(
            model, batch, AI_A.data, AI_dA.data, AI_I.data, AI_dI.data, robot_major);
        fetch_wide("AI_jvp_A", AI_A, nv * 6);
        fetch_wide("AI_jvp_dA", AI_dA, nv * 6);
        fetch_wide("AI_jvp_I", AI_I, 36);
        fetch_wide("AI_jvp_dI", AI_dI, 36);
        cu::centroidal_map_time_variation_jvp(model, batch, dA_jvp.data, ddA_jvp.data, robot_major);
        fetch_wide("dA_jvp_y", dA_jvp, nv * 6);
        fetch_wide("dA_jvp_dy", ddA_jvp, nv * 6);
        cu::centroidal_map_time_variation_vjp(model, batch, rate_bar.data, robot_major);
        q_bar("dA_vjp_q");
        v_bar("dA_vjp_v");

        cu::generalized_gravity(model, batch);
        y("g");
        cu::generalized_gravity_jvp(model, batch);
        y("g_jvp_y");
        dy("g_jvp_dy");
        cu::generalized_gravity_vjp(model, batch);
        y("g_vjp_y");
        q_bar("g_vjp_q");
        DeviceArray<T> energy(static_cast<std::size_t>(size));
        cu::potential_energy(model, batch, energy.data, true);
        fetch_wide("V", energy, 1);
        q_bar("V_q");
        cu::kinetic_energy(model, batch, energy.data, true);
        fetch_wide("T", energy, 1);
        q_bar("T_q");
        v_bar("T_v");
        return out;
    }

    template <class T>
    void compare(const articulus::Model<T>& model, cu::DeviceModel<T>& device, cu::Batch<T>& batch,
        const std::vector<articulus::Model<T>>& models, const Inputs<T>& in,
        const std::string& label)
    {
        const Results<T> expected = scalar_results(models, in);
        expect_results_match(
            expected, device_results(device, batch, model, in, false), label + " coordinate");
        expect_results_match(
            expected, device_results(device, batch, model, in, true), label + " robot-major");
    }

    template <class T> void test_shared(const articulus::Model<T>& model, int size)
    {
        const Inputs<T> in(model, size, 91);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        compare(model, device, batch, std::vector<articulus::Model<T>>(size, model), in, "shared");
    }

    template <class T> void test_per_robot(const articulus::Model<T>& model, int size)
    {
        const auto parameters = per_robot::make_parameters(model, size);
        const Inputs<T> in(model, size, 92);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        batch.upload_inertias(parameters.inertias);
        batch.upload_gravity(parameters.gravity);
        compare(model, device, batch, parameters.models, in, "per-robot inertia and gravity");
    }

    template <class T>
    void test_per_robot_joint_dynamics(const articulus::Model<T>& model, int size)
    {
        const auto parameters = per_robot::make_joint_parameters(model, size);
        const Inputs<T> in(model, size, 93);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        batch.upload_armature(parameters.armature);
        batch.upload_damping(parameters.damping);
        batch.upload_friction(parameters.friction, parameters.friction_velocity);
        compare(model, device, batch, parameters.models, in, "per-robot joint dynamics");
    }

    // The batch's external forces, as for RNEA.
    template <class T> void test_external_forces(const articulus::Model<T>& model, int size)
    {
        const Inputs<T> in(model, size, 94);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        std::vector<T> forces(static_cast<std::size_t>(model.num_bodies()) * 6 * size, T(0));
        for (int robot = 0; robot < size; ++robot) {
            for (int component = 0; component < 6; ++component) {
                forces[(static_cast<std::size_t>(model.num_bodies() - 1) * 6 + component) * size
                    + robot] = T(0.1) * T(component + 1) * T(robot + 1);
            }
        }
        articulus::BatchState<T> state(model, size);
        state.q = to_coordinate_major(in.q, in.nq, size);
        state.v = to_coordinate_major(in.v, in.nv, size);
        std::fill(state.a.begin(), state.a.end(), T(0));
        batch.upload_state(state);
        batch.upload_external_forces(forces);
        std::vector<T> tau, h;
        cu::rnea(device, batch);
        cu::detail::check(cudaDeviceSynchronize(), "external forces");
        batch.download(batch.tau_data(), tau);
        cu::nonlinear_effects(device, batch);
        cu::detail::check(cudaDeviceSynchronize(), "external forces");
        batch.download(batch.tau_data(), h);
        for (std::size_t i = 0; i < h.size(); ++i) {
            expect_near(h[i], tau[i], tolerance_of<T>(), "external forces as for RNEA");
        }
    }

    template <class T> void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back({ "external_forces" + suffix, [] {
                             test_external_forces<T>(
                                 models::branching_tree<double>().template cast<T>(), 5);
                         } });
        cases.push_back({ "branching" + suffix,
            [] { test_shared<T>(models::branching_tree<double>().template cast<T>(), 7); } });
        cases.push_back(
            { "massive_root" + suffix, [] {
                 test_shared<T>(
                     models::with_massive_root(models::branching_tree<double>()).template cast<T>(),
                     5);
             } });
        cases.push_back({ "floating" + suffix,
            [] { test_shared<T>(models::floating_hinge<double>().template cast<T>(), 33); } });
        cases.push_back({ "mimic" + suffix, [] {
                             test_shared<T>(
                                 cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 7);
                         } });
        cases.push_back({ "mimic_floating" + suffix, [] {
                             test_shared<T>(
                                 cuda_mimic::make_mimic_model<double>(true).template cast<T>(), 5);
                         } });
        cases.push_back({ "per_robot" + suffix,
            [] { test_per_robot<T>(models::branching_tree<double>().template cast<T>(), 7); } });
        cases.push_back({ "per_robot_mimic" + suffix, [] {
                             test_per_robot<T>(
                                 cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 5);
                         } });
        cases.push_back({ "per_robot_joint_dynamics" + suffix, [] {
                             test_per_robot_joint_dynamics<T>(
                                 models::floating_hinge<double>().template cast<T>(), 7);
                         } });
    }

} // namespace

articulus_test::TestCases cuda_coriolis_centroidal_cases()
{
    TestCases cases;
    add_cases<double>(cases, "<double>");
    add_cases<float>(cases, "<float>");
    return cases;
}
