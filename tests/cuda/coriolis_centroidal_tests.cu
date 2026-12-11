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

namespace {

    namespace cu = articulus::cuda;

    // Runs every product on the device against the scalar routines, the 6-vectors and maps on
    // device arrays and the coordinate results in the Batch's own arrays, all robot-major. Both
    // `x` and `a` travel in the batch's `a`, and both `dx` and `da` in its `da`.
    template <class T>
    Results<T> device_results(const cu::DeviceModel<T>& model, cu::Batch<T>& batch,
        const articulus::Model<T>& host_model, const Inputs<T>& in)
    {
        const int size = in.batch;
        const int nv = in.nv;
        const auto wait = [] { cu::detail::check(cudaDeviceSynchronize(), "product tests"); };
        const auto upload = [&](const std::vector<T>& second) {
            wait();
            articulus::BatchState<T> state(host_model, size);
            state.q = in.q;
            state.v = in.v;
            state.a = second;
            batch.upload_state(state);
        };
        batch.upload_dq(in.dq);
        batch.upload_dv(in.dv);
        batch.upload_tau_bar(in.y_bar);
        const auto upload_da = [&](const std::vector<T>& values) {
            wait();
            batch.upload_da(values);
        };
        DeviceArray<T> f(in.f), df(in.df), bar6(in.bar6);
        Results<T> out;
        const auto fetch = [&](const char* name, T* source) {
            wait();
            std::vector<T> values;
            batch.download(source, values);
            out[name] = values;
        };
        const auto y = [&](const char* name) { fetch(name, batch.tau_data()); };
        const auto dy = [&](const char* name) { fetch(name, batch.rnea_jvp_dtau_device()); };
        const auto q_bar = [&](const char* name) { fetch(name, batch.rnea_vjp_q_bar_device()); };
        const auto v_bar = [&](const char* name) { fetch(name, batch.rnea_vjp_v_bar_device()); };
        const auto x_bar = [&](const char* name) { fetch(name, batch.rnea_vjp_a_bar_device()); };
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
        out["C"] = C;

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

        cu::centroidal_momentum(model, batch, h6.data);
        out["h"] = h6.download();
        cu::centroidal_map_matvec(model, batch, h6.data);
        out["Ax"] = h6.download();
        cu::centroidal_map_transpose_matvec(model, batch, f.data);
        y("Atf");
        cu::centroidal_momentum_jvp(model, batch, h6.data, dh6.data);
        out["h_jvp_y"] = h6.download();
        out["h_jvp_dy"] = dh6.download();
        cu::centroidal_map_matvec_jvp(model, batch, h6.data, dh6.data);
        out["Ax_jvp_y"] = h6.download();
        out["Ax_jvp_dy"] = dh6.download();
        cu::centroidal_momentum_vjp(model, batch, bar6.data, h6.data);
        q_bar("h_vjp_q");
        v_bar("h_vjp_v");
        out["h_vjp_y"] = h6.download();
        cu::centroidal_map_matvec_vjp(model, batch, bar6.data, h6.data);
        q_bar("Ax_vjp_q");
        x_bar("Ax_vjp_x");
        out["Ax_vjp_y"] = h6.download();
        cu::centroidal_map_transpose_matvec_jvp(model, batch, f.data, df.data);
        y("Atf_jvp_y");
        dy("Atf_jvp_dy");
        cu::centroidal_map_transpose_matvec_vjp(model, batch, f.data, h6.data);
        y("Atf_vjp_y");
        q_bar("Atf_vjp_q");
        out["Atf_vjp_f"] = h6.download();

        upload(in.a);
        upload_da(in.da);
        cu::centroidal_momentum_time_variation(model, batch, h6.data, dh6.data);
        out["tv_h"] = h6.download();
        out["tv_dh"] = dh6.download();
        cu::centroidal_momentum_time_variation_jvp(model, batch, h6.data, dh6.data);
        out["tv_jvp_y"] = h6.download();
        out["tv_jvp_dy"] = dh6.download();
        cu::centroidal_momentum_time_variation_vjp(model, batch, bar6.data, h6.data);
        q_bar("tv_vjp_q");
        v_bar("tv_vjp_v");
        x_bar("tv_vjp_a");
        out["tv_vjp_y"] = h6.download();

        upload(in.x);
        upload_da(in.dx);
        cu::centroidal_map_time_variation_matvec(model, batch, h6.data);
        out["dAx"] = h6.download();
        cu::centroidal_map_time_variation_transpose_matvec(model, batch, f.data);
        y("dAtf");
        cu::centroidal_map_time_variation_matvec_jvp(model, batch, h6.data, dh6.data);
        out["dAx_jvp_y"] = h6.download();
        out["dAx_jvp_dy"] = dh6.download();
        cu::centroidal_map_time_variation_matvec_vjp(model, batch, bar6.data, h6.data);
        q_bar("dAx_vjp_q");
        v_bar("dAx_vjp_v");
        x_bar("dAx_vjp_x");
        out["dAx_vjp_y"] = h6.download();
        cu::centroidal_map_time_variation_transpose_matvec_jvp(model, batch, f.data, df.data);
        y("dAtf_jvp_y");
        dy("dAtf_jvp_dy");
        cu::centroidal_map_time_variation_transpose_matvec_vjp(model, batch, f.data, h6.data);
        y("dAtf_vjp_y");
        q_bar("dAtf_vjp_q");
        v_bar("dAtf_vjp_v");
        out["dAtf_vjp_f"] = h6.download();

        const std::size_t map_size = static_cast<std::size_t>(nv) * 6 * size;
        DeviceArray<T> A(map_size), dA(map_size), Ig(static_cast<std::size_t>(36) * size);
        cu::centroidal_map_columns(model, batch, A.data, dA.data, Ig.data);
        out["A"] = A.download();
        out["dA"] = dA.download();
        out["Ig"] = Ig.download();

        upload(in.a);
        DeviceArray<T> dh_dq(map_size), dhdot_dq(map_size), dhdot_dv(map_size), dhdot_da(map_size);
        cu::centroidal_dynamics_derivatives(
            model, batch, dh_dq.data, dhdot_dq.data, dhdot_dv.data, dhdot_da.data);
        out["dh_dq"] = dh_dq.download();
        out["dhdot_dq"] = dhdot_dq.download();
        out["dhdot_dv"] = dhdot_dv.download();
        out["dhdot_da"] = dhdot_da.download();

        DeviceArray<T> matrix_bar(in.matrix_bar), map_bar(in.map_bar), rate_bar(in.rate_bar);
        const std::size_t square = static_cast<std::size_t>(nv) * nv * size;
        DeviceArray<T> C_jvp(square), dC_jvp(square), dA_jvp(map_size), ddA_jvp(map_size);
        cu::coriolis_matrix_jvp(model, batch, C_jvp.data, dC_jvp.data);
        out["C_jvp_y"] = C_jvp.download();
        out["C_jvp_dy"] = dC_jvp.download();
        cu::coriolis_matrix_vjp(model, batch, matrix_bar.data);
        q_bar("C_vjp_q");
        v_bar("C_vjp_v");
        cu::centroidal_map_vjp(model, batch, map_bar.data);
        q_bar("A_vjp_q");
        DeviceArray<T> inertia_bar(in.inertia_bar);
        cu::centroidal_map_vjp(model, batch, map_bar.data, inertia_bar.data);
        q_bar("AI_vjp_q");
        DeviceArray<T> AI_A(map_size), AI_dA(map_size), AI_I(static_cast<std::size_t>(36) * size),
            AI_dI(static_cast<std::size_t>(36) * size);
        cu::centroidal_map_jvp(model, batch, AI_A.data, AI_dA.data, AI_I.data, AI_dI.data);
        out["AI_jvp_A"] = AI_A.download();
        out["AI_jvp_dA"] = AI_dA.download();
        out["AI_jvp_I"] = AI_I.download();
        out["AI_jvp_dI"] = AI_dI.download();
        cu::centroidal_map_time_variation_jvp(model, batch, dA_jvp.data, ddA_jvp.data);
        out["dA_jvp_y"] = dA_jvp.download();
        out["dA_jvp_dy"] = ddA_jvp.download();
        cu::centroidal_map_time_variation_vjp(model, batch, rate_bar.data);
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
        out["V"] = energy.download();
        q_bar("V_q");
        cu::kinetic_energy(model, batch, energy.data, true);
        out["T"] = energy.download();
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
        expect_results_match(expected, device_results(device, batch, model, in), label);
    }

    template <class T>
    void test_shared(const articulus::Model<T>& model, int size)
    {
        const Inputs<T> in(model, size, 91);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        compare(model, device, batch, std::vector<articulus::Model<T>>(size, model), in, "shared");
    }

    template <class T>
    void test_per_robot(const articulus::Model<T>& model, int size)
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
    template <class T>
    void test_external_forces(const articulus::Model<T>& model, int size)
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
        state.q = in.q;
        state.v = in.v;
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

    template <class T>
    void test_energy_jvp(const articulus::Model<T>& model, int size)
    {
        const Inputs<T> in(model, size, 95);
        const int nv = model.nv();
        const int nq = model.nq();
        constexpr int count = 3;
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        articulus::BatchState<T> state(model, size);
        state.q = in.q;
        state.v = in.v;
        batch.upload_state(state);
        batch.upload_dq(in.dq);
        batch.upload_dv(in.dv);

        T* d_e = batch.scratch_device(0, static_cast<std::size_t>(size));
        T* d_de = batch.scratch_device(1, static_cast<std::size_t>(size));
        cu::potential_energy_jvp(device, batch, d_e, d_de);
        cu::detail::check(cudaDeviceSynchronize(), "potential_energy_jvp");
        std::vector<T> v_out(static_cast<std::size_t>(size));
        std::vector<T> dv_out(static_cast<std::size_t>(size));
        cu::detail::check(
            cudaMemcpy(v_out.data(), d_e, v_out.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy V");
        cu::detail::check(
            cudaMemcpy(dv_out.data(), d_de, dv_out.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy dV");

        cu::kinetic_energy_jvp(device, batch, d_e, d_de);
        cu::detail::check(cudaDeviceSynchronize(), "kinetic_energy_jvp");
        std::vector<T> t_out(static_cast<std::size_t>(size));
        std::vector<T> dt_out(static_cast<std::size_t>(size));
        cu::detail::check(
            cudaMemcpy(t_out.data(), d_e, t_out.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy T");
        cu::detail::check(
            cudaMemcpy(dt_out.data(), d_de, dt_out.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "copy dT");

        // Multi-tangent TangentGroup<T> test
        const std::size_t group_nv = static_cast<std::size_t>(size) * count * nv;
        std::vector<T> dq_grp(group_nv), dv_grp(group_nv);
        for (int r = 0; r < size; ++r) {
            for (int j = 0; j < count; ++j) {
                for (int k = 0; k < nv; ++k) {
                    const T scale = T(j + 1) * T(0.5);
                    dq_grp[(static_cast<std::size_t>(r) * count + j) * nv + k]
                        = scale * in.dq[static_cast<std::size_t>(r) * nv + k];
                    dv_grp[(static_cast<std::size_t>(r) * count + j) * nv + k]
                        = scale * in.dv[static_cast<std::size_t>(r) * nv + k];
                }
            }
        }
        T* d_dq_grp = batch.scratch_device(2, group_nv);
        T* d_dv_grp = batch.scratch_device(3, group_nv);
        T* d_de_grp = batch.scratch_device(4, static_cast<std::size_t>(size) * count);
        cu::detail::check(
            cudaMemcpy(d_dq_grp, dq_grp.data(), group_nv * sizeof(T), cudaMemcpyHostToDevice),
            "upload dq_grp");
        cu::detail::check(
            cudaMemcpy(d_dv_grp, dv_grp.data(), group_nv * sizeof(T), cudaMemcpyHostToDevice),
            "upload dv_grp");
        articulus::TangentGroup<T> tg(count);
        tg.dq = d_dq_grp;
        tg.dv = d_dv_grp;

        cu::potential_energy_jvp(device, batch, tg, d_e, d_de_grp);
        cu::detail::check(cudaDeviceSynchronize(), "potential_energy_jvp group");
        std::vector<T> dv_grp_out(static_cast<std::size_t>(size) * count);
        cu::detail::check(cudaMemcpy(dv_grp_out.data(), d_de_grp, dv_grp_out.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
            "copy dV group");

        cu::kinetic_energy_jvp(device, batch, tg, d_e, d_de_grp);
        cu::detail::check(cudaDeviceSynchronize(), "kinetic_energy_jvp group");
        std::vector<T> dt_grp_out(static_cast<std::size_t>(size) * count);
        cu::detail::check(cudaMemcpy(dt_grp_out.data(), d_de_grp, dt_grp_out.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
            "copy dT group");

        articulus::Workspace<T> ws(model);
        std::vector<T> q_bar(nv), v_bar(nv);
        for (int r = 0; r < size; ++r) {
            const T* qr = in.q.data() + static_cast<std::size_t>(r) * nq;
            const T* vr = in.v.data() + static_cast<std::size_t>(r) * nv;
            const T* dqr = in.dq.data() + static_cast<std::size_t>(r) * nv;
            const T* dvr = in.dv.data() + static_cast<std::size_t>(r) * nv;
            const T v_ref = articulus::potential_energy(model, ws, qr, q_bar.data());
            T dv_ref = T(0);
            for (int k = 0; k < nv; ++k) {
                dv_ref += q_bar[k] * dqr[k];
            }
            expect_near(v_out[r], v_ref, tolerance_of<T>(), "potential_energy_jvp V");
            expect_near(dv_out[r], dv_ref, tolerance_of<T>(), "potential_energy_jvp dV");

            const T t_ref = articulus::kinetic_energy(model, ws, qr, vr, q_bar.data(), v_bar.data());
            T dt_ref = T(0);
            for (int k = 0; k < nv; ++k) {
                dt_ref += q_bar[k] * dqr[k] + v_bar[k] * dvr[k];
            }
            expect_near(t_out[r], t_ref, tolerance_of<T>(), "kinetic_energy_jvp T");
            expect_near(dt_out[r], dt_ref, tolerance_of<T>(), "kinetic_energy_jvp dT");

            for (int j = 0; j < count; ++j) {
                const T scale = T(j + 1) * T(0.5);
                expect_near(dv_grp_out[static_cast<std::size_t>(r) * count + j], scale * dv_ref,
                    tolerance_of<T>(), "potential_energy_jvp group dV");
                expect_near(dt_grp_out[static_cast<std::size_t>(r) * count + j], scale * dt_ref,
                    tolerance_of<T>(), "kinetic_energy_jvp group dT");
            }
        }
    }

    template <class T>
    void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back({"external_forces" + suffix, [] {
                             test_external_forces<T>(
                                 models::branching_tree<double>().template cast<T>(), 5);
                         }});
        cases.push_back({"branching" + suffix,
            [] { test_shared<T>(models::branching_tree<double>().template cast<T>(), 7); }});
        cases.push_back(
            {"massive_root" + suffix, [] {
                 test_shared<T>(
                     models::with_massive_root(models::branching_tree<double>()).template cast<T>(),
                     5);
             }});
        cases.push_back({"floating" + suffix,
            [] { test_shared<T>(models::floating_hinge<double>().template cast<T>(), 33); }});
        cases.push_back({"mimic" + suffix, [] {
                             test_shared<T>(
                                 cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 7);
                         }});
        cases.push_back({"mimic_floating" + suffix, [] {
                             test_shared<T>(
                                 cuda_mimic::make_mimic_model<double>(true).template cast<T>(), 5);
                         }});
        cases.push_back({"per_robot" + suffix,
            [] { test_per_robot<T>(models::branching_tree<double>().template cast<T>(), 7); }});
        cases.push_back({"per_robot_mimic" + suffix, [] {
                             test_per_robot<T>(
                                 cuda_mimic::make_mimic_model<double>(false).template cast<T>(), 5);
                         }});
        cases.push_back({"per_robot_joint_dynamics" + suffix, [] {
                             test_per_robot_joint_dynamics<T>(
                                 models::floating_hinge<double>().template cast<T>(), 7);
                         }});
        cases.push_back({"energy_jvp" + suffix, [] {
                             test_energy_jvp<T>(
                                 models::floating_hinge<double>().template cast<T>(), 9);
                         }});
    }

} // namespace

articulus_test::TestCases cuda_coriolis_centroidal_cases()
{
    TestCases cases;
    add_cases<double>(cases, "<double>");
    add_cases<float>(cases, "<float>");
    return cases;
}
