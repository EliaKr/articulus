#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "../support/contact_parity.hpp"
#include "../support/cuda_device_array.hpp"
#include "../support/cuda_mimic_batch.hpp"
#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/test_runner.hpp"

using namespace articulus_test;
using namespace articulus_test::contact_parity;

namespace
{

    namespace cu = articulus::cuda;

    // Every function that takes contacts, on the device, returned robot-major. The functions
    // that read `a` run before ABA, which writes it.
    template <class T>
    Results<T> device_results(const cu::DeviceModel<T>& model, cu::Batch<T>& batch,
        const articulus::Model<T>& host_model, const articulus::ContactSet<T>& set,
        const ContactInputs<T>& in)
    {
        const Inputs<T>& b = in.base;
        const int size = b.batch, nv = b.nv, dim = in.dimension;
        const auto major = [&](const std::vector<T>& values, int entries) {
            return to_coordinate_major(values, entries, size);
        };
        const auto wait = [] { cu::detail::check(cudaDeviceSynchronize(), "contact tests"); };
        const auto upload_state = [&] {
            wait();
            articulus::BatchState<T> state(host_model, size);
            state.q = major(b.q, b.nq);
            state.v = major(b.v, nv);
            state.a = major(b.a, nv);
            state.tau = major(in.tau, nv);
            batch.upload_state(state);
            batch.upload_tau(state);
        };
        batch.upload_contacts(set);
        batch.upload_contact_forces(major(in.lambda, dim));
        batch.upload_contact_force_tangent(major(in.dlambda, dim));
        batch.upload_dq(major(b.dq, nv));
        batch.upload_dv(major(b.dv, nv));
        batch.upload_da(major(b.da, nv));
        batch.upload_dtau(major(in.dtau, nv));
        batch.upload_tau_bar(major(b.y_bar, nv));
        batch.upload_a_bar(major(b.y_bar, nv));

        Results<T> out;
        const auto coordinates = [&](const char* name, const T* source) {
            wait();
            std::vector<T> values;
            batch.download(source, values);
            out[name] = to_robot_major(values, nv, size);
        };
        const auto lambda_bar = [&](const char* name) {
            wait();
            std::vector<T> values;
            batch.download_contact_force_bar(values);
            out[name] = to_robot_major(values, dim, size);
        };
        const auto device = [&](const char* name, DeviceArray<T>& array, int entries) {
            out[name] = to_robot_major(array.download(), entries, size);
        };
        const auto matrices
            = [&](const char* first, const char* second, const char* third, auto&& download) {
                  wait();
                  const std::size_t count = static_cast<std::size_t>(nv) * nv * size;
                  std::vector<T> a(count), c(count), d(count);
                  download(a, c, d);
                  out[first] = to_robot_major(a, nv * nv, size);
                  out[second] = to_robot_major(c, nv * nv, size);
                  if (third != nullptr) {
                      out[third] = to_robot_major(d, nv * nv, size);
                  }
              };
        DeviceArray<T> y(static_cast<std::size_t>(nv) * size), dy(y.size),
            r(static_cast<std::size_t>(dim) * size), dr(r.size),
            Jc(static_cast<std::size_t>(dim) * nv * size), y_bar(major(b.y_bar, nv)),
            r_bar(major(in.r_bar, dim));

        upload_state();
        cu::rnea(model, batch);
        coordinates("rnea", batch.tau_data());
        cu::rnea_jvp(model, batch);
        coordinates("rnea_jvp_y", batch.tau_data());
        coordinates("rnea_jvp_dy", batch.rnea_jvp_dtau_device());
        cu::rnea_vjp(model, batch);
        coordinates("rnea_vjp_y", batch.tau_data());
        coordinates("rnea_vjp_q", batch.rnea_vjp_q_bar_device());
        coordinates("rnea_vjp_v", batch.rnea_vjp_v_bar_device());
        coordinates("rnea_vjp_a", batch.rnea_vjp_a_bar_device());
        lambda_bar("rnea_vjp_l");
        cu::rnea_derivatives(model, batch);
        matrices("rnea_dq", "rnea_dv", nullptr,
            [&](auto& a, auto& c, auto&) { batch.download_rnea_derivatives(a, c); });
        cu::nonlinear_effects(model, batch);
        coordinates("h", batch.tau_data());
        cu::nonlinear_effects_jvp(model, batch);
        coordinates("h_jvp_y", batch.tau_data());
        coordinates("h_jvp_dy", batch.rnea_jvp_dtau_device());
        cu::nonlinear_effects_vjp(model, batch);
        coordinates("h_vjp_y", batch.tau_data());
        coordinates("h_vjp_q", batch.rnea_vjp_q_bar_device());
        coordinates("h_vjp_v", batch.rnea_vjp_v_bar_device());
        lambda_bar("h_vjp_l");

        cu::contact_jacobian(model, batch, Jc.data);
        device("Jc", Jc, dim * nv);
        cu::contact_jacobian_transpose_matvec(model, batch, y.data);
        device("Jtl", y, nv);
        cu::contact_jacobian_transpose_matvec_jvp(model, batch, y.data, dy.data);
        device("Jtl_jvp_y", y, nv);
        device("Jtl_jvp_dy", dy, nv);
        cu::contact_jacobian_transpose_matvec_vjp(model, batch, y_bar.data, y.data);
        device("Jtl_vjp_y", y, nv);
        coordinates("Jtl_vjp_q", batch.rnea_vjp_q_bar_device());
        lambda_bar("Jtl_vjp_l");
        cu::contact_acceleration(model, batch, r.data);
        device("r", r, dim);
        cu::contact_acceleration_jvp(model, batch, r.data, dr.data);
        device("r_jvp_y", r, dim);
        device("r_jvp_dy", dr, dim);
        cu::contact_acceleration_vjp(model, batch, r_bar.data, r.data);
        device("r_vjp_y", r, dim);
        coordinates("r_vjp_q", batch.rnea_vjp_q_bar_device());
        coordinates("r_vjp_v", batch.rnea_vjp_v_bar_device());
        coordinates("r_vjp_a", batch.rnea_vjp_a_bar_device());

        upload_state();
        cu::aba(model, batch);
        coordinates("aba", batch.a_data());
        cu::aba_jvp(model, batch);
        coordinates("aba_jvp_y", batch.a_data());
        coordinates("aba_jvp_dy", batch.aba_jvp_da_device());
        cu::aba_vjp(model, batch);
        coordinates("aba_vjp_y", batch.a_data());
        coordinates("aba_vjp_tau", batch.aba_vjp_tau_bar_device());
        coordinates("aba_vjp_q", batch.aba_vjp_q_bar_device());
        coordinates("aba_vjp_v", batch.aba_vjp_v_bar_device());
        lambda_bar("aba_vjp_l");
        cu::aba_derivatives(model, batch);
        matrices("aba_dq", "aba_dv", "aba_dtau",
            [&](auto& a, auto& c, auto& d) { batch.download_aba_derivatives(a, c, d); });
        coordinates("aba_a", batch.a_data());
        wait();
        return out;
    }

    template <class T>
    void compare(const articulus::Model<T>& model, cu::Batch<T>& batch,
        const cu::DeviceModel<T>& device, const std::vector<articulus::Model<T>>& models,
        const std::string& label)
    {
        const auto contacts = contacts_of(model);
        const articulus::ContactSet<T> set(model, contacts);
        const ContactInputs<T> in(model, batch.batch_size(), set.force_dimension(), 95);
        expect_results_match(scalar_results(models, contacts, in),
            device_results(device, batch, model, set, in), label);
        batch.clear_contacts();
    }

    template <class T> void test_shared(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        compare(model, batch, device, std::vector<articulus::Model<T>>(size, model), "shared");
    }

    template <class T> void test_per_robot(const articulus::Model<T>& base, int size)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        const auto parameters = per_robot::make_parameters(model, size);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, size);
        batch.upload_inertias(parameters.inertias);
        batch.upload_gravity(parameters.gravity);
        compare(model, batch, device, parameters.models, "per-robot inertia and gravity");
    }

    // Without a set the batch's dynamics ignore contacts, and the contact functions refuse.
    template <class T> void test_cleared(const articulus::Model<T>& base)
    {
        const articulus::Model<T> model = with_contact_frames(base);
        cu::DeviceModel<T> device(model);
        cu::Batch<T> batch(device, 3);
        articulus::BatchState<T> state(model, 3);
        batch.upload_state(state);
        cu::rnea(device, batch);
        std::vector<T> plain, with;
        cu::detail::check(cudaDeviceSynchronize(), "cleared");
        batch.download(batch.tau_data(), plain);
        const articulus::ContactSet<T> set(model, contacts_of(model));
        batch.upload_contacts(set);
        cu::rnea(device, batch);
        cu::detail::check(cudaDeviceSynchronize(), "zero forces");
        batch.download(batch.tau_data(), with);
        for (std::size_t i = 0; i < plain.size(); ++i) {
            expect_near(with[i], plain[i], tolerance_of<T>(), "zero contact forces change nothing");
        }
        batch.clear_contacts();
        expect(!batch.has_contacts(), "clear_contacts detaches the set");
        DeviceArray<T> y(static_cast<std::size_t>(model.nv()) * 3);
        expect_throws_as<std::logic_error>(
            [&] { cu::contact_jacobian_transpose_matvec(device, batch, y.data); },
            "contact functions need a set");
    }

    template <class T> void add_cases(TestCases& cases, const std::string& suffix)
    {
        cases.push_back({ "branching" + suffix,
            [] { test_shared<T>(models::branching_tree<double>().template cast<T>(), 7); } });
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
        cases.push_back({ "cleared" + suffix,
            [] { test_cleared<T>(models::branching_tree<double>().template cast<T>()); } });
    }

} // namespace

articulus_test::TestCases cuda_contacts_cases()
{
    TestCases cases;
    add_cases<double>(cases, "<double>");
    add_cases<float>(cases, "<float>");
    return cases;
}
