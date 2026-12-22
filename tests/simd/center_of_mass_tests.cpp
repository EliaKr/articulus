#include <articulus/algorithm/center_of_mass_jvp.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/algorithm/simd/center_of_mass_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/backend_parity.hpp"
#include "../support/frame_kinematics_cases.hpp"
#include "../support/models.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/simd_batch_state.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_center_of_mass
{

    // The SIMD center of mass, its Jacobian and their time derivatives against the scalar
    // routines, robot by robot, on random trees (fixed and floating base, with and without
    // mimic joints) and a batch that is not a multiple of the pack width.
    template <class T, int Width>
    void check_parity(const articulus::Model<T>& model, unsigned seed, const std::string& name)
    {
        const int batch_size = Width + 3;
        const int nv = model.nv();
        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
        const SimdBatchState<T> state(model, batch_size, seed);

        articulus::simd::Workspace<T, Width> workspace(model, batch_size);
        std::vector<articulus::Vec3<T>> com(static_cast<std::size_t>(batch_size)), vcom(com),
            acom(com);
        std::vector<T> jacobian(static_cast<std::size_t>(3) * nv * batch_size),
            derivative(jacobian);
        articulus::simd::center_of_mass(model, workspace, state.packed_q.data(),
            state.packed_v.data(), state.packed_a.data(), com.data(), vcom.data(), acom.data());
        articulus::simd::center_of_mass_jacobian(
            model, workspace, state.packed_q.data(), jacobian.data());
        articulus::simd::center_of_mass_jacobian_time_derivative(
            model, workspace, state.packed_q.data(), state.packed_v.data(), derivative.data());

        // The overloads with fewer outputs agree with the full one.
        std::vector<articulus::Vec3<T>> com_only(com.size()), com2(com.size()), vcom2(com.size());
        articulus::simd::center_of_mass(model, workspace, state.packed_q.data(), com_only.data());
        articulus::simd::center_of_mass(model, workspace, state.packed_q.data(),
            state.packed_v.data(), com2.data(), vcom2.data());

        // The rate cache gives the same COM Jacobian derivative.
        articulus::simd::Workspace<T, Width> rates(model, batch_size);
        articulus::simd::compute_jacobians_time_derivative(
            model, rates, state.packed_q.data(), state.packed_v.data());
        std::vector<T> derivative_rates(derivative.size());
        articulus::simd::center_of_mass_jacobian_time_derivative(
            model, rates, derivative_rates.data());
        for (std::size_t i = 0; i < derivative.size(); ++i) {
            expect_near(derivative_rates[i], derivative[i], tolerance,
                name + " rate-cached COM Jacobian derivative");
        }

        const parity::ComForwardOracle<T> oracle(model, state.q, state.v, state.a);
        for (int robot = 0; robot < batch_size; ++robot) {
            const auto r = static_cast<std::size_t>(robot);
            const std::string label = name + " robot " + std::to_string(robot);
            for (int i = 0; i < 3; ++i) {
                expect_near(com[r][i], oracle.com[r][i], tolerance, label + " COM");
                expect_near(vcom[r][i], oracle.vcom[r][i], tolerance, label + " COM velocity");
                expect_near(acom[r][i], oracle.acom[r][i], tolerance, label + " COM acceleration");
                expect_near(com_only[r][i], oracle.com[r][i], tolerance, label + " COM overload");
                expect_near(
                    com2[r][i], oracle.com[r][i], tolerance, label + " COM (q, v) overload");
                expect_near(
                    vcom2[r][i], oracle.vcom[r][i], tolerance, label + " COM velocity overload");
            }
        }
        oracle.verify_jacobians(jacobian, derivative, tolerance, name);
    }

    template <int Width> void run_width()
    {
        parity::for_each_random_tree("Width " + std::to_string(Width),
            [](const articulus::Model<double>& model, unsigned seed, const std::string& name) {
                check_parity<double, Width>(model, seed, name + " double");
                check_parity<float, Width>(model.cast<float>(), seed, name + " float");
            });
    }

    using frame_kinematics_cases::Inputs;

    template <class T> T tolerance_of() { return std::is_same_v<T, float> ? T(2e-3) : T(1e-9); }

    template <class T, int Width> void test_center_of_mass_vjp(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const Inputs<T> in(model, batch, 1);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        std::vector<T> com_bar(3 * static_cast<std::size_t>(batch)), q_bar(nv * batch);
        for (std::size_t i = 0; i < com_bar.size(); ++i) {
            com_bar[i] = T(0.2) + T(0.1) * T(i % 7);
        }
        const std::vector<T> expected = parity::com_vjp_oracle(model, in.q, com_bar, batch);
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        articulus::simd::center_of_mass_vjp(
            model, workspace, in.q.data(), com_bar.data(), q_bar.data());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            expect_near(q_bar[i], expected[i], tolerance_of<T>(), "center of mass VJP");
        }
    }

    template <class T, int Width>
    void test_center_of_mass_jacobian(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        const Inputs<T> in(model, batch, 1);
        std::vector<T> bar(nv * 3 * batch);
        for (std::size_t i = 0; i < bar.size(); ++i) {
            bar[i] = T(0.1) * T(i % 11) - T(0.4);
        }
        std::vector<T> expected_J(bar.size()), expected_dJ(bar.size()), expected_q_bar(nv * batch);
        articulus::Workspace<T> scalar(model);
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv), one_bar(nv * 3),
                J(nv * 3), dJ(nv * 3), q_bar(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[robot * nv + i];
            }
            for (std::size_t i = 0; i < nv * 3; ++i) {
                one_bar[i] = bar[robot * nv * 3 + i];
            }
            articulus::center_of_mass_jacobian_jvp(
                model, scalar, q.data(), dq.data(), J.data(), dJ.data());
            articulus::center_of_mass_jacobian_vjp(
                model, scalar, q.data(), one_bar.data(), q_bar.data());
            for (std::size_t i = 0; i < nv * 3; ++i) {
                expected_J[robot * nv * 3 + i] = J[i];
                expected_dJ[robot * nv * 3 + i] = dJ[i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                expected_q_bar[robot * nv + i] = q_bar[i];
            }
        }
        const auto near = [](const std::vector<T>& x, const std::vector<T>& y, const char* name) {
            for (std::size_t i = 0; i < y.size(); ++i) {
                expect_near(x[i], y[i], tolerance_of<T>(), name);
            }
        };
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        std::vector<T> J(bar.size()), dJ(bar.size()), q_bar(nv * batch);
        articulus::simd::center_of_mass_jacobian_jvp(
            model, workspace, in.q.data(), in.dq.data(), J.data(), dJ.data());
        articulus::simd::center_of_mass_jacobian_vjp(
            model, workspace, in.q.data(), bar.data(), q_bar.data());
        near(J, expected_J, "batched COM Jacobian");
        near(dJ, expected_dJ, "batched COM Jacobian tangent");
        near(q_bar, expected_q_bar, "batched COM Jacobian cotangent");
    }

    // The center of mass and its tangent J_com dq into flat arrays, com[robot * 3 + entry].
    template <class T, int Width> void test_center_of_mass_flat(const articulus::Model<T>& model)
    {
        const int batch = 2 * Width + 1;
        const Inputs<T> in(model, batch, 1);
        const std::size_t entries = 3 * static_cast<std::size_t>(batch);
        std::vector<T> expected_com(entries), expected_tangent(entries);
        articulus::Workspace<T> scalar(model);
        const std::size_t nv = static_cast<std::size_t>(model.nv());
        for (int robot = 0; robot < batch; ++robot) {
            std::vector<T> q(static_cast<std::size_t>(model.nq())), dq(nv);
            for (int i = 0; i < model.nq(); ++i) {
                q[static_cast<std::size_t>(i)]
                    = in.q[static_cast<std::size_t>(robot) * model.nq() + i];
            }
            for (std::size_t i = 0; i < nv; ++i) {
                dq[i] = in.dq[robot * nv + i];
            }
            articulus::Vec3<T> com, velocity;
            articulus::center_of_mass(model, scalar, q.data(), dq.data(), &com, &velocity);
            const std::size_t r = static_cast<std::size_t>(robot) * 3;
            expected_com[r] = com.x;
            expected_com[r + 1] = com.y;
            expected_com[r + 2] = com.z;
            expected_tangent[r] = velocity.x;
            expected_tangent[r + 1] = velocity.y;
            expected_tangent[r + 2] = velocity.z;
        }
        articulus::simd::Workspace<T, Width> workspace(model, batch, 2);
        std::vector<T> com(entries), tangent(entries);
        articulus::simd::center_of_mass(
            model, workspace, in.q.data(), in.dq.data(), com.data(), tangent.data());
        for (std::size_t i = 0; i < entries; ++i) {
            expect_near(com[i], expected_com[i], tolerance_of<T>(), "center of mass");
            expect_near(
                tangent[i], expected_tangent[i], tolerance_of<T>(), "center of mass tangent");
        }
    }

    TestCases cases()
    {
        constexpr int double_width = articulus::simd::native_width_v<double>;
        return {
            { "parity<1>", [] { run_width<1>(); } },
            { "parity<4>", [] { run_width<4>(); } },
            { "parity<native>", [] { run_width<articulus::simd::native_width_v<float>>(); } },
            { "center_of_mass_jacobian<double, native>",
                [] {
                    test_center_of_mass_jacobian<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "center_of_mass_massive_root<double, native>",
                [] {
                    const auto model = models::with_massive_root(models::branching_tree<double>());
                    test_center_of_mass_jacobian<double, double_width>(model);
                    test_center_of_mass_vjp<double, double_width>(model);
                    test_center_of_mass_flat<double, double_width>(model);
                } },
            { "center_of_mass_jacobian_mimic<double, native>",
                [] {
                    test_center_of_mass_jacobian<double, double_width>(
                        simd_mimic::make_model<double>());
                } },
            { "center_of_mass_jacobian_mimic_floating<double, native>",
                [] {
                    test_center_of_mass_jacobian<double, double_width>(
                        simd_mimic::make_model<double>(true));
                } },
            { "center_of_mass_vjp<double, native>",
                [] {
                    test_center_of_mass_vjp<double, double_width>(models::branching_tree<double>());
                } },
            { "center_of_mass_vjp_mimic<double, native>",
                [] {
                    test_center_of_mass_vjp<double, double_width>(simd_mimic::make_model<double>());
                } },
            { "center_of_mass_flat<double, native>",
                [] {
                    test_center_of_mass_flat<double, double_width>(
                        models::branching_tree<double>());
                } },
            { "center_of_mass_flat_mimic_floating<double, native>",
                [] {
                    test_center_of_mass_flat<double, double_width>(
                        simd_mimic::make_model<double>(true));
                } },
        };
    }

} // namespace articulus_test::simd_center_of_mass
