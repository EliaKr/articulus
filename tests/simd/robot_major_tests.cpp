#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "../support/models.hpp"
#include "../support/per_robot_parameters.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_robot_major
{
    using articulus_test::per_robot::Inputs;

    template <class T>
    std::vector<T> robot_major(const T* coordinate_major, int dimension, int batch)
    {
        std::vector<T> values(static_cast<std::size_t>(dimension) * batch);
        for (int robot = 0; robot < batch; ++robot) {
            for (int coordinate = 0; coordinate < dimension; ++coordinate) {
                values[static_cast<std::size_t>(robot) * dimension + coordinate]
                    = coordinate_major[static_cast<std::size_t>(coordinate) * batch + robot];
            }
        }
        return values;
    }

    // Both layouts run the same recursion on the same block. They are separate instantiations,
    // which the compiler may fuse differently, so they agree to rounding, not bit for bit, and a
    // robot whose joint-space inertia is not positive is NaN in both.
    template <class T>
    void expect_same(const std::string& name, const std::vector<T>& coordinate_major,
        const std::vector<T>& in_robot_major, int dimension, int batch)
    {
        const std::vector<T> expected = robot_major(coordinate_major.data(), dimension, batch);
        const T tolerance = 64 * std::numeric_limits<T>::epsilon();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const T x = expected[i];
            const T y = in_robot_major[i];
            const bool both_nan = x != x && y != y;
            expect(both_nan
                    || std::abs(x - y) <= tolerance * std::max({ T(1), std::abs(x), std::abs(y) }),
                name + " differs at entry " + std::to_string(i) + ": " + std::to_string(x)
                    + " against " + std::to_string(y));
        }
    }

    template <class T, int Width> void test_matches(const articulus::Model<T>& model, int threads)
    {
        namespace simd = articulus::simd;
        namespace rm = articulus::simd::robot_major;
        const int nv = model.nv();
        for (const int batch : { 1, Width, Width + 1, 3 * Width + 1, 13 }) {
            const Inputs<T> in(model, batch);
            simd::Workspace<T, Width> ws(model, batch, threads);
            const auto convert = [&](const T* values) { return robot_major(values, nv, batch); };
            const auto q = robot_major(in.state.q.data(), model.nq(), batch);
            const auto v = convert(in.state.v.data());
            const auto a = convert(in.state.a.data());
            const auto tau = convert(in.state.tau.data());
            const auto dq = convert(in.dq.data());
            const auto dv = convert(in.dv.data());
            const auto da = convert(in.da.data());
            const auto dtau = convert(in.dtau.data());
            const auto tau_bar = convert(in.tau_bar.data());
            const auto a_bar = convert(in.a_bar.data());
            const std::size_t n = static_cast<std::size_t>(nv) * batch;
            std::vector<T> c1(n), c2(n), c3(n), c4(n), r1(n), r2(n), r3(n), r4(n);
            const auto same = [&](const std::string& name, int outputs) {
                expect_same(name, c1, r1, nv, batch);
                if (outputs > 1) {
                    expect_same(name + " second output", c2, r2, nv, batch);
                }
                if (outputs > 2) {
                    expect_same(name + " third output", c3, r3, nv, batch);
                }
                if (outputs > 3) {
                    expect_same(name + " fourth output", c4, r4, nv, batch);
                }
            };
            const T* cq = in.state.q.data();
            const T* cv = in.state.v.data();
            const T* ca = in.state.a.data();
            const T* ctau = in.state.tau.data();

            simd::rnea(model, ws, cq, cv, ca, c1.data());
            rm::rnea(model, ws, q.data(), v.data(), a.data(), r1.data());
            same("rnea", 1);
            simd::aba(model, ws, cq, cv, ctau, c1.data());
            rm::aba(model, ws, q.data(), v.data(), tau.data(), r1.data());
            same("aba", 1);
            simd::mass_matvec(model, ws, cq, ca, c1.data());
            rm::mass_matvec(model, ws, q.data(), a.data(), r1.data());
            same("mass_matvec", 1);
            simd::inverse_mass_matvec(model, ws, cq, ctau, c1.data());
            rm::inverse_mass_matvec(model, ws, q.data(), tau.data(), r1.data());
            same("inverse_mass_matvec", 1);
            simd::rnea_jvp(model, ws, cq, cv, ca, in.dq.data(), in.dv.data(), in.da.data(),
                c1.data(), c2.data());
            rm::rnea_jvp(model, ws, q.data(), v.data(), a.data(), dq.data(), dv.data(), da.data(),
                r1.data(), r2.data());
            same("rnea_jvp", 2);
            simd::aba_jvp(model, ws, cq, cv, ctau, in.dq.data(), in.dv.data(), in.dtau.data(),
                c1.data(), c2.data());
            rm::aba_jvp(model, ws, q.data(), v.data(), tau.data(), dq.data(), dv.data(),
                dtau.data(), r1.data(), r2.data());
            same("aba_jvp", 2);
            simd::rnea_vjp(model, ws, cq, cv, ca, in.tau_bar.data(), c1.data(), c2.data(),
                c3.data(), c4.data());
            rm::rnea_vjp(model, ws, q.data(), v.data(), a.data(), tau_bar.data(), r1.data(),
                r2.data(), r3.data(), r4.data());
            same("rnea_vjp", 4);
            simd::aba_vjp(model, ws, cq, cv, ctau, in.a_bar.data(), c1.data(), c2.data(), c3.data(),
                c4.data());
            rm::aba_vjp(model, ws, q.data(), v.data(), tau.data(), a_bar.data(), r1.data(),
                r2.data(), r3.data(), r4.data());
            same("aba_vjp", 4);
            simd::mass_matvec_vjp(
                model, ws, cq, ca, in.tau_bar.data(), c1.data(), c2.data(), c3.data());
            rm::mass_matvec_vjp(
                model, ws, q.data(), a.data(), tau_bar.data(), r1.data(), r2.data(), r3.data());
            same("mass_matvec_vjp", 3);
            simd::inverse_mass_matvec_vjp(
                model, ws, cq, ctau, in.a_bar.data(), c1.data(), c2.data(), c3.data());
            rm::inverse_mass_matvec_vjp(
                model, ws, q.data(), tau.data(), a_bar.data(), r1.data(), r2.data(), r3.data());
            same("inverse_mass_matvec_vjp", 3);
        }
    }

    TestCases cases()
    {
        constexpr int float_width = articulus::simd::native_width_v<float>;
        constexpr int double_width = articulus::simd::native_width_v<double>;
        return {
            { "matches<float, native>",
                [] {
                    test_matches<float, float_width>(models::branching_tree<float>(), 1);
                    test_matches<float, float_width>(models::branching_tree<float>(), 3);
                } },
            { "matches<double, native>",
                [] {
                    test_matches<double, double_width>(models::branching_tree<double>(), 1);
                    test_matches<double, double_width>(models::branching_tree<double>(), 3);
                } },
            { "matches<double, 1>",
                [] { test_matches<double, 1>(models::branching_tree<double>(), 1); } },
            { "matches_mimic<double, native>",
                [] {
                    test_matches<double, double_width>(simd_mimic::make_model<double>(), 1);
                    test_matches<double, double_width>(simd_mimic::make_model<double>(), 3);
                    test_matches<double, double_width>(
                        per_robot::with_robot_joint_dynamics(models::branching_tree<double>(), 2),
                        3);
                    test_matches<double, double_width>(
                        per_robot::with_robot_joint_dynamics(simd_mimic::make_model<double>(), 2),
                        3);
                } },
            { "matches_mimic_floating<float, native>",
                [] { test_matches<float, float_width>(simd_mimic::make_model<float>(true), 3); } },
        };
    }

} // namespace articulus_test::simd_robot_major
