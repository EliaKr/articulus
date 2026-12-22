#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/algorithm/simd/step_derivatives.hpp>
#include <articulus/simd.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/no_dof_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::simd_degenerate_models
{

    namespace simd = articulus::simd;
    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactSet;
    using articulus::Model;

    namespace
    {

        template <class T> constexpr T value_tolerance()
        {
            return std::is_same_v<T, float> ? T(1e-5) : T(1e-12);
        }

        template <class T> void poison(std::vector<T>& vec, T sentinel = T(42.5))
        {
            std::fill(vec.begin(), vec.end(), sentinel);
        }

        template <class T>
        void expect_all_zero(const std::vector<T>& vec, T tol, const std::string& label)
        {
            for (std::size_t i = 0; i < vec.size(); ++i) {
                expect_near(vec[i], T(0), tol, label + "[" + std::to_string(i) + "] == 0");
            }
        }

        template <class T> void expect_all_nan(const std::vector<T>& vec, const std::string& label)
        {
            for (std::size_t i = 0; i < vec.size(); ++i) {
                expect(std::isnan(vec[i]), label + "[" + std::to_string(i) + "] is NaN");
            }
        }

        template <class T, int Width>
        void check_zero_dof_model(const Model<T>& model, T expected_V, const char* name)
        {
            const T tol = value_tolerance<T>();
            const ContactSet<T> empty_contacts(model, { });
            ConstraintSettings<T> recursive_settings { };
            recursive_settings.solver = ConstraintSolver::Recursive;
            ConstraintSettings<T> direct_settings { };
            direct_settings.solver = ConstraintSolver::Direct;

            for (const int batch : { 0, 1, Width, Width + 1 }) {
                simd::Workspace<T, Width> ws(model, batch, 2);
                std::vector<T> V(static_cast<std::size_t>(batch), T(123.45));
                std::vector<T> T_kin(static_cast<std::size_t>(batch), T(67.89));
                T* vp = V.empty() ? nullptr : V.data();
                T* tp = T_kin.empty() ? nullptr : T_kin.data();
                const T* cn = nullptr;
                T* n = nullptr;

                simd::rnea(model, ws, cn, cn, cn, n);
                simd::aba(model, ws, cn, cn, cn, n);
                simd::crba(model, ws, cn, n);
                simd::potential_energy(model, ws, cn, vp);
                simd::kinetic_energy(model, ws, cn, cn, tp);
                for (int r = 0; r < batch; ++r) {
                    expect_near(V[static_cast<std::size_t>(r)], expected_V, tol,
                        std::string(name) + ": SIMD V analytical");
                    expect_near(T_kin[static_cast<std::size_t>(r)], T(0), tol,
                        std::string(name) + ": SIMD T == 0");
                }

                const T dt = T(0.01);
                simd::step(model, ws, cn, cn, cn, dt, n, n);
                simd::step_derivatives(model, ws, cn, cn, cn, dt, n, n, n, n, n, n, n, n);
                simd::step_jvp(model, ws, cn, cn, cn, cn, cn, cn, dt, n, n, n, n);
                simd::step_vjp(model, ws, cn, cn, cn, dt, cn, cn, cn, n, n, n);

                for (const auto& settings : { recursive_settings, direct_settings }) {
                    const auto res_aba = simd::constrained_aba(
                        model, ws, empty_contacts, cn, cn, cn, settings, n, n);
                    expect(
                        res_aba.converged, std::string(name) + ": SIMD constrained_aba converged");
                    expect_near(res_aba.residual, T(0), tol,
                        std::string(name) + ": SIMD constrained_aba residual == 0");

                    const auto res_imp = simd::impulse_dynamics(
                        model, ws, empty_contacts, cn, cn, T(0.5), settings, n, n);
                    expect(
                        res_imp.converged, std::string(name) + ": SIMD impulse_dynamics converged");
                    expect_near(res_imp.residual, T(0), tol,
                        std::string(name) + ": SIMD impulse_dynamics residual == 0");
                }
            }
        }

        template <class T, int Width> void test_empty_and_fixed()
        {
            check_zero_dof_model<T, Width>(no_dof::empty<T>(), T(0), "empty");
            check_zero_dof_model<T, Width>(no_dof::root_only<T>(), T(0), "root_only");

            const Model<T> fixed_mass = no_dof::root_plus_fixed_mass<T>();
            const T expected_V = -no_dof::fixed_mass_value<T>() * fixed_mass.gravity().z
                * no_dof::fixed_mass_com_world<T>().z;
            check_zero_dof_model<T, Width>(fixed_mass, expected_V, "root_plus_fixed_mass");

            // Non-empty contacts on nv == 0 are rejected by constrained_aba and impulse_dynamics.
            const Model<T> contact_model = no_dof::contact_model<T>();
            const ContactSet<T> set(contact_model, no_dof::contacts());
            simd::Workspace<T, Width> ws(contact_model, 2, 2);
            std::vector<T> lambda(static_cast<std::size_t>(2 * set.force_dimension()), T(0));
            const ConstraintSettings<T> settings { };
            const T* cn = nullptr;
            T* n = nullptr;
            expect_throws_as<std::invalid_argument>(
                [&] {
                    (void)simd::constrained_aba(
                        contact_model, ws, set, cn, cn, cn, settings, n, lambda.data());
                },
                "SIMD constrained_aba rejects non-empty contacts when nv == 0");
            expect_throws_as<std::invalid_argument>(
                [&] {
                    (void)simd::impulse_dynamics(
                        contact_model, ws, set, cn, cn, T(0.5), settings, n, lambda.data());
                },
                "SIMD impulse_dynamics rejects non-empty contacts when nv == 0");
        }

        template <class T, int Width>
        void check_singular_revolute_model(const Model<T>& model, T expected_V, const char* name)
        {
            const T tol = value_tolerance<T>();
            const ContactSet<T> empty_contacts(model, { });
            ConstraintSettings<T> recursive_settings { };
            recursive_settings.solver = ConstraintSolver::Recursive;
            ConstraintSettings<T> direct_settings { };
            direct_settings.solver = ConstraintSolver::Direct;

            for (const int batch : { 0, 1, Width, Width + 1 }) {
                const std::size_t B = static_cast<std::size_t>(batch);
                simd::Workspace<T, Width> ws(model, batch, 2);
                std::vector<T> q(B, T(0.1));
                std::vector<T> v(B, T(0.2));
                std::vector<T> a_in(B, T(-0.1));
                std::vector<T> tau(B, T(0.3));
                std::vector<T> dq(B, T(0.05)), dv(B, T(-0.07)), dtau(B, T(0.11));
                std::vector<T> out(B, T(0)), out2(B, T(0)), out3(B, T(0)), out4(B, T(0));
                std::vector<T> M(B, T(0)), M2(B, T(0)), M3(B, T(0));
                std::vector<T> M4(B, T(0)), M5(B, T(0)), M6(B, T(0));
                std::vector<T> V(B, T(123.45)), T_kin(B, T(67.89));

                auto ptr
                    = [](std::vector<T>& vec) -> T* { return vec.empty() ? nullptr : vec.data(); };
                auto cptr = [](const std::vector<T>& vec) -> const T* {
                    return vec.empty() ? nullptr : vec.data();
                };

                poison(out);
                simd::rnea(model, ws, cptr(q), cptr(v), cptr(a_in), ptr(out));
                expect_all_zero(out, tol, std::string(name) + ": SIMD RNEA == 0");

                poison(M);
                simd::crba(model, ws, cptr(q), ptr(M));
                expect_all_zero(M, tol, std::string(name) + ": SIMD CRBA M == 0");

                simd::potential_energy(model, ws, cptr(q), ptr(V));
                simd::kinetic_energy(model, ws, cptr(q), cptr(v), ptr(T_kin));
                for (int r = 0; r < batch; ++r) {
                    expect_near(V[static_cast<std::size_t>(r)], expected_V, tol,
                        std::string(name) + ": SIMD V analytical");
                    expect_near(T_kin[static_cast<std::size_t>(r)], T(0), tol,
                        std::string(name) + ": SIMD T == 0");
                }

                poison(out);
                simd::aba(model, ws, cptr(q), cptr(v), cptr(tau), ptr(out));
                expect_all_nan(out, std::string(name) + ": SIMD ABA poisons singular lanes");

                const T dt = T(0.01);
                poison(out);
                poison(out2);
                simd::step(model, ws, cptr(q), cptr(v), cptr(tau), dt, ptr(out), ptr(out2));
                expect_all_nan(out, std::string(name) + ": SIMD step q_next poisoned");
                expect_all_nan(out2, std::string(name) + ": SIMD step v_next poisoned");

                poison(out);
                poison(out2);
                poison(M);
                poison(M2);
                poison(M3);
                poison(M4);
                poison(M5);
                poison(M6);
                simd::step_derivatives(model, ws, cptr(q), cptr(v), cptr(tau), dt, ptr(out),
                    ptr(out2), ptr(M), ptr(M2), ptr(M3), ptr(M4), ptr(M5), ptr(M6));
                expect_all_nan(out, std::string(name) + ": SIMD step_derivatives q_next");
                expect_all_nan(out2, std::string(name) + ": SIMD step_derivatives v_next");
                expect_all_nan(M, std::string(name) + ": SIMD step_derivatives dq_next/dq");
                expect_all_nan(M2, std::string(name) + ": SIMD step_derivatives dq_next/dv");
                expect_all_nan(M3, std::string(name) + ": SIMD step_derivatives dq_next/dtau");
                expect_all_nan(M4, std::string(name) + ": SIMD step_derivatives dv_next/dq");
                expect_all_nan(M5, std::string(name) + ": SIMD step_derivatives dv_next/dv");
                expect_all_nan(M6, std::string(name) + ": SIMD step_derivatives dv_next/dtau");

                poison(out);
                poison(out2);
                poison(out3);
                poison(out4);
                simd::step_jvp(model, ws, cptr(q), cptr(v), cptr(tau), cptr(dq), cptr(dv),
                    cptr(dtau), dt, ptr(out), ptr(out2), ptr(out3), ptr(out4));
                expect_all_nan(out, std::string(name) + ": SIMD step_jvp q_next");
                expect_all_nan(out2, std::string(name) + ": SIMD step_jvp v_next");
                expect_all_nan(out3, std::string(name) + ": SIMD step_jvp dq_next");
                expect_all_nan(out4, std::string(name) + ": SIMD step_jvp dv_next");

                poison(out);
                poison(out2);
                poison(out3);
                simd::step_vjp(model, ws, cptr(q), cptr(v), cptr(tau), dt, cptr(v), cptr(dq),
                    cptr(dv), ptr(out), ptr(out2), ptr(out3));
                expect_all_nan(out, std::string(name) + ": SIMD step_vjp q_bar");
                expect_all_nan(out2, std::string(name) + ": SIMD step_vjp v_bar");
                expect_all_nan(out3, std::string(name) + ": SIMD step_vjp tau_bar");

                T* no_lambda = nullptr;
                for (const auto& settings : { recursive_settings, direct_settings }) {
                    poison(out);
                    (void)simd::constrained_aba(model, ws, empty_contacts, cptr(q), cptr(v),
                        cptr(tau), settings, ptr(out), no_lambda);
                    expect_all_nan(out, std::string(name) + ": SIMD constrained_aba poisons a");

                    poison(out);
                    (void)simd::impulse_dynamics(model, ws, empty_contacts, cptr(q), cptr(v),
                        T(0.5), settings, ptr(out), no_lambda);
                    expect_all_nan(
                        out, std::string(name) + ": SIMD impulse_dynamics poisons v_plus");
                }
            }
        }

        template <class T, int Width> void test_singular_revolute()
        {
            check_singular_revolute_model<T, Width>(
                no_dof::revolute_massless<T>(), T(0), "revolute_massless");

            const Model<T> point_mass = no_dof::revolute_point_mass_on_axis<T>();
            const T expected_V = -no_dof::point_mass_value<T>() * point_mass.gravity().z
                * no_dof::point_mass_com_world<T>().z;
            check_singular_revolute_model<T, Width>(
                point_mass, expected_V, "revolute_point_mass_on_axis");
        }

    } // namespace

    TestCases cases()
    {
        constexpr int Wd = articulus::simd::native_width_v<double>;
        constexpr int Wf = articulus::simd::native_width_v<float>;
        return {
            { "empty_and_fixed<double, native>", [] { test_empty_and_fixed<double, Wd>(); } },
            { "empty_and_fixed<float, native>", [] { test_empty_and_fixed<float, Wf>(); } },
            { "singular_revolute<double, native>", [] { test_singular_revolute<double, Wd>(); } },
            { "singular_revolute<float, native>", [] { test_singular_revolute<float, Wf>(); } },
        };
    }

} // namespace articulus_test::simd_degenerate_models
