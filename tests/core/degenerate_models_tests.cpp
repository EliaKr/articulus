#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/algorithm/step_jvp.hpp>
#include <articulus/algorithm/step_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/no_dof_models.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_degenerate_models
{

    using articulus::ConstraintSettings;
    using articulus::ConstraintSolver;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::Workspace;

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

        template <class T> void run_case(const no_dof::DegenerateCase<T>& c)
        {
            const Model<T>& model = c.model;
            const T tol = value_tolerance<T>();
            const int nq = model.nq(), nv = model.nv();
            const std::size_t Q = static_cast<std::size_t>(nq), N = static_cast<std::size_t>(nv);
            Workspace<T> ws(model);
            articulus::DerivativeWorkspace<T> dws(model);
            articulus::JvpWorkspace<T> jws(model);
            articulus::VjpWorkspace<T> vws(model);

            std::vector<T> q(Q, T(0)), q2(Q, T(0)), q_out(Q, T(0));
            std::vector<T> v(N, T(0.2)), a(N, T(-0.1)), tau(N, T(0.3));
            std::vector<T> dq(N, T(0.1)), dv(N, T(-0.2)), da(N, T(0.15)), dtau(N, T(0.25));
            std::vector<T> out_v(N, T(0)), out_v2(N, T(0)), out_v3(N, T(0)), out_v4(N, T(0));
            std::vector<T> M(N * N, T(0)), M2(N * N, T(0)), M3(N * N, T(0));
            std::vector<T> M4(N * N, T(0)), M5(N * N, T(0)), M6(N * N, T(0));

            auto ptr = [](std::vector<T>& vec) -> T* { return vec.empty() ? nullptr : vec.data(); };
            auto cptr = [](const std::vector<T>& vec) -> const T* {
                return vec.empty() ? nullptr : vec.data();
            };

            // Configuration operations always succeed and satisfy analytical identities.
            poison(q);
            articulus::zero(model, ptr(q));
            expect_all_zero(q, tol, c.name + ": zero");

            poison(q2);
            articulus::neutral(model, ptr(q2));
            expect_all_zero(q2, tol, c.name + ": neutral");

            std::mt19937_64 rng(42);
            articulus::random_configuration(model, rng, ptr(q));
            expect_finite(q, c.name + ": random_configuration finite");
            expect(articulus::is_configuration_valid(model, cptr(q)),
                c.name + ": random_configuration valid");

            const T dt_cfg = T(0.05);
            poison(q_out);
            articulus::integrate(model, cptr(q), cptr(v), dt_cfg, ptr(q_out));
            expect_finite(q_out, c.name + ": integrate finite");

            poison(out_v);
            articulus::difference(model, cptr(q), cptr(q_out), ptr(out_v));
            for (std::size_t i = 0; i < N; ++i) {
                expect_near(out_v[i], dt_cfg * v[i], tol, c.name + ": difference(q, integrate)");
            }

            const T dist = articulus::distance(model, cptr(q), cptr(q_out));
            const T expected_dist = N == 0 ? T(0) : std::abs(dt_cfg * v[0]);
            expect_near(dist, expected_dist, tol, c.name + ": distance");

            poison(q2);
            articulus::interpolate(model, cptr(q), cptr(q_out), T(0.5), ptr(q2));
            expect_finite(q2, c.name + ": interpolate finite");
            poison(out_v);
            articulus::difference(model, cptr(q), cptr(q2), ptr(out_v));
            for (std::size_t i = 0; i < N; ++i) {
                expect_near(
                    out_v[i], T(0.5) * dt_cfg * v[i], tol, c.name + ": midpoint interpolate");
            }

            // Kinematics always succeed with finite body poses, velocities, and accelerations.
            articulus::forward_kinematics(model, ws, cptr(q));
            articulus::forward_velocities(model, ws, cptr(q), cptr(v));
            articulus::forward_accelerations(model, ws, cptr(q), cptr(v), cptr(a));
            for (int b = 0; b < model.num_bodies(); ++b) {
                const auto& t = ws.pose[static_cast<std::size_t>(b)].translation;
                const auto& vb = ws.v[static_cast<std::size_t>(b)];
                const auto& ab = ws.a[static_cast<std::size_t>(b)];
                expect(std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z),
                    c.name + ": body pose translation finite");
                expect(std::isfinite(vb.angular.x) && std::isfinite(vb.angular.y)
                        && std::isfinite(vb.angular.z) && std::isfinite(vb.linear.x)
                        && std::isfinite(vb.linear.y) && std::isfinite(vb.linear.z),
                    c.name + ": body velocity finite");
                expect(std::isfinite(ab.angular.x) && std::isfinite(ab.angular.y)
                        && std::isfinite(ab.angular.z) && std::isfinite(ab.linear.x)
                        && std::isfinite(ab.linear.y) && std::isfinite(ab.linear.z),
                    c.name + ": body acceleration finite");
            }

            // Forward/inverse dynamics that do not invert M: every model in this set has
            // identically zero generalized forces, mass matrix, and derivatives.
            poison(out_v);
            articulus::rnea(model, ws, cptr(q), cptr(v), cptr(a), ptr(out_v));
            expect_all_zero(out_v, tol, c.name + ": rnea");

            poison(M);
            articulus::crba(model, ws, cptr(q), ptr(M));
            expect_all_zero(M, tol, c.name + ": crba");

            poison(out_v);
            articulus::nonlinear_effects(model, ws, cptr(q), cptr(v), ptr(out_v));
            expect_all_zero(out_v, tol, c.name + ": nonlinear_effects");

            poison(out_v);
            articulus::generalized_gravity(model, ws, cptr(q), ptr(out_v));
            expect_all_zero(out_v, tol, c.name + ": generalized_gravity");

            const T V = articulus::potential_energy(model, ws, cptr(q));
            const T T_kin = articulus::kinetic_energy(model, ws, cptr(q), cptr(v));
            expect_near(V, c.expected_potential_energy, tol, c.name + ": potential_energy");
            expect_near(T_kin, T(0), tol, c.name + ": kinetic_energy == 0");

            poison(M);
            articulus::coriolis_matrix(model, ws, dws, cptr(q), cptr(v), ptr(M));
            expect_all_zero(M, tol, c.name + ": coriolis_matrix");

            poison(M);
            poison(M2);
            poison(M3);
            articulus::rnea_derivatives(
                model, ws, dws, cptr(q), cptr(v), cptr(a), ptr(M), ptr(M2), ptr(M3));
            expect_all_zero(M, tol, c.name + ": rnea_derivatives dtau/dq");
            expect_all_zero(M2, tol, c.name + ": rnea_derivatives dtau/dv");
            expect_all_zero(M3, tol, c.name + ": rnea_derivatives dtau/da");

            poison(out_v);
            poison(out_v2);
            articulus::rnea_jvp(model, ws, jws, cptr(q), cptr(v), cptr(a), cptr(dq), cptr(dv),
                cptr(da), ptr(out_v), ptr(out_v2));
            expect_all_zero(out_v, tol, c.name + ": rnea_jvp tau");
            expect_all_zero(out_v2, tol, c.name + ": rnea_jvp dtau");

            poison(out_v);
            poison(out_v2);
            poison(out_v3);
            poison(out_v4);
            articulus::rnea_vjp(model, ws, vws, cptr(q), cptr(v), cptr(a), cptr(dtau), ptr(out_v),
                ptr(out_v2), ptr(out_v3), ptr(out_v4));
            expect_all_zero(out_v, tol, c.name + ": rnea_vjp tau");
            expect_all_zero(out_v2, tol, c.name + ": rnea_vjp q_bar");
            expect_all_zero(out_v3, tol, c.name + ": rnea_vjp v_bar");
            expect_all_zero(out_v4, tol, c.name + ": rnea_vjp a_bar");

            poison(out_v);
            articulus::mass_matvec(model, ws, jws, cptr(q), cptr(v), ptr(out_v));
            expect_all_zero(out_v, tol, c.name + ": mass_matvec");

            poison(out_v);
            poison(out_v2);
            poison(out_v3);
            articulus::mass_matvec_vjp(
                model, ws, vws, cptr(q), cptr(v), cptr(dtau), ptr(out_v), ptr(out_v2), ptr(out_v3));
            expect_all_zero(out_v, tol, c.name + ": mass_matvec_vjp Mv");
            expect_all_zero(out_v2, tol, c.name + ": mass_matvec_vjp q_bar");
            expect_all_zero(out_v3, tol, c.name + ": mass_matvec_vjp v_bar");

            // Algorithms that invert M: succeed when nv == 0, fail cleanly on singular M.
            const ContactSet<T> empty_contacts(model, { });
            ConstraintSettings<T> recursive_settings { };
            recursive_settings.solver = ConstraintSolver::Recursive;
            ConstraintSettings<T> direct_settings { };
            direct_settings.solver = ConstraintSolver::Direct;
            const T dt_step = T(0.01);
            T* no_lambda = nullptr;

            if (c.singular_mass_matrix) {
                expect_throws_as<std::domain_error>(
                    [&] { articulus::aba(model, ws, cptr(q), cptr(v), cptr(tau), ptr(out_v)); },
                    c.name + ": aba throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] { articulus::inverse_mass_matrix(model, ws, cptr(q), ptr(M)); },
                    c.name + ": inverse_mass_matrix throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::aba_derivatives(
                            model, ws, dws, cptr(q), cptr(v), cptr(tau), ptr(M), ptr(M2), ptr(M3));
                    },
                    c.name + ": aba_derivatives throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::aba_jvp(model, ws, jws, cptr(q), cptr(v), cptr(tau), cptr(dq),
                            cptr(dv), cptr(dtau), ptr(out_v), ptr(out_v2));
                    },
                    c.name + ": aba_jvp throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::aba_vjp(model, ws, vws, cptr(q), cptr(v), cptr(tau), cptr(da),
                            ptr(out_v), ptr(out_v2), ptr(out_v3), ptr(out_v4));
                    },
                    c.name + ": aba_vjp throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::inverse_mass_matvec(
                            model, ws, jws, cptr(q), cptr(tau), ptr(out_v));
                    },
                    c.name + ": inverse_mass_matvec throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::step(model, ws, cptr(q), cptr(v), cptr(tau), dt_step, ptr(q_out),
                            ptr(out_v));
                    },
                    c.name + ": step throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::step_derivatives(model, ws, dws, cptr(q), cptr(v), cptr(tau),
                            dt_step, ptr(q_out), ptr(out_v), ptr(M), ptr(M2), ptr(M3), ptr(M4),
                            ptr(M5), ptr(M6));
                    },
                    c.name + ": step_derivatives throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::step_jvp(model, ws, jws, cptr(q), cptr(v), cptr(tau), cptr(dq),
                            cptr(dv), cptr(dtau), dt_step, ptr(q_out), ptr(out_v), ptr(out_v2),
                            ptr(out_v3));
                    },
                    c.name + ": step_jvp throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        articulus::step_vjp(model, ws, vws, cptr(q), cptr(v), cptr(tau), dt_step,
                            cptr(v), cptr(dq), cptr(dv), ptr(out_v), ptr(out_v2), ptr(out_v3));
                    },
                    c.name + ": step_vjp throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        (void)articulus::constrained_aba(model, ws, empty_contacts, cptr(q),
                            cptr(v), cptr(tau), recursive_settings, ptr(out_v), no_lambda);
                    },
                    c.name + ": constrained_aba (Recursive) throws on singular M");
                expect_throws_as<std::domain_error>(
                    [&] {
                        (void)articulus::impulse_dynamics(model, ws, empty_contacts, cptr(q),
                            cptr(v), T(0.5), recursive_settings, ptr(out_v), no_lambda);
                    },
                    c.name + ": impulse_dynamics (Recursive) throws on singular M");

                // Direct solver poisons outputs with NaN when M fails LDL^T factorization.
                poison(out_v);
                (void)articulus::constrained_aba(model, ws, empty_contacts, cptr(q), cptr(v),
                    cptr(tau), direct_settings, ptr(out_v), no_lambda);
                expect_all_nan(out_v, c.name + ": constrained_aba (Direct) poisons singular M");

                poison(out_v);
                (void)articulus::impulse_dynamics(model, ws, empty_contacts, cptr(q), cptr(v),
                    T(0.5), direct_settings, ptr(out_v), no_lambda);
                expect_all_nan(out_v, c.name + ": impulse_dynamics (Direct) poisons singular M");
            } else {
                articulus::aba(model, ws, cptr(q), cptr(v), cptr(tau), ptr(out_v));
                articulus::inverse_mass_matrix(model, ws, cptr(q), ptr(M));
                articulus::aba_derivatives(
                    model, ws, dws, cptr(q), cptr(v), cptr(tau), ptr(M), ptr(M2), ptr(M3));
                articulus::aba_jvp(model, ws, jws, cptr(q), cptr(v), cptr(tau), cptr(dq), cptr(dv),
                    cptr(dtau), ptr(out_v), ptr(out_v2));
                articulus::aba_vjp(model, ws, vws, cptr(q), cptr(v), cptr(tau), cptr(da),
                    ptr(out_v), ptr(out_v2), ptr(out_v3), ptr(out_v4));
                articulus::inverse_mass_matvec(model, ws, jws, cptr(q), cptr(tau), ptr(out_v));
                articulus::step(
                    model, ws, cptr(q), cptr(v), cptr(tau), dt_step, ptr(q_out), ptr(out_v));
                articulus::step_derivatives(model, ws, dws, cptr(q), cptr(v), cptr(tau), dt_step,
                    ptr(q_out), ptr(out_v), ptr(M), ptr(M2), ptr(M3), ptr(M4), ptr(M5), ptr(M6));
                articulus::step_jvp(model, ws, jws, cptr(q), cptr(v), cptr(tau), cptr(dq), cptr(dv),
                    cptr(dtau), dt_step, ptr(q_out), ptr(out_v), ptr(out_v2), ptr(out_v3));
                articulus::step_vjp(model, ws, vws, cptr(q), cptr(v), cptr(tau), dt_step, cptr(v),
                    cptr(dq), cptr(dv), ptr(out_v), ptr(out_v2), ptr(out_v3));

                for (const auto& settings : { recursive_settings, direct_settings }) {
                    const auto res_aba = articulus::constrained_aba(model, ws, empty_contacts,
                        cptr(q), cptr(v), cptr(tau), settings, ptr(out_v), no_lambda);
                    expect(res_aba.converged && res_aba.compatible,
                        c.name + ": constrained_aba converged on nv == 0");
                    expect_near(res_aba.residual, T(0), tol,
                        c.name + ": constrained_aba residual == 0 on nv == 0");

                    const auto res_imp = articulus::impulse_dynamics(model, ws, empty_contacts,
                        cptr(q), cptr(v), T(0.5), settings, ptr(out_v), no_lambda);
                    expect(res_imp.converged && res_imp.compatible,
                        c.name + ": impulse_dynamics converged on nv == 0");
                    expect_near(res_imp.residual, T(0), tol,
                        c.name + ": impulse_dynamics residual == 0 on nv == 0");
                }
            }

            // Centroidal momentum/map always succeed cleanly (returning zero on these models);
            // center_of_mass and centroidal_map require positive total mass.
            articulus::Vec3<T> com { T(99), T(99), T(99) };
            T h[6] { T(7), T(7), T(7), T(7), T(7), T(7) };
            T dh[6] { T(7), T(7), T(7), T(7), T(7), T(7) };
            std::vector<T> Jcom(3 * N, T(42)), Ag(6 * N, T(42));
            articulus::centroidal_momentum(model, ws, cptr(q), cptr(v), h);
            for (int k = 0; k < 6; ++k) {
                expect_near(h[k], T(0), tol, c.name + ": centroidal_momentum == 0");
            }
            for (int k = 0; k < 6; ++k) {
                h[k] = T(7);
                dh[k] = T(7);
            }
            articulus::centroidal_momentum_time_variation(
                model, ws, cptr(q), cptr(v), cptr(a), h, dh);
            for (int k = 0; k < 6; ++k) {
                expect_near(
                    h[k], T(0), tol, c.name + ": centroidal_momentum_time_variation h == 0");
                expect_near(
                    dh[k], T(0), tol, c.name + ": centroidal_momentum_time_variation dh == 0");
            }
            if (c.has_positive_mass) {
                articulus::center_of_mass(model, ws, cptr(q), &com);
                expect_vec_near(com, c.expected_com, tol, c.name + ": center_of_mass analytical");
                poison(Jcom);
                articulus::center_of_mass_jacobian(model, ws, cptr(q), ptr(Jcom));
                expect_all_zero(Jcom, tol, c.name + ": center_of_mass_jacobian == 0");
                poison(Ag);
                articulus::centroidal_map(model, ws, cptr(q), ptr(Ag));
                expect_all_zero(Ag, tol, c.name + ": centroidal_map == 0");
            } else {
                expect_throws_as<std::domain_error>(
                    [&] { articulus::center_of_mass(model, ws, cptr(q), &com); },
                    c.name + ": COM throws when total mass <= 0");
                expect_throws_as<std::domain_error>(
                    [&] { articulus::centroidal_map(model, ws, cptr(q), ptr(Ag)); },
                    c.name + ": centroidal_map throws when total mass <= 0");
            }
        }

        template <class T> void run_no_dof_contact_rejection()
        {
            const Model<T> model = no_dof::contact_model<T>();
            const ContactSet<T> set(model, no_dof::contacts());
            Workspace<T> ws(model);
            std::vector<T> lambda(static_cast<std::size_t>(set.force_dimension()), T(0));
            const ConstraintSettings<T> settings { };
            const T* cn = nullptr;
            T* n = nullptr;
            expect_throws_as<std::invalid_argument>(
                [&] {
                    (void)articulus::constrained_aba(
                        model, ws, set, cn, cn, cn, settings, n, lambda.data());
                },
                "constrained_aba rejects non-empty contacts when nv == 0");
            expect_throws_as<std::invalid_argument>(
                [&] {
                    (void)articulus::impulse_dynamics(
                        model, ws, set, cn, cn, T(0.5), settings, n, lambda.data());
                },
                "impulse_dynamics rejects non-empty contacts when nv == 0");
        }

        template <class T> void append_cases(TestCases& out, const char* type_name)
        {
            for (const auto& c : no_dof::degenerate_cases<T>()) {
                out.push_back({ c.name + "<" + type_name + ">", [c] { run_case<T>(c); } });
            }
            out.push_back({ std::string("no_dof_contact_rejection<") + type_name + ">",
                [] { run_no_dof_contact_rejection<T>(); } });
        }

    } // namespace

    TestCases cases()
    {
        TestCases out;
        append_cases<double>(out, "double");
        append_cases<float>(out, "float");
        return out;
    }

} // namespace articulus_test::scalar_degenerate_models
