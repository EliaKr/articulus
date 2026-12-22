#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/mass_matvec_vjp.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/step_derivatives.hpp>
#include <articulus/articulus.hpp>

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_degenerate_models
{

    using articulus::JointModel;
    using articulus::Mat3;
    using articulus::Model;
    using articulus::SE3;
    using articulus::SpatialInertia;
    using articulus::Workspace;

    namespace
    {

        struct DegenerateCase
        {
            std::string name;
            Model<double> model;
            bool has_positive_mass;
            bool singular_mass_matrix;
        };

        std::vector<DegenerateCase> make_cases()
        {
            std::vector<DegenerateCase> out;

            // 1. Empty model (0 bodies)
            out.push_back({ "empty", Model<double> { }, false, false });

            // 2. Root only (1 body, nv = 0)
            {
                Model<double> m;
                m.add_root();
                out.push_back({ "root_only", m, false, false });
            }

            // 3. Root + fixed body with positive mass (nv = 0)
            {
                Model<double> m;
                m.add_root();
                m.add_body("fixed_mass", 0, JointModel<double>::fixed(),
                    SE3<double> { articulus::SO3<double>::identity(), { 0.1, -0.2, 0.3 } },
                    SpatialInertia<double>::from_com(
                        2.0, { 0.05, 0.0, 0.0 }, Mat3<double>::identity() * 0.1));
                out.push_back({ "root_plus_fixed_mass", m, true, false });
            }

            // 4. Revolute with a massless link (nv = 1, M = 0)
            {
                Model<double> m;
                m.add_root();
                m.add_body("massless_rev", 0, JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                    SE3<double>::identity(),
                    SpatialInertia<double>::from_com(0.0, { 0.0, 0.0, 0.0 }, Mat3<double>::zero()));
                out.push_back({ "revolute_massless", m, false, true });
            }

            // 5. Revolute with a point mass on its axis (zero rotational inertia -> M = 0)
            {
                Model<double> m;
                m.add_root();
                m.add_body("point_mass_rev", 0, JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                    SE3<double>::identity(),
                    SpatialInertia<double>::from_com(1.0, { 0.0, 0.0, 0.5 }, Mat3<double>::zero()));
                out.push_back({ "revolute_point_mass_on_axis", m, true, true });
            }

            return out;
        }

        void run_case(const DegenerateCase& c)
        {
            const Model<double>& model = c.model;
            const int nq = model.nq(), nv = model.nv();
            const std::size_t Q = static_cast<std::size_t>(nq), N = static_cast<std::size_t>(nv);
            Workspace<double> ws(model);
            articulus::DerivativeWorkspace<double> dws(model);
            articulus::JvpWorkspace<double> jws(model);
            articulus::VjpWorkspace<double> vws(model);

            std::vector<double> q(Q, 0.0), q2(Q, 0.0), q_out(Q, 0.0);
            std::vector<double> v(N, 0.2), a(N, -0.1), tau(N, 0.3);
            std::vector<double> dq(N, 0.1), dv(N, -0.2), da(N, 0.15), dtau(N, 0.25);
            std::vector<double> out_v(N, 0.0), out_v2(N, 0.0), out_v3(N, 0.0), out_v4(N, 0.0);
            std::vector<double> M(N * N, 0.0), M2(N * N, 0.0), M3(N * N, 0.0);
            std::vector<double> M4(N * N, 0.0), M5(N * N, 0.0), M6(N * N, 0.0);

            auto ptr = [](std::vector<double>& vec) -> double* {
                return vec.empty() ? nullptr : vec.data();
            };
            auto cptr = [](const std::vector<double>& vec) -> const double* {
                return vec.empty() ? nullptr : vec.data();
            };

            // Configuration operations always succeed.
            articulus::zero(model, ptr(q));
            articulus::neutral(model, ptr(q2));
            std::mt19937_64 rng(42);
            articulus::random_configuration(model, rng, ptr(q));
            expect(articulus::is_configuration_valid(model, cptr(q)),
                c.name + ": random_configuration valid");
            articulus::integrate(model, cptr(q), cptr(v), 0.05, ptr(q_out));
            articulus::difference(model, cptr(q), cptr(q_out), ptr(out_v));
            const double dist = articulus::distance(model, cptr(q), cptr(q_out));
            expect(std::isfinite(dist) && dist >= 0.0, c.name + ": distance finite");
            articulus::interpolate(model, cptr(q), cptr(q_out), 0.5, ptr(q2));

            // Kinematics always succeed.
            articulus::forward_kinematics(model, ws, cptr(q));
            articulus::forward_velocities(model, ws, cptr(q), cptr(v));
            articulus::forward_accelerations(model, ws, cptr(q), cptr(v), cptr(a));

            // Forward/inverse dynamics that do not invert M always succeed.
            articulus::rnea(model, ws, cptr(q), cptr(v), cptr(a), ptr(out_v));
            articulus::crba(model, ws, cptr(q), ptr(M));
            articulus::nonlinear_effects(model, ws, cptr(q), cptr(v), ptr(out_v));
            articulus::generalized_gravity(model, ws, cptr(q), ptr(out_v));
            const double V = articulus::potential_energy(model, ws, cptr(q));
            const double T = articulus::kinetic_energy(model, ws, cptr(q), cptr(v));
            expect(std::isfinite(V) && std::isfinite(T), c.name + ": energies finite");
            articulus::coriolis_matrix(model, ws, dws, cptr(q), cptr(v), ptr(M));
            articulus::rnea_derivatives(
                model, ws, dws, cptr(q), cptr(v), cptr(a), ptr(M), ptr(M2), ptr(M3));
            articulus::rnea_jvp(model, ws, jws, cptr(q), cptr(v), cptr(a), cptr(dq), cptr(dv),
                cptr(da), ptr(out_v), ptr(out_v2));
            articulus::rnea_vjp(model, ws, vws, cptr(q), cptr(v), cptr(a), cptr(dtau), ptr(out_v),
                ptr(out_v2), ptr(out_v3), ptr(out_v4));
            articulus::mass_matvec(model, ws, jws, cptr(q), cptr(v), ptr(out_v));
            articulus::mass_matvec_vjp(
                model, ws, vws, cptr(q), cptr(v), cptr(dtau), ptr(out_v), ptr(out_v2), ptr(out_v3));

            // Algorithms that invert M: succeed when nv == 0, throw on singular M.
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
                        articulus::step(
                            model, ws, cptr(q), cptr(v), cptr(tau), 0.01, ptr(q_out), ptr(out_v));
                    },
                    c.name + ": step throws on singular M");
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
                    model, ws, cptr(q), cptr(v), cptr(tau), 0.01, ptr(q_out), ptr(out_v));
                articulus::step_derivatives(model, ws, dws, cptr(q), cptr(v), cptr(tau), 0.01,
                    ptr(q_out), ptr(out_v), ptr(M), ptr(M2), ptr(M3), ptr(M4), ptr(M5), ptr(M6));
            }

            // Centroidal momentum/map always succeed cleanly (returning zero on zero-mass models);
            // center_of_mass requires positive total mass.
            articulus::Vec3<double> com;
            double h[6] { }, dh[6] { };
            std::vector<double> Jcom(3 * N, 0.0), Ag(6 * N, 0.0);
            articulus::centroidal_momentum(model, ws, cptr(q), cptr(v), h);
            articulus::centroidal_momentum_time_variation(
                model, ws, cptr(q), cptr(v), cptr(a), h, dh);
            for (int k = 0; k < 6; ++k) {
                expect(std::isfinite(h[k]) && std::isfinite(dh[k]),
                    c.name + ": centroidal momentum finite");
            }
            if (c.has_positive_mass) {
                articulus::center_of_mass(model, ws, cptr(q), &com);
                expect(std::isfinite(com.x) && std::isfinite(com.y) && std::isfinite(com.z),
                    c.name + ": COM finite");
                articulus::center_of_mass_jacobian(model, ws, cptr(q), ptr(Jcom));
                articulus::centroidal_map(model, ws, cptr(q), ptr(Ag));
            } else {
                expect_throws_as<std::domain_error>(
                    [&] { articulus::center_of_mass(model, ws, cptr(q), &com); },
                    c.name + ": COM throws when total mass <= 0");
                expect_throws_as<std::domain_error>(
                    [&] { articulus::centroidal_map(model, ws, cptr(q), ptr(Ag)); },
                    c.name + ": centroidal_map throws when total mass <= 0");
            }
        }

    } // namespace

    TestCases cases()
    {
        TestCases out;
        for (const auto& c : make_cases()) {
            out.push_back({ c.name, [c] { run_case(c); } });
        }
        return out;
    }

} // namespace articulus_test::scalar_degenerate_models
