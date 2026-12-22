#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/detail/tree_factor.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/dynamics_product_checks.hpp"
#include "../support/indefinite_models.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_constrained
{

    using articulus::ConstraintSettings;
    using articulus::ContactForces;
    using articulus::ContactKind;
    using articulus::ContactSet;
    using articulus::Model;
    using articulus::ReferenceFrame;
    using articulus::Workspace;
    using namespace dynamics_products;

    namespace
    {

        constexpr double tight = 1e-9;

        // The solver the cases run with.
        articulus::ConstraintSolver solver_under_test = articulus::ConstraintSolver::Recursive;

        ConstraintSettings<double> defaults()
        {
            ConstraintSettings<double> settings { };
            settings.solver = solver_under_test;
            return settings;
        }

        const articulus::SpatialForce<double>* const none = nullptr;

        struct Fixture
        {
            const Model<double>& model;
            const ContactSet<double>& set;
            std::size_t n;
            std::size_t m;
            Vector q, v, tau;

            Fixture(const Model<double>& model_, const ContactSet<double>& set_) :
                model(model_),
                set(set_),
                n(static_cast<std::size_t>(model_.nv())),
                m(static_cast<std::size_t>(set_.force_dimension())),
                q(random_configuration(model_, 41)),
                v(random_vector(n, 42)),
                tau(random_vector(n, 43))
            { }
        };

        // Jc (column-major) times x.
        Vector jacobian_times(const Vector& Jc, const Vector& x, std::size_t m)
        {
            Vector y(m, 0.0);
            for (std::size_t column = 0; column < x.size(); ++column) {
                for (std::size_t row = 0; row < m; ++row) {
                    y[row] += Jc[column * m + row] * x[column];
                }
            }
            return y;
        }

        Vector contact_jacobian(const Fixture& f, Workspace<double>& ws, const Vector& q)
        {
            Vector Jc(f.m * f.n);
            articulus::contact_jacobian(f.model, ws, f.set, q.data(), Jc.data());
            return Jc;
        }

    } // namespace

    // The solution satisfies both equations: RNEA with the forces gives tau, and the contact
    // accelerations (plus Baumgarte's Kd term) vanish.
    void test_primal(const Fixture& f, const ConstraintSettings<double>& settings)
    {
        Workspace<double> ws(f.model);
        Vector a(f.n), lambda(f.m);
        const auto result = articulus::constrained_aba(f.model, ws, f.set, f.q.data(), f.v.data(),
            f.tau.data(), settings, a.data(), lambda.data());
        expect(result.residual < settings.tolerance, "the iteration converges");
        expect(result.iterations < settings.max_iterations, "within the iteration limit");

        Vector tau(f.n);
        articulus::rnea(f.model, ws, f.q.data(), f.v.data(), a.data(), none,
            ContactForces<double> { &f.set, lambda.data() }, tau.data());
        expect_vectors_near(tau, f.tau, tight, "the dynamics hold");

        Vector r(f.m);
        articulus::contact_acceleration(
            f.model, ws, f.set, f.q.data(), f.v.data(), a.data(), r.data());
        const Vector velocity = jacobian_times(contact_jacobian(f, ws, f.q), f.v, f.m);
        for (std::size_t i = 0; i < f.m; ++i) {
            r[i] += settings.Kd * velocity[i];
        }
        expect_vectors_near(r, Vector(f.m, 0.0), tight, "the contacts do not accelerate");
    }

    // G against Jc Minv Jc^T.
    void test_delassus(const Fixture& f)
    {
        Workspace<double> ws(f.model);
        const Vector Jc = contact_jacobian(f, ws, f.q);
        Vector Minv(f.n * f.n), G(f.m * f.m), expected(f.m * f.m, 0.0);
        articulus::inverse_mass_matrix(f.model, ws, f.q.data(), Minv.data());
        for (std::size_t i = 0; i < f.m; ++i) {
            for (std::size_t j = 0; j < f.m; ++j) {
                double sum = 0.0;
                for (std::size_t k = 0; k < f.n; ++k) {
                    for (std::size_t l = 0; l < f.n; ++l) {
                        sum += Jc[k * f.m + i] * Minv[k * f.n + l] * Jc[l * f.m + j];
                    }
                }
                expected[j * f.m + i] = sum + (i == j ? 0.25 : 0.0);
            }
        }
        articulus::delassus(f.model, ws, f.set, f.q.data(), G.data(), 0.25);
        expect_vectors_near(G, expected, 1e-10, "Delassus matrix");
    }

    // M (v+ - v) = Jc^T Lambda and Jc v+ = -e Jc v.
    void test_impulse(const Fixture& f)
    {
        Workspace<double> ws(f.model);
        const double restitution = 0.3;
        Vector v_plus(f.n), impulse(f.m), M(f.n * f.n);
        const auto result = articulus::impulse_dynamics(f.model, ws, f.set, f.q.data(), f.v.data(),
            restitution, defaults(), v_plus.data(), impulse.data());
        expect(result.residual < 1e-10, "the impulse iteration converges");
        const Vector Jc = contact_jacobian(f, ws, f.q);
        articulus::crba(f.model, ws, f.q.data(), M.data());
        for (std::size_t row = 0; row < f.n; ++row) {
            double lhs = 0.0, rhs = 0.0;
            for (std::size_t column = 0; column < f.n; ++column) {
                lhs += M[row * f.n + column] * (v_plus[column] - f.v[column]);
            }
            for (std::size_t k = 0; k < f.m; ++k) {
                rhs += Jc[row * f.m + k] * impulse[k];
            }
            expect_near(lhs, rhs, tight, "the impulse balances the momentum change");
        }
        const Vector before = jacobian_times(Jc, f.v, f.m), after = jacobian_times(Jc, v_plus, f.m);
        for (std::size_t k = 0; k < f.m; ++k) {
            expect_near(after[k], -restitution * before[k], tight, "the contacts rebound");
        }
    }

    // Baumgarte's position term: references at the frames moved by a known twist, so the error
    // in each frame is minus that twist (its linear part for a point), then in the coordinates.
    void test_baumgarte(const Fixture& f)
    {
        Workspace<double> ws(f.model);
        std::vector<articulus::SE3<double>> frames(static_cast<std::size_t>(f.model.num_frames()));
        articulus::forward_frame_kinematics(
            f.model, ws, f.q.data(), static_cast<articulus::SE3<double>*>(nullptr), frames.data());
        const auto contacts = f.set.contacts();
        Vector references(contacts.size() * 7), error(f.m);
        for (std::size_t c = 0; c < contacts.size(); ++c) {
            const auto& M = frames[static_cast<std::size_t>(contacts[c].frame)];
            const articulus::Twist6<double> shift { { 0.02 * double(c + 1), -0.03, 0.01 },
                { 0.05, 0.02 * double(c + 1), -0.04 } };
            const bool point = contacts[c].kind == ContactKind::Point;
            const articulus::SE3<double> reference = M
                * articulus::SE3<double>::exp(
                    point ? articulus::Twist6<double> { { }, shift.linear } : shift);
            const auto quaternion = reference.rotation.quaternion();
            const double values[7] = { quaternion.w, quaternion.x, quaternion.y, quaternion.z,
                reference.translation.x, reference.translation.y, reference.translation.z };
            std::copy(values, values + 7, references.begin() + static_cast<long>(c * 7));
            // The frame error, then moved to the coordinates.
            const articulus::Vec3<double> angular
                = point ? articulus::Vec3<double> { } : -shift.angular;
            const articulus::Vec3<double> linear = point ? -shift.linear : -shift.linear;
            const auto R = M.rotation.matrix();
            articulus::Vec3<double> e_angular = angular, e_linear = linear;
            ReferenceFrame coordinates = contacts[c].reference;
            if (point && coordinates == ReferenceFrame::World) {
                coordinates = ReferenceFrame::LocalWorldAligned;
            }
            if (coordinates == ReferenceFrame::LocalWorldAligned) {
                e_angular = R * angular;
                e_linear = R * linear;
            } else if (coordinates == ReferenceFrame::World) {
                e_angular = R * angular;
                e_linear = R * linear + M.translation.cross(R * angular);
            }
            const std::size_t offset = static_cast<std::size_t>(f.set.view().offset[c]);
            for (std::size_t k = 0; k < 3; ++k) {
                if (point) {
                    error[offset + k] = e_linear[k];
                } else {
                    error[offset + k] = e_angular[k];
                    error[offset + 3 + k] = e_linear[k];
                }
            }
        }
        ConstraintSettings<double> settings = defaults();
        settings.Kp = 9.0;
        settings.Kd = 1.5;
        Vector a(f.n), lambda(f.m), r(f.m);
        articulus::constrained_aba(f.model, ws, f.set, f.q.data(), f.v.data(), f.tau.data(),
            settings, a.data(), lambda.data(), references.data());
        articulus::contact_acceleration(
            f.model, ws, f.set, f.q.data(), f.v.data(), a.data(), r.data());
        const Vector velocity = jacobian_times(contact_jacobian(f, ws, f.q), f.v, f.m);
        for (std::size_t i = 0; i < f.m; ++i) {
            r[i] += settings.Kd * velocity[i] + settings.Kp * error[i];
        }
        expect_vectors_near(
            r, Vector(f.m, 0.0), tight, "Baumgarte's terms vanish with the accelerations");
    }

    // Reference placements at the contact frames moved by small twists.
    Vector shifted_references(const Fixture& f)
    {
        Workspace<double> ws(f.model);
        std::vector<articulus::SE3<double>> frames(static_cast<std::size_t>(f.model.num_frames()));
        articulus::forward_frame_kinematics(
            f.model, ws, f.q.data(), static_cast<articulus::SE3<double>*>(nullptr), frames.data());
        const auto contacts = f.set.contacts();
        Vector references(contacts.size() * 7);
        for (std::size_t c = 0; c < contacts.size(); ++c) {
            const articulus::SE3<double> reference
                = frames[static_cast<std::size_t>(contacts[c].frame)]
                * articulus::SE3<double>::exp(
                    { { 0.1, -0.2 * double(c + 1), 0.15 }, { 0.05, -0.04, 0.03 * double(c + 1) } });
            const auto quaternion = reference.rotation.quaternion();
            const double values[7] = { quaternion.w, quaternion.x, quaternion.y, quaternion.z,
                reference.translation.x, reference.translation.y, reference.translation.z };
            std::copy(values, values + 7, references.begin() + static_cast<long>(c * 7));
        }
        return references;
    }

    // The derivatives' tests iterate to the end with a soft penalty, so the differences see a
    // solve converged to roundoff (the forces' roundoff is the penalty's multiple of the
    // residual's).
    ConstraintSettings<double> converged(double Kp, double Kd)
    {
        ConstraintSettings<double> settings = defaults();
        // The direct solver refines only on redundant contacts: a smaller mu converges faster
        // there, and a much smaller one lets roundoff in the null space of the Delassus matrix
        // grow.
        settings.mu = solver_under_test == articulus::ConstraintSolver::Direct ? 1e-4 : 1e-2;
        settings.mu_min = settings.mu;
        settings.tolerance = solver_under_test == articulus::ConstraintSolver::Direct ? 1e-12 : 0.0;
        settings.max_iterations = 80;
        settings.Kp = Kp;
        settings.Kd = Kd;
        return settings;
    }

    Vector joined(const Vector& first, const Vector& second)
    {
        Vector result = first;
        result.insert(result.end(), second.begin(), second.end());
        return result;
    }

    void test_derivatives(const Fixture& f, double Kp, double Kd)
    {
        const ConstraintSettings<double> settings = converged(Kp, Kd);
        const Vector references = shifted_references(f);
        const double* refs = Kp != 0.0 ? references.data() : nullptr;
        Workspace<double> ws(f.model);
        articulus::JvpWorkspace<double> jvp(f.model);
        articulus::DerivativeWorkspace<double> dws(f.model);
        articulus::VjpWorkspace<double> vjp(f.model);
        const Vector dq = random_vector(f.n, 51), dv = random_vector(f.n, 52),
                     dtau = random_vector(f.n, 53);
        Vector a(f.n), lambda(f.m), da(f.n), dlambda(f.m);
        articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), dq.data(), dv.data(), dtau.data(), settings, a.data(), lambda.data(),
            da.data(), dlambda.data(), refs);
        // The references stay in the world as q moves: the function keeps them fixed.
        expect_tangent_matches_differences(
            f.model,
            [&](const Vector& q, const std::vector<Vector>& inputs) {
                Workspace<double> local(f.model);
                Vector a_(f.n), lambda_(f.m);
                articulus::constrained_aba(f.model, local, f.set, q.data(), inputs[0].data(),
                    inputs[1].data(), settings, a_.data(), lambda_.data(), refs);
                return joined(a_, lambda_);
            },
            f.q, dq, { f.v, f.tau }, { dv, dtau }, joined(da, dlambda), "constrained JVP", 1e-6,
            5e-6);

        const Vector a_bar = random_vector(f.n, 54), lambda_bar = random_vector(f.m, 55);
        Vector q_bar(f.n), v_bar(f.n), tau_bar(f.n);
        articulus::constrained_aba_vjp(f.model, ws, vjp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), a_bar.data(), lambda_bar.data(), settings, a.data(), lambda.data(),
            q_bar.data(), v_bar.data(), tau_bar.data(), refs);
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(tau_bar, dtau),
            dot(a_bar, da) + dot(lambda_bar, dlambda), 1e-8, "constrained VJP is the adjoint");

        Vector da_dq(f.n * f.n), da_dv(f.n * f.n), da_dtau(f.n * f.n), dl_dq(f.m * f.n),
            dl_dv(f.m * f.n), dl_dtau(f.m * f.n);
        articulus::constrained_aba_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), settings, a.data(), lambda.data(), da_dq.data(), da_dv.data(),
            da_dtau.data(), dl_dq.data(), dl_dv.data(), dl_dtau.data(), refs);
        Vector dense_a(f.n, 0.0), dense_l(f.m, 0.0);
        for (std::size_t column = 0; column < f.n; ++column) {
            for (std::size_t row = 0; row < f.n; ++row) {
                dense_a[row] += da_dq[row * f.n + column] * dq[column]
                    + da_dv[row * f.n + column] * dv[column]
                    + da_dtau[row * f.n + column] * dtau[column];
            }
            for (std::size_t row = 0; row < f.m; ++row) {
                dense_l[row] += dl_dq[row * f.n + column] * dq[column]
                    + dl_dv[row * f.n + column] * dv[column]
                    + dl_dtau[row * f.n + column] * dtau[column];
            }
        }
        expect_vectors_near(dense_a, da, 1e-8, "dense da against the JVP");
        expect_vectors_near(dense_l, dlambda, 1e-8, "dense dlambda against the JVP");
    }

    // Body-local wrenches: the solve with them is the solve at tau + sum J_i^T f_i, and its
    // tangent and cotangent in the wrenches are those of tau through J_i^T and J_i.
    void test_external_forces(const Fixture& f)
    {
        using Force = articulus::SpatialForce<double>;
        const ConstraintSettings<double> settings = converged(0.0, 0.0);
        const std::size_t bodies = static_cast<std::size_t>(f.model.num_bodies());
        const Vector wrench_values = random_vector(bodies * 6, 61);
        const Vector wrench_tangent_values = random_vector(bodies * 6, 62);
        const auto forces
            = [](const Vector& values) { return reinterpret_cast<const Force*>(values.data()); };
        static_assert(sizeof(Force) == 6 * sizeof(double), "SpatialForce layout");
        Workspace<double> ws(f.model);
        articulus::JvpWorkspace<double> jvp(f.model);
        articulus::VjpWorkspace<double> vjp(f.model);
        articulus::DerivativeWorkspace<double> dws(f.model);
        const Vector zero(f.n, 0.0);
        const double* const no_references = nullptr;
        // J^T f = g(q) - rnea(q, 0, 0; f).
        const auto transposed = [&](const Vector& q, const Vector& values) {
            Vector g(f.n), with(f.n);
            articulus::rnea(f.model, ws, q.data(), zero.data(), zero.data(), none, g.data());
            articulus::rnea(
                f.model, ws, q.data(), zero.data(), zero.data(), forces(values), with.data());
            for (std::size_t i = 0; i < f.n; ++i) {
                g[i] -= with[i];
            }
            return g;
        };

        Vector a(f.n), lambda(f.m), a_tau(f.n), lambda_tau(f.m);
        articulus::constrained_aba(f.model, ws, f.set, f.q.data(), f.v.data(), f.tau.data(),
            settings, a.data(), lambda.data(), no_references, forces(wrench_values));
        Vector effective = transposed(f.q, wrench_values);
        for (std::size_t i = 0; i < f.n; ++i) {
            effective[i] += f.tau[i];
        }
        articulus::constrained_aba(f.model, ws, f.set, f.q.data(), f.v.data(), effective.data(),
            settings, a_tau.data(), lambda_tau.data());
        expect_vectors_near(a, a_tau, tight, "external forces enter as tau + J^T f");
        expect_vectors_near(lambda, lambda_tau, tight, "external forces: lambda");

        const Vector dq = random_vector(f.n, 63), dv = random_vector(f.n, 64),
                     dtau = random_vector(f.n, 65);
        Vector da(f.n), dlambda(f.m);
        articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), dq.data(), dv.data(), dtau.data(), settings, a.data(), lambda.data(),
            da.data(), dlambda.data(), no_references, forces(wrench_values),
            forces(wrench_tangent_values));
        expect_tangent_matches_differences(
            f.model,
            [&](const Vector& q, const std::vector<Vector>& inputs) {
                Workspace<double> local(f.model);
                Vector a_(f.n), lambda_(f.m);
                articulus::constrained_aba(f.model, local, f.set, q.data(), inputs[0].data(),
                    inputs[1].data(), settings, a_.data(), lambda_.data(), no_references,
                    forces(inputs[2]));
                return joined(a_, lambda_);
            },
            f.q, dq, { f.v, f.tau, wrench_values }, { dv, dtau, wrench_tangent_values },
            joined(da, dlambda), "constrained JVP with external forces", 1e-6, 5e-6);

        const Vector a_bar = random_vector(f.n, 66), lambda_bar = random_vector(f.m, 67);
        Vector q_bar(f.n), v_bar(f.n), tau_bar(f.n);
        articulus::constrained_aba_vjp(f.model, ws, vjp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), a_bar.data(), lambda_bar.data(), settings, a.data(), lambda.data(),
            q_bar.data(), v_bar.data(), tau_bar.data(), no_references, forces(wrench_values));
        // The wrenches' cotangent pairs with their tangent as tau_bar with J^T df.
        const double through_wrenches = dot(tau_bar, transposed(f.q, wrench_tangent_values));
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(tau_bar, dtau) + through_wrenches,
            dot(a_bar, da) + dot(lambda_bar, dlambda), 1e-8,
            "constrained VJP with external forces is the adjoint");

        Vector da_dq(f.n * f.n), da_dv(f.n * f.n), da_dtau(f.n * f.n), dl_dq(f.m * f.n),
            dl_dv(f.m * f.n), dl_dtau(f.m * f.n);
        articulus::constrained_aba_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), settings, a.data(), lambda.data(), da_dq.data(), da_dv.data(),
            da_dtau.data(), dl_dq.data(), dl_dv.data(), dl_dtau.data(), no_references,
            forces(wrench_values));
        articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(),
            f.tau.data(), dq.data(), dv.data(), dtau.data(), settings, a.data(), lambda.data(),
            da.data(), dlambda.data(), no_references, forces(wrench_values));
        Vector dense_a(f.n, 0.0);
        for (std::size_t column = 0; column < f.n; ++column) {
            for (std::size_t row = 0; row < f.n; ++row) {
                dense_a[row] += da_dq[row * f.n + column] * dq[column]
                    + da_dv[row * f.n + column] * dv[column]
                    + da_dtau[row * f.n + column] * dtau[column];
            }
        }
        expect_vectors_near(dense_a, da, 1e-8, "dense da with external forces against the JVP");
    }

    void test_impulse_derivatives(const Fixture& f)
    {
        const ConstraintSettings<double> settings = converged(0.0, 0.0);
        const double e = 0.4;
        Workspace<double> ws(f.model);
        articulus::JvpWorkspace<double> jvp(f.model);
        articulus::DerivativeWorkspace<double> dws(f.model);
        articulus::VjpWorkspace<double> vjp(f.model);
        const Vector dq = random_vector(f.n, 61), dv = random_vector(f.n, 62);
        Vector v_plus(f.n), impulse(f.m), dv_plus(f.n), dimpulse(f.m);
        articulus::impulse_dynamics_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(), e,
            dq.data(), dv.data(), settings, v_plus.data(), impulse.data(), dv_plus.data(),
            dimpulse.data());
        expect_tangent_matches_differences(
            f.model,
            [&](const Vector& q, const std::vector<Vector>& inputs) {
                Workspace<double> local(f.model);
                Vector v_(f.n), impulse_(f.m);
                articulus::impulse_dynamics(f.model, local, f.set, q.data(), inputs[0].data(), e,
                    settings, v_.data(), impulse_.data());
                return joined(v_, impulse_);
            },
            f.q, dq, { f.v }, { dv }, joined(dv_plus, dimpulse), "impulse JVP", 1e-6, 5e-6);

        const Vector v_bar_in = random_vector(f.n, 63), impulse_bar = random_vector(f.m, 64);
        Vector q_bar(f.n), v_bar(f.n);
        articulus::impulse_dynamics_vjp(f.model, ws, vjp, f.set, f.q.data(), f.v.data(), e,
            v_bar_in.data(), impulse_bar.data(), settings, v_plus.data(), impulse.data(),
            q_bar.data(), v_bar.data());
        expect_near(dot(q_bar, dq) + dot(v_bar, dv),
            dot(v_bar_in, dv_plus) + dot(impulse_bar, dimpulse), 1e-8,
            "impulse VJP is the adjoint");

        Vector dv_dq(f.n * f.n), dv_dv(f.n * f.n), di_dq(f.m * f.n), di_dv(f.m * f.n);
        articulus::impulse_dynamics_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(),
            f.v.data(), e, settings, v_plus.data(), impulse.data(), dv_dq.data(), dv_dv.data(),
            di_dq.data(), di_dv.data());
        Vector dense_v(f.n, 0.0), dense_i(f.m, 0.0);
        for (std::size_t column = 0; column < f.n; ++column) {
            for (std::size_t row = 0; row < f.n; ++row) {
                dense_v[row] += dv_dq[row * f.n + column] * dq[column]
                    + dv_dv[row * f.n + column] * dv[column];
            }
            for (std::size_t row = 0; row < f.m; ++row) {
                dense_i[row] += di_dq[row * f.n + column] * dq[column]
                    + di_dv[row * f.n + column] * dv[column];
            }
        }
        expect_vectors_near(dense_v, dv_plus, 1e-8, "dense dv_plus against the JVP");
        expect_vectors_near(dense_i, dimpulse, 1e-8, "dense dimpulse against the JVP");
    }

    void test_all(const Model<double>& model, const std::vector<articulus::Contact>& contacts)
    {
        const ContactSet<double> set(model, contacts);
        const Fixture fixture(model, set);
        test_primal(fixture, defaults());
        ConstraintSettings<double> damped = defaults();
        damped.Kd = 2.0;
        test_primal(fixture, damped);
        test_baumgarte(fixture);
        test_delassus(fixture);
        test_impulse(fixture);
        test_derivatives(fixture, 0.0, 0.0);
        test_derivatives(fixture, 4.0, 1.5);
        test_external_forces(fixture);
        test_impulse_derivatives(fixture);
    }

    Model<double> chain()
    {
        Model<double> model = models::hinge_ball_free_chain_with_frames<double>();
        model.add_frame("ball_tip", 2,
            articulus::SE3<double> {
                articulus::SO3<double>::exp({ 0.3, 0.0, 0.2 }), { 0.1, 0.2, 0.0 } });
        return model;
    }

    Model<double> mimic(bool floating)
    {
        Model<double> model = simd_mimic::make_model<double>(floating);
        model.add_frame("mimic_tip", model.num_bodies() - 2,
            articulus::SE3<double> {
                articulus::SO3<double>::exp({ 0.1, -0.2, 0.3 }), { 0.05, 0.1, -0.1 } });
        model.add_frame("last_tip", model.num_bodies() - 1,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.0, 0.2, 0.1 } });
        return model;
    }

    void test_chain(ReferenceFrame reference)
    {
        const Model<double> model = chain();
        const int tool = model.frame_index("tool"), tip = model.frame_index("ball_tip");
        test_all(model,
            { { tool, ContactKind::Wrench, reference }, { tip, ContactKind::Point, reference } });
    }

    void test_mimic(bool floating)
    {
        const Model<double> model = mimic(floating);
        const int mt = model.frame_index("mimic_tip"), lt = model.frame_index("last_tip");
        if (floating) {
            test_all(model,
                { { lt, ContactKind::Point, ReferenceFrame::Local },
                    { mt, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        } else {
            // The last body has four coordinates to it, its mimic's leader's included.
            test_all(model, { { lt, ContactKind::Point, ReferenceFrame::Local } });
        }
    }

    // With redundant contacts the direct solver refines on a singular Delassus matrix, where
    // roundoff in its null space grows by about epsilon / mu per refinement: small, but enough to
    // spoil central differences of the forces. Its derivatives are checked against those of the
    // recursive solver, whose forces have no null-space part.
    void test_redundant_direct_derivatives(const Fixture& f)
    {
        Workspace<double> ws(f.model);
        articulus::JvpWorkspace<double> jvp(f.model);
        articulus::VjpWorkspace<double> vjp(f.model);
        articulus::DerivativeWorkspace<double> dws(f.model);
        const Vector dq = random_vector(f.n, 51), dv = random_vector(f.n, 52),
                     dtau = random_vector(f.n, 53), a_bar = random_vector(f.n, 54),
                     lambda_bar = random_vector(f.m, 55);
        std::vector<Vector> results;
        for (const auto solver :
            { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
            // Both converged well past the default tolerance, which bounds the residual rather
            // than the forces.
            ConstraintSettings<double> settings { };
            settings.solver = solver;
            settings.tolerance = 1e-14;
            settings.max_iterations = 200;
            Vector a(f.n), lambda(f.m), da(f.n), dlambda(f.m), q_bar(f.n), v_bar(f.n), tau_bar(f.n),
                D(3 * f.n * f.n + 3 * f.m * f.n);
            articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(),
                f.tau.data(), dq.data(), dv.data(), dtau.data(), settings, a.data(), lambda.data(),
                da.data(), dlambda.data());
            articulus::constrained_aba_vjp(f.model, ws, vjp, f.set, f.q.data(), f.v.data(),
                f.tau.data(), a_bar.data(), lambda_bar.data(), settings, a.data(), lambda.data(),
                q_bar.data(), v_bar.data(), tau_bar.data());
            double* d = D.data();
            const std::size_t nn = f.n * f.n, mn = f.m * f.n;
            articulus::constrained_aba_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(),
                f.v.data(), f.tau.data(), settings, a.data(), lambda.data(), d, d + nn, d + 2 * nn,
                d + 3 * nn, d + 3 * nn + mn, d + 3 * nn + 2 * mn);
            Vector all = joined(joined(joined(a, lambda), joined(da, dlambda)),
                joined(joined(q_bar, v_bar), joined(tau_bar, D)));
            results.push_back(all);
        }
        expect_vectors_near(results[1], results[0], 1e-8, "the direct derivatives");
    }

    // A point contact at a wrench contact's frame repeats three of its rows (both in world axes, as
    // a point's classical acceleration is the linear part of a LocalWorldAligned wrench's residual,
    // not of a Local one's): the forces are not
    // unique, and the iteration gives those of least norm, which lie in the range of Jc.
    void test_redundant()
    {
        const Model<double> model = chain();
        const int tool = model.frame_index("tool");
        const ContactSet<double> set(model,
            { { tool, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                { tool, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const Fixture f(model, set);
        test_primal(f, defaults());
        if (solver_under_test == articulus::ConstraintSolver::Recursive) {
            test_derivatives(f, 0.0, 0.0);
        } else {
            test_redundant_direct_derivatives(f);
        }
        Workspace<double> ws(model);
        Vector a(f.n), lambda(f.m);
        articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), defaults(),
            a.data(), lambda.data());
        // The point's force and the wrench's force are the same rows, so least norm splits evenly.
        for (std::size_t k = 0; k < 3; ++k) {
            expect_near(lambda[3 + k], lambda[6 + k], 1e-8, "least-norm forces split evenly");
        }
        if (solver_under_test == articulus::ConstraintSolver::Direct) {
            // Without mu the direct solver takes the pseudo-inverse: the same least-norm forces.
            ConstraintSettings<double> exact = defaults();
            exact.mu = 0.0;
            Vector a_exact(f.n), lambda_exact(f.m);
            articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), exact,
                a_exact.data(), lambda_exact.data());
            expect_vectors_near(a_exact, a, 1e-8, "the pseudo-inverse's accelerations");
            expect_vectors_near(lambda_exact, lambda, 1e-7, "the pseudo-inverse's forces");
        }
    }

    // With redundant contacts the cotangent system has no exact solution for every lambda_bar;
    // both solvers project lambda_bar onto what can change the least-norm forces, so their VJPs
    // are the adjoints of their JVPs with the default, adaptive settings. Two World wrenches at
    // one frame differ from their coordinates by more than a rotation: least norm is that of the
    // frame forces for both solvers.
    void test_redundant_adjoints()
    {
        const Model<double> model = chain();
        const int tool = model.frame_index("tool"), tip = model.frame_index("ball_tip");
        for (const auto& contacts : std::vector<std::vector<articulus::Contact>> {
                 { { tool, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                     { tool, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
                 { { tool, ContactKind::Wrench, ReferenceFrame::World },
                     { tool, ContactKind::Wrench, ReferenceFrame::World },
                     { tip, ContactKind::Point, ReferenceFrame::Local } } }) {
            const ContactSet<double> set(model, contacts);
            const Fixture f(model, set);
            Workspace<double> ws(model);
            articulus::JvpWorkspace<double> jvp(model);
            articulus::VjpWorkspace<double> vjp(model);
            const Vector dq = random_vector(f.n, 61), dv = random_vector(f.n, 62),
                         dtau = random_vector(f.n, 63), a_bar = random_vector(f.n, 64),
                         lambda_bar = random_vector(f.m, 65);
            std::vector<Vector> forces;
            for (const auto solver :
                { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
                ConstraintSettings<double> settings { };
                settings.solver = solver;
                Vector a(f.n), lambda(f.m), da(f.n), dlambda(f.m), q_bar(f.n), v_bar(f.n),
                    tau_bar(f.n);
                articulus::constrained_aba_jvp(model, ws, jvp, set, f.q.data(), f.v.data(),
                    f.tau.data(), dq.data(), dv.data(), dtau.data(), settings, a.data(),
                    lambda.data(), da.data(), dlambda.data());
                articulus::constrained_aba_vjp(model, ws, vjp, set, f.q.data(), f.v.data(),
                    f.tau.data(), a_bar.data(), lambda_bar.data(), settings, a.data(),
                    lambda.data(), q_bar.data(), v_bar.data(), tau_bar.data());
                const double lhs = dot(q_bar, dq) + dot(v_bar, dv) + dot(tau_bar, dtau);
                const double rhs = dot(a_bar, da) + dot(lambda_bar, dlambda);
                expect_near(lhs, rhs, 1e-8 * (1.0 + std::abs(rhs)),
                    "redundant contacts: the VJP is the adjoint of the JVP");
                forces.push_back(lambda);
            }
            expect_vectors_near(forces[1], forces[0], 1e-7, "both solvers' least-norm forces");
        }
    }

    // Build a 1-DoF revolute-Z arm (length 1 along +x) with a tip frame at (1, 0, 0).
    Model<double> one_dof_arm(double gravity_z)
    {
        Model<double> model;
        model.add_root();
        const articulus::SpatialInertia<double> inertia { 1.0, { 0.5, 0.0, 0.0 },
            articulus::Mat3<double>::identity() * 0.1 };
        const int link0
            = model.add_body("link0", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<double>::identity(), inertia);
        model.add_frame("tip", link0,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 1.0, 0.0, 0.0 } });
        return model.with_gravity({ 0.0, 0.0, gravity_z });
    }

    // Build a 2-DoF arm (revolute-Z then revolute-Y) with frames on both links, so contacts on
    // link0 and link1 have a combined local range that genuinely rotates with q_1.
    Model<double> two_dof_arm()
    {
        Model<double> model;
        model.add_root();
        const articulus::SpatialInertia<double> inertia { 1.2, { 0.4, 0.05, -0.02 },
            articulus::Mat3<double>::identity() * 0.15 };
        const int link0
            = model.add_body("link0", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<double>::identity(), inertia);
        const int link1 = model.add_body("link1", link0,
            articulus::JointModel<double>::revolute({ 0.0, 1.0, 0.0 }),
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.8, 0.1, 0.0 } },
            inertia);
        model.add_frame("tip0", link0,
            articulus::SE3<double> {
                articulus::SO3<double>::exp({ 0.1, -0.2, 0.3 }), { 0.6, -0.1, 0.15 } });
        model.add_frame("tip1", link1,
            articulus::SE3<double> {
                articulus::SO3<double>::exp({ -0.2, 0.15, -0.1 }), { 0.7, 0.2, -0.1 } });
        return model;
    }

    // Verify JVP vs central finite differences of BOTH (a, lambda) and (v_plus, impulse), dense
    // derivatives vs JVP, and VJP adjoint pairing (for both arbitrary and null-space lambda_bar).
    // Uses mu = 0 for Direct when checking finite differences so proximal null-space roundoff does
    // not contaminate finite differences, and also checks Direct with default mu > 0 against it.
    void check_redundant_fd_and_adjoints(const Fixture& f, const std::string& label)
    {
        ConstraintSettings<double> settings = defaults();
        settings.tolerance = 1e-13;
        settings.max_iterations = 200;
        if (settings.solver == articulus::ConstraintSolver::Direct) {
            settings.mu = 0.0;
        }
        Workspace<double> ws(f.model);
        articulus::JvpWorkspace<double> jvp(f.model);
        articulus::VjpWorkspace<double> vjp(f.model);
        articulus::DerivativeWorkspace<double> dws(f.model);
        const Vector dq = random_vector(f.n, 81), dv = random_vector(f.n, 82),
                     dtau = random_vector(f.n, 83), a_bar = random_vector(f.n, 84),
                     lambda_bar = random_vector(f.m, 85);

        // Project v onto ker(J_c(q)) (via restitution-0 impact) so the holonomic constraint
        // R_2(q, v, a) = 0 is consistent (zero primal residual) while preserving any unconstrained
        // motion; impulses are tested below with the full unconstrained velocity f.v.
        Vector v_consistent(f.n), dummy_imp(f.m);
        articulus::impulse_dynamics(f.model, ws, f.set, f.q.data(), f.v.data(), 0.0, settings,
            v_consistent.data(), dummy_imp.data());
        // Keep finite-difference velocity perturbations inside ker(J_c(q)) as well so perturbed
        // states (q +- h dq, v +- h dv) stay on the consistent constraint manifold (avoiding
        // O(h^2) centripetal infeasibility in the recursive solver); arbitrary dv is still checked
        // below against the exact Direct pseudo-inverse solver and dense derivatives.
        Vector dv_consistent(f.n);
        articulus::impulse_dynamics(f.model, ws, f.set, f.q.data(), dv.data(), 0.0, settings,
            dv_consistent.data(), dummy_imp.data());

        // Dynamics: JVP vs central finite differences of (a, lambda).
        Vector a(f.n), lambda(f.m), da(f.n), dlambda(f.m);
        const auto primal = articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(),
            v_consistent.data(), f.tau.data(), dq.data(), dv_consistent.data(), dtau.data(),
            settings, a.data(), lambda.data(), da.data(), dlambda.data());
        expect(primal.residual < 1e-10, label + " consistent primal converges");
        const double fd_step = settings.solver == articulus::ConstraintSolver::Direct ? 1e-6 : 1e-5;
        const double fd_tol = settings.solver == articulus::ConstraintSolver::Direct ? 5e-6 : 2e-5;
        expect_tangent_matches_differences(
            f.model,
            [&](const Vector& q, const std::vector<Vector>& inputs) {
                Workspace<double> local(f.model);
                Vector a_(f.n), l_(f.m);
                articulus::constrained_aba(f.model, local, f.set, q.data(), inputs[0].data(),
                    inputs[1].data(), settings, a_.data(), l_.data());
                return joined(a_, l_);
            },
            f.q, dq, { v_consistent, f.tau }, { dv_consistent, dtau }, joined(da, dlambda),
            label + " dynamics JVP", fd_step, fd_tol);

        // Now evaluate JVP, VJP, and dense derivatives at arbitrary (dq, dv, dtau).
        articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(), v_consistent.data(),
            f.tau.data(), dq.data(), dv.data(), dtau.data(), settings, a.data(), lambda.data(),
            da.data(), dlambda.data());

        // Dynamics: VJP adjoint pairing (arbitrary lambda_bar, and pure a_bar = 0).
        for (const bool zero_a_bar : { false, true }) {
            const Vector ab = zero_a_bar ? Vector(f.n, 0.0) : a_bar;
            Vector q_bar(f.n), v_bar(f.n), tau_bar(f.n);
            articulus::constrained_aba_vjp(f.model, ws, vjp, f.set, f.q.data(), v_consistent.data(),
                f.tau.data(), ab.data(), lambda_bar.data(), settings, a.data(), lambda.data(),
                q_bar.data(), v_bar.data(), tau_bar.data());
            const double lhs = dot(q_bar, dq) + dot(v_bar, dv) + dot(tau_bar, dtau);
            const double rhs = dot(ab, da) + dot(lambda_bar, dlambda);
            expect_near(lhs, rhs, 1e-8 * (1.0 + std::abs(rhs)), label + " dynamics VJP adjoint");
        }

        // Dynamics: dense derivatives vs JVP.
        Vector da_dq(f.n * f.n), da_dv(f.n * f.n), da_dtau(f.n * f.n), dlambda_dq(f.m * f.n),
            dlambda_dv(f.m * f.n), dlambda_dtau(f.m * f.n);
        articulus::constrained_aba_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(),
            v_consistent.data(), f.tau.data(), settings, a.data(), lambda.data(), da_dq.data(),
            da_dv.data(), da_dtau.data(), dlambda_dq.data(), dlambda_dv.data(),
            dlambda_dtau.data());
        Vector dense_a(f.n, 0.0), dense_l(f.m, 0.0);
        for (std::size_t col = 0; col < f.n; ++col) {
            for (std::size_t row = 0; row < f.n; ++row) {
                dense_a[row] += da_dq[row * f.n + col] * dq[col] + da_dv[row * f.n + col] * dv[col]
                    + da_dtau[row * f.n + col] * dtau[col];
            }
            for (std::size_t row = 0; row < f.m; ++row) {
                dense_l[row] += dlambda_dq[row * f.n + col] * dq[col]
                    + dlambda_dv[row * f.n + col] * dv[col]
                    + dlambda_dtau[row * f.n + col] * dtau[col];
            }
        }
        expect_vectors_near(dense_a, da, 1e-8, label + " dense da");
        expect_vectors_near(dense_l, dlambda, 1e-8, label + " dense dlambda");

        // Direct with proximal mu > 0 must also agree with the exact pseudo-inverse derivatives.
        if (settings.solver == articulus::ConstraintSolver::Direct) {
            ConstraintSettings<double> prox = defaults();
            prox.tolerance = 1e-13;
            prox.max_iterations = 200;
            Vector ap(f.n), lp(f.m), dap(f.n), dlp(f.m), qbp(f.n), vbp(f.n), tbp(f.n);
            Vector dp_dl_dq(f.m * f.n);
            articulus::constrained_aba_jvp(f.model, ws, jvp, f.set, f.q.data(), v_consistent.data(),
                f.tau.data(), dq.data(), dv.data(), dtau.data(), prox, ap.data(), lp.data(),
                dap.data(), dlp.data());
            articulus::constrained_aba_vjp(f.model, ws, vjp, f.set, f.q.data(), v_consistent.data(),
                f.tau.data(), a_bar.data(), lambda_bar.data(), prox, ap.data(), lp.data(),
                qbp.data(), vbp.data(), tbp.data());
            double* const null_out = nullptr;
            articulus::constrained_aba_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(),
                v_consistent.data(), f.tau.data(), prox, ap.data(), lp.data(), null_out, null_out,
                null_out, dp_dl_dq.data(), null_out, null_out);
            expect_vectors_near(dlp, dlambda, 1e-7, label + " direct proximal JVP");
            expect_vectors_near(dp_dl_dq, dlambda_dq, 1e-7, label + " direct proximal dense");
            const double lhs = dot(qbp, dq) + dot(vbp, dv) + dot(tbp, dtau);
            const double rhs = dot(a_bar, dap) + dot(lambda_bar, dlp);
            expect_near(lhs, rhs, 1e-7 * (1.0 + std::abs(rhs)), label + " direct proximal VJP");
        }

        // Impulses: JVP vs central finite differences of (v_plus, impulse), VJP adjoint, dense.
        const double e = 0.35;
        Vector v_plus(f.n), impulse(f.m), dv_plus(f.n), dimpulse(f.m);
        articulus::impulse_dynamics_jvp(f.model, ws, jvp, f.set, f.q.data(), f.v.data(), e,
            dq.data(), dv.data(), settings, v_plus.data(), impulse.data(), dv_plus.data(),
            dimpulse.data());
        expect_tangent_matches_differences(
            f.model,
            [&](const Vector& q, const std::vector<Vector>& inputs) {
                Workspace<double> local(f.model);
                Vector vp_(f.n), imp_(f.m);
                articulus::impulse_dynamics(f.model, local, f.set, q.data(), inputs[0].data(), e,
                    settings, vp_.data(), imp_.data());
                return joined(vp_, imp_);
            },
            f.q, dq, { f.v }, { dv }, joined(dv_plus, dimpulse), label + " impulse JVP", 1e-6,
            5e-6);

        Vector iq_bar(f.n), iv_bar(f.n);
        articulus::impulse_dynamics_vjp(f.model, ws, vjp, f.set, f.q.data(), f.v.data(), e,
            a_bar.data(), lambda_bar.data(), settings, v_plus.data(), impulse.data(), iq_bar.data(),
            iv_bar.data());
        const double ilhs = dot(iq_bar, dq) + dot(iv_bar, dv);
        const double irhs = dot(a_bar, dv_plus) + dot(lambda_bar, dimpulse);
        expect_near(ilhs, irhs, 1e-8 * (1.0 + std::abs(irhs)), label + " impulse VJP adjoint");

        Vector dvp_dq(f.n * f.n), dvp_dv(f.n * f.n), di_dq(f.m * f.n), di_dv(f.m * f.n);
        articulus::impulse_dynamics_derivatives(f.model, ws, dws, jvp, f.set, f.q.data(),
            f.v.data(), e, settings, v_plus.data(), impulse.data(), dvp_dq.data(), dvp_dv.data(),
            di_dq.data(), di_dv.data());
        Vector dense_vp(f.n, 0.0), dense_imp(f.m, 0.0);
        for (std::size_t col = 0; col < f.n; ++col) {
            for (std::size_t row = 0; row < f.n; ++row) {
                dense_vp[row]
                    += dvp_dq[row * f.n + col] * dq[col] + dvp_dv[row * f.n + col] * dv[col];
            }
            for (std::size_t row = 0; row < f.m; ++row) {
                dense_imp[row]
                    += di_dq[row * f.n + col] * dq[col] + di_dv[row * f.n + col] * dv[col];
            }
        }
        expect_vectors_near(dense_vp, dv_plus, 1e-8, label + " dense dv_plus");
        expect_vectors_near(dense_imp, dimpulse, 1e-8, label + " dense dimpulse");
    }

    // Analytic rotating-frame test: 1-DoF revolute arm (L=1, m=1, tau=1, g=0, v=0) with a 3D
    // LocalWorldAligned point contact at the tip has constant J_f = [0, 1, 0]^T and
    // lambda*(q) = [sin q, -cos q, 0]^T, so at q = 0: dlambda*/dq = [1, 0, 0]^T and VJP for
    // lambda_bar = [1, 0, 0]^T gives q_bar = +1. Also tests LWA/World point and wrench at general
    // state against central finite differences.
    void test_redundant_rotating_frame()
    {
        const Model<double> zero_g = one_dof_arm(0.0);
        const int tip0 = zero_g.frame_index("tip");
        const ContactSet<double> lwa_point(
            zero_g, { { tip0, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Workspace<double> ws(zero_g);
        articulus::JvpWorkspace<double> jvp(zero_g);
        articulus::VjpWorkspace<double> vjp(zero_g);
        articulus::DerivativeWorkspace<double> dws(zero_g);
        ConstraintSettings<double> settings = defaults();
        settings.tolerance = 1e-13;
        const double q = 0.0, v = 0.0, tau = 1.0, dq = 1.0, dv = 0.0, dtau = 0.0;
        double a = 0.0, da = 0.0;
        Vector lambda(3), dlambda(3);
        articulus::constrained_aba_jvp(zero_g, ws, jvp, lwa_point, &q, &v, &tau, &dq, &dv, &dtau,
            settings, &a, lambda.data(), &da, dlambda.data());
        expect_vectors_near(lambda, { 0.0, -1.0, 0.0 }, 1e-10, "1-DoF LWA point lambda*");
        expect_vectors_near(dlambda, { 1.0, 0.0, 0.0 }, 1e-10, "1-DoF LWA point dlambda*/dq JVP");

        const double a_bar = 0.0;
        const Vector lambda_bar { 1.0, 0.0, 0.0 };
        double q_bar = 0.0, v_bar = 0.0, tau_bar = 0.0;
        articulus::constrained_aba_vjp(zero_g, ws, vjp, lwa_point, &q, &v, &tau, &a_bar,
            lambda_bar.data(), settings, &a, lambda.data(), &q_bar, &v_bar, &tau_bar);
        expect_near(q_bar, 1.0, 1e-10, "1-DoF LWA point VJP q_bar for null-space lambda_bar");

        Vector dlambda_dq(3);
        double* const null_out = nullptr;
        articulus::constrained_aba_derivatives(zero_g, ws, dws, jvp, lwa_point, &q, &v, &tau,
            settings, &a, lambda.data(), null_out, null_out, null_out, dlambda_dq.data(), null_out,
            null_out);
        expect_vectors_near(
            dlambda_dq, { 1.0, 0.0, 0.0 }, 1e-10, "1-DoF LWA point dlambda*/dq dense");

        // General state with gravity across Point/Wrench and LWA/World coordinates.
        const Model<double> arm = one_dof_arm(-9.81);
        const int tip = arm.frame_index("tip");
        for (const auto& [name, contact] : std::vector<std::pair<std::string, articulus::Contact>> {
                 { "1dof_point_lwa",
                     { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
                 { "1dof_point_world", { tip, ContactKind::Point, ReferenceFrame::World } },
                 { "1dof_wrench_lwa",
                     { tip, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned } },
                 { "1dof_wrench_world", { tip, ContactKind::Wrench, ReferenceFrame::World } } }) {
            const ContactSet<double> set(arm, { contact });
            const Fixture f(arm, set);
            check_redundant_fd_and_adjoints(f, name);
        }
    }

    // Configuration-varying local range (tests (dP_f) lambda_f* with and without rotating frames,
    // both m > nv and m < nv, and mimic joints) against central finite differences.
    void test_redundant_moving_range()
    {
        const Model<double> arm2 = two_dof_arm();
        const int tip0 = arm2.frame_index("tip0"), tip1 = arm2.frame_index("tip1");
        // Pure Local contacts on different links: dQ = 0, isolates (dP_f) lambda_f*.
        {
            const ContactSet<double> set(arm2,
                { { tip0, ContactKind::Point, ReferenceFrame::Local },
                    { tip1, ContactKind::Point, ReferenceFrame::Local } });
            check_redundant_fd_and_adjoints(Fixture(arm2, set), "2dof_local_moving_range");
        }
        // Mixed LWA point + World wrench on different links: exercises both (dP_f) and (dQ^T).
        {
            const ContactSet<double> set(arm2,
                { { tip0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                    { tip1, ContactKind::Wrench, ReferenceFrame::World } });
            check_redundant_fd_and_adjoints(Fixture(arm2, set), "2dof_mixed_moving_range");
        }
        // m < nv (m = 6, nv = 10) with rank-deficient moving local range on chain(): body 1 is the
        // 1-DoF hinge and body 2 is the 3-DoF ball (6 rows, rank <= 4 < 6).
        {
            Model<double> with_frames = chain();
            with_frames.add_frame("link1_tip", 1,
                articulus::SE3<double> {
                    articulus::SO3<double>::exp({ 0.2, -0.1, 0.3 }), { 0.3, 0.2, -0.1 } });
            with_frames.add_frame("link2_tip", 2,
                articulus::SE3<double> {
                    articulus::SO3<double>::exp({ -0.1, 0.25, -0.2 }), { 0.2, -0.15, 0.25 } });
            const int f1 = with_frames.frame_index("link1_tip");
            const int f2 = with_frames.frame_index("link2_tip");
            const ContactSet<double> set(with_frames,
                { { f1, ContactKind::Point, ReferenceFrame::Local },
                    { f2, ContactKind::Point, ReferenceFrame::World } });
            check_redundant_fd_and_adjoints(Fixture(with_frames, set), "chain_m_lt_nv_redundant");
        }
        // Mimic model with redundant contacts on different links.
        {
            const Model<double> mm = mimic(false);
            const int mt = mm.frame_index("mimic_tip"), lt = mm.frame_index("last_tip");
            const ContactSet<double> set(mm,
                { { mt, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                    { lt, ContactKind::Wrench, ReferenceFrame::World } });
            check_redundant_fd_and_adjoints(Fixture(mm, set), "mimic_redundant_moving_range");
        }
    }

    // Both solvers give the same accelerations and forces, the direct one exactly with mu = 0.
    void test_solvers_agree()
    {
        const Model<double> model = chain();
        const int tool = model.frame_index("tool"), tip = model.frame_index("ball_tip");
        const ContactSet<double> set(model,
            { { tool, ContactKind::Wrench, ReferenceFrame::World },
                { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const Fixture f(model, set);
        Workspace<double> ws(model);
        Vector a(f.n), lambda(f.m), a_direct(f.n), lambda_direct(f.m);
        ConstraintSettings<double> settings { };
        settings.Kd = 1.0;
        articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), settings,
            a.data(), lambda.data());
        settings.solver = articulus::ConstraintSolver::Direct;
        settings.mu = 0.0;
        const auto result = articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(),
            f.tau.data(), settings, a_direct.data(), lambda_direct.data());
        expect(result.iterations == 0, "the exact factorization does not refine");
        expect(result.residual < 1e-12, "the exact solve satisfies the contacts");
        expect_vectors_near(a_direct, a, 1e-8, "accelerations of both solvers");
        expect_vectors_near(lambda_direct, lambda, 1e-7, "forces of both solvers");
    }

    // Warm start: from the solution there is nothing to refine, and from a perturbed guess the
    // solution is the cold one, in every coordinate system, for the dynamics, the impulses and the
    // JVP's primal. The direct solver ignores the guess.
    void test_warm_start()
    {
        const Model<double> model = chain();
        const int tool = model.frame_index("tool"), tip = model.frame_index("ball_tip");
        const bool recursive = solver_under_test == articulus::ConstraintSolver::Recursive;
        for (const auto& contacts : std::vector<std::vector<articulus::Contact>> {
                 { { tool, ContactKind::Wrench, ReferenceFrame::World },
                     { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } },
                 { { tool, ContactKind::Wrench, ReferenceFrame::Local },
                     { tip, ContactKind::Point, ReferenceFrame::World } },
                 { { tool, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                     { tip, ContactKind::Point, ReferenceFrame::Local } } }) {
            const ContactSet<double> set(model, contacts);
            const Fixture f(model, set);
            Workspace<double> ws(model);
            ConstraintSettings<double> cold = defaults(), warm = defaults();
            cold.Kd = warm.Kd = 1.0;
            warm.warm_start = true;
            Vector a(f.n), lambda(f.m);
            articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), cold,
                a.data(), lambda.data());

            Vector a_warm(f.n), lambda_warm = lambda;
            const auto again = articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(),
                f.tau.data(), warm, a_warm.data(), lambda_warm.data());
            if (recursive) {
                expect(again.iterations == 0, "warm start from the solution: no refinement");
            }
            expect(again.residual < warm.tolerance, "warm start from the solution converges");
            expect_vectors_near(a_warm, a, 1e-8, "warm start from the solution: accelerations");
            expect_vectors_near(lambda_warm, lambda, 1e-7, "warm start from the solution: forces");

            lambda_warm = lambda;
            const Vector noise = random_vector(f.m, 71);
            for (std::size_t k = 0; k < f.m; ++k) {
                lambda_warm[k] += 5.0 * noise[k];
            }
            const auto perturbed = articulus::constrained_aba(model, ws, set, f.q.data(),
                f.v.data(), f.tau.data(), warm, a_warm.data(), lambda_warm.data());
            expect(perturbed.residual < warm.tolerance, "warm start from a perturbed guess");
            expect_vectors_near(a_warm, a, 1e-8, "perturbed warm start: accelerations");
            expect_vectors_near(lambda_warm, lambda, 1e-7, "perturbed warm start: forces");

            const double restitution = 0.2;
            Vector v_plus(f.n), impulse(f.m), v_plus_warm(f.n);
            articulus::impulse_dynamics(model, ws, set, f.q.data(), f.v.data(), restitution,
                defaults(), v_plus.data(), impulse.data());
            ConstraintSettings<double> warm_impulse = defaults();
            warm_impulse.warm_start = true;
            Vector impulse_warm = impulse;
            const auto impulse_again = articulus::impulse_dynamics(model, ws, set, f.q.data(),
                f.v.data(), restitution, warm_impulse, v_plus_warm.data(), impulse_warm.data());
            if (recursive) {
                expect(impulse_again.iterations == 0, "warm impulses: no refinement");
            }
            expect_vectors_near(v_plus_warm, v_plus, 1e-8, "warm impulses: velocities");
            expect_vectors_near(impulse_warm, impulse, 1e-7, "warm impulses: impulses");

            articulus::JvpWorkspace<double> jvp(model);
            const Vector dq = random_vector(f.n, 72), dv = random_vector(f.n, 73),
                         dtau = random_vector(f.n, 74);
            Vector da(f.n), dlambda(f.m), da_warm(f.n), dlambda_warm(f.m);
            articulus::constrained_aba_jvp(model, ws, jvp, set, f.q.data(), f.v.data(),
                f.tau.data(), dq.data(), dv.data(), dtau.data(), cold, a.data(), lambda.data(),
                da.data(), dlambda.data());
            lambda_warm = lambda;
            for (std::size_t k = 0; k < f.m; ++k) {
                lambda_warm[k] += noise[k];
            }
            articulus::constrained_aba_jvp(model, ws, jvp, set, f.q.data(), f.v.data(),
                f.tau.data(), dq.data(), dv.data(), dtau.data(), warm, a_warm.data(),
                lambda_warm.data(), da_warm.data(), dlambda_warm.data());
            expect_vectors_near(da_warm, da, 1e-7, "warm JVP: tangent of the accelerations");
            expect_vectors_near(dlambda_warm, dlambda, 1e-6, "warm JVP: tangent of the forces");
        }

        // Redundant contacts: a guess that is itself a solution (the least-norm forces plus a
        // null-space direction, the same force on the point and minus it on the wrench) is
        // kept by the recursive solver; the direct one returns the least-norm forces.
        const ContactSet<double> set(model,
            { { tool, ContactKind::Wrench, ReferenceFrame::LocalWorldAligned },
                { tool, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const Fixture f(model, set);
        Workspace<double> ws(model);
        Vector a(f.n), lambda(f.m);
        articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), defaults(),
            a.data(), lambda.data());
        Vector guess = lambda;
        for (std::size_t k = 0; k < 3; ++k) {
            guess[3 + k] -= 0.5 * double(k + 1);
            guess[6 + k] += 0.5 * double(k + 1);
        }
        ConstraintSettings<double> warm = defaults();
        warm.warm_start = true;
        Vector a_warm(f.n), lambda_warm = guess;
        articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), warm,
            a_warm.data(), lambda_warm.data());
        expect_vectors_near(a_warm, a, 1e-8, "redundant warm start: the accelerations are unique");
        expect_vectors_near(lambda_warm, recursive ? guess : lambda, 1e-7,
            recursive ? "redundant warm start: the nearest solution to the guess"
                      : "redundant warm start: the direct solver's least-norm forces");
    }

    // M = L^T D L on the tree's sparsity: the factors rebuild CRBA's M, the solve applies
    // inverse_mass_matrix, and the factor's entries off the tree's sparsity stay untouched.
    template <class T> void test_tree_factor(const Model<double>& base)
    {
        const Model<T> model = base.template cast<T>();
        const int n = model.nv();
        const std::size_t N = static_cast<std::size_t>(n);
        const T accuracy = sizeof(T) == 8 ? T(1e-10) : T(2e-4);
        Workspace<T> ws(model);
        const Vector qd = random_configuration(base, 51);
        std::vector<T> q(qd.begin(), qd.end()), M(N * N), factor(N * N), Minv(N * N);
        const std::vector<std::int32_t>& parent = model.coordinate_parent();
        expect(parent.size() == N, "a parent per coordinate");
        for (int i = 0; i < n; ++i) {
            expect(parent[static_cast<std::size_t>(i)] < i, "parents come first");
        }
        if (model.num_mimic_joints() == 0) {
            // Each parent is on the path: the coordinate's body's ancestors' columns.
            for (int i = 0; i < n; ++i) {
                expect(parent[static_cast<std::size_t>(i)] == i - 1
                        || parent[static_cast<std::size_t>(i)] < i - 1,
                    "parents are earlier coordinates");
            }
        }
        articulus::crba(model, ws, q.data(), M.data());
        articulus::inverse_mass_matrix(model, ws, q.data(), Minv.data());
        factor = M;
        expect(articulus::detail::tree_factor(factor.data(), parent.data(), n), "M is positive");
        // L^T D L, with L unit lower on the tree's sparsity.
        const auto L = [&](int i, int j) {
            if (i == j) {
                return T(1);
            }
            for (int k = parent[static_cast<std::size_t>(i)]; k >= 0;
                k = parent[static_cast<std::size_t>(k)]) {
                if (k == j) {
                    return factor[static_cast<std::size_t>(i * n + j)];
                }
            }
            return T(0);
        };
        T scale(0);
        for (const T value : M) {
            scale = std::max(scale, std::abs(value));
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                T sum(0);
                for (int k = 0; k < n; ++k) {
                    sum += L(k, i) * factor[static_cast<std::size_t>(k * n + k)] * L(k, j);
                }
                expect_near(sum, M[static_cast<std::size_t>(i * n + j)], accuracy * scale,
                    "L^T D L rebuilds M");
            }
        }
        // M^-1 B for three right-hand sides.
        const int columns = 3;
        const Vector Bd = random_vector(N * columns, 52);
        std::vector<T> B(Bd.begin(), Bd.end()), X = B;
        articulus::detail::tree_solve(factor.data(), parent.data(), n, X.data(), columns);
        T inverse_scale(0);
        for (const T value : Minv) {
            inverse_scale = std::max(inverse_scale, std::abs(value));
        }
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < columns; ++c) {
                T expected(0);
                for (int k = 0; k < n; ++k) {
                    expected += Minv[static_cast<std::size_t>(i * n + k)]
                        * B[static_cast<std::size_t>(k * columns + c)];
                }
                expect_near(X[static_cast<std::size_t>(i * columns + c)], expected,
                    accuracy * 10 * inverse_scale, "the tree solve applies M^-1");
            }
        }
    }

    // A joint-space inertia that is not positive definite (with validation): the scalar backend
    // throws instead of returning a solve that looks converged.
    void test_indefinite_inertia_throws()
    {
        const articulus::Model<double> model = indefinite::indefinite_contact_model<double>();
        const articulus::ContactSet<double> set(model, indefinite::indefinite_contacts());
        articulus::Workspace<double> ws(model);
        std::vector<double> q(static_cast<std::size_t>(model.nq()));
        articulus::neutral(model, q.data());
        const std::vector<double> zero(static_cast<std::size_t>(model.nv()), 0.0);
        std::vector<double> out(static_cast<std::size_t>(model.nv()));
        std::vector<double> forces(static_cast<std::size_t>(set.force_dimension()));
        expect_throws_as<std::domain_error>(
            [&] {
                articulus::constrained_aba(model, ws, set, q.data(), zero.data(), zero.data(),
                    ConstraintSettings<double> { }, out.data(), forces.data());
            },
            "constrained_aba accepted an indefinite inertia");
        expect_throws_as<std::domain_error>(
            [&] {
                articulus::impulse_dynamics(model, ws, set, q.data(), zero.data(), 0.0,
                    ConstraintSettings<double> { }, out.data(), forces.data());
            },
            "impulse_dynamics accepted an indefinite inertia");
        const std::size_t m = static_cast<std::size_t>(set.force_dimension());
        std::vector<double> G(m * m, 0.0);
        articulus::delassus(model, ws, set, q.data(), G.data());
        for (double value : G) {
            expect(std::isnan(value), "delassus on an indefinite inertia returns NaN");
        }
    }

    // Recursive VJP with redundant moving-range contacts and a tiny multiplier cotangent
    // (||lambda_bar|| < settings.tolerance) must still trigger the exact null-space pullback.
    void test_redundant_small_cotangent_vjp()
    {
        const Model<double> arm2 = two_dof_arm();
        const int tip0 = arm2.frame_index("tip0"), tip1 = arm2.frame_index("tip1");
        const ContactSet<double> set(arm2,
            { { tip0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tip1, ContactKind::Wrench, ReferenceFrame::World } });
        const Fixture f(arm2, set);
        // Zero velocity keeps the over-constrained 2-DoF arm (m=9 > nv=2) compatible (no
        // centripetal acceleration outside range(J_c)).
        const Vector v_zero(f.n, 0.0);
        ConstraintSettings<double> rec = defaults();
        rec.solver = articulus::ConstraintSolver::Recursive;
        rec.tolerance = 1e-6;
        ConstraintSettings<double> dir = rec;
        dir.solver = articulus::ConstraintSolver::Direct;

        Workspace<double> ws(arm2);
        articulus::VjpWorkspace<double> vjp(arm2);
        articulus::JvpWorkspace<double> jvp(arm2);
        Vector a_bar(f.n, 0.0);
        // Magnitude 1e-7 < rec.tolerance (1e-6): an unscaled residual check would skip fallback!
        Vector lambda_bar(f.m);
        for (std::size_t c = 0; c < f.m; ++c) {
            lambda_bar[c] = 1e-7 * (0.3 * double(c + 1) - 0.8);
        }
        Vector a_rec(f.n), lam_rec(f.m), q_bar_rec(f.n), v_bar_rec(f.n), tau_bar_rec(f.n);
        Vector a_dir(f.n), lam_dir(f.m), q_bar_dir(f.n), v_bar_dir(f.n), tau_bar_dir(f.n);
        articulus::constrained_aba_vjp(arm2, ws, vjp, set, f.q.data(), v_zero.data(), f.tau.data(),
            a_bar.data(), lambda_bar.data(), rec, a_rec.data(), lam_rec.data(), q_bar_rec.data(),
            v_bar_rec.data(), tau_bar_rec.data());
        articulus::constrained_aba_vjp(arm2, ws, vjp, set, f.q.data(), v_zero.data(), f.tau.data(),
            a_bar.data(), lambda_bar.data(), dir, a_dir.data(), lam_dir.data(), q_bar_dir.data(),
            v_bar_dir.data(), tau_bar_dir.data());
        expect_vectors_near(q_bar_rec, q_bar_dir, 1e-11,
            "small lambda_bar redundant recursive VJP q_bar matches direct");
        expect_vectors_near(v_bar_rec, v_bar_dir, 1e-11,
            "small lambda_bar redundant recursive VJP v_bar matches direct");
        expect_vectors_near(tau_bar_rec, tau_bar_dir, 1e-11,
            "small lambda_bar redundant recursive VJP tau_bar matches direct");

        // Adjoint pairing check against JVP.
        Vector dq(f.n), dv(f.n), dtau(f.n);
        for (std::size_t i = 0; i < f.n; ++i) {
            dq[i] = 0.7 - 0.4 * double(i);
            dv[i] = 0.0;
            dtau[i] = 0.2 * double(i + 1);
        }
        Vector a_j(f.n), lam_j(f.m), da(f.n), dlam(f.m);
        articulus::constrained_aba_jvp(arm2, ws, jvp, set, f.q.data(), v_zero.data(), f.tau.data(),
            dq.data(), dv.data(), dtau.data(), rec, a_j.data(), lam_j.data(), da.data(),
            dlam.data());
        double lhs = 0.0, rhs = 0.0;
        for (std::size_t i = 0; i < f.n; ++i) {
            lhs += a_bar[i] * da[i];
            rhs += q_bar_rec[i] * dq[i] + v_bar_rec[i] * dv[i] + tau_bar_rec[i] * dtau[i];
        }
        for (std::size_t c = 0; c < f.m; ++c) {
            lhs += lambda_bar[c] * dlam[c];
        }
        expect_near(lhs, rhs, 1e-11, "small lambda_bar redundant recursive adjoint pairing");
    }

    // Option B warm-start derivatives on configuration-dependent redundant contacts with a
    // nonorthogonal 6D WORLD contact: zero guess (cold equivalence), pure null-space guess, and
    // mixed range + null-space guess, verified against central FD with fixed guess and JVP/VJP
    // adjoint pairing.
    void test_redundant_warm_start_derivatives()
    {
        const Model<double> arm2 = two_dof_arm();
        const int tip0 = arm2.frame_index("tip0"), tip1 = arm2.frame_index("tip1");
        // LWA point on link 0 + 6D WORLD wrench on link 1: rank-deficient, configuration-dependent
        // range, and nonorthogonal SE(3) adjoint Q_c = Ad(M_f).
        const ContactSet<double> set(arm2,
            { { tip0, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tip1, ContactKind::Wrench, ReferenceFrame::World } });
        const Fixture f(arm2, set);
        // Zero velocity keeps the over-constrained 2-DoF arm (m=9 > nv=2) compatible so central
        // finite differences stay on the consistent constraint manifold.
        const Vector v_zero(f.n, 0.0);
        ConstraintSettings<double> cold = defaults();
        cold.solver = articulus::ConstraintSolver::Recursive;
        cold.mu = 1e-2;
        cold.tolerance = 1e-12;
        ConstraintSettings<double> warm = cold;
        warm.warm_start = true;

        Workspace<double> ws(arm2);
        articulus::JvpWorkspace<double> jvp(arm2);
        articulus::VjpWorkspace<double> vjp(arm2);
        articulus::DerivativeWorkspace<double> dws(arm2);

        // Compute cold-start primal and derivatives.
        Vector a_cold(f.n), lam_cold(f.m);
        Vector dq(f.n), dv(f.n, 0.0), dtau(f.n);
        for (std::size_t i = 0; i < f.n; ++i) {
            dq[i] = 0.6 - 0.35 * double(i);
            dtau[i] = 0.3 + 0.2 * double(i);
        }
        Vector da_cold(f.n), dlam_cold(f.m);
        articulus::constrained_aba_jvp(arm2, ws, jvp, set, f.q.data(), v_zero.data(), f.tau.data(),
            dq.data(), dv.data(), dtau.data(), cold, a_cold.data(), lam_cold.data(), da_cold.data(),
            dlam_cold.data());
        Vector a_bar(f.n), lam_bar(f.m);
        for (std::size_t i = 0; i < f.n; ++i) {
            a_bar[i] = 0.4 + 0.3 * double(i);
        }
        for (std::size_t c = 0; c < f.m; ++c) {
            lam_bar[c] = -0.5 + 0.25 * double(c);
        }
        Vector q_bar_cold(f.n), v_bar_cold(f.n), tau_bar_cold(f.n);
        Vector a_tmp(f.n), lam_tmp(f.m);
        articulus::constrained_aba_vjp(arm2, ws, vjp, set, f.q.data(), v_zero.data(), f.tau.data(),
            a_bar.data(), lam_bar.data(), cold, a_tmp.data(), lam_tmp.data(), q_bar_cold.data(),
            v_bar_cold.data(), tau_bar_cold.data());

        // Construct a pure null-space vector in contact coordinates:
        // start from an arbitrary vector `raw`, subtract its range projection via direct solver's
        // frame-local projector so Q^T v_null lies strictly in ker(G_f).
        Vector raw(f.m);
        for (std::size_t c = 0; c < f.m; ++c) {
            raw[c] = 0.8 * std::sin(double(c) + 1.0);
        }
        Vector pure_null(f.m, 0.0);
        {
            auto direct
                = articulus::detail::constraint_direct(arm2.view(), ws, set, cold, f.q.data());
            articulus::detail::constraint_run(arm2.view(), ws, nullptr, nullptr, set, f.q.data(),
                v_zero.data(), nullptr, [&](auto& context) {
                    articulus::detail::algorithm_core::contact_world_transforms(context);
                    articulus::detail::direct_frames(direct, context);
                    Vector local_v = raw;
                    articulus::detail::constraint_frame_map(direct.dense.set, direct.dense.frames,
                        articulus::detail::ConstraintMap::force_from_coordinates, local_v.data());
                    Vector proj_v = local_v;
                    direct.dense.solve.project(proj_v.data(), 1);
                    for (std::size_t c = 0; c < f.m; ++c) {
                        pure_null[c] = local_v[c] - proj_v[c];
                    }
                    articulus::detail::constraint_frame_map(direct.dense.set, direct.dense.frames,
                        articulus::detail::ConstraintMap::force_to_coordinates, pure_null.data());
                });
        }
        double null_norm = 0.0;
        for (double x : pure_null) {
            null_norm += x * x;
        }
        expect(null_norm > 1e-4, "constructed pure null-space guess is genuinely nonzero");

        // Mixed guess = range component (0.7 * lam_cold) + null-space component (pure_null).
        Vector mixed_guess(f.m);
        for (std::size_t c = 0; c < f.m; ++c) {
            mixed_guess[c] = 0.7 * lam_cold[c] + pure_null[c];
        }
        const Vector zero_guess(f.m, 0.0);

        const std::vector<std::pair<std::string, Vector>> guesses {
            { "zero_guess", zero_guess },
            { "pure_null_guess", pure_null },
            { "mixed_range_and_null_guess", mixed_guess },
        };

        for (const auto& [name, guess] : guesses) {
            // 1. JVP with warm start.
            Vector a_w(f.n), lam_w = guess, da_w(f.n), dlam_w(f.m);
            const auto res_jvp = articulus::constrained_aba_jvp(arm2, ws, jvp, set, f.q.data(),
                v_zero.data(), f.tau.data(), dq.data(), dv.data(), dtau.data(), warm, a_w.data(),
                lam_w.data(), da_w.data(), dlam_w.data());
            expect(
                res_jvp.converged && res_jvp.compatible, name + ": JVP converged and compatible");

            // 2. VJP with warm start.
            Vector a_v(f.n), lam_v = guess, q_bar_w(f.n), v_bar_w(f.n), tau_bar_w(f.n);
            const auto res_vjp = articulus::constrained_aba_vjp(arm2, ws, vjp, set, f.q.data(),
                v_zero.data(), f.tau.data(), a_bar.data(), lam_bar.data(), warm, a_v.data(),
                lam_v.data(), q_bar_w.data(), v_bar_w.data(), tau_bar_w.data());
            expect(
                res_vjp.converged && res_vjp.compatible, name + ": VJP converged and compatible");

            // 3. Dense derivatives with warm start.
            Vector a_d(f.n), lam_d = guess;
            Vector da_dq(f.n * f.n), da_dv(f.n * f.n), da_dtau(f.n * f.n);
            Vector dl_dq(f.m * f.n), dl_dv(f.m * f.n), dl_dtau(f.m * f.n);
            articulus::constrained_aba_derivatives(arm2, ws, dws, jvp, set, f.q.data(),
                v_zero.data(), f.tau.data(), warm, a_d.data(), lam_d.data(), da_dq.data(),
                da_dv.data(), da_dtau.data(), dl_dq.data(), dl_dv.data(), dl_dtau.data());

            // 4. Zero guess must match cold-start derivatives identically.
            if (name == "zero_guess") {
                expect_vectors_near(da_w, da_cold, 1e-10, "zero warm-start da == cold");
                expect_vectors_near(dlam_w, dlam_cold, 1e-10, "zero warm-start dlambda == cold");
                expect_vectors_near(q_bar_w, q_bar_cold, 1e-10, "zero warm-start q_bar == cold");
                expect_vectors_near(v_bar_w, v_bar_cold, 1e-10, "zero warm-start v_bar == cold");
                expect_vectors_near(
                    tau_bar_w, tau_bar_cold, 1e-10, "zero warm-start tau_bar == cold");
            }

            // 5. JVP / VJP adjoint pairing under redundant warm start.
            double lhs = 0.0, rhs = 0.0;
            for (std::size_t i = 0; i < f.n; ++i) {
                lhs += a_bar[i] * da_w[i];
                rhs += q_bar_w[i] * dq[i] + v_bar_w[i] * dv[i] + tau_bar_w[i] * dtau[i];
            }
            for (std::size_t c = 0; c < f.m; ++c) {
                lhs += lam_bar[c] * dlam_w[c];
            }
            expect_near(lhs, rhs, 1e-8, name + ": JVP/VJP adjoint pairing");

            // 6. Central finite differences with the EXACT SAME warm-start guess held fixed.
            const double h = 1e-6;
            Vector q_plus = f.q, q_minus = f.q, v_plus = v_zero, v_minus = v_zero;
            Vector tau_plus = f.tau, tau_minus = f.tau;
            for (std::size_t i = 0; i < f.n; ++i) {
                q_plus[i] += h * dq[i];
                q_minus[i] -= h * dq[i];
                tau_plus[i] += h * dtau[i];
                tau_minus[i] -= h * dtau[i];
            }
            Vector a_p(f.n), a_m(f.n), lam_p = guess, lam_m = guess;
            articulus::constrained_aba(arm2, ws, set, q_plus.data(), v_plus.data(), tau_plus.data(),
                warm, a_p.data(), lam_p.data());
            articulus::constrained_aba(arm2, ws, set, q_minus.data(), v_minus.data(),
                tau_minus.data(), warm, a_m.data(), lam_m.data());
            Vector da_fd(f.n), dlam_fd(f.m);
            for (std::size_t i = 0; i < f.n; ++i) {
                da_fd[i] = (a_p[i] - a_m[i]) / (2.0 * h);
            }
            for (std::size_t c = 0; c < f.m; ++c) {
                dlam_fd[c] = (lam_p[c] - lam_m[c]) / (2.0 * h);
            }
            expect_vectors_near(da_w, da_fd, 1e-5, name + ": JVP da matches fixed-guess FD");
            expect_vectors_near(
                dlam_w, dlam_fd, 1e-5, name + ": JVP dlambda matches fixed-guess FD");

            // 7. Dense derivatives match JVP directional product.
            Vector dlam_from_dense(f.m, 0.0);
            for (std::size_t c = 0; c < f.m; ++c) {
                for (std::size_t i = 0; i < f.n; ++i) {
                    dlam_from_dense[c] += dl_dq[c * f.n + i] * dq[i] + dl_dv[c * f.n + i] * dv[i]
                        + dl_dtau[c * f.n + i] * dtau[i];
                }
            }
            expect_vectors_near(
                dlam_from_dense, dlam_w, 1e-8, name + ": dense dlambda matches JVP");
        }
    }

    // Compatibility reporting in ConstraintResult and runtime validation for incompatible
    // Baumgarte references on redundant contacts.
    void test_incompatible_constraints_result_and_validation()
    {
        const Model<double> model = chain();
        const int tool = model.num_frames() - 1;
        // Two point contacts on the exact same frame: J_c has identical blocks, so any
        // disagreement in Baumgarte position targets makes b not in range(J_c).
        const ContactSet<double> set(model,
            { { tool, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                { tool, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const Fixture f(model, set);
        Workspace<double> ws(model);
        Vector a(f.n), lambda(f.m);

        // Compatible converged solve: converged == true, compatible == true.
        ConstraintSettings<double> ok_settings = defaults();
        ok_settings.Kp = 10.0;
        const std::vector<double> refs_ok {
            1.0,
            0.0,
            0.0,
            0.0,
            0.1,
            0.2,
            0.3,
            1.0,
            0.0,
            0.0,
            0.0,
            0.1,
            0.2,
            0.3,
        };
        const auto res_ok = articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(),
            f.tau.data(), ok_settings, a.data(), lambda.data(), refs_ok.data());
        expect(res_ok.converged, "compatible converged solve sets converged = true");
        expect(res_ok.compatible, "compatible converged solve sets compatible = true");

        // Compatible but max_iterations = 0 (unconverged) on Recursive: must NOT throw,
        // and must report converged = false, compatible = true.
        if (solver_under_test == articulus::ConstraintSolver::Recursive) {
            ConstraintSettings<double> no_iter = ok_settings;
            no_iter.max_iterations = 0;
            no_iter.mu = 1.0;
            const auto res_no_iter = articulus::constrained_aba(model, ws, set, f.q.data(),
                f.v.data(), f.tau.data(), no_iter, a.data(), lambda.data(), refs_ok.data());
            expect(!res_no_iter.converged, "max_iterations = 0 reports converged = false");
            expect(
                res_no_iter.compatible, "compatible max_iterations = 0 reports compatible = true");
        }

        // Incompatible Baumgarte targets (two contacts on the same frame with different target
        // positions): throws std::runtime_error when runtime validation is enabled.
        const std::vector<double> refs_bad {
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
        };
        ConstraintSettings<double> bad_settings = ok_settings;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        expect_throws_as<std::runtime_error>(
            [&] {
                articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(),
                    bad_settings, a.data(), lambda.data(), refs_bad.data());
            },
            "incompatible redundant Baumgarte targets throw under runtime validation");
        if (solver_under_test == articulus::ConstraintSolver::Direct) {
            bad_settings.mu = 0.0;
            expect_throws_as<std::runtime_error>(
                [&] {
                    articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(),
                        bad_settings, a.data(), lambda.data(), refs_bad.data());
                },
                "incompatible redundant Baumgarte targets throw for direct mu=0 (pseudo)");
        }
#else
        const auto res_bad = articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(),
            f.tau.data(), bad_settings, a.data(), lambda.data(), refs_bad.data());
        expect(!res_bad.converged, "incompatible solve reports converged = false");
        expect(!res_bad.compatible, "incompatible solve reports compatible = false");
#endif
    }

    // Multiple distinct (non-coincident) point contacts on the same rigid body:
    // (a) 2 distinct points on a 7-DoF floating-base body (6 rows, rank 5: 1D null space along
    //     the rigid line segment between the two points)
    // (b) 3 non-collinear points on the same body (9 rows, rank 6 -> 3D null space, exercises +=
    //     inertia accumulation on a single body + redundant derivative lift/pullback).
    void test_multiple_distinct_points_on_one_body()
    {
        Model<double> model = models::floating_hinge<double>();
        const int base = 1;
        const int p1 = model.add_frame("p1", base,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.25, 0.0, 0.0 } });
        const int p2 = model.add_frame("p2", base,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { -0.15, 0.22, 0.05 } });
        const int p3 = model.add_frame("p3", base,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { -0.10, -0.24, 0.18 } });

        // (a) 2 distinct points on base (6 rows, rank 5; v = 0 for rigid-distance compatibility).
        {
            const ContactSet<double> set(model,
                { { p1, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                    { p2, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
            Fixture f(model, set);
            std::fill(f.v.begin(), f.v.end(), 0.0);
            check_redundant_fd_and_adjoints(f, "two_points_one_body");
        }

        // (b) 3 non-collinear distinct points on base (9 rows, rank 6; v = 0 for compatibility).
        {
            const ContactSet<double> set(model,
                { { p1, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                    { p2, ContactKind::Point, ReferenceFrame::LocalWorldAligned },
                    { p3, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
            Fixture f(model, set);
            std::fill(f.v.begin(), f.v.end(), 0.0);
            check_redundant_fd_and_adjoints(f, "three_points_one_body");
        }
    }

    // Nearly redundant contacts with a small positive Delassus eigenvalue: a 3-DoF spatial chain
    // near a stretched-out kinematic configuration (q_2 = 1e-2) with a full-rank 3D point contact
    // at the tip, giving a genuinely small positive eigenvalue in the 3x3 Delassus matrix.
    void test_nearly_redundant_contacts()
    {
        Model<double> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<double>::from_com(
            1.2, { 0.25, 0.0, 0.0 }, articulus::Mat3<double>::identity() * 0.04);
        const int b1 = model.add_body("b1", 0, articulus::JointModel<double>::revolute({ 0, 0, 1 }),
            articulus::SE3<double>::identity(), inertia);
        const int b2
            = model.add_body("b2", b1, articulus::JointModel<double>::revolute({ 0, 1, 0 }),
                articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.5, 0.0, 0.0 } },
                inertia);
        const int b3
            = model.add_body("b3", b2, articulus::JointModel<double>::revolute({ 0, 1, 0 }),
                articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.5, 0.0, 0.0 } },
                inertia);
        const int tip = model.add_frame("tip", b3,
            articulus::SE3<double> { articulus::SO3<double>::identity(), { 0.5, 0.0, 0.0 } });
        model = model.with_gravity({ 0.0, 0.0, -9.81 });

        const ContactSet<double> set(
            model, { { tip, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Fixture f(model, set);
        // Near-stretched configuration: b2 and b3 are nearly collinear (small positive radial
        // mobility -> small positive Delassus eigenvalue, yet strictly full row rank).
        f.q = { 0.2, 0.0, 1.5e-2 };
        Workspace<double> ws(model);
        Vector G(f.m * f.m);
        articulus::delassus(model, ws, set, f.q.data(), G.data());

        // Check that G is SPD with a small positive eigenvalue (det(G) / trace(G)^3 << 1).
        const double det = G[0] * (G[4] * G[8] - G[5] * G[7]) - G[1] * (G[3] * G[8] - G[5] * G[6])
            + G[2] * (G[3] * G[7] - G[4] * G[6]);
        const double trace = G[0] + G[4] + G[8];
        const double ratio = det / (trace * trace * trace);
        expect(det > 0.0 && ratio > 1e-12 && ratio < 1e-4,
            "nearly redundant Delassus has a small positive eigenvalue");

        ConstraintSettings<double> tight = defaults();
        tight.mu = 1e-6;
        tight.tolerance = 1e-10;
        tight.max_iterations = 200;

        Vector a(f.n), lambda(f.m);
        const auto res = articulus::constrained_aba(
            model, ws, set, f.q.data(), f.v.data(), f.tau.data(), tight, a.data(), lambda.data());
        expect(res.converged && res.compatible, "nearly redundant primal converged");

        const Vector dq = random_vector(f.n, 84), dv = random_vector(f.n, 85),
                     dtau = random_vector(f.n, 86);
        articulus::JvpWorkspace<double> jws(model);
        articulus::VjpWorkspace<double> vws(model);
        Vector da(f.n), dlam(f.m);
        articulus::constrained_aba_jvp(model, ws, jws, set, f.q.data(), f.v.data(), f.tau.data(),
            dq.data(), dv.data(), dtau.data(), tight, a.data(), lambda.data(), da.data(),
            dlam.data());

        // Compare against central finite differences.
        const double h = 1e-6;
        Vector q_p(f.q.size()), q_m(f.q.size()), v_p = f.v, v_m = f.v, tau_p = f.tau, tau_m = f.tau;
        for (std::size_t i = 0; i < f.n; ++i) {
            v_p[i] += h * dv[i];
            v_m[i] -= h * dv[i];
            tau_p[i] += h * dtau[i];
            tau_m[i] -= h * dtau[i];
        }
        articulus::integrate(model, f.q.data(), dq.data(), h, q_p.data());
        articulus::integrate(model, f.q.data(), dq.data(), -h, q_m.data());
        Vector a_p(f.n), lam_p(f.m), a_m(f.n), lam_m(f.m);
        articulus::constrained_aba(
            model, ws, set, q_p.data(), v_p.data(), tau_p.data(), tight, a_p.data(), lam_p.data());
        articulus::constrained_aba(
            model, ws, set, q_m.data(), v_m.data(), tau_m.data(), tight, a_m.data(), lam_m.data());
        Vector da_fd(f.n), dlam_fd(f.m);
        for (std::size_t i = 0; i < f.n; ++i) {
            da_fd[i] = (a_p[i] - a_m[i]) / (2.0 * h);
        }
        for (std::size_t i = 0; i < f.m; ++i) {
            dlam_fd[i] = (lam_p[i] - lam_m[i]) / (2.0 * h);
        }
        for (std::size_t i = 0; i < f.n; ++i) {
            expect_near(da[i], da_fd[i], 1e-4 * (1.0 + std::abs(da_fd[i])),
                "nearly redundant JVP da vs FD");
        }
        for (std::size_t i = 0; i < f.m; ++i) {
            expect_near(dlam[i], dlam_fd[i], 1e-4 * (1.0 + std::abs(dlam_fd[i])),
                "nearly redundant JVP dlambda vs FD");
        }

        // Adjoint pairing check.
        const Vector a_bar = random_vector(f.n, 87), lam_bar = random_vector(f.m, 88);
        Vector q_bar(f.n), v_bar(f.n), tau_bar(f.n);
        articulus::constrained_aba_vjp(model, ws, vws, set, f.q.data(), f.v.data(), f.tau.data(),
            a_bar.data(), lam_bar.data(), tight, a.data(), lambda.data(), q_bar.data(),
            v_bar.data(), tau_bar.data());
        double lhs = 0.0, rhs = 0.0;
        for (std::size_t i = 0; i < f.n; ++i) {
            lhs += a_bar[i] * da[i];
            rhs += q_bar[i] * dq[i] + v_bar[i] * dv[i] + tau_bar[i] * dtau[i];
        }
        for (std::size_t i = 0; i < f.m; ++i) {
            lhs += lam_bar[i] * dlam[i];
        }
        expect_near(lhs, rhs, 1e-6 * (1.0 + std::abs(lhs)), "nearly redundant JVP/VJP pairing");
    }

    // Proximal derivative convergence versus iteration tolerance: sweeping tolerance from 1e-2
    // down to 1e-11 monotonically improves agreement of Recursive primal, JVP, VJP, and dense
    // derivatives with the exact Direct solver equilibrium derivatives.
    void test_proximal_tolerance_convergence()
    {
        const Model<double> model = chain();
        const int tool = model.frame_index("tool");
        const ContactSet<double> set(
            model, { { tool, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        const Fixture f(model, set);
        Workspace<double> ws(model);
        articulus::DerivativeWorkspace<double> dws(model);
        articulus::JvpWorkspace<double> jws(model);
        articulus::VjpWorkspace<double> vws(model);

        const Vector dq = random_vector(f.n, 92), dv = random_vector(f.n, 93),
                     dtau = random_vector(f.n, 94);
        const Vector a_bar = random_vector(f.n, 95), lam_bar = random_vector(f.m, 96);

        // Exact reference from Direct solver.
        ConstraintSettings<double> direct_cfg;
        direct_cfg.solver = articulus::ConstraintSolver::Direct;
        Vector a_ref(f.n), lam_ref(f.m), da_ref(f.n), dlam_ref(f.m);
        Vector qb_ref(f.n), vb_ref(f.n), tb_ref(f.n);
        Vector dadq_ref(f.n * f.n), dadv_ref(f.n * f.n), dadtau_ref(f.n * f.n);
        Vector dldq_ref(f.m * f.n), dldv_ref(f.m * f.n), dldtau_ref(f.m * f.n);
        articulus::constrained_aba(model, ws, set, f.q.data(), f.v.data(), f.tau.data(), direct_cfg,
            a_ref.data(), lam_ref.data());
        articulus::constrained_aba_jvp(model, ws, jws, set, f.q.data(), f.v.data(), f.tau.data(),
            dq.data(), dv.data(), dtau.data(), direct_cfg, a_ref.data(), lam_ref.data(),
            da_ref.data(), dlam_ref.data());
        articulus::constrained_aba_vjp(model, ws, vws, set, f.q.data(), f.v.data(), f.tau.data(),
            a_bar.data(), lam_bar.data(), direct_cfg, a_ref.data(), lam_ref.data(), qb_ref.data(),
            vb_ref.data(), tb_ref.data());
        articulus::constrained_aba_derivatives(model, ws, dws, jws, set, f.q.data(), f.v.data(),
            f.tau.data(), direct_cfg, a_ref.data(), lam_ref.data(), dadq_ref.data(),
            dadv_ref.data(), dadtau_ref.data(), dldq_ref.data(), dldv_ref.data(),
            dldtau_ref.data());

        const auto max_err = [](const Vector& x, const Vector& y) { return max_abs_error(x, y); };

        const double tolerances[] = { 1e-2, 1e-5, 1e-8, 1e-11 };
        double prev_jvp = 1e30, prev_vjp = 1e30, prev_dense = 1e30;
        for (const double tol : tolerances) {
            ConstraintSettings<double> prox;
            prox.solver = articulus::ConstraintSolver::Recursive;
            prox.mu = 1e-1;
            prox.tolerance = tol;
            prox.max_iterations = 200;

            Vector a(f.n), lam(f.m), da(f.n), dlam(f.m);
            Vector qb(f.n), vb(f.n), tb(f.n);
            Vector dadq(f.n * f.n), dadv(f.n * f.n), dadtau(f.n * f.n);
            Vector dldq(f.m * f.n), dldv(f.m * f.n), dldtau(f.m * f.n);
            articulus::constrained_aba_jvp(model, ws, jws, set, f.q.data(), f.v.data(),
                f.tau.data(), dq.data(), dv.data(), dtau.data(), prox, a.data(), lam.data(),
                da.data(), dlam.data());
            articulus::constrained_aba_vjp(model, ws, vws, set, f.q.data(), f.v.data(),
                f.tau.data(), a_bar.data(), lam_bar.data(), prox, a.data(), lam.data(), qb.data(),
                vb.data(), tb.data());
            articulus::constrained_aba_derivatives(model, ws, dws, jws, set, f.q.data(), f.v.data(),
                f.tau.data(), prox, a.data(), lam.data(), dadq.data(), dadv.data(), dadtau.data(),
                dldq.data(), dldv.data(), dldtau.data());

            const double jvp_err
                = nan_propagating_max({ max_err(da, da_ref), max_err(dlam, dlam_ref) });
            const double vjp_err = nan_propagating_max(
                { max_err(qb, qb_ref), max_err(vb, vb_ref), max_err(tb, tb_ref) });
            const double dense_err = nan_propagating_max({ max_err(dadq, dadq_ref),
                max_err(dadv, dadv_ref), max_err(dadtau, dadtau_ref), max_err(dldq, dldq_ref),
                max_err(dldv, dldv_ref), max_err(dldtau, dldtau_ref) });
            expect(jvp_err <= prev_jvp + 1e-12, "proximal JVP error decreases with tolerance");
            expect(vjp_err <= prev_vjp + 1e-12, "proximal VJP error decreases with tolerance");
            expect(
                dense_err <= prev_dense + 1e-12, "proximal dense error decreases with tolerance");
            prev_jvp = jvp_err;
            prev_vjp = vjp_err;
            prev_dense = dense_err;
        }
        expect(prev_jvp < 1e-8, "proximal JVP converges to Direct equilibrium");
        expect(prev_vjp < 1e-8, "proximal VJP converges to Direct equilibrium");
        expect(prev_dense < 1e-8, "proximal dense derivatives converge to Direct equilibrium");
    }

    // T04: Unit vertical prismatic mass under gravity g=-1, pinned with J=1, tau=0, no
    // stabilization. With penalty k=9 (mu=1/9): the first proximal iterate gives a=-0.1,
    // lambda=0.9; the converged limit (both Recursive and Direct) gives a=0, lambda=1.
    void test_gravity_and_penalty_scalar()
    {
        Model<double> model;
        model.add_root();
        const int slider = model.add_body("slider", 0,
            articulus::JointModel<double>::prismatic({ 0.0, 0.0, 1.0 }),
            articulus::SE3<double>::identity(),
            articulus::SpatialInertia<double>::from_com(
                1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>::identity() * 0.1));
        const int pin = model.add_frame("pin", slider, articulus::SE3<double>::identity());
        model = model.with_gravity({ 0.0, 0.0, -1.0 });

        const ContactSet<double> set(
            model, { { pin, ContactKind::Point, ReferenceFrame::LocalWorldAligned } });
        Workspace<double> ws(model);
        const double q[1] = { 0.0 }, v[1] = { 0.0 }, tau[1] = { 0.0 };

        // Initial penalized solve (0 refinement iterations) with mu = 1/9 (k = 9): a = -0.1,
        // lambda_z = 0.9. After 1 refinement iteration: a = -0.01, lambda_z = 0.99.
        ConstraintSettings<double> step_cfg;
        step_cfg.solver = articulus::ConstraintSolver::Recursive;
        step_cfg.mu = 1.0 / 9.0;
        step_cfg.max_iterations = 0;
        step_cfg.tolerance = 0.0;
        double a0[1] = { }, lam0[3] = { };
        articulus::constrained_aba(model, ws, set, q, v, tau, step_cfg, a0, lam0);
        expect_near(a0[0], -0.1, 1e-12, "T04 penalized solve a=-0.1");
        expect_near(lam0[2], 0.9, 1e-12, "T04 penalized solve lambda_z=0.9");

        step_cfg.max_iterations = 1;
        double a1[1] = { }, lam1[3] = { };
        articulus::constrained_aba(model, ws, set, q, v, tau, step_cfg, a1, lam1);
        expect_near(a1[0], -0.01, 1e-12, "T04 1st proximal refinement a=-0.01");
        expect_near(lam1[2], 0.99, 1e-12, "T04 1st proximal refinement lambda_z=0.99");

        // Converged Recursive and Direct limits: a = 0, lambda_z = 1.
        for (const auto solver :
            { articulus::ConstraintSolver::Recursive, articulus::ConstraintSolver::Direct }) {
            ConstraintSettings<double> cfg;
            cfg.solver = solver;
            cfg.mu = 1.0 / 9.0;
            cfg.tolerance = 1e-13;
            cfg.max_iterations = 200;
            double a[1] = { }, lam[3] = { };
            articulus::constrained_aba(model, ws, set, q, v, tau, cfg, a, lam);
            expect_near(a[0], 0.0, 1e-11, "T04 converged limit a=0");
            expect_near(lam[2], 1.0, 1e-11, "T04 converged limit lambda_z=1");
        }
    }

    // T05: Non-identity pose rotation Rz(pi/2) with Baumgarte position stabilization and local
    // error g_c = (1,0,0). Verifies constrained ABA JVP and VJP against central finite differences
    // on the manifold for local rotation direction dq_omega = (0,0,1).
    void test_nonidentity_baumgarte_turn()
    {
        Model<double> model;
        model.add_root();
        const int body = model.add_body("free", 0, articulus::JointModel<double>::se3(),
            articulus::SE3<double>::identity(),
            articulus::SpatialInertia<double>::from_com(
                1.5, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>::identity() * 0.4));
        const int pt = model.add_frame("pt", body, articulus::SE3<double>::identity());
        model = model.with_gravity({ 0.0, 0.0, -9.81 });

        const ContactSet<double> set(model, { { pt, ContactKind::Point, ReferenceFrame::Local } });
        Workspace<double> ws(model);
        articulus::JvpWorkspace<double> jws(model);
        articulus::VjpWorkspace<double> vws(model);

        const double s = 0.7071067811865476; // sin(pi/4) = cos(pi/4) -> Rz(pi/2)
        const Vector q = { s, 0.0, 0.0, s, 0.0, 1.0,
            0.0 }; // Rz(pi/2), p=(0,1,0) -> local g_c=(1,0,0) vs ref p=0
        const Vector v(6, 0.0), tau(6, 0.0);
        const Vector dq = { 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 }; // local rotation about z
        const Vector dv(6, 0.0), dtau(6, 0.0);
        const double ref_pose[7] = { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

        ConstraintSettings<double> cfg;
        cfg.solver = articulus::ConstraintSolver::Direct;
        cfg.Kp = 4.0;
        cfg.Kd = 1.0;

        Vector a(6), lam(3), da(6), dlam(3);
        articulus::constrained_aba_jvp(model, ws, jws, set, q.data(), v.data(), tau.data(),
            dq.data(), dv.data(), dtau.data(), cfg, a.data(), lam.data(), da.data(), dlam.data(),
            ref_pose);

        const double h = 1e-6;
        Vector qp(7), qm(7), ap(6), am(6), lamp(3), lamm(3);
        articulus::integrate(model, q.data(), dq.data(), h, qp.data());
        articulus::integrate(model, q.data(), dq.data(), -h, qm.data());
        articulus::constrained_aba(
            model, ws, set, qp.data(), v.data(), tau.data(), cfg, ap.data(), lamp.data(), ref_pose);
        articulus::constrained_aba(
            model, ws, set, qm.data(), v.data(), tau.data(), cfg, am.data(), lamm.data(), ref_pose);
        for (std::size_t i = 0; i < 6; ++i) {
            expect_near(da[i], (ap[i] - am[i]) / (2.0 * h), 1e-6, "T05 Baumgarte turn da vs FD");
        }
        for (std::size_t i = 0; i < 3; ++i) {
            expect_near(
                dlam[i], (lamp[i] - lamm[i]) / (2.0 * h), 1e-6, "T05 Baumgarte turn dlam vs FD");
        }

        const Vector a_bar = { 0.3, -0.2, 0.5, 1.0, -0.7, 0.4 };
        const Vector lam_bar = { 0.8, -0.5, 0.2 };
        Vector q_bar(6), v_bar(6), tau_bar(6);
        articulus::constrained_aba_vjp(model, ws, vws, set, q.data(), v.data(), tau.data(),
            a_bar.data(), lam_bar.data(), cfg, a.data(), lam.data(), q_bar.data(), v_bar.data(),
            tau_bar.data(), ref_pose);
        double lhs = 0.0, rhs = 0.0;
        for (std::size_t i = 0; i < 6; ++i) {
            lhs += a_bar[i] * da[i];
            rhs += q_bar[i] * dq[i];
        }
        for (std::size_t i = 0; i < 3; ++i) {
            lhs += lam_bar[i] * dlam[i];
        }
        expect_near(lhs, rhs, 1e-10, "T05 Baumgarte turn VJP/JVP pairing");
    }

    TestCases cases()
    {
        TestCases cases {
            { "chain_local", [] { test_chain(ReferenceFrame::Local); } },
            { "chain_local_world_aligned", [] { test_chain(ReferenceFrame::LocalWorldAligned); } },
            { "chain_world", [] { test_chain(ReferenceFrame::World); } },
            { "mimic", [] { test_mimic(false); } },
            { "mimic_floating", [] { test_mimic(true); } },
            { "redundant", [] { test_redundant(); } },
            { "redundant_rotating_frame", [] { test_redundant_rotating_frame(); } },
            { "redundant_moving_range", [] { test_redundant_moving_range(); } },
            { "solvers_agree", [] { test_solvers_agree(); } },
            { "redundant_adjoints", [] { test_redundant_adjoints(); } },
            { "warm_start", [] { test_warm_start(); } },
            { "redundant_small_cotangent_vjp", [] { test_redundant_small_cotangent_vjp(); } },
            { "redundant_warm_start_derivatives", [] { test_redundant_warm_start_derivatives(); } },
            { "incompatible_constraints",
                [] { test_incompatible_constraints_result_and_validation(); } },
            { "multiple_distinct_points_one_body",
                [] { test_multiple_distinct_points_on_one_body(); } },
            { "nearly_redundant_contacts", [] { test_nearly_redundant_contacts(); } },
        };
        // Every case again with the direct solver.
        const std::size_t count = cases.size();
        for (std::size_t index = 0; index < count; ++index) {
            auto run = cases[index].function;
            cases.push_back({ cases[index].name + "_direct", [run] {
                                 solver_under_test = articulus::ConstraintSolver::Direct;
                                 try {
                                     run();
                                 } catch (...) {
                                     solver_under_test = articulus::ConstraintSolver::Recursive;
                                     throw;
                                 }
                                 solver_under_test = articulus::ConstraintSolver::Recursive;
                             } });
        }
        for (const auto& [name, make] : std::vector<std::pair<std::string, Model<double> (*)()>> {
                 { "chain", &chain }, { "branching", &models::branching_tree<double> },
                 { "floating_hinge", &models::floating_hinge<double> },
                 { "mimic", [] { return mimic(false); } },
                 { "mimic_floating", [] { return mimic(true); } } }) {
            cases.push_back({ "tree_factor_" + name, [make = make] {
                                 test_tree_factor<double>(make());
                                 test_tree_factor<float>(make());
                             } });
        }
        // The recursive solver's ABA only (the direct one factors M without ABA's checks).
        cases.push_back({ "indefinite_inertia_throws", [] { test_indefinite_inertia_throws(); } });
        cases.push_back(
            { "proximal_tolerance_convergence", [] { test_proximal_tolerance_convergence(); } });
        cases.push_back(
            { "gravity_and_penalty_scalar", [] { test_gravity_and_penalty_scalar(); } });
        cases.push_back(
            { "nonidentity_baumgarte_turn", [] { test_nonidentity_baumgarte_turn(); } });
        return cases;
    }

} // namespace articulus_test::scalar_constrained
