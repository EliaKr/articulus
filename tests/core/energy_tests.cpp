#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/articulus.hpp>

#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/dynamics_product_checks.hpp"
#include "../support/mixed_joint_model.hpp"
#include "../support/models.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_energy
{

    using articulus::Model;
    using articulus::Workspace;
    using namespace dynamics_products;

    namespace
    {

        constexpr double tight = 1e-10;

        Vector gravity_of(const Model<double>& model, Workspace<double>& workspace, const Vector& q)
        {
            Vector g(static_cast<std::size_t>(model.nv()));
            articulus::generalized_gravity(model, workspace, q.data(), g.data());
            return g;
        }

        Vector mass_matrix(
            const Model<double>& model, Workspace<double>& workspace, const Vector& q)
        {
            const std::size_t n = static_cast<std::size_t>(model.nv());
            Vector M(n * n);
            articulus::crba(model, workspace, q.data(), M.data());
            return M;
        }

    } // namespace

    // g(q) is RNEA and the nonlinear effects at rest, its JVP matches differences and its VJP is
    // the adjoint, with the primal.
    void test_gravity(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        const Vector q = random_configuration(model, 21);
        const Vector dq = random_vector(n, 22);
        const Vector g_bar = random_vector(n, 23);
        const Vector zero(n, 0.0);
        const Vector g = gravity_of(model, workspace, q);
        Vector tau(n);
        articulus::rnea(model, workspace, q.data(), zero.data(), zero.data(), tau.data());
        expect_vectors_near(g, tau, tight, "g is RNEA at rest");
        articulus::nonlinear_effects(model, workspace, q.data(), zero.data(), tau.data());
        expect_vectors_near(g, tau, tight, "g is the nonlinear effects at v = 0");

        Vector y(n), dg(n), q_bar(n);
        articulus::generalized_gravity_jvp(
            model, workspace, q.data(), dq.data(), y.data(), dg.data());
        expect_vectors_near(y, g, tight, "JVP primal");
        expect_tangent_matches_differences(
            model,
            [&](const Vector& at, const std::vector<Vector>&) {
                return gravity_of(model, workspace, at);
            },
            q, dq, { }, { }, dg, "g JVP");
        articulus::generalized_gravity_vjp(
            model, workspace, q.data(), g_bar.data(), y.data(), q_bar.data());
        expect_vectors_near(y, g, tight, "VJP primal");
        expect_near(dot(q_bar, dq), dot(g_bar, dg), tight, "g VJP is the adjoint");
    }

    // V = -M g . c, with g(q) as its gradient, and T = 1/2 v^T M v with M v and a gradient in q
    // that matches differences at fixed v.
    void test_energies(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        const Vector q = random_configuration(model, 31);
        const Vector v = random_vector(n, 32);
        const Vector dq = random_vector(n, 33);

        articulus::Vec3<double> com;
        articulus::center_of_mass(model, workspace, q.data(), &com);
        Vector q_bar(n), v_bar(n);
        const double V = articulus::potential_energy(model, workspace, q.data(), q_bar.data());
        expect_near(
            V, -articulus::total_mass(model) * model.gravity().dot(com), tight, "V = -M g . c");
        expect_near(articulus::potential_energy(model, workspace, q.data()), V, tight,
            "V without its gradient");
        expect_vectors_near(q_bar, gravity_of(model, workspace, q), tight, "dV/dq is g");
        expect_tangent_matches_differences(
            model,
            [&](const Vector& at, const std::vector<Vector>&) {
                return Vector { articulus::potential_energy(model, workspace, at.data()) };
            },
            q, dq, { }, { }, Vector { dot(q_bar, dq) }, "V along dq");

        const Vector M = mass_matrix(model, workspace, q);
        Vector Mv(n, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                Mv[row] += M[row * n + column] * v[column];
            }
        }
        const double T = articulus::kinetic_energy(
            model, workspace, q.data(), v.data(), q_bar.data(), v_bar.data());
        expect_near(T, 0.5 * dot(v, Mv), tight, "T = 1/2 v^T M v");
        expect_near(articulus::kinetic_energy(model, workspace, q.data(), v.data()), T, tight,
            "T without its gradients");
        expect_vectors_near(v_bar, Mv, tight, "dT/dv = M v");
        expect_tangent_matches_differences(
            model,
            [&](const Vector& at, const std::vector<Vector>& in) {
                return Vector { articulus::kinetic_energy(
                    model, workspace, at.data(), in[0].data()) };
            },
            q, dq, { v }, { Vector(n, 0.0) }, Vector { dot(q_bar, dq) }, "T along dq at fixed v");
    }

    void test_all(const Model<double>& model)
    {
        test_gravity(model);
        test_energies(model);
    }

    // Armature counts in T, as in M; damping and friction are zero at rest.
    void test_joint_dynamics()
    {
        const Model<double> plain = models::branching_tree<double>();
        const std::size_t n = static_cast<std::size_t>(plain.nv());
        const Vector armature(n, 0.3), damping(n, 0.7), friction(n, 0.2), scale(n, 0.1);
        test_all(
            plain.with_armature(armature).with_damping(damping).with_friction(friction, scale));
    }

    // T10: Free rigid body with anisotropic COM inertia diag(2,3,4), angular velocity (1,1,0),
    // zero linear velocity. Body-frame kinetic energy T = 1/2 v^T I v = 2.5 is completely
    // independent of pose q, so dT/dq == 0 identically (not -v x* (I v)).
    void test_anisotropic_free_body_kinetic_gradient()
    {
        Model<double> model;
        model.add_root();
        articulus::Mat3<double> Ic = articulus::Mat3<double>::zero();
        Ic(0, 0) = 2.0;
        Ic(1, 1) = 3.0;
        Ic(2, 2) = 4.0;
        model.add_body("free", 0, articulus::JointModel<double>::se3(),
            articulus::SE3<double>::identity(),
            articulus::SpatialInertia<double>::from_com(1.0, { 0.0, 0.0, 0.0 }, Ic));
        Workspace<double> ws(model);
        const Vector q = random_configuration(model, 77);
        const Vector v = { 1.0, 1.0, 0.0, 0.0, 0.0, 0.0 };
        Vector q_bar(6), v_bar(6);
        const double T
            = articulus::kinetic_energy(model, ws, q.data(), v.data(), q_bar.data(), v_bar.data());
        expect_near(T, 2.5, tight, "T10 kinetic energy T=2.5");
        expect_vectors_near(
            q_bar, Vector(6, 0.0), tight, "T10 free-body anisotropic dT/dq is identically zero");
        expect_vectors_near(
            v_bar, Vector { 2.0, 3.0, 0.0, 0.0, 0.0, 0.0 }, tight, "T10 dT/dv = I v");
    }

    // Empty model (0 bodies): potential_energy, kinetic_energy, and generalized_gravity must
    // succeed cleanly without dereferencing body 0.
    void test_empty_model()
    {
        const Model<double> empty;
        Workspace<double> ws(empty);
        const double V
            = articulus::potential_energy(empty, ws, static_cast<const double*>(nullptr));
        expect_near(V, 0.0, tight, "empty model potential_energy is 0");
        const double T = articulus::kinetic_energy(
            empty, ws, static_cast<const double*>(nullptr), static_cast<const double*>(nullptr));
        expect_near(T, 0.0, tight, "empty model kinetic_energy is 0");
        articulus::generalized_gravity(
            empty, ws, static_cast<const double*>(nullptr), static_cast<double*>(nullptr));
    }

    TestCases cases()
    {
        return {
            { "branching_tree", [] { test_all(models::branching_tree<double>()); } },
            { "massive_root",
                [] { test_all(models::with_massive_root(models::branching_tree<double>())); } },
            { "floating_hinge", [] { test_all(models::floating_hinge<double>()); } },
            { "ball_free_chain", [] { test_all(models::hinge_ball_free_chain<double>()); } },
            { "mixed_joints", [] { test_all(make_mixed_joint_model<double>()); } },
            { "mimic", [] { test_all(simd_mimic::make_model<double>()); } },
            { "mimic_floating", [] { test_all(simd_mimic::make_model<double>(true)); } },
            { "tilted_gravity",
                [] {
                    test_all(
                        models::hinge_ball_free_chain<double>().with_gravity({ 1.2, -0.4, -9.1 }));
                } },
            { "joint_dynamics", [] { test_joint_dynamics(); } },
            { "anisotropic_free_body_kinetic_gradient",
                [] { test_anisotropic_free_body_kinetic_gradient(); } },
            { "empty_model", [] { test_empty_model(); } },
        };
    }

} // namespace articulus_test::scalar_energy
