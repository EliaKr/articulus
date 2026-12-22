#include <articulus/algorithm/energy_jvp.hpp>
#include <articulus/algorithm/energy_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>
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

        template <class T> constexpr T tight_tol()
        {
            return std::is_same_v<T, float> ? T(5e-4) : T(1e-10);
        }

        template <class T> T scaled_tol(T expected, T base = tight_tol<T>())
        {
            return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
        }

        template <class T>
        VectorT<T> gravity_of(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q)
        {
            VectorT<T> g(static_cast<std::size_t>(model.nv()));
            articulus::generalized_gravity(model, workspace, q.data(), g.data());
            return g;
        }

        template <class T>
        VectorT<T> mass_matrix(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q)
        {
            const std::size_t n = static_cast<std::size_t>(model.nv());
            VectorT<T> M(n * n);
            articulus::crba(model, workspace, q.data(), M.data());
            return M;
        }

    } // namespace

    // g(q) is RNEA and the nonlinear effects at rest, its JVP matches differences and its VJP is
    // the adjoint, with the primal.
    template <class T> void test_gravity(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 21);
        const VectorT<T> dq = random_vector<T>(n, 22);
        const VectorT<T> g_bar = random_vector<T>(n, 23);
        const VectorT<T> zero(n, T(0));
        const VectorT<T> g = gravity_of(model, workspace, q);
        VectorT<T> tau(n);
        articulus::rnea(model, workspace, q.data(), zero.data(), zero.data(), tau.data());
        expect_vectors_near(g, tau, tight, "g is RNEA at rest");
        articulus::nonlinear_effects(model, workspace, q.data(), zero.data(), tau.data());
        expect_vectors_near(g, tau, tight, "g is the nonlinear effects at v = 0");

        VectorT<T> y(n), dg(n), q_bar(n);
        articulus::generalized_gravity_jvp(
            model, workspace, q.data(), dq.data(), y.data(), dg.data());
        expect_vectors_near(y, g, tight, "JVP primal");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>&) {
                return gravity_of(model, workspace, at);
            },
            q, dq, { }, { }, dg, "g JVP");
        articulus::generalized_gravity_vjp(
            model, workspace, q.data(), g_bar.data(), y.data(), q_bar.data());
        expect_vectors_near(y, g, tight, "VJP primal");
        const T adjoint = dot(g_bar, dg);
        expect_near(dot(q_bar, dq), adjoint, scaled_tol(adjoint), "g VJP is the adjoint");
    }

    // V = -M g . c, with g(q) as its gradient, and T = 1/2 v^T M v with M v and a gradient in q
    // that matches differences at fixed v.
    template <class T> void test_energies(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 31);
        const VectorT<T> v = random_vector<T>(n, 32);
        const VectorT<T> dq = random_vector<T>(n, 33);

        articulus::Vec3<T> com;
        articulus::center_of_mass(model, workspace, q.data(), &com);
        VectorT<T> q_bar(n), v_bar(n);
        const T V = articulus::potential_energy(model, workspace, q.data(), q_bar.data());
        const T expected_V = -articulus::total_mass(model) * model.gravity().dot(com);
        expect_near(V, expected_V, scaled_tol(expected_V), "V = -M g . c");
        expect_near(articulus::potential_energy(model, workspace, q.data()), V, scaled_tol(V),
            "V without its gradient");
        expect_vectors_near(q_bar, gravity_of(model, workspace, q), tight, "dV/dq is g");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>&) {
                return VectorT<T> { articulus::potential_energy(model, workspace, at.data()) };
            },
            q, dq, { }, { }, VectorT<T> { dot(q_bar, dq) }, "V along dq");

        const VectorT<T> M = mass_matrix(model, workspace, q);
        VectorT<T> Mv(n, T(0));
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                Mv[row] += M[row * n + column] * v[column];
            }
        }
        const T T_energy = articulus::kinetic_energy(
            model, workspace, q.data(), v.data(), q_bar.data(), v_bar.data());
        const T expected_T = T(0.5) * dot(v, Mv);
        expect_near(T_energy, expected_T, scaled_tol(expected_T), "T = 1/2 v^T M v");
        expect_near(articulus::kinetic_energy(model, workspace, q.data(), v.data()), T_energy,
            scaled_tol(T_energy), "T without its gradients");
        expect_vectors_near(v_bar, Mv, tight, "dT/dv = M v");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return VectorT<T> { articulus::kinetic_energy(
                    model, workspace, at.data(), in[0].data()) };
            },
            q, dq, { v }, { VectorT<T>(n, T(0)) }, VectorT<T> { dot(q_bar, dq) },
            "T along dq at fixed v");
    }

    template <class T> void test_all(const Model<T>& model)
    {
        test_gravity(model);
        test_energies(model);
    }

    // Armature counts in T, as in M; damping and friction are zero at rest.
    template <class T> void test_joint_dynamics()
    {
        const Model<T> plain = models::branching_tree<T>();
        const std::size_t n = static_cast<std::size_t>(plain.nv());
        const VectorT<T> armature(n, T(0.3)), damping(n, T(0.7)), friction(n, T(0.2)),
            scale(n, T(0.1));
        test_all(
            plain.with_armature(armature).with_damping(damping).with_friction(friction, scale));
    }

    // T10: Free rigid body with anisotropic COM inertia diag(2,3,4), angular velocity (1,1,0),
    // zero linear velocity. Body-frame kinetic energy T = 1/2 v^T I v = 2.5 is completely
    // independent of pose q, so dT/dq == 0 identically (not -v x* (I v)).
    template <class T> void test_anisotropic_free_body_kinetic_gradient()
    {
        const T tight = tight_tol<T>();
        Model<T> model;
        model.add_root();
        articulus::Mat3<T> Ic = articulus::Mat3<T>::zero();
        Ic(0, 0) = T(2);
        Ic(1, 1) = T(3);
        Ic(2, 2) = T(4);
        model.add_body("free", 0, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T>::from_com(T(1), { T(0), T(0), T(0) }, Ic));
        Workspace<T> ws(model);
        const VectorT<T> q = random_configuration(model, 77);
        const VectorT<T> v = { T(1), T(1), T(0), T(0), T(0), T(0) };
        VectorT<T> q_bar(6), v_bar(6);
        const T T_energy
            = articulus::kinetic_energy(model, ws, q.data(), v.data(), q_bar.data(), v_bar.data());
        expect_near(T_energy, T(2.5), tight, "T10 kinetic energy T=2.5");
        expect_vectors_near(q_bar, VectorT<T>(6, T(0)), tight,
            "T10 free-body anisotropic dT/dq is identically zero");
        expect_vectors_near(
            v_bar, VectorT<T> { T(2), T(3), T(0), T(0), T(0), T(0) }, tight, "T10 dT/dv = I v");
    }

    // Empty model (0 bodies): potential_energy, kinetic_energy, and generalized_gravity must
    // succeed cleanly without dereferencing body 0.
    template <class T> void test_empty_model()
    {
        const T tight = tight_tol<T>();
        const Model<T> empty;
        Workspace<T> ws(empty);
        const T V = articulus::potential_energy(empty, ws, static_cast<const T*>(nullptr));
        expect_near(V, T(0), tight, "empty model potential_energy is 0");
        const T T_energy = articulus::kinetic_energy(
            empty, ws, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr));
        expect_near(T_energy, T(0), tight, "empty model kinetic_energy is 0");
        articulus::generalized_gravity(
            empty, ws, static_cast<const T*>(nullptr), static_cast<T*>(nullptr));
    }

    template <class T> void append_cases(TestCases& result, const std::string& suffix)
    {
        result.push_back(
            { "branching_tree" + suffix, [] { test_all(models::branching_tree<T>()); } });
        result.push_back({ "massive_root" + suffix,
            [] { test_all(models::with_massive_root(models::branching_tree<T>())); } });
        result.push_back(
            { "floating_hinge" + suffix, [] { test_all(models::floating_hinge<T>()); } });
        result.push_back(
            { "ball_free_chain" + suffix, [] { test_all(models::hinge_ball_free_chain<T>()); } });
        result.push_back(
            { "mixed_joints" + suffix, [] { test_all(make_mixed_joint_model<T>()); } });
        result.push_back({ "mimic" + suffix, [] { test_all(simd_mimic::make_model<T>()); } });
        result.push_back(
            { "mimic_floating" + suffix, [] { test_all(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "tilted_gravity" + suffix, [] {
                              test_all(models::hinge_ball_free_chain<T>().with_gravity(
                                  { T(1.2), T(-0.4), T(-9.1) }));
                          } });
        result.push_back({ "joint_dynamics" + suffix, [] { test_joint_dynamics<T>(); } });
        result.push_back({ "anisotropic_free_body_kinetic_gradient" + suffix,
            [] { test_anisotropic_free_body_kinetic_gradient<T>(); } });
        result.push_back({ "empty_model" + suffix, [] { test_empty_model<T>(); } });
    }

    TestCases cases()
    {
        TestCases result;
        append_cases<double>(result, "");
        append_cases<float>(result, "<float>");
        return result;
    }

} // namespace articulus_test::scalar_energy
