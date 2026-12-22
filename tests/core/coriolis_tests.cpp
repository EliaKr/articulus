#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/detail/core/dense_derivatives.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/manifold/se3.hpp>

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

namespace articulus_test::scalar_coriolis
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
        VectorT<T> nonlinear(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q,
            const VectorT<T>& v)
        {
            VectorT<T> h(static_cast<std::size_t>(model.nv()));
            articulus::nonlinear_effects(model, workspace, q.data(), v.data(), h.data());
            return h;
        }

        template <class T>
        VectorT<T> matrix_of(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q,
            const VectorT<T>& v)
        {
            const std::size_t n = static_cast<std::size_t>(model.nv());
            articulus::DerivativeWorkspace<T> derivatives(model);
            VectorT<T> C(n * n);
            articulus::coriolis_matrix(model, workspace, derivatives, q.data(), v.data(), C.data());
            return C;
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

    // nonlinear_effects is RNEA at a = 0, joint dynamics and external forces included, and
    // C v + g on a model that has neither.
    template <class T> void test_nonlinear_effects(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 3);
        const VectorT<T> v = random_vector<T>(n, 4);
        const VectorT<T> zero(n, T(0));
        VectorT<T> tau(n);
        articulus::rnea(model, workspace, q.data(), v.data(), zero.data(), tau.data());
        expect_vectors_near(nonlinear(model, workspace, q, v), tau, tight, "RNEA at a = 0");

        std::vector<articulus::SpatialForce<T>> forces(
            static_cast<std::size_t>(model.num_bodies()));
        forces.back() = { { T(0.2), T(-0.1), T(0.3) }, { T(1), T(-2), T(0.5) } };
        VectorT<T> h(n);
        articulus::rnea(
            model, workspace, q.data(), v.data(), zero.data(), forces.data(), tau.data());
        articulus::nonlinear_effects(model, workspace, q.data(), v.data(), forces.data(), h.data());
        expect_vectors_near(h, tau, tight, "RNEA at a = 0 with external forces");

        const VectorT<T> dq = random_vector<T>(n, 5);
        const VectorT<T> dv = random_vector<T>(n, 6);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        VectorT<T> dh(n), dtau(n);
        articulus::nonlinear_effects_jvp(
            model, workspace, jvp, q.data(), v.data(), dq.data(), dv.data(), h.data(), dh.data());
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), zero.data(), dq.data(),
            dv.data(), zero.data(), tau.data(), dtau.data());
        expect_vectors_near(dh, dtau, tight, "the tangent is RNEA's at a = 0");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return nonlinear(model, workspace, at, in[0]);
            },
            q, dq, { v }, { dv }, dh, "nonlinear_effects JVP");

        const VectorT<T> bar = random_vector<T>(n, 7);
        VectorT<T> q_bar(n), v_bar(n);
        articulus::nonlinear_effects_vjp(model, workspace, vjp, q.data(), v.data(), bar.data(),
            h.data(), q_bar.data(), v_bar.data());
        expect_vectors_near(h, tau = nonlinear(model, workspace, q, v), tight, "VJP primal");
        const T adjoint = dot(bar, dh);
        expect_near(
            dot(q_bar, dq) + dot(v_bar, dv), adjoint, scaled_tol(adjoint), "nonlinear_effects VJP");
    }

    // The defining identities of the factorization, with dM/dt from differences.
    template <class T> void test_matrix_identities(const Model<T>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 13);
        const VectorT<T> v = random_vector<T>(n, 14);
        const VectorT<T> zero(n, T(0));
        const VectorT<T> C = matrix_of(model, workspace, q, v);

        VectorT<T> Cv(n, T(0));
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                Cv[row] += C[row * n + column] * v[column];
            }
        }
        const VectorT<T> gravity = nonlinear(model, workspace, q, zero);
        const VectorT<T> h = nonlinear(model, workspace, q, v);
        for (std::size_t i = 0; i < n; ++i) {
            expect_near(
                Cv[i] + gravity[i], h[i], scaled_tol(h[i]), "C v + g is the nonlinear effects");
        }

        const T step = std::is_same_v<T, float> ? T(2e-3) : T(1e-6);
        const T skew_tol = std::is_same_v<T, float> ? T(5e-2) : T(2e-6);
        VectorT<T> moved(q.size()), direction(n);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = step * v[i];
        }
        articulus::integrate(model, q.data(), direction.data(), T(1), moved.data());
        const VectorT<T> plus = mass_matrix(model, workspace, moved);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = -step * v[i];
        }
        articulus::integrate(model, q.data(), direction.data(), T(1), moved.data());
        const VectorT<T> minus = mass_matrix(model, workspace, moved);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                const std::size_t entry = row * n + column;
                const std::size_t mirror = column * n + row;
                const T upper = (plus[entry] - minus[entry]) / (T(2) * step) - T(2) * C[entry];
                const T lower = (plus[mirror] - minus[mirror]) / (T(2) * step) - T(2) * C[mirror];
                const T limit = std::is_same_v<T, float>
                    ? skew_tol * std::max({ T(1), std::abs(upper), std::abs(lower) })
                    : skew_tol;
                expect_near(upper + lower, T(0), limit, "dM/dt - 2C is skew-symmetric");
            }
        }
    }

    // The products against the dense matrix, which they do not use.
    template <class T> void test_products(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 23);
        const VectorT<T> v = random_vector<T>(n, 24);
        const VectorT<T> x = random_vector<T>(n, 25);
        const VectorT<T> C = matrix_of(model, workspace, q, v);
        VectorT<T> y(n), expected(n, T(0)), expected_transpose(n, T(0));
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                expected[row] += C[row * n + column] * x[column];
                expected_transpose[column] += C[row * n + column] * x[row];
            }
        }
        articulus::coriolis_matvec(model, workspace, q.data(), v.data(), x.data(), y.data());
        expect_vectors_near(y, expected, tight, "C x");
        articulus::coriolis_transpose_matvec(
            model, workspace, q.data(), v.data(), x.data(), y.data());
        expect_vectors_near(y, expected_transpose, tight, "C^T x");
    }

    // Each JVP against differences and each VJP as its adjoint, in q, v and x.
    template <class T> void test_derivatives(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        const VectorT<T> q = random_configuration(model, 33);
        const VectorT<T> v = random_vector<T>(n, 34);
        const VectorT<T> x = random_vector<T>(n, 35);
        const VectorT<T> dq = random_vector<T>(n, 36);
        const VectorT<T> dv = random_vector<T>(n, 37);
        const VectorT<T> dx = random_vector<T>(n, 38);
        const VectorT<T> bar = random_vector<T>(n, 39);
        VectorT<T> y(n), dy(n), plain(n), q_bar(n), v_bar(n), x_bar(n);

        articulus::coriolis_matvec_jvp(model, workspace, jvp, q.data(), v.data(), x.data(),
            dq.data(), dv.data(), dx.data(), y.data(), dy.data());
        articulus::coriolis_matvec(model, workspace, q.data(), v.data(), x.data(), plain.data());
        expect_vectors_near(y, plain, tight, "C x JVP primal");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                VectorT<T> out(n);
                articulus::coriolis_matvec(
                    model, workspace, at.data(), in[0].data(), in[1].data(), out.data());
                return out;
            },
            q, dq, { v, x }, { dv, dx }, dy, "C x JVP");
        articulus::coriolis_matvec_vjp(model, workspace, vjp, q.data(), v.data(), x.data(),
            bar.data(), y.data(), q_bar.data(), v_bar.data(), x_bar.data());
        expect_vectors_near(y, plain, tight, "C x VJP primal");
        const T adj1 = dot(bar, dy);
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(x_bar, dx), adj1, scaled_tol(adj1),
            "C x VJP is the adjoint");
        articulus::coriolis_transpose_matvec(
            model, workspace, q.data(), v.data(), bar.data(), plain.data());
        expect_vectors_near(x_bar, plain, tight, "x_bar is C^T y_bar");

        articulus::coriolis_transpose_matvec_jvp(model, workspace, jvp, q.data(), v.data(),
            x.data(), dq.data(), dv.data(), dx.data(), y.data(), dy.data());
        articulus::coriolis_transpose_matvec(
            model, workspace, q.data(), v.data(), x.data(), plain.data());
        expect_vectors_near(y, plain, tight, "C^T x JVP primal");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                VectorT<T> out(n);
                articulus::coriolis_transpose_matvec(
                    model, workspace, at.data(), in[0].data(), in[1].data(), out.data());
                return out;
            },
            q, dq, { v, x }, { dv, dx }, dy, "C^T x JVP");
        articulus::coriolis_transpose_matvec_vjp(model, workspace, vjp, q.data(), v.data(),
            x.data(), bar.data(), y.data(), q_bar.data(), v_bar.data(), x_bar.data());
        expect_vectors_near(y, plain, tight, "C^T x VJP primal");
        const T adj2 = dot(bar, dy);
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(x_bar, dx), adj2, scaled_tol(adj2),
            "C^T x VJP is the adjoint");
    }

    namespace
    {

        using Matrix6 = articulus::SpatialMatrix6<double>;
        using Motion = articulus::SpatialMotion<double>;
        using Force = articulus::SpatialForce<double>;

        Matrix6 random_matrix6(unsigned seed)
        {
            const Vector values = random_vector(36, seed);
            Matrix6 result;
            for (int i = 0; i < 36; ++i) {
                result.v[i] = values[static_cast<std::size_t>(i)];
            }
            return result;
        }

        Motion random_motion(unsigned seed)
        {
            const Vector values = random_vector(6, seed);
            return { { values[0], values[1], values[2] }, { values[3], values[4], values[5] } };
        }

        double inner(const Matrix6& a, const Matrix6& b)
        {
            double sum = 0.0;
            for (int i = 0; i < 36; ++i) {
                sum += a.v[i] * b.v[i];
            }
            return sum;
        }

        Matrix6 transposed(const Matrix6& matrix)
        {
            Matrix6 result;
            for (int row = 0; row < 6; ++row) {
                for (int column = 0; column < 6; ++column) {
                    result(row, column) = matrix(column, row);
                }
            }
            return result;
        }

        // A body's pose turned by Exp(epsilon w), the world twist w at the origin.
        articulus::SpatialTransform<double> turned(
            const articulus::SE3<double>& pose, const Motion& w, double epsilon)
        {
            const auto step = articulus::SE3<double>::exp(
                articulus::Twist6<double> { w.angular * epsilon, w.linear * epsilon });
            return articulus::SpatialTransform<double>::from_pose(step * pose);
        }

        void expect_matrices_near(
            const Matrix6& actual, const Matrix6& expected, double tolerance, const char* label)
        {
            for (int i = 0; i < 36; ++i) {
                expect_near(actual.v[i], expected.v[i], tolerance, label);
            }
        }

    } // namespace

    // The pieces the dense derivatives are built from, each against its definition: the tangent
    // of a world quantity turned with its body against differences of Exp, its dual as the
    // adjoint, B(v, I) through B + B^T = dI/dt and B v = v x* (I v), and the cotangent of B as the
    // adjoint of its (bilinear) tangent.
    void test_dense_building_blocks()
    {
        namespace core = articulus::detail::algorithm_core;
        articulus::Mat3<double> rotational = articulus::Mat3<double>::identity() * 0.04;
        rotational(0, 1) = rotational(1, 0) = 0.01;
        rotational(0, 2) = rotational(2, 0) = 0.002;
        rotational(1, 2) = rotational(2, 1) = -0.003;
        const auto body = articulus::SpatialInertia<double>::from_com(
            1.3, articulus::Vec3<double> { 0.1, -0.2, 0.05 }, rotational);
        const articulus::SE3<double> pose { articulus::SO3<double>::exp({ 0.4, -0.3, 0.9 }),
            { 0.3, 0.1, -0.4 } };
        const Motion w = random_motion(51);
        const Motion s = random_motion(52);
        const Matrix6 local = Matrix6::from_inertia(body);
        const Matrix6 inertia = local.transform_symmetric_to_parent(
            articulus::SpatialTransform<double>::from_pose(pose));
        const double step = 1e-6;

        Matrix6 difference;
        const Matrix6 plus = local.transform_symmetric_to_parent(turned(pose, w, step));
        const Matrix6 minus = local.transform_symmetric_to_parent(turned(pose, w, -step));
        for (int i = 0; i < 36; ++i) {
            difference.v[i] = (plus.v[i] - minus.v[i]) / (2 * step);
        }
        expect_matrices_near(core::rigid_tangent(inertia, w), difference, 1e-7,
            "dI = w x* I - I (w x) for a turned body");
        const auto local_s = articulus::SpatialTransform<double>::from_pose(pose).apply_motion(s);
        const Motion s_plus = turned(pose, w, step).apply_motion_to_parent(local_s);
        const Motion s_minus = turned(pose, w, -step).apply_motion_to_parent(local_s);
        const Motion ds = articulus::cross_motion(w, s);
        for (int i = 0; i < 6; ++i) {
            expect_near(core::spatial_entry(ds, i),
                (core::spatial_entry(s_plus, i) - core::spatial_entry(s_minus, i)) / (2 * step),
                1e-7, "ds = w x s for a turned column");
        }

        const Matrix6 adjoint = random_matrix6(54);
        const Matrix6 general = random_matrix6(55);
        for (const Matrix6* matrix : { &inertia, &general }) {
            expect_near(inner(adjoint, core::rigid_tangent(*matrix, w)),
                core::motion_force_dot(w, core::rigid_cotangent(adjoint, *matrix)), 1e-12,
                "rho is the adjoint of the rigid tangent");
        }

        const Motion v = random_motion(56);
        const Matrix6 B = transposed(core::coriolis_body_matrix_transposed(v, inertia));
        expect_matrices_near(
            B + transposed(B), core::rigid_tangent(inertia, v), 1e-12, "B + B^T is dI/dt");
        const Force Bv = B.mul(v);
        const Force momentum_turned = articulus::cross_force(v, inertia.mul(v));
        for (int i = 0; i < 6; ++i) {
            expect_near(core::spatial_entry(Bv, i), core::spatial_entry(momentum_turned, i), 1e-12,
                "B v is v x* (I v)");
        }

        const Motion dv = random_motion(57);
        const Matrix6 dI = random_matrix6(58);
        const Matrix6 dB = transposed(core::coriolis_body_matrix_transposed(dv, inertia)
            + core::coriolis_body_matrix_transposed(v, dI));
        Force v_bar { };
        Matrix6 I_bar { };
        core::coriolis_body_cotangent(adjoint, v, inertia, v_bar, I_bar);
        expect_near(core::motion_force_dot(dv, v_bar) + inner(I_bar, dI), inner(adjoint, dB), 1e-12,
            "the cotangent of B is the adjoint of its tangent");
    }

    // The dense JVP and VJP of C, column by column against those of C x at x = e_k.
    template <class T> void test_dense_derivatives(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        const VectorT<T> q = random_configuration(model, 41);
        const VectorT<T> v = random_vector<T>(n, 42);
        const VectorT<T> dq = random_vector<T>(n, 43);
        const VectorT<T> dv = random_vector<T>(n, 44);
        const VectorT<T> C_bar = random_vector<T>(n * n, 45);
        const VectorT<T> zero(n, T(0));

        VectorT<T> C(n * n), dC(n * n);
        articulus::coriolis_matrix_jvp(model, workspace, derivatives, q.data(), v.data(), dq.data(),
            dv.data(), C.data(), dC.data());
        expect_vectors_near(C, matrix_of(model, workspace, q, v), tight, "dense JVP primal");
        VectorT<T> q_bar(n), v_bar(n);
        articulus::coriolis_matrix_vjp(model, workspace, derivatives, q.data(), v.data(),
            C_bar.data(), q_bar.data(), v_bar.data());

        VectorT<T> expected_dC(n * n), expected_q_bar(n, T(0)), expected_v_bar(n, T(0));
        VectorT<T> unit(n, T(0)), y(n), dy(n), column_bar(n), part_q(n), part_v(n), part_x(n);
        for (std::size_t k = 0; k < n; ++k) {
            unit.assign(n, T(0));
            unit[k] = T(1);
            articulus::coriolis_matvec_jvp(model, workspace, jvp, q.data(), v.data(), unit.data(),
                dq.data(), dv.data(), zero.data(), y.data(), dy.data());
            for (std::size_t row = 0; row < n; ++row) {
                expected_dC[row * n + k] = dy[row];
                column_bar[row] = C_bar[row * n + k];
            }
            articulus::coriolis_matvec_vjp(model, workspace, vjp, q.data(), v.data(), unit.data(),
                column_bar.data(), y.data(), part_q.data(), part_v.data(), part_x.data());
            for (std::size_t i = 0; i < n; ++i) {
                expected_q_bar[i] += part_q[i];
                expected_v_bar[i] += part_v[i];
            }
        }
        expect_vectors_near(dC, expected_dC, tight, "dense JVP against the columns");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return matrix_of(model, workspace, at, in[0]);
            },
            q, dq, { v }, { dv }, dC, "dense JVP against differences");
        expect_vectors_near(q_bar, expected_q_bar, tight, "dense VJP q_bar against the columns");
        expect_vectors_near(v_bar, expected_v_bar, tight, "dense VJP v_bar against the columns");
        const T adj = dot(C_bar, dC);
        expect_near(dot(q_bar, dq) + dot(v_bar, dv), adj, scaled_tol(adj),
            "dense VJP is the adjoint of the dense JVP");
    }

    template <class T> void test_all(const Model<T>& model)
    {
        test_matrix_identities(model);
        test_products(model);
        test_derivatives(model);
        test_dense_derivatives(model);
        test_nonlinear_effects(model);
    }

    // Armature, damping and friction change M and h, but not C.
    template <class T> void test_joint_dynamics()
    {
        const T tight = tight_tol<T>();
        const Model<T> plain = models::branching_tree<T>();
        const std::size_t n = static_cast<std::size_t>(plain.nv());
        const VectorT<T> armature(n, T(0.3)), damping(n, T(0.7)), friction(n, T(0.2)),
            scale(n, T(0.1));
        const Model<T> model
            = plain.with_armature(armature).with_damping(damping).with_friction(friction, scale);
        Workspace<T> workspace(model), plain_workspace(plain);
        const VectorT<T> q = random_configuration(model, 43);
        const VectorT<T> v = random_vector<T>(n, 44);
        expect_vectors_near(matrix_of(model, workspace, q, v),
            matrix_of(plain, plain_workspace, q, v), tight, "C has no joint dynamics");
        test_matrix_identities(plain);
        test_nonlinear_effects(model);
        test_products(model);
        test_derivatives(model);
    }

#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
    void test_validation()
    {
        const Model<double> model = models::branching_tree<double>();
        Workspace<double> workspace(model);
        const Vector q = random_configuration(model, 53);
        const Vector v(static_cast<std::size_t>(model.nv()));
        Vector y(v.size());
        const double* none = nullptr;
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::coriolis_matvec(model, workspace, none, v.data(), v.data(), y.data());
            },
            "must not be null", "null q");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::coriolis_matvec(model, workspace, q.data(), v.data(), none, y.data());
            },
            "must not be null", "null x");
        expect_throws_with<std::invalid_argument>(
            [&] {
                articulus::nonlinear_effects(
                    model, workspace, q.data(), v.data(), static_cast<double*>(nullptr));
            },
            "must not be null", "null output");
    }
#endif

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
        result.push_back({ "joint_dynamics" + suffix, [] { test_joint_dynamics<T>(); } });
    }

    TestCases cases()
    {
        TestCases result;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        result.push_back({ "validation", [] { test_validation(); } });
#endif
        append_cases<double>(result, "");
        append_cases<float>(result, "<float>");
        result.push_back({ "dense_building_blocks", [] { test_dense_building_blocks(); } });
        return result;
    }

} // namespace articulus_test::scalar_coriolis
