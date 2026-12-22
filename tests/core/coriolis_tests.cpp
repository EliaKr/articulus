#include <articulus/algorithm/coriolis_jvp.hpp>
#include <articulus/algorithm/coriolis_vjp.hpp>
#include <articulus/algorithm/detail/core/dense_derivatives.hpp>
#include <articulus/algorithm/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/articulus.hpp>
#include <articulus/manifold/se3.hpp>

#include <string>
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

        constexpr double tight = 1e-10;

        Vector nonlinear(const Model<double>& model, Workspace<double>& workspace, const Vector& q,
            const Vector& v)
        {
            Vector h(static_cast<std::size_t>(model.nv()));
            articulus::nonlinear_effects(model, workspace, q.data(), v.data(), h.data());
            return h;
        }

        Vector matrix_of(const Model<double>& model, Workspace<double>& workspace, const Vector& q,
            const Vector& v)
        {
            const std::size_t n = static_cast<std::size_t>(model.nv());
            articulus::DerivativeWorkspace<double> derivatives(model);
            Vector C(n * n);
            articulus::coriolis_matrix(model, workspace, derivatives, q.data(), v.data(), C.data());
            return C;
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

    // nonlinear_effects is RNEA at a = 0, joint dynamics and external forces included, and
    // C v + g on a model that has neither.
    void test_nonlinear_effects(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        const Vector q = random_configuration(model, 3);
        const Vector v = random_vector(n, 4);
        const Vector zero(n, 0.0);
        Vector tau(n);
        articulus::rnea(model, workspace, q.data(), v.data(), zero.data(), tau.data());
        expect_vectors_near(nonlinear(model, workspace, q, v), tau, tight, "RNEA at a = 0");

        std::vector<articulus::SpatialForce<double>> forces(
            static_cast<std::size_t>(model.num_bodies()));
        forces.back() = { { 0.2, -0.1, 0.3 }, { 1.0, -2.0, 0.5 } };
        Vector h(n);
        articulus::rnea(
            model, workspace, q.data(), v.data(), zero.data(), forces.data(), tau.data());
        articulus::nonlinear_effects(model, workspace, q.data(), v.data(), forces.data(), h.data());
        expect_vectors_near(h, tau, tight, "RNEA at a = 0 with external forces");

        const Vector dq = random_vector(n, 5);
        const Vector dv = random_vector(n, 6);
        articulus::JvpWorkspace<double> jvp(model);
        articulus::VjpWorkspace<double> vjp(model);
        Vector dh(n), dtau(n);
        articulus::nonlinear_effects_jvp(
            model, workspace, jvp, q.data(), v.data(), dq.data(), dv.data(), h.data(), dh.data());
        articulus::rnea_jvp(model, workspace, jvp, q.data(), v.data(), zero.data(), dq.data(),
            dv.data(), zero.data(), tau.data(), dtau.data());
        expect_vectors_near(dh, dtau, tight, "the tangent is RNEA's at a = 0");
        expect_tangent_matches_differences(
            model,
            [&](const Vector& at, const std::vector<Vector>& in) {
                return nonlinear(model, workspace, at, in[0]);
            },
            q, dq, { v }, { dv }, dh, "nonlinear_effects JVP");

        const Vector bar = random_vector(n, 7);
        Vector q_bar(n), v_bar(n);
        articulus::nonlinear_effects_vjp(model, workspace, vjp, q.data(), v.data(), bar.data(),
            h.data(), q_bar.data(), v_bar.data());
        expect_vectors_near(h, tau = nonlinear(model, workspace, q, v), tight, "VJP primal");
        expect_near(dot(q_bar, dq) + dot(v_bar, dv), dot(bar, dh), tight, "nonlinear_effects VJP");
    }

    // The defining identities of the factorization, with dM/dt from differences.
    void test_matrix_identities(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        const Vector q = random_configuration(model, 13);
        const Vector v = random_vector(n, 14);
        const Vector zero(n, 0.0);
        const Vector C = matrix_of(model, workspace, q, v);

        Vector Cv(n, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                Cv[row] += C[row * n + column] * v[column];
            }
        }
        const Vector gravity = nonlinear(model, workspace, q, zero);
        const Vector h = nonlinear(model, workspace, q, v);
        for (std::size_t i = 0; i < n; ++i) {
            expect_near(Cv[i] + gravity[i], h[i], tight, "C v + g is the nonlinear effects");
        }

        const double step = 1e-6;
        Vector moved(q.size()), direction(n);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = step * v[i];
        }
        articulus::integrate(model, q.data(), direction.data(), 1.0, moved.data());
        const Vector plus = mass_matrix(model, workspace, moved);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = -step * v[i];
        }
        articulus::integrate(model, q.data(), direction.data(), 1.0, moved.data());
        const Vector minus = mass_matrix(model, workspace, moved);
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = 0; column < n; ++column) {
                const std::size_t entry = row * n + column;
                const std::size_t mirror = column * n + row;
                const double upper = (plus[entry] - minus[entry]) / (2.0 * step) - 2.0 * C[entry];
                const double lower
                    = (plus[mirror] - minus[mirror]) / (2.0 * step) - 2.0 * C[mirror];
                expect_near(upper + lower, 0.0, 2e-6, "dM/dt - 2C is skew-symmetric");
            }
        }
    }

    // The products against the dense matrix, which they do not use.
    void test_products(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        const Vector q = random_configuration(model, 23);
        const Vector v = random_vector(n, 24);
        const Vector x = random_vector(n, 25);
        const Vector C = matrix_of(model, workspace, q, v);
        Vector y(n), expected(n, 0.0), expected_transpose(n, 0.0);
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
    void test_derivatives(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        articulus::JvpWorkspace<double> jvp(model);
        articulus::VjpWorkspace<double> vjp(model);
        const Vector q = random_configuration(model, 33);
        const Vector v = random_vector(n, 34);
        const Vector x = random_vector(n, 35);
        const Vector dq = random_vector(n, 36);
        const Vector dv = random_vector(n, 37);
        const Vector dx = random_vector(n, 38);
        const Vector bar = random_vector(n, 39);
        Vector y(n), dy(n), plain(n), q_bar(n), v_bar(n), x_bar(n);

        articulus::coriolis_matvec_jvp(model, workspace, jvp, q.data(), v.data(), x.data(),
            dq.data(), dv.data(), dx.data(), y.data(), dy.data());
        articulus::coriolis_matvec(model, workspace, q.data(), v.data(), x.data(), plain.data());
        expect_vectors_near(y, plain, tight, "C x JVP primal");
        expect_tangent_matches_differences(
            model,
            [&](const Vector& at, const std::vector<Vector>& in) {
                Vector out(n);
                articulus::coriolis_matvec(
                    model, workspace, at.data(), in[0].data(), in[1].data(), out.data());
                return out;
            },
            q, dq, { v, x }, { dv, dx }, dy, "C x JVP");
        articulus::coriolis_matvec_vjp(model, workspace, vjp, q.data(), v.data(), x.data(),
            bar.data(), y.data(), q_bar.data(), v_bar.data(), x_bar.data());
        expect_vectors_near(y, plain, tight, "C x VJP primal");
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(x_bar, dx), dot(bar, dy), tight,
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
            [&](const Vector& at, const std::vector<Vector>& in) {
                Vector out(n);
                articulus::coriolis_transpose_matvec(
                    model, workspace, at.data(), in[0].data(), in[1].data(), out.data());
                return out;
            },
            q, dq, { v, x }, { dv, dx }, dy, "C^T x JVP");
        articulus::coriolis_transpose_matvec_vjp(model, workspace, vjp, q.data(), v.data(),
            x.data(), bar.data(), y.data(), q_bar.data(), v_bar.data(), x_bar.data());
        expect_vectors_near(y, plain, tight, "C^T x VJP primal");
        expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(x_bar, dx), dot(bar, dy), tight,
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
    void test_dense_derivatives(const Model<double>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<double> workspace(model);
        articulus::DerivativeWorkspace<double> derivatives(model);
        articulus::JvpWorkspace<double> jvp(model);
        articulus::VjpWorkspace<double> vjp(model);
        const Vector q = random_configuration(model, 41);
        const Vector v = random_vector(n, 42);
        const Vector dq = random_vector(n, 43);
        const Vector dv = random_vector(n, 44);
        const Vector C_bar = random_vector(n * n, 45);
        const Vector zero(n, 0.0);

        Vector C(n * n), dC(n * n);
        articulus::coriolis_matrix_jvp(model, workspace, derivatives, q.data(), v.data(), dq.data(),
            dv.data(), C.data(), dC.data());
        expect_vectors_near(C, matrix_of(model, workspace, q, v), tight, "dense JVP primal");
        Vector q_bar(n), v_bar(n);
        articulus::coriolis_matrix_vjp(model, workspace, derivatives, q.data(), v.data(),
            C_bar.data(), q_bar.data(), v_bar.data());

        Vector expected_dC(n * n), expected_q_bar(n, 0.0), expected_v_bar(n, 0.0);
        Vector unit(n, 0.0), y(n), dy(n), column_bar(n), part_q(n), part_v(n), part_x(n);
        for (std::size_t k = 0; k < n; ++k) {
            unit.assign(n, 0.0);
            unit[k] = 1.0;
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
            [&](const Vector& at, const std::vector<Vector>& in) {
                return matrix_of(model, workspace, at, in[0]);
            },
            q, dq, { v }, { dv }, dC, "dense JVP against differences");
        expect_vectors_near(q_bar, expected_q_bar, tight, "dense VJP q_bar against the columns");
        expect_vectors_near(v_bar, expected_v_bar, tight, "dense VJP v_bar against the columns");
        expect_near(dot(q_bar, dq) + dot(v_bar, dv), dot(C_bar, dC), tight,
            "dense VJP is the adjoint of the dense JVP");
    }

    void test_all(const Model<double>& model)
    {
        test_matrix_identities(model);
        test_products(model);
        test_derivatives(model);
        test_dense_derivatives(model);
        test_nonlinear_effects(model);
    }

    // Armature, damping and friction change M and h, but not C.
    void test_joint_dynamics()
    {
        const Model<double> plain = models::branching_tree<double>();
        const std::size_t n = static_cast<std::size_t>(plain.nv());
        const Vector armature(n, 0.3), damping(n, 0.7), friction(n, 0.2), scale(n, 0.1);
        const Model<double> model
            = plain.with_armature(armature).with_damping(damping).with_friction(friction, scale);
        Workspace<double> workspace(model), plain_workspace(plain);
        const Vector q = random_configuration(model, 43);
        const Vector v = random_vector(n, 44);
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

    TestCases cases()
    {
        return {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            { "validation", [] { test_validation(); } },
#endif
            { "branching_tree", [] { test_all(models::branching_tree<double>()); } },
            { "massive_root",
                [] { test_all(models::with_massive_root(models::branching_tree<double>())); } },
            { "floating_hinge", [] { test_all(models::floating_hinge<double>()); } },
            { "ball_free_chain", [] { test_all(models::hinge_ball_free_chain<double>()); } },
            { "mixed_joints", [] { test_all(make_mixed_joint_model<double>()); } },
            { "mimic", [] { test_all(simd_mimic::make_model<double>()); } },
            { "mimic_floating", [] { test_all(simd_mimic::make_model<double>(true)); } },
            { "joint_dynamics", [] { test_joint_dynamics(); } },
            { "dense_building_blocks", [] { test_dense_building_blocks(); } },
        };
    }

} // namespace articulus_test::scalar_coriolis
