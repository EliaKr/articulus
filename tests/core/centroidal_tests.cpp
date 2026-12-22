#include <articulus/algorithm/centroidal_derivatives.hpp>
#include <articulus/algorithm/centroidal_jvp.hpp>
#include <articulus/algorithm/centroidal_vjp.hpp>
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

namespace articulus_test::scalar_centroidal
{

    using articulus::Model;
    using articulus::Vec3;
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
        VectorT<T> momentum_of(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q,
            const VectorT<T>& v)
        {
            VectorT<T> h(6);
            articulus::centroidal_momentum(model, workspace, q.data(), v.data(), h.data());
            return h;
        }

        template <class T>
        VectorT<T> map_of(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q)
        {
            VectorT<T> A(static_cast<std::size_t>(model.nv()) * 6);
            articulus::centroidal_map(model, workspace, q.data(), A.data());
            return A;
        }

        template <class T>
        VectorT<T> rate_of(const Model<T>& model, Workspace<T>& workspace, const VectorT<T>& q,
            const VectorT<T>& v)
        {
            VectorT<T> dA(static_cast<std::size_t>(model.nv()) * 6);
            articulus::centroidal_map_time_variation(
                model, workspace, q.data(), v.data(), dA.data());
            return dA;
        }

        template <class T> VectorT<T> times(const VectorT<T>& matrix, const VectorT<T>& x)
        {
            VectorT<T> y(6, T(0));
            for (std::size_t column = 0; column < x.size(); ++column) {
                for (std::size_t row = 0; row < 6; ++row) {
                    y[row] += matrix[column * 6 + row] * x[column];
                }
            }
            return y;
        }

        template <class T>
        VectorT<T> transpose_times(const VectorT<T>& matrix, const VectorT<T>& f, std::size_t n)
        {
            VectorT<T> y(n, T(0));
            for (std::size_t column = 0; column < n; ++column) {
                for (std::size_t row = 0; row < 6; ++row) {
                    y[column] += matrix[column * 6 + row] * f[row];
                }
            }
            return y;
        }

    } // namespace

    // The sum of the body momenta about the center of mass, from the world poses and twists.
    template <class T> void test_momentum_against_bodies(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 3);
        const VectorT<T> v = random_vector<T>(n, 4);
        Vec3<T> com, vcom;
        articulus::center_of_mass(model, workspace, q.data(), v.data(), &com, &vcom);
        articulus::forward_velocities(model, workspace, q.data(), v.data());
        Vec3<T> linear { T(0), T(0), T(0) }, angular { T(0), T(0), T(0) };
        for (int body = 1; body < model.num_bodies(); ++body) {
            const auto& inertia = model.inertia()[body];
            const auto& pose = workspace.pose[body];
            const auto momentum = inertia.momentum(workspace.v[body]);
            const auto force = pose.rotation.act(momentum.force);
            linear += force;
            angular += pose.rotation.act(momentum.torque) + (pose.translation - com).cross(force);
        }
        const VectorT<T> h = momentum_of(model, workspace, q, v);
        const T mass = articulus::total_mass(model);
        expect_vectors_near(h, { angular.x, angular.y, angular.z, linear.x, linear.y, linear.z },
            tight, "momentum is the sum over the bodies");
        expect_vectors_near({ h[3], h[4], h[5] }, { mass * vcom.x, mass * vcom.y, mass * vcom.z },
            tight, "linear momentum is m v_com");
    }

    // A_G v = h, h-dot = A_G a + dA_G v against differences of h along the motion, the linear part
    // against m a_com, and the columns of dA_G against differences of A_G.
    template <class T> void test_map_identities(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 13);
        const VectorT<T> v = random_vector<T>(n, 14);
        const VectorT<T> a = random_vector<T>(n, 15);
        const VectorT<T> A = map_of(model, workspace, q);
        const VectorT<T> dA = rate_of(model, workspace, q, v);
        const VectorT<T> h = momentum_of(model, workspace, q, v);
        expect_vectors_near(times(A, v), h, tight, "A_G v is the momentum");

        VectorT<T> matvec(6), rate_matvec(6);
        articulus::centroidal_map_matvec(model, workspace, q.data(), a.data(), matvec.data());
        expect_vectors_near(matvec, times(A, a), tight, "A_G x");
        articulus::JvpWorkspace<T> jvp(model);
        articulus::centroidal_map_time_variation_matvec(
            model, workspace, jvp, q.data(), v.data(), a.data(), rate_matvec.data());
        expect_vectors_near(rate_matvec, times(dA, a), tight, "dA_G x");
        const VectorT<T> f = random_vector<T>(6, 16);
        VectorT<T> y(n);
        articulus::centroidal_map_transpose_matvec(model, workspace, q.data(), f.data(), y.data());
        expect_vectors_near(y, transpose_times(A, f, n), tight, "A_G^T f");
        articulus::centroidal_map_time_variation_transpose_matvec(
            model, workspace, q.data(), v.data(), f.data(), y.data());
        expect_vectors_near(y, transpose_times(dA, f, n), tight, "dA_G^T f");

        VectorT<T> momentum(6), rate(6);
        articulus::centroidal_momentum_time_variation(
            model, workspace, q.data(), v.data(), a.data(), momentum.data(), rate.data());
        expect_vectors_near(momentum, h, tight, "the time variation's momentum");
        VectorT<T> expected = times(A, a);
        const VectorT<T> rate_part = times(dA, v);
        for (std::size_t i = 0; i < 6; ++i) {
            expected[i] += rate_part[i];
        }
        expect_vectors_near(rate, expected, tight, "h-dot = A_G a + dA_G v");

        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return momentum_of(model, workspace, at, in[0]);
            },
            q, v, { v }, { a }, rate, "h-dot along the motion");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>&) {
                return map_of(model, workspace, at);
            },
            q, v, { }, { }, dA, "dA_G is the time derivative of A_G");

        Vec3<T> com, vcom, acom;
        articulus::center_of_mass(
            model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
        const T mass = articulus::total_mass(model);
        expect_vectors_near({ rate[3], rate[4], rate[5] },
            { mass * acom.x, mass * acom.y, mass * acom.z }, tight,
            "the linear rate is m a_com (no gravity)");

        // The overloads with the composite inertia: diag(I_G, m 1), and I_G from the bodies.
        VectorT<T> map2(n * 6), rate2(n * 6), inertia(36), momentum2(6);
        articulus::centroidal_map_time_variation(model, workspace, q.data(), v.data(), map2.data(),
            rate2.data(), inertia.data(), momentum2.data());
        expect_vectors_near(map2, A, tight, "dccrba map");
        expect_vectors_near(rate2, dA, tight, "dccrba rate");
        expect_vectors_near(momentum2, h, tight, "dccrba momentum");
        VectorT<T> inertia1(36), map1(n * 6), momentum1(6);
        articulus::centroidal_map(
            model, workspace, q.data(), v.data(), map1.data(), inertia1.data(), momentum1.data());
        expect_vectors_near(inertia1, inertia, tight, "ccrba inertia");
        expect_vectors_near(map1, A, tight, "ccrba map");
        expect_vectors_near(momentum1, h, tight, "ccrba momentum");

        articulus::forward_kinematics(model, workspace, q.data());
        T expected_inertia[9] { };
        for (int body = 1; body < model.num_bodies(); ++body) {
            const auto& link = model.inertia()[body];
            const auto& pose = workspace.pose[body];
            const auto R = pose.rotation.matrix();
            const auto rotated = (R * link.inertia_com) * R.transpose();
            const auto d = pose.translation + pose.rotation.act(link.center) - com;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    expected_inertia[row * 3 + column] += rotated(row, column)
                        + link.mass * ((row == column ? d.dot(d) : T(0)) - d[row] * d[column]);
                }
            }
        }
        for (int row = 0; row < 6; ++row) {
            for (int column = 0; column < 6; ++column) {
                const T value = inertia[static_cast<std::size_t>(row * 6 + column)];
                if (row < 3 && column < 3) {
                    const T exp = expected_inertia[row * 3 + column];
                    expect_near(value, exp, scaled_tol(exp), "I_G");
                } else if (row == column) {
                    expect_near(value, mass, scaled_tol(mass), "m 1");
                } else {
                    expect_near(value, T(0), tight, "the off-diagonal blocks vanish at the COM");
                }
            }
        }
    }

    // Gravity through RNEA: on a floating base, the free root's wrench rotated to world is
    // m (a_com - g), the sign the momentum rate has once gravity is added to it.
    template <class T> void test_rate_against_floating_base_wrench()
    {
        const Model<T> model = models::floating_hinge<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        const VectorT<T> q = random_configuration(model, 53);
        const VectorT<T> v = random_vector<T>(n, 54);
        const VectorT<T> a = random_vector<T>(n, 55);
        VectorT<T> tau(n), h(6), rate(6);
        articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
        articulus::centroidal_momentum_time_variation(
            model, workspace, q.data(), v.data(), a.data(), h.data(), rate.data());
        articulus::forward_kinematics(model, workspace, q.data());
        const auto force = workspace.pose[1].rotation.act(Vec3<T> { tau[3], tau[4], tau[5] });
        const auto gravity = model.gravity();
        const T mass = articulus::total_mass(model);
        const T ex = rate[3] - mass * gravity.x;
        const T ey = rate[4] - mass * gravity.y;
        const T ez = rate[5] - mass * gravity.z;
        expect_near(force.x, ex, scaled_tol(ex), "base wrench x");
        expect_near(force.y, ey, scaled_tol(ey), "base wrench y");
        expect_near(force.z, ez, scaled_tol(ez), "base wrench z");
    }

    template <class T> void test_derivatives(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        const VectorT<T> q = random_configuration(model, 63);
        const VectorT<T> v = random_vector<T>(n, 64);
        const VectorT<T> x = random_vector<T>(n, 65);
        const VectorT<T> a = random_vector<T>(n, 66);
        const VectorT<T> dq = random_vector<T>(n, 67);
        const VectorT<T> dv = random_vector<T>(n, 68);
        const VectorT<T> dx = random_vector<T>(n, 69);
        const VectorT<T> da = random_vector<T>(n, 70);
        const VectorT<T> f = random_vector<T>(6, 71);
        const VectorT<T> df = random_vector<T>(6, 72);
        const VectorT<T> bar6 = random_vector<T>(6, 73);
        const VectorT<T> bar = random_vector<T>(n, 74);
        VectorT<T> y6(6), dy6(6), y(n), dy(n), q_bar(n), v_bar(n), x_bar(n), f_bar(6);

        // h(q, v).
        articulus::centroidal_momentum_jvp(
            model, workspace, jvp, q.data(), v.data(), dq.data(), dv.data(), y6.data(), dy6.data());
        expect_vectors_near(y6, momentum_of(model, workspace, q, v), tight, "h JVP primal");
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return momentum_of(model, workspace, at, in[0]);
            },
            q, dq, { v }, { dv }, dy6, "h JVP");
        articulus::centroidal_momentum_vjp(model, workspace, vjp, q.data(), v.data(), bar6.data(),
            q_bar.data(), v_bar.data(), y6.data());
        {
            const T adj = dot(bar6, dy6);
            expect_near(
                dot(q_bar, dq) + dot(v_bar, dv), adj, scaled_tol(adj), "h VJP is the adjoint");
        }

        // A_G^T f.
        articulus::centroidal_map_transpose_matvec_jvp(
            model, workspace, jvp, q.data(), dq.data(), f.data(), df.data(), y.data(), dy.data());
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                VectorT<T> out(n);
                articulus::centroidal_map_transpose_matvec(
                    model, workspace, at.data(), in[0].data(), out.data());
                return out;
            },
            q, dq, { f }, { df }, dy, "A_G^T f JVP");
        articulus::centroidal_map_transpose_matvec_vjp(model, workspace, vjp, q.data(), bar.data(),
            f.data(), y.data(), q_bar.data(), f_bar.data());
        {
            const T adj = dot(bar, dy);
            expect_near(dot(q_bar, dq) + dot(f_bar, df), adj, scaled_tol(adj),
                "A_G^T f VJP is the adjoint");
        }

        // h-dot(q, v, a).
        articulus::centroidal_momentum_time_variation_jvp(model, workspace, jvp, q.data(), v.data(),
            a.data(), dq.data(), dv.data(), da.data(), y6.data(), dy6.data());
        const auto time_variation = [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
            VectorT<T> h(6), rate(6);
            articulus::centroidal_momentum_time_variation(
                model, workspace, at.data(), in[0].data(), in[1].data(), h.data(), rate.data());
            return rate;
        };
        expect_vectors_near(y6, time_variation(q, { v, a }), tight, "h-dot JVP primal");
        expect_tangent_matches_differences(
            model, time_variation, q, dq, { v, a }, { dv, da }, dy6, "h-dot JVP");
        VectorT<T> a_bar(n);
        articulus::centroidal_momentum_time_variation_vjp(model, workspace, vjp, q.data(), v.data(),
            a.data(), bar6.data(), q_bar.data(), v_bar.data(), a_bar.data(), y6.data());
        expect_vectors_near(y6, time_variation(q, { v, a }), tight, "h-dot VJP primal");
        {
            const T adj = dot(bar6, dy6);
            expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(a_bar, da), adj, scaled_tol(adj),
                "h-dot VJP is the adjoint");
        }

        // dA_G(q, v) x.
        articulus::centroidal_map_time_variation_matvec_jvp(model, workspace, jvp, q.data(),
            v.data(), x.data(), dq.data(), dv.data(), dx.data(), y6.data(), dy6.data());
        const auto rate_matvec = [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
            VectorT<T> out(6);
            articulus::centroidal_map_time_variation_matvec(
                model, workspace, jvp, at.data(), in[0].data(), in[1].data(), out.data());
            return out;
        };
        expect_vectors_near(y6, rate_matvec(q, { v, x }), tight, "dA_G x JVP primal");
        expect_tangent_matches_differences(
            model, rate_matvec, q, dq, { v, x }, { dv, dx }, dy6, "dA_G x JVP");
        articulus::centroidal_map_time_variation_matvec_vjp(model, workspace, vjp, q.data(),
            v.data(), x.data(), bar6.data(), q_bar.data(), v_bar.data(), x_bar.data(), y6.data());
        expect_vectors_near(y6, rate_matvec(q, { v, x }), tight, "dA_G x VJP primal");
        {
            const T adj = dot(bar6, dy6);
            expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(x_bar, dx), adj, scaled_tol(adj),
                "dA_G x VJP is the adjoint");
        }

        // dA_G(q, v)^T f.
        articulus::centroidal_map_time_variation_transpose_matvec_jvp(model, workspace, jvp,
            q.data(), v.data(), dq.data(), dv.data(), f.data(), df.data(), y.data(), dy.data());
        const auto rate_transpose = [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
            VectorT<T> out(n);
            articulus::centroidal_map_time_variation_transpose_matvec(
                model, workspace, at.data(), in[0].data(), in[1].data(), out.data());
            return out;
        };
        expect_vectors_near(y, rate_transpose(q, { v, f }), tight, "dA_G^T f JVP primal");
        expect_tangent_matches_differences(
            model, rate_transpose, q, dq, { v, f }, { dv, df }, dy, "dA_G^T f JVP");
        articulus::centroidal_map_time_variation_transpose_matvec_vjp(model, workspace, vjp,
            q.data(), v.data(), bar.data(), f.data(), y.data(), q_bar.data(), v_bar.data(),
            f_bar.data());
        expect_vectors_near(y, rate_transpose(q, { v, f }), tight, "dA_G^T f VJP primal");
        {
            const T adj = dot(bar, dy);
            expect_near(dot(q_bar, dq) + dot(v_bar, dv) + dot(f_bar, df), adj, scaled_tol(adj),
                "dA_G^T f VJP is the adjoint");
        }

        // The dense derivatives, column by column against the JVPs.
        VectorT<T> dh_dq(n * 6), dhdot_dq(n * 6), dhdot_dv(n * 6), dhdot_da(n * 6);
        articulus::centroidal_dynamics_derivatives(model, workspace, q.data(), v.data(), a.data(),
            dh_dq.data(), dhdot_dq.data(), dhdot_dv.data(), dhdot_da.data());
        expect_vectors_near(dhdot_da, map_of(model, workspace, q), tight, "dhdot_da is A_G");
        const VectorT<T> zero(n, T(0));
        articulus::centroidal_momentum_jvp(model, workspace, jvp, q.data(), v.data(), dq.data(),
            zero.data(), y6.data(), dy6.data());
        expect_vectors_near(times(dh_dq, dq), dy6, tight, "dh_dq");
        articulus::centroidal_momentum_time_variation_jvp(model, workspace, jvp, q.data(), v.data(),
            a.data(), dq.data(), zero.data(), zero.data(), y6.data(), dy6.data());
        expect_vectors_near(times(dhdot_dq, dq), dy6, tight, "dhdot_dq");
        articulus::centroidal_momentum_time_variation_jvp(model, workspace, jvp, q.data(), v.data(),
            a.data(), zero.data(), dv.data(), zero.data(), y6.data(), dy6.data());
        expect_vectors_near(times(dhdot_dv, dv), dy6, tight, "dhdot_dv");
    }

    // The dense JVP of dA_G and the VJPs of A_G and dA_G, column by column against those of the
    // products at x = e_k.
    template <class T> void test_dense_derivatives(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        articulus::JvpWorkspace<T> jvp(model);
        articulus::VjpWorkspace<T> vjp(model);
        const VectorT<T> q = random_configuration(model, 81);
        const VectorT<T> v = random_vector<T>(n, 82);
        const VectorT<T> dq = random_vector<T>(n, 83);
        const VectorT<T> dv = random_vector<T>(n, 84);
        const VectorT<T> map_bar = random_vector<T>(n * 6, 85);
        const VectorT<T> rate_bar = random_vector<T>(n * 6, 86);
        const VectorT<T> zero(n, T(0));

        VectorT<T> rate(n * 6), drate(n * 6), q_bar(n), v_bar(n), map_q_bar(n);
        articulus::centroidal_map_time_variation_jvp(model, workspace, derivatives, q.data(),
            v.data(), dq.data(), dv.data(), rate.data(), drate.data());
        VectorT<T> expected_rate(n * 6);
        articulus::centroidal_map_time_variation(
            model, workspace, q.data(), v.data(), expected_rate.data());
        expect_vectors_near(rate, expected_rate, tight, "dense dA_G JVP primal");
        articulus::centroidal_map_time_variation_vjp(model, workspace, derivatives, q.data(),
            v.data(), rate_bar.data(), q_bar.data(), v_bar.data());
        articulus::centroidal_map_vjp(
            model, workspace, derivatives, q.data(), map_bar.data(), map_q_bar.data());

        VectorT<T> expected_drate(n * 6), expected_q_bar(n, T(0)), expected_v_bar(n, T(0)),
            expected_map_q_bar(n, T(0));
        VectorT<T> unit(n), h(6), dh(6), part_q(n), part_v(n), part_x(n);
        for (std::size_t k = 0; k < n; ++k) {
            unit.assign(n, T(0));
            unit[k] = T(1);
            articulus::centroidal_map_time_variation_matvec_jvp(model, workspace, jvp, q.data(),
                v.data(), unit.data(), dq.data(), dv.data(), zero.data(), h.data(), dh.data());
            std::copy(dh.begin(), dh.end(), expected_drate.begin() + k * 6);
            articulus::centroidal_map_time_variation_matvec_vjp(model, workspace, vjp, q.data(),
                v.data(), unit.data(), rate_bar.data() + k * 6, part_q.data(), part_v.data(),
                part_x.data(), h.data());
            for (std::size_t i = 0; i < n; ++i) {
                expected_q_bar[i] += part_q[i];
                expected_v_bar[i] += part_v[i];
            }
            articulus::centroidal_map_matvec_vjp(model, workspace, vjp, q.data(), unit.data(),
                map_bar.data() + k * 6, part_q.data(), part_x.data(), h.data());
            for (std::size_t i = 0; i < n; ++i) {
                expected_map_q_bar[i] += part_q[i];
            }
        }
        expect_vectors_near(drate, expected_drate, tight, "dense dA_G JVP against the columns");
        const auto rate_at = [&](const VectorT<T>& at, const VectorT<T>& velocity) {
            VectorT<T> values(n * 6);
            articulus::centroidal_map_time_variation(
                model, workspace, at.data(), velocity.data(), values.data());
            return values;
        };
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>& in) {
                return rate_at(at, in[0]);
            },
            q, dq, { v }, { dv }, drate, "dense dA_G JVP against differences");
        // The q tangent of A_G is its time variation at v = dq, so the A_G VJP pairs with it.
        expect_tangent_matches_differences(
            model,
            [&](const VectorT<T>& at, const std::vector<VectorT<T>>&) {
                return map_of(model, workspace, at);
            },
            q, dq, { }, { }, rate_at(q, dq), "A_G tangent against differences");
        {
            const T adj = dot(map_bar, rate_at(q, dq));
            expect_near(dot(map_q_bar, dq), adj, scaled_tol(adj),
                "dense A_G VJP is the adjoint of the A_G tangent");
        }
        expect_vectors_near(
            q_bar, expected_q_bar, tight, "dense dA_G VJP q_bar against the columns");
        expect_vectors_near(
            v_bar, expected_v_bar, tight, "dense dA_G VJP v_bar against the columns");
        expect_vectors_near(
            map_q_bar, expected_map_q_bar, tight, "dense A_G VJP against the columns");
        {
            const T adj = dot(rate_bar, drate);
            expect_near(dot(q_bar, dq) + dot(v_bar, dv), adj, scaled_tol(adj),
                "dense dA_G VJP is the adjoint of the dense JVP");
        }
    }

    // The tangent of the inertia at the center of mass against differences, with the map's, and
    // the VJP with both cotangents as their adjoint.
    template <class T> void test_inertia_derivatives(const Model<T>& model)
    {
        const T tight = tight_tol<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        const VectorT<T> q = random_configuration(model, 91);
        const VectorT<T> v = random_vector<T>(n, 92);
        const VectorT<T> dq = random_vector<T>(n, 93);
        const VectorT<T> map_bar = random_vector<T>(n * 6, 94);
        const VectorT<T> inertia_bar = random_vector<T>(36, 95);
        const auto inertia_at = [&](const VectorT<T>& at, const std::vector<VectorT<T>>&) {
            VectorT<T> map(n * 6), inertia(36), h(6);
            articulus::centroidal_map(
                model, workspace, at.data(), v.data(), map.data(), inertia.data(), h.data());
            return inertia;
        };

        VectorT<T> map(n * 6), dmap(n * 6), inertia(36), dinertia(36);
        articulus::centroidal_map_jvp(model, workspace, q.data(), dq.data(), map.data(),
            dmap.data(), inertia.data(), dinertia.data());
        expect_vectors_near(map, map_of(model, workspace, q), tight, "A_G JVP primal");
        expect_vectors_near(inertia, inertia_at(q, { }), tight, "I_G JVP primal");
        expect_vectors_near(dmap, rate_of(model, workspace, q, dq), tight, "A_G JVP tangent");
        expect_tangent_matches_differences(
            model, inertia_at, q, dq, { }, { }, dinertia, "I_G tangent against differences");
        for (int row = 0; row < 6; ++row) {
            for (int column = 0; column < 6; ++column) {
                if (row >= 3 || column >= 3) {
                    expect_near(dinertia[static_cast<std::size_t>(row * 6 + column)], T(0), tight,
                        "only I_G's angular block moves");
                }
            }
        }
        VectorT<T> only_inertia(36);
        articulus::centroidal_map_jvp(model, workspace, q.data(), dq.data(),
            static_cast<T*>(nullptr), static_cast<T*>(nullptr), static_cast<T*>(nullptr),
            only_inertia.data());
        expect_vectors_near(only_inertia, dinertia, tight, "I_G tangent alone");

        VectorT<T> q_bar(n), inertia_q_bar(n), map_q_bar(n);
        articulus::centroidal_map_vjp(model, workspace, derivatives, q.data(), map_bar.data(),
            inertia_bar.data(), q_bar.data());
        articulus::centroidal_map_vjp(model, workspace, derivatives, q.data(),
            static_cast<const T*>(nullptr), inertia_bar.data(), inertia_q_bar.data());
        articulus::centroidal_map_vjp(
            model, workspace, derivatives, q.data(), map_bar.data(), map_q_bar.data());
        {
            const T adj1 = dot(inertia_bar, dinertia);
            expect_near(dot(inertia_q_bar, dq), adj1, scaled_tol(adj1),
                "I_G VJP is the adjoint of its tangent");
            const T adj2 = adj1 + dot(map_bar, dmap);
            expect_near(dot(q_bar, dq), adj2, scaled_tol(adj2),
                "the A_G and I_G VJP is the adjoint of both tangents");
        }
        for (std::size_t i = 0; i < n; ++i) {
            const T exp = inertia_q_bar[i] + map_q_bar[i];
            expect_near(q_bar[i], exp, scaled_tol(exp), "the cotangents add up");
        }
    }

    template <class T> void test_all(const Model<T>& model)
    {
        test_momentum_against_bodies(model);
        test_map_identities(model);
        test_derivatives(model);
        test_dense_derivatives(model);
        test_inertia_derivatives(model);
    }

    // Mass welded to the universe changes nothing.
    template <class T> void test_massive_root()
    {
        const T tight = tight_tol<T>();
        const Model<T> plain = models::branching_tree<T>();
        const Model<T> massive = models::with_massive_root(plain);
        const std::size_t n = static_cast<std::size_t>(plain.nv());
        Workspace<T> plain_workspace(plain), massive_workspace(massive);
        const VectorT<T> q = random_configuration(plain, 83);
        const VectorT<T> v = random_vector<T>(n, 84);
        expect_vectors_near(map_of(massive, massive_workspace, q),
            map_of(plain, plain_workspace, q), tight, "A_G ignores the universe");
        expect_vectors_near(rate_of(massive, massive_workspace, q, v),
            rate_of(plain, plain_workspace, q, v), tight, "dA_G ignores the universe");
        VectorT<T> a(36), b(36), m(n * 6), h(6);
        articulus::centroidal_map(
            massive, massive_workspace, q.data(), v.data(), m.data(), a.data(), h.data());
        articulus::centroidal_map(
            plain, plain_workspace, q.data(), v.data(), m.data(), b.data(), h.data());
        expect_vectors_near(a, b, tight, "the composite inertia ignores the universe");
        test_all(massive);
    }

    template <class T> void append_cases(TestCases& result, const std::string& suffix)
    {
        result.push_back(
            { "branching_tree" + suffix, [] { test_all(models::branching_tree<T>()); } });
        result.push_back({ "massive_root" + suffix, [] { test_massive_root<T>(); } });
        result.push_back(
            { "floating_hinge" + suffix, [] { test_all(models::floating_hinge<T>()); } });
        result.push_back(
            { "ball_free_chain" + suffix, [] { test_all(models::hinge_ball_free_chain<T>()); } });
        result.push_back(
            { "mixed_joints" + suffix, [] { test_all(make_mixed_joint_model<T>()); } });
        result.push_back({ "mimic" + suffix, [] { test_all(simd_mimic::make_model<T>()); } });
        result.push_back(
            { "mimic_floating" + suffix, [] { test_all(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "rate_against_floating_base_wrench" + suffix,
            [] { test_rate_against_floating_base_wrench<T>(); } });
    }

    TestCases cases()
    {
        TestCases result;
        append_cases<double>(result, "");
        append_cases<float>(result, "<float>");
        return result;
    }

} // namespace articulus_test::scalar_centroidal
