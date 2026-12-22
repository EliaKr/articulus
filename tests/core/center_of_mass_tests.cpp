#include <articulus/algorithm/center_of_mass_jvp.hpp>
#include <articulus/algorithm/center_of_mass_vjp.hpp>
#include <articulus/articulus.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/models.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/simd_mimic_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_center_of_mass
{

    using articulus::Model;
    using articulus::Vec3;
    using articulus::Workspace;

    namespace
    {

        template <class T> T scaled_tol(T expected, T base)
        {
            return std::is_same_v<T, float> ? base * std::max(T(1), std::abs(expected)) : base;
        }

        template <class T>
        void expect_vec_near(
            const Vec3<T>& x, const Vec3<T>& y, T tolerance, const std::string& message)
        {
            expect_near(x.x, y.x, scaled_tol(y.x, tolerance), message + " x");
            expect_near(x.y, y.y, scaled_tol(y.y, tolerance), message + " y");
            expect_near(x.z, y.z, scaled_tol(y.z, tolerance), message + " z");
        }

        template <class T>
        std::vector<T> integrated(const Model<T>& model, const T* q, const T* v, T dt)
        {
            std::vector<T> next(static_cast<std::size_t>(model.nq()));
            articulus::integrate(model, q, v, dt, next.data());
            return next;
        }

        // Center of mass from the bodies' world poses, without the library routine.
        template <class T>
        Vec3<T> brute_force_com(const Model<T>& model, Workspace<T>& workspace, const T* q)
        {
            articulus::forward_kinematics(model, workspace, q);
            Vec3<T> moment { T(0), T(0), T(0) };
            T mass = T(0);
            for (int body = 1; body < model.num_bodies(); ++body) {
                const auto& inertia = model.inertia()[body];
                const auto& pose = workspace.pose[body];
                moment += (pose.translation + pose.rotation.act(inertia.center)) * inertia.mass;
                mass += inertia.mass;
            }
            return moment / mass;
        }

        template <class T> void test_hand_checked_chain()
        {
            const T tol = std::is_same_v<T, float> ? T(1e-5) : T(1e-14);
            // Hinge about z at the origin, one 2 kg link with its COM 1 m along x, and a
            // 1 kg link on a second hinge one meter further with the COM at its origin.
            Model<T> model;
            model.add_root();
            const auto inertia = [](T m, T cx) {
                return articulus::SpatialInertia<T>::from_com(
                    m, { cx, T(0), T(0) }, articulus::Mat3<T>::identity() * T(0.01));
            };
            model.add_body("a", 0, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
                articulus::SE3<T>::identity(), inertia(T(2), T(1)));
            model.add_body("b", 1, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(1), T(0), T(0) } },
                inertia(T(1), T(0)));
            expect_near(articulus::total_mass(model), T(3), tol, "total mass");

            const T q[] = { T(0), T(0) };
            const T v[] = { T(1), T(2) };
            const T a[] = { T(0.5), T(-1) };
            Workspace<T> workspace(model);
            Vec3<T> com, vcom, acom;
            articulus::center_of_mass(model, workspace, q, v, a, &com, &vcom, &acom);
            // Link a's COM is at x = 1 and link b's COM sits on the second hinge at x = 1.
            expect_vec_near(com, { T(1), T(0), T(0) }, tol, "COM at the zero configuration");
            // The second hinge adds no lever arm, so the COM moves like a point of link a at
            // radius 1: velocity w r, acceleration alpha r - w^2 r with w = 1, alpha = 0.5.
            expect_vec_near(vcom, { T(0), T(1), T(0) }, tol, "COM velocity");
            expect_vec_near(acom, { T(-1), T(0.5), T(0) }, tol, "COM acceleration");

            T J[6];
            articulus::center_of_mass_jacobian(model, workspace, q, J);
            // Column 0 moves the whole chain (0, 1, 0); column 1 only rotates link b about its COM.
            expect_near(J[0], T(0), tol, "J(0,0)");
            expect_near(J[1], T(1), tol, "J(1,0)");
            expect_near(J[2], T(0), tol, "J(2,0)");
            expect_near(J[3], T(0), tol, "J(0,1)");
            expect_near(J[4], T(0), tol, "J(1,1)");
            expect_near(J[5], T(0), tol, "J(2,1)");
        }

        template <class T>
        void check_model(const Model<T>& model, unsigned seed, const std::string& name)
        {
            const int nv = model.nv();
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, rng, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = static_cast<T>(u(rng));
                a[static_cast<std::size_t>(i)] = static_cast<T>(u(rng));
            }
            const T h = std::is_same_v<T, float> ? T(2e-3) : T(1e-6);
            const T fd_tol = std::is_same_v<T, float> ? T(5e-2) : T(2e-6);
            const T tight = std::is_same_v<T, float> ? T(2e-4) : T(1e-11);
            const T exact = std::is_same_v<T, float> ? T(2e-5) : T(1e-13);

            Workspace<T> workspace(model), other(model);
            expect_near(
                articulus::total_mass(model),
                [&] {
                    T m = T(0);
                    for (int i = 1; i < model.num_bodies(); ++i) {
                        m += model.inertia()[i].mass;
                    }
                    return m;
                }(),
                exact, name + " total mass");

            // Position, velocity and acceleration.
            Vec3<T> com, vcom, acom;
            articulus::center_of_mass(
                model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
            expect_vec_near(com, brute_force_com(model, other, q.data()), tight, name + " COM");
            Vec3<T> com_only;
            articulus::center_of_mass(model, workspace, q.data(), &com_only);
            expect_vec_near(com_only, com, exact, name + " COM overload");
            Vec3<T> com2, vcom2;
            articulus::center_of_mass(model, workspace, q.data(), v.data(), &com2, &vcom2);
            expect_vec_near(vcom2, vcom, exact, name + " COM velocity overload");

            const auto q_plus = integrated(model, q.data(), v.data(), h);
            const auto q_minus = integrated(model, q.data(), v.data(), -h);
            Vec3<T> com_plus, com_minus;
            articulus::center_of_mass(model, workspace, q_plus.data(), &com_plus);
            articulus::center_of_mass(model, workspace, q_minus.data(), &com_minus);
            expect_vec_near(
                vcom, (com_plus - com_minus) / (T(2) * h), fd_tol, name + " vcom vs FD");

            std::vector<T> v_plus(v), v_minus(v);
            for (int i = 0; i < nv; ++i) {
                v_plus[static_cast<std::size_t>(i)] += h * a[static_cast<std::size_t>(i)];
                v_minus[static_cast<std::size_t>(i)] -= h * a[static_cast<std::size_t>(i)];
            }
            Vec3<T> vcom_plus, vcom_minus, unused;
            articulus::center_of_mass(
                model, workspace, q_plus.data(), v_plus.data(), &unused, &vcom_plus);
            articulus::center_of_mass(
                model, workspace, q_minus.data(), v_minus.data(), &unused, &vcom_minus);
            expect_vec_near(
                acom, (vcom_plus - vcom_minus) / (T(2) * h), fd_tol, name + " acom vs FD");

            // Jacobian and its time derivative.
            std::vector<T> J(3 * static_cast<std::size_t>(nv)), dJ(J.size());
            articulus::center_of_mass_jacobian(model, workspace, q.data(), J.data());
            articulus::forward_velocities(model, workspace, q.data(), v.data());
            articulus::center_of_mass_jacobian_time_derivative(model, workspace, dJ.data());
            std::vector<T> dJ_direct(J.size());
            articulus::center_of_mass_jacobian_time_derivative(
                model, other, q.data(), v.data(), dJ_direct.data());
            for (std::size_t i = 0; i < dJ.size(); ++i) {
                expect_near(dJ[i], dJ_direct[i], scaled_tol(dJ_direct[i], exact),
                    name + " cached vs direct dJ");
            }

            Vec3<T> jv { T(0), T(0), T(0) }, ja { T(0), T(0), T(0) }, djv { T(0), T(0), T(0) };
            for (int k = 0; k < nv; ++k) {
                const Vec3<T> column { J[3 * k], J[3 * k + 1], J[3 * k + 2] };
                const Vec3<T> derivative { dJ[3 * k], dJ[3 * k + 1], dJ[3 * k + 2] };
                jv += column * v[static_cast<std::size_t>(k)];
                ja += column * a[static_cast<std::size_t>(k)];
                djv += derivative * v[static_cast<std::size_t>(k)];
            }
            expect_vec_near(jv, vcom, tight, name + " J v = vcom");
            expect_vec_near(ja + djv, acom, tight, name + " J a + dJ v = acom");

            std::vector<T> J_plus(J.size()), J_minus(J.size());
            articulus::center_of_mass_jacobian(model, workspace, q_plus.data(), J_plus.data());
            articulus::center_of_mass_jacobian(model, workspace, q_minus.data(), J_minus.data());
            for (std::size_t i = 0; i < J.size(); ++i) {
                const T fd = (J_plus[i] - J_minus[i]) / (T(2) * h);
                expect_near(dJ[i], fd, scaled_tol(fd, fd_tol), name + " dJ vs FD (COM)");
            }

            // A cached joint-Jacobian block must give the same result.
            articulus::forward_kinematics(model, other, q.data());
            other.mark_body_poses();
            articulus::compute_jacobians(model, other);
            std::vector<T> J_cached(J.size());
            articulus::center_of_mass_jacobian(model, other, J_cached.data());
            for (std::size_t i = 0; i < J.size(); ++i) {
                expect_near(J[i], J_cached[i], scaled_tol(J_cached[i], exact),
                    name + " cached COM Jacobian");
            }

            // The joint-column rate cache gives the same COM Jacobian derivative.
            Workspace<T> rates(model);
            articulus::compute_jacobians_time_derivative(model, rates, q.data(), v.data());
            std::vector<T> dJ_rates(J.size());
            articulus::center_of_mass_jacobian_time_derivative(model, rates, dJ_rates.data());
            for (std::size_t i = 0; i < J.size(); ++i) {
                expect_near(dJ[i], dJ_rates[i], scaled_tol(dJ_rates[i], exact),
                    name + " rate-cached COM Jacobian derivative");
            }
        }

        template <class T> void test_random_trees()
        {
            for (const bool floating : { false, true }) {
                for (unsigned seed = 1; seed <= 8; ++seed) {
                    const auto tree = random_tree::make_random_tree(
                        50 * seed + (floating ? 3 : 0), floating, 8);
                    for (const bool constrained : { false, true }) {
                        const Model<T> model
                            = random_tree::build_random(tree, constrained).template cast<T>();
                        check_model(model, seed,
                            std::string("random ") + (floating ? "floating " : "fixed ")
                                + (constrained ? "mimic " : "free ") + std::to_string(seed));
                    }
                }
            }
        }

    } // namespace

    template <class T> constexpr T derivative_tol()
    {
        return std::is_same_v<T, float> ? T(5e-4) : T(1e-9);
    }

    template <class T> constexpr T difference_tol()
    {
        return std::is_same_v<T, float> ? T(5e-2) : T(2e-6);
    }

    template <class T> constexpr T fd_step()
    {
        return std::is_same_v<T, float> ? T(2e-3) : T(1e-6);
    }

    template <class T>
    std::vector<T> random_configuration_of(const articulus::Model<T>& model, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        articulus::random_configuration(model, rng, q.data());
        return q;
    }

    template <class T> std::vector<T> random_vector(std::size_t size, unsigned seed)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        std::vector<T> values(size);
        for (T& value : values) {
            value = static_cast<T>(uniform(rng));
        }
        return values;
    }

    template <class T> T dot(const std::vector<T>& a, const std::vector<T>& b)
    {
        T sum = T(0);
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    // q_bar . dq = com_bar . J_com dq, with J_com dq the center-of-mass velocity at v = dq.
    template <class T> void test_center_of_mass_vjp(const articulus::Model<T>& model)
    {
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<T> workspace(model);
        const std::vector<T> q0 = random_configuration_of(model, 9);
        const std::vector<T> dq = random_vector<T>(n, 1);
        const std::vector<T> com_bar { T(0.7), T(-0.4), T(0.2) };
        std::vector<T> q_bar(n);
        articulus::center_of_mass_vjp(model, workspace, q0.data(), com_bar.data(), q_bar.data());
        articulus::Vec3<T> com, velocity;
        articulus::center_of_mass(model, workspace, q0.data(), dq.data(), &com, &velocity);
        const T expected
            = com_bar[0] * velocity.x + com_bar[1] * velocity.y + com_bar[2] * velocity.z;
        expect_near(dot(q_bar, dq), expected, scaled_tol(expected, derivative_tol<T>()),
            "center of mass VJP");
    }

    // The primal against center_of_mass_jacobian, the tangent against differences and against the
    // time derivative at v = dq, and the VJP as its adjoint.
    template <class T> void test_center_of_mass_jacobian(const articulus::Model<T>& model)
    {
        const T deriv_tol = derivative_tol<T>();
        const T diff_tol = difference_tol<T>();
        const T step = fd_step<T>();
        const std::size_t n = static_cast<std::size_t>(model.nv());
        articulus::Workspace<T> workspace(model);
        const std::vector<T> q0 = random_configuration_of(model, 17);
        const std::vector<T> dq = random_vector<T>(n, 1);
        std::vector<T> J(n * 3), dJ(n * 3), expected(n * 3), rate(n * 3);
        articulus::center_of_mass_jacobian_jvp(
            model, workspace, q0.data(), dq.data(), J.data(), dJ.data());
        articulus::center_of_mass_jacobian(model, workspace, q0.data(), expected.data());
        articulus::center_of_mass_jacobian_time_derivative(
            model, workspace, q0.data(), dq.data(), rate.data());
        std::vector<T> direction(n), q(q0.size()), plus(n * 3), minus(n * 3);
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = step * dq[i];
        }
        articulus::integrate(model, q0.data(), direction.data(), T(1), q.data());
        articulus::center_of_mass_jacobian_jvp(model, workspace, q.data(),
            static_cast<const T*>(nullptr), plus.data(), static_cast<T*>(nullptr));
        for (std::size_t i = 0; i < n; ++i) {
            direction[i] = -step * dq[i];
        }
        articulus::integrate(model, q0.data(), direction.data(), T(1), q.data());
        articulus::center_of_mass_jacobian_jvp(model, workspace, q.data(),
            static_cast<const T*>(nullptr), minus.data(), static_cast<T*>(nullptr));
        for (std::size_t i = 0; i < n * 3; ++i) {
            expect_near(J[i], expected[i], scaled_tol(expected[i], deriv_tol),
                "the columns match center_of_mass_jacobian");
            expect_near(dJ[i], rate[i], scaled_tol(rate[i], deriv_tol),
                "J_com tangent is the rate at v = dq");
            const T fd = (plus[i] - minus[i]) / (T(2) * step);
            expect_near(dJ[i], fd, scaled_tol(fd, diff_tol), "J_com tangent");
        }
        const std::vector<T> bar = random_vector<T>(n * 3, 2);
        std::vector<T> q_bar(n);
        articulus::center_of_mass_jacobian_vjp(
            model, workspace, q0.data(), bar.data(), q_bar.data());
        const T adj = dot(bar, dJ);
        expect_near(dot(q_bar, dq), adj, scaled_tol(adj, deriv_tol), "J_com VJP is the adjoint");
    }

    template <class T> void test_center_of_mass_tangent_group(const articulus::Model<T>& model)
    {
        const T deriv_tol = derivative_tol<T>();
        const int nv = model.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const int k = 4;
        articulus::Workspace<T> workspace(model);
        articulus::JvpWorkspace<T> jvp(model);
        const std::vector<T> q0 = random_configuration_of(model, 23);
        const std::vector<T> v0 = random_vector<T>(n, 3);
        const std::vector<T> a0 = random_vector<T>(n, 4);
        const std::vector<T> dq = random_vector<T>(n * k, 5);
        const std::vector<T> dv = random_vector<T>(n * k, 6);
        const std::vector<T> da = random_vector<T>(n * k, 7);

        // center_of_mass_jacobian_jvp TangentGroup
        std::vector<T> J_group(n * 3), dJ_group(n * 3 * k);
        articulus::center_of_mass_jacobian_jvp(model, workspace, q0.data(),
            articulus::TangentGroup<T>(k).with_dq(dq.data()), J_group.data(), dJ_group.data());
        for (int j = 0; j < k; ++j) {
            std::vector<T> J_ref(n * 3), dJ_ref(n * 3);
            articulus::center_of_mass_jacobian_jvp(
                model, workspace, q0.data(), dq.data() + j * nv, J_ref.data(), dJ_ref.data());
            for (std::size_t i = 0; i < n * 3; ++i) {
                expect_near(
                    J_group[i], J_ref[i], scaled_tol(J_ref[i], deriv_tol), "J_com group primal");
                expect_near(dJ_group[static_cast<std::size_t>(j) * n * 3 + i], dJ_ref[i],
                    scaled_tol(dJ_ref[i], deriv_tol), "J_com group tangent");
            }
        }

        // center_of_mass_jvp TangentGroup (position + velocity + acceleration)
        articulus::Vec3<T> com_g, vel_g, acc_g;
        std::vector<articulus::Vec3<T>> dcom_g(k), dvel_g(k), dacc_g(k);
        articulus::center_of_mass_jvp(model, workspace, jvp, q0.data(), v0.data(), a0.data(),
            articulus::TangentGroup<T>(k).with_dq(dq.data()).with_dv(dv.data()).with_da(da.data()),
            com_g, vel_g, acc_g, dcom_g.data(), dvel_g.data(), dacc_g.data());

        // Position-only and position+velocity overloads
        articulus::Vec3<T> com_p, com_pv, vel_pv;
        std::vector<articulus::Vec3<T>> dcom_p(k), dcom_pv(k), dvel_pv(k);
        articulus::center_of_mass_jvp(model, workspace, jvp, q0.data(),
            articulus::TangentGroup<T>(k).with_dq(dq.data()), com_p, dcom_p.data());
        articulus::center_of_mass_jvp(model, workspace, jvp, q0.data(), v0.data(),
            articulus::TangentGroup<T>(k).with_dq(dq.data()).with_dv(dv.data()), com_pv, vel_pv,
            dcom_pv.data(), dvel_pv.data());

        for (int j = 0; j < k; ++j) {
            articulus::Vec3<T> com_r, vel_r, acc_r, dcom_r, dvel_r, dacc_r;
            articulus::center_of_mass_jvp(model, workspace, jvp, q0.data(), v0.data(), a0.data(),
                dq.data() + j * nv, dv.data() + j * nv, da.data() + j * nv, com_r, vel_r, acc_r,
                dcom_r, dvel_r, dacc_r);
            expect_vec_near(com_g, com_r, deriv_tol, "com group primal");
            expect_vec_near(vel_g, vel_r, deriv_tol, "com_vel group primal");
            expect_vec_near(acc_g, acc_r, deriv_tol, "com_acc group primal");
            expect_vec_near(dcom_g[j], dcom_r, deriv_tol, "dcom group");
            expect_vec_near(dvel_g[j], dvel_r, deriv_tol, "dcom_vel group");
            expect_vec_near(dacc_g[j], dacc_r, deriv_tol, "dcom_acc group");
            expect_vec_near(dcom_p[j], dcom_r, deriv_tol, "dcom pos-only group");
            expect_vec_near(dcom_pv[j], dcom_r, deriv_tol, "dcom pv group");
            expect_vec_near(dvel_pv[j], dvel_r, deriv_tol, "dcom_vel pv group");
        }
    }

    template <class T> void append_cases(TestCases& result, const std::string& suffix)
    {
        result.push_back({ "hand_checked_chain" + suffix, [] { test_hand_checked_chain<T>(); } });
        result.push_back({ "random_trees" + suffix, [] { test_random_trees<T>(); } });
        result.push_back({ "center_of_mass_vjp" + suffix,
            [] { test_center_of_mass_vjp(models::branching_tree<T>()); } });
        result.push_back({ "center_of_mass_vjp_mimic" + suffix,
            [] { test_center_of_mass_vjp(simd_mimic::make_model<T>()); } });
        result.push_back({ "center_of_mass_vjp_mimic_floating" + suffix,
            [] { test_center_of_mass_vjp(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "center_of_mass_jacobian" + suffix,
            [] { test_center_of_mass_jacobian(models::branching_tree<T>()); } });
        result.push_back({ "center_of_mass_jacobian_massive_root" + suffix, [] {
                              test_center_of_mass_jacobian(
                                  models::with_massive_root(models::branching_tree<T>()));
                          } });
        result.push_back({ "center_of_mass_vjp_massive_root" + suffix, [] {
                              test_center_of_mass_vjp(
                                  models::with_massive_root(models::branching_tree<T>()));
                          } });
        result.push_back({ "center_of_mass_jacobian_mimic" + suffix,
            [] { test_center_of_mass_jacobian(simd_mimic::make_model<T>()); } });
        result.push_back({ "center_of_mass_jacobian_mimic_floating" + suffix,
            [] { test_center_of_mass_jacobian(simd_mimic::make_model<T>(true)); } });
        result.push_back({ "center_of_mass_tangent_group" + suffix,
            [] { test_center_of_mass_tangent_group(models::branching_tree<T>()); } });
        result.push_back({ "center_of_mass_tangent_group_mimic_floating" + suffix,
            [] { test_center_of_mass_tangent_group(simd_mimic::make_model<T>(true)); } });
    }

    TestCases cases()
    {
        TestCases result;
        append_cases<double>(result, "");
        append_cases<float>(result, "<float>");
        return result;
    }

} // namespace articulus_test::scalar_center_of_mass
