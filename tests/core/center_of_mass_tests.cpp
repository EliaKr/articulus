#include <articulus/articulus.hpp>

#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/random_tree_model.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_center_of_mass
{

    using T = double;
    using articulus::Model;
    using articulus::Vec3;
    using articulus::Workspace;

    namespace
    {

        void expect_vec_near(
            const Vec3<T>& x, const Vec3<T>& y, T tolerance, const std::string& message)
        {
            expect_near(x.x, y.x, tolerance, message + " x");
            expect_near(x.y, y.y, tolerance, message + " y");
            expect_near(x.z, y.z, tolerance, message + " z");
        }

        std::vector<T> integrated(const Model<T>& model, const T* q, const T* v, T dt)
        {
            std::vector<T> next(static_cast<std::size_t>(model.nq()));
            articulus::integrate(model, q, v, dt, next.data());
            return next;
        }

        // Center of mass from the bodies' world poses, without the library routine.
        Vec3<T> brute_force_com(const Model<T>& model, Workspace<T>& workspace, const T* q)
        {
            articulus::forward_kinematics(model, workspace, q);
            Vec3<T> moment { 0, 0, 0 };
            T mass = 0;
            for (int body = 1; body < model.num_bodies(); ++body) {
                const auto& inertia = model.inertia()[body];
                const auto& pose = workspace.pose[body];
                moment += (pose.translation + pose.rotation.act(inertia.center)) * inertia.mass;
                mass += inertia.mass;
            }
            return moment / mass;
        }

        void test_hand_checked_chain()
        {
            // Hinge about z at the origin, one 2 kg link with its COM 1 m along x, and a
            // 1 kg link on a second hinge one meter further with the COM at its origin.
            Model<T> model;
            model.add_root();
            const auto inertia = [](T m, T cx) {
                return articulus::SpatialInertia<T>::from_com(
                    m, { cx, 0, 0 }, articulus::Mat3<T>::identity() * 0.01);
            };
            model.add_body("a", 0, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T>::identity(), inertia(2.0, 1.0));
            model.add_body("b", 1, articulus::JointModel<T>::revolute({ 0, 0, 1 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { 1, 0, 0 } },
                inertia(1.0, 0.0));
            expect_near(articulus::total_mass(model), 3.0, 1e-15, "total mass");

            const T q[] = { 0.0, 0.0 };
            const T v[] = { 1.0, 2.0 };
            const T a[] = { 0.5, -1.0 };
            Workspace<T> workspace(model);
            Vec3<T> com, vcom, acom;
            articulus::center_of_mass(model, workspace, q, v, a, &com, &vcom, &acom);
            // Link a's COM is at x = 1 and link b's COM sits on the second hinge at x = 1.
            expect_vec_near(com, { 1, 0, 0 }, 1e-14, "COM at the zero configuration");
            // The second hinge adds no lever arm, so the COM moves like a point of link a at
            // radius 1: velocity w r, acceleration alpha r - w^2 r with w = 1, alpha = 0.5.
            expect_vec_near(vcom, { 0, 1, 0 }, 1e-14, "COM velocity");
            expect_vec_near(acom, { -1, 0.5, 0 }, 1e-14, "COM acceleration");

            T J[6];
            articulus::center_of_mass_jacobian(model, workspace, q, J);
            // Column 0 moves the whole chain (0, 1, 0); column 1 only rotates link b about its COM.
            expect_near(J[0], 0.0, 1e-14, "J(0,0)");
            expect_near(J[1], 1.0, 1e-14, "J(1,0)");
            expect_near(J[2], 0.0, 1e-14, "J(2,0)");
            expect_near(J[3], 0.0, 1e-14, "J(0,1)");
            expect_near(J[4], 0.0, 1e-14, "J(1,1)");
            expect_near(J[5], 0.0, 1e-14, "J(2,1)");
        }

        void check_model(const Model<T>& model, unsigned seed, const std::string& name)
        {
            const int nv = model.nv();
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<T> u(-1.0, 1.0);
            std::vector<T> q(static_cast<std::size_t>(model.nq()));
            articulus::random_configuration(model, rng, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv)), a(static_cast<std::size_t>(nv));
            for (int i = 0; i < nv; ++i) {
                v[static_cast<std::size_t>(i)] = u(rng);
                a[static_cast<std::size_t>(i)] = u(rng);
            }
            constexpr T h = 1e-6;
            constexpr T tolerance = 2e-6;

            Workspace<T> workspace(model), other(model);
            expect_near(
                articulus::total_mass(model),
                [&] {
                    T m = 0;
                    for (int i = 1; i < model.num_bodies(); ++i) {
                        m += model.inertia()[i].mass;
                    }
                    return m;
                }(),
                1e-13, name + " total mass");

            // Position, velocity and acceleration.
            Vec3<T> com, vcom, acom;
            articulus::center_of_mass(
                model, workspace, q.data(), v.data(), a.data(), &com, &vcom, &acom);
            expect_vec_near(com, brute_force_com(model, other, q.data()), 1e-12, name + " COM");
            Vec3<T> com_only;
            articulus::center_of_mass(model, workspace, q.data(), &com_only);
            expect_vec_near(com_only, com, 1e-14, name + " COM overload");
            Vec3<T> com2, vcom2;
            articulus::center_of_mass(model, workspace, q.data(), v.data(), &com2, &vcom2);
            expect_vec_near(vcom2, vcom, 1e-14, name + " COM velocity overload");

            const auto q_plus = integrated(model, q.data(), v.data(), h);
            const auto q_minus = integrated(model, q.data(), v.data(), -h);
            Vec3<T> com_plus, com_minus;
            articulus::center_of_mass(model, workspace, q_plus.data(), &com_plus);
            articulus::center_of_mass(model, workspace, q_minus.data(), &com_minus);
            expect_vec_near(
                vcom, (com_plus - com_minus) / (2 * h), tolerance, name + " vcom vs FD");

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
                acom, (vcom_plus - vcom_minus) / (2 * h), tolerance, name + " acom vs FD");

            // Jacobian and its time derivative.
            std::vector<T> J(3 * static_cast<std::size_t>(nv)), dJ(J.size());
            articulus::center_of_mass_jacobian(model, workspace, q.data(), J.data());
            articulus::forward_velocities(model, workspace, q.data(), v.data());
            articulus::center_of_mass_jacobian_time_derivative(model, workspace, dJ.data());
            std::vector<T> dJ_direct(J.size());
            articulus::center_of_mass_jacobian_time_derivative(
                model, other, q.data(), v.data(), dJ_direct.data());
            for (std::size_t i = 0; i < dJ.size(); ++i) {
                expect_near(dJ[i], dJ_direct[i], 1e-14, name + " cached vs direct dJ");
            }

            Vec3<T> jv { 0, 0, 0 }, ja { 0, 0, 0 }, djv { 0, 0, 0 };
            for (int k = 0; k < nv; ++k) {
                const Vec3<T> column { J[3 * k], J[3 * k + 1], J[3 * k + 2] };
                const Vec3<T> derivative { dJ[3 * k], dJ[3 * k + 1], dJ[3 * k + 2] };
                jv += column * v[static_cast<std::size_t>(k)];
                ja += column * a[static_cast<std::size_t>(k)];
                djv += derivative * v[static_cast<std::size_t>(k)];
            }
            expect_vec_near(jv, vcom, 1e-11, name + " J v = vcom");
            expect_vec_near(ja + djv, acom, 1e-11, name + " J a + dJ v = acom");

            std::vector<T> J_plus(J.size()), J_minus(J.size());
            articulus::center_of_mass_jacobian(model, workspace, q_plus.data(), J_plus.data());
            articulus::center_of_mass_jacobian(model, workspace, q_minus.data(), J_minus.data());
            for (std::size_t i = 0; i < J.size(); ++i) {
                expect_near(
                    dJ[i], (J_plus[i] - J_minus[i]) / (2 * h), tolerance, name + " dJ vs FD (COM)");
            }

            // A cached joint-Jacobian block must give the same result.
            articulus::forward_kinematics(model, other, q.data());
            other.mark_body_poses();
            articulus::compute_jacobians(model, other);
            std::vector<T> J_cached(J.size());
            articulus::center_of_mass_jacobian(model, other, J_cached.data());
            for (std::size_t i = 0; i < J.size(); ++i) {
                expect_near(J[i], J_cached[i], 1e-13, name + " cached COM Jacobian");
            }

            // The joint-column rate cache gives the same COM Jacobian derivative.
            Workspace<T> rates(model);
            articulus::compute_jacobians_time_derivative(model, rates, q.data(), v.data());
            std::vector<T> dJ_rates(J.size());
            articulus::center_of_mass_jacobian_time_derivative(model, rates, dJ_rates.data());
            for (std::size_t i = 0; i < J.size(); ++i) {
                expect_near(
                    dJ[i], dJ_rates[i], 1e-13, name + " rate-cached COM Jacobian derivative");
            }
        }

        void test_random_trees()
        {
            for (const bool floating : { false, true }) {
                for (unsigned seed = 1; seed <= 8; ++seed) {
                    const auto tree = random_tree::make_random_tree(
                        50 * seed + (floating ? 3 : 0), floating, 8);
                    for (const bool constrained : { false, true }) {
                        const Model<T> model = random_tree::build_random(tree, constrained);
                        check_model(model, seed,
                            std::string("random ") + (floating ? "floating " : "fixed ")
                                + (constrained ? "mimic " : "free ") + std::to_string(seed));
                    }
                }
            }
        }

    } // namespace

    TestCases cases()
    {
        return {
            { "hand_checked_chain", [] { test_hand_checked_chain(); } },
            { "random_trees", [] { test_random_trees(); } },
        };
    }

} // namespace articulus_test::scalar_center_of_mass
