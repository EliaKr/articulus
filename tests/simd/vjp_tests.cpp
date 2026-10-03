#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/crba_vjp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/crba_vjp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/simd.hpp>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_vjp
{

    // Same shape as simd_jvp::make_test_model: a revolute, a spherical joint
    // and a floating (SE3) body below it, plus a sibling branch (so the VJP's
    // backward/forward passes exercise more than one child per body) and a
    // fixed body in the middle of a chain.
    template <class T> articulus::Model<T> make_test_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(2.0), { T(0.1), T(-0.05), T(0.2) },
                articulus::Mat3<T> {
                    T(0.8), T(0.02), T(0.01), T(0.02), T(0.9), T(0.03), T(0.01), T(0.03), T(1.1) });
        const int hinge = model.add_body("hinge", 0,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0.1) } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.1), T(-0.2), T(0.05) }), { T(0.4), T(0.1), T(0) } },
            inertia);
        model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(-0.15), T(0.1), T(0.2) }), { T(0.2), T(-0.1), T(0.3) } },
            inertia);
        const int side = model.add_body("side", hinge,
            articulus::JointModel<T>::revolute({ T(0), T(1), T(0) }),
            articulus::SE3<T> {
                articulus::SO3<T>::exp({ T(0.2), T(0), T(-0.1) }), { T(-0.2), T(0.1), T(0.1) } },
            inertia);
        const int fixed = model.add_body("fixed", side, articulus::JointModel<T>::fixed(),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.1), T(0.2), T(0) } }, inertia);
        model.add_body("tip", fixed, articulus::JointModel<T>::revolute({ T(1), T(0), T(0) }),
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0), T(0.2), T(0.1) } }, inertia);
        model.set_gravity({ T(0.7), T(-1.1), T(-9.2) });
        return model;
    }

    template <class T, int Width> void test_vjp_match_scalar()
    {
        const articulus::Model<T> model = make_test_model<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size), tau_in(v), tau_bar(v),
            a_bar(v);
        articulus::Workspace<T> scalar_workspace(model);
        articulus::VjpWorkspace<T> scalar_vjp(model);

        struct Expected
        {
            std::vector<T> tau, q_bar, v_bar, a_bar_out, qddot, tau_bar_out, q_bar2, v_bar2;
        };
        std::vector<Expected> expected(static_cast<std::size_t>(batch_size));

        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            std::vector<T> q_env(static_cast<std::size_t>(nq));
            articulus::neutral(model, q_env.data());
            const auto ball_rotation = articulus::Quaternion<T>::exp(
                { T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
            const auto free_rotation = articulus::Quaternion<T>::exp(
                { T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
            q_env[0] = T(0.1) * scale;
            q_env[1] = ball_rotation.w;
            q_env[2] = ball_rotation.x;
            q_env[3] = ball_rotation.y;
            q_env[4] = ball_rotation.z;
            q_env[5] = free_rotation.w;
            q_env[6] = free_rotation.x;
            q_env[7] = free_rotation.y;
            q_env[8] = free_rotation.z;
            q_env[9] = T(0.03) * scale;
            q_env[10] = T(-0.02) * scale;
            q_env[11] = T(0.01) * scale;
            q_env[12] = T(-0.2) * scale;
            q_env[13] = T(0.15) * scale;

            std::vector<T> v_env(static_cast<std::size_t>(nv)), tau_in_env(v_env),
                tau_bar_env(v_env), a_bar_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
                tau_in_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                tau_bar_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
                a_bar_env[dof] = T(0.25) * T((dof * 11 + environment * 7) % 13 - 6);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                v[idx] = v_env[dof];
                tau_in[idx] = tau_in_env[dof];
                tau_bar[idx] = tau_bar_env[dof];
                a_bar[idx] = a_bar_env[dof];
            }
            Expected& e = expected[static_cast<std::size_t>(environment)];
            e.tau.resize(static_cast<std::size_t>(nv));
            e.q_bar.resize(static_cast<std::size_t>(nv));
            e.v_bar.resize(static_cast<std::size_t>(nv));
            e.a_bar_out.resize(static_cast<std::size_t>(nv));
            e.qddot.resize(static_cast<std::size_t>(nv));
            e.tau_bar_out.resize(static_cast<std::size_t>(nv));
            e.q_bar2.resize(static_cast<std::size_t>(nv));
            e.v_bar2.resize(static_cast<std::size_t>(nv));
            std::vector<T> a_env(static_cast<std::size_t>(nv), T(0));
            articulus::rnea_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), v_env.data(),
                a_env.data(), tau_bar_env.data(), e.tau.data(), e.q_bar.data(), e.v_bar.data(),
                e.a_bar_out.data());
            articulus::aba_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), v_env.data(),
                tau_in_env.data(), a_bar_env.data(), e.qddot.data(), e.tau_bar_out.data(),
                e.q_bar2.data(), e.v_bar2.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> tau_out(v), q_bar_out(v), v_bar_out(v), a_bar_out(v);
        std::vector<T> a_zero(v.size(), T(0));
        articulus::simd::rnea_vjp(model, workspace, q.data(), v.data(), a_zero.data(),
            tau_bar.data(), tau_out.data(), q_bar_out.data(), v_bar_out.data(), a_bar_out.data());

        std::vector<T> qddot(v), tau_bar_out(v), q_bar_out2(v), v_bar_out2(v);
        articulus::simd::aba_vjp(model, workspace, q.data(), v.data(), tau_in.data(), a_bar.data(),
            qddot.data(), tau_bar_out.data(), q_bar_out2.data(), v_bar_out2.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                expect_near(tau_out[idx], e.tau[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp tau does not match scalar");
                expect_near(q_bar_out[idx], e.q_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp q_bar does not match scalar");
                expect_near(v_bar_out[idx], e.v_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp v_bar does not match scalar");
                expect_near(a_bar_out[idx], e.a_bar_out[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD rnea_vjp a_bar does not match scalar");
                expect_near(qddot[idx], e.qddot[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_vjp qddot does not match scalar");
                expect_near(tau_bar_out[idx], e.tau_bar_out[static_cast<std::size_t>(dof)],
                    tolerance, "SIMD aba_vjp tau_bar does not match scalar");
                expect_near(q_bar_out2[idx], e.q_bar2[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_vjp q_bar does not match scalar");
                expect_near(v_bar_out2[idx], e.v_bar2[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD aba_vjp v_bar does not match scalar");
            }
        }
    }

    template <class T, int Width> void test_crba_vjp_match_scalar()
    {
        const articulus::Model<T> model = make_test_model<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> x(static_cast<std::size_t>(nv) * batch_size), y_bar(x);

        struct Expected
        {
            std::vector<T> y, q_bar, x_bar, z, qz_bar, xz_bar;
        };
        std::vector<Expected> expected(static_cast<std::size_t>(batch_size));

        articulus::Workspace<T> scalar_workspace(model);
        articulus::VjpWorkspace<T> scalar_vjp(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            std::vector<T> q_env(static_cast<std::size_t>(nq));
            articulus::neutral(model, q_env.data());
            q_env[0] = T(0.1) * scale;
            q_env[9] = T(0.03) * scale;
            q_env[10] = T(-0.02) * scale;
            q_env[12] = T(-0.2) * scale;
            q_env[13] = T(0.15) * scale;

            std::vector<T> x_env(static_cast<std::size_t>(nv)), y_bar_env(x_env);
            for (int dof = 0; dof < nv; ++dof) {
                x_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                y_bar_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                x[idx] = x_env[dof];
                y_bar[idx] = y_bar_env[dof];
            }

            Expected& e = expected[static_cast<std::size_t>(environment)];
            e.y.resize(static_cast<std::size_t>(nv));
            e.q_bar.resize(static_cast<std::size_t>(nv));
            e.x_bar.resize(static_cast<std::size_t>(nv));
            e.z.resize(static_cast<std::size_t>(nv));
            e.qz_bar.resize(static_cast<std::size_t>(nv));
            e.xz_bar.resize(static_cast<std::size_t>(nv));
            articulus::crba_mvp_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), x_env.data(),
                y_bar_env.data(), e.y.data(), e.q_bar.data(), e.x_bar.data());
            articulus::crba_vjp(model, scalar_workspace, scalar_vjp, q_env.data(), x_env.data(),
                y_bar_env.data(), e.z.data(), e.qz_bar.data(), e.xz_bar.data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> y(x), q_bar(x), x_bar(x);
        articulus::simd::crba_mvp_vjp(model, workspace, q.data(), x.data(), y_bar.data(), y.data(),
            q_bar.data(), x_bar.data());

        std::vector<T> z(x), qz_bar(x), xz_bar(x);
        articulus::simd::crba_vjp(model, workspace, q.data(), x.data(), y_bar.data(), z.data(),
            qz_bar.data(), xz_bar.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            const Expected& e = expected[static_cast<std::size_t>(environment)];
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t idx = static_cast<std::size_t>(dof) * batch_size + environment;
                expect_near(y[idx], e.y[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_mvp_vjp y does not match scalar");
                expect_near(q_bar[idx], e.q_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_mvp_vjp q_bar does not match scalar");
                expect_near(x_bar[idx], e.x_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_mvp_vjp x_bar does not match scalar");
                expect_near(z[idx], e.z[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_vjp z does not match scalar");
                expect_near(qz_bar[idx], e.qz_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_vjp q_bar does not match scalar");
                expect_near(xz_bar[idx], e.xz_bar[static_cast<std::size_t>(dof)], tolerance,
                    "SIMD crba_vjp x_bar does not match scalar");
            }
        }
    }

    void run()
    {
        test_vjp_match_scalar<float, articulus::simd::native_width_v<float>>();
        test_vjp_match_scalar<double, articulus::simd::native_width_v<double>>();
        test_vjp_match_scalar<double, 1>();
        test_crba_vjp_match_scalar<float, articulus::simd::native_width_v<float>>();
        test_crba_vjp_match_scalar<double, articulus::simd::native_width_v<double>>();
        test_crba_vjp_match_scalar<double, 1>();
    }

} // namespace articulus_test::simd_vjp
