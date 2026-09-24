#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/mass_matrix_inverse.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/mass_matrix_inverse.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/simd.hpp>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_derivatives
{

    // Chain with a revolute, a spherical joint and a floating base below it,
    // plus a sibling branch off the first body (Minv has fill-in between the
    // branches) and a fixed body in the middle of a chain.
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

    template <class T, int Width> void test_derivatives_match_scalar()
    {
        const articulus::Model<T> model = make_test_model<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> a(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> tau(static_cast<std::size_t>(nv) * batch_size);
        articulus::Workspace<T> scalar_workspace(model);
        articulus::DerivativeWorkspace<T> scalar_derivatives(model);

        std::vector<std::vector<T>> expected_dq(batch_size), expected_dv(batch_size),
            expected_minv(batch_size), expected_ddq(batch_size), expected_ddv(batch_size),
            expected_ddtau(batch_size), expected_acc(batch_size);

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

            std::vector<T> v_env(static_cast<std::size_t>(nv)), a_env(v_env), tau_env(v_env);
            for (int dof = 0; dof < nv; ++dof) {
                v_env[dof] = T(0.1) * T((dof * 7 + environment * 3) % 11 - 5);
                a_env[dof] = T(0.2) * T((dof * 5 + environment) % 7 - 3);
                tau_env[dof] = T(0.3) * T((dof * 3 + environment * 2) % 9 - 4);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_env[coordinate];
            }
            for (int dof = 0; dof < nv; ++dof) {
                v[static_cast<std::size_t>(dof) * batch_size + environment] = v_env[dof];
                a[static_cast<std::size_t>(dof) * batch_size + environment] = a_env[dof];
                tau[static_cast<std::size_t>(dof) * batch_size + environment] = tau_env[dof];
            }

            expected_dq[environment].resize(nv2);
            expected_dv[environment].resize(nv2);
            expected_minv[environment].resize(nv2);
            expected_ddq[environment].resize(nv2);
            expected_ddv[environment].resize(nv2);
            expected_ddtau[environment].resize(nv2);
            expected_acc[environment].resize(nv);
            articulus::rnea_derivatives(model, scalar_workspace, scalar_derivatives, q_env.data(),
                v_env.data(), a_env.data(), expected_dq[environment].data(),
                expected_dv[environment].data());
            articulus::mass_matrix_inverse(
                model, scalar_workspace, q_env.data(), expected_minv[environment].data());
            articulus::aba_derivatives(model, scalar_workspace, scalar_derivatives, q_env.data(),
                v_env.data(), tau_env.data(), expected_ddq[environment].data(),
                expected_ddv[environment].data(), expected_ddtau[environment].data(),
                expected_acc[environment].data());
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> dq(nv2 * batch_size, T(1e30)), dv(nv2 * batch_size, T(-1e30)),
            minv(nv2 * batch_size, T(1e30)), ddq(nv2 * batch_size, T(1e30)),
            ddv(nv2 * batch_size, T(1e30)), ddtau(nv2 * batch_size, T(1e30));
        std::vector<T> acc(static_cast<std::size_t>(nv) * batch_size);
        articulus::simd::rnea_derivatives(
            model, workspace, q.data(), v.data(), a.data(), dq.data(), dv.data());
        articulus::simd::mass_matrix_inverse(model, workspace, q.data(), minv.data());
        articulus::simd::aba_derivatives(model, workspace, q.data(), v.data(), tau.data(),
            ddq.data(), ddv.data(), ddtau.data(), acc.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        const auto at = [&](const std::vector<T>& values, int row, int column, int environment) {
            return values[static_cast<std::size_t>(row * nv + column) * batch_size + environment];
        };
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    const std::size_t index = static_cast<std::size_t>(row) * nv + column;
                    expect_near(at(dq, row, column, environment), expected_dq[environment][index],
                        tolerance, "SIMD dtau/dq does not match scalar");
                    expect_near(at(dv, row, column, environment), expected_dv[environment][index],
                        tolerance, "SIMD dtau/dv does not match scalar");
                    expect_near(at(minv, row, column, environment),
                        expected_minv[environment][index], tolerance,
                        "SIMD Minv does not match scalar");
                    expect_near(at(ddq, row, column, environment), expected_ddq[environment][index],
                        tolerance, "SIMD da/dq does not match scalar");
                    expect_near(at(ddv, row, column, environment), expected_ddv[environment][index],
                        tolerance, "SIMD da/dv does not match scalar");
                    expect_near(at(ddtau, row, column, environment),
                        expected_ddtau[environment][index], tolerance,
                        "SIMD da/dtau does not match scalar");
                }
            }
            for (int dof = 0; dof < nv; ++dof) {
                expect_near(acc[static_cast<std::size_t>(dof) * batch_size + environment],
                    expected_acc[environment][dof], tolerance,
                    "SIMD ABA-derivative acceleration does not match scalar");
            }
        }
    }

    void run()
    {
        test_derivatives_match_scalar<float, articulus::simd::native_width_v<float>>();
        test_derivatives_match_scalar<double, articulus::simd::native_width_v<double>>();
        test_derivatives_match_scalar<double, 1>();
    }

} // namespace articulus_test::simd_derivatives
