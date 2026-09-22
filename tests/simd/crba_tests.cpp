#include <articulus/algorithm/crba.hpp>
#include <articulus/simd.hpp>

#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_crba
{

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
        model.set_gravity({ T(0.7), T(-1.1), T(-9.2) });
        return model;
    }

    // The scalar backend is already validated against RNEA (see
    // tests/core/crba_tests.cpp); using it as the oracle here isolates what
    // this test actually needs to check: that the SIMD backend's packed
    // recursion and batched output layout agree with the scalar one, across
    // a batch wide enough to exercise a partial trailing pack (batch_size =
    // Width + 1).
    template <class T, int Width> void test_crba_batch_matches_scalar()
    {
        const articulus::Model<T> model = make_test_model<T>();
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();

        articulus::BatchState<T> state(model, batch_size);
        articulus::Workspace<T> scalar_workspace(model);
        std::vector<std::vector<T>> expected_M(static_cast<std::size_t>(batch_size));

        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::neutral(model, q.data());
            const auto ball_rotation = articulus::Quaternion<T>::exp(
                { T(0.05) * scale, T(-0.03) * scale, T(0.02) * scale });
            const auto free_rotation = articulus::Quaternion<T>::exp(
                { T(-0.02) * scale, T(0.04) * scale, T(0.01) * scale });
            q[0] = T(0.1) * scale;
            q[1] = ball_rotation.w;
            q[2] = ball_rotation.x;
            q[3] = ball_rotation.y;
            q[4] = ball_rotation.z;
            q[5] = free_rotation.w;
            q[6] = free_rotation.x;
            q[7] = free_rotation.y;
            q[8] = free_rotation.z;
            q[9] = T(0.03) * scale;
            q[10] = T(-0.02) * scale;
            q[11] = T(0.01) * scale;
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_at(coordinate)[environment] = q[coordinate];
            }

            std::vector<T> M(static_cast<std::size_t>(nv) * nv);
            articulus::crba(model, scalar_workspace, q.data(), M.data());
            expected_M[static_cast<std::size_t>(environment)] = std::move(M);
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual_M(static_cast<std::size_t>(nv) * nv * batch_size);
        articulus::simd::crba(model, workspace, state.q.data(), actual_M.data());

        const T tolerance = std::is_same_v<T, float> ? T(2e-4) : T(1e-9);
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int row = 0; row < nv; ++row) {
                for (int column = 0; column < nv; ++column) {
                    const T actual = actual_M[static_cast<std::size_t>(row * nv + column)
                            * static_cast<std::size_t>(batch_size)
                        + static_cast<std::size_t>(environment)];
                    const T expected = expected_M[static_cast<std::size_t>(environment)]
                                                 [static_cast<std::size_t>(row) * nv + column];
                    expect_near(
                        actual, expected, tolerance, "SIMD CRBA does not match scalar CRBA");
                }
            }
        }
    }

    void run()
    {
        test_crba_batch_matches_scalar<float, articulus::simd::native_width_v<float>>();
        test_crba_batch_matches_scalar<double, articulus::simd::native_width_v<double>>();
    }

} // namespace articulus_test::simd_crba
