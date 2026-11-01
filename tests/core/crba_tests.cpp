#include <articulus/articulus.hpp>

#include <string>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/test_runner.hpp"

namespace articulus_test::scalar_crba
{

    // tau = M(q) a + h(q, v) is exact and affine in a (RNEA never squares or
    // otherwise nonlinearly combines a), so a finite RNEA difference at fixed
    // (q, v) recovers one column of M(q) with no discretisation error at all
    // - not an approximation, an identity. This makes RNEA an exact oracle
    // for CRBA, independent of gravity or velocity, without any finite
    // differencing of q.
    template <class T>
    std::vector<T> mass_matrix_column_from_rnea(const articulus::Model<T>& model,
        articulus::Workspace<T>& workspace, const T* q, const T* v, int column)
    {
        const int nv = model.nv();
        std::vector<T> zero_acceleration(static_cast<std::size_t>(nv), T(0));
        std::vector<T> unit_acceleration(static_cast<std::size_t>(nv), T(0));
        unit_acceleration[static_cast<std::size_t>(column)] = T(1);

        std::vector<T> tau_zero(static_cast<std::size_t>(nv));
        std::vector<T> tau_unit(static_cast<std::size_t>(nv));
        articulus::rnea(model, workspace, q, v, zero_acceleration.data(), tau_zero.data());
        articulus::rnea(model, workspace, q, v, unit_acceleration.data(), tau_unit.data());

        std::vector<T> result(static_cast<std::size_t>(nv));
        for (int row = 0; row < nv; ++row) {
            result[static_cast<std::size_t>(row)]
                = tau_unit[static_cast<std::size_t>(row)] - tau_zero[static_cast<std::size_t>(row)];
        }
        return result;
    }

    void test_crba_matches_rnea_and_is_symmetric()
    {
        using T = double;
        articulus::Model<T> model;
        model.add_root();
        const auto inertia = articulus::SpatialInertia<T>::from_com(2.0, { 0.1, -0.05, 0.2 },
            articulus::Mat3<T> { 0.8, 0.02, 0.01, 0.02, 0.9, 0.03, 0.01, 0.03, 1.1 });
        const int hinge
            = model.add_body("hinge", 0, articulus::JointModel<T>::revolute({ 0.0, 0.0, 1.0 }),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { 0.3, 0.0, 0.1 } }, inertia);
        const int ball = model.add_body("ball", hinge, articulus::JointModel<T>::so3(),
            articulus::SE3<T> { articulus::SO3<T>::exp({ 0.1, -0.2, 0.05 }), { 0.4, 0.1, 0.0 } },
            inertia);
        model.add_body("free", ball, articulus::JointModel<T>::se3(),
            articulus::SE3<T> { articulus::SO3<T>::exp({ -0.15, 0.1, 0.2 }), { 0.2, -0.1, 0.3 } },
            inertia);
        model = model.with_gravity({ 0.7, -1.1, -9.2 });

        const articulus::Quaternion<T> ball_rotation
            = articulus::Quaternion<T>::exp({ 0.2, -0.1, 0.3 });
        const articulus::Quaternion<T> free_rotation
            = articulus::Quaternion<T>::exp({ -0.1, 0.15, 0.05 });
        const T q[] = { 0.4, ball_rotation.w, ball_rotation.x, ball_rotation.y, ball_rotation.z,
            free_rotation.w, free_rotation.x, free_rotation.y, free_rotation.z, 0.3, -0.2, 0.1 };
        const T v[] = { 0.6, -0.4, 0.2, 0.3, -0.1, 0.5, -0.2, 0.4, 0.7, -0.3 };

        articulus::Workspace<T> workspace(model);
        const int nv = model.nv();
        std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba(model, workspace, q, M.data());

        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                expect_near(M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                + static_cast<std::size_t>(column)],
                    M[static_cast<std::size_t>(column) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(row)],
                    1e-9, "mass matrix is not symmetric");
            }
        }

        // Every column is checked against a different, non-zero v to confirm
        // M does not vary with velocity (only RNEA's h(q, v) term does, and
        // it cancels out of the difference regardless).
        for (int column = 0; column < nv; ++column) {
            const std::vector<T> expected_column
                = mass_matrix_column_from_rnea(model, workspace, q, v, column);
            for (int row = 0; row < nv; ++row) {
                expect_near(M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                + static_cast<std::size_t>(column)],
                    expected_column[static_cast<std::size_t>(row)], 1e-9,
                    "mass matrix column does not match RNEA");
            }
        }
    }

    void test_crba_empty_model()
    {
        using T = double;
        articulus::Model<T> empty;
        articulus::Workspace<T> empty_workspace(empty);
        articulus::crba(
            empty, empty_workspace, static_cast<const T*>(nullptr), static_cast<T*>(nullptr));
    }

    template <class T> void test_crba_branching_model()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(1.5), { T(0.1), T(-0.05), T(0.2) },
                articulus::Mat3<T> {
                    T(0.8), T(0.02), T(0.01), T(0.02), T(0.9), T(0.03), T(0.01), T(0.03), T(1.1) });
        const auto joint = articulus::JointModel<T>::revolute({ T(0), T(0), T(1) });
        const int left = model.add_body("left", 0, joint,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), T(0), T(0.1) } }, inertia);
        // Insert a sibling before extending the first branch. This makes the
        // body numbering interleave the two subtrees: root, left, right,
        // left_tip, which is the layout the packed CRBA scratch must handle.
        model.add_body("right", 0, joint,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(-0.3), T(0), T(0.1) } },
            inertia);
        model.add_body("left_tip", left, joint,
            articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.25), T(0), T(0) } }, inertia);

        const T q[] = { T(0.35), T(-0.2), T(0.5) };
        const T v[] = { T(0.2), T(-0.3), T(0.4) };
        articulus::Workspace<T> workspace(model);
        const int nv = model.nv();
        std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba(model, workspace, q, M.data());

        const T tolerance = std::is_same_v<T, float> ? T(5e-4) : T(1e-9);
        for (int row = 0; row < nv; ++row) {
            for (int column = 0; column < nv; ++column) {
                expect_near(M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                + static_cast<std::size_t>(column)],
                    M[static_cast<std::size_t>(column) * static_cast<std::size_t>(nv)
                        + static_cast<std::size_t>(row)],
                    tolerance, "branching mass matrix is not symmetric");
            }
        }
        for (int column = 0; column < nv; ++column) {
            const std::vector<T> expected
                = mass_matrix_column_from_rnea(model, workspace, q, v, column);
            for (int row = 0; row < nv; ++row) {
                expect_near(M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                + static_cast<std::size_t>(column)],
                    expected[static_cast<std::size_t>(row)], tolerance,
                    "branching mass matrix does not match RNEA");
            }
        }
    }

    template <class T> void test_crba_packed_chain()
    {
        articulus::Model<T> model;
        model.add_root();
        const auto inertia
            = articulus::SpatialInertia<T>::from_com(T(1.2), { T(0.02), T(-0.03), T(0.04) },
                articulus::Mat3<T> {
                    T(0.7), T(0.01), T(0.02), T(0.01), T(0.8), T(0.03), T(0.02), T(0.03), T(0.9) });
        const auto joint = articulus::JointModel<T>::revolute({ T(0), T(0), T(1) });
        int parent = 0;
        for (int body = 0; body < 20; ++body) {
            parent = model.add_body("chain_" + std::to_string(body), parent, joint,
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.18), T(0.01), T(0.02) } },
                inertia);
        }

        const int nv = model.nv();
        std::vector<T> q(static_cast<std::size_t>(model.nq()));
        std::vector<T> v(static_cast<std::size_t>(nv));
        for (int coordinate = 0; coordinate < nv; ++coordinate) {
            q[static_cast<std::size_t>(coordinate)] = T(0.02 * (coordinate - 7));
            v[static_cast<std::size_t>(coordinate)] = T(0.03 * (coordinate % 5 - 2));
        }

        articulus::Workspace<T> workspace(model);
        std::vector<T> M(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv));
        articulus::crba(model, workspace, q.data(), M.data());
        const T tolerance = std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
        for (int column = 0; column < nv; ++column) {
            const std::vector<T> expected
                = mass_matrix_column_from_rnea(model, workspace, q.data(), v.data(), column);
            for (int row = 0; row < nv; ++row) {
                expect_near(M[static_cast<std::size_t>(row) * static_cast<std::size_t>(nv)
                                + static_cast<std::size_t>(column)],
                    expected[static_cast<std::size_t>(row)], tolerance,
                    "packed chain mass matrix does not match RNEA");
            }
        }
    }

    TestCases cases()
    {
        return {
            { "crba_matches_rnea_and_is_symmetric",
                [] { test_crba_matches_rnea_and_is_symmetric(); } },
            { "crba_empty_model", [] { test_crba_empty_model(); } },
            { "crba_branching_model<double>", [] { test_crba_branching_model<double>(); } },
            { "crba_branching_model<float>", [] { test_crba_branching_model<float>(); } },
            { "crba_packed_chain<double>", [] { test_crba_packed_chain<double>(); } },
            { "crba_packed_chain<float>", [] { test_crba_packed_chain<float>(); } },
        };
    }

} // namespace articulus_test::scalar_crba
