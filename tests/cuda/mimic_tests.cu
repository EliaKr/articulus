#include <articulus/cuda.hpp>

#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/mass_matrix_inverse.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <random>
#include <type_traits>
#include <vector>

#include "../support/assertions.hpp"
#include "../support/batched_external_forces.hpp"
using articulus_test::expect_near;

namespace
{

    // A tree with a 6-DoF joint between a leader and its follower, two overlapping clusters,
    // followers in sibling branches, and a leader that is not an ancestor of its follower.
    template <class T> articulus::Model<T> make_mimic_model(bool floating = false)
    {
        using articulus::JointModel;
        using articulus::SE3;
        using articulus::SO3;
        using articulus::SpatialInertia;
        using articulus::Vec3;
        const auto place
            = [](T x, T y, T z) { return SE3<T> { SO3<T>::identity(), Vec3<T> { x, y, z } }; };
        const auto link = [](T m, T cx, T cy) {
            return SpatialInertia<T>::from_com(
                m, { cx, cy, T(0.05) }, articulus::Mat3<T>::identity() * T(0.02));
        };
        articulus::Model<T> model;
        // With a floating base every body index shifts by one and the base carries the tree.
        const int o = floating ? 1 : 0;
        const auto P = [&](int p) { return p == 0 ? o : p + o; };
        if (floating) {
            model.add_free_floating_base("base", link(T(2.0), T(0.05), T(0.0)));
        } else {
            model.add_root();
        }
        model.add_body("j1", P(0), JointModel<T>::revolute({ 0, 0, 1 }), place(0, 0, T(0.1)),
            link(T(1.0), T(0.1), T(0.0)));
        model.add_body("j2", P(1), JointModel<T>::revolute({ 0, 1, 0 }), place(T(0.2), 0, 0),
            link(T(0.9), T(0.0), T(0.1)));
        model.add_body("j3", P(2), JointModel<T>::se3(), place(T(0.1), T(0.1), 0),
            link(T(0.7), T(0.05), T(0.0)));
        model.add_body("j4", P(3), JointModel<T>::revolute({ 1, 0, 0 }), place(T(0.1), 0, T(0.2)),
            link(T(0.6), T(0.0), T(0.05)));
        model.add_mimic_body("f5", P(4), JointModel<T>::prismatic({ 0, 0, 1 }),
            place(0, T(0.1), T(0.1)), 1 + o, T(0.8), T(-0.1), link(T(0.4), T(0.02), T(0.03)));
        model.add_body("j6", P(1), JointModel<T>::revolute({ 0, 1, 0 }), place(T(-0.2), 0, 0),
            link(T(0.8), T(0.0), T(0.1)));
        model.add_mimic_body("f7", P(6), JointModel<T>::revolute({ 0, 0, 1 }), place(0, T(0.2), 0),
            4 + o, T(-1.3), T(0.2), link(T(0.5), T(0.02), T(0.03)));
        model.add_mimic_body("f8", P(2), JointModel<T>::revolute({ 1, 0, 0 }),
            place(T(0.1), 0, T(0.1)), 4 + o, T(0.6), T(0.0), link(T(0.3), T(0.02), T(0.03)));
        model.add_body("j9", P(8), JointModel<T>::revolute({ 0, 1, 0 }), place(0, 0, T(0.2)),
            link(T(0.3), T(0.0), T(0.05)));
        model.add_frame("tool", 9 + o, place(T(0.1), 0, 0));
        model.set_gravity({ T(0.4), T(-0.7), T(-9.6) });
        return model;
    }

    template <class T> void test_cuda_mimic_matches_scalar(bool floating = false)
    {
        const articulus::Model<T> model = make_mimic_model<T>(floating);
        const int batch_size = 37;
        const int nq = model.nq();
        const int nv = model.nv();
        const int bodies = model.num_bodies();
        const std::size_t nv2 = static_cast<std::size_t>(nv) * nv;
        const int jacobian_body = bodies - 1;

        articulus::Workspace<T> workspace(model);
        articulus::DerivativeWorkspace<T> derivatives(model);
        articulus::BatchState<T> state(model, batch_size);
        std::vector<T> external(static_cast<std::size_t>(6) * bodies * batch_size);

        std::vector<articulus::SE3<T>> e_pose(static_cast<std::size_t>(bodies) * batch_size);
        std::vector<T> e_jacobian(static_cast<std::size_t>(6) * nv * batch_size);
        std::vector<T> e_rnea(static_cast<std::size_t>(nv) * batch_size), e_aba(e_rnea.size()),
            e_acc(e_rnea.size());
        std::vector<T> e_M(nv2 * batch_size), e_minv(e_M), e_dq(e_M), e_dv(e_M), e_ddq(e_M),
            e_ddv(e_M), e_ddtau(e_M);

        std::mt19937_64 rng(3);
        std::uniform_real_distribution<T> uniform(T(-0.6), T(0.6));
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q(static_cast<std::size_t>(nq));
            articulus::random_configuration(model, rng, q.data());
            std::vector<T> v(static_cast<std::size_t>(nv)), a(v), tau(v);
            for (int dof = 0; dof < nv; ++dof) {
                v[dof] = uniform(rng);
                a[dof] = uniform(rng);
                tau[dof] = uniform(rng);
                state.v_at(dof)[environment] = v[dof];
                state.a_at(dof)[environment] = a[dof];
                state.tau_at(dof)[environment] = tau[dof];
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_at(coordinate)[environment] = q[coordinate];
            }
            std::vector<articulus::SpatialForce<T>> external_env(static_cast<std::size_t>(bodies));
            external_env[static_cast<std::size_t>(bodies - 1)]
                = { { T(0.3), T(-0.2), T(0.1) }, { T(1.0), T(0.5), T(-0.7) } };
            for (int body = 0; body < bodies; ++body) {
                articulus_test::set_batched_external_force(external, body, batch_size, environment,
                    external_env[static_cast<std::size_t>(body)]);
            }

            std::vector<articulus::SE3<T>> pose(static_cast<std::size_t>(bodies));
            articulus::forward_kinematics(model, workspace, q.data(), pose.data());
            for (int body = 0; body < bodies; ++body) {
                e_pose[static_cast<std::size_t>(body) * batch_size + environment] = pose[body];
            }
            std::vector<T> jacobian(static_cast<std::size_t>(6) * nv);
            articulus::body_jacobian(model, workspace, q.data(), jacobian_body, jacobian.data(),
                articulus::ReferenceFrame::World);
            for (std::size_t entry = 0; entry < jacobian.size(); ++entry) {
                e_jacobian[entry * batch_size + environment] = jacobian[entry];
            }
            std::vector<T> rnea(static_cast<std::size_t>(nv)), aba(rnea), acc(rnea);
            articulus::rnea(
                model, workspace, q.data(), v.data(), a.data(), external_env.data(), rnea.data());
            articulus::aba(
                model, workspace, q.data(), v.data(), tau.data(), external_env.data(), aba.data());
            std::vector<T> M(nv2), minv(nv2), dq(nv2), dv(nv2), ddq(nv2), ddv(nv2), ddtau(nv2);
            articulus::crba(model, workspace, q.data(), M.data());
            articulus::mass_matrix_inverse(model, workspace, q.data(), minv.data());
            articulus::rnea_derivatives(model, workspace, derivatives, q.data(), v.data(), a.data(),
                external_env.data(), dq.data(), dv.data());
            articulus::aba_derivatives(model, workspace, derivatives, q.data(), v.data(),
                tau.data(), external_env.data(), ddq.data(), ddv.data(), ddtau.data(), acc.data());
            for (int dof = 0; dof < nv; ++dof) {
                const std::size_t index = static_cast<std::size_t>(dof) * batch_size + environment;
                e_rnea[index] = rnea[dof];
                e_aba[index] = aba[dof];
                e_acc[index] = acc[dof];
            }
            for (std::size_t entry = 0; entry < nv2; ++entry) {
                const std::size_t index = entry * batch_size + environment;
                e_M[index] = M[entry];
                e_minv[index] = minv[entry];
                e_dq[index] = dq[entry];
                e_dv[index] = dv[entry];
                e_ddq[index] = ddq[entry];
                e_ddv[index] = ddv[entry];
                e_ddtau[index] = ddtau[entry];
            }
        }

        articulus::cuda::DeviceModel<T> device_model(model);
        articulus::cuda::Batch<T> batch(
            device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config());
        batch.upload_state(state);
        batch.upload_tau(state);
        batch.upload_external_forces(external);

        const T tolerance = std::is_same_v<T, float> ? T(5e-3) : T(1e-9);
        const auto compare = [&](const std::vector<T>& actual, const std::vector<T>& expected,
                                 const char* message) {
            for (std::size_t index = 0; index < expected.size(); ++index) {
                expect_near(actual[index], expected[index], tolerance, message);
            }
        };
        const auto sync = [] {
            articulus::cuda::detail::check(cudaDeviceSynchronize(), "CUDA mimic synchronization");
        };

        articulus::cuda::forward_kinematics(device_model, batch);
        sync();
        std::vector<articulus::SE3<T>> poses(e_pose.size());
        batch.download_body_poses(poses);
        for (std::size_t index = 0; index < poses.size(); ++index) {
            expect_near(poses[index].translation.x, e_pose[index].translation.x, tolerance,
                "CUDA mimic pose x");
            expect_near(poses[index].translation.y, e_pose[index].translation.y, tolerance,
                "CUDA mimic pose y");
            expect_near(poses[index].translation.z, e_pose[index].translation.z, tolerance,
                "CUDA mimic pose z");
        }
        articulus::cuda::body_jacobian(
            device_model, batch, jacobian_body, articulus::ReferenceFrame::World);
        sync();
        std::vector<T> jacobian(e_jacobian.size());
        batch.download_jacobian(jacobian);
        compare(jacobian, e_jacobian, "CUDA mimic Jacobian differs from CPU");

        articulus::cuda::rnea(device_model, batch);
        sync();
        articulus::BatchState<T> tau_state(model, batch_size);
        batch.download_tau(tau_state);
        for (int dof = 0; dof < nv; ++dof) {
            for (int environment = 0; environment < batch_size; ++environment) {
                expect_near(tau_state.tau_at(dof)[environment],
                    e_rnea[static_cast<std::size_t>(dof) * batch_size + environment], tolerance,
                    "CUDA mimic RNEA differs from CPU");
            }
        }
        batch.upload_tau(state); // RNEA wrote its result into the tau buffer
        articulus::cuda::aba(device_model, batch);
        sync();
        articulus::BatchState<T> acceleration_state(model, batch_size);
        batch.download_accelerations(acceleration_state);
        for (int dof = 0; dof < nv; ++dof) {
            for (int environment = 0; environment < batch_size; ++environment) {
                expect_near(acceleration_state.a_at(dof)[environment],
                    e_aba[static_cast<std::size_t>(dof) * batch_size + environment], tolerance,
                    "CUDA mimic ABA differs from CPU");
            }
        }

        std::vector<T> M(e_M.size()), minv(e_minv.size()), dq(e_dq.size()), dv(e_dv.size()),
            ddq(e_ddq.size()), ddv(e_ddv.size()), ddtau(e_ddtau.size());
        articulus::cuda::crba(device_model, batch);
        sync();
        batch.download_mass_matrix(M);
        compare(M, e_M, "CUDA mimic CRBA differs from CPU");
        articulus::cuda::mass_matrix_inverse(device_model, batch);
        sync();
        batch.download_mass_matrix_inverse(minv);
        compare(minv, e_minv, "CUDA mimic Minv differs from CPU");
        batch.upload_state(state); // ABA wrote the accelerations
        articulus::cuda::rnea_derivatives(device_model, batch);
        sync();
        batch.download_rnea_derivatives(dq, dv);
        compare(dq, e_dq, "CUDA mimic dtau/dq differs from CPU");
        compare(dv, e_dv, "CUDA mimic dtau/dv differs from CPU");

        batch.upload_state(state);
        articulus::cuda::aba_derivatives(device_model, batch);
        sync();
        batch.download_aba_derivatives(ddq, ddv, ddtau);
        compare(ddtau, e_ddtau, "CUDA mimic da/dtau differs from CPU");
        compare(ddq, e_ddq, "CUDA mimic da/dq differs from CPU");
        compare(ddv, e_ddv, "CUDA mimic da/dv differs from CPU");
        batch.download_accelerations(acceleration_state);
        for (int dof = 0; dof < nv; ++dof) {
            for (int environment = 0; environment < batch_size; ++environment) {
                expect_near(acceleration_state.a_at(dof)[environment],
                    e_acc[static_cast<std::size_t>(dof) * batch_size + environment], tolerance,
                    "CUDA mimic ABA-derivative acceleration differs from CPU");
            }
        }
    }

} // namespace

void run_cuda_mimic_tests()
{
    test_cuda_mimic_matches_scalar<float>();
    test_cuda_mimic_matches_scalar<double>();
    test_cuda_mimic_matches_scalar<float>(true);
    test_cuda_mimic_matches_scalar<double>(true);
}
