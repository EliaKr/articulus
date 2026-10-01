#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_batch
{

    template <class T>
    void set_external_force(std::vector<T>& forces, int body, int batch_size, int environment,
        const articulus::SpatialForce<T>& force)
    {
        const auto index = [&](int component) {
            return (static_cast<std::size_t>(body) * 6 + component) * batch_size + environment;
        };
        forces[index(0)] = force.torque.x;
        forces[index(1)] = force.torque.y;
        forces[index(2)] = force.torque.z;
        forces[index(3)] = force.force.x;
        forces[index(4)] = force.force.y;
        forces[index(5)] = force.force.z;
    }

    template <class T>
    articulus::SpatialForce<T> get_external_force(
        const std::vector<T>& forces, int body, int batch_size, int environment)
    {
        const auto index = [&](int component) {
            return (static_cast<std::size_t>(body) * 6 + component) * batch_size + environment;
        };
        return { { forces[index(0)], forces[index(1)], forces[index(2)] },
            { forces[index(3)], forces[index(4)], forces[index(5)] } };
    }

    template <class T> articulus::Model<T> make_test_model()
    {
        articulus::Model<T> model;
        model.add_root();
        articulus::JointInfo<T> bounded_revolute;
        bounded_revolute.limits.has_position_limits = true;
        bounded_revolute.limits.position_lower = T(-0.5);
        bounded_revolute.limits.position_upper = T(0.75);
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }), articulus::SE3<T>::identity(),
            articulus::SpatialInertia<T> { }, bounded_revolute);
        parent = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ T(1), T(0), T(0) }),
            articulus::SE3<T>::identity());
        parent = model.add_body("continuous", parent,
            articulus::JointModel<T>::continuous_rotation({ T(0), T(1), T(0) }),
            articulus::SE3<T>::identity());
        parent = model.add_body(
            "so2", parent, articulus::JointModel<T>::so2(), articulus::SE3<T>::identity());
        parent = model.add_body(
            "so3", parent, articulus::JointModel<T>::so3(), articulus::SE3<T>::identity());
        parent = model.add_body(
            "se2", parent, articulus::JointModel<T>::se2(), articulus::SE3<T>::identity());
        const int se3 = model.add_body(
            "se3", parent, articulus::JointModel<T>::se3(), articulus::SE3<T>::identity());
        model.add_frame("root_marker", 0,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
                { T(0.2), T(-0.1), T(0.3) } });
        model.add_frame("tool", se3,
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.35))),
                { T(-0.15), T(0.25), T(0.1) } });
        return model;
    }

    template <class T> articulus::SpatialInertia<T> make_test_inertia(T scale)
    {
        return { T(1) * scale, { T(0.03), T(-0.02), T(0.04) },
            { T(0.2) * scale, T(0), T(0), T(0), T(0.25) * scale, T(0), T(0), T(0),
                T(0.3) * scale } };
    }

    template <class T> articulus::Model<T> make_free_floating_model()
    {
        articulus::Model<T> model;
        const auto base_inertia
            = articulus::SpatialInertia<T>::from_com(T(4.0), { T(0.08), T(-0.04), T(0.12) },
                { T(0.7), T(0.01), T(0.02), T(0.01), T(0.8), T(0.03), T(0.02), T(0.03), T(0.9) });
        const int base = model.add_free_floating_base("base", base_inertia);
        model.add_body("hinge", base, articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>::identity(), { T(0.35), T(0), T(0.15) } },
            make_test_inertia<T>(T(1.2)));
        model.set_gravity({ T(0.4), T(-0.7), T(-9.6) });
        return model;
    }

    template <class T> articulus::Model<T> make_dynamics_model()
    {
        articulus::Model<T> model;
        model.add_root();
        int parent = 0;
        parent = model.add_body("revolute", parent,
            articulus::JointModel<T>::revolute({ T(0), T(0), T(1) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.1))),
                { T(0.2), T(0.1), T(-0.05) } },
            make_test_inertia<T>(T(1)));
        parent = model.add_body("prismatic", parent,
            articulus::JointModel<T>::prismatic({ T(1), T(1), T(0) }),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_x(T(-0.15))),
                { T(0.4), T(-0.1), T(0.2) } },
            make_test_inertia<T>(T(1.2)));
        parent = model.add_body("so3", parent, articulus::JointModel<T>::so3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_z(T(0.2))),
                { T(-0.1), T(0.3), T(0.15) } },
            make_test_inertia<T>(T(0.8)));
        model.add_body("se3", parent, articulus::JointModel<T>::se3(),
            { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(-0.25))),
                { T(0.15), T(0.05), T(0.25) } },
            make_test_inertia<T>(T(1.5)));
        model.set_gravity({ T(0.4), T(-0.2), T(-9.7) });
        return model;
    }

    template <class T, int Width> void test_batch_facade(const articulus::Model<T>& model)
    {
        const int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::BatchState<T> input(model, batch_size);
        std::vector<T> external(static_cast<std::size_t>(model.num_bodies()) * 6 * batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                input.q_at(coordinate)[environment] = T(0.01) * scale * T(coordinate + 1);
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                input.v_at(coordinate)[environment] = T(0.02) * scale * T(coordinate - 2);
                input.a_at(coordinate)[environment] = T(-0.01) * scale * T(coordinate + 1);
                input.tau_at(coordinate)[environment] = T(0.03) * scale * T(coordinate - 1);
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                set_external_force(external, body, batch_size, environment,
                    { { T(0.01) * scale, T(-0.02) * T(body + 1), T(0.03) },
                        { T(-0.015) * scale, T(0.01), T(0.02) * T(body + 1) } });
            }
        }

        articulus::simd::Batch<T, Width> batch(model, batch_size, 0);
        batch.upload_state(input);
        batch.upload_external_forces(external);
        articulus::simd::rnea(model, batch);

        articulus::BatchState<T> rnea_output(model, batch_size);
        batch.download_tau(rnea_output);
        articulus::Workspace<T> reference_workspace(model);
        const T tolerance = std::is_same_v<T, float> ? T(7e-4) : T(7e-11);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> expected_tau(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = input.v_at(coordinate)[environment];
                a_lane[coordinate] = input.a_at(coordinate)[environment];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body] = get_external_force(external, body, batch_size, environment);
            }
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                external_lane.data(), expected_tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expect_near(rnea_output.tau_at(coordinate)[environment], expected_tau[coordinate],
                    tolerance, "SIMD Batch RNEA mismatch");
            }
        }

        batch.upload_tau(input);
        articulus::simd::aba(model, batch);
        articulus::BatchState<T> aba_output(model, batch_size);
        batch.download_accelerations(aba_output);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            std::vector<T> expected_a(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = input.v_at(coordinate)[environment];
                tau_lane[coordinate] = input.tau_at(coordinate)[environment];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body] = get_external_force(external, body, batch_size, environment);
            }
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), external_lane.data(), expected_a.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expect_near(aba_output.a_at(coordinate)[environment], expected_a[coordinate],
                    tolerance, "SIMD Batch ABA mismatch");
            }
        }

        // aba_derivatives(model, Batch&, ...) used to fail to compile if ever instantiated: its
        // trailing batch.mark_generalized_accelerations() call is private and, unlike aba's own
        // Batch overload, was missing a friend grant in batch.hpp. Exercise it here so that gap
        // stays caught.
        batch.upload_tau(input);
        std::vector<T> ddq_dq(static_cast<std::size_t>(nv) * nv * batch_size),
            ddq_dv(static_cast<std::size_t>(nv) * nv * batch_size),
            ddq_dtau(static_cast<std::size_t>(nv) * nv * batch_size);
        articulus::simd::aba_derivatives(
            model, batch, ddq_dq.data(), ddq_dv.data(), ddq_dtau.data());
        articulus::DerivativeWorkspace<T> scalar_derivatives(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            std::vector<T> expected_ddq(static_cast<std::size_t>(nv) * nv);
            std::vector<T> expected_ddv(static_cast<std::size_t>(nv) * nv);
            std::vector<T> expected_ddtau(static_cast<std::size_t>(nv) * nv);
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = input.v_at(coordinate)[environment];
                tau_lane[coordinate] = input.tau_at(coordinate)[environment];
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body] = get_external_force(external, body, batch_size, environment);
            }
            articulus::aba_derivatives(model, reference_workspace, scalar_derivatives,
                q_lane.data(), v_lane.data(), tau_lane.data(), external_lane.data(),
                expected_ddq.data(), expected_ddv.data(), expected_ddtau.data());
            for (int entry = 0; entry < nv * nv; ++entry) {
                expect_near(ddq_dq[static_cast<std::size_t>(entry) * batch_size + environment],
                    expected_ddq[static_cast<std::size_t>(entry)], tolerance,
                    "SIMD Batch ABA derivatives ddq_dq mismatch");
                expect_near(ddq_dv[static_cast<std::size_t>(entry) * batch_size + environment],
                    expected_ddv[static_cast<std::size_t>(entry)], tolerance,
                    "SIMD Batch ABA derivatives ddq_dv mismatch");
                expect_near(ddq_dtau[static_cast<std::size_t>(entry) * batch_size + environment],
                    expected_ddtau[static_cast<std::size_t>(entry)], tolerance,
                    "SIMD Batch ABA derivatives ddq_dtau mismatch");
            }
        }

        articulus::simd::forward_kinematics(model, batch);
        std::vector<articulus::SE3<T>> actual_poses(
            static_cast<std::size_t>(model.num_bodies()) * batch_size);
        batch.download_body_poses(actual_poses);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<articulus::SE3<T>> expected_poses(
                static_cast<std::size_t>(model.num_bodies()));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = input.q_at(coordinate)[environment];
            }
            articulus::forward_kinematics(
                model, reference_workspace, q_lane.data(), expected_poses.data());
            for (int body = 0; body < model.num_bodies(); ++body) {
                expect_pose_near(
                    actual_poses[static_cast<std::size_t>(body) * batch_size + environment],
                    expected_poses[body], tolerance, "SIMD Batch FK mismatch");
            }
        }
    }

    template <class T, int Width> void test_batch_view(const articulus::Model<T>& model)
    {
        constexpr int batch_size = Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        articulus::BatchState<T> state(model, batch_size);
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                state.q_at(coordinate)[environment] = T(0.01) * scale * T(coordinate + 1);
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                state.v_at(coordinate)[environment] = T(0.02) * scale * T(coordinate - 2);
                state.a_at(coordinate)[environment] = T(-0.01) * scale * T(coordinate + 1);
                state.tau_at(coordinate)[environment] = T(0.03) * scale * T(coordinate - 1);
            }
        }

        const std::vector<T> input_tau = state.tau;
        std::vector<T> expected_tau(state.tau.size());
        std::vector<T> expected_accelerations(state.a.size());
        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q_lane[coordinate] = state.q_at(coordinate)[environment];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = state.v_at(coordinate)[environment];
                a_lane[coordinate] = state.a_at(coordinate)[environment];
                tau_lane[coordinate]
                    = input_tau[static_cast<std::size_t>(coordinate) * batch_size + environment];
            }
            std::vector<T> scalar_tau(static_cast<std::size_t>(nv));
            std::vector<T> scalar_accelerations(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                scalar_tau.data());
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), scalar_accelerations.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = scalar_tau[coordinate];
                expected_accelerations[static_cast<std::size_t>(coordinate) * batch_size
                    + environment] = scalar_accelerations[coordinate];
            }
        }

        articulus::simd::BatchView<T, Width> owning_batch(model, state, 2);
        if (owning_batch.q_data() != state.q.data() || owning_batch.v_data() != state.v.data()
            || owning_batch.a_data() != state.a.data()
            || owning_batch.tau_data() != state.tau.data()) {
            throw std::runtime_error("SIMD owning BatchView copied state storage");
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        articulus::simd::BatchView<T, Width> batch(model, workspace, state);
        articulus::simd::BatchView<T, Width> raw_batch(model, workspace, batch_size, state.q.data(),
            state.v.data(), state.a.data(), state.tau.data());
        if (batch.q_data() != state.q.data() || batch.v_data() != state.v.data()
            || batch.a_data() != state.a.data() || batch.tau_data() != state.tau.data()) {
            throw std::runtime_error("SIMD BatchView copied state storage");
        }
        if (&batch.workspace() != &workspace) {
            throw std::runtime_error("SIMD BatchView copied workspace storage");
        }

        articulus::simd::forward_kinematics(model, batch);
        articulus::simd::rnea(model, batch);
        const T tolerance = std::is_same_v<T, float> ? T(7e-4) : T(7e-11);
        for (std::size_t index = 0; index < state.tau.size(); ++index) {
            expect_near(
                state.tau[index], expected_tau[index], tolerance, "SIMD BatchView RNEA mismatch");
        }

        state.tau = input_tau;
        articulus::simd::aba(model, batch);
        for (std::size_t index = 0; index < state.a.size(); ++index) {
            expect_near(state.a[index], expected_accelerations[index], tolerance,
                "SIMD BatchView ABA mismatch");
        }

        articulus::simd::integrate(model, batch, T(0.01));
        std::vector<T> expected_zero(static_cast<std::size_t>(nq));
        articulus::zero(model, expected_zero.data());
        articulus::simd::zero(model, batch);
        for (int environment = 0; environment < batch_size; ++environment) {
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                if (state.q_at(coordinate)[environment] != expected_zero[coordinate]) {
                    throw std::runtime_error("SIMD BatchView configuration output mismatch");
                }
            }
        }
    }

    void run()
    {
        const articulus::Model<float> model = make_dynamics_model<float>();
        test_batch_facade<float, articulus::simd::native_width_v<float>>(model);
        test_batch_view<float, articulus::simd::native_width_v<float>>(model);
        const articulus::Model<double> double_model = make_dynamics_model<double>();
        test_batch_facade<double, articulus::simd::native_width_v<double>>(double_model);
        test_batch_view<double, articulus::simd::native_width_v<double>>(double_model);
    }

} // namespace articulus_test::simd_batch
