#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/simd.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "../support/assertions.hpp"

namespace articulus_test::simd_rnea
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

    template <class T, int Width> void test_dynamics_batch(const articulus::Model<T>& model)
    {
        constexpr int batch_size = 2 * Width + 1;
        const int nq = model.nq();
        const int nv = model.nv();
        const int so3 = model.q_index()[3];
        const int se3 = model.q_index()[4];
        const auto rotation_axis = articulus::Vec3<T> { T(1), T(2), T(3) }.normalized();

        std::vector<T> q(static_cast<std::size_t>(nq) * batch_size);
        std::vector<T> v(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> accelerations(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> tau(static_cast<std::size_t>(nv) * batch_size);
        std::vector<T> external(static_cast<std::size_t>(model.num_bodies()) * 6 * batch_size);
        std::vector<T> expected_tau(tau.size());
        std::vector<T> expected_accelerations(accelerations.size());
        articulus::Workspace<T> reference_workspace(model);
        for (int environment = 0; environment < batch_size; ++environment) {
            std::vector<T> q_lane(static_cast<std::size_t>(nq));
            std::vector<T> v_lane(static_cast<std::size_t>(nv));
            std::vector<T> a_lane(static_cast<std::size_t>(nv));
            std::vector<T> tau_lane(static_cast<std::size_t>(nv));
            std::vector<articulus::SpatialForce<T>> external_lane(
                static_cast<std::size_t>(model.num_bodies()));
            articulus::zero(model, q_lane.data());
            const T scale = T(environment + 1);
            q_lane[model.q_index()[1]] = T(0.15) * scale;
            q_lane[model.q_index()[2]] = T(-0.04) * scale;
            const auto so3_rotation = articulus::Quaternion<T>::exp(rotation_axis * T(0.2) * scale);
            q_lane[so3] = so3_rotation.w;
            q_lane[so3 + 1] = so3_rotation.x;
            q_lane[so3 + 2] = so3_rotation.y;
            q_lane[so3 + 3] = so3_rotation.z;
            const auto se3_rotation
                = articulus::Quaternion<T>::exp(rotation_axis * T(-0.12) * scale);
            q_lane[se3] = se3_rotation.w;
            q_lane[se3 + 1] = se3_rotation.x;
            q_lane[se3 + 2] = se3_rotation.y;
            q_lane[se3 + 3] = se3_rotation.z;
            q_lane[se3 + 4] = T(0.08) * scale;
            q_lane[se3 + 5] = T(-0.06) * scale;
            q_lane[se3 + 6] = T(0.05) * scale;
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v_lane[coordinate] = T(0.03) * (T(coordinate) - T(4)) + T(0.002) * scale;
                a_lane[coordinate] = T(-0.02) * (T(coordinate) - T(2)) + T(0.001) * scale;
                tau_lane[coordinate] = T(0.07) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
            for (int body = 0; body < model.num_bodies(); ++body) {
                external_lane[body]
                    = { { T(0.01) * scale * T(body + 1), T(-0.015) * T(body + 1), T(0.02) },
                          { T(-0.012) * scale, T(0.009) * T(body + 1), T(0.006) } };
                set_external_force(external, body, batch_size, environment, external_lane[body]);
            }
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                q[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = q_lane[coordinate];
            }
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                v[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = v_lane[coordinate];
                accelerations[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = a_lane[coordinate];
                tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = tau_lane[coordinate];
            }

            std::vector<T> rnea_tau(static_cast<std::size_t>(nv));
            articulus::rnea(model, reference_workspace, q_lane.data(), v_lane.data(), a_lane.data(),
                external_lane.data(), rnea_tau.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = rnea_tau[coordinate];
            }

            std::vector<T> aba_accelerations(static_cast<std::size_t>(nv));
            articulus::aba(model, reference_workspace, q_lane.data(), v_lane.data(),
                tau_lane.data(), external_lane.data(), aba_accelerations.data());
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                expected_accelerations[static_cast<std::size_t>(coordinate) * batch_size
                    + environment] = aba_accelerations[coordinate];
            }
        }

        // Rebuild the generalized-force input after generating the inverse-
        // dynamics reference, since ABA uses an independently prescribed tau.
        for (int environment = 0; environment < batch_size; ++environment) {
            const T scale = T(environment + 1);
            for (int coordinate = 0; coordinate < nv; ++coordinate) {
                tau[static_cast<std::size_t>(coordinate) * batch_size + environment]
                    = T(0.07) * (T(coordinate) - T(3)) + T(0.01) * scale;
            }
        }

        articulus::simd::Workspace<T, Width> workspace(model, batch_size, 2);
        std::vector<T> actual_tau(tau.size());
        articulus::simd::rnea(model, workspace, q.data(), v.data(), accelerations.data(),
            external.data(), actual_tau.data());
        const T tolerance = std::is_same_v<T, float> ? T(5e-4) : T(5e-11);
        for (std::size_t index = 0; index < actual_tau.size(); ++index) {
            expect_near(actual_tau[index], expected_tau[index], tolerance, "SIMD RNEA mismatch");
        }

        std::vector<T> actual_accelerations(accelerations.size());
        articulus::simd::aba(model, workspace, q.data(), v.data(), tau.data(), external.data(),
            actual_accelerations.data());
        for (std::size_t index = 0; index < actual_accelerations.size(); ++index) {
            expect_near(actual_accelerations[index], expected_accelerations[index], tolerance,
                "SIMD ABA mismatch");
        }
    }

    void run()
    {
        const articulus::Model<float> model = make_dynamics_model<float>();
        test_dynamics_batch<float, articulus::simd::native_width_v<float>>(model);
        test_dynamics_batch<float, 1>(model);
        const articulus::Model<double> double_model = make_dynamics_model<double>();
        test_dynamics_batch<double, articulus::simd::native_width_v<double>>(double_model);
    }

} // namespace articulus_test::simd_rnea
