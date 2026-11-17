#pragma once

// A spherical (SO(3)) joint carrying a free (SE(3)) body with a `tool` frame, and a
// deterministic CUDA batch of 16 states (q, v, a) plus external forces on both bodies. Shared by
// the CUDA kinematics, Jacobian, RNEA and ABA comparisons with the scalar CPU implementation.

#include <articulus/articulus.hpp>
#include <articulus/cuda.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "batched_external_forces.hpp"

namespace articulus_test
{

    inline void synchronize_device(const char* label)
    {
        const cudaError_t status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(status));
        }
    }

    template <class T> struct CudaBallFreeChain
    {
        static constexpr int batch_size = 16;
        static constexpr bool is_float = std::is_same_v<T, float>;
        static constexpr T split_tolerance = is_float ? T(1e-6) : T(1e-12);
        static constexpr T motion_tolerance = is_float ? T(4e-3) : T(4e-11);
        static constexpr T rnea_tolerance = is_float ? T(3e-3) : T(3e-11);
        static constexpr T pose_tolerance = is_float ? T(2e-5) : T(2e-12);
        static constexpr T jacobian_tolerance = is_float ? T(3e-4) : T(3e-12);

        int tool = 0;
        articulus::Model<T> model;
        articulus::BatchState<T> state;
        std::vector<T> external_forces;
        articulus::cuda::DeviceModel<T> device_model;
        articulus::cuda::Batch<T> batch;

        CudaBallFreeChain() :
            model(build_model(tool)),
            state(model, batch_size),
            external_forces(static_cast<std::size_t>(6) * model.num_bodies() * batch_size),
            device_model(model),
            batch(device_model, batch_size, articulus::cuda::LaunchConfig::automatic_config())
        {
            for (int env = 0; env < batch_size; ++env) {
                const T scale = T(env);
                const auto ball_rotation = articulus::Quaternion<T>::exp(
                    { T(0.01) * scale, -T(0.02) * scale, T(0.015) * scale });
                const auto free_rotation = articulus::Quaternion<T>::exp(
                    { -T(0.015) * scale, T(0.01) * scale, T(0.02) * scale });
                state.q_of(env)[0] = ball_rotation.w;
                state.q_of(env)[1] = ball_rotation.x;
                state.q_of(env)[2] = ball_rotation.y;
                state.q_of(env)[3] = ball_rotation.z;
                state.q_of(env)[4] = free_rotation.w;
                state.q_of(env)[5] = free_rotation.x;
                state.q_of(env)[6] = free_rotation.y;
                state.q_of(env)[7] = free_rotation.z;
                state.q_of(env)[8] = T(0.01) * scale;
                state.q_of(env)[9] = -T(0.02) * scale;
                state.q_of(env)[10] = T(0.015) * scale;
                for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                    state.v_of(env)[coordinate]
                        = T(0.01) * (T(coordinate) - T(3)) + T(0.001) * scale;
                    state.a_of(env)[coordinate]
                        = -T(0.015) * (T(coordinate) - T(4)) + T(0.0005) * scale;
                }
                set_batched_external_force(external_forces, 1, batch_size, env,
                    { { T(0.02) * scale, -T(0.01), T(0.015) }, { T(0.1), -T(0.04), T(0.03) } });
                set_batched_external_force(external_forces, 2, batch_size, env,
                    { { -T(0.03), T(0.025) * scale, T(0.01) }, { -T(0.05), T(0.02), T(0.06) } });
            }
            batch.upload_state(state);
        }

        CudaBallFreeChain(const CudaBallFreeChain&) = delete;
        CudaBallFreeChain& operator=(const CudaBallFreeChain&) = delete;

        // One robot's (q, v, a) from `state`, for the scalar CPU reference.
        void inputs(int env, T* q, T* v, T* a) const
        {
            for (int coordinate = 0; coordinate < model.nq(); ++coordinate) {
                q[coordinate] = state.q_of(env)[coordinate];
            }
            for (int coordinate = 0; coordinate < model.nv(); ++coordinate) {
                v[coordinate] = state.v_of(env)[coordinate];
                a[coordinate] = state.a_of(env)[coordinate];
            }
        }

        void forces(int env, articulus::SpatialForce<T>* force_at_body) const
        {
            for (int body = 0; body < model.num_bodies(); ++body) {
                force_at_body[body]
                    = get_batched_external_force(external_forces, body, batch_size, env);
            }
        }

        std::size_t body_index(int body, int env) const
        {
            return static_cast<std::size_t>(env) * model.num_bodies() + body;
        }

        // Frame `frame` of robot `env` in a downloaded robot-major batch of frame values.
        std::size_t frame_index(int frame, int env) const
        {
            return static_cast<std::size_t>(env) * model.num_frames() + frame;
        }

        // Entry (row, column) of robot `env` in a downloaded robot-major batch of column-major
        // 6 x nv Jacobians.
        std::size_t jacobian_index(int row, int column, int env) const
        {
            return (static_cast<std::size_t>(env) * model.nv() + column) * 6 + row;
        }

    private:
        static articulus::Model<T> build_model(int& tool)
        {
            articulus::Model<T> model;
            model.add_root();
            const auto ball_inertia = articulus::SpatialInertia<T>::from_com(
                T(2.0), { T(0.1), -T(0.2), T(0.3) }, articulus::Mat3<T>::identity());
            const auto free_inertia
                = articulus::SpatialInertia<T>::from_com(T(1.5), { -T(0.2), T(0.15), T(0.25) },
                    articulus::Mat3<T>(T(0.4), T(0), T(0), T(0), T(0.5), T(0), T(0), T(0), T(0.6)));
            model.add_body("ball", 0, articulus::JointModel<T>::so3(),
                articulus::SE3<T>::identity(), ball_inertia);
            model.add_body("free", 1, articulus::JointModel<T>::se3(),
                articulus::SE3<T> { articulus::SO3<T>::identity(), { T(0.3), -T(0.1), T(0.2) } },
                free_inertia);
            tool = model.add_frame("tool", 2,
                articulus::SE3<T> { articulus::SO3<T>(articulus::Mat3<T>::rotation_y(T(0.2))),
                    { T(0.25), T(0.1), -T(0.2) } });
            return model;
        }
    };

} // namespace articulus_test
