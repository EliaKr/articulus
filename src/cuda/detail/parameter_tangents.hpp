#pragma once

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/batch/batch.hpp>

#include <cstddef>

// The parameter-tangent hooks of the CUDA dynamics contexts, for the primal state of robot
// `primal` and the tangents of row `tangent` (the same robot outside multi-tangent groups).
namespace articulus::cuda::detail
{

    // A body's placement tangent as a motion in its own frame, from its Xup and tree transform.
    template <class T>
    __device__ SpatialMotion<T> parameter_placement_motion_tangent(const ModelView<T>& model,
        const ParameterTangents<T>& tangents, int tangent, int body, const SpatialTransform<T>& xup,
        const SpatialTransform<T>& xtree)
    {
        const std::size_t nb = static_cast<std::size_t>(model.njoints);
        const std::size_t e = static_cast<std::size_t>(tangent);
        const bool has_eta = tangents.placements != nullptr;
        const bool has_p0 = tangents.translations != nullptr;
        SpatialMotion<T> delta_eta { };
        if (has_eta) {
            const T* p = tangents.placements + (e * nb + body) * 6;
            delta_eta = { { p[0], p[1], p[2] }, { p[3], p[4], p[5] } };
        }
        Vec3<T> delta_p0 { };
        if (has_p0) {
            const T* t = tangents.translations + (e * nb + body) * 3;
            delta_p0 = { t[0], t[1], t[2] };
        }
        return placement_twist_to_body(xup, xtree, delta_eta, delta_p0, has_eta, has_p0);
    }

    // The root acceleration's tangent, -dg.
    template <class T>
    __device__ SpatialMotion<T> parameter_gravity_root_tangent(
        const ParameterTangents<T>& tangents, int tangent)
    {
        const T* g = tangents.gravity + static_cast<std::size_t>(tangent) * 3;
        return { Vec3<T> { }, { -g[0], -g[1], -g[2] } };
    }

    // The force tangent of a body's inertia tangent at its velocity and acceleration.
    template <bool PrecomputedInertia, class T>
    __device__ SpatialForce<T> parameter_inertia_tangent_force(const ModelView<T>& model,
        const ParameterTangents<T>& tangents, int primal, int tangent, int body,
        const SpatialMotion<T>& velocity, const SpatialMotion<T>& acceleration)
    {
        const std::size_t nb = static_cast<std::size_t>(model.njoints);
        const std::size_t e = static_cast<std::size_t>(tangent);
        T d_pi[10];
        if (tangents.inertial_params != nullptr) {
            const T* p = tangents.inertial_params + (e * nb + body) * 10;
            for (int k = 0; k < 10; ++k) {
                d_pi[k] = p[k];
            }
        } else {
            T mass;
            Vec3<T> center;
            if constexpr (PrecomputedInertia) {
                mass = model.inertia[body].mass;
                center = model.inertia[body].center;
            } else {
                const auto& inertia = model.compact_inertia[model.inertia_index(body, primal)];
                mass = inertia.mass;
                center = inertia.center;
            }
            const T dm = tangents.mass != nullptr ? tangents.mass[e * nb + body] : T(0);
            Vec3<T> dc { };
            if (tangents.com != nullptr) {
                const T* c = tangents.com + (e * nb + body) * 3;
                dc = { c[0], c[1], c[2] };
            }
            T dI[6] { };
            if (tangents.inertia_com != nullptr) {
                const T* ic = tangents.inertia_com + (e * nb + body) * 6;
                for (int k = 0; k < 6; ++k) {
                    dI[k] = ic[k];
                }
            }
            physical_to_standard_tangent(mass, center, dm, dc, dI, d_pi);
        }
        return body_regressor_mul(velocity, acceleration, d_pi);
    }

    // dtau += the armature, damping and friction tangents' torques, at v of robot `v_robot` and
    // a of robot `a_robot` (null skips the terms that read it).
    template <class T>
    __device__ void add_parameter_joint_dynamics_tangents(const ModelView<T>& model,
        const ParameterTangents<T>& tangents, bool passive_active, const T* v, int v_robot,
        const T* a, int a_robot, int primal, int tangent, T* dtau)
    {
        const int nv = model.nv;
        const bool do_armature = tangents.armature != nullptr && a != nullptr;
        const bool do_damping = passive_active && tangents.damping != nullptr && v != nullptr;
        const bool do_friction = passive_active && tangents.friction != nullptr && v != nullptr
            && model.friction_velocity != nullptr;
        if (!do_armature && !do_damping && !do_friction) {
            return;
        }
        const std::size_t nv_sz = static_cast<std::size_t>(nv);
        const std::size_t e = static_cast<std::size_t>(tangent);
        const std::size_t v_env = static_cast<std::size_t>(v_robot);
        const std::size_t a_env = static_cast<std::size_t>(a_robot);
        const int param_robot = model.parameter_robot(primal);
        for (int k = 0; k < nv; ++k) {
            T delta = T(0);
            if (do_armature) {
                delta += tangents.armature[e * nv_sz + k] * a[a_env * nv_sz + k];
            }
            if (do_damping) {
                delta += tangents.damping[e * nv_sz + k] * v[v_env * nv_sz + k];
            }
            if (do_friction) {
                const T vel = v[v_env * nv_sz + k];
                const T scale = model.friction_velocity[static_cast<std::size_t>(param_robot)
                        * model.friction_stride
                    + k];
                delta += tangents.friction[e * nv_sz + k] * vel
                    / math::sqrt(vel * vel + scale * scale);
            }
            dtau[e * nv_sz + k] += delta;
        }
    }

} // namespace articulus::cuda::detail
