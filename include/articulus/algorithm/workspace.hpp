#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/matrix6.hpp>

#include <vector>

namespace articulus
{

    // Per-model scratch storage shared by all single-robot algorithms.  A
    // Workspace object is allocated once and reused across configurations and
    // time steps.
    template <class T> struct Workspace
    {
        int njoints { };
        int nv { };
        std::vector<SpatialTransform<T>> Xup;
        std::vector<SpatialMotion<T>> v;
        std::vector<SpatialMotion<T>> a;
        std::vector<SpatialMotion<T>> c;
        std::vector<SpatialForce<T>> f;
        std::vector<SE3<T>> pose;
        std::vector<SE3<T>> frame_pose;
        // Body motion is always stored in body-local coordinates.  Frame
        // motion is likewise cached locally; algorithms can request a world
        // expression without changing these canonical scratch values.
        std::vector<SpatialMotion<T>> frame_v;
        std::vector<SpatialMotion<T>> frame_a;
        std::vector<SpatialMotion<T>> body_jacobian;

        // ABA scratch.  Articulated inertia is a general 6 x 6 operator and
        // therefore cannot be represented by SpatialInertia's physical-link
        // (mass, center, COM inertia) parameterization.
        std::vector<SpatialMatrix6<T>> articulated_inertia;
        std::vector<SpatialForce<T>> articulated_U;
        std::vector<SpatialForce<T>> articulated_bias;
        // Lower-triangular Cholesky factors for multi-DoF joint-space
        // inertias. The one-DoF path keeps its scalar inverse separately.
        std::vector<T> articulated_D_factor;
        std::vector<T> articulated_D_inverse_scalar;
        std::vector<T> articulated_u;

        explicit Workspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            nv(model.nv()),
            Xup(static_cast<std::size_t>(njoints)),
            v(static_cast<std::size_t>(njoints)),
            a(static_cast<std::size_t>(njoints)),
            c(static_cast<std::size_t>(njoints)),
            f(static_cast<std::size_t>(njoints)),
            pose(static_cast<std::size_t>(njoints)),
            frame_pose(static_cast<std::size_t>(model.num_frames())),
            frame_v(static_cast<std::size_t>(model.num_frames())),
            frame_a(static_cast<std::size_t>(model.num_frames())),
            body_jacobian(static_cast<std::size_t>(njoints) * nv),
            articulated_inertia(static_cast<std::size_t>(njoints)),
            articulated_U(static_cast<std::size_t>(njoints) * 6),
            articulated_bias(static_cast<std::size_t>(njoints)),
            articulated_D_factor(static_cast<std::size_t>(njoints) * 36),
            articulated_D_inverse_scalar(static_cast<std::size_t>(njoints)),
            articulated_u(static_cast<std::size_t>(njoints) * 6)
        { }

        SpatialMotion<T>* body_columns(int body)
        {
            return body_jacobian.data() + static_cast<std::size_t>(body) * nv;
        }

        const SpatialMotion<T>* body_columns(int body) const
        {
            return body_jacobian.data() + static_cast<std::size_t>(body) * nv;
        }

        SpatialForce<T>* articulated_U_columns(int body)
        {
            return articulated_U.data() + static_cast<std::size_t>(body) * 6;
        }

        const SpatialForce<T>* articulated_U_columns(int body) const
        {
            return articulated_U.data() + static_cast<std::size_t>(body) * 6;
        }

        T* articulated_D_factor_block(int body)
        {
            return articulated_D_factor.data() + static_cast<std::size_t>(body) * 36;
        }

        const T* articulated_D_factor_block(int body) const
        {
            return articulated_D_factor.data() + static_cast<std::size_t>(body) * 36;
        }

        T& articulated_D_inverse_scalar_value(int body)
        {
            return articulated_D_inverse_scalar[static_cast<std::size_t>(body)];
        }

        const T& articulated_D_inverse_scalar_value(int body) const
        {
            return articulated_D_inverse_scalar[static_cast<std::size_t>(body)];
        }

        T* articulated_u_block(int body)
        {
            return articulated_u.data() + static_cast<std::size_t>(body) * 6;
        }

        const T* articulated_u_block(int body) const
        {
            return articulated_u.data() + static_cast<std::size_t>(body) * 6;
        }

        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;
    };

} // namespace articulus
