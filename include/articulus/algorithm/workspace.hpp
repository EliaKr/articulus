#pragma once

#include <articulus/model/model.hpp>

#include <vector>

namespace articulus
{

    template <class T> struct SingleWorkspace
    {
        std::vector<SpatialTransform<T>> Xup;
        std::vector<SpatialMotion<T>> v;
        std::vector<SpatialMotion<T>> a;
        std::vector<SpatialMotion<T>> c;
        std::vector<SpatialForce<T>> f;
        std::vector<SE3<T>> pose;
        std::vector<SE3<T>> frame_pose;

        explicit SingleWorkspace(const Model<T>& model) :
            Xup(static_cast<std::size_t>(model.num_bodies())),
            v(static_cast<std::size_t>(model.num_bodies())),
            a(static_cast<std::size_t>(model.num_bodies())),
            c(static_cast<std::size_t>(model.num_bodies())),
            f(static_cast<std::size_t>(model.num_bodies())),
            pose(static_cast<std::size_t>(model.num_bodies())),
            frame_pose(static_cast<std::size_t>(model.num_frames()))
        { }

        SingleWorkspace(const SingleWorkspace&) = delete;
        SingleWorkspace& operator=(const SingleWorkspace&) = delete;
    };

    // Storage used only by Jacobian algorithms.  Keeping it separate from the
    // standard workspace avoids allocating O(njoints * nv) state for FK/RNEA.
    template <class T> struct JacobianWorkspace
    {
        int njoints { };
        int nv { };
        std::vector<SpatialMotion<T>> body_jacobian;

        explicit JacobianWorkspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            nv(model.nv()),
            body_jacobian(static_cast<std::size_t>(njoints) * nv)
        { }

        SpatialMotion<T>* body_columns(int body)
        {
            return body_jacobian.data() + static_cast<std::size_t>(body) * nv;
        }

        const SpatialMotion<T>* body_columns(int body) const
        {
            return body_jacobian.data() + static_cast<std::size_t>(body) * nv;
        }

        JacobianWorkspace(const JacobianWorkspace&) = delete;
        JacobianWorkspace& operator=(const JacobianWorkspace&) = delete;
    };

} // namespace articulus
