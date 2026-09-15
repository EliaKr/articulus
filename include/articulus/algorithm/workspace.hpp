#pragma once

#include <articulus/model/model.hpp>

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
        std::vector<SpatialMotion<T>> body_jacobian;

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

        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;
    };

} // namespace articulus
