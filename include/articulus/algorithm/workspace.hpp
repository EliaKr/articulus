#pragma once

#include <articulus/model/model.hpp>

#include <vector>

namespace articulus {

    template <class T>
    struct SingleWorkspace {
        std::vector<SpatialTransform<T>> Xup;
        std::vector<SpatialMotion<T>> v;
        std::vector<SpatialMotion<T>> a;
        std::vector<SpatialMotion<T>> c;
        std::vector<SpatialForce<T>> f;
        std::vector<SE3<T>> pose;

        explicit SingleWorkspace(const Model<T>& model)
            : Xup(static_cast<std::size_t>(model.num_bodies())),
              v(static_cast<std::size_t>(model.num_bodies())),
              a(static_cast<std::size_t>(model.num_bodies())),
              c(static_cast<std::size_t>(model.num_bodies())),
              f(static_cast<std::size_t>(model.num_bodies())),
              pose(static_cast<std::size_t>(model.num_bodies())) {}

        SingleWorkspace(const SingleWorkspace&) = delete;
        SingleWorkspace& operator=(const SingleWorkspace&) = delete;
    };

} // namespace articulus
