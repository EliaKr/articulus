#pragma once

// Packed CPU SIMD counterpart of detail/centroidal_center.hpp: centroidal_momentum() keeping the
// center of mass and its velocity per robot, and a centroidal_momentum_vjp that starts from them
// (internal: articulus.torch calls the first in its forward and the second in its backward).

#include <articulus/algorithm/simd/centroidal_vjp.hpp>

namespace articulus::simd::detail
{

    // centroidal_momentum(), also writing (c, l / M) per robot into `center` (batch x 6, like h).
    template <class T, int Width>
    void centroidal_momentum_keep_center(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, T* h, T* center)
    {
        require_coordinate_arrays(model, workspace, v);
        DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.h = h;
        arguments.center_output = center;
        run_dynamics_product<DynamicsProduct::centroidal_momentum_keep_center>(
            model, workspace, q, arguments);
    }

    // centroidal_momentum_vjp()'s q_bar and v_bar from what centroidal_momentum_keep_center()
    // left in `center` for the same q and v.
    template <class T, int Width>
    void centroidal_momentum_vjp_from_center(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* v, const T* center, const T* h_bar, T* q_bar, T* v_bar)
    {
        require_coordinate_arrays(model, workspace, v, q_bar, v_bar);
        DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.f = h_bar;
        arguments.center = center;
        arguments.q_bar = q_bar;
        arguments.x_bar = v_bar;
        run_dynamics_product<DynamicsProduct::centroidal_momentum_vjp_from_center>(
            model, workspace, q, arguments);
    }

} // namespace articulus::simd::detail
