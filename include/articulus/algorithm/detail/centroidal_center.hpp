#pragma once

// centroidal_momentum() keeping the center of mass and its velocity, and a centroidal_momentum_vjp
// that starts from them (internal: articulus.torch calls the first in its forward and the second
// in its backward). The VJP's reverse reads nothing else of the forward but the transforms, so
// the backward runs neither the composite center nor the momentum sweeps again.

#include <articulus/algorithm/centroidal_vjp.hpp>

namespace articulus::detail
{

    // centroidal_momentum(), also writing (c, l / M) into `center` (6 values).
    template <class T>
    void centroidal_momentum_keep_center(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* v, T* h, T* center)
    {
        require_coordinate_arrays(model, v);
        DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.h = h;
        arguments.center_output = center;
        run_dynamics_product<DynamicsProduct::centroidal_momentum_keep_center>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    // centroidal_momentum_vjp()'s q_bar and v_bar from what centroidal_momentum_keep_center()
    // left in `center` for the same q and v.
    template <class T>
    void centroidal_momentum_vjp_from_center(const ModelView<T>& model, Workspace<T>& workspace,
        const T* q, const T* v, const T* center, const T* h_bar, T* q_bar, T* v_bar)
    {
        require_coordinate_arrays(model, v, q_bar, v_bar);
        DynamicsProductArguments<T> arguments;
        arguments.x = v;
        arguments.f = h_bar;
        arguments.center = center;
        arguments.q_bar = q_bar;
        arguments.x_bar = v_bar;
        run_dynamics_product<DynamicsProduct::centroidal_momentum_vjp_from_center>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    // centroidal_map_transpose_matvec(), also writing (c, (1 / M, 0, 0)) into `center` (6 values).
    template <class T>
    void centroidal_map_transpose_matvec_keep_center(
        const ModelView<T>& model, Workspace<T>& workspace, const T* q, const T* f, T* y, T* center)
    {
        require_coordinate_arrays(model, y);
        DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.y = y;
        arguments.center_output = center;
        run_dynamics_product<DynamicsProduct::centroidal_map_transpose_matvec_keep_center>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

    // centroidal_map_transpose_matvec_vjp()'s q_bar and f_bar from what
    // centroidal_map_transpose_matvec_keep_center() left in `center` for the same q.
    template <class T>
    void centroidal_map_transpose_matvec_vjp_from_center(const ModelView<T>& model,
        Workspace<T>& workspace, const T* q, const T* center, const T* f, const T* y_bar, T* q_bar,
        T* f_bar)
    {
        require_coordinate_arrays(model, y_bar, q_bar);
        DynamicsProductArguments<T> arguments;
        arguments.center = center;
        arguments.f = f;
        arguments.x = y_bar;
        arguments.q_bar = q_bar;
        arguments.h = f_bar;
        run_dynamics_product<DynamicsProduct::centroidal_map_transpose_matvec_vjp_from_center>(
            model, workspace, nullptr, nullptr, q, arguments);
    }

} // namespace articulus::detail
