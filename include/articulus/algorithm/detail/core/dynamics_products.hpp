#pragma once

#include <articulus/algorithm/detail/core/centroidal.hpp>
#include <articulus/algorithm/detail/core/centroidal_jvp.hpp>
#include <articulus/algorithm/detail/core/centroidal_vjp.hpp>
#include <articulus/algorithm/detail/core/coriolis.hpp>
#include <articulus/algorithm/detail/core/coriolis_jvp.hpp>
#include <articulus/algorithm/detail/core/coriolis_vjp.hpp>
#include <articulus/algorithm/detail/core/energy.hpp>
#include <articulus/algorithm/detail/core/energy_jvp.hpp>
#include <articulus/algorithm/detail/core/energy_vjp.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/detail/core/rnea_vjp.hpp>

// One entry point for nonlinear_effects, the Coriolis products and the centroidal products, so that
// each backend needs one function per array layout instead of one per algorithm. Coordinate arrays
// (`v` to `y_bar`, `y` to `x_bar`) have the layout of the context's v_input; `f`, `df`, `h` and
// `dh` are 6-vectors, in the frame arrays' layout. Every coordinate output must start at zero. The
// body transforms must already be in the context.
namespace articulus::detail::algorithm_core
{

    enum class DynamicsProduct
    {
        nonlinear_effects,
        nonlinear_effects_jvp,
        nonlinear_effects_vjp,
        coriolis_matvec,
        coriolis_transpose_matvec,
        coriolis_matvec_jvp,
        coriolis_transpose_matvec_jvp,
        coriolis_matvec_vjp,
        centroidal_momentum,
        centroidal_momentum_jvp,
        centroidal_momentum_vjp,
        centroidal_momentum_keep_center,
        centroidal_momentum_vjp_from_center,
        centroidal_map_transpose_matvec,
        centroidal_map_transpose_matvec_jvp,
        centroidal_map_transpose_matvec_keep_center,
        centroidal_map_transpose_matvec_vjp_from_center,
        centroidal_momentum_time_variation,
        centroidal_momentum_time_variation_jvp,
        centroidal_momentum_time_variation_vjp,
        centroidal_momentum_time_variation_keep_center,
        centroidal_momentum_time_variation_vjp_from_center,
        centroidal_map_rate_transpose_matvec,
        centroidal_map_rate_matvec_jvp,
        centroidal_map_rate_matvec_vjp,
        centroidal_map_rate_transpose_matvec_jvp,
        generalized_gravity,
        generalized_gravity_jvp,
        generalized_gravity_vjp,
        potential_energy,
        kinetic_energy
    };

    // Which tangent or cotangent arrays a product runs on.
    constexpr bool dynamics_product_needs_jvp(DynamicsProduct product)
    {
        return product == DynamicsProduct::nonlinear_effects_jvp
            || product == DynamicsProduct::coriolis_matvec_jvp
            || product == DynamicsProduct::coriolis_transpose_matvec_jvp
            || product == DynamicsProduct::centroidal_momentum_jvp
            || product == DynamicsProduct::centroidal_map_transpose_matvec_jvp
            || product == DynamicsProduct::centroidal_momentum_time_variation_jvp
            || product == DynamicsProduct::centroidal_map_rate_matvec_jvp
            || product == DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp;
    }

    constexpr bool dynamics_product_needs_vjp(DynamicsProduct product)
    {
        return product == DynamicsProduct::nonlinear_effects_vjp
            || product == DynamicsProduct::coriolis_matvec_vjp
            || product == DynamicsProduct::centroidal_momentum_vjp
            || product == DynamicsProduct::centroidal_momentum_time_variation_vjp
            || product == DynamicsProduct::centroidal_momentum_time_variation_vjp_from_center
            || product == DynamicsProduct::centroidal_map_rate_matvec_vjp;
    }

    template <class Scalar> struct DynamicsProductArguments
    {
        const Scalar* v { nullptr };
        const Scalar* x { nullptr };
        const Scalar* a { nullptr };
        const Scalar* dq { nullptr };
        const Scalar* dv { nullptr };
        const Scalar* dx { nullptr };
        const Scalar* da { nullptr };
        const Scalar* y_bar { nullptr };
        const Scalar* f { nullptr };
        const Scalar* df { nullptr };
        Scalar* y { nullptr };
        Scalar* dy { nullptr };
        Scalar* q_bar { nullptr };
        Scalar* v_bar { nullptr };
        Scalar* x_bar { nullptr };
        Scalar* h { nullptr };
        Scalar* dh { nullptr };
        // (c, l / M), a 6-vector like h: written by centroidal_momentum_keep_center (into
        // center_output) and read by centroidal_momentum_vjp_from_center (from center).
        const Scalar* center { nullptr };
        Scalar* center_output { nullptr };
    };

    template <DynamicsProduct Product, class Context>
    ARTICULUS_HD void run_dynamics_product(Context& context,
        const DynamicsProductArguments<typename Context::scalar_type>& arguments,
        const SpatialMotion<typename Context::value_type>& root_acceleration)
    {
        if constexpr (Product == DynamicsProduct::nonlinear_effects
            || Product == DynamicsProduct::nonlinear_effects_jvp
            || Product == DynamicsProduct::nonlinear_effects_vjp) {
            ZeroAccelerationContext<Context> zero(context);
            zero.v_input = arguments.v;
            zero.tau_output = arguments.y;
            if constexpr (Product == DynamicsProduct::nonlinear_effects) {
                rnea(zero, root_acceleration);
            } else if constexpr (Product == DynamicsProduct::nonlinear_effects_jvp) {
                zero.dq_input = arguments.dq;
                zero.dv_input = arguments.dv;
                zero.dtau_output = arguments.dy;
                rnea_jvp(zero, root_acceleration);
            } else {
                zero.tau_bar_input = arguments.y_bar;
                zero.q_bar_output = arguments.q_bar;
                zero.v_bar_output = arguments.v_bar;
                for (int body = 0; body < zero.body_count(); ++body) {
                    zero.velocity_cotangent(body) = SpatialForce<typename Context::value_type> { };
                    zero.acceleration_cotangent(body)
                        = SpatialForce<typename Context::value_type> { };
                    zero.force_cotangent(body) = SpatialMotion<typename Context::value_type> { };
                }
                rnea_vjp(zero, root_acceleration);
            }
        } else if constexpr (Product == DynamicsProduct::coriolis_matvec) {
            algorithm_core::coriolis_matvec(context, arguments.v, arguments.x, arguments.y);
        } else if constexpr (Product == DynamicsProduct::coriolis_transpose_matvec) {
            algorithm_core::coriolis_transpose_matvec(
                context, arguments.v, arguments.x, arguments.y);
        } else if constexpr (Product == DynamicsProduct::coriolis_matvec_jvp) {
            algorithm_core::coriolis_matvec_jvp(context, arguments.v, arguments.x, arguments.dq,
                arguments.dv, arguments.dx, arguments.y, arguments.dy);
        } else if constexpr (Product == DynamicsProduct::coriolis_transpose_matvec_jvp) {
            algorithm_core::coriolis_transpose_matvec_jvp(context, arguments.v, arguments.x,
                arguments.dq, arguments.dv, arguments.dx, arguments.y, arguments.dy);
        } else if constexpr (Product == DynamicsProduct::coriolis_matvec_vjp) {
            algorithm_core::coriolis_matvec_vjp(context, arguments.v, arguments.x, arguments.y_bar,
                arguments.y, arguments.q_bar, arguments.v_bar, arguments.x_bar);
        } else if constexpr (Product == DynamicsProduct::centroidal_momentum) {
            algorithm_core::centroidal_momentum(context, arguments.x, arguments.h);
        } else if constexpr (Product == DynamicsProduct::centroidal_momentum_jvp) {
            algorithm_core::centroidal_momentum_jvp(
                context, arguments.x, arguments.dq, arguments.dx, arguments.h, arguments.dh);
        } else if constexpr (Product == DynamicsProduct::centroidal_momentum_vjp) {
            algorithm_core::centroidal_momentum_vjp(
                context, arguments.x, arguments.f, arguments.h, arguments.q_bar, arguments.x_bar);
        } else if constexpr (Product == DynamicsProduct::centroidal_momentum_keep_center) {
            algorithm_core::centroidal_momentum_keep_center(
                context, arguments.x, arguments.h, arguments.center_output);
        } else if constexpr (Product == DynamicsProduct::centroidal_momentum_vjp_from_center) {
            algorithm_core::centroidal_momentum_vjp_from_center(context, arguments.x,
                arguments.center, arguments.f, arguments.q_bar, arguments.x_bar);
        } else if constexpr (Product == DynamicsProduct::centroidal_map_transpose_matvec) {
            algorithm_core::centroidal_map_transpose_matvec(context, arguments.f, arguments.y);
        } else if constexpr (Product == DynamicsProduct::centroidal_map_transpose_matvec_jvp) {
            algorithm_core::centroidal_map_transpose_matvec_jvp(
                context, arguments.f, arguments.dq, arguments.df, arguments.y, arguments.dy);
        } else if constexpr (Product
            == DynamicsProduct::centroidal_map_transpose_matvec_keep_center) {
            algorithm_core::centroidal_map_transpose_matvec_keep_center(
                context, arguments.f, arguments.y, arguments.center_output);
        } else if constexpr (Product
            == DynamicsProduct::centroidal_map_transpose_matvec_vjp_from_center) {
            algorithm_core::centroidal_map_transpose_matvec_vjp_from_center(
                context, arguments.center, arguments.f, arguments.x, arguments.q_bar, arguments.h);
        } else if constexpr (Product == DynamicsProduct::centroidal_momentum_time_variation
            || Product == DynamicsProduct::centroidal_momentum_time_variation_jvp
            || Product == DynamicsProduct::centroidal_momentum_time_variation_vjp
            || Product == DynamicsProduct::centroidal_momentum_time_variation_keep_center
            || Product == DynamicsProduct::centroidal_momentum_time_variation_vjp_from_center) {
            context.v_input = arguments.v;
            context.a_input = arguments.a;
            if constexpr (Product == DynamicsProduct::centroidal_momentum_time_variation) {
                algorithm_core::centroidal_momentum_time_variation(
                    context, arguments.h, arguments.dh);
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_jvp) {
                context.dq_input = arguments.dq;
                context.dv_input = arguments.dv;
                context.da_input = arguments.da;
                algorithm_core::centroidal_momentum_time_variation_jvp(
                    context, arguments.h, arguments.dh);
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_keep_center) {
                algorithm_core::centroidal_momentum_time_variation_keep_center(
                    context, arguments.dh, arguments.center_output);
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_vjp_from_center) {
                context.q_bar_output = arguments.q_bar;
                context.v_bar_output = arguments.v_bar;
                context.a_bar_output = arguments.x_bar;
                algorithm_core::centroidal_momentum_time_variation_vjp_from_center(
                    context, arguments.center, arguments.f);
            } else {
                context.q_bar_output = arguments.q_bar;
                context.v_bar_output = arguments.v_bar;
                context.a_bar_output = arguments.x_bar;
                algorithm_core::centroidal_momentum_time_variation_vjp(
                    context, arguments.f, arguments.h);
            }
        } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_transpose_matvec) {
            algorithm_core::centroidal_map_rate_transpose_matvec(
                context, arguments.v, arguments.f, arguments.y);
        } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_matvec_jvp) {
            algorithm_core::centroidal_map_rate_matvec_jvp(context, arguments.v, arguments.x,
                arguments.dq, arguments.dv, arguments.dx, arguments.h, arguments.dh);
        } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_matvec_vjp) {
            algorithm_core::centroidal_map_rate_matvec_vjp(context, arguments.v, arguments.x,
                arguments.f, arguments.h, arguments.q_bar, arguments.v_bar, arguments.x_bar);
        } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp) {
            algorithm_core::centroidal_map_rate_transpose_matvec_jvp(context, arguments.v,
                arguments.f, arguments.dq, arguments.dv, arguments.df, arguments.y, arguments.dy);
        } else if constexpr (Product == DynamicsProduct::generalized_gravity) {
            algorithm_core::generalized_gravity(context, root_acceleration, arguments.y);
        } else if constexpr (Product == DynamicsProduct::generalized_gravity_jvp) {
            algorithm_core::generalized_gravity_jvp(
                context, root_acceleration, arguments.dq, arguments.y, arguments.dy);
        } else if constexpr (Product == DynamicsProduct::generalized_gravity_vjp) {
            algorithm_core::generalized_gravity_vjp(
                context, root_acceleration, arguments.y_bar, arguments.y, arguments.q_bar);
        } else if constexpr (Product == DynamicsProduct::potential_energy) {
            algorithm_core::potential_energy(
                context, root_acceleration, arguments.h, arguments.q_bar);
        } else {
            static_assert(Product == DynamicsProduct::kinetic_energy);
            algorithm_core::kinetic_energy(
                context, arguments.v, arguments.h, arguments.q_bar, arguments.v_bar);
        }
    }

} // namespace articulus::detail::algorithm_core
