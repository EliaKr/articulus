#pragma once

#include <articulus/algorithm/detail/contacts.hpp>
#include <articulus/algorithm/detail/core/dynamics_products.hpp>
#include <articulus/algorithm/detail/dynamics_context.hpp>
#include <articulus/algorithm/jvp_workspace.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/tangent_group.hpp>
#include <articulus/algorithm/vjp_workspace.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace articulus::detail
{

    using algorithm_core::DynamicsProduct;
    template <class T> using DynamicsProductArguments = algorithm_core::DynamicsProductArguments<T>;

    // A null workspace or force array must not take part in deducing T.
    template <class T> struct not_deduced
    {
        using type = T;
    };

    // The context of the matrix-free products: the dynamics arrays, the world transforms and the
    // ABA arrays they borrow as scratch, and the tangent and cotangent arrays of whichever of the
    // two workspaces the call has.
    template <bool HasMimic, class T>
    DynamicsContext<T, HasMimic> dynamics_product_context(const ModelView<T>& model,
        Workspace<T>& workspace, typename not_deduced<JvpWorkspace<T>>::type* jvp,
        typename not_deduced<VjpWorkspace<T>>::type* vjp,
        typename not_deduced<const SpatialForce<T>>::type* external_forces)
    {
        DynamicsContext<T, HasMimic> context { model, nullptr, nullptr, workspace.Xup.data(),
            workspace.v.data(), workspace.a.data(), workspace.c.data(), workspace.frame_v.data(),
            workspace.frame_a.data(), workspace.f.data(), external_forces, nullptr };
        context.articulated_inertia_data = workspace.articulated_inertia.data();
        context.crba_composite_inertia_data = workspace.crba_composite_inertia_data();
        context.articulated_bias_data = workspace.articulated_bias.data();
        context.minv_world_transform_data = workspace.minv_world_transform_data();
        if (jvp != nullptr) {
            context.tangent_velocity_data = jvp->tangent_velocity_data();
            context.tangent_acceleration_data = jvp->tangent_acceleration_data();
            context.tangent_force_data = jvp->tangent_force_data();
        }
        if (vjp != nullptr) {
            context.velocity_cotangent_data = vjp->velocity_cotangent_data();
            context.acceleration_cotangent_data = vjp->acceleration_cotangent_data();
            context.force_cotangent_data = vjp->force_cotangent_data();
        }
        return context;
    }

    template <class T, class... Arrays>
    void require_coordinate_arrays(const ModelView<T>& model, const Arrays*... arrays)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        (require_buffer(arrays, static_cast<std::size_t>(model.nv), "coordinate array"), ...);
#else
        (void)model;
        ((void)arrays, ...);
#endif
    }

    template <class T>
    void require_finite_dynamics_product_inputs(const ModelView<T>& model, const T* q,
        const DynamicsProductArguments<T>& arguments, int tangent_count = 1)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        require_finite_buffer(q, static_cast<std::size_t>(model.nq), "q input");
        const std::size_t nv = static_cast<std::size_t>(model.nv);
        const std::size_t tangent_nv = static_cast<std::size_t>(tangent_count) * nv;
        const std::size_t tangent_6 = static_cast<std::size_t>(tangent_count) * 6;
        if (arguments.v != nullptr) {
            require_finite_buffer(arguments.v, nv, "v input");
        }
        if (arguments.x != nullptr) {
            require_finite_buffer(arguments.x, nv, "x input");
        }
        if (arguments.a != nullptr) {
            require_finite_buffer(arguments.a, nv, "a input");
        }
        if (arguments.dq != nullptr) {
            require_finite_buffer(arguments.dq, tangent_nv, "dq input");
        }
        if (arguments.dv != nullptr) {
            require_finite_buffer(arguments.dv, tangent_nv, "dv input");
        }
        if (arguments.dx != nullptr) {
            require_finite_buffer(arguments.dx, tangent_nv, "dx input");
        }
        if (arguments.da != nullptr) {
            require_finite_buffer(arguments.da, tangent_nv, "da input");
        }
        if (arguments.y_bar != nullptr) {
            require_finite_buffer(arguments.y_bar, nv, "y_bar input");
        }
        if (arguments.f != nullptr) {
            require_finite_buffer(arguments.f, 6, "f input");
        }
        if (arguments.df != nullptr) {
            require_finite_buffer(arguments.df, tangent_6, "df input");
        }
#else
        (void)model;
        (void)q;
        (void)arguments;
        (void)tangent_count;
#endif
    }

    template <DynamicsProduct Product, class T>
    void run_dynamics_product(const ModelView<T>& model, Workspace<T>& workspace,
        typename not_deduced<JvpWorkspace<T>>::type* jvp,
        typename not_deduced<VjpWorkspace<T>>::type* vjp, const T* q,
        const DynamicsProductArguments<T>& arguments,
        typename not_deduced<const SpatialForce<T>>::type* external_forces = nullptr,
        typename not_deduced<const ContactForces<T>>::type* contacts = nullptr)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        validate_workspace(model, workspace);
        if (jvp != nullptr) {
            validate_jvp_workspace(model, *jvp);
        }
        if (vjp != nullptr) {
            validate_vjp_workspace(model, *vjp);
        }
        require_finite_dynamics_product_inputs(model, q, arguments);
#endif
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(model, q, workspace);
        // A named array: nvcc 12.9 mistranslated the range-for over the braced list here.
        T* const outputs[]
            = { arguments.y, arguments.dy, arguments.q_bar, arguments.v_bar, arguments.x_bar };
        for (T* output : outputs) {
            if (output != nullptr) {
                std::fill(output, output + model.nv, T(0));
            }
        }
        const SpatialMotion<T> root_acceleration { Vec3<T> { }, -model.gravity };
        const auto run = [&](auto mimic) {
            auto context = dynamics_product_context<decltype(mimic)::value>(
                model, workspace, jvp, vjp, external_forces);
            AttachedContacts<T> attached;
            attach_contacts(context, workspace, contacts, attached);
            algorithm_core::run_dynamics_product<Product>(context, arguments, root_acceleration);
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

    template <DynamicsProduct Product, class T>
    void run_dynamics_product_jvp_group(const ModelView<T>& model, Workspace<T>& workspace,
        JvpWorkspace<T>& jvp, const T* q, const DynamicsProductArguments<T>& arguments, int count)
    {
        require_tangent_count(count, "dynamics_product_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        validate_workspace(model, workspace);
        validate_jvp_workspace(model, jvp);
        require_finite_dynamics_product_inputs(model, q, arguments, count);
#endif
        workspace.invalidate_body_state();
        compute_dynamics_kinematics(model, q, workspace);
        const std::size_t nv = static_cast<std::size_t>(model.nv);
        const SpatialMotion<T> root_acceleration { Vec3<T> { }, -model.gravity };
        const auto run = [&](auto mimic) {
            auto context = dynamics_product_context<decltype(mimic)::value>(
                model, workspace, &jvp, nullptr, nullptr);
            for (int j = 0; j < count; ++j) {
                const std::size_t j_nv = static_cast<std::size_t>(j) * nv;
                const std::size_t j_6 = static_cast<std::size_t>(j) * 6;
                DynamicsProductArguments<T> arg_j = arguments;
                if (arg_j.dq != nullptr) {
                    arg_j.dq += j_nv;
                }
                if (arg_j.dv != nullptr) {
                    arg_j.dv += j_nv;
                }
                if (arg_j.dx != nullptr) {
                    arg_j.dx += j_nv;
                }
                if (arg_j.da != nullptr) {
                    arg_j.da += j_nv;
                }
                if (arg_j.df != nullptr) {
                    arg_j.df += j_6;
                }
                if (arg_j.dy != nullptr) {
                    arg_j.dy += j_nv;
                    std::fill(arg_j.dy, arg_j.dy + nv, T(0));
                }
                if (arg_j.dh != nullptr) {
                    arg_j.dh += j_6;
                }
                if (arg_j.y != nullptr) {
                    std::fill(arg_j.y, arg_j.y + nv, T(0));
                }
                algorithm_core::run_dynamics_product<Product>(context, arg_j, root_acceleration);
            }
        };
        if (model.nmimic > 0) {
            run(std::true_type { });
        } else {
            run(std::false_type { });
        }
    }

} // namespace articulus::detail
