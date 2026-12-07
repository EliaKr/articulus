#pragma once

// clang-format off
/**
 * @file nonlinear_effects_jvp.hpp
 * @brief Packed CPU SIMD tangent of the nonlinear effects along @f$(\delta q,\delta v)@f$.
 */
// clang-format on

#include <articulus/algorithm/simd/nonlinear_effects.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    // clang-format off
    /**
     * @brief Per robot, in the batch layouts: @f$h@f$ and its tangent along @f$(\delta q,\delta v)@f$.
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* y, T* dy)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, y, dy);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = y;
        arguments.dy = dy;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, q, arguments);
    }

    /** @overload */
    template <class T, int Width>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, const T* external_forces, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, h, dh);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = h;
        arguments.dy = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, q, arguments, external_forces);
    }

    // clang-format off
    /**
     * @overload
     * @brief With contacts: `contacts.forces[robot * force_dimension + entry]`, and `contacts.tangents`
     * in the same layout (or null). They add to any `external_forces` (which may be null).
     */
    // clang-format on
    template <class T, int Width>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, const T* external_forces,
        const ContactForces<T>& contacts, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, h, dh);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = h;
        arguments.dy = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, q, arguments, external_forces, &contacts);
    }

    // With contacts: `contacts.forces[robot * force_dimension + entry]`, and
    // `contacts.tangents` in the same layout (or null).
    template <class T, int Width>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, const ContactForces<T>& contacts, T* h, T* dh)
    {
        detail::require_coordinate_arrays(model, workspace, v, dq, dv, h, dh);
        detail::DynamicsProductArguments<T> arguments;
        arguments.v = v;
        arguments.dq = dq;
        arguments.dv = dv;
        arguments.y = h;
        arguments.dy = dh;
        detail::run_dynamics_product<detail::DynamicsProduct::nonlinear_effects_jvp>(
            model, workspace, q, arguments, static_cast<const T*>(nullptr), &contacts);
    }

    namespace detail
    {
        template <bool HasMimic, class T, int Width>
        void nonlinear_effects_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const TangentGroup<T>& tangents, const T* external_forces, T* h,
            T* dh, const ContactForces<T>* contacts = nullptr)
        {
            const ContactSetView<T> contact_arrays = contact_view(contacts);
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            const int count = tangents.count;
            const T* contact_tangents = tangents.d_contact_forces != nullptr
                ? tangents.d_contact_forces
                : (contacts != nullptr ? contacts->tangents : nullptr);
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_dv = tangents.dv != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_h = block.output_uninitialized(nv);
                    T* pack_dh = block.output_uninitialized(nv);
                    DynamicsPassContext<T, Width, HasMimic> base { model, workspace, pack_v,
                        nullptr, packed_robot, external_forces, pack_h };
                    base.slot = worker;
                    block.attach(base);
                    attach_contacts(base, contacts, contact_arrays);
                    base.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::ZeroAccelerationContext<
                        DynamicsPassContext<T, Width, HasMimic>>
                        context(base);
                    articulus::detail::algorithm_core::rnea(
                        context, workspace.root_acceleration(packed_robot));
                    block.store(pack_h, h, nv);

                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.external_force_tangents = tangents.d_external_forces;
                    context.contact_force_tangents = contact_tangents;
                    context.dtau_output = pack_dh;
                    context.tangent_group_count = count;
                    for (int j = 0; j < count; ++j) {
                        context.tangent_group_index = j;
                        if (pack_dq != nullptr) {
                            block.gather_group(tangents.dq, nv, count, j, pack_dq);
                        }
                        if (pack_dv != nullptr) {
                            block.gather_group(tangents.dv, nv, count, j, pack_dv);
                        }
                        articulus::detail::algorithm_core::rnea_jvp_tangent(context);
                        block.scatter_group(pack_dh, dh, nv, count, j);
                    }
                });
        }
    } // namespace detail

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const TangentGroup<T>& tangents, const T* external_forces, T* h, T* dh,
        const ContactForces<T>* contacts = nullptr)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD nonlinear_effects_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const auto n = static_cast<std::size_t>(workspace.batch_size());
        articulus::detail::require_buffer(q, n * model.nq(), "q input");
        articulus::detail::require_buffer(v, n * model.nv(), "v input");
        articulus::detail::require_buffer(h, n * model.nv(), "h output");
        articulus::detail::require_buffer(
            dh, n * static_cast<std::size_t>(tangents.count) * model.nv(), "dh output");
#endif
        detail::validate_contacts(model, workspace, contacts);
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            detail::nonlinear_effects_jvp_group_pass<true>(
                model, workspace, q, v, tangents, external_forces, h, dh, contacts);
        } else {
            detail::nonlinear_effects_jvp_group_pass<false>(
                model, workspace, q, v, tangents, external_forces, h, dh, contacts);
        }
    }

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    void nonlinear_effects_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const TangentGroup<T>& tangents, T* h, T* dh)
    {
        nonlinear_effects_jvp(
            model, workspace, q, v, tangents, static_cast<const T*>(nullptr), h, dh);
    }

} // namespace articulus::simd
