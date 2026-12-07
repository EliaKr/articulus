#pragma once

// clang-format off
/**
 * @file energy_jvp.hpp
 * @brief Packed CPU SIMD tangents: see `algorithm/energy_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    // clang-format off
    /** @brief Per robot, in the batch layouts: `articulus::generalized_gravity_jvp`. */
    // clang-format on
    template <class T, int Width>
    void generalized_gravity_jvp(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* dq, T* g, T* dg)
    {
        detail::require_coordinate_arrays(model, workspace, dq, g, dg);
        detail::energy_product<detail::DynamicsProduct::generalized_gravity_jvp, T, Width>(
            model, workspace, q, nullptr, dq, nullptr, g, dg, nullptr, nullptr, nullptr);
    }

    namespace detail
    {
        template <bool HasMimic, class T, int Width>
        void generalized_gravity_jvp_group_pass(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const TangentGroup<T>& tangents, T* g,
            T* dg)
        {
            const int nv = model.nv();
            const int count = tangents.count;
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_g = block.output(nv);
                    T* pack_dg = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    const auto root = workspace.root_acceleration(packed_robot);
                    articulus::detail::algorithm_core::add_world_map_transpose(
                        context, root, pack_g);
                    block.store(pack_g, g, nv);

                    for (int j = 0; j < count; ++j) {
                        block.zero(pack_dg, nv);
                        if (pack_dq != nullptr) {
                            block.gather_group(tangents.dq, nv, count, j, pack_dq);
                            articulus::detail::algorithm_core::add_world_rate_transpose(
                                context, pack_dq, root, pack_dg);
                        }
                        block.scatter_group(pack_dg, dg, nv, count, j);
                    }
                });
        }
    } // namespace detail

    /** @overload */
    template <class T, int Width = native_width_v<T>>
    void generalized_gravity_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const TangentGroup<T>& tangents, T* g, T* dg)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD generalized_gravity_jvp");
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
        const auto n = static_cast<std::size_t>(workspace.batch_size());
        articulus::detail::require_buffer(q, n * model.nq(), "q input");
        articulus::detail::require_buffer(g, n * model.nv(), "g output");
        articulus::detail::require_buffer(
            dg, n * static_cast<std::size_t>(tangents.count) * model.nv(), "dg output");
#endif
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            detail::generalized_gravity_jvp_group_pass<true>(model, workspace, q, tangents, g, dg);
        } else {
            detail::generalized_gravity_jvp_group_pass<false>(model, workspace, q, tangents, g, dg);
        }
    }

} // namespace articulus::simd
