#pragma once

// clang-format off
/**
 * @file center_of_mass_jvp.hpp
 * @brief Packed CPU SIMD tangents: see `algorithm/center_of_mass_jvp.hpp`.
 */
// clang-format on

#include <articulus/algorithm/detail/core/center_of_mass.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/tangent_group.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, class T, int Width>
        void center_of_mass_jacobian_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent, int tangent_group = 1)
        {
            const int nv = model.nv();
            if (tangent_group <= 1) {
                for_each_block_pack<HasMimic>(model, workspace, q,
                    [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                        const T* pack_dq = block.input(dq, nv);
                        DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                            nullptr, packed_robot, nullptr, nullptr };
                        context.slot = worker;
                        block.attach(context);
                        context.frame_blocks = nv;
                        context.dq_input = pack_dq;
                        articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                            context, jacobian, jacobian_tangent);
                    });
                return;
            }
            const std::size_t stride = static_cast<std::size_t>(nv) * 3;
            const int robots = workspace.batch_size();
            std::vector<T> dj_tmp(
                jacobian_tangent != nullptr ? static_cast<std::size_t>(robots) * stride : 0);
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.frame_blocks = nv;
                    if (jacobian != nullptr) {
                        articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                            context, jacobian, static_cast<T*>(nullptr));
                    }
                    if (jacobian_tangent == nullptr) {
                        return;
                    }
                    T* pack_dq = block.output_uninitialized(nv);
                    context.dq_input = pack_dq;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        for (int lane = 0; lane < lanes; ++lane) {
                            std::fill_n(
                                dj_tmp.data() + static_cast<std::size_t>(base + lane) * stride,
                                stride, T(0));
                        }
                        articulus::detail::algorithm_core::center_of_mass_jacobian_columns(
                            context, static_cast<T*>(nullptr), dj_tmp.data());
                        for (int lane = 0; lane < lanes; ++lane) {
                            const int robot = base + lane;
                            std::copy_n(dj_tmp.data() + static_cast<std::size_t>(robot) * stride,
                                stride,
                                jacobian_tangent
                                    + (static_cast<std::size_t>(robot) * tangent_group + j)
                                        * stride);
                        }
                    }
                });
        }

        template <class T, int Width>
        void center_of_mass_jacobian_jvp_impl(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* dq, T* jacobian, T* jacobian_tangent, int tangent_group = 1)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            validate_workspace(model, workspace);
#endif
            workspace.invalidate_body_state();
            const std::size_t entries
                = static_cast<std::size_t>(model.nv()) * 3 * workspace.batch_size();
            if (jacobian != nullptr) {
                std::fill_n(jacobian, entries, T(0));
            }
            if (jacobian_tangent != nullptr) {
                std::fill_n(
                    jacobian_tangent, entries * static_cast<std::size_t>(tangent_group), T(0));
            }
            if (model.num_mimic_joints() > 0) {
                center_of_mass_jacobian_jvp_pass<true>(
                    model, workspace, q, dq, jacobian, jacobian_tangent, tangent_group);
            } else {
                center_of_mass_jacobian_jvp_pass<false>(
                    model, workspace, q, dq, jacobian, jacobian_tangent, tangent_group);
            }
        }

        template <bool HasMimic, bool WithVelocity, bool WithAcceleration, class T, int Width>
        void center_of_mass_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
            const T* q, const T* v, const T* a, const T* dq, const T* dv, const T* da, T* com,
            T* dcom, T* vel, T* dvel, T* acc, T* dacc, int tangent_group)
        {
            using Pack = articulus::simd::Pack<T, Width>;
            const int nv = model.nv();
            auto& jvp_storage = workspace.jvp_storage();
            for_each_block_pack<HasMimic>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = WithVelocity ? block.input(v, nv) : nullptr;
                    const T* pack_a = WithAcceleration ? block.input(a, nv) : nullptr;
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_v,
                        pack_a, packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    context.jvp_storage = &jvp_storage;
                    block.attach(context);
                    const int base = block.base;
                    const int lanes = block.lanes();
                    const auto store_primal = [&](T* dst, const Vec3<Pack>& val) {
                        if (dst == nullptr) {
                            return;
                        }
                        alignas(alignof(Pack)) T bx[Width], by[Width], bz[Width];
                        val.x.store(bx);
                        val.y.store(by);
                        val.z.store(bz);
                        for (int lane = 0; lane < lanes; ++lane) {
                            T* row = dst + static_cast<std::size_t>(base + lane) * 3;
                            row[0] = bx[lane];
                            row[1] = by[lane];
                            row[2] = bz[lane];
                        }
                    };
                    const auto store_tangent = [&](T* dst, int j, const Vec3<Pack>& val) {
                        if (dst == nullptr) {
                            return;
                        }
                        alignas(alignof(Pack)) T bx[Width], by[Width], bz[Width];
                        val.x.store(bx);
                        val.y.store(by);
                        val.z.store(bz);
                        for (int lane = 0; lane < lanes; ++lane) {
                            T* row = dst
                                + (static_cast<std::size_t>(base + lane) * tangent_group + j) * 3;
                            row[0] = bx[lane];
                            row[1] = by[lane];
                            row[2] = bz[lane];
                        }
                    };

                    Vec3<Pack> p_com { }, p_vel { }, p_acc { };
                    const Pack inv_mass
                        = articulus::detail::algorithm_core::center_of_mass_jvp_primal<WithVelocity,
                            WithAcceleration>(context, p_com, &p_vel, &p_acc);
                    store_primal(com, p_com);
                    if constexpr (WithVelocity) {
                        store_primal(vel, p_vel);
                    }
                    if constexpr (WithAcceleration) {
                        store_primal(acc, p_acc);
                    }

                    T* pack_dq = block.output_uninitialized(nv);
                    T* pack_dv
                        = WithVelocity && dv != nullptr ? block.output_uninitialized(nv) : nullptr;
                    T* pack_da = WithAcceleration && da != nullptr ? block.output_uninitialized(nv)
                                                                   : nullptr;
                    context.dq_input = pack_dq;
                    context.dv_input = pack_dv;
                    context.da_input = pack_da;
                    for (int j = 0; j < tangent_group; ++j) {
                        block.gather_group(dq, nv, tangent_group, j, pack_dq);
                        if constexpr (WithVelocity) {
                            if (pack_dv != nullptr) {
                                block.gather_group(dv, nv, tangent_group, j, pack_dv);
                            }
                        }
                        if constexpr (WithAcceleration) {
                            if (pack_da != nullptr) {
                                block.gather_group(da, nv, tangent_group, j, pack_da);
                            }
                        }
                        Vec3<Pack> t_com { }, t_vel { }, t_acc { };
                        articulus::detail::algorithm_core::center_of_mass_jvp_tangent<WithVelocity,
                            WithAcceleration>(context, inv_mass, t_com, &t_vel, &t_acc);
                        store_tangent(dcom, j, t_com);
                        if constexpr (WithVelocity) {
                            store_tangent(dvel, j, t_vel);
                        }
                        if constexpr (WithAcceleration) {
                            store_tangent(dacc, j, t_acc);
                        }
                    }
                });
        }

        template <bool HasMimic, class T, int Width>
        void center_of_mass_jvp_group_dispatch(const Model<T>& model,
            Workspace<T, Width>& workspace, const T* q, const T* v, const T* a, const T* dq,
            const T* dv, const T* da, T* com, T* dcom, T* vel, T* dvel, T* acc, T* dacc,
            int tangent_group)
        {
            if (a != nullptr) {
                center_of_mass_jvp_group_pass<HasMimic, true, true>(model, workspace, q, v, a, dq,
                    dv, da, com, dcom, vel, dvel, acc, dacc, tangent_group);
            } else if (v != nullptr) {
                center_of_mass_jvp_group_pass<HasMimic, true, false>(model, workspace, q, v, a, dq,
                    dv, da, com, dcom, vel, dvel, acc, dacc, tangent_group);
            } else {
                center_of_mass_jvp_group_pass<HasMimic, false, false>(model, workspace, q, v, a, dq,
                    dv, da, com, dcom, vel, dvel, acc, dacc, tangent_group);
            }
        }

    } // namespace detail

    // Fused grouped center_of_mass(q[, v[, a]]) JVP in a single pass over the tree.
    template <class T, int Width>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const T* dq, const T* dv, const T* da, T* com, T* dcom, T* vel,
        T* dvel, T* acc, T* dacc, int tangent_group = 1)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        detail::validate_workspace(model, workspace);
#endif
        workspace.invalidate_body_state();
        if (workspace.batch_size() == 0 || tangent_group < 1) {
            return;
        }
        if (model.num_mimic_joints() > 0) {
            detail::center_of_mass_jvp_group_dispatch<true>(model, workspace, q, v, a, dq, dv, da,
                com, dcom, vel, dvel, acc, dacc, tangent_group);
        } else {
            detail::center_of_mass_jvp_group_dispatch<false>(model, workspace, q, v, a, dq, dv, da,
                com, dcom, vel, dvel, acc, dacc, tangent_group);
        }
    }

    // clang-format off
    /** @brief Multi-tangent `center_of_mass_jvp` using `TangentGroup<T>`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void center_of_mass_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* a, const TangentGroup<T>& tangents, T* com, T* dcom, T* vel, T* dvel,
        T* acc, T* dacc)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD center_of_mass_jvp");
        center_of_mass_jvp(model, workspace, q, v, a, tangents.dq, tangents.dv, tangents.da, com,
            dcom, vel, dvel, acc, dacc, tangents.count);
    }

    // clang-format off
    /** @brief See `articulus::center_of_mass_jacobian_jvp`: `array[(column * 3 + component) * batch + robot]`. */
    // clang-format on
    template <class T, int Width>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* dq, T* jacobian, T* jacobian_tangent, int tangent_group = 1)
    {
        detail::center_of_mass_jacobian_jvp_impl(
            model, workspace, q, dq, jacobian, jacobian_tangent, tangent_group);
    }

    // clang-format off
    /** @brief Multi-tangent `center_of_mass_jacobian_jvp` using `TangentGroup<T>`. */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void center_of_mass_jacobian_jvp(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const TangentGroup<T>& tangents, T* jacobian, T* jacobian_tangent)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "SIMD center_of_mass_jacobian_jvp");
        detail::center_of_mass_jacobian_jvp_impl(
            model, workspace, q, tangents.dq, jacobian, jacobian_tangent, tangents.count);
    }

} // namespace articulus::simd
