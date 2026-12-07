#pragma once

// Packed CPU SIMD counterpart of algorithm/detail/mass_matvec_jvp.hpp: single-pass gravity-free
// JVPs of mass_matvec (M(q) x) and inverse_mass_matvec (M(q)^-1 x).

#include <articulus/algorithm/detail/core/aba_jvp.hpp>
#include <articulus/algorithm/detail/core/aba_jvp_mimic.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/rnea_jvp.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/tangent_group.hpp>

#include <cstddef>

namespace articulus::simd::detail
{

    template <bool HasMimic, class T, int Width>
    void mass_matvec_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const T* dq, const T* dx, T* y, T* dy)
    {
        auto& jvp_storage = workspace.jvp_storage();
        const int nv = model.nv();
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_x = block.input(x, nv);
                const T* pack_dq = block.input(dq, nv);
                const T* pack_dx = block.input(dx, nv);
                const T* pack_zero = block.output(nv);
                T* pack_y = block.output(nv);
                T* pack_dy = block.output(nv);
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_zero,
                    pack_x, packed_robot, nullptr, pack_y };
                context.slot = worker;
                block.attach(context);
                context.jvp_storage = &jvp_storage;
                context.dq_input = pack_dq;
                context.dv_input = pack_zero;
                context.da_input = pack_dx;
                context.dtau_output = pack_dy;
                articulus::detail::algorithm_core::rnea_jvp(
                    context, SpatialMotion<Pack<T, Width>> { });
                block.store(pack_y, y, nv);
                block.store(pack_dy, dy, nv);
            });
    }

    template <class T, int Width>
    void mass_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const T* dq, const T* dx, T* y, T* dy)
    {
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            mass_matvec_jvp_pass<true>(model, workspace, q, x, dq, dx, y, dy);
        } else {
            mass_matvec_jvp_pass<false>(model, workspace, q, x, dq, dx, y, dy);
        }
    }

    template <bool HasMimic, class T, int Width>
    void inverse_mass_matvec_jvp_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* x, const T* dq, const T* dx, T* z, T* dz)
    {
        auto& jvp_storage = workspace.jvp_storage();
        auto& storage = workspace.minv_storage();
        const int nv = model.nv();
        auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                T* pack_z = const_cast<T*>(block.input(x, nv));
                const T* pack_dq = block.input(dq, nv);
                const T* pack_dx = block.input(dx, nv);
                const T* pack_zero = block.output(nv);
                T* pack_scratch = block.output(nv);
                T* pack_dz = block.output(nv);
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_zero,
                    nullptr, packed_robot, nullptr, pack_scratch, nullptr, nullptr };
                context.slot = worker;
                block.attach(context);
                if constexpr (HasMimic) {
                    context.mimic_storage = clusters;
                }
                context.storage = &storage;
                context.jvp_storage = &jvp_storage;

                articulus::detail::algorithm_core::initialize_aba_position_only(context);
                if constexpr (HasMimic) {
                    articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                    articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
                } else {
                    articulus::detail::algorithm_core::backward_aba_position_only(context);
                }

                context.dtau_output = pack_z;
                context.ddq_output = pack_z;
                for (int body = 0; body < context.body_count(); ++body) {
                    context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                }
                if constexpr (HasMimic) {
                    articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(
                        context);
                } else {
                    articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
                }

                context.a_input = pack_z;
                context.dq_input = pack_dq;
                context.dv_input = pack_zero;
                context.da_input = nullptr;
                context.dtau_output = pack_dz;
                articulus::detail::algorithm_core::rnea_jvp(
                    context, SpatialMotion<Pack<T, Width>> { });

                const std::size_t entries = static_cast<std::size_t>(nv) * Width;
                for (std::size_t i = 0; i < entries; ++i) {
                    pack_dz[i] = pack_dx[i] - pack_dz[i];
                }
                context.dtau_output = pack_dz;
                context.ddq_output = pack_dz;
                for (int body = 0; body < context.body_count(); ++body) {
                    context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                }
                if constexpr (HasMimic) {
                    articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(
                        context);
                } else {
                    articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
                }

                context.poison(pack_z);
                context.poison(pack_dz);
                block.store(pack_z, z, nv);
                block.store(pack_dz, dz, nv);
            });
    }

    template <class T, int Width>
    void inverse_mass_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const T* dq, const T* dx, T* z, T* dz)
    {
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            inverse_mass_matvec_jvp_pass<true>(model, workspace, q, x, dq, dx, z, dz);
        } else {
            inverse_mass_matvec_jvp_pass<false>(model, workspace, q, x, dq, dx, z, dz);
        }
    }

    template <bool HasMimic, class T, int Width>
    void mass_matvec_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* x, const TangentGroup<T>& tangents, T* y, T* dy)
    {
        auto& jvp_storage = workspace.jvp_storage();
        const int nv = model.nv();
        const int count = tangents.count;
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_x = block.input(x, nv);
                T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                T* pack_dx = tangents.dx != nullptr ? block.output_uninitialized(nv) : nullptr;
                const T* pack_zero = block.output(nv);
                T* pack_y = block.output_uninitialized(nv);
                T* pack_dy = block.output_uninitialized(nv);
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_zero,
                    pack_x, packed_robot, nullptr, pack_y };
                context.slot = worker;
                block.attach(context);
                context.jvp_storage = &jvp_storage;
                articulus::detail::algorithm_core::rnea(context, SpatialMotion<Pack<T, Width>> { });
                block.store(pack_y, y, nv);

                context.dq_input = pack_dq;
                context.dv_input = nullptr;
                context.da_input = pack_dx;
                context.dtau_output = pack_dy;
                for (int j = 0; j < count; ++j) {
                    if (pack_dq != nullptr) {
                        block.gather_group(tangents.dq, nv, count, j, pack_dq);
                    }
                    if (pack_dx != nullptr) {
                        block.gather_group(tangents.dx, nv, count, j, pack_dx);
                    }
                    articulus::detail::algorithm_core::rnea_jvp_tangent(context);
                    block.scatter_group(pack_dy, dy, nv, count, j);
                }
            });
    }

    template <class T, int Width>
    void mass_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const TangentGroup<T>& tangents, T* y, T* dy)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD mass_matvec_jvp");
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            mass_matvec_jvp_group_pass<true>(model, workspace, q, x, tangents, y, dy);
        } else {
            mass_matvec_jvp_group_pass<false>(model, workspace, q, x, tangents, y, dy);
        }
    }

    template <bool HasMimic, class T, int Width>
    void inverse_mass_matvec_jvp_group_pass(const Model<T>& model, Workspace<T, Width>& workspace,
        const T* q, const T* x, const TangentGroup<T>& tangents, T* z, T* dz)
    {
        auto& jvp_storage = workspace.jvp_storage();
        auto& storage = workspace.minv_storage();
        const int nv = model.nv();
        const int count = tangents.count;
        auto* clusters = HasMimic ? &workspace.mimic_storage() : nullptr;
        for_each_block_pack<HasMimic>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                T* pack_z = const_cast<T*>(block.input(x, nv));
                T* pack_dq = tangents.dq != nullptr ? block.output_uninitialized(nv) : nullptr;
                T* pack_dx = tangents.dx != nullptr ? block.output_uninitialized(nv) : nullptr;
                const T* pack_zero = block.output(nv);
                T* pack_scratch = block.output_uninitialized(nv);
                T* pack_dz = block.output_uninitialized(nv);
                DynamicsPassContext<T, Width, HasMimic> context { model, workspace, pack_zero,
                    nullptr, packed_robot, nullptr, pack_scratch, nullptr, nullptr };
                context.slot = worker;
                block.attach(context);
                if constexpr (HasMimic) {
                    context.mimic_storage = clusters;
                }
                context.storage = &storage;
                context.jvp_storage = &jvp_storage;

                articulus::detail::algorithm_core::initialize_aba_position_only(context);
                if constexpr (HasMimic) {
                    articulus::detail::algorithm_core::initialize_mimic_clusters(context);
                    articulus::detail::algorithm_core::backward_aba_clustered<false>(context);
                } else {
                    articulus::detail::algorithm_core::backward_aba_position_only(context);
                }

                context.dtau_output = pack_z;
                context.ddq_output = pack_z;
                for (int body = 0; body < context.body_count(); ++body) {
                    context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                }
                if constexpr (HasMimic) {
                    articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(
                        context);
                } else {
                    articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
                }
                context.poison(pack_z);
                block.store(pack_z, z, nv);

                // Primal RNEA at (q, v=0, a=z, gravity=0) once per robot pack.
                context.a_input = pack_z;
                articulus::detail::algorithm_core::rnea(context, SpatialMotion<Pack<T, Width>> { });

                context.dq_input = pack_dq;
                context.dv_input = nullptr;
                context.da_input = nullptr;
                const std::size_t entries = static_cast<std::size_t>(nv) * Width;
                for (int j = 0; j < count; ++j) {
                    if (pack_dq != nullptr) {
                        block.gather_group(tangents.dq, nv, count, j, pack_dq);
                    }
                    if (pack_dx != nullptr) {
                        block.gather_group(tangents.dx, nv, count, j, pack_dx);
                    }
                    context.dtau_output = pack_dz;
                    articulus::detail::algorithm_core::rnea_jvp_tangent(context);

                    for (std::size_t i = 0; i < entries; ++i) {
                        pack_dz[i] = (pack_dx != nullptr ? pack_dx[i] : T(0)) - pack_dz[i];
                    }
                    context.dtau_output = pack_dz;
                    context.ddq_output = pack_dz;
                    for (int body = 0; body < context.body_count(); ++body) {
                        context.tangent_force(body) = SpatialForce<Pack<T, Width>> { };
                    }
                    if constexpr (HasMimic) {
                        articulus::detail::algorithm_core::solve_mass_clustered_from_aba_factors(
                            context);
                    } else {
                        articulus::detail::algorithm_core::solve_mass_from_aba_factors(context);
                    }
                    context.poison(pack_dz);
                    block.scatter_group(pack_dz, dz, nv, count, j);
                }
            });
    }

    template <class T, int Width>
    void inverse_mass_matvec_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* x, const TangentGroup<T>& tangents, T* z, T* dz)
    {
        articulus::detail::require_tangent_count(tangents.count, "SIMD inverse_mass_matvec_jvp");
        workspace.invalidate_body_state();
        if (model.num_mimic_joints() > 0) {
            inverse_mass_matvec_jvp_group_pass<true>(model, workspace, q, x, tangents, z, dz);
        } else {
            inverse_mass_matvec_jvp_group_pass<false>(model, workspace, q, x, tangents, z, dz);
        }
    }

} // namespace articulus::simd::detail
