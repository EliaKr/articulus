#pragma once

// Dual-index CUDA context for multi-tangent (TangentGroup) JVP kernels:
//   - primal state (Xup, v, a, f), optional ABA factors (U, D, Dinv, mimic clusters), primal
//     inputs (v, a, contact_forces) and per-robot parameters are read-only at `primal_env = row /
//     k`;
//   - tangent inputs (dq, dv, da, dtau, external_force_tangents, contact_force_tangents) and
//     outputs (dtau_output, ddq_output) are indexed at `tangent_env = row`;
//   - per-thread mutable tangent arrays (tangent_v, tangent_a, tangent_f, articulated_u) live in
//     compact per-block dynamic shared memory (`TangentBlockScratch`) or a minimal global tangent
//     scratch buffer — never allocating a full `Batch(B * k)` primal workspace and never running
//     `repeat_rows`.

#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/cuda/detail/rnea_state.hpp>
#include <articulus/algorithm/detail/core/motion.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/batch/batch.hpp>

#include "launch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace articulus::cuda::detail
{

    // Per-thread pointers for mutable tangent-only scratch (shared memory or global fallback).
    template <class T> struct TangentScratchArrays
    {
        SpatialMotion<T>* tangent_v { nullptr };
        SpatialMotion<T>* tangent_a { nullptr };
        SpatialForce<T>* tangent_f { nullptr };
        T* articulated_u { nullptr };
        // Optional contact scratch (only when contact_set != nullptr).
        SpatialForce<T>* contact_tangent { nullptr };
        SpatialMotion<T>* contact_motion { nullptr };
        SpatialTransform<T>* world_transform { nullptr };
        int stride { 1 };
        int lane { 0 };

        __device__ std::size_t index(std::size_t entry) const
        {
            return entry * static_cast<std::size_t>(stride) + static_cast<std::size_t>(lane);
        }
    };

    // Compact dynamic shared-memory layout for tangent-only kernels (18 * njoints + nv scalars per
    // thread — ~3x smaller than full ABA BlockScratch).
    template <class T> struct TangentBlockScratch
    {
        bool with_u { false };
        bool with_contacts { false };
        bool with_world_contacts { false };

        __host__ __device__ static constexpr std::size_t aligned(std::size_t bytes)
        {
            return (bytes + 15) / 16 * 16;
        }

        __host__ __device__ std::size_t bytes_for_block(
            const ModelView<T>& model, int threads) const
        {
            const std::size_t n = static_cast<std::size_t>(model.njoints);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t r = static_cast<std::size_t>(threads);
            std::size_t total = aligned(n * r * sizeof(SpatialMotion<T>)) // tangent_v
                + aligned(n * r * sizeof(SpatialMotion<T>)) // tangent_a
                + aligned(n * r * sizeof(SpatialForce<T>)); // tangent_f
            if (with_u) {
                total += aligned(nv * r * sizeof(T));
            }
            if (with_contacts) {
                total += aligned(n * r * sizeof(SpatialForce<T>));
                if (with_world_contacts) {
                    total += aligned(n * r * sizeof(SpatialMotion<T>))
                        + aligned(n * r * sizeof(SpatialTransform<T>));
                }
            }
            return total;
        }

        __device__ TangentScratchArrays<T> carve(
            unsigned char* base, const ModelView<T>& model) const
        {
            TangentScratchArrays<T> out { };
            out.stride = static_cast<int>(blockDim.x);
            out.lane = static_cast<int>(threadIdx.x);
            const std::size_t n = static_cast<std::size_t>(model.njoints);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t r = static_cast<std::size_t>(blockDim.x);
            const auto take = [](unsigned char*& cursor, auto*& array, std::size_t count) {
                using Element = std::remove_reference_t<decltype(*array)>;
                array = reinterpret_cast<Element*>(cursor);
                cursor += aligned(count * sizeof(Element));
            };
            take(base, out.tangent_v, n * r);
            take(base, out.tangent_a, n * r);
            take(base, out.tangent_f, n * r);
            if (with_u) {
                take(base, out.articulated_u, nv * r);
            }
            if (with_contacts) {
                take(base, out.contact_tangent, n * r);
                if (with_world_contacts) {
                    take(base, out.contact_motion, n * r);
                    take(base, out.world_transform, n * r);
                }
            }
            return out;
        }
    };

    // Global fallback layout for TangentScratchArrays when shared memory is insufficient or
    // disabled: `total_rows` threads, coordinate-major (entry * total_rows + row).
    template <class T>
    __host__ __device__ std::size_t tangent_global_scratch_entries(const ModelView<T>& model,
        std::size_t total_rows, bool with_u, bool with_contacts, bool with_world_contacts,
        const MimicLayout<T>* mimic = nullptr)
    {
        const std::size_t n = static_cast<std::size_t>(model.njoints);
        const std::size_t nv = static_cast<std::size_t>(model.nv);
        std::size_t per_row = 18 * n + (with_u ? nv : 0);
        if (with_contacts) {
            per_row += 6 * n;
            if (with_world_contacts) {
                per_row += 18 * n; // contact_motion (6) + world_transform (12)
            }
        }
        if (mimic != nullptr && model.nmimic > 0) {
            per_row += 2 * static_cast<std::size_t>(mimic->k)
                + static_cast<std::size_t>(model.ncluster) + static_cast<std::size_t>(mimic->tmp);
        }
        return per_row * total_rows;
    }

    template <class T>
    __device__ TangentScratchArrays<T> tangent_global_scratch_view(T* buffer,
        const ModelView<T>& model, std::size_t total_rows, int row, bool with_u, bool with_contacts,
        bool with_world_contacts)
    {
        TangentScratchArrays<T> out { };
        out.stride = static_cast<int>(total_rows);
        out.lane = row;
        const std::size_t n = static_cast<std::size_t>(model.njoints);
        const std::size_t nv = static_cast<std::size_t>(model.nv);
        T* cursor = buffer;
        out.tangent_v = reinterpret_cast<SpatialMotion<T>*>(cursor);
        cursor += 6 * n * total_rows;
        out.tangent_a = reinterpret_cast<SpatialMotion<T>*>(cursor);
        cursor += 6 * n * total_rows;
        out.tangent_f = reinterpret_cast<SpatialForce<T>*>(cursor);
        cursor += 6 * n * total_rows;
        if (with_u) {
            out.articulated_u = cursor;
            cursor += nv * total_rows;
        }
        if (with_contacts) {
            out.contact_tangent = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += 6 * n * total_rows;
            if (with_world_contacts) {
                out.contact_motion = reinterpret_cast<SpatialMotion<T>*>(cursor);
                cursor += 6 * n * total_rows;
                out.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
                cursor += 12 * n * total_rows;
            }
        }
        return out;
    }

    // Choose block size for a TangentBlockScratch kernel, or 0 to use global fallback.
    template <class T, class Kernel>
    int tangent_block_scratch_threads(Kernel kernel, std::size_t total_rows,
        const TangentBlockScratch<T>& layout, const ModelView<T>& model)
    {
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        int block_limit = 0;
        check(cudaDeviceGetAttribute(&block_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device),
            "cudaDeviceGetAttribute shared memory per block");
        cudaFuncAttributes attrs { };
        check(cudaFuncGetAttributes(&attrs, kernel), "cudaFuncGetAttributes tangent block scratch");
        const std::size_t static_shared = attrs.sharedSizeBytes;
        const std::size_t optin_bytes = static_cast<std::size_t>(block_limit);
        const std::size_t limit = optin_bytes > static_shared ? optin_bytes - static_shared : 0;
        if (layout.bytes_for_block(model, 1) > limit) {
            return 0;
        }
        int max_fit = static_cast<int>(std::min<std::size_t>(64, total_rows));
        while (max_fit > 1 && layout.bytes_for_block(model, max_fit) > limit) {
            --max_fit;
        }
        // Prefer multiples of 32 (or power-of-2) for warp efficiency.
        int threads = max_fit >= 64 ? 64 : (max_fit >= 32 ? 32 : max_fit);
        if (threads < 16 && total_rows >= 64) {
            return 0;
        }
        static std::mutex optin_mutex;
        static std::unordered_map<const void*, std::uint64_t> configured_devices;
        const void* key = reinterpret_cast<const void*>(kernel);
        bool needs_optin = true;
        if (device >= 0 && device < 64) {
            std::lock_guard<std::mutex> lock(optin_mutex);
            needs_optin = (configured_devices[key] & (std::uint64_t(1) << device)) == 0;
        }
        if (needs_optin) {
            check(cudaFuncSetAttribute(
                      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(limit)),
                "cudaFuncSetAttribute tangent dynamic shared memory");
            if (device >= 0 && device < 64) {
                std::lock_guard<std::mutex> lock(optin_mutex);
                configured_devices[key] |= (std::uint64_t(1) << device);
            }
        }
        return threads;
    }

    template <class T, bool HasMimic = false, bool PrecomputedInertia = false,
        bool HasFactors = false, bool HasMultiDof = true>
    struct KeptTangentContext
    {
        static constexpr bool has_mimic = HasMimic;
        static constexpr bool has_multi_dof = HasMultiDof;
        using value_type = T;
        using scalar_type = T;

        ModelView<T> model;
        int primal_env { 0 };
        int tangent_env { 0 };
        RneaStateLayout<T> state_layout { };
        const T* state_kept { nullptr };
        AbaFactorLayout<T> factor_layout { };
        const T* factor_kept { nullptr };

        // Primal inputs (indexed by primal_env).
        const T* v_input { nullptr };
        const T* a_input { nullptr };
        const T* contact_forces { nullptr };
        const ContactSetView<T>* contact_set { nullptr };

        // Tangent inputs & outputs (indexed by tangent_env).
        const T* dq_input { nullptr };
        const T* dv_input { nullptr };
        const T* da_input { nullptr };
        const T* tau_input { nullptr }; // dtau in aba_jvp_tangent_from_forces
        const T* external_force_tangents { nullptr };
        const T* contact_force_tangents { nullptr };
        T* dtau_output { nullptr };
        T* ddq_output { nullptr };

        TangentScratchArrays<T> scratch { };

        // Mimic cluster RHS scratch (per tangent row, only when HasMimic && HasFactors).
        MimicLayout<T> mimic_layout { };
        T* mimic_rhs_base { nullptr };

        // Optional model parameter tangents (null when unused -> zero overhead).
        const ParameterTangents<T>* param_tangents { nullptr };
        bool parameter_gravity_active { true };
        bool parameter_passive_active { true };

        __device__ int body_count() const { return model.njoints; }
        __device__ int velocity_dimension() const { return model.nv; }
        __device__ int parent(int body) const { return model.parent[body]; }
        __device__ int joint_dimension(int body) const { return model.joint_nv[body]; }
        __device__ int velocity_index(int body) const { return model.v_index[body]; }

        __device__ std::size_t primal_state_entry(std::size_t index) const
        {
            return index * static_cast<std::size_t>(state_layout.batch)
                + static_cast<std::size_t>(primal_env);
        }

        __device__ std::size_t primal_factor_entry(std::size_t index) const
        {
            return index * static_cast<std::size_t>(factor_layout.batch)
                + static_cast<std::size_t>(primal_env);
        }

        __device__ std::size_t primal_coord(int coordinate) const
        {
            return static_cast<std::size_t>(primal_env) * model.nv + coordinate;
        }

        __device__ std::size_t tangent_coord(int coordinate) const
        {
            return static_cast<std::size_t>(tangent_env) * model.nv + coordinate;
        }

        // Read-only primal body state from kept RneaStateLayout.
        __device__ const SpatialTransform<T>& xup(int body) const
        {
            return state_layout.Xup(const_cast<T*>(state_kept))[primal_state_entry(body)];
        }

        __device__ const SpatialMotion<T>& velocity(int body) const
        {
            return state_layout.v(const_cast<T*>(state_kept))[primal_state_entry(body)];
        }

        __device__ const SpatialMotion<T>& acceleration(int body) const
        {
            return state_layout.a(const_cast<T*>(state_kept))[primal_state_entry(body)];
        }

        __device__ const SpatialForce<T>& force(int body) const
        {
            return state_layout.f(const_cast<T*>(state_kept))[primal_state_entry(body)];
        }

        // Recompute c(body) = v(body) x jv(body) in registers instead of storing 6 scalars/body.
        __device__ SpatialMotion<T> c(int body) const
        {
            return v_input != nullptr ? cross_motion(velocity(body), joint_velocity(body))
                                      : SpatialMotion<T> { };
        }

        __device__ SpatialInertia<T> inertia(int body) const
        {
            if constexpr (PrecomputedInertia) {
                return model.inertia[body];
            } else {
                return model.compact_inertia[model.inertia_index(body, primal_env)].expand();
            }
        }

        __device__ SpatialMotion<T> joint_subspace(int body, int column) const
        {
            return model.joint_subspaces[body * 6 + column];
        }

        __device__ SpatialMotion<T> joint_motion_at(int body, const T* input, int env) const
        {
            SpatialMotion<T> result;
            if constexpr (HasMimic) {
                if (model.nmimic > 0 && model.mimic_source[body] >= 0) {
                    const std::size_t idx = static_cast<std::size_t>(env) * model.nv
                        + model.v_index[model.mimic_source[body]];
                    return model.joint_subspaces[body * 6]
                        * (model.mimic_multiplier[body] * input[idx]);
                }
            }
            const int vi = model.v_index[body];
            if (vi >= 0) {
                const SpatialMotion<T>* subspaces = model.joint_subspaces + body * 6;
                const std::size_t base = static_cast<std::size_t>(env) * model.nv + vi;
                for (int column = 0; column < model.joint_nv[body]; ++column) {
                    result += subspaces[column] * input[base + column];
                }
            }
            return result;
        }

        __device__ SpatialMotion<T> joint_velocity(int body) const
        {
            return v_input != nullptr ? joint_motion_at(body, v_input, primal_env)
                                      : SpatialMotion<T> { };
        }

        __device__ SpatialMotion<T> joint_acceleration(int body) const
        {
            return a_input != nullptr ? joint_motion_at(body, a_input, primal_env)
                                      : SpatialMotion<T> { };
        }

        __device__ SpatialMotion<T> joint_motion_tangent(int body) const
        {
            return dq_input != nullptr ? joint_motion_at(body, dq_input, tangent_env)
                                       : SpatialMotion<T> { };
        }

        __device__ SpatialMotion<T> joint_velocity_tangent(int body) const
        {
            return dv_input != nullptr ? joint_motion_at(body, dv_input, tangent_env)
                                       : SpatialMotion<T> { };
        }

        __device__ SpatialMotion<T> joint_acceleration_tangent(int body) const
        {
            return da_input != nullptr ? joint_motion_at(body, da_input, tangent_env)
                                       : SpatialMotion<T> { };
        }

        // Mutable tangent body arrays.
        __device__ SpatialMotion<T>& tangent_velocity(int body)
        {
            return scratch.tangent_v[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialMotion<T>& tangent_acceleration(int body)
        {
            return scratch.tangent_a[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialForce<T>& tangent_force(int body)
        {
            return scratch.tangent_f[scratch.index(static_cast<std::size_t>(body))];
        }

        // External force & contact force tangents.
        __device__ bool has_external_force_tangents() const
        {
            return external_force_tangents != nullptr || contact_set != nullptr;
        }

        __device__ SpatialForce<T> body_external_force_tangent(int body) const
        {
            if (external_force_tangents == nullptr) {
                return SpatialForce<T> { };
            }
            const T* f = external_force_tangents
                + (static_cast<std::size_t>(tangent_env) * model.njoints + body) * 6;
            return { { f[0], f[1], f[2] }, { f[3], f[4], f[5] } };
        }

        __device__ SpatialForce<T>& contact_tangent(int body)
        {
            return scratch.contact_tangent[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialMotion<T>& contact_motion(int body)
        {
            return scratch.contact_motion[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ SpatialTransform<T>& minv_world_transform(int body)
        {
            return scratch.world_transform[scratch.index(static_cast<std::size_t>(body))];
        }

        __device__ T contact_value(const T* array, int entry) const
        {
            const int env = (array == contact_forces) ? primal_env : tangent_env;
            return array[static_cast<std::size_t>(env) * contact_set->force_dimension + entry];
        }

        __device__ SpatialForce<T> external_force_tangent(int body)
        {
            if (contact_set != nullptr) {
                return body_external_force_tangent(body) + contact_tangent(body);
            }
            return body_external_force_tangent(body);
        }

        // Torque tangent outputs and residual reads (indexed by tangent_env).
        __device__ void store_torque_tangent(int body, int column, T value)
        {
            dtau_output[tangent_coord(model.v_index[body] + column)] = value;
        }

        __device__ void add_torque_tangent(int body, int column, T value)
        {
            dtau_output[tangent_coord(model.v_index[body] + column)] += value;
        }

        __device__ T residual_component(int body, int column) const
        {
            return dtau_output[tangent_coord(model.v_index[body] + column)];
        }

        __device__ T tau(int body, int column) const
        {
            const int vi = model.v_index[body];
            return (vi >= 0 && tau_input != nullptr) ? tau_input[tangent_coord(vi + column)] : T(0);
        }

        __device__ void store_ddq(int body, int column, T value)
        {
            ddq_output[tangent_coord(model.v_index[body] + column)] = value;
        }

        // Joint dynamics tangent (reads primal v at primal_env, tangent dv/da at tangent_env).
        __device__ bool has_joint_dynamics() const { return model.has_joint_dynamics(); }

        __device__ T joint_passive_slope(int body, int column) const
        {
            const int vi = model.v_index[body] + column;
            return v_input != nullptr
                ? model.joint_passive_slope(vi, primal_env, v_input[primal_coord(vi)])
                : T(0);
        }

        __device__ T joint_dynamics_torque_tangent(int body, int column) const
        {
            const int vi = model.v_index[body] + column;
            return (da_input != nullptr
                           ? model.joint_armature(vi, primal_env) * da_input[tangent_coord(vi)]
                           : T(0))
                + (dv_input != nullptr
                        ? joint_passive_slope(body, column) * dv_input[tangent_coord(vi)]
                        : T(0));
        }

        // Mimic torque tangent projection.
        __device__ int mimic_count() const { return model.nmimic; }

        __device__ void accumulate_mimic_torque_tangent(int index)
        {
            const int body = model.mimic_bodies[index];
            dtau_output[tangent_coord(model.v_index[model.mimic_source[body]])]
                += model.mimic_multiplier[body]
                * articulus::detail::algorithm_core::motion_force_dot(
                    model.joint_subspaces[body * 6], tangent_force(body));
        }

        // Read-only ABA factors from AbaFactorLayout (indexed by primal_env) + mutable u.
        __device__ const SpatialForce<T>& articulated_U(int body, int column) const
        {
            const std::size_t coord = static_cast<std::size_t>(model.v_index[body] + column);
            return factor_layout.U(const_cast<T*>(factor_kept))[primal_factor_entry(coord)];
        }

        __device__ T articulated_D_factor(int body, int row, int column) const
        {
            const std::size_t coord = static_cast<std::size_t>(model.v_index[body] + row);
            return factor_layout.D_factor(
                const_cast<T*>(factor_kept))[primal_factor_entry(coord * 6 + column)];
        }

        __device__ T articulated_D_inverse_scalar(int body) const
        {
            return factor_layout.D_inverse_scalar(
                const_cast<T*>(factor_kept))[primal_factor_entry(static_cast<std::size_t>(body))];
        }

        __device__ T articulated_u(int body, int column) const
        {
            const std::size_t coord = static_cast<std::size_t>(model.v_index[body] + column);
            return scratch.articulated_u[scratch.index(coord)];
        }

        __device__ void set_articulated_u(int body, int column, T value)
        {
            const std::size_t coord = static_cast<std::size_t>(model.v_index[body] + column);
            scratch.articulated_u[scratch.index(coord)] = value;
        }

        // Mimic cluster factor reads (primal_env) and RHS scratch (tangent_env).
        __device__ const ModelView<T>& mimic_view() const { return model; }

        __device__ const SpatialForce<T>* mimic_ub() const
        {
            return factor_layout.mimic_forces(const_cast<T*>(factor_kept))
                + static_cast<std::size_t>(primal_env) * 2 * factor_layout.k;
        }

        __device__ const SpatialForce<T>* mimic_ustar() const
        {
            return mimic_ub() + factor_layout.k;
        }

        __device__ const T* mimic_dstar() const
        {
            return factor_layout.mimic_dstar(const_cast<T*>(factor_kept))
                + static_cast<std::size_t>(primal_env) * factor_layout.k2;
        }

        __device__ T* mimic_eacc() const { return mimic_rhs_base; }
        __device__ T* mimic_estar() const { return mimic_rhs_base + mimic_layout.k; }
        __device__ T* mimic_value() const { return mimic_rhs_base + 2 * mimic_layout.k; }

        __device__ T* mimic_tmp() const
        {
            return mimic_rhs_base + 2 * mimic_layout.k + model.ncluster;
        }

        __device__ const int* mimic_sq_offset() const { return mimic_layout.sq_offset; }

        __device__ void poison(T* output) const
        {
            const T nan = std::numeric_limits<T>::quiet_NaN();
            for (int dof = 0; dof < model.nv; ++dof) {
                output[tangent_coord(dof)] = nan;
            }
        }

        // --- Parameter tangent hooks ---

        __device__ SpatialTransform<T> body_xtree(int body) const
        {
            return model.xtree_of(body, primal_env);
        }

        __device__ bool has_parameter_tangents() const
        {
            return param_tangents != nullptr && !param_tangents->empty();
        }

        __device__ void set_parameter_gravity_and_passive(bool gravity_active, bool passive_active)
        {
            parameter_gravity_active = gravity_active;
            parameter_passive_active = passive_active;
        }

        __device__ bool has_placement_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_placement();
        }

        __device__ bool has_inertia_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_inertia();
        }

        __device__ bool has_gravity_tangent() const
        {
            return parameter_gravity_active && param_tangents != nullptr
                && param_tangents->gravity != nullptr;
        }

        __device__ bool has_parameter_joint_dynamics_tangents() const
        {
            return param_tangents != nullptr && param_tangents->has_joint_dynamics();
        }

        __device__ SpatialMotion<T> placement_motion_tangent(int body) const
        {
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t e = static_cast<std::size_t>(tangent_env);
            const bool has_eta = param_tangents->placements != nullptr;
            const bool has_p0 = param_tangents->translations != nullptr;
            SpatialMotion<T> delta_eta { };
            if (has_eta) {
                const T* p = param_tangents->placements + (e * nb + body) * 6;
                delta_eta = { { p[0], p[1], p[2] }, { p[3], p[4], p[5] } };
            }
            Vec3<T> delta_p0 { };
            if (has_p0) {
                const T* t = param_tangents->translations + (e * nb + body) * 3;
                delta_p0 = { t[0], t[1], t[2] };
            }
            return placement_twist_to_body(
                xup(body), body_xtree(body), delta_eta, delta_p0, has_eta, has_p0);
        }

        __device__ SpatialMotion<T> root_acceleration_tangent_value() const
        {
            const T* g = param_tangents->gravity + static_cast<std::size_t>(tangent_env) * 3;
            return { Vec3<T> { }, { -g[0], -g[1], -g[2] } };
        }

        __device__ SpatialForce<T> inertia_tangent_force(
            int body, const SpatialMotion<T>& velocity, const SpatialMotion<T>& acceleration) const
        {
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t e = static_cast<std::size_t>(tangent_env);
            T d_pi[10];
            if (param_tangents->inertial_params != nullptr) {
                const T* p = param_tangents->inertial_params + (e * nb + body) * 10;
                for (int k = 0; k < 10; ++k) {
                    d_pi[k] = p[k];
                }
            } else {
                const T mass = [&]() {
                    if constexpr (PrecomputedInertia) {
                        return model.inertia[body].mass;
                    } else {
                        return model.compact_inertia[model.inertia_index(body, primal_env)].mass;
                    }
                }();
                const Vec3<T> center = [&]() {
                    if constexpr (PrecomputedInertia) {
                        return model.inertia[body].center;
                    } else {
                        return model.compact_inertia[model.inertia_index(body, primal_env)].center;
                    }
                }();
                const T dm
                    = param_tangents->mass != nullptr ? param_tangents->mass[e * nb + body] : T(0);
                Vec3<T> dc { };
                if (param_tangents->com != nullptr) {
                    const T* c = param_tangents->com + (e * nb + body) * 3;
                    dc = { c[0], c[1], c[2] };
                }
                T dI[6] { };
                if (param_tangents->inertia_com != nullptr) {
                    const T* ic = param_tangents->inertia_com + (e * nb + body) * 6;
                    for (int k = 0; k < 6; ++k) {
                        dI[k] = ic[k];
                    }
                }
                physical_to_standard_tangent(mass, center, dm, dc, dI, d_pi);
            }
            return body_regressor_mul(velocity, acceleration, d_pi);
        }

        __device__ void add_parameter_joint_dynamics_tangents()
        {
            const int nv = model.nv;
            const bool do_armature = param_tangents->armature != nullptr && a_input != nullptr;
            const bool do_damping = parameter_passive_active && param_tangents->damping != nullptr
                && v_input != nullptr;
            const bool do_friction = parameter_passive_active && param_tangents->friction != nullptr
                && v_input != nullptr && model.friction_velocity != nullptr;
            if (!do_armature && !do_damping && !do_friction) {
                return;
            }
            const std::size_t nv_sz = static_cast<std::size_t>(nv);
            const std::size_t p_env = static_cast<std::size_t>(primal_env);
            const std::size_t t_env = static_cast<std::size_t>(tangent_env);
            const int param_robot = model.parameter_robot(primal_env);
            for (int k = 0; k < nv; ++k) {
                T delta = T(0);
                if (do_armature) {
                    delta
                        += param_tangents->armature[t_env * nv_sz + k] * a_input[p_env * nv_sz + k];
                }
                if (do_damping) {
                    delta
                        += param_tangents->damping[t_env * nv_sz + k] * v_input[p_env * nv_sz + k];
                }
                if (do_friction) {
                    const T vel = v_input[p_env * nv_sz + k];
                    const T scale = model.friction_velocity[static_cast<std::size_t>(param_robot)
                            * model.friction_stride
                        + k];
                    delta += param_tangents->friction[t_env * nv_sz + k] * vel
                        / math::sqrt(vel * vel + scale * scale);
                }
                dtau_output[t_env * nv_sz + k] += delta;
            }
        }
    };

} // namespace articulus::cuda::detail
