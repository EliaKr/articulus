#pragma once

#include <articulus/algorithm/detail/core/dynamics_products.hpp>

#include "dynamics_context.hpp"
#include "kinematics_context.hpp"
#include "launch.hpp"

#include <cstddef>

namespace articulus::cuda::detail
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    using articulus::detail::algorithm_core::DynamicsProductArguments;

    // One kernel per product (its own HasMimic pair sharing a block size, as the other kernel
    // families do), each with its own occupancy cache in the Batch.
    template <class T, bool HasMimic, DynamicsProduct Product>
    __global__ void dynamics_product_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
        const T* q, DynamicsProductArguments<T> arguments, const T* external_forces)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= workspace.batch_size) {
            return;
        }
        KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
        articulus::detail::algorithm_core::compute_transforms(kinematics);
        DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
            external_forces, nullptr };
        context.frame_blocks = 1;
        // The nonlinear effects take the batch's contacts, as RNEA does.
        if constexpr (Product == DynamicsProduct::nonlinear_effects
            || Product == DynamicsProduct::nonlinear_effects_jvp
            || Product == DynamicsProduct::nonlinear_effects_vjp) {
            attach_contacts(context);
        }
        const Vec3<T> gravity = model.gravity_of(env);
        articulus::detail::algorithm_core::run_dynamics_product<Product>(
            context, arguments, SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } });
    }

    // Reaches the Batch's private caches and scratch.
    template <class T> struct DynamicsProductAccess
    {
        template <DynamicsProduct Product> static int& threads(Batch<T>& batch)
        {
            if constexpr (Product == DynamicsProduct::nonlinear_effects) {
                return batch.automatic_nonlinear_effects_threads_;
            } else if constexpr (Product == DynamicsProduct::nonlinear_effects_jvp) {
                return batch.automatic_nonlinear_effects_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::nonlinear_effects_vjp) {
                return batch.automatic_nonlinear_effects_vjp_threads_;
            } else if constexpr (Product == DynamicsProduct::coriolis_matvec) {
                return batch.automatic_coriolis_matvec_threads_;
            } else if constexpr (Product == DynamicsProduct::coriolis_transpose_matvec) {
                return batch.automatic_coriolis_transpose_matvec_threads_;
            } else if constexpr (Product == DynamicsProduct::coriolis_matvec_jvp) {
                return batch.automatic_coriolis_matvec_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::coriolis_transpose_matvec_jvp) {
                return batch.automatic_coriolis_transpose_matvec_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::coriolis_matvec_vjp) {
                return batch.automatic_coriolis_matvec_vjp_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_momentum) {
                return batch.automatic_centroidal_momentum_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_momentum_jvp) {
                return batch.automatic_centroidal_momentum_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_momentum_vjp) {
                return batch.automatic_centroidal_momentum_vjp_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_momentum_keep_center) {
                return batch.automatic_centroidal_momentum_keep_center_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_momentum_vjp_from_center) {
                return batch.automatic_centroidal_momentum_vjp_from_center_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_map_transpose_matvec) {
                return batch.automatic_centroidal_map_transpose_matvec_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_map_transpose_matvec_jvp) {
                return batch.automatic_centroidal_map_transpose_matvec_jvp_threads_;
            } else if constexpr (Product
                == DynamicsProduct::centroidal_map_transpose_matvec_keep_center) {
                return batch.automatic_dynamics_product_extra_threads_[0];
            } else if constexpr (Product
                == DynamicsProduct::centroidal_map_transpose_matvec_vjp_from_center) {
                return batch.automatic_dynamics_product_extra_threads_[1];
            } else if constexpr (Product == DynamicsProduct::centroidal_momentum_time_variation) {
                return batch.automatic_centroidal_momentum_time_variation_threads_;
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_jvp) {
                return batch.automatic_centroidal_momentum_time_variation_jvp_threads_;
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_vjp) {
                return batch.automatic_centroidal_momentum_time_variation_vjp_threads_;
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_keep_center) {
                return batch.automatic_dynamics_product_extra_threads_[2];
            } else if constexpr (Product
                == DynamicsProduct::centroidal_momentum_time_variation_vjp_from_center) {
                return batch.automatic_dynamics_product_extra_threads_[3];
            } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_transpose_matvec) {
                return batch.automatic_centroidal_map_rate_transpose_matvec_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_matvec_jvp) {
                return batch.automatic_centroidal_map_rate_matvec_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::centroidal_map_rate_matvec_vjp) {
                return batch.automatic_centroidal_map_rate_matvec_vjp_threads_;
            } else if constexpr (Product
                == DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp) {
                return batch.automatic_centroidal_map_rate_transpose_matvec_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::generalized_gravity) {
                return batch.automatic_generalized_gravity_threads_;
            } else if constexpr (Product == DynamicsProduct::generalized_gravity_jvp) {
                return batch.automatic_generalized_gravity_jvp_threads_;
            } else if constexpr (Product == DynamicsProduct::generalized_gravity_vjp) {
                return batch.automatic_generalized_gravity_vjp_threads_;
            } else if constexpr (Product == DynamicsProduct::potential_energy) {
                return batch.automatic_potential_energy_threads_;
            } else {
                static_assert(Product == DynamicsProduct::kinetic_energy);
                return batch.automatic_kinetic_energy_threads_;
            }
        }

        static int& extra_threads(Batch<T>& batch, int slot)
        {
            return batch.automatic_dynamics_product_extra_threads_[slot];
        }

        static const T* external_forces(Batch<T>& batch) { return batch.external_forces_device(); }
        static void ensure_jvp(Batch<T>& batch) { batch.ensure_jvp_scratch_storage(); }
        static void ensure_vjp(Batch<T>& batch) { batch.ensure_vjp_scratch_storage(); }
        static void ensure_mimic(Batch<T>& batch) { batch.ensure_mimic_cluster_storage(); }

        static void ensure_mass_vjp(Batch<T>& batch)
        {
            batch.ensure_inverse_mass_matvec_vjp_scratch_storage();
        }

        static void invalidate(Batch<T>& batch) { batch.invalidate_computed_state(); }
    };

    template <class T> bool begin_dynamics_product(const DeviceModel<T>& model, Batch<T>& batch)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        return batch.batch_size() != 0;
    }

    template <DynamicsProduct Product, class T>
    void launch_dynamics_product(Batch<T>& batch, const DynamicsProductArguments<T>& arguments,
        const T* external_forces, cudaStream_t stream)
    {
        using Access = DynamicsProductAccess<T>;
        if constexpr (articulus::detail::algorithm_core::dynamics_product_needs_jvp(Product)) {
            Access::ensure_jvp(batch);
        }
        if constexpr (articulus::detail::algorithm_core::dynamics_product_needs_vjp(Product)) {
            Access::ensure_vjp(batch);
        }
        const std::size_t bytes
            = static_cast<std::size_t>(batch.model_view().nv) * batch.batch_size() * sizeof(T);
        // A named array: nvcc 12.9 mistranslated the range-for over the braced list here.
        T* const outputs[]
            = { arguments.y, arguments.dy, arguments.q_bar, arguments.v_bar, arguments.x_bar };
        for (T* output : outputs) {
            if (output != nullptr) {
                check(cudaMemsetAsync(output, 0, bytes, stream), "cudaMemsetAsync product output");
            }
        }
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? dynamics_product_kernel<T, true, Product>
                                  : dynamics_product_kernel<T, false, Product>;
        launch_kernel(batch, kernel, Access::template threads<Product>(batch), stream,
            "dynamics product kernel launch", batch.model_view(), batch.workspace_view(),
            static_cast<const T*>(batch.q_data()), arguments, external_forces);
        Access::invalidate(batch);
    }

    template <class T>
    void repeat_rows(const T* src, T* dst, int robots, int dims, int count, cudaStream_t stream);

    template <class T, bool HasMimic>
    __global__ void dynamics_product_xup_kernel(
        ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= workspace.batch_size) {
            return;
        }
        KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
        articulus::detail::algorithm_core::compute_transforms(kinematics);
    }

    template <class T, bool HasMimic, DynamicsProduct Product>
    __global__ void dynamics_product_jvp_group_kernel(ModelView<T> model,
        BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
        DynamicsProductArguments<T> arguments, T* primal_y_out, T* primal_h_out)
    {
        const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (row >= tangent_ws.batch_size) {
            return;
        }
        const int primal_env = row / count;
        const std::size_t primal_stride = static_cast<std::size_t>(primal_ws.batch_size);
        const std::size_t tangent_stride = static_cast<std::size_t>(tangent_ws.batch_size);
        for (int body = 0; body < model.njoints; ++body) {
            tangent_ws.Xup[static_cast<std::size_t>(body) * tangent_stride + row]
                = primal_ws.Xup[static_cast<std::size_t>(body) * primal_stride + primal_env];
        }
        DynamicsContext<T, HasMimic> context { model, tangent_ws, nullptr, nullptr, row, nullptr,
            nullptr };
        context.frame_blocks = 1;
        const Vec3<T> gravity = model.gravity_of(row);
        articulus::detail::algorithm_core::run_dynamics_product<Product>(
            context, arguments, SpatialMotion<T> { { }, { -gravity.x, -gravity.y, -gravity.z } });
        if (row == primal_env * count) {
            if (primal_y_out != nullptr && arguments.y != nullptr) {
                const int nv = model.nv;
                const std::size_t src = static_cast<std::size_t>(row) * nv;
                const std::size_t dst = static_cast<std::size_t>(primal_env) * nv;
                for (int i = 0; i < nv; ++i) {
                    primal_y_out[dst + i] = arguments.y[src + i];
                }
            }
            if (primal_h_out != nullptr && arguments.h != nullptr) {
                const std::size_t src = static_cast<std::size_t>(row) * 6;
                const std::size_t dst = static_cast<std::size_t>(primal_env) * 6;
                for (int i = 0; i < 6; ++i) {
                    primal_h_out[dst + i] = arguments.h[src + i];
                }
            }
        }
    }

    template <DynamicsProduct Product, class T>
    void launch_dynamics_product_jvp_group(Batch<T>& batch,
        const DynamicsProductArguments<T>& arguments, int count, cudaStream_t stream)
    {
        using Access = DynamicsProductAccess<T>;
        const int robots = batch.batch_size();
        const int nv = batch.model_view().nv;
        const std::size_t rows = static_cast<std::size_t>(robots) * static_cast<std::size_t>(count);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto xup_kernel
            = mimic ? dynamics_product_xup_kernel<T, true> : dynamics_product_xup_kernel<T, false>;
        {
            constexpr int block = 128;
            const unsigned blocks = static_cast<unsigned>((robots + block - 1) / block);
            xup_kernel<<<blocks, block, 0, stream>>>(
                batch.model_view(), batch.workspace_view(), static_cast<const T*>(batch.q_data()));
            check(cudaGetLastError(), "CUDA dynamics_product_xup_kernel launch");
        }
        Batch<T>& tangent = batch.tangent_batch(count);
        Access::ensure_jvp(tangent);
        DynamicsProductArguments<T> group_args = arguments;
        std::size_t scratch_needed = 0;
        if (arguments.f != nullptr) {
            scratch_needed += rows * 6;
        }
        if (arguments.y != nullptr) {
            scratch_needed += rows * static_cast<std::size_t>(nv);
        }
        if (arguments.h != nullptr) {
            scratch_needed += rows * 6;
        }
        T* scratch = scratch_needed > 0 ? tangent.tangent_row_scratch(scratch_needed) : nullptr;
        T* cursor = scratch;
        if (arguments.v != nullptr) {
            repeat_rows(arguments.v, tangent.v_data(), robots, nv, count, stream);
            group_args.v = tangent.v_data();
        }
        if (arguments.x != nullptr) {
            repeat_rows(arguments.x, tangent.a_data(), robots, nv, count, stream);
            group_args.x = tangent.a_data();
        }
        if (arguments.a != nullptr) {
            repeat_rows(arguments.a, tangent.tau_data(), robots, nv, count, stream);
            group_args.a = tangent.tau_data();
        }
        if (arguments.f != nullptr) {
            repeat_rows(arguments.f, cursor, robots, 6, count, stream);
            group_args.f = cursor;
            cursor += rows * 6;
        }
        if (arguments.y != nullptr) {
            group_args.y = cursor;
            check(cudaMemsetAsync(
                      group_args.y, 0, rows * static_cast<std::size_t>(nv) * sizeof(T), stream),
                "cudaMemsetAsync group y");
            cursor += rows * static_cast<std::size_t>(nv);
        }
        if (arguments.h != nullptr) {
            group_args.h = cursor;
            cursor += rows * 6;
        }
        if (arguments.dy != nullptr) {
            check(cudaMemsetAsync(
                      arguments.dy, 0, rows * static_cast<std::size_t>(nv) * sizeof(T), stream),
                "cudaMemsetAsync group dy");
        }
        const auto kernel = mimic ? dynamics_product_jvp_group_kernel<T, true, Product>
                                  : dynamics_product_jvp_group_kernel<T, false, Product>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((rows + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), count, group_args, arguments.y, arguments.h);
        check(cudaGetLastError(), "CUDA dynamics_product_jvp_group_kernel launch");
        Access::invalidate(tangent);
        Access::invalidate(batch);
    }

} // namespace articulus::cuda::detail
