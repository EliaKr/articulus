#include <articulus/algorithm/cuda/centroidal.hpp>
#include <articulus/algorithm/cuda/centroidal_derivatives.hpp>
#include <articulus/algorithm/cuda/centroidal_jvp.hpp>
#include <articulus/algorithm/cuda/centroidal_vjp.hpp>
#include <articulus/algorithm/cuda/detail/centroidal_center.hpp>
#include <articulus/algorithm/detail/core/centroidal_derivatives.hpp>

#include "detail/dynamics_products.hpp"
#include "detail/exec_policy.hpp"

namespace articulus::cuda
{

    using articulus::detail::algorithm_core::DynamicsProduct;
    template <class T>
    using DynamicsProductArguments = articulus::detail::algorithm_core::DynamicsProductArguments<T>;

    namespace
    {

        template <class T>
        __host__ __device__ std::size_t centroidal_map_shared_bytes_per_robot(int n)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            return 2 * detail::align16(nb * sizeof(SpatialTransform<T>))
                + detail::align16(nb * sizeof(SpatialInertia<T>));
        }

        template <class T, class Exec>
        __global__ void centroidal_map_world_multi_regime_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* map, T* inertia)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const std::size_t nb = static_cast<std::size_t>(model.njoints);
            const std::size_t robot_bytes = centroidal_map_shared_bytes_per_robot<T>(model.njoints);
            unsigned char* cursor
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            s.world_subspace = nullptr;
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.crba_composite_inertia = reinterpret_cast<SpatialInertia<T>*>(cursor);

            if (map != nullptr) {
                const std::size_t base = static_cast<std::size_t>(env) * model.nv * 6;
                exec.par_for(model.nv * 6, [&](int i) { map[base + i] = T(0); });
            }

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = s;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.scratch = s;
            context.frame_blocks = 1;
            articulus::detail::algorithm_core::centroidal_map_world(context, map, inertia, exec);
        }

        template <class T, bool HasMimic>
        __global__ void centroidal_map_columns_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, T* map, T* map_rate,
            T* inertia, T* inertia_rate)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = 1;
            articulus::detail::algorithm_core::centroidal_map_columns(
                context, v, map, map_rate, inertia, inertia_rate);
        }

        template <class T, bool HasMimic>
        __global__ void centroidal_map_jvp_tangent_group_kernel(ModelView<T> model,
            BatchWorkspaceView<T> primal_ws, BatchWorkspaceView<T> tangent_ws, int count,
            const T* dq, T* map_tangent, T* inertia_tangent)
        {
            const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (row >= tangent_ws.batch_size) {
                return;
            }
            detail::DynamicsContext<T, HasMimic> context { model, tangent_ws, nullptr, nullptr, row,
                nullptr, nullptr };
            context.primal_Xup = primal_ws.Xup;
            context.primal_batch_size = primal_ws.batch_size;
            context.primal_group = count;
            context.frame_blocks = 1;
            articulus::detail::algorithm_core::centroidal_map_columns(context, dq,
                static_cast<T*>(nullptr), map_tangent, static_cast<T*>(nullptr), inertia_tangent);
        }

        template <class T, bool HasMimic>
        __global__ void centroidal_dynamics_derivatives_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* a, T* dh_dq,
            T* dhdot_dq, T* dhdot_dv, T* dhdot_da)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, HasMimic> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, HasMimic> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = 1;
            articulus::detail::algorithm_core::centroidal_dynamics_derivatives(
                context, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
        }

        // The map, its rate along `direction` and the inertia with its rate, each
        // optional.
        template <class T>
        void launch_centroidal_map(Batch<T>& batch, int& threads, const T* direction, T* map,
            T* map_rate, T* inertia, T* inertia_rate, cudaStream_t stream)
        {
            const bool mimic = batch.model_view().nmimic > 0;
            const bool rates = map_rate != nullptr || inertia_rate != nullptr;
            if (!mimic && !rates) {
                const ModelView<T> mv = batch.model_view();
                const std::size_t smem_per_robot
                    = centroidal_map_shared_bytes_per_robot<T>(mv.njoints);
                const detail::LaunchRegime regime = detail::select_regime(batch.launch_config(),
                    batch.batch_size(), mv.njoints, mv.tree_num_levels, smem_per_robot,
                    detail::WorkClass::parallel_sweep, std::is_same_v<T, double>,
                    centroidal_map_world_multi_regime_kernel<T, detail::WarpExec>,
                    centroidal_map_world_multi_regime_kernel<T, detail::BlockExec>,
                    centroidal_map_columns_kernel<T, false>);
                if (regime == detail::LaunchRegime::WarpPerItem) {
                    detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                        centroidal_map_world_multi_regime_kernel<T, detail::WarpExec>, stream,
                        "centroidal map warp kernel launch", mv, batch.workspace_view(),
                        batch.q_data(), map, inertia);
                    return;
                }
                if (regime == detail::LaunchRegime::BlockPerItem) {
                    detail::launch_block_per_item(batch.batch_size(),
                        detail::effective_block_threads(
                            batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                        smem_per_robot,
                        centroidal_map_world_multi_regime_kernel<T, detail::BlockExec>, stream,
                        "centroidal map block kernel launch", mv, batch.workspace_view(),
                        batch.q_data(), map, inertia);
                    return;
                }
            }
            const std::size_t bytes = static_cast<std::size_t>(batch.model_view().nv) * 6
                * batch.batch_size() * sizeof(T);
            if (map != nullptr) {
                detail::check(cudaMemsetAsync(map, 0, bytes, stream), "cudaMemsetAsync map");
            }
            if (map_rate != nullptr) {
                detail::check(
                    cudaMemsetAsync(map_rate, 0, bytes, stream), "cudaMemsetAsync map rate");
            }
            const auto kernel = mimic ? centroidal_map_columns_kernel<T, true>
                                      : centroidal_map_columns_kernel<T, false>;
            detail::launch_kernel(batch, kernel, threads, stream, "centroidal map kernel launch",
                batch.model_view(), batch.workspace_view(), batch.q_data(),
                rates ? direction : static_cast<const T*>(nullptr), map, map_rate, inertia,
                inertia_rate);
        }

    } // namespace

    template <class T>
    void centroidal_map_columns(const DeviceModel<T>& model, Batch<T>& batch, T* map, T* map_rate,
        T* inertia, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        launch_centroidal_map(batch,
            articulus::cuda::detail::BatchAccess::automatic_centroidal_map_threads_(batch),
            static_cast<const T*>(batch.v_data()), map, map_rate, inertia, static_cast<T*>(nullptr),
            stream);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void centroidal_map_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* map, T* map_tangent,
        T* inertia, T* inertia_tangent, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        launch_centroidal_map(batch,
            articulus::cuda::detail::BatchAccess::automatic_centroidal_map_threads_(batch),
            static_cast<const T*>(batch.dq_data()), map, map_tangent, inertia, inertia_tangent,
            stream);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void centroidal_dynamics_derivatives(const DeviceModel<T>& model, Batch<T>& batch, T* dh_dq,
        T* dhdot_dq, T* dhdot_dv, T* dhdot_da, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_world_transform_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? centroidal_dynamics_derivatives_kernel<T, true>
                                  : centroidal_dynamics_derivatives_kernel<T, false>;
        detail::launch_kernel(batch, kernel,
            articulus::cuda::detail::BatchAccess::
                automatic_centroidal_dynamics_derivatives_threads_(batch),
            stream, "centroidal dynamics derivatives kernel launch", batch.model_view(),
            batch.workspace_view(), batch.q_data(), batch.v_data(), batch.a_data(), dh_dq, dhdot_dq,
            dhdot_dv, dhdot_da);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
    }

    template <class T>
    void centroidal_momentum(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.v_data();
        arguments.h = h;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.a_data();
        arguments.h = h;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_transpose_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_transpose_matvec>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_momentum_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.v_data();
        arguments.dq = batch.dq_data();
        arguments.dx = batch.dv_data();
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.a_data();
        arguments.dq = batch.dq_data();
        arguments.dx = batch.da_data();
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_momentum_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* h_bar, T* h, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.v_data();
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.x_bar = batch.rnea_vjp_v_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    namespace detail
    {

        template <class T>
        void centroidal_momentum_keep_center(
            const DeviceModel<T>& model, Batch<T>& batch, T* h, T* center, cudaStream_t stream)
        {
            if (!begin_dynamics_product(model, batch)) {
                return;
            }
            DynamicsProductArguments<T> arguments;
            arguments.x = batch.v_data();
            arguments.h = h;
            arguments.center_output = center;
            launch_dynamics_product<DynamicsProduct::centroidal_momentum_keep_center>(
                batch, arguments, static_cast<const T*>(nullptr), stream);
        }

        template <class T>
        void centroidal_momentum_vjp_from_center(const DeviceModel<T>& model, Batch<T>& batch,
            const T* center, const T* h_bar, cudaStream_t stream)
        {
            if (!begin_dynamics_product(model, batch)) {
                return;
            }
            DynamicsProductArguments<T> arguments;
            arguments.x = batch.v_data();
            arguments.f = h_bar;
            arguments.center = center;
            arguments.q_bar = batch.rnea_vjp_q_bar_device();
            arguments.x_bar = batch.rnea_vjp_v_bar_device();
            launch_dynamics_product<DynamicsProduct::centroidal_momentum_vjp_from_center>(
                batch, arguments, static_cast<const T*>(nullptr), stream);
        }

        template <class T>
        void centroidal_map_transpose_matvec_keep_center(const DeviceModel<T>& model,
            Batch<T>& batch, const T* f, T* center, cudaStream_t stream)
        {
            if (!begin_dynamics_product(model, batch)) {
                return;
            }
            DynamicsProductArguments<T> arguments;
            arguments.f = f;
            arguments.y = batch.tau_data();
            arguments.center_output = center;
            launch_dynamics_product<DynamicsProduct::centroidal_map_transpose_matvec_keep_center>(
                batch, arguments, static_cast<const T*>(nullptr), stream);
        }

        template <class T>
        void centroidal_map_transpose_matvec_vjp_from_center(const DeviceModel<T>& model,
            Batch<T>& batch, const T* center, const T* f, T* f_bar, cudaStream_t stream)
        {
            if (!begin_dynamics_product(model, batch)) {
                return;
            }
            DynamicsProductArguments<T> arguments;
            arguments.center = center;
            arguments.f = f;
            arguments.x = batch.vjp_tau_bar_data();
            arguments.q_bar = batch.rnea_vjp_q_bar_device();
            arguments.h = f_bar;
            launch_dynamics_product<
                DynamicsProduct::centroidal_map_transpose_matvec_vjp_from_center>(
                batch, arguments, static_cast<const T*>(nullptr), stream);
        }

    } // namespace detail

    template <class T>
    void centroidal_map_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* h_bar, T* h, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.a_data();
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.x_bar = batch.rnea_vjp_a_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_transpose_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, const T* df, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.dq = batch.dq_data();
        arguments.df = df;
        arguments.y = batch.tau_data();
        arguments.dy = batch.rnea_jvp_dtau_device();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_transpose_matvec_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_transpose_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, T* f_bar, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.vjp_tau_bar_data();
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.x_bar = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_momentum_time_variation(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_time_variation>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_momentum_time_variation_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* dh, T* ddh, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.da = batch.da_data();
        arguments.h = dh;
        arguments.dh = ddh;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_time_variation_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_momentum_time_variation_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* dh_bar, T* dh, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.f = dh_bar;
        arguments.h = dh;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        arguments.x_bar = batch.rnea_vjp_a_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_time_variation_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_time_variation_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.a_data();
        arguments.dq = batch.v_data();
        arguments.dh = h;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_momentum_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_time_variation_transpose_matvec(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.f = f;
        arguments.y = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_rate_transpose_matvec>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_time_variation_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* h, T* dh, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.dx = batch.da_data();
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_rate_matvec_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_time_variation_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* h_bar, T* h, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.f = h_bar;
        arguments.h = h;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        arguments.x_bar = batch.rnea_vjp_a_bar_device();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, const T* df, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.f = f;
        arguments.dq = batch.dq_data();
        arguments.dv = batch.dv_data();
        arguments.df = df;
        arguments.y = batch.tau_data();
        arguments.dy = batch.rnea_jvp_dtau_device();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template <class T>
    void centroidal_map_time_variation_transpose_matvec_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* f, T* f_bar, cudaStream_t stream)
    {
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.vjp_tau_bar_data();
        arguments.f = f;
        arguments.h = f_bar;
        arguments.q_bar = batch.rnea_vjp_q_bar_device();
        arguments.v_bar = batch.rnea_vjp_v_bar_device();
        arguments.x_bar = batch.tau_data();
        detail::launch_dynamics_product<DynamicsProduct::centroidal_map_rate_matvec_vjp>(
            batch, arguments, static_cast<const T*>(nullptr), stream);
    }

    template void centroidal_map_columns<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, cudaStream_t);
    template void centroidal_map_columns<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, double*, cudaStream_t);
    template void centroidal_map_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, float*, cudaStream_t);
    template void centroidal_map_jvp<double>(const DeviceModel<double>&, Batch<double>&, double*,
        double*, double*, double*, cudaStream_t);
    template void centroidal_dynamics_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, float*, float*, cudaStream_t);
    template void centroidal_dynamics_derivatives<double>(const DeviceModel<double>&,
        Batch<double>&, double*, double*, double*, double*, cudaStream_t);
    template void centroidal_momentum<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void centroidal_momentum<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void centroidal_map_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void centroidal_map_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void centroidal_map_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    template void centroidal_map_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    template void centroidal_momentum_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void centroidal_momentum_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void centroidal_map_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void centroidal_momentum_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void centroidal_momentum_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void detail::centroidal_momentum_keep_center<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void detail::centroidal_momentum_keep_center<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void detail::centroidal_momentum_vjp_from_center<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    template void detail::centroidal_momentum_vjp_from_center<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    template void detail::centroidal_map_transpose_matvec_keep_center<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void detail::centroidal_map_transpose_matvec_keep_center<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void detail::centroidal_map_transpose_matvec_vjp_from_center<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, float*, cudaStream_t);
    template void detail::centroidal_map_transpose_matvec_vjp_from_center<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, double*,
        cudaStream_t);
    template void centroidal_map_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void centroidal_map_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void centroidal_map_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    template void centroidal_map_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    template void centroidal_map_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void centroidal_map_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void centroidal_momentum_time_variation<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void centroidal_momentum_time_variation<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void centroidal_momentum_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void centroidal_momentum_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void centroidal_momentum_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void centroidal_momentum_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void centroidal_map_time_variation_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    template void centroidal_map_time_variation_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    template void centroidal_map_time_variation_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void centroidal_map_time_variation_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_time_variation_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void centroidal_map_time_variation_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, float*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, double*, cudaStream_t);

    template <class T>
    void centroidal_momentum_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* h, T* dh, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA centroidal_momentum_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.v_data();
        arguments.dq = tangents.dq;
        arguments.dx = tangents.dv;
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product_jvp_group<DynamicsProduct::centroidal_momentum_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void centroidal_map_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* h, T* dh, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA centroidal_map_matvec_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.x = batch.a_data();
        arguments.dq = tangents.dq;
        arguments.dx = tangents.dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product_jvp_group<DynamicsProduct::centroidal_momentum_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void centroidal_map_transpose_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* f, const TangentGroup<T>& tangents, T* dy, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "CUDA centroidal_map_transpose_matvec_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.f = f;
        arguments.dq = tangents.dq;
        arguments.df = tangents.df;
        arguments.y = batch.tau_data();
        arguments.dy = dy;
        detail::launch_dynamics_product_jvp_group<
            DynamicsProduct::centroidal_map_transpose_matvec_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void centroidal_momentum_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* dh, T* ddh, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "CUDA centroidal_momentum_time_variation_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.a = batch.a_data();
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.da = tangents.da;
        arguments.h = dh;
        arguments.dh = ddh;
        detail::launch_dynamics_product_jvp_group<
            DynamicsProduct::centroidal_momentum_time_variation_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void centroidal_map_time_variation_matvec_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* h, T* dh, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "CUDA centroidal_map_time_variation_matvec_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.x = batch.a_data();
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.dx = tangents.dx;
        arguments.h = h;
        arguments.dh = dh;
        detail::launch_dynamics_product_jvp_group<DynamicsProduct::centroidal_map_rate_matvec_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void centroidal_map_time_variation_transpose_matvec_jvp(const DeviceModel<T>& model,
        Batch<T>& batch, const T* f, const TangentGroup<T>& tangents, T* dy, cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(
            tangents.count, "CUDA centroidal_map_time_variation_transpose_matvec_jvp");
        if (!detail::begin_dynamics_product(model, batch)) {
            return;
        }
        DynamicsProductArguments<T> arguments;
        arguments.v = batch.v_data();
        arguments.f = f;
        arguments.dq = tangents.dq;
        arguments.dv = tangents.dv;
        arguments.df = tangents.df;
        arguments.y = batch.tau_data();
        arguments.dy = dy;
        detail::launch_dynamics_product_jvp_group<
            DynamicsProduct::centroidal_map_rate_transpose_matvec_jvp>(
            batch, arguments, tangents.count, stream);
    }

    template <class T>
    void centroidal_map_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const TangentGroup<T>& tangents, T* map, T* map_tangent, T* inertia, T* inertia_tangent,
        cudaStream_t stream)
    {
        articulus::detail::require_tangent_count(tangents.count, "CUDA centroidal_map_jvp");
        centroidal_map_jvp(
            model, batch, map, static_cast<T*>(nullptr), inertia, static_cast<T*>(nullptr), stream);
        if (batch.batch_size() == 0 || (map_tangent == nullptr && inertia_tangent == nullptr)) {
            return;
        }
        const int count = tangents.count;
        if (map_tangent != nullptr) {
            const std::size_t bytes = static_cast<std::size_t>(batch.model_view().nv) * 6
                * static_cast<std::size_t>(batch.batch_size()) * static_cast<std::size_t>(count)
                * sizeof(T);
            detail::check(
                cudaMemsetAsync(map_tangent, 0, bytes, stream), "cudaMemsetAsync map tangent");
        }
        Batch<T>& tangent = batch.tangent_batch(count);
        detail::DynamicsProductAccess<T>::ensure_world_transform_storage(tangent);
        const bool mimic = batch.model_view().nmimic > 0;
        const auto kernel = mimic ? centroidal_map_jvp_tangent_group_kernel<T, true>
                                  : centroidal_map_jvp_tangent_group_kernel<T, false>;
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((tangent.batch_size() + block - 1) / block);
        kernel<<<blocks, block, 0, stream>>>(tangent.model_view(), batch.workspace_view(),
            tangent.workspace_view(), count, tangents.dq, map_tangent, inertia_tangent);
        detail::check(cudaGetLastError(), "centroidal map JVP tangent group kernel launch");
    }

    template void centroidal_momentum_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void centroidal_momentum_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_matvec_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void centroidal_map_matvec_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_transpose_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const float*, const TangentGroup<float>&, float*, cudaStream_t);
    template void centroidal_map_transpose_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const double*, const TangentGroup<double>&, double*, cudaStream_t);
    template void centroidal_momentum_time_variation_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void centroidal_momentum_time_variation_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_time_variation_matvec_jvp<float>(const DeviceModel<float>&,
        Batch<float>&, const TangentGroup<float>&, float*, float*, cudaStream_t);
    template void centroidal_map_time_variation_matvec_jvp<double>(const DeviceModel<double>&,
        Batch<double>&, const TangentGroup<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const TangentGroup<float>&, float*,
        cudaStream_t);
    template void centroidal_map_time_variation_transpose_matvec_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const TangentGroup<double>&,
        double*, cudaStream_t);
    template void centroidal_map_jvp<float>(const DeviceModel<float>&, Batch<float>&,
        const TangentGroup<float>&, float*, float*, float*, float*, cudaStream_t);
    template void centroidal_map_jvp<double>(const DeviceModel<double>&, Batch<double>&,
        const TangentGroup<double>&, double*, double*, double*, double*, cudaStream_t);

} // namespace articulus::cuda
