#include <articulus/algorithm/cuda/centroidal.hpp>
#include <articulus/algorithm/cuda/centroidal_jvp.hpp>
#include <articulus/algorithm/cuda/centroidal_vjp.hpp>
#include <articulus/algorithm/cuda/coriolis.hpp>
#include <articulus/algorithm/cuda/coriolis_jvp.hpp>
#include <articulus/algorithm/cuda/coriolis_vjp.hpp>
#include <articulus/algorithm/detail/core/dense_derivatives.hpp>

#include "detail/dynamics_products.hpp"
#include "detail/mimic_tree.hpp"

#include <cstddef>

namespace articulus::cuda
{

    namespace detail
    {

        // Reaches the Batch's dense-derivative caches and scratch.
        template <class T> struct DenseDerivativeAccess
        {
            static int& jvp_threads(Batch<T>& batch) { return batch.automatic_dense_jvp_threads_; }
            static int& vjp_threads(Batch<T>& batch) { return batch.automatic_dense_vjp_threads_; }
            static T* frames(Batch<T>& batch) { return batch.dense_frames_.get(); }
            static void ensure(Batch<T>& batch) { batch.ensure_dense_derivative_storage(); }
            static void invalidate(Batch<T>& batch) { batch.invalidate_computed_state(); }
        };

    } // namespace detail

    namespace
    {

        template <class T, bool HasCoriolis, bool HasRate>
        __global__ void dense_jvp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* dq, const T* dv, T* C, T* dC, T* rate, T* drate)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = model.nv;
            articulus::detail::algorithm_core::dense_jvp(context, v, dq, dv,
                HasCoriolis ? C : static_cast<T*>(nullptr),
                HasCoriolis ? dC : static_cast<T*>(nullptr),
                HasRate ? rate : static_cast<T*>(nullptr),
                HasRate ? drate : static_cast<T*>(nullptr));
        }

        template <class T> auto pick_dense_jvp_kernel(T* C, T* dC, T* rate, T* drate)
        {
            const bool has_c = C != nullptr || dC != nullptr;
            const bool has_r = rate != nullptr || drate != nullptr;
            if (has_c) {
                return has_r ? dense_jvp_kernel<T, true, true> : dense_jvp_kernel<T, true, false>;
            }
            return has_r ? dense_jvp_kernel<T, false, true> : dense_jvp_kernel<T, false, false>;
        }

        template <class T, bool HasCoriolis, bool HasRate>
        __global__ void dense_vjp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* C_bar, const T* map_bar, const T* rate_bar,
            const T* inertia_bar, T* q_bar, T* v_bar)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_blocks = model.nv;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            articulus::detail::algorithm_core::dense_vjp(context, v,
                HasCoriolis ? C_bar : static_cast<const T*>(nullptr), map_bar,
                HasRate ? rate_bar : static_cast<const T*>(nullptr), inertia_bar);
        }

        template <class T> auto pick_dense_vjp_kernel(const T* C_bar, const T* rate_bar)
        {
            if (C_bar != nullptr) {
                return rate_bar != nullptr ? dense_vjp_kernel<T, true, true>
                                           : dense_vjp_kernel<T, true, false>;
            }
            return rate_bar != nullptr ? dense_vjp_kernel<T, false, true>
                                       : dense_vjp_kernel<T, false, false>;
        }

        // The public side of a mimic model's dense arrays: n x entries per robot (n x n with
        // `paired`), robot-major, like the tree side's (nt x entries per robot).
        template <class T> struct PublicLayout
        {
            int batch;
            int n;
            int entries;

            __device__ std::size_t index(int env, int row, int column) const
            {
                return (static_cast<std::size_t>(env) * n + row) * entries + column;
            }
        };

        // tree[i][e] = w(i) public[map(i)][e], or with `paired` w(i) w(e) public[map(i)][map(e)].
        template <class T>
        __global__ void mimic_dense_lift_kernel(MimicLayout<T> layout, PublicLayout<T> side, int nt,
            bool paired, const T* public_array, T* tree)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= side.batch) {
                return;
            }
            const int tree_entries = paired ? nt : side.entries;
            for (int i = 0; i < nt; ++i) {
                const T wi = layout.tree_weight[i];
                for (int e = 0; e < tree_entries; ++e) {
                    const int column = paired ? layout.tree_map[e] : e;
                    const T scale = paired ? wi * layout.tree_weight[e] : wi;
                    tree[(static_cast<std::size_t>(env) * nt + i) * tree_entries + e]
                        = scale * public_array[side.index(env, layout.tree_map[i], column)];
                }
            }
        }

        // public = G^T tree, or with `paired` G^T tree G.
        template <class T>
        __global__ void mimic_dense_project_kernel(MimicLayout<T> layout, PublicLayout<T> side,
            int nt, bool paired, const T* tree, T* public_array)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= side.batch) {
                return;
            }
            for (int row = 0; row < side.n; ++row) {
                for (int column = 0; column < side.entries; ++column) {
                    public_array[side.index(env, row, column)] = T(0);
                }
            }
            const int tree_entries = paired ? nt : side.entries;
            for (int i = 0; i < nt; ++i) {
                const T wi = layout.tree_weight[i];
                for (int e = 0; e < tree_entries; ++e) {
                    const int column = paired ? layout.tree_map[e] : e;
                    const T scale = paired ? wi * layout.tree_weight[e] : wi;
                    public_array[side.index(env, layout.tree_map[i], column)] += scale
                        * tree[(static_cast<std::size_t>(env) * nt + i) * tree_entries + e];
                }
            }
        }

        template <class T>
        void mimic_dense_lift(const MimicLayout<T>& layout, Batch<T>& batch, int entries,
            bool paired, const T* public_array, T* tree, cudaStream_t stream)
        {
            const ModelView<T> view = batch.model_view();
            const PublicLayout<T> side { batch.batch_size(), view.nv, paired ? view.nv : entries };
            detail::launch_kernel(batch.batch_size(), detail::mimic_block_size,
                mimic_dense_lift_kernel<T>, stream, "mimic dense lift kernel launch", layout, side,
                view.tree_nv, paired, public_array, tree);
        }

        template <class T>
        void mimic_dense_project(const MimicLayout<T>& layout, Batch<T>& batch, int entries,
            bool paired, const T* tree, T* public_array, cudaStream_t stream)
        {
            const ModelView<T> view = batch.model_view();
            const PublicLayout<T> side { batch.batch_size(), view.nv, paired ? view.nv : entries };
            detail::launch_kernel(batch.batch_size(), detail::mimic_block_size,
                mimic_dense_project_kernel<T>, stream, "mimic dense projection kernel launch",
                layout, side, view.tree_nv, paired, tree, public_array);
        }

        template <class T> void clear(T* array, std::size_t count, cudaStream_t stream)
        {
            if (array != nullptr) {
                detail::check(cudaMemsetAsync(array, 0, count * sizeof(T), stream),
                    "cudaMemsetAsync dense output");
            }
        }

        // C, dC (n x n) and the rates (6 x n), each optional, from the batch's q, v, dq and dv.
        template <class T>
        void dense_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* C, T* dC, T* rate, T* drate,
            cudaStream_t stream)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            using Access = detail::DenseDerivativeAccess<T>;
            const ModelView<T> view = batch.model_view();
            const std::size_t robots = static_cast<std::size_t>(batch.batch_size());
            if (view.nmimic == 0) {
                Access::ensure(batch);
                const std::size_t n = static_cast<std::size_t>(view.nv);
                clear(C, n * n * robots, stream);
                clear(dC, n * n * robots, stream);
                clear(rate, n * 6 * robots, stream);
                clear(drate, n * 6 * robots, stream);
                detail::launch_kernel(batch, pick_dense_jvp_kernel(C, dC, rate, drate),
                    Access::jvp_threads(batch), stream, "dense JVP kernel launch", view,
                    batch.workspace_view(), static_cast<const T*>(batch.q_data()),
                    static_cast<const T*>(batch.v_data()), static_cast<const T*>(batch.dq_data()),
                    static_cast<const T*>(batch.dv_data()), C, dC, rate, drate);
                Access::invalidate(batch);
                return;
            }
            Batch<T>& tree = batch.mimic_tree_batch();
            Access::ensure(tree);
            const std::size_t nt = static_cast<std::size_t>(view.tree_nv);
            detail::expand_mimic_state(view, batch.batch_size(), batch.q_data(), batch.v_data(),
                static_cast<const T*>(nullptr), tree.q_data(), tree.v_data(),
                static_cast<T*>(nullptr), stream);
            detail::expand_mimic_state(view, batch.batch_size(), static_cast<const T*>(nullptr),
                batch.dq_data(), batch.dv_data(), static_cast<T*>(nullptr), tree.dq_data(),
                tree.dv_data(), stream);
            T* frames = Access::frames(tree);
            T* outputs[4] = { C != nullptr ? tree.dtau_dq_device() : nullptr,
                dC != nullptr ? tree.dtau_dv_device() : nullptr, rate != nullptr ? frames : nullptr,
                drate != nullptr ? frames + nt * 6 * robots : nullptr };
            clear(outputs[0], nt * nt * robots, stream);
            clear(outputs[1], nt * nt * robots, stream);
            clear(outputs[2], nt * 6 * robots, stream);
            clear(outputs[3], nt * 6 * robots, stream);
            detail::launch_kernel(tree,
                pick_dense_jvp_kernel(outputs[0], outputs[1], outputs[2], outputs[3]),
                Access::jvp_threads(tree), stream, "dense JVP kernel launch", tree.model_view(),
                tree.workspace_view(), static_cast<const T*>(tree.q_data()),
                static_cast<const T*>(tree.v_data()), static_cast<const T*>(tree.dq_data()),
                static_cast<const T*>(tree.dv_data()), outputs[0], outputs[1], outputs[2],
                outputs[3]);
            T* const destinations[4] = { C, dC, rate, drate };
            for (int index = 0; index < 4; ++index) {
                if (destinations[index] != nullptr) {
                    mimic_dense_project(model.mimic_layout(), batch, 6, index < 2, outputs[index],
                        destinations[index], stream);
                }
            }
            Access::invalidate(tree);
            Access::invalidate(batch);
        }

        // The gradients of the cotangents (each optional) onto rnea_vjp_q_bar_device and, when
        // `with_v_bar`, rnea_vjp_v_bar_device, at the batch's q and v.
        template <class T>
        void dense_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* C_bar,
            const T* map_bar, const T* rate_bar, bool with_v_bar, cudaStream_t stream,
            const T* inertia_bar = nullptr)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#endif
            if (batch.batch_size() == 0) {
                return;
            }
            using Access = detail::DenseDerivativeAccess<T>;
            const ModelView<T> view = batch.model_view();
            const std::size_t robots = static_cast<std::size_t>(batch.batch_size());
            const T* v = with_v_bar ? static_cast<const T*>(batch.v_data()) : nullptr;
            T* q_bar = batch.rnea_vjp_q_bar_device();
            T* v_bar = with_v_bar ? batch.rnea_vjp_v_bar_device() : nullptr;
            if (view.nmimic == 0) {
                Access::ensure(batch);
                clear(q_bar, static_cast<std::size_t>(view.nv) * robots, stream);
                clear(v_bar, static_cast<std::size_t>(view.nv) * robots, stream);
                detail::launch_kernel(batch, pick_dense_vjp_kernel(C_bar, rate_bar),
                    Access::vjp_threads(batch), stream, "dense VJP kernel launch", view,
                    batch.workspace_view(), static_cast<const T*>(batch.q_data()), v, C_bar,
                    map_bar, rate_bar, inertia_bar, q_bar, v_bar);
                Access::invalidate(batch);
                return;
            }
            Batch<T>& tree = batch.mimic_tree_batch();
            Access::ensure(tree);
            const std::size_t nt = static_cast<std::size_t>(view.tree_nv);
            detail::expand_mimic_state(view, batch.batch_size(), batch.q_data(), v,
                static_cast<const T*>(nullptr), tree.q_data(), tree.v_data(),
                static_cast<T*>(nullptr), stream);
            T* frames = Access::frames(tree);
            const T* lifted[3] = { nullptr, nullptr, nullptr };
            if (C_bar != nullptr) {
                mimic_dense_lift(
                    model.mimic_layout(), batch, 0, true, C_bar, tree.dtau_dq_device(), stream);
                lifted[0] = tree.dtau_dq_device();
            }
            if (map_bar != nullptr) {
                mimic_dense_lift(model.mimic_layout(), batch, 6, false, map_bar, frames, stream);
                lifted[1] = frames;
            }
            if (rate_bar != nullptr) {
                T* destination = frames + nt * 6 * robots;
                mimic_dense_lift(
                    model.mimic_layout(), batch, 6, false, rate_bar, destination, stream);
                lifted[2] = destination;
            }
            T* tree_q_bar = tree.rnea_vjp_q_bar_device();
            T* tree_v_bar = with_v_bar ? tree.rnea_vjp_v_bar_device() : nullptr;
            clear(tree_q_bar, nt * robots, stream);
            clear(tree_v_bar, nt * robots, stream);
            detail::launch_kernel(tree, pick_dense_vjp_kernel(lifted[0], lifted[2]),
                Access::vjp_threads(tree), stream, "dense VJP kernel launch", tree.model_view(),
                tree.workspace_view(), static_cast<const T*>(tree.q_data()),
                with_v_bar ? static_cast<const T*>(tree.v_data()) : nullptr, lifted[0], lifted[1],
                lifted[2], inertia_bar, tree_q_bar, tree_v_bar);
            mimic_dense_project(model.mimic_layout(), batch, 1, false, tree_q_bar, q_bar, stream);
            if (with_v_bar) {
                mimic_dense_project(
                    model.mimic_layout(), batch, 1, false, tree_v_bar, v_bar, stream);
            }
            Access::invalidate(tree);
            Access::invalidate(batch);
        }

    } // namespace

    template <class T>
    void coriolis_matrix_jvp(
        const DeviceModel<T>& model, Batch<T>& batch, T* C, T* dC, cudaStream_t stream)
    {
        dense_jvp(model, batch, C, dC, static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
    }

    template <class T>
    void coriolis_matrix_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* C_bar, cudaStream_t stream)
    {
        dense_vjp(model, batch, C_bar, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), true, stream);
    }

    template <class T>
    void centroidal_map_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* map_bar, cudaStream_t stream)
    {
        dense_vjp(model, batch, static_cast<const T*>(nullptr), map_bar,
            static_cast<const T*>(nullptr), false, stream);
    }

    template <class T>
    void centroidal_map_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* map_bar,
        const T* inertia_bar, cudaStream_t stream)
    {
        dense_vjp(model, batch, static_cast<const T*>(nullptr), map_bar,
            static_cast<const T*>(nullptr), false, stream, inertia_bar);
    }

    template <class T>
    void centroidal_map_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        T* map_rate, T* dmap_rate, cudaStream_t stream)
    {
        dense_jvp(model, batch, static_cast<T*>(nullptr), static_cast<T*>(nullptr), map_rate,
            dmap_rate, stream);
    }

    template <class T>
    void centroidal_map_time_variation_vjp(
        const DeviceModel<T>& model, Batch<T>& batch, const T* map_rate_bar, cudaStream_t stream)
    {
        dense_vjp(model, batch, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            map_rate_bar, true, stream);
    }

    template void coriolis_matrix_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void coriolis_matrix_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    template void centroidal_map_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    template void centroidal_map_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    template void centroidal_map_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    template void centroidal_map_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);

    template void coriolis_matrix_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void coriolis_matrix_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    template void centroidal_map_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    template void centroidal_map_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);
    template void centroidal_map_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    template void centroidal_map_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

} // namespace articulus::cuda
