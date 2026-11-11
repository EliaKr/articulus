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
            static T* frames(Batch<T>& batch) { return batch.dense_frames_; }
            static void ensure(Batch<T>& batch) { batch.ensure_dense_derivative_storage(); }
            static void invalidate(Batch<T>& batch) { batch.invalidate_computed_state(); }
        };

    } // namespace detail

    namespace
    {

        template <class T>
        __global__ void dense_jvp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* dq, const T* dv, T* C, T* dC, T* rate, T* drate,
            bool robot_major)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_major_count = robot_major ? model.nv : 0;
            articulus::detail::algorithm_core::dense_jvp(context, v, dq, dv, C, dC, rate, drate);
        }

        template <class T>
        __global__ void dense_vjp_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* C_bar, const T* map_bar, const T* rate_bar,
            const T* inertia_bar, T* q_bar, T* v_bar, bool robot_major)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }
            detail::KinematicsContext<T, false> kinematics { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics);
            detail::DynamicsContext<T, false> context { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr };
            context.frame_major_count = robot_major ? model.nv : 0;
            context.q_bar_output = q_bar;
            context.v_bar_output = v_bar;
            articulus::detail::algorithm_core::dense_vjp(
                context, v, C_bar, map_bar, rate_bar, inertia_bar);
        }

        // The public side of a mimic model's dense arrays: n x entries per robot (n x n with
        // `paired`), in either layout. The tree side is coordinate-major.
        template <class T> struct PublicLayout
        {
            int batch;
            int n;
            int entries;
            bool robot_major;

            __device__ std::size_t index(int env, int row, int column) const
            {
                const std::size_t entry = static_cast<std::size_t>(row) * entries + column;
                return robot_major ? static_cast<std::size_t>(env) * n * entries + entry
                                   : entry * batch + env;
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
                    tree[(static_cast<std::size_t>(i) * tree_entries + e) * side.batch + env]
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
                        * tree[(static_cast<std::size_t>(i) * tree_entries + e) * side.batch + env];
                }
            }
        }

        // The 6 x 6 inertia cotangent in the tree's coordinate-major layout.
        template <class T>
        __global__ void inertia_coordinate_major_kernel(
            PublicLayout<T> side, const T* public_array, T* tree)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= side.batch) {
                return;
            }
            for (int entry = 0; entry < 36; ++entry) {
                tree[static_cast<std::size_t>(entry) * side.batch + env]
                    = public_array[side.index(env, entry / 6, entry % 6)];
            }
        }

        template <class T>
        void mimic_dense_lift(const MimicLayout<T>& layout, Batch<T>& batch, int entries,
            bool paired, const T* public_array, bool robot_major, T* tree, cudaStream_t stream)
        {
            const ModelView<T> view = batch.model_view();
            const PublicLayout<T> side { batch.batch_size(), view.nv, paired ? view.nv : entries,
                robot_major };
            detail::launch_kernel(batch.batch_size(), detail::mimic_block_size,
                mimic_dense_lift_kernel<T>, stream, "mimic dense lift kernel launch", layout, side,
                view.tree_nv, paired, public_array, tree);
        }

        template <class T>
        void mimic_dense_project(const MimicLayout<T>& layout, Batch<T>& batch, int entries,
            bool paired, const T* tree, bool robot_major, T* public_array, cudaStream_t stream)
        {
            const ModelView<T> view = batch.model_view();
            const PublicLayout<T> side { batch.batch_size(), view.nv, paired ? view.nv : entries,
                robot_major };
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
            bool robot_major, cudaStream_t stream)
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
                detail::launch_kernel(batch, dense_jvp_kernel<T>, Access::jvp_threads(batch),
                    stream, "dense JVP kernel launch", view, batch.workspace_view(),
                    static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
                    static_cast<const T*>(batch.dq_data()), static_cast<const T*>(batch.dv_data()),
                    C, dC, rate, drate, robot_major);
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
            detail::launch_kernel(tree, dense_jvp_kernel<T>, Access::jvp_threads(tree), stream,
                "dense JVP kernel launch", tree.model_view(), tree.workspace_view(),
                static_cast<const T*>(tree.q_data()), static_cast<const T*>(tree.v_data()),
                static_cast<const T*>(tree.dq_data()), static_cast<const T*>(tree.dv_data()),
                outputs[0], outputs[1], outputs[2], outputs[3], false);
            T* const destinations[4] = { C, dC, rate, drate };
            for (int index = 0; index < 4; ++index) {
                if (destinations[index] != nullptr) {
                    mimic_dense_project(model.mimic_layout(), batch, 6, index < 2, outputs[index],
                        robot_major, destinations[index], stream);
                }
            }
            Access::invalidate(tree);
            Access::invalidate(batch);
        }

        // The gradients of the cotangents (each optional) onto rnea_vjp_q_bar_device and, when
        // `with_v_bar`, rnea_vjp_v_bar_device, at the batch's q and v.
        template <class T>
        void dense_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* C_bar,
            const T* map_bar, const T* rate_bar, bool with_v_bar, bool robot_major,
            cudaStream_t stream, const T* inertia_bar = nullptr)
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
                detail::launch_kernel(batch, dense_vjp_kernel<T>, Access::vjp_threads(batch),
                    stream, "dense VJP kernel launch", view, batch.workspace_view(),
                    static_cast<const T*>(batch.q_data()), v, C_bar, map_bar, rate_bar, inertia_bar,
                    q_bar, v_bar, robot_major);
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
                mimic_dense_lift(model.mimic_layout(), batch, 0, true, C_bar, robot_major,
                    tree.dtau_dq_device(), stream);
                lifted[0] = tree.dtau_dq_device();
            }
            if (map_bar != nullptr) {
                mimic_dense_lift(
                    model.mimic_layout(), batch, 6, false, map_bar, robot_major, frames, stream);
                lifted[1] = frames;
            }
            if (rate_bar != nullptr) {
                T* destination = frames + nt * 6 * robots;
                mimic_dense_lift(model.mimic_layout(), batch, 6, false, rate_bar, robot_major,
                    destination, stream);
                lifted[2] = destination;
            }
            const T* tree_inertia_bar = inertia_bar;
            if (inertia_bar != nullptr && robot_major) {
                T* destination = frames + nt * 12 * robots;
                const PublicLayout<T> side { batch.batch_size(), 6, 6, true };
                detail::launch_kernel(batch.batch_size(), detail::mimic_block_size,
                    inertia_coordinate_major_kernel<T>, stream,
                    "inertia cotangent layout kernel launch", side, inertia_bar, destination);
                tree_inertia_bar = destination;
            }
            T* tree_q_bar = tree.rnea_vjp_q_bar_device();
            T* tree_v_bar = with_v_bar ? tree.rnea_vjp_v_bar_device() : nullptr;
            clear(tree_q_bar, nt * robots, stream);
            clear(tree_v_bar, nt * robots, stream);
            detail::launch_kernel(tree, dense_vjp_kernel<T>, Access::vjp_threads(tree), stream,
                "dense VJP kernel launch", tree.model_view(), tree.workspace_view(),
                static_cast<const T*>(tree.q_data()),
                with_v_bar ? static_cast<const T*>(tree.v_data()) : nullptr, lifted[0], lifted[1],
                lifted[2], tree_inertia_bar, tree_q_bar, tree_v_bar, false);
            mimic_dense_project(
                model.mimic_layout(), batch, 1, false, tree_q_bar, false, q_bar, stream);
            if (with_v_bar) {
                mimic_dense_project(
                    model.mimic_layout(), batch, 1, false, tree_v_bar, false, v_bar, stream);
            }
            Access::invalidate(tree);
            Access::invalidate(batch);
        }

    } // namespace

    template <class T>
    void coriolis_matrix_jvp(const DeviceModel<T>& model, Batch<T>& batch, T* C, T* dC,
        bool robot_major, cudaStream_t stream)
    {
        dense_jvp(model, batch, C, dC, static_cast<T*>(nullptr), static_cast<T*>(nullptr),
            robot_major, stream);
    }

    template <class T>
    void coriolis_matrix_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* C_bar,
        bool robot_major, cudaStream_t stream)
    {
        dense_vjp(model, batch, C_bar, static_cast<const T*>(nullptr),
            static_cast<const T*>(nullptr), true, robot_major, stream);
    }

    template <class T>
    void centroidal_map_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* map_bar,
        bool robot_major, cudaStream_t stream)
    {
        dense_vjp(model, batch, static_cast<const T*>(nullptr), map_bar,
            static_cast<const T*>(nullptr), false, robot_major, stream);
    }

    template <class T>
    void centroidal_map_vjp(const DeviceModel<T>& model, Batch<T>& batch, const T* map_bar,
        const T* inertia_bar, bool robot_major, cudaStream_t stream)
    {
        dense_vjp(model, batch, static_cast<const T*>(nullptr), map_bar,
            static_cast<const T*>(nullptr), false, robot_major, stream, inertia_bar);
    }

    template <class T>
    void centroidal_map_time_variation_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        T* map_rate, T* dmap_rate, bool robot_major, cudaStream_t stream)
    {
        dense_jvp(model, batch, static_cast<T*>(nullptr), static_cast<T*>(nullptr), map_rate,
            dmap_rate, robot_major, stream);
    }

    template <class T>
    void centroidal_map_time_variation_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const T* map_rate_bar, bool robot_major, cudaStream_t stream)
    {
        dense_vjp(model, batch, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr),
            map_rate_bar, true, robot_major, stream);
    }

    template void coriolis_matrix_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    template void coriolis_matrix_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    template void centroidal_map_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);
    template void centroidal_map_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, bool, cudaStream_t);
    template void centroidal_map_time_variation_jvp<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, bool, cudaStream_t);
    template void centroidal_map_time_variation_vjp<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, bool, cudaStream_t);

    template void coriolis_matrix_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    template void coriolis_matrix_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    template void centroidal_map_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);
    template void centroidal_map_vjp<double>(const DeviceModel<double>&, Batch<double>&,
        const double*, const double*, bool, cudaStream_t);
    template void centroidal_map_time_variation_jvp<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, bool, cudaStream_t);
    template void centroidal_map_time_variation_vjp<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, bool, cudaStream_t);

} // namespace articulus::cuda
