#pragma once

#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/batch/cuda/batch.hpp>

#include "launch.hpp"

// CRBA and the derivatives of a model with mimic joints run on the batch of the model's tree layout
// (Batch::mimic_tree_batch(): every mimic joint an ordinary coordinate) and the dense result is
// projected onto the independent coordinates, out[map(i)][map(j)] += w(i) w(j) dense[i][j]
// (algorithm/detail/mimic_tree.hpp). One thread per environment, arrays in the batch layout. The
// per-body/per-row arithmetic is the same as the scalar backend's
// (articulus::detail::mimic_expand_body_position/_rate/mimic_project_row); this file only adds
// the one-thread-per-environment kernel launch.
namespace articulus::cuda::detail
{

    // Tree-layout q, v, a from the public arrays: independent joints are copied, mimic joints get
    // kappa q_s + beta (q) or kappa x_s (v, a). Any of the three inputs may be null.
    template <class T>
    __global__ void mimic_expand_kernel(ModelView<T> model, int batch, const T* q, const T* v,
        const T* a, T* tree_q, T* tree_v, T* tree_a)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch) {
            return;
        }
        const std::size_t stride = static_cast<std::size_t>(batch);
        const std::size_t e = static_cast<std::size_t>(env);
        for (int body = 0; body < model.njoints; ++body) {
            if (q != nullptr) {
                articulus::detail::mimic_expand_body_position(model, body, q, tree_q, stride, e);
            }
            if (v != nullptr) {
                articulus::detail::mimic_expand_body_rate(model, body, v, tree_v, stride, e);
            }
            if (a != nullptr) {
                articulus::detail::mimic_expand_body_rate(model, body, a, tree_a, stride, e);
            }
        }
    }

    // out (n x n) = G^T dense (nt x nt) G for every environment.
    template <class T>
    __global__ void mimic_project_kernel(
        ModelView<T> model, MimicLayout<T> layout, int batch, const T* dense, T* out)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch) {
            return;
        }
        const int n = model.nv;
        const int nt = model.tree_nv;
        const std::size_t stride = static_cast<std::size_t>(batch);
        const std::size_t e = static_cast<std::size_t>(env);
        for (int entry = 0; entry < n * n; ++entry) {
            out[static_cast<std::size_t>(entry) * stride + e] = T(0);
        }
        for (int i = 0; i < nt; ++i) {
            articulus::detail::mimic_project_row(layout.tree_map, layout.tree_weight, i, nt,
                dense + static_cast<std::size_t>(i) * nt * stride, out, n, stride, e);
        }
    }

    // da/dx = -Minv dtau/dx for every environment (Minv symmetric, dense n x n each).
    template <class T>
    __global__ void mimic_chain_rule_kernel(
        int n, int batch, const T* minv, const T* dtau_dq, const T* dtau_dv, T* ddq_dq, T* ddq_dv)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch) {
            return;
        }
        for (int column = 0; column < n; ++column) {
            for (int r = 0; r < n; ++r) {
                T accumulate_q { };
                T accumulate_v { };
                for (int k = 0; k < n; ++k) {
                    const T inverse = minv[(static_cast<std::size_t>(k) * n + r) * batch + env];
                    accumulate_q
                        += dtau_dq[(static_cast<std::size_t>(k) * n + column) * batch + env]
                        * inverse;
                    accumulate_v
                        += dtau_dv[(static_cast<std::size_t>(k) * n + column) * batch + env]
                        * inverse;
                }
                ddq_dq[(static_cast<std::size_t>(r) * n + column) * batch + env] = -accumulate_q;
                ddq_dv[(static_cast<std::size_t>(r) * n + column) * batch + env] = -accumulate_v;
            }
        }
    }

    template <class T>
    __global__ void mimic_armature_kernel(const ModelView<T> model, int batch, T* M)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch) {
            return;
        }
        for (int i = 0; i < model.nv; ++i) {
            M[(static_cast<std::size_t>(i) * model.nv + i) * batch + env]
                += model.joint_armature(i, env);
        }
    }

    template <class T>
    __global__ void mimic_passive_slope_kernel(
        const ModelView<T> model, int batch, const T* v, T* dtau_dv)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch) {
            return;
        }
        for (int i = 0; i < model.nv; ++i) {
            dtau_dv[(static_cast<std::size_t>(i) * model.nv + i) * batch + env]
                += model.joint_passive_slope(i, env, v[static_cast<std::size_t>(i) * batch + env]);
        }
    }

    inline constexpr int mimic_block_size = 128;

    template <class T>
    void expand_mimic_state(const ModelView<T>& model, int batch, const T* q, const T* v,
        const T* a, T* tree_q, T* tree_v, T* tree_a, cudaStream_t stream)
    {
        launch_kernel(batch, mimic_block_size, mimic_expand_kernel<T>, stream,
            "mimic expand kernel launch", model, batch, q, v, a, tree_q, tree_v, tree_a);
    }

    // The tree layout's model has no armature, damping or friction: they belong to the public
    // coordinates, so the mimic paths add them to the projected matrices.
    template <class T>
    void add_mimic_armature(const ModelView<T>& model, int batch, T* M, cudaStream_t stream)
    {
        if (model.armature == nullptr) {
            return;
        }
        launch_kernel(batch, mimic_block_size, mimic_armature_kernel<T>, stream,
            "mimic armature kernel launch", model, batch, M);
    }

    template <class T>
    void add_mimic_passive_slope(
        const ModelView<T>& model, int batch, const T* v, T* dtau_dv, cudaStream_t stream)
    {
        if (model.damping == nullptr && model.friction == nullptr) {
            return;
        }
        launch_kernel(batch, mimic_block_size, mimic_passive_slope_kernel<T>, stream,
            "mimic passive slope kernel launch", model, batch, v, dtau_dv);
    }

    template <class T>
    void project_mimic_matrix(const ModelView<T>& model, const MimicLayout<T>& layout, int batch,
        const T* dense, T* out, cudaStream_t stream)
    {
        launch_kernel(batch, mimic_block_size, mimic_project_kernel<T>, stream,
            "mimic projection kernel launch", model, layout, batch, dense, out);
    }

    template <class T>
    void mimic_chain_rule(int n, int batch, const T* minv, const T* dtau_dq, const T* dtau_dv,
        T* ddq_dq, T* ddq_dv, cudaStream_t stream)
    {
        launch_kernel(batch, mimic_block_size, mimic_chain_rule_kernel<T>, stream,
            "mimic chain rule kernel launch", n, batch, minv, dtau_dq, dtau_dv, ddq_dq, ddq_dv);
    }

} // namespace articulus::cuda::detail
