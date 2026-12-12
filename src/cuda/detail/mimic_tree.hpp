#pragma once

#include <articulus/algorithm/detail/mimic_tree.hpp>
#include <articulus/batch/cuda/batch.hpp>

#include "launch.hpp"

// CRBA and the derivatives of a model with mimic joints run on the batch of the model's tree layout
// (Batch::mimic_tree_batch(): every mimic joint an ordinary coordinate) and the dense result is
// projected onto the independent coordinates, out[map(i)][map(j)] += w(i) w(j) dense[i][j]
// (algorithm/detail/mimic_tree.hpp). One thread per environment, robot-major arrays (each robot's
// block is the scalar single-robot case). The per-body/per-row arithmetic is the same as the scalar
// backend's (articulus::detail::mimic_expand_body_position/_rate/mimic_project_row); this file only
// adds the one-thread-per-environment kernel launch.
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
        const std::size_t e = static_cast<std::size_t>(env);
        const std::size_t nq = model.nq, nv = model.nv, tree_nq = model.tree_nq,
                          tree_nv = model.tree_nv;
        for (int body = 0; body < model.njoints; ++body) {
            if (q != nullptr) {
                articulus::detail::mimic_expand_body_position(
                    model, body, q + e * nq, tree_q + e * tree_nq);
            }
            if (v != nullptr) {
                articulus::detail::mimic_expand_body_rate(
                    model, body, v + e * nv, tree_v + e * tree_nv);
            }
            if (a != nullptr) {
                articulus::detail::mimic_expand_body_rate(
                    model, body, a + e * nv, tree_a + e * tree_nv);
            }
        }
    }

    // out (n x n) = G^T dense (nt x nt) G for every environment.
    template <class T>
    __global__ void mimic_project_kernel(ModelView<T> model, MimicLayout<T> layout, int batch,
        const T* dense, T* out, const int* only_if)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch || (only_if != nullptr && *only_if == 0)) {
            return;
        }
        const int n = model.nv;
        const int nt = model.tree_nv;
        const std::size_t e = static_cast<std::size_t>(env);
        T* robot = out + e * n * n;
        const T* tree = dense + e * nt * nt;
        for (int entry = 0; entry < n * n; ++entry) {
            robot[entry] = T(0);
        }
        for (int i = 0; i < nt; ++i) {
            articulus::detail::mimic_project_row(layout.tree_map, layout.tree_weight, i, nt,
                tree + static_cast<std::size_t>(i) * nt, robot, n);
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
        const std::size_t offset = static_cast<std::size_t>(env) * n * n;
        minv += offset;
        dtau_dq += offset;
        dtau_dv += offset;
        ddq_dq += offset;
        ddq_dv += offset;
        for (int column = 0; column < n; ++column) {
            for (int r = 0; r < n; ++r) {
                T accumulate_q { };
                T accumulate_v { };
                for (int k = 0; k < n; ++k) {
                    const T inverse = minv[k * n + r];
                    accumulate_q += dtau_dq[k * n + column] * inverse;
                    accumulate_v += dtau_dv[k * n + column] * inverse;
                }
                ddq_dq[r * n + column] = -accumulate_q;
                ddq_dv[r * n + column] = -accumulate_v;
            }
        }
    }

    template <class T>
    __global__ void mimic_armature_kernel(
        const ModelView<T> model, int batch, T* M, const int* only_if)
    {
        const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (env >= batch || (only_if != nullptr && *only_if == 0)) {
            return;
        }
        T* robot = M + static_cast<std::size_t>(env) * model.nv * model.nv;
        for (int i = 0; i < model.nv; ++i) {
            robot[i * model.nv + i] += model.joint_armature(i, env);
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
        T* robot = dtau_dv + static_cast<std::size_t>(env) * model.nv * model.nv;
        const T* velocity = v + static_cast<std::size_t>(env) * model.nv;
        for (int i = 0; i < model.nv; ++i) {
            robot[i * model.nv + i] += model.joint_passive_slope(i, env, velocity[i]);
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
    void add_mimic_armature(const ModelView<T>& model, int batch, T* M, cudaStream_t stream,
        const int* only_if = nullptr)
    {
        if (model.armature == nullptr) {
            return;
        }
        launch_kernel(batch, mimic_block_size, mimic_armature_kernel<T>, stream,
            "mimic armature kernel launch", model, batch, M, only_if);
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
        const T* dense, T* out, cudaStream_t stream, const int* only_if = nullptr)
    {
        launch_kernel(batch, mimic_block_size, mimic_project_kernel<T>, stream,
            "mimic projection kernel launch", model, layout, batch, dense, out, only_if);
    }

    template <class T>
    void mimic_chain_rule(int n, int batch, const T* minv, const T* dtau_dq, const T* dtau_dv,
        T* ddq_dq, T* ddq_dv, cudaStream_t stream)
    {
        launch_kernel(batch, mimic_block_size, mimic_chain_rule_kernel<T>, stream,
            "mimic chain rule kernel launch", n, batch, minv, dtau_dq, dtau_dv, ddq_dq, ddq_dv);
    }

} // namespace articulus::cuda::detail
