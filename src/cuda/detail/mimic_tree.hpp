#pragma once

#include <articulus/batch/cuda/batch.hpp>

#include "launch.hpp"

// CRBA and the derivatives of a model with mimic joints run on the batch of the model's tree layout
// (Batch::mimic_tree_batch(): every mimic joint an ordinary coordinate) and the dense result is
// projected onto the independent coordinates, out[map(i)][map(j)] += w(i) w(j) dense[i][j]
// (algorithm/detail/mimic_tree.hpp). One thread per environment, arrays in the batch layout.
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
        for (int body = 0; body < model.njoints; ++body) {
            const int source = model.mimic_source[body];
            if (source >= 0) {
                const T k = model.mimic_multiplier[body];
                if (q != nullptr) {
                    tree_q[static_cast<std::size_t>(model.tree_q_index[body]) * batch + env]
                        = k * q[static_cast<std::size_t>(model.q_index[source]) * batch + env]
                        + model.mimic_offset[body];
                }
                const std::size_t tree_v_slot
                    = static_cast<std::size_t>(model.tree_v_index[body]) * batch + env;
                const std::size_t source_v_slot
                    = static_cast<std::size_t>(model.v_index[source]) * batch + env;
                if (v != nullptr) {
                    tree_v[tree_v_slot] = k * v[source_v_slot];
                }
                if (a != nullptr) {
                    tree_a[tree_v_slot] = k * a[source_v_slot];
                }
                continue;
            }
            if (q != nullptr && model.q_index[body] >= 0) {
                for (int c = 0; c < model.joint_nq[body]; ++c) {
                    tree_q[static_cast<std::size_t>(model.tree_q_index[body] + c) * batch + env]
                        = q[static_cast<std::size_t>(model.q_index[body] + c) * batch + env];
                }
            }
            if (model.v_index[body] >= 0) {
                for (int c = 0; c < model.joint_nv[body]; ++c) {
                    const std::size_t to
                        = static_cast<std::size_t>(model.tree_v_index[body] + c) * batch + env;
                    const std::size_t from
                        = static_cast<std::size_t>(model.v_index[body] + c) * batch + env;
                    if (v != nullptr) {
                        tree_v[to] = v[from];
                    }
                    if (a != nullptr) {
                        tree_a[to] = a[from];
                    }
                }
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
        for (int entry = 0; entry < n * n; ++entry) {
            out[static_cast<std::size_t>(entry) * batch + env] = T(0);
        }
        for (int i = 0; i < nt; ++i) {
            const int row = layout.tree_map[i];
            const T wi = layout.tree_weight[i];
            for (int j = 0; j < nt; ++j) {
                out[(static_cast<std::size_t>(row) * n + layout.tree_map[j]) * batch + env] += wi
                    * layout.tree_weight[j]
                    * dense[(static_cast<std::size_t>(i) * nt + j) * batch + env];
            }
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

    inline constexpr int mimic_block_size = 128;

    template <class T>
    void expand_mimic_state(const ModelView<T>& model, int batch, const T* q, const T* v,
        const T* a, T* tree_q, T* tree_v, T* tree_a, cudaStream_t stream)
    {
        mimic_expand_kernel<<<blocks_for(batch, mimic_block_size), mimic_block_size, 0, stream>>>(
            model, batch, q, v, a, tree_q, tree_v, tree_a);
        check(cudaGetLastError(), "mimic expand kernel launch");
    }

    template <class T>
    void project_mimic_matrix(const ModelView<T>& model, const MimicLayout<T>& layout, int batch,
        const T* dense, T* out, cudaStream_t stream)
    {
        mimic_project_kernel<<<blocks_for(batch, mimic_block_size), mimic_block_size, 0, stream>>>(
            model, layout, batch, dense, out);
        check(cudaGetLastError(), "mimic projection kernel launch");
    }

    template <class T>
    void mimic_chain_rule(int n, int batch, const T* minv, const T* dtau_dq, const T* dtau_dv,
        T* ddq_dq, T* ddq_dv, cudaStream_t stream)
    {
        mimic_chain_rule_kernel<<<blocks_for(batch, mimic_block_size), mimic_block_size, 0,
            stream>>>(n, batch, minv, dtau_dq, dtau_dv, ddq_dq, ddq_dv);
        check(cudaGetLastError(), "mimic chain rule kernel launch");
    }

} // namespace articulus::cuda::detail
