#pragma once

#include <articulus/algorithm/detail/core/dense_derivatives.hpp>
#include <articulus/algorithm/simd/detail/dynamics_products.hpp>
#include <articulus/algorithm/simd/detail/mimic_tree.hpp>

#include <algorithm>
#include <cstddef>

namespace articulus::simd::detail
{

    // The SIMD backend of core/dense_derivatives.hpp on a model without mimic joints:
    // `run(context, v, dq, dv)` per pack, the matrix and frame arrays read and written straight in
    // the caller's robot-major arrays, q_bar and v_bar (either null) through the pack's block.
    template <class T, int Width, class Run>
    void dense_pass(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* dq, const T* dv, T* q_bar, T* v_bar, Run&& run)
    {
        workspace.invalidate_body_state();
        auto& storage = workspace.derivative_storage();
        const int nv = model.nv();
        for_each_block_pack<false>(
            model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                const T* pack_v = block.input(v, nv);
                const T* pack_dq = block.input(dq, nv);
                const T* pack_dv = block.input(dv, nv);
                T* pack_q_bar = q_bar != nullptr ? block.output(nv) : nullptr;
                T* pack_v_bar = v_bar != nullptr ? block.output(nv) : nullptr;
                DynamicsPassContext<T, Width> context { model, workspace, nullptr, nullptr,
                    packed_robot, nullptr, nullptr };
                context.slot = worker;
                block.attach(context);
                context.storage = &storage;
                context.frame_blocks = nv;
                context.q_bar_output = pack_q_bar;
                context.v_bar_output = pack_v_bar;
                run(context, pack_v, pack_dq, pack_dv);
                if (q_bar != nullptr) {
                    block.store(pack_q_bar, q_bar, nv);
                }
                if (v_bar != nullptr) {
                    block.store(pack_v_bar, v_bar, nv);
                }
            });
    }

    template <class T> void fill_zero(T* array, std::size_t size)
    {
        if (array != nullptr) {
            std::fill_n(array, size, T(0));
        }
    }

    // The JVP of C and dA_G; a mimic model runs on its tree layout and projects.
    template <class T, int Width>
    void dense_jvp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* dq, const T* dv, T* C, T* dC, T* rate, T* drate)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const auto jvp = [](auto& outputs) {
            return [outputs](auto& context, const T* pack_v, const T* pack_dq, const T* pack_dv) {
                articulus::detail::algorithm_core::dense_jvp(context, pack_v, pack_dq, pack_dv,
                    outputs[0], outputs[1], outputs[2], outputs[3]);
            };
        };
        if (!workspace.has_mimic()) {
            const std::size_t n = static_cast<std::size_t>(model.nv());
            T* outputs[4] = { C, dC, rate, drate };
            fill_zero(C, n * n * batch);
            fill_zero(dC, n * n * batch);
            fill_zero(rate, n * 6 * batch);
            fill_zero(drate, n * 6 * batch);
            dense_pass<T, Width>(model, workspace, q, v, dq, dv, nullptr, nullptr, jvp(outputs));
            return;
        }
        auto& tree = workspace.tree_state();
        const std::size_t nt = static_cast<std::size_t>(model.tree_nv());
        T* tree_dq = tree.dense_vectors.data();
        T* tree_dv = tree_dq + nt * batch;
        mimic_expand_positions(model, workspace, q, tree.q.data());
        mimic_expand_rates(model, workspace, v, tree.v.data());
        mimic_expand_rates(model, workspace, dq, tree_dq);
        mimic_expand_rates(model, workspace, dv, tree_dv);
        T* outputs[4] = { C != nullptr ? tree.dense_a.data() : nullptr,
            dC != nullptr ? tree.dense_b.data() : nullptr,
            rate != nullptr ? tree.dense_frames.data() : nullptr,
            drate != nullptr ? tree.dense_frames.data() + nt * 6 * batch : nullptr };
        fill_zero(outputs[0], nt * nt * batch);
        fill_zero(outputs[1], nt * nt * batch);
        fill_zero(outputs[2], nt * 6 * batch);
        fill_zero(outputs[3], nt * 6 * batch);
        dense_pass<T, Width>(workspace.tree_model(), workspace.tree_workspace(), tree.q.data(),
            tree.v.data(), tree_dq, tree_dv, nullptr, nullptr, jvp(outputs));
        if (C != nullptr) {
            mimic_project_matrix(model, workspace, outputs[0], C);
        }
        if (dC != nullptr) {
            mimic_project_matrix(model, workspace, outputs[1], dC);
        }
        if (rate != nullptr) {
            mimic_project_entries(model, workspace, 6, outputs[2], rate);
        }
        if (drate != nullptr) {
            mimic_project_entries(model, workspace, 6, outputs[3], drate);
        }
    }

    // Multi-tangent JVP of C and dA_G: computes primal C/rate once on B robots, then loops j =
    // 0..count-1 reusing Xup (and primal tree expansion on mimic models).
    template <class T, int Width>
    void dense_jvp_group(const Model<T>& model, Workspace<T, Width>& workspace, const T* q,
        const T* v, const T* dq, const T* dv, T* C, T* dC, T* rate, T* drate, int count)
    {
        if (count <= 1) {
            dense_jvp(model, workspace, q, v, dq, dv, C, dC, rate, drate);
            return;
        }
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const int nv = model.nv();
        const std::size_t n = static_cast<std::size_t>(nv);
        const std::size_t c_stride = n * n;
        const std::size_t r_stride = n * 6;
        if (!workspace.has_mimic()) {
            fill_zero(C, c_stride * batch);
            fill_zero(dC, c_stride * batch * static_cast<std::size_t>(count));
            fill_zero(rate, r_stride * batch);
            fill_zero(drate, r_stride * batch * static_cast<std::size_t>(count));
            std::vector<T> dc_tmp(dC != nullptr ? c_stride * batch : 0);
            std::vector<T> dr_tmp(drate != nullptr ? r_stride * batch : 0);
            workspace.invalidate_body_state();
            auto& storage = workspace.derivative_storage();
            for_each_block_pack<false>(
                model, workspace, q, [&](int packed_robot, int worker, PackBlock<T, Width>& block) {
                    const T* pack_v = block.input(v, nv);
                    T* pack_dq = block.output_uninitialized(nv);
                    T* pack_dv = block.output_uninitialized(nv);
                    DynamicsPassContext<T, Width> context { model, workspace, nullptr, nullptr,
                        packed_robot, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.storage = &storage;
                    context.frame_blocks = nv;
                    const int base = block.base;
                    const int lanes = block.lanes();
                    for (int j = 0; j < count; ++j) {
                        block.gather_group(dq, nv, count, j, pack_dq);
                        block.gather_group(dv, nv, count, j, pack_dv);
                        if (dC != nullptr) {
                            for (int lane = 0; lane < lanes; ++lane) {
                                std::fill_n(dc_tmp.data()
                                        + static_cast<std::size_t>(base + lane) * c_stride,
                                    c_stride, T(0));
                            }
                        }
                        if (drate != nullptr) {
                            for (int lane = 0; lane < lanes; ++lane) {
                                std::fill_n(dr_tmp.data()
                                        + static_cast<std::size_t>(base + lane) * r_stride,
                                    r_stride, T(0));
                            }
                        }
                        articulus::detail::algorithm_core::dense_jvp(context, pack_v, pack_dq,
                            pack_dv, j == 0 ? C : static_cast<T*>(nullptr),
                            dC != nullptr ? dc_tmp.data() : nullptr,
                            j == 0 ? rate : static_cast<T*>(nullptr),
                            drate != nullptr ? dr_tmp.data() : nullptr);
                        if (dC != nullptr) {
                            for (int lane = 0; lane < lanes; ++lane) {
                                const int robot = base + lane;
                                std::copy_n(
                                    dc_tmp.data() + static_cast<std::size_t>(robot) * c_stride,
                                    c_stride,
                                    dC + (static_cast<std::size_t>(robot) * count + j) * c_stride);
                            }
                        }
                        if (drate != nullptr) {
                            for (int lane = 0; lane < lanes; ++lane) {
                                const int robot = base + lane;
                                std::copy_n(
                                    dr_tmp.data() + static_cast<std::size_t>(robot) * r_stride,
                                    r_stride,
                                    drate
                                        + (static_cast<std::size_t>(robot) * count + j) * r_stride);
                            }
                        }
                    }
                });
            return;
        }
        // Mimic fallback: call dense_jvp per tangent j (primal only on j == 0).
        std::vector<T> dq_j(batch * n), dv_j(batch * n);
        std::vector<T> dc_j(dC != nullptr ? batch * c_stride : 0);
        std::vector<T> dr_j(drate != nullptr ? batch * r_stride : 0);
        for (int j = 0; j < count; ++j) {
            for (std::size_t b = 0; b < batch; ++b) {
                std::copy_n(dq + (b * count + j) * n, n, dq_j.data() + b * n);
                std::copy_n(dv + (b * count + j) * n, n, dv_j.data() + b * n);
            }
            dense_jvp(model, workspace, q, v, dq_j.data(), dv_j.data(),
                j == 0 ? C : static_cast<T*>(nullptr), dC != nullptr ? dc_j.data() : nullptr,
                j == 0 ? rate : static_cast<T*>(nullptr), drate != nullptr ? dr_j.data() : nullptr);
            if (dC != nullptr) {
                for (std::size_t b = 0; b < batch; ++b) {
                    std::copy_n(
                        dc_j.data() + b * c_stride, c_stride, dC + (b * count + j) * c_stride);
                }
            }
            if (drate != nullptr) {
                for (std::size_t b = 0; b < batch; ++b) {
                    std::copy_n(
                        dr_j.data() + b * r_stride, r_stride, drate + (b * count + j) * r_stride);
                }
            }
        }
    }

    // The VJP of C, A_G, dA_G and I_G; a mimic model lifts the cotangents onto its tree layout
    // (I_G's needs none) and projects the gradients.
    template <class T, int Width>
    void dense_vjp(const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* v,
        const T* C_bar, const T* map_bar, const T* rate_bar, T* q_bar, T* v_bar,
        const T* inertia_bar = nullptr)
    {
        const std::size_t batch = static_cast<std::size_t>(workspace.batch_size());
        const auto vjp = [inertia_bar](const T* c_bar, const T* m_bar, const T* r_bar) {
            return [=](auto& context, const T* pack_v, const T*, const T*) {
                articulus::detail::algorithm_core::dense_vjp(
                    context, pack_v, c_bar, m_bar, r_bar, inertia_bar);
            };
        };
        if (!workspace.has_mimic()) {
            dense_pass<T, Width>(model, workspace, q, v, nullptr, nullptr, q_bar, v_bar,
                vjp(C_bar, map_bar, rate_bar));
            return;
        }
        auto& tree = workspace.tree_state();
        const std::size_t nt = static_cast<std::size_t>(model.tree_nv());
        mimic_expand_positions(model, workspace, q, tree.q.data());
        if (v != nullptr) {
            mimic_expand_rates(model, workspace, v, tree.v.data());
        }
        const T* lifted[3] = { nullptr, nullptr, nullptr };
        if (C_bar != nullptr) {
            mimic_lift(model, workspace, 0, true, C_bar, tree.dense_a.data());
            lifted[0] = tree.dense_a.data();
        }
        if (map_bar != nullptr) {
            mimic_lift(model, workspace, 6, false, map_bar, tree.dense_frames.data());
            lifted[1] = tree.dense_frames.data();
        }
        if (rate_bar != nullptr) {
            T* destination = tree.dense_frames.data() + nt * 6 * batch;
            mimic_lift(model, workspace, 6, false, rate_bar, destination);
            lifted[2] = destination;
        }
        T* tree_q_bar = q_bar != nullptr ? tree.dense_vectors.data() : nullptr;
        T* tree_v_bar = v_bar != nullptr ? tree.dense_vectors.data() + nt * batch : nullptr;
        dense_pass<T, Width>(workspace.tree_model(), workspace.tree_workspace(), tree.q.data(),
            v != nullptr ? tree.v.data() : nullptr, nullptr, nullptr, tree_q_bar, tree_v_bar,
            vjp(lifted[0], lifted[1], lifted[2]));
        if (q_bar != nullptr) {
            mimic_project_entries(model, workspace, 1, tree_q_bar, q_bar);
        }
        if (v_bar != nullptr) {
            mimic_project_entries(model, workspace, 1, tree_v_bar, v_bar);
        }
    }

} // namespace articulus::simd::detail
