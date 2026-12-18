#include <articulus/algorithm/cuda/aba.hpp>
#include <articulus/algorithm/cuda/aba_derivatives.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matrix.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>

#include <articulus/algorithm/detail/core/aba_derivatives.hpp>
#include <articulus/algorithm/detail/core/inverse_mass_matrix_mimic.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"
#include "detail/staged_matrices.hpp"

#include <mutex>
#include <type_traits>

namespace articulus::cuda
{
    namespace
    {

        // out_q = -Minv * dtau_q and out_v = -Minv * dtau_v for one robot,
        // over the structural nonzeros of dtau (see the scalar backend in
        // algorithm/aba_derivatives.hpp). Eight result rows at a time keep the
        // sixteen accumulators in registers across the k loop.
        //
        // This is intentionally not shared with the scalar or SIMD (algorithm/simd/
        // aba_derivatives.hpp) versions of the same accumulation: each backend spends
        // its available vector width on a different axis. Here, there is neither a free
        // row axis (one robot per thread) nor a Pack<T, Width> lane axis, so the `Rows`
        // unrolling below is left to the compiler (#pragma unroll) rather than explicit
        // intrinsics, and reads go through the context.matrix_element() accessor (each
        // robot's block) instead.
        template <class Context, class T>
        __device__ void negated_sparse_products(
            Context& context, const T* minv, T* ddq_dq, T* ddq_dv)
        {
            constexpr int Rows = 8;
            const ModelView<T>& model = context.model;
            const int nv = model.nv;
            for (int body = 0; body < model.njoints; ++body) {
                const int dimension = model.joint_nv[body];
                const int ancestor_begin = model.ancestor_column_offset[body];
                const int ancestor_end = model.ancestor_column_offset[body + 1];
                const int subtree_begin = model.subtree_column_offset[body] + dimension;
                const int subtree_end = model.subtree_column_offset[body + 1];
                for (int c = 0; c < dimension; ++c) {
                    const int column = model.v_index[body] + c;
                    for (int start = 0; start < nv; start += Rows) {
                        const int count = nv - start < Rows ? nv - start : Rows;
                        T acc_q[Rows] { };
                        T acc_v[Rows] { };
                        const auto accumulate = [&](int k) {
                            const T value_q = context.matrix_element(
                                context.dtau_dq_output, static_cast<std::size_t>(k) * nv + column);
                            const T value_v = context.matrix_element(
                                context.dtau_dv_output, static_cast<std::size_t>(k) * nv + column);
#pragma unroll
                            for (int i = 0; i < Rows; ++i) {
                                if (i < count) {
                                    const T m = context.matrix_element(const_cast<T*>(minv),
                                        static_cast<std::size_t>(k) * nv + start + i);
                                    acc_q[i] += value_q * m;
                                    acc_v[i] += value_v * m;
                                }
                            }
                        };
                        for (int index = ancestor_begin; index < ancestor_end; ++index) {
                            accumulate(model.ancestor_columns[index]);
                        }
                        for (int index = subtree_begin; index < subtree_end; ++index) {
                            accumulate(model.subtree_columns[index]);
                        }
#pragma unroll
                        for (int i = 0; i < Rows; ++i) {
                            if (i < count) {
                                context.store_mass_matrix_entry(
                                    ddq_dq, start + i, column, -acc_q[i]);
                                context.store_mass_matrix_entry(
                                    ddq_dv, start + i, column, -acc_v[i]);
                            }
                        }
                    }
                }
            }
        }

        template <class T, bool AtRest>
        __host__ __device__ std::size_t rnea_deriv_shared_bytes_per_robot(int n, int nv)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            std::size_t total = 2 * detail::align16(nb * sizeof(SpatialTransform<T>)) // xup, world
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v/world_v, a/world_a, c
                + detail::align16(nb * sizeof(SpatialForce<T>)) // f
                + detail::align16(nb * sizeof(SpatialMatrix6<T>)) // inertia6
                + 2 * detail::align16(nvs * sizeof(SpatialMotion<T>)); // world_subspace, coord_c0
            if constexpr (!AtRest) {
                total += detail::align16(nb * sizeof(SpatialMatrix6<T>)) // coriolis6
                    + 2 * detail::align16(nvs * sizeof(SpatialMotion<T>)); // coord_dv, coord_e
            }
            return total;
        }

        template <class T, bool AtRest>
        __device__ detail::ScratchArrays<T> carve_rnea_deriv_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            s.world_v = s.v; // overwritten in-place during world-frame forward pass
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            s.world_a = s.a; // overwritten in-place during world-frame forward pass
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.inertia6 = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMatrix6<T>));
            s.world_subspace = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.coord_c0 = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            if constexpr (!AtRest) {
                s.coriolis6 = reinterpret_cast<SpatialMatrix6<T>*>(cursor);
                cursor += detail::align16(nb * sizeof(SpatialMatrix6<T>));
                s.coord_dv = reinterpret_cast<SpatialMotion<T>*>(cursor);
                cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
                s.coord_e = reinterpret_cast<SpatialMotion<T>*>(cursor);
            }
            return s;
        }

        template <class T, bool AtRest, bool WithMass, class Exec>
        __global__ void rnea_derivatives_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v_in, const T* a_in,
            const T* external_forces, T* dtau_dq, T* dtau_dv, T* mass_matrix)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }

            const int n = model.njoints;
            const int nv = model.nv;
            const std::size_t nv2 = static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv);
            const std::size_t robot_bytes = rnea_deriv_shared_bytes_per_robot<T, AtRest>(n, nv);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            const detail::ScratchArrays<T> shared_scratch
                = carve_rnea_deriv_shared<T, AtRest>(workspace, robot_smem, n, nv);

            // Zero robot-major outputs in parallel (direct write, no staging transpose).
            T* robot_dq = dtau_dq + static_cast<std::size_t>(env) * nv2;
            T* robot_dv = (!AtRest && dtau_dv != nullptr)
                ? (dtau_dv + static_cast<std::size_t>(env) * nv2)
                : nullptr;
            T* robot_m = (WithMass && mass_matrix != nullptr)
                ? (mass_matrix + static_cast<std::size_t>(env) * nv2)
                : nullptr;
            exec.par_for(nv * nv, [&](int idx) {
                robot_dq[idx] = T(0);
                if constexpr (!AtRest) {
                    robot_dv[idx] = T(0);
                }
                if constexpr (WithMass) {
                    robot_m[idx] = T(0);
                }
            });

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false> ctx { model, workspace, v_in,
                a_in, env, external_forces, nullptr, nullptr, nullptr };
            ctx.scratch = shared_scratch;
            detail::attach_contacts(ctx);
            ctx.dtau_dq_output = dtau_dq;
            ctx.dtau_dv_output = dtau_dv;
            ctx.mass_matrix_output = mass_matrix;

            const SpatialMotion<T> root_acc
                = AtRest ? SpatialMotion<T> { } : detail::root_acceleration(model, env);
            articulus::detail::algorithm_core::rnea_derivatives<AtRest, WithMass>(
                ctx, root_acc, exec);
        }

        template <class T>
        __host__ __device__ std::size_t minv_shared_bytes_per_robot(
            int n, int nv, int d_size, int subtree_total, int fcrb_slots)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t ds = static_cast<std::size_t>(d_size);
            const std::size_t st = static_cast<std::size_t>(subtree_total);
            const std::size_t cs = static_cast<std::size_t>(fcrb_slots);
            const std::size_t base = 2 * detail::align16(nb * sizeof(SpatialTransform<T>))
                + detail::align16(nvs * sizeof(SpatialMotion<T>))
                + 3 * detail::align16(nvs * sizeof(SpatialForce<T>)) // U, minv_u, minv_udinv
                + detail::align16(nb * sizeof(T)) // D_inverse_scalar
                + (ds > 0 ? detail::align16(ds * sizeof(T)) : 0)
                + detail::align16(nvs * nvs * sizeof(T)); // s_Minv
            // Disjoint-lifetime overlay: articulated_inertia_sym (Phase A: backward_aba) vs
            // subtree_force + minv_fcrb (Phase B: fill_inverse_mass_matrix).
            const std::size_t phase_a = detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>));
            const std::size_t phase_b = detail::align16(st * sizeof(SpatialForce<T>))
                + detail::align16(cs * nvs * sizeof(SpatialForce<T>));
            return base + (phase_a >= phase_b ? phase_a : phase_b);
        }

        template <class T>
        __device__ detail::ScratchArrays<T> carve_minv_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv,
            int d_size, int subtree_total, int fcrb_slots, T*& s_Minv)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t ds = static_cast<std::size_t>(d_size);
            const std::size_t st = static_cast<std::size_t>(subtree_total);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_subspace = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.articulated_U = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.minv_u = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.minv_udinv = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.articulated_D_inverse_scalar = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nb * sizeof(T));
            if (ds > 0) {
                s.articulated_D_factor = reinterpret_cast<T*>(cursor);
                cursor += detail::align16(ds * sizeof(T));
            }
            s_Minv = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nvs * nvs * sizeof(T));
            // Disjoint-lifetime overlay (Phase A vs Phase B).
            unsigned char* overlay = cursor;
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(overlay);
            s.subtree_force = reinterpret_cast<SpatialForce<T>*>(overlay);
            s.minv_fcrb = reinterpret_cast<SpatialForce<T>*>(
                overlay + detail::align16(st * sizeof(SpatialForce<T>)));
            (void)fcrb_slots;
            return s;
        }

        template <class T, bool HasMultiDof, class Exec>
        __global__ void inverse_mass_matrix_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, T* Minv, int subtree_total)
        {
            extern __shared__ __align__(16) unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const int n = model.njoints;
            const int nv = model.nv;
            const int fcrb_slots = 2 * workspace.tree_schedule->max_level_width;
            const std::size_t robot_bytes = minv_shared_bytes_per_robot<T>(
                n, nv, model.multi_dof_d_factor_size, subtree_total, fcrb_slots);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            T* s_Minv = nullptr;
            const detail::ScratchArrays<T> shared_scratch = carve_minv_shared<T>(workspace,
                robot_smem, n, nv, model.multi_dof_d_factor_size, subtree_total, fcrb_slots,
                s_Minv);

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof, true> ctx {
                model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            ctx.scratch = shared_scratch;
            T* robot_minv = Minv + static_cast<std::size_t>(env) * nv * nv;
            if (!articulus::detail::algorithm_core::inverse_mass_matrix(ctx, s_Minv, exec)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                exec.par_for(nv * nv, [&](int idx) { robot_minv[idx] = nan; });
                return;
            }
            exec.sync();
            exec.par_for(nv * nv, [&](int idx) { robot_minv[idx] = s_Minv[idx]; });
        }

        template <class T>
        __host__ __device__ std::size_t aba_deriv_shared_bytes_per_robot(
            int n, int nv, int d_size, int subtree_total, int carry_slots, bool stage_matrices)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t ds = static_cast<std::size_t>(d_size);
            const std::size_t st = static_cast<std::size_t>(subtree_total);
            const std::size_t cs = static_cast<std::size_t>(carry_slots);
            const std::size_t base = 2 * detail::align16(nb * sizeof(SpatialTransform<T>))
                + 3 * detail::align16(nb * sizeof(SpatialMotion<T>)) // v/world_v, a/world_a, c
                + detail::align16(nb * sizeof(SpatialForce<T>)) // f
                + detail::align16(nvs * sizeof(SpatialMotion<T>)) // world_subspace
                + detail::align16(nvs * sizeof(SpatialForce<T>)) // articulated_U
                + detail::align16(nvs * sizeof(T)) // articulated_u
                + detail::align16(nb * sizeof(T)) // articulated_D_inverse_scalar
                + (ds > 0 ? detail::align16(ds * sizeof(T)) : 0)
                + (stage_matrices ? 3 * detail::align16(nvs * nvs * sizeof(T)) : 0);
            // 3-phase disjoint-lifetime overlay:
            //   Phase A (ABA backward): articulated_inertia_sym + articulated_bias
            //   Phase B (RNEA deriv):   inertia6 + coriolis6 + coord_c0/dv/e
            //   Phase C (Minv fill):    subtree_force + minv_fcrb + minv_u + minv_udinv
            const std::size_t phase_a = detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>))
                + detail::align16(nb * sizeof(SpatialForce<T>));
            const std::size_t phase_b = 2 * detail::align16(nb * sizeof(SpatialMatrix6<T>))
                + 3 * detail::align16(nvs * sizeof(SpatialMotion<T>));
            const std::size_t phase_c = detail::align16(st * sizeof(SpatialForce<T>))
                + detail::align16(cs * nvs * sizeof(SpatialForce<T>))
                + 2 * detail::align16(nvs * sizeof(SpatialForce<T>));
            const std::size_t overlay_ab = phase_a >= phase_b ? phase_a : phase_b;
            return base + (overlay_ab >= phase_c ? overlay_ab : phase_c);
        }

        template <class T, bool StageMatrices>
        __device__ detail::ScratchArrays<T> carve_aba_deriv_shared(
            const BatchWorkspaceView<T>& workspace, unsigned char* cursor, int n, int nv,
            int d_size, int subtree_total, int carry_slots, T*& s_dq, T*& s_dv, T*& s_minv)
        {
            detail::ScratchArrays<T> s = detail::ScratchArrays<T>::of(workspace, 0);
            s.stride = 1;
            s.lane = 0;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t ds = static_cast<std::size_t>(d_size);
            const std::size_t st = static_cast<std::size_t>(subtree_total);
            const std::size_t cs = static_cast<std::size_t>(carry_slots);
            s.Xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.world_transform = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            s.v = reinterpret_cast<SpatialMotion<T>*>(cursor);
            s.world_v = s.v;
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.a = reinterpret_cast<SpatialMotion<T>*>(cursor);
            s.world_a = s.a;
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.c = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialMotion<T>));
            s.f = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialForce<T>));
            s.world_subspace = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.articulated_U = reinterpret_cast<SpatialForce<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.articulated_u = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nvs * sizeof(T));
            s.articulated_D_inverse_scalar = reinterpret_cast<T*>(cursor);
            cursor += detail::align16(nb * sizeof(T));
            if (ds > 0) {
                s.articulated_D_factor = reinterpret_cast<T*>(cursor);
                cursor += detail::align16(ds * sizeof(T));
            }
            if constexpr (StageMatrices) {
                const std::size_t mat_bytes = detail::align16(nvs * nvs * sizeof(T));
                s_dq = reinterpret_cast<T*>(cursor);
                cursor += mat_bytes;
                s_dv = reinterpret_cast<T*>(cursor);
                cursor += mat_bytes;
                s_minv = reinterpret_cast<T*>(cursor);
                cursor += mat_bytes;
            }
            unsigned char* overlay = cursor;
            // Phase A
            s.articulated_inertia = reinterpret_cast<SpatialMatrix6<T>*>(overlay);
            s.articulated_bias = reinterpret_cast<SpatialForce<T>*>(
                overlay + detail::align16(nb * sizeof(detail::SymmetricMatrix6<T>)));
            // Phase B
            unsigned char* pb = overlay;
            s.inertia6 = reinterpret_cast<SpatialMatrix6<T>*>(pb);
            pb += detail::align16(nb * sizeof(SpatialMatrix6<T>));
            s.coriolis6 = reinterpret_cast<SpatialMatrix6<T>*>(pb);
            pb += detail::align16(nb * sizeof(SpatialMatrix6<T>));
            s.coord_c0 = reinterpret_cast<SpatialMotion<T>*>(pb);
            pb += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.coord_dv = reinterpret_cast<SpatialMotion<T>*>(pb);
            pb += detail::align16(nvs * sizeof(SpatialMotion<T>));
            s.coord_e = reinterpret_cast<SpatialMotion<T>*>(pb);
            // Phase C
            unsigned char* pc = overlay;
            s.subtree_force = reinterpret_cast<SpatialForce<T>*>(pc);
            pc += detail::align16(st * sizeof(SpatialForce<T>));
            s.minv_fcrb = reinterpret_cast<SpatialForce<T>*>(pc);
            pc += detail::align16(cs * nvs * sizeof(SpatialForce<T>));
            s.minv_u = reinterpret_cast<SpatialForce<T>*>(pc);
            pc += detail::align16(nvs * sizeof(SpatialForce<T>));
            s.minv_udinv = reinterpret_cast<SpatialForce<T>*>(pc);
            return s;
        }

        template <class T, bool HasMultiDof, bool StageMatrices, class Exec>
        __global__ void aba_derivatives_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, const T* v, const T* tau,
            const T* external_forces, T* a, T* dtau_dq, T* dtau_dv, T* ddq_dq, T* ddq_dv,
            T* ddq_dtau, int subtree_total)
        {
            extern __shared__ __align__(16) unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size) {
                return;
            }
            const int n = model.njoints;
            const int nv = model.nv;
            const std::size_t nv2 = static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv);
            const int fcrb_slots = 2 * workspace.tree_schedule->max_level_width;
            const std::size_t robot_bytes = aba_deriv_shared_bytes_per_robot<T>(n, nv,
                model.multi_dof_d_factor_size, subtree_total, fcrb_slots, StageMatrices);
            unsigned char* robot_smem
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;
            T* s_dq = nullptr;
            T* s_dv = nullptr;
            T* s_minv = nullptr;
            const detail::ScratchArrays<T> shared_scratch
                = carve_aba_deriv_shared<T, StageMatrices>(workspace, robot_smem, n, nv,
                    model.multi_dof_d_factor_size, subtree_total, fcrb_slots, s_dq, s_dv, s_minv);

            T* robot_ddq_dq = ddq_dq + static_cast<std::size_t>(env) * nv2;
            T* robot_ddq_dv = ddq_dv + static_cast<std::size_t>(env) * nv2;
            T* robot_minv_out = ddq_dtau + static_cast<std::size_t>(env) * nv2;
            T* work_dq = StageMatrices ? s_dq : (dtau_dq + static_cast<std::size_t>(env) * nv2);
            T* work_dv = StageMatrices ? s_dv : (dtau_dv + static_cast<std::size_t>(env) * nv2);
            T* work_minv = StageMatrices ? s_minv : robot_minv_out;

            exec.par_for(nv * nv, [&](int idx) {
                work_dq[idx] = T(0);
                work_dv[idx] = T(0);
            });

            detail::KinematicsContext<T, false> kin { model, workspace, q, env };
            kin.scratch = shared_scratch;
            articulus::detail::algorithm_core::compute_transforms(kin, exec);

            detail::DynamicsContext<T, false, false, false, false, true, HasMultiDof, StageMatrices>
                ctx { model, workspace, v, nullptr, env, external_forces, nullptr, tau, a };
            ctx.scratch = shared_scratch;
            detail::attach_contacts(ctx);
            ctx.dtau_dq_output = StageMatrices ? s_dq : dtau_dq;
            ctx.dtau_dv_output = StageMatrices ? s_dv : dtau_dv;

            if (!articulus::detail::algorithm_core::aba_derivatives(
                    ctx, detail::root_acceleration(model, env), StageMatrices ? s_minv : ddq_dtau,
                    exec)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                exec.par_for(nv * nv, [&](int idx) {
                    robot_ddq_dq[idx] = nan;
                    robot_ddq_dv[idx] = nan;
                    robot_minv_out[idx] = nan;
                });
                return;
            }

            // Chain rule in parallel across all nv * nv entries: ddq/dx = -Minv * dtau/dx.
            exec.par_for(nv * nv, [&](int idx) {
                const int row = idx / nv;
                const int col = idx % nv;
                const int row_base = row * nv;
                T sum_q = T(0);
                T sum_v = T(0);
                for (int p = 0; p < nv; ++p) {
                    const T m = work_minv[row_base + p];
                    sum_q += m * work_dq[p * nv + col];
                    sum_v += m * work_dv[p * nv + col];
                }
                robot_ddq_dq[idx] = -sum_q;
                robot_ddq_dv[idx] = -sum_v;
                if constexpr (StageMatrices) {
                    robot_minv_out[idx] = work_minv[idx];
                }
            });
        }

        // With AtRest, v must be zero, gravity is left out and dtau_dv is not written.
        // With WithMass, M = dtau/da is written symmetrically from the same composite
        // inertia.
        template <class T, bool AtRest = false, bool WithMass = false>
        __global__ void rnea_derivatives_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* a, const T* external_forces, T* dtau_dq, T* dtau_dv,
            T* mass_matrix = nullptr)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            // dtau_dq, dtau_dv and (when WithMass) mass_matrix are coordinate-major
            // staging.
            detail::DynamicsContext<T, false, false, false, true> context { model, workspace, v, a,
                env, external_forces, nullptr, nullptr, nullptr };
            detail::attach_contacts(context);
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            context.mass_matrix_output = mass_matrix;
            // Only structurally nonzero (ancestor-descendant) entries are written here;
            // stage_to_robot_major_masked emits 0 for all structurally zero entries
            // without reading staging memory.
            if constexpr (AtRest) {
                articulus::detail::algorithm_core::rnea_derivatives<true>(
                    context, SpatialMotion<T> { });
            } else {
                articulus::detail::algorithm_core::rnea_derivatives<false, WithMass>(
                    context, detail::root_acceleration(model, env));
            }
        }

        // Staged: Minv in coordinate-major staging (detail/staged_matrices.hpp),
        // transposed after.
        template <class T, bool Staged, bool HasMultiDof = true>
        __global__ void inverse_mass_matrix_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* Minv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, Staged, false, HasMultiDof> context {
                model, workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr
            };
            if (!articulus::detail::algorithm_core::inverse_mass_matrix(context, Minv)) {
                context.poison_matrix(Minv);
            }
        }

        // Constraint-embedding Minv
        // (algorithm/detail/core/inverse_mass_matrix_mimic.hpp).
        template <class T, bool Staged>
        __global__ void inverse_mass_matrix_mimic_kernel(
            ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q, T* Minv)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            detail::KinematicsContext<T, true> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, true, false, false, Staged> context { model, workspace,
                nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr };
            if (!articulus::detail::algorithm_core::inverse_mass_matrix_clustered(context, Minv)) {
                context.poison_matrix(Minv);
            }
        }

        template <class T>
        __global__ void aba_derivatives_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace,
            const T* q, const T* v, const T* tau, const T* external_forces, T* a, T* dtau_dq,
            T* dtau_dv, T* ddq_dq, T* ddq_dv, T* ddq_dtau)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size) {
                return;
            }

            // In double this kernel is at the register limit. With its context in local
            // memory (the address of the context's own contact set, below) and without
            // the ScratchArrays copy of the scratch pointers, a 29-DoF robot runs 5-15%
            // faster from 64 robots on and an 18-DoF one up to 8% slower below 4096. In
            // float, and in every other kernel, the context in registers is faster.
            constexpr bool local_context = std::is_same_v<T, double>;
            detail::KinematicsContext<T, false, local_context> kinematics_context { model,
                workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            // All five matrices are coordinate-major staging.
            detail::DynamicsContext<T, false, false, local_context, true> context { model,
                workspace, v, nullptr, env, external_forces, nullptr, tau, a };
            detail::attach_contacts(context);
            if constexpr (local_context) {
                if (context.workspace.has_contacts) {
                    context.contact_set = &context.workspace.contact_set;
                }
            }
            context.dtau_dq_output = dtau_dq;
            context.dtau_dv_output = dtau_dv;
            if (!articulus::detail::algorithm_core::aba_derivatives(
                    context, detail::root_acceleration(model, env), ddq_dtau)) {
                context.poison_matrix(ddq_dtau);
                context.poison_matrix(ddq_dq);
                context.poison_matrix(ddq_dv);
                return;
            }
            negated_sparse_products(context, ddq_dtau, ddq_dq, ddq_dv);
        }

    } // namespace

    namespace
    {

        // Structural-sparsity test for a non-mimic tree: (row, col) is written by
        // rnea_derivatives_backward iff one coordinate is an ancestor of (or on the
        // same body as) the other in coordinate_parent.
        __device__ inline bool tree_entry_nonzero(
            const std::int32_t* coordinate_parent, int nv, std::size_t entry)
        {
            const int row = static_cast<int>(entry / static_cast<std::size_t>(nv));
            const int col = static_cast<int>(entry - static_cast<std::size_t>(row) * nv);
            int p = row > col ? row : col;
            const int lo = row > col ? col : row;
            while (p > lo) {
                p = coordinate_parent[p];
            }
            return p == lo;
        }

        // Same coalesced transpose as detail::stage_to_robot_major_kernel, except
        // structurally zero entries emit 0 directly without reading `src` (warp-uniform
        // check since every thread in the warp shares `entry`).
        template <class T>
        __global__ void stage_to_robot_major_masked_kernel(
            T* dst, const T* src, const std::int32_t* coordinate_parent, int nv, int batch)
        {
            __shared__ T tile[detail::stage_tile][detail::stage_tile + 1];
            const std::size_t entries = static_cast<std::size_t>(nv) * nv;
            const int robot0 = static_cast<int>(blockIdx.x) * detail::stage_tile;
            const int robot = robot0 + static_cast<int>(threadIdx.x);
            const std::size_t entry_stride
                = static_cast<std::size_t>(gridDim.y) * detail::stage_tile;
            for (std::size_t entry0 = static_cast<std::size_t>(blockIdx.y) * detail::stage_tile;
                entry0 < entries; entry0 += entry_stride) {
                for (int row = static_cast<int>(threadIdx.y); row < detail::stage_tile;
                    row += detail::stage_tile_rows) {
                    const std::size_t entry = entry0 + row;
                    if (entry < entries) {
                        const bool nz = tree_entry_nonzero(coordinate_parent, nv, entry);
                        if (robot < batch) {
                            tile[row][threadIdx.x] = nz ? src[entry * batch + robot] : T(0);
                        }
                    }
                }
                __syncthreads();
                const std::size_t entry = entry0 + threadIdx.x;
                for (int row = static_cast<int>(threadIdx.y); row < detail::stage_tile;
                    row += detail::stage_tile_rows) {
                    const int out_robot = robot0 + row;
                    if (out_robot < batch && entry < entries) {
                        dst[static_cast<std::size_t>(out_robot) * entries + entry]
                            = tile[threadIdx.x][row];
                    }
                }
                if (entry0 + entry_stride < entries) {
                    __syncthreads();
                }
            }
        }

        template <class T>
        void stage_to_robot_major_masked(T* dst, const T* src,
            const std::int32_t* coordinate_parent, int nv, int batch, cudaStream_t stream)
        {
            const std::size_t entries = static_cast<std::size_t>(nv) * nv;
            if (entries == 0 || batch == 0) {
                return;
            }
            const std::size_t entry_blocks
                = (entries + detail::stage_tile - 1) / detail::stage_tile;
            const unsigned y_blocks = static_cast<unsigned>(
                entry_blocks < 65535 ? entry_blocks : std::size_t { 65535 });
            const dim3 blocks(
                static_cast<unsigned>((batch + detail::stage_tile - 1) / detail::stage_tile),
                y_blocks);
            stage_to_robot_major_masked_kernel<T>
                <<<blocks, dim3(detail::stage_tile, detail::stage_tile_rows), 0, stream>>>(
                    dst, src, coordinate_parent, nv, batch);
            detail::check(cudaGetLastError(), "masked staged matrix transpose launch");
        }

        struct DeviceCacheInfo
        {
            int l2_bytes { 0 };
            int sm_count { 0 };
            int fp32_to_fp64_ratio { 1 };
        };

        DeviceCacheInfo current_device_cache_info()
        {
            static constexpr int max_cached_devices = 32;
            static std::mutex cache_mutex;
            static DeviceCacheInfo cache[max_cached_devices] { };
            int device = 0;
            detail::check(cudaGetDevice(&device), "cudaGetDevice");
            if (device >= 0 && device < max_cached_devices) {
                std::lock_guard<std::mutex> lock(cache_mutex);
                if (cache[device].sm_count > 0) {
                    return cache[device];
                }
            }
            DeviceCacheInfo info { };
            detail::check(cudaDeviceGetAttribute(&info.l2_bytes, cudaDevAttrL2CacheSize, device),
                "cudaDeviceGetAttribute L2 cache size");
            detail::check(
                cudaDeviceGetAttribute(&info.sm_count, cudaDevAttrMultiProcessorCount, device),
                "cudaDeviceGetAttribute SM count");
            detail::check(cudaDeviceGetAttribute(&info.fp32_to_fp64_ratio,
                              cudaDevAttrSingleToDoublePrecisionPerfRatio, device),
                "cudaDeviceGetAttribute FP32/FP64 ratio");
            if (device >= 0 && device < max_cached_devices) {
                std::lock_guard<std::mutex> lock(cache_mutex);
                cache[device] = info;
            }
            return info;
        }

        // L2-aware chunk size for memory-bandwidth-bound RNEA derivatives. Skips
        // chunking on low-FP64-rate GPUs for double (where FP64 throughput, not L2
        // bandwidth, dominates), triggers only when the full batch exceeds ~1.15x L2,
        // and skips chunking whenever even the minimum SM-saturating chunk would still
        // exceed L2 (avoiding pure multi-launch overhead on smaller-L2 GPUs).
        template <class T> int rnea_deriv_chunk_size(int batch_size, std::size_t bytes_per_robot)
        {
            if (batch_size <= 0 || bytes_per_robot == 0) {
                return batch_size;
            }
            const DeviceCacheInfo info = current_device_cache_info();
            if (info.l2_bytes <= 0 || info.sm_count <= 0) {
                return batch_size;
            }
            if constexpr (std::is_same_v<T, double>) {
                if (info.fp32_to_fp64_ratio > 4) {
                    return batch_size;
                }
            }
            const std::size_t trigger_bytes = (static_cast<std::size_t>(info.l2_bytes) * 115) / 100;
            if (static_cast<std::size_t>(batch_size) * bytes_per_robot <= trigger_bytes) {
                return batch_size;
            }
            const std::size_t target_bytes = (static_cast<std::size_t>(info.l2_bytes) * 110) / 100;
            // At least ~2/3 warp per SM (1024 on 48 SMs), never starving the GPU.
            const int min_chunk
                = std::max(detail::warp_size, detail::round_up_to_warp(info.sm_count * 21));
            const std::size_t l2_fit_robots = target_bytes / bytes_per_robot;
            // If even the minimum SM-saturating chunk does not fit in L2, chunking cannot
            // avoid DRAM spills and only adds launch overhead / wave imbalance.
            if (l2_fit_robots < static_cast<std::size_t>(min_chunk)) {
                return batch_size;
            }
            const int max_chunk = detail::round_up_to_warp(static_cast<int>(
                std::min<std::size_t>(static_cast<std::size_t>(batch_size), l2_fit_robots)));
            if (max_chunk >= batch_size) {
                return batch_size;
            }
            const int chunks = (batch_size + max_chunk - 1) / max_chunk;
            return std::min(
                batch_size, detail::round_up_to_warp((batch_size + chunks - 1) / chunks));
        }

        // Slice a ModelView for robots [offset, offset + chunk) by shifting per-robot
        // parameter pointers; shared (stride == 0) pointers stay unchanged.
        template <class T> ModelView<T> slice_model_view(ModelView<T> view, int offset)
        {
            if (offset == 0) {
                return view;
            }
            const auto off = static_cast<std::size_t>(offset);
            if (view.inertia_stride != 0) {
                view.compact_inertia += off * view.inertia_stride;
            }
            if (view.xtree_stride != 0) {
                view.Xtree += off * view.xtree_stride;
            }
            if (view.tolerance_stride != 0) {
                view.joint_inertia_tolerance += off * view.tolerance_stride;
            }
            if (view.robot_gravity != nullptr) {
                view.robot_gravity += off;
            }
            if (view.armature != nullptr && view.armature_stride != 0) {
                view.armature += off * view.armature_stride;
            }
            if (view.damping != nullptr && view.damping_stride != 0) {
                view.damping += off * view.damping_stride;
            }
            if (view.friction != nullptr && view.friction_stride != 0) {
                view.friction += off * view.friction_stride;
                view.friction_velocity += off * view.friction_stride;
            }
            return view;
        }

        // Slice a BatchWorkspaceView for robots [offset, offset + chunk): scratch
        // arrays are reused from index 0 with stride `chunk` (staying hot in L2), while
        // per-robot contact force inputs shift by `offset`.
        template <class T>
        BatchWorkspaceView<T> slice_workspace_view(
            BatchWorkspaceView<T> view, int offset, int chunk)
        {
            view.batch_size = chunk;
            if (offset != 0 && view.has_contacts && view.contact_forces != nullptr) {
                view.contact_forces
                    += static_cast<std::size_t>(offset) * view.contact_set.force_dimension;
            }
            return view;
        }

        template <class T, class Kernel, class... Args>
        void launch_chunk_kernel(const Batch<T>& batch, int chunk, Kernel kernel,
            int& automatic_threads_cache, cudaStream_t stream, const char* error_message,
            Args&&... args)
        {
            int block_size = batch.launch_config().threads_per_block;
            if (block_size == LaunchConfig::automatic) {
                if (automatic_threads_cache == 0) {
                    automatic_threads_cache = detail::automatic_threads_per_block(kernel, chunk);
                }
                block_size = automatic_threads_cache;
            }
            const int blocks = detail::blocks_for(chunk, block_size);
            kernel<<<blocks, block_size, 0, stream>>>(std::forward<Args>(args)...);
            detail::check(cudaGetLastError(), error_message);
        }

        // Derivatives of the tree layout at the public (q, v, a), projected onto the
        // independent coordinates into
        // articulus::cuda::detail::BatchAccess::dtau_dq_(batch) / dtau_dv_ (and
        // mass_matrix_ when WithMass; dtau_dq_ alone with AtRest).
        template <bool AtRest, bool WithMass = false, class T>
        void rnea_derivatives_mimic(
            const DeviceModel<T>& model, Batch<T>& batch, const T* a, cudaStream_t stream)
        {
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(batch.model_view(), batch.batch_size(), batch.q_data(),
                batch.v_data(), a, tree.q_data(), tree.v_data(), tree.a_data(), stream);
            batch.copy_external_forces_to(tree, stream);
            batch.copy_contacts_to(tree, stream);
            if constexpr (AtRest) {
                rnea_derivatives_at_rest(*model.tree_model(), tree, stream);
            } else {
                rnea_derivatives(*model.tree_model(), tree, WithMass, stream);
            }
            detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                batch.batch_size(), tree.dtau_dq_device(), batch.dtau_dq_device(), stream);
            if constexpr (!AtRest) {
                detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                    batch.batch_size(), tree.dtau_dv_device(), batch.dtau_dv_device(), stream);
                detail::add_mimic_passive_slope(batch.model_view(), batch.batch_size(),
                    batch.v_data(), batch.dtau_dv_device(), stream);
                if constexpr (WithMass) {
                    detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                        batch.batch_size(), tree.mass_matrix_device(), batch.mass_matrix_device(),
                        stream);
                    detail::add_mimic_armature(
                        batch.model_view(), batch.batch_size(), batch.mass_matrix_device(), stream);
                }
            }
        }

    } // namespace

    template <class T>
    void rnea_derivatives(
        const DeviceModel<T>& model, Batch<T>& batch, bool with_mass_matrix, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || model.view().nv == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_derivative_storage(batch);
        if (with_mass_matrix) {
            articulus::cuda::detail::BatchAccess::ensure_mass_matrix_storage(batch);
        }
        if (model.has_mimic()) {
            if (with_mass_matrix) {
                rnea_derivatives_mimic<false, true>(model, batch, batch.a_data(), stream);
            } else {
                rnea_derivatives_mimic<false, false>(model, batch, batch.a_data(), stream);
            }
            const bool keep_minv = articulus::cuda::detail::BatchAccess::minv_valid_(batch);
            const bool keep_aba
                = articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch);
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
            articulus::cuda::detail::BatchAccess::minv_valid_(batch) = keep_minv;
            articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch) = keep_aba;
            articulus::cuda::detail::BatchAccess::mark_rnea_derivatives(batch);
            if (with_mass_matrix) {
                articulus::cuda::detail::BatchAccess::mark_mass_matrix(batch);
            }
            return;
        }
        const ModelView<T> full_model = batch.model_view();
        const BatchWorkspaceView<T> full_ws = batch.workspace_view();
        const int total = batch.batch_size();
        const T* ext_base = articulus::cuda::detail::BatchAccess::external_forces_device(batch);

        const std::size_t smem_per_robot
            = rnea_deriv_shared_bytes_per_robot<T, false>(full_model.njoints, full_model.nv);
        const auto tuning = detail::regime_tuning(detail::RegimeOp::rnea_derivatives,
            std::is_same_v<T, double>, full_model.njoints, false,
            full_model.multi_dof_d_factor_size > 0);
        const auto rnea_warp = with_mass_matrix
            ? rnea_derivatives_multi_regime_kernel<T, false, true, detail::WarpExec>
            : rnea_derivatives_multi_regime_kernel<T, false, false, detail::WarpExec>;
        const auto rnea_block = with_mass_matrix
            ? rnea_derivatives_multi_regime_kernel<T, false, true, detail::BlockExec>
            : rnea_derivatives_multi_regime_kernel<T, false, false, detail::BlockExec>;
        const detail::LaunchRegime regime = full_ws.has_contacts
            ? detail::LaunchRegime::ThreadPerItem
            : detail::select_regime_adaptive(batch.launch_config(), total, full_model.njoints,
                  smem_per_robot, detail::RegimeOp::rnea_derivatives, std::is_same_v<T, double>,
                  rnea_warp, rnea_block,
                  with_mass_matrix ? rnea_derivatives_kernel<T, false, true>
                                   : rnea_derivatives_kernel<T, false, false>,
                  false, tuning.mult, tuning.block_threads);

        if (regime == detail::LaunchRegime::WarpPerItem) {
            T* dq_out = articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get();
            T* dv_out = articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get();
            T* m_out = with_mass_matrix ? batch.mass_matrix_device() : static_cast<T*>(nullptr);
            if (with_mass_matrix) {
                detail::launch_warp_per_item(total, smem_per_robot,
                    rnea_derivatives_multi_regime_kernel<T, false, true, detail::WarpExec>, stream,
                    "RNEA derivatives with mass warp kernel launch", full_model, full_ws,
                    batch.q_data(), batch.v_data(), batch.a_data(), ext_base, dq_out, dv_out,
                    m_out);
            } else {
                detail::launch_warp_per_item(total, smem_per_robot,
                    rnea_derivatives_multi_regime_kernel<T, false, false, detail::WarpExec>, stream,
                    "RNEA derivatives warp kernel launch", full_model, full_ws, batch.q_data(),
                    batch.v_data(), batch.a_data(), ext_base, dq_out, dv_out, m_out);
            }
        } else if (regime == detail::LaunchRegime::BlockPerItem) {
            T* dq_out = articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get();
            T* dv_out = articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get();
            T* m_out = with_mass_matrix ? batch.mass_matrix_device() : static_cast<T*>(nullptr);
            if (with_mass_matrix) {
                detail::launch_block_per_item(total, detail::effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                    rnea_derivatives_multi_regime_kernel<T, false, true, detail::BlockExec>, stream,
                    "RNEA derivatives with mass block kernel launch", full_model, full_ws,
                    batch.q_data(), batch.v_data(), batch.a_data(), ext_base, dq_out, dv_out,
                    m_out);
            } else {
                detail::launch_block_per_item(total, detail::effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                    rnea_derivatives_multi_regime_kernel<T, false, false, detail::BlockExec>,
                    stream, "RNEA derivatives block kernel launch", full_model, full_ws,
                    batch.q_data(), batch.v_data(), batch.a_data(), ext_base, dq_out, dv_out,
                    m_out);
            }
        } else {
            T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
            const std::size_t nq = static_cast<std::size_t>(full_model.nq);
            const std::size_t nv = static_cast<std::size_t>(full_model.nv);
            const std::size_t nb = static_cast<std::size_t>(full_model.njoints);
            const std::size_t nv2 = nv * nv;
            const std::size_t num_matrices = with_mass_matrix ? 3 : 2;
            const std::size_t bytes_per_robot
                = (132 * nb + 24 * nv + num_matrices * nv2) * sizeof(T);
            const int chunk_cap = rnea_deriv_chunk_size<T>(total, bytes_per_robot);

            for (int offset = 0; offset < total; offset += chunk_cap) {
                const int chunk = std::min(chunk_cap, total - offset);
                const auto off = static_cast<std::size_t>(offset);
                const auto csz = static_cast<std::size_t>(chunk);
                const bool all_in_stage = csz * num_matrices <= static_cast<std::size_t>(total);
                T* stage_dq = stage;
                T* stage_dv = all_in_stage
                    ? (stage + csz * nv2)
                    : (articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get() + off * nv2);
                T* stage_m = !with_mass_matrix
                    ? static_cast<T*>(nullptr)
                    : (all_in_stage ? (stage + 2 * csz * nv2)
                                    : (articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get()
                                          + off * nv2));
                const T* ext = ext_base != nullptr ? (ext_base + off * nb * 6) : nullptr;
                if (with_mass_matrix) {
                    launch_chunk_kernel(batch, chunk, rnea_derivatives_kernel<T, false, true>,
                        articulus::cuda::detail::BatchAccess::
                            automatic_rnea_derivatives_mass_threads_(batch),
                        stream, "RNEA derivatives with mass kernel launch",
                        slice_model_view(full_model, offset),
                        slice_workspace_view(full_ws, offset, chunk), batch.q_data() + off * nq,
                        batch.v_data() + off * nv, batch.a_data() + off * nv, ext, stage_dq,
                        stage_dv, stage_m);
                    stage_to_robot_major_masked(batch.mass_matrix_device() + off * nv2, stage_m,
                        full_model.coordinate_parent, full_model.nv, chunk, stream);
                } else {
                    launch_chunk_kernel(batch, chunk, rnea_derivatives_kernel<T, false, false>,
                        articulus::cuda::detail::BatchAccess::automatic_rnea_derivatives_threads_(
                            batch),
                        stream, "RNEA derivatives kernel launch",
                        slice_model_view(full_model, offset),
                        slice_workspace_view(full_ws, offset, chunk), batch.q_data() + off * nq,
                        batch.v_data() + off * nv, batch.a_data() + off * nv, ext, stage_dq,
                        stage_dv, static_cast<T*>(nullptr));
                }
                stage_to_robot_major_masked(
                    articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get() + off * nv2,
                    stage_dv, full_model.coordinate_parent, full_model.nv, chunk, stream);
                stage_to_robot_major_masked(
                    articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get() + off * nv2,
                    stage_dq, full_model.coordinate_parent, full_model.nv, chunk, stream);
            }
        }
        const bool keep_minv = articulus::cuda::detail::BatchAccess::minv_valid_(batch);
        const bool keep_aba = articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        // Independent output buffers: the other derivative results stay valid.
        articulus::cuda::detail::BatchAccess::minv_valid_(batch) = keep_minv;
        articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch) = keep_aba;
        articulus::cuda::detail::BatchAccess::mark_rnea_derivatives(batch);
        if (with_mass_matrix) {
            articulus::cuda::detail::BatchAccess::mark_mass_matrix(batch);
        }
    }

    template <class T>
    void rnea_derivatives(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        rnea_derivatives(model, batch, false, stream);
    }

    template <class T>
    void rnea_derivatives_at_rest(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || model.view().nv == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_derivative_storage(batch);
        if (model.has_mimic()) {
            rnea_derivatives_mimic<true>(model, batch, batch.a_data(), stream);
        } else {
            const ModelView<T> full_model = batch.model_view();
            const BatchWorkspaceView<T> full_ws = batch.workspace_view();
            const int total = batch.batch_size();
            const T* ext_base = articulus::cuda::detail::BatchAccess::external_forces_device(batch);
            const std::size_t smem_per_robot
                = rnea_deriv_shared_bytes_per_robot<T, true>(full_model.njoints, full_model.nv);
            const auto tuning = detail::regime_tuning(detail::RegimeOp::rnea_derivatives,
                std::is_same_v<T, double>, full_model.njoints, false,
                full_model.multi_dof_d_factor_size > 0);
            const detail::LaunchRegime regime = full_ws.has_contacts
                ? detail::LaunchRegime::ThreadPerItem
                : detail::select_regime_adaptive(batch.launch_config(), total, full_model.njoints,
                      smem_per_robot, detail::RegimeOp::rnea_derivatives,
                      std::is_same_v<T, double>,
                      rnea_derivatives_multi_regime_kernel<T, true, false, detail::WarpExec>,
                      rnea_derivatives_multi_regime_kernel<T, true, false, detail::BlockExec>,
                      rnea_derivatives_kernel<T, true, false>, false, tuning.mult,
                      tuning.block_threads);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(total, smem_per_robot,
                    rnea_derivatives_multi_regime_kernel<T, true, false, detail::WarpExec>, stream,
                    "RNEA derivatives at rest warp kernel launch", full_model, full_ws,
                    batch.q_data(), batch.v_data(), batch.a_data(), ext_base,
                    articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get(),
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr));
            } else if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(total, detail::effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                    rnea_derivatives_multi_regime_kernel<T, true, false, detail::BlockExec>, stream,
                    "RNEA derivatives at rest block kernel launch", full_model, full_ws,
                    batch.q_data(), batch.v_data(), batch.a_data(), ext_base,
                    articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get(),
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr));
            } else {
                T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
                const std::size_t nq = static_cast<std::size_t>(full_model.nq);
                const std::size_t nv = static_cast<std::size_t>(full_model.nv);
                const std::size_t nb = static_cast<std::size_t>(full_model.njoints);
                const std::size_t nv2 = nv * nv;
                const std::size_t bytes_per_robot = (84 * nb + 12 * nv + nv2) * sizeof(T);
                const int chunk_cap = rnea_deriv_chunk_size<T>(total, bytes_per_robot);
                for (int offset = 0; offset < total; offset += chunk_cap) {
                    const int chunk = std::min(chunk_cap, total - offset);
                    const auto off = static_cast<std::size_t>(offset);
                    const T* ext = ext_base != nullptr ? (ext_base + off * nb * 6) : nullptr;
                    launch_chunk_kernel(batch, chunk, rnea_derivatives_kernel<T, true>,
                        articulus::cuda::detail::BatchAccess::
                            automatic_rnea_derivatives_at_rest_threads_(batch),
                        stream, "RNEA derivatives at rest kernel launch",
                        slice_model_view(full_model, offset),
                        slice_workspace_view(full_ws, offset, chunk), batch.q_data() + off * nq,
                        batch.v_data() + off * nv, batch.a_data() + off * nv, ext, stage,
                        articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get(),
                        static_cast<T*>(nullptr));
                    stage_to_robot_major_masked(
                        articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get() + off * nv2,
                        stage, full_model.coordinate_parent, full_model.nv, chunk, stream);
                }
            }
        }
        // Not the derivatives of the batch's state: nothing is marked valid.
        const bool keep_minv = articulus::cuda::detail::BatchAccess::minv_valid_(batch);
        const bool keep_aba = articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::minv_valid_(batch) = keep_minv;
        articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch) = keep_aba;
    }

    template <class T>
    void inverse_mass_matrix(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#else
        (void)model;
#endif
        if (batch.batch_size() == 0 || model.view().nv == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_minv_storage(batch);
        const bool mimic = batch.model_view().nmimic > 0;
        if (mimic) {
            articulus::cuda::detail::BatchAccess::ensure_mimic_cluster_storage(batch);
        }
        const bool multi_dof = batch.model_view().multi_dof_d_factor_size > 0;
        const ModelView<T> mv = batch.model_view();
        const int subtree_total = model.subtree_column_total();
        const int fcrb_slots = 2 * model.tree_schedule_max_level_width();
        const std::size_t smem_per_robot = minv_shared_bytes_per_robot<T>(
            mv.njoints, mv.nv, mv.multi_dof_d_factor_size, subtree_total, fcrb_slots);
        const auto tuning = detail::regime_tuning(detail::RegimeOp::minv,
            std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
        const auto minv_warp = multi_dof
            ? inverse_mass_matrix_multi_regime_kernel<T, true, detail::WarpExec>
            : inverse_mass_matrix_multi_regime_kernel<T, false, detail::WarpExec>;
        const auto minv_block = multi_dof
            ? inverse_mass_matrix_multi_regime_kernel<T, true, detail::BlockExec>
            : inverse_mass_matrix_multi_regime_kernel<T, false, detail::BlockExec>;
        const auto minv_thread = multi_dof
            ? inverse_mass_matrix_kernel<T, true, true>
            : inverse_mass_matrix_kernel<T, true, false>;
        const detail::LaunchRegime regime = mimic
            ? detail::LaunchRegime::ThreadPerItem
            : detail::select_regime_adaptive(batch.launch_config(), batch.batch_size(), mv.njoints,
                  smem_per_robot, detail::RegimeOp::minv, std::is_same_v<T, double>, minv_warp,
                  minv_block, minv_thread, false, tuning.mult, tuning.block_threads);

        if (regime == detail::LaunchRegime::WarpPerItem) {
            const auto kernel = multi_dof
                ? inverse_mass_matrix_multi_regime_kernel<T, true, detail::WarpExec>
                : inverse_mass_matrix_multi_regime_kernel<T, false, detail::WarpExec>;
            detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                "Minv warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get(), subtree_total);
        } else if (regime == detail::LaunchRegime::BlockPerItem) {
            const auto kernel = multi_dof
                ? inverse_mass_matrix_multi_regime_kernel<T, true, detail::BlockExec>
                : inverse_mass_matrix_multi_regime_kernel<T, false, detail::BlockExec>;
            detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                kernel, stream, "Minv block kernel launch", mv, batch.workspace_view(),
                batch.q_data(), articulus::cuda::detail::BatchAccess::minv_(batch).get(),
                subtree_total);
        } else if (detail::stage_matrices(batch)) {
            T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
            const auto kernel = mimic ? inverse_mass_matrix_mimic_kernel<T, true>
                                      : (multi_dof ? inverse_mass_matrix_kernel<T, true, true>
                                                   : inverse_mass_matrix_kernel<T, true, false>);
            detail::launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_inverse_mass_matrix_threads_(batch),
                stream, "Minv kernel launch", mv, batch.workspace_view(), batch.q_data(), stage);
            detail::stage_to_robot_major(
                batch, articulus::cuda::detail::BatchAccess::minv_(batch).get(), stage, stream);
        } else {
            const auto kernel = mimic ? inverse_mass_matrix_mimic_kernel<T, false>
                                      : (multi_dof ? inverse_mass_matrix_kernel<T, false, true>
                                                   : inverse_mass_matrix_kernel<T, false, false>);
            detail::launch_kernel(batch, kernel,
                articulus::cuda::detail::BatchAccess::automatic_inverse_mass_matrix_threads_(batch),
                stream, "Minv kernel launch", mv, batch.workspace_view(), batch.q_data(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get());
        }
        const bool keep_rnea = articulus::cuda::detail::BatchAccess::rnea_derivatives_valid_(batch);
        const bool keep_aba = articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch);
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::rnea_derivatives_valid_(batch) = keep_rnea;
        articulus::cuda::detail::BatchAccess::aba_derivatives_valid_(batch) = keep_aba;
        articulus::cuda::detail::BatchAccess::mark_inverse_mass_matrix(batch);
    }

    template <class T>
    void aba_derivatives(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0 || model.view().nv == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_derivative_storage(batch);
        if (model.has_mimic()) {
            // Cluster ABA and Minv, tree RNEA derivatives projected onto the
            // independent coordinates, and da/dx = -Minv dtau/dx.
            aba(model, batch, stream);
            inverse_mass_matrix(model, batch, stream);
            rnea_derivatives_mimic<false>(model, batch, batch.a_data(), stream);
            detail::mimic_chain_rule(batch.model_view().nv, batch.batch_size(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get(),
                articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dv_(batch).get(), stream);
            articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
            articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
            articulus::cuda::detail::BatchAccess::mark_aba_derivatives(batch);
            articulus::cuda::detail::BatchAccess::mark_inverse_mass_matrix(batch);
            return;
        }
        const ModelView<T> mv = batch.model_view();
        const BatchWorkspaceView<T> ws = batch.workspace_view();
        const int subtree_total = model.subtree_column_total();
        const int fcrb_slots = 2 * model.tree_schedule_max_level_width();
        const bool multi_dof = mv.multi_dof_d_factor_size > 0;
        const std::size_t smem_staged = aba_deriv_shared_bytes_per_robot<T>(
            mv.njoints, mv.nv, mv.multi_dof_d_factor_size, subtree_total, fcrb_slots, true);
        const bool stage_mats = smem_staged <= detail::device_exec_info().default_smem_per_block;
        const std::size_t smem_per_robot = stage_mats
            ? smem_staged
            : aba_deriv_shared_bytes_per_robot<T>(
                  mv.njoints, mv.nv, mv.multi_dof_d_factor_size, subtree_total, fcrb_slots, false);
        const auto tuning = detail::regime_tuning(detail::RegimeOp::aba_derivatives,
            std::is_same_v<T, double>, mv.njoints, false, mv.multi_dof_d_factor_size > 0);
        const auto aba_deriv_warp = multi_dof
            ? (stage_mats ? aba_derivatives_multi_regime_kernel<T, true, true, detail::WarpExec>
                          : aba_derivatives_multi_regime_kernel<T, true, false, detail::WarpExec>)
            : (stage_mats ? aba_derivatives_multi_regime_kernel<T, false, true, detail::WarpExec>
                          : aba_derivatives_multi_regime_kernel<T, false, false, detail::WarpExec>);
        const auto aba_deriv_block = multi_dof
            ? (stage_mats ? aba_derivatives_multi_regime_kernel<T, true, true, detail::BlockExec>
                          : aba_derivatives_multi_regime_kernel<T, true, false, detail::BlockExec>)
            : (stage_mats
                      ? aba_derivatives_multi_regime_kernel<T, false, true, detail::BlockExec>
                      : aba_derivatives_multi_regime_kernel<T, false, false, detail::BlockExec>);
        const detail::LaunchRegime regime = ws.has_contacts
            ? detail::LaunchRegime::ThreadPerItem
            : detail::select_regime_adaptive(batch.launch_config(), batch.batch_size(), mv.njoints,
                  smem_per_robot, detail::RegimeOp::aba_derivatives, std::is_same_v<T, double>,
                  aba_deriv_warp, aba_deriv_block, aba_derivatives_kernel<T>, false, tuning.mult,
                  tuning.block_threads);

        if (regime == detail::LaunchRegime::WarpPerItem) {
            const auto kernel = multi_dof
                ? (stage_mats ? aba_derivatives_multi_regime_kernel<T, true, true, detail::WarpExec>
                              : aba_derivatives_multi_regime_kernel<T, true, false,
                                    detail::WarpExec>)
                : (stage_mats
                          ? aba_derivatives_multi_regime_kernel<T, false, true, detail::WarpExec>
                          : aba_derivatives_multi_regime_kernel<T, false, false, detail::WarpExec>);
            detail::launch_warp_per_item(batch.batch_size(), smem_per_robot, kernel, stream,
                "ABA derivatives warp kernel launch", mv, ws, batch.q_data(), batch.v_data(),
                batch.tau_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.a_data(),
                articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get(), subtree_total);
        } else if (regime == detail::LaunchRegime::BlockPerItem) {
            const auto kernel = multi_dof
                ? (stage_mats
                          ? aba_derivatives_multi_regime_kernel<T, true, true, detail::BlockExec>
                          : aba_derivatives_multi_regime_kernel<T, true, false, detail::BlockExec>)
                : (stage_mats
                          ? aba_derivatives_multi_regime_kernel<T, false, true, detail::BlockExec>
                          : aba_derivatives_multi_regime_kernel<T, false, false,
                                detail::BlockExec>);
            detail::launch_block_per_item(batch.batch_size(), detail::effective_block_threads(batch.launch_config(), tuning.block_threads), smem_per_robot,
                kernel, stream, "ABA derivatives block kernel launch", mv, ws, batch.q_data(),
                batch.v_data(), batch.tau_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.a_data(),
                articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get(), subtree_total);
        } else {
            // dtau/dq and dtau/dv are scratch here (overwriting any RNEA result): they
            // stay staged in their own buffers. The outputs are staged one buffer along
            // (da/dq in ddq_dv_, da/dv in minv_, da/dtau in the stage), each then
            // transposed into the buffer its predecessor freed.
            T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
            detail::launch_kernel(batch, aba_derivatives_kernel<T>,
                articulus::cuda::detail::BatchAccess::automatic_aba_derivatives_threads_(batch),
                stream, "ABA derivatives kernel launch", mv, ws, batch.q_data(), batch.v_data(),
                batch.tau_data(),
                articulus::cuda::detail::BatchAccess::external_forces_device(batch), batch.a_data(),
                articulus::cuda::detail::BatchAccess::dtau_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::dtau_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get(), stage);
            detail::stage_to_robot_major(batch,
                articulus::cuda::detail::BatchAccess::ddq_dq_(batch).get(),
                articulus::cuda::detail::BatchAccess::ddq_dv_(batch).get(), stream);
            detail::stage_to_robot_major(batch,
                articulus::cuda::detail::BatchAccess::ddq_dv_(batch).get(),
                articulus::cuda::detail::BatchAccess::minv_(batch).get(), stream);
            detail::stage_to_robot_major(
                batch, articulus::cuda::detail::BatchAccess::minv_(batch).get(), stage, stream);
        }
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        articulus::cuda::detail::BatchAccess::mark_generalized_accelerations(batch);
        articulus::cuda::detail::BatchAccess::mark_aba_derivatives(batch);
        articulus::cuda::detail::BatchAccess::mark_inverse_mass_matrix(batch);
    }

    template void rnea_derivatives<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void rnea_derivatives<float>(
        const DeviceModel<float>&, Batch<float>&, bool, cudaStream_t);
    template void rnea_derivatives<double>(
        const DeviceModel<double>&, Batch<double>&, bool, cudaStream_t);
    template void rnea_derivatives_at_rest<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void rnea_derivatives_at_rest<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void inverse_mass_matrix<float>(
        const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void inverse_mass_matrix<double>(
        const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void aba_derivatives<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void aba_derivatives<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);

} // namespace articulus::cuda
