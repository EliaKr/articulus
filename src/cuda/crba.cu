#include <articulus/algorithm/cuda/crba.hpp>

#include <articulus/algorithm/detail/core/crba.hpp>

#include "detail/dynamics_context.hpp"
#include "detail/exec_policy.hpp"
#include "detail/kinematics_context.hpp"
#include "detail/launch.hpp"
#include "detail/mimic_tree.hpp"
#include "detail/staged_matrices.hpp"

namespace articulus::cuda
{
    namespace
    {

        template <class T>
        __host__ __device__ std::size_t crba_shared_bytes_per_robot(int n, int nv)
        {
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            return 2 * detail::align16(nb * sizeof(SpatialTransform<T>))
                + detail::align16(nvs * sizeof(SpatialMotion<T>))
                + detail::align16(nb * sizeof(SpatialInertia<T>));
        }

        template <class T, class Exec>
        __global__ void crba_multi_regime_kernel(ModelView<T> model,
            BatchWorkspaceView<T> workspace, const T* q, T* M, const int* only_if)
        {
            extern __shared__ unsigned char smem[];
            const Exec exec;
            const int env = exec.env_index();
            if (env >= workspace.batch_size || (only_if != nullptr && *only_if == 0)) {
                return;
            }

            const int n = model.njoints;
            const int nv = model.nv;
            const std::size_t nb = static_cast<std::size_t>(n);
            const std::size_t nvs = static_cast<std::size_t>(nv);
            const std::size_t robot_bytes = crba_shared_bytes_per_robot<T>(n, nv);
            unsigned char* cursor
                = smem + static_cast<std::size_t>(exec.robot_in_block()) * robot_bytes;

            auto* xup = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            auto* world = reinterpret_cast<SpatialTransform<T>*>(cursor);
            cursor += detail::align16(nb * sizeof(SpatialTransform<T>));
            auto* world_subspace = reinterpret_cast<SpatialMotion<T>*>(cursor);
            cursor += detail::align16(nvs * sizeof(SpatialMotion<T>));
            auto* composite = reinterpret_cast<SpatialInertia<T>*>(cursor);

            // Stage 1: zero robot-major M[env] and compute joint transforms in parallel.
            T* robot_M = M + static_cast<std::size_t>(env) * nvs * nvs;
            exec.par_for(nv * nv, [&](int idx) { robot_M[idx] = T(0); });
            exec.par_for(n, [&](int body) {
                xup[body] = detail::joint_transform<false>(model, q, env, body);
            });
            exec.sync();

            // Stage 2: shifted world-frame transforms along tree levels.
            if (n == 0) {
                return;
            }
            if (exec.is_leader()) {
                Vec3<T> origin { };
                if (n > 1) {
                    if (model.joint_nv[1] > 0) {
                        origin = xup[1].r;
                    } else {
                        world[0] = xup[0];
                        for (int body = 1; body < n; ++body) {
                            world[body]
                                = SpatialTransform<T>::compose(xup[body], world[model.parent[body]]);
                            if (model.joint_nv[body] > 0) {
                                origin = world[body].r;
                                break;
                            }
                        }
                    }
                }
                const auto& root = xup[0];
                world[0] = { root.E, root.r - origin };
            }
            exec.sync();

            const int levels = model.schedule_num_levels;
            for (int level = 1; level < levels; ++level) {
                const int begin = model.schedule_level_offsets[level];
                const int end = model.schedule_level_offsets[level + 1];
                for (int idx = begin + exec.lane; idx < end; idx += exec.stride()) {
                    const int body = model.schedule_level_nodes[idx];
                    const int parent = model.parent[body];
                    world[body] = SpatialTransform<T>::compose(xup[body], world[parent]);
                }
                exec.sync();
            }

            // Stage 3: world-frame subspaces + origin-referenced world inertias in parallel.
            detail::DynamicsContext<T, false> ctx { model, workspace, nullptr, nullptr, env,
                nullptr, nullptr, nullptr, nullptr };
            exec.par_for(n, [&](int body) {
                const auto& w = world[body];
                const int dim = model.joint_nv[body];
                const int vi = model.v_index[body];
                for (int col = 0; col < dim; ++col) {
                    world_subspace[vi + col]
                        = w.apply_motion_to_parent(model.joint_subspaces[body * 6 + col]);
                }
                const SpatialInertia<T> in_world = ctx.inertia(body).transform_to_parent(w);
                composite[body] = SpatialInertia<T> { in_world.mass,
                    in_world.center * in_world.mass, in_world.inertia_origin() };
            });
            exec.sync();

            // Stage 4: conflict-free leaves-to-root composite inertia sum (13 adds/body).
            exec.dag_bwd_colored(
                model, [](int) { },
                [&](int body) {
                    const int parent = model.parent[body];
                    if (parent >= 0) {
                        auto& target = composite[parent];
                        const auto& source = composite[body];
                        target.mass += source.mass;
                        target.center += source.center;
                        for (int i = 0; i < 9; ++i) {
                            target.inertia_com.v[i] += source.inertia_com.v[i];
                        }
                    }
                });

            // Stage 5: fill all structurally nonzero M[i, j] entries in parallel across bodies.
            exec.par_for(n, [&](int body) {
                const int dim = model.joint_nv[body];
                if (dim == 0) {
                    return;
                }
                const int vi = model.v_index[body];
                const auto& c = composite[body];
                const int col_begin = model.ancestor_column_offset[body];
                const int col_end = model.ancestor_column_offset[body + 1];
                for (int row = 0; row < dim; ++row) {
                    const int rc = vi + row;
                    const SpatialMotion<T>& s = world_subspace[rc];
                    const Vec3<T> force = s.linear * c.mass - c.center.cross(s.angular);
                    const Vec3<T> torque = c.inertia_com * s.angular + c.center.cross(s.linear);
                    const int row_end = col_end - dim + row + 1;
                    for (int index = col_begin; index < row_end; ++index) {
                        const int gc = model.ancestor_columns[index];
                        const SpatialMotion<T>& t = world_subspace[gc];
                        const T value = t.angular.dot(torque) + t.linear.dot(force);
                        robot_M[static_cast<std::size_t>(rc) * nvs + gc] = value;
                        if (gc != rc) {
                            robot_M[static_cast<std::size_t>(gc) * nvs + rc] = value;
                        }
                    }
                }
            });

            // Stage 6: armature on diagonal (if present).
            if (model.armature != nullptr) {
                exec.sync();
                exec.par_for(nv, [&](int k) {
                    robot_M[static_cast<std::size_t>(k) * nvs + k]
                        += model.joint_armature(k, env);
                });
            }
        }

        // Staged: M in coordinate-major staging (detail/staged_matrices.hpp),
        // transposed after.
        template <class T, bool Staged>
        __global__ void crba_kernel(ModelView<T> model, BatchWorkspaceView<T> workspace, const T* q,
            T* M, const int* only_if)
        {
            const int env = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (env >= workspace.batch_size || (only_if != nullptr && *only_if == 0)) {
                return;
            }

            detail::KinematicsContext<T, false> kinematics_context { model, workspace, q, env };
            articulus::detail::algorithm_core::compute_transforms(kinematics_context);

            detail::DynamicsContext<T, false, false, false, Staged> dynamics_context { model,
                workspace, nullptr, nullptr, env, nullptr, nullptr, nullptr, nullptr };
            // Same ancestor-walk-with-compact-composite-inertia entry point
            // as SIMD (see algorithm/simd/crba.hpp): one thread per robot
            // here plays the same role as one packed lane there, so the same
            // "already batched across robots, keep the per-body force columns
            // local instead of adding a second per-body force matrix" choice
            // applies. crba() (the original dense-SpatialMatrix6 ancestor
            // walk) and crba_subtree() (the scalar CPU backend's choice) are
            // still available for comparison; see docs/benchmarks/results/dynamics.md.
            articulus::detail::algorithm_core::crba_rigid(dynamics_context, M);
        }

    } // namespace

    template <class T> void crba(const DeviceModel<T>& model, Batch<T>& batch, cudaStream_t stream)
    {
        crba_if(model, batch, static_cast<const int*>(nullptr), stream);
    }

    template <class T>
    void crba_if(
        const DeviceModel<T>& model, Batch<T>& batch, const int* only_if, cudaStream_t stream)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        batch.validate_model(model);
#endif
        if (batch.batch_size() == 0) {
            return;
        }
        articulus::cuda::detail::BatchAccess::ensure_mass_matrix_storage(batch);
        if (model.has_mimic()) {
            // CRBA of the tree layout, projected onto the independent coordinates (the
            // expansion and the projection are cheap and run either way).
            Batch<T>& tree = batch.mimic_tree_batch();
            detail::expand_mimic_state(batch.model_view(), batch.batch_size(), batch.q_data(),
                static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), tree.q_data(),
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), stream);
            crba_if(*model.tree_model(), tree, only_if, stream);
            detail::project_mimic_matrix(batch.model_view(), model.mimic_layout(),
                batch.batch_size(), tree.mass_matrix_device(), batch.mass_matrix_device(), stream,
                only_if);
            detail::add_mimic_armature(batch.model_view(), batch.batch_size(),
                batch.mass_matrix_device(), stream, only_if);
        } else {
            const ModelView<T> mv = batch.model_view();
            const std::size_t smem_per_robot = crba_shared_bytes_per_robot<T>(mv.njoints, mv.nv);
            const int mult = std::is_same_v<T, double> ? (mv.njoints <= 16 ? 6 : 20)
                                                       : (mv.njoints <= 12 ? 24 : 80);
            const detail::LaunchRegime regime = detail::select_regime(
                batch.batch_size(), mv.njoints, mv.schedule_max_level_width, smem_per_robot, mult);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), smem_per_robot,
                    crba_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "CRBA warp kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.mass_matrix_device(), only_if);
            } else if (regime == detail::LaunchRegime::BlockPerItem) {
                const int threads = mv.njoints > 64 ? 128 : 64;
                detail::launch_block_per_item(batch.batch_size(), threads, smem_per_robot,
                    crba_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "CRBA block kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.mass_matrix_device(), only_if);
            } else if (only_if != nullptr || !detail::stage_matrices(batch)) {
                // In place: a conditional launch may skip the kernel, and a transpose would
                // then overwrite M with a stale stage.
                detail::launch_kernel(batch, crba_kernel<T, false>,
                    articulus::cuda::detail::BatchAccess::automatic_crba_threads_(batch), stream,
                    "CRBA kernel launch", mv, batch.workspace_view(), batch.q_data(),
                    batch.mass_matrix_device(), only_if);
            } else {
                T* stage = articulus::cuda::detail::BatchAccess::ensure_matrix_stage(batch);
                detail::launch_kernel(batch, crba_kernel<T, true>,
                    articulus::cuda::detail::BatchAccess::automatic_crba_staged_threads_(batch),
                    stream, "CRBA kernel launch", mv, batch.workspace_view(), batch.q_data(), stage,
                    only_if);
                detail::stage_to_robot_major(batch, batch.mass_matrix_device(), stage, stream);
            }
        }
        articulus::cuda::detail::BatchAccess::invalidate_computed_state(batch);
        if (only_if == nullptr) {
            articulus::cuda::detail::BatchAccess::mark_mass_matrix(batch);
        }
    }

    template void crba<float>(const DeviceModel<float>&, Batch<float>&, cudaStream_t);
    template void crba<double>(const DeviceModel<double>&, Batch<double>&, cudaStream_t);
    template void crba_if<float>(
        const DeviceModel<float>&, Batch<float>&, const int*, cudaStream_t);
    template void crba_if<double>(
        const DeviceModel<double>&, Batch<double>&, const int*, cudaStream_t);

} // namespace articulus::cuda
