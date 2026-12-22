#include <articulus/algorithm/detail/tree_schedule.hpp>
#include <articulus/batch/cuda/batch.hpp>

#include "detail/launch.hpp"

#include <atomic>
#include <limits>

namespace articulus::cuda
{

    namespace detail
    {
        namespace
        {

            template <class T>
            __global__ void scatter_robot_words_kernel(
                T* dst, const T* src, const int* robots, int count, int words)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                T* robot_dst = dst + static_cast<std::size_t>(robots[i]) * words;
                const T* robot_src = src + static_cast<std::size_t>(i) * words;
                for (int word = 0; word < words; ++word) {
                    robot_dst[word] = robot_src[word];
                }
            }

            template <class T>
            __global__ void scatter_robot_rows_kernel(
                T* dst, const T* src, const int* robots, int count, int words, int batch_size)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                T* robot_dst = dst + static_cast<std::size_t>(robot) * words;
                const T* robot_src = src + static_cast<std::size_t>(i) * words;
                for (int word = 0; word < words; ++word) {
                    robot_dst[word] = robot_src[word];
                }
            }

            // Compute ABA positivity floors for one robot from its current compact inertias
            // and Xtree placements (either shared stride=0 or per-robot stride=bodies).
            template <class T>
            __device__ void compute_robot_tolerances(T* floor, const CompactInertia<T>* inertias,
                std::size_t inertia_stride, const SpatialTransform<T>* xtrees,
                std::size_t xtree_stride, int robot, int bodies, const T* geometry, T scale)
            {
                constexpr int words = Model<T>::joint_inertia_tolerance_geometry_words;
                const CompactInertia<T>* robot_in
                    = inertias + static_cast<std::size_t>(robot) * inertia_stride;
                const SpatialTransform<T>* robot_xt
                    = xtrees + static_cast<std::size_t>(robot) * xtree_stride;
                constexpr int kFastMaxBodies = 128;
                if (bodies <= kFastMaxBodies) {
                    T A[kFastMaxBodies];
                    T G[kFastMaxBodies];
                    T L[kFastMaxBodies];
                    for (int body = 0; body < bodies; ++body) {
                        const CompactInertia<T>& ci = robot_in[body];
                        const T m = fabs(ci.mass);
                        const T c = math::sqrt(ci.center.x * ci.center.x + ci.center.y * ci.center.y
                            + ci.center.z * ci.center.z);
                        A[body] = fabs(ci.xx + ci.yy + ci.zz) + m * c * c;
                        G[body] = m * c;
                        L[body] = m;
                    }
                    for (int slot = bodies - 1; slot >= 0; --slot) {
                        const T* entry = geometry + slot * words;
                        T largest = T(0);
                        for (int column = 0; column < static_cast<int>(entry[1]); ++column) {
                            const T angular = entry[3 + 2 * column];
                            const T linear = entry[4 + 2 * column];
                            const T column_scale = angular * angular * A[slot]
                                + T(2) * angular * linear * G[slot] + linear * linear * L[slot];
                            largest = column_scale > largest ? column_scale : largest;
                        }
                        floor[slot] = scale * largest;
                        const int parent = static_cast<int>(entry[0]);
                        if (parent >= 0) {
                            T e;
                            if (xtree_stride != 0) {
                                const Vec3<T>& r = robot_xt[slot].r;
                                e = math::sqrt(r.x * r.x + r.y * r.y + r.z * r.z);
                            } else {
                                e = entry[2];
                            }
                            A[parent] += A[slot] + T(2) * e * G[slot] + e * e * L[slot];
                            G[parent] += G[slot] + e * L[slot];
                            L[parent] += L[slot];
                        }
                    }
                    return;
                }
                for (int slot = 0; slot < bodies; ++slot) {
                    T angular_scale = T(0), cross_scale = T(0), linear_scale = T(0);
                    for (int body = slot; body < bodies; ++body) {
                        T distance = T(0);
                        int ancestor = body;
                        while (ancestor > slot) {
                            if (xtree_stride != 0) {
                                const Vec3<T>& r = robot_xt[ancestor].r;
                                distance += math::sqrt(r.x * r.x + r.y * r.y + r.z * r.z);
                            } else {
                                distance += geometry[ancestor * words + 2];
                            }
                            ancestor = static_cast<int>(geometry[ancestor * words]);
                        }
                        if (ancestor != slot) {
                            continue;
                        }
                        const CompactInertia<T>& ci = robot_in[body];
                        const T body_mass = fabs(ci.mass);
                        const T reach = distance
                            + math::sqrt(ci.center.x * ci.center.x + ci.center.y * ci.center.y
                                + ci.center.z * ci.center.z);
                        angular_scale += fabs(ci.xx + ci.yy + ci.zz) + body_mass * reach * reach;
                        cross_scale += body_mass * reach;
                        linear_scale += body_mass;
                    }
                    const T* entry = geometry + slot * words;
                    T largest = T(0);
                    for (int column = 0; column < static_cast<int>(entry[1]); ++column) {
                        const T angular = entry[3 + 2 * column];
                        const T linear = entry[4 + 2 * column];
                        const T column_scale = angular * angular * angular_scale
                            + T(2) * angular * linear * cross_scale
                            + linear * linear * linear_scale;
                        largest = column_scale > largest ? column_scale : largest;
                    }
                    floor[slot] = scale * largest;
                }
            }

            // One thread per robot: its compact inertias and, as
            // Model::joint_inertia_tolerances (the same sums in the same order), the floor
            // of every body's subtree.
            template <class T>
            __global__ void inertia_rows_kernel(T* inertias, T* tolerances,
                const SpatialTransform<T>* xtrees, std::size_t xtree_stride, const T* mass,
                const T* com, const T* inertia_com, const int* robots, int count, int batch_size,
                int bodies, const T* geometry, T scale)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                const std::size_t row = static_cast<std::size_t>(i) * bodies;
                const T* m = mass + row;
                const T* c = com + row * 3;
                const T* I = inertia_com + row * 9;
                T* compact = inertias + static_cast<std::size_t>(robot) * bodies * 10;
                T* floor = tolerances + static_cast<std::size_t>(robot) * bodies;
                for (int body = 0; body < bodies; ++body) {
                    T* out = compact + body * 10;
                    const T* inertia = I + body * 9;
                    out[0] = m[body];
                    out[1] = c[body * 3];
                    out[2] = c[body * 3 + 1];
                    out[3] = c[body * 3 + 2];
                    out[4] = inertia[0];
                    out[5] = inertia[1];
                    out[6] = inertia[2];
                    out[7] = inertia[4];
                    out[8] = inertia[5];
                    out[9] = inertia[8];
                }
                compute_robot_tolerances(floor,
                    reinterpret_cast<const CompactInertia<T>*>(inertias),
                    static_cast<std::size_t>(bodies), xtrees, xtree_stride, robot, bodies, geometry,
                    scale);
            }

            template <class T>
            __global__ void placement_rows_kernel(SpatialTransform<T>* xtrees, T* tolerances,
                const CompactInertia<T>* inertias, std::size_t inertia_stride, const T* poses,
                const int* robots, int count, int batch_size, int bodies, const T* geometry,
                T scale)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                const T* row = poses + static_cast<std::size_t>(i) * bodies * 7;
                SpatialTransform<T>* dst = xtrees + static_cast<std::size_t>(robot) * bodies;
                for (int body = 0; body < bodies; ++body) {
                    const T* p = row + body * 7;
                    const Quaternion<T> q = Quaternion<T>(p[0], p[1], p[2], p[3]).normalized();
                    dst[body] = { q.unit_matrix().transpose(), { p[4], p[5], p[6] } };
                }
                T* floor = tolerances + static_cast<std::size_t>(robot) * bodies;
                compute_robot_tolerances(floor, inertias, inertia_stride, xtrees,
                    static_cast<std::size_t>(bodies), robot, bodies, geometry, scale);
            }

            template <class T>
            __global__ void translation_rows_kernel(SpatialTransform<T>* xtrees, T* tolerances,
                const CompactInertia<T>* inertias, std::size_t inertia_stride,
                const T* translations, const int* robots, int count, int batch_size, int bodies,
                const T* geometry, T scale)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                const T* row = translations + static_cast<std::size_t>(i) * bodies * 3;
                SpatialTransform<T>* dst = xtrees + static_cast<std::size_t>(robot) * bodies;
                for (int body = 0; body < bodies; ++body) {
                    const T* t = row + body * 3;
                    dst[body].r = { t[0], t[1], t[2] };
                }
                T* floor = tolerances + static_cast<std::size_t>(robot) * bodies;
                compute_robot_tolerances(floor, inertias, inertia_stride, xtrees,
                    static_cast<std::size_t>(bodies), robot, bodies, geometry, scale);
            }

            template <class T>
            __global__ void recompute_tolerance_rows_kernel(T* tolerances,
                const CompactInertia<T>* inertias, std::size_t inertia_stride,
                const SpatialTransform<T>* xtrees, std::size_t xtree_stride, const int* robots,
                int count, int batch_size, int bodies, const T* geometry, T scale)
            {
                const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (i >= count) {
                    return;
                }
                const int robot = robots == nullptr ? i : robots[i];
                if (robot < 0 || robot >= batch_size) {
                    return;
                }
                T* floor = tolerances + static_cast<std::size_t>(robot) * bodies;
                compute_robot_tolerances(floor, inertias, inertia_stride, xtrees, xtree_stride,
                    robot, bodies, geometry, scale);
            }

            template <class T>
            __global__ void pack_model_params_kernel(CompactInertia<T>* dst_ci,
                SpatialTransform<T>* dst_xt, T* dst_tol, const CompactInertia<T>* shared_ci,
                const SpatialTransform<T>* shared_xt, const T* mass, const T* com,
                const T* inertia_com, const T* poses, const T* translations, int batch_size,
                int bodies, const T* geometry, T scale)
            {
                const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
                if (robot >= batch_size) {
                    return;
                }
                const std::size_t row = static_cast<std::size_t>(robot) * bodies;
                const CompactInertia<T>* active_ci = shared_ci;
                std::size_t ci_stride = 0;
                if (dst_ci != nullptr && mass != nullptr) {
                    const T* m = mass + row;
                    const T* c = com + row * 3;
                    const T* I = inertia_com + row * 9;
                    T* compact = reinterpret_cast<T*>(dst_ci) + row * 10;
                    for (int body = 0; body < bodies; ++body) {
                        T* out = compact + body * 10;
                        const T* inertia = I + body * 9;
                        out[0] = m[body];
                        out[1] = c[body * 3];
                        out[2] = c[body * 3 + 1];
                        out[3] = c[body * 3 + 2];
                        out[4] = inertia[0];
                        out[5] = inertia[1];
                        out[6] = inertia[2];
                        out[7] = inertia[4];
                        out[8] = inertia[5];
                        out[9] = inertia[8];
                    }
                    active_ci = dst_ci;
                    ci_stride = static_cast<std::size_t>(bodies);
                }
                const SpatialTransform<T>* active_xt = shared_xt;
                std::size_t xt_stride = 0;
                if (dst_xt != nullptr && poses != nullptr) {
                    const T* p_row = poses + row * 7;
                    SpatialTransform<T>* dst = dst_xt + row;
                    for (int body = 0; body < bodies; ++body) {
                        const T* p = p_row + body * 7;
                        const Quaternion<T> q = Quaternion<T>(p[0], p[1], p[2], p[3]).normalized();
                        dst[body] = { q.unit_matrix().transpose(), { p[4], p[5], p[6] } };
                    }
                    active_xt = dst_xt;
                    xt_stride = static_cast<std::size_t>(bodies);
                } else if (dst_xt != nullptr && translations != nullptr) {
                    const T* t_row = translations + row * 3;
                    SpatialTransform<T>* dst = dst_xt + row;
                    for (int body = 0; body < bodies; ++body) {
                        const T* t = t_row + body * 3;
                        dst[body] = { shared_xt[body].E, { t[0], t[1], t[2] } };
                    }
                    active_xt = dst_xt;
                    xt_stride = static_cast<std::size_t>(bodies);
                }
                if (dst_tol != nullptr) {
                    compute_robot_tolerances(dst_tol + row, active_ci, ci_stride, active_xt,
                        xt_stride, robot, bodies, geometry, scale);
                }
            }

        } // namespace

        template <class T>
        void scatter_robot_rows(T* dst, const T* src, const int* robots, int count, int words,
            int batch_size, cudaStream_t stream)
        {
            launch_kernel(count, 256, scatter_robot_rows_kernel<T>, stream, "scatter_robot_rows",
                dst, src, robots, count, words, batch_size);
        }

        template <class T>
        void upload_inertia_rows(T* inertias, T* tolerances, const SpatialTransform<T>* xtrees,
            std::size_t xtree_stride, const T* mass, const T* com, const T* inertia_com,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream)
        {
            launch_kernel(count, 128, inertia_rows_kernel<T>, stream, "upload_inertia_rows",
                inertias, tolerances, xtrees, xtree_stride, mass, com, inertia_com, robots, count,
                batch_size, bodies, geometry, Model<T>::joint_inertia_tolerance_scale());
        }

        template <class T>
        void upload_placement_rows(SpatialTransform<T>* xtrees, T* tolerances,
            const CompactInertia<T>* inertias, std::size_t inertia_stride, const T* poses,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream)
        {
            launch_kernel(count, 128, placement_rows_kernel<T>, stream, "upload_placement_rows",
                xtrees, tolerances, inertias, inertia_stride, poses, robots, count, batch_size,
                bodies, geometry, Model<T>::joint_inertia_tolerance_scale());
        }

        template <class T>
        void upload_translation_rows(SpatialTransform<T>* xtrees, T* tolerances,
            const CompactInertia<T>* inertias, std::size_t inertia_stride, const T* translations,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream)
        {
            launch_kernel(count, 128, translation_rows_kernel<T>, stream, "upload_translation_rows",
                xtrees, tolerances, inertias, inertia_stride, translations, robots, count,
                batch_size, bodies, geometry, Model<T>::joint_inertia_tolerance_scale());
        }

        template <class T>
        void recompute_tolerance_rows(T* tolerances, const CompactInertia<T>* inertias,
            std::size_t inertia_stride, const SpatialTransform<T>* xtrees, std::size_t xtree_stride,
            const int* robots, int count, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream)
        {
            launch_kernel(count, 128, recompute_tolerance_rows_kernel<T>, stream,
                "recompute_tolerance_rows", tolerances, inertias, inertia_stride, xtrees,
                xtree_stride, robots, count, batch_size, bodies, geometry,
                Model<T>::joint_inertia_tolerance_scale());
        }

        template <class T>
        void pack_model_params_rows(CompactInertia<T>* dst_ci, SpatialTransform<T>* dst_xt,
            T* dst_tol, const CompactInertia<T>* shared_ci, const SpatialTransform<T>* shared_xt,
            const T* mass, const T* com, const T* inertia_com, const T* poses,
            const T* translations, int batch_size, int bodies, const T* geometry,
            cudaStream_t stream)
        {
            if (batch_size <= 0) {
                return;
            }
            launch_kernel(batch_size, 128, pack_model_params_kernel<T>, stream,
                "pack_model_params_rows", dst_ci, dst_xt, dst_tol, shared_ci, shared_xt, mass, com,
                inertia_com, poses, translations, batch_size, bodies, geometry,
                Model<T>::joint_inertia_tolerance_scale());
        }

        template void scatter_robot_rows<float>(
            float*, const float*, const int*, int, int, int, cudaStream_t);
        template void scatter_robot_rows<double>(
            double*, const double*, const int*, int, int, int, cudaStream_t);
        template void upload_inertia_rows<float>(float*, float*, const SpatialTransform<float>*,
            std::size_t, const float*, const float*, const float*, const int*, int, int, int,
            const float*, cudaStream_t);
        template void upload_inertia_rows<double>(double*, double*, const SpatialTransform<double>*,
            std::size_t, const double*, const double*, const double*, const int*, int, int, int,
            const double*, cudaStream_t);
        template void upload_placement_rows<float>(SpatialTransform<float>*, float*,
            const CompactInertia<float>*, std::size_t, const float*, const int*, int, int, int,
            const float*, cudaStream_t);
        template void upload_placement_rows<double>(SpatialTransform<double>*, double*,
            const CompactInertia<double>*, std::size_t, const double*, const int*, int, int, int,
            const double*, cudaStream_t);
        template void upload_translation_rows<float>(SpatialTransform<float>*, float*,
            const CompactInertia<float>*, std::size_t, const float*, const int*, int, int, int,
            const float*, cudaStream_t);
        template void upload_translation_rows<double>(SpatialTransform<double>*, double*,
            const CompactInertia<double>*, std::size_t, const double*, const int*, int, int, int,
            const double*, cudaStream_t);
        template void recompute_tolerance_rows<float>(float*, const CompactInertia<float>*,
            std::size_t, const SpatialTransform<float>*, std::size_t, const int*, int, int, int,
            const float*, cudaStream_t);
        template void recompute_tolerance_rows<double>(double*, const CompactInertia<double>*,
            std::size_t, const SpatialTransform<double>*, std::size_t, const int*, int, int, int,
            const double*, cudaStream_t);
        template void pack_model_params_rows<float>(CompactInertia<float>*,
            SpatialTransform<float>*, float*, const CompactInertia<float>*,
            const SpatialTransform<float>*, const float*, const float*, const float*, const float*,
            const float*, int, int, const float*, cudaStream_t);
        template void pack_model_params_rows<double>(CompactInertia<double>*,
            SpatialTransform<double>*, double*, const CompactInertia<double>*,
            const SpatialTransform<double>*, const double*, const double*, const double*,
            const double*, const double*, int, int, const double*, cudaStream_t);

        template <class T>
        void scatter_robot_words(T* dst, const T* src, const int* robots, int count, int words)
        {
            launch_kernel(count, 256, scatter_robot_words_kernel<T>, cudaStream_t { },
                "scatter_robot_words", dst, src, robots, count, words);
        }

        template void scatter_robot_words<float>(float*, const float*, const int*, int, int);
        template void scatter_robot_words<double>(double*, const double*, const int*, int, int);

    } // namespace detail

    template <class T>
    DeviceModel<T>::DeviceModel(const Model<T>& model) :
        host_model_(model),
        njoints_(model.num_bodies()),
        nframes_(model.num_frames()),
        host_frames_(model.frames())
    {
        const ModelView<T> host = model.view();
        d_parent_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_joint_models_ = detail::allocate_buffer<JointModelView<T>>(njoints_);
        d_Xtree_ = detail::allocate_buffer<SpatialTransform<T>>(njoints_);
        d_inertia_ = detail::allocate_buffer<SpatialInertia<T>>(njoints_);
        d_compact_inertia_ = detail::allocate_buffer<CompactInertia<T>>(njoints_);
        d_q_index_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_v_index_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_joint_nq_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_joint_nv_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_joint_subspaces_
            = detail::allocate_buffer<SpatialMotion<T>>(static_cast<std::size_t>(njoints_) * 6);
        d_inertia_matrix_ = detail::allocate_buffer<SpatialMatrix6<T>>(njoints_);
        d_joint_inertia_tolerance_ = detail::allocate_buffer<T>(njoints_);
        d_parent_v_index_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_parent_dimension_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_coordinate_parent_ = detail::allocate_buffer<std::int32_t>(host.nv);
        d_joint_subspace_kind_
            = detail::allocate_buffer<SubspaceKind>(static_cast<std::size_t>(njoints_) * 6);
        d_joint_info_ = detail::allocate_buffer<JointInfoView<T>>(njoints_);
        const articulus::detail::SubtreeColumns subtree
            = articulus::detail::build_subtree_columns(model);
        subtree_total_ = subtree.offset.back();
        const std::size_t ancestor_total = (njoints_ > 0 && host.ancestor_column_offset != nullptr)
            ? static_cast<std::size_t>(host.ancestor_column_offset[njoints_])
            : 0u;
        d_ancestor_column_offset_ = detail::allocate_buffer<std::int32_t>(njoints_ + 1);
        d_ancestor_columns_ = detail::allocate_buffer<std::int32_t>(ancestor_total);
        d_subtree_column_offset_ = detail::allocate_buffer<std::int32_t>(njoints_ + 1);
        d_subtree_columns_ = detail::allocate_buffer<std::int32_t>(subtree.columns.size());
        d_subtree_child_offset_ = detail::allocate_buffer<std::int32_t>(njoints_);
        d_minv_carry_slot_ = detail::allocate_buffer<std::int32_t>(njoints_);
        minv_carry_slots_ = subtree.carry_slots;
        if (host.ancestor_column_offset != nullptr) {
            detail::copy_to_device(d_ancestor_column_offset_, host.ancestor_column_offset,
                static_cast<std::size_t>(njoints_) + 1);
        } else {
            const std::int32_t zero = 0;
            detail::copy_to_device(d_ancestor_column_offset_, &zero, 1);
        }
        detail::copy_to_device(d_ancestor_columns_, host.ancestor_columns, ancestor_total);
        detail::copy_to_device(d_subtree_column_offset_, subtree.offset.data(),
            static_cast<std::size_t>(njoints_) + 1);
        detail::copy_to_device(d_subtree_columns_, subtree.columns.data(), subtree.columns.size());
        detail::copy_to_device(d_subtree_child_offset_, subtree.child_offset.data(),
            static_cast<std::size_t>(njoints_));
        detail::copy_to_device(
            d_minv_carry_slot_, subtree.carry_slot.data(), static_cast<std::size_t>(njoints_));
        d_lower_q_limits_ = detail::allocate_buffer<T>(host.nq);
        d_upper_q_limits_ = detail::allocate_buffer<T>(host.nq);
        d_velocity_limits_ = detail::allocate_buffer<T>(host.nv);
        d_effort_limits_ = detail::allocate_buffer<T>(host.nv);
        d_frames_ = detail::allocate_buffer<FrameModelView<T>>(nframes_);
        detail::copy_to_device(d_parent_, host.parent, njoints_);
        detail::copy_to_device(d_joint_models_, host.joint_models, njoints_);
        detail::copy_to_device(d_Xtree_, host.Xtree, njoints_);
        detail::copy_to_device(d_inertia_, host.inertia, njoints_);
        const std::vector<CompactInertia<T>> compact_inertia
            = detail::compact_inertias(host.inertia, static_cast<std::size_t>(njoints_));
        detail::copy_to_device(d_compact_inertia_, compact_inertia.data(), compact_inertia.size());
        detail::copy_to_device(d_q_index_, host.q_index, njoints_);
        detail::copy_to_device(d_v_index_, host.v_index, njoints_);
        detail::copy_to_device(d_joint_nq_, host.joint_nq, njoints_);
        detail::copy_to_device(d_joint_nv_, host.joint_nv, njoints_);
        detail::copy_to_device(
            d_joint_subspaces_, host.joint_subspaces, static_cast<std::size_t>(njoints_) * 6);
        detail::copy_to_device(d_inertia_matrix_, host.inertia_matrix, njoints_);
        detail::copy_to_device(d_joint_inertia_tolerance_, host.joint_inertia_tolerance, njoints_);
        detail::copy_to_device(d_parent_v_index_, host.parent_v_index, njoints_);
        detail::copy_to_device(d_parent_dimension_, host.parent_dimension, njoints_);
        detail::copy_to_device(d_coordinate_parent_, host.coordinate_parent, host.nv);
        detail::copy_to_device(d_joint_subspace_kind_, host.joint_subspace_kind,
            static_cast<std::size_t>(njoints_) * 6);
        detail::copy_to_device(d_joint_info_, host.joint_info, njoints_);
        detail::copy_to_device(d_lower_q_limits_, host.lower_q_limits, host.nq);
        detail::copy_to_device(d_upper_q_limits_, host.upper_q_limits, host.nq);
        detail::copy_to_device(d_velocity_limits_, host.velocity_limits, host.nv);
        detail::copy_to_device(d_effort_limits_, host.effort_limits, host.nv);
        detail::copy_to_device(d_frames_, host.frames, nframes_);
        view_ = { host.njoints, host.nq, host.nv, d_parent_, d_joint_models_, d_Xtree_, d_inertia_,
            d_q_index_, d_v_index_, d_joint_info_, d_lower_q_limits_, d_upper_q_limits_,
            d_velocity_limits_, d_effort_limits_, host.nframes, d_frames_, host.gravity,
            d_joint_nq_, d_joint_nv_, d_joint_subspaces_, d_inertia_matrix_,
            d_joint_inertia_tolerance_, d_parent_v_index_, d_parent_dimension_,
            d_joint_subspace_kind_, d_ancestor_column_offset_, d_ancestor_columns_,
            d_subtree_column_offset_, d_subtree_columns_, d_subtree_child_offset_ };
        view_.compact_inertia = d_compact_inertia_;
        view_.coordinate_parent = d_coordinate_parent_;
        view_.minv_carry_slot = d_minv_carry_slot_;
        view_.minv_carry_slots = minv_carry_slots_;
        {
            std::vector<std::int32_t> d_factor_offset(static_cast<std::size_t>(njoints_), -1);
            int d_factor_size = 0;
            for (int body = 0; body < njoints_; ++body) {
                const int dim = host.joint_nv[body];
                if (dim > 1) {
                    d_factor_offset[static_cast<std::size_t>(body)] = d_factor_size;
                    d_factor_size += dim * 6;
                }
            }
            view_.multi_dof_d_factor_size = d_factor_size;
            if (d_factor_size > 0) {
                view_.multi_dof_d_factor_offset = upload_extra(d_factor_offset);
            }
        }
        {
            const articulus::detail::TreeSchedule schedule
                = articulus::detail::build_tree_schedule(model, subtree);
            articulus::detail::TreeScheduleView sched_view { };
            sched_view.num_levels = schedule.num_levels;
            sched_view.max_level_width = schedule.max_level_width;
            sched_view.level_offsets = upload_extra(schedule.level_offsets);
            if (!schedule.level_nodes.empty()) {
                sched_view.level_nodes = upload_extra(schedule.level_nodes);
            }
            if (!schedule.level_slot.empty()) {
                sched_view.level_slot = upload_extra(schedule.level_slot);
            }
            sched_view.bwd_level_color_offsets = upload_extra(schedule.bwd_level_color_offsets);
            sched_view.bwd_color_offsets = upload_extra(schedule.bwd_color_offsets);
            if (!schedule.bwd_color_nodes.empty()) {
                sched_view.bwd_color_nodes = upload_extra(schedule.bwd_color_nodes);
            }
            sched_view.minv_pass2_level_offsets = upload_extra(schedule.minv_pass2_level_offsets);
            if (!schedule.minv_pass2_body.empty()) {
                sched_view.minv_pass2_body = upload_extra(schedule.minv_pass2_body);
                sched_view.minv_pass2_local = upload_extra(schedule.minv_pass2_local);
            }
            sched_view.crba_pair_count = schedule.crba_pair_count;
            if (!schedule.crba_pair_row.empty()) {
                sched_view.crba_pair_row = upload_extra(schedule.crba_pair_row);
                sched_view.crba_pair_col = upload_extra(schedule.crba_pair_col);
            }
            tree_schedule_max_level_width_ = schedule.max_level_width;
            view_.tree_num_levels = std::max(1, schedule.num_levels);
            tree_schedule_device_
                = upload_extra(std::vector<articulus::detail::TreeScheduleView> { sched_view });
        }
        if (!model.armature().empty()) {
            view_.armature = upload_extra(model.armature());
        }
        if (!model.damping().empty()) {
            view_.damping = upload_extra(model.damping());
        }
        if (!model.friction().empty()) {
            view_.friction = upload_extra(model.friction());
            view_.friction_velocity = upload_extra(model.friction_velocity());
        }
        if (model.num_mimic_joints() > 0) {
            upload_mimic(model, host, subtree);
        }
    }

    template <class T>
    template <class Element>
    Element* DeviceModel<T>::upload_extra(const std::vector<Element>& host)
    {
        detail::DeviceBuffer<Element> buffer = detail::allocate_buffer<Element>(host.size());
        if (!host.empty()) {
            detail::copy_to_device(buffer.get(), host.data(), host.size());
        }
        Element* device = buffer.get();
        extra_allocations_.emplace_back(); // may throw: before the buffer is handed over
        extra_allocations_.back() = detail::DeviceBuffer<void>(buffer.release());
        return device;
    }

    template <class T>
    void DeviceModel<T>::upload_mimic(const Model<T>& model, const ModelView<T>& host,
        const articulus::detail::SubtreeColumns& subtree)
    {
        const std::size_t bodies = static_cast<std::size_t>(njoints_);
        const auto vector_of = [](const auto* data, std::size_t count) {
            return std::vector<std::remove_cv_t<std::remove_pointer_t<decltype(data)>>>(
                data, data + count);
        };
        view_.nmimic = host.nmimic;
        view_.ncluster = host.ncluster;
        view_.max_alive = host.max_alive;
        const std::size_t slots = static_cast<std::size_t>(host.alive_offset[njoints_]);
        view_.mimic_source = upload_extra(vector_of(host.mimic_source, bodies));
        view_.mimic_multiplier = upload_extra(vector_of(host.mimic_multiplier, bodies));
        view_.mimic_offset = upload_extra(vector_of(host.mimic_offset, bodies));
        view_.mimic_bodies
            = upload_extra(vector_of(host.mimic_bodies, static_cast<std::size_t>(host.nmimic)));
        view_.cluster_leader
            = upload_extra(vector_of(host.cluster_leader, static_cast<std::size_t>(host.ncluster)));
        view_.cluster_lca
            = upload_extra(vector_of(host.cluster_lca, static_cast<std::size_t>(host.ncluster)));
        view_.body_cluster = upload_extra(vector_of(host.body_cluster, bodies));
        view_.body_cluster_coeff = upload_extra(vector_of(host.body_cluster_coeff, bodies));
        view_.alive_offset = upload_extra(vector_of(host.alive_offset, bodies + 1));
        view_.alive_vars = upload_extra(vector_of(host.alive_vars, slots));
        view_.alive_parent_slot = upload_extra(vector_of(host.alive_parent_slot, slots));

        // Per-robot scratch layout, as in the SIMD workspace's MimicStorage.
        std::vector<std::int32_t> sq_offset(bodies + 1, 0), e_offset(bodies + 1, 0),
            start(bodies, 0), first_coordinate(bodies + 1, 0);
        for (std::size_t body = 0; body < bodies; ++body) {
            const int k = host.alive_offset[body + 1] - host.alive_offset[body];
            const int columns = subtree.offset[body + 1] - subtree.offset[body];
            sq_offset[body + 1] = sq_offset[body] + k * k;
            e_offset[body + 1] = e_offset[body] + k * columns;
            first_coordinate[body + 1] = first_coordinate[body] + host.joint_nv[body];
        }
        for (std::size_t body = 0; body < bodies; ++body) {
            int first = first_coordinate[body];
            for (int t = host.alive_offset[body]; t < host.alive_offset[body + 1]; ++t) {
                first = std::min(first,
                    first_coordinate[static_cast<std::size_t>(
                        host.cluster_lca[host.alive_vars[t]])]);
            }
            start[body] = first;
        }
        layout_.k = static_cast<int>(slots);
        layout_.k2 = sq_offset[bodies];
        const int ma = host.max_alive;
        layout_.tmp = 8 * ma * ma + 32 * ma + 64;
        layout_.e = e_offset[bodies];
        layout_.y = host.ncluster * host.nv;
        layout_.sq_offset = upload_extra(sq_offset);
        layout_.e_offset = upload_extra(e_offset);
        layout_.start = upload_extra(start);

        std::vector<std::int32_t> map;
        std::vector<T> weight;
        model.tree_coordinate_map(map, weight);
        layout_.tree_map = upload_extra(map);
        layout_.tree_weight = upload_extra(weight);
        view_.tree_nq = host.tree_nq;
        view_.tree_nv = host.tree_nv;
        view_.tree_q_index = upload_extra(vector_of(host.tree_q_index, bodies));
        view_.tree_v_index = upload_extra(vector_of(host.tree_v_index, bodies));
        tree_nv_ = host.tree_nv;
        tree_ = std::make_unique<DeviceModel>(model.independent_copy());
    }

    template <class T> void Batch<T>::invalidate_jacobians()
    {
        jacobians_valid_ = false;
        jacobian_rates_valid_ = false;
        jacobian_valid_ = false;
        invalidate_center_of_mass_results(0);
    }

    template <class T> void Batch<T>::validate_model(const DeviceModel<T>& model) const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (model_owner_ != &model) {
            throw std::invalid_argument("CUDA batch belongs to a different device model");
        }
#else
        (void)model;
#endif
    }

    template <class T> void Batch<T>::set_launch_config(LaunchConfig launch_config)
    {
        launch_config_ = detail::validate_launch_config(launch_config);
        block_scratch_aba_robots_[0] = -1;
        block_scratch_aba_robots_[1] = -1;
        block_scratch_aba_jvp_robots_ = -1;
        block_scratch_aba_vjp_robots_ = -1;
        for (auto& robots : block_scratch_aba_factor_robots_) {
            robots[0] = -1;
            robots[1] = -1;
        }
        automatic_forward_kinematics_threads_ = 0;
        automatic_update_frames_threads_ = 0;
        automatic_jacobian_threads_ = 0;
        automatic_target_jacobian_threads_ = 0;
        automatic_joint_jacobian_rates_threads_ = 0;
        automatic_frame_velocity_threads_ = 0;
        automatic_frame_acceleration_threads_ = 0;
        automatic_body_jacobian_jvp_threads_ = 0;
        automatic_body_jacobian_vjp_threads_ = 0;
        automatic_center_of_mass_threads_ = 0;
        automatic_center_of_mass_jacobian_threads_ = 0;
        automatic_center_of_mass_vjp_threads_ = 0;
        automatic_center_of_mass_velocity_vjp_threads_ = 0;
        automatic_center_of_mass_acceleration_vjp_threads_ = 0;
        automatic_center_of_mass_jacobian_jvp_threads_ = 0;
        automatic_center_of_mass_jacobian_vjp_threads_ = 0;
        automatic_nonlinear_effects_threads_ = 0;
        automatic_nonlinear_effects_jvp_threads_ = 0;
        automatic_nonlinear_effects_vjp_threads_ = 0;
        std::fill(std::begin(automatic_contact_threads_), std::end(automatic_contact_threads_), 0);
        std::fill(
            std::begin(automatic_constraint_threads_), std::end(automatic_constraint_threads_), 0);
        std::fill(std::begin(automatic_dynamics_product_extra_threads_),
            std::end(automatic_dynamics_product_extra_threads_), 0);
        automatic_coriolis_matvec_threads_ = 0;
        automatic_coriolis_transpose_matvec_threads_ = 0;
        automatic_coriolis_matvec_jvp_threads_ = 0;
        automatic_coriolis_transpose_matvec_jvp_threads_ = 0;
        automatic_coriolis_matvec_vjp_threads_ = 0;
        automatic_centroidal_momentum_threads_ = 0;
        automatic_centroidal_momentum_jvp_threads_ = 0;
        automatic_centroidal_momentum_vjp_threads_ = 0;
        automatic_centroidal_momentum_keep_center_threads_ = 0;
        automatic_centroidal_momentum_vjp_from_center_threads_ = 0;
        automatic_centroidal_map_transpose_matvec_threads_ = 0;
        automatic_centroidal_map_transpose_matvec_jvp_threads_ = 0;
        automatic_centroidal_momentum_time_variation_threads_ = 0;
        automatic_centroidal_momentum_time_variation_jvp_threads_ = 0;
        automatic_centroidal_momentum_time_variation_vjp_threads_ = 0;
        automatic_centroidal_map_rate_transpose_matvec_threads_ = 0;
        automatic_centroidal_map_rate_matvec_jvp_threads_ = 0;
        automatic_centroidal_map_rate_matvec_vjp_threads_ = 0;
        automatic_centroidal_map_rate_transpose_matvec_jvp_threads_ = 0;
        automatic_coriolis_matrix_threads_ = 0;
        automatic_centroidal_map_threads_ = 0;
        automatic_centroidal_dynamics_derivatives_threads_ = 0;
        automatic_dense_jvp_threads_ = 0;
        automatic_dense_vjp_threads_ = 0;
        automatic_generalized_gravity_threads_ = 0;
        automatic_generalized_gravity_jvp_threads_ = 0;
        automatic_generalized_gravity_vjp_threads_ = 0;
        automatic_potential_energy_threads_ = 0;
        automatic_potential_energy_jvp_threads_ = 0;
        automatic_kinetic_energy_threads_ = 0;
        automatic_kinetic_energy_jvp_threads_ = 0;
        automatic_jacobian_time_derivative_threads_ = 0;
        automatic_body_jacobians_time_derivative_threads_ = 0;
        automatic_frame_jacobians_time_derivative_threads_ = 0;
        automatic_velocity_derivatives_threads_ = 0;
        automatic_rnea_threads_ = 0;
        automatic_forward_velocities_threads_ = 0;
        automatic_update_frame_velocities_threads_ = 0;
        automatic_forward_accelerations_threads_ = 0;
        automatic_update_frame_accelerations_threads_ = 0;
        automatic_aba_threads_ = 0;
        automatic_aba_shared_threads_ = 0;
        automatic_crba_threads_ = 0;
        automatic_crba_staged_threads_ = 0;
        automatic_rnea_derivatives_threads_ = 0;
        automatic_rnea_derivatives_mass_threads_ = 0;
        automatic_rnea_derivatives_at_rest_threads_ = 0;
        automatic_inverse_mass_matrix_threads_ = 0;
        automatic_aba_derivatives_threads_ = 0;
        automatic_rnea_jvp_threads_ = 0;
        automatic_mass_matvec_threads_ = 0;
        automatic_aba_jvp_threads_ = 0;
        automatic_inverse_mass_matvec_threads_ = 0;
        automatic_rnea_vjp_threads_ = 0;
        automatic_frame_kinematics_threads_ = 0;
        automatic_body_states_threads_ = 0;
        automatic_frame_kinematics_jvp_threads_ = 0;
        automatic_frame_kinematics_vjp_threads_ = 0;
        automatic_frame_jacobian_jvp_threads_ = 0;
        automatic_frame_jacobian_vjp_threads_ = 0;
        automatic_aba_vjp_threads_ = 0;
        automatic_mass_matvec_vjp_threads_ = 0;
        automatic_inverse_mass_matvec_vjp_threads_ = 0;
        automatic_configuration_integrate_threads_ = 0;
        for (auto& row : automatic_aba_factor_threads_) {
            for (int& threads : row) {
                threads = 0;
            }
        }
        for (int& threads : automatic_aba_keep_state_threads_) {
            threads = 0;
        }
        for (int& threads : automatic_inverse_mass_keep_state_threads_) {
            threads = 0;
        }
        automatic_mass_matvec_keep_state_threads_ = 0;
        for (int& threads : automatic_rnea_state_threads_) {
            threads = 0;
        }
        for (int& threads : automatic_inverse_mass_factor_threads_) {
            threads = 0;
        }
        for (int& threads : automatic_step_threads_) {
            threads = 0;
        }
        for (int& threads : automatic_configuration_derivative_threads_) {
            threads = 0;
        }
        automatic_configuration_interpolate_threads_ = 0;
        automatic_configuration_difference_threads_ = 0;
        automatic_configuration_distance_threads_ = 0;
        automatic_configuration_zero_threads_ = 0;
        automatic_configuration_neutral_threads_ = 0;
        automatic_configuration_random_threads_ = 0;
        automatic_configuration_valid_threads_ = 0;
        if (tree_batch_ != nullptr) {
            tree_batch_->set_launch_config(launch_config_);
        }
        if (tangent_batch_ != nullptr) {
            tangent_batch_->set_launch_config(launch_config_);
        }
    }

    template <class T> Batch<T>& Batch<T>::mimic_tree_batch()
    {
        if (tree_batch_ == nullptr) {
            tree_batch_
                = std::make_unique<Batch>(*model_owner_->tree_model(), batch_size_, launch_config_);
            share_parameters_with_tree_batch();
        }
        return *tree_batch_;
    }

    template <class T> T* Batch<T>::tangent_state_scratch(std::size_t entries)
    {
        if (entries > tangent_state_capacity_) {
            tangent_state_scratch_.reset();
            tangent_state_capacity_ = 0;
            tangent_state_scratch_ = detail::allocate_buffer<T>(entries);
            tangent_state_capacity_ = entries;
        }
        return tangent_state_scratch_;
    }

    template <class T> T* Batch<T>::tangent_factor_scratch(std::size_t entries)
    {
        if (entries > tangent_factor_capacity_) {
            tangent_factor_scratch_.reset();
            tangent_factor_capacity_ = 0;
            tangent_factor_scratch_ = detail::allocate_buffer<T>(entries);
            tangent_factor_capacity_ = entries;
        }
        return tangent_factor_scratch_;
    }

    template <class T> T* Batch<T>::tangent_row_scratch(std::size_t entries)
    {
        if (entries > tangent_row_capacity_) {
            tangent_row_scratch_.reset();
            tangent_row_capacity_ = 0;
            tangent_row_scratch_ = detail::allocate_buffer<T>(entries);
            tangent_row_capacity_ = entries;
        }
        return tangent_row_scratch_;
    }

    template <class T> Batch<T>& Batch<T>::tangent_batch(int count)
    {
        if (count < 1) {
            throw std::invalid_argument("CUDA tangent batch count must be >= 1");
        }
        const std::size_t total_rows
            = static_cast<std::size_t>(batch_size_) * static_cast<std::size_t>(count);
        if (total_rows > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("CUDA tangent batch size exceeds int range");
        }
        if (tangent_batch_ == nullptr || tangent_batch_count_ != count) {
            tangent_batch_ = std::make_unique<Batch>(
                *model_owner_, static_cast<int>(total_rows), launch_config_);
            tangent_batch_count_ = count;
        }
        Batch& tangent = *tangent_batch_;
        ModelView<T>& view = tangent.model_;
        view.compact_inertia = model_.compact_inertia;
        view.Xtree = model_.Xtree;
        view.joint_inertia_tolerance = model_.joint_inertia_tolerance;
        view.inertia_stride = model_.inertia_stride;
        view.xtree_stride = model_.xtree_stride;
        view.tolerance_stride = model_.tolerance_stride;
        view.robot_gravity = model_.robot_gravity;
        view.armature = model_.armature;
        view.damping = model_.damping;
        view.friction = model_.friction;
        view.friction_velocity = model_.friction_velocity;
        view.armature_stride = model_.armature_stride;
        view.damping_stride = model_.damping_stride;
        view.friction_stride = model_.friction_stride;
        view.parameter_group = count;
        if (contact_count_ == 0) {
            tangent.clear_contacts();
        } else if (tangent.contact_count_ != contact_count_
            || tangent.contact_host_index_ != contact_host_index_
            || tangent.contact_host_flags_ != contact_host_flags_
            || std::memcmp(tangent.contact_host_placement_.data(), contact_host_placement_.data(),
                   contact_host_placement_.size() * sizeof(SpatialTransform<T>))
                != 0) {
            tangent.attach_contact_arrays(contact_count_, contact_dimension_, contact_host_index_,
                contact_host_flags_, contact_host_placement_);
        }
        tangent.invalidate_computed_state();
        return tangent;
    }

    template <class T> void Batch<T>::copy_external_forces_to(Batch& other, cudaStream_t stream)
    {
        other.has_external_forces_ = has_external_forces_;
        if (!has_external_forces_) {
            return;
        }
        other.ensure_external_force_storage();
        detail::check(cudaMemcpyAsync(other.external_forces_, external_forces_,
                          static_cast<std::size_t>(6) * model_.njoints * batch_size_ * sizeof(T),
                          cudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync external forces D2D");
    }

    template <class T> BatchWorkspaceView<T> Batch<T>::workspace_view()
    {
        BatchWorkspaceView<T> view { batch_size_, model_.njoints, model_.nframes, Xup_, v_, a_, c_,
            f_, pose_, frame_pose_, joint_jacobian_, frame_v_, frame_a_, articulated_inertia_,
            articulated_U_, articulated_bias_, articulated_D_factor_, articulated_D_inverse_scalar_,
            articulated_u_, crba_composite_inertia_, world_transform_, world_subspace_,
            subtree_force_, minv_fcrb_, minv_u_, minv_udinv_, world_v_, world_a_, inertia6_,
            coriolis6_, coord_c0_, coord_dv_, coord_e_, mimic_force_, mimic_scalar_,
            model_owner_->mimic_layout(), com_subtree_mass_, com_subtree_moment_,
            com_subtree_moment_rate_, joint_jacobian_rate_, jvp_tangent_velocity_,
            jvp_tangent_acceleration_, jvp_tangent_force_, vjp_velocity_cotangent_,
            vjp_acceleration_cotangent_, vjp_force_cotangent_, tangent_inertia6_,
            tangent_coriolis6_, contact_view(), contact_count_ > 0, contact_forces_,
            has_contact_force_tangent_ ? contact_force_tangent_.get() : nullptr, contact_force_bar_,
            contact_wrench_, contact_tangent_, contact_motion_ };
        view.constraint_force = constraint_force_;
        view.constraint_base_force = constraint_base_force_;
        view.constraint_offset = constraint_offset_;
        view.constraint_step = constraint_scalars_;
        if (constraint_scalars_ != nullptr) {
            const std::size_t coordinates = static_cast<std::size_t>(model_.nv) * batch_size_;
            view.constraint_base = constraint_scalars_ + coordinates;
            view.constraint_vectors = view.constraint_base + coordinates;
            view.constraint_values
                = view.constraint_vectors + constraint_vector_count * coordinates;
            view.constraint_residual = view.constraint_values
                + 5 * static_cast<std::size_t>(constraint_dimension_) * batch_size_;
            view.constraint_cotangent_residual = view.constraint_residual + batch_size_;
        }
        view.constraint_iterations = constraint_iterations_;
        view.constraint_dense = constraint_dense_;
        view.constraint_dense_size = constraint_dense_size_;
        view.contact_set_device = contact_view_device_;
        view.tree_schedule = model_owner_->tree_schedule_device();
        return view;
    }

    template <class T> void Batch<T>::ensure_constraint_storage()
    {
        if (constraint_force_ != nullptr && constraint_count_ >= contact_count_
            && constraint_dimension_ >= contact_dimension_) {
            return;
        }
        release_constraint_storage();
        const int next_count = contact_count_;
        const int next_dimension = contact_dimension_;
        const std::size_t batch = static_cast<std::size_t>(batch_size_);
        const std::size_t contacts = static_cast<std::size_t>(next_count) * batch;
        auto force = detail::allocate_zeroed_buffer<SpatialForce<T>>(contacts);
        auto base_force = detail::allocate_zeroed_buffer<SpatialForce<T>>(contacts);
        auto offset = detail::allocate_zeroed_buffer<SpatialMotion<T>>(contacts);
        const std::size_t coordinates = static_cast<std::size_t>(model_.nv) * batch;
        auto scalars = detail::allocate_zeroed_buffer<T>((2 + constraint_vector_count) * coordinates
            + 5 * static_cast<std::size_t>(next_dimension) * batch + 2 * batch);
        // One more int: the flag of an unconverged cotangent solve.
        auto iterations = detail::allocate_zeroed_buffer<int>(batch + 1);
        constraint_force_ = std::move(force);
        constraint_base_force_ = std::move(base_force);
        constraint_offset_ = std::move(offset);
        constraint_scalars_ = std::move(scalars);
        constraint_iterations_ = std::move(iterations);
        constraint_count_ = next_count;
        constraint_dimension_ = next_dimension;
    }

    template <class T> void Batch<T>::ensure_constraint_dense_storage(std::size_t size)
    {
        if (constraint_dense_ != nullptr && constraint_dense_size_ >= size) {
            return;
        }
        constraint_dense_.reset();
        constraint_dense_size_ = 0;
        auto buffer = detail::allocate_zeroed_buffer<T>(size * batch_size_);
        constraint_dense_ = std::move(buffer);
        constraint_dense_size_ = size;
    }

    template <class T> T* Batch<T>::ensure_constraint_matrices_storage(std::size_t size)
    {
        if (constraint_matrices_ == nullptr || constraint_matrices_size_ < size) {
            constraint_matrices_.reset();
            constraint_matrices_size_ = 0;
            auto buffer = detail::allocate_zeroed_buffer<T>(size);
            constraint_matrices_ = std::move(buffer);
            constraint_matrices_size_ = size;
        }
        return constraint_matrices_;
    }

    template <class T> T* Batch<T>::constraint_residual_device()
    {
        return constraint_scalars_ == nullptr ? nullptr
                                              : constraint_scalars_
                + (2 + constraint_vector_count) * static_cast<std::size_t>(model_.nv) * batch_size_
                + 5 * static_cast<std::size_t>(constraint_dimension_) * batch_size_;
    }

    template <class T>
    void Batch<T>::download_constraint_status(
        std::vector<int>& iterations, std::vector<T>& residuals)
    {
        if (constraint_iterations_ == nullptr) {
            throw std::logic_error("CUDA download_constraint_status: no constrained call yet");
        }
        iterations.resize(static_cast<std::size_t>(batch_size_));
        residuals.resize(static_cast<std::size_t>(batch_size_));
        detail::check(cudaMemcpy(iterations.data(), constraint_iterations_,
                          iterations.size() * sizeof(int), cudaMemcpyDeviceToHost),
            "cudaMemcpy constraint iterations D2H");
        detail::check(cudaMemcpy(residuals.data(), constraint_residual_device(),
                          residuals.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy constraint residuals D2H");
    }

    template <class T> ContactSetView<T> Batch<T>::contact_view() const
    {
        if (contact_count_ == 0) {
            return { };
        }
        return { contact_count_, contact_dimension_, contact_index_,
            contact_index_ + contact_count_, contact_index_ + 2 * contact_count_, contact_flags_,
            contact_flags_ + contact_count_, contact_placement_ };
    }

    template <class T> void Batch<T>::copy_contacts_to(Batch& other, cudaStream_t stream)
    {
        if (contact_count_ == 0) {
            other.clear_contacts();
            return;
        }
        const bool same = other.contact_count_ == contact_count_
            && other.contact_host_index_ == contact_host_index_
            && other.contact_host_flags_ == contact_host_flags_
            && std::memcmp(other.contact_host_placement_.data(), contact_host_placement_.data(),
                   contact_host_placement_.size() * sizeof(SpatialTransform<T>))
                == 0;
        if (!same) {
            other.attach_contact_arrays(contact_count_, contact_dimension_, contact_host_index_,
                contact_host_flags_, contact_host_placement_);
        }
        const std::size_t bytes
            = static_cast<std::size_t>(contact_dimension_) * batch_size_ * sizeof(T);
        detail::check(cudaMemcpyAsync(other.contact_forces_, contact_forces_, bytes,
                          cudaMemcpyDeviceToDevice, stream),
            "cudaMemcpyAsync contact forces D2D");
        other.has_contact_force_tangent_ = has_contact_force_tangent_;
        if (has_contact_force_tangent_) {
            detail::check(cudaMemcpyAsync(other.contact_force_tangent_, contact_force_tangent_,
                              bytes, cudaMemcpyDeviceToDevice, stream),
                "cudaMemcpyAsync contact force tangents D2D");
        }
    }

    template <class T> void Batch<T>::bind(BatchArray array, T* data)
    {
        if (data == nullptr) {
            unbind(array);
            return;
        }
        const std::size_t index = static_cast<std::size_t>(array);
        const std::size_t size = array_size(array);
        for (std::size_t other = 0; other < bound_.size(); ++other) {
            if (other == index || !bound_[other] || size == 0) {
                continue;
            }
            const BatchArray bound = static_cast<BatchArray>(other);
            const T* begin = array_member(bound);
            const std::less<const T*> pointer_less { };
            if (pointer_less(data, begin + array_size(bound)) && pointer_less(begin, data + size)) {
                throw std::invalid_argument(
                    "CUDA batch: a bound array overlaps another bound array");
            }
        }
        // The batch's own storage first: the lazy allocations test these pointers.
        ensure_array_storage(array);
        detail::DeviceBuffer<T>& member = array_member(array);
        bool* present = presence_flag(array);
        if (!bound_[index]) {
            own_presence_[index] = present != nullptr && *present;
            bound_[index] = true;
        }
        member.bind(data);
        if (present != nullptr) {
            *present = true;
        }
        invalidate_body_state();
    }

    template <class T> void Batch<T>::unbind(BatchArray array)
    {
        const std::size_t index = static_cast<std::size_t>(array);
        if (!bound_[index]) {
            return;
        }
        array_member(array).unbind();
        bound_[index] = false;
        if (bool* present = presence_flag(array)) {
            *present = own_presence_[index];
        }
        invalidate_body_state();
    }

    template <class T> std::size_t Batch<T>::array_dims(BatchArray array) const
    {
        const std::size_t nv = static_cast<std::size_t>(model_.nv);
        switch (array) {
        case BatchArray::q:
            return static_cast<std::size_t>(model_.nq);
        case BatchArray::mass_matrix:
        case BatchArray::inverse_mass_matrix:
        case BatchArray::dtau_dq:
        case BatchArray::dtau_dv:
        case BatchArray::ddq_dq:
        case BatchArray::ddq_dv:
            return nv * nv;
        case BatchArray::jacobian:
        case BatchArray::jacobian_time_derivative:
            return 6 * nv;
        case BatchArray::center_of_mass_jacobian_time_derivative:
            return 3 * nv;
        case BatchArray::center_of_mass:
        case BatchArray::center_of_mass_velocity:
        case BatchArray::center_of_mass_acceleration:
            return 3;
        case BatchArray::external_forces:
        case BatchArray::external_force_tangents:
            return static_cast<std::size_t>(6) * model_.njoints;
        case BatchArray::contact_forces:
        case BatchArray::contact_force_tangents:
        case BatchArray::contact_force_bar:
            return static_cast<std::size_t>(contact_dimension_);
        default:
            return nv;
        }
    }

    template <class T>
    void Batch<T>::upload_inertias(
        const std::vector<SpatialInertia<T>>& inertias, bool validate_physical)
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        if (inertias.size() != bodies * batch_size_) {
            throw std::invalid_argument("CUDA inertias need one entry per body and robot");
        }
        for (const SpatialInertia<T>& inertia : inertias) {
            articulus::detail::check_body_inertia(inertia, validate_physical);
        }
        ensure_inertia_overrides();
        std::vector<CompactInertia<T>> compact(inertias.size());
        std::vector<T> tolerances(inertias.size());
        for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_); ++robot) {
            model_owner_->host_model().joint_inertia_tolerances(
                inertias.data() + robot * bodies, 1, tolerances.data() + robot * bodies, 1);
            for (std::size_t body = 0; body < bodies; ++body) {
                compact[robot * bodies + body]
                    = CompactInertia<T>::from(inertias[robot * bodies + body]);
            }
        }
        detail::copy_to_device(robot_inertia_, compact.data(), compact.size());
        if (model_.xtree_stride != 0) {
            detail::recompute_tolerance_rows(robot_joint_inertia_tolerance_.get(),
                model_.compact_inertia, model_.inertia_stride, model_.Xtree, model_.xtree_stride,
                nullptr, batch_size_, batch_size_, static_cast<int>(bodies),
                tolerance_geometry_.get(), cudaStream_t { });
            detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        } else {
            detail::copy_to_device(
                robot_joint_inertia_tolerance_, tolerances.data(), tolerances.size());
        }
        invalidate_computed_state();
    }

    template <class T>
    void Batch<T>::upload_inertias(const std::vector<int>& robots,
        const std::vector<SpatialInertia<T>>& inertias, bool validate_physical)
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        if (inertias.size() != bodies * robots.size()) {
            throw std::invalid_argument("CUDA inertias need one entry per body and robot");
        }
        for (const SpatialInertia<T>& inertia : inertias) {
            articulus::detail::check_body_inertia(inertia, validate_physical);
        }
        check_robots(robots);
        ensure_inertia_overrides();
        static_assert(sizeof(CompactInertia<T>) == 10 * sizeof(T), "CompactInertia layout");
        const std::size_t inertia_words = bodies * 10;
        RobotStaging staging(robots, inertia_words + bodies);
        T* staged_inertias = staging.values();
        T* staged_tolerances = staged_inertias + robots.size() * inertia_words;
        for (std::size_t i = 0; i < robots.size(); ++i) {
            model_owner_->host_model().joint_inertia_tolerances(
                inertias.data() + i * bodies, 1, staged_tolerances + i * bodies, 1);
            for (std::size_t body = 0; body < bodies; ++body) {
                const CompactInertia<T> compact
                    = CompactInertia<T>::from(inertias[i * bodies + body]);
                std::memcpy(
                    staged_inertias + i * inertia_words + body * 10, &compact, sizeof(compact));
            }
        }
        T* device_staging = staging_device();
        staging.scatter(device_staging,
            { { reinterpret_cast<T*>(robot_inertia_.get()), inertia_words },
                { robot_joint_inertia_tolerance_, bodies } });
        if (model_.xtree_stride != 0 && !robots.empty()) {
            const int* device_robots = reinterpret_cast<const int*>(
                device_staging + robots.size() * (inertia_words + bodies));
            detail::recompute_tolerance_rows(robot_joint_inertia_tolerance_.get(),
                model_.compact_inertia, model_.inertia_stride, model_.Xtree, model_.xtree_stride,
                device_robots, static_cast<int>(robots.size()), batch_size_,
                static_cast<int>(bodies), tolerance_geometry_.get(), cudaStream_t { });
            detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        }
        invalidate_computed_state();
    }

    template <class T> void Batch<T>::upload_placements(const std::vector<SE3<T>>& placements)
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        if (placements.size() != bodies * batch_size_) {
            throw std::invalid_argument("CUDA placements need one entry per body and robot");
        }
        std::vector<SpatialTransform<T>> xtrees;
        xtrees.reserve(placements.size());
        for (const SE3<T>& pose : placements) {
            const SpatialTransform<T> xtree = SpatialTransform<T>::from_pose(pose);
            articulus::detail::check_placement(xtree, "CUDA body placement");
            xtrees.push_back(xtree);
        }
        ensure_placement_overrides();
        detail::copy_to_device(robot_Xtree_, xtrees.data(), xtrees.size());
        if (batch_size_ > 0) {
            detail::recompute_tolerance_rows(robot_joint_inertia_tolerance_.get(),
                model_.compact_inertia, model_.inertia_stride, model_.Xtree, model_.xtree_stride,
                nullptr, batch_size_, batch_size_, static_cast<int>(bodies),
                tolerance_geometry_.get(), cudaStream_t { });
            detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        }
        invalidate_computed_state();
    }

    template <class T>
    void Batch<T>::upload_placements(
        const std::vector<int>& robots, const std::vector<SE3<T>>& placements)
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        if (placements.size() != bodies * robots.size()) {
            throw std::invalid_argument("CUDA placements need one entry per body and robot");
        }
        std::vector<SpatialTransform<T>> xtrees;
        xtrees.reserve(placements.size());
        for (const SE3<T>& pose : placements) {
            const SpatialTransform<T> xtree = SpatialTransform<T>::from_pose(pose);
            articulus::detail::check_placement(xtree, "CUDA body placement");
            xtrees.push_back(xtree);
        }
        check_robots(robots);
        ensure_placement_overrides();
        static_assert(sizeof(SpatialTransform<T>) == 12 * sizeof(T), "SpatialTransform layout");
        const std::size_t xtree_words = bodies * 12;
        RobotStaging staging(robots, xtree_words);
        if (!xtrees.empty()) {
            std::memcpy(
                staging.values(), xtrees.data(), xtrees.size() * sizeof(SpatialTransform<T>));
        }
        T* device_staging = staging_device();
        staging.scatter(
            device_staging, { { reinterpret_cast<T*>(robot_Xtree_.get()), xtree_words } });
        if (!robots.empty()) {
            const int* device_robots
                = reinterpret_cast<const int*>(device_staging + robots.size() * xtree_words);
            detail::recompute_tolerance_rows(robot_joint_inertia_tolerance_.get(),
                model_.compact_inertia, model_.inertia_stride, model_.Xtree, model_.xtree_stride,
                device_robots, static_cast<int>(robots.size()), batch_size_,
                static_cast<int>(bodies), tolerance_geometry_.get(), cudaStream_t { });
            detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        }
        invalidate_computed_state();
    }

    template <class T> void Batch<T>::upload_translations(const std::vector<Vec3<T>>& translations)
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        if (translations.size() != bodies * batch_size_) {
            throw std::invalid_argument("CUDA translations need one entry per body and robot");
        }
        for (const Vec3<T>& offset : translations) {
            articulus::detail::check_finite_vector(offset, "body translation");
        }
        ensure_placement_overrides();
        if (batch_size_ == 0) {
            return;
        }
        static_assert(sizeof(Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
        T* device_staging = staging_device();
        detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        detail::copy_to_device(device_staging, reinterpret_cast<const T*>(translations.data()),
            translations.size() * 3);
        detail::upload_translation_rows(robot_Xtree_.get(), robot_joint_inertia_tolerance_.get(),
            model_.compact_inertia, model_.inertia_stride, device_staging, nullptr, batch_size_,
            batch_size_, static_cast<int>(bodies), tolerance_geometry_.get(), cudaStream_t { });
        detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        invalidate_computed_state();
    }

    template <class T>
    void Batch<T>::upload_translations(
        const std::vector<int>& robots, const std::vector<Vec3<T>>& translations)
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        if (translations.size() != bodies * robots.size()) {
            throw std::invalid_argument("CUDA translations need one entry per body and robot");
        }
        for (const Vec3<T>& offset : translations) {
            articulus::detail::check_finite_vector(offset, "body translation");
        }
        check_robots(robots);
        ensure_placement_overrides();
        if (robots.empty()) {
            return;
        }
        static_assert(sizeof(Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
        const std::size_t words = bodies * 3;
        RobotStaging staging(robots, words);
        std::memcpy(staging.values(), translations.data(), translations.size() * sizeof(Vec3<T>));
        T* device_staging = staging_device();
        const std::size_t value_count = robots.size() * words;
        const std::size_t total_words
            = value_count + (robots.size() * sizeof(int) + sizeof(T) - 1) / sizeof(T);
        detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        detail::copy_to_device(device_staging, staging.values(), total_words);
        const int* device_robots = reinterpret_cast<const int*>(device_staging + value_count);
        detail::upload_translation_rows(robot_Xtree_.get(), robot_joint_inertia_tolerance_.get(),
            model_.compact_inertia, model_.inertia_stride, device_staging, device_robots,
            static_cast<int>(robots.size()), batch_size_, static_cast<int>(bodies),
            tolerance_geometry_.get(), cudaStream_t { });
        detail::check(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize");
        invalidate_computed_state();
    }

    template <class T> void Batch<T>::upload_gravity(const std::vector<Vec3<T>>& gravity)
    {
        if (gravity.size() != static_cast<std::size_t>(batch_size_)) {
            throw std::invalid_argument("CUDA gravity needs one entry per robot");
        }
        for (const Vec3<T>& value : gravity) {
            articulus::detail::check_finite_vector(value, "gravity");
        }
        ensure_gravity_override();
        detail::copy_to_device(robot_gravity_, gravity.data(), gravity.size());
        invalidate_computed_state();
    }

    template <class T>
    void Batch<T>::upload_gravity(
        const std::vector<int>& robots, const std::vector<Vec3<T>>& gravity)
    {
        if (gravity.size() != robots.size()) {
            throw std::invalid_argument("CUDA gravity needs one entry per robot");
        }
        for (const Vec3<T>& value : gravity) {
            articulus::detail::check_finite_vector(value, "gravity");
        }
        check_robots(robots);
        ensure_gravity_override();
        static_assert(sizeof(Vec3<T>) == 3 * sizeof(T), "Vec3 layout");
        RobotStaging staging(robots, 3);
        std::memcpy(staging.values(), gravity.data(), gravity.size() * sizeof(Vec3<T>));
        staging.scatter(staging_device(),
            { { reinterpret_cast<T*>(robot_gravity_.get()), std::size_t { 3 } } });
        invalidate_computed_state();
    }

    template <class T> void Batch<T>::upload_armature(const std::vector<T>& armature)
    {
        upload_joint_values(all_robots(),
            { { &armature, false, "armature", T(0), &robot_armature_, &model_.armature,
                model_owner_->view().armature } },
            model_.armature_stride);
    }

    template <class T>
    void Batch<T>::upload_armature(const std::vector<int>& robots, const std::vector<T>& armature)
    {
        upload_joint_values(robots,
            { { &armature, false, "armature", T(0), &robot_armature_, &model_.armature,
                model_owner_->view().armature } },
            model_.armature_stride);
    }

    template <class T> void Batch<T>::upload_damping(const std::vector<T>& damping)
    {
        upload_joint_values(all_robots(),
            { { &damping, false, "damping", T(0), &robot_damping_, &model_.damping,
                model_owner_->view().damping } },
            model_.damping_stride);
    }

    template <class T>
    void Batch<T>::upload_damping(const std::vector<int>& robots, const std::vector<T>& damping)
    {
        upload_joint_values(robots,
            { { &damping, false, "damping", T(0), &robot_damping_, &model_.damping,
                model_owner_->view().damping } },
            model_.damping_stride);
    }

    template <class T>
    void Batch<T>::upload_friction(const std::vector<int>& robots, const std::vector<T>& friction,
        const std::vector<T>& velocity_scale)
    {
        const ModelView<T> shared = model_owner_->view();
        upload_joint_values(robots,
            { { &friction, false, "friction", T(0), &robot_friction_, &model_.friction,
                  shared.friction },
                { &velocity_scale, true, "friction velocity scale", T(1), &robot_friction_velocity_,
                    &model_.friction_velocity, shared.friction_velocity } },
            model_.friction_stride);
    }

    template <class T> void Batch<T>::clear_parameter_overrides()
    {
        robot_inertia_.reset();
        robot_Xtree_.reset();
        robot_joint_inertia_tolerance_.reset();
        robot_gravity_.reset();
        robot_armature_.reset();
        robot_damping_.reset();
        robot_friction_.reset();
        robot_friction_velocity_.reset();
        robot_inertia_ = nullptr;
        robot_Xtree_ = nullptr;
        robot_joint_inertia_tolerance_ = nullptr;
        robot_gravity_ = nullptr;
        robot_armature_ = nullptr;
        robot_damping_ = nullptr;
        robot_friction_ = nullptr;
        robot_friction_velocity_ = nullptr;
        const ModelView<T> shared = model_owner_->view();
        model_.armature = shared.armature;
        model_.damping = shared.damping;
        model_.friction = shared.friction;
        model_.friction_velocity = shared.friction_velocity;
        model_.armature_stride = 0;
        model_.damping_stride = 0;
        model_.friction_stride = 0;
        model_.compact_inertia = shared.compact_inertia;
        model_.Xtree = shared.Xtree;
        model_.joint_inertia_tolerance = shared.joint_inertia_tolerance;
        model_.inertia_stride = 0;
        model_.xtree_stride = 0;
        model_.tolerance_stride = 0;
        model_.robot_gravity = nullptr;
        share_parameters_with_tree_batch();
        invalidate_computed_state();
    }

    template <class T> std::size_t Batch<T>::parameter_override_bytes() const
    {
        const std::size_t entries = static_cast<std::size_t>(model_.njoints) * batch_size_;
        return (robot_inertia_ != nullptr ? entries * sizeof(CompactInertia<T>) : 0)
            + (robot_Xtree_ != nullptr ? entries * sizeof(SpatialTransform<T>) : 0)
            + (robot_joint_inertia_tolerance_ != nullptr ? entries * sizeof(T) : 0)
            + (robot_gravity_ != nullptr ? batch_size_ * sizeof(Vec3<T>) : 0)
            + joint_value_arrays() * static_cast<std::size_t>(model_.nv) * batch_size_ * sizeof(T);
    }

    template <class T> void Batch<T>::upload_external_forces(const std::vector<T>& forces)
    {
        const std::size_t count = static_cast<std::size_t>(6) * model_.njoints * batch_size_;
        if (forces.size() != count) {
            throw std::invalid_argument("CUDA external-force input has an incorrect size");
        }
        ensure_external_force_storage();
        detail::copy_to_device(external_forces_, forces.data(), count);
        has_external_forces_ = count != 0;
        generalized_accelerations_valid_ = false;
    }

    template <class T> T* Batch<T>::external_forces_upload_device()
    {
        ensure_external_force_storage();
        has_external_forces_ = true;
        generalized_accelerations_valid_ = false;
        return external_forces_;
    }

    template <class T> void Batch<T>::upload_contacts(const ContactSet<T>& set, bool reallocate)
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (set.num_bodies() != model_.njoints) {
            throw std::invalid_argument("ContactSet was built for another model");
        }
#endif
        const ContactSetView<T> view = set.view();
        std::vector<std::int32_t> index(static_cast<std::size_t>(3) * view.count);
        std::vector<std::uint8_t> flags(static_cast<std::size_t>(2) * view.count);
        std::vector<SpatialTransform<T>> placement(view.placement, view.placement + view.count);
        for (int contact = 0; contact < view.count; ++contact) {
            index[contact] = view.frame[contact];
            index[view.count + contact] = view.body[contact];
            index[2 * view.count + contact] = view.offset[contact];
            flags[contact] = view.kind[contact];
            flags[view.count + contact] = view.reference[contact];
        }
        unbind_contact_arrays();
        if (reallocate) {
            free_contact_storage();
        }
        attach_contact_arrays(view.count, view.force_dimension, index, flags, placement);
    }

    template <class T> void Batch<T>::download_contact_force_bar(std::vector<T>& values) const
    {
        values.resize(static_cast<std::size_t>(contact_dimension_) * batch_size_);
        if (values.empty()) {
            return;
        }
        detail::check(cudaMemcpy(values.data(), contact_force_bar_, values.size() * sizeof(T),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy D2H");
    }

    template <class T> void Batch<T>::upload_dq(const std::vector<T>& values)
    {
        require_coordinate_values(values, "dq");
        ensure_jvp_input_storage();
        detail::copy_to_device(
            dq_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T> void Batch<T>::upload_dv(const std::vector<T>& values)
    {
        require_coordinate_values(values, "dv");
        ensure_jvp_input_storage();
        detail::copy_to_device(
            dv_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T> void Batch<T>::upload_da(const std::vector<T>& values)
    {
        require_coordinate_values(values, "da");
        ensure_jvp_input_storage();
        detail::copy_to_device(
            da_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T> void Batch<T>::upload_dtau(const std::vector<T>& values)
    {
        require_coordinate_values(values, "dtau");
        ensure_jvp_input_storage();
        detail::copy_to_device(
            dtau_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T> void Batch<T>::upload_external_force_tangent(const std::vector<T>& forces)
    {
        const std::size_t count = static_cast<std::size_t>(6) * model_.njoints * batch_size_;
        if (forces.size() != count) {
            throw std::invalid_argument("CUDA external-force-tangent input has an incorrect size");
        }
        ensure_external_force_tangent_storage();
        detail::copy_to_device(external_force_tangent_, forces.data(), count);
        has_external_force_tangent_ = count != 0;
    }

    template <class T> T* Batch<T>::rnea_jvp_dtau_device()
    {
        if (rnea_jvp_dtau_ == nullptr) {
            rnea_jvp_dtau_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return rnea_jvp_dtau_;
    }

    template <class T> T* Batch<T>::mass_matvec_Mx_device()
    {
        if (mass_matvec_Mx_ == nullptr) {
            mass_matvec_Mx_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return mass_matvec_Mx_;
    }

    template <class T> T* Batch<T>::aba_jvp_da_device()
    {
        if (aba_jvp_da_ == nullptr) {
            aba_jvp_da_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return aba_jvp_da_;
    }

    template <class T> T* Batch<T>::inverse_mass_matvec_z_device()
    {
        if (inverse_mass_matvec_z_ == nullptr) {
            inverse_mass_matvec_z_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return inverse_mass_matvec_z_;
    }

    template <class T> void Batch<T>::upload_tau_bar(const std::vector<T>& values)
    {
        require_coordinate_values(values, "tau_bar");
        ensure_vjp_input_storage();
        detail::copy_to_device(
            vjp_tau_bar_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T> void Batch<T>::upload_a_bar(const std::vector<T>& values)
    {
        require_coordinate_values(values, "a_bar");
        ensure_vjp_input_storage();
        detail::copy_to_device(
            vjp_a_bar_, values.data(), static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T>
    const int* Batch<T>::frame_list_device(const std::vector<int>& frames, cudaStream_t stream)
    {
        auto found = frame_lists_.find(frames);
        if (found == frame_lists_.end()) {
            for (const int frame : frames) {
                if (frame < 0 || frame >= model_.nframes) {
                    throw std::out_of_range("CUDA frame index is out of range");
                }
            }
            // Layout: [frames (F), union support (S), chain_offsets (F+1), chain_bodies
            // (...)].
            std::vector<int> list(frames);
            list.resize(frames.size() + static_cast<std::size_t>(model_.njoints));
            const Model<T>& host = model_owner_->host_model();
            const ModelView<T> view = host.view();
            const int count = articulus::detail::algorithm_core::frame_support(
                frames.data(), static_cast<int>(frames.size()), model_.njoints,
                [&](int body) { return view.parent[body]; },
                [&](int frame) { return view.frames[frame].parent_body; },
                list.data() + frames.size());
            const std::size_t prefix = frames.size() + static_cast<std::size_t>(count);
            list.resize(prefix);
            std::vector<int> chain_offsets(frames.size() + 1);
            std::vector<int> chain_bodies(frames.size() * static_cast<std::size_t>(model_.njoints));
            articulus::detail::algorithm_core::build_frame_chains(
                frames.data(), static_cast<int>(frames.size()),
                [&](int body) { return view.parent[body]; },
                [&](int frame) { return view.frames[frame].parent_body; }, chain_offsets.data(),
                chain_bodies.data());
            const int total_chain = chain_offsets[frames.size()];
            list.insert(list.end(), chain_offsets.begin(), chain_offsets.end());
            list.insert(list.end(), chain_bodies.begin(), chain_bodies.begin() + total_chain);
            detail::DeviceBuffer<int> device = detail::allocate_buffer<int>(list.size());
            if (!list.empty()) {
                detail::check(cudaMemcpyAsync(device.get(), list.data(), list.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync frame list H2D");
            }
            found = frame_lists_.emplace(frames, SupportList { std::move(device), count }).first;
        }
        frame_support_count_ = found->second.count;
        return found->second.device;
    }

    template <class T> const int* Batch<T>::body_support_device(int body, cudaStream_t stream)
    {
        auto found = body_supports_.find(body);
        if (found == body_supports_.end()) {
            if (body < 0 || body >= model_.njoints) {
                throw std::out_of_range("CUDA body index is out of range");
            }
            std::vector<int> list(static_cast<std::size_t>(model_.njoints));
            const Model<T>& host = model_owner_->host_model();
            const ModelView<T> view = host.view();
            const int count = articulus::detail::algorithm_core::frame_support(
                &body, 1, model_.njoints, [&](int index) { return view.parent[index]; },
                [](int index) { return index; }, list.data());
            detail::DeviceBuffer<int> device = detail::allocate_buffer<int>(list.size());
            if (!list.empty()) {
                detail::check(cudaMemcpyAsync(device.get(), list.data(), list.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync body support H2D");
            }
            found = body_supports_.emplace(body, SupportList { std::move(device), count }).first;
        }
        body_support_count_ = found->second.count;
        return found->second.device;
    }

    template <class T>
    const int* Batch<T>::body_list_device(const std::vector<int>& bodies, cudaStream_t stream)
    {
        auto found = body_lists_.find(bodies);
        if (found == body_lists_.end()) {
            for (const int body : bodies) {
                if (body < 0 || body >= model_.njoints) {
                    throw std::out_of_range("CUDA body index is out of range");
                }
            }
            // Layout: [bodies (B), union support (S), chain_offsets (B+1), chain_bodies
            // (...)].
            std::vector<int> list(bodies);
            list.resize(bodies.size() + static_cast<std::size_t>(model_.njoints));
            const Model<T>& host = model_owner_->host_model();
            const ModelView<T> view = host.view();
            const int count = articulus::detail::algorithm_core::build_body_support(
                bodies.data(), static_cast<int>(bodies.size()), model_.njoints,
                [&](int body) { return view.parent[body]; }, list.data() + bodies.size());
            const std::size_t prefix = bodies.size() + static_cast<std::size_t>(count);
            list.resize(prefix);
            std::vector<int> chain_offsets(bodies.size() + 1);
            std::vector<int> chain_bodies(bodies.size() * static_cast<std::size_t>(model_.njoints));
            articulus::detail::algorithm_core::build_body_chains(
                bodies.data(), static_cast<int>(bodies.size()),
                [&](int body) { return view.parent[body]; }, chain_offsets.data(),
                chain_bodies.data());
            const int total_chain = chain_offsets[bodies.size()];
            list.insert(list.end(), chain_offsets.begin(), chain_offsets.end());
            list.insert(list.end(), chain_bodies.begin(), chain_bodies.begin() + total_chain);
            detail::DeviceBuffer<int> device = detail::allocate_buffer<int>(list.size());
            if (!list.empty()) {
                detail::check(cudaMemcpyAsync(device.get(), list.data(), list.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                    "cudaMemcpyAsync body list H2D");
            }
            found = body_lists_.emplace(bodies, SupportList { std::move(device), count }).first;
        }
        body_support_count_ = found->second.count;
        return found->second.device;
    }

    template <class T> T* Batch<T>::rnea_vjp_q_bar_device()
    {
        if (rnea_vjp_q_bar_ == nullptr) {
            rnea_vjp_q_bar_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return rnea_vjp_q_bar_;
    }

    template <class T> T* Batch<T>::rnea_vjp_v_bar_device()
    {
        if (rnea_vjp_v_bar_ == nullptr) {
            rnea_vjp_v_bar_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return rnea_vjp_v_bar_;
    }

    template <class T> T* Batch<T>::rnea_vjp_a_bar_device()
    {
        if (rnea_vjp_a_bar_ == nullptr) {
            rnea_vjp_a_bar_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return rnea_vjp_a_bar_;
    }

    template <class T> T* Batch<T>::aba_vjp_tau_bar_device()
    {
        if (aba_vjp_tau_bar_ == nullptr) {
            aba_vjp_tau_bar_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return aba_vjp_tau_bar_;
    }

    template <class T> T* Batch<T>::aba_vjp_q_bar_device()
    {
        if (aba_vjp_q_bar_ == nullptr) {
            aba_vjp_q_bar_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return aba_vjp_q_bar_;
    }

    template <class T> T* Batch<T>::aba_vjp_v_bar_device()
    {
        if (aba_vjp_v_bar_ == nullptr) {
            aba_vjp_v_bar_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return aba_vjp_v_bar_;
    }

    template <class T> T* Batch<T>::vjp_discard_device()
    {
        if (vjp_discard_ == nullptr) {
            vjp_discard_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(model_.nv) * batch_size_);
        }
        return vjp_discard_;
    }

    template <class T> void Batch<T>::ensure_inverse_mass_matvec_vjp_scratch_storage()
    {
        if (inverse_mass_matvec_vjp_zero_v_ != nullptr) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
        inverse_mass_matvec_vjp_zero_v_ = detail::allocate_zeroed_buffer<T>(count);
        inverse_mass_matvec_vjp_y_bar_ = detail::allocate_buffer<T>(count);
        mass_matvec_vjp_q_bar_ = detail::allocate_buffer<T>(count);
        mass_matvec_vjp_x_bar_ = detail::allocate_buffer<T>(count);
        inverse_mass_matvec_vjp_q_bar_ = detail::allocate_buffer<T>(count);
        inverse_mass_matvec_vjp_x_bar_ = detail::allocate_buffer<T>(count);
        inverse_mass_matvec_vjp_tau0_ = detail::allocate_buffer<T>(count);
    }

    template <class T>
    void Batch<T>::upload_inverse_mass_matvec_vjp_y_bar(const std::vector<T>& values)
    {
        require_coordinate_values(values, "inverse_mass_matvec_vjp y_bar");
        ensure_inverse_mass_matvec_vjp_scratch_storage();
        detail::copy_to_device(inverse_mass_matvec_vjp_y_bar_, values.data(),
            static_cast<std::size_t>(model_.nv) * batch_size_);
    }

    template <class T> void Batch<T>::download(const T* source, T* output) const
    {
        const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
        if (count == 0) {
            return;
        }
        detail::check(cudaMemcpy(output, source, count * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy JVP output D2H");
    }

    template <class T> T* Batch<T>::scratch_device(int slot, std::size_t count)
    {
        if (slot < 0 || slot >= scratch_slots) {
            throw std::out_of_range("CUDA scratch slot is out of range");
        }
        const auto index = static_cast<std::size_t>(slot);
        if (count > scratch_capacity_[index]) {
            scratch_[index].reset();
            scratch_[index] = nullptr; // not dangling if the allocation below throws
            scratch_capacity_[index] = 0;
            scratch_[index] = detail::allocate_buffer<T>(count);
            scratch_capacity_[index] = count;
        }
        return scratch_[index];
    }

    template <class T>
    void Batch<T>::download_aba_derivatives(
        std::vector<T>& ddq_dq, std::vector<T>& ddq_dv, std::vector<T>& ddq_dtau) const
    {
        download_matrix(ddq_dq, ddq_dq_, aba_derivatives_valid_, "da/dq");
        download_matrix(ddq_dv, ddq_dv_, aba_derivatives_valid_, "da/dv");
        download_matrix(ddq_dtau, minv_, aba_derivatives_valid_, "da/dtau");
    }

    template <class T> void Batch<T>::download_body_poses(std::vector<SE3<T>>& poses) const
    {
        const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
        poses.resize(count);
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!body_poses_valid_) {
            throw std::logic_error("No batched body poses have been computed");
        }
#endif
        detail::check(
            cudaMemcpy(poses.data(), pose_, count * sizeof(SE3<T>), cudaMemcpyDeviceToHost),
            "cudaMemcpy body poses D2H");
        to_robot_major(poses, static_cast<std::size_t>(model_.njoints), batch_size_);
    }

    template <class T> void Batch<T>::download_frame_poses(std::vector<SE3<T>>& poses) const
    {
        const std::size_t count = static_cast<std::size_t>(model_.nframes) * batch_size_;
        poses.resize(count);
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!frame_poses_valid_) {
            throw std::logic_error("No batched frame poses have been computed");
        }
#endif
        detail::check(
            cudaMemcpy(poses.data(), frame_pose_, count * sizeof(SE3<T>), cudaMemcpyDeviceToHost),
            "cudaMemcpy frame poses D2H");
        to_robot_major(poses, static_cast<std::size_t>(model_.nframes), batch_size_);
    }

    template <class T> void Batch<T>::download_jacobian(std::vector<T>& output) const
    {
        output.resize(static_cast<std::size_t>(6) * model_.nv * batch_size_);
        download_jacobian(output.data());
    }

    template <class T> void Batch<T>::download_jacobian(T* output) const
    {
        const std::size_t count = static_cast<std::size_t>(6) * model_.nv * batch_size_;
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!jacobian_valid_) {
            throw std::logic_error("No batched Jacobian has been computed");
        }
#endif
        detail::check(cudaMemcpy(output, jacobian_, count * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy Jacobian D2H");
    }

    template <class T> void Batch<T>::download_mass_matrix(std::vector<T>& output) const
    {
        output.resize(static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_);
        download_mass_matrix(output.data());
    }

    template <class T> void Batch<T>::download_mass_matrix(T* output) const
    {
        const std::size_t count = static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_;
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!mass_matrix_valid_) {
            throw std::logic_error("No batched mass matrix has been computed");
        }
#endif
        detail::check(cudaMemcpy(output, mass_matrix_, count * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy mass matrix D2H");
    }

    template <class T>
    void Batch<T>::download_matrix(
        std::vector<T>& output, const T* source, bool valid, const char* label) const
    {
        output.resize(matrix_count());
        download_matrix(output.data(), source, valid, label);
    }

    template <class T>
    void Batch<T>::download_matrix(T* output, const T* source, bool valid, const char* label) const
    {
        const std::size_t count = matrix_count();
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (count != 0 && !valid) {
            throw std::logic_error(std::string("No batched ") + label + " has been computed");
        }
#else
        (void)valid;
        (void)label;
#endif
        if (count == 0) {
            return;
        }
        detail::check(cudaMemcpy(output, source, count * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy derivative D2H");
    }

    template <class T> void Batch<T>::upload_state(const articulus::BatchState<T>& state)
    {
        validate_state(state);
        detail::copy_to_device(q_, state.q.data(), state.q.size());
        detail::copy_to_device(v_device_, state.v.data(), state.v.size());
        detail::copy_to_device(a_device_, state.a.data(), state.a.size());
        invalidate_computed_state();
    }

    template <class T> void Batch<T>::download_state(articulus::BatchState<T>& state) const
    {
        validate_state(state);
        if (state.q.empty() && state.v.empty() && state.a.empty() && state.tau.empty()) {
            return;
        }
        detail::check(
            cudaMemcpy(state.q.data(), q_, state.q.size() * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy q D2H");
        detail::check(cudaMemcpy(state.v.data(), v_device_, state.v.size() * sizeof(T),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy v D2H");
        detail::check(cudaMemcpy(state.a.data(), a_device_, state.a.size() * sizeof(T),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy a D2H");
        detail::check(cudaMemcpy(state.tau.data(), tau_, state.tau.size() * sizeof(T),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy tau D2H");
    }

    template <class T> void Batch<T>::download_tau(articulus::BatchState<T>& state) const
    {
        validate_state(state);
        if (state.tau.empty()) {
            return;
        }
        detail::check(cudaMemcpy(state.tau.data(), tau_, state.tau.size() * sizeof(T),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy D2H");
    }

    template <class T> void Batch<T>::download_accelerations(articulus::BatchState<T>& state) const
    {
        validate_state(state);
        if (state.a.empty()) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!generalized_accelerations_valid_) {
            throw std::logic_error("No batched generalized accelerations have been computed");
        }
#endif
        detail::check(cudaMemcpy(state.a.data(), a_device_, state.a.size() * sizeof(T),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy accelerations D2H");
    }

    template <class T> void Batch<T>::download_tau(T* output) const
    {
        const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
        if (count == 0) {
            return;
        }
        detail::check(
            cudaMemcpy(output, tau_, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }

    template <class T> void Batch<T>::download_accelerations(T* output) const
    {
        const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!generalized_accelerations_valid_) {
            throw std::logic_error("No batched generalized accelerations have been computed");
        }
#endif
        detail::check(cudaMemcpy(output, a_device_, count * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy accelerations D2H");
    }

    template <class T> int Batch<T>::checked_batch_size(int value)
    {
        if (value < 0) {
            throw std::invalid_argument("CUDA batch size cannot be negative");
        }
        return value;
    }

    template <class T> void Batch<T>::validate_state(const articulus::BatchState<T>& state) const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        state.validate();
        if (state.batch_size != batch_size_) {
            throw std::invalid_argument("CUDA batch size does not match BatchState");
        }
        if (state.nq != model_.nq || state.nv != model_.nv) {
            throw std::invalid_argument("CUDA batch state dimensions do not match DeviceModel");
        }
#else
        (void)state;
#endif
    }

    template <class T> void Batch<T>::ensure_frame_pose_storage()
    {
        if (frame_pose_ == nullptr) {
            frame_pose_ = detail::allocate_buffer<SE3<T>>(
                static_cast<std::size_t>(model_.nframes) * batch_size_);
        }
    }

    template <class T> void Batch<T>::share_parameters_with_tree_batch()
    {
        if (tree_batch_ != nullptr) {
            tree_batch_->model_.compact_inertia = model_.compact_inertia;
            tree_batch_->model_.Xtree = model_.Xtree;
            tree_batch_->model_.joint_inertia_tolerance = model_.joint_inertia_tolerance;
            tree_batch_->model_.inertia_stride = model_.inertia_stride;
            tree_batch_->model_.xtree_stride = model_.xtree_stride;
            tree_batch_->model_.tolerance_stride = model_.tolerance_stride;
            tree_batch_->model_.robot_gravity = model_.robot_gravity;
            tree_batch_->invalidate_computed_state();
        }
    }

    template <class T> void Batch<T>::check_robots(const std::vector<int>& robots) const
    {
        std::vector<bool> seen(static_cast<std::size_t>(batch_size_));
        for (const int robot : robots) {
            if (robot < 0 || robot >= batch_size_) {
                throw std::invalid_argument("CUDA robot index is out of range");
            }
            if (seen[static_cast<std::size_t>(robot)]) {
                throw std::invalid_argument("CUDA robot index is repeated");
            }
            seen[static_cast<std::size_t>(robot)] = true;
        }
    }

    template <class T> T* Batch<T>::staging_device()
    {
        if (staging_ == nullptr) {
            const std::size_t batch = static_cast<std::size_t>(batch_size_);
            const std::size_t words = std::max({ static_cast<std::size_t>(model_.njoints) * 12,
                std::size_t { 3 }, static_cast<std::size_t>(model_.nv) * 2 });
            staging_ = detail::allocate_buffer<T>(
                batch * words + (batch * sizeof(int) + sizeof(T) - 1) / sizeof(T));
        }
        return staging_;
    }

    template <class T> void Batch<T>::ensure_tolerance_overrides()
    {
        if (robot_joint_inertia_tolerance_ != nullptr) {
            return;
        }
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        const std::size_t entries = bodies * batch_size_;
        const Model<T>& host = model_owner_->host_model();
        const ModelView<T> view = host.view();
        std::vector<T> tolerances(entries);
        for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_); ++robot) {
            std::copy_n(view.joint_inertia_tolerance, bodies, tolerances.begin() + robot * bodies);
        }
        robot_joint_inertia_tolerance_ = detail::allocate_buffer<T>(entries);
        detail::copy_to_device(robot_joint_inertia_tolerance_, tolerances.data(), entries);
        if (tolerance_geometry_ == nullptr) {
            const std::vector<T> geometry = host.joint_inertia_tolerance_geometry();
            tolerance_geometry_ = detail::allocate_buffer<T>(geometry.size());
            detail::copy_to_device(tolerance_geometry_, geometry.data(), geometry.size());
        }
        model_.joint_inertia_tolerance = robot_joint_inertia_tolerance_;
        model_.tolerance_stride = bodies;
        share_parameters_with_tree_batch();
    }

    template <class T> void Batch<T>::ensure_inertia_overrides()
    {
        if (robot_inertia_ != nullptr) {
            return;
        }
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        const std::size_t entries = bodies * batch_size_;
        const Model<T>& host = model_owner_->host_model();
        const ModelView<T> view = host.view();
        const std::vector<CompactInertia<T>> compact
            = detail::compact_inertias(view.inertia, bodies);
        std::vector<CompactInertia<T>> inertias(entries);
        for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_); ++robot) {
            std::copy_n(compact.begin(), bodies, inertias.begin() + robot * bodies);
        }
        robot_inertia_ = detail::allocate_buffer<CompactInertia<T>>(entries);
        detail::copy_to_device(robot_inertia_, inertias.data(), entries);
        model_.compact_inertia = robot_inertia_;
        model_.inertia_stride = bodies;
        ensure_tolerance_overrides();
        share_parameters_with_tree_batch();
    }

    template <class T> void Batch<T>::ensure_placement_overrides()
    {
        if (robot_Xtree_ != nullptr) {
            return;
        }
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        const std::size_t entries = bodies * batch_size_;
        const Model<T>& host = model_owner_->host_model();
        const ModelView<T> view = host.view();
        std::vector<SpatialTransform<T>> xtrees(entries);
        for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_); ++robot) {
            std::copy_n(view.Xtree, bodies, xtrees.begin() + robot * bodies);
        }
        robot_Xtree_ = detail::allocate_buffer<SpatialTransform<T>>(entries);
        detail::copy_to_device(robot_Xtree_, xtrees.data(), entries);
        model_.Xtree = robot_Xtree_;
        model_.xtree_stride = bodies;
        ensure_tolerance_overrides();
        share_parameters_with_tree_batch();
    }

    template <class T> std::size_t Batch<T>::joint_value_arrays() const
    {
        return static_cast<std::size_t>(robot_armature_ != nullptr)
            + static_cast<std::size_t>(robot_damping_ != nullptr)
            + static_cast<std::size_t>(robot_friction_ != nullptr)
            + static_cast<std::size_t>(robot_friction_velocity_ != nullptr);
    }

    template <class T> std::vector<int> Batch<T>::all_robots() const
    {
        std::vector<int> robots(static_cast<std::size_t>(batch_size_));
        for (int robot = 0; robot < batch_size_; ++robot) {
            robots[static_cast<std::size_t>(robot)] = robot;
        }
        return robots;
    }

    template <class T>
    void Batch<T>::upload_joint_values(const std::vector<int>& robots,
        std::initializer_list<JointValues> arrays, std::size_t& stride)
    {
        const std::size_t nv = static_cast<std::size_t>(model_.nv);
        for (const JointValues& array : arrays) {
            if (array.values->size() != nv * robots.size()) {
                throw std::invalid_argument(std::string("CUDA joint ") + array.name
                    + " needs one entry per velocity coordinate and robot");
            }
            for (std::size_t i = 0; i < nv * robots.size(); ++i) {
                const T value = (*array.values)[i];
                if (!std::isfinite(value) || value < T(0) || (array.positive && value == T(0))) {
                    throw std::invalid_argument(
                        std::string("CUDA joint ") + array.name + " has an invalid value");
                }
            }
        }
        check_robots(robots);
        if (nv == 0 || robots.empty()) {
            return;
        }
        ensure_joint_values(arrays, stride);
        RobotStaging staging(robots, nv * arrays.size());
        T* staged = staging.values();
        for (const JointValues& array : arrays) {
            for (std::size_t i = 0; i < robots.size(); ++i) {
                for (std::size_t coordinate = 0; coordinate < nv; ++coordinate) {
                    staged[i * nv + coordinate] = (*array.values)[i * nv + coordinate];
                }
            }
            staged += robots.size() * nv;
        }
        if (arrays.size() == 1) {
            staging.scatter(staging_device(), { { *arrays.begin()->robot_array, nv } });
        } else {
            staging.scatter(staging_device(),
                { { *arrays.begin()->robot_array, nv },
                    { *(arrays.begin() + 1)->robot_array, nv } });
        }
        invalidate_computed_state();
    }

    template <class T>
    void Batch<T>::ensure_joint_values(
        std::initializer_list<JointValues> arrays, std::size_t& stride)
    {
        const std::size_t nv = static_cast<std::size_t>(model_.nv);
        for (const JointValues& array : arrays) {
            if (*array.robot_array != nullptr) {
                continue;
            }
            const std::size_t entries = nv * batch_size_;
            *array.robot_array = detail::allocate_buffer<T>(entries);
            std::vector<T> initial(entries, array.unset);
            if (array.shared != nullptr) {
                const std::vector<T>& model_values = joint_values_of(array.shared);
                for (std::size_t robot = 0; robot < static_cast<std::size_t>(batch_size_);
                    ++robot) {
                    std::copy(
                        model_values.begin(), model_values.end(), initial.begin() + robot * nv);
                }
            }
            detail::copy_to_device(*array.robot_array, initial.data(), entries);
            *array.view = *array.robot_array;
        }
        stride = nv;
    }

    template <class T>
    void Batch<T>::upload_joint_values_device(const int* robots, int count,
        std::initializer_list<JointValues> arrays, std::initializer_list<const T*> sources,
        std::size_t& stride, cudaStream_t stream)
    {
        check_device_rows(robots, count);
        if (model_.nv == 0) {
            return;
        }
        ensure_joint_values(arrays, stride);
        const T* const* source = sources.begin();
        for (const JointValues& array : arrays) {
            detail::scatter_robot_rows(
                array.robot_array->get(), *source++, robots, count, model_.nv, batch_size_, stream);
        }
        invalidate_computed_state();
    }

    template <class T> void Batch<T>::check_device_rows(const int* robots, int count) const
    {
        if (count < 0 || (robots == nullptr && count != batch_size_)) {
            throw std::invalid_argument(
                "CUDA device-side upload needs one row per robot, or robot indices");
        }
    }

    template <class T> const std::vector<T>& Batch<T>::joint_values_of(const T* shared) const
    {
        const Model<T>& host = model_owner_->host_model();
        const ModelView<T> view = model_owner_->view();
        return shared == view.armature ? host.armature()
            : shared == view.damping   ? host.damping()
            : shared == view.friction  ? host.friction()
                                       : host.friction_velocity();
    }

    template <class T> void Batch<T>::ensure_gravity_override()
    {
        if (robot_gravity_ != nullptr) {
            return;
        }
        const std::vector<Vec3<T>> nominal(static_cast<std::size_t>(batch_size_), model_.gravity);
        robot_gravity_ = detail::allocate_buffer<Vec3<T>>(nominal.size());
        detail::copy_to_device(robot_gravity_, nominal.data(), nominal.size());
        model_.robot_gravity = robot_gravity_;
        share_parameters_with_tree_batch();
    }

    template <class T>
    void Batch<T>::attach_contact_arrays(int count, int dimension,
        const std::vector<std::int32_t>& index, const std::vector<std::uint8_t>& flags,
        const std::vector<SpatialTransform<T>>& placement)
    {
        detach_contacts();
        if (count == 0) {
            return;
        }
        if (count > contact_capacity_count_) {
            contact_index_.reset();
            contact_flags_.reset();
            contact_placement_.reset();
            // Not dangling, and reallocated next time, if an allocation below throws.
            contact_index_ = nullptr;
            contact_flags_ = nullptr;
            contact_placement_ = nullptr;
            contact_capacity_count_ = 0;
            contact_index_ = detail::allocate_buffer<std::int32_t>(index.size());
            contact_flags_ = detail::allocate_buffer<std::uint8_t>(flags.size());
            contact_placement_ = detail::allocate_buffer<SpatialTransform<T>>(placement.size());
            contact_capacity_count_ = count;
        }
        const std::size_t values = static_cast<std::size_t>(dimension) * batch_size_;
        if (dimension > contact_capacity_dimension_) {
            contact_forces_.reset();
            contact_force_tangent_.reset();
            contact_force_bar_.reset();
            contact_forces_ = nullptr;
            contact_force_tangent_ = nullptr;
            contact_force_bar_ = nullptr;
            contact_capacity_dimension_ = 0;
            contact_forces_ = detail::allocate_buffer<T>(values);
            contact_force_tangent_ = detail::allocate_buffer<T>(values);
            contact_force_bar_ = detail::allocate_buffer<T>(values);
            contact_capacity_dimension_ = dimension;
        }
        contact_count_ = count;
        contact_dimension_ = dimension;
        contact_host_index_ = index;
        contact_host_flags_ = flags;
        contact_host_placement_ = placement;
        detail::copy_to_device(contact_index_, index.data(), index.size());
        detail::copy_to_device(contact_flags_, flags.data(), flags.size());
        detail::copy_to_device(contact_placement_, placement.data(), placement.size());
        if (contact_view_device_ == nullptr) {
            contact_view_device_ = detail::allocate_buffer<ContactSetView<T>>(1);
        }
        const ContactSetView<T> view = contact_view();
        detail::copy_to_device(contact_view_device_, &view, 1);
        for (T* array :
            { contact_forces_.get(), contact_force_tangent_.get(), contact_force_bar_.get() }) {
            detail::check(cudaMemset(array, 0, values * sizeof(T)), "cudaMemset contact values");
        }
        if (contact_wrench_ == nullptr) {
            const std::size_t bodies = static_cast<std::size_t>(model_.njoints) * batch_size_;
            contact_wrench_ = detail::allocate_buffer<SpatialForce<T>>(bodies);
            contact_tangent_ = detail::allocate_buffer<SpatialForce<T>>(bodies);
            contact_motion_ = detail::allocate_buffer<SpatialMotion<T>>(bodies);
        }
        // Forces in world coordinates read the bodies' transforms from the world.
        ensure_world_transform_storage();
        generalized_accelerations_valid_ = false;
    }

    template <class T> void Batch<T>::release_constraint_storage()
    {
        constraint_force_.reset();
        constraint_base_force_.reset();
        constraint_offset_.reset();
        constraint_scalars_.reset();
        constraint_iterations_.reset();
        constraint_force_ = nullptr;
        constraint_base_force_ = nullptr;
        constraint_offset_ = nullptr;
        constraint_scalars_ = nullptr;
        constraint_iterations_ = nullptr;
        constraint_count_ = 0;
        constraint_dimension_ = 0;
    }

    template <class T> void Batch<T>::free_contact_storage()
    {
        detach_contacts();
        contact_index_.reset();
        contact_flags_.reset();
        contact_placement_.reset();
        contact_forces_.reset();
        contact_force_tangent_.reset();
        contact_force_bar_.reset();
        contact_view_device_.reset();
        contact_index_ = nullptr;
        contact_flags_ = nullptr;
        contact_placement_ = nullptr;
        contact_view_device_ = nullptr;
        contact_forces_ = nullptr;
        contact_force_tangent_ = nullptr;
        contact_force_bar_ = nullptr;
        contact_capacity_count_ = 0;
        contact_capacity_dimension_ = 0;
        for (std::size_t slot = 0; slot < scratch_.size(); ++slot) {
            scratch_[slot].reset();
            scratch_[slot] = nullptr;
            scratch_capacity_[slot] = 0;
        }
        release_constraint_storage();
        constraint_dense_.reset();
        constraint_matrices_.reset();
        constraint_dense_ = nullptr;
        constraint_matrices_ = nullptr;
        constraint_dense_size_ = 0;
        constraint_matrices_size_ = 0;
    }

    template <class T> void Batch<T>::detach_contacts()
    {
        contact_count_ = 0;
        contact_dimension_ = 0;
        has_contact_force_tangent_ = false;
        contact_host_index_.clear();
        contact_host_flags_.clear();
        contact_host_placement_.clear();
    }

    template <class T>
    void Batch<T>::require_coordinate_values(const std::vector<T>& values, const char* what) const
    {
        if (values.size() != static_cast<std::size_t>(model_.nv) * batch_size_) {
            throw std::invalid_argument(
                std::string("CUDA ") + what + " input has an incorrect size");
        }
    }

    template <class T>
    void Batch<T>::require_contact_values(const std::vector<T>& values, const char* what) const
    {
        if (contact_count_ == 0) {
            throw std::logic_error(std::string("CUDA ") + what + ": no contact set attached");
        }
        if (values.size() != static_cast<std::size_t>(contact_dimension_) * batch_size_) {
            throw std::invalid_argument(
                std::string("CUDA ") + what + " input has an incorrect size");
        }
    }

    template <class T> void Batch<T>::ensure_external_force_storage()
    {
        if (external_forces_ == nullptr) {
            external_forces_ = detail::allocate_buffer<T>(
                static_cast<std::size_t>(6) * model_.njoints * batch_size_);
        }
    }

    template <class T> void Batch<T>::ensure_jvp_scratch_storage()
    {
        if (jvp_tangent_force_ != nullptr) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
        jvp_tangent_velocity_ = detail::allocate_buffer<SpatialMotion<T>>(count);
        jvp_tangent_acceleration_ = detail::allocate_buffer<SpatialMotion<T>>(count);
        jvp_tangent_force_ = detail::allocate_buffer<SpatialForce<T>>(count);
    }

    template <class T> void Batch<T>::ensure_jvp_input_storage()
    {
        if (dq_ != nullptr) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
        dq_ = detail::allocate_buffer<T>(count);
        dv_ = detail::allocate_buffer<T>(count);
        da_ = detail::allocate_buffer<T>(count);
        dtau_ = detail::allocate_buffer<T>(count);
    }

    template <class T> void Batch<T>::ensure_vjp_scratch_storage()
    {
        if (vjp_force_cotangent_ != nullptr) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
        vjp_velocity_cotangent_ = detail::allocate_buffer<SpatialForce<T>>(count);
        vjp_acceleration_cotangent_ = detail::allocate_buffer<SpatialForce<T>>(count);
        vjp_force_cotangent_ = detail::allocate_buffer<SpatialMotion<T>>(count);
    }

    template <class T> void Batch<T>::ensure_vjp_input_storage()
    {
        if (vjp_tau_bar_ != nullptr) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(model_.nv) * batch_size_;
        vjp_tau_bar_ = detail::allocate_buffer<T>(count);
        vjp_a_bar_ = detail::allocate_buffer<T>(count);
    }

    template <class T> void Batch<T>::ensure_external_force_tangent_storage()
    {
        if (external_force_tangent_ == nullptr) {
            external_force_tangent_ = detail::allocate_buffer<T>(
                static_cast<std::size_t>(6) * model_.njoints * batch_size_);
        }
    }

    template <class T> void Batch<T>::mark_body_poses()
    {
        body_poses_valid_ = true;
        frame_poses_valid_ = false;
        body_velocities_valid_ = false;
        frame_velocities_valid_ = false;
        body_accelerations_valid_ = false;
        frame_accelerations_valid_ = false;
        frame_velocity_target_valid_ = false;
        frame_velocity_target_ = -1;
        frame_velocity_target_reference_ = ReferenceFrame::Local;
        frame_acceleration_target_valid_ = false;
        frame_acceleration_target_ = -1;
        frame_acceleration_target_reference_ = ReferenceFrame::Local;
        generalized_accelerations_valid_ = false;
        jacobian_valid_ = false;
        jacobians_valid_ = false;
        jacobian_rates_valid_ = false;
        invalidate_center_of_mass_results(0);
        mass_matrix_valid_ = false;
        minv_valid_ = false;
        rnea_derivatives_valid_ = false;
        aba_derivatives_valid_ = false;
    }

    template <class T> void Batch<T>::require_body_poses() const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (batch_size_ > 0 && model_.nframes > 0 && !body_poses_valid_) {
            throw std::logic_error("Body poses must be computed before updating frames");
        }
#endif
    }

    template <class T> void Batch<T>::require_body_velocities() const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (batch_size_ > 0 && model_.nframes > 0 && !body_velocities_valid_) {
            throw std::logic_error(
                "Body velocities must be computed before updating frame velocities");
        }
#endif
    }

    template <class T> void Batch<T>::require_body_accelerations() const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (batch_size_ > 0 && model_.nframes > 0 && !body_accelerations_valid_) {
            throw std::logic_error("Body accelerations must be computed before "
                                   "updating frame accelerations");
        }
#endif
    }

    template <class T> void Batch<T>::mark_body_velocities()
    {
        body_poses_valid_ = true;
        body_velocities_valid_ = true;
        frame_poses_valid_ = false;
        frame_velocities_valid_ = false;
        body_accelerations_valid_ = false;
        frame_accelerations_valid_ = false;
        frame_velocity_target_valid_ = false;
        frame_velocity_target_ = -1;
        frame_velocity_target_reference_ = ReferenceFrame::Local;
        frame_acceleration_target_valid_ = false;
        frame_acceleration_target_ = -1;
        frame_acceleration_target_reference_ = ReferenceFrame::Local;
        generalized_accelerations_valid_ = false;
        jacobian_valid_ = false;
        jacobians_valid_ = false;
        jacobian_rates_valid_ = false;
        invalidate_center_of_mass_results(1);
        mass_matrix_valid_ = false;
        minv_valid_ = false;
        rnea_derivatives_valid_ = false;
        aba_derivatives_valid_ = false;
    }

    template <class T> void Batch<T>::mark_body_accelerations()
    {
        body_poses_valid_ = true;
        body_velocities_valid_ = true;
        body_accelerations_valid_ = true;
        frame_poses_valid_ = false;
        frame_velocities_valid_ = false;
        frame_accelerations_valid_ = false;
        frame_velocity_target_valid_ = false;
        frame_velocity_target_ = -1;
        frame_velocity_target_reference_ = ReferenceFrame::Local;
        frame_acceleration_target_valid_ = false;
        frame_acceleration_target_ = -1;
        frame_acceleration_target_reference_ = ReferenceFrame::Local;
        generalized_accelerations_valid_ = false;
        jacobian_valid_ = false;
        jacobians_valid_ = false;
        jacobian_rates_valid_ = false;
        invalidate_center_of_mass_results(2);
        mass_matrix_valid_ = false;
        minv_valid_ = false;
        rnea_derivatives_valid_ = false;
        aba_derivatives_valid_ = false;
    }

    template <class T> void Batch<T>::invalidate_center_of_mass_results(int level)
    {
        if (level <= 0) {
            com_valid_ = false;
            com_jacobian_valid_ = false;
        }
        if (level <= 1) {
            jacobian_derivative_valid_ = false;
            com_velocity_valid_ = false;
            com_jacobian_derivative_valid_ = false;
        }
        com_acceleration_valid_ = false;
    }

    template <class T> void Batch<T>::invalidate_computed_state()
    {
        body_poses_valid_ = false;
        frame_poses_valid_ = false;
        body_velocities_valid_ = false;
        frame_velocities_valid_ = false;
        body_accelerations_valid_ = false;
        frame_accelerations_valid_ = false;
        frame_velocity_target_valid_ = false;
        frame_velocity_target_ = -1;
        frame_velocity_target_reference_ = ReferenceFrame::Local;
        frame_acceleration_target_valid_ = false;
        frame_acceleration_target_ = -1;
        frame_acceleration_target_reference_ = ReferenceFrame::Local;
        generalized_accelerations_valid_ = false;
        jacobian_valid_ = false;
        jacobians_valid_ = false;
        jacobian_rates_valid_ = false;
        invalidate_center_of_mass_results(0);
        mass_matrix_valid_ = false;
        minv_valid_ = false;
        rnea_derivatives_valid_ = false;
        aba_derivatives_valid_ = false;
    }

    template <class T> void Batch<T>::ensure_mimic_cluster_storage()
    {
        if (mimic_force_ != nullptr || model_.nmimic == 0) {
            return;
        }
        const std::size_t batch = static_cast<std::size_t>(batch_size_);
        const MimicLayout<T>& layout = model_owner_->mimic_layout();
        const std::size_t slots = static_cast<std::size_t>(layout.k);
        const std::size_t scalars = 2 * static_cast<std::size_t>(layout.k2) + 2 * slots
            + static_cast<std::size_t>(model_.ncluster) + static_cast<std::size_t>(layout.tmp)
            + static_cast<std::size_t>(layout.e) + static_cast<std::size_t>(layout.y);
        auto force = detail::allocate_zeroed_buffer<SpatialForce<T>>(2 * slots * batch);
        auto scalar = detail::allocate_zeroed_buffer<T>(scalars * batch);
        mimic_force_ = std::move(force);
        mimic_scalar_ = std::move(scalar);
    }

    template <class T> void Batch<T>::ensure_world_transform_storage()
    {
        if (world_transform_ == nullptr) {
            world_transform_ = detail::allocate_zeroed_buffer<SpatialTransform<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_);
        }
    }

    template <class T> void Batch<T>::ensure_minv_storage()
    {
        if (minv_ != nullptr || model_.nv == 0) {
            return;
        }
        ensure_world_transform_storage();
        const std::size_t batch = static_cast<std::size_t>(batch_size_);
        const std::size_t nv = static_cast<std::size_t>(model_.nv);
        // Host-derived: DeviceModel already computed these building the tables it
        // uploaded (subtree_column_offset, minv_carry_slot), so this avoids a device
        // round trip here.
        const int subtree_total = model_owner_->subtree_column_total();
        const std::size_t carry_slots
            = static_cast<std::size_t>(model_owner_->minv_carry_slot_count());
        auto world_subspace = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
        auto subtree_force = detail::allocate_zeroed_buffer<SpatialForce<T>>(
            static_cast<std::size_t>(subtree_total) * batch);
        auto fcrb = detail::allocate_zeroed_buffer<SpatialForce<T>>(carry_slots * nv * batch);
        auto u = detail::allocate_zeroed_buffer<SpatialForce<T>>(nv * batch);
        auto udinv = detail::allocate_zeroed_buffer<SpatialForce<T>>(nv * batch);
        auto minv = detail::allocate_zeroed_buffer<T>(matrix_count());
        world_subspace_ = std::move(world_subspace);
        subtree_force_ = std::move(subtree_force);
        minv_fcrb_ = std::move(fcrb);
        minv_u_ = std::move(u);
        minv_udinv_ = std::move(udinv);
        minv_ = std::move(minv);
    }

    template <class T> void Batch<T>::ensure_dense_derivative_storage()
    {
        ensure_derivative_storage();
        if (tangent_inertia6_ != nullptr || model_.nv == 0) {
            return;
        }
        const std::size_t batch = static_cast<std::size_t>(batch_size_);
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        auto ti6 = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
        auto tc6 = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
        auto frames = detail::allocate_zeroed_buffer<T>(
            (static_cast<std::size_t>(model_.nv) * 12 + 36) * batch);
        tangent_inertia6_ = std::move(ti6);
        tangent_coriolis6_ = std::move(tc6);
        dense_frames_ = std::move(frames);
    }

    template <class T> void Batch<T>::ensure_derivative_storage()
    {
        ensure_minv_storage();
        if (dtau_dq_ != nullptr || model_.nv == 0) {
            return;
        }
        const std::size_t batch = static_cast<std::size_t>(batch_size_);
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints);
        const std::size_t nv = static_cast<std::size_t>(model_.nv);
        auto wv = detail::allocate_zeroed_buffer<SpatialMotion<T>>(bodies * batch);
        auto wa = detail::allocate_zeroed_buffer<SpatialMotion<T>>(bodies * batch);
        auto i6 = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
        auto c6 = detail::allocate_zeroed_buffer<SpatialMatrix6<T>>(bodies * batch);
        auto cc0 = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
        auto cdv = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
        auto ce = detail::allocate_zeroed_buffer<SpatialMotion<T>>(nv * batch);
        auto dq = detail::allocate_zeroed_buffer<T>(matrix_count());
        auto dv = detail::allocate_zeroed_buffer<T>(matrix_count());
        auto ddq = detail::allocate_zeroed_buffer<T>(matrix_count());
        auto ddv = detail::allocate_zeroed_buffer<T>(matrix_count());
        world_v_ = std::move(wv);
        world_a_ = std::move(wa);
        inertia6_ = std::move(i6);
        coriolis6_ = std::move(c6);
        coord_c0_ = std::move(cc0);
        coord_dv_ = std::move(cdv);
        coord_e_ = std::move(ce);
        dtau_dq_ = std::move(dq);
        dtau_dv_ = std::move(dv);
        ddq_dq_ = std::move(ddq);
        ddq_dv_ = std::move(ddv);
    }

    template <class T> T* Batch<T>::ensure_matrix_stage()
    {
        if (matrix_stage_ == nullptr) {
            matrix_stage_ = detail::allocate_buffer<T>(matrix_count());
        }
        return matrix_stage_;
    }

    template <class T> void Batch<T>::ensure_mass_matrix_storage()
    {
        if (mass_matrix_ == nullptr) {
            mass_matrix_ = detail::allocate_buffer<T>(
                static_cast<std::size_t>(model_.nv) * model_.nv * batch_size_);
        }
    }

    template <class T> detail::DeviceBuffer<T>& Batch<T>::array_member(BatchArray array)
    {
        switch (array) {
        case BatchArray::q:
            return q_;
        case BatchArray::v:
            return v_device_;
        case BatchArray::a:
            return a_device_;
        case BatchArray::tau:
            return tau_;
        case BatchArray::dq:
            return dq_;
        case BatchArray::dv:
            return dv_;
        case BatchArray::da:
            return da_;
        case BatchArray::dtau:
            return dtau_;
        case BatchArray::tau_bar:
            return vjp_tau_bar_;
        case BatchArray::a_bar:
            return vjp_a_bar_;
        case BatchArray::mass_matrix:
            return mass_matrix_;
        case BatchArray::inverse_mass_matrix:
            return minv_;
        case BatchArray::dtau_dq:
            return dtau_dq_;
        case BatchArray::dtau_dv:
            return dtau_dv_;
        case BatchArray::ddq_dq:
            return ddq_dq_;
        case BatchArray::ddq_dv:
            return ddq_dv_;
        case BatchArray::rnea_jvp_dtau:
            return rnea_jvp_dtau_;
        case BatchArray::aba_jvp_da:
            return aba_jvp_da_;
        case BatchArray::rnea_vjp_q_bar:
            return rnea_vjp_q_bar_;
        case BatchArray::rnea_vjp_v_bar:
            return rnea_vjp_v_bar_;
        case BatchArray::rnea_vjp_a_bar:
            return rnea_vjp_a_bar_;
        case BatchArray::aba_vjp_tau_bar:
            return aba_vjp_tau_bar_;
        case BatchArray::aba_vjp_q_bar:
            return aba_vjp_q_bar_;
        case BatchArray::aba_vjp_v_bar:
            return aba_vjp_v_bar_;
        case BatchArray::jacobian:
            return jacobian_;
        case BatchArray::jacobian_time_derivative:
            return jacobian_derivative_;
        case BatchArray::center_of_mass:
            return com_;
        case BatchArray::center_of_mass_velocity:
            return com_velocity_;
        case BatchArray::center_of_mass_acceleration:
            return com_acceleration_;
        case BatchArray::center_of_mass_jacobian_time_derivative:
            return com_jacobian_derivative_;
        case BatchArray::mass_matvec_Mx:
            return mass_matvec_Mx_;
        case BatchArray::inverse_mass_matvec_z:
            return inverse_mass_matvec_z_;
        case BatchArray::mass_matvec_vjp_q_bar:
            return mass_matvec_vjp_q_bar_;
        case BatchArray::mass_matvec_vjp_x_bar:
            return mass_matvec_vjp_x_bar_;
        case BatchArray::inverse_mass_matvec_vjp_q_bar:
            return inverse_mass_matvec_vjp_q_bar_;
        case BatchArray::inverse_mass_matvec_vjp_x_bar:
            return inverse_mass_matvec_vjp_x_bar_;
        case BatchArray::y_bar:
            return inverse_mass_matvec_vjp_y_bar_;
        case BatchArray::external_forces:
            return external_forces_;
        case BatchArray::external_force_tangents:
            return external_force_tangent_;
        case BatchArray::contact_forces:
            return contact_forces_;
        case BatchArray::contact_force_tangents:
            return contact_force_tangent_;
        case BatchArray::contact_force_bar:
            return contact_force_bar_;
        }
        throw std::invalid_argument("CUDA batch: unknown array");
    }

    template <class T> bool* Batch<T>::presence_flag(BatchArray array)
    {
        switch (array) {
        case BatchArray::external_forces:
            return &has_external_forces_;
        case BatchArray::external_force_tangents:
            return &has_external_force_tangent_;
        case BatchArray::contact_force_tangents:
            return &has_contact_force_tangent_;
        default:
            return nullptr;
        }
    }

    template <class T> void Batch<T>::ensure_array_storage(BatchArray array)
    {
        switch (array) {
        case BatchArray::dq:
        case BatchArray::dv:
        case BatchArray::da:
        case BatchArray::dtau:
            ensure_jvp_input_storage();
            break;
        case BatchArray::tau_bar:
        case BatchArray::a_bar:
            ensure_vjp_input_storage();
            break;
        case BatchArray::mass_matrix:
            ensure_mass_matrix_storage();
            break;
        case BatchArray::inverse_mass_matrix:
            ensure_minv_storage();
            break;
        case BatchArray::dtau_dq:
        case BatchArray::dtau_dv:
        case BatchArray::ddq_dq:
        case BatchArray::ddq_dv:
            ensure_derivative_storage();
            break;
        case BatchArray::rnea_jvp_dtau:
            rnea_jvp_dtau_device();
            break;
        case BatchArray::aba_jvp_da:
            aba_jvp_da_device();
            break;
        case BatchArray::rnea_vjp_q_bar:
            rnea_vjp_q_bar_device();
            break;
        case BatchArray::rnea_vjp_v_bar:
            rnea_vjp_v_bar_device();
            break;
        case BatchArray::rnea_vjp_a_bar:
            rnea_vjp_a_bar_device();
            break;
        case BatchArray::aba_vjp_tau_bar:
            aba_vjp_tau_bar_device();
            break;
        case BatchArray::aba_vjp_q_bar:
            aba_vjp_q_bar_device();
            break;
        case BatchArray::aba_vjp_v_bar:
            aba_vjp_v_bar_device();
            break;
        case BatchArray::jacobian:
            ensure_jacobian_storage();
            break;
        case BatchArray::jacobian_time_derivative:
            ensure_jacobian_derivative_storage();
            break;
        case BatchArray::center_of_mass:
        case BatchArray::center_of_mass_velocity:
        case BatchArray::center_of_mass_acceleration:
        case BatchArray::center_of_mass_jacobian_time_derivative:
            ensure_center_of_mass_storage();
            break;
        case BatchArray::mass_matvec_Mx:
            mass_matvec_Mx_device();
            break;
        case BatchArray::inverse_mass_matvec_z:
            inverse_mass_matvec_z_device();
            break;
        case BatchArray::mass_matvec_vjp_q_bar:
        case BatchArray::mass_matvec_vjp_x_bar:
        case BatchArray::inverse_mass_matvec_vjp_q_bar:
        case BatchArray::inverse_mass_matvec_vjp_x_bar:
        case BatchArray::y_bar:
            ensure_inverse_mass_matvec_vjp_scratch_storage();
            break;
        case BatchArray::external_forces:
            ensure_external_force_storage();
            break;
        case BatchArray::external_force_tangents:
            ensure_external_force_tangent_storage();
            break;
        case BatchArray::contact_forces:
        case BatchArray::contact_force_tangents:
        case BatchArray::contact_force_bar:
            if (contact_count_ == 0) {
                throw std::logic_error("CUDA batch: no contact set attached");
            }
            break;
        default:
            break;
        }
    }

    template <class T> void Batch<T>::ensure_center_of_mass_storage()
    {
        const std::size_t bodies = static_cast<std::size_t>(model_.njoints) * batch_size_;
        const std::size_t vectors = static_cast<std::size_t>(3) * batch_size_;
        const std::size_t matrices = static_cast<std::size_t>(3) * model_.nv * batch_size_;
        if (com_subtree_mass_ == nullptr) {
            com_subtree_mass_ = detail::allocate_buffer<T>(bodies);
            com_subtree_moment_ = detail::allocate_buffer<Vec3<T>>(bodies);
            com_subtree_moment_rate_ = detail::allocate_buffer<Vec3<T>>(bodies);
            com_ = detail::allocate_buffer<T>(vectors);
            com_velocity_ = detail::allocate_buffer<T>(vectors);
            com_acceleration_ = detail::allocate_buffer<T>(vectors);
            com_jacobian_ = detail::allocate_buffer<T>(matrices);
            com_jacobian_derivative_ = detail::allocate_buffer<T>(matrices);
        }
    }

    template <class T> void Batch<T>::ensure_jacobian_rate_storage()
    {
        if (joint_jacobian_rate_ == nullptr) {
            joint_jacobian_rate_ = detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * 6 * batch_size_);
        }
    }

    template <class T> void Batch<T>::ensure_jacobian_derivative_storage()
    {
        if (jacobian_derivative_ == nullptr) {
            jacobian_derivative_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(6) * model_.nv * batch_size_);
        }
    }

    template <class T> void Batch<T>::ensure_jacobian_storage()
    {
        if (joint_jacobian_ == nullptr) {
            joint_jacobian_ = detail::allocate_buffer<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * 6 * batch_size_);
        }
        if (jacobian_ == nullptr) {
            jacobian_
                = detail::allocate_buffer<T>(static_cast<std::size_t>(6) * model_.nv * batch_size_);
        }
    }

    template <class T>
    void Batch<T>::download_center_of_mass_buffer(const T* source, int per_environment, bool valid,
        std::vector<T>& output, const char* label) const
    {
        output.resize(static_cast<std::size_t>(per_environment) * batch_size_);
        download_center_of_mass_buffer(source, per_environment, valid, output.data(), label);
    }

    template <class T>
    void Batch<T>::download_center_of_mass_buffer(
        const T* source, int per_environment, bool valid, T* output, const char* label) const
    {
        const std::size_t count = static_cast<std::size_t>(per_environment) * batch_size_;
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (count != 0 && !valid) {
            throw std::logic_error(std::string("No batched ") + label + " has been computed");
        }
#else
        (void)valid;
        (void)label;
#endif
        if (count == 0) {
            return;
        }
        detail::check(cudaMemcpy(output, source, count * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy center of mass D2H");
    }

    template <class T>
    template <class U>
    void Batch<T>::to_robot_major(std::vector<U>& values, std::size_t items, std::size_t robots)
    {
        const std::vector<U> device_order(values);
        for (std::size_t robot = 0; robot < robots; ++robot) {
            for (std::size_t item = 0; item < items; ++item) {
                values[robot * items + item] = device_order[item * robots + robot];
            }
        }
    }

    template <class T>
    void Batch<T>::download_body_motions(const SpatialMotion<T>* source,
        std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, bool valid,
        const char* label) const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
#else
        (void)valid;
        (void)label;
#endif
        const std::size_t count = static_cast<std::size_t>(model_.njoints) * batch_size_;
        output.resize(count);
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!valid) {
            throw std::logic_error(std::string("No batched ") + label + " have been computed");
        }
        if (reference != ReferenceFrame::Local && !body_poses_valid_) {
            throw std::logic_error("Body poses must be computed before world-frame output");
        }
#endif
        detail::check(cudaMemcpy(output.data(), source, count * sizeof(SpatialMotion<T>),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy body motion D2H");
        if (reference != ReferenceFrame::Local) {
            const SE3<T>* poses = download_poses(pose_, count);
            for (std::size_t index = 0; index < count; ++index) {
                output[index] = articulus::express_motion(output[index], poses[index], reference);
            }
        }
        to_robot_major(output, static_cast<std::size_t>(model_.njoints), batch_size_);
    }

    template <class T>
    const SE3<T>* Batch<T>::download_poses(const SE3<T>* source, std::size_t count) const
    {
        if (host_pose_scratch_.size() < count) {
            host_pose_scratch_.resize(count);
        }
        detail::check(cudaMemcpy(host_pose_scratch_.data(), source, count * sizeof(SE3<T>),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy body poses D2H");
        return host_pose_scratch_.data();
    }

    template <class T>
    void Batch<T>::download_frame_motions(const SpatialMotion<T>* source,
        std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, bool valid,
        const char* label) const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
#else
        (void)valid;
        (void)label;
#endif
        const std::size_t count = static_cast<std::size_t>(model_.nframes) * batch_size_;
        output.resize(count);
        if (count == 0) {
            return;
        }
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        if (!valid) {
            throw std::logic_error(std::string("No batched ") + label + " have been computed");
        }
        if (reference != ReferenceFrame::Local && !body_poses_valid_) {
            throw std::logic_error("Body poses must be computed before world-frame output");
        }
#endif
        detail::check(cudaMemcpy(output.data(), source, count * sizeof(SpatialMotion<T>),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy frame motion D2H");
        if (reference == ReferenceFrame::Local) {
            to_robot_major(output, static_cast<std::size_t>(model_.nframes), batch_size_);
            return;
        }
        const std::size_t body_count = static_cast<std::size_t>(model_.njoints) * batch_size_;
        const SE3<T>* body_poses = download_poses(pose_, body_count);
        for (std::size_t index = 0; index < count; ++index) {
            const int frame = static_cast<int>(index / static_cast<std::size_t>(batch_size_));
            const int env = static_cast<int>(index % static_cast<std::size_t>(batch_size_));
            const int parent = frame_descriptors_[frame].parent_body;
            const SE3<T> frame_pose
                = body_poses[static_cast<std::size_t>(parent) * batch_size_ + env]
                * frame_descriptors_[frame].Xframe.to_pose();
            output[index] = articulus::express_motion(output[index], frame_pose, reference);
        }
        to_robot_major(output, static_cast<std::size_t>(model_.nframes), batch_size_);
    }

    template <class T>
    void Batch<T>::download_target_frame_motion(const SpatialMotion<T>* source, int frame,
        std::vector<SpatialMotion<T>>& output, ReferenceFrame reference, const char* label,
        bool acceleration) const
    {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        articulus::detail::require_valid_reference_frame(reference);
        if (frame < 0 || frame >= model_.nframes) {
            throw std::out_of_range(std::string(label) + " index is out of range");
        }
#else
        (void)label;
        (void)acceleration;
#endif
        const std::size_t count = static_cast<std::size_t>(batch_size_);
        const ReferenceFrame stored_reference
            = (acceleration ? frame_accelerations_valid_ : frame_velocities_valid_)
            ? ReferenceFrame::Local
            : (acceleration ? frame_acceleration_target_reference_
                            : frame_velocity_target_reference_);
        output.resize(count);
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
        const bool all_valid = acceleration ? frame_accelerations_valid_ : frame_velocities_valid_;
        const bool target_valid = acceleration
            ? frame_acceleration_target_valid_ && frame_acceleration_target_ == frame
            : frame_velocity_target_valid_ && frame_velocity_target_ == frame;
        if (!all_valid && !target_valid) {
            throw std::logic_error(std::string("No batched ") + label + " has been computed");
        }
        if (stored_reference != reference && !body_poses_valid_) {
            throw std::logic_error("Body poses must be computed before changing motion reference");
        }
#endif
        if (count == 0) {
            return;
        }
        const std::size_t offset = static_cast<std::size_t>(frame) * batch_size_;
        detail::check(cudaMemcpy(output.data(), source + offset, count * sizeof(SpatialMotion<T>),
                          cudaMemcpyDeviceToHost),
            "cudaMemcpy target frame motion D2H");
        if (stored_reference == reference) {
            return;
        }

        const int parent = frame_descriptors_[frame].parent_body;
        const std::size_t body_offset = static_cast<std::size_t>(parent) * batch_size_;
        const SE3<T>* body_poses = download_poses(pose_ + body_offset, count);
        const SE3<T> frame_transform = frame_descriptors_[frame].Xframe.to_pose();
        for (std::size_t environment = 0; environment < count; ++environment) {
            const SE3<T> frame_pose = body_poses[environment] * frame_transform;
            SpatialMotion<T> local_motion = output[environment];
            if (stored_reference == ReferenceFrame::LocalWorldAligned) {
                const auto r_inv = frame_pose.rotation.inverse();
                local_motion = { r_inv.act(local_motion.angular), r_inv.act(local_motion.linear) };
            } else if (stored_reference == ReferenceFrame::World) {
                const auto r_inv = frame_pose.rotation.inverse();
                local_motion = { r_inv.act(local_motion.angular),
                    r_inv.act(
                        local_motion.linear - frame_pose.translation.cross(local_motion.angular)) };
            }
            output[environment] = articulus::express_motion(local_motion, frame_pose, reference);
        }
    }

    namespace
    {
        std::atomic<int> g_default_regime { static_cast<int>(LaunchConfig::Regime::automatic) };
        std::atomic<int> g_default_coop_batch_limit { 0 };
        std::atomic<int> g_default_coop_block_threads { 0 };
    } // namespace

    void set_default_regime_config(const DefaultRegimeConfig& config) noexcept
    {
        g_default_regime.store(static_cast<int>(config.regime), std::memory_order_relaxed);
        g_default_coop_batch_limit.store(
            config.cooperative_batch_limit > 0 ? config.cooperative_batch_limit : 0,
            std::memory_order_relaxed);
        g_default_coop_block_threads.store(
            config.cooperative_block_threads > 0 ? config.cooperative_block_threads : 0,
            std::memory_order_relaxed);
    }

    DefaultRegimeConfig default_regime_config() noexcept
    {
        DefaultRegimeConfig cfg;
        cfg.regime
            = static_cast<LaunchConfig::Regime>(g_default_regime.load(std::memory_order_relaxed));
        cfg.cooperative_batch_limit = g_default_coop_batch_limit.load(std::memory_order_relaxed);
        cfg.cooperative_block_threads
            = g_default_coop_block_threads.load(std::memory_order_relaxed);
        return cfg;
    }

    void reset_default_regime_config() noexcept
    {
        set_default_regime_config(DefaultRegimeConfig { });
    }

    template class DeviceModel<float>;
    template class DeviceModel<double>;
    template class Batch<float>;
    template class Batch<double>;

} // namespace articulus::cuda
