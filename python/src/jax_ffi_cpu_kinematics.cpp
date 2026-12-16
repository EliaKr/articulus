// CPU XLA FFI handlers for Articulus Phase 2:
// - Frame kinematics (pose, velocity, acceleration) + JVP + VJP + multi-tangent JVP group
// - Frame & body Jacobians + JVP + VJP + multi-tangent JVP group
// - Center of mass (pos/vel/acc) & COM Jacobian + JVP + VJP + multi-tangent JVP group
// - Configuration integrate & difference + JVP + VJP
// - Centroidal dynamics (all 8 ops + JVP + VJP)
// - Multi-tangent dynamics JVP groups (rnea, aba, step)

#include "jax_ffi_cpu_common.hpp"

#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/simd/center_of_mass_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass_vjp.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/detail/centroidal_center.hpp>
#include <articulus/algorithm/simd/configuration.hpp>
#include <articulus/algorithm/simd/configuration_jvp.hpp>
#include <articulus/algorithm/simd/configuration_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/jacobian.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/step_jvp.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace articulus_py::jax_ffi
{
    namespace
    {
        namespace simd = articulus::simd;

        template <class T> inline const T* opt_ptr(const ffi::Buffer<ffi_dtype_v<T>>& buf)
        {
            return buf.element_count() > 0 ? buf.typed_data() : nullptr;
        }

        template <class T> inline T* opt_out_ptr(ffi::ResultBuffer<ffi_dtype_v<T>>& buf)
        {
            return buf->element_count() > 0 ? buf->typed_data() : nullptr;
        }

        // ========================================================================================
        // 1. Frame Kinematics
        // ========================================================================================

        template <class T>
        ffi::Error frame_kinematics_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::ResultBuffer<ffi_dtype_v<T>> pose_out, ffi::ResultBuffer<ffi_dtype_v<T>> vel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> acc_out, std::int64_t model_handle,
            std::int64_t threads, ffi::Span<const std::int32_t> frames, std::int64_t reference)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int nf = static_cast<int>(frames.size());
                if (batch_size == 0 || nf == 0) {
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::frame_kinematics(lease.model(), *lease, q.typed_data(), opt_ptr<T>(v),
                    opt_ptr<T>(a), frames.begin(), nf, pose_out->typed_data(),
                    opt_out_ptr<T>(vel_out), opt_out_ptr<T>(acc_out), ref);
            });
        }

        template <class T>
        ffi::Error frame_kinematics_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::ResultBuffer<ffi_dtype_v<T>> dpose_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out, ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out,
            std::int64_t model_handle, std::int64_t threads, ffi::Span<const std::int32_t> frames,
            std::int64_t reference, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int nf = static_cast<int>(frames.size());
                if (batch_size == 0 || nf == 0) {
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::frame_kinematics_jvp(lease.model(), *lease, q.typed_data(), opt_ptr<T>(v),
                    opt_ptr<T>(a), dq.typed_data(), opt_ptr<T>(dv), opt_ptr<T>(da), frames.begin(),
                    nf, dpose_out->typed_data(), opt_out_ptr<T>(dvel_out), opt_out_ptr<T>(dacc_out),
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                    ref, static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error frame_kinematics_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> pose_bar, ffi::Buffer<ffi_dtype_v<T>> vel_bar,
            ffi::Buffer<ffi_dtype_v<T>> acc_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> a_bar,
            std::int64_t model_handle, std::int64_t threads, ffi::Span<const std::int32_t> frames,
            std::int64_t reference)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int nf = static_cast<int>(frames.size());
                if (batch_size == 0) {
                    return;
                }
                if (nf == 0) {
                    std::fill_n(q_bar->typed_data(), q_bar->element_count(), T(0));
                    if (v_bar->element_count() > 0) {
                        std::fill_n(v_bar->typed_data(), v_bar->element_count(), T(0));
                    }
                    if (a_bar->element_count() > 0) {
                        std::fill_n(a_bar->typed_data(), a_bar->element_count(), T(0));
                    }
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* vb_ptr = v_bar->element_count() > 0 ? v_bar->typed_data()
                                                       : lease.bundle().tmp_nv.data();
                T* ab_ptr = a_bar->element_count() > 0 ? a_bar->typed_data()
                                                       : lease.bundle().tmp_nv2.data();
                simd::frame_kinematics_vjp(lease.model(), *lease, q.typed_data(), opt_ptr<T>(v),
                    opt_ptr<T>(a), frames.begin(), nf, opt_ptr<T>(pose_bar), opt_ptr<T>(vel_bar),
                    opt_ptr<T>(acc_bar), q_bar->typed_data(), vb_ptr, ab_ptr, ref);
            });
        }

        // ========================================================================================
        // 2. Frame & Body Jacobians (columns-contiguous: (B, F, nv, 6))
        // ========================================================================================

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> J_out, std::int64_t model_handle,
            std::int64_t threads, ffi::Span<const std::int32_t> targets, std::int64_t reference)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int count = static_cast<int>(targets.size());
                if (batch_size == 0 || count == 0) {
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                if constexpr (IsFrame) {
                    simd::frame_jacobian_jvp(lease.model(), *lease, q.typed_data(),
                        static_cast<const T*>(nullptr), targets.begin(), count, J_out->typed_data(),
                        static_cast<T*>(nullptr), ref);
                } else {
                    simd::body_jacobian_jvp(lease.model(), *lease, q.typed_data(),
                        static_cast<const T*>(nullptr), targets.begin(), count, J_out->typed_data(),
                        static_cast<T*>(nullptr), ref);
                }
            });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out,
            std::int64_t model_handle, std::int64_t threads, ffi::Span<const std::int32_t> targets,
            std::int64_t reference, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int count = static_cast<int>(targets.size());
                if (batch_size == 0 || count == 0) {
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                const std::size_t j_elems = static_cast<std::size_t>(batch_size)
                    * static_cast<std::size_t>(count) * static_cast<std::size_t>(lease.model().nv())
                    * 6u;
                T* J_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, j_elems);
                if constexpr (IsFrame) {
                    simd::frame_jacobian_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                        targets.begin(), count, J_tmp, dJ_out->typed_data(), ref,
                        static_cast<int>(group_count));
                } else {
                    simd::body_jacobian_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                        targets.begin(), count, J_tmp, dJ_out->typed_data(), ref,
                        static_cast<int>(group_count));
                }
            });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> J_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            std::int64_t model_handle, std::int64_t threads, ffi::Span<const std::int32_t> targets,
            std::int64_t reference)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int count = static_cast<int>(targets.size());
                if (batch_size == 0) {
                    return;
                }
                if (count == 0) {
                    std::fill_n(q_bar->typed_data(), q_bar->element_count(), T(0));
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                if constexpr (IsFrame) {
                    simd::frame_jacobian_vjp(lease.model(), *lease, q.typed_data(), targets.begin(),
                        count, J_bar.typed_data(), q_bar->typed_data(), ref);
                } else {
                    simd::body_jacobian_vjp(lease.model(), *lease, q.typed_data(), targets.begin(),
                        count, J_bar.typed_data(), q_bar->typed_data(), ref);
                }
            });
        }

        // ========================================================================================
        // 3. Center of Mass & COM Jacobian
        // ========================================================================================

        template <class T>
        ffi::Error center_of_mass_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> com_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> vel_out, ffi::ResultBuffer<ffi_dtype_v<T>> acc_out,
            std::int64_t model_handle, std::int64_t threads, std::int64_t level)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                if (level == 0) {
                    simd::center_of_mass(lease.model(), *lease, q.typed_data(),
                        reinterpret_cast<articulus::Vec3<T>*>(com_out->typed_data()));
                } else if (level == 1) {
                    simd::center_of_mass(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        reinterpret_cast<articulus::Vec3<T>*>(com_out->typed_data()),
                        reinterpret_cast<articulus::Vec3<T>*>(vel_out->typed_data()));
                } else {
                    simd::center_of_mass(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(),
                        reinterpret_cast<articulus::Vec3<T>*>(com_out->typed_data()),
                        reinterpret_cast<articulus::Vec3<T>*>(vel_out->typed_data()),
                        reinterpret_cast<articulus::Vec3<T>*>(acc_out->typed_data()));
                }
            });
        }

        template <class T>
        ffi::Error center_of_mass_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::ResultBuffer<ffi_dtype_v<T>> dcom_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out, ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out,
            std::int64_t model_handle, std::int64_t threads, std::int64_t level,
            std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                const std::size_t n3 = static_cast<std::size_t>(batch_size) * 3u;
                T* c_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, n3);
                T* v_tmp = level >= 1 ? lease.bundle().ensure_scratch(lease.bundle().scratch_b, n3)
                                      : nullptr;
                T* a_tmp = level >= 2 ? lease.bundle().ensure_scratch(lease.bundle().scratch_c, n3)
                                      : nullptr;
                simd::center_of_mass_jvp(lease.model(), *lease, q.typed_data(),
                    level >= 1 ? v.typed_data() : static_cast<const T*>(nullptr),
                    level >= 2 ? a.typed_data() : static_cast<const T*>(nullptr), dq.typed_data(),
                    level >= 1 ? opt_ptr<T>(dv) : static_cast<const T*>(nullptr),
                    level >= 2 ? opt_ptr<T>(da) : static_cast<const T*>(nullptr), c_tmp,
                    dcom_out->typed_data(), v_tmp,
                    level >= 1 ? dvel_out->typed_data() : static_cast<T*>(nullptr), a_tmp,
                    level >= 2 ? dacc_out->typed_data() : static_cast<T*>(nullptr),
                    static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error center_of_mass_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> com_bar, ffi::Buffer<ffi_dtype_v<T>> vel_bar,
            ffi::Buffer<ffi_dtype_v<T>> acc_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> a_bar,
            std::int64_t model_handle, std::int64_t threads, std::int64_t level)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                if (level == 0) {
                    simd::center_of_mass_vjp(lease.model(), *lease, q.typed_data(),
                        com_bar.typed_data(), q_bar->typed_data());
                } else if (level == 1) {
                    simd::center_of_mass_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        opt_ptr<T>(com_bar), opt_ptr<T>(vel_bar), q_bar->typed_data(),
                        v_bar->typed_data());
                } else {
                    simd::center_of_mass_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), opt_ptr<T>(com_bar), opt_ptr<T>(vel_bar),
                        opt_ptr<T>(acc_bar), q_bar->typed_data(), v_bar->typed_data(),
                        a_bar->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> J_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::center_of_mass_jacobian(
                    lease.model(), *lease, q.typed_data(), J_out->typed_data());
            });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out,
            std::int64_t model_handle, std::int64_t threads, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                const std::size_t j_elems = static_cast<std::size_t>(batch_size)
                    * static_cast<std::size_t>(lease.model().nv()) * 3u;
                T* J_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, j_elems);
                simd::center_of_mass_jacobian_jvp(lease.model(), *lease, q.typed_data(),
                    dq.typed_data(), J_tmp, dJ_out->typed_data(), static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> J_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::center_of_mass_jacobian_vjp(
                    lease.model(), *lease, q.typed_data(), J_bar.typed_data(), q_bar->typed_data());
            });
        }

        // ========================================================================================
        // 4. Configuration: integrate & difference
        // ========================================================================================

        template <class T>
        ffi::Error integrate_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, std::int64_t model_handle,
            std::int64_t threads, double dt)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::integrate(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    static_cast<T>(dt), q_next->typed_data());
            });
        }

        template <class T>
        ffi::Error integrate_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> dq_next, std::int64_t model_handle,
            std::int64_t threads, double dt)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::integrate_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    static_cast<T>(dt), dq.typed_data(), dv.typed_data(),
                    lease.bundle().tmp_nq.data(), dq_next->typed_data(), 1);
            });
        }

        template <class T>
        ffi::Error integrate_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> qn_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t model_handle,
            std::int64_t threads, double dt)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::integrate_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    static_cast<T>(dt), qn_bar.typed_data(), q_bar->typed_data(),
                    v_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error difference_cpu(ffi::Buffer<ffi_dtype_v<T>> q0, ffi::Buffer<ffi_dtype_v<T>> q1,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q0);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::difference(
                    lease.model(), *lease, q0.typed_data(), q1.typed_data(), v_out->typed_data());
            });
        }

        template <class T>
        ffi::Error difference_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q0,
            ffi::Buffer<ffi_dtype_v<T>> q1, ffi::Buffer<ffi_dtype_v<T>> dq0,
            ffi::Buffer<ffi_dtype_v<T>> dq1, ffi::ResultBuffer<ffi_dtype_v<T>> dv_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q0);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::difference_jvp(lease.model(), *lease, q0.typed_data(), q1.typed_data(),
                    dq0.typed_data(), dq1.typed_data(), lease.bundle().tmp_nv.data(),
                    dv_out->typed_data(), 1);
            });
        }

        template <class T>
        ffi::Error difference_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q0,
            ffi::Buffer<ffi_dtype_v<T>> q1, ffi::Buffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q0_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q1_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q0);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::difference_vjp(lease.model(), *lease, q0.typed_data(), q1.typed_data(),
                    v_bar.typed_data(), q0_bar->typed_data(), q1_bar->typed_data());
            });
        }

        // ========================================================================================
        // 5. Centroidal Dynamics
        // ========================================================================================

        template <class T>
        ffi::Error centroidal_momentum_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_momentum(
                    lease.model(), *lease, q.typed_data(), v.typed_data(), h_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_momentum_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    dq.typed_data(), dv.typed_data(), h_tmp, dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_momentum_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    dq.typed_data(), dv.typed_data(), h_out->typed_data(), dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> h_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_momentum_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    h_bar.typed_data(), q_bar->typed_data(), v_bar->typed_data(), h_tmp);
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> center_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::detail::centroidal_momentum_keep_center(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), h_out->typed_data(), center_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> center,
            ffi::Buffer<ffi_dtype_v<T>> h_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::detail::centroidal_momentum_vjp_from_center(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), center.typed_data(), h_bar.typed_data(),
                    q_bar->typed_data(), v_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_momentum_time_variation(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), a.typed_data(), h_tmp, dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::ResultBuffer<ffi_dtype_v<T>> ddh_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* dh_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_momentum_time_variation_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), a.typed_data(), dq.typed_data(), dv.typed_data(),
                    da.typed_data(), dh_tmp, ddh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dh_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> a_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* dh_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_momentum_time_variation_vjp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), a.typed_data(), dh_bar.typed_data(), q_bar->typed_data(),
                    v_bar->typed_data(), a_bar->typed_data(), dh_tmp);
            });
        }

        template <class T>
        ffi::Error centroidal_map_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> A_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map(lease.model(), *lease, q.typed_data(), A_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> dA_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                const std::size_t a_elems = static_cast<std::size_t>(batch_size)
                    * static_cast<std::size_t>(lease.model().nv()) * 6u;
                T* A_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, a_elems);
                simd::centroidal_map_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                    A_tmp, dA_out->typed_data(), static_cast<T*>(nullptr), static_cast<T*>(nullptr),
                    1);
            });
        }

        template <class T>
        ffi::Error centroidal_map_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> map_bar, ffi::Buffer<ffi_dtype_v<T>> inertia_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_vjp(lease.model(), *lease, q.typed_data(), opt_ptr<T>(map_bar),
                    opt_ptr<T>(inertia_bar), q_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_state_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> A_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> I_out, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    A_out->typed_data(), I_out->typed_data(), h_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_state_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dA_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dI_out, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                const std::size_t a_elems = static_cast<std::size_t>(batch_size)
                    * static_cast<std::size_t>(lease.model().nv()) * 6u;
                T* A_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, a_elems);
                T* I_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_b, static_cast<std::size_t>(batch_size) * 36u);
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_c, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_map_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                    A_tmp, dA_out->typed_data(), I_tmp, dI_out->typed_data(), 1);
                simd::centroidal_momentum_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    dq.typed_data(), dv.typed_data(), h_tmp, dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_matvec(
                    lease.model(), *lease, q.typed_data(), x.typed_data(), h_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_map_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), dq.typed_data(), dx.typed_data(), h_tmp, dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> h_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_map_matvec_vjp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), h_bar.typed_data(), q_bar->typed_data(), x_bar->typed_data(),
                    h_tmp);
            });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::ResultBuffer<ffi_dtype_v<T>> y_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_transpose_matvec(
                    lease.model(), *lease, q.typed_data(), f.typed_data(), y_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> df, ffi::ResultBuffer<ffi_dtype_v<T>> dy_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_transpose_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    dq.typed_data(), f.typed_data(), df.typed_data(), lease.bundle().tmp_nv.data(),
                    dy_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> y_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> f_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_transpose_matvec_vjp(lease.model(), *lease, q.typed_data(),
                    y_bar.typed_data(), f.typed_data(), lease.bundle().tmp_nv.data(),
                    q_bar->typed_data(), f_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> dA_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation(
                    lease.model(), *lease, q.typed_data(), v.typed_data(), dA_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> ddA_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                const std::size_t a_elems = static_cast<std::size_t>(batch_size)
                    * static_cast<std::size_t>(lease.model().nv()) * 6u;
                T* dA_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, a_elems);
                simd::centroidal_map_time_variation_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dq.typed_data(), dv.typed_data(), dA_tmp, ddA_out->typed_data(),
                    1);
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dA_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_vjp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dA_bar.typed_data(), q_bar->typed_data(), v_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> h_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_matvec(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), x.typed_data(), h_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_map_time_variation_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), x.typed_data(), dq.typed_data(),
                    dv.typed_data(), dx.typed_data(), h_tmp, dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> h_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                T* h_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(batch_size) * 6u);
                simd::centroidal_map_time_variation_matvec_vjp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), x.typed_data(), h_bar.typed_data(),
                    q_bar->typed_data(), v_bar->typed_data(), x_bar->typed_data(), h_tmp);
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> f,
            ffi::ResultBuffer<ffi_dtype_v<T>> y_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_transpose_matvec(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), f.typed_data(), y_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_jvp_cpu(
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> df,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_transpose_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), dq.typed_data(), dv.typed_data(),
                    f.typed_data(), df.typed_data(), lease.bundle().tmp_nv.data(),
                    dy_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_vjp_cpu(
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> y_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> f_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_transpose_matvec_vjp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), y_bar.typed_data(), f.typed_data(),
                    lease.bundle().tmp_nv.data(), q_bar->typed_data(), v_bar->typed_data(),
                    f_bar->typed_data());
            });
        }

        // ========================================================================================
        // 6. Multi-tangent Dynamics JVP Groups (for jacfwd optimization)
        // ========================================================================================

        template <class T>
        ffi::Error rnea_jvp_group_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> dtau_out, std::int64_t model_handle,
            std::int64_t threads, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                 .with_dq(dq.typed_data())
                                 .with_dv(dv.typed_data())
                                 .with_da(da.typed_data())
                                 .with_external_forces(opt_ptr<T>(dext));
                simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    a.typed_data(), group, opt_ptr<T>(ext), lease.bundle().tmp_nv.data(),
                    dtau_out->typed_data(),
                    static_cast<const articulus::ContactForces<T>*>(nullptr));
            });
        }

        template <class T>
        ffi::Error aba_jvp_group_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> da_out, std::int64_t model_handle,
            std::int64_t threads, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                 .with_dq(dq.typed_data())
                                 .with_dv(dv.typed_data())
                                 .with_dtau(dtau.typed_data())
                                 .with_external_forces(opt_ptr<T>(dext));
                simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), group, opt_ptr<T>(ext), lease.bundle().tmp_nv.data(),
                    da_out->typed_data(), static_cast<const articulus::ContactForces<T>*>(nullptr));
            });
        }

        template <class T>
        ffi::Error step_jvp_group_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> dqn_out, ffi::ResultBuffer<ffi_dtype_v<T>> dvn_out,
            std::int64_t model_handle, std::int64_t threads, double dt, std::int64_t group_count)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                 .with_dq(dq.typed_data())
                                 .with_dv(dv.typed_data())
                                 .with_dtau(dtau.typed_data())
                                 .with_external_forces(opt_ptr<T>(dext));
                simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), group, static_cast<T>(dt), opt_ptr<T>(ext),
                    static_cast<const articulus::ContactForces<T>*>(nullptr),
                    lease.bundle().tmp_nq.data(), lease.bundle().tmp_nv.data(),
                    dqn_out->typed_data(), dvn_out->typed_data());
            });
        }

        // ========================================================================================
        // Fused val+JVP & saved-state VJP handlers (kinematics & centroidal)
        // ========================================================================================

        template <class T>
        ffi::Error frame_kinematics_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::ResultBuffer<ffi_dtype_v<T>> pose_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> vel_out, ffi::ResultBuffer<ffi_dtype_v<T>> acc_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dpose_out, ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out, std::int64_t model_handle,
            std::int64_t threads, ffi::Span<const std::int32_t> frames, std::int64_t reference)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int nf = static_cast<int>(frames.size());
                if (batch_size == 0 || nf == 0) {
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::frame_kinematics_jvp(lease.model(), *lease, q.typed_data(), opt_ptr<T>(v),
                    opt_ptr<T>(a), dq.typed_data(), opt_ptr<T>(dv), opt_ptr<T>(da), frames.begin(),
                    nf, dpose_out->typed_data(), opt_out_ptr<T>(dvel_out), opt_out_ptr<T>(dacc_out),
                    pose_out->typed_data(), opt_out_ptr<T>(vel_out), opt_out_ptr<T>(acc_out), ref,
                    1);
            });
        }

        template <class T, bool IsFrame>
        ffi::Error target_jacobian_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> J_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out, std::int64_t model_handle,
            std::int64_t threads, ffi::Span<const std::int32_t> targets, std::int64_t reference)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                const int count = static_cast<int>(targets.size());
                if (batch_size == 0 || count == 0) {
                    return;
                }
                const auto ref = decode_reference(reference);
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                if constexpr (IsFrame) {
                    simd::frame_jacobian_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                        targets.begin(), count, J_out->typed_data(), dJ_out->typed_data(), ref, 1);
                } else {
                    simd::body_jacobian_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                        targets.begin(), count, J_out->typed_data(), dJ_out->typed_data(), ref, 1);
                }
            });
        }

        template <class T>
        ffi::Error center_of_mass_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::ResultBuffer<ffi_dtype_v<T>> com_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> vel_out, ffi::ResultBuffer<ffi_dtype_v<T>> acc_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dcom_out, ffi::ResultBuffer<ffi_dtype_v<T>> dvel_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dacc_out, std::int64_t model_handle,
            std::int64_t threads, std::int64_t level)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::center_of_mass_jvp(lease.model(), *lease, q.typed_data(),
                    level >= 1 ? v.typed_data() : static_cast<const T*>(nullptr),
                    level >= 2 ? a.typed_data() : static_cast<const T*>(nullptr), dq.typed_data(),
                    level >= 1 ? opt_ptr<T>(dv) : static_cast<const T*>(nullptr),
                    level >= 2 ? opt_ptr<T>(da) : static_cast<const T*>(nullptr),
                    com_out->typed_data(), dcom_out->typed_data(),
                    level >= 1 ? vel_out->typed_data() : static_cast<T*>(nullptr),
                    level >= 1 ? dvel_out->typed_data() : static_cast<T*>(nullptr),
                    level >= 2 ? acc_out->typed_data() : static_cast<T*>(nullptr),
                    level >= 2 ? dacc_out->typed_data() : static_cast<T*>(nullptr), 1);
            });
        }

        template <class T>
        ffi::Error center_of_mass_jacobian_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> J_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dJ_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::center_of_mass_jacobian_jvp(lease.model(), *lease, q.typed_data(),
                    dq.typed_data(), J_out->typed_data(), dJ_out->typed_data(), 1);
            });
        }

        template <class T>
        ffi::Error integrate_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> q_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> dq_next, std::int64_t model_handle,
            std::int64_t threads, double dt)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::integrate_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    static_cast<T>(dt), dq.typed_data(), dv.typed_data(), q_next->typed_data(),
                    dq_next->typed_data(), 1);
            });
        }

        template <class T>
        ffi::Error difference_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q0,
            ffi::Buffer<ffi_dtype_v<T>> q1, ffi::Buffer<ffi_dtype_v<T>> dq0,
            ffi::Buffer<ffi_dtype_v<T>> dq1, ffi::ResultBuffer<ffi_dtype_v<T>> v_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dv_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q0);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::difference_jvp(lease.model(), *lease, q0.typed_data(), q1.typed_data(),
                    dq0.typed_data(), dq1.typed_data(), v_out->typed_data(), dv_out->typed_data(),
                    1);
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::detail::centroidal_momentum_time_variation_keep_center(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), a.typed_data(), dh_out->typed_data(),
                    kept->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> dh_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::detail::centroidal_momentum_time_variation_vjp_from_center(lease.model(),
                    *lease, q.typed_data(), v.typed_data(), a.typed_data(), kept.typed_data(),
                    dh_bar.typed_data(), q_bar->typed_data(), v_bar->typed_data(),
                    a_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_momentum_time_variation_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::ResultBuffer<ffi_dtype_v<T>> dh_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> ddh_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_momentum_time_variation_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), a.typed_data(), dq.typed_data(), dv.typed_data(),
                    da.typed_data(), dh_out->typed_data(), ddh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> A_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dA_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                    A_out->typed_data(), dA_out->typed_data(), static_cast<T*>(nullptr),
                    static_cast<T*>(nullptr), 1);
            });
        }

        template <class T>
        ffi::Error centroidal_map_state_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> A_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> I_out, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dA_out, ffi::ResultBuffer<ffi_dtype_v<T>> dI_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_jvp(lease.model(), *lease, q.typed_data(), dq.typed_data(),
                    A_out->typed_data(), dA_out->typed_data(), I_out->typed_data(),
                    dI_out->typed_data(), 1);
                simd::centroidal_momentum_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    dq.typed_data(), dv.typed_data(), h_out->typed_data(), dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), dq.typed_data(), dx.typed_data(), h_out->typed_data(),
                    dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::ResultBuffer<ffi_dtype_v<T>> y_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> center_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::detail::centroidal_map_transpose_matvec_keep_center(lease.model(), *lease,
                    q.typed_data(), f.typed_data(), y_out->typed_data(), center_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> center,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> f_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::detail::centroidal_map_transpose_matvec_vjp_from_center(lease.model(), *lease,
                    q.typed_data(), center.typed_data(), f.typed_data(), y_bar.typed_data(),
                    q_bar->typed_data(), f_bar->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_transpose_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> df, ffi::ResultBuffer<ffi_dtype_v<T>> y_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_transpose_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    dq.typed_data(), f.typed_data(), df.typed_data(), y_out->typed_data(),
                    dy_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dA_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> ddA_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dq.typed_data(), dv.typed_data(), dA_out->typed_data(),
                    ddA_out->typed_data(), 1);
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> h_out,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh_out, std::int64_t model_handle,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), x.typed_data(), dq.typed_data(),
                    dv.typed_data(), dx.typed_data(), h_out->typed_data(), dh_out->typed_data());
            });
        }

        template <class T>
        ffi::Error centroidal_map_time_variation_transpose_matvec_val_jvp_cpu(
            ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> f, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::Buffer<ffi_dtype_v<T>> df,
            ffi::ResultBuffer<ffi_dtype_v<T>> y_out, ffi::ResultBuffer<ffi_dtype_v<T>> dy_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                auto entry = require_handle(cpu_model_registry<T>(), model_handle, "model");
                const int batch_size = batch_rows(q);
                if (batch_size == 0) {
                    return;
                }
                BatchLease<T> lease(std::move(entry), batch_size, static_cast<int>(threads));
                simd::centroidal_map_time_variation_transpose_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), dq.typed_data(), dv.typed_data(),
                    f.typed_data(), df.typed_data(), y_out->typed_data(), dy_out->typed_data());
            });
        }

        // ========================================================================================
        // Registration
        // ========================================================================================

        template <class T> void register_kinematics_precision(nb::dict& targets, const char* suffix)
        {
            const auto add = [&](const char* base, XLA_FFI_Handler* handler) {
                targets[(std::string("articulus.") + base + "." + suffix).c_str()]
                    = make_ffi_capsule(handler);
            };

#define REG_MODEL(NAME, N_IN, N_OUT, FN)                                                           \
    add(#NAME,                                                                                     \
        ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(N_IN, T)                             \
                ARTICULUS_FFI_TRETS(N_OUT, T)                                                      \
                    .template Attr<std::int64_t>("model_handle")                                   \
                    .template Attr<std::int64_t>("threads")                                        \
                    .To(FN<T>)))

            // Frame kinematics
            add("frame_kinematics",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("frames")
                            .template Attr<std::int64_t>("reference")
                            .To(frame_kinematics_cpu<T>)));
            add("frame_kinematics_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("frames")
                            .template Attr<std::int64_t>("reference")
                            .template Attr<std::int64_t>("group_count")
                            .To(frame_kinematics_jvp_cpu<T>)));
            add("frame_kinematics_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(6, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("frames")
                            .template Attr<std::int64_t>("reference")
                            .To(frame_kinematics_val_jvp_cpu<T>)));
            add("frame_kinematics_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("frames")
                            .template Attr<std::int64_t>("reference")
                            .To(frame_kinematics_vjp_cpu<T>)));

            // Frame & body Jacobians
            add("frame_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(1, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .To(target_jacobian_cpu<T, true>)));
            add("frame_jacobian_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .template Attr<std::int64_t>("group_count")
                            .To(target_jacobian_jvp_cpu<T, true>)));
            add("frame_jacobian_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .To(target_jacobian_val_jvp_cpu<T, true>)));
            add("frame_jacobian_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .To(target_jacobian_vjp_cpu<T, true>)));
            add("body_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(1, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .To(target_jacobian_cpu<T, false>)));
            add("body_jacobian_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .template Attr<std::int64_t>("group_count")
                            .To(target_jacobian_jvp_cpu<T, false>)));
            add("body_jacobian_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .To(target_jacobian_val_jvp_cpu<T, false>)));
            add("body_jacobian_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<ffi::Span<const std::int32_t>>("targets")
                            .template Attr<std::int64_t>("reference")
                            .To(target_jacobian_vjp_cpu<T, false>)));

            // Center of mass & COM Jacobian
            add("center_of_mass",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("level")
                            .To(center_of_mass_cpu<T>)));
            add("center_of_mass_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("level")
                            .template Attr<std::int64_t>("group_count")
                            .To(center_of_mass_jvp_cpu<T>)));
            add("center_of_mass_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(6, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("level")
                            .To(center_of_mass_val_jvp_cpu<T>)));
            add("center_of_mass_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("level")
                            .To(center_of_mass_vjp_cpu<T>)));
            REG_MODEL(center_of_mass_jacobian, 1, 1, center_of_mass_jacobian_cpu);
            add("center_of_mass_jacobian_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("group_count")
                            .To(center_of_mass_jacobian_jvp_cpu<T>)));
            REG_MODEL(center_of_mass_jacobian_val_jvp, 2, 2, center_of_mass_jacobian_val_jvp_cpu);
            REG_MODEL(center_of_mass_jacobian_vjp, 2, 1, center_of_mass_jacobian_vjp_cpu);

            // Configuration: integrate & difference
            add("integrate",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<double>("dt")
                            .To(integrate_cpu<T>)));
            add("integrate_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<double>("dt")
                            .To(integrate_jvp_cpu<T>)));
            add("integrate_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<double>("dt")
                            .To(integrate_val_jvp_cpu<T>)));
            add("integrate_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<double>("dt")
                            .To(integrate_vjp_cpu<T>)));
            REG_MODEL(difference, 2, 1, difference_cpu);
            REG_MODEL(difference_jvp, 4, 1, difference_jvp_cpu);
            REG_MODEL(difference_val_jvp, 4, 2, difference_val_jvp_cpu);
            REG_MODEL(difference_vjp, 3, 2, difference_vjp_cpu);

            // Centroidal dynamics
            REG_MODEL(centroidal_momentum, 2, 1, centroidal_momentum_cpu);
            REG_MODEL(centroidal_momentum_keep, 2, 2, centroidal_momentum_keep_cpu);
            REG_MODEL(centroidal_momentum_jvp, 4, 1, centroidal_momentum_jvp_cpu);
            REG_MODEL(centroidal_momentum_val_jvp, 4, 2, centroidal_momentum_val_jvp_cpu);
            REG_MODEL(centroidal_momentum_vjp, 3, 2, centroidal_momentum_vjp_cpu);
            REG_MODEL(centroidal_momentum_vjp_kept, 4, 2, centroidal_momentum_vjp_kept_cpu);

            REG_MODEL(
                centroidal_momentum_time_variation, 3, 1, centroidal_momentum_time_variation_cpu);
            REG_MODEL(centroidal_momentum_time_variation_keep, 3, 2,
                centroidal_momentum_time_variation_keep_cpu);
            REG_MODEL(centroidal_momentum_time_variation_jvp, 6, 1,
                centroidal_momentum_time_variation_jvp_cpu);
            REG_MODEL(centroidal_momentum_time_variation_val_jvp, 6, 2,
                centroidal_momentum_time_variation_val_jvp_cpu);
            REG_MODEL(centroidal_momentum_time_variation_vjp, 4, 3,
                centroidal_momentum_time_variation_vjp_cpu);
            REG_MODEL(centroidal_momentum_time_variation_vjp_kept, 5, 3,
                centroidal_momentum_time_variation_vjp_kept_cpu);

            REG_MODEL(centroidal_map, 1, 1, centroidal_map_cpu);
            REG_MODEL(centroidal_map_jvp, 2, 1, centroidal_map_jvp_cpu);
            REG_MODEL(centroidal_map_val_jvp, 2, 2, centroidal_map_val_jvp_cpu);
            REG_MODEL(centroidal_map_vjp, 3, 1, centroidal_map_vjp_cpu);

            REG_MODEL(centroidal_map_state, 2, 3, centroidal_map_state_cpu);
            REG_MODEL(centroidal_map_state_jvp, 4, 3, centroidal_map_state_jvp_cpu);
            REG_MODEL(centroidal_map_state_val_jvp, 4, 6, centroidal_map_state_val_jvp_cpu);

            REG_MODEL(centroidal_map_matvec, 2, 1, centroidal_map_matvec_cpu);
            REG_MODEL(centroidal_map_matvec_keep, 2, 2, centroidal_momentum_keep_cpu);
            REG_MODEL(centroidal_map_matvec_jvp, 4, 1, centroidal_map_matvec_jvp_cpu);
            REG_MODEL(centroidal_map_matvec_val_jvp, 4, 2, centroidal_map_matvec_val_jvp_cpu);
            REG_MODEL(centroidal_map_matvec_vjp, 3, 2, centroidal_map_matvec_vjp_cpu);
            REG_MODEL(centroidal_map_matvec_vjp_kept, 4, 2, centroidal_momentum_vjp_kept_cpu);

            REG_MODEL(centroidal_map_transpose_matvec, 2, 1, centroidal_map_transpose_matvec_cpu);
            REG_MODEL(centroidal_map_transpose_matvec_keep, 2, 2,
                centroidal_map_transpose_matvec_keep_cpu);
            REG_MODEL(
                centroidal_map_transpose_matvec_jvp, 4, 1, centroidal_map_transpose_matvec_jvp_cpu);
            REG_MODEL(centroidal_map_transpose_matvec_val_jvp, 4, 2,
                centroidal_map_transpose_matvec_val_jvp_cpu);
            REG_MODEL(
                centroidal_map_transpose_matvec_vjp, 3, 2, centroidal_map_transpose_matvec_vjp_cpu);
            REG_MODEL(centroidal_map_transpose_matvec_vjp_kept, 4, 2,
                centroidal_map_transpose_matvec_vjp_kept_cpu);

            REG_MODEL(centroidal_map_time_variation, 2, 1, centroidal_map_time_variation_cpu);
            REG_MODEL(
                centroidal_map_time_variation_jvp, 4, 1, centroidal_map_time_variation_jvp_cpu);
            REG_MODEL(centroidal_map_time_variation_val_jvp, 4, 2,
                centroidal_map_time_variation_val_jvp_cpu);
            REG_MODEL(
                centroidal_map_time_variation_vjp, 3, 2, centroidal_map_time_variation_vjp_cpu);

            REG_MODEL(centroidal_map_time_variation_matvec, 3, 1,
                centroidal_map_time_variation_matvec_cpu);
            REG_MODEL(centroidal_map_time_variation_matvec_jvp, 6, 1,
                centroidal_map_time_variation_matvec_jvp_cpu);
            REG_MODEL(centroidal_map_time_variation_matvec_val_jvp, 6, 2,
                centroidal_map_time_variation_matvec_val_jvp_cpu);
            REG_MODEL(centroidal_map_time_variation_matvec_vjp, 4, 3,
                centroidal_map_time_variation_matvec_vjp_cpu);

            REG_MODEL(centroidal_map_time_variation_transpose_matvec, 3, 1,
                centroidal_map_time_variation_transpose_matvec_cpu);
            REG_MODEL(centroidal_map_time_variation_transpose_matvec_jvp, 6, 1,
                centroidal_map_time_variation_transpose_matvec_jvp_cpu);
            REG_MODEL(centroidal_map_time_variation_transpose_matvec_val_jvp, 6, 2,
                centroidal_map_time_variation_transpose_matvec_val_jvp_cpu);
            REG_MODEL(centroidal_map_time_variation_transpose_matvec_vjp, 4, 3,
                centroidal_map_time_variation_transpose_matvec_vjp_cpu);

            // Multi-tangent dynamics JVP groups
            add("rnea_jvp_group",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(8, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("group_count")
                            .To(rnea_jvp_group_cpu<T>)));
            add("aba_jvp_group",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(8, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<std::int64_t>("group_count")
                            .To(aba_jvp_group_cpu<T>)));
            add("step_jvp_group",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(8, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .To(step_jvp_group_cpu<T>)));

#undef REG_MODEL
        }

    } // namespace

    void register_jax_ffi_cpu_kinematics(nb::dict& targets)
    {
        register_kinematics_precision<float>(targets, "f32");
        register_kinematics_precision<double>(targets, "f64");
    }

} // namespace articulus_py::jax_ffi
