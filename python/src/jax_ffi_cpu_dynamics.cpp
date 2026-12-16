#include "jax_ffi_cpu_common.hpp"

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/aba_derivatives.hpp>
#include <articulus/algorithm/aba_jvp.hpp>
#include <articulus/algorithm/aba_vjp.hpp>
#include <articulus/algorithm/coriolis.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/energy.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/nonlinear_effects.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/rnea_derivatives.hpp>
#include <articulus/algorithm/rnea_jvp.hpp>
#include <articulus/algorithm/rnea_vjp.hpp>
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/coriolis.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/detail/inverse_mass_matvec_factors.hpp>
#include <articulus/algorithm/simd/detail/mass_matvec_jvp.hpp>
#include <articulus/algorithm/simd/detail/rnea_state.hpp>
#include <articulus/algorithm/simd/detail/step_factors.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/rnea.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/algorithm/step.hpp>

#include <cstdint>
#include <cstring>
#include <utility>

namespace articulus_py::jax_ffi
{
    namespace
    {
        template <class T> inline const T* opt_ptr(const ffi::Buffer<ffi_dtype_v<T>>& buf)
        {
            return buf.element_count() > 0 ? buf.typed_data() : nullptr;
        }

        inline int eff_threads(std::int64_t threads)
        {
            return threads > 0 ? static_cast<int>(threads) : 1;
        }

        // ---- rnea ----------------------------------------------------------------------------
        template <class T>
        ffi::Error rnea_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::rnea(lease.model(), lease->workspace, q.typed_data(), v.typed_data(),
                        a.typed_data(), ext_sf, tau->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::rnea(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), ext_ptr, tau->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error rnea_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> dtau, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T* dext_ptr = opt_ptr<T>(dext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    const auto* dext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(dext_ptr);
                    articulus::rnea_jvp(lease.model(), lease->workspace, lease->jvp, q.typed_data(),
                        v.typed_data(), a.typed_data(), dq.typed_data(), dv.typed_data(),
                        da.typed_data(), ext_sf, dext_sf, lease->tmp_nv.data(), dtau->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), dq.typed_data(), dv.typed_data(), da.typed_data(), ext_ptr,
                        dext_ptr, lease.bundle().tmp_nv.data(), dtau->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error rnea_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> tau_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> a_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::rnea_vjp(lease.model(), lease->workspace, lease->vjp, q.typed_data(),
                        v.typed_data(), a.typed_data(), tau_bar.typed_data(), ext_sf,
                        lease->tmp_nv.data(), q_bar->typed_data(), v_bar->typed_data(),
                        a_bar->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::rnea_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), tau_bar.typed_data(), ext_ptr, lease.bundle().tmp_nv.data(),
                        q_bar->typed_data(), v_bar->typed_data(), a_bar->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- aba -----------------------------------------------------------------------------
        template <class T>
        ffi::Error aba_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> a, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::aba(lease.model(), lease->workspace, q.typed_data(), v.typed_data(),
                        tau.typed_data(), ext_sf, a->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::aba(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), ext_ptr, a->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error aba_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> da, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T* dext_ptr = opt_ptr<T>(dext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    const auto* dext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(dext_ptr);
                    articulus::aba_jvp(lease.model(), lease->workspace, lease->jvp, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), ext_sf, dext_sf, lease->tmp_nv.data(), da->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(),
                        ext_ptr, dext_ptr, lease.bundle().tmp_nv.data(), da->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error aba_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> a_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::aba_vjp(lease.model(), lease->workspace, lease->vjp, q.typed_data(),
                        v.typed_data(), tau.typed_data(), a_bar.typed_data(), ext_sf,
                        lease->tmp_nv.data(), tau_bar->typed_data(), q_bar->typed_data(),
                        v_bar->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::aba_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), a_bar.typed_data(), ext_ptr, lease.bundle().tmp_nv.data(),
                        tau_bar->typed_data(), q_bar->typed_data(), v_bar->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- forward_velocities (local body spatial velocities for external wrench cotangents)
        template <class T>
        ffi::Error forward_velocities_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> body_vel,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                static_assert(sizeof(articulus::SpatialMotion<T>) == 6 * sizeof(T),
                    "SpatialMotion must be six contiguous scalars");
                articulus::simd::forward_velocities(lease.model(), *lease, q.typed_data(),
                    v.typed_data(),
                    reinterpret_cast<articulus::SpatialMotion<T>*>(body_vel->typed_data()),
                    articulus::ReferenceFrame::Local);
                return ffi::Error::Success();
            });
        }

        // ---- crba ----------------------------------------------------------------------------
        template <class T>
        ffi::Error crba_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::ResultBuffer<ffi_dtype_v<T>> M,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::crba(
                        lease.model(), lease->workspace, q.typed_data(), M->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::crba(lease.model(), *lease, q.typed_data(), M->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- inverse_mass_matrix -------------------------------------------------------------
        template <class T>
        ffi::Error inverse_mass_matrix_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> Minv, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::inverse_mass_matrix(
                        lease.model(), lease->workspace, q.typed_data(), Minv->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::inverse_mass_matrix(
                        lease.model(), *lease, q.typed_data(), Minv->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- mass_matvec & inverse_mass_matvec -----------------------------------------------
        template <class T>
        ffi::Error mass_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> y, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::mass_matvec(lease.model(), lease->workspace, lease->jvp,
                        q.typed_data(), x.typed_data(), y->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::mass_matvec(
                        lease.model(), *lease, q.typed_data(), x.typed_data(), y->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error mass_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dx,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::detail::mass_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), dq.typed_data(), dx.typed_data(), lease.bundle().tmp_nv.data(),
                    dy->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error mass_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> x_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::mass_matvec_vjp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), y_bar.typed_data(), lease.bundle().tmp_nv.data(),
                    q_bar->typed_data(), x_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error inverse_mass_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::ResultBuffer<ffi_dtype_v<T>> z,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::inverse_mass_matvec(lease.model(), lease->workspace, lease->jvp,
                        q.typed_data(), x.typed_data(), z->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::inverse_mass_matvec(
                        lease.model(), *lease, q.typed_data(), x.typed_data(), z->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error inverse_mass_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> dz,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::detail::inverse_mass_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), x.typed_data(), dq.typed_data(), dx.typed_data(),
                    lease.bundle().tmp_nv.data(), dz->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error inverse_mass_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> z_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::inverse_mass_matvec_vjp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), z_bar.typed_data(), lease.bundle().tmp_nv.data(),
                    q_bar->typed_data(), x_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        // ---- step ----------------------------------------------------------------------------
        template <class T>
        ffi::Error step_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, ffi::ResultBuffer<ffi_dtype_v<T>> v_next,
            std::int64_t model_handle, std::int64_t threads, double dt)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T dt_t = static_cast<T>(dt);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::step(lease.model(), lease->workspace, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dt_t, ext_sf,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_next->typed_data(), v_next->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::step(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dt_t, ext_ptr,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_next->typed_data(), v_next->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error step_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> dq_next, ffi::ResultBuffer<ffi_dtype_v<T>> dv_next,
            std::int64_t model_handle, std::int64_t threads, double dt)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(),
                    static_cast<T>(dt), opt_ptr<T>(ext), opt_ptr<T>(dext),
                    static_cast<const articulus::ContactForces<T>*>(nullptr),
                    lease.bundle().tmp_nq.data(), lease.bundle().tmp_nv.data(),
                    dq_next->typed_data(), dv_next->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error step_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> v_next, ffi::Buffer<ffi_dtype_v<T>> q_next_bar,
            ffi::Buffer<ffi_dtype_v<T>> v_next_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar,
            std::int64_t model_handle, std::int64_t threads, double dt)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::step_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), static_cast<T>(dt), v_next.typed_data(),
                    q_next_bar.typed_data(), v_next_bar.typed_data(), opt_ptr<T>(ext),
                    static_cast<const articulus::ContactForces<T>*>(nullptr), q_bar->typed_data(),
                    v_bar->typed_data(), tau_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error step_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, ffi::ResultBuffer<ffi_dtype_v<T>> v_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t model_handle, std::int64_t threads,
            double dt)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T dt_t = static_cast<T>(dt);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::step(lease.model(), lease->workspace, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dt_t, ext_sf,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_next->typed_data(), v_next->typed_data());
                    return ffi::Error::Success();
                }
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t factor_packs
                    = articulus::simd::detail::AbaFactors<T, Width>::packs(lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t a_scalars = static_cast<std::size_t>(batch)
                    * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (factor_scalars + a_scalars > kept_elems) {
                    articulus::simd::step(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dt_t, ext_ptr,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_next->typed_data(), v_next->typed_data());
                    return ffi::Error::Success();
                }
                T* kept_ptr = kept->typed_data();
                T* a_ptr = kept_ptr + factor_scalars;
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                    articulus::simd::detail::step_keep_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), dt_t, ext_ptr,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_next->typed_data(), v_next->typed_data(), a_ptr);
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::step_keep_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), dt_t, ext_ptr,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_next->typed_data(), v_next->typed_data(), a_ptr);
                    std::memcpy(kept_ptr, aligned_buf.data(), factor_scalars * sizeof(T));
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error step_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> v_next, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>> q_next_bar, ffi::Buffer<ffi_dtype_v<T>> v_next_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar, std::int64_t model_handle,
            std::int64_t threads, double dt)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T dt_t = static_cast<T>(dt);
                const int t = eff_threads(threads);
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t factor_packs
                    = articulus::simd::detail::AbaFactors<T, Width>::packs(lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t a_scalars = static_cast<std::size_t>(batch)
                    * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if ((batch == 1 && t <= 1) || factor_scalars + a_scalars > kept_elems) {
                    articulus::simd::step_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dt_t, v_next.typed_data(), q_next_bar.typed_data(),
                        v_next_bar.typed_data(), ext_ptr,
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data());
                    return ffi::Error::Success();
                }
                const T* kept_ptr = kept.typed_data();
                const T* a_ptr = kept_ptr + factor_scalars;
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::AbaFactors<T, Width> factors(lease.model(), *lease,
                        const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                    articulus::simd::detail::step_vjp_from_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), a_ptr, dt_t,
                        v_next.typed_data(), q_next_bar.typed_data(), v_next_bar.typed_data(),
                        ext_ptr, static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    std::memcpy(static_cast<void*>(aligned_buf.data()), kept_ptr,
                        factor_scalars * sizeof(T));
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::step_vjp_from_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), a_ptr, dt_t,
                        v_next.typed_data(), q_next_bar.typed_data(), v_next_bar.typed_data(),
                        ext_ptr, static_cast<const articulus::ContactForces<T>*>(nullptr),
                        q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- nonlinear_effects ---------------------------------------------------------------
        template <class T>
        ffi::Error nonlinear_effects_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> h,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::nonlinear_effects(lease.model(), lease->workspace, q.typed_data(),
                        v.typed_data(), h->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::nonlinear_effects(
                        lease.model(), *lease, q.typed_data(), v.typed_data(), h->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error nonlinear_effects_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dh,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::nonlinear_effects_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dq.typed_data(), dv.typed_data(), lease.bundle().tmp_nv.data(),
                    dh->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error nonlinear_effects_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> h_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::nonlinear_effects_vjp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), h_bar.typed_data(), lease.bundle().tmp_nv.data(),
                    q_bar->typed_data(), v_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        // ---- generalized_gravity -------------------------------------------------------------
        template <class T>
        ffi::Error generalized_gravity_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> g, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::generalized_gravity(
                        lease.model(), lease->workspace, q.typed_data(), g->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::generalized_gravity(
                        lease.model(), *lease, q.typed_data(), g->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error generalized_gravity_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> dg,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::generalized_gravity_jvp(lease.model(), *lease, q.typed_data(),
                    dq.typed_data(), lease.bundle().tmp_nv.data(), dg->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error generalized_gravity_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> g_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::generalized_gravity_vjp(lease.model(), *lease, q.typed_data(),
                    g_bar.typed_data(), lease.bundle().tmp_nv.data(), q_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        // ---- coriolis_matrix / coriolis_matvec / coriolis_transpose_matvec -------------------
        template <class T>
        ffi::Error coriolis_matrix_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> C, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matrix(
                    lease.model(), *lease, q.typed_data(), v.typed_data(), C->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matrix_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> dC,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matrix_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dq.typed_data(), dv.typed_data(), static_cast<T*>(nullptr),
                    dC->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matrix_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> C_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matrix_vjp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), C_bar.typed_data(), q_bar->typed_data(), v_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::ResultBuffer<ffi_dtype_v<T>> y,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matvec(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), x.typed_data(), y->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> dy,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), x.typed_data(), dq.typed_data(), dv.typed_data(),
                    dx.typed_data(), lease.bundle().tmp_nv.data(), dy->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matvec_vjp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), x.typed_data(), y_bar.typed_data(),
                    lease.bundle().tmp_nv.data(), q_bar->typed_data(), v_bar->typed_data(),
                    x_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_transpose_matvec_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::ResultBuffer<ffi_dtype_v<T>> y, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_transpose_matvec(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), x.typed_data(), y->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_transpose_matvec_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> dy,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_transpose_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), x.typed_data(), dq.typed_data(),
                    dv.typed_data(), dx.typed_data(), lease.bundle().tmp_nv.data(),
                    dy->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_transpose_matvec_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> y_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, ffi::ResultBuffer<ffi_dtype_v<T>> x_bar,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_transpose_matvec_vjp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), x.typed_data(), y_bar.typed_data(),
                    lease.bundle().tmp_nv.data(), q_bar->typed_data(), v_bar->typed_data(),
                    x_bar->typed_data());
                return ffi::Error::Success();
            });
        }

        // ---- potential_energy & kinetic_energy -----------------------------------------------
        template <class T>
        ffi::Error potential_energy_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> energy, std::int64_t model_handle,
            std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::potential_energy(lease.model(), *lease, q.typed_data(),
                    energy->typed_data(), static_cast<T*>(nullptr));
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error potential_energy_grad_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> energy, ffi::ResultBuffer<ffi_dtype_v<T>> grad_q,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::potential_energy(lease.model(), *lease, q.typed_data(),
                    energy->typed_data(), grad_q->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error kinetic_energy_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::ResultBuffer<ffi_dtype_v<T>> energy, std::int64_t model_handle,
            std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::kinetic_energy(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), energy->typed_data(), static_cast<T*>(nullptr),
                    static_cast<T*>(nullptr));
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error kinetic_energy_grad_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> energy,
            ffi::ResultBuffer<ffi_dtype_v<T>> grad_q, ffi::ResultBuffer<ffi_dtype_v<T>> grad_v,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::kinetic_energy(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), energy->typed_data(), grad_q->typed_data(),
                    grad_v->typed_data());
                return ffi::Error::Success();
            });
        }

        // ---- aba_derivatives & rnea_derivatives ----------------------------------------------
        template <class T>
        ffi::Error aba_derivatives_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> da_dq, ffi::ResultBuffer<ffi_dtype_v<T>> da_dv,
            ffi::ResultBuffer<ffi_dtype_v<T>> da_dtau, ffi::ResultBuffer<ffi_dtype_v<T>> a_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::aba_derivatives(lease.model(), lease->workspace, lease->derivatives,
                        q.typed_data(), v.typed_data(), tau.typed_data(), ext_sf,
                        da_dq->typed_data(), da_dv->typed_data(), da_dtau->typed_data(),
                        a_out->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::aba_derivatives(lease.model(), *lease, q.typed_data(),
                        v.typed_data(), tau.typed_data(), ext_ptr, da_dq->typed_data(),
                        da_dv->typed_data(), da_dtau->typed_data(), a_out->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error rnea_derivatives_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> ext, ffi::ResultBuffer<ffi_dtype_v<T>> dtau_dq,
            ffi::ResultBuffer<ffi_dtype_v<T>> dtau_dv, ffi::ResultBuffer<ffi_dtype_v<T>> mass_out,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                T* mass_ptr = mass_out->element_count() > 0 ? mass_out->typed_data() : nullptr;
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::rnea_derivatives(lease.model(), lease->workspace, lease->derivatives,
                        q.typed_data(), v.typed_data(), a.typed_data(), ext_sf,
                        dtau_dq->typed_data(), dtau_dv->typed_data(), mass_ptr);
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::rnea_derivatives(lease.model(), *lease, q.typed_data(),
                        v.typed_data(), a.typed_data(), ext_ptr, dtau_dq->typed_data(),
                        dtau_dv->typed_data(), mass_ptr);
                }
                return ffi::Error::Success();
            });
        }

        // ---- rnea_keep & rnea_vjp_kept -------------------------------------------------------
        template <class T>
        ffi::Error rnea_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::rnea(lease.model(), lease->workspace, q.typed_data(), v.typed_data(),
                        a.typed_data(), ext_sf, tau->typed_data());
                    return ffi::Error::Success();
                }
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t state_packs
                    = articulus::simd::detail::RneaState<T, Width>::packs(lease.model(), *lease);
                const std::size_t state_scalars = state_packs * static_cast<std::size_t>(Width);
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (state_scalars > kept_elems) {
                    articulus::simd::rnea(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), ext_ptr, tau->typed_data());
                    return ffi::Error::Success();
                }
                T* kept_ptr = kept->typed_data();
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::RneaState<T, Width> state(
                        lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                    articulus::simd::detail::rnea_keep_state(lease.model(), *lease, state,
                        q.typed_data(), v.typed_data(), a.typed_data(), ext_ptr, tau->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(state_packs);
                    articulus::simd::detail::RneaState<T, Width> state(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::rnea_keep_state(lease.model(), *lease, state,
                        q.typed_data(), v.typed_data(), a.typed_data(), ext_ptr, tau->typed_data());
                    std::memcpy(kept_ptr, static_cast<const void*>(aligned_buf.data()),
                        state_scalars * sizeof(T));
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error rnea_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> tau_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> a_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t state_packs
                    = articulus::simd::detail::RneaState<T, Width>::packs(lease.model(), *lease);
                const std::size_t state_scalars = state_packs * static_cast<std::size_t>(Width);
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if ((batch == 1 && t <= 1) || state_scalars > kept_elems) {
                    articulus::simd::rnea_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), tau_bar.typed_data(), ext_ptr, lease.bundle().tmp_nv.data(),
                        q_bar->typed_data(), v_bar->typed_data(), a_bar->typed_data());
                    return ffi::Error::Success();
                }
                const T* kept_ptr = kept.typed_data();
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::RneaState<T, Width> state(lease.model(), *lease,
                        const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                    articulus::simd::detail::rnea_vjp_from_state(lease.model(), *lease, state,
                        v.typed_data(), a.typed_data(), tau_bar.typed_data(), ext_ptr,
                        q_bar->typed_data(), v_bar->typed_data(), a_bar->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(state_packs);
                    std::memcpy(static_cast<void*>(aligned_buf.data()), kept_ptr,
                        state_scalars * sizeof(T));
                    articulus::simd::detail::RneaState<T, Width> state(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::rnea_vjp_from_state(lease.model(), *lease, state,
                        v.typed_data(), a.typed_data(), tau_bar.typed_data(), ext_ptr,
                        q_bar->typed_data(), v_bar->typed_data(), a_bar->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- aba_keep & aba_vjp_kept ---------------------------------------------------------
        template <class T>
        ffi::Error aba_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::ResultBuffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> kept,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    articulus::aba(lease.model(), lease->workspace, q.typed_data(), v.typed_data(),
                        tau.typed_data(), ext_sf, a->typed_data());
                    return ffi::Error::Success();
                }
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t factor_packs
                    = articulus::simd::detail::AbaFactors<T, Width>::packs(lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t a_scalars = static_cast<std::size_t>(batch)
                    * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (factor_scalars + a_scalars > kept_elems) {
                    articulus::simd::aba(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), ext_ptr, a->typed_data());
                    return ffi::Error::Success();
                }
                T* kept_ptr = kept->typed_data();
                T* a_ptr = kept_ptr + factor_scalars;
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                    articulus::simd::detail::aba_keep_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), ext_ptr, a->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::aba_keep_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), ext_ptr, a->typed_data());
                    std::memcpy(kept_ptr, static_cast<const void*>(aligned_buf.data()),
                        factor_scalars * sizeof(T));
                }
                std::memcpy(a_ptr, a->typed_data(), a_scalars * sizeof(T));
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error aba_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> kept, ffi::Buffer<ffi_dtype_v<T>> a_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, ffi::ResultBuffer<ffi_dtype_v<T>> v_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const int t = eff_threads(threads);
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t factor_packs
                    = articulus::simd::detail::AbaFactors<T, Width>::packs(lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t a_scalars = static_cast<std::size_t>(batch)
                    * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if ((batch == 1 && t <= 1) || factor_scalars + a_scalars > kept_elems) {
                    articulus::simd::aba_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), a_bar.typed_data(), ext_ptr, lease.bundle().tmp_nv.data(),
                        tau_bar->typed_data(), q_bar->typed_data(), v_bar->typed_data());
                    return ffi::Error::Success();
                }
                const T* kept_ptr = kept.typed_data();
                const T* a_ptr = kept_ptr + factor_scalars;
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::AbaFactors<T, Width> factors(lease.model(), *lease,
                        const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                    articulus::simd::detail::aba_vjp_from_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), a_ptr, a_bar.typed_data(),
                        ext_ptr, tau_bar->typed_data(), q_bar->typed_data(), v_bar->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    std::memcpy(static_cast<void*>(aligned_buf.data()), kept_ptr,
                        factor_scalars * sizeof(T));
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::aba_vjp_from_factors(lease.model(), *lease, factors,
                        q.typed_data(), v.typed_data(), tau.typed_data(), a_ptr, a_bar.typed_data(),
                        ext_ptr, tau_bar->typed_data(), q_bar->typed_data(), v_bar->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- inverse_mass_matvec_keep & inverse_mass_matvec_vjp_kept -------------------------
        template <class T>
        ffi::Error inverse_mass_matvec_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::ResultBuffer<ffi_dtype_v<T>> z,
            ffi::ResultBuffer<ffi_dtype_v<T>> kept, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    articulus::inverse_mass_matvec(lease.model(), lease->workspace, lease->jvp,
                        q.typed_data(), x.typed_data(), z->typed_data());
                    return ffi::Error::Success();
                }
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t factor_packs
                    = articulus::simd::detail::AbaFactors<T, Width>::packs(lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t z_scalars = static_cast<std::size_t>(batch)
                    * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (factor_scalars + z_scalars > kept_elems) {
                    articulus::simd::inverse_mass_matvec(
                        lease.model(), *lease, q.typed_data(), x.typed_data(), z->typed_data());
                    return ffi::Error::Success();
                }
                T* kept_ptr = kept->typed_data();
                T* z_ptr = kept_ptr + factor_scalars;
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                    articulus::simd::detail::inverse_mass_matvec_keep_factors(lease.model(), *lease,
                        factors, q.typed_data(), x.typed_data(), z->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::inverse_mass_matvec_keep_factors(lease.model(), *lease,
                        factors, q.typed_data(), x.typed_data(), z->typed_data());
                    std::memcpy(kept_ptr, static_cast<const void*>(aligned_buf.data()),
                        factor_scalars * sizeof(T));
                }
                std::memcpy(z_ptr, z->typed_data(), z_scalars * sizeof(T));
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error inverse_mass_matvec_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> kept,
            ffi::Buffer<ffi_dtype_v<T>> z_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> x_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const int t = eff_threads(threads);
                BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                constexpr int Width = articulus::simd::native_width_v<T>;
                using PackT = articulus::simd::Pack<T, Width>;
                const std::size_t factor_packs
                    = articulus::simd::detail::AbaFactors<T, Width>::packs(lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t z_scalars = static_cast<std::size_t>(batch)
                    * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if ((batch == 1 && t <= 1) || factor_scalars + z_scalars > kept_elems) {
                    std::vector<T> z_tmp(z_scalars);
                    articulus::simd::inverse_mass_matvec_vjp(lease.model(), *lease, q.typed_data(),
                        x.typed_data(), z_bar.typed_data(), z_tmp.data(), q_bar->typed_data(),
                        x_bar->typed_data());
                    return ffi::Error::Success();
                }
                const T* kept_ptr = kept.typed_data();
                const T* z_ptr = kept_ptr + factor_scalars;
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    articulus::simd::detail::AbaFactors<T, Width> factors(lease.model(), *lease,
                        const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                    articulus::simd::detail::inverse_mass_matvec_vjp_from_factors(lease.model(),
                        *lease, factors, q.typed_data(), z_ptr, z_bar.typed_data(),
                        q_bar->typed_data(), x_bar->typed_data());
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    std::memcpy(static_cast<void*>(aligned_buf.data()), kept_ptr,
                        factor_scalars * sizeof(T));
                    articulus::simd::detail::AbaFactors<T, Width> factors(
                        lease.model(), *lease, aligned_buf.data());
                    articulus::simd::detail::inverse_mass_matvec_vjp_from_factors(lease.model(),
                        *lease, factors, q.typed_data(), z_ptr, z_bar.typed_data(),
                        q_bar->typed_data(), x_bar->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        // ---- fused val+jvp (single-pass forward-mode JVP returning primal + tangent) ---------
        template <class T>
        ffi::Error rnea_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> tau, ffi::ResultBuffer<ffi_dtype_v<T>> dtau,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T* dext_ptr = opt_ptr<T>(dext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    const auto* dext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(dext_ptr);
                    articulus::rnea_jvp(lease.model(), lease->workspace, lease->jvp, q.typed_data(),
                        v.typed_data(), a.typed_data(), dq.typed_data(), dv.typed_data(),
                        da.typed_data(), ext_sf, dext_sf, tau->typed_data(), dtau->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), dq.typed_data(), dv.typed_data(), da.typed_data(), ext_ptr,
                        dext_ptr, tau->typed_data(), dtau->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error aba_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> a, ffi::ResultBuffer<ffi_dtype_v<T>> da,
            std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                const T* ext_ptr = opt_ptr<T>(ext);
                const T* dext_ptr = opt_ptr<T>(dext);
                const int t = eff_threads(threads);
                if (batch == 1 && t <= 1) {
                    ScalarLease<T> lease(std::move(entry));
                    const auto* ext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(ext_ptr);
                    const auto* dext_sf
                        = reinterpret_cast<const articulus::SpatialForce<T>*>(dext_ptr);
                    articulus::aba_jvp(lease.model(), lease->workspace, lease->jvp, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), ext_sf, dext_sf, a->typed_data(), da->typed_data());
                } else {
                    BatchLease<T> lease(std::move(entry), static_cast<int>(batch), t);
                    articulus::simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(),
                        ext_ptr, dext_ptr, a->typed_data(), da->typed_data());
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error step_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q, ffi::Buffer<ffi_dtype_v<T>> v,
            ffi::Buffer<ffi_dtype_v<T>> tau, ffi::Buffer<ffi_dtype_v<T>> ext,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dtau, ffi::Buffer<ffi_dtype_v<T>> dext,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_next, ffi::ResultBuffer<ffi_dtype_v<T>> v_next,
            ffi::ResultBuffer<ffi_dtype_v<T>> dq_next, ffi::ResultBuffer<ffi_dtype_v<T>> dv_next,
            std::int64_t model_handle, std::int64_t threads, double dt)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(),
                    static_cast<T>(dt), opt_ptr<T>(ext), opt_ptr<T>(dext),
                    static_cast<const articulus::ContactForces<T>*>(nullptr),
                    q_next->typed_data(), v_next->typed_data(), dq_next->typed_data(),
                    dv_next->typed_data());
                return ffi::Error::Success();
            });
        }

        // ---- FFI symbol definitions ----------------------------------------------------------
        template <class T>
        ffi::Error mass_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> y,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::detail::mass_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    x.typed_data(), dq.typed_data(), dx.typed_data(), y->typed_data(),
                    dy->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error inverse_mass_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> x, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> z,
            ffi::ResultBuffer<ffi_dtype_v<T>> dz, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::detail::inverse_mass_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), x.typed_data(), dq.typed_data(), dx.typed_data(),
                    z->typed_data(), dz->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error nonlinear_effects_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::ResultBuffer<ffi_dtype_v<T>> h,
            ffi::ResultBuffer<ffi_dtype_v<T>> /*kept*/, std::int64_t model_handle,
            std::int64_t threads)
        {
            return nonlinear_effects_cpu<T>(q, v, h, model_handle, threads);
        }

        template <class T>
        ffi::Error nonlinear_effects_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> /*kept*/,
            ffi::Buffer<ffi_dtype_v<T>> h_bar, ffi::ResultBuffer<ffi_dtype_v<T>> q_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> v_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return nonlinear_effects_vjp_cpu<T>(q, v, h_bar, q_bar, v_bar, model_handle, threads);
        }

        template <class T>
        ffi::Error nonlinear_effects_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> h,
            ffi::ResultBuffer<ffi_dtype_v<T>> dh, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::nonlinear_effects_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dq.typed_data(), dv.typed_data(), h->typed_data(),
                    dh->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error generalized_gravity_keep_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::ResultBuffer<ffi_dtype_v<T>> g, ffi::ResultBuffer<ffi_dtype_v<T>> /*kept*/,
            std::int64_t model_handle, std::int64_t threads)
        {
            return generalized_gravity_cpu<T>(q, g, model_handle, threads);
        }

        template <class T>
        ffi::Error generalized_gravity_vjp_kept_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> /*kept*/, ffi::Buffer<ffi_dtype_v<T>> g_bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> q_bar, std::int64_t model_handle,
            std::int64_t threads)
        {
            return generalized_gravity_vjp_cpu<T>(q, g_bar, q_bar, model_handle, threads);
        }

        template <class T>
        ffi::Error generalized_gravity_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::ResultBuffer<ffi_dtype_v<T>> g,
            ffi::ResultBuffer<ffi_dtype_v<T>> dg, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::generalized_gravity_jvp(lease.model(), *lease, q.typed_data(),
                    dq.typed_data(), g->typed_data(), dg->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matrix_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> dq,
            ffi::Buffer<ffi_dtype_v<T>> dv, ffi::ResultBuffer<ffi_dtype_v<T>> C,
            ffi::ResultBuffer<ffi_dtype_v<T>> dC, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matrix_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), dq.typed_data(), dv.typed_data(), C->typed_data(),
                    dC->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> y,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_matvec_jvp(lease.model(), *lease, q.typed_data(),
                    v.typed_data(), x.typed_data(), dq.typed_data(), dv.typed_data(),
                    dx.typed_data(), y->typed_data(), dy->typed_data());
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error coriolis_transpose_matvec_val_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> q,
            ffi::Buffer<ffi_dtype_v<T>> v, ffi::Buffer<ffi_dtype_v<T>> x,
            ffi::Buffer<ffi_dtype_v<T>> dq, ffi::Buffer<ffi_dtype_v<T>> dv,
            ffi::Buffer<ffi_dtype_v<T>> dx, ffi::ResultBuffer<ffi_dtype_v<T>> y,
            ffi::ResultBuffer<ffi_dtype_v<T>> dy, std::int64_t model_handle, std::int64_t threads)
        {
            return run_ffi([&]() -> ffi::Error {
                const std::int64_t batch = leading_batch(q);
                if (batch == 0) {
                    return ffi::Error::Success();
                }
                auto entry = cpu_model_registry<T>().get(model_handle);
                if (!entry) {
                    return invalid_handle_error("CPU model", model_handle);
                }
                BatchLease<T> lease(
                    std::move(entry), static_cast<int>(batch), eff_threads(threads));
                articulus::simd::coriolis_transpose_matvec_jvp(lease.model(), *lease,
                    q.typed_data(), v.typed_data(), x.typed_data(), dq.typed_data(),
                    dv.typed_data(), dx.typed_data(), y->typed_data(), dy->typed_data());
                return ffi::Error::Success();
            });
        }

#define ARTICULUS_CPU_DYN_ATTRS_false                                                              \
    .Attr<std::int64_t>("model_handle").Attr<std::int64_t>("threads")
#define ARTICULUS_CPU_DYN_ATTRS_true                                                               \
    .Attr<std::int64_t>("model_handle").Attr<std::int64_t>("threads").Attr<double>("dt")

#define ARTICULUS_DEF_CPU_DYN(SYM, FN, NARGS, NRETS, HAS_DT)                                       \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_f32, FN<float>,                                            \
        ffi::Ffi::Bind() ARTICULUS_FFI_ARGS(NARGS, ffi::F32) ARTICULUS_FFI_RETS(NRETS, ffi::F32)   \
            ARTICULUS_CPU_DYN_ATTRS_##HAS_DT);                                                     \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_f64, FN<double>,                                           \
        ffi::Ffi::Bind() ARTICULUS_FFI_ARGS(NARGS, ffi::F64) ARTICULUS_FFI_RETS(NRETS, ffi::F64)   \
            ARTICULUS_CPU_DYN_ATTRS_##HAS_DT)

        ARTICULUS_DEF_CPU_DYN(rnea_cpu_h, rnea_cpu, 4, 1, false);
        ARTICULUS_DEF_CPU_DYN(rnea_keep_cpu_h, rnea_keep_cpu, 4, 2, false);
        ARTICULUS_DEF_CPU_DYN(rnea_jvp_cpu_h, rnea_jvp_cpu, 8, 1, false);
        ARTICULUS_DEF_CPU_DYN(rnea_val_jvp_cpu_h, rnea_val_jvp_cpu, 8, 2, false);
        ARTICULUS_DEF_CPU_DYN(rnea_vjp_cpu_h, rnea_vjp_cpu, 5, 3, false);
        ARTICULUS_DEF_CPU_DYN(rnea_vjp_kept_cpu_h, rnea_vjp_kept_cpu, 6, 3, false);

        ARTICULUS_DEF_CPU_DYN(aba_cpu_h, aba_cpu, 4, 1, false);
        ARTICULUS_DEF_CPU_DYN(aba_keep_cpu_h, aba_keep_cpu, 4, 2, false);
        ARTICULUS_DEF_CPU_DYN(aba_jvp_cpu_h, aba_jvp_cpu, 8, 1, false);
        ARTICULUS_DEF_CPU_DYN(aba_val_jvp_cpu_h, aba_val_jvp_cpu, 8, 2, false);
        ARTICULUS_DEF_CPU_DYN(aba_vjp_cpu_h, aba_vjp_cpu, 5, 3, false);
        ARTICULUS_DEF_CPU_DYN(aba_vjp_kept_cpu_h, aba_vjp_kept_cpu, 6, 3, false);

        ARTICULUS_DEF_CPU_DYN(forward_velocities_cpu_h, forward_velocities_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(crba_cpu_h, crba_cpu, 1, 1, false);
        ARTICULUS_DEF_CPU_DYN(inverse_mass_matrix_cpu_h, inverse_mass_matrix_cpu, 1, 1, false);

        ARTICULUS_DEF_CPU_DYN(mass_matvec_cpu_h, mass_matvec_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(mass_matvec_jvp_cpu_h, mass_matvec_jvp_cpu, 4, 1, false);
        ARTICULUS_DEF_CPU_DYN(mass_matvec_val_jvp_cpu_h, mass_matvec_val_jvp_cpu, 4, 2, false);
        ARTICULUS_DEF_CPU_DYN(mass_matvec_vjp_cpu_h, mass_matvec_vjp_cpu, 3, 2, false);

        ARTICULUS_DEF_CPU_DYN(inverse_mass_matvec_cpu_h, inverse_mass_matvec_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            inverse_mass_matvec_keep_cpu_h, inverse_mass_matvec_keep_cpu, 2, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            inverse_mass_matvec_jvp_cpu_h, inverse_mass_matvec_jvp_cpu, 4, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            inverse_mass_matvec_val_jvp_cpu_h, inverse_mass_matvec_val_jvp_cpu, 4, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            inverse_mass_matvec_vjp_cpu_h, inverse_mass_matvec_vjp_cpu, 3, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            inverse_mass_matvec_vjp_kept_cpu_h, inverse_mass_matvec_vjp_kept_cpu, 4, 2, false);

        ARTICULUS_DEF_CPU_DYN(step_cpu_h, step_cpu, 4, 2, true);
        ARTICULUS_DEF_CPU_DYN(step_keep_cpu_h, step_keep_cpu, 4, 3, true);
        ARTICULUS_DEF_CPU_DYN(step_jvp_cpu_h, step_jvp_cpu, 8, 2, true);
        ARTICULUS_DEF_CPU_DYN(step_val_jvp_cpu_h, step_val_jvp_cpu, 8, 4, true);
        ARTICULUS_DEF_CPU_DYN(step_vjp_cpu_h, step_vjp_cpu, 7, 3, true);
        ARTICULUS_DEF_CPU_DYN(step_vjp_kept_cpu_h, step_vjp_kept_cpu, 8, 3, true);

        ARTICULUS_DEF_CPU_DYN(nonlinear_effects_cpu_h, nonlinear_effects_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(nonlinear_effects_keep_cpu_h, nonlinear_effects_keep_cpu, 2, 2, false);
        ARTICULUS_DEF_CPU_DYN(nonlinear_effects_jvp_cpu_h, nonlinear_effects_jvp_cpu, 4, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            nonlinear_effects_val_jvp_cpu_h, nonlinear_effects_val_jvp_cpu, 4, 2, false);
        ARTICULUS_DEF_CPU_DYN(nonlinear_effects_vjp_cpu_h, nonlinear_effects_vjp_cpu, 3, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            nonlinear_effects_vjp_kept_cpu_h, nonlinear_effects_vjp_kept_cpu, 4, 2, false);

        ARTICULUS_DEF_CPU_DYN(generalized_gravity_cpu_h, generalized_gravity_cpu, 1, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            generalized_gravity_keep_cpu_h, generalized_gravity_keep_cpu, 1, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            generalized_gravity_jvp_cpu_h, generalized_gravity_jvp_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            generalized_gravity_val_jvp_cpu_h, generalized_gravity_val_jvp_cpu, 2, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            generalized_gravity_vjp_cpu_h, generalized_gravity_vjp_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            generalized_gravity_vjp_kept_cpu_h, generalized_gravity_vjp_kept_cpu, 3, 1, false);

        ARTICULUS_DEF_CPU_DYN(coriolis_matrix_cpu_h, coriolis_matrix_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(coriolis_matrix_jvp_cpu_h, coriolis_matrix_jvp_cpu, 4, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            coriolis_matrix_val_jvp_cpu_h, coriolis_matrix_val_jvp_cpu, 4, 2, false);
        ARTICULUS_DEF_CPU_DYN(coriolis_matrix_vjp_cpu_h, coriolis_matrix_vjp_cpu, 3, 2, false);

        ARTICULUS_DEF_CPU_DYN(coriolis_matvec_cpu_h, coriolis_matvec_cpu, 3, 1, false);
        ARTICULUS_DEF_CPU_DYN(coriolis_matvec_jvp_cpu_h, coriolis_matvec_jvp_cpu, 6, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            coriolis_matvec_val_jvp_cpu_h, coriolis_matvec_val_jvp_cpu, 6, 2, false);
        ARTICULUS_DEF_CPU_DYN(coriolis_matvec_vjp_cpu_h, coriolis_matvec_vjp_cpu, 4, 3, false);

        ARTICULUS_DEF_CPU_DYN(
            coriolis_transpose_matvec_cpu_h, coriolis_transpose_matvec_cpu, 3, 1, false);
        ARTICULUS_DEF_CPU_DYN(
            coriolis_transpose_matvec_jvp_cpu_h, coriolis_transpose_matvec_jvp_cpu, 6, 1, false);
        ARTICULUS_DEF_CPU_DYN(coriolis_transpose_matvec_val_jvp_cpu_h,
            coriolis_transpose_matvec_val_jvp_cpu, 6, 2, false);
        ARTICULUS_DEF_CPU_DYN(
            coriolis_transpose_matvec_vjp_cpu_h, coriolis_transpose_matvec_vjp_cpu, 4, 3, false);

        ARTICULUS_DEF_CPU_DYN(potential_energy_cpu_h, potential_energy_cpu, 1, 1, false);
        ARTICULUS_DEF_CPU_DYN(potential_energy_grad_cpu_h, potential_energy_grad_cpu, 1, 2, false);
        ARTICULUS_DEF_CPU_DYN(kinetic_energy_cpu_h, kinetic_energy_cpu, 2, 1, false);
        ARTICULUS_DEF_CPU_DYN(kinetic_energy_grad_cpu_h, kinetic_energy_grad_cpu, 2, 3, false);

        ARTICULUS_DEF_CPU_DYN(aba_derivatives_cpu_h, aba_derivatives_cpu, 4, 4, false);
        ARTICULUS_DEF_CPU_DYN(rnea_derivatives_cpu_h, rnea_derivatives_cpu, 4, 3, false);

#undef ARTICULUS_DEF_CPU_DYN

    } // namespace

    void register_jax_ffi_cpu_dynamics(nb::dict& targets)
    {
#define REG(NAME, SYM)                                                                             \
    targets["articulus." NAME ".f32"] = make_ffi_capsule(SYM##_f32);                               \
    targets["articulus." NAME ".f64"] = make_ffi_capsule(SYM##_f64)

        REG("rnea", rnea_cpu_h);
        REG("rnea_keep", rnea_keep_cpu_h);
        REG("rnea_jvp", rnea_jvp_cpu_h);
        REG("rnea_val_jvp", rnea_val_jvp_cpu_h);
        REG("rnea_vjp", rnea_vjp_cpu_h);
        REG("rnea_vjp_kept", rnea_vjp_kept_cpu_h);
        REG("aba", aba_cpu_h);
        REG("aba_keep", aba_keep_cpu_h);
        REG("aba_jvp", aba_jvp_cpu_h);
        REG("aba_val_jvp", aba_val_jvp_cpu_h);
        REG("aba_vjp", aba_vjp_cpu_h);
        REG("aba_vjp_kept", aba_vjp_kept_cpu_h);
        REG("forward_velocities", forward_velocities_cpu_h);
        REG("crba", crba_cpu_h);
        REG("inverse_mass_matrix", inverse_mass_matrix_cpu_h);
        REG("mass_matvec", mass_matvec_cpu_h);
        REG("mass_matvec_jvp", mass_matvec_jvp_cpu_h);
        REG("mass_matvec_val_jvp", mass_matvec_val_jvp_cpu_h);
        REG("mass_matvec_vjp", mass_matvec_vjp_cpu_h);
        REG("inverse_mass_matvec", inverse_mass_matvec_cpu_h);
        REG("inverse_mass_matvec_keep", inverse_mass_matvec_keep_cpu_h);
        REG("inverse_mass_matvec_jvp", inverse_mass_matvec_jvp_cpu_h);
        REG("inverse_mass_matvec_val_jvp", inverse_mass_matvec_val_jvp_cpu_h);
        REG("inverse_mass_matvec_vjp", inverse_mass_matvec_vjp_cpu_h);
        REG("inverse_mass_matvec_vjp_kept", inverse_mass_matvec_vjp_kept_cpu_h);
        REG("step", step_cpu_h);
        REG("step_keep", step_keep_cpu_h);
        REG("step_jvp", step_jvp_cpu_h);
        REG("step_val_jvp", step_val_jvp_cpu_h);
        REG("step_vjp", step_vjp_cpu_h);
        REG("step_vjp_kept", step_vjp_kept_cpu_h);
        REG("nonlinear_effects", nonlinear_effects_cpu_h);
        REG("nonlinear_effects_keep", nonlinear_effects_keep_cpu_h);
        REG("nonlinear_effects_jvp", nonlinear_effects_jvp_cpu_h);
        REG("nonlinear_effects_val_jvp", nonlinear_effects_val_jvp_cpu_h);
        REG("nonlinear_effects_vjp", nonlinear_effects_vjp_cpu_h);
        REG("nonlinear_effects_vjp_kept", nonlinear_effects_vjp_kept_cpu_h);
        REG("generalized_gravity", generalized_gravity_cpu_h);
        REG("generalized_gravity_keep", generalized_gravity_keep_cpu_h);
        REG("generalized_gravity_jvp", generalized_gravity_jvp_cpu_h);
        REG("generalized_gravity_val_jvp", generalized_gravity_val_jvp_cpu_h);
        REG("generalized_gravity_vjp", generalized_gravity_vjp_cpu_h);
        REG("generalized_gravity_vjp_kept", generalized_gravity_vjp_kept_cpu_h);
        REG("coriolis_matrix", coriolis_matrix_cpu_h);
        REG("coriolis_matrix_jvp", coriolis_matrix_jvp_cpu_h);
        REG("coriolis_matrix_val_jvp", coriolis_matrix_val_jvp_cpu_h);
        REG("coriolis_matrix_vjp", coriolis_matrix_vjp_cpu_h);
        REG("coriolis_matvec", coriolis_matvec_cpu_h);
        REG("coriolis_matvec_jvp", coriolis_matvec_jvp_cpu_h);
        REG("coriolis_matvec_val_jvp", coriolis_matvec_val_jvp_cpu_h);
        REG("coriolis_matvec_vjp", coriolis_matvec_vjp_cpu_h);
        REG("coriolis_transpose_matvec", coriolis_transpose_matvec_cpu_h);
        REG("coriolis_transpose_matvec_jvp", coriolis_transpose_matvec_jvp_cpu_h);
        REG("coriolis_transpose_matvec_val_jvp", coriolis_transpose_matvec_val_jvp_cpu_h);
        REG("coriolis_transpose_matvec_vjp", coriolis_transpose_matvec_vjp_cpu_h);
        REG("potential_energy", potential_energy_cpu_h);
        REG("potential_energy_grad", potential_energy_grad_cpu_h);
        REG("kinetic_energy", kinetic_energy_cpu_h);
        REG("kinetic_energy_grad", kinetic_energy_grad_cpu_h);
        REG("aba_derivatives", aba_derivatives_cpu_h);
        REG("rnea_derivatives", rnea_derivatives_cpu_h);

#undef REG
    }

} // namespace articulus_py::jax_ffi
