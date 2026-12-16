#include "jax_ffi_cpu_common.hpp"

#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/detail/constrained_factors.hpp>
#include <articulus/algorithm/simd/contacts.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/step.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

namespace articulus_py::jax_ffi
{
    namespace
    {
        namespace simd = articulus::simd;

        template <class T> using InBuf = ffi::Buffer<ffi_dtype_v<T>>;
        template <class T> using OutBuf = ffi::ResultBuffer<ffi_dtype_v<T>>;

        template <class T>
        inline void apply_guess_cpu(const InBuf<T>& guess, T* lambda_buf, std::size_t count,
            articulus::ConstraintSettings<T>& s)
        {
            if (guess.element_count() > 0) {
                std::copy_n(guess.typed_data(), count, lambda_buf);
                s.warm_start = true;
            } else {
                s.warm_start = false;
            }
        }

        // ---- contact_acceleration ----------------------------------------------------------
        template <class T>
        ffi::Error cpu_contact_acceleration(InBuf<T> q, InBuf<T> v, InBuf<T> a, OutBuf<T> r,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                simd::contact_acceleration(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), a.typed_data(), r->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_contact_acceleration_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> da, OutBuf<T> dr, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                T* r_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(B) * m);
                simd::contact_acceleration_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), a.typed_data(), dq.typed_data(), dv.typed_data(),
                    da.typed_data(), r_tmp, dr->typed_data(), static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error cpu_contact_acceleration_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> r_bar,
            OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> a_bar, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                const std::size_t m = static_cast<std::size_t>(contacts->force_dimension());
                T* r_tmp = lease.bundle().ensure_scratch(
                    lease.bundle().scratch_a, static_cast<std::size_t>(B) * m);
                simd::contact_acceleration_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), a.typed_data(), r_bar.typed_data(), r_tmp, q_bar->typed_data(),
                    v_bar->typed_data(), a_bar->typed_data());
            });
        }

        // ---- contact_jacobian_transpose_matvec ---------------------------------------------
        template <class T>
        ffi::Error cpu_contact_jt_mv(InBuf<T> q, InBuf<T> forces, OutBuf<T> y, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data() };
                simd::contact_jacobian_transpose_matvec(
                    lease.model(), *lease, cf, q.typed_data(), y->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_contact_jt_mv_jvp(InBuf<T> q, InBuf<T> forces, InBuf<T> dq, InBuf<T> df,
            OutBuf<T> dy, std::int64_t model_h, std::int64_t contacts_h, std::int64_t group_count,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data(),
                    df.typed_data() };
                simd::contact_jacobian_transpose_matvec_jvp(lease.model(), *lease, cf,
                    q.typed_data(), dq.typed_data(), lease.bundle().tmp_nv.data(), dy->typed_data(),
                    static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error cpu_contact_jt_mv_vjp(InBuf<T> q, InBuf<T> forces, InBuf<T> y_bar,
            OutBuf<T> q_bar, OutBuf<T> f_bar, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data(), nullptr,
                    f_bar->typed_data() };
                simd::contact_jacobian_transpose_matvec_vjp(lease.model(), *lease, cf,
                    q.typed_data(), y_bar.typed_data(), lease.bundle().tmp_nv.data(),
                    q_bar->typed_data());
            });
        }

        // ---- constrained_aba ---------------------------------------------------------------
        template <class T>
        ffi::Error cpu_constrained_aba(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, OutBuf<T> a, OutBuf<T> lam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                simd::constrained_aba(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), tau.typed_data(), s, a->typed_data(), lam->typed_data(),
                    opt_in_ptr<T>(refs), opt_in_ptr<T>(ext));
            });
        }

        template <class T>
        ffi::Error cpu_constrained_aba_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext,
            OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                if (group_count <= 1) {
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), s, lease.bundle().tmp_nv.data(), lam_tmp,
                        da->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                     .with_dq(dq.typed_data())
                                     .with_dv(dv.typed_data())
                                     .with_dtau(dtau.typed_data())
                                     .with_external_forces(opt_in_ptr<T>(dext));
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), group, s, lease.bundle().tmp_nv.data(),
                        lam_tmp, da->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_constrained_aba_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext,
            OutBuf<T> a, OutBuf<T> lam, OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                if (group_count <= 1) {
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), s, a->typed_data(), lam->typed_data(), da->typed_data(),
                        dlam->typed_data(), opt_in_ptr<T>(refs), opt_in_ptr<T>(ext),
                        opt_in_ptr<T>(dext));
                } else {
                    auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                     .with_dq(dq.typed_data())
                                     .with_dv(dv.typed_data())
                                     .with_dtau(dtau.typed_data())
                                     .with_external_forces(opt_in_ptr<T>(dext));
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), group, s, a->typed_data(),
                        lam->typed_data(), da->typed_data(), dlam->typed_data(),
                        opt_in_ptr<T>(refs), opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_constrained_aba_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> a_bar, InBuf<T> lam_bar, OutBuf<T> q_bar,
            OutBuf<T> v_bar, OutBuf<T> tau_bar, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                simd::constrained_aba_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), tau.typed_data(), a_bar.typed_data(), opt_in_ptr<T>(lam_bar), s,
                    lease.bundle().tmp_nv.data(), lam_tmp, q_bar->typed_data(), v_bar->typed_data(),
                    tau_bar->typed_data(), opt_in_ptr<T>(refs), opt_in_ptr<T>(ext));
            });
        }

        template <class T>
        ffi::Error cpu_constrained_aba_keep(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, OutBuf<T> a, OutBuf<T> lam, OutBuf<T> kept,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                constexpr int Width = simd::native_width_v<T>;
                using PackT = simd::Pack<T, Width>;
                const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                const std::size_t factor_packs
                    = direct ? simd::detail::DirectFactors<T, Width>::packs(
                                   lease.model(), *contacts, *lease)
                             : simd::detail::ConstrainedFactors<T, Width>::packs(
                                   lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (factor_scalars > kept_elems) {
                    simd::constrained_aba(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), s, a->typed_data(), lam->typed_data(),
                        opt_in_ptr<T>(refs), opt_in_ptr<T>(ext));
                    return;
                }
                T* kept_ptr = kept->typed_data();
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                const simd::detail::ConstraintExternal<T> ext_wrap { opt_in_ptr<T>(ext) };
                if (aligned) {
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, reinterpret_cast<PackT*>(kept_ptr));
                        simd::detail::direct_constrained_aba_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), tau.typed_data(), s, factors,
                            a->typed_data(), lam->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                        simd::detail::constrained_aba_keep_factors(lease.model(), *lease, *contacts,
                            q.typed_data(), v.typed_data(), tau.typed_data(), s, factors,
                            a->typed_data(), lam->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    }
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, aligned_buf.data());
                        simd::detail::direct_constrained_aba_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), tau.typed_data(), s, factors,
                            a->typed_data(), lam->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, aligned_buf.data());
                        simd::detail::constrained_aba_keep_factors(lease.model(), *lease, *contacts,
                            q.typed_data(), v.typed_data(), tau.typed_data(), s, factors,
                            a->typed_data(), lam->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    }
                    std::memcpy(kept_ptr, static_cast<const void*>(aligned_buf.data()),
                        factor_scalars * sizeof(T));
                }
            });
        }

        template <class T>
        ffi::Error cpu_constrained_aba_vjp_kept(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> a, InBuf<T> lam, InBuf<T> kept, InBuf<T> a_bar,
            InBuf<T> lam_bar, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                constexpr int Width = simd::native_width_v<T>;
                using PackT = simd::Pack<T, Width>;
                const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                const std::size_t factor_packs
                    = direct ? simd::detail::DirectFactors<T, Width>::packs(
                                   lease.model(), *contacts, *lease)
                             : simd::detail::ConstrainedFactors<T, Width>::packs(
                                   lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if (factor_scalars > kept_elems) {
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                    apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                    simd::constrained_aba_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), a_bar.typed_data(),
                        opt_in_ptr<T>(lam_bar), s, lease.bundle().tmp_nv.data(), lam_tmp,
                        q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                        opt_in_ptr<T>(refs), opt_in_ptr<T>(ext));
                    return;
                }
                const T* kept_ptr = kept.typed_data();
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                const simd::detail::ConstraintExternal<T> ext_wrap { opt_in_ptr<T>(ext) };
                if (aligned) {
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(lease.model(), *contacts,
                            *lease, const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                        simd::detail::direct_constrained_aba_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), a.typed_data(),
                            lam.typed_data(), a_bar.typed_data(), opt_in_ptr<T>(lam_bar), s,
                            factors, q_bar->typed_data(), v_bar->typed_data(),
                            tau_bar->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(lease.model(), *lease,
                            const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                        simd::detail::constrained_aba_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), a.typed_data(),
                            lam.typed_data(), a_bar.typed_data(), opt_in_ptr<T>(lam_bar), s,
                            factors, q_bar->typed_data(), v_bar->typed_data(),
                            tau_bar->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    }
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    std::memcpy(static_cast<void*>(aligned_buf.data()), kept_ptr,
                        factor_scalars * sizeof(T));
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, aligned_buf.data());
                        simd::detail::direct_constrained_aba_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), a.typed_data(),
                            lam.typed_data(), a_bar.typed_data(), opt_in_ptr<T>(lam_bar), s,
                            factors, q_bar->typed_data(), v_bar->typed_data(),
                            tau_bar->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, aligned_buf.data());
                        simd::detail::constrained_aba_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), a.typed_data(),
                            lam.typed_data(), a_bar.typed_data(), opt_in_ptr<T>(lam_bar), s,
                            factors, q_bar->typed_data(), v_bar->typed_data(),
                            tau_bar->typed_data(), opt_in_ptr<T>(refs), ext_wrap);
                    }
                }
            });
        }

        // ---- impulse_dynamics --------------------------------------------------------------
        template <class T>
        ffi::Error cpu_impulse_dynamics(InBuf<T> q, InBuf<T> v, InBuf<T> guess, OutBuf<T> vp,
            OutBuf<T> imp, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, imp->typed_data(), bm, s);
                simd::impulse_dynamics(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), static_cast<T>(restitution), s, vp->typed_data(),
                    imp->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_impulse_dynamics_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> dq,
            InBuf<T> dv, OutBuf<T> dvp, OutBuf<T> dimp, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution, std::int64_t group_count,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* imp_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, imp_tmp, bm, s);
                if (group_count <= 1) {
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), dq.typed_data(),
                        dv.typed_data(), s, lease.bundle().tmp_nv.data(), imp_tmp,
                        dvp->typed_data(), dimp->typed_data());
                } else {
                    auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                     .with_dq(dq.typed_data())
                                     .with_dv(dv.typed_data());
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), group, s,
                        lease.bundle().tmp_nv.data(), imp_tmp, dvp->typed_data(),
                        dimp->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_impulse_dynamics_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> vp_bar,
            InBuf<T> imp_bar, OutBuf<T> q_bar, OutBuf<T> v_bar, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double restitution, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* imp_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, imp_tmp, bm, s);
                simd::impulse_dynamics_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), static_cast<T>(restitution), vp_bar.typed_data(),
                    opt_in_ptr<T>(imp_bar), s, lease.bundle().tmp_nv.data(), imp_tmp,
                    q_bar->typed_data(), v_bar->typed_data());
            });
        }

        // ---- constrained_step --------------------------------------------------------------
        template <class T>
        ffi::Error cpu_constrained_step(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> lam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                simd::constrained_step(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), tau.typed_data(), static_cast<T>(dt), s, qn->typed_data(),
                    vn->typed_data(), lam->typed_data(), opt_in_ptr<T>(refs),
                    static_cast<const articulus::ContactForces<T>*>(nullptr), opt_in_ptr<T>(ext));
            });
        }

        template <class T>
        ffi::Error cpu_constrained_step_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext,
            OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double dt, std::int64_t group_count,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                if (group_count <= 1) {
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), static_cast<T>(dt), s, lease.bundle().tmp_nq.data(),
                        lease.bundle().tmp_nv.data(), lam_tmp, dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                     .with_dq(dq.typed_data())
                                     .with_dv(dv.typed_data())
                                     .with_dtau(dtau.typed_data())
                                     .with_external_forces(opt_in_ptr<T>(dext));
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), group, static_cast<T>(dt), s,
                        lease.bundle().tmp_nq.data(), lease.bundle().tmp_nv.data(), lam_tmp,
                        dqn->typed_data(), dvn->typed_data(), dlam->typed_data(),
                        opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_constrained_step_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> vn, InBuf<T> qn_bar, InBuf<T> vn_bar,
            InBuf<T> lam_bar, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                simd::constrained_step_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), tau.typed_data(), static_cast<T>(dt), vn.typed_data(),
                    opt_in_ptr<T>(qn_bar), opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s,
                    lam_tmp, q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                    opt_in_ptr<T>(refs), static_cast<const articulus::ContactForces<T>*>(nullptr),
                    opt_in_ptr<T>(ext));
            });
        }

        // ---- Fused val+JVP & kept-factor VJP for remaining contact ops ---------------------
        template <class T>
        ffi::Error cpu_contact_acceleration_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> da, OutBuf<T> r, OutBuf<T> dr, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                simd::contact_acceleration_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), a.typed_data(), dq.typed_data(), dv.typed_data(),
                    da.typed_data(), r->typed_data(), dr->typed_data(),
                    static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error cpu_contact_jt_mv_val_jvp(InBuf<T> q, InBuf<T> forces, InBuf<T> dq, InBuf<T> df,
            OutBuf<T> y, OutBuf<T> dy, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data(),
                    df.typed_data() };
                simd::contact_jacobian_transpose_matvec_jvp(lease.model(), *lease, cf,
                    q.typed_data(), dq.typed_data(), y->typed_data(), dy->typed_data(),
                    static_cast<int>(group_count));
            });
        }

        template <class T>
        ffi::Error cpu_impulse_dynamics_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> dq,
            InBuf<T> dv, OutBuf<T> vp, OutBuf<T> imp, OutBuf<T> dvp, OutBuf<T> dimp,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, imp->typed_data(), bm, s);
                if (group_count <= 1) {
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), dq.typed_data(),
                        dv.typed_data(), s, vp->typed_data(), imp->typed_data(), dvp->typed_data(),
                        dimp->typed_data());
                } else {
                    auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                     .with_dq(dq.typed_data())
                                     .with_dv(dv.typed_data());
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), group, s, vp->typed_data(),
                        imp->typed_data(), dvp->typed_data(), dimp->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_impulse_dynamics_keep(InBuf<T> q, InBuf<T> v, InBuf<T> guess, OutBuf<T> vp,
            OutBuf<T> imp, OutBuf<T> kept, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double restitution, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, imp->typed_data(), bm, s);
                constexpr int Width = simd::native_width_v<T>;
                using PackT = simd::Pack<T, Width>;
                const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                const std::size_t factor_packs
                    = direct ? simd::detail::DirectFactors<T, Width>::packs(
                                   lease.model(), *contacts, *lease)
                             : simd::detail::ConstrainedFactors<T, Width>::packs(
                                   lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t bnv
                    = static_cast<std::size_t>(B) * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (factor_scalars + bnv > kept_elems) {
                    simd::impulse_dynamics(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), s, vp->typed_data(),
                        imp->typed_data());
                    return;
                }
                T* kept_ptr = kept->typed_data();
                T* saved_ptr = kept_ptr + (kept_elems - bnv);
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, reinterpret_cast<PackT*>(kept_ptr));
                        simd::detail::direct_impulse_dynamics_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), static_cast<T>(restitution),
                            s, factors, vp->typed_data(), imp->typed_data(), saved_ptr);
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                        simd::detail::impulse_dynamics_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), static_cast<T>(restitution),
                            s, factors, vp->typed_data(), imp->typed_data(), saved_ptr);
                    }
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, aligned_buf.data());
                        simd::detail::direct_impulse_dynamics_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), static_cast<T>(restitution),
                            s, factors, vp->typed_data(), imp->typed_data(), saved_ptr);
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, aligned_buf.data());
                        simd::detail::impulse_dynamics_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), static_cast<T>(restitution),
                            s, factors, vp->typed_data(), imp->typed_data(), saved_ptr);
                    }
                    std::memcpy(kept_ptr, static_cast<const void*>(aligned_buf.data()),
                        factor_scalars * sizeof(T));
                }
            });
        }

        template <class T>
        ffi::Error cpu_impulse_dynamics_vjp_kept(InBuf<T> q, InBuf<T> v, InBuf<T> guess,
            InBuf<T> imp, InBuf<T> kept, InBuf<T> vp_bar, InBuf<T> imp_bar, OutBuf<T> q_bar,
            OutBuf<T> v_bar, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double restitution,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                constexpr int Width = simd::native_width_v<T>;
                using PackT = simd::Pack<T, Width>;
                const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                const std::size_t factor_packs
                    = direct ? simd::detail::DirectFactors<T, Width>::packs(
                                   lease.model(), *contacts, *lease)
                             : simd::detail::ConstrainedFactors<T, Width>::packs(
                                   lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t bnv
                    = static_cast<std::size_t>(B) * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if (factor_scalars + bnv > kept_elems) {
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* imp_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                    apply_guess_cpu<T>(guess, imp_tmp, bm, s);
                    simd::impulse_dynamics_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), vp_bar.typed_data(),
                        opt_in_ptr<T>(imp_bar), s, lease.bundle().tmp_nv.data(), imp_tmp,
                        q_bar->typed_data(), v_bar->typed_data());
                    return;
                }
                const T* kept_ptr = kept.typed_data();
                const T* saved_ptr = kept_ptr + (kept_elems - bnv);
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(lease.model(), *contacts,
                            *lease, const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                        simd::detail::direct_impulse_dynamics_vjp_from_factors(lease.model(),
                            *lease, *contacts, q.typed_data(), v.typed_data(), saved_ptr,
                            imp.typed_data(), static_cast<T>(restitution), vp_bar.typed_data(),
                            opt_in_ptr<T>(imp_bar), s, factors, q_bar->typed_data(),
                            v_bar->typed_data());
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(lease.model(), *lease,
                            const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                        simd::detail::impulse_dynamics_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), saved_ptr, imp.typed_data(),
                            static_cast<T>(restitution), vp_bar.typed_data(),
                            opt_in_ptr<T>(imp_bar), s, factors, q_bar->typed_data(),
                            v_bar->typed_data());
                    }
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    std::memcpy(aligned_buf.data(), static_cast<const void*>(kept_ptr),
                        factor_scalars * sizeof(T));
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, aligned_buf.data());
                        simd::detail::direct_impulse_dynamics_vjp_from_factors(lease.model(),
                            *lease, *contacts, q.typed_data(), v.typed_data(), saved_ptr,
                            imp.typed_data(), static_cast<T>(restitution), vp_bar.typed_data(),
                            opt_in_ptr<T>(imp_bar), s, factors, q_bar->typed_data(),
                            v_bar->typed_data());
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, aligned_buf.data());
                        simd::detail::impulse_dynamics_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), saved_ptr, imp.typed_data(),
                            static_cast<T>(restitution), vp_bar.typed_data(),
                            opt_in_ptr<T>(imp_bar), s, factors, q_bar->typed_data(),
                            v_bar->typed_data());
                    }
                }
            });
        }

        template <class T>
        ffi::Error cpu_constrained_step_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext,
            OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> lam, OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                if (group_count <= 1) {
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), static_cast<T>(dt), s, qn->typed_data(),
                        vn->typed_data(), lam->typed_data(), dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto group = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                     .with_dq(dq.typed_data())
                                     .with_dv(dv.typed_data())
                                     .with_dtau(dtau.typed_data())
                                     .with_external_forces(opt_in_ptr<T>(dext));
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), group, static_cast<T>(dt), s,
                        qn->typed_data(), vn->typed_data(), lam->typed_data(), dqn->typed_data(),
                        dvn->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_constrained_step_keep(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> lam,
            OutBuf<T> kept, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                constexpr int Width = simd::native_width_v<T>;
                using PackT = simd::Pack<T, Width>;
                const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                const std::size_t factor_packs
                    = direct ? simd::detail::DirectFactors<T, Width>::packs(
                                   lease.model(), *contacts, *lease)
                             : simd::detail::ConstrainedFactors<T, Width>::packs(
                                   lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t bnv
                    = static_cast<std::size_t>(B) * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept->element_count());
                if (factor_scalars + bnv > kept_elems) {
                    simd::constrained_step(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), static_cast<T>(dt), s, qn->typed_data(),
                        vn->typed_data(), lam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext));
                    return;
                }
                T* kept_ptr = kept->typed_data();
                T* saved_ptr = kept_ptr + (kept_elems - bnv);
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, reinterpret_cast<PackT*>(kept_ptr));
                        simd::detail::direct_constrained_step_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), tau.typed_data(),
                            static_cast<T>(dt), s, factors, qn->typed_data(), vn->typed_data(),
                            lam->typed_data(), opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, reinterpret_cast<PackT*>(kept_ptr));
                        simd::detail::constrained_step_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), tau.typed_data(),
                            static_cast<T>(dt), s, factors, qn->typed_data(), vn->typed_data(),
                            lam->typed_data(), opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    }
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, aligned_buf.data());
                        simd::detail::direct_constrained_step_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), tau.typed_data(),
                            static_cast<T>(dt), s, factors, qn->typed_data(), vn->typed_data(),
                            lam->typed_data(), opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, aligned_buf.data());
                        simd::detail::constrained_step_keep_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), tau.typed_data(),
                            static_cast<T>(dt), s, factors, qn->typed_data(), vn->typed_data(),
                            lam->typed_data(), opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    }
                    std::memcpy(kept_ptr, static_cast<const void*>(aligned_buf.data()),
                        factor_scalars * sizeof(T));
                }
                std::copy_n((*lease).step_storage().a.data(), bnv, saved_ptr);
            });
        }

        template <class T>
        ffi::Error cpu_constrained_step_vjp_kept(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> vn, InBuf<T> lam, InBuf<T> kept,
            InBuf<T> qn_bar, InBuf<T> vn_bar, InBuf<T> lam_bar, OutBuf<T> q_bar, OutBuf<T> v_bar,
            OutBuf<T> tau_bar, std::int64_t model_h, std::int64_t contacts_h, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, double dt,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                constexpr int Width = simd::native_width_v<T>;
                using PackT = simd::Pack<T, Width>;
                const bool direct = s.solver == articulus::ConstraintSolver::Direct;
                const std::size_t factor_packs
                    = direct ? simd::detail::DirectFactors<T, Width>::packs(
                                   lease.model(), *contacts, *lease)
                             : simd::detail::ConstrainedFactors<T, Width>::packs(
                                   lease.model(), *lease);
                const std::size_t factor_scalars = factor_packs * static_cast<std::size_t>(Width);
                const std::size_t bnv
                    = static_cast<std::size_t>(B) * static_cast<std::size_t>(lease.model().nv());
                const std::size_t kept_elems = static_cast<std::size_t>(kept.element_count());
                if (factor_scalars + bnv > kept_elems) {
                    const std::size_t bm = static_cast<std::size_t>(B)
                        * static_cast<std::size_t>(contacts->force_dimension());
                    T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                    apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                    simd::constrained_step_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), static_cast<T>(dt), vn.typed_data(),
                        opt_in_ptr<T>(qn_bar), opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s,
                        lam_tmp, q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                        opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext));
                    return;
                }
                const T* kept_ptr = kept.typed_data();
                const T* saved_ptr = kept_ptr + (kept_elems - bnv);
                const bool aligned
                    = (reinterpret_cast<std::uintptr_t>(kept_ptr) % alignof(PackT)) == 0;
                if (aligned) {
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(lease.model(), *contacts,
                            *lease, const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                        simd::detail::direct_constrained_step_vjp_from_factors(lease.model(),
                            *lease, *contacts, q.typed_data(), v.typed_data(), saved_ptr,
                            lam.typed_data(), static_cast<T>(dt), vn.typed_data(),
                            opt_in_ptr<T>(qn_bar), opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s,
                            factors, q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                            opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(lease.model(), *lease,
                            const_cast<PackT*>(reinterpret_cast<const PackT*>(kept_ptr)));
                        simd::detail::constrained_step_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), saved_ptr, lam.typed_data(),
                            static_cast<T>(dt), vn.typed_data(), opt_in_ptr<T>(qn_bar),
                            opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s, factors,
                            q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                            opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    }
                } else {
                    std::vector<PackT> aligned_buf(factor_packs);
                    std::memcpy(aligned_buf.data(), static_cast<const void*>(kept_ptr),
                        factor_scalars * sizeof(T));
                    if (direct) {
                        simd::detail::DirectFactors<T, Width> factors(
                            lease.model(), *contacts, *lease, aligned_buf.data());
                        simd::detail::direct_constrained_step_vjp_from_factors(lease.model(),
                            *lease, *contacts, q.typed_data(), v.typed_data(), saved_ptr,
                            lam.typed_data(), static_cast<T>(dt), vn.typed_data(),
                            opt_in_ptr<T>(qn_bar), opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s,
                            factors, q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                            opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    } else {
                        simd::detail::ConstrainedFactors<T, Width> factors(
                            lease.model(), *lease, aligned_buf.data());
                        simd::detail::constrained_step_vjp_from_factors(lease.model(), *lease,
                            *contacts, q.typed_data(), v.typed_data(), saved_ptr, lam.typed_data(),
                            static_cast<T>(dt), vn.typed_data(), opt_in_ptr<T>(qn_bar),
                            opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s, factors,
                            q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(),
                            opt_in_ptr<T>(refs),
                            static_cast<const articulus::ContactForces<T>*>(nullptr),
                            opt_in_ptr<T>(ext));
                    }
                }
            });
        }

        template <class T> void register_cpu_contacts_typed(nb::dict& targets)
        {
            const std::string sfx = std::string(".") + dtype_suffix_v<T>;
            auto put = [&](const char* base, XLA_FFI_Handler* fn) {
                targets[(std::string(base) + sfx).c_str()] = make_ffi_capsule(fn);
            };

            put("articulus.contact_acceleration",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_acceleration<T>)));
            put("articulus.contact_acceleration_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_acceleration_jvp<T>)));
            put("articulus.contact_acceleration_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_acceleration_val_jvp<T>)));
            put("articulus.contact_acceleration_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_acceleration_vjp<T>)));

            put("articulus.contact_jt_mv",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_jt_mv<T>)));
            put("articulus.contact_jt_mv_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_jt_mv_jvp<T>)));
            put("articulus.contact_jt_mv_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_jt_mv_val_jvp<T>)));
            put("articulus.contact_jt_mv_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_contact_jt_mv_vjp<T>)));

            put("articulus.constrained_aba",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_aba<T>)));
            put("articulus.constrained_aba_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(10, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_aba_jvp<T>)));
            put("articulus.constrained_aba_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(10, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_aba_val_jvp<T>)));
            put("articulus.constrained_aba_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(8, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_aba_vjp<T>)));
            put("articulus.constrained_aba_keep",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_aba_keep<T>)));
            put("articulus.constrained_aba_vjp_kept",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(11, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_aba_vjp_kept<T>)));

            put("articulus.impulse_dynamics",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_impulse_dynamics<T>)));
            put("articulus.impulse_dynamics_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(5, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_impulse_dynamics_jvp<T>)));
            put("articulus.impulse_dynamics_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(5, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_impulse_dynamics_val_jvp<T>)));
            put("articulus.impulse_dynamics_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(5, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_impulse_dynamics_vjp<T>)));
            put("articulus.impulse_dynamics_keep",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_impulse_dynamics_keep<T>)));
            put("articulus.impulse_dynamics_vjp_kept",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(7, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_impulse_dynamics_vjp_kept<T>)));

            put("articulus.constrained_step",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_step<T>)));
            put("articulus.constrained_step_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(10, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_step_jvp<T>)));
            put("articulus.constrained_step_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(10, T)
                        ARTICULUS_FFI_TRETS(6, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_step_val_jvp<T>)));
            put("articulus.constrained_step_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(10, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_step_vjp<T>)));
            put("articulus.constrained_step_keep",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(6, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_step_keep<T>)));
            put("articulus.constrained_step_vjp_kept",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(12, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_constrained_step_vjp_kept<T>)));
        }

    } // namespace

    void register_jax_ffi_cpu_contacts(nb::dict& targets)
    {
        register_cpu_contacts_typed<float>(targets);
        register_cpu_contacts_typed<double>(targets);
    }

} // namespace articulus_py::jax_ffi
