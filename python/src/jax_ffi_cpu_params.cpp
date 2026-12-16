#include "jax_ffi_cpu_common.hpp"

#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/contacts.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>
#include <articulus/algorithm/simd/parameter_regressor.hpp>
#include <articulus/algorithm/simd/rnea.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>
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

        template <class T, int Width>
        inline void maybe_ext_bar_cpu(const articulus::Model<T>& model,
            simd::Workspace<T, Width>& ws, const T* q, const T* tau_bar, OutBuf<T>& ext_bar, T sign)
        {
            if (ext_bar->element_count() == 0) {
                return;
            }
            simd::forward_velocities(model, ws, q, tau_bar,
                reinterpret_cast<articulus::SpatialMotion<T>*>(ext_bar->typed_data()),
                articulus::ReferenceFrame::Local);
            if (sign < T(0)) {
                T* dst = ext_bar->typed_data();
                const std::size_t n = static_cast<std::size_t>(ext_bar->element_count());
                for (std::size_t i = 0; i < n; ++i) {
                    dst[i] = -dst[i];
                }
            }
        }

        // ---- pack_model_params -------------------------------------------------------------
        template <class T>
        ffi::Error cpu_pack_model_params(InBuf<T> p_mass, InBuf<T> p_com, InBuf<T> p_ic33,
            InBuf<T> p_pose7, InBuf<T> p_trans, OutBuf<T> out_ci, OutBuf<T> out_xt,
            OutBuf<T> out_tol, std::int64_t model_h, std::int64_t)
        {
            return catch_to_ffi_error([&] {
                const int B = p_mass.element_count() > 0
                    ? batch_rows(p_mass)
                    : (p_pose7.element_count() > 0 ? batch_rows(p_pose7) : batch_rows(p_trans));
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                const auto& model = entry->model;
                const int nb = model.num_bodies();
                const auto& shared_xtree = model.Xtree();
                const auto& shared_inertia = model.inertia();
                const std::vector<T> geom = model.joint_inertia_tolerance_geometry();
                constexpr int words = articulus::Model<T>::joint_inertia_tolerance_geometry_words;
                const T scale = articulus::Model<T>::joint_inertia_tolerance_scale();

                std::vector<articulus::CompactInertia<T>> shared_ci;
                if (p_mass.element_count() == 0 && out_tol->element_count() > 0) {
                    shared_ci.resize(static_cast<std::size_t>(nb));
                    for (int b = 0; b < nb; ++b) {
                        shared_ci[static_cast<std::size_t>(b)] = articulus::CompactInertia<T>::from(
                            shared_inertia[static_cast<std::size_t>(b)]);
                    }
                }

                auto* dst_ci = out_ci->element_count() > 0
                    ? reinterpret_cast<articulus::CompactInertia<T>*>(out_ci->typed_data())
                    : nullptr;
                auto* dst_xt = out_xt->element_count() > 0
                    ? reinterpret_cast<articulus::SpatialTransform<T>*>(out_xt->typed_data())
                    : nullptr;
                T* dst_tol = opt_out_ptr<T>(out_tol);

                const T* m_all = opt_in_ptr<T>(p_mass);
                const T* c_all = opt_in_ptr<T>(p_com);
                const T* I_all = opt_in_ptr<T>(p_ic33);
                const T* pose_all = opt_in_ptr<T>(p_pose7);
                const T* tr_all = opt_in_ptr<T>(p_trans);

                std::vector<T> A(static_cast<std::size_t>(nb));
                std::vector<T> G(static_cast<std::size_t>(nb));
                std::vector<T> L(static_cast<std::size_t>(nb));

                for (int r = 0; r < B; ++r) {
                    const std::size_t row
                        = static_cast<std::size_t>(r) * static_cast<std::size_t>(nb);
                    const articulus::CompactInertia<T>* active_ci = shared_ci.data();
                    if (dst_ci != nullptr && m_all != nullptr) {
                        for (int b = 0; b < nb; ++b) {
                            const std::size_t idx = row + static_cast<std::size_t>(b);
                            const T* I = I_all + idx * 9;
                            dst_ci[idx] = { m_all[idx],
                                { c_all[idx * 3 + 0], c_all[idx * 3 + 1], c_all[idx * 3 + 2] },
                                I[0], I[1], I[2], I[4], I[5], I[8] };
                        }
                        active_ci = dst_ci + row;
                    }
                    const articulus::SpatialTransform<T>* active_xt = nullptr;
                    if (dst_xt != nullptr && pose_all != nullptr) {
                        for (int b = 0; b < nb; ++b) {
                            const std::size_t idx = row + static_cast<std::size_t>(b);
                            const T* p = pose_all + idx * 7;
                            const articulus::Quaternion<T> q
                                = articulus::Quaternion<T>(p[0], p[1], p[2], p[3]).normalized();
                            dst_xt[idx] = { q.unit_matrix().transpose(), { p[4], p[5], p[6] } };
                        }
                        active_xt = dst_xt + row;
                    } else if (dst_xt != nullptr && tr_all != nullptr) {
                        for (int b = 0; b < nb; ++b) {
                            const std::size_t idx = row + static_cast<std::size_t>(b);
                            const T* t = tr_all + idx * 3;
                            dst_xt[idx] = { shared_xtree[static_cast<std::size_t>(b)].E,
                                { t[0], t[1], t[2] } };
                        }
                        active_xt = dst_xt + row;
                    }
                    if (dst_tol != nullptr) {
                        for (int b = 0; b < nb; ++b) {
                            const auto& ci = active_ci[b];
                            const T m = std::abs(ci.mass);
                            const T c = std::sqrt(ci.center.x * ci.center.x
                                + ci.center.y * ci.center.y + ci.center.z * ci.center.z);
                            A[static_cast<std::size_t>(b)]
                                = std::abs(ci.xx + ci.yy + ci.zz) + m * c * c;
                            G[static_cast<std::size_t>(b)] = m * c;
                            L[static_cast<std::size_t>(b)] = m;
                        }
                        T* floor = dst_tol + row;
                        for (int slot = nb - 1; slot >= 0; --slot) {
                            const T* entry = geom.data() + static_cast<std::size_t>(slot) * words;
                            T largest = T(0);
                            const int cols = static_cast<int>(entry[1]);
                            for (int col = 0; col < cols; ++col) {
                                const T ang = entry[3 + 2 * col];
                                const T lin = entry[4 + 2 * col];
                                const T cs = ang * ang * A[static_cast<std::size_t>(slot)]
                                    + T(2) * ang * lin * G[static_cast<std::size_t>(slot)]
                                    + lin * lin * L[static_cast<std::size_t>(slot)];
                                if (cs > largest) {
                                    largest = cs;
                                }
                            }
                            floor[slot] = scale * largest;
                            const int parent = static_cast<int>(entry[0]);
                            if (parent >= 0) {
                                T e;
                                if (active_xt != nullptr) {
                                    const auto& rv = active_xt[slot].r;
                                    e = std::sqrt(rv.x * rv.x + rv.y * rv.y + rv.z * rv.z);
                                } else {
                                    e = entry[2];
                                }
                                A[static_cast<std::size_t>(parent)]
                                    += A[static_cast<std::size_t>(slot)]
                                    + T(2) * e * G[static_cast<std::size_t>(slot)]
                                    + e * e * L[static_cast<std::size_t>(slot)];
                                G[static_cast<std::size_t>(parent)]
                                    += G[static_cast<std::size_t>(slot)]
                                    + e * L[static_cast<std::size_t>(slot)];
                                L[static_cast<std::size_t>(parent)]
                                    += L[static_cast<std::size_t>(slot)];
                            }
                        }
                    }
                }
            });
        }

        // ---- Regressors --------------------------------------------------------------------
        template <class T>
        ffi::Error cpu_joint_torque_regressor(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> ext,
            OutBuf<T> Y, OutBuf<T> P, OutBuf<T> G, OutBuf<T> A, OutBuf<T> D, OutBuf<T> F,
            std::int64_t model_h, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                articulus::ParameterRegressorOutputs<T> outs { };
                outs.inertial_params = opt_out_ptr<T>(Y);
                outs.placements = opt_out_ptr<T>(P);
                outs.gravity = opt_out_ptr<T>(G);
                outs.armature = opt_out_ptr<T>(A);
                outs.damping = opt_out_ptr<T>(D);
                outs.friction = opt_out_ptr<T>(F);
                simd::joint_torque_regressor(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    a.typed_data(), outs, opt_in_ptr<T>(ext));
            });
        }

        template <class T>
        ffi::Error cpu_rnea_gravity_jacobian(
            InBuf<T> q, OutBuf<T> G, std::int64_t model_h, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                simd::rnea_gravity_jacobian(lease.model(), *lease, q.typed_data(), G->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_rnea_joint_dynamics_jacobian(InBuf<T> v, InBuf<T> a, OutBuf<T> A,
            OutBuf<T> D, OutBuf<T> F, std::int64_t model_h, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(v);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(entry, B, static_cast<int>(threads));
                simd::rnea_joint_dynamics_jacobian(lease.model(), *lease, v.typed_data(),
                    a.typed_data(), opt_out_ptr<T>(A), opt_out_ptr<T>(D), opt_out_ptr<T>(F));
            });
        }

        // ---- param_contact_jt_mv (placements override + placement JVP/VJP) -----------------
        template <class T>
        ffi::Error cpu_param_contact_jt_mv(InBuf<T> q, InBuf<T> forces, InBuf<T> p_xtree,
            OutBuf<T> y, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                if (p_xtree.element_count() > 0) {
                    lease->upload_packed_placements_raw(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data() };
                simd::contact_jacobian_transpose_matvec(
                    lease.model(), *lease, cf, q.typed_data(), y->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_param_contact_jt_mv_jvp(InBuf<T> q, InBuf<T> forces, InBuf<T> dq,
            InBuf<T> df, InBuf<T> p_xtree, InBuf<T> d_place, InBuf<T> d_trans, OutBuf<T> dy,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                if (p_xtree.element_count() > 0) {
                    lease->upload_packed_placements_raw(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                articulus::ParameterTangents<T> pt;
                pt.placements = opt_in_ptr<T>(d_place);
                pt.translations = opt_in_ptr<T>(d_trans);
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data(),
                    df.typed_data() };
                simd::detail::contact_jacobian_transpose_matvec_jvp(lease.model(), *lease, cf,
                    q.typed_data(), dq.typed_data(), lease.bundle().tmp_nv.data(), dy->typed_data(),
                    static_cast<int>(group_count), pt.empty() ? nullptr : &pt);
            });
        }

        template <class T>
        ffi::Error cpu_param_contact_jt_mv_val_jvp(InBuf<T> q, InBuf<T> forces, InBuf<T> dq,
            InBuf<T> df, InBuf<T> p_xtree, InBuf<T> d_place, InBuf<T> d_trans, OutBuf<T> y,
            OutBuf<T> dy, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                if (p_xtree.element_count() > 0) {
                    lease->upload_packed_placements_raw(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                articulus::ParameterTangents<T> pt;
                pt.placements = opt_in_ptr<T>(d_place);
                pt.translations = opt_in_ptr<T>(d_trans);
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data(),
                    df.typed_data() };
                simd::detail::contact_jacobian_transpose_matvec_jvp(lease.model(), *lease, cf,
                    q.typed_data(), dq.typed_data(), y->typed_data(), dy->typed_data(),
                    static_cast<int>(group_count), pt.empty() ? nullptr : &pt);
            });
        }

        template <class T>
        ffi::Error cpu_param_contact_jt_mv_vjp(InBuf<T> q, InBuf<T> forces, InBuf<T> y_bar,
            InBuf<T> p_xtree, OutBuf<T> q_bar, OutBuf<T> f_bar, OutBuf<T> g_place,
            OutBuf<T> g_trans, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                if (p_xtree.element_count() > 0) {
                    lease->upload_packed_placements_raw(
                        reinterpret_cast<const articulus::SpatialTransform<T>*>(
                            p_xtree.typed_data()),
                        nullptr);
                }
                articulus::ContactForces<T> cf { contacts.get(), forces.typed_data(), nullptr,
                    f_bar->typed_data() };
                articulus::ParameterCotangents<T> pc;
                pc.placements = opt_out_ptr<T>(g_place);
                pc.translations = opt_out_ptr<T>(g_trans);
                if (!pc.empty()) {
                    simd::contact_jacobian_transpose_matvec_vjp(lease.model(), *lease, cf,
                        q.typed_data(), y_bar.typed_data(), lease.bundle().tmp_nv.data(),
                        q_bar->typed_data(), pc);
                } else {
                    simd::contact_jacobian_transpose_matvec_vjp(lease.model(), *lease, cf,
                        q.typed_data(), y_bar.typed_data(), lease.bundle().tmp_nv.data(),
                        q_bar->typed_data());
                }
            });
        }

        // ---- param_rnea --------------------------------------------------------------------
        template <class T>
        ffi::Error cpu_param_rnea(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> ext, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> tau, std::int64_t model_h,
            std::int64_t param_mask, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                simd::rnea(lease.model(), *lease, q.typed_data(), v.typed_data(), a.typed_data(),
                    opt_in_ptr<T>(ext), tau->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_param_rnea_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> ext, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> da, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> dtau, std::int64_t model_h, std::int64_t param_mask,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), dq.typed_data(), dv.typed_data(), da.typed_data(), pt,
                        lease.bundle().tmp_nv.data(), dtau->typed_data(), opt_in_ptr<T>(ext),
                        opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), tg, opt_in_ptr<T>(ext), lease.bundle().tmp_nv.data(),
                        dtau->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_rnea_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> ext,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> da, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> tau, OutBuf<T> dtau, std::int64_t model_h,
            std::int64_t param_mask, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), dq.typed_data(), dv.typed_data(), da.typed_data(), pt,
                        tau->typed_data(), dtau->typed_data(), opt_in_ptr<T>(ext),
                        opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_da(da.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::rnea_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        a.typed_data(), tg, opt_in_ptr<T>(ext), tau->typed_data(),
                        dtau->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_rnea_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> a, InBuf<T> ext,
            InBuf<T> tau_bar, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar,
            OutBuf<T> v_bar, OutBuf<T> a_bar, OutBuf<T> ext_bar, OutBuf<T> g_mass, OutBuf<T> g_com,
            OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place, OutBuf<T> g_trans, OutBuf<T> g_grav,
            OutBuf<T> g_arm, OutBuf<T> g_damp, OutBuf<T> g_fric, std::int64_t model_h,
            std::int64_t param_mask, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                simd::rnea_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    a.typed_data(), tau_bar.typed_data(), lease.bundle().tmp_nv.data(),
                    q_bar->typed_data(), v_bar->typed_data(), a_bar->typed_data(), pc,
                    opt_in_ptr<T>(ext));
                maybe_ext_bar_cpu<T>(
                    lease.model(), *lease, q.typed_data(), tau_bar.typed_data(), ext_bar, T(1));
            });
        }

        // ---- param_aba ---------------------------------------------------------------------
        template <class T>
        ffi::Error cpu_param_aba(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> a, std::int64_t model_h,
            std::int64_t param_mask, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                simd::aba(lease.model(), *lease, q.typed_data(), v.typed_data(), tau.typed_data(),
                    opt_in_ptr<T>(ext), a->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_param_aba_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> da, std::int64_t model_h, std::int64_t param_mask,
            std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(), pt,
                        lease.bundle().tmp_nv.data(), da->typed_data(), opt_in_ptr<T>(ext),
                        opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), tg, opt_in_ptr<T>(ext), lease.bundle().tmp_nv.data(),
                        da->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_aba_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> a, OutBuf<T> da, std::int64_t model_h,
            std::int64_t param_mask, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(), pt,
                        a->typed_data(), da->typed_data(), opt_in_ptr<T>(ext),
                        opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::aba_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), tg, opt_in_ptr<T>(ext), a->typed_data(),
                        da->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_aba_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> a_bar, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar,
            OutBuf<T> v_bar, OutBuf<T> tau_bar, OutBuf<T> ext_bar, OutBuf<T> g_mass,
            OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place, OutBuf<T> g_trans,
            OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp, OutBuf<T> g_fric,
            std::int64_t model_h, std::int64_t param_mask, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                simd::aba_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), a_bar.typed_data(), lease.bundle().tmp_nv.data(),
                    tau_bar->typed_data(), q_bar->typed_data(), v_bar->typed_data(), pc,
                    opt_in_ptr<T>(ext));
                maybe_ext_bar_cpu<T>(
                    lease.model(), *lease, q.typed_data(), tau_bar->typed_data(), ext_bar, T(1));
            });
        }

        // ---- param_step --------------------------------------------------------------------
        template <class T>
        ffi::Error cpu_param_step(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> qn, OutBuf<T> vn, std::int64_t model_h,
            std::int64_t param_mask, double dt, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                simd::step(lease.model(), *lease, q.typed_data(), v.typed_data(), tau.typed_data(),
                    static_cast<T>(dt), opt_in_ptr<T>(ext),
                    static_cast<const articulus::ContactForces<T>*>(nullptr), qn->typed_data(),
                    vn->typed_data());
            });
        }

        template <class T>
        ffi::Error cpu_param_step_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> dqn, OutBuf<T> dvn, std::int64_t model_h,
            std::int64_t param_mask, double dt, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(), pt,
                        static_cast<T>(dt), lease.bundle().tmp_nq.data(),
                        lease.bundle().tmp_nv.data(), dqn->typed_data(), dvn->typed_data(),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), tg, static_cast<T>(dt), opt_in_ptr<T>(ext),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        lease.bundle().tmp_nq.data(), lease.bundle().tmp_nv.data(),
                        dqn->typed_data(), dvn->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_step_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi,
            InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp,
            InBuf<T> d_fric, OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> dqn, OutBuf<T> dvn,
            std::int64_t model_h, std::int64_t param_mask, double dt, std::int64_t group_count,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), dq.typed_data(), dv.typed_data(), dtau.typed_data(), pt,
                        static_cast<T>(dt), qn->typed_data(), vn->typed_data(), dqn->typed_data(),
                        dvn->typed_data(), opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::step_jvp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                        tau.typed_data(), tg, static_cast<T>(dt), opt_in_ptr<T>(ext),
                        static_cast<const articulus::ContactForces<T>*>(nullptr), qn->typed_data(),
                        vn->typed_data(), dqn->typed_data(), dvn->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_step_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> vn, InBuf<T> qn_bar, InBuf<T> vn_bar, InBuf<T> p_ci, InBuf<T> p_xtree,
            InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric,
            InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar, OutBuf<T> ext_bar,
            OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place,
            OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp,
            OutBuf<T> g_fric, std::int64_t model_h, std::int64_t param_mask, double dt,
            std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                simd::step_vjp(lease.model(), *lease, q.typed_data(), v.typed_data(),
                    tau.typed_data(), static_cast<T>(dt), vn.typed_data(), opt_in_ptr<T>(qn_bar),
                    opt_in_ptr<T>(vn_bar), q_bar->typed_data(), v_bar->typed_data(),
                    tau_bar->typed_data(), pc, opt_in_ptr<T>(ext));
                maybe_ext_bar_cpu<T>(
                    lease.model(), *lease, q.typed_data(), tau_bar->typed_data(), ext_bar, T(1));
            });
        }

        // ---- param_constrained_aba ---------------------------------------------------------
        template <class T>
        ffi::Error cpu_param_constrained_aba(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> a, OutBuf<T> lam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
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
        ffi::Error cpu_param_constrained_aba_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau, InBuf<T> dext,
            InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm,
            InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass, InBuf<T> d_com,
            InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans, InBuf<T> d_grav,
            InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> da, OutBuf<T> dlam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), pt, s, lease.bundle().tmp_nv.data(), lam_tmp,
                        da->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), tg, s, lease.bundle().tmp_nv.data(),
                        lam_tmp, da->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_constrained_aba_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau,
            InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> a,
            OutBuf<T> lam, OutBuf<T> da, OutBuf<T> dlam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
            std::int64_t max_iter, ffi::Span<const double> settings_f64, std::int64_t group_count,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), pt, s, a->typed_data(), lam->typed_data(),
                        da->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::constrained_aba_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), tg, s, a->typed_data(), lam->typed_data(),
                        da->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_constrained_aba_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> a_bar, InBuf<T> lam_bar, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar,
            OutBuf<T> ext_bar, OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi,
            OutBuf<T> g_place, OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm,
            OutBuf<T> g_damp, OutBuf<T> g_fric, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                simd::constrained_aba_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), tau.typed_data(), a_bar.typed_data(), opt_in_ptr<T>(lam_bar), s,
                    lease.bundle().tmp_nv.data(), lam_tmp, q_bar->typed_data(), v_bar->typed_data(),
                    tau_bar->typed_data(), pc, opt_in_ptr<T>(refs), opt_in_ptr<T>(ext));
                maybe_ext_bar_cpu<T>(
                    lease.model(), *lease, q.typed_data(), tau_bar->typed_data(), ext_bar, T(1));
            });
        }

        // ---- param_impulse_dynamics --------------------------------------------------------
        template <class T>
        ffi::Error cpu_param_impulse(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> p_ci,
            InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp,
            InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> vp, OutBuf<T> imp, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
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
        ffi::Error cpu_param_impulse_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> dvp,
            OutBuf<T> dimp, std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double restitution, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* imp_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, imp_tmp, bm, s);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), dq.typed_data(),
                        dv.typed_data(), pt, s, lease.bundle().tmp_nv.data(), imp_tmp,
                        dvp->typed_data(), dimp->typed_data());
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_parameters(pt);
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), tg, s,
                        lease.bundle().tmp_nv.data(), imp_tmp, dvp->typed_data(),
                        dimp->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_impulse_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> dq,
            InBuf<T> dv, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> vp,
            OutBuf<T> imp, OutBuf<T> dvp, OutBuf<T> dimp, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, imp->typed_data(), bm, s);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), dq.typed_data(),
                        dv.typed_data(), pt, s, vp->typed_data(), imp->typed_data(),
                        dvp->typed_data(), dimp->typed_data());
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_parameters(pt);
                    simd::impulse_dynamics_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), static_cast<T>(restitution), tg, s, vp->typed_data(),
                        imp->typed_data(), dvp->typed_data(), dimp->typed_data());
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_impulse_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> guess, InBuf<T> vp_bar,
            InBuf<T> imp_bar, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, OutBuf<T> q_bar,
            OutBuf<T> v_bar, OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi,
            OutBuf<T> g_place, OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm,
            OutBuf<T> g_damp, OutBuf<T> g_fric, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* imp_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, imp_tmp, bm, s);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                simd::impulse_dynamics_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), static_cast<T>(restitution), vp_bar.typed_data(),
                    opt_in_ptr<T>(imp_bar), s, lease.bundle().tmp_nv.data(), imp_tmp,
                    q_bar->typed_data(), v_bar->typed_data(), pc);
            });
        }

        // ---- param_constrained_step --------------------------------------------------------
        template <class T>
        ffi::Error cpu_param_constrained_step(InBuf<T> q, InBuf<T> v, InBuf<T> tau, InBuf<T> ext,
            InBuf<T> refs, InBuf<T> guess, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> qn, OutBuf<T> vn, OutBuf<T> lam, std::int64_t model_h,
            std::int64_t contacts_h, std::int64_t param_mask, std::int64_t solver,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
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
        ffi::Error cpu_param_constrained_step_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau,
            InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> dqn,
            OutBuf<T> dvn, OutBuf<T> dlam, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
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
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), pt, static_cast<T>(dt), s, lease.bundle().tmp_nq.data(),
                        lease.bundle().tmp_nv.data(), lam_tmp, dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), tg, static_cast<T>(dt), s,
                        lease.bundle().tmp_nq.data(), lease.bundle().tmp_nv.data(), lam_tmp,
                        dqn->typed_data(), dvn->typed_data(), dlam->typed_data(),
                        opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_constrained_step_val_jvp(InBuf<T> q, InBuf<T> v, InBuf<T> tau,
            InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> dq, InBuf<T> dv, InBuf<T> dtau,
            InBuf<T> dext, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol, InBuf<T> p_grav,
            InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel, InBuf<T> d_mass,
            InBuf<T> d_com, InBuf<T> d_ic, InBuf<T> d_pi, InBuf<T> d_place, InBuf<T> d_trans,
            InBuf<T> d_grav, InBuf<T> d_arm, InBuf<T> d_damp, InBuf<T> d_fric, OutBuf<T> qn,
            OutBuf<T> vn, OutBuf<T> lam, OutBuf<T> dqn, OutBuf<T> dvn, OutBuf<T> dlam,
            std::int64_t model_h, std::int64_t contacts_h, std::int64_t param_mask,
            std::int64_t solver, std::int64_t max_iter, ffi::Span<const double> settings_f64,
            double dt, std::int64_t group_count, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                apply_guess_cpu<T>(guess, lam->typed_data(), bm, s);
                auto pt = make_param_tangents<T>(
                    d_mass, d_com, d_ic, d_pi, d_place, d_trans, d_grav, d_arm, d_damp, d_fric);
                if (group_count <= 1) {
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), dq.typed_data(), dv.typed_data(),
                        dtau.typed_data(), pt, static_cast<T>(dt), s, qn->typed_data(),
                        vn->typed_data(), lam->typed_data(), dqn->typed_data(), dvn->typed_data(),
                        dlam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext), opt_in_ptr<T>(dext));
                } else {
                    auto tg = articulus::TangentGroup<T>(static_cast<int>(group_count))
                                  .with_dq(dq.typed_data())
                                  .with_dv(dv.typed_data())
                                  .with_dtau(dtau.typed_data())
                                  .with_external_forces(opt_in_ptr<T>(dext))
                                  .with_parameters(pt);
                    simd::constrained_step_jvp(lease.model(), *lease, *contacts, q.typed_data(),
                        v.typed_data(), tau.typed_data(), tg, static_cast<T>(dt), s,
                        qn->typed_data(), vn->typed_data(), lam->typed_data(), dqn->typed_data(),
                        dvn->typed_data(), dlam->typed_data(), opt_in_ptr<T>(refs),
                        static_cast<const articulus::ContactForces<T>*>(nullptr),
                        opt_in_ptr<T>(ext));
                }
            });
        }

        template <class T>
        ffi::Error cpu_param_constrained_step_vjp(InBuf<T> q, InBuf<T> v, InBuf<T> tau,
            InBuf<T> ext, InBuf<T> refs, InBuf<T> guess, InBuf<T> vn, InBuf<T> qn_bar,
            InBuf<T> vn_bar, InBuf<T> lam_bar, InBuf<T> p_ci, InBuf<T> p_xtree, InBuf<T> p_tol,
            InBuf<T> p_grav, InBuf<T> p_arm, InBuf<T> p_damp, InBuf<T> p_fric, InBuf<T> p_fvel,
            OutBuf<T> q_bar, OutBuf<T> v_bar, OutBuf<T> tau_bar, OutBuf<T> ext_bar,
            OutBuf<T> g_mass, OutBuf<T> g_com, OutBuf<T> g_ic, OutBuf<T> g_pi, OutBuf<T> g_place,
            OutBuf<T> g_trans, OutBuf<T> g_grav, OutBuf<T> g_arm, OutBuf<T> g_damp,
            OutBuf<T> g_fric, std::int64_t model_h, std::int64_t contacts_h,
            std::int64_t param_mask, std::int64_t solver, std::int64_t max_iter,
            ffi::Span<const double> settings_f64, double dt, std::int64_t threads)
        {
            return catch_to_ffi_error([&] {
                const int B = batch_rows(q);
                if (B == 0) {
                    return;
                }
                auto entry = require_handle(cpu_model_registry<T>(), model_h, "CPU model");
                auto contacts
                    = require_handle(cpu_contact_registry<T>(), contacts_h, "CPU contacts");
                BatchLease<T> lease(
                    entry, B, static_cast<int>(threads), static_cast<std::uint32_t>(param_mask));
                upload_cpu_params<T>(lease.model(), *lease, B, p_ci, p_xtree, p_tol, p_grav, p_arm,
                    p_damp, p_fric, p_fvel);
                auto s = decode_constraint_settings<T>(solver, max_iter, settings_f64);
                const std::size_t bm = static_cast<std::size_t>(B)
                    * static_cast<std::size_t>(contacts->force_dimension());
                T* lam_tmp = lease.bundle().ensure_scratch(lease.bundle().scratch_a, bm);
                apply_guess_cpu<T>(guess, lam_tmp, bm, s);
                auto pc = make_param_cotangents<T>(
                    g_mass, g_com, g_ic, g_pi, g_place, g_trans, g_grav, g_arm, g_damp, g_fric);
                simd::constrained_step_vjp(lease.model(), *lease, *contacts, q.typed_data(),
                    v.typed_data(), tau.typed_data(), static_cast<T>(dt), vn.typed_data(),
                    opt_in_ptr<T>(qn_bar), opt_in_ptr<T>(vn_bar), opt_in_ptr<T>(lam_bar), s,
                    lam_tmp, q_bar->typed_data(), v_bar->typed_data(), tau_bar->typed_data(), pc,
                    opt_in_ptr<T>(refs), static_cast<const articulus::ContactForces<T>*>(nullptr),
                    opt_in_ptr<T>(ext));
                maybe_ext_bar_cpu<T>(
                    lease.model(), *lease, q.typed_data(), tau_bar->typed_data(), ext_bar, T(1));
            });
        }

        template <class T> void register_cpu_params_typed(nb::dict& targets)
        {
            const std::string sfx = std::string(".") + dtype_suffix_v<T>;
            auto put = [&](const char* base, XLA_FFI_Handler* fn) {
                targets[(std::string(base) + sfx).c_str()] = make_ffi_capsule(fn);
            };

            put("articulus.pack_model_params",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(5, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_pack_model_params<T>)));
            put("articulus.joint_torque_regressor",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(6, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_joint_torque_regressor<T>)));
            put("articulus.rnea_gravity_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(1, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_rnea_gravity_jacobian<T>)));
            put("articulus.rnea_joint_dynamics_jacobian",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(2, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_rnea_joint_dynamics_jacobian<T>)));

            put("articulus.param_contact_jt_mv",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(3, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_contact_jt_mv<T>)));
            put("articulus.param_contact_jt_mv_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(7, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_contact_jt_mv_jvp<T>)));
            put("articulus.param_contact_jt_mv_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(7, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_contact_jt_mv_val_jvp<T>)));
            put("articulus.param_contact_jt_mv_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(4, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_contact_jt_mv_vjp<T>)));

            put("articulus.param_rnea",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(12, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_rnea<T>)));
            put("articulus.param_rnea_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(26, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_rnea_jvp<T>)));
            put("articulus.param_rnea_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(26, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_rnea_val_jvp<T>)));
            put("articulus.param_rnea_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(13, T)
                        ARTICULUS_FFI_TRETS(14, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_rnea_vjp<T>)));

            put("articulus.param_aba",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(12, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_aba<T>)));
            put("articulus.param_aba_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(26, T)
                        ARTICULUS_FFI_TRETS(1, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_aba_jvp<T>)));
            put("articulus.param_aba_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(26, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_aba_val_jvp<T>)));
            put("articulus.param_aba_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(13, T)
                        ARTICULUS_FFI_TRETS(14, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_aba_vjp<T>)));

            put("articulus.param_step",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(12, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_step<T>)));
            put("articulus.param_step_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(26, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_step_jvp<T>)));
            put("articulus.param_step_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(26, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_step_val_jvp<T>)));
            put("articulus.param_step_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(15, T)
                        ARTICULUS_FFI_TRETS(14, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_step_vjp<T>)));

            put("articulus.param_constrained_aba",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(14, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_aba<T>)));
            put("articulus.param_constrained_aba_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(28, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_aba_jvp<T>)));
            put("articulus.param_constrained_aba_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(28, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_aba_val_jvp<T>)));
            put("articulus.param_constrained_aba_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(16, T)
                        ARTICULUS_FFI_TRETS(14, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_aba_vjp<T>)));

            put("articulus.param_impulse_dynamics",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(11, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_impulse<T>)));
            put("articulus.param_impulse_dynamics_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(23, T)
                        ARTICULUS_FFI_TRETS(2, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_impulse_jvp<T>)));
            put("articulus.param_impulse_dynamics_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(23, T)
                        ARTICULUS_FFI_TRETS(4, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_impulse_val_jvp<T>)));
            put("articulus.param_impulse_dynamics_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(13, T)
                        ARTICULUS_FFI_TRETS(12, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("restitution")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_impulse_vjp<T>)));

            put("articulus.param_constrained_step",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(14, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_step<T>)));
            put("articulus.param_constrained_step_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(28, T)
                        ARTICULUS_FFI_TRETS(3, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_step_jvp<T>)));
            put("articulus.param_constrained_step_val_jvp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(28, T)
                        ARTICULUS_FFI_TRETS(6, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("group_count")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_step_val_jvp<T>)));
            put("articulus.param_constrained_step_vjp",
                ARTICULUS_FFI_FN(ffi::Ffi::Bind() ARTICULUS_FFI_TARGS(18, T)
                        ARTICULUS_FFI_TRETS(14, T)
                            .template Attr<std::int64_t>("model_handle")
                            .template Attr<std::int64_t>("contacts_handle")
                            .template Attr<std::int64_t>("param_mask")
                            .template Attr<std::int64_t>("solver")
                            .template Attr<std::int64_t>("max_iterations")
                            .template Attr<ffi::Span<const double>>("settings_f64")
                            .template Attr<double>("dt")
                            .template Attr<std::int64_t>("threads")
                            .To(cpu_param_constrained_step_vjp<T>)));
        }

    } // namespace

    void register_jax_ffi_cpu_params(nb::dict& targets)
    {
        register_cpu_params_typed<float>(targets);
        register_cpu_params_typed<double>(targets);
    }

} // namespace articulus_py::jax_ffi
