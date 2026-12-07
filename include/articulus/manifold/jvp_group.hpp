#pragma once

// clang-format off
/**
 * @file jvp_group.hpp
 * @brief Shared host/device fused primal + multi-tangent JVP kernels for SE(3), SO(3), and SE(2).
 *
 * Each evaluator computes the primal output and precomputes the group's Jacobian / adjoint /
 * orthonormal basis once per primal element, then applies the linear tangent map across `count`
 * tangent directions `j = 0 .. count - 1`.
 */
// clang-format on

#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/manifold/so3.hpp>

#include <cstddef>

namespace articulus::manifold_detail
{

    enum class JvpGroupOp
    {
        exp,
        gram_schmidt,
        compose,
        inverse,
        act,
        log,
        integrate,
    };

    // ---- pack / unpack helpers (ARTICULUS_HD, shared by CPU and CUDA)
    // ----------------------------

    template <class T> ARTICULUS_HD inline Twist6<T> unpack_twist6(const T* t)
    {
        return { { t[0], t[1], t[2] }, { t[3], t[4], t[5] } };
    }

    template <class T> ARTICULUS_HD inline void pack_twist6(const Twist6<T>& twist, T* out)
    {
        out[0] = twist.angular.x;
        out[1] = twist.angular.y;
        out[2] = twist.angular.z;
        out[3] = twist.linear.x;
        out[4] = twist.linear.y;
        out[5] = twist.linear.z;
    }

    template <class T> ARTICULUS_HD inline SE3<T> unpack_se3(const T* q)
    {
        const Quaternion<T> quat { q[0], q[1], q[2], q[3] };
        return { SO3<T>(quat.matrix()), { q[4], q[5], q[6] } };
    }

    template <class T> ARTICULUS_HD inline void pack_se3(const SE3<T>& pose, T* out)
    {
        const Quaternion<T> quat = pose.rotation.quaternion();
        out[0] = quat.w;
        out[1] = quat.x;
        out[2] = quat.y;
        out[3] = quat.z;
        out[4] = pose.translation.x;
        out[5] = pose.translation.y;
        out[6] = pose.translation.z;
    }

    template <class T> ARTICULUS_HD inline SO3<T> unpack_so3(const T* q)
    {
        const Quaternion<T> quat { q[0], q[1], q[2], q[3] };
        return SO3<T>(quat.matrix());
    }

    template <class T> ARTICULUS_HD inline void pack_so3(const SO3<T>& rot, T* out)
    {
        const Quaternion<T> quat = rot.quaternion();
        out[0] = quat.w;
        out[1] = quat.x;
        out[2] = quat.y;
        out[3] = quat.z;
    }

    template <class T> ARTICULUS_HD inline SE2<T> unpack_se2(const T* q)
    {
        return { SO2<T>(q[0]), { q[1], q[2] } };
    }

    template <class T> ARTICULUS_HD inline void pack_se2(const SE2<T>& pose, T* out)
    {
        out[0] = pose.rotation.angle;
        out[1] = pose.translation.x;
        out[2] = pose.translation.y;
    }

    template <class T> ARTICULUS_HD inline Twist3<T> unpack_twist3(const T* t)
    {
        return { t[0], { t[1], t[2] } };
    }

    template <class T> ARTICULUS_HD inline void pack_twist3(const Twist3<T>& twist, T* out)
    {
        out[0] = twist.angular;
        out[1] = twist.linear.x;
        out[2] = twist.linear.y;
    }

    template <class T> ARTICULUS_HD inline Vec3<T> unpack_vec3(const T* p)
    {
        return { p[0], p[1], p[2] };
    }

    template <class T> ARTICULUS_HD inline void pack_vec3(const Vec3<T>& v, T* out)
    {
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
    }

    template <class T> ARTICULUS_HD inline Vec2<T> unpack_vec2(const T* p)
    {
        return { p[0], p[1] };
    }

    template <class T> ARTICULUS_HD inline void pack_vec2(const Vec2<T>& v, T* out)
    {
        out[0] = v.x;
        out[1] = v.y;
    }

    // ---- SE(3) fused primal + multi-tangent evaluators
    // -------------------------------------------

    template <class T> struct Se3ExpContext
    {
        Vec3<T> phi;
        Vec3<T> rho;
        Vec3<T> phi_x_rho;
        Vec3<T> phi_x_phi_x_rho;
        T a;
        T b;
        T c;
        T terms_c;
        T b_dot;
        T c_dot;

        ARTICULUS_HD SE3<T> init(const Twist6<T>& xi)
        {
            phi = xi.angular;
            rho = xi.linear;
            const T theta2 = phi.squared_norm();
            const auto coeff = SO3<T>::template exp_coefficients<true>(theta2);
            const auto terms = SO3<T>::exp_jacobian_terms(theta2, coeff);
            a = coeff.a;
            b = coeff.b;
            c = coeff.c;
            terms_c = terms.c;
            b_dot = terms.b_dot;
            c_dot = terms.c_dot;
            phi_x_rho = phi.cross(rho);
            phi_x_phi_x_rho = phi.cross(phi_x_rho);
            return { SO3<T>::exp_from_coefficients(phi, theta2, a, b),
                rho + phi_x_rho * b + phi_x_phi_x_rho * c };
        }

        ARTICULUS_HD Twist6<T> apply(const Twist6<T>& dxi) const
        {
            const Vec3<T>& dphi = dxi.angular;
            const Vec3<T>& drho = dxi.linear;
            const Vec3<T> dphi_x_rho = dphi.cross(rho);
            const Vec3<T> derivative = dphi_x_rho * b
                + (dphi.cross(phi_x_rho) + phi.cross(dphi_x_rho)) * terms_c
                + (phi_x_rho * b_dot + phi_x_phi_x_rho * c_dot) * (T(2) * phi.dot(dphi));
            return { SE3<T>::quadratic_skew_action(phi, -b, c, dphi),
                SE3<T>::quadratic_skew_action(phi, -b, c, drho)
                    + SE3<T>::quadratic_skew_action(phi, -a, b, derivative) };
        }
    };

    template <class T> struct Se3GramSchmidtContext
    {
        Vec3<T> b;
        Vec3<T> r1;
        Vec3<T> r2;
        Vec3<T> r3;
        T inv_a_norm;
        T inv_c_norm;
        T r1_dot_b;
        bool degenerate;

        ARTICULUS_HD SE3<T> init(const GramSchmidtTangent<T>& z)
        {
            b = z.b;
            const T a_norm = z.a.norm();
            inv_a_norm = T(1) / a_norm;
            r1 = z.a * inv_a_norm;
            r1_dot_b = r1.dot(z.b);
            const Vec3<T> c = z.b - r1 * r1_dot_b;
            degenerate = SO3<T>::gram_schmidt_degenerate(z.a, z.b, c);
            if (degenerate) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { SO3<T>(Mat3<T> { nan, nan, nan, nan, nan, nan, nan, nan, nan }),
                    { nan, nan, nan } };
            }
            const T c_norm = c.norm();
            inv_c_norm = T(1) / c_norm;
            r2 = c * inv_c_norm;
            r3 = r1.cross(r2);
            return { SO3<T>(Mat3<T> { r1.x, r2.x, r3.x, r1.y, r2.y, r3.y, r1.z, r2.z, r3.z }),
                z.t };
        }

        ARTICULUS_HD Twist6<T> apply(const GramSchmidtTangent<T>& dz) const
        {
            if (degenerate) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { { nan, nan, nan }, { nan, nan, nan } };
            }
            const Vec3<T> delta_r1 = (dz.a - r1 * r1.dot(dz.a)) * inv_a_norm;
            const Vec3<T> delta_c
                = (dz.b - r1 * r1.dot(dz.b)) - delta_r1 * r1_dot_b - r1 * b.dot(delta_r1);
            const Vec3<T> delta_r2 = (delta_c - r2 * r2.dot(delta_c)) * inv_c_norm;
            const Vec3<T> delta_r3 = delta_r1.cross(r2) + r1.cross(delta_r2);
            return {
                { r3.dot(delta_r2), r1.dot(delta_r3), r2.dot(delta_r1) },
                { r1.dot(dz.t), r2.dot(dz.t), r3.dot(dz.t) },
            };
        }
    };

    template <class T>
    ARTICULUS_HD inline void se3_jvp_group_elem(JvpGroupOp op, std::size_t i, int count,
        T* out_primal, T* out_tangent, const T* in0, const T* in1, const T* d0, const T* d1)
    {
        const std::size_t tbase = i * static_cast<std::size_t>(count);
        switch (op) {
        case JvpGroupOp::exp: {
            Se3ExpContext<T> ctx;
            const SE3<T> pose = ctx.init(unpack_twist6(in0 + 6 * i));
            pack_se3(pose, out_primal + 7 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                pack_twist6(ctx.apply(unpack_twist6(d0 + 6 * row)), out_tangent + 6 * row);
            }
            break;
        }
        case JvpGroupOp::gram_schmidt: {
            Se3GramSchmidtContext<T> ctx;
            const GramSchmidtTangent<T> z { unpack_vec3(in0 + 9 * i), unpack_vec3(in0 + 9 * i + 3),
                unpack_vec3(in0 + 9 * i + 6) };
            pack_se3(ctx.init(z), out_primal + 7 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const GramSchmidtTangent<T> dz { unpack_vec3(d0 + 9 * row),
                    unpack_vec3(d0 + 9 * row + 3), unpack_vec3(d0 + 9 * row + 6) };
                pack_twist6(ctx.apply(dz), out_tangent + 6 * row);
            }
            break;
        }
        case JvpGroupOp::compose: {
            const SE3<T> a = unpack_se3(in0 + 7 * i);
            const SE3<T> b = unpack_se3(in1 + 7 * i);
            pack_se3(a * b, out_primal + 7 * i);
            const SE3<T> b_inv = b.inverse();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> ad
                    = d0 != nullptr ? b_inv.adjoint(unpack_twist6(d0 + 6 * row)) : Twist6<T> { };
                const Twist6<T> db = d1 != nullptr ? unpack_twist6(d1 + 6 * row) : Twist6<T> { };
                pack_twist6(
                    { ad.angular + db.angular, ad.linear + db.linear }, out_tangent + 6 * row);
            }
            break;
        }
        case JvpGroupOp::inverse: {
            const SE3<T> p = unpack_se3(in0 + 7 * i);
            pack_se3(p.inverse(), out_primal + 7 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                pack_twist6(p.inverse_jvp(unpack_twist6(d0 + 6 * row)), out_tangent + 6 * row);
            }
            break;
        }
        case JvpGroupOp::act: {
            const SE3<T> p = unpack_se3(in0 + 7 * i);
            const Vec3<T> pt = unpack_vec3(in1 + 3 * i);
            pack_vec3(p.act(pt), out_primal + 3 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> dp = d0 != nullptr ? unpack_twist6(d0 + 6 * row) : Twist6<T> { };
                const Vec3<T> dpt = d1 != nullptr ? unpack_vec3(d1 + 3 * row) : Vec3<T> { };
                pack_vec3(p.act_jvp(pt, dp, dpt), out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::log: {
            const SE3<T> p = unpack_se3(in0 + 7 * i);
            const SE3<T> q = unpack_se3(in1 + 7 * i);
            const SE3<T> e = q.inverse() * p;
            const SE3<T> e_inv = e.inverse();
            const Vec3<T> w = e.rotation.log();
            const T theta2 = w.squared_norm();
            const auto inv_coeff = SO3<T>::inverse_jacobian_coefficients(theta2);
            const Vec3<T> linear = e.translation * inv_coeff.alpha - w.cross(e.translation) * T(0.5)
                + w * (w.dot(e.translation) * inv_coeff.beta);
            pack_twist6({ w, linear }, out_primal + 6 * i);
            const Mat3<T> jlog = SO3<T>::right_jacobian_inverse(w);
            const T beta_dot = SO3<T>::right_jacobian_beta_dot_over_theta(theta2);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> dp = d0 != nullptr ? unpack_twist6(d0 + 6 * row) : Twist6<T> { };
                const Twist6<T> dq
                    = d1 != nullptr ? e_inv.adjoint(unpack_twist6(d1 + 6 * row)) : Twist6<T> { };
                const Twist6<T> de { dp.angular - dq.angular, dp.linear - dq.linear };
                const Vec3<T> ang_out = jlog * de.angular;
                const Vec3<T> corr = SE3<T>::jacobian_correction_action(
                    w, e.translation, inv_coeff.beta, beta_dot, theta2, ang_out);
                pack_twist6({ ang_out, jlog * de.linear + corr }, out_tangent + 6 * row);
            }
            break;
        }
        case JvpGroupOp::integrate: {
            const SE3<T> a = unpack_se3(in0 + 7 * i);
            Se3ExpContext<T> ctx;
            const SE3<T> step = ctx.init(unpack_twist6(in1 + 6 * i));
            pack_se3(a * step, out_primal + 7 * i);
            const SE3<T> step_inv = step.inverse();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> ad
                    = d0 != nullptr ? step_inv.adjoint(unpack_twist6(d0 + 6 * row)) : Twist6<T> { };
                const Twist6<T> db
                    = d1 != nullptr ? ctx.apply(unpack_twist6(d1 + 6 * row)) : Twist6<T> { };
                pack_twist6(
                    { ad.angular + db.angular, ad.linear + db.linear }, out_tangent + 6 * row);
            }
            break;
        }
        }
    }

    // ---- SO(3) fused primal + multi-tangent evaluators
    // -------------------------------------------

    template <class T>
    ARTICULUS_HD inline void so3_jvp_group_elem(JvpGroupOp op, std::size_t i, int count,
        T* out_primal, T* out_tangent, const T* in0, const T* in1, const T* d0, const T* d1)
    {
        const std::size_t tbase = i * static_cast<std::size_t>(count);
        switch (op) {
        case JvpGroupOp::exp: {
            const Vec3<T> phi = unpack_vec3(in0 + 3 * i);
            const T theta2 = phi.squared_norm();
            const auto coeff = SO3<T>::template exp_coefficients<true>(theta2);
            pack_so3(
                SO3<T>::exp_from_coefficients(phi, theta2, coeff.a, coeff.b), out_primal + 4 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                pack_vec3(SE3<T>::quadratic_skew_action(
                              phi, -coeff.b, coeff.c, unpack_vec3(d0 + 3 * row)),
                    out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::gram_schmidt: {
            const Vec3<T> a = unpack_vec3(in0 + 6 * i);
            const Vec3<T> b = unpack_vec3(in0 + 6 * i + 3);
            const T a_norm = a.norm();
            const T inv_a_norm = T(1) / a_norm;
            const Vec3<T> r1 = a * inv_a_norm;
            const T r1_dot_b = r1.dot(b);
            const Vec3<T> c = b - r1 * r1_dot_b;
            const bool degenerate = SO3<T>::gram_schmidt_degenerate(a, b, c);
            if (degenerate) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                pack_so3(SO3<T>(Mat3<T> { nan, nan, nan, nan, nan, nan, nan, nan, nan }),
                    out_primal + 4 * i);
                for (int j = 0; j < count; ++j) {
                    const std::size_t row = tbase + static_cast<std::size_t>(j);
                    pack_vec3({ nan, nan, nan }, out_tangent + 3 * row);
                }
                break;
            }
            const T inv_c_norm = T(1) / c.norm();
            const Vec3<T> r2 = c * inv_c_norm;
            const Vec3<T> r3 = r1.cross(r2);
            pack_so3(SO3<T>(Mat3<T> { r1.x, r2.x, r3.x, r1.y, r2.y, r3.y, r1.z, r2.z, r3.z }),
                out_primal + 4 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Vec3<T> da = unpack_vec3(d0 + 6 * row);
                const Vec3<T> db = unpack_vec3(d0 + 6 * row + 3);
                const Vec3<T> delta_r1 = (da - r1 * r1.dot(da)) * inv_a_norm;
                const Vec3<T> delta_c
                    = (db - r1 * r1.dot(db)) - delta_r1 * r1_dot_b - r1 * b.dot(delta_r1);
                const Vec3<T> delta_r2 = (delta_c - r2 * r2.dot(delta_c)) * inv_c_norm;
                const Vec3<T> delta_r3 = delta_r1.cross(r2) + r1.cross(delta_r2);
                pack_vec3({ r3.dot(delta_r2), r1.dot(delta_r3), r2.dot(delta_r1) },
                    out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::compose: {
            const SO3<T> a = unpack_so3(in0 + 4 * i);
            const SO3<T> b = unpack_so3(in1 + 4 * i);
            pack_so3(a * b, out_primal + 4 * i);
            const SO3<T> b_inv = b.inverse();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Vec3<T> ad
                    = d0 != nullptr ? b_inv.adjoint(unpack_vec3(d0 + 3 * row)) : Vec3<T> { };
                const Vec3<T> db = d1 != nullptr ? unpack_vec3(d1 + 3 * row) : Vec3<T> { };
                pack_vec3(ad + db, out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::inverse: {
            const SO3<T> p = unpack_so3(in0 + 4 * i);
            pack_so3(p.inverse(), out_primal + 4 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                pack_vec3(p.inverse_jvp(unpack_vec3(d0 + 3 * row)), out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::act: {
            const SO3<T> p = unpack_so3(in0 + 4 * i);
            const Vec3<T> pt = unpack_vec3(in1 + 3 * i);
            pack_vec3(p.act(pt), out_primal + 3 * i);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Vec3<T> dp = d0 != nullptr ? unpack_vec3(d0 + 3 * row) : Vec3<T> { };
                const Vec3<T> dpt = d1 != nullptr ? unpack_vec3(d1 + 3 * row) : Vec3<T> { };
                pack_vec3(p.act_jvp(pt, dp, dpt), out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::log: {
            const SO3<T> p = unpack_so3(in0 + 4 * i);
            const SO3<T> q = unpack_so3(in1 + 4 * i);
            const SO3<T> e = q.inverse() * p;
            const SO3<T> e_inv = e.inverse();
            const Vec3<T> w = e.log();
            pack_vec3(w, out_primal + 3 * i);
            const Mat3<T> jlog = SO3<T>::right_jacobian_inverse(w);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Vec3<T> dp = d0 != nullptr ? unpack_vec3(d0 + 3 * row) : Vec3<T> { };
                const Vec3<T> dq
                    = d1 != nullptr ? e_inv.adjoint(unpack_vec3(d1 + 3 * row)) : Vec3<T> { };
                pack_vec3(jlog * (dp - dq), out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::integrate: {
            const SO3<T> a = unpack_so3(in0 + 4 * i);
            const Vec3<T> phi = unpack_vec3(in1 + 3 * i);
            const T theta2 = phi.squared_norm();
            const auto coeff = SO3<T>::template exp_coefficients<true>(theta2);
            const SO3<T> step = SO3<T>::exp_from_coefficients(phi, theta2, coeff.a, coeff.b);
            pack_so3(a * step, out_primal + 4 * i);
            const SO3<T> step_inv = step.inverse();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Vec3<T> ad
                    = d0 != nullptr ? step_inv.adjoint(unpack_vec3(d0 + 3 * row)) : Vec3<T> { };
                const Vec3<T> db = d1 != nullptr ? SE3<T>::quadratic_skew_action(phi, -coeff.b,
                                                       coeff.c, unpack_vec3(d1 + 3 * row))
                                                 : Vec3<T> { };
                pack_vec3(ad + db, out_tangent + 3 * row);
            }
            break;
        }
        }
    }

    // ---- SE(2) fused primal + multi-tangent evaluators
    // -------------------------------------------

    template <class T>
    ARTICULUS_HD inline void se2_jvp_group_elem(JvpGroupOp op, std::size_t i, int count,
        T* out_primal, T* out_tangent, const T* in0, const T* in1, const T* d0, const T* d1)
    {
        const std::size_t tbase = i * static_cast<std::size_t>(count);
        switch (op) {
        case JvpGroupOp::exp: {
            const Twist3<T> xi = unpack_twist3(in0 + 3 * i);
            pack_se2(SE2<T>::exp(xi), out_primal + 3 * i);
            Se3ExpContext<T> ctx;
            (void)ctx.init(SE2<T>::to_twist6(xi));
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                pack_twist3(
                    SE2<T>::from_twist6(ctx.apply(SE2<T>::to_twist6(unpack_twist3(d0 + 3 * row)))),
                    out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::gram_schmidt: {
            const Vec2<T> a = unpack_vec2(in0 + 4 * i);
            const Vec2<T> t = unpack_vec2(in0 + 4 * i + 2);
            const T a_sq = a.x * a.x + a.y * a.y;
            if (!(a_sq > T(0))) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                pack_se2({ SO2<T>(nan), { nan, nan } }, out_primal + 3 * i);
                for (int j = 0; j < count; ++j) {
                    const std::size_t row = tbase + static_cast<std::size_t>(j);
                    pack_twist3({ nan, { nan, nan } }, out_tangent + 3 * row);
                }
                break;
            }
            pack_se2({ SO2<T>(math::atan2(a.y, a.x)), t }, out_primal + 3 * i);
            const T inv_a_norm = T(1) / math::sqrt(a_sq);
            const Vec2<T> r1 { a.x * inv_a_norm, a.y * inv_a_norm };
            const Vec2<T> r2 { -r1.y, r1.x };
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Vec2<T> da = unpack_vec2(d0 + 4 * row);
                const Vec2<T> dt = unpack_vec2(d0 + 4 * row + 2);
                const Vec2<T> delta_r1 = (da - r1 * (r1.x * da.x + r1.y * da.y)) * inv_a_norm;
                const T domega = r2.x * delta_r1.x + r2.y * delta_r1.y;
                const Vec2<T> dv { r1.x * dt.x + r1.y * dt.y, -r1.y * dt.x + r1.x * dt.y };
                pack_twist3({ domega, dv }, out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::compose: {
            const SE2<T> a = unpack_se2(in0 + 3 * i);
            const SE2<T> b = unpack_se2(in1 + 3 * i);
            pack_se2(a * b, out_primal + 3 * i);
            const SE3<T> b_inv = b.to_se3().inverse();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist3<T> ad = d0 != nullptr
                    ? SE2<T>::from_twist6(
                          b_inv.adjoint(SE2<T>::to_twist6(unpack_twist3(d0 + 3 * row))))
                    : Twist3<T> { };
                const Twist3<T> db = d1 != nullptr ? unpack_twist3(d1 + 3 * row) : Twist3<T> { };
                pack_twist3(
                    { ad.angular + db.angular, ad.linear + db.linear }, out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::inverse: {
            const SE2<T> p = unpack_se2(in0 + 3 * i);
            pack_se2(p.inverse(), out_primal + 3 * i);
            const SE3<T> p3 = p.to_se3();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                pack_twist3(SE2<T>::from_twist6(
                                p3.inverse_jvp(SE2<T>::to_twist6(unpack_twist3(d0 + 3 * row)))),
                    out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::act: {
            const SE2<T> p = unpack_se2(in0 + 3 * i);
            const Vec2<T> pt = unpack_vec2(in1 + 2 * i);
            pack_vec2(p.act(pt), out_primal + 2 * i);
            const SE3<T> p3 = p.to_se3();
            const Vec3<T> pt3 { pt.x, pt.y, T(0) };
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> dp = d0 != nullptr ? SE2<T>::to_twist6(unpack_twist3(d0 + 3 * row))
                                                   : Twist6<T> { };
                const Vec2<T> dpt2 = d1 != nullptr ? unpack_vec2(d1 + 2 * row) : Vec2<T> { };
                const Vec3<T> res = p3.act_jvp(pt3, dp, { dpt2.x, dpt2.y, T(0) });
                pack_vec2({ res.x, res.y }, out_tangent + 2 * row);
            }
            break;
        }
        case JvpGroupOp::log: {
            const SE2<T> p = unpack_se2(in0 + 3 * i);
            const SE2<T> q = unpack_se2(in1 + 3 * i);
            const SE2<T> e = q.inverse() * p;
            pack_twist3(e.log(), out_primal + 3 * i);
            const SE3<T> e3 = e.to_se3();
            const SE3<T> e3_inv = e3.inverse();
            const Vec3<T> w = e3.rotation.log();
            const T theta2 = w.squared_norm();
            const Mat3<T> jlog = SO3<T>::right_jacobian_inverse(w);
            const T beta = SO3<T>::inverse_jacobian_coefficients(theta2).beta;
            const T beta_dot = SO3<T>::right_jacobian_beta_dot_over_theta(theta2);
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> dp = d0 != nullptr ? SE2<T>::to_twist6(unpack_twist3(d0 + 3 * row))
                                                   : Twist6<T> { };
                const Twist6<T> dq = d1 != nullptr
                    ? e3_inv.adjoint(SE2<T>::to_twist6(unpack_twist3(d1 + 3 * row)))
                    : Twist6<T> { };
                const Twist6<T> de { dp.angular - dq.angular, dp.linear - dq.linear };
                const Vec3<T> ang_out = jlog * de.angular;
                const Vec3<T> corr = SE3<T>::jacobian_correction_action(
                    w, e3.translation, beta, beta_dot, theta2, ang_out);
                pack_twist3(SE2<T>::from_twist6({ ang_out, jlog * de.linear + corr }),
                    out_tangent + 3 * row);
            }
            break;
        }
        case JvpGroupOp::integrate: {
            const SE2<T> a = unpack_se2(in0 + 3 * i);
            const Twist3<T> xi = unpack_twist3(in1 + 3 * i);
            const SE2<T> step = SE2<T>::exp(xi);
            pack_se2(a * step, out_primal + 3 * i);
            Se3ExpContext<T> ctx;
            const SE3<T> step3 = ctx.init(SE2<T>::to_twist6(xi));
            const SE3<T> step3_inv = step3.inverse();
            for (int j = 0; j < count; ++j) {
                const std::size_t row = tbase + static_cast<std::size_t>(j);
                const Twist6<T> ad = d0 != nullptr
                    ? step3_inv.adjoint(SE2<T>::to_twist6(unpack_twist3(d0 + 3 * row)))
                    : Twist6<T> { };
                const Twist6<T> db = d1 != nullptr
                    ? ctx.apply(SE2<T>::to_twist6(unpack_twist3(d1 + 3 * row)))
                    : Twist6<T> { };
                pack_twist3(SE2<T>::from_twist6({ ad.angular + db.angular, ad.linear + db.linear }),
                    out_tangent + 3 * row);
            }
            break;
        }
        }
    }

} // namespace articulus::manifold_detail
