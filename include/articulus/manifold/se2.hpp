#pragma once

// clang-format off
/**
 * @file se2.hpp
 * @brief Planar SE(2) pose and tangent operations.
 */
// clang-format on

#include <articulus/config.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/manifold/so2.hpp>
#include <articulus/math/detail/functions.hpp>
#include <articulus/math/vec2.hpp>

#include <limits>
#include <utility>

namespace articulus
{

    // clang-format off
    /** @brief SE(2) tangent vector @f$(\omega,\rho_x,\rho_y)@f$ (angular, planar linear). */
    // clang-format on
    template <class T> struct Twist3
    {
        T angular { };
        Vec2<T> linear { };
    };

    // clang-format off
    /**
     * @brief Planar rigid transform composed of SO(2) rotation and translation.
     *
     * Exponential and logarithm include the rotation/translation Jacobian
     * coupling rather than treating the two parts independently.
     *
     * @math @f$\mathrm{Exp}(\omega,\rho)=(R(\omega),\,J(\omega)\rho)@f$ with @f$J(\theta)=aI+bK_2@f$,
     * @f$a=\tfrac{\sin\theta}{\theta}@f$, @f$b=\tfrac{1-\cos\theta}{\theta}@f$ (so @f$J=\int_0^1R(s\theta)ds@f$) and
     * @f$J^{-1}=\tfrac{aI-bK_2}{a^2+b^2}@f$ because @f$K_2^2=-I@f$. The coefficients use Taylor series near
     * zero and the half-angle form of @f$b@f$ elsewhere.
     */
    // clang-format on
    // clang-format off
    /**
     * @brief Raw coordinates @f$z=(a,t)@f$ of the planar Gram-Schmidt decoder (see
     * `SE2::from_gram_schmidt`): a direction @f$a\in\R^2@f$ and a translation @f$t\in\R^2@f$.
     * Two-dimensional rotation needs only one direction (unlike @f$\SO(3)@f$'s two,
     * `RotationGramSchmidtTangent`): the second basis vector is the unique perpendicular one.
     */
    // clang-format on
    template <class T> struct PlanarGramSchmidtTangent
    {
        Vec2<T> a { };
        Vec2<T> t { };
    };

    template <class T> struct SE2
    {
        SO2<T> rotation { };
        Vec2<T> translation { };

        constexpr SE2() = default;
        ARTICULUS_HD constexpr SE2(const SO2<T>& r, const Vec2<T>& t) : rotation(r), translation(t)
        { }

        ARTICULUS_HD static constexpr SE2 identity() { return SE2 { }; }

        // exp and log share the matrix V(theta) = [[a, -b], [b, a]] with
        //
        //   a = sin(theta) / theta        b = (1 - cos(theta)) / theta.
        //
        // 1 - cos(theta) cancels for small angles (relative error about
        // eps / theta^2, which cost float about 14 eps), so it is evaluated as
        // 2 sin^2(theta/2), giving a = 2 sin(theta/2) cos(theta/2) / theta and
        // b = 2 sin^2(theta/2) / theta. Below the small-angle cutoff the Taylor
        // series is used.
        struct Coefficients
        {
            T a;
            T b;
        };

        ARTICULUS_HD static Coefficients coefficients(T theta)
        {
            const T theta2 = theta * theta;
            if (theta2 < math::constants<T>::small_angle_squared) {
                return { T(1) - theta2 / T(6), theta / T(2) - theta * theta2 / T(24) };
            }
            const T half_angle = theta * T(0.5);
            const T sine = math::sin(half_angle);
            const T cosine = math::cos(half_angle);
            return { T(2) * sine * cosine / theta, T(2) * sine * sine / theta };
        }

        ARTICULUS_HD static SE2 exp(const Twist3<T>& tangent)
        {
            const T theta = tangent.angular;
            const auto [a, b] = coefficients(theta);
            return { SO2<T>::exp(theta),
                { a * tangent.linear.x - b * tangent.linear.y,
                    b * tangent.linear.x + a * tangent.linear.y } };
        }

        ARTICULUS_HD Twist3<T> log() const
        {
            const T theta = rotation.log();
            const auto [a, b] = coefficients(theta);
            const T inverse_determinant = T(1) / (a * a + b * b);
            return { theta,
                { inverse_determinant * (a * translation.x + b * translation.y),
                    inverse_determinant * (-b * translation.x + a * translation.y) } };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE2 inverse() const
        {
            const SO2<T> inverse_rotation = rotation.inverse();
            const T c = math::cos(inverse_rotation.angle);
            const T s = math::sin(inverse_rotation.angle);
            return { inverse_rotation,
                { -(c * translation.x - s * translation.y),
                    -(s * translation.x + c * translation.y) } };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec2<T> act(const Vec2<T>& point) const
        {
            const T c = math::cos(rotation.angle);
            const T s = math::sin(rotation.angle);
            return { c * point.x - s * point.y + translation.x,
                s * point.x + c * point.y + translation.y };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE2 operator*(const SE2& other) const
        {
            return { rotation * other.rotation, act(other.translation) };
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE Twist3<T> adjoint(const Twist3<T>& twist) const
        {
            const T c = math::cos(rotation.angle);
            const T s = math::sin(rotation.angle);
            const Vec2<T> rotated { c * twist.linear.x - s * twist.linear.y,
                s * twist.linear.x + c * twist.linear.y };
            return { twist.angular,
                { rotated.x + translation.y * twist.angular,
                    rotated.y - translation.x * twist.angular } };
        }

        // The right-Jacobian/adjoint derivatives below are obtained by embedding SE(2) as the
        // z-axis-rotation, zero-z-translation subgroup of SE(3) and reusing SE3's own (already
        // validated) derivations, rather than re-deriving the SE(2)-specific Jacobian
        // coefficients: for phi=(0,0,theta), SE3's J_l(phi) applied to (rho_x,rho_y,0) works out
        // to exactly SE2's own V(theta) (both reduce to the same a,b coefficients above), and
        // every other operation used here (compose, inverse, act, adjoint) is an ordinary group
        // operation that a planar embedding preserves exactly.
        ARTICULUS_HD SE3<T> to_se3() const
        {
            return { SO3<T>::exp({ T(0), T(0), rotation.angle }),
                { translation.x, translation.y, T(0) } };
        }

        ARTICULUS_HD static Twist6<T> to_twist6(const Twist3<T>& tangent)
        {
            return { { T(0), T(0), tangent.angular },
                { tangent.linear.x, tangent.linear.y, T(0) } };
        }

        ARTICULUS_HD static Twist3<T> from_twist6(const Twist6<T>& tangent)
        {
            return { tangent.angular.z, { tangent.linear.x, tangent.linear.y } };
        }

        // clang-format off
        /** @brief Transpose of the adjoint action. */
        // clang-format on
        ARTICULUS_HD Twist3<T> adjoint_transpose(const Twist3<T>& cotangent) const
        {
            return from_twist6(to_se3().adjoint_transpose(to_twist6(cotangent)));
        }

        // clang-format off
        /** @brief JVP of `exp`: @f$J_r^{\SE(2)}(\xi)\delta\xi@f$. */
        // clang-format on
        ARTICULUS_HD static Twist3<T> exp_right_jacobian_action(
            const Twist3<T>& tangent, const Twist3<T>& direction)
        {
            return from_twist6(
                SE3<T>::exp_right_jacobian_action(to_twist6(tangent), to_twist6(direction)));
        }

        // clang-format off
        /** @brief VJP of `exp`. */
        // clang-format on
        ARTICULUS_HD static Twist3<T> exp_right_jacobian_transpose_action(
            const Twist3<T>& tangent, const Twist3<T>& cotangent)
        {
            return from_twist6(SE3<T>::exp_right_jacobian_transpose_action(
                to_twist6(tangent), to_twist6(cotangent)));
        }

        // clang-format off
        /** @brief Matrix-free action of this pose's own logarithm's right Jacobian. */
        // clang-format on
        ARTICULUS_HD Twist3<T> log_right_jacobian_action(const Twist3<T>& direction) const
        {
            return from_twist6(to_se3().log_right_jacobian_action(to_twist6(direction)));
        }

        // clang-format off
        /** @brief Transpose action of this pose's own logarithm's right Jacobian. */
        // clang-format on
        ARTICULUS_HD Twist3<T> log_right_jacobian_transpose_action(const Twist3<T>& cotangent) const
        {
            return from_twist6(to_se3().log_right_jacobian_transpose_action(to_twist6(cotangent)));
        }

        // clang-format off
        /** @brief JVP of composition @f$c=ab@f$ (depends only on @f$b@f$). */
        // clang-format on
        ARTICULUS_HD static Twist3<T> compose_jvp(
            const SE2& b, const Twist3<T>& delta_a, const Twist3<T>& delta_b)
        {
            return from_twist6(
                SE3<T>::compose_jvp(b.to_se3(), to_twist6(delta_a), to_twist6(delta_b)));
        }

        // clang-format off
        /** @brief VJP of composition. */
        // clang-format on
        ARTICULUS_HD static std::pair<Twist3<T>, Twist3<T>> compose_vjp(
            const SE2& b, const Twist3<T>& cotangent)
        {
            const auto [da, db] = SE3<T>::compose_vjp(b.to_se3(), to_twist6(cotangent));
            return { from_twist6(da), from_twist6(db) };
        }

        // clang-format off
        /** @brief JVP of `inverse`. */
        // clang-format on
        ARTICULUS_HD Twist3<T> inverse_jvp(const Twist3<T>& delta_tau) const
        {
            return from_twist6(to_se3().inverse_jvp(to_twist6(delta_tau)));
        }

        // clang-format off
        /** @brief VJP of `inverse`. */
        // clang-format on
        ARTICULUS_HD Twist3<T> inverse_vjp(const Twist3<T>& y_bar) const
        {
            return from_twist6(to_se3().inverse_vjp(to_twist6(y_bar)));
        }

        // clang-format off
        /** @brief JVP of the point action @f$y=Tp@f$. */
        // clang-format on
        ARTICULUS_HD Vec2<T> act_jvp(
            const Vec2<T>& point, const Twist3<T>& delta_tau, const Vec2<T>& delta_point) const
        {
            const Vec3<T> result = to_se3().act_jvp({ point.x, point.y, T(0) },
                to_twist6(delta_tau), { delta_point.x, delta_point.y, T(0) });
            return { result.x, result.y };
        }

        // clang-format off
        /** @brief VJP of the point action. */
        // clang-format on
        ARTICULUS_HD std::pair<Twist3<T>, Vec2<T>> act_vjp(
            const Vec2<T>& point, const Vec2<T>& y_bar) const
        {
            const auto [tau_bar, point_bar]
                = to_se3().act_vjp({ point.x, point.y, T(0) }, { y_bar.x, y_bar.y, T(0) });
            return { from_twist6(tau_bar), { point_bar.x, point_bar.y } };
        }

        // clang-format off
        /**
         * @brief Logarithmic residual between two poses, @f$\log(P,Q)=\log(Q^{-1}P)@f$ (an
         * overload of `log()` above: `log(p) == log(p, identity)`).
         */
        // clang-format on
        ARTICULUS_HD static Twist3<T> log(const SE2& p, const SE2& q)
        {
            return from_twist6(SE3<T>::log(p.to_se3(), q.to_se3()));
        }

        // clang-format off
        /** @brief JVP of the two-pose `log`. */
        // clang-format on
        ARTICULUS_HD static Twist3<T> log_jvp(
            const SE2& p, const SE2& q, const Twist3<T>& delta_p, const Twist3<T>& delta_q)
        {
            return from_twist6(
                SE3<T>::log_jvp(p.to_se3(), q.to_se3(), to_twist6(delta_p), to_twist6(delta_q)));
        }

        // clang-format off
        /** @brief VJP of the two-pose `log`. */
        // clang-format on
        ARTICULUS_HD static std::pair<Twist3<T>, Twist3<T>> log_vjp(
            const SE2& p, const SE2& q, const Twist3<T>& r_bar)
        {
            const auto [dp, dq] = SE3<T>::log_vjp(p.to_se3(), q.to_se3(), to_twist6(r_bar));
            return { from_twist6(dp), from_twist6(dq) };
        }

        // clang-format off
        /**
         * @brief The planar Gram-Schmidt decoder: @f$z=(a,t)\in\R^4@f$ to a pose, with
         * @f$\theta=\mathrm{atan2}(a_y,a_x)@f$ (the direction of @f$a@f$) and translation
         * @f$t@f$ directly. Derived directly (not by embedding into @f$\SE(3)@f$, unlike the
         * functions above): planar rotation needs only one direction, so there is no
         * Gram-Schmidt projection step at all, and no @f$Q@f$-style correction term, since
         * @f$\SO(2)@f$ is abelian. NaN, with its derivatives, for @f$a=0@f$, which has no
         * direction.
         * @guide{math,Section "Differentiating geometric operations"}
         */
        // clang-format on
        ARTICULUS_HD static SE2 from_gram_schmidt(const PlanarGramSchmidtTangent<T>& z)
        {
            // A zero direction has no rotation: NaN, as the 3D decoders and the derivatives give.
            if (!(z.a.x * z.a.x + z.a.y * z.a.y > T(0))) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { SO2<T>(nan), { nan, nan } };
            }
            return { SO2<T>(math::atan2(z.a.y, z.a.x)), z.t };
        }

        // clang-format off
        /**
         * @brief JVP of `from_gram_schmidt`. With @f$r_1=a/\|a\|@f$, @f$r_2=(-r_{1,y},r_{1,x})@f$,
         * @f$\delta r_1=(I-r_1r_1^{\mathsf T})\delta a/\|a\|@f$: @f$\delta\omega=r_2\cdot\delta r_1@f$,
         * @f$\delta v=R^{\mathsf T}\delta t@f$.
         */
        // clang-format on
        ARTICULUS_HD static Twist3<T> from_gram_schmidt_jvp(
            const PlanarGramSchmidtTangent<T>& z, const PlanarGramSchmidtTangent<T>& dz)
        {
            const T a_norm = z.a.norm();
            const Vec2<T> r1 = z.a / a_norm;
            const Vec2<T> r2 { -r1.y, r1.x };
            const Vec2<T> delta_r1 = (dz.a - r1 * (r1.x * dz.a.x + r1.y * dz.a.y)) / a_norm;
            const T delta_omega = r2.x * delta_r1.x + r2.y * delta_r1.y;

            const T c = r1.x;
            const T s = r1.y; // (cos theta, sin theta) == r1, by construction
            const Vec2<T> delta_v { c * dz.t.x + s * dz.t.y, -s * dz.t.x + c * dz.t.y };
            return { delta_omega, delta_v };
        }

        // clang-format off
        /** @brief VJP of `from_gram_schmidt`: @f$\bar a=(I-r_1r_1^{\mathsf T})(\bar\omega r_2)/\|a\|@f$, @f$\bar t=R\bar v@f$. */
        // clang-format on
        ARTICULUS_HD static PlanarGramSchmidtTangent<T> from_gram_schmidt_vjp(
            const PlanarGramSchmidtTangent<T>& z, const Twist3<T>& tau_bar)
        {
            const T a_norm = z.a.norm();
            const Vec2<T> r1 = z.a / a_norm;
            const Vec2<T> r2 { -r1.y, r1.x };

            const Vec2<T> delta_r1_bar = r2 * tau_bar.angular;
            const Vec2<T> a_bar
                = (delta_r1_bar - r1 * (r1.x * delta_r1_bar.x + r1.y * delta_r1_bar.y)) / a_norm;

            const T c = r1.x;
            const T s = r1.y;
            const Vec2<T> t_bar {
                c * tau_bar.linear.x - s * tau_bar.linear.y,
                s * tau_bar.linear.x + c * tau_bar.linear.y,
            };
            return { a_bar, t_bar };
        }
    };

} // namespace articulus
