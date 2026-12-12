#pragma once

// clang-format off
/**
 * @file so3.hpp
 * @brief SO(3) rotation matrix with stable exponential/logarithm operations.
 */
// clang-format on

#include <articulus/manifold/quaternion.hpp>
#include <articulus/math/detail/functions.hpp>

#include <limits>
#include <utility>

namespace articulus
{

    // clang-format off
    /**
     * @brief Raw coordinates @f$z=(a,b)@f$ of the 6D-rotation Gram-Schmidt decoder (see
     * `SO3::from_gram_schmidt`): one `Vec3<T>` per raw coordinate.
     */
    // clang-format on
    template <class T> struct RotationGramSchmidtTangent
    {
        Vec3<T> a { };
        Vec3<T> b { };
    };

    // clang-format off
    /**
     * @brief SO(3) value stored as a 3-by-3 rotation matrix.
     *
     * Quaternion conversion is available at configuration boundaries. The
     * exponential, logarithm, and Jacobians use small-angle and near-pi
     * branches shared by SE(3) and the built-in manifold joints.
     *
     * @math With @f$K=[\phi]_\times@f$, @f$\theta=\|\phi\|@f$ and @f$K^3=-\theta^2K@f$:
     * @f[
     *   \mathrm{Exp}(\phi)=I+\tfrac{\sin\theta}{\theta}K+\tfrac{1-\cos\theta}{\theta^2}K^2,
     *   \qquad
     *   J_l(\phi)=\int_0^1\mathrm{Exp}(s\phi)\,ds=I+BK+CK^2,
     * @f]
     * @f[
     *   J_l^{-1}(\phi)=I-\tfrac12K+DK^2,\quad
     *   B=\tfrac{1-\cos\theta}{\theta^2},\ C=\tfrac{\theta-\sin\theta}{\theta^3},\
     *   D=\tfrac{1}{\theta^2}-\tfrac{\sin\theta}{2\theta(1-\cos\theta)},\quad
     *   J_r(\phi)=J_l(-\phi)=J_l(\phi)^{\mathsf T}.
     * @f]
     * They satisfy @f$\mathrm{Exp}(\phi+\delta)\approx\mathrm{Exp}(J_l\delta)\mathrm{Exp}(\phi)
     * \approx\mathrm{Exp}(\phi)\mathrm{Exp}(J_r\delta)@f$ (left/right first-order splittings).
     * @impl Near zero the coefficients use Taylor series
     * (@f$B=\tfrac12-\tfrac{\theta^2}{24}+\tfrac{\theta^4}{720},\ C=\tfrac16-\tfrac{\theta^2}{120}+\dots,\
     * D=\tfrac1{12}+\tfrac{\theta^2}{720}+\dots@f$); elsewhere half-angle identities
     * (@f$1-\cos\theta=2\sin^2\tfrac\theta2@f$) avoid the @f$\epsilon/\theta^2@f$ cancellation. The
     * logarithm uses @f$\theta=\mathrm{atan2}(\|s\|,c)@f$ with @f$s=\tfrac12\mathrm{vee}(R-R^{\mathsf T})@f$,
     * and near @f$\pi@f$ recovers the axis from the largest diagonal entry.
     * @guide{math,Section "The SO(3) exponential and its Jacobians"}
     */
    // clang-format on
    template <class T> struct SO3
    {
        Mat3<T> rotation = Mat3<T>::identity();

        constexpr SO3() = default;
        ARTICULUS_HD explicit constexpr SO3(const Mat3<T>& matrix) : rotation(matrix) { }
        ARTICULUS_HD explicit SO3(const Quaternion<T>& quaternion) : rotation(quaternion.matrix())
        { }

        ARTICULUS_HD static constexpr SO3 identity() { return SO3 { }; }

        // Coefficients of the exponential and of the left Jacobian, all from one
        // half-angle sine/cosine:
        //
        //   exp(w)  = I + a K + b K^2            J(w) = I + b K + c K^2
        //   a = sin(theta) / theta   b = (1 - cos(theta)) / theta^2
        //   c = (theta - sin(theta)) / theta^3   (K = [w]x, theta = |w|)
        //
        // 1 - cos(theta) cancels for small angles (relative error about
        // eps / theta^2), so it is evaluated as 2 sin^2(theta/2), and
        // sin(theta) as 2 sin(theta/2) cos(theta/2). Sharing the half-angle
        // values lets SE3::exp, which needs the exponential and the Jacobian,
        // call the sine/cosine once. `c` is only computed when requested.
        //
        // The same half-angle values give the unit quaternion exp(w) =
        // (half_cosine, w * half_sine_over_theta), with half_cosine =
        // cos(theta/2) and half_sine_over_theta = sin(theta/2) / theta; they
        // are only computed when WithQuaternion is set (SE3Joint::integrate).
        struct ExpCoefficients
        {
            T a;
            T b;
            T c;
            T half_cosine;
            T half_sine_over_theta;
        };

        template <bool WithJacobianTerm, bool WithQuaternion = false>
        ARTICULUS_HD static ExpCoefficients exp_coefficients(T theta2)
        {
            if (theta2 < math::constants<T>::small_angle_squared) {
                return { T(1) - theta2 / T(6), T(0.5) - theta2 / T(24),
                    WithJacobianTerm ? T(1) / T(6) - theta2 / T(120) : T(0),
                    WithQuaternion ? T(1) - theta2 / T(8) : T(0),
                    WithQuaternion ? T(0.5) - theta2 / T(48) : T(0) };
            }
            const T theta = math::sqrt(theta2);
            T half_sine;
            T half_cosine;
            math::sincos(theta * T(0.5), half_sine, half_cosine);
            const T sine = T(2) * half_sine * half_cosine;
            return { sine / theta, T(2) * half_sine * half_sine / theta2,
                WithJacobianTerm ? (theta - sine) / (theta2 * theta) : T(0),
                WithQuaternion ? half_cosine : T(0), WithQuaternion ? half_sine / theta : T(0) };
        }

        // What the SE(3) exponential's Jacobian needs besides exp_coefficients: c = (theta -
        // sin)/theta^3 accurate at every angle (exp_coefficients' cancels at small angles, which
        // its other users do not see: they multiply it by theta^2-sized terms), and the
        // derivatives of b = (1 - cos)/theta^2 and of c with respect to theta^2,
        //   b_dot = (a - 2 b) / (2 theta^2),   c_dot = (b - 3 c) / (2 theta^2),
        // entire in theta^2, finite at every angle. Below theta^2 = 4 the three are Taylor
        // series, with coefficients (-1)^k / (2k+3)!, (-1)^(k+1) (k+1) / (2k+4)! and
        // (-1)^(k+1) (k+1) / (2k+5)!: 7 terms (float) or 12 (double) truncate below eps there;
        // above it the closed forms are within a few eps of the terms they multiply.
        struct ExpJacobianTerms
        {
            T c;
            T b_dot;
            T c_dot;
        };

        ARTICULUS_HD static ExpJacobianTerms exp_jacobian_terms(
            T theta2, const ExpCoefficients& coefficients)
        {
            if (theta2 < T(4)) {
                T c = T(0);
                T b_dot = T(0);
                T c_dot = T(0);
                if constexpr (std::numeric_limits<T>::digits > 24) {
                    c = T(-6.4469502843844736e-26);
                    c = T(3.8681701706306841e-23) + theta2 * c;
                    c = T(-1.9572941063391263e-20) + theta2 * c;
                    c = T(8.2206352466243295e-18) + theta2 * c;
                    c = T(-2.8114572543455206e-15) + theta2 * c;
                    b_dot = T(2.9755155158697568e-26);
                    b_dot = T(-1.7729113282057301e-23) + theta2 * b_dot;
                    b_dot = T(8.8967913924505729e-21) + theta2 * b_dot;
                    b_dot = T(-3.6992858609809485e-18) + theta2 * b_dot;
                    b_dot = T(1.249536557486898e-15) + theta2 * b_dot;
                    c_dot = T(1.1020427836554655e-27);
                    c_dot = T(-7.0916453128229206e-25) + theta2 * c_dot;
                    c_dot = T(3.8681701706306839e-22) + theta2 * c_dot;
                    c_dot = T(-1.7615646957052136e-19) + theta2 * c_dot;
                    c_dot = T(6.5765081972994636e-17) + theta2 * c_dot;
                }
                c = T(7.6471637318198164e-13) + theta2 * c;
                c = T(-1.6059043836821613e-10) + theta2 * c;
                c = T(2.505210838544172e-08) + theta2 * c;
                c = T(-2.7557319223985893e-06) + theta2 * c;
                c = T(0.00019841269841269841) + theta2 * c;
                c = T(-0.0083333333333333332) + theta2 * c;
                c = T(0.16666666666666666) + theta2 * c;
                b_dot = T(-3.3456341326711696e-13) + theta2 * b_dot;
                b_dot = T(6.882447358637835e-11) + theta2 * b_dot;
                b_dot = T(-1.043837849393405e-08) + theta2 * b_dot;
                b_dot = T(1.1022927689594355e-06) + theta2 * b_dot;
                b_dot = T(-7.4404761904761911e-05) + theta2 * b_dot;
                b_dot = T(0.0027777777777777779) + theta2 * b_dot;
                b_dot = T(-0.041666666666666664) + theta2 * b_dot;
                c_dot = T(-1.9680200780418645e-14) + theta2 * c_dot;
                c_dot = T(4.5882982390918896e-12) + theta2 * c_dot;
                c_dot = T(-8.0295219184108074e-10) + theta2 * c_dot;
                c_dot = T(1.0020843354176688e-07) + theta2 * c_dot;
                c_dot = T(-8.2671957671957678e-06) + theta2 * c_dot;
                c_dot = T(0.00039682539682539683) + theta2 * c_dot;
                c_dot = T(-0.0083333333333333332) + theta2 * c_dot;
                return { c, b_dot, c_dot };
            }
            const T half_over_theta2 = T(0.5) / theta2;
            return { coefficients.c, (coefficients.a - T(2) * coefficients.b) * half_over_theta2,
                (coefficients.b - T(3) * coefficients.c) * half_over_theta2 };
        }

        // exp(w) from the coefficients a and b of exp_coefficients.
        ARTICULUS_HD static SO3 exp_from_coefficients(const Vec3<T>& tangent, T theta2, T a, T b)
        {
            // K^2 = tangent * tangent^T - theta^2 I for K = [tangent]x.
            // Writing the entries directly avoids a general 3x3 matrix
            // multiplication in this very common exponential map.
            const T x = tangent.x;
            const T y = tangent.y;
            const T z = tangent.z;
            return SO3(Mat3<T> {
                T(1) + b * (x * x - theta2),
                -a * z + b * x * y,
                a * y + b * x * z,
                a * z + b * x * y,
                T(1) + b * (y * y - theta2),
                -a * x + b * y * z,
                -a * y + b * x * z,
                a * x + b * y * z,
                T(1) + b * (z * z - theta2),
            });
        }

        // clang-format off
        /**
         * @brief Exponential map: rotation by the rotation vector @f$\phi@f$ (Rodrigues' formula).
         */
        // clang-format on
        ARTICULUS_HD static SO3 exp(const Vec3<T>& tangent)
        {
            const T theta2 = tangent.squared_norm();
            const auto coefficients = exp_coefficients<false>(theta2);
            return exp_from_coefficients(tangent, theta2, coefficients.a, coefficients.b);
        }

        // Construct a rotation from an axis that is already normalized. This
        // is the fast path used by one-DoF rotational joints, whose axis is
        // normalized once when the model is built.
        // clang-format off
        /**
         * @brief Rotation by `angle` about a *unit* `axis` (skips the normalization of `exp`).
         */
        // clang-format on
        ARTICULUS_HD static SO3 from_unit_axis_angle(const Vec3<T>& axis, T angle)
        {
            const T x = axis.x;
            const T y = axis.y;
            const T z = axis.z;
            T sine;
            T cosine;
            math::sincos(angle, sine, cosine);
            const T one_minus_cosine = T(1) - cosine;
            return SO3(Mat3<T> {
                cosine + x * x * one_minus_cosine,
                x * y * one_minus_cosine - z * sine,
                x * z * one_minus_cosine + y * sine,
                y * x * one_minus_cosine + z * sine,
                cosine + y * y * one_minus_cosine,
                y * z * one_minus_cosine - x * sine,
                z * x * one_minus_cosine - y * sine,
                z * y * one_minus_cosine + x * sine,
                cosine + z * z * one_minus_cosine,
            });
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE const Mat3<T>& matrix() const { return rotation; }

        // clang-format off
        /** @brief Unit quaternion of this rotation (sign chosen by the matrix-to-quaternion branch). */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Quaternion<T> quaternion() const
        {
            return Quaternion<T>::from_matrix(rotation);
        }

        // clang-format off
        /** @brief Inverse rotation (the transpose). */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SO3 inverse() const { return SO3(rotation.transpose()); }

        // clang-format off
        /** @brief Rotate a vector, @f$Rv@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> act(const Vec3<T>& value) const
        {
            return rotation * value;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SO3 operator*(const SO3& other) const
        {
            return SO3(rotation * other.rotation);
        }

        // clang-format off
        /**
         * @brief Logarithm: the rotation vector @f$\phi@f$ with @f$\|\phi\|\in[0,\pi]@f$.
         *
         * Stable near @f$0@f$ (series in @f$\|s\|^2@f$) and near @f$\pi@f$ (axis from the largest diagonal
         * entry; the skew part only selects the sign).
         */
        // clang-format on
        ARTICULUS_HD Vec3<T> log() const
        {
            // A = sin(theta) * axis.  Using atan2(||A||, cos(theta)) retains
            // the small distance from pi even when cos(theta) rounds to -1.
            const Vec3<T> antisymmetric {
                (rotation(2, 1) - rotation(1, 2)) * T(0.5),
                (rotation(0, 2) - rotation(2, 0)) * T(0.5),
                (rotation(1, 0) - rotation(0, 1)) * T(0.5),
            };
            const T antisymmetric_squared = antisymmetric.squared_norm();
            const T raw_cosine = (rotation.trace() - T(1)) * T(0.5);
            const T cosine = raw_cosine < T(-1) ? T(-1) : (raw_cosine > T(1) ? T(1) : raw_cosine);

            if (cosine > T(0) && antisymmetric_squared < math::constants<T>::small_angle_squared) {
                // theta / sin(theta) expressed in sin(theta), through fourth
                // order. This avoids cancellation in the identity limit.
                const T squared_squared = antisymmetric_squared * antisymmetric_squared;
                const T scale
                    = T(1) + antisymmetric_squared / T(6) + T(3) * squared_squared / T(40);
                return antisymmetric * scale;
            }

            const T sine = math::sqrt(antisymmetric_squared);
            const T theta = math::atan2(sine, cosine);
            if (cosine < T(0) && antisymmetric_squared < math::constants<T>::near_pi_squared) {
                // The antisymmetric part vanishes at pi. Recover the axis from
                // the largest diagonal component and the symmetric terms.
                const T one_minus_cosine = T(1) - cosine;
                const T diagonal_x = rotation(0, 0) - cosine;
                const T diagonal_y = rotation(1, 1) - cosine;
                const T diagonal_z = rotation(2, 2) - cosine;
                Vec3<T> axis;
                int largest = 0;
                if (diagonal_y > diagonal_x && diagonal_y >= diagonal_z) {
                    largest = 1;
                } else if (diagonal_z > diagonal_x && diagonal_z > diagonal_y) {
                    largest = 2;
                }

                if (largest == 0) {
                    axis.x = math::sqrt(diagonal_x < T(0) ? T(0) : diagonal_x / one_minus_cosine);
                    const T denominator = T(2) * one_minus_cosine * axis.x;
                    axis.y = (rotation(0, 1) + rotation(1, 0)) / denominator;
                    axis.z = (rotation(0, 2) + rotation(2, 0)) / denominator;
                } else if (largest == 1) {
                    axis.y = math::sqrt(diagonal_y < T(0) ? T(0) : diagonal_y / one_minus_cosine);
                    const T denominator = T(2) * one_minus_cosine * axis.y;
                    axis.x = (rotation(0, 1) + rotation(1, 0)) / denominator;
                    axis.z = (rotation(1, 2) + rotation(2, 1)) / denominator;
                } else {
                    axis.z = math::sqrt(diagonal_z < T(0) ? T(0) : diagonal_z / one_minus_cosine);
                    const T denominator = T(2) * one_minus_cosine * axis.z;
                    axis.x = (rotation(0, 2) + rotation(2, 0)) / denominator;
                    axis.y = (rotation(1, 2) + rotation(2, 1)) / denominator;
                }

                // Below pi, the antisymmetric part selects the sign. At exact
                // pi it is zero and the positive representative is sufficient.
                if ((largest == 0 ? antisymmetric.x
                                  : (largest == 1 ? antisymmetric.y : antisymmetric.z))
                    < T(0)) {
                    axis = -axis;
                }
                return axis.normalized() * theta;
            }

            return sine == T(0) ? Vec3<T> { } : antisymmetric * (theta / sine);
        }

        // clang-format off
        /**
         * @brief Left Jacobian @f$J_l(\phi)=I+BK+CK^2@f$: @f$\mathrm{Exp}(\phi+\delta)\approx\mathrm{Exp}(J_l\delta)\mathrm{Exp}(\phi)@f$.
         */
        // clang-format on
        ARTICULUS_HD static Mat3<T> left_jacobian(const Vec3<T>& tangent)
        {
            const Mat3<T> K = Mat3<T>::skew(tangent);
            const Mat3<T> K2 = K * K;
            const auto coefficients = exp_coefficients<true>(tangent.squared_norm());
            Mat3<T> result = Mat3<T>::identity();
            result += K * coefficients.b;
            result += K2 * coefficients.c;
            return result;
        }

        // clang-format off
        /**
         * @brief Right Jacobian @f$J_r(\phi)=J_l(-\phi)@f$: @f$\mathrm{Exp}(\phi+\delta)\approx\mathrm{Exp}(\phi)\mathrm{Exp}(J_r\delta)@f$.
         * This is the one matching the library's right (body-local) trivialization.
         */
        // clang-format on
        ARTICULUS_HD static Mat3<T> right_jacobian(const Vec3<T>& tangent)
        {
            return left_jacobian(-tangent);
        }

        // Coefficients of the inverse left Jacobian,
        //
        //   J^{-1}(w) p = alpha p - 1/2 (w x p) + beta (w . p) w,
        //
        // as functions of theta^2 = |w|^2. They are shared by
        // left_jacobian_inverse and SE3::log so the two cannot drift apart.
        //
        //   alpha = (theta/2) cot(theta/2)        beta = (1 - alpha) / theta^2
        //
        // The obvious form uses 1 - cos(theta), which cancels: its relative
        // error grows like eps / theta^2, so float lost about 200 eps near
        // 1.7 degrees. Writing 1 - cos(theta) = 2 sin^2(theta/2) removes the
        // cancellation from alpha at every angle in (0, pi]. beta is still a
        // difference and loses about 12 eps / theta^2 relative; the Jacobian
        // inverse and the logarithm multiply it by theta^2-sized terms only, but
        // the SE(3) Jacobians' correction term multiplies it by theta-sized ones.
        // Below theta^2 = 1 the Taylor series of beta (coefficients
        // |B_(2k+2)| / (2k+2)!, B the Bernoulli numbers) is used instead, with
        // alpha = 1 - theta^2 beta: 5 terms (float) or 10 (double) truncate below
        // eps there, and above it the closed form is within a few eps.
        struct InverseJacobianCoefficients
        {
            T alpha;
            T beta;
        };

        struct InverseJacobianFullCoefficients
        {
            T alpha;
            T beta;
            T beta_dot_over_theta;
        };

        ARTICULUS_HD static InverseJacobianCoefficients inverse_jacobian_coefficients(T theta2)
        {
            if (theta2 < T(1)) {
                return inverse_jacobian_taylor(theta2);
            }
            const T half_angle = math::sqrt(theta2) * T(0.5);
            T half_sine;
            T half_cosine;
            math::sincos(half_angle, half_sine, half_cosine);
            const T alpha = half_angle * half_cosine / half_sine;
            return { alpha, (T(1) - alpha) / theta2 };
        }

        // Shared evaluation of (alpha, beta, beta_dot / theta) with at most one sqrt + sincos.
        ARTICULUS_HD static InverseJacobianFullCoefficients inverse_jacobian_full_coefficients(
            T theta2)
        {
            if (theta2 < T(1)) {
                const auto coeffs = inverse_jacobian_taylor(theta2);
                return { coeffs.alpha, coeffs.beta, beta_dot_over_theta_taylor(theta2) };
            }
            const T theta = math::sqrt(theta2);
            const T half_angle = theta * T(0.5);
            T half_sine;
            T half_cosine;
            math::sincos(half_angle, half_sine, half_cosine);
            const T alpha = half_angle * half_cosine / half_sine;
            const T beta = (T(1) - alpha) / theta2;
            if (theta2 < T(4)) {
                return { alpha, beta, beta_dot_over_theta_taylor(theta2) };
            }
            const T sine = T(2) * half_sine * half_cosine;
            const T one_minus_cosine = T(2) * half_sine * half_sine;
            const T theta4 = theta2 * theta2;
            const T beta_dot_over_theta
                = T(-2) / theta4 + (T(1) + sine / theta) / (T(2) * theta2 * one_minus_cosine);
            return { alpha, beta, beta_dot_over_theta };
        }

        ARTICULUS_HD static Mat3<T> left_jacobian_inverse_from_beta(const Vec3<T>& tangent, T beta)
        {
            const Mat3<T> K = Mat3<T>::skew(tangent);
            const Mat3<T> K2 = K * K;
            Mat3<T> result = Mat3<T>::identity();
            result -= K * T(0.5);
            result += K2 * beta;
            return result;
        }

        ARTICULUS_HD static Mat3<T> right_jacobian_inverse_from_beta(const Vec3<T>& tangent, T beta)
        {
            return left_jacobian_inverse_from_beta(-tangent, beta);
        }

        // clang-format off
        /** @brief @f$J_l(\phi)^{-1}=I-\tfrac12K+DK^2@f$ (also the translation map of the SE(3) logarithm). */
        // clang-format on
        ARTICULUS_HD static Mat3<T> left_jacobian_inverse(const Vec3<T>& tangent)
        {
            return left_jacobian_inverse_from_beta(
                tangent, inverse_jacobian_coefficients(tangent.squared_norm()).beta);
        }

        // clang-format off
        /** @brief @f$J_r(\phi)^{-1}=J_l(-\phi)^{-1}@f$. */
        // clang-format on
        ARTICULUS_HD static Mat3<T> right_jacobian_inverse(const Vec3<T>& tangent)
        {
            return left_jacobian_inverse(-tangent);
        }

        // clang-format off
        /**
         * @brief Derivative of `inverse_jacobian_coefficients().beta` with respect to
         * @f$\theta@f$, divided by @f$\theta@f$. Used only by `SE3::log_right_jacobian_action`
         * and its transpose.
         * @guide{math,Section "The SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD static T right_jacobian_beta_dot_over_theta(T theta2)
        {
            // The closed form below cancels two terms of size 2/theta^4 against a value near
            // 1/360, so it loses about 720 eps/theta^4 relative. Up to theta^2 = 4 the Taylor
            // series in theta^2 is used instead: its coefficients are 2 (k+1) |B_(2k+4)| / (2k+4)!
            // (B the Bernoulli numbers), it converges below theta = 2 pi, and 9 terms (float) or
            // 18 (double) truncate below eps there; above it the closed form is within about
            // 20 eps.
            if (theta2 < T(4)) {
                return beta_dot_over_theta_taylor(theta2);
            }
            const T theta = math::sqrt(theta2);
            T half_sine;
            T half_cosine;
            math::sincos(theta * T(0.5), half_sine, half_cosine);
            const T sine = T(2) * half_sine * half_cosine;
            const T one_minus_cosine = T(2) * half_sine * half_sine;
            const T theta4 = theta2 * theta2;
            return T(-2) / theta4 + (T(1) + sine / theta) / (T(2) * theta2 * one_minus_cosine);
        }

    private:
        ARTICULUS_HD static InverseJacobianCoefficients inverse_jacobian_taylor(T theta2)
        {
            T beta = T(0);
            if constexpr (std::numeric_limits<T>::digits > 24) {
                beta = T(2.1748686985580619e-16);
                beta = T(8.5860620562778446e-15) + theta2 * beta;
                beta = T(3.3896802963225829e-13) + theta2 * beta;
                beta = T(1.3382536530684679e-11) + theta2 * beta;
                beta = T(5.2841901386874932e-10) + theta2 * beta;
            }
            beta = T(2.0876756987868099e-8) + theta2 * beta;
            beta = T(8.2671957671957672e-7) + theta2 * beta;
            beta = T(3.3068783068783069e-5) + theta2 * beta;
            beta = T(1.3888888888888889e-3) + theta2 * beta;
            beta = T(8.3333333333333333e-2) + theta2 * beta;
            return { T(1) - theta2 * beta, beta };
        }

        ARTICULUS_HD static T beta_dot_over_theta_taylor(T theta2)
        {
            T series = T(0);
            if constexpr (std::numeric_limits<T>::digits > 24) {
                series = T(3.3612243325542161e-29);
                series = T(1.2532382798262055e-27) + theta2 * series;
                series = T(4.6565519219675677e-26) + theta2 * series;
                series = T(1.7234372006616607e-24) + theta2 * series;
                series = T(6.3502668665455126e-23) + theta2 * series;
                series = T(2.3279145310297622e-21) + theta2 * series;
                series = T(8.4832968951107219e-20) + theta2 * series;
                series = T(3.0699822308787551e-18) + theta2 * series;
                series = T(1.1018005656720459e-16) + theta2 * series;
            }
            series = T(3.9147636574045114e-15) + theta2 * series;
            series = T(1.3737699290044551e-13) + theta2 * series;
            series = T(4.745552414851616e-12) + theta2 * series;
            series = T(1.6059043836821615e-10) + theta2 * series;
            series = T(5.2841901386874932e-9) + theta2 * series;
            series = T(1.6701405590294479e-7) + theta2 * series;
            series = T(4.9603174603174603e-6) + theta2 * series;
            series = T(1.3227513227513228e-4) + theta2 * series;
            series = T(2.7777777777777778e-3) + theta2 * series;
            return series;
        }

    public:
        // clang-format off
        /** @brief Adjoint action on a tangent vector: @f$\mathrm{Ad}_R(\omega)=R\omega@f$ (SO(3) is unimodular). */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> adjoint(const Vec3<T>& tangent) const
        {
            return act(tangent);
        }

        // clang-format off
        /** @brief Transpose action of the adjoint, @f$\mathrm{Ad}_R^{\mathsf T}\bar y=R^{\mathsf T}\bar y@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> adjoint_transpose(const Vec3<T>& cotangent) const
        {
            return inverse().act(cotangent);
        }

        // clang-format off
        /**
         * @brief JVP of `exp`: @f$J_r(\phi)\delta\phi@f$.
         * @guide{math,Section "The SO(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD static Vec3<T> exp_right_jacobian_action(
            const Vec3<T>& phi, const Vec3<T>& direction)
        {
            return right_jacobian(phi) * direction;
        }

        // clang-format off
        /** @brief VJP of `exp`: @f$J_r(\phi)^{\mathsf T}\bar\tau=J_l(\phi)\bar\tau@f$. */
        // clang-format on
        ARTICULUS_HD static Vec3<T> exp_right_jacobian_transpose_action(
            const Vec3<T>& phi, const Vec3<T>& cotangent)
        {
            return left_jacobian(phi) * cotangent;
        }

        // clang-format off
        /**
         * @brief Matrix-free action of this rotation's own logarithm's right Jacobian,
         * @f$J_r^{\log}(R)=[J_r^{\exp}(\log R)]^{-1}@f$, evaluated by its own closed form
         * (`right_jacobian_inverse`) rather than by inverting `exp_right_jacobian_action`.
         */
        // clang-format on
        ARTICULUS_HD Vec3<T> log_right_jacobian_action(const Vec3<T>& direction) const
        {
            return right_jacobian_inverse(log()) * direction;
        }

        // clang-format off
        /** @brief Transpose action: @f$[J_r^{\log}(R)]^{\mathsf T}=J_l^{-1}(\log R)@f$. */
        // clang-format on
        ARTICULUS_HD Vec3<T> log_right_jacobian_transpose_action(const Vec3<T>& cotangent) const
        {
            return left_jacobian_inverse(log()) * cotangent;
        }

        // clang-format off
        /**
         * @brief JVP of composition @f$c=ab@f$ (depends only on @f$b@f$):
         * @f$\delta c=\mathrm{Ad}_{b^{-1}}\delta a+\delta b@f$.
         */
        // clang-format on
        ARTICULUS_HD static Vec3<T> compose_jvp(
            const SO3& b, const Vec3<T>& delta_a, const Vec3<T>& delta_b)
        {
            return b.inverse().adjoint(delta_a) + delta_b;
        }

        // clang-format off
        /** @brief VJP of composition: @f$(\bar a,\bar b)=(\mathrm{Ad}_{b^{-1}}^{\mathsf T}\bar c,\ \bar c)@f$. */
        // clang-format on
        ARTICULUS_HD static std::pair<Vec3<T>, Vec3<T>> compose_vjp(
            const SO3& b, const Vec3<T>& cotangent)
        {
            return { b.inverse().adjoint_transpose(cotangent), cotangent };
        }

        // clang-format off
        /** @brief JVP of `inverse`: @f$\delta y=-\mathrm{Ad}_R\delta\tau@f$. */
        // clang-format on
        ARTICULUS_HD Vec3<T> inverse_jvp(const Vec3<T>& delta_tau) const
        {
            return -adjoint(delta_tau);
        }

        // clang-format off
        /** @brief VJP of `inverse`: @f$\bar\tau=-\mathrm{Ad}_R^{\mathsf T}\bar y@f$. */
        // clang-format on
        ARTICULUS_HD Vec3<T> inverse_vjp(const Vec3<T>& y_bar) const
        {
            return -adjoint_transpose(y_bar);
        }

        // clang-format off
        /** @brief JVP of the point action @f$y=Rp@f$: @f$\delta y=R(\delta p+\delta\omega\times p)@f$. */
        // clang-format on
        ARTICULUS_HD Vec3<T> act_jvp(
            const Vec3<T>& point, const Vec3<T>& delta_tau, const Vec3<T>& delta_point) const
        {
            return act(delta_point + delta_tau.cross(point));
        }

        // clang-format off
        /**
         * @brief VJP of the point action: with @f$h=R^{\mathsf T}\bar y@f$, @f$\bar\omega=p\times h@f$,
         * @f$\bar p=h@f$.
         */
        // clang-format on
        ARTICULUS_HD std::pair<Vec3<T>, Vec3<T>> act_vjp(
            const Vec3<T>& point, const Vec3<T>& y_bar) const
        {
            const Vec3<T> h = inverse().act(y_bar);
            return { point.cross(h), h };
        }

        // clang-format off
        /**
         * @brief Logarithmic residual between two rotations, @f$\log(P,Q)=\log(Q^{-1}P)@f$ (an
         * overload of `log()` above: `log(p) == log(p, identity)`).
         */
        // clang-format on
        ARTICULUS_HD static Vec3<T> log(const SO3& p, const SO3& q)
        {
            return (q.inverse() * p).log();
        }

        // clang-format off
        /**
         * @brief JVP of the two-rotation `log`: with @f$E=Q^{-1}P@f$ and
         * @f$\delta e=\delta p-\mathrm{Ad}_{E^{-1}}\delta q@f$, @f$\delta r=J_r^{\log}(E)\delta e@f$.
         */
        // clang-format on
        ARTICULUS_HD static Vec3<T> log_jvp(
            const SO3& p, const SO3& q, const Vec3<T>& delta_p, const Vec3<T>& delta_q)
        {
            const SO3 e = q.inverse() * p;
            const Vec3<T> ad = e.inverse().adjoint(delta_q);
            return e.log_right_jacobian_action(delta_p - ad);
        }

        // clang-format off
        /**
         * @brief VJP of the two-rotation `log`: @f$\bar e=J_r^{\log}(E)^{\mathsf T}\bar r@f$,
         * @f$\bar p=\bar e@f$, @f$\bar q=-\mathrm{Ad}_{E^{-1}}^{\mathsf T}\bar e@f$.
         */
        // clang-format on
        ARTICULUS_HD static std::pair<Vec3<T>, Vec3<T>> log_vjp(
            const SO3& p, const SO3& q, const Vec3<T>& r_bar)
        {
            const SO3 e = q.inverse() * p;
            const Vec3<T> e_bar = e.log_right_jacobian_transpose_action(r_bar);
            const Vec3<T> ad = e.inverse().adjoint_transpose(e_bar);
            return { e_bar, -ad };
        }

        // Whether the Gram-Schmidt decoders have no rotation at (a, b): a is zero, or b is
        // parallel to it (zero included), so that c = b - (r1 . b) r1 is rounding error,
        // |c| <= 4 eps |b|, and its direction arbitrary. The decoders (SO3, SE3) and their
        // derivatives return NaN there, as a failed solve does, rather than a matrix that is not a
        // rotation.
        ARTICULUS_HD static bool gram_schmidt_degenerate(
            const Vec3<T>& a, const Vec3<T>& b, const Vec3<T>& c)
        {
            const T limit = T(4) * std::numeric_limits<T>::epsilon();
            return !(a.squared_norm() > T(0))
                || !(c.squared_norm() > limit * limit * b.squared_norm());
        }

        // clang-format off
        /**
         * @brief The 6D-rotation Gram-Schmidt decoder: @f$z=(a,b)\in\R^6@f$ to a rotation,
         * @f$R=[r_1\ r_2\ r_3]@f$ with @f$r_1=a/\|a\|@f$, @f$r_2=c/\|c\|@f$,
         * @f$c=b-(r_1^{\mathsf T} b)r_1@f$, @f$r_3=r_1\times r_2@f$ -- the rotation-only case of
         * `SE3::from_gram_schmidt` (translation dropped). NaN, with its derivatives, where the
         * rotation is undefined (`gram_schmidt_degenerate`).
         * @guide{math,Section "Differentiating geometric operations"}
         */
        // clang-format on
        ARTICULUS_HD static SO3 from_gram_schmidt(const RotationGramSchmidtTangent<T>& z)
        {
            const Vec3<T> r1 = z.a.normalized();
            const Vec3<T> c = z.b - r1 * r1.dot(z.b);
            if (gram_schmidt_degenerate(z.a, z.b, c)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return SO3(Mat3<T> { nan, nan, nan, nan, nan, nan, nan, nan, nan });
            }
            const Vec3<T> r2 = c.normalized();
            const Vec3<T> r3 = r1.cross(r2);
            return SO3(Mat3<T> { r1.x, r2.x, r3.x, r1.y, r2.y, r3.y, r1.z, r2.z, r3.z });
        }

        // clang-format off
        /** @brief JVP of `from_gram_schmidt`: the rotation-only case of `SE3::from_gram_schmidt_jvp`. */
        // clang-format on
        ARTICULUS_HD static Vec3<T> from_gram_schmidt_jvp(
            const RotationGramSchmidtTangent<T>& z, const RotationGramSchmidtTangent<T>& dz)
        {
            const T a_norm = z.a.norm();
            const Vec3<T> r1 = z.a / a_norm;
            const Vec3<T> c = z.b - r1 * r1.dot(z.b);
            if (gram_schmidt_degenerate(z.a, z.b, c)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { nan, nan, nan };
            }
            const T c_norm = c.norm();
            const Vec3<T> r2 = c / c_norm;
            const Vec3<T> r3 = r1.cross(r2);

            const Vec3<T> delta_r1 = (dz.a - r1 * r1.dot(dz.a)) / a_norm;
            const Vec3<T> delta_c
                = (dz.b - r1 * r1.dot(dz.b)) - delta_r1 * r1.dot(z.b) - r1 * z.b.dot(delta_r1);
            const Vec3<T> delta_r2 = (delta_c - r2 * r2.dot(delta_c)) / c_norm;
            const Vec3<T> delta_r3 = delta_r1.cross(r2) + r1.cross(delta_r2);

            return { r3.dot(delta_r2), r1.dot(delta_r3), r2.dot(delta_r1) };
        }

        // clang-format off
        /** @brief VJP of `from_gram_schmidt`: the rotation-only case of `SE3::from_gram_schmidt_vjp`. */
        // clang-format on
        ARTICULUS_HD static RotationGramSchmidtTangent<T> from_gram_schmidt_vjp(
            const RotationGramSchmidtTangent<T>& z, const Vec3<T>& tau_bar)
        {
            const T a_norm = z.a.norm();
            const Vec3<T> r1 = z.a / a_norm;
            const Vec3<T> c = z.b - r1 * r1.dot(z.b);
            if (gram_schmidt_degenerate(z.a, z.b, c)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { { nan, nan, nan }, { nan, nan, nan } };
            }
            const T c_norm = c.norm();
            const Vec3<T> r2 = c / c_norm;
            const Vec3<T> r3 = r1.cross(r2);

            const Vec3<T> delta_r2_bar = r3 * tau_bar.x;
            const Vec3<T> delta_r3_bar = r1 * tau_bar.y;
            Vec3<T> delta_r1_bar = r2 * tau_bar.z + r2.cross(delta_r3_bar);

            const Vec3<T> delta_c_bar = delta_r2_bar / c_norm;
            const Vec3<T> b_bar = delta_c_bar - r1 * r1.dot(delta_c_bar);
            delta_r1_bar += -delta_c_bar * r1.dot(z.b) - z.b * r1.dot(delta_c_bar);

            const Vec3<T> a_bar = (delta_r1_bar - r1 * r1.dot(delta_r1_bar)) / a_norm;
            return { a_bar, b_bar };
        }
    };

} // namespace articulus
