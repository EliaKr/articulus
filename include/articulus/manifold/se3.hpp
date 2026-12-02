#pragma once

// clang-format off
/**
 * @file se3.hpp
 * @brief Spatial SE(3) pose and tangent operations.
 */
// clang-format on

#include <articulus/manifold/so3.hpp>

#include <limits>
#include <utility>

namespace articulus
{

    // clang-format off
    /**
     * @brief Six-dimensional tangent in angular-first @f$(angular,linear)@f$ order.
     *
     * The SE(3) tangent @f$\xi=(\phi,\rho)@f$ (rotation vector, translation-like part).
     */
    // clang-format on
    template <class T> struct Twist6
    {
        Vec3<T> angular { };
        Vec3<T> linear { };
    };

    // clang-format off
    /**
     * @brief Nine-dimensional tangent of the Gram-Schmidt decoder's raw coordinates
     * @f$z=(a,b,t)@f$ (see `SE3::from_gram_schmidt`): one `Vec3<T>` per raw coordinate.
     */
    // clang-format on
    template <class T> struct GramSchmidtTangent
    {
        Vec3<T> a { };
        Vec3<T> b { };
        Vec3<T> t { };
    };

    // clang-format off
    /**
     * @brief Spatial rigid transform mapping child points into parent points.
     *
     * `translation` is the child origin expressed in the parent frame. The
     * exponential and logarithm include the SO(3) translational Jacobian.
     *
     * @math @f${}^{P}x={}^{P}R_C\,{}^{C}x+{}^{P}t_C@f$; composition
     * @f$(R_1,t_1)(R_2,t_2)=(R_1R_2,\ R_1t_2+t_1)@f$. The exponential is
     * @f$\mathrm{Exp}(\phi,\rho)=\bigl(\mathrm{Exp}(\phi),\ J_l(\phi)\rho\bigr)@f$ (the translation is the
     * average rotation of the body-fixed translation along the motion) and the logarithm is
     * @f$(\phi,\,J_l(\phi)^{-1}p)@f$ with @f$\phi=\log R@f$, evaluated without forming a matrix as
     * @f$J_l^{-1}p=\alpha p-\tfrac12\phi\times p+\beta\,\phi(\phi^{\mathsf T} p)@f$, where
     * @f$\alpha=1-\tfrac{\theta^2}{12}-\tfrac{\theta^4}{720}@f$ and @f$\beta=\tfrac1{12}+\tfrac{\theta^2}{720}@f$ near zero
     * (stable closed forms elsewhere). The @f$6\times6@f$ Jacobian is
     * @f$\bigl[\begin{smallmatrix}J_l&0\\Q&J_l\end{smallmatrix}\bigr]@f$.
     * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
     */
    // clang-format on
    template <class T> struct SE3
    {
        SO3<T> rotation { };
        Vec3<T> translation { };

        constexpr SE3() = default;
        ARTICULUS_HD constexpr SE3(const SO3<T>& r, const Vec3<T>& t) : rotation(r), translation(t)
        { }

        ARTICULUS_HD static constexpr SE3 identity() { return SE3 { }; }

        // clang-format off
        /** @brief Exponential map @f$\mathrm{Exp}(\phi,\rho)=(\mathrm{Exp}(\phi),J_l(\phi)\rho)@f$. */
        // clang-format on
        ARTICULUS_HD static SE3 exp(const Twist6<T>& tangent)
        {
            // One set of coefficients serves both the rotation and the Jacobian,
            // and J(w) p = p + b (w x p) + c w x (w x p) is applied directly
            // instead of building the 3 x 3 matrix.
            const T theta2 = tangent.angular.squared_norm();
            const auto k = SO3<T>::template exp_coefficients<true>(theta2);
            const Vec3<T> first = tangent.angular.cross(tangent.linear);
            const Vec3<T> second = tangent.angular.cross(first);
            return { SO3<T>::exp_from_coefficients(tangent.angular, theta2, k.a, k.b),
                tangent.linear + first * k.b + second * k.c };
        }

        // clang-format off
        /** @brief Logarithm: @f$(\phi,J_l(\phi)^{-1}p)@f$ with @f$\phi=\log R@f$. */
        // clang-format on
        ARTICULUS_HD Twist6<T> log() const
        {
            const Vec3<T> angular = rotation.log();

            // The translation of the logarithm is J^{-1}(w) p, whose
            // coefficients (see SO3::inverse_jacobian_coefficients) are
            // evaluated without the 1 - cos(theta) cancellation and stay well
            // conditioned as theta approaches pi.
            const auto coefficients = SO3<T>::inverse_jacobian_coefficients(angular.squared_norm());

            const Vec3<T> linear = translation * coefficients.alpha
                - angular.cross(translation) * T(0.5)
                + angular * (angular.dot(translation) * coefficients.beta);
            return { angular, linear };
        }

        // clang-format off
        /** @brief Inverse pose, @f$(R^{\mathsf T},-R^{\mathsf T}t)@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3 inverse() const
        {
            const SO3<T> r_inv = rotation.inverse();
            return { r_inv, r_inv.act(-translation) };
        }

        // clang-format off
        /** @brief Transform a point, @f$Rp+t@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Vec3<T> act(const Vec3<T>& point) const
        {
            return rotation.act(point) + translation;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SE3 operator*(const SE3& other) const
        {
            return { rotation * other.rotation, act(other.translation) };
        }

        // Adjoint action on [angular; linear] twists.
        // clang-format off
        /**
         * @brief Adjoint action on a twist: @f$\mathrm{Ad}_g(\omega,v)=(R\omega,\ Rv+t\times R\omega)@f$.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Twist6<T> adjoint(const Twist6<T>& twist) const
        {
            const Vec3<T> angular = rotation.act(twist.angular);
            return { angular, rotation.act(twist.linear) + translation.cross(angular) };
        }

        // clang-format off
        /** @brief Transpose action of the adjoint, @f$\mathrm{Ad}_g^{\mathsf T}\bar y@f$. */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE Twist6<T> adjoint_transpose(
            const Twist6<T>& cotangent) const
        {
            const SO3<T> inverse_rotation = rotation.inverse();
            return { inverse_rotation.act(cotangent.angular - translation.cross(cotangent.linear)),
                inverse_rotation.act(cotangent.linear) };
        }

        // The correction term of the logarithm's right Jacobian: the matrix-free action of
        //   0.5*skew(p) + beta_dot*(w.p)*w*w^T - (theta2*beta_dot+2*beta)*p*w^T
        //   + beta*w*p^T + beta*(w.p)*I,
        // where theta2 = |w|^2 and beta, beta_dot are
        // SO3::inverse_jacobian_coefficients(theta2).beta and
        // SO3::right_jacobian_beta_dot_over_theta(theta2). `log_right_jacobian_action` passes
        // w=this->rotation.log() (theta <= pi, where beta is finite) and p=this->translation.
        ARTICULUS_HD static Vec3<T> jacobian_correction_action(
            const Vec3<T>& w, const Vec3<T>& p, T beta, T beta_dot, T theta2, const Vec3<T>& u)
        {
            const T w_dot_p = w.dot(p);
            return p.cross(u) * T(0.5) + w * (beta_dot * w_dot_p * w.dot(u))
                - p * ((theta2 * beta_dot + T(2) * beta) * w.dot(u)) + u * (w_dot_p * beta)
                + w * (beta * p.dot(u));
        }

        // (I + first K + second K^2) v for K = [w]x, without forming the matrix.
        ARTICULUS_HD static Vec3<T> quadratic_skew_action(
            const Vec3<T>& w, T first, T second, const Vec3<T>& v)
        {
            const Vec3<T> w_x_v = w.cross(v);
            return v + w_x_v * first + w.cross(w_x_v) * second;
        }

        // Transpose of jacobian_correction_action's matrix.
        ARTICULUS_HD static Vec3<T> jacobian_correction_transpose_action(
            const Vec3<T>& w, const Vec3<T>& p, T beta, T beta_dot, T theta2, const Vec3<T>& u)
        {
            const T w_dot_p = w.dot(p);
            return p.cross(u) * T(-0.5) + w * (beta_dot * w_dot_p * w.dot(u))
                - w * ((theta2 * beta_dot + T(2) * beta) * p.dot(u)) + u * (w_dot_p * beta)
                + p * (beta * w.dot(u));
        }

        // clang-format off
        /**
         * @brief Matrix-free action of the exponential's right Jacobian, @f$J_r^{\SE}(\xi)\delta\xi@f$.
         *
         * @f$\mathrm{Exp}(\xi+\delta\xi)\approx\mathrm{Exp}(\xi)\,\mathrm{Exp}(J_r^{\SE}(\xi)\delta\xi)@f$.
         *
         * @math With @f$\xi=(\phi,\rho)@f$ (this file's angular-first order), @f$R=\mathrm{Exp}(\phi)@f$
         * and the translation @f$J_l(\phi)\rho@f$:
         * @f[
         *   J_r^{\SE}(\xi)(\delta\phi,\delta\rho)
         *   =\bigl(J_r(\phi)\delta\phi,\ J_r(\phi)\delta\rho+R^{\mathsf T}D(\phi,\rho)\delta\phi\bigr),
         * @f]
         * where @f$D(\phi,\rho)\delta\phi@f$ is the derivative of @f$\phi\mapsto J_l(\phi)\rho@f$
         * in direction @f$\delta\phi@f$. With @f$J_l(\phi)\rho=\rho+b\,\phi\times\rho
         * +c\,\phi\times(\phi\times\rho)@f$ (`SO3::exp_coefficients`),
         * @f[
         *   D\delta\phi=b\,\delta\phi\times\rho+c\,\bigl(\delta\phi\times(\phi\times\rho)
         *   +\phi\times(\delta\phi\times\rho)\bigr)+2(\phi^{\mathsf T}\delta\phi)\bigl(b'\,\phi\times\rho
         *   +c'\,\phi\times(\phi\times\rho)\bigr),
         * @f]
         * @f$b'@f$, @f$c'@f$ their derivatives with respect to @f$\theta^2@f$
         * (`SO3::exp_jacobian_terms`). Every term is finite at every angle, including
         * @f$\theta=2k\pi@f$, where @f$J_l@f$ is singular.
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD static Twist6<T> exp_right_jacobian_action(
            const Twist6<T>& tangent, const Twist6<T>& direction)
        {
            const Vec3<T>& phi = tangent.angular;
            const Vec3<T>& rho = tangent.linear;
            const T theta2 = phi.squared_norm();
            const auto coefficients = SO3<T>::template exp_coefficients<true>(theta2);
            const auto terms = SO3<T>::exp_jacobian_terms(theta2, coefficients);
            const T a = coefficients.a;
            const T b = coefficients.b;
            const T c = coefficients.c;

            const Vec3<T>& dphi = direction.angular;
            const Vec3<T>& drho = direction.linear;
            const Vec3<T> phi_x_rho = phi.cross(rho);
            const Vec3<T> derivative = dphi.cross(rho) * b
                + (dphi.cross(phi_x_rho) + phi.cross(dphi.cross(rho))) * terms.c
                + (phi_x_rho * terms.b_dot + phi.cross(phi_x_rho) * terms.c_dot)
                    * (T(2) * phi.dot(dphi));

            // J_r = I - b K + c K^2 and R^T = I - a K + b K^2 applied to vectors.
            return { quadratic_skew_action(phi, -b, c, dphi),
                quadratic_skew_action(phi, -b, c, drho)
                    + quadratic_skew_action(phi, -a, b, derivative) };
        }

        // clang-format off
        /**
         * @brief Transpose action of the exponential's right Jacobian, @f$J_r^{\SE}(\xi)^{\mathsf T}\bar y@f$.
         * @see exp_right_jacobian_action
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD static Twist6<T> exp_right_jacobian_transpose_action(
            const Twist6<T>& tangent, const Twist6<T>& cotangent)
        {
            const Vec3<T>& phi = tangent.angular;
            const Vec3<T>& rho = tangent.linear;
            const T theta2 = phi.squared_norm();
            const auto coefficients = SO3<T>::template exp_coefficients<true>(theta2);
            const auto terms = SO3<T>::exp_jacobian_terms(theta2, coefficients);
            const T a = coefficients.a;
            const T b = coefficients.b;
            const T c = coefficients.c;

            const Vec3<T>& dphi_bar = cotangent.angular;
            const Vec3<T>& drho_bar = cotangent.linear;
            // (R^T D)^T drho_bar = D^T u with u = R drho_bar, term by term; R = I + a K + b K^2
            // and J_l = I + b K + c K^2 applied to vectors.
            const Vec3<T> u = quadratic_skew_action(phi, a, b, drho_bar);
            const Vec3<T> phi_x_rho = phi.cross(rho);
            const Vec3<T> gradient = rho.cross(u) * b
                + (phi_x_rho.cross(u) + rho.cross(u.cross(phi))) * terms.c
                + phi
                    * (T(2)
                        * (terms.b_dot * phi_x_rho.dot(u)
                            + terms.c_dot * phi.cross(phi_x_rho).dot(u)));

            return { quadratic_skew_action(phi, b, c, dphi_bar) + gradient,
                quadratic_skew_action(phi, b, c, drho_bar) };
        }

        // clang-format off
        /**
         * @brief Dense blocks of this pose's logarithm's right Jacobian @f$J_r^{\log}(M)@f$.
         *
         * @math In angular-first @f$(\phi,\rho)@f$ order,
         * @f[
         *   J_r^{\log}(M)
         *   =\begin{bmatrix}J_{\log}(w)&0\\Q(w,p)\,J_{\log}(w)&J_{\log}(w)\end{bmatrix},
         * @f]
         * where `diagonal` is @f$J_{\log}(w)=J_r(w)^{-1}@f$ and `coupling` is
         * @f$Q(w,p)\,J_{\log}(w)@f$. Computes @f$w=\log R@f$ and the @f$\mathrm{SO}(3)@f$
         * inverse-Jacobian coefficients once.
         * @see log_right_jacobian_action
         */
        // clang-format on
        ARTICULUS_HD void log_right_jacobian(Mat3<T>& diagonal, Mat3<T>& coupling) const
        {
            const Vec3<T> w = rotation.log();
            const T theta2 = w.squared_norm();
            diagonal = SO3<T>::right_jacobian_inverse(w);
            const T beta = SO3<T>::inverse_jacobian_coefficients(theta2).beta;
            const T beta_dot = SO3<T>::right_jacobian_beta_dot_over_theta(theta2);
            for (int column = 0; column < 3; ++column) {
                const Vec3<T> jcol { diagonal(0, column), diagonal(1, column),
                    diagonal(2, column) };
                const Vec3<T> c
                    = jacobian_correction_action(w, translation, beta, beta_dot, theta2, jcol);
                coupling(0, column) = c.x;
                coupling(1, column) = c.y;
                coupling(2, column) = c.z;
            }
        }

        // clang-format off
        /**
         * @brief Dense @f$6\times6@f$ row-major right Jacobian of this pose's logarithm,
         * `output[row * 6 + column]` in angular-first @f$(\phi,\rho)@f$ order.
         * @see log_right_jacobian(Mat3<T>&, Mat3<T>&) const
         */
        // clang-format on
        ARTICULUS_HD void log_right_jacobian(T* output) const
        {
            Mat3<T> diagonal;
            Mat3<T> coupling;
            log_right_jacobian(diagonal, coupling);
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    const T entry = diagonal(row, column);
                    output[row * 6 + column] = entry;
                    output[row * 6 + (column + 3)] = T(0);
                    output[(row + 3) * 6 + column] = coupling(row, column);
                    output[(row + 3) * 6 + (column + 3)] = entry;
                }
            }
        }

        // clang-format off
        /**
         * @brief Matrix-free action of this pose's own logarithm's right Jacobian,
         * @f$J_r^{\log}(M)\delta m@f$, where @f$M=@f$ `*this` and @f$\delta m@f$ is @f$M@f$'s own
         * body tangent.
         *
         * @f$\mathrm{Log}(M\,\mathrm{Exp}(\delta m))\approx\mathrm{Log}(M)+J_r^{\log}(M)\delta m@f$;
         * equivalently @f$J_r^{\log}(M)=\bigl[J_r^{\SE}(\mathrm{Log}(M))\bigr]^{-1}@f$. With
         * @f$w=@f$ this rotation's logarithm and @f$p=@f$ this translation:
         * @f[
         *   J_r^{\log}(M)(\delta\phi,\delta\rho)
         *   =\bigl(J_r(w)^{-1}\delta\phi,\ J_r(w)^{-1}\delta\rho+Q(w,p)[J_r(w)^{-1}\delta\phi]\bigr).
         * @f]
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD Twist6<T> log_right_jacobian_action(const Twist6<T>& direction) const
        {
            const Vec3<T> w = rotation.log();
            const T theta2 = w.squared_norm();
            const Mat3<T> jlog = SO3<T>::right_jacobian_inverse(w);
            const T beta = SO3<T>::inverse_jacobian_coefficients(theta2).beta;
            const T beta_dot = SO3<T>::right_jacobian_beta_dot_over_theta(theta2);

            const Vec3<T> angular_out = jlog * direction.angular;
            const Vec3<T> correction
                = jacobian_correction_action(w, translation, beta, beta_dot, theta2, angular_out);

            return { angular_out, jlog * direction.linear + correction };
        }

        // clang-format off
        /**
         * @brief Transpose action of this pose's own logarithm's right Jacobian.
         * @see log_right_jacobian_action
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD Twist6<T> log_right_jacobian_transpose_action(const Twist6<T>& cotangent) const
        {
            const Vec3<T> w = rotation.log();
            const T theta2 = w.squared_norm();
            // right_jacobian_inverse(w)^T == left_jacobian_inverse(w).
            const Mat3<T> jlog_transpose = SO3<T>::left_jacobian_inverse(w);
            const T beta = SO3<T>::inverse_jacobian_coefficients(theta2).beta;
            const T beta_dot = SO3<T>::right_jacobian_beta_dot_over_theta(theta2);

            const Vec3<T>& dphi_bar = cotangent.angular;
            const Vec3<T>& drho_bar = cotangent.linear;
            const Vec3<T> correction = jacobian_correction_transpose_action(
                w, translation, beta, beta_dot, theta2, drho_bar);

            return { jlog_transpose * (dphi_bar + correction), jlog_transpose * drho_bar };
        }

        // clang-format off
        /**
         * @brief JVP of @f$C=AB@f$ with respect to both arguments' own body tangents,
         * @f$\delta c=\mathrm{Ad}_{B^{-1}}\delta a+\delta b@f$. Depends only on @f$B@f$.
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD static Twist6<T> compose_jvp(
            const SE3& b, const Twist6<T>& delta_a, const Twist6<T>& delta_b)
        {
            const Twist6<T> ad = b.inverse().adjoint(delta_a);
            return { ad.angular + delta_b.angular, ad.linear + delta_b.linear };
        }

        // clang-format off
        /**
         * @brief VJP of @f$C=AB@f$: @f$(\bar a,\bar b)=(\mathrm{Ad}_{B^{-1}}^{\mathsf T}\bar c,\ \bar c)@f$.
         * @see compose_jvp
         */
        // clang-format on
        ARTICULUS_HD static std::pair<Twist6<T>, Twist6<T>> compose_vjp(
            const SE3& b, const Twist6<T>& cotangent)
        {
            return { b.inverse().adjoint_transpose(cotangent), cotangent };
        }

        // clang-format off
        /**
         * @brief JVP of @f$Y=T^{-1}@f$: @f$\delta y=-\mathrm{Ad}_T\delta\tau@f$.
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD Twist6<T> inverse_jvp(const Twist6<T>& delta_tau) const
        {
            const Twist6<T> ad = adjoint(delta_tau);
            return { -ad.angular, -ad.linear };
        }

        // clang-format off
        /** @brief VJP of @f$Y=T^{-1}@f$: @f$\bar\tau=-\mathrm{Ad}_T^{\mathsf T}\bar y@f$. */
        // clang-format on
        ARTICULUS_HD Twist6<T> inverse_vjp(const Twist6<T>& y_bar) const
        {
            const Twist6<T> ad = adjoint_transpose(y_bar);
            return { -ad.angular, -ad.linear };
        }

        // clang-format off
        /**
         * @brief JVP of the point action @f$y=Tp@f$: @f$\delta y=R(\delta p+\delta v+\delta\omega\times p)@f$,
         * with @f$\delta\tau=(\delta\omega,\delta v)@f$ (this file's angular-first order).
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD Vec3<T> act_jvp(
            const Vec3<T>& point, const Twist6<T>& delta_tau, const Vec3<T>& delta_point) const
        {
            return rotation.act(delta_point + delta_tau.linear + delta_tau.angular.cross(point));
        }

        // clang-format off
        /**
         * @brief VJP of the point action: with @f$h=R^{\mathsf T}\bar y@f$,
         * @f$\bar v=h@f$, @f$\bar\omega=p\times h@f$, @f$\bar p=h@f$.
         * @see act_jvp
         */
        // clang-format on
        ARTICULUS_HD std::pair<Twist6<T>, Vec3<T>> act_vjp(
            const Vec3<T>& point, const Vec3<T>& y_bar) const
        {
            const Vec3<T> h = rotation.inverse().act(y_bar);
            return { Twist6<T> { point.cross(h), h }, h };
        }

        // clang-format off
        /**
         * @brief Logarithmic residual between two poses, @f$\log(P,Q)=\mathrm{Log}(Q^{-1}P)@f$
         * (an overload of `log()` above: `log(p)` is the plain logarithm, `log(p, q)` the
         * relative one -- `log(p) == log(p, identity)`).
         * @guide{math,Section "Derivation of the SE(3) exponential and its Jacobians"}
         */
        // clang-format on
        ARTICULUS_HD static Twist6<T> log(const SE3& p, const SE3& q)
        {
            return (q.inverse() * p).log();
        }

        // clang-format off
        /**
         * @brief JVP of the two-pose `log`: with @f$E=Q^{-1}P@f$ and
         * @f$\delta e=\delta p-\mathrm{Ad}_{E^{-1}}\delta q@f$, @f$\delta r=J_r^{\log}(E)\delta e@f$.
         * @see log_right_jacobian_action
         */
        // clang-format on
        ARTICULUS_HD static Twist6<T> log_jvp(
            const SE3& p, const SE3& q, const Twist6<T>& delta_p, const Twist6<T>& delta_q)
        {
            const SE3 e = q.inverse() * p;
            const Twist6<T> ad = e.inverse().adjoint(delta_q);
            const Twist6<T> delta_e { delta_p.angular - ad.angular, delta_p.linear - ad.linear };
            return e.log_right_jacobian_action(delta_e);
        }

        // clang-format off
        /**
         * @brief VJP of the two-pose `log`: with @f$E=Q^{-1}P@f$ and
         * @f$\bar e=J_r^{\log}(E)^{\mathsf T}\bar r@f$, @f$\bar p=\bar e@f$,
         * @f$\bar q=-\mathrm{Ad}_{E^{-1}}^{\mathsf T}\bar e@f$.
         * @see log_right_jacobian_transpose_action
         */
        // clang-format on
        ARTICULUS_HD static std::pair<Twist6<T>, Twist6<T>> log_vjp(
            const SE3& p, const SE3& q, const Twist6<T>& r_bar)
        {
            const SE3 e = q.inverse() * p;
            const Twist6<T> e_bar = e.log_right_jacobian_transpose_action(r_bar);
            const Twist6<T> ad = e.inverse().adjoint_transpose(e_bar);
            return { e_bar, { -ad.angular, -ad.linear } };
        }

        // clang-format off
        /**
         * @brief The 6D-rotation-plus-translation decoder: @f$z=(a,b,t)\in\R^9@f$ to a pose,
         * @f$R=[r_1\ r_2\ r_3]@f$ with @f$r_1=a/\|a\|@f$, @f$r_2=c/\|c\|@f$,
         * @f$c=b-(r_1^{\mathsf T} b)r_1@f$, @f$r_3=r_1\times r_2@f$, and translation @f$t@f$ directly.
         * Ill-conditioned when @f$a\approx0@f$ or @f$a,b@f$ are nearly collinear (then
         * @f$c\approx0@f$); where the rotation is undefined (`SO3::gram_schmidt_degenerate`:
         * @f$a=0@f$, or @f$c@f$ only rounding error) the pose and the derivatives are NaN.
         * @guide{math,Section "Differentiating geometric operations"}
         */
        // clang-format on
        ARTICULUS_HD static SE3 from_gram_schmidt(const GramSchmidtTangent<T>& z)
        {
            const Vec3<T> r1 = z.a.normalized();
            const Vec3<T> c = z.b - r1 * r1.dot(z.b);
            if (SO3<T>::gram_schmidt_degenerate(z.a, z.b, c)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { SO3<T>(Mat3<T> { nan, nan, nan, nan, nan, nan, nan, nan, nan }),
                    { nan, nan, nan } };
            }
            const Vec3<T> r2 = c.normalized();
            const Vec3<T> r3 = r1.cross(r2);
            return { SO3<T>(Mat3<T> { r1.x, r2.x, r3.x, r1.y, r2.y, r3.y, r1.z, r2.z, r3.z }),
                z.t };
        }

        // clang-format off
        /**
         * @brief JVP of `from_gram_schmidt`: the body tangent @f$\delta\tau=(\delta\omega,\delta v)@f$
         * for a perturbation @f$\delta z=(\delta a,\delta b,\delta t)@f$, matrix-free (no dense
         * Jacobian, no cross-product matrix).
         *
         * @math With @f$P_1=I-r_1r_1^{\mathsf T}@f$, @f$P_2=I-r_2r_2^{\mathsf T}@f$:
         * @f$\delta r_1=P_1\delta a/\|a\|@f$,
         * @f$\delta c=P_1\delta b-(r_1^{\mathsf T} b)\delta r_1-(b^{\mathsf T}\delta r_1)r_1@f$,
         * @f$\delta r_2=P_2\delta c/\|c\|@f$, @f$\delta r_3=\delta r_1\times r_2+r_1\times\delta r_2@f$;
         * @f$\delta\omega=(r_3^{\mathsf T}\delta r_2,\ r_1^{\mathsf T}\delta r_3,\ r_2^{\mathsf T}\delta r_1)@f$
         * (the three components of @f$\mathrm{vee}(R^{\mathsf T}\delta R)@f$) and
         * @f$\delta v=R^{\mathsf T}\delta t@f$.
         * @guide{math,Section "Differentiating geometric operations"}
         */
        // clang-format on
        ARTICULUS_HD static Twist6<T> from_gram_schmidt_jvp(
            const GramSchmidtTangent<T>& z, const GramSchmidtTangent<T>& dz)
        {
            const T a_norm = z.a.norm();
            const Vec3<T> r1 = z.a / a_norm;
            const Vec3<T> c = z.b - r1 * r1.dot(z.b);
            if (SO3<T>::gram_schmidt_degenerate(z.a, z.b, c)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { { nan, nan, nan }, { nan, nan, nan } };
            }
            const T c_norm = c.norm();
            const Vec3<T> r2 = c / c_norm;
            const Vec3<T> r3 = r1.cross(r2);

            const Vec3<T> delta_r1 = (dz.a - r1 * r1.dot(dz.a)) / a_norm;
            const Vec3<T> delta_c
                = (dz.b - r1 * r1.dot(dz.b)) - delta_r1 * r1.dot(z.b) - r1 * z.b.dot(delta_r1);
            const Vec3<T> delta_r2 = (delta_c - r2 * r2.dot(delta_c)) / c_norm;
            const Vec3<T> delta_r3 = delta_r1.cross(r2) + r1.cross(delta_r2);

            return {
                { r3.dot(delta_r2), r1.dot(delta_r3), r2.dot(delta_r1) },
                { r1.dot(dz.t), r2.dot(dz.t), r3.dot(dz.t) },
            };
        }

        // clang-format off
        /**
         * @brief VJP of `from_gram_schmidt`: @f$\bar z=(\bar a,\bar b,\bar t)@f$ for a cotangent
         * @f$\bar\tau=(\bar\omega,\bar v)@f$ on the decoded pose, obtained by reversing the same
         * normalizations, projection and cross products as the JVP.
         * @see from_gram_schmidt_jvp
         */
        // clang-format on
        ARTICULUS_HD static GramSchmidtTangent<T> from_gram_schmidt_vjp(
            const GramSchmidtTangent<T>& z, const Twist6<T>& tau_bar)
        {
            const T a_norm = z.a.norm();
            const Vec3<T> r1 = z.a / a_norm;
            const Vec3<T> c = z.b - r1 * r1.dot(z.b);
            if (SO3<T>::gram_schmidt_degenerate(z.a, z.b, c)) {
                const T nan = std::numeric_limits<T>::quiet_NaN();
                return { { nan, nan, nan }, { nan, nan, nan }, { nan, nan, nan } };
            }
            const T c_norm = c.norm();
            const Vec3<T> r2 = c / c_norm;
            const Vec3<T> r3 = r1.cross(r2);

            const Vec3<T>& omega_bar = tau_bar.angular;
            const Vec3<T>& v_bar = tau_bar.linear;

            const Vec3<T> t_bar = r1 * v_bar.x + r2 * v_bar.y + r3 * v_bar.z;

            // Reverse vee(R^T dR) and delta_r3 = delta_r1 x r2 + r1 x delta_r2: delta_r2_bar gets
            // no extra term from delta_r3_bar, since -r1 x delta_r3_bar = -r1 x (omega_bar.y r1)
            // is exactly zero.
            const Vec3<T> delta_r2_bar = r3 * omega_bar.x;
            const Vec3<T> delta_r3_bar = r1 * omega_bar.y;
            Vec3<T> delta_r1_bar = r2 * omega_bar.z + r2.cross(delta_r3_bar);

            // Reverse delta_r2 = P2 delta_c / |c| (P2 symmetric; r2.r3 == 0, so the projection
            // term in delta_c_bar vanishes exactly).
            const Vec3<T> delta_c_bar = delta_r2_bar / c_norm;

            // Reverse delta_c = P1 delta_b - (r1.b) delta_r1 - (b.delta_r1) r1.
            const Vec3<T> b_bar = delta_c_bar - r1 * r1.dot(delta_c_bar);
            delta_r1_bar += -delta_c_bar * r1.dot(z.b) - z.b * r1.dot(delta_c_bar);

            // Reverse delta_r1 = P1 delta_a / |a|.
            const Vec3<T> a_bar = (delta_r1_bar - r1 * r1.dot(delta_r1_bar)) / a_norm;

            return { a_bar, b_bar, t_bar };
        }
    };

} // namespace articulus
