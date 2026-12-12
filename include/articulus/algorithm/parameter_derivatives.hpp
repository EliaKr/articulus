#pragma once

// clang-format off
/**
 * @file parameter_derivatives.hpp
 * @brief Parameter tangent/cotangent bundles and local barycentric/placement conversion helpers
 * for analytical differentiation with respect to inertial parameters, body placements, gravity,
 * and joint dynamics (armature, damping, friction).
 */
// clang-format on

#include <articulus/config.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/math/detail/functions.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/force.hpp>
#include <articulus/spatial/inertia.hpp>
#include <articulus/spatial/motion.hpp>
#include <articulus/spatial/transform.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace articulus
{

    // clang-format off
    /**
     * @brief Nullable-pointer bundle of forward-mode (JVP) tangents with respect to model
     * parameters.
     *
     * Every pointer defaults to `nullptr`; omitted fields incur zero computation and zero memory
     * traffic.
     *
     * Conventions:
     * - Physical inertias: `mass` (`nb`), `com` (`3 * nb`), `inertia_com` (`6 * nb`, upper triangle
     *   in `[xx, xy, xz, yy, yz, zz]` order, matching `CompactInertia`).
     * - Standard barycentric inertias (`inertial_params`, `10 * nb`):
     *   `[m, hx, hy, hz, Ixx^o, Ixy^o, Iyy^o, Ixz^o, Iyz^o, Izz^o]` with @f$h = m c@f$ and
     *   @f$I_o = I_C - m [c]_\times^2@f$ (matches Pinocchio's `computeJointTorqueRegressor`).
     *   Mutually exclusive with physical inertia pointers on tangents.
     * - Body placements (`Xtree`, child-to-parent at zero): `placements` (`6 * nb`) is a
     *   right-trivialized SE(3) twist @f$\delta\eta_i = (\delta\phi_i, \delta\rho_i)@f$ in
     *   angular-first order; `translations` (`3 * nb`) is a pure parent-frame 3D link-offset
     *   tangent @f$\delta p_i^0@f$.
     * - Global/joint parameters: `gravity` (`3`), `armature` (`nv`), `damping` (`nv`),
     *   `friction` (`nv`).
     */
    // clang-format on
    template <class T> struct ParameterTangents
    {
        const T* mass { };
        const T* com { };
        const T* inertia_com { };
        const T* inertial_params { };
        const T* placements { };
        const T* translations { };
        const T* gravity { };
        const T* armature { };
        const T* damping { };
        const T* friction { };

        ARTICULUS_HD bool has_physical_inertia() const
        {
            return mass != nullptr || com != nullptr || inertia_com != nullptr;
        }

        ARTICULUS_HD bool has_inertia() const
        {
            return has_physical_inertia() || inertial_params != nullptr;
        }

        ARTICULUS_HD bool has_placement() const
        {
            return placements != nullptr || translations != nullptr;
        }

        ARTICULUS_HD bool has_joint_dynamics() const
        {
            return armature != nullptr || damping != nullptr || friction != nullptr;
        }

        ARTICULUS_HD bool empty() const
        {
            return !has_inertia() && !has_placement() && gravity == nullptr
                && !has_joint_dynamics();
        }

        // Slice to row `row` (e.g. a tangent direction or a robot) with robot-major strides.
        ARTICULUS_HD ParameterTangents at(int row, int bodies, int nv) const
        {
            const std::size_t r = static_cast<std::size_t>(row);
            const std::size_t nb = static_cast<std::size_t>(bodies);
            const std::size_t n = static_cast<std::size_t>(nv);
            return {
                mass != nullptr ? mass + r * nb : nullptr,
                com != nullptr ? com + r * nb * 3 : nullptr,
                inertia_com != nullptr ? inertia_com + r * nb * 6 : nullptr,
                inertial_params != nullptr ? inertial_params + r * nb * 10 : nullptr,
                placements != nullptr ? placements + r * nb * 6 : nullptr,
                translations != nullptr ? translations + r * nb * 3 : nullptr,
                gravity != nullptr ? gravity + r * 3 : nullptr,
                armature != nullptr ? armature + r * n : nullptr,
                damping != nullptr ? damping + r * n : nullptr,
                friction != nullptr ? friction + r * n : nullptr,
            };
        }
    };

    // clang-format off
    /**
     * @brief Nullable-pointer bundle of reverse-mode (VJP) cotangent outputs with respect to model
     * parameters.
     *
     * Every pointer defaults to `nullptr`; omitted fields incur zero computation and zero memory
     * traffic. Non-null outputs are zero-initialized by the public VJP entry points before
     * accumulating. See `ParameterTangents` for exact layouts and conventions.
     */
    // clang-format on
    template <class T> struct ParameterCotangents
    {
        T* mass { };
        T* com { };
        T* inertia_com { };
        T* inertial_params { };
        T* placements { };
        T* translations { };
        T* gravity { };
        T* armature { };
        T* damping { };
        T* friction { };

        ARTICULUS_HD bool has_physical_inertia() const
        {
            return mass != nullptr || com != nullptr || inertia_com != nullptr;
        }

        ARTICULUS_HD bool has_inertia() const
        {
            return has_physical_inertia() || inertial_params != nullptr;
        }

        ARTICULUS_HD bool has_placement() const
        {
            return placements != nullptr || translations != nullptr;
        }

        ARTICULUS_HD bool has_joint_dynamics() const
        {
            return armature != nullptr || damping != nullptr || friction != nullptr;
        }

        ARTICULUS_HD bool empty() const
        {
            return !has_inertia() && !has_placement() && gravity == nullptr
                && !has_joint_dynamics();
        }

        ARTICULUS_HD ParameterCotangents at(int row, int bodies, int nv) const
        {
            const std::size_t r = static_cast<std::size_t>(row);
            const std::size_t nb = static_cast<std::size_t>(bodies);
            const std::size_t n = static_cast<std::size_t>(nv);
            return {
                mass != nullptr ? mass + r * nb : nullptr,
                com != nullptr ? com + r * nb * 3 : nullptr,
                inertia_com != nullptr ? inertia_com + r * nb * 6 : nullptr,
                inertial_params != nullptr ? inertial_params + r * nb * 10 : nullptr,
                placements != nullptr ? placements + r * nb * 6 : nullptr,
                translations != nullptr ? translations + r * nb * 3 : nullptr,
                gravity != nullptr ? gravity + r * 3 : nullptr,
                armature != nullptr ? armature + r * n : nullptr,
                damping != nullptr ? damping + r * n : nullptr,
                friction != nullptr ? friction + r * n : nullptr,
            };
        }
    };

    // Convert a SpatialInertia<T> into the 10-element standard barycentric vector
    // pi = [m, hx, hy, hz, Ixx^o, Ixy^o, Iyy^o, Ixz^o, Iyz^o, Izz^o].
    template <class T>
    ARTICULUS_HD inline void inertial_parameters_from_spatial(
        const SpatialInertia<T>& inertia, T out[10])
    {
        const T m = inertia.mass;
        const T cx = inertia.center.x;
        const T cy = inertia.center.y;
        const T cz = inertia.center.z;
        out[0] = m;
        out[1] = m * cx;
        out[2] = m * cy;
        out[3] = m * cz;
        out[4] = inertia.inertia_com.v[0] + m * (cy * cy + cz * cz);
        out[5] = inertia.inertia_com.v[1] - m * cx * cy;
        out[6] = inertia.inertia_com.v[4] + m * (cx * cx + cz * cz);
        out[7] = inertia.inertia_com.v[2] - m * cx * cz;
        out[8] = inertia.inertia_com.v[5] - m * cy * cz;
        out[9] = inertia.inertia_com.v[8] + m * (cx * cx + cy * cy);
    }

    // Reconstruct a SpatialInertia<T> from the 10-element standard barycentric vector
    // pi = [m, hx, hy, hz, Ixx^o, Ixy^o, Iyy^o, Ixz^o, Iyz^o, Izz^o].
    template <class T>
    ARTICULUS_HD inline SpatialInertia<T> spatial_from_inertial_parameters(const T pi[10])
    {
        const T m = pi[0];
        Vec3<T> c { };
        if constexpr (std::is_arithmetic_v<T>) {
            if (m != T(0)) {
                c = { pi[1] / m, pi[2] / m, pi[3] / m };
            }
        } else {
            const auto zero = m == T(0);
            const T safe_m = select(zero, T(1), m);
            const T inv_m = select(zero, T(0), T(1) / safe_m);
            c = { pi[1] * inv_m, pi[2] * inv_m, pi[3] * inv_m };
        }
        const T cx = c.x;
        const T cy = c.y;
        const T cz = c.z;
        const T xx = pi[4] - m * (cy * cy + cz * cz);
        const T xy = pi[5] + m * cx * cy;
        const T yy = pi[6] - m * (cx * cx + cz * cz);
        const T xz = pi[7] + m * cx * cz;
        const T yz = pi[8] + m * cy * cz;
        const T zz = pi[9] - m * (cx * cx + cy * cy);
        return SpatialInertia<T>::from_com(m, c, Mat3<T> { xx, xy, xz, xy, yy, yz, xz, yz, zz });
    }

    // -------------------------------------------------------------------------
    // Physically-consistent Log-Cholesky SPD pseudo-inertia parameterization
    // (Rucker & Wensing 2022; Martinez, Griffin & Mastalli 2024).
    //
    // Unconstrained theta[10] = [log L00, log L11, log L22, log L33,
    //                            L10, L20, L21, L30, L31, L32]
    // maps bijectively onto 4x4 SPD pseudo-inertias J = L L^T in S++^4, where
    //   J = [[Sigma, h], [h^T, m]],  I_o = tr(Sigma) I_3 - Sigma,
    // and linearly onto standard barycentric parameters
    //   pi[10] = [m, hx, hy, hz, Ixx^o, Ixy^o, Iyy^o, Ixz^o, Iyz^o, Izz^o].
    // -------------------------------------------------------------------------

    template <class T>
    ARTICULUS_HD inline void log_cholesky_to_inertial_params(const T theta[10], T pi[10])
    {
        const T d0 = std::exp(theta[0]);
        const T d1 = std::exp(theta[1]);
        const T d2 = std::exp(theta[2]);
        const T d3 = std::exp(theta[3]);
        const T l10 = theta[4];
        const T l20 = theta[5];
        const T l21 = theta[6];
        const T l30 = theta[7];
        const T l31 = theta[8];
        const T l32 = theta[9];

        // J = L * L^T (symmetric 4x4)
        const T j00 = d0 * d0;
        const T j10 = l10 * d0;
        const T j11 = l10 * l10 + d1 * d1;
        const T j20 = l20 * d0;
        const T j21 = l20 * l10 + l21 * d1;
        const T j22 = l20 * l20 + l21 * l21 + d2 * d2;
        const T j30 = l30 * d0;
        const T j31 = l30 * l10 + l31 * d1;
        const T j32 = l30 * l20 + l31 * l21 + l32 * d2;
        const T j33 = l30 * l30 + l31 * l31 + l32 * l32 + d3 * d3;

        pi[0] = j33; // m
        pi[1] = j30; // hx
        pi[2] = j31; // hy
        pi[3] = j32; // hz
        pi[4] = j11 + j22; // Ixx^o = Sigma_yy + Sigma_zz
        pi[5] = -j10; // Ixy^o = -Sigma_xy
        pi[6] = j00 + j22; // Iyy^o = Sigma_xx + Sigma_zz
        pi[7] = -j20; // Ixz^o = -Sigma_xz
        pi[8] = -j21; // Iyz^o = -Sigma_yz
        pi[9] = j00 + j11; // Izz^o = Sigma_xx + Sigma_yy
    }

    // Inverse map pi[10] -> theta[10]. Returns false if the 4x4 pseudo-inertia J(pi) is not
    // strictly positive definite.
    template <class T>
    ARTICULUS_HD inline bool inertial_params_to_log_cholesky(const T pi[10], T theta[10])
    {
        const T half = T(0.5);
        const T j00 = half * (-pi[4] + pi[6] + pi[9]);
        const T j11 = half * (pi[4] - pi[6] + pi[9]);
        const T j22 = half * (pi[4] + pi[6] - pi[9]);
        const T j10 = -pi[5];
        const T j20 = -pi[7];
        const T j21 = -pi[8];
        const T j30 = pi[1];
        const T j31 = pi[2];
        const T j32 = pi[3];
        const T j33 = pi[0];

        if (!(j00 > T(0))) {
            return false;
        }
        const T d0 = math::sqrt(j00);
        const T l10 = j10 / d0;
        const T s11 = j11 - l10 * l10;
        if (!(s11 > T(0))) {
            return false;
        }
        const T d1 = math::sqrt(s11);
        const T l20 = j20 / d0;
        const T l21 = (j21 - l20 * l10) / d1;
        const T s22 = j22 - l20 * l20 - l21 * l21;
        if (!(s22 > T(0))) {
            return false;
        }
        const T d2 = math::sqrt(s22);
        const T l30 = j30 / d0;
        const T l31 = (j31 - l30 * l10) / d1;
        const T l32 = (j32 - l30 * l20 - l31 * l21) / d2;
        const T s33 = j33 - l30 * l30 - l31 * l31 - l32 * l32;
        if (!(s33 > T(0))) {
            return false;
        }
        const T d3 = math::sqrt(s33);

        theta[0] = std::log(d0);
        theta[1] = std::log(d1);
        theta[2] = std::log(d2);
        theta[3] = std::log(d3);
        theta[4] = l10;
        theta[5] = l20;
        theta[6] = l21;
        theta[7] = l30;
        theta[8] = l31;
        theta[9] = l32;
        return true;
    }

    // Forward-mode JVP of log_cholesky_to_inertial_params: (theta, d_theta) -> (pi, d_pi).
    template <class T>
    ARTICULUS_HD inline void log_cholesky_to_inertial_params_jvp(
        const T theta[10], const T d_theta[10], T pi[10], T d_pi[10])
    {
        const T d0 = std::exp(theta[0]);
        const T d1 = std::exp(theta[1]);
        const T d2 = std::exp(theta[2]);
        const T d3 = std::exp(theta[3]);
        const T l10 = theta[4];
        const T l20 = theta[5];
        const T l21 = theta[6];
        const T l30 = theta[7];
        const T l31 = theta[8];
        const T l32 = theta[9];

        const T dd0 = d0 * d_theta[0];
        const T dd1 = d1 * d_theta[1];
        const T dd2 = d2 * d_theta[2];
        const T dd3 = d3 * d_theta[3];
        const T dl10 = d_theta[4];
        const T dl20 = d_theta[5];
        const T dl21 = d_theta[6];
        const T dl30 = d_theta[7];
        const T dl31 = d_theta[8];
        const T dl32 = d_theta[9];

        const T j00 = d0 * d0;
        const T j10 = l10 * d0;
        const T j11 = l10 * l10 + d1 * d1;
        const T j20 = l20 * d0;
        const T j21 = l20 * l10 + l21 * d1;
        const T j22 = l20 * l20 + l21 * l21 + d2 * d2;
        const T j30 = l30 * d0;
        const T j31 = l30 * l10 + l31 * d1;
        const T j32 = l30 * l20 + l31 * l21 + l32 * d2;
        const T j33 = l30 * l30 + l31 * l31 + l32 * l32 + d3 * d3;

        pi[0] = j33;
        pi[1] = j30;
        pi[2] = j31;
        pi[3] = j32;
        pi[4] = j11 + j22;
        pi[5] = -j10;
        pi[6] = j00 + j22;
        pi[7] = -j20;
        pi[8] = -j21;
        pi[9] = j00 + j11;

        const T two = T(2);
        const T dj00 = two * d0 * dd0;
        const T dj10 = dl10 * d0 + l10 * dd0;
        const T dj11 = two * (l10 * dl10 + d1 * dd1);
        const T dj20 = dl20 * d0 + l20 * dd0;
        const T dj21 = dl20 * l10 + l20 * dl10 + dl21 * d1 + l21 * dd1;
        const T dj22 = two * (l20 * dl20 + l21 * dl21 + d2 * dd2);
        const T dj30 = dl30 * d0 + l30 * dd0;
        const T dj31 = dl30 * l10 + l30 * dl10 + dl31 * d1 + l31 * dd1;
        const T dj32 = dl30 * l20 + l30 * dl20 + dl31 * l21 + l31 * dl21 + dl32 * d2 + l32 * dd2;
        const T dj33 = two * (l30 * dl30 + l31 * dl31 + l32 * dl32 + d3 * dd3);

        d_pi[0] = dj33;
        d_pi[1] = dj30;
        d_pi[2] = dj31;
        d_pi[3] = dj32;
        d_pi[4] = dj11 + dj22;
        d_pi[5] = -dj10;
        d_pi[6] = dj00 + dj22;
        d_pi[7] = -dj20;
        d_pi[8] = -dj21;
        d_pi[9] = dj00 + dj11;
    }

    // Reverse-mode VJP of log_cholesky_to_inertial_params: (theta, pi_bar) -> theta_bar.
    template <class T>
    ARTICULUS_HD inline void log_cholesky_to_inertial_params_vjp(
        const T theta[10], const T pi_bar[10], T theta_bar[10])
    {
        const T d0 = std::exp(theta[0]);
        const T d1 = std::exp(theta[1]);
        const T d2 = std::exp(theta[2]);
        const T d3 = std::exp(theta[3]);
        const T l10 = theta[4];
        const T l20 = theta[5];
        const T l21 = theta[6];
        const T l30 = theta[7];
        const T l31 = theta[8];
        const T l32 = theta[9];

        // Symmetric 2 * J_bar (factor 2 absorbed from L_bar = 2 * J_bar * L)
        const T two = T(2);
        const T b00 = two * (pi_bar[6] + pi_bar[9]);
        const T b11 = two * (pi_bar[4] + pi_bar[9]);
        const T b22 = two * (pi_bar[4] + pi_bar[6]);
        const T b33 = two * pi_bar[0];
        const T b10 = -pi_bar[5];
        const T b20 = -pi_bar[7];
        const T b21 = -pi_bar[8];
        const T b30 = pi_bar[1];
        const T b31 = pi_bar[2];
        const T b32 = pi_bar[3];

        // L_bar = (2 * J_bar) * L (only lower triangle needed)
        const T L00_bar = b00 * d0 + b10 * l10 + b20 * l20 + b30 * l30;
        const T L10_bar = b10 * d0 + b11 * l10 + b21 * l20 + b31 * l30;
        const T L11_bar = b11 * d1 + b21 * l21 + b31 * l31;
        const T L20_bar = b20 * d0 + b21 * l10 + b22 * l20 + b32 * l30;
        const T L21_bar = b21 * d1 + b22 * l21 + b32 * l31;
        const T L22_bar = b22 * d2 + b32 * l32;
        const T L30_bar = b30 * d0 + b31 * l10 + b32 * l20 + b33 * l30;
        const T L31_bar = b31 * d1 + b32 * l21 + b33 * l31;
        const T L32_bar = b32 * d2 + b33 * l32;
        const T L33_bar = b33 * d3;

        theta_bar[0] = L00_bar * d0;
        theta_bar[1] = L11_bar * d1;
        theta_bar[2] = L22_bar * d2;
        theta_bar[3] = L33_bar * d3;
        theta_bar[4] = L10_bar;
        theta_bar[5] = L20_bar;
        theta_bar[6] = L21_bar;
        theta_bar[7] = L30_bar;
        theta_bar[8] = L31_bar;
        theta_bar[9] = L32_bar;
    }

    template <class T>
    ARTICULUS_HD inline SpatialInertia<T> log_cholesky_to_spatial(const T theta[10])
    {
        T pi[10];
        log_cholesky_to_inertial_params(theta, pi);
        return spatial_from_inertial_parameters(pi);
    }

    template <class T>
    ARTICULUS_HD inline bool spatial_to_log_cholesky(const SpatialInertia<T>& inertia, T theta[10])
    {
        T pi[10];
        inertial_parameters_from_spatial(inertia, pi);
        return inertial_params_to_log_cholesky(pi, theta);
    }

    // Forward differential of (m, c, I_C) -> pi (10-element standard barycentric vector).
    // d_inertia_com is upper triangle [xx, xy, xz, yy, yz, zz].
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void physical_to_standard_tangent(const V& mass,
        const Vec3<V>& center, const V& d_mass, const Vec3<V>& d_com, const V d_inertia_com[6],
        V d_pi[10])
    {
        const V cx = center.x;
        const V cy = center.y;
        const V cz = center.z;
        const V two = V(2);
        d_pi[0] = d_mass;
        d_pi[1] = d_mass * cx + mass * d_com.x;
        d_pi[2] = d_mass * cy + mass * d_com.y;
        d_pi[3] = d_mass * cz + mass * d_com.z;
        d_pi[4] = d_inertia_com[0] + d_mass * (cy * cy + cz * cz)
            + two * mass * (cy * d_com.y + cz * d_com.z);
        d_pi[5] = d_inertia_com[1] - d_mass * cx * cy - mass * (cy * d_com.x + cx * d_com.y);
        d_pi[6] = d_inertia_com[3] + d_mass * (cx * cx + cz * cz)
            + two * mass * (cx * d_com.x + cz * d_com.z);
        d_pi[7] = d_inertia_com[2] - d_mass * cx * cz - mass * (cz * d_com.x + cx * d_com.z);
        d_pi[8] = d_inertia_com[4] - d_mass * cy * cz - mass * (cz * d_com.y + cy * d_com.z);
        d_pi[9] = d_inertia_com[5] + d_mass * (cx * cx + cy * cy)
            + two * mass * (cx * d_com.x + cy * d_com.y);
    }

    // Reverse differential (exact adjoint of physical_to_standard_tangent):
    // standard cotangent pi_bar[10] -> physical cotangents (mass_bar, com_bar, inertia_com_bar[6]).
    // inertia_com_bar is upper triangle [xx, xy, xz, yy, yz, zz].
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void standard_to_physical_cotangent(const V& mass,
        const Vec3<V>& center, const V pi_bar[10], V& mass_bar, Vec3<V>& com_bar,
        V inertia_com_bar[6])
    {
        const V cx = center.x;
        const V cy = center.y;
        const V cz = center.z;
        const V two = V(2);
        const V ixx = pi_bar[4];
        const V ixy = pi_bar[5];
        const V iyy = pi_bar[6];
        const V ixz = pi_bar[7];
        const V iyz = pi_bar[8];
        const V izz = pi_bar[9];
        mass_bar = pi_bar[0] + cx * pi_bar[1] + cy * pi_bar[2] + cz * pi_bar[3]
            + (cy * cy + cz * cz) * ixx + (cx * cx + cz * cz) * iyy + (cx * cx + cy * cy) * izz
            - cx * cy * ixy - cx * cz * ixz - cy * cz * iyz;
        com_bar = {
            mass * (pi_bar[1] + two * cx * (iyy + izz) - cy * ixy - cz * ixz),
            mass * (pi_bar[2] + two * cy * (ixx + izz) - cx * ixy - cz * iyz),
            mass * (pi_bar[3] + two * cz * (ixx + iyy) - cx * ixz - cy * iyz),
        };
        inertia_com_bar[0] = ixx;
        inertia_com_bar[1] = ixy;
        inertia_com_bar[2] = ixz;
        inertia_com_bar[3] = iyy;
        inertia_com_bar[4] = iyz;
        inertia_com_bar[5] = izz;
    }

    // Apply the 6x10 body inertial regressor Y(v, a) to a standard parameter vector pi[10]:
    //   Y(v, a) * pi = I(pi) * a + v x* (I(pi) * v)
    // Returns SpatialForce (angular-first: torque, force).
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<V> body_regressor_mul(
        const SpatialMotion<V>& v, const SpatialMotion<V>& a, const V pi[10])
    {
        const Vec3<V>& w = v.angular;
        const Vec3<V>& alpha = a.angular;
        const Vec3<V> a_tilde = a.linear + w.cross(v.linear);
        const Vec3<V> h { pi[1], pi[2], pi[3] };
        const V m = pi[0];

        // I_o * alpha and I_o * w
        const Vec3<V> io_alpha {
            pi[4] * alpha.x + pi[5] * alpha.y + pi[7] * alpha.z,
            pi[5] * alpha.x + pi[6] * alpha.y + pi[8] * alpha.z,
            pi[7] * alpha.x + pi[8] * alpha.y + pi[9] * alpha.z,
        };
        const Vec3<V> io_w {
            pi[4] * w.x + pi[5] * w.y + pi[7] * w.z,
            pi[5] * w.x + pi[6] * w.y + pi[8] * w.z,
            pi[7] * w.x + pi[8] * w.y + pi[9] * w.z,
        };

        const Vec3<V> torque = h.cross(a_tilde) + io_alpha + w.cross(io_w);
        const Vec3<V> force = a_tilde * m + alpha.cross(h) + w.cross(w.cross(h));
        return { torque, force };
    }

    // Apply the transpose of the 6x10 body inertial regressor Y(v, a)^T to a wrench cotangent
    // f_bar (SpatialMotion: angular = torque_bar, linear = force_bar).
    // Writes 10 standard parameter cotangents into pi_bar[10].
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void body_regressor_transpose_mul(const SpatialMotion<V>& v,
        const SpatialMotion<V>& a, const SpatialMotion<V>& f_bar, V pi_bar[10])
    {
        const Vec3<V>& w = v.angular;
        const Vec3<V>& alpha = a.angular;
        const Vec3<V> a_tilde = a.linear + w.cross(v.linear);
        const Vec3<V>& n_bar = f_bar.angular;
        const Vec3<V>& lin_bar = f_bar.linear;

        pi_bar[0] = a_tilde.dot(lin_bar);

        const Vec3<V> h_bar
            = a_tilde.cross(n_bar) + lin_bar.cross(alpha) + w.cross(w.cross(lin_bar));
        pi_bar[1] = h_bar.x;
        pi_bar[2] = h_bar.y;
        pi_bar[3] = h_bar.z;

        const Vec3<V> q = n_bar.cross(w);
        pi_bar[4] = alpha.x * n_bar.x + w.x * q.x;
        pi_bar[5] = alpha.y * n_bar.x + alpha.x * n_bar.y + w.y * q.x + w.x * q.y;
        pi_bar[6] = alpha.y * n_bar.y + w.y * q.y;
        pi_bar[7] = alpha.z * n_bar.x + alpha.x * n_bar.z + w.z * q.x + w.x * q.z;
        pi_bar[8] = alpha.z * n_bar.y + alpha.y * n_bar.z + w.z * q.y + w.y * q.z;
        pi_bar[9] = alpha.z * n_bar.z + w.z * q.z;
    }

    // Fill the 6x10 body inertial regressor Y(v, a) in row-major order (rows 0..2 torque,
    // rows 3..5 force; columns match pi = [m, hx, hy, hz, Ixx^o, Ixy^o, Iyy^o, Ixz^o, Iyz^o,
    // Izz^o]).
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void body_regressor_matrix(
        const SpatialMotion<V>& v, const SpatialMotion<V>& a, V Y[60])
    {
        const Vec3<V>& w = v.angular;
        const Vec3<V>& al = a.angular;
        const Vec3<V> at = a.linear + w.cross(v.linear);
        const V z = V(0);

        const V wx = w.x, wy = w.y, wz = w.z;
        const V ax = al.x, ay = al.y, az = al.z;
        const V wx2 = wx * wx, wy2 = wy * wy, wz2 = wz * wz;
        const V wxy = wx * wy, wxz = wx * wz, wyz = wy * wz;

        // Row 0 (n_x): [0, 0, at_z, -at_y, ax, ay - wx*wz, -wy*wz, az + wx*wy, wy^2 - wz^2, wy*wz]
        Y[0] = z;
        Y[1] = z;
        Y[2] = at.z;
        Y[3] = -at.y;
        Y[4] = ax;
        Y[5] = ay - wxz;
        Y[6] = -wyz;
        Y[7] = az + wxy;
        Y[8] = wy2 - wz2;
        Y[9] = wyz;

        // Row 1 (n_y): [0, -at_z, 0, at_x, wx*wz, ax + wy*wz, ay, wz^2 - wx^2, az - wx*wy, -wx*wz]
        Y[10] = z;
        Y[11] = -at.z;
        Y[12] = z;
        Y[13] = at.x;
        Y[14] = wxz;
        Y[15] = ax + wyz;
        Y[16] = ay;
        Y[17] = wz2 - wx2;
        Y[18] = az - wxy;
        Y[19] = -wxz;

        // Row 2 (n_z): [0, at_y, -at_x, 0, -wx*wy, wx^2 - wy^2, wx*wy, ax - wy*wz, ay + wx*wz, az]
        Y[20] = z;
        Y[21] = at.y;
        Y[22] = -at.x;
        Y[23] = z;
        Y[24] = -wxy;
        Y[25] = wx2 - wy2;
        Y[26] = wxy;
        Y[27] = ax - wyz;
        Y[28] = ay + wxz;
        Y[29] = az;

        // Row 3 (f_x): [at_x, -(wy^2 + wz^2), wxy - az, wxz + ay, 0..0]
        Y[30] = at.x;
        Y[31] = -(wy2 + wz2);
        Y[32] = wxy - az;
        Y[33] = wxz + ay;
        Y[34] = z;
        Y[35] = z;
        Y[36] = z;
        Y[37] = z;
        Y[38] = z;
        Y[39] = z;

        // Row 4 (f_y): [at_y, wxy + az, -(wx^2 + wz^2), wyz - ax, 0..0]
        Y[40] = at.y;
        Y[41] = wxy + az;
        Y[42] = -(wx2 + wz2);
        Y[43] = wyz - ax;
        Y[44] = z;
        Y[45] = z;
        Y[46] = z;
        Y[47] = z;
        Y[48] = z;
        Y[49] = z;

        // Row 5 (f_z): [at_z, wxz - ay, wyz + ax, -(wx^2 + wy^2), 0..0]
        Y[50] = at.z;
        Y[51] = wxz - ay;
        Y[52] = wyz + ax;
        Y[53] = -(wx2 + wy2);
        Y[54] = z;
        Y[55] = z;
        Y[56] = z;
        Y[57] = z;
        Y[58] = z;
        Y[59] = z;
    }

    // Map mount placement tangents (6D right-trivialized twist delta_eta and/or 3D parent-frame
    // link offset delta_p0) into body i's local right-trivialized transport twist:
    //   delta_xi_i = Xup_i * (Xtree_i^{-1} * delta_eta_i + [0; delta_p0_i]).
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMotion<V> placement_twist_to_body(
        const SpatialTransform<V>& xup, const SpatialTransform<V>& xtree,
        const SpatialMotion<V>& delta_eta, const Vec3<V>& delta_p0, bool has_eta, bool has_p0)
    {
        SpatialMotion<V> parent_twist { };
        if (has_eta) {
            parent_twist = xtree.apply_motion_to_parent(delta_eta);
        }
        if (has_p0) {
            parent_twist.linear += delta_p0;
        }
        return xup.apply_motion(parent_twist);
    }

    // Adjoint of placement_twist_to_body: maps body i's local transport cotangent wrench xi_bar
    // onto mount placement cotangent eta_bar (6D, right-trivialized) and/or parent-frame
    // translation cotangent p0_bar (3D).
    template <class V>
    ARTICULUS_HD ARTICULUS_FORCEINLINE void body_wrench_to_placement_cotangent(
        const SpatialTransform<V>& xup, const SpatialTransform<V>& xtree,
        const SpatialForce<V>& xi_bar, SpatialForce<V>* eta_bar, Vec3<V>* p0_bar)
    {
        const SpatialForce<V> parent_wrench = xup.apply_force_to_parent(xi_bar);
        if (p0_bar != nullptr) {
            *p0_bar += parent_wrench.force;
        }
        if (eta_bar != nullptr) {
            // Adjoint of xtree.apply_motion_to_parent is force_to_child:
            //   n_c = E (n_p - r x f_p),   f_c = E f_p.
            eta_bar->torque
                += xtree.E * (parent_wrench.torque - xtree.r.cross(parent_wrench.force));
            eta_bar->force += xtree.E * parent_wrench.force;
        }
    }

    template <class T>
    ARTICULUS_HD inline void zero_parameter_cotangents(
        ParameterCotangents<T>& out, int bodies, int nv)
    {
        const std::size_t nb = static_cast<std::size_t>(bodies);
        const std::size_t n = static_cast<std::size_t>(nv);
        if (out.mass != nullptr) {
            for (std::size_t i = 0; i < nb; ++i)
                out.mass[i] = T(0);
        }
        if (out.com != nullptr) {
            for (std::size_t i = 0; i < nb * 3; ++i)
                out.com[i] = T(0);
        }
        if (out.inertia_com != nullptr) {
            for (std::size_t i = 0; i < nb * 6; ++i)
                out.inertia_com[i] = T(0);
        }
        if (out.inertial_params != nullptr) {
            for (std::size_t i = 0; i < nb * 10; ++i)
                out.inertial_params[i] = T(0);
        }
        if (out.placements != nullptr) {
            for (std::size_t i = 0; i < nb * 6; ++i)
                out.placements[i] = T(0);
        }
        if (out.translations != nullptr) {
            for (std::size_t i = 0; i < nb * 3; ++i)
                out.translations[i] = T(0);
        }
        if (out.gravity != nullptr) {
            for (std::size_t i = 0; i < 3; ++i)
                out.gravity[i] = T(0);
        }
        if (out.armature != nullptr) {
            for (std::size_t i = 0; i < n; ++i)
                out.armature[i] = T(0);
        }
        if (out.damping != nullptr) {
            for (std::size_t i = 0; i < n; ++i)
                out.damping[i] = T(0);
        }
        if (out.friction != nullptr) {
            for (std::size_t i = 0; i < n; ++i)
                out.friction[i] = T(0);
        }
    }

    template <class T>
    ARTICULUS_HD inline void negate_parameter_cotangents(
        ParameterCotangents<T>& out, int bodies, int nv)
    {
        const std::size_t nb = static_cast<std::size_t>(bodies);
        const std::size_t n = static_cast<std::size_t>(nv);
        if (out.mass != nullptr) {
            for (std::size_t i = 0; i < nb; ++i)
                out.mass[i] = -out.mass[i];
        }
        if (out.com != nullptr) {
            for (std::size_t i = 0; i < nb * 3; ++i)
                out.com[i] = -out.com[i];
        }
        if (out.inertia_com != nullptr) {
            for (std::size_t i = 0; i < nb * 6; ++i)
                out.inertia_com[i] = -out.inertia_com[i];
        }
        if (out.inertial_params != nullptr) {
            for (std::size_t i = 0; i < nb * 10; ++i)
                out.inertial_params[i] = -out.inertial_params[i];
        }
        if (out.placements != nullptr) {
            for (std::size_t i = 0; i < nb * 6; ++i)
                out.placements[i] = -out.placements[i];
        }
        if (out.translations != nullptr) {
            for (std::size_t i = 0; i < nb * 3; ++i)
                out.translations[i] = -out.translations[i];
        }
        if (out.gravity != nullptr) {
            for (std::size_t i = 0; i < 3; ++i)
                out.gravity[i] = -out.gravity[i];
        }
        if (out.armature != nullptr) {
            for (std::size_t i = 0; i < n; ++i)
                out.armature[i] = -out.armature[i];
        }
        if (out.damping != nullptr) {
            for (std::size_t i = 0; i < n; ++i)
                out.damping[i] = -out.damping[i];
        }
        if (out.friction != nullptr) {
            for (std::size_t i = 0; i < n; ++i)
                out.friction[i] = -out.friction[i];
        }
    }

    namespace detail
    {
        template <class T>
        inline void validate_parameter_tangents(const ModelView<T>& model,
            const ParameterTangents<T>& tangents, bool require_friction_scale = true)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (tangents.inertial_params != nullptr && tangents.has_physical_inertia()) {
                throw std::invalid_argument(
                    "ParameterTangents: inertial_params and physical (mass/com/inertia_com) "
                    "tangents are mutually exclusive");
            }
            if (require_friction_scale && model.nv > 0 && tangents.friction != nullptr
                && model.friction_velocity == nullptr) {
                throw std::invalid_argument(
                    "ParameterTangents: friction tangent requires friction_velocity on the model");
            }
#else
            (void)model;
            (void)tangents;
            (void)require_friction_scale;
#endif
        }

        template <class T>
        inline void validate_parameter_cotangents(const ModelView<T>& model,
            const ParameterCotangents<T>& cotangents, bool require_friction_scale = true)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (require_friction_scale && model.nv > 0 && cotangents.friction != nullptr
                && model.friction_velocity == nullptr) {
                throw std::invalid_argument(
                    "ParameterCotangents: friction cotangent requires friction_velocity on the "
                    "model");
            }
#else
            (void)model;
            (void)cotangents;
            (void)require_friction_scale;
#endif
        }
    } // namespace detail

    namespace simd
    {
        using articulus::ParameterCotangents;
        using articulus::ParameterTangents;
    }

    namespace cuda
    {
        using articulus::ParameterCotangents;
        using articulus::ParameterTangents;
    }

} // namespace articulus
