#pragma once

// clang-format off
/**
 * @file matrix6.hpp
 * @brief Fixed-size six-by-six spatial operator used by dynamics algorithms.
 */
// clang-format on

#include <articulus/spatial/inertia.hpp>

#include <cmath>
#include <type_traits>

// Scalar-double transform_symmetric_to_parent() has an AVX2+FMA path (host
// code only; CUDA device code and other scalar types use the portable path).
#if defined(__AVX2__) && defined(__FMA__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#define ARTICULUS_SPATIAL_MATRIX6_AVX2 1
#endif

namespace articulus
{

    // A dense 6 x 6 spatial operator in the ordering
    // (angular, linear).  Unlike SpatialInertia, this also represents the
    // general articulated-body inertia produced by ABA.
    // clang-format off
    /**
     * @brief Row-major fixed-size 6-by-6 spatial operator.
     *
     * Spatial rows and columns use angular-first ordering. It is intentionally
     * separate from `SpatialInertia`, whose physical parameterization is more
     * compact but cannot represent every articulated-body operator.
     *
     * @math Represents operators that map a motion to a force: the spatial inertia
     * @f$I^{\mathrm{sp}}=\bigl[\begin{smallmatrix}I_O&m[c]_\times\\-m[c]_\times&m\mathbf 1\end{smallmatrix}\bigr]@f$,
     * the articulated-body inertia @f$I^A@f$ (symmetric positive semidefinite) produced by
     * ABA, and, for the analytical derivatives, the non-symmetric matrix @f$C=B-I[v]_\times@f$.
     * @impl 36 scalars in row-major order. Symmetric-specific kernels
     * (`transform_symmetric_to_parent`) compute only the unique entries and preserve exact symmetry;
     * scalar-`double` host builds use AVX2/FMA kernels for the hot products (`transform_symmetric_to_parent`,
     * `transpose_mul`).
     */
    // clang-format on
    template <class T> struct SpatialMatrix6
    {
        T v[36] { };

        // clang-format off
        /** @brief The zero matrix. */
        // clang-format on
        ARTICULUS_HD static SpatialMatrix6 zero() { return { }; }

        // clang-format off
        /**
         * @brief Dense matrix of a physical inertia, @f$\bigl[\begin{smallmatrix}I_O&m[c]_\times\\-m[c]_\times&m\mathbf 1\end{smallmatrix}\bigr]@f$.
         */
        // clang-format on
        ARTICULUS_HD static SpatialMatrix6 from_inertia(const SpatialInertia<T>& inertia)
        {
            const Mat3<T> C = Mat3<T>::skew(inertia.center);
            const Mat3<T> inertia_origin = inertia.inertia_origin();
            SpatialMatrix6 result;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    result(row, column) = inertia_origin(row, column);
                    result(row, column + 3) = inertia.mass * C(row, column);
                    result(row + 3, column) = -inertia.mass * C(row, column);
                    result(row + 3, column + 3) = row == column ? inertia.mass : T(0);
                }
            }
            return result;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE T& operator()(int row, int column)
        {
            return v[row * 6 + column];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE const T& operator()(int row, int column) const
        {
            return v[row * 6 + column];
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6& operator+=(const SpatialMatrix6& other)
        {
            for (int i = 0; i < 36; ++i) {
                v[i] += other.v[i];
            }
            return *this;
        }

        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6& operator-=(const SpatialMatrix6& other)
        {
            for (int i = 0; i < 36; ++i) {
                v[i] -= other.v[i];
            }
            return *this;
        }

        // clang-format off
        /**
         * @brief Subtract @f$\mathrm{scale}\,u\,u^{\mathsf T}@f$ (rank-one update).
         *
         * @math ABA's one-DoF elimination: @f$\bar I^A=I^A-U\,D^{-1}U^{\mathsf T}@f$.
         * @impl Each entry is @f$(u_iu_j)\,\mathrm{scale}@f$; the product of the two column entries is
         * commutative, so a symmetric matrix stays *exactly* symmetric. The loop is deliberately dense:
         * updating only the upper triangle does 21 products instead of 36 but measured 8% slower for
         * scalar ABA because the dense rows auto-vectorize and mirrored writes do not.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE void subtract_rank_one(
            const SpatialForce<T>& column, T scale)
        {
            const T values[6] = { column.torque.x, column.torque.y, column.torque.z, column.force.x,
                column.force.y, column.force.z };
            for (int row = 0; row < 6; ++row) {
                for (int column_index = 0; column_index < 6; ++column_index) {
                    const T prod = values[row] * values[column_index];
#if defined(__CUDA_ARCH__)
                    if constexpr (std::is_same_v<T, float>) {
                        v[row * 6 + column_index] = ::fmaf(-prod, scale, v[row * 6 + column_index]);
                    } else if constexpr (std::is_same_v<T, double>) {
                        v[row * 6 + column_index] = ::fma(-prod, scale, v[row * 6 + column_index]);
                    } else {
                        v[row * 6 + column_index] -= prod * scale;
                    }
#elif defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(FP_FAST_FMA)
                    if constexpr (std::is_floating_point_v<T>) {
                        v[row * 6 + column_index]
                            = std::fma(-prod, scale, v[row * 6 + column_index]);
                    } else {
                        v[row * 6 + column_index] -= prod * scale;
                    }
#else
                    v[row * 6 + column_index] -= prod * scale;
#endif
                }
            }
        }

        // clang-format off
        /** @brief Matrix--vector product @f$F=M\,V@f$ (36 multiply-adds). */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> mul(const SpatialMotion<T>& motion) const
        {
            T out[6];
            for (int row = 0; row < 3; ++row) {
                out[row] = (*this)(row, 0) * motion.angular.x + (*this)(row, 1) * motion.angular.y
                    + (*this)(row, 2) * motion.angular.z + (*this)(row, 3) * motion.linear.x
                    + (*this)(row, 4) * motion.linear.y + (*this)(row, 5) * motion.linear.z;
                out[row + 3] = (*this)(row + 3, 0) * motion.angular.x
                    + (*this)(row + 3, 1) * motion.angular.y
                    + (*this)(row + 3, 2) * motion.angular.z + (*this)(row + 3, 3) * motion.linear.x
                    + (*this)(row + 3, 4) * motion.linear.y + (*this)(row + 3, 5) * motion.linear.z;
            }
            return { { out[0], out[1], out[2] }, { out[3], out[4], out[5] } };
        }

        // clang-format off
        /**
         * @brief Transposed product @f$M^{\mathsf T}x@f$.
         *
         * For a symmetric matrix this equals @f$Mx@f$; for a matrix stored transposed (the derivative
         * code stores @f$C^{\mathsf T}@f$) it applies the original. Summing whole contiguous rows instead of
         * dotting rows with @f$x@f$ is what the AVX2 path vectorizes: 12 FMAs instead of 36 scalar ones.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialForce<T> transpose_mul(
            const SpatialMotion<T>& x) const
        {
#if defined(ARTICULUS_SPATIAL_MATRIX6_AVX2)
            if constexpr (std::is_same_v<T, double>) {
                const double* input[6] = { &x.angular.x, &x.angular.y, &x.angular.z, &x.linear.x,
                    &x.linear.y, &x.linear.z };
                __m256d low = _mm256_setzero_pd();
                __m128d high = _mm_setzero_pd();
                for (int j = 0; j < 6; ++j) {
                    low = _mm256_fmadd_pd(
                        _mm256_broadcast_sd(input[j]), _mm256_loadu_pd(v + 6 * j), low);
                    high
                        = _mm_fmadd_pd(_mm_loaddup_pd(input[j]), _mm_loadu_pd(v + 6 * j + 4), high);
                }
                alignas(32) double out[6];
                _mm256_storeu_pd(out, low);
                _mm_storeu_pd(out + 4, high);
                return { { out[0], out[1], out[2] }, { out[3], out[4], out[5] } };
            }
#endif
            const T input[6]
                = { x.angular.x, x.angular.y, x.angular.z, x.linear.x, x.linear.y, x.linear.z };
            T out[6] { };
            for (int j = 0; j < 6; ++j) {
                for (int column = 0; column < 6; ++column) {
                    out[column] += input[j] * v[6 * j + column];
                }
            }
            return { { out[0], out[1], out[2] }, { out[3], out[4], out[5] } };
        }

        // clang-format off
        /**
         * @brief General congruence transform @f$X^{\mathsf T}AX@f$ into the parent frame.
         *
         * @math For @f$X={}^{C}X_P@f$ mapping parent motion to child motion this is the dual transform
         * needed when an articulated inertia is accumulated toward its parent
         * (@f${}^{P}I={}^{C}X_P^{\mathsf T}\,{}^{C}I\,{}^{C}X_P@f$). Works for non-symmetric @f$A@f$; prefer
         * `transform_symmetric_to_parent` for inertias.
         */
        // clang-format on
        ARTICULUS_HD SpatialMatrix6 transform_to_parent(const SpatialTransform<T>& X) const
        {
            const Mat3<T> Aaa = block(0, 0);
            const Mat3<T> Aal = block(0, 3);
            const Mat3<T> Ala = block(3, 0);
            const Mat3<T> All = block(3, 3);
            const Mat3<T> Et = X.E.transpose();

            // First rotate each 3x3 block, then apply the origin shift. This
            // is algebraically X^T A X, but avoids six full 6x6 multiplies.
            const Mat3<T> Baa = (Et * Aaa) * X.E;
            const Mat3<T> Bal = (Et * Aal) * X.E;
            const Mat3<T> Bla = (Et * Ala) * X.E;
            const Mat3<T> Bll = (Et * All) * X.E;
            const Mat3<T> C = Mat3<T>::skew(X.r);
            const Mat3<T> translated_aa = Baa - Bal * C + C * Bla - C * Bll * C;
            const Mat3<T> translated_al = Bal + C * Bll;
            const Mat3<T> translated_la = Bla - Bll * C;
            const Mat3<T> translated_ll = Bll;

            SpatialMatrix6 result;
            result.set_block(0, 0, translated_aa);
            result.set_block(0, 3, translated_al);
            result.set_block(3, 0, translated_la);
            result.set_block(3, 3, translated_ll);
            return result;
        }

        // clang-format off
        /**
         * @brief Fast @f$X^{\mathsf T}AX@f$ for a *symmetric* matrix (articulated-body inertia).
         *
         * @math Write @f$A=\bigl[\begin{smallmatrix}A_{\omega\omega}&A_{v\omega}^{\mathsf T}\\A_{v\omega}&A_{vv}\end{smallmatrix}\bigr]@f$,
         * rotate each block, @f$B=E^{\mathsf T}(\cdot)E@f$, and let @f$C=[r]_\times@f$:
         * @f[
         *   \bar A_{\omega\omega}=B_{\omega\omega}+CB_{v\omega}+(CB_{v\omega})^{\mathsf T}-CB_{vv}C,\quad
         *   \bar A_{\omega v}=B_{v\omega}^{\mathsf T}+CB_{vv},\quad
         *   \bar A_{v\omega}=B_{v\omega}-B_{vv}C,\quad
         *   \bar A_{vv}=B_{vv}.
         * @f]
         * @impl Symmetry gives the upper-right block from the lower-left one, replaces the six
         * translation-related @f$3\times3@f$ products with direct skew-matrix operations, and computes only
         * the six unique entries of every symmetric @f$3\times3@f$ block; the result is exactly symmetric.
         */
        // clang-format on
        ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6 transform_symmetric_to_parent(
            const SpatialTransform<T>& X) const
        {
#if defined(ARTICULUS_SPATIAL_MATRIX6_AVX2)
            if constexpr (std::is_same_v<T, double>) {
                return transform_symmetric_to_parent_avx2(X);
            }
#endif
            const Mat3<T> Aaa = block(0, 0);
            const Mat3<T> Ala = block(3, 0);
            const Mat3<T> All = block(3, 3);
            const Mat3<T> Et = X.E.transpose();

            const Mat3<T> Baa = rotate_symmetric(Et, Aaa, X.E);
            const Mat3<T> Bla = (Et * Ala) * X.E;
            const Mat3<T> Bll = rotate_symmetric(Et, All, X.E);

            const Mat3<T> C_Bla = skew_left(X.r, Bla);
            const Mat3<T> C_Bll = skew_left(X.r, Bll);
            const Mat3<T> C_Bll_C = skew_right(C_Bll, X.r);
            Mat3<T> translated_aa;
            for (int row = 0; row < 3; ++row) {
                for (int column = row; column < 3; ++column) {
                    const T value = Baa(row, column) + C_Bla(row, column) + C_Bla(column, row)
                        - C_Bll_C(row, column);
                    translated_aa(row, column) = value;
                    translated_aa(column, row) = value;
                }
            }
            const Mat3<T> translated_la = Bla + C_Bll.transpose();

            SpatialMatrix6 result;
            result.set_block(0, 0, translated_aa);
            result.set_block(0, 3, translated_la.transpose());
            result.set_block(3, 0, translated_la);
            result.set_block(3, 3, Bll);
            return result;
        }

    private:
#if defined(ARTICULUS_SPATIAL_MATRIX6_AVX2)
        // Same math as the scalar path, with each 3x3 matrix held as three
        // 4-lane row registers (lane 3 is always zero/ignored): the three
        // E^T * block * E rotations, the skew products and the transposes stay
        // in registers, and the result is written with overlapping row
        // stores. ~1.75x faster than the scalar path in isolation.
        ARTICULUS_FORCEINLINE SpatialMatrix6 transform_symmetric_to_parent_avx2(
            const SpatialTransform<double>& X) const
        {
            using V = __m256d;
            const double* E = X.E.v;
            const __m256i mask3 = _mm256_setr_epi64x(-1, -1, -1, 0);

            const V e0 = _mm256_maskload_pd(E, mask3);
            const V e1 = _mm256_maskload_pd(E + 3, mask3);
            const V e2 = _mm256_maskload_pd(E + 6, mask3);

            // B = E^T * S * E for the 3x3 block whose rows start at `s` with
            // row stride `stride`: first S*E (rows), then E^T * (S*E).
            const auto rotate = [&](const double* s, V& b0, V& b1, V& b2) {
                V se[3];
                for (int i = 0; i < 3; ++i) {
                    const double* row = s + i * 6;
                    se[i] = _mm256_fmadd_pd(_mm256_broadcast_sd(row + 2), e2,
                        _mm256_fmadd_pd(_mm256_broadcast_sd(row + 1), e1,
                            _mm256_mul_pd(_mm256_broadcast_sd(row), e0)));
                }
                const auto column = [&](int i) {
                    return _mm256_fmadd_pd(_mm256_broadcast_sd(E + 6 + i), se[2],
                        _mm256_fmadd_pd(_mm256_broadcast_sd(E + 3 + i), se[1],
                            _mm256_mul_pd(_mm256_broadcast_sd(E + i), se[0])));
                };
                b0 = column(0);
                b1 = column(1);
                b2 = column(2);
            };
            const auto transpose = [](V r0, V r1, V r2, V& o0, V& o1, V& o2) {
                const V zero = _mm256_setzero_pd();
                const V t0 = _mm256_unpacklo_pd(r0, r1);
                const V t1 = _mm256_unpackhi_pd(r0, r1);
                const V t2 = _mm256_unpacklo_pd(r2, zero);
                const V t3 = _mm256_unpackhi_pd(r2, zero);
                o0 = _mm256_permute2f128_pd(t0, t2, 0x20);
                o1 = _mm256_permute2f128_pd(t1, t3, 0x20);
                o2 = _mm256_permute2f128_pd(t0, t2, 0x31);
            };
            // Copy the upper triangle of a 3x3 onto its lower triangle so the
            // result is exactly symmetric (as the scalar path guarantees).
            const auto mirror_upper = [&](V& r0, V& r1, V& r2) {
                V c0, c1, c2;
                transpose(r0, r1, r2, c0, c1, c2);
                r1 = _mm256_blend_pd(r1, c1, 0x1);
                r2 = _mm256_blend_pd(r2, c2, 0x3);
            };

            V a0, a1, a2, l0, l1, l2, c0, c1, c2;
            rotate(v, a0, a1, a2);
            rotate(v + 18, l0, l1, l2);
            rotate(v + 21, c0, c1, c2);
            mirror_upper(c0, c1, c2);

            const V vx = _mm256_set1_pd(X.r.x);
            const V vy = _mm256_set1_pd(X.r.y);
            const V vz = _mm256_set1_pd(X.r.z);
            const V zero = _mm256_setzero_pd();

            // skew_left(r, M): rows (y M2 - z M1, z M0 - x M2, x M1 - y M0).
            const auto skew_left = [&](V m0, V m1, V m2, V& o0, V& o1, V& o2) {
                o0 = _mm256_fmsub_pd(vy, m2, _mm256_mul_pd(vz, m1));
                o1 = _mm256_fmsub_pd(vz, m0, _mm256_mul_pd(vx, m2));
                o2 = _mm256_fmsub_pd(vx, m1, _mm256_mul_pd(vy, m0));
            };
            V cb0, cb1, cb2, cl0, cl1, cl2;
            skew_left(l0, l1, l2, cb0, cb1, cb2);
            skew_left(c0, c1, c2, cl0, cl1, cl2);

            // skew_right(M, r): row i = sum_k M(i,k) * K_k with
            // K0 = (0,-z,y), K1 = (z,0,-x), K2 = (-y,x,0).
            const V k0
                = _mm256_blend_pd(_mm256_blend_pd(zero, _mm256_sub_pd(zero, vz), 0x2), vy, 0x4);
            const V k1
                = _mm256_blend_pd(_mm256_blend_pd(zero, vz, 0x1), _mm256_sub_pd(zero, vx), 0x4);
            const V k2
                = _mm256_blend_pd(_mm256_blend_pd(zero, _mm256_sub_pd(zero, vy), 0x1), vx, 0x2);
            const auto skew_right = [&](V m) {
                return _mm256_fmadd_pd(_mm256_permute4x64_pd(m, 0xAA), k2,
                    _mm256_fmadd_pd(_mm256_permute4x64_pd(m, 0x55), k1,
                        _mm256_mul_pd(_mm256_permute4x64_pd(m, 0x00), k0)));
            };
            const V cc0 = skew_right(cl0);
            const V cc1 = skew_right(cl1);
            const V cc2 = skew_right(cl2);

            V cbt0, cbt1, cbt2, clt0, clt1, clt2;
            transpose(cb0, cb1, cb2, cbt0, cbt1, cbt2);
            transpose(cl0, cl1, cl2, clt0, clt1, clt2);

            // translated_aa = Baa + C Bla + (C Bla)^T - C Bll C, upper
            // triangle mirrored so it is exactly symmetric.
            V t0 = _mm256_sub_pd(_mm256_add_pd(_mm256_add_pd(a0, cb0), cbt0), cc0);
            V t1 = _mm256_sub_pd(_mm256_add_pd(_mm256_add_pd(a1, cb1), cbt1), cc1);
            V t2 = _mm256_sub_pd(_mm256_add_pd(_mm256_add_pd(a2, cb2), cbt2), cc2);
            mirror_upper(t0, t1, t2);

            // translated_la = Bla + (C Bll)^T; the upper-right block is its transpose.
            const V tl0 = _mm256_add_pd(l0, clt0);
            const V tl1 = _mm256_add_pd(l1, clt1);
            const V tl2 = _mm256_add_pd(l2, clt2);
            V al0, al1, al2;
            transpose(tl0, tl1, tl2, al0, al1, al2);

            SpatialMatrix6 result;
            double* out = result.v;
            // Each row is stored as two overlapping 4-lane stores; lane 3 of
            // the first is overwritten by the second, lane 3 of the second by
            // the next row's first store (the last one is masked).
            _mm256_storeu_pd(out + 0, t0);
            _mm256_storeu_pd(out + 3, al0);
            _mm256_storeu_pd(out + 6, t1);
            _mm256_storeu_pd(out + 9, al1);
            _mm256_storeu_pd(out + 12, t2);
            _mm256_storeu_pd(out + 15, al2);
            _mm256_storeu_pd(out + 18, tl0);
            _mm256_storeu_pd(out + 21, c0);
            _mm256_storeu_pd(out + 24, tl1);
            _mm256_storeu_pd(out + 27, c1);
            _mm256_storeu_pd(out + 30, tl2);
            _mm256_maskstore_pd(out + 33, mask3, c2);
            return result;
        }
#endif

        ARTICULUS_HD Mat3<T> block(int row, int column) const
        {
            return { (*this)(row, column), (*this)(row, column + 1), (*this)(row, column + 2),
                (*this)(row + 1, column), (*this)(row + 1, column + 1),
                (*this)(row + 1, column + 2), (*this)(row + 2, column),
                (*this)(row + 2, column + 1), (*this)(row + 2, column + 2) };
        }

        ARTICULUS_HD void set_block(int row, int column, const Mat3<T>& value)
        {
            for (int block_row = 0; block_row < 3; ++block_row) {
                for (int block_column = 0; block_column < 3; ++block_column) {
                    (*this)(row + block_row, column + block_column)
                        = value(block_row, block_column);
                }
            }
        }

        // (Et * S) * E for a symmetric S: the result is symmetric, so only its
        // upper triangle is computed (18 products in the second multiply instead
        // of 27) and mirrored. The upper triangle is bit-identical to the full
        // product.
        ARTICULUS_HD static ARTICULUS_FORCEINLINE Mat3<T> rotate_symmetric(
            const Mat3<T>& Et, const Mat3<T>& S, const Mat3<T>& E)
        {
            const Mat3<T> EtS = Et * S;
            Mat3<T> result;
            for (int row = 0; row < 3; ++row) {
                for (int column = row; column < 3; ++column) {
                    const T value = EtS(row, 0) * E(0, column) + EtS(row, 1) * E(1, column)
                        + EtS(row, 2) * E(2, column);
                    result(row, column) = value;
                    result(column, row) = value;
                }
            }
            return result;
        }

        ARTICULUS_HD static ARTICULUS_FORCEINLINE Mat3<T> skew_left(
            const Vec3<T>& r, const Mat3<T>& matrix)
        {
            const T x = r.x;
            const T y = r.y;
            const T z = r.z;
            return {
                -z * matrix(1, 0) + y * matrix(2, 0),
                -z * matrix(1, 1) + y * matrix(2, 1),
                -z * matrix(1, 2) + y * matrix(2, 2),
                z * matrix(0, 0) - x * matrix(2, 0),
                z * matrix(0, 1) - x * matrix(2, 1),
                z * matrix(0, 2) - x * matrix(2, 2),
                -y * matrix(0, 0) + x * matrix(1, 0),
                -y * matrix(0, 1) + x * matrix(1, 1),
                -y * matrix(0, 2) + x * matrix(1, 2),
            };
        }

        ARTICULUS_HD static ARTICULUS_FORCEINLINE Mat3<T> skew_right(
            const Mat3<T>& matrix, const Vec3<T>& r)
        {
            const T x = r.x;
            const T y = r.y;
            const T z = r.z;
            return {
                z * matrix(0, 1) - y * matrix(0, 2),
                -z * matrix(0, 0) + x * matrix(0, 2),
                y * matrix(0, 0) - x * matrix(0, 1),
                z * matrix(1, 1) - y * matrix(1, 2),
                -z * matrix(1, 0) + x * matrix(1, 2),
                y * matrix(1, 0) - x * matrix(1, 1),
                z * matrix(2, 1) - y * matrix(2, 2),
                -z * matrix(2, 0) + x * matrix(2, 2),
                y * matrix(2, 0) - x * matrix(2, 1),
            };
        }
    };

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6<T> operator+(
        SpatialMatrix6<T> lhs, const SpatialMatrix6<T>& rhs)
    {
        return lhs += rhs;
    }

    template <class T>
    ARTICULUS_HD ARTICULUS_FORCEINLINE SpatialMatrix6<T> operator-(
        SpatialMatrix6<T> lhs, const SpatialMatrix6<T>& rhs)
    {
        return lhs -= rhs;
    }

} // namespace articulus

#undef ARTICULUS_SPATIAL_MATRIX6_AVX2
