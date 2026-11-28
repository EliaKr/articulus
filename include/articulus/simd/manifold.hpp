#pragma once

#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/math/vec2.hpp>
#include <articulus/simd/pack.hpp>

namespace articulus::simd::detail
{

    template <class T, int Width> using Packed = Pack<T, Width>;

    template <class T, int Width> using PackedVec2 = Vec2<Packed<T, Width>>;

    template <class T, int Width> using PackedVec3 = Vec3<Packed<T, Width>>;

    template <class T, int Width> using PackedQuaternion = Quaternion<Packed<T, Width>>;

    template <class T, int Width> Packed<T, Width> packed_so2_log(Packed<T, Width> angle)
    {
        Packed<T, Width> sine;
        Packed<T, Width> cosine;
        math::sincos(angle, sine, cosine);
        return math::atan2(sine, cosine);
    }

    template <class T, int Width>
    PackedVec2<T, Width> select_vec2(const Mask<T, Width>& mask,
        const PackedVec2<T, Width>& when_true, const PackedVec2<T, Width>& when_false)
    {
        return { select(mask, when_true.x, when_false.x), select(mask, when_true.y, when_false.y) };
    }

    template <class T, int Width>
    PackedVec3<T, Width> select_vec3(const Mask<T, Width>& mask,
        const PackedVec3<T, Width>& when_true, const PackedVec3<T, Width>& when_false)
    {
        return { select(mask, when_true.x, when_false.x), select(mask, when_true.y, when_false.y),
            select(mask, when_true.z, when_false.z) };
    }

    template <class T, int Width>
    PackedQuaternion<T, Width> select_quaternion(const Mask<T, Width>& mask,
        const PackedQuaternion<T, Width>& when_true, const PackedQuaternion<T, Width>& when_false)
    {
        return { select(mask, when_true.w, when_false.w), select(mask, when_true.x, when_false.x),
            select(mask, when_true.y, when_false.y), select(mask, when_true.z, when_false.z) };
    }

    template <class T, int Width>
    PackedQuaternion<T, Width> packed_quaternion_normalized(
        const PackedQuaternion<T, Width>& quaternion)
    {
        using P = Packed<T, Width>;
        const P squared_norm = quaternion.squared_norm();
        const Mask<T, Width> valid = squared_norm > P(T(0));
        const P safe_norm = math::sqrt(select(valid, squared_norm, P(T(1))));
        const PackedQuaternion<T, Width> normalized { quaternion.w / safe_norm,
            quaternion.x / safe_norm, quaternion.y / safe_norm, quaternion.z / safe_norm };
        return select_quaternion(
            valid, normalized, PackedQuaternion<T, Width> { P(T(1)), P(T(0)), P(T(0)), P(T(0)) });
    }

    template <class T, int Width>
    PackedQuaternion<T, Width> packed_quaternion_exp(const PackedVec3<T, Width>& tangent)
    {
        using P = Packed<T, Width>;
        const P theta_squared = tangent.squared_norm();
        const Mask<T, Width> small = theta_squared < P(math::constants<T>::small_angle_squared);
        const P theta = math::sqrt(theta_squared);
        const P half_angle = theta * T(0.5);
        const P safe_half_angle = select(small, P(T(1)), half_angle);
        P sine;
        P cosine;
        math::sincos(safe_half_angle, sine, cosine);
        const P scale = sine / (P(T(2)) * safe_half_angle);
        const PackedQuaternion<T, Width> regular { cosine, tangent.x * scale, tangent.y * scale,
            tangent.z * scale };
        // Same series as Quaternion::exp: cos(theta/2) = 1 - theta^2/8 +
        // theta^4/384 and sin(theta/2)/theta = 1/2 - theta^2/48 + theta^4/3840.
        // Normalizing (1, tangent/2) instead is only right to O(theta^2)
        // relative, which is up to ~300 double eps just below the cutoff.
        const P theta_fourth = theta_squared * theta_squared;
        const P small_scale = P(T(0.5)) - theta_squared / T(48) + theta_fourth / T(3840);
        const PackedQuaternion<T, Width> small_value { P(T(1)) - theta_squared / T(8)
                + theta_fourth / T(384),
            tangent.x * small_scale, tangent.y * small_scale, tangent.z * small_scale };
        return select_quaternion(small, small_value, regular);
    }

    template <class T, int Width>
    PackedVec3<T, Width> packed_quaternion_log_vector(const PackedQuaternion<T, Width>& quaternion)
    {
        using P = Packed<T, Width>;
        const PackedQuaternion<T, Width> value = packed_quaternion_normalized(quaternion);
        const Mask<T, Width> negative = value.w < P(T(0));
        const PackedQuaternion<T, Width> canonical = select_quaternion(
            negative, PackedQuaternion<T, Width> { -value.w, -value.x, -value.y, -value.z }, value);
        const P vector_squared
            = canonical.x * canonical.x + canonical.y * canonical.y + canonical.z * canonical.z;
        const P vector_norm = math::sqrt(vector_squared);
        const Mask<T, Width> small = vector_squared < P(math::constants<T>::small_angle_squared);
        const P safe_vector_norm = select(small, P(T(1)), vector_norm);
        const P squared_squared = vector_squared * vector_squared;
        const P small_scale
            = P(T(2)) * (P(T(1)) + vector_squared / T(6) + P(T(3)) * squared_squared / T(40));
        const P half_angle = math::atan2(vector_norm, canonical.w);
        const P regular_scale = P(T(2)) * half_angle / safe_vector_norm;
        return { select(small, canonical.x * small_scale, canonical.x * regular_scale),
            select(small, canonical.y * small_scale, canonical.y * regular_scale),
            select(small, canonical.z * small_scale, canonical.z * regular_scale) };
    }

    template <class T, int Width>
    Mat3<Packed<T, Width>> packed_quaternion_matrix(const PackedQuaternion<T, Width>& quaternion)
    {
        using P = Packed<T, Width>;
        const PackedQuaternion<T, Width> value = packed_quaternion_normalized(quaternion);
        const P xx = value.x * value.x;
        const P yy = value.y * value.y;
        const P zz = value.z * value.z;
        const P xy = value.x * value.y;
        const P xz = value.x * value.z;
        const P yz = value.y * value.z;
        const P wx = value.w * value.x;
        const P wy = value.w * value.y;
        const P wz = value.w * value.z;
        return { P(T(1)) - P(T(2)) * (yy + zz), P(T(2)) * (xy - wz), P(T(2)) * (xz + wy),
            P(T(2)) * (xy + wz), P(T(1)) - P(T(2)) * (xx + zz), P(T(2)) * (yz - wx),
            P(T(2)) * (xz - wy), P(T(2)) * (yz + wx), P(T(1)) - P(T(2)) * (xx + yy) };
    }

    template <class T, int Width>
    PackedVec3<T, Width> packed_so3_log(const Mat3<Packed<T, Width>>& rotation)
    {
        using P = Packed<T, Width>;
        const PackedVec3<T, Width> antisymmetric { (rotation(2, 1) - rotation(1, 2)) * T(0.5),
            (rotation(0, 2) - rotation(2, 0)) * T(0.5),
            (rotation(1, 0) - rotation(0, 1)) * T(0.5) };
        const P antisymmetric_squared = antisymmetric.squared_norm();
        const P sine = math::sqrt(antisymmetric_squared);
        const P raw_cosine = (rotation.trace() - P(T(1))) * T(0.5);
        const P cosine = select(
            raw_cosine < P(T(-1)), P(T(-1)), select(raw_cosine > P(T(1)), P(T(1)), raw_cosine));
        const Mask<T, Width> small = (cosine > P(T(0)))
            && (antisymmetric_squared < P(math::constants<T>::small_angle_squared));
        const P theta = math::atan2(sine, cosine);
        const Mask<T, Width> near_pi = (cosine < P(T(0)))
            && (antisymmetric_squared < P(math::constants<T>::near_pi_squared));

        const P one_minus_cosine = P(T(1)) - cosine;
        const P safe_one_minus_cosine
            = select(one_minus_cosine > P(T(0)), one_minus_cosine, P(T(1)));
        const P diagonal_x = rotation(0, 0) - cosine;
        const P diagonal_y = rotation(1, 1) - cosine;
        const P diagonal_z = rotation(2, 2) - cosine;
        const P axis_x_value
            = math::sqrt(select(diagonal_x < P(T(0)), P(T(0)), diagonal_x) / safe_one_minus_cosine);
        const P axis_y_value
            = math::sqrt(select(diagonal_y < P(T(0)), P(T(0)), diagonal_y) / safe_one_minus_cosine);
        const P axis_z_value
            = math::sqrt(select(diagonal_z < P(T(0)), P(T(0)), diagonal_z) / safe_one_minus_cosine);
        const P safe_axis_x = select(axis_x_value > P(T(0)), axis_x_value, P(T(1)));
        const P safe_axis_y = select(axis_y_value > P(T(0)), axis_y_value, P(T(1)));
        const P safe_axis_z = select(axis_z_value > P(T(0)), axis_z_value, P(T(1)));
        const PackedVec3<T, Width> axis_from_x { axis_x_value,
            (rotation(0, 1) + rotation(1, 0)) / (P(T(2)) * safe_one_minus_cosine * safe_axis_x),
            (rotation(0, 2) + rotation(2, 0)) / (P(T(2)) * safe_one_minus_cosine * safe_axis_x) };
        const PackedVec3<T, Width> axis_from_y { (rotation(0, 1) + rotation(1, 0))
                / (P(T(2)) * safe_one_minus_cosine * safe_axis_y),
            axis_y_value,
            (rotation(1, 2) + rotation(2, 1)) / (P(T(2)) * safe_one_minus_cosine * safe_axis_y) };
        const PackedVec3<T, Width> axis_from_z { (rotation(0, 2) + rotation(2, 0))
                / (P(T(2)) * safe_one_minus_cosine * safe_axis_z),
            (rotation(1, 2) + rotation(2, 1)) / (P(T(2)) * safe_one_minus_cosine * safe_axis_z),
            axis_z_value };
        const Mask<T, Width> choose_y = (diagonal_y > diagonal_x) && !(diagonal_y < diagonal_z);
        const Mask<T, Width> choose_z = (diagonal_z > diagonal_x) && (diagonal_z > diagonal_y);
        PackedVec3<T, Width> axis = select_vec3(choose_y, axis_from_y, axis_from_x);
        axis = select_vec3(choose_z, axis_from_z, axis);
        const P selected_antisymmetric
            = select(choose_z, antisymmetric.z, select(choose_y, antisymmetric.y, antisymmetric.x));
        axis = select_vec3(selected_antisymmetric < P(T(0)), -axis, axis);

        const P axis_squared = axis.squared_norm();
        const P safe_axis_norm = math::sqrt(select(axis_squared > P(T(0)), axis_squared, P(T(1))));
        const PackedVec3<T, Width> normalized_axis = axis / safe_axis_norm;
        const PackedVec3<T, Width> near_pi_value = select_vec3(
            axis_squared > P(T(0)), normalized_axis * theta, PackedVec3<T, Width> { });
        const P safe_sine = select(sine > P(T(0)), sine, P(T(1)));
        const PackedVec3<T, Width> general_value = antisymmetric * (theta / safe_sine);
        const P squared_squared = antisymmetric_squared * antisymmetric_squared;
        const P small_scale
            = P(T(1)) + antisymmetric_squared / T(6) + P(T(3)) * squared_squared / T(40);
        const PackedVec3<T, Width> small_value = antisymmetric * small_scale;
        return select_vec3(near_pi, near_pi_value, select_vec3(small, small_value, general_value));
    }

    template <class T, int Width> struct PackedSE2Coefficients
    {
        Packed<T, Width> a { };
        Packed<T, Width> b { };
    };

    template <class T, int Width>
    PackedSE2Coefficients<T, Width> packed_se2_coefficients(Packed<T, Width> angle)
    {
        using P = Packed<T, Width>;
        const P angle_squared = angle * angle;
        const Mask<T, Width> small = angle_squared < P(math::constants<T>::small_angle_squared);
        const P safe_angle = select(small, P(T(1)), angle);
        // Same evaluation as SE2::coefficients: 1 - cos(theta) is computed as
        // 2 sin^2(theta/2) so it does not cancel for small angles.
        P sine;
        P cosine;
        math::sincos(angle * T(0.5), sine, cosine);
        const P regular_a = P(T(2)) * sine * cosine / safe_angle;
        const P regular_b = P(T(2)) * sine * sine / safe_angle;
        const P small_a = P(T(1)) - angle_squared / T(6);
        const P small_b = angle / T(2) - angle * angle_squared / T(24);
        return { select(small, small_a, regular_a), select(small, small_b, regular_b) };
    }

    template <class T, int Width>
    PackedVec2<T, Width> packed_se2_exp_translation(
        Packed<T, Width> angle, const PackedVec2<T, Width>& linear)
    {
        const auto coefficients = packed_se2_coefficients(angle);
        return { coefficients.a * linear.x - coefficients.b * linear.y,
            coefficients.b * linear.x + coefficients.a * linear.y };
    }

    template <class T, int Width>
    Twist3<Packed<T, Width>> packed_se2_log(
        Packed<T, Width> angle, const PackedVec2<T, Width>& translation)
    {
        using P = Packed<T, Width>;
        const auto coefficients = packed_se2_coefficients(angle);
        const P inverse_determinant
            = P(T(1)) / (coefficients.a * coefficients.a + coefficients.b * coefficients.b);
        return { angle,
            { inverse_determinant
                    * (coefficients.a * translation.x + coefficients.b * translation.y),
                inverse_determinant
                    * (-coefficients.b * translation.x + coefficients.a * translation.y) } };
    }

    template <class T, int Width>
    PackedVec3<T, Width> packed_so3_left_jacobian_apply(
        const PackedVec3<T, Width>& angular, const PackedVec3<T, Width>& linear)
    {
        using P = Packed<T, Width>;
        const P theta_squared = angular.squared_norm();
        const Mask<T, Width> small = theta_squared < P(math::constants<T>::small_angle_squared);
        const P theta = math::sqrt(theta_squared);
        const P safe_theta = select(small, P(T(1)), theta);
        const P safe_theta_squared = select(small, P(T(1)), theta_squared);
        // Same evaluation as SO3::left_jacobian: one half-angle sincos gives
        // sin(theta) = 2 sin(theta/2) cos(theta/2) and 1 - cos(theta) =
        // 2 sin^2(theta/2), without the cancellation of 1 - cos(theta).
        P half_sine;
        P half_cosine;
        math::sincos(theta * T(0.5), half_sine, half_cosine);
        const P sine = P(T(2)) * half_sine * half_cosine;
        const P regular_b = P(T(2)) * half_sine * half_sine / safe_theta_squared;
        const P regular_c = (theta - sine) / (safe_theta_squared * safe_theta);
        const P small_b = P(T(0.5)) - theta_squared / T(24);
        const P small_c = P(T(1) / T(6)) - theta_squared / T(120);
        const P b = select(small, small_b, regular_b);
        const P c = select(small, small_c, regular_c);
        const PackedVec3<T, Width> first_cross = angular.cross(linear);
        const PackedVec3<T, Width> second_cross = angular.cross(first_cross);
        return linear + first_cross * b + second_cross * c;
    }

    template <class T, int Width>
    Twist6<Packed<T, Width>> packed_se3_log(
        const Mat3<Packed<T, Width>>& rotation, const PackedVec3<T, Width>& translation)
    {
        using P = Packed<T, Width>;
        const PackedVec3<T, Width> angular = packed_so3_log(rotation);
        const P theta_squared = angular.squared_norm();
        const Mask<T, Width> small = theta_squared < P(math::constants<T>::small_angle_squared);
        const P theta = math::sqrt(theta_squared);
        // The closed form of SO3::inverse_jacobian_coefficients:
        // alpha = (theta/2) cot(theta/2) and beta = (1 - alpha) / theta^2, with
        // no 1 - cos(theta) cancellation. Here beta only multiplies terms of size
        // theta^2, so its absolute error stays about eps without the scalar
        // version's longer series. Small lanes use safe values here and are
        // replaced by the Taylor series below.
        const P half_angle = theta * T(0.5);
        const P safe_half_angle = select(small, P(T(1)), half_angle);
        const P safe_theta_squared = select(small, P(T(1)), theta_squared);
        P sine;
        P cosine;
        math::sincos(safe_half_angle, sine, cosine);
        const P regular_alpha = safe_half_angle * cosine / sine;
        const P regular_beta = (P(T(1)) - regular_alpha) / safe_theta_squared;
        const P theta_fourth = theta_squared * theta_squared;
        const P small_alpha = P(T(1)) - theta_squared / T(12) - theta_fourth / T(720);
        const P small_beta = P(T(1) / T(12)) + theta_squared / T(720);
        const P alpha = select(small, small_alpha, regular_alpha);
        const P beta = select(small, small_beta, regular_beta);
        const PackedVec3<T, Width> linear = translation * alpha
            - angular.cross(translation) * P(T(0.5)) + angular * (angular.dot(translation) * beta);
        return { angular, linear };
    }

} // namespace articulus::simd::detail
