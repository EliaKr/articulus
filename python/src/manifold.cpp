#include "common.hpp"

#include <articulus/manifold/jvp_group.hpp>
#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>

namespace articulus_py
{

    namespace
    {

        // Packing/unpacking matches the SE(3)/free-joint configuration layout documented in
        // docs/concepts/configurations.md: a pose is (quaternion[w,x,y,z], translation[3]), a twist
        // (and every tangent/cotangent on a pose) is (angular[3], linear[3]) -- the same
        // angular-first order as every other spatial vector in the library.

        template <class T> articulus::SE3<T> unpack_pose(const T* q)
        {
            const articulus::Quaternion<T> quaternion { q[0], q[1], q[2], q[3] };
            return { articulus::SO3<T>(quaternion.matrix()), { q[4], q[5], q[6] } };
        }

        template <class T> void pack_pose(const articulus::SE3<T>& pose, T* out)
        {
            const articulus::Quaternion<T> quaternion = pose.rotation.quaternion();
            out[0] = quaternion.w;
            out[1] = quaternion.x;
            out[2] = quaternion.y;
            out[3] = quaternion.z;
            out[4] = pose.translation.x;
            out[5] = pose.translation.y;
            out[6] = pose.translation.z;
        }

        template <class T> articulus::Twist6<T> unpack_twist(const T* t)
        {
            return { { t[0], t[1], t[2] }, { t[3], t[4], t[5] } };
        }

        template <class T> void pack_twist(const articulus::Twist6<T>& twist, T* out)
        {
            out[0] = twist.angular.x;
            out[1] = twist.angular.y;
            out[2] = twist.angular.z;
            out[3] = twist.linear.x;
            out[4] = twist.linear.y;
            out[5] = twist.linear.z;
        }

        template <class T> articulus::Vec3<T> unpack_vec3(const T* p)
        {
            return { p[0], p[1], p[2] };
        }

        template <class T> void pack_vec3(const articulus::Vec3<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
            out[2] = v.z;
        }

        // z = (a, b, t), the Gram-Schmidt decoder's raw nine coordinates (SE3::from_gram_schmidt),
        // concatenated the way a single nn.Linear(in, 9) head would emit them.
        template <class T> articulus::GramSchmidtTangent<T> unpack_gram_schmidt(const T* z)
        {
            return { unpack_vec3(z), unpack_vec3(z + 3), unpack_vec3(z + 6) };
        }

        template <class T> void pack_gram_schmidt(const articulus::GramSchmidtTangent<T>& z, T* out)
        {
            pack_vec3(z.a, out);
            pack_vec3(z.b, out + 3);
            pack_vec3(z.t, out + 6);
        }

        // An SO(3) pose is a quaternion[w,x,y,z]; its tangent/cotangent is a plain Vec3.
        template <class T> articulus::SO3<T> unpack_so3(const T* q)
        {
            const articulus::Quaternion<T> quaternion { q[0], q[1], q[2], q[3] };
            return articulus::SO3<T>(quaternion.matrix());
        }

        template <class T> void pack_so3(const articulus::SO3<T>& rotation, T* out)
        {
            const articulus::Quaternion<T> quaternion = rotation.quaternion();
            out[0] = quaternion.w;
            out[1] = quaternion.x;
            out[2] = quaternion.y;
            out[3] = quaternion.z;
        }

        // An SE(2) pose is (angle, translation[2]); its tangent/cotangent (Twist3) is
        // (angular, linear[2]) -- angular-first, matching every other spatial vector.
        template <class T> articulus::SE2<T> unpack_se2(const T* q)
        {
            return { articulus::SO2<T>(q[0]), { q[1], q[2] } };
        }

        template <class T> void pack_se2(const articulus::SE2<T>& pose, T* out)
        {
            out[0] = pose.rotation.angle;
            out[1] = pose.translation.x;
            out[2] = pose.translation.y;
        }

        template <class T> articulus::Twist3<T> unpack_twist3(const T* t)
        {
            return { t[0], { t[1], t[2] } };
        }

        template <class T> void pack_twist3(const articulus::Twist3<T>& twist, T* out)
        {
            out[0] = twist.angular;
            out[1] = twist.linear.x;
            out[2] = twist.linear.y;
        }

        template <class T> articulus::Vec2<T> unpack_vec2(const T* p) { return { p[0], p[1] }; }

        template <class T> void pack_vec2(const articulus::Vec2<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
        }

        // z = (a, b), the SO(3) Gram-Schmidt decoder's raw six coordinates.
        template <class T>
        articulus::RotationGramSchmidtTangent<T> unpack_rotation_gram_schmidt(const T* z)
        {
            return { unpack_vec3(z), unpack_vec3(z + 3) };
        }

        template <class T>
        void pack_rotation_gram_schmidt(const articulus::RotationGramSchmidtTangent<T>& z, T* out)
        {
            pack_vec3(z.a, out);
            pack_vec3(z.b, out + 3);
        }

        // z = (a, t), the SE(2) Gram-Schmidt decoder's raw four coordinates.
        template <class T>
        articulus::PlanarGramSchmidtTangent<T> unpack_planar_gram_schmidt(const T* z)
        {
            return { unpack_vec2(z), unpack_vec2(z + 2) };
        }

        template <class T>
        void pack_planar_gram_schmidt(const articulus::PlanarGramSchmidtTangent<T>& z, T* out)
        {
            pack_vec2(z.a, out);
            pack_vec2(z.t, out + 2);
        }

        template <class T>
        std::size_t batch_size(const In2<T>& array, std::size_t cols, const char* name)
        {
            require(array.shape(1) == cols,
                std::string(name) + " must have shape (batch, " + std::to_string(cols) + ")");
            return array.shape(0);
        }

        template <class T>
        void require_same_batch(std::size_t batch, const In2<T>& array, const char* name)
        {
            require(array.shape(0) == batch, std::string(name) + " batch size does not match");
        }

        template <class T> void bind_precision(nb::module_& m)
        {
            // ---- exponential decoder ---------------------------------------------------------
            m.def(
                "se3_exp",
                [](const In2<T>& xi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 6, "xi");
                    auto result = matrix_output<T>(out, n, 7);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_pose(articulus::SE3<T>::exp(unpack_twist(xi.data() + 6 * i)),
                            result.data + 7 * i);
                    }
                    return result.object;
                },
                "xi"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched SE(3) exponential: (batch, 6) angular-first tangent -> (batch, 7) "
                "(quaternion, translation) poses.");
            m.def(
                "se3_exp_jvp",
                [](const In2<T>& xi, const In2<T>& dxi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 6, "xi");
                    require_same_batch(n, dxi, "dxi");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(
                            articulus::SE3<T>::exp_right_jacobian_action(
                                unpack_twist(xi.data() + 6 * i), unpack_twist(dxi.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of se3_exp: (batch, 6), (batch, 6) -> (batch, 6) body tangent.");
            m.def(
                "se3_exp_vjp",
                [](const In2<T>& xi, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 6, "xi");
                    require_same_batch(n, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(articulus::SE3<T>::exp_right_jacobian_transpose_action(
                                       unpack_twist(xi.data() + 6 * i),
                                       unpack_twist(tau_bar.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of se3_exp: (batch, 6), (batch, 6) cotangent -> (batch, 6) cotangent on xi.");

            // ---- 6D Gram-Schmidt rotation + translation decoder --------------------------------
            m.def(
                "se3_gram_schmidt",
                [](const In2<T>& z, const nb::object& out) {
                    const std::size_t n = batch_size(z, 9, "z");
                    auto result = matrix_output<T>(out, n, 7);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_pose(articulus::SE3<T>::from_gram_schmidt(
                                      unpack_gram_schmidt(z.data() + 9 * i)),
                            result.data + 7 * i);
                    }
                    return result.object;
                },
                "z"_a, nb::kw_only(), "out"_a = nb::none(),
                "The 6D-rotation-plus-translation decoder: (batch, 9) z=(a,b,t) -> (batch, 7) "
                "poses. Ill-conditioned when a is near zero, or a and b are nearly collinear; NaN "
                "where the "
                "rotation is undefined (a zero, or b parallel to a).");
            m.def(
                "se3_gram_schmidt_jvp",
                [](const In2<T>& z, const In2<T>& dz, const nb::object& out) {
                    const std::size_t n = batch_size(z, 9, "z");
                    require_same_batch(n, dz, "dz");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(articulus::SE3<T>::from_gram_schmidt_jvp(
                                       unpack_gram_schmidt(z.data() + 9 * i),
                                       unpack_gram_schmidt(dz.data() + 9 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "z"_a, "dz"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of se3_gram_schmidt: (batch, 9), (batch, 9) -> (batch, 6) body tangent.");
            m.def(
                "se3_gram_schmidt_vjp",
                [](const In2<T>& z, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(z, 9, "z");
                    require_same_batch(n, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, 9);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_gram_schmidt(articulus::SE3<T>::from_gram_schmidt_vjp(
                                              unpack_gram_schmidt(z.data() + 9 * i),
                                              unpack_twist(tau_bar.data() + 6 * i)),
                            result.data + 9 * i);
                    }
                    return result.object;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of se3_gram_schmidt: (batch, 9), (batch, 6) cotangent -> (batch, 9) cotangent "
                "on z.");

            // ---- composition --------------------------------------------------------------------
            m.def(
                "se3_compose",
                [](const In2<T>& a, const In2<T>& b, const nb::object& out) {
                    const std::size_t n = batch_size(a, 7, "a");
                    require_same_batch(n, b, "b");
                    auto result = matrix_output<T>(out, n, 7);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_pose(unpack_pose(a.data() + 7 * i) * unpack_pose(b.data() + 7 * i),
                            result.data + 7 * i);
                    }
                    return result.object;
                },
                "a"_a, "b"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched pose composition: (batch, 7), (batch, 7) -> (batch, 7).");
            m.def(
                "se3_compose_jvp",
                [](const In2<T>& b, const In2<T>& delta_a, const In2<T>& delta_b,
                    const nb::object& out) {
                    const std::size_t n = batch_size(b, 7, "b");
                    require_same_batch(n, delta_a, "delta_a");
                    require_same_batch(n, delta_b, "delta_b");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(articulus::SE3<T>::compose_jvp(unpack_pose(b.data() + 7 * i),
                                       unpack_twist(delta_a.data() + 6 * i),
                                       unpack_twist(delta_b.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "b"_a, "delta_a"_a, "delta_b"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of composition (depends only on b): (batch, 7), (batch, 6), (batch, 6) -> "
                "(batch, 6).");
            m.def(
                "se3_compose_vjp",
                [](const In2<T>& b, const In2<T>& cotangent) {
                    const std::size_t n = batch_size(b, 7, "b");
                    require_same_batch(n, cotangent, "cotangent");
                    auto a_bar = matrix_output<T>(nb::none(), n, 6);
                    auto b_bar = matrix_output<T>(nb::none(), n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [da, db] = articulus::SE3<T>::compose_vjp(
                            unpack_pose(b.data() + 7 * i), unpack_twist(cotangent.data() + 6 * i));
                        pack_twist(da, a_bar.data + 6 * i);
                        pack_twist(db, b_bar.data + 6 * i);
                    }
                    return nb::make_tuple(a_bar.object, b_bar.object);
                },
                "b"_a, "cotangent"_a,
                "VJP of composition: (batch, 7), (batch, 6) cotangent -> (a_bar, b_bar), each "
                "(batch, 6).");

            // ---- inverse --------------------------------------------------------------------
            m.def(
                "se3_inverse",
                [](const In2<T>& pose, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    auto result = matrix_output<T>(out, n, 7);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_pose(unpack_pose(pose.data() + 7 * i).inverse(), result.data + 7 * i);
                    }
                    return result.object;
                },
                "pose"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched pose inverse: (batch, 7) -> (batch, 7).");
            m.def(
                "se3_inverse_jvp",
                [](const In2<T>& pose, const In2<T>& delta_tau, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, delta_tau, "delta_tau");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(unpack_pose(pose.data() + 7 * i)
                                       .inverse_jvp(unpack_twist(delta_tau.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "pose"_a, "delta_tau"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of inverse: (batch, 7), (batch, 6) -> (batch, 6).");
            m.def(
                "se3_inverse_vjp",
                [](const In2<T>& pose, const In2<T>& y_bar, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, y_bar, "y_bar");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(unpack_pose(pose.data() + 7 * i)
                                       .inverse_vjp(unpack_twist(y_bar.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "pose"_a, "y_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of inverse: (batch, 7), (batch, 6) cotangent -> (batch, 6) cotangent on tau.");

            // ---- point action
            // --------------------------------------------------------------------
            m.def(
                "se3_act",
                [](const In2<T>& pose, const In2<T>& point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, point, "point");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(
                            unpack_pose(pose.data() + 7 * i).act(unpack_vec3(point.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "point"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched point action: (batch, 7), (batch, 3) -> (batch, 3).");
            m.def(
                "se3_act_jvp",
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& delta_tau,
                    const In2<T>& delta_point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, point, "point");
                    require_same_batch(n, delta_tau, "delta_tau");
                    require_same_batch(n, delta_point, "delta_point");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(unpack_pose(pose.data() + 7 * i)
                                      .act_jvp(unpack_vec3(point.data() + 3 * i),
                                          unpack_twist(delta_tau.data() + 6 * i),
                                          unpack_vec3(delta_point.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "point"_a, "delta_tau"_a, "delta_point"_a, nb::kw_only(),
                "out"_a = nb::none(),
                "JVP of point action: (batch, 7), (batch, 3), (batch, 6), (batch, 3) -> (batch, "
                "3).");
            m.def(
                "se3_act_vjp",
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& y_bar) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, point, "point");
                    require_same_batch(n, y_bar, "y_bar");
                    auto tau_bar = matrix_output<T>(nb::none(), n, 6);
                    auto point_bar = matrix_output<T>(nb::none(), n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [dtau, dpoint] = unpack_pose(pose.data() + 7 * i)
                                                        .act_vjp(unpack_vec3(point.data() + 3 * i),
                                                            unpack_vec3(y_bar.data() + 3 * i));
                        pack_twist(dtau, tau_bar.data + 6 * i);
                        pack_vec3(dpoint, point_bar.data + 3 * i);
                    }
                    return nb::make_tuple(tau_bar.object, point_bar.object);
                },
                "pose"_a, "point"_a, "y_bar"_a,
                "VJP of point action: (batch, 7), (batch, 3), (batch, 3) cotangent -> (tau_bar, "
                "point_bar), (batch, 6) and (batch, 3).");

            // ---- adjoint --------------------------------------------------------------------
            m.def(
                "se3_adjoint",
                [](const In2<T>& pose, const In2<T>& twist, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, twist, "twist");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(unpack_pose(pose.data() + 7 * i)
                                       .adjoint(unpack_twist(twist.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "pose"_a, "twist"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched adjoint action: (batch, 7), (batch, 6) -> (batch, 6).");
            m.def(
                "se3_adjoint_transpose",
                [](const In2<T>& pose, const In2<T>& cotangent, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    require_same_batch(n, cotangent, "cotangent");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(unpack_pose(pose.data() + 7 * i)
                                       .adjoint_transpose(unpack_twist(cotangent.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "pose"_a, "cotangent"_a, nb::kw_only(), "out"_a = nb::none(),
                "Transpose of the adjoint action: (batch, 7), (batch, 6) -> (batch, 6).");

            // ---- logarithm: the plain SE(3) logarithm when `other` is omitted, the relative
            // ---- logarithm log(other^-1 pose) when it is given (log6(p) == log6(p, identity)) --
            m.def(
                "se3_log6",
                [](const In2<T>& pose, const std::optional<In2<T>>& other, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    auto result = matrix_output<T>(out, n, 6);
                    if (other) {
                        require_same_batch(n, *other, "other");
                        for (std::size_t i = 0; i < n; ++i) {
                            pack_twist(articulus::SE3<T>::log(unpack_pose(pose.data() + 7 * i),
                                           unpack_pose(other->data() + 7 * i)),
                                result.data + 6 * i);
                        }
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            pack_twist(unpack_pose(pose.data() + 7 * i).log(), result.data + 6 * i);
                        }
                    }
                    return result.object;
                },
                "pose"_a, "other"_a = nb::none(), nb::kw_only(), "out"_a = nb::none(),
                "The SE(3) logarithm: (batch, 7) -> (batch, 6). With `other`, the relative "
                "logarithm log(other^-1 pose) instead (log6(p) == log6(p, identity)).");
            m.def(
                "se3_log6_jvp",
                [](const In2<T>& p, const In2<T>& q, const In2<T>& delta_p, const In2<T>& delta_q,
                    const nb::object& out) {
                    const std::size_t n = batch_size(p, 7, "p");
                    require_same_batch(n, q, "q");
                    require_same_batch(n, delta_p, "delta_p");
                    require_same_batch(n, delta_q, "delta_q");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist(
                            articulus::SE3<T>::log_jvp(unpack_pose(p.data() + 7 * i),
                                unpack_pose(q.data() + 7 * i), unpack_twist(delta_p.data() + 6 * i),
                                unpack_twist(delta_q.data() + 6 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "p"_a, "q"_a, "delta_p"_a, "delta_q"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of se3_log6: (batch, 7), (batch, 7), (batch, 6), (batch, 6) -> (batch, 6).");
            m.def(
                "se3_log6_vjp",
                [](const In2<T>& p, const In2<T>& q, const In2<T>& r_bar) {
                    const std::size_t n = batch_size(p, 7, "p");
                    require_same_batch(n, q, "q");
                    require_same_batch(n, r_bar, "r_bar");
                    auto p_bar = matrix_output<T>(nb::none(), n, 6);
                    auto q_bar = matrix_output<T>(nb::none(), n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [dp, dq]
                            = articulus::SE3<T>::log_vjp(unpack_pose(p.data() + 7 * i),
                                unpack_pose(q.data() + 7 * i), unpack_twist(r_bar.data() + 6 * i));
                        pack_twist(dp, p_bar.data + 6 * i);
                        pack_twist(dq, q_bar.data + 6 * i);
                    }
                    return nb::make_tuple(p_bar.object, q_bar.object);
                },
                "p"_a, "q"_a, "r_bar"_a,
                "VJP of se3_log6: (batch, 7), (batch, 7), (batch, 6) cotangent -> (p_bar, q_bar), "
                "each (batch, 6).");
            m.def(
                "se3_log6_jacobian",
                [](const In2<T>& pose) {
                    const std::size_t n = batch_size(pose, 7, "pose");
                    Owned<T> result(n * 36);
                    for (std::size_t i = 0; i < n; ++i) {
                        unpack_pose(pose.data() + 7 * i).log_right_jacobian(result.data() + 36 * i);
                    }
                    return make_tensor(result, n, 6, 6);
                },
                "pose"_a,
                "Dense 6x6 right Jacobian of the SE(3) logarithm, row-major angular-first: "
                "(batch, 7) -> (batch, 6, 6).");

            // ================================================================================
            // SO(3): pose = quaternion[w,x,y,z] (batch, 4); tangent/cotangent = (batch, 3).
            // ================================================================================
            m.def(
                "so3_exp",
                [](const In2<T>& xi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 3, "xi");
                    auto result = matrix_output<T>(out, n, 4);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_so3(articulus::SO3<T>::exp(unpack_vec3(xi.data() + 3 * i)),
                            result.data + 4 * i);
                    }
                    return result.object;
                },
                "xi"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched SO(3) exponential: (batch, 3) -> (batch, 4) quaternions.");
            m.def(
                "so3_exp_jvp",
                [](const In2<T>& xi, const In2<T>& dxi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 3, "xi");
                    require_same_batch(n, dxi, "dxi");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(
                            articulus::SO3<T>::exp_right_jacobian_action(
                                unpack_vec3(xi.data() + 3 * i), unpack_vec3(dxi.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of so3_exp: (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "so3_exp_vjp",
                [](const In2<T>& xi, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 3, "xi");
                    require_same_batch(n, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(articulus::SO3<T>::exp_right_jacobian_transpose_action(
                                      unpack_vec3(xi.data() + 3 * i),
                                      unpack_vec3(tau_bar.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of so3_exp: (batch, 3), (batch, 3) cotangent -> (batch, 3) cotangent on xi.");
            m.def(
                "so3_gram_schmidt",
                [](const In2<T>& z, const nb::object& out) {
                    const std::size_t n = batch_size(z, 6, "z");
                    auto result = matrix_output<T>(out, n, 4);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_so3(articulus::SO3<T>::from_gram_schmidt(
                                     unpack_rotation_gram_schmidt(z.data() + 6 * i)),
                            result.data + 4 * i);
                    }
                    return result.object;
                },
                "z"_a, nb::kw_only(), "out"_a = nb::none(),
                "The 6D-rotation Gram-Schmidt decoder: (batch, 6) z=(a,b) -> (batch, 4) "
                "quaternions.");
            m.def(
                "so3_gram_schmidt_jvp",
                [](const In2<T>& z, const In2<T>& dz, const nb::object& out) {
                    const std::size_t n = batch_size(z, 6, "z");
                    require_same_batch(n, dz, "dz");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(articulus::SO3<T>::from_gram_schmidt_jvp(
                                      unpack_rotation_gram_schmidt(z.data() + 6 * i),
                                      unpack_rotation_gram_schmidt(dz.data() + 6 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "z"_a, "dz"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of so3_gram_schmidt: (batch, 6), (batch, 6) -> (batch, 3).");
            m.def(
                "so3_gram_schmidt_vjp",
                [](const In2<T>& z, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(z, 6, "z");
                    require_same_batch(n, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, 6);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_rotation_gram_schmidt(
                            articulus::SO3<T>::from_gram_schmidt_vjp(
                                unpack_rotation_gram_schmidt(z.data() + 6 * i),
                                unpack_vec3(tau_bar.data() + 3 * i)),
                            result.data + 6 * i);
                    }
                    return result.object;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of so3_gram_schmidt: (batch, 6), (batch, 3) cotangent -> (batch, 6) "
                "cotangent on z.");
            m.def(
                "so3_log3",
                [](const In2<T>& pose, const std::optional<In2<T>>& other, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    auto result = matrix_output<T>(out, n, 3);
                    if (other) {
                        require_same_batch(n, *other, "other");
                        for (std::size_t i = 0; i < n; ++i) {
                            pack_vec3(articulus::SO3<T>::log(unpack_so3(pose.data() + 4 * i),
                                          unpack_so3(other->data() + 4 * i)),
                                result.data + 3 * i);
                        }
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            pack_vec3(unpack_so3(pose.data() + 4 * i).log(), result.data + 3 * i);
                        }
                    }
                    return result.object;
                },
                "pose"_a, "other"_a = nb::none(), nb::kw_only(), "out"_a = nb::none(),
                "The SO(3) logarithm: (batch, 4) -> (batch, 3). With `other`, the relative "
                "logarithm log(other^-1 pose) instead (log3(p) == log3(p, identity)).");
            m.def(
                "so3_log3_jvp",
                [](const In2<T>& p, const In2<T>& q, const In2<T>& delta_p, const In2<T>& delta_q,
                    const nb::object& out) {
                    const std::size_t n = batch_size(p, 4, "p");
                    require_same_batch(n, q, "q");
                    require_same_batch(n, delta_p, "delta_p");
                    require_same_batch(n, delta_q, "delta_q");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(
                            articulus::SO3<T>::log_jvp(unpack_so3(p.data() + 4 * i),
                                unpack_so3(q.data() + 4 * i), unpack_vec3(delta_p.data() + 3 * i),
                                unpack_vec3(delta_q.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "p"_a, "q"_a, "delta_p"_a, "delta_q"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of so3_log3: (batch, 4), (batch, 4), (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "so3_log3_vjp",
                [](const In2<T>& p, const In2<T>& q, const In2<T>& r_bar) {
                    const std::size_t n = batch_size(p, 4, "p");
                    require_same_batch(n, q, "q");
                    require_same_batch(n, r_bar, "r_bar");
                    auto p_bar = matrix_output<T>(nb::none(), n, 3);
                    auto q_bar = matrix_output<T>(nb::none(), n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [dp, dq]
                            = articulus::SO3<T>::log_vjp(unpack_so3(p.data() + 4 * i),
                                unpack_so3(q.data() + 4 * i), unpack_vec3(r_bar.data() + 3 * i));
                        pack_vec3(dp, p_bar.data + 3 * i);
                        pack_vec3(dq, q_bar.data + 3 * i);
                    }
                    return nb::make_tuple(p_bar.object, q_bar.object);
                },
                "p"_a, "q"_a, "r_bar"_a,
                "VJP of so3_log3: (batch, 4), (batch, 4), (batch, 3) cotangent -> (p_bar, q_bar), "
                "each (batch, 3).");
            m.def(
                "so3_compose",
                [](const In2<T>& a, const In2<T>& b, const nb::object& out) {
                    const std::size_t n = batch_size(a, 4, "a");
                    require_same_batch(n, b, "b");
                    auto result = matrix_output<T>(out, n, 4);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_so3(unpack_so3(a.data() + 4 * i) * unpack_so3(b.data() + 4 * i),
                            result.data + 4 * i);
                    }
                    return result.object;
                },
                "a"_a, "b"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched rotation composition: (batch, 4), (batch, 4) -> (batch, 4).");
            m.def(
                "so3_compose_jvp",
                [](const In2<T>& b, const In2<T>& delta_a, const In2<T>& delta_b,
                    const nb::object& out) {
                    const std::size_t n = batch_size(b, 4, "b");
                    require_same_batch(n, delta_a, "delta_a");
                    require_same_batch(n, delta_b, "delta_b");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(articulus::SO3<T>::compose_jvp(unpack_so3(b.data() + 4 * i),
                                      unpack_vec3(delta_a.data() + 3 * i),
                                      unpack_vec3(delta_b.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "b"_a, "delta_a"_a, "delta_b"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of composition (depends only on b): (batch, 4), (batch, 3), (batch, 3) -> "
                "(batch, 3).");
            m.def(
                "so3_compose_vjp",
                [](const In2<T>& b, const In2<T>& cotangent) {
                    const std::size_t n = batch_size(b, 4, "b");
                    require_same_batch(n, cotangent, "cotangent");
                    auto a_bar = matrix_output<T>(nb::none(), n, 3);
                    auto b_bar = matrix_output<T>(nb::none(), n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [da, db] = articulus::SO3<T>::compose_vjp(
                            unpack_so3(b.data() + 4 * i), unpack_vec3(cotangent.data() + 3 * i));
                        pack_vec3(da, a_bar.data + 3 * i);
                        pack_vec3(db, b_bar.data + 3 * i);
                    }
                    return nb::make_tuple(a_bar.object, b_bar.object);
                },
                "b"_a, "cotangent"_a,
                "VJP of composition: (batch, 4), (batch, 3) cotangent -> (a_bar, b_bar), each "
                "(batch, 3).");
            m.def(
                "so3_inverse",
                [](const In2<T>& pose, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    auto result = matrix_output<T>(out, n, 4);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_so3(unpack_so3(pose.data() + 4 * i).inverse(), result.data + 4 * i);
                    }
                    return result.object;
                },
                "pose"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched rotation inverse: (batch, 4) -> (batch, 4).");
            m.def(
                "so3_inverse_jvp",
                [](const In2<T>& pose, const In2<T>& delta_tau, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, delta_tau, "delta_tau");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(unpack_so3(pose.data() + 4 * i)
                                      .inverse_jvp(unpack_vec3(delta_tau.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "delta_tau"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of inverse: (batch, 4), (batch, 3) -> (batch, 3).");
            m.def(
                "so3_inverse_vjp",
                [](const In2<T>& pose, const In2<T>& y_bar, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, y_bar, "y_bar");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(unpack_so3(pose.data() + 4 * i)
                                      .inverse_vjp(unpack_vec3(y_bar.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "y_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of inverse: (batch, 4), (batch, 3) cotangent -> (batch, 3) cotangent on tau.");
            m.def(
                "so3_act",
                [](const In2<T>& pose, const In2<T>& point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, point, "point");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(
                            unpack_so3(pose.data() + 4 * i).act(unpack_vec3(point.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "point"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched point action: (batch, 4), (batch, 3) -> (batch, 3).");
            m.def(
                "so3_act_jvp",
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& delta_tau,
                    const In2<T>& delta_point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, point, "point");
                    require_same_batch(n, delta_tau, "delta_tau");
                    require_same_batch(n, delta_point, "delta_point");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(unpack_so3(pose.data() + 4 * i)
                                      .act_jvp(unpack_vec3(point.data() + 3 * i),
                                          unpack_vec3(delta_tau.data() + 3 * i),
                                          unpack_vec3(delta_point.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "point"_a, "delta_tau"_a, "delta_point"_a, nb::kw_only(),
                "out"_a = nb::none(),
                "JVP of point action: (batch, 4), (batch, 3), (batch, 3), (batch, 3) -> (batch, "
                "3).");
            m.def(
                "so3_act_vjp",
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& y_bar) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, point, "point");
                    require_same_batch(n, y_bar, "y_bar");
                    auto tau_bar = matrix_output<T>(nb::none(), n, 3);
                    auto point_bar = matrix_output<T>(nb::none(), n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [dtau, dpoint] = unpack_so3(pose.data() + 4 * i)
                                                        .act_vjp(unpack_vec3(point.data() + 3 * i),
                                                            unpack_vec3(y_bar.data() + 3 * i));
                        pack_vec3(dtau, tau_bar.data + 3 * i);
                        pack_vec3(dpoint, point_bar.data + 3 * i);
                    }
                    return nb::make_tuple(tau_bar.object, point_bar.object);
                },
                "pose"_a, "point"_a, "y_bar"_a,
                "VJP of point action: (batch, 4), (batch, 3), (batch, 3) cotangent -> (tau_bar, "
                "point_bar), each (batch, 3).");
            m.def(
                "so3_adjoint",
                [](const In2<T>& pose, const In2<T>& twist, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, twist, "twist");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(unpack_so3(pose.data() + 4 * i)
                                      .adjoint(unpack_vec3(twist.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "twist"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched adjoint action: (batch, 4), (batch, 3) -> (batch, 3).");
            m.def(
                "so3_adjoint_transpose",
                [](const In2<T>& pose, const In2<T>& cotangent, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 4, "pose");
                    require_same_batch(n, cotangent, "cotangent");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec3(unpack_so3(pose.data() + 4 * i)
                                      .adjoint_transpose(unpack_vec3(cotangent.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "cotangent"_a, nb::kw_only(), "out"_a = nb::none(),
                "Transpose of the adjoint action: (batch, 4), (batch, 3) -> (batch, 3).");

            // ================================================================================
            // SE(2): pose = (angle, translation[2]) (batch, 3); tangent/cotangent = (batch, 3)
            // angular-first (angular, linear[2]).
            // ================================================================================
            m.def(
                "se2_exp",
                [](const In2<T>& xi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 3, "xi");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_se2(articulus::SE2<T>::exp(unpack_twist3(xi.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "xi"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched SE(2) exponential: (batch, 3) angular-first tangent -> (batch, 3) "
                "(angle, translation) poses.");
            m.def(
                "se2_exp_jvp",
                [](const In2<T>& xi, const In2<T>& dxi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 3, "xi");
                    require_same_batch(n, dxi, "dxi");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(articulus::SE2<T>::exp_right_jacobian_action(
                                        unpack_twist3(xi.data() + 3 * i),
                                        unpack_twist3(dxi.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of se2_exp: (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "se2_exp_vjp",
                [](const In2<T>& xi, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(xi, 3, "xi");
                    require_same_batch(n, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(articulus::SE2<T>::exp_right_jacobian_transpose_action(
                                        unpack_twist3(xi.data() + 3 * i),
                                        unpack_twist3(tau_bar.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of se2_exp: (batch, 3), (batch, 3) cotangent -> (batch, 3) cotangent on xi.");
            m.def(
                "se2_gram_schmidt",
                [](const In2<T>& z, const nb::object& out) {
                    const std::size_t n = batch_size(z, 4, "z");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_se2(articulus::SE2<T>::from_gram_schmidt(
                                     unpack_planar_gram_schmidt(z.data() + 4 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "z"_a, nb::kw_only(), "out"_a = nb::none(),
                "The planar Gram-Schmidt decoder: (batch, 4) z=(a,t) -> (batch, 3) (angle, "
                "translation) poses.");
            m.def(
                "se2_gram_schmidt_jvp",
                [](const In2<T>& z, const In2<T>& dz, const nb::object& out) {
                    const std::size_t n = batch_size(z, 4, "z");
                    require_same_batch(n, dz, "dz");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(articulus::SE2<T>::from_gram_schmidt_jvp(
                                        unpack_planar_gram_schmidt(z.data() + 4 * i),
                                        unpack_planar_gram_schmidt(dz.data() + 4 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "z"_a, "dz"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of se2_gram_schmidt: (batch, 4), (batch, 4) -> (batch, 3).");
            m.def(
                "se2_gram_schmidt_vjp",
                [](const In2<T>& z, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(z, 4, "z");
                    require_same_batch(n, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, 4);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_planar_gram_schmidt(articulus::SE2<T>::from_gram_schmidt_vjp(
                                                     unpack_planar_gram_schmidt(z.data() + 4 * i),
                                                     unpack_twist3(tau_bar.data() + 3 * i)),
                            result.data + 4 * i);
                    }
                    return result.object;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of se2_gram_schmidt: (batch, 4), (batch, 3) cotangent -> (batch, 4) "
                "cotangent on z.");
            m.def(
                "se2_log",
                [](const In2<T>& pose, const std::optional<In2<T>>& other, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    auto result = matrix_output<T>(out, n, 3);
                    if (other) {
                        require_same_batch(n, *other, "other");
                        for (std::size_t i = 0; i < n; ++i) {
                            pack_twist3(articulus::SE2<T>::log(unpack_se2(pose.data() + 3 * i),
                                            unpack_se2(other->data() + 3 * i)),
                                result.data + 3 * i);
                        }
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            pack_twist3(unpack_se2(pose.data() + 3 * i).log(), result.data + 3 * i);
                        }
                    }
                    return result.object;
                },
                "pose"_a, "other"_a = nb::none(), nb::kw_only(), "out"_a = nb::none(),
                "The SE(2) logarithm: (batch, 3) -> (batch, 3). With `other`, the relative "
                "logarithm log(other^-1 pose) instead (log(p) == log(p, identity)).");
            m.def(
                "se2_log_jvp",
                [](const In2<T>& p, const In2<T>& q, const In2<T>& delta_p, const In2<T>& delta_q,
                    const nb::object& out) {
                    const std::size_t n = batch_size(p, 3, "p");
                    require_same_batch(n, q, "q");
                    require_same_batch(n, delta_p, "delta_p");
                    require_same_batch(n, delta_q, "delta_q");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(
                            articulus::SE2<T>::log_jvp(unpack_se2(p.data() + 3 * i),
                                unpack_se2(q.data() + 3 * i), unpack_twist3(delta_p.data() + 3 * i),
                                unpack_twist3(delta_q.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "p"_a, "q"_a, "delta_p"_a, "delta_q"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of se2_log: (batch, 3), (batch, 3), (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "se2_log_vjp",
                [](const In2<T>& p, const In2<T>& q, const In2<T>& r_bar) {
                    const std::size_t n = batch_size(p, 3, "p");
                    require_same_batch(n, q, "q");
                    require_same_batch(n, r_bar, "r_bar");
                    auto p_bar = matrix_output<T>(nb::none(), n, 3);
                    auto q_bar = matrix_output<T>(nb::none(), n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [dp, dq]
                            = articulus::SE2<T>::log_vjp(unpack_se2(p.data() + 3 * i),
                                unpack_se2(q.data() + 3 * i), unpack_twist3(r_bar.data() + 3 * i));
                        pack_twist3(dp, p_bar.data + 3 * i);
                        pack_twist3(dq, q_bar.data + 3 * i);
                    }
                    return nb::make_tuple(p_bar.object, q_bar.object);
                },
                "p"_a, "q"_a, "r_bar"_a,
                "VJP of se2_log: (batch, 3), (batch, 3), (batch, 3) cotangent -> (p_bar, q_bar), "
                "each (batch, 3).");
            m.def(
                "se2_compose",
                [](const In2<T>& a, const In2<T>& b, const nb::object& out) {
                    const std::size_t n = batch_size(a, 3, "a");
                    require_same_batch(n, b, "b");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_se2(unpack_se2(a.data() + 3 * i) * unpack_se2(b.data() + 3 * i),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "a"_a, "b"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched pose composition: (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "se2_compose_jvp",
                [](const In2<T>& b, const In2<T>& delta_a, const In2<T>& delta_b,
                    const nb::object& out) {
                    const std::size_t n = batch_size(b, 3, "b");
                    require_same_batch(n, delta_a, "delta_a");
                    require_same_batch(n, delta_b, "delta_b");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(articulus::SE2<T>::compose_jvp(unpack_se2(b.data() + 3 * i),
                                        unpack_twist3(delta_a.data() + 3 * i),
                                        unpack_twist3(delta_b.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "b"_a, "delta_a"_a, "delta_b"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of composition (depends only on b): (batch, 3), (batch, 3), (batch, 3) -> "
                "(batch, 3).");
            m.def(
                "se2_compose_vjp",
                [](const In2<T>& b, const In2<T>& cotangent) {
                    const std::size_t n = batch_size(b, 3, "b");
                    require_same_batch(n, cotangent, "cotangent");
                    auto a_bar = matrix_output<T>(nb::none(), n, 3);
                    auto b_bar = matrix_output<T>(nb::none(), n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [da, db] = articulus::SE2<T>::compose_vjp(
                            unpack_se2(b.data() + 3 * i), unpack_twist3(cotangent.data() + 3 * i));
                        pack_twist3(da, a_bar.data + 3 * i);
                        pack_twist3(db, b_bar.data + 3 * i);
                    }
                    return nb::make_tuple(a_bar.object, b_bar.object);
                },
                "b"_a, "cotangent"_a,
                "VJP of composition: (batch, 3), (batch, 3) cotangent -> (a_bar, b_bar), each "
                "(batch, 3).");
            m.def(
                "se2_inverse",
                [](const In2<T>& pose, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_se2(unpack_se2(pose.data() + 3 * i).inverse(), result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched pose inverse: (batch, 3) -> (batch, 3).");
            m.def(
                "se2_inverse_jvp",
                [](const In2<T>& pose, const In2<T>& delta_tau, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, delta_tau, "delta_tau");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(unpack_se2(pose.data() + 3 * i)
                                        .inverse_jvp(unpack_twist3(delta_tau.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "delta_tau"_a, nb::kw_only(), "out"_a = nb::none(),
                "JVP of inverse: (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "se2_inverse_vjp",
                [](const In2<T>& pose, const In2<T>& y_bar, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, y_bar, "y_bar");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(unpack_se2(pose.data() + 3 * i)
                                        .inverse_vjp(unpack_twist3(y_bar.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "y_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                "VJP of inverse: (batch, 3), (batch, 3) cotangent -> (batch, 3) cotangent on tau.");
            m.def(
                "se2_act",
                [](const In2<T>& pose, const In2<T>& point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, point, "point");
                    auto result = matrix_output<T>(out, n, 2);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec2(
                            unpack_se2(pose.data() + 3 * i).act(unpack_vec2(point.data() + 2 * i)),
                            result.data + 2 * i);
                    }
                    return result.object;
                },
                "pose"_a, "point"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched point action: (batch, 3), (batch, 2) -> (batch, 2).");
            m.def(
                "se2_act_jvp",
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& delta_tau,
                    const In2<T>& delta_point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, point, "point");
                    require_same_batch(n, delta_tau, "delta_tau");
                    require_same_batch(n, delta_point, "delta_point");
                    auto result = matrix_output<T>(out, n, 2);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_vec2(unpack_se2(pose.data() + 3 * i)
                                      .act_jvp(unpack_vec2(point.data() + 2 * i),
                                          unpack_twist3(delta_tau.data() + 3 * i),
                                          unpack_vec2(delta_point.data() + 2 * i)),
                            result.data + 2 * i);
                    }
                    return result.object;
                },
                "pose"_a, "point"_a, "delta_tau"_a, "delta_point"_a, nb::kw_only(),
                "out"_a = nb::none(),
                "JVP of point action: (batch, 3), (batch, 2), (batch, 3), (batch, 2) -> (batch, "
                "2).");
            m.def(
                "se2_act_vjp",
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& y_bar) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, point, "point");
                    require_same_batch(n, y_bar, "y_bar");
                    auto tau_bar = matrix_output<T>(nb::none(), n, 3);
                    auto point_bar = matrix_output<T>(nb::none(), n, 2);
                    for (std::size_t i = 0; i < n; ++i) {
                        const auto [dtau, dpoint] = unpack_se2(pose.data() + 3 * i)
                                                        .act_vjp(unpack_vec2(point.data() + 2 * i),
                                                            unpack_vec2(y_bar.data() + 2 * i));
                        pack_twist3(dtau, tau_bar.data + 3 * i);
                        pack_vec2(dpoint, point_bar.data + 2 * i);
                    }
                    return nb::make_tuple(tau_bar.object, point_bar.object);
                },
                "pose"_a, "point"_a, "y_bar"_a,
                "VJP of point action: (batch, 3), (batch, 2), (batch, 2) cotangent -> (tau_bar, "
                "point_bar), (batch, 3) and (batch, 2).");
            m.def(
                "se2_adjoint",
                [](const In2<T>& pose, const In2<T>& twist, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, twist, "twist");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(unpack_se2(pose.data() + 3 * i)
                                        .adjoint(unpack_twist3(twist.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "twist"_a, nb::kw_only(), "out"_a = nb::none(),
                "Batched adjoint action: (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "se2_adjoint_transpose",
                [](const In2<T>& pose, const In2<T>& cotangent, const nb::object& out) {
                    const std::size_t n = batch_size(pose, 3, "pose");
                    require_same_batch(n, cotangent, "cotangent");
                    auto result = matrix_output<T>(out, n, 3);
                    for (std::size_t i = 0; i < n; ++i) {
                        pack_twist3(unpack_se2(pose.data() + 3 * i)
                                        .adjoint_transpose(unpack_twist3(cotangent.data() + 3 * i)),
                            result.data + 3 * i);
                    }
                    return result.object;
                },
                "pose"_a, "cotangent"_a, nb::kw_only(), "out"_a = nb::none(),
                "Transpose of the adjoint action: (batch, 3), (batch, 3) -> (batch, 3).");
            m.def(
                "_jvp_group",
                [](int group, int op, const In2<T>& in0, const std::optional<In2<T>>& in1,
                    const std::optional<In2<T>>& d0, const std::optional<In2<T>>& d1, int count) {
                    require(count >= 1, "tangent_group must be >= 1");
                    require(group >= 0 && group <= 2, "invalid manifold group");
                    require(op >= 0 && op <= 6, "invalid manifold operation");
                    // (V, D, P, Z) per group: se3=(7,6,3,9), so3=(4,3,3,6), se2=(3,3,2,4).
                    constexpr std::size_t dims[3][4]
                        = { { 7, 6, 3, 9 }, { 4, 3, 3, 6 }, { 3, 3, 2, 4 } };
                    const std::size_t V = dims[group][0], D = dims[group][1], P = dims[group][2],
                                      Z = dims[group][3];
                    const std::size_t n = in0.shape(0);
                    const std::size_t rows = n * static_cast<std::size_t>(count);
                    const auto jop = static_cast<articulus::manifold_detail::JvpGroupOp>(op);
                    std::size_t out_p_cols = V, out_t_cols = D;
                    if (jop == articulus::manifold_detail::JvpGroupOp::act) {
                        out_p_cols = P;
                        out_t_cols = P;
                    } else if (jop == articulus::manifold_detail::JvpGroupOp::log) {
                        out_p_cols = D;
                        out_t_cols = D;
                    }
                    // Validate input column counts.
                    const std::size_t in0_cols = jop == articulus::manifold_detail::JvpGroupOp::exp
                        ? D
                        : jop == articulus::manifold_detail::JvpGroupOp::gram_schmidt ? Z
                                                                                      : V;
                    require(in0.shape(1) == in0_cols, "in0 has wrong trailing dimension");
                    if (in1) {
                        require(in1->shape(0) == n, "in1 batch size does not match");
                    }
                    if (d0) {
                        require(d0->shape(0) == rows, "d0 batch size does not match");
                    }
                    if (d1) {
                        require(d1->shape(0) == rows, "d1 batch size does not match");
                    }
                    auto primal = matrix_output<T>(nb::none(), n, out_p_cols);
                    auto tangent = matrix_output<T>(nb::none(), rows, out_t_cols);
                    const T* p0 = in0.data();
                    const T* p1 = in1 ? in1->data() : nullptr;
                    const T* t0 = d0 ? d0->data() : nullptr;
                    const T* t1 = d1 ? d1->data() : nullptr;
                    if (group == 0) {
                        for (std::size_t i = 0; i < n; ++i) {
                            articulus::manifold_detail::se3_jvp_group_elem(
                                jop, i, count, primal.data, tangent.data, p0, p1, t0, t1);
                        }
                    } else if (group == 1) {
                        for (std::size_t i = 0; i < n; ++i) {
                            articulus::manifold_detail::so3_jvp_group_elem(
                                jop, i, count, primal.data, tangent.data, p0, p1, t0, t1);
                        }
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            articulus::manifold_detail::se2_jvp_group_elem(
                                jop, i, count, primal.data, tangent.data, p0, p1, t0, t1);
                        }
                    }
                    return nb::make_tuple(primal.object, tangent.object);
                },
                "group"_a, "op"_a, "in0"_a, "in1"_a = nb::none(), "d0"_a = nb::none(),
                "d1"_a = nb::none(), "count"_a = 1,
                "Fused primal + multi-tangent JVP for manifold operations.");
        }

    } // namespace

    void bind_manifold(nb::module_& m)
    {
        auto manifold = m.def_submodule("manifold",
            "Model-free, batched SE(3), SO(3), and SE(2) pose algebra: primal operations and their "
            "analytic, matrix-free JVPs/VJPs, for building differentiable "
            "pose-valued layers (see articulus.torch).");
        bind_precision<double>(manifold);
        bind_precision<float>(manifold);
    }

} // namespace articulus_py
