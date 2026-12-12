#include "common.hpp"

#include <articulus/manifold/jvp_group.hpp>
#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>

#include <deque>
#include <string>

namespace articulus_py
{

    namespace
    {

        // Nanobind retains the `const char*` pointers passed for names and docstrings for the
        // lifetime of the module; intern dynamic strings into an intentionally leaked deque so
        // their storage remains valid through interpreter teardown.
        const char* intern_str(std::string text)
        {
            static auto& pool = *new std::deque<std::string>();
            pool.push_back(std::move(text));
            return pool.back().c_str();
        }

        // Packing/unpacking matches the SE(3)/free-joint configuration layout documented in
        // docs/concepts/configurations.md: a pose is (quaternion[w,x,y,z], translation[3]), a twist
        // (and every tangent/cotangent on a pose) is (angular[3], linear[3]) -- the same
        // angular-first order as every other spatial vector in the library.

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

        template <class T> articulus::Vec2<T> unpack_vec2(const T* p) { return { p[0], p[1] }; }

        template <class T> void pack_vec2(const articulus::Vec2<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
        }

        template <class T> struct Se3Traits
        {
            using Scalar = T;
            using Group = articulus::SE3<T>;
            using Tangent = articulus::Twist6<T>;
            using Point = articulus::Vec3<T>;
            using GramSchmidt = articulus::GramSchmidtTangent<T>;

            static constexpr std::size_t value_cols = 7;
            static constexpr std::size_t tangent_cols = 6;
            static constexpr std::size_t point_cols = 3;
            static constexpr std::size_t gs_cols = 9;
            static constexpr bool has_log_jacobian = true;

            static constexpr const char* prefix = "se3";
            static constexpr const char* label = "SE(3)";
            static constexpr const char* log_suffix = "log6";
            static constexpr const char* value_desc = "(quaternion, translation) poses";
            static constexpr const char* gs_desc = "The 6D-rotation-plus-translation decoder: "
                                                   "(batch, 9) z=(a,b,t) -> (batch, 7) poses. "
                                                   "Ill-conditioned when a is near zero, or a and "
                                                   "b are nearly collinear; NaN where the rotation "
                                                   "is undefined (a zero, or b parallel to a).";

            static Group unpack_value(const T* q)
            {
                const articulus::Quaternion<T> quaternion { q[0], q[1], q[2], q[3] };
                return { articulus::SO3<T>(quaternion.matrix()), { q[4], q[5], q[6] } };
            }

            static void pack_value(const Group& pose, T* out)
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

            static Tangent unpack_tangent(const T* t)
            {
                return { { t[0], t[1], t[2] }, { t[3], t[4], t[5] } };
            }

            static void pack_tangent(const Tangent& twist, T* out)
            {
                out[0] = twist.angular.x;
                out[1] = twist.angular.y;
                out[2] = twist.angular.z;
                out[3] = twist.linear.x;
                out[4] = twist.linear.y;
                out[5] = twist.linear.z;
            }

            static Point unpack_point(const T* p) { return unpack_vec3(p); }

            static void pack_point(const Point& v, T* out) { pack_vec3(v, out); }

            static GramSchmidt unpack_gs(const T* z)
            {
                return { unpack_vec3(z), unpack_vec3(z + 3), unpack_vec3(z + 6) };
            }

            static void pack_gs(const GramSchmidt& z, T* out)
            {
                pack_vec3(z.a, out);
                pack_vec3(z.b, out + 3);
                pack_vec3(z.t, out + 6);
            }
        };

        template <class T> struct So3Traits
        {
            using Scalar = T;
            using Group = articulus::SO3<T>;
            using Tangent = articulus::Vec3<T>;
            using Point = articulus::Vec3<T>;
            using GramSchmidt = articulus::RotationGramSchmidtTangent<T>;

            static constexpr std::size_t value_cols = 4;
            static constexpr std::size_t tangent_cols = 3;
            static constexpr std::size_t point_cols = 3;
            static constexpr std::size_t gs_cols = 6;
            static constexpr bool has_log_jacobian = false;

            static constexpr const char* prefix = "so3";
            static constexpr const char* label = "SO(3)";
            static constexpr const char* log_suffix = "log3";
            static constexpr const char* value_desc = "quaternion[w,x,y,z] rotations";
            static constexpr const char* gs_desc
                = "The 6D Gram-Schmidt rotation decoder: (batch, 6) z=(a,b) -> (batch, 4) "
                  "quaternions. Ill-conditioned when a is near zero, or a and b are nearly "
                  "collinear; NaN where the rotation is undefined (a zero, or b parallel to a).";

            static Group unpack_value(const T* q)
            {
                const articulus::Quaternion<T> quaternion { q[0], q[1], q[2], q[3] };
                return articulus::SO3<T>(quaternion.matrix());
            }

            static void pack_value(const Group& rotation, T* out)
            {
                const articulus::Quaternion<T> quaternion = rotation.quaternion();
                out[0] = quaternion.w;
                out[1] = quaternion.x;
                out[2] = quaternion.y;
                out[3] = quaternion.z;
            }

            static Tangent unpack_tangent(const T* t) { return unpack_vec3(t); }

            static void pack_tangent(const Tangent& v, T* out) { pack_vec3(v, out); }

            static Point unpack_point(const T* p) { return unpack_vec3(p); }

            static void pack_point(const Point& v, T* out) { pack_vec3(v, out); }

            static GramSchmidt unpack_gs(const T* z)
            {
                return { unpack_vec3(z), unpack_vec3(z + 3) };
            }

            static void pack_gs(const GramSchmidt& z, T* out)
            {
                pack_vec3(z.a, out);
                pack_vec3(z.b, out + 3);
            }
        };

        template <class T> struct Se2Traits
        {
            using Scalar = T;
            using Group = articulus::SE2<T>;
            using Tangent = articulus::Twist3<T>;
            using Point = articulus::Vec2<T>;
            using GramSchmidt = articulus::PlanarGramSchmidtTangent<T>;

            static constexpr std::size_t value_cols = 3;
            static constexpr std::size_t tangent_cols = 3;
            static constexpr std::size_t point_cols = 2;
            static constexpr std::size_t gs_cols = 4;
            static constexpr bool has_log_jacobian = false;

            static constexpr const char* prefix = "se2";
            static constexpr const char* label = "SE(2)";
            static constexpr const char* log_suffix = "log";
            static constexpr const char* value_desc = "(angle, translation) poses";
            static constexpr const char* gs_desc
                = "The planar Gram-Schmidt decoder: (batch, 4) z=(a,t) -> (batch, 3) (angle, "
                  "translation) poses.";

            static Group unpack_value(const T* q)
            {
                return { articulus::SO2<T>(q[0]), { q[1], q[2] } };
            }

            static void pack_value(const Group& pose, T* out)
            {
                out[0] = pose.rotation.angle;
                out[1] = pose.translation.x;
                out[2] = pose.translation.y;
            }

            static Tangent unpack_tangent(const T* t) { return { t[0], { t[1], t[2] } }; }

            static void pack_tangent(const Tangent& twist, T* out)
            {
                out[0] = twist.angular;
                out[1] = twist.linear.x;
                out[2] = twist.linear.y;
            }

            static Point unpack_point(const T* p) { return unpack_vec2(p); }

            static void pack_point(const Point& v, T* out) { pack_vec2(v, out); }

            static GramSchmidt unpack_gs(const T* z)
            {
                return { unpack_vec2(z), unpack_vec2(z + 2) };
            }

            static void pack_gs(const GramSchmidt& z, T* out)
            {
                pack_vec2(z.a, out);
                pack_vec2(z.t, out + 2);
            }
        };

        template <class T>
        std::size_t batch_size(const In2<T>& array, std::size_t cols, const char* name)
        {
            require(array.shape(1) == cols,
                std::string(name) + " must have shape (batch, " + std::to_string(cols) + ")");
            return array.shape(0);
        }

        template <class T>
        void require_matrix(
            std::size_t batch, std::size_t cols, const In2<T>& array, const char* name)
        {
            require(array.shape(0) == batch, std::string(name) + " batch size does not match");
            require(array.shape(1) == cols,
                std::string(name) + " must have shape (batch, " + std::to_string(cols) + ")");
        }

        template <class Function> void run_manifold(Function&& fn)
        {
            nb::gil_scoped_release release;
            fn();
        }

        std::string shape_str(std::size_t cols) { return "(batch, " + std::to_string(cols) + ")"; }

        template <class Traits> void bind_group(nb::module_& m)
        {
            using T = typename Traits::Scalar;
            using Group = typename Traits::Group;
            constexpr std::size_t V = Traits::value_cols;
            constexpr std::size_t D = Traits::tangent_cols;
            constexpr std::size_t P = Traits::point_cols;
            constexpr std::size_t Z = Traits::gs_cols;

            const auto name = [](const std::string& suffix) {
                return intern_str(std::string(Traits::prefix) + "_" + suffix);
            };
            const std::string sv = shape_str(V);
            const std::string sd = shape_str(D);
            const std::string sp = shape_str(P);
            const std::string sz = shape_str(Z);
            const std::string log_fn = std::string(Traits::prefix) + "_" + Traits::log_suffix;

            // ---- exponential decoder ---------------------------------------------------------
            m.def(
                name("exp"),
                [](const In2<T>& xi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, D, "xi");
                    auto result = matrix_output<T>(out, n, V);
                    const T* p_xi = xi.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_value(
                                Group::exp(Traits::unpack_tangent(p_xi + D * i)), p_out + V * i);
                        }
                    });
                    return result.object;
                },
                "xi"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str(std::string("Batched ") + Traits::label + " exponential: " + sd
                    + " angular-first tangent -> " + sv + " " + Traits::value_desc + "."));
            m.def(
                name("exp_jvp"),
                [](const In2<T>& xi, const In2<T>& dxi, const nb::object& out) {
                    const std::size_t n = batch_size(xi, D, "xi");
                    require_matrix(n, D, dxi, "dxi");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_xi = xi.data(), *p_dxi = dxi.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(Group::exp_right_jacobian_action(
                                                     Traits::unpack_tangent(p_xi + D * i),
                                                     Traits::unpack_tangent(p_dxi + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "xi"_a, "dxi"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str(std::string("JVP of ") + Traits::prefix + "_exp: " + sd + ", " + sd
                    + " -> " + sd + " body tangent."));
            m.def(
                name("exp_vjp"),
                [](const In2<T>& xi, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(xi, D, "xi");
                    require_matrix(n, D, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_xi = xi.data(), *p_bar = tau_bar.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(Group::exp_right_jacobian_transpose_action(
                                                     Traits::unpack_tangent(p_xi + D * i),
                                                     Traits::unpack_tangent(p_bar + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "xi"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str(std::string("VJP of ") + Traits::prefix + "_exp: " + sd + ", " + sd
                    + " cotangent -> " + sd + " cotangent on xi."));

            // ---- Gram-Schmidt decoder --------------------------------------------------------
            m.def(
                name("gram_schmidt"),
                [](const In2<T>& z, const nb::object& out) {
                    const std::size_t n = batch_size(z, Z, "z");
                    auto result = matrix_output<T>(out, n, V);
                    const T* p_z = z.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_value(
                                Group::from_gram_schmidt(Traits::unpack_gs(p_z + Z * i)),
                                p_out + V * i);
                        }
                    });
                    return result.object;
                },
                "z"_a, nb::kw_only(), "out"_a = nb::none(), Traits::gs_desc);
            m.def(
                name("gram_schmidt_jvp"),
                [](const In2<T>& z, const In2<T>& dz, const nb::object& out) {
                    const std::size_t n = batch_size(z, Z, "z");
                    require_matrix(n, Z, dz, "dz");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_z = z.data(), *p_dz = dz.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(
                                Group::from_gram_schmidt_jvp(Traits::unpack_gs(p_z + Z * i),
                                    Traits::unpack_gs(p_dz + Z * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "z"_a, "dz"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str(std::string("JVP of ") + Traits::prefix + "_gram_schmidt: " + sz + ", "
                    + sz + " -> " + sd + " body tangent."));
            m.def(
                name("gram_schmidt_vjp"),
                [](const In2<T>& z, const In2<T>& tau_bar, const nb::object& out) {
                    const std::size_t n = batch_size(z, Z, "z");
                    require_matrix(n, D, tau_bar, "tau_bar");
                    auto result = matrix_output<T>(out, n, Z);
                    const T *p_z = z.data(), *p_bar = tau_bar.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_gs(
                                Group::from_gram_schmidt_vjp(Traits::unpack_gs(p_z + Z * i),
                                    Traits::unpack_tangent(p_bar + D * i)),
                                p_out + Z * i);
                        }
                    });
                    return result.object;
                },
                "z"_a, "tau_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str(std::string("VJP of ") + Traits::prefix + "_gram_schmidt: " + sz + ", "
                    + sd + " cotangent -> " + sz + " cotangent on z."));

            // ---- composition -----------------------------------------------------------------
            m.def(
                name("compose"),
                [](const In2<T>& a, const In2<T>& b, const nb::object& out) {
                    const std::size_t n = batch_size(a, V, "a");
                    require_matrix(n, V, b, "b");
                    auto result = matrix_output<T>(out, n, V);
                    const T *p_a = a.data(), *p_b = b.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_value(Traits::unpack_value(p_a + V * i)
                                    * Traits::unpack_value(p_b + V * i),
                                p_out + V * i);
                        }
                    });
                    return result.object;
                },
                "a"_a, "b"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("Batched composition: " + sv + ", " + sv + " -> " + sv + "."));
            m.def(
                name("compose_jvp"),
                [](const In2<T>& b, const In2<T>& delta_a, const In2<T>& delta_b,
                    const nb::object& out) {
                    const std::size_t n = batch_size(b, V, "b");
                    require_matrix(n, D, delta_a, "delta_a");
                    require_matrix(n, D, delta_b, "delta_b");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_b = b.data(), *p_da = delta_a.data(), *p_db = delta_b.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(
                                Group::compose_jvp(Traits::unpack_value(p_b + V * i),
                                    Traits::unpack_tangent(p_da + D * i),
                                    Traits::unpack_tangent(p_db + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "b"_a, "delta_a"_a, "delta_b"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("JVP of composition (depends only on b): " + sv + ", " + sd + ", " + sd
                    + " -> " + sd + "."));
            m.def(
                name("compose_vjp"),
                [](const In2<T>& b, const In2<T>& cotangent) {
                    const std::size_t n = batch_size(b, V, "b");
                    require_matrix(n, D, cotangent, "cotangent");
                    auto a_bar = matrix_output<T>(nb::none(), n, D);
                    auto b_bar = matrix_output<T>(nb::none(), n, D);
                    const T *p_b = b.data(), *p_cot = cotangent.data();
                    T *p_ab = a_bar.data, *p_bb = b_bar.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            const auto [da, db]
                                = Group::compose_vjp(Traits::unpack_value(p_b + V * i),
                                    Traits::unpack_tangent(p_cot + D * i));
                            Traits::pack_tangent(da, p_ab + D * i);
                            Traits::pack_tangent(db, p_bb + D * i);
                        }
                    });
                    return nb::make_tuple(a_bar.object, b_bar.object);
                },
                "b"_a, "cotangent"_a,
                intern_str("VJP of composition: " + sv + ", " + sd
                    + " cotangent -> (a_bar, b_bar), each " + sd + "."));

            // ---- inverse ---------------------------------------------------------------------
            m.def(
                name("inverse"),
                [](const In2<T>& pose, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    auto result = matrix_output<T>(out, n, V);
                    const T* p_pose = pose.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_value(
                                Traits::unpack_value(p_pose + V * i).inverse(), p_out + V * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("Batched inverse: " + sv + " -> " + sv + "."));
            m.def(
                name("inverse_jvp"),
                [](const In2<T>& pose, const In2<T>& delta_tau, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, D, delta_tau, "delta_tau");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_pose = pose.data(), *p_dtau = delta_tau.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(
                                Traits::unpack_value(p_pose + V * i)
                                    .inverse_jvp(Traits::unpack_tangent(p_dtau + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, "delta_tau"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("JVP of inverse: " + sv + ", " + sd + " -> " + sd + "."));
            m.def(
                name("inverse_vjp"),
                [](const In2<T>& pose, const In2<T>& y_bar, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, D, y_bar, "y_bar");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_pose = pose.data(), *p_bar = y_bar.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(
                                Traits::unpack_value(p_pose + V * i)
                                    .inverse_vjp(Traits::unpack_tangent(p_bar + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, "y_bar"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("VJP of inverse: " + sv + ", " + sd + " cotangent -> " + sd
                    + " cotangent on tau."));

            // ---- point action ----------------------------------------------------------------
            m.def(
                name("act"),
                [](const In2<T>& pose, const In2<T>& point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, P, point, "point");
                    auto result = matrix_output<T>(out, n, P);
                    const T *p_pose = pose.data(), *p_pt = point.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_point(Traits::unpack_value(p_pose + V * i)
                                                   .act(Traits::unpack_point(p_pt + P * i)),
                                p_out + P * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, "point"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("Batched point action: " + sv + ", " + sp + " -> " + sp + "."));
            m.def(
                name("act_jvp"),
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& delta_tau,
                    const In2<T>& delta_point, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, P, point, "point");
                    require_matrix(n, D, delta_tau, "delta_tau");
                    require_matrix(n, P, delta_point, "delta_point");
                    auto result = matrix_output<T>(out, n, P);
                    const T *p_pose = pose.data(), *p_pt = point.data(), *p_dtau = delta_tau.data(),
                            *p_dpt = delta_point.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_point(Traits::unpack_value(p_pose + V * i)
                                                   .act_jvp(Traits::unpack_point(p_pt + P * i),
                                                       Traits::unpack_tangent(p_dtau + D * i),
                                                       Traits::unpack_point(p_dpt + P * i)),
                                p_out + P * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, "point"_a, "delta_tau"_a, "delta_point"_a, nb::kw_only(),
                "out"_a = nb::none(),
                intern_str("JVP of point action: " + sv + ", " + sp + ", " + sd + ", " + sp + " -> "
                    + sp + "."));
            m.def(
                name("act_vjp"),
                [](const In2<T>& pose, const In2<T>& point, const In2<T>& y_bar) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, P, point, "point");
                    require_matrix(n, P, y_bar, "y_bar");
                    auto tau_bar = matrix_output<T>(nb::none(), n, D);
                    auto point_bar = matrix_output<T>(nb::none(), n, P);
                    const T *p_pose = pose.data(), *p_pt = point.data(), *p_bar = y_bar.data();
                    T *p_tb = tau_bar.data, *p_pb = point_bar.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            const auto [dtau, dpoint]
                                = Traits::unpack_value(p_pose + V * i)
                                      .act_vjp(Traits::unpack_point(p_pt + P * i),
                                          Traits::unpack_point(p_bar + P * i));
                            Traits::pack_tangent(dtau, p_tb + D * i);
                            Traits::pack_point(dpoint, p_pb + P * i);
                        }
                    });
                    return nb::make_tuple(tau_bar.object, point_bar.object);
                },
                "pose"_a, "point"_a, "y_bar"_a,
                intern_str("VJP of point action: " + sv + ", " + sp + ", " + sp
                    + " cotangent -> (tau_bar, point_bar), " + sd + " and " + sp + "."));

            // ---- adjoint ---------------------------------------------------------------------
            m.def(
                name("adjoint"),
                [](const In2<T>& pose, const In2<T>& twist, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, D, twist, "twist");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_pose = pose.data(), *p_tw = twist.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(Traits::unpack_value(p_pose + V * i)
                                                     .adjoint(Traits::unpack_tangent(p_tw + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, "twist"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("Batched adjoint action: " + sv + ", " + sd + " -> " + sd + "."));
            m.def(
                name("adjoint_transpose"),
                [](const In2<T>& pose, const In2<T>& cotangent, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    require_matrix(n, D, cotangent, "cotangent");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_pose = pose.data(), *p_cot = cotangent.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(
                                Traits::unpack_value(p_pose + V * i)
                                    .adjoint_transpose(Traits::unpack_tangent(p_cot + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "pose"_a, "cotangent"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str(
                    "Transpose of the adjoint action: " + sv + ", " + sd + " -> " + sd + "."));

            // ---- logarithm -------------------------------------------------------------------
            m.def(
                name(Traits::log_suffix),
                [](const In2<T>& pose, const std::optional<In2<T>>& other, const nb::object& out) {
                    const std::size_t n = batch_size(pose, V, "pose");
                    if (other) {
                        require_matrix(n, V, *other, "other");
                    }
                    auto result = matrix_output<T>(out, n, D);
                    const T* p_pose = pose.data();
                    const T* p_other = other ? other->data() : nullptr;
                    T* p_out = result.data;
                    run_manifold([&] {
                        if (p_other != nullptr) {
                            for (std::size_t i = 0; i < n; ++i) {
                                Traits::pack_tangent(
                                    Group::log(Traits::unpack_value(p_pose + V * i),
                                        Traits::unpack_value(p_other + V * i)),
                                    p_out + D * i);
                            }
                        } else {
                            for (std::size_t i = 0; i < n; ++i) {
                                Traits::pack_tangent(
                                    Traits::unpack_value(p_pose + V * i).log(), p_out + D * i);
                            }
                        }
                    });
                    return result.object;
                },
                "pose"_a, "other"_a = nb::none(), nb::kw_only(), "out"_a = nb::none(),
                intern_str(std::string("The ") + Traits::label + " logarithm: " + sv + " -> " + sd
                    + ". With `other`, the relative logarithm log(other^-1 pose) instead."));
            m.def(
                name(std::string(Traits::log_suffix) + "_jvp"),
                [](const In2<T>& p, const In2<T>& q, const In2<T>& delta_p, const In2<T>& delta_q,
                    const nb::object& out) {
                    const std::size_t n = batch_size(p, V, "p");
                    require_matrix(n, V, q, "q");
                    require_matrix(n, D, delta_p, "delta_p");
                    require_matrix(n, D, delta_q, "delta_q");
                    auto result = matrix_output<T>(out, n, D);
                    const T *p_p = p.data(), *p_q = q.data(), *p_dp = delta_p.data(),
                            *p_dq = delta_q.data();
                    T* p_out = result.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            Traits::pack_tangent(Group::log_jvp(Traits::unpack_value(p_p + V * i),
                                                     Traits::unpack_value(p_q + V * i),
                                                     Traits::unpack_tangent(p_dp + D * i),
                                                     Traits::unpack_tangent(p_dq + D * i)),
                                p_out + D * i);
                        }
                    });
                    return result.object;
                },
                "p"_a, "q"_a, "delta_p"_a, "delta_q"_a, nb::kw_only(), "out"_a = nb::none(),
                intern_str("JVP of " + log_fn + ": " + sv + ", " + sv + ", " + sd + ", " + sd
                    + " -> " + sd + "."));
            m.def(
                name(std::string(Traits::log_suffix) + "_vjp"),
                [](const In2<T>& p, const In2<T>& q, const In2<T>& r_bar) {
                    const std::size_t n = batch_size(p, V, "p");
                    require_matrix(n, V, q, "q");
                    require_matrix(n, D, r_bar, "r_bar");
                    auto p_bar = matrix_output<T>(nb::none(), n, D);
                    auto q_bar = matrix_output<T>(nb::none(), n, D);
                    const T *p_p = p.data(), *p_q = q.data(), *p_rb = r_bar.data();
                    T *p_pb = p_bar.data, *p_qb = q_bar.data;
                    run_manifold([&] {
                        for (std::size_t i = 0; i < n; ++i) {
                            const auto [dp, dq] = Group::log_vjp(Traits::unpack_value(p_p + V * i),
                                Traits::unpack_value(p_q + V * i),
                                Traits::unpack_tangent(p_rb + D * i));
                            Traits::pack_tangent(dp, p_pb + D * i);
                            Traits::pack_tangent(dq, p_qb + D * i);
                        }
                    });
                    return nb::make_tuple(p_bar.object, q_bar.object);
                },
                "p"_a, "q"_a, "r_bar"_a,
                intern_str("VJP of " + log_fn + ": " + sv + ", " + sv + ", " + sd
                    + " cotangent -> (p_bar, q_bar), each " + sd + "."));

            if constexpr (Traits::has_log_jacobian) {
                m.def(
                    name(std::string(Traits::log_suffix) + "_jacobian"),
                    [](const In2<T>& pose) {
                        const std::size_t n = batch_size(pose, V, "pose");
                        Owned<T> result(n * D * D);
                        const T* p_pose = pose.data();
                        T* p_out = result.data();
                        run_manifold([&] {
                            for (std::size_t i = 0; i < n; ++i) {
                                Traits::unpack_value(p_pose + V * i)
                                    .log_right_jacobian(p_out + D * D * i);
                            }
                        });
                        return make_tensor(result, n, D, D);
                    },
                    "pose"_a,
                    "Dense 6x6 right Jacobian of the SE(3) logarithm, row-major angular-first: "
                    "(batch, 7) -> (batch, 6, 6).");
            }
        }

        template <class T> void bind_precision(nb::module_& m)
        {
            bind_group<Se3Traits<T>>(m);
            bind_group<So3Traits<T>>(m);
            bind_group<Se2Traits<T>>(m);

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
                    // Validate required operands and input column counts.
                    using Op = articulus::manifold_detail::JvpGroupOp;
                    const bool binary = jop == Op::compose || jop == Op::act || jop == Op::log
                        || jop == Op::integrate;
                    const std::size_t in0_cols = jop == Op::exp ? D
                        : jop == Op::gram_schmidt               ? Z
                                                                : V;
                    const std::size_t in1_cols = jop == Op::act ? P : jop == Op::integrate ? D : V;
                    const std::size_t d0_cols = jop == Op::gram_schmidt ? Z : D;
                    const std::size_t d1_cols = jop == Op::act ? P : D;
                    require(in0.shape(1) == in0_cols, "in0 has wrong trailing dimension");
                    if (binary) {
                        require(in1.has_value(), "in1 is required for this manifold operation");
                        require(in1->shape(0) == n, "in1 batch size does not match");
                        require(in1->shape(1) == in1_cols, "in1 has wrong trailing dimension");
                    } else {
                        require(d0.has_value(), "d0 is required for this manifold operation");
                    }
                    if (d0) {
                        require(d0->shape(0) == rows, "d0 batch size does not match");
                        require(d0->shape(1) == d0_cols, "d0 has wrong trailing dimension");
                    }
                    if (d1) {
                        require(d1->shape(0) == rows, "d1 batch size does not match");
                        require(d1->shape(1) == d1_cols, "d1 has wrong trailing dimension");
                    }
                    auto primal = matrix_output<T>(nb::none(), n, out_p_cols);
                    auto tangent = matrix_output<T>(nb::none(), rows, out_t_cols);
                    const T* p0 = in0.data();
                    const T* p1 = in1 ? in1->data() : nullptr;
                    const T* t0 = d0 ? d0->data() : nullptr;
                    const T* t1 = d1 ? d1->data() : nullptr;
                    T *out_p = primal.data, *out_t = tangent.data;
                    run_manifold([&] {
                        if (group == 0) {
                            for (std::size_t i = 0; i < n; ++i) {
                                articulus::manifold_detail::se3_jvp_group_elem(
                                    jop, i, count, out_p, out_t, p0, p1, t0, t1);
                            }
                        } else if (group == 1) {
                            for (std::size_t i = 0; i < n; ++i) {
                                articulus::manifold_detail::so3_jvp_group_elem(
                                    jop, i, count, out_p, out_t, p0, p1, t0, t1);
                            }
                        } else {
                            for (std::size_t i = 0; i < n; ++i) {
                                articulus::manifold_detail::se2_jvp_group_elem(
                                    jop, i, count, out_p, out_t, p0, p1, t0, t1);
                            }
                        }
                    });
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
