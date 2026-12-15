#include "jax_ffi_cpu_common.hpp"

#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/manifold/so3.hpp>

#include <cstddef>
#include <cstdint>

namespace articulus_py::jax_ffi
{
    namespace
    {
        template <class T> inline articulus::Vec3<T> unpack_vec3(const T* p)
        {
            return { p[0], p[1], p[2] };
        }

        template <class T> inline void pack_vec3(const articulus::Vec3<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
            out[2] = v.z;
        }

        template <class T> inline articulus::Vec2<T> unpack_vec2(const T* p)
        {
            return { p[0], p[1] };
        }

        template <class T> inline void pack_vec2(const articulus::Vec2<T>& v, T* out)
        {
            out[0] = v.x;
            out[1] = v.y;
        }

        template <class T> struct Se3Traits
        {
            using Group = articulus::SE3<T>;
            using Tangent = articulus::Twist6<T>;
            using Point = articulus::Vec3<T>;
            using GramSchmidt = articulus::GramSchmidtTangent<T>;
            static constexpr std::size_t V = 7, D = 6, P = 3, Z = 9;

            static Group unpack_value(const T* q)
            {
                const articulus::Quaternion<T> quat { q[0], q[1], q[2], q[3] };
                return { articulus::SO3<T>(quat.matrix()), { q[4], q[5], q[6] } };
            }

            static void pack_value(const Group& pose, T* out)
            {
                const articulus::Quaternion<T> quat = pose.rotation.quaternion();
                out[0] = quat.w;
                out[1] = quat.x;
                out[2] = quat.y;
                out[3] = quat.z;
                out[4] = pose.translation.x;
                out[5] = pose.translation.y;
                out[6] = pose.translation.z;
            }

            static Tangent unpack_tangent(const T* t)
            {
                return { { t[0], t[1], t[2] }, { t[3], t[4], t[5] } };
            }

            static void pack_tangent(const Tangent& tw, T* out)
            {
                out[0] = tw.angular.x;
                out[1] = tw.angular.y;
                out[2] = tw.angular.z;
                out[3] = tw.linear.x;
                out[4] = tw.linear.y;
                out[5] = tw.linear.z;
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
            using Group = articulus::SO3<T>;
            using Tangent = articulus::Vec3<T>;
            using Point = articulus::Vec3<T>;
            using GramSchmidt = articulus::RotationGramSchmidtTangent<T>;
            static constexpr std::size_t V = 4, D = 3, P = 3, Z = 6;

            static Group unpack_value(const T* q)
            {
                const articulus::Quaternion<T> quat { q[0], q[1], q[2], q[3] };
                return articulus::SO3<T>(quat.matrix());
            }

            static void pack_value(const Group& rot, T* out)
            {
                const articulus::Quaternion<T> quat = rot.quaternion();
                out[0] = quat.w;
                out[1] = quat.x;
                out[2] = quat.y;
                out[3] = quat.z;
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
            using Group = articulus::SE2<T>;
            using Tangent = articulus::Twist3<T>;
            using Point = articulus::Vec2<T>;
            using GramSchmidt = articulus::PlanarGramSchmidtTangent<T>;
            static constexpr std::size_t V = 3, D = 3, P = 2, Z = 4;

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

            static void pack_tangent(const Tangent& tw, T* out)
            {
                out[0] = tw.angular;
                out[1] = tw.linear.x;
                out[2] = tw.linear.y;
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

        // group: 0=se3, 1=so3, 2=se2
        // unary op: 0=exp, 1=gram_schmidt, 2=inverse
        // binary op: 0=compose, 1=act, 2=log

        template <class Traits, class T>
        void run_unary(std::int64_t op, std::size_t n, const T* in, T* out)
        {
            using Group = typename Traits::Group;
            if (op == 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_value(Group::exp(Traits::unpack_tangent(in + Traits::D * i)),
                        out + Traits::V * i);
                }
            } else if (op == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_value(
                        Group::from_gram_schmidt(Traits::unpack_gs(in + Traits::Z * i)),
                        out + Traits::V * i);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_value(
                        Traits::unpack_value(in + Traits::V * i).inverse(), out + Traits::V * i);
                }
            }
        }

        template <class Traits, class T>
        void run_unary_jvp(std::int64_t op, std::size_t n, const T* in, const T* din, T* dout)
        {
            using Group = typename Traits::Group;
            if (op == 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(
                        Group::exp_right_jacobian_action(Traits::unpack_tangent(in + Traits::D * i),
                            Traits::unpack_tangent(din + Traits::D * i)),
                        dout + Traits::D * i);
                }
            } else if (op == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(
                        Group::from_gram_schmidt_jvp(Traits::unpack_gs(in + Traits::Z * i),
                            Traits::unpack_gs(din + Traits::Z * i)),
                        dout + Traits::D * i);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(
                        Traits::unpack_value(in + Traits::V * i)
                            .inverse_jvp(Traits::unpack_tangent(din + Traits::D * i)),
                        dout + Traits::D * i);
                }
            }
        }

        template <class Traits, class T>
        void run_unary_vjp(std::int64_t op, std::size_t n, const T* in, const T* bar, T* in_bar)
        {
            using Group = typename Traits::Group;
            if (op == 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(Group::exp_right_jacobian_transpose_action(
                                             Traits::unpack_tangent(in + Traits::D * i),
                                             Traits::unpack_tangent(bar + Traits::D * i)),
                        in_bar + Traits::D * i);
                }
            } else if (op == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_gs(
                        Group::from_gram_schmidt_vjp(Traits::unpack_gs(in + Traits::Z * i),
                            Traits::unpack_tangent(bar + Traits::D * i)),
                        in_bar + Traits::Z * i);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(
                        Traits::unpack_value(in + Traits::V * i)
                            .inverse_vjp(Traits::unpack_tangent(bar + Traits::D * i)),
                        in_bar + Traits::D * i);
                }
            }
        }

        template <class Traits, class T>
        void run_binary(std::int64_t op, std::size_t n, const T* a, const T* b, T* out)
        {
            using Group = typename Traits::Group;
            if (op == 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_value(Traits::unpack_value(a + Traits::V * i)
                            * Traits::unpack_value(b + Traits::V * i),
                        out + Traits::V * i);
                }
            } else if (op == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_point(Traits::unpack_value(a + Traits::V * i)
                                           .act(Traits::unpack_point(b + Traits::P * i)),
                        out + Traits::P * i);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(Group::log(Traits::unpack_value(a + Traits::V * i),
                                             Traits::unpack_value(b + Traits::V * i)),
                        out + Traits::D * i);
                }
            }
        }

        template <class Traits, class T>
        void run_compose_jvp(std::size_t n, const T* b, const T* da, const T* db, T* dc)
        {
            using Group = typename Traits::Group;
            for (std::size_t i = 0; i < n; ++i) {
                Traits::pack_tangent(Group::compose_jvp(Traits::unpack_value(b + Traits::V * i),
                                         Traits::unpack_tangent(da + Traits::D * i),
                                         Traits::unpack_tangent(db + Traits::D * i)),
                    dc + Traits::D * i);
            }
        }

        template <class Traits, class T>
        void run_compose_vjp(std::size_t n, const T* b, const T* cbar, T* abar, T* bbar)
        {
            using Group = typename Traits::Group;
            for (std::size_t i = 0; i < n; ++i) {
                const auto [da, db] = Group::compose_vjp(Traits::unpack_value(b + Traits::V * i),
                    Traits::unpack_tangent(cbar + Traits::D * i));
                Traits::pack_tangent(da, abar + Traits::D * i);
                Traits::pack_tangent(db, bbar + Traits::D * i);
            }
        }

        template <class Traits, class T>
        void run_binary_jvp(std::int64_t op, std::size_t n, const T* a, const T* b, const T* da,
            const T* db, T* dout)
        {
            using Group = typename Traits::Group;
            if (op == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_point(Traits::unpack_value(a + Traits::V * i)
                                           .act_jvp(Traits::unpack_point(b + Traits::P * i),
                                               Traits::unpack_tangent(da + Traits::D * i),
                                               Traits::unpack_point(db + Traits::P * i)),
                        dout + Traits::P * i);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    Traits::pack_tangent(Group::log_jvp(Traits::unpack_value(a + Traits::V * i),
                                             Traits::unpack_value(b + Traits::V * i),
                                             Traits::unpack_tangent(da + Traits::D * i),
                                             Traits::unpack_tangent(db + Traits::D * i)),
                        dout + Traits::D * i);
                }
            }
        }

        template <class Traits, class T>
        void run_binary_vjp(
            std::int64_t op, std::size_t n, const T* a, const T* b, const T* bar, T* abar, T* bbar)
        {
            using Group = typename Traits::Group;
            if (op == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    const auto [da, db] = Traits::unpack_value(a + Traits::V * i)
                                              .act_vjp(Traits::unpack_point(b + Traits::P * i),
                                                  Traits::unpack_point(bar + Traits::P * i));
                    Traits::pack_tangent(da, abar + Traits::D * i);
                    Traits::pack_point(db, bbar + Traits::P * i);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    const auto [da, db] = Group::log_vjp(Traits::unpack_value(a + Traits::V * i),
                        Traits::unpack_value(b + Traits::V * i),
                        Traits::unpack_tangent(bar + Traits::D * i));
                    Traits::pack_tangent(da, abar + Traits::D * i);
                    Traits::pack_tangent(db, bbar + Traits::D * i);
                }
            }
        }

        template <class T, class Fn> ffi::Error dispatch_group(std::int64_t group, Fn&& fn)
        {
            if (group == 0) {
                fn(Se3Traits<T> { });
                return ffi::Error::Success();
            }
            if (group == 1) {
                fn(So3Traits<T> { });
                return ffi::Error::Success();
            }
            if (group == 2) {
                fn(Se2Traits<T> { });
                return ffi::Error::Success();
            }
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group id");
        }

        template <class T>
        ffi::Error manifold_unary_cpu(ffi::Buffer<ffi_dtype_v<T>> in,
            ffi::ResultBuffer<ffi_dtype_v<T>> out, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(in));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_unary<decltype(traits)>(op, n, in.typed_data(), out->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_unary_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> in,
            ffi::Buffer<ffi_dtype_v<T>> din, ffi::ResultBuffer<ffi_dtype_v<T>> dout,
            std::int64_t group, std::int64_t op)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(in));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_unary_jvp<decltype(traits)>(
                        op, n, in.typed_data(), din.typed_data(), dout->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_unary_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> in,
            ffi::Buffer<ffi_dtype_v<T>> bar, ffi::ResultBuffer<ffi_dtype_v<T>> in_bar,
            std::int64_t group, std::int64_t op)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(in));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_unary_vjp<decltype(traits)>(
                        op, n, in.typed_data(), bar.typed_data(), in_bar->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_binary_cpu(ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> b,
            ffi::ResultBuffer<ffi_dtype_v<T>> out, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(a));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_binary<decltype(traits)>(
                        op, n, a.typed_data(), b.typed_data(), out->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_compose_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> b,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> db,
            ffi::ResultBuffer<ffi_dtype_v<T>> dc, std::int64_t group)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(b));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_compose_jvp<decltype(traits)>(
                        n, b.typed_data(), da.typed_data(), db.typed_data(), dc->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_compose_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> b,
            ffi::Buffer<ffi_dtype_v<T>> cbar, ffi::ResultBuffer<ffi_dtype_v<T>> abar,
            ffi::ResultBuffer<ffi_dtype_v<T>> bbar, std::int64_t group)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(b));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_compose_vjp<decltype(traits)>(n, b.typed_data(), cbar.typed_data(),
                        abar->typed_data(), bbar->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_binary_jvp_cpu(ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> b, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::Buffer<ffi_dtype_v<T>> db, ffi::ResultBuffer<ffi_dtype_v<T>> dout,
            std::int64_t group, std::int64_t op)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(a));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_binary_jvp<decltype(traits)>(op, n, a.typed_data(), b.typed_data(),
                        da.typed_data(), db.typed_data(), dout->typed_data());
                });
            });
        }

        template <class T>
        ffi::Error manifold_binary_vjp_cpu(ffi::Buffer<ffi_dtype_v<T>> a,
            ffi::Buffer<ffi_dtype_v<T>> b, ffi::Buffer<ffi_dtype_v<T>> bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> abar, ffi::ResultBuffer<ffi_dtype_v<T>> bbar,
            std::int64_t group, std::int64_t op)
        {
            return run_ffi([&] {
                const auto n = static_cast<std::size_t>(leading_batch(a));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                return dispatch_group<T>(group, [&](auto traits) {
                    run_binary_vjp<decltype(traits)>(op, n, a.typed_data(), b.typed_data(),
                        bar.typed_data(), abar->typed_data(), bbar->typed_data());
                });
            });
        }

#define ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(NAME, FN, BINDING_F32, BINDING_F64)                     \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(NAME##_f32, FN<float>, BINDING_F32);                             \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(NAME##_f64, FN<double>, BINDING_F64)

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_unary_cpu_h, manifold_unary_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_unary_jvp_cpu_h, manifold_unary_jvp_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_unary_vjp_cpu_h, manifold_unary_vjp_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_binary_cpu_h, manifold_binary_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_compose_jvp_cpu_h, manifold_compose_jvp_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_compose_vjp_cpu_h, manifold_compose_vjp_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_binary_jvp_cpu_h, manifold_binary_jvp_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"));

        ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR(manifold_binary_vjp_cpu_h, manifold_binary_vjp_cpu,
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Arg<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Ret<ffi::Buffer<ffi::F32>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"),
            ffi::Ffi::Bind()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Arg<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Ret<ffi::Buffer<ffi::F64>>()
                .Attr<std::int64_t>("group")
                .Attr<std::int64_t>("op"));

#undef ARTICULUS_DEFINE_MANIFOLD_CPU_PAIR

    } // namespace

    void register_jax_ffi_cpu_manifold(nb::dict& targets)
    {
        targets["articulus.manifold_unary.f32"] = make_ffi_capsule(manifold_unary_cpu_h_f32);
        targets["articulus.manifold_unary.f64"] = make_ffi_capsule(manifold_unary_cpu_h_f64);
        targets["articulus.manifold_unary_jvp.f32"]
            = make_ffi_capsule(manifold_unary_jvp_cpu_h_f32);
        targets["articulus.manifold_unary_jvp.f64"]
            = make_ffi_capsule(manifold_unary_jvp_cpu_h_f64);
        targets["articulus.manifold_unary_vjp.f32"]
            = make_ffi_capsule(manifold_unary_vjp_cpu_h_f32);
        targets["articulus.manifold_unary_vjp.f64"]
            = make_ffi_capsule(manifold_unary_vjp_cpu_h_f64);
        targets["articulus.manifold_binary.f32"] = make_ffi_capsule(manifold_binary_cpu_h_f32);
        targets["articulus.manifold_binary.f64"] = make_ffi_capsule(manifold_binary_cpu_h_f64);
        targets["articulus.manifold_compose_jvp.f32"]
            = make_ffi_capsule(manifold_compose_jvp_cpu_h_f32);
        targets["articulus.manifold_compose_jvp.f64"]
            = make_ffi_capsule(manifold_compose_jvp_cpu_h_f64);
        targets["articulus.manifold_compose_vjp.f32"]
            = make_ffi_capsule(manifold_compose_vjp_cpu_h_f32);
        targets["articulus.manifold_compose_vjp.f64"]
            = make_ffi_capsule(manifold_compose_vjp_cpu_h_f64);
        targets["articulus.manifold_binary_jvp.f32"]
            = make_ffi_capsule(manifold_binary_jvp_cpu_h_f32);
        targets["articulus.manifold_binary_jvp.f64"]
            = make_ffi_capsule(manifold_binary_jvp_cpu_h_f64);
        targets["articulus.manifold_binary_vjp.f32"]
            = make_ffi_capsule(manifold_binary_vjp_cpu_h_f32);
        targets["articulus.manifold_binary_vjp.f64"]
            = make_ffi_capsule(manifold_binary_vjp_cpu_h_f64);
    }

} // namespace articulus_py::jax_ffi
