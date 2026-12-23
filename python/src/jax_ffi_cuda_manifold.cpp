#include "jax_ffi_cuda_common.hpp"

#include <articulus/manifold/cuda.hpp>

#include <cstdint>

namespace articulus_py::jax_ffi
{
    namespace
    {
        inline bool parse_group(std::int64_t g, cu::ManifoldGroup& out)
        {
            if (g == 0) {
                out = cu::ManifoldGroup::se3;
                return true;
            }
            if (g == 1) {
                out = cu::ManifoldGroup::so3;
                return true;
            }
            if (g == 2) {
                out = cu::ManifoldGroup::se2;
                return true;
            }
            return false;
        }

        template <class T>
        ffi::Error manifold_unary_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> in, ffi::ResultBuffer<ffi_dtype_v<T>> out,
            std::int64_t group, std::int64_t op)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(in));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                if (op == 0) {
                    if (g == cu::ManifoldGroup::se3) {
                        cu::se3_exp(out->typed_data(), in.typed_data(), n, stream);
                    } else if (g == cu::ManifoldGroup::so3) {
                        cu::so3_exp(out->typed_data(), in.typed_data(), n, stream);
                    } else {
                        cu::se2_exp(out->typed_data(), in.typed_data(), n, stream);
                    }
                } else if (op == 1) {
                    if (g == cu::ManifoldGroup::se3) {
                        cu::se3_gram_schmidt(out->typed_data(), in.typed_data(), n, stream);
                    } else if (g == cu::ManifoldGroup::so3) {
                        cu::so3_gram_schmidt(out->typed_data(), in.typed_data(), n, stream);
                    } else {
                        cu::se2_gram_schmidt(out->typed_data(), in.typed_data(), n, stream);
                    }
                } else {
                    cu::manifold_apply(g, cu::ManifoldOperation::inverse, out->typed_data(),
                        static_cast<T*>(nullptr), in.typed_data(), static_cast<const T*>(nullptr),
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), n, stream);
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_unary_jvp_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> in, ffi::Buffer<ffi_dtype_v<T>> din,
            ffi::ResultBuffer<ffi_dtype_v<T>> dout, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(in));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                if (op == 0) {
                    if (g == cu::ManifoldGroup::se3) {
                        cu::se3_exp_jvp(
                            dout->typed_data(), in.typed_data(), din.typed_data(), n, stream);
                    } else if (g == cu::ManifoldGroup::so3) {
                        cu::so3_exp_jvp(
                            dout->typed_data(), in.typed_data(), din.typed_data(), n, stream);
                    } else {
                        cu::se2_exp_jvp(
                            dout->typed_data(), in.typed_data(), din.typed_data(), n, stream);
                    }
                } else if (op == 1) {
                    if (g == cu::ManifoldGroup::se3) {
                        cu::se3_gram_schmidt_jvp(
                            dout->typed_data(), in.typed_data(), din.typed_data(), n, stream);
                    } else if (g == cu::ManifoldGroup::so3) {
                        cu::so3_gram_schmidt_jvp(
                            dout->typed_data(), in.typed_data(), din.typed_data(), n, stream);
                    } else {
                        cu::se2_gram_schmidt_jvp(
                            dout->typed_data(), in.typed_data(), din.typed_data(), n, stream);
                    }
                } else {
                    cu::manifold_apply(g, cu::ManifoldOperation::inverse_jvp, dout->typed_data(),
                        static_cast<T*>(nullptr), in.typed_data(), din.typed_data(),
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), n, stream);
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_unary_vjp_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> in, ffi::Buffer<ffi_dtype_v<T>> bar,
            ffi::ResultBuffer<ffi_dtype_v<T>> in_bar, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(in));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                if (op == 0) {
                    if (g == cu::ManifoldGroup::se3) {
                        cu::se3_exp_vjp(
                            in_bar->typed_data(), in.typed_data(), bar.typed_data(), n, stream);
                    } else if (g == cu::ManifoldGroup::so3) {
                        cu::so3_exp_vjp(
                            in_bar->typed_data(), in.typed_data(), bar.typed_data(), n, stream);
                    } else {
                        cu::se2_exp_vjp(
                            in_bar->typed_data(), in.typed_data(), bar.typed_data(), n, stream);
                    }
                } else if (op == 1) {
                    if (g == cu::ManifoldGroup::se3) {
                        cu::se3_gram_schmidt_vjp(
                            in_bar->typed_data(), in.typed_data(), bar.typed_data(), n, stream);
                    } else if (g == cu::ManifoldGroup::so3) {
                        cu::so3_gram_schmidt_vjp(
                            in_bar->typed_data(), in.typed_data(), bar.typed_data(), n, stream);
                    } else {
                        cu::se2_gram_schmidt_vjp(
                            in_bar->typed_data(), in.typed_data(), bar.typed_data(), n, stream);
                    }
                } else {
                    cu::manifold_apply(g, cu::ManifoldOperation::inverse_vjp, in_bar->typed_data(),
                        static_cast<T*>(nullptr), in.typed_data(), bar.typed_data(),
                        static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), n, stream);
                }
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_binary_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> b,
            ffi::ResultBuffer<ffi_dtype_v<T>> out, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(a));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                const auto mop = op == 0 ? cu::ManifoldOperation::compose
                    : op == 1            ? cu::ManifoldOperation::act
                                         : cu::ManifoldOperation::log;
                cu::manifold_apply(g, mop, out->typed_data(), static_cast<T*>(nullptr),
                    a.typed_data(), b.typed_data(), static_cast<const T*>(nullptr),
                    static_cast<const T*>(nullptr), n, stream);
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_compose_jvp_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> b, ffi::Buffer<ffi_dtype_v<T>> da,
            ffi::Buffer<ffi_dtype_v<T>> db, ffi::ResultBuffer<ffi_dtype_v<T>> dc,
            std::int64_t group)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(b));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                cu::manifold_apply(g, cu::ManifoldOperation::compose_jvp, dc->typed_data(),
                    static_cast<T*>(nullptr), b.typed_data(), da.typed_data(), db.typed_data(),
                    static_cast<const T*>(nullptr), n, stream);
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_compose_vjp_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> b, ffi::Buffer<ffi_dtype_v<T>> cbar,
            ffi::ResultBuffer<ffi_dtype_v<T>> abar, ffi::ResultBuffer<ffi_dtype_v<T>> bbar,
            std::int64_t group)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(b));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                cu::manifold_apply(g, cu::ManifoldOperation::compose_vjp, abar->typed_data(),
                    bbar->typed_data(), b.typed_data(), cbar.typed_data(),
                    static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), n, stream);
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_binary_jvp_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> b,
            ffi::Buffer<ffi_dtype_v<T>> da, ffi::Buffer<ffi_dtype_v<T>> db,
            ffi::ResultBuffer<ffi_dtype_v<T>> dout, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(a));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                const auto mop
                    = op == 1 ? cu::ManifoldOperation::act_jvp : cu::ManifoldOperation::log_jvp;
                cu::manifold_apply(g, mop, dout->typed_data(), static_cast<T*>(nullptr),
                    a.typed_data(), b.typed_data(), da.typed_data(), db.typed_data(), n, stream);
                return ffi::Error::Success();
            });
        }

        template <class T>
        ffi::Error manifold_binary_vjp_cuda(cudaStream_t stream, std::int32_t device_ordinal,
            ffi::Buffer<ffi_dtype_v<T>> a, ffi::Buffer<ffi_dtype_v<T>> b,
            ffi::Buffer<ffi_dtype_v<T>> bar, ffi::ResultBuffer<ffi_dtype_v<T>> abar,
            ffi::ResultBuffer<ffi_dtype_v<T>> bbar, std::int64_t group, std::int64_t op)
        {
            return run_ffi([&]() -> ffi::Error {
                const int n = static_cast<int>(leading_batch(a));
                if (n == 0) {
                    return ffi::Error::Success();
                }
                cu::ManifoldGroup g;
                if (!parse_group(group, g)) {
                    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "invalid manifold group");
                }
                const DeviceGuard guard(device_ordinal);
                const auto mop
                    = op == 1 ? cu::ManifoldOperation::act_vjp : cu::ManifoldOperation::log_vjp;
                cu::manifold_apply(g, mop, abar->typed_data(), bbar->typed_data(), a.typed_data(),
                    b.typed_data(), bar.typed_data(), static_cast<const T*>(nullptr), n, stream);
                return ffi::Error::Success();
            });
        }

#define ARTICULUS_CUDA_MAN_ATTRS_false .Attr<std::int64_t>("group")
#define ARTICULUS_CUDA_MAN_ATTRS_true .Attr<std::int64_t>("group").Attr<std::int64_t>("op")

#define ARTICULUS_DEF_CUDA_MANIFOLD(SYM, FN, NARGS, NRETS, HAS_OP)                                 \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_f32, FN<float>,                                            \
        ffi::Ffi::Bind<ffi::ExecutionStage::kExecute>()                                            \
            .Ctx<ffi::PlatformStream<cudaStream_t>>()                                              \
            .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_ARGS(NARGS, ffi::F32)                         \
                ARTICULUS_FFI_RETS(NRETS, ffi::F32) ARTICULUS_CUDA_MAN_ATTRS_##HAS_OP,             \
        { ffi::Traits::kCmdBufferCompatible });                                                    \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(SYM##_f64, FN<double>,                                           \
        ffi::Ffi::Bind<ffi::ExecutionStage::kExecute>()                                            \
            .Ctx<ffi::PlatformStream<cudaStream_t>>()                                              \
            .Ctx<ffi::DeviceOrdinal>() ARTICULUS_FFI_ARGS(NARGS, ffi::F64)                         \
                ARTICULUS_FFI_RETS(NRETS, ffi::F64) ARTICULUS_CUDA_MAN_ATTRS_##HAS_OP,             \
        { ffi::Traits::kCmdBufferCompatible })

        ARTICULUS_DEF_CUDA_MANIFOLD(manifold_unary_cuda_h, manifold_unary_cuda, 1, 1, true);
        ARTICULUS_DEF_CUDA_MANIFOLD(manifold_unary_jvp_cuda_h, manifold_unary_jvp_cuda, 2, 1, true);
        ARTICULUS_DEF_CUDA_MANIFOLD(manifold_unary_vjp_cuda_h, manifold_unary_vjp_cuda, 2, 1, true);
        ARTICULUS_DEF_CUDA_MANIFOLD(manifold_binary_cuda_h, manifold_binary_cuda, 2, 1, true);
        ARTICULUS_DEF_CUDA_MANIFOLD(
            manifold_compose_jvp_cuda_h, manifold_compose_jvp_cuda, 3, 1, false);
        ARTICULUS_DEF_CUDA_MANIFOLD(
            manifold_compose_vjp_cuda_h, manifold_compose_vjp_cuda, 2, 2, false);
        ARTICULUS_DEF_CUDA_MANIFOLD(
            manifold_binary_jvp_cuda_h, manifold_binary_jvp_cuda, 4, 1, true);
        ARTICULUS_DEF_CUDA_MANIFOLD(
            manifold_binary_vjp_cuda_h, manifold_binary_vjp_cuda, 3, 2, true);

#undef ARTICULUS_DEF_CUDA_MANIFOLD

    } // namespace

    void register_jax_ffi_cuda_manifold(nb::dict& targets)
    {
#define REG(NAME, SYM)                                                                             \
    targets["articulus." NAME ".f32"] = make_ffi_capsule(SYM##_f32);                               \
    targets["articulus." NAME ".f64"] = make_ffi_capsule(SYM##_f64)

        REG("manifold_unary", manifold_unary_cuda_h);
        REG("manifold_unary_jvp", manifold_unary_jvp_cuda_h);
        REG("manifold_unary_vjp", manifold_unary_vjp_cuda_h);
        REG("manifold_binary", manifold_binary_cuda_h);
        REG("manifold_compose_jvp", manifold_compose_jvp_cuda_h);
        REG("manifold_compose_vjp", manifold_compose_vjp_cuda_h);
        REG("manifold_binary_jvp", manifold_binary_jvp_cuda_h);
        REG("manifold_binary_vjp", manifold_binary_vjp_cuda_h);

#undef REG
    }

} // namespace articulus_py::jax_ffi
