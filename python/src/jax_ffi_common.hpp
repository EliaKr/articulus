#pragma once

// Shared helpers for Articulus XLA FFI handlers (CPU and CUDA).
//
// Zero build-time dependency on JAX or XLA libraries: uses only the vendored
// header-only XLA FFI C/C++ ABI under third_party/xla_ffi/.

// Python.h (via nanobind) must precede standard headers on glibc.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include "xla/ffi/api/ffi.h"

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace articulus_py::jax_ffi
{
    namespace nb = nanobind;
    namespace ffi = xla::ffi;

    template <class T>
    inline constexpr ffi::DataType ffi_dtype_v
        = std::is_same_v<T, double> ? ffi::DataType::F64 : ffi::DataType::F32;

    template <class T> inline constexpr const char* dtype_suffix_v
        = std::is_same_v<T, double> ? "f64" : "f32";

    inline nb::capsule make_ffi_capsule(XLA_FFI_Handler* fn)
    {
        return nb::capsule(reinterpret_cast<void*>(fn), "xla._CUSTOM_CALL_TARGET");
    }

    inline nb::dict make_ffi_bundle(XLA_FFI_Handler* initialize_fn, XLA_FFI_Handler* execute_fn)
    {
        nb::dict bundle;
        if (initialize_fn != nullptr) {
            bundle["initialize"] = make_ffi_capsule(initialize_fn);
        }
        bundle["execute"] = make_ffi_capsule(execute_fn);
        return bundle;
    }

    template <class Fn> inline ffi::Error run_ffi(Fn&& fn)
    {
        try {
            return fn();
        } catch (const std::invalid_argument& error) {
            return ffi::Error(ffi::ErrorCode::kInvalidArgument, error.what());
        } catch (const std::exception& error) {
            return ffi::Error(ffi::ErrorCode::kInternal, error.what());
        } catch (...) {
            return ffi::Error(ffi::ErrorCode::kInternal, "unknown C++ exception in Articulus FFI");
        }
    }

    template <class Buffer> inline std::int64_t leading_batch(const Buffer& buffer)
    {
        const auto dims = buffer.dimensions();
        return dims.size() > 0 ? static_cast<std::int64_t>(dims[0]) : 0;
    }

    inline ffi::Error invalid_handle_error(const char* kind, std::int64_t handle)
    {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
            std::string("articulus.jax: invalid or unregistered ") + kind + " handle "
                + std::to_string(handle));
    }

    template <class Fn> inline ffi::Error catch_to_ffi_error(Fn&& fn)
    {
        return run_ffi([&] {
            fn();
            return ffi::Error::Success();
        });
    }

    template <class Buffer> inline int batch_rows(const Buffer& buffer)
    {
        return static_cast<int>(leading_batch(buffer));
    }

    template <class Registry>
    inline auto require_handle(const Registry& reg, std::int64_t handle, const char* kind)
    {
        auto entry = reg.get(handle);
        if (!entry) {
            throw std::invalid_argument(std::string("articulus.jax: invalid or unregistered ")
                + kind + " handle " + std::to_string(handle));
        }
        return entry;
    }

} // namespace articulus_py::jax_ffi

#define ARTICULUS_FFI_FN(EXPR)                                                                     \
    static_cast<XLA_FFI_Handler*>(+[](XLA_FFI_CallFrame* cf) -> XLA_FFI_Error* {                   \
        static auto* h = (EXPR).release();                                                         \
        return h->Call(cf);                                                                        \
    })

#define ARTICULUS_FFI_ARGS_0(DT)
#define ARTICULUS_FFI_ARGS_1(DT) .Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_2(DT) ARTICULUS_FFI_ARGS_1(DT).Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_3(DT) ARTICULUS_FFI_ARGS_2(DT).Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_4(DT) ARTICULUS_FFI_ARGS_3(DT).Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_5(DT) ARTICULUS_FFI_ARGS_4(DT).Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_6(DT) ARTICULUS_FFI_ARGS_5(DT).Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_7(DT) ARTICULUS_FFI_ARGS_6(DT).Arg<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_ARGS_8(DT) ARTICULUS_FFI_ARGS_7(DT).Arg<::xla::ffi::Buffer<DT>>()

#define ARTICULUS_FFI_RETS_0(DT)
#define ARTICULUS_FFI_RETS_1(DT) .Ret<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_RETS_2(DT) ARTICULUS_FFI_RETS_1(DT).Ret<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_RETS_3(DT) ARTICULUS_FFI_RETS_2(DT).Ret<::xla::ffi::Buffer<DT>>()
#define ARTICULUS_FFI_RETS_4(DT) ARTICULUS_FFI_RETS_3(DT).Ret<::xla::ffi::Buffer<DT>>()

#define ARTICULUS_FFI_ARGS(N, DT) ARTICULUS_FFI_ARGS_##N(DT)
#define ARTICULUS_FFI_RETS(N, DT) ARTICULUS_FFI_RETS_##N(DT)

#define ARTICULUS_FFI_TARGS_0(T)
#define ARTICULUS_FFI_TARGS_1(T)                                                                   \
    .template Arg<::xla::ffi::Buffer<::articulus_py::jax_ffi::ffi_dtype_v<T>>>()
#define ARTICULUS_FFI_TARGS_2(T) ARTICULUS_FFI_TARGS_1(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_3(T) ARTICULUS_FFI_TARGS_2(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_4(T) ARTICULUS_FFI_TARGS_3(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_5(T) ARTICULUS_FFI_TARGS_4(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_6(T) ARTICULUS_FFI_TARGS_5(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_7(T) ARTICULUS_FFI_TARGS_6(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_8(T) ARTICULUS_FFI_TARGS_7(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_9(T) ARTICULUS_FFI_TARGS_8(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_9(T) ARTICULUS_FFI_TARGS_1(T)

#define ARTICULUS_FFI_TRETS_0(T)
#define ARTICULUS_FFI_TRETS_1(T)                                                                   \
    .template Ret<::xla::ffi::Buffer<::articulus_py::jax_ffi::ffi_dtype_v<T>>>()
#define ARTICULUS_FFI_TRETS_2(T) ARTICULUS_FFI_TRETS_1(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_3(T) ARTICULUS_FFI_TRETS_2(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_4(T) ARTICULUS_FFI_TRETS_3(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_5(T) ARTICULUS_FFI_TRETS_4(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_6(T) ARTICULUS_FFI_TRETS_5(T) ARTICULUS_FFI_TRETS_1(T)

#define ARTICULUS_FFI_TARGS(N, T) ARTICULUS_FFI_TARGS_##N(T)
#define ARTICULUS_FFI_TRETS(N, T) ARTICULUS_FFI_TRETS_##N(T)
