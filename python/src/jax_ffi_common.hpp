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

#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/model/contacts.hpp>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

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

    enum ParamMaskBit : std::uint32_t
    {
        kParamInertia = 1u << 0,
        kParamPlacements = 1u << 1,
        kParamTranslations = 1u << 2,
        kParamGravity = 1u << 3,
        kParamArmature = 1u << 4,
        kParamDamping = 1u << 5,
        kParamFriction = 1u << 6,
    };

    template <class T> inline const T* opt_in_ptr(const ffi::Buffer<ffi_dtype_v<T>>& buf)
    {
        return buf.element_count() > 0 ? buf.typed_data() : nullptr;
    }

    template <class T> inline T* opt_out_ptr(ffi::ResultBuffer<ffi_dtype_v<T>>& buf)
    {
        return buf->element_count() > 0 ? buf->typed_data() : nullptr;
    }

    template <class T>
    inline articulus::ConstraintSettings<T> decode_constraint_settings(
        std::int64_t solver_code, std::int64_t max_iterations, ffi::Span<const double> f64)
    {
        if (f64.size() != 7) {
            throw std::invalid_argument("ConstraintSettings requires 7 float64 attributes");
        }
        articulus::ConstraintSettings<T> s;
        s.solver = solver_code == 1 ? articulus::ConstraintSolver::Direct
                                    : articulus::ConstraintSolver::Recursive;
        s.max_iterations = static_cast<int>(max_iterations);
        const double* p = f64.begin();
        s.mu = static_cast<T>(p[0]);
        s.tolerance = static_cast<T>(p[1]);
        s.mu_min = static_cast<T>(p[2]);
        s.mu_decrease = static_cast<T>(p[3]);
        s.mu_stall = static_cast<T>(p[4]);
        s.Kp = static_cast<T>(p[5]);
        s.Kd = static_cast<T>(p[6]);
        s.warm_start = false;
        return s;
    }

    template <class T>
    inline articulus::ParameterTangents<T> make_param_tangents(
        const ffi::Buffer<ffi_dtype_v<T>>& d_mass, const ffi::Buffer<ffi_dtype_v<T>>& d_com,
        const ffi::Buffer<ffi_dtype_v<T>>& d_ic, const ffi::Buffer<ffi_dtype_v<T>>& d_pi,
        const ffi::Buffer<ffi_dtype_v<T>>& d_place, const ffi::Buffer<ffi_dtype_v<T>>& d_trans,
        const ffi::Buffer<ffi_dtype_v<T>>& d_grav, const ffi::Buffer<ffi_dtype_v<T>>& d_arm,
        const ffi::Buffer<ffi_dtype_v<T>>& d_damp, const ffi::Buffer<ffi_dtype_v<T>>& d_fric)
    {
        articulus::ParameterTangents<T> pt;
        pt.mass = opt_in_ptr<T>(d_mass);
        pt.com = opt_in_ptr<T>(d_com);
        pt.inertia_com = opt_in_ptr<T>(d_ic);
        pt.inertial_params = opt_in_ptr<T>(d_pi);
        pt.placements = opt_in_ptr<T>(d_place);
        pt.translations = opt_in_ptr<T>(d_trans);
        pt.gravity = opt_in_ptr<T>(d_grav);
        pt.armature = opt_in_ptr<T>(d_arm);
        pt.damping = opt_in_ptr<T>(d_damp);
        pt.friction = opt_in_ptr<T>(d_fric);
        return pt;
    }

    template <class T>
    inline articulus::ParameterCotangents<T> make_param_cotangents(
        ffi::ResultBuffer<ffi_dtype_v<T>>& g_mass, ffi::ResultBuffer<ffi_dtype_v<T>>& g_com,
        ffi::ResultBuffer<ffi_dtype_v<T>>& g_ic, ffi::ResultBuffer<ffi_dtype_v<T>>& g_pi,
        ffi::ResultBuffer<ffi_dtype_v<T>>& g_place, ffi::ResultBuffer<ffi_dtype_v<T>>& g_trans,
        ffi::ResultBuffer<ffi_dtype_v<T>>& g_grav, ffi::ResultBuffer<ffi_dtype_v<T>>& g_arm,
        ffi::ResultBuffer<ffi_dtype_v<T>>& g_damp, ffi::ResultBuffer<ffi_dtype_v<T>>& g_fric)
    {
        articulus::ParameterCotangents<T> pc;
        pc.mass = opt_out_ptr<T>(g_mass);
        pc.com = opt_out_ptr<T>(g_com);
        pc.inertia_com = opt_out_ptr<T>(g_ic);
        pc.inertial_params = opt_out_ptr<T>(g_pi);
        pc.placements = opt_out_ptr<T>(g_place);
        pc.translations = opt_out_ptr<T>(g_trans);
        pc.gravity = opt_out_ptr<T>(g_grav);
        pc.armature = opt_out_ptr<T>(g_arm);
        pc.damping = opt_out_ptr<T>(g_damp);
        pc.friction = opt_out_ptr<T>(g_fric);
        return pc;
    }

} // namespace articulus_py::jax_ffi

#define ARTICULUS_FFI_FN(...)                                                                      \
    static_cast<XLA_FFI_Handler*>(+[](XLA_FFI_CallFrame* cf) -> XLA_FFI_Error* {                   \
        static auto* h = (__VA_ARGS__).release();                                                  \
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
#define ARTICULUS_FFI_TARGS_11(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_1(T)
#define ARTICULUS_FFI_TARGS_12(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_2(T)
#define ARTICULUS_FFI_TARGS_13(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_3(T)
#define ARTICULUS_FFI_TARGS_14(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_4(T)
#define ARTICULUS_FFI_TARGS_15(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_5(T)
#define ARTICULUS_FFI_TARGS_16(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_6(T)
#define ARTICULUS_FFI_TARGS_17(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_7(T)
#define ARTICULUS_FFI_TARGS_18(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_8(T)
#define ARTICULUS_FFI_TARGS_19(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_9(T)
#define ARTICULUS_FFI_TARGS_20(T) ARTICULUS_FFI_TARGS_10(T) ARTICULUS_FFI_TARGS_10(T)
#define ARTICULUS_FFI_TARGS_23(T) ARTICULUS_FFI_TARGS_20(T) ARTICULUS_FFI_TARGS_3(T)
#define ARTICULUS_FFI_TARGS_25(T) ARTICULUS_FFI_TARGS_20(T) ARTICULUS_FFI_TARGS_5(T)
#define ARTICULUS_FFI_TARGS_26(T) ARTICULUS_FFI_TARGS_20(T) ARTICULUS_FFI_TARGS_6(T)
#define ARTICULUS_FFI_TARGS_28(T) ARTICULUS_FFI_TARGS_20(T) ARTICULUS_FFI_TARGS_8(T)
#define ARTICULUS_FFI_TARGS_30(T) ARTICULUS_FFI_TARGS_20(T) ARTICULUS_FFI_TARGS_10(T)

#define ARTICULUS_FFI_TRETS_0(T)
#define ARTICULUS_FFI_TRETS_1(T)                                                                   \
    .template Ret<::xla::ffi::Buffer<::articulus_py::jax_ffi::ffi_dtype_v<T>>>()
#define ARTICULUS_FFI_TRETS_2(T) ARTICULUS_FFI_TRETS_1(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_3(T) ARTICULUS_FFI_TRETS_2(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_4(T) ARTICULUS_FFI_TRETS_3(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_5(T) ARTICULUS_FFI_TRETS_4(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_6(T) ARTICULUS_FFI_TRETS_5(T) ARTICULUS_FFI_TRETS_1(T)
#define ARTICULUS_FFI_TRETS_12(T) ARTICULUS_FFI_TRETS_6(T) ARTICULUS_FFI_TRETS_6(T)
#define ARTICULUS_FFI_TRETS_14(T) ARTICULUS_FFI_TRETS_12(T) ARTICULUS_FFI_TRETS_2(T)

#define ARTICULUS_FFI_TARGS(N, T) ARTICULUS_FFI_TARGS_##N(T)
#define ARTICULUS_FFI_TRETS(N, T) ARTICULUS_FFI_TRETS_##N(T)
