#pragma once

#include <articulus/config.hpp>

namespace articulus::detail
{

    // Default single-threaded execution policy for algorithm_core::*.
    // Compiles to plain sequential loops with zero overhead on CPU scalar,
    // CPU SIMD, and CUDA ThreadPerItem kernels. CUDA WarpExec / BlockExec
    // implement the exact same 6-method concept to run the same algorithm_core
    // templates cooperatively across warps or blocks in shared memory.
    struct SerialExec
    {
        static constexpr bool is_serial = true;

        ARTICULUS_HD ARTICULUS_FORCEINLINE bool is_leader() const { return true; }
        ARTICULUS_HD ARTICULUS_FORCEINLINE void sync() const { }
        ARTICULUS_HD ARTICULUS_FORCEINLINE bool any_true(bool predicate) const { return predicate; }

        template <class Fn>
        ARTICULUS_HD ARTICULUS_FORCEINLINE void par_for(int count, Fn&& fn) const
        {
            for (int i = 0; i < count; ++i) {
                fn(i);
            }
        }

        template <class Context, class Fn>
        ARTICULUS_HD ARTICULUS_FORCEINLINE void dag_fwd(const Context& context, Fn&& fn) const
        {
            for (int body = 0; body < context.body_count(); ++body) {
                fn(body);
            }
        }

        template <class Context, class Fn>
        ARTICULUS_HD ARTICULUS_FORCEINLINE void dag_fwd_from_level1(
            const Context& context, Fn&& fn) const
        {
            for (int body = 1; body < context.body_count(); ++body) {
                fn(body);
            }
        }

        template <class Context, class Fn>
        ARTICULUS_HD ARTICULUS_FORCEINLINE void dag_bwd_levels(
            const Context& context, Fn&& fn) const
        {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                fn(body);
            }
        }

        template <class Context, class LevelFn, class ScatterFn>
        ARTICULUS_HD ARTICULUS_FORCEINLINE void dag_bwd_colored(
            const Context& context, LevelFn&& level_fn, ScatterFn&& scatter_fn) const
        {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                level_fn(body);
                scatter_fn(body);
            }
        }

        template <class Context, class LevelFn, class ScatterFn>
        ARTICULUS_HD ARTICULUS_FORCEINLINE bool dag_bwd_checked(
            const Context& context, LevelFn&& level_fn, ScatterFn&& scatter_fn) const
        {
            for (int body = context.body_count() - 1; body >= 0; --body) {
                if (!level_fn(body)) {
                    return false;
                }
                scatter_fn(body);
            }
            return true;
        }
    };

} // namespace articulus::detail
