#pragma once

#include <articulus/algorithm/detail/core/aba.hpp>
#include <articulus/algorithm/detail/core/aba_mimic.hpp>

#include "dynamics_context.hpp"

namespace articulus::cuda::detail
{

    // The primal ABA of robot `env` on a context whose velocities are computed: the
    // constraint-embedding recursion of a mimic model, otherwise the plain one. A failed
    // factorization goes through handle_aba_failure and skips the forward pass; returns whether
    // the factorization succeeded.
    template <class Context, class T>
    __device__ __forceinline__ bool primal_aba(Context& context, const ModelView<T>& model, int env)
    {
        namespace core = articulus::detail::algorithm_core;
        core::initialize_aba(context);
        bool ok;
        if constexpr (Context::has_mimic) {
            core::initialize_mimic_clusters(context);
            ok = core::backward_aba_clustered<true>(context);
        } else {
            ok = core::backward_aba(context);
        }
        if (!ok) {
            context.handle_aba_failure(0);
        } else if constexpr (Context::has_mimic) {
            core::forward_aba_clustered(context, root_acceleration(model, env));
        } else {
            core::forward_aba(context, root_acceleration(model, env));
        }
        context.finish_aba();
        return ok;
    }

} // namespace articulus::cuda::detail
