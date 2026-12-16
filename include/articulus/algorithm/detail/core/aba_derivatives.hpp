#pragma once

#include <articulus/algorithm/detail/core/inverse_mass_matrix.hpp>
#include <articulus/algorithm/detail/core/rnea_derivatives.hpp>

namespace articulus::detail::algorithm_core
{

    // Fused ABA derivatives. Calling rnea_derivatives() and
    // inverse_mass_matrix() as two independent algorithms after aba() itself
    // is correct (see aba_derivatives.hpp's earlier, unfused version) but
    // wasteful: all three do an O(n) tree traversal, and two pieces of work
    // are pure duplication rather than merely similar-shaped -
    //
    //   - aba()'s own forward_velocities()/forward_aba() already leave the
    //     ABA-consistent per-body v_i and a_i sitting in the workspace, which
    //     is exactly what rnea_derivatives() needs to be evaluated at (it
    //     never touches a_input directly - see detail/core/rnea_derivatives.hpp).
    //     Calling rnea_derivatives(context, root_acceleration) as the all-in-one
    //     entry point would recompute those same v_i/a_i values a second time
    //     via its own forward_velocities()/forward_accelerations() calls.
    //   - inverse_mass_matrix() needs exactly the articulated_inertia / U /
    //     D_factor / D_inverse_scalar quantities backward_aba() already
    //     leaves behind - calling inverse_mass_matrix(context, Minv) would
    //     redundantly re-run initialize_aba()+backward_aba() (the most
    //     expensive of the three traversals, per-joint Cholesky
    //     factorizations included) a second time.
    //
    // So this calls the individual passes directly instead of the two
    // algorithms' own all-in-one entry points, skipping exactly the
    // redundant ones and nothing else - every remaining call is still doing
    // genuinely new work its neighbours do not already provide.
    template <class Context, class Exec = SerialExec>
    ARTICULUS_HD bool aba_derivatives(Context& context,
        const SpatialMotion<typename Context::value_type>& root_acceleration,
        typename Context::scalar_type* Minv, const Exec& exec = { })
    {
        forward_velocities(context, exec);
        initialize_aba(context, exec);
        if (!backward_aba(context, exec)) {
            return false;
        }
        forward_aba(context, root_acceleration, exec);
        if (exec.is_leader()) {
            context.finish_aba();
        }

        initialize_rnea_forces(context, exec);
        compute_world_frame(context, exec);
        rnea_derivatives_world_passes(context, exec);

        fill_inverse_mass_matrix(context, Minv, true, exec);
        return true;
    }

} // namespace articulus::detail::algorithm_core
