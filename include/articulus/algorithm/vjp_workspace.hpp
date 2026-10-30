#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/force.hpp>
#include <articulus/spatial/motion.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus
{

    // clang-format off
    /**
     * @brief Reusable scratch for the reverse-mode (VJP) companion of RNEA/ABA.
     *
     * Kept separate from `Workspace<T>` and `JvpWorkspace<T>` so ordinary
     * RNEA/ABA/CRBA and forward-mode calls do not pay for VJP-only storage.
     * Construct once per model and reuse.
     *
     * @impl
     * Holds one velocity, acceleration, and force cotangent per body -- the
     * reverse-mode companions `rnea_vjp()`/`aba_vjp()` propagate alongside the
     * primal recursion's own `velocity`/`acceleration`/`force` (see
     * `Workspace<T>`). Per the motion/force duality, `velocity_cotangent`
     * and `acceleration_cotangent` are `SpatialForce`-typed (cotangents of
     * `SpatialMotion` primal quantities) while `force_cotangent` is
     * `SpatialMotion`-typed. Total size is `3 * njoints` spatial 6-vectors,
     * same order as `JvpWorkspace`.
     *
     * @hint
     * Not thread safe: use one `VjpWorkspace` (and one `Workspace`) per
     * concurrent call. It must be paired with the model it was constructed
     * from; mismatches are detected when per-call validation is enabled.
     */
    // clang-format on
    template <class T> struct VjpWorkspace
    {
        int njoints { };

        std::vector<SpatialForce<T>> velocity_cotangent;
        std::vector<SpatialForce<T>> acceleration_cotangent;
        std::vector<SpatialMotion<T>> force_cotangent;
        // aba_vjp() only: discards rnea_vjp_reverse()'s own a_bar output,
        // which has no meaning for aba_vjp (ABA has no acceleration input of
        // its own; that differentiation already happens via the mass solve
        // that produces aba_vjp's tau_bar output).
        std::vector<T> discard_a_bar;
        // aba_vjp() only: the matrix-free M(q)^-1 . a_bar solve's own "p"
        // accumulator and recovered delta-acceleration, exactly the same
        // scratch role JvpWorkspace::tangent_force/tangent_acceleration play
        // for aba_jvp()'s identical solve (see
        // detail/core/aba_jvp.hpp::solve_mass_from_aba_factors). Kept here,
        // not borrowed from a JvpWorkspace, so aba_vjp() does not require one.
        std::vector<SpatialForce<T>> mass_solve_force;
        std::vector<SpatialMotion<T>> mass_solve_acceleration;
        // mass_matvec_vjp() and inverse_mass_matvec_vjp() only, nv each: the zero velocity and
        // acceleration of their RNEA evaluations (stays zero), the outputs of the two rnea_vjp()
        // calls that are combined or discarded, and the outputs of the nested mass_matvec_vjp().
        std::vector<T> mass_zero;
        std::vector<T> mass_tau;
        std::vector<T> mass_tau_at_zero;
        std::vector<T> mass_q_bar_at_zero;
        std::vector<T> mass_v_bar;
        std::vector<T> mass_a_bar_at_zero;
        std::vector<T> mass_y;
        std::vector<T> mass_x_bar;

        explicit VjpWorkspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            velocity_cotangent(static_cast<std::size_t>(njoints)),
            acceleration_cotangent(static_cast<std::size_t>(njoints)),
            force_cotangent(static_cast<std::size_t>(njoints)),
            discard_a_bar(static_cast<std::size_t>(model.nv())),
            mass_solve_force(static_cast<std::size_t>(njoints)),
            mass_solve_acceleration(static_cast<std::size_t>(njoints)),
            mass_zero(static_cast<std::size_t>(model.nv()), T(0)),
            mass_tau(static_cast<std::size_t>(model.nv())),
            mass_tau_at_zero(static_cast<std::size_t>(model.nv())),
            mass_q_bar_at_zero(static_cast<std::size_t>(model.nv())),
            mass_v_bar(static_cast<std::size_t>(model.nv())),
            mass_a_bar_at_zero(static_cast<std::size_t>(model.nv())),
            mass_y(static_cast<std::size_t>(model.nv())),
            mass_x_bar(static_cast<std::size_t>(model.nv())),
            model_(&model)
        { }

        const Model<T>& model() const { return *model_; }

        SpatialForce<T>* velocity_cotangent_data() { return velocity_cotangent.data(); }
        SpatialForce<T>* acceleration_cotangent_data() { return acceleration_cotangent.data(); }
        SpatialMotion<T>* force_cotangent_data() { return force_cotangent.data(); }
        T* discard_a_bar_data() { return discard_a_bar.data(); }
        SpatialForce<T>* mass_solve_force_data() { return mass_solve_force.data(); }
        SpatialMotion<T>* mass_solve_acceleration_data() { return mass_solve_acceleration.data(); }

        void zero()
        {
            std::fill(velocity_cotangent.begin(), velocity_cotangent.end(), SpatialForce<T> { });
            std::fill(
                acceleration_cotangent.begin(), acceleration_cotangent.end(), SpatialForce<T> { });
            std::fill(force_cotangent.begin(), force_cotangent.end(), SpatialMotion<T> { });
        }

        VjpWorkspace(const VjpWorkspace&) = delete;
        VjpWorkspace& operator=(const VjpWorkspace&) = delete;

    private:
        const Model<T>* model_ { };
    };

    namespace detail
    {

        template <class T>
        void validate_vjp_workspace(const ModelView<T>& model, const VjpWorkspace<T>& vjp)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t bodies = static_cast<std::size_t>(model.njoints);
            const bool dimensions_match = vjp.njoints == model.njoints
                && vjp.velocity_cotangent.size() == bodies
                && vjp.acceleration_cotangent.size() == bodies
                && vjp.force_cotangent.size() == bodies
                && vjp.discard_a_bar.size() == static_cast<std::size_t>(model.nv);
            if (!dimensions_match) {
                throw std::invalid_argument("VjpWorkspace dimensions do not match the model");
            }
#else
            (void)model;
            (void)vjp;
#endif
        }

        template <class T>
        void validate_vjp_workspace(const Model<T>& model, const VjpWorkspace<T>& vjp)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (&model != &vjp.model()) {
                throw std::invalid_argument("VjpWorkspace belongs to a different model");
            }
#else
            (void)model;
            (void)vjp;
#endif
            validate_vjp_workspace(model.view(), vjp);
        }

    } // namespace detail

} // namespace articulus
