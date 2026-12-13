#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/force.hpp>
#include <articulus/spatial/motion.hpp>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus
{

    // clang-format off
    /**
     * @brief Reusable scratch for the forward-mode (JVP) companion of RNEA.
     *
     * Kept separate from `Workspace<T>` so ordinary RNEA, ABA, and CRBA calls
     * do not pay for JVP-only storage. Construct once per model and reuse.
     *
     * @impl
     * Holds one tangent spatial velocity, acceleration, and force per body -
     * the directional-derivative companions `rnea_jvp()` propagates alongside
     * the primal recursion's own `velocity`/`acceleration`/`force` (see
     * `Workspace<T>`), and two `nv` vectors for `mass_matvec_jvp()` and
     * `inverse_mass_matvec_jvp()`. Total size is `3 * njoints` spatial 6-vectors
     * and `2 * nv` scalars, i.e. `O(N_b)`, unlike `DerivativeWorkspace`'s
     * `O(n_v^2)` full-Jacobian scratch.
     *
     * @hint
     * Not thread safe: use one `JvpWorkspace` (and one `Workspace`) per
     * concurrent call. It must be paired with the model it was constructed
     * from; mismatches are detected when per-call validation is enabled.
     */
    // clang-format on
    template <class T> struct JvpWorkspace
    {
        int njoints { };

        std::vector<SpatialMotion<T>> tangent_velocity;
        std::vector<SpatialMotion<T>> tangent_acceleration;
        std::vector<SpatialForce<T>> tangent_force;
        // mass_matvec_jvp() and inverse_mass_matvec_jvp() only, nv each: the zero velocity of
        // their RNEA evaluations (stays zero) and the torques their primal RNEA discards.
        std::vector<T> mass_zero;
        std::vector<T> mass_tau;

        explicit JvpWorkspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            tangent_velocity(static_cast<std::size_t>(njoints)),
            tangent_acceleration(static_cast<std::size_t>(njoints)),
            tangent_force(static_cast<std::size_t>(njoints)),
            mass_zero(static_cast<std::size_t>(model.nv()), T(0)),
            mass_tau(static_cast<std::size_t>(model.nv())),
            model_(&model)
        { }

        const Model<T>& model() const { return *model_; }

        SpatialMotion<T>* tangent_velocity_data() { return tangent_velocity.data(); }
        SpatialMotion<T>* tangent_acceleration_data() { return tangent_acceleration.data(); }
        SpatialForce<T>* tangent_force_data() { return tangent_force.data(); }

        JvpWorkspace(const JvpWorkspace&) = delete;
        JvpWorkspace& operator=(const JvpWorkspace&) = delete;
        JvpWorkspace(JvpWorkspace&&) noexcept = default;
        JvpWorkspace& operator=(JvpWorkspace&&) noexcept = default;

    private:
        const Model<T>* model_ { };
    };

    namespace detail
    {

        template <class T>
        void validate_jvp_workspace(const ModelView<T>& model, const JvpWorkspace<T>& jvp)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t bodies = static_cast<std::size_t>(model.njoints);
            const std::size_t coordinates = static_cast<std::size_t>(model.nv);
            const bool dimensions_match = jvp.njoints == model.njoints
                && jvp.tangent_velocity.size() == bodies
                && jvp.tangent_acceleration.size() == bodies && jvp.tangent_force.size() == bodies
                && jvp.mass_zero.size() == coordinates && jvp.mass_tau.size() == coordinates;
            if (!dimensions_match) {
                throw std::invalid_argument("JvpWorkspace dimensions do not match the model");
            }
#else
            (void)model;
            (void)jvp;
#endif
        }

        template <class T>
        void validate_jvp_workspace(const Model<T>& model, const JvpWorkspace<T>& jvp)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (&model != &jvp.model()) {
                throw std::invalid_argument("JvpWorkspace belongs to a different model");
            }
#else
            (void)model;
            (void)jvp;
#endif
            validate_jvp_workspace(model.view(), jvp);
        }

    } // namespace detail

} // namespace articulus
