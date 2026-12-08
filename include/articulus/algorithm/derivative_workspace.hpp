#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/force.hpp>
#include <articulus/spatial/matrix6.hpp>
#include <articulus/spatial/motion.hpp>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus
{

    // clang-format off
    /**
     * @brief Reusable scratch for analytical RNEA and ABA derivatives.
     *
     * Kept separate from `Workspace<T>` so ordinary RNEA, ABA, and CRBA calls
     * do not pay for derivative-only storage. Construct once per model and
     * reuse; derivative outputs are dense row-major matrices.
     *
     * @impl
     * Holds the world-frame quantities of the derivative recursions
     * (see `rnea_derivatives`): per body the world velocity and acceleration, the
     * world inertia @f$I_i@f$ and @f$C_i^{\mathsf T}@f$ (which become *subtree sums*
     * after the backward sweep), and per velocity coordinate the vectors
     * @f$c_{0,k},\ \delta v_k,\ e_k@f$; plus two @f$n_v\times n_v@f$ matrices used by
     * `aba_derivatives` for @f$\partial\tau/\partial q@f$ and @f$\partial\tau/\partial v@f$.
     * Total size is about @f$(2\times 6+4\times 36)N_b+34n_v+2n_v^2@f$ scalars.
     *
     * @hint
     * Not thread safe: use one `DerivativeWorkspace` (and one `Workspace`) per concurrent
     * call. It must be paired with the model it was constructed from; mismatches are
     * detected when per-call validation is enabled. The SIMD and CUDA backends do not need
     * one: they allocate equivalent scratch lazily inside their workspace/batch.
     */
    // clang-format on
    template <class T> struct DerivativeWorkspace
    {
        int njoints { };
        int nv { };

        // World-frame velocity / acceleration of every body.
        std::vector<SpatialMotion<T>> world_v;
        std::vector<SpatialMotion<T>> world_a;
        // World-frame 6x6 inertia I and C^T (C = B - I [v x]) per body (see
        // detail/core/rnea_derivatives.hpp); after the backward sweep they
        // hold the SUBTREE sums (composite quantities).
        std::vector<SpatialMatrix6<T>> inertia6;
        std::vector<SpatialMatrix6<T>> coriolis6;
        // The dense JVPs (detail/core/dense_derivatives.hpp): the tangents of I and B^T, and
        // their composites.
        std::vector<SpatialMatrix6<T>> tangent_inertia6;
        std::vector<SpatialMatrix6<T>> tangent_coriolis6;
        // Per velocity coordinate k: c0_k, dv_k = -s_k x v_parent and
        // e_k = s_k x (v_parent + v_body), all world frame.
        std::vector<SpatialMotion<T>> coord_c0;
        std::vector<SpatialMotion<T>> coord_dv;
        std::vector<SpatialMotion<T>> coord_e;
        // aba_derivatives() scratch, nv x nv each: dtau/dq and dtau/dv.
        std::vector<T> dtau_dq_scratch;
        std::vector<T> dtau_dv_scratch;
        // aba_derivatives() without an acceleration output: receives the primal acceleration.
        std::vector<T> discard_a;
        // The dense derivatives of a mimic model, in its tree layout: three nv vectors and two
        // 6 x nv arrays.
        std::vector<T> tree_vectors;
        std::vector<T> tree_frames;
        // step_derivatives() / constrained_step_derivatives() scratch when dv_next_* is null.
        std::vector<T> step_da_scratch;

        explicit DerivativeWorkspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            nv(model.tree_nv()),
            world_v(static_cast<std::size_t>(njoints)),
            world_a(static_cast<std::size_t>(njoints)),
            inertia6(static_cast<std::size_t>(njoints)),
            coriolis6(static_cast<std::size_t>(njoints)),
            tangent_inertia6(static_cast<std::size_t>(njoints)),
            tangent_coriolis6(static_cast<std::size_t>(njoints)),
            coord_c0(static_cast<std::size_t>(nv)),
            coord_dv(static_cast<std::size_t>(nv)),
            coord_e(static_cast<std::size_t>(nv)),
            dtau_dq_scratch(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv)),
            dtau_dv_scratch(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv)),
            discard_a(static_cast<std::size_t>(model.nv())),
            tree_vectors(static_cast<std::size_t>(nv) * 3),
            tree_frames(static_cast<std::size_t>(nv) * 12),
            model_(&model)
        { }

        const Model<T>& model() const { return *model_; }

        SpatialMotion<T>* world_v_data() { return world_v.data(); }
        SpatialMotion<T>* world_a_data() { return world_a.data(); }
        SpatialMatrix6<T>* inertia6_data() { return inertia6.data(); }
        SpatialMatrix6<T>* coriolis6_data() { return coriolis6.data(); }
        SpatialMatrix6<T>* tangent_inertia6_data() { return tangent_inertia6.data(); }
        SpatialMatrix6<T>* tangent_coriolis6_data() { return tangent_coriolis6.data(); }
        SpatialMotion<T>* coord_c0_data() { return coord_c0.data(); }
        SpatialMotion<T>* coord_dv_data() { return coord_dv.data(); }
        SpatialMotion<T>* coord_e_data() { return coord_e.data(); }

        T* step_storage(std::size_t count)
        {
            if (step_da_scratch.size() < count) {
                step_da_scratch.resize(count);
            }
            return step_da_scratch.data();
        }

        DerivativeWorkspace(const DerivativeWorkspace&) = delete;
        DerivativeWorkspace& operator=(const DerivativeWorkspace&) = delete;
        DerivativeWorkspace(DerivativeWorkspace&&) noexcept = default;
        DerivativeWorkspace& operator=(DerivativeWorkspace&&) noexcept = default;

    private:
        const Model<T>* model_ { };
    };

    namespace detail
    {

        template <class T>
        void validate_derivative_workspace(
            const ModelView<T>& model, const DerivativeWorkspace<T>& derivatives)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const std::size_t bodies = static_cast<std::size_t>(model.njoints);
            const int expected_nv = model.nmimic > 0 ? model.tree_nv : model.nv;
            const std::size_t coordinates = static_cast<std::size_t>(expected_nv);
            const bool dimensions_match = derivatives.njoints == model.njoints
                && derivatives.nv == expected_nv && derivatives.world_v.size() == bodies
                && derivatives.world_a.size() == bodies && derivatives.inertia6.size() == bodies
                && derivatives.coriolis6.size() == bodies
                && derivatives.tangent_inertia6.size() == bodies
                && derivatives.tangent_coriolis6.size() == bodies
                && derivatives.coord_c0.size() == coordinates
                && derivatives.coord_dv.size() == coordinates
                && derivatives.coord_e.size() == coordinates
                && derivatives.dtau_dq_scratch.size() == coordinates * coordinates
                && derivatives.dtau_dv_scratch.size() == coordinates * coordinates
                && derivatives.discard_a.size() == static_cast<std::size_t>(model.nv)
                && derivatives.tree_vectors.size() == coordinates * 3
                && derivatives.tree_frames.size() == coordinates * 12;
            if (!dimensions_match) {
                throw std::invalid_argument(
                    "DerivativeWorkspace dimensions do not match the model");
            }
#else
            (void)model;
            (void)derivatives;
#endif
        }

        template <class T>
        void validate_derivative_workspace(
            const Model<T>& model, const DerivativeWorkspace<T>& derivatives)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (&model != &derivatives.model()) {
                throw std::invalid_argument("DerivativeWorkspace belongs to a different model");
            }
#else
            (void)model;
            (void)derivatives;
#endif
            validate_derivative_workspace(model.view(), derivatives);
        }

    } // namespace detail

} // namespace articulus
