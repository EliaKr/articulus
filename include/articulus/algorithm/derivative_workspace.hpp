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

    // Scratch storage for analytical RNEA/ABA derivatives, kept separate from
    // Workspace<T> so that plain rnea()/aba()/crba() calls do not pay for it.
    //
    // The recursion runs in the world frame (see
    // detail/core/rnea_derivatives.hpp): per-body world velocity/acceleration,
    // world inertia and Coriolis-type matrix (accumulated to subtree sums),
    // and per-coordinate constants.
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
        // Per velocity coordinate k: c0_k, dv_k = -s_k x v_parent and
        // e_k = s_k x (v_parent + v_body), all world frame.
        std::vector<SpatialMotion<T>> coord_c0;
        std::vector<SpatialMotion<T>> coord_dv;
        std::vector<SpatialMotion<T>> coord_e;
        // aba_derivatives() scratch, nv x nv each: dtau/dq and dtau/dv.
        std::vector<T> dtau_dq_scratch;
        std::vector<T> dtau_dv_scratch;

        explicit DerivativeWorkspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            nv(model.nv()),
            world_v(static_cast<std::size_t>(njoints)),
            world_a(static_cast<std::size_t>(njoints)),
            inertia6(static_cast<std::size_t>(njoints)),
            coriolis6(static_cast<std::size_t>(njoints)),
            coord_c0(static_cast<std::size_t>(nv)),
            coord_dv(static_cast<std::size_t>(nv)),
            coord_e(static_cast<std::size_t>(nv)),
            dtau_dq_scratch(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv)),
            dtau_dv_scratch(static_cast<std::size_t>(nv) * static_cast<std::size_t>(nv)),
            model_(&model)
        { }

        const Model<T>& model() const { return *model_; }

        SpatialMotion<T>* world_v_data() { return world_v.data(); }
        SpatialMotion<T>* world_a_data() { return world_a.data(); }
        SpatialMatrix6<T>* inertia6_data() { return inertia6.data(); }
        SpatialMatrix6<T>* coriolis6_data() { return coriolis6.data(); }
        SpatialMotion<T>* coord_c0_data() { return coord_c0.data(); }
        SpatialMotion<T>* coord_dv_data() { return coord_dv.data(); }
        SpatialMotion<T>* coord_e_data() { return coord_e.data(); }

        DerivativeWorkspace(const DerivativeWorkspace&) = delete;
        DerivativeWorkspace& operator=(const DerivativeWorkspace&) = delete;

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
            const std::size_t coordinates = static_cast<std::size_t>(model.nv);
            const bool dimensions_match = derivatives.njoints == model.njoints
                && derivatives.nv == model.nv && derivatives.world_v.size() == bodies
                && derivatives.world_a.size() == bodies && derivatives.inertia6.size() == bodies
                && derivatives.coriolis6.size() == bodies
                && derivatives.coord_c0.size() == coordinates
                && derivatives.coord_dv.size() == coordinates
                && derivatives.coord_e.size() == coordinates
                && derivatives.dtau_dq_scratch.size() == coordinates * coordinates
                && derivatives.dtau_dv_scratch.size() == coordinates * coordinates;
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
