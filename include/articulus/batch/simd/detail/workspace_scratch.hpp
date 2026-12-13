#pragma once

// clang-format off
/**
 * @file workspace_scratch.hpp
 * @brief Lazy per-worker derivative, JVP, VJP, simulation step, and mimic scratch storages for
 * `articulus::simd::Workspace`.
 */
// clang-format on

#include <articulus/algorithm/detail/subtree_columns.hpp>
#include <articulus/simd/pack.hpp>
#include <articulus/spatial/force.hpp>
#include <articulus/spatial/matrix6.hpp>
#include <articulus/spatial/motion.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace articulus::simd::detail
{

    // Scratch for Minv and the analytical derivatives, allocated on the
    // first call that needs it (plain rnea/aba/crba never pay for it).
    // Everything is indexed per worker thread (one slot each): jobs run
    // one at a time per thread and always write scratch before reading it.
    template <class T, int Width> struct DerivativeStorage
    {
        using pack_type = Pack<T, Width>;

        // Subtree column lists (see articulus::detail::SubtreeColumns).
        articulus::detail::SubtreeColumns subtree;
        // sum over bodies of subtree column counts (one packed block each).
        int subtree_total { };
        std::vector<SpatialForce<pack_type>> subtree_force;
        // Minv pass 3: subtree.carry_slots rows of nv per worker (a row per body that is
        // live at once, see articulus::detail::SubtreeColumns::carry_slot).
        std::vector<SpatialForce<pack_type>> minv_fcrb;
        std::vector<SpatialForce<pack_type>> minv_u;
        std::vector<SpatialForce<pack_type>> minv_udinv;
        // Minv working matrix, nv x nv per packed robot (row-major).
        std::vector<pack_type> minv;

        // Derivative-only scratch (allocated by ensure_derivatives()).
        std::vector<SpatialMotion<pack_type>> world_v;
        std::vector<SpatialMotion<pack_type>> world_a;
        std::vector<SpatialMatrix6<pack_type>> inertia6;
        std::vector<SpatialMatrix6<pack_type>> coriolis6;
        // The dense JVPs: the tangents of inertia6 and coriolis6.
        std::vector<SpatialMatrix6<pack_type>> tangent_inertia6;
        std::vector<SpatialMatrix6<pack_type>> tangent_coriolis6;
        std::vector<SpatialMotion<pack_type>> coord_c0;
        std::vector<SpatialMotion<pack_type>> coord_dv;
        std::vector<SpatialMotion<pack_type>> coord_e;
        // dtau/dq and dtau/dv, nv x nv per packed robot (row-major).
        std::vector<pack_type> dtau_dq;
        std::vector<pack_type> dtau_dv;
        // Used when a caller does not want the primal acceleration.
        std::vector<T> acceleration;
        bool derivatives_ready { false };
    };

    // Scratch for the forward-mode (JVP) algorithms (rnea_jvp, mass_matvec, aba_jvp,
    // inverse_mass_matvec), allocated on the first call that needs it (plain
    // rnea/aba/crba/Minv never pay for it). One tangent companion per body, indexed
    // per worker thread exactly like DerivativeStorage/MimicStorage.
    template <class T, int Width> struct JvpStorage
    {
        using pack_type = Pack<T, Width>;

        std::vector<SpatialMotion<pack_type>> tangent_velocity;
        std::vector<SpatialMotion<pack_type>> tangent_acceleration;
        std::vector<SpatialForce<pack_type>> tangent_force;
        std::vector<pack_type> tangent_u;
        std::vector<Mask<T, Width>> aba_failed;
        std::vector<T> frame_tangent_scratch;
        int workers { 0 };
        bool ready { false };
    };

    // Scratch for the reverse-mode (VJP) algorithms (rnea_vjp, aba_vjp), allocated
    // on the first call that needs it. velocity_cotangent/acceleration_cotangent
    // are force-typed (cotangents of SpatialMotion primal quantities);
    // force_cotangent is motion-typed (cotangent of a SpatialForce primal
    // quantity) -- see detail/core/rnea_vjp.hpp. aba_vjp()'s matrix-free mass
    // solve reuses JvpStorage::tangent_force/tangent_acceleration (the same
    // scratch role aba_jvp()'s identical solve already plays them), not a
    // separate buffer here.
    template <class T, int Width> struct VjpStorage
    {
        using pack_type = Pack<T, Width>;

        std::vector<SpatialForce<pack_type>> velocity_cotangent;
        std::vector<SpatialForce<pack_type>> acceleration_cotangent;
        std::vector<SpatialMotion<pack_type>> force_cotangent;
        // inverse_mass_matvec_vjp only, flat over the batch: the outputs of the nested
        // mass_matvec_vjp that it does not return.
        std::vector<T> mass_y;
        std::vector<T> mass_x_bar;
        bool ready { false };
    };

    // Scratch for the steps (simd::step, simd::constrained_step and their JVPs and VJPs),
    // flat over the batch: the arrays passed between the algorithms a step composes.
    // Allocated on the first step call; nothing is allocated after it.
    template <class T> struct StepStorage
    {
        std::vector<T> tau;
        std::vector<T> dtau;
        std::vector<T> a;
        std::vector<T> da;
        std::vector<T> a_bar;
        std::vector<T> q_bar;
        std::vector<T> v_bar;
        std::vector<T> group_dtau;
        std::vector<T> group_da;
        // step_derivatives' acceleration Jacobians the caller does not ask for, grown to the
        // largest size needed.
        std::vector<T> derivative_matrices;
        bool ready { false };
    };

    // Scratch of the cluster ABA / Minv, one slot per worker thread.
    template <class T, int Width> struct MimicStorage
    {
        using pack_type = Pack<T, Width>;

        std::size_t K { }; // open-variable slots
        std::size_t K2 { }; // their squares
        std::size_t C { }; // clusters
        std::size_t TMP { };
        std::size_t E { }; // Minv right-hand sides
        std::size_t Y { }; // clusters x nv
        std::vector<SpatialForce<pack_type>> ub;
        std::vector<SpatialForce<pack_type>> ustar;
        std::vector<pack_type> dacc, dstar, eacc, estar, value, tmp, minv_e, minv_y;
        std::vector<int> sq_offset, e_offset, start;
        bool ready { false };
    };

    // Tree-layout state of a mimic model (batch layout, like q / v / a).
    template <class T> struct TreeState
    {
        std::vector<T> q, v, a, dense_a, dense_b, dense_c, reduced_a, reduced_b;
        // The dense derivatives: three nt vectors and two 6 x nt arrays per robot.
        std::vector<T> dense_vectors, dense_frames;
        std::vector<std::int32_t> map;
        std::vector<T> weight;
        int nt { };
        int ntq { };
    };

} // namespace articulus::simd::detail
