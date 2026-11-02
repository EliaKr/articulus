#pragma once

// clang-format off
/**
 * @file mass_matvec.hpp
 * @brief Packed CPU SIMD mass matrix applied to a vector, without assembling it.
 *
 * @details
 * The scalar `articulus::mass_matvec` evaluated on `Width` independent robots per pack:
 * @f$M(q)\,x@f$ in one forward+backward tree pass, never assembling @f$M@f$. Only the value
 * type differs from the scalar backend; the recursion
 * (`articulus::detail::algorithm_core::mass_matrix_vector_product`) is the exact same shared
 * code, including its mimic projection (`project_mimic_mass_matrix_vector_product`), which does
 * not need the tree-expansion `crba()` itself uses for mimic models -- this stays in each
 * body's own local frame exactly like `rnea_jvp`.
 *
 * @see articulus::mass_matvec
 */
// clang-format on

#include <articulus/algorithm/detail/core/mass_matvec.hpp>
#include <articulus/algorithm/simd/detail/dynamics_context.hpp>

namespace articulus::simd
{

    namespace detail
    {

        template <bool HasMimic, ArrayLayout Layout, class T, int Width>
        void mass_matvec_pass(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* Mx)
        {
            auto& jvp_storage = workspace.jvp_storage();
            const int nv = model.nv();
            for_each_block_pack<HasMimic, Layout>(model, workspace, q,
                [&](int packed_robot, int worker, PackBlock<T, Width, Layout>& block) {
                    const T* pack_x = block.input(x, nv);
                    T* pack_Mx = block.output(nv);
                    DynamicsPassContext<T, Width, HasMimic> context { model, workspace, nullptr,
                        nullptr, packed_robot, nullptr, nullptr, nullptr, nullptr };
                    context.slot = worker;
                    block.attach(context);
                    context.da_input = pack_x;
                    context.dtau_output = pack_Mx;
                    context.jvp_storage = &jvp_storage;
                    articulus::detail::algorithm_core::mass_matrix_vector_product(context);
                    block.store(pack_Mx, Mx, nv);
                });
        }

        template <bool Validate, ArrayLayout Layout = ArrayLayout::coordinate_major, class T,
            int Width>
        void mass_matvec_impl(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* Mx)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if constexpr (Validate) {
                detail::validate_workspace(model, workspace);
                const auto n = static_cast<std::size_t>(workspace.batch_size());
                articulus::detail::require_buffer(q, n * model.nq(), "q input");
                articulus::detail::require_buffer(x, n * model.nv(), "x input");
                articulus::detail::require_buffer(Mx, n * model.nv(), "Mx output");
            }
#else
            (void)Validate;
#endif
            workspace.invalidate_body_state();
            if (model.num_mimic_joints() > 0) {
                mass_matvec_pass<true, Layout>(model, workspace, q, x, Mx);
            } else {
                mass_matvec_pass<false, Layout>(model, workspace, q, x, Mx);
            }
        }

    } // namespace detail

    // clang-format off
    /**
     * @brief Compute @f$Mx=M(q)\,x@f$ directly, without assembling @f$M@f$, for every robot in
     * the batch.
     *
     * @param model Shared articulated model.
     * @param workspace SIMD workspace built for `model` and the batch size.
     * @param q Configurations, `q[coordinate * batch_size + env]`.
     * @param x Input vector, same layout.
     * @param Mx Output @f$M(q)x@f$, same layout.
     *
     * @hint Position-only (no `v`, bias, gravity, or external-force state).
     * @see articulus::mass_matvec, crba
     */
    // clang-format on
    template <class T, int Width = native_width_v<T>>
    void mass_matvec(
        const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* Mx)
    {
        detail::mass_matvec_impl<true>(model, workspace, q, x, Mx);
    }

    // `simd::robot_major` runs the same algorithm on robot-major arrays,
    // `q[robot * nq + coordinate]` and `v[robot * nv + coordinate]`, inputs and outputs alike,
    // without external forces.
    namespace robot_major
    {

        template <class T, int Width>
        void mass_matvec(
            const Model<T>& model, Workspace<T, Width>& workspace, const T* q, const T* x, T* Mx)
        {
            simd::detail::mass_matvec_impl<true, ArrayLayout::robot_major>(
                model, workspace, q, x, Mx);
        }

    } // namespace robot_major

} // namespace articulus::simd
