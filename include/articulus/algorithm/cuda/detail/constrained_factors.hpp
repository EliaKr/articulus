#pragma once

// CUDA counterpart of simd/detail/constrained_factors.hpp: constrained_aba() with the recursive
// solver keeping each robot's factors of M + k J^T J of its last solve and their mu, and a
// constrained_aba_vjp that starts from them instead of solving the dynamics again (internal:
// articulus.torch calls the first in its forward and the second in its backward).
//
// The kept array is AbaFactorLayout's (algorithm/cuda/detail/aba_factors.hpp: the factors, then
// the batch's a), then each robot's mu: AbaFactorLayout::entries() + batch entries on the
// batch's device. The backward copies the factors into the batch's scratch (the cotangent may lower
// mu and refactor there), so the kept array stays as the forward left it.

#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/detail/direct_kept.hpp>
#include <articulus/model/contacts.hpp>

#include <cstddef>

namespace articulus::cuda::detail
{

    // A tangent group (constrained_aba_jvp with a TangentGroup of count > 1): the scratch slots
    // of its tangent batch (Batch::tangent_batch) holding the kept factors and the rows' a,
    // lambda and references.
    inline constexpr int tangent_group_kept_slot = 0;
    inline constexpr int tangent_group_a_slot = 1;
    inline constexpr int tangent_group_lambda_slot = 2;
    inline constexpr int tangent_group_references_slot = 3;

    // dst[(robot * count + j) * dims + i] = src[robot * dims + i] on `stream`.
    template <class T>
    void repeat_rows(const T* src, T* dst, int robots, int dims, int count, cudaStream_t stream);

    extern template void repeat_rows<float>(const float*, float*, int, int, int, cudaStream_t);
    extern template void repeat_rows<double>(const double*, double*, int, int, int, cudaStream_t);

    // Each robot's mu, after a (recursive solver).
    template <class T>
    ARTICULUS_HD T* constrained_kept_mu(const AbaFactorLayout<T>& layout, T* kept)
    {
        return layout.a(kept) + static_cast<std::size_t>(layout.nv) * layout.batch;
    }

    // Kept dense-factor layout for a CUDA batch with attached contacts (direct solver).
    template <class T>
    inline articulus::detail::DirectFactorLayout<T> direct_factor_layout(
        const DeviceModel<T>& model, const Batch<T>& batch)
    {
        const auto& host = model.host_model();
        return articulus::detail::make_direct_factor_layout<T>(host.coordinate_parent().data(),
            host.nv(), batch.contact_force_dimension(), batch.contact_count(), batch.batch_size());
    }

    template <class T>
    inline std::size_t direct_factor_entries(
        const Model<T>& model, const ContactSet<T>& contacts, std::size_t robots)
    {
        return articulus::detail::make_direct_factor_layout<T>(model.coordinate_parent().data(),
            model.nv(), contacts.force_dimension(), contacts.size(), static_cast<int>(robots))
            .entries();
    }

    // constrained_aba() with the recursive solver, also writing its factors, mu and a into
    // `kept` (with the batch's uploaded q, v, tau, external forces and attached contacts).
    template <class T>
    void constrained_aba_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references, T* kept,
        cudaStream_t stream);

    // constrained_aba_vjp()'s q_bar, v_bar and tau_bar from what constrained_aba_keep_factors()
    // left in `kept` for the same inputs, and its lambda.
    template <class T>
    void constrained_aba_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, const T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, const T* references, const T* kept, cudaStream_t stream);

    // constrained_step() with the recursive solver, also keeping its dynamics' factors, mu and a
    // in `kept` (with the batch's uploaded q, v, effective tau, external forces and contacts).
    template <class T>
    void constrained_step_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda,
        const T* references, T* kept, cudaStream_t stream);

    // constrained_step_vjp()'s q_bar, v_bar and tau_bar from what constrained_step_keep_factors()
    // left in `kept` for the same inputs, its v_next and lambda.
    template <class T>
    void constrained_step_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, const T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references, const T* kept, cudaStream_t stream);

    // impulse_dynamics() with the recursive solver, also keeping its factors, mu and the velocity
    // jump (in a's place) in `kept`.
    template <class T>
    void impulse_dynamics_keep_factors(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse, T* kept, cudaStream_t stream);

    // impulse_dynamics_vjp()'s q_bar and v_bar from what impulse_dynamics_keep_factors() left in
    // `kept` for the same inputs, and its impulses.
    template <class T>
    void impulse_dynamics_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        T restitution, const ConstraintSettings<T>& settings, const T* v_plus_bar,
        const T* impulse_bar, const T* impulse, T* q_bar, T* v_bar, const T* kept,
        cudaStream_t stream);

    // Direct solver VJP from the forward's solution (skips free dynamics and forward solve, no
    // kept factor array).
    template <class T>
    void direct_constrained_aba_vjp_from_solution(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, const T* a,
        const T* lambda, T* q_bar, T* v_bar, T* tau_bar, const T* references, cudaStream_t stream);

    template <class T>
    void direct_constrained_step_vjp_from_solution(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* a, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, const T* lambda_bar, const T* lambda, T* q_bar,
        T* v_bar, T* tau_bar, const T* references, cudaStream_t stream);

    template <class T>
    void direct_impulse_dynamics_vjp_from_solution(const DeviceModel<T>& model, Batch<T>& batch,
        T restitution, const ConstraintSettings<T>& settings, const T* v_plus_bar,
        const T* impulse_bar, const T* v_plus, const T* impulse, T* q_bar, T* v_bar,
        cudaStream_t stream);

    extern template void direct_constrained_aba_vjp_from_solution<float>(const DeviceModel<float>&,
        Batch<float>&, const ConstraintSettings<float>&, const float*, const float*, const float*,
        const float*, float*, float*, float*, const float*, cudaStream_t);
    extern template void direct_constrained_aba_vjp_from_solution<double>(
        const DeviceModel<double>&, Batch<double>&, const ConstraintSettings<double>&,
        const double*, const double*, const double*, const double*, double*, double*, double*,
        const double*, cudaStream_t);
    extern template void direct_constrained_step_vjp_from_solution<float>(const DeviceModel<float>&,
        Batch<float>&, const ConstraintSettings<float>&, float, const float*, const float*,
        const float*, const float*, const float*, const float*, float*, float*, float*,
        const float*, cudaStream_t);
    extern template void direct_constrained_step_vjp_from_solution<double>(
        const DeviceModel<double>&, Batch<double>&, const ConstraintSettings<double>&, double,
        const double*, const double*, const double*, const double*, const double*, const double*,
        double*, double*, double*, const double*, cudaStream_t);
    extern template void direct_impulse_dynamics_vjp_from_solution<float>(const DeviceModel<float>&,
        Batch<float>&, float, const ConstraintSettings<float>&, const float*, const float*,
        const float*, const float*, float*, float*, cudaStream_t);
    extern template void direct_impulse_dynamics_vjp_from_solution<double>(
        const DeviceModel<double>&, Batch<double>&, double, const ConstraintSettings<double>&,
        const double*, const double*, const double*, const double*, double*, double*, cudaStream_t);

    extern template void impulse_dynamics_keep_factors<float>(const DeviceModel<float>&,
        Batch<float>&, float, const ConstraintSettings<float>&, float*, float*, float*,
        cudaStream_t);
    extern template void impulse_dynamics_keep_factors<double>(const DeviceModel<double>&,
        Batch<double>&, double, const ConstraintSettings<double>&, double*, double*, double*,
        cudaStream_t);
    extern template void impulse_dynamics_vjp_from_factors<float>(const DeviceModel<float>&,
        Batch<float>&, float, const ConstraintSettings<float>&, const float*, const float*,
        const float*, float*, float*, const float*, cudaStream_t);
    extern template void impulse_dynamics_vjp_from_factors<double>(const DeviceModel<double>&,
        Batch<double>&, double, const ConstraintSettings<double>&, const double*, const double*,
        const double*, double*, double*, const double*, cudaStream_t);
    extern template void constrained_aba_keep_factors<float>(const DeviceModel<float>&,
        Batch<float>&, const ConstraintSettings<float>&, float*, float*, const float*, float*,
        cudaStream_t);
    extern template void constrained_aba_keep_factors<double>(const DeviceModel<double>&,
        Batch<double>&, const ConstraintSettings<double>&, double*, double*, const double*, double*,
        cudaStream_t);
    extern template void constrained_aba_vjp_from_factors<float>(const DeviceModel<float>&,
        Batch<float>&, const ConstraintSettings<float>&, const float*, const float*, const float*,
        float*, float*, float*, const float*, const float*, cudaStream_t);
    extern template void constrained_aba_vjp_from_factors<double>(const DeviceModel<double>&,
        Batch<double>&, const ConstraintSettings<double>&, const double*, const double*,
        const double*, double*, double*, double*, const double*, const double*, cudaStream_t);

    extern template void constrained_step_keep_factors<float>(const DeviceModel<float>&,
        Batch<float>&, const ConstraintSettings<float>&, float, float*, float*, float*,
        const float*, float*, cudaStream_t);
    extern template void constrained_step_keep_factors<double>(const DeviceModel<double>&,
        Batch<double>&, const ConstraintSettings<double>&, double, double*, double*, double*,
        const double*, double*, cudaStream_t);
    extern template void constrained_step_vjp_from_factors<float>(const DeviceModel<float>&,
        Batch<float>&, const ConstraintSettings<float>&, float, const float*, const float*,
        const float*, const float*, const float*, float*, float*, float*, const float*,
        const float*, cudaStream_t);
    extern template void constrained_step_vjp_from_factors<double>(const DeviceModel<double>&,
        Batch<double>&, const ConstraintSettings<double>&, double, const double*, const double*,
        const double*, const double*, const double*, double*, double*, double*, const double*,
        const double*, cudaStream_t);

} // namespace articulus::cuda::detail
