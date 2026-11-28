#pragma once

// CUDA counterpart of algorithm/detail/rnea_state.hpp: RNEA that keeps its per-body state for every
// robot, and an rnea_vjp that starts from it instead of running RNEA again (internal:
// articulus.torch calls the first in its forward and the second in its backward).
//
// The device kernels keep this state in global memory anyway (the workspace's coordinate-major
// arrays, entry * batch + robot), so the kept array has the same layout and the kernels read and
// write it in place of the workspace's: the whole state is kept (Xup, v, a and f), with no copy,
// and the backward runs only the reverse pass. The kept array is one device buffer the caller
// owns, RneaStateLayout::entries() entries of the precision.

#include <articulus/batch/cuda/batch.hpp>
#include <articulus/config.hpp>

#include <cstddef>

namespace articulus::cuda::detail
{

    template <class T> struct RneaStateLayout
    {
        int batch { };
        int bodies { };

        ARTICULUS_HD std::size_t per_array() const
        {
            return static_cast<std::size_t>(bodies) * static_cast<std::size_t>(batch);
        }

        ARTICULUS_HD std::size_t entries() const { return 30 * per_array(); }

        ARTICULUS_HD SpatialTransform<T>* Xup(T* kept) const
        {
            return reinterpret_cast<SpatialTransform<T>*>(kept);
        }

        ARTICULUS_HD SpatialMotion<T>* v(T* kept) const
        {
            return reinterpret_cast<SpatialMotion<T>*>(Xup(kept) + per_array());
        }

        ARTICULUS_HD SpatialMotion<T>* a(T* kept) const { return v(kept) + per_array(); }

        ARTICULUS_HD SpatialForce<T>* f(T* kept) const
        {
            return reinterpret_cast<SpatialForce<T>*>(a(kept) + per_array());
        }
    };

    template <class T> RneaStateLayout<T> rnea_state_layout(const Batch<T>& batch)
    {
        return { batch.batch_size(), batch.model_view().njoints };
    }

    // rnea(), with its per-body state written into `kept` (rnea_state_layout(batch).entries()
    // entries on the batch's device); the torques go to the batch's tau, as rnea()'s.
    template <class T>
    void rnea_keep_state(
        const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream);

    // rnea_vjp()'s q_bar, v_bar and a_bar (the batch's rnea_vjp_* outputs) from what
    // rnea_keep_state() left in `kept` for the same q, v, a and external forces, with the batch's
    // uploaded tau_bar.
    template <class T>
    void rnea_vjp_from_state(
        const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream);

    // nonlinear_effects() writing its per-body state into `kept`
    // (rnea_state_layout(batch).entries() entries on the device) and torques into batch.tau_data().
    template <class T>
    void nonlinear_effects_keep_state(
        const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream);

    // nonlinear_effects_vjp()'s q_bar and v_bar from what nonlinear_effects_keep_state() left in
    // `kept` for the same q, v and external forces, with the batch's uploaded tau_bar.
    template <class T>
    void nonlinear_effects_vjp_from_state(
        const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream);

    // generalized_gravity() writing its per-body transforms, rigid gravity twists, local and
    // subtree forces into `kept` (rnea_state_layout(batch).entries()) and g(q) into
    // batch.tau_data().
    template <class T>
    void generalized_gravity_keep_state(
        const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream);

    // generalized_gravity_vjp()'s q_bar from what generalized_gravity_keep_state() left in `kept`
    // for the same q, with the batch's uploaded tau_bar (g_bar).
    template <class T>
    void generalized_gravity_vjp_from_state(
        const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream);

    // Entries for centroidal_momentum_time_variation kept state: RneaStateLayout + 6 scalars/robot
    // for (com, rate.force / mass).
    template <class T> std::size_t centroidal_rate_state_entries(const Batch<T>& batch)
    {
        return rnea_state_layout(batch).entries()
            + static_cast<std::size_t>(batch.batch_size()) * 6;
    }

    // centroidal_momentum_time_variation() (dh only), keeping per-body (Xup, v, a, f) and
    // (com, rate.force / mass) in `kept` (centroidal_rate_state_entries(batch) entries).
    template <class T>
    void centroidal_momentum_time_variation_keep_state(
        const DeviceModel<T>& model, Batch<T>& batch, T* dh, T* kept, cudaStream_t stream);

    // centroidal_momentum_time_variation_vjp()'s q_bar, v_bar and a_bar from what
    // centroidal_momentum_time_variation_keep_state() left in `kept` for the same q, v, a.
    template <class T>
    void centroidal_momentum_time_variation_vjp_from_state(const DeviceModel<T>& model,
        Batch<T>& batch, const T* kept, const T* dh_bar, cudaStream_t stream);

    extern template void rnea_keep_state<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void rnea_keep_state<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void rnea_vjp_from_state<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void rnea_vjp_from_state<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    extern template void nonlinear_effects_keep_state<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void nonlinear_effects_keep_state<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void nonlinear_effects_vjp_from_state<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void nonlinear_effects_vjp_from_state<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    extern template void generalized_gravity_keep_state<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void generalized_gravity_keep_state<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void generalized_gravity_vjp_from_state<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void generalized_gravity_vjp_from_state<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_keep_state<float>(
        const DeviceModel<float>&, Batch<float>&, float*, float*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_keep_state<double>(
        const DeviceModel<double>&, Batch<double>&, double*, double*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_vjp_from_state<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, const float*, cudaStream_t);
    extern template void centroidal_momentum_time_variation_vjp_from_state<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, const double*, cudaStream_t);

} // namespace articulus::cuda::detail
