#pragma once

// CUDA counterpart of algorithm/detail/aba_factors.hpp: ABA that keeps its factorization of M(q)
// for every robot, and an aba_vjp that starts from it instead of running ABA again (internal:
// articulus.torch calls the first in its forward and the second in its backward). What is kept,
// and why that is enough, is explained there.
//
// The kept array is one device buffer the caller owns, AbaFactorLayout::entries() entries of the
// precision: U (one per velocity coordinate, v_index + column) and the mimic clusters' Ub and
// Ustar (two per open slot), as spatial forces, then D (six per velocity coordinate, its row of
// the joint's factor: (v_index + row) * 6 + column), Dinv (body) and the clusters' Dstar, then the
// batch's a (robot-major, robot * nv + coordinate). The per-coordinate and per-body arrays are
// coordinate-major like the workspace's (entry * batch + robot); the clusters' are robot-major like
// theirs. Every entry is written by the forward.

#include <articulus/batch/cuda/batch.hpp>
#include <articulus/config.hpp>

#include <cstddef>

namespace articulus::cuda::detail
{

    template <class T> struct AbaFactorLayout
    {
        int batch { };
        int bodies { };
        int k { }; // the clusters' open slots per robot
        int k2 { }; // their squares
        int nv { };

        // Spatial forces (U, then Ub and Ustar) and the scalars after them.
        ARTICULUS_HD std::size_t forces() const
        {
            return (static_cast<std::size_t>(nv) + 2 * static_cast<std::size_t>(k))
                * static_cast<std::size_t>(batch);
        }

        ARTICULUS_HD std::size_t scalars() const
        {
            return (7 * static_cast<std::size_t>(nv) + static_cast<std::size_t>(bodies)
                       + static_cast<std::size_t>(k2))
                * static_cast<std::size_t>(batch);
        }

        ARTICULUS_HD std::size_t entries() const { return 6 * forces() + scalars(); }

        ARTICULUS_HD SpatialForce<T>* U(T* kept) const
        {
            return reinterpret_cast<SpatialForce<T>*>(kept);
        }

        ARTICULUS_HD SpatialForce<T>* mimic_forces(T* kept) const
        {
            return U(kept) + static_cast<std::size_t>(nv) * batch;
        }

        ARTICULUS_HD T* D_factor(T* kept) const
        {
            return reinterpret_cast<T*>(
                mimic_forces(kept) + 2 * static_cast<std::size_t>(k) * batch);
        }

        ARTICULUS_HD T* D_inverse_scalar(T* kept) const
        {
            return D_factor(kept) + 6 * static_cast<std::size_t>(nv) * batch;
        }

        ARTICULUS_HD T* mimic_dstar(T* kept) const
        {
            return D_inverse_scalar(kept) + static_cast<std::size_t>(bodies) * batch;
        }

        ARTICULUS_HD T* a(T* kept) const
        {
            return mimic_dstar(kept) + static_cast<std::size_t>(k2) * batch;
        }
    };

    // The kept array's layout for `batch` (sets up its cluster scratch for a mimic model).
    template <class T> AbaFactorLayout<T> aba_factor_layout(Batch<T>& batch);

    // aba(), also writing its factorization and a into `kept` (aba_factor_layout(batch).entries()
    // entries on the batch's device); the accelerations also go to the batch's a, as aba()'s.
    template <class T>
    void aba_keep_factors(
        const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream);

    // aba_vjp()'s tau_bar, q_bar and v_bar (the batch's aba_vjp_* outputs) from what
    // aba_keep_factors() left in `kept` for the same q, v, tau and external forces, with the
    // batch's uploaded a_bar.
    template <class T>
    void aba_vjp_from_factors(
        const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream);

    // inverse_mass_matvec(), also writing its factorization and z (in a's place) into `kept`
    // (aba_factor_layout(batch).entries() entries); z also goes to the batch's
    // inverse_mass_matvec_z, as inverse_mass_matvec()'s.
    template <class T>
    void inverse_mass_matvec_keep_factors(
        const DeviceModel<T>& model, Batch<T>& batch, T* kept, cudaStream_t stream);

    // inverse_mass_matvec_vjp()'s q_bar and x_bar (the batch's inverse_mass_matvec_vjp_*
    // outputs) from what inverse_mass_matvec_keep_factors() left in `kept` for the same q, with
    // the batch's uploaded cotangent (y_bar): no factorization.
    template <class T>
    void inverse_mass_matvec_vjp_from_factors(
        const DeviceModel<T>& model, Batch<T>& batch, const T* kept, cudaStream_t stream);

    extern template AbaFactorLayout<float> aba_factor_layout<float>(Batch<float>&);
    extern template AbaFactorLayout<double> aba_factor_layout<double>(Batch<double>&);
    extern template void aba_keep_factors<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void aba_keep_factors<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void aba_vjp_from_factors<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void aba_vjp_from_factors<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

    extern template void inverse_mass_matvec_keep_factors<float>(
        const DeviceModel<float>&, Batch<float>&, float*, cudaStream_t);
    extern template void inverse_mass_matvec_keep_factors<double>(
        const DeviceModel<double>&, Batch<double>&, double*, cudaStream_t);
    extern template void inverse_mass_matvec_vjp_from_factors<float>(
        const DeviceModel<float>&, Batch<float>&, const float*, cudaStream_t);
    extern template void inverse_mass_matvec_vjp_from_factors<double>(
        const DeviceModel<double>&, Batch<double>&, const double*, cudaStream_t);

} // namespace articulus::cuda::detail
