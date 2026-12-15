#pragma once

#include <articulus/algorithm/detail/aba_factors.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace articulus
{

    /**
     * @brief Opaque ABA factorization for one robot, kept across forward and VJP calls.
     *
     * Fill with `aba_keep_factors()` and pass to `aba_vjp_from_factors()` to skip
     * recomputing ABA's inward factorization pass in reverse mode.
     */
    template <class T> class AbaFactors
    {
    public:
        explicit AbaFactors(const Workspace<T>& workspace) :
            factors_(workspace), a_(static_cast<std::size_t>(workspace.nv))
        { }

        std::size_t nv() const noexcept { return a_.size(); }
        const T* acceleration() const noexcept { return a_.data(); }

    private:
        detail::AbaFactors<T> factors_;
        std::vector<T> a_;

        template <class U>
        friend void aba_keep_factors(const Model<U>&, Workspace<U>&, AbaFactors<U>&, const U*,
            const U*, const U*, U*, const SpatialForce<U>*);
        template <class U>
        friend void aba_vjp_from_factors(const Model<U>&, Workspace<U>&, VjpWorkspace<U>&,
            const AbaFactors<U>&, const U*, const U*, const U*, const U*, U*, U*, U*,
            const SpatialForce<U>*);
    };

    /**
     * @brief Forward dynamics (ABA) keeping its factorization in `factors` for VJP reuse.
     */
    template <class T>
    void aba_keep_factors(const Model<T>& model, Workspace<T>& workspace, AbaFactors<T>& factors,
        const T* q, const T* v, const T* tau, T* a,
        const SpatialForce<T>* external_forces = nullptr)
    {
        detail::aba_keep_factors_unchecked(
            model.view(), workspace, factors.factors_, q, v, tau, external_forces, a);
        std::copy_n(a, factors.a_.size(), factors.a_.data());
    }

    /**
     * @brief Reverse-mode (VJP) companion to `aba_keep_factors()`, reusing `factors`.
     */
    template <class T>
    void aba_vjp_from_factors(const Model<T>& model, Workspace<T>& workspace, VjpWorkspace<T>& vjp,
        const AbaFactors<T>& factors, const T* q, const T* v, const T* tau, const T* a_bar,
        T* tau_bar, T* q_bar, T* v_bar, const SpatialForce<T>* external_forces = nullptr)
    {
        detail::aba_vjp_from_factors_unchecked(model.view(), workspace, vjp,
            const_cast<detail::AbaFactors<T>&>(factors.factors_), q, v, tau, factors.a_.data(),
            a_bar, external_forces, tau_bar, q_bar, v_bar);
    }

} // namespace articulus
