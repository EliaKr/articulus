#pragma once

#include <articulus/algorithm/simd/detail/aba_factors.hpp>
#include <articulus/algorithm/simd/detail/constrained_factors.hpp>
#include <articulus/algorithm/simd/detail/direct_factors.hpp>
#include <articulus/algorithm/simd/detail/inverse_mass_matvec_factors.hpp>
#include <articulus/algorithm/simd/detail/step_factors.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus::simd
{

    /**
     * @brief Opaque SIMD ABA factorization for a batch, reusable across `aba`,
     *        `inverse_mass_matvec`, and `step` VJPs.
     */
    template <class T, int Width = native_width_v<T>> class AbaFactors
    {
    public:
        using pack_type = typename detail::AbaFactors<T, Width>::pack_type;

        AbaFactors(const Model<T>& model, Workspace<T, Width>& workspace) :
            packs_(detail::AbaFactors<T, Width>::packs(model, workspace)),
            robots_(static_cast<std::size_t>(workspace.batch_size())),
            nv_(static_cast<std::size_t>(model.nv())),
            storage_(packs_),
            saved_(robots_ * nv_)
        { }

        std::size_t robots() const noexcept { return robots_; }
        std::size_t nv() const noexcept { return nv_; }
        const T* saved_output() const noexcept { return saved_.data(); }

        pack_type* raw_packs() noexcept { return storage_.data(); }
        const pack_type* raw_packs() const noexcept { return storage_.data(); }
        T* raw_saved() noexcept { return saved_.data(); }
        std::size_t pack_count() const noexcept { return packs_; }

    private:
        std::size_t packs_ { };
        std::size_t robots_ { };
        std::size_t nv_ { };
        std::vector<pack_type> storage_;
        std::vector<T> saved_;
    };

    /**
     * @brief Opaque SIMD constrained ABA factorization (Recursive or Direct), reusable across
     *        `constrained_aba`, `constrained_step`, and `impulse_dynamics` VJPs.
     */
    template <class T, int Width = native_width_v<T>> class ConstrainedAbaFactors
    {
    public:
        using pack_type = typename detail::ConstrainedFactors<T, Width>::pack_type;

        ConstrainedAbaFactors(const Model<T>& model, const ContactSet<T>& contacts,
            Workspace<T, Width>& workspace, ConstraintSolver solver = ConstraintSolver::Recursive) :
            direct_(solver == ConstraintSolver::Direct),
            packs_(direct_ ? detail::DirectFactors<T, Width>::packs(model, contacts, workspace)
                           : detail::ConstrainedFactors<T, Width>::packs(model, workspace)),
            robots_(static_cast<std::size_t>(workspace.batch_size())),
            nv_(static_cast<std::size_t>(model.nv())),
            force_dimension_(static_cast<std::size_t>(contacts.force_dimension())),
            storage_(packs_),
            saved_(robots_ * nv_),
            lambda_(robots_ * force_dimension_)
        { }

        std::size_t robots() const noexcept { return robots_; }
        std::size_t nv() const noexcept { return nv_; }
        std::size_t force_dimension() const noexcept { return force_dimension_; }
        bool is_direct() const noexcept { return direct_; }
        const T* saved_output() const noexcept { return saved_.data(); }
        const T* saved_lambda() const noexcept { return lambda_.data(); }
        ConstraintResult<T> result() const noexcept { return result_; }

        pack_type* raw_packs() noexcept { return storage_.data(); }
        const pack_type* raw_packs() const noexcept { return storage_.data(); }
        T* raw_saved() noexcept { return saved_.data(); }
        T* raw_lambda() noexcept { return lambda_.data(); }
        std::size_t pack_count() const noexcept { return packs_; }
        void set_result(ConstraintResult<T> r) noexcept { result_ = r; }

    private:
        bool direct_ { false };
        std::size_t packs_ { };
        std::size_t robots_ { };
        std::size_t nv_ { };
        std::size_t force_dimension_ { };
        std::vector<pack_type> storage_;
        std::vector<T> saved_;
        std::vector<T> lambda_;
        ConstraintResult<T> result_ { };
    };

    template <class T, int Width = native_width_v<T>>
    void aba_keep_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, T* a,
        const T* external_forces = nullptr)
    {
        detail::AbaFactors<T, Width> view(model, workspace, factors.raw_packs());
        detail::aba_keep_factors(model, workspace, view, q, v, tau, external_forces, a);
        std::copy_n(a, factors.robots() * factors.nv(), factors.raw_saved());
    }

    template <class T, int Width = native_width_v<T>>
    void aba_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, const T* a_bar,
        T* tau_bar, T* q_bar, T* v_bar, const T* external_forces = nullptr)
    {
        detail::AbaFactors<T, Width> view(model, workspace,
            const_cast<typename AbaFactors<T, Width>::pack_type*>(factors.raw_packs()));
        detail::aba_vjp_from_factors(model, workspace, view, q, v, tau, factors.saved_output(),
            a_bar, external_forces, tau_bar, q_bar, v_bar);
    }

    template <class T, int Width = native_width_v<T>>
    void inverse_mass_matvec_keep_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* x, T* z)
    {
        detail::AbaFactors<T, Width> view(model, workspace, factors.raw_packs());
        detail::inverse_mass_matvec_keep_factors(model, workspace, view, q, x, z);
        std::copy_n(z, factors.robots() * factors.nv(), factors.raw_saved());
    }

    template <class T, int Width = native_width_v<T>>
    void inverse_mass_matvec_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const AbaFactors<T, Width>& factors, const T* q, const T* z_bar, T* q_bar, T* x_bar)
    {
        detail::AbaFactors<T, Width> view(model, workspace,
            const_cast<typename AbaFactors<T, Width>::pack_type*>(factors.raw_packs()));
        detail::inverse_mass_matvec_vjp_from_factors(
            model, workspace, view, q, factors.saved_output(), z_bar, q_bar, x_bar);
    }

    template <class T, int Width = native_width_v<T>>
    void step_keep_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, T dt, T* q_next,
        T* v_next, const T* external_forces = nullptr,
        const ContactForces<T>* contact_forces = nullptr)
    {
        detail::AbaFactors<T, Width> view(model, workspace, factors.raw_packs());
        detail::step_keep_factors(model, workspace, view, q, v, tau, dt, external_forces,
            contact_forces, q_next, v_next, factors.raw_saved());
    }

    template <class T, int Width = native_width_v<T>>
    void step_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const AbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, T dt,
        const T* v_next, const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        const T* external_forces = nullptr, const ContactForces<T>* contact_forces = nullptr)
    {
        detail::AbaFactors<T, Width> view(model, workspace,
            const_cast<typename AbaFactors<T, Width>::pack_type*>(factors.raw_packs()));
        detail::step_vjp_from_factors(model, workspace, view, q, v, tau, factors.saved_output(), dt,
            v_next, q_next_bar, v_next_bar, external_forces, contact_forces, q_bar, v_bar, tau_bar);
    }

    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_aba_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& contacts,
        ConstrainedAbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau,
        const ConstraintSettings<T>& settings, T* a, T* lambda, const T* references = nullptr,
        const T* external_forces = nullptr)
    {
        const bool direct = settings.solver == ConstraintSolver::Direct;
        if (direct != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        ConstraintResult<T> res;
        if (direct) {
            detail::DirectFactors<T, Width> view(model, contacts, workspace, factors.raw_packs());
            res = detail::direct_constrained_aba_keep_factors(model, workspace, contacts, q, v, tau,
                settings, view, a, lambda, references,
                detail::ConstraintExternal<T> { external_forces });
        } else {
            detail::ConstrainedFactors<T, Width> view(model, workspace, factors.raw_packs());
            res = detail::constrained_aba_keep_factors(model, workspace, contacts, q, v, tau,
                settings, view, a, lambda, references,
                detail::ConstraintExternal<T> { external_forces });
        }
        std::copy_n(a, factors.robots() * factors.nv(), factors.raw_saved());
        std::copy_n(lambda, factors.robots() * factors.force_dimension(), factors.raw_lambda());
        factors.set_result(res);
        return res;
    }

    template <class T, int Width = native_width_v<T>>
    void constrained_aba_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& contacts, const ConstrainedAbaFactors<T, Width>& factors, const T* q,
        const T* v, const T* a_bar, const T* lambda_bar, const ConstraintSettings<T>& settings,
        T* q_bar, T* v_bar, T* tau_bar, const T* references = nullptr,
        const T* external_forces = nullptr)
    {
        const bool direct = settings.solver == ConstraintSolver::Direct;
        if (direct != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        auto* raw
            = const_cast<typename ConstrainedAbaFactors<T, Width>::pack_type*>(factors.raw_packs());
        if (direct) {
            detail::DirectFactors<T, Width> view(model, contacts, workspace, raw);
            detail::direct_constrained_aba_vjp_from_factors(model, workspace, contacts, q, v,
                factors.saved_output(), factors.saved_lambda(), a_bar, lambda_bar, settings, view,
                q_bar, v_bar, tau_bar, references,
                detail::ConstraintExternal<T> { external_forces });
        } else {
            detail::ConstrainedFactors<T, Width> view(model, workspace, raw);
            detail::constrained_aba_vjp_from_factors(model, workspace, contacts, q, v,
                factors.saved_output(), factors.saved_lambda(), a_bar, lambda_bar, settings, view,
                q_bar, v_bar, tau_bar, references,
                detail::ConstraintExternal<T> { external_forces });
        }
    }

    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> constrained_step_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& contacts,
        ConstrainedAbaFactors<T, Width>& factors, const T* q, const T* v, const T* tau, T dt,
        const ConstraintSettings<T>& settings, T* q_next, T* v_next, T* lambda,
        const T* references = nullptr, const ContactForces<T>* applied_forces = nullptr,
        const T* external_forces = nullptr)
    {
        const bool direct = settings.solver == ConstraintSolver::Direct;
        if (direct != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        ConstraintResult<T> res;
        if (direct) {
            detail::DirectFactors<T, Width> view(model, contacts, workspace, factors.raw_packs());
            res = detail::direct_constrained_step_keep_factors(model, workspace, contacts, q, v,
                tau, dt, settings, view, q_next, v_next, lambda, references, applied_forces,
                external_forces);
        } else {
            detail::ConstrainedFactors<T, Width> view(model, workspace, factors.raw_packs());
            res = detail::constrained_step_keep_factors(model, workspace, contacts, q, v, tau, dt,
                settings, view, q_next, v_next, lambda, references, applied_forces,
                external_forces);
        }
        std::copy_n(workspace.step_storage().a.data(), factors.robots() * factors.nv(),
            factors.raw_saved());
        std::copy_n(lambda, factors.robots() * factors.force_dimension(), factors.raw_lambda());
        factors.set_result(res);
        return res;
    }

    template <class T, int Width = native_width_v<T>>
    void constrained_step_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& contacts, const ConstrainedAbaFactors<T, Width>& factors, const T* q,
        const T* v, T dt, const T* v_next, const T* q_next_bar, const T* v_next_bar,
        const T* lambda_bar, const ConstraintSettings<T>& settings, T* q_bar, T* v_bar, T* tau_bar,
        const T* references = nullptr, const ContactForces<T>* applied_forces = nullptr,
        const T* external_forces = nullptr)
    {
        const bool direct = settings.solver == ConstraintSolver::Direct;
        if (direct != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        auto* raw
            = const_cast<typename ConstrainedAbaFactors<T, Width>::pack_type*>(factors.raw_packs());
        if (direct) {
            detail::DirectFactors<T, Width> view(model, contacts, workspace, raw);
            detail::direct_constrained_step_vjp_from_factors(model, workspace, contacts, q, v,
                factors.saved_output(), factors.saved_lambda(), dt, v_next, q_next_bar, v_next_bar,
                lambda_bar, settings, view, q_bar, v_bar, tau_bar, references, applied_forces,
                external_forces);
        } else {
            detail::ConstrainedFactors<T, Width> view(model, workspace, raw);
            detail::constrained_step_vjp_from_factors(model, workspace, contacts, q, v,
                factors.saved_output(), factors.saved_lambda(), dt, v_next, q_next_bar, v_next_bar,
                lambda_bar, settings, view, q_bar, v_bar, tau_bar, references, applied_forces,
                external_forces);
        }
    }

    template <class T, int Width = native_width_v<T>>
    ConstraintResult<T> impulse_dynamics_keep_factors(const Model<T>& model,
        Workspace<T, Width>& workspace, const ContactSet<T>& contacts,
        ConstrainedAbaFactors<T, Width>& factors, const T* q, const T* v, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse)
    {
        const bool direct = settings.solver == ConstraintSolver::Direct;
        if (direct != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        ConstraintResult<T> res;
        if (direct) {
            detail::DirectFactors<T, Width> view(model, contacts, workspace, factors.raw_packs());
            res = detail::direct_impulse_dynamics_keep_factors(model, workspace, contacts, q, v,
                restitution, settings, view, v_plus, impulse, factors.raw_saved());
        } else {
            detail::ConstrainedFactors<T, Width> view(model, workspace, factors.raw_packs());
            res = detail::impulse_dynamics_keep_factors(model, workspace, contacts, q, v,
                restitution, settings, view, v_plus, impulse, factors.raw_saved());
        }
        std::copy_n(impulse, factors.robots() * factors.force_dimension(), factors.raw_lambda());
        factors.set_result(res);
        return res;
    }

    template <class T, int Width = native_width_v<T>>
    void impulse_dynamics_vjp_from_factors(const Model<T>& model, Workspace<T, Width>& workspace,
        const ContactSet<T>& contacts, const ConstrainedAbaFactors<T, Width>& factors, const T* q,
        const T* v, T restitution, const T* v_plus_bar, const T* impulse_bar,
        const ConstraintSettings<T>& settings, T* q_bar, T* v_bar)
    {
        const bool direct = settings.solver == ConstraintSolver::Direct;
        if (direct != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        auto* raw
            = const_cast<typename ConstrainedAbaFactors<T, Width>::pack_type*>(factors.raw_packs());
        if (direct) {
            detail::DirectFactors<T, Width> view(model, contacts, workspace, raw);
            detail::direct_impulse_dynamics_vjp_from_factors(model, workspace, contacts, q, v,
                factors.saved_output(), factors.saved_lambda(), restitution, v_plus_bar,
                impulse_bar, settings, view, q_bar, v_bar);
        } else {
            detail::ConstrainedFactors<T, Width> view(model, workspace, raw);
            detail::impulse_dynamics_vjp_from_factors(model, workspace, contacts, q, v,
                factors.saved_output(), factors.saved_lambda(), restitution, v_plus_bar,
                impulse_bar, settings, view, q_bar, v_bar);
        }
    }

} // namespace articulus::simd
