#pragma once

#include <articulus/algorithm/cuda/detail/aba_factors.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/cuda/detail/step_factors.hpp>

#include <cstddef>
#include <stdexcept>

namespace articulus::cuda
{
    namespace detail
    {
        template <class T> inline T* allocate_kept_buffer(std::size_t entries)
        {
            T* ptr = nullptr;
            check(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * entries),
                "kept_factors cudaMalloc");
            return ptr;
        }
    } // namespace detail

    /**
     * @brief Opaque RAII CUDA ABA factorization buffer, reusable across `aba`,
     *        `inverse_mass_matvec`, and `step` VJPs on the device.
     */
    template <class T> class AbaFactors
    {
    public:
        explicit AbaFactors(Batch<T>& batch) :
            entries_(detail::aba_factor_layout(batch).entries()),
            robots_(static_cast<std::size_t>(batch.batch_size())),
            nv_(static_cast<std::size_t>(batch.nv())),
            buffer_(detail::allocate_kept_buffer<T>(entries_))
        { }

        std::size_t robots() const noexcept { return robots_; }
        std::size_t nv() const noexcept { return nv_; }
        std::size_t entries() const noexcept { return entries_; }
        T* data() noexcept { return buffer_.get(); }
        const T* data() const noexcept { return buffer_.get(); }

    private:
        std::size_t entries_ { };
        std::size_t robots_ { };
        std::size_t nv_ { };
        detail::DeviceBuffer<T> buffer_;
    };

    /**
     * @brief Opaque RAII CUDA constrained ABA factorization buffer (Recursive or Direct),
     *        reusable across `constrained_aba`, `constrained_step`, and `impulse_dynamics` VJPs.
     */
    template <class T> class ConstrainedAbaFactors
    {
    public:
        ConstrainedAbaFactors(const DeviceModel<T>& model, Batch<T>& batch,
            ConstraintSolver solver = ConstraintSolver::Recursive) :
            direct_(solver == ConstraintSolver::Direct),
            entries_(direct_ ? detail::direct_factor_layout(model, batch).entries()
                             : detail::aba_factor_layout(batch).entries()
                        + static_cast<std::size_t>(batch.batch_size())),
            robots_(static_cast<std::size_t>(batch.batch_size())),
            nv_(static_cast<std::size_t>(batch.nv())),
            force_dimension_(static_cast<std::size_t>(batch.contact_force_dimension())),
            buffer_(detail::allocate_kept_buffer<T>(entries_))
        { }

        std::size_t robots() const noexcept { return robots_; }
        std::size_t nv() const noexcept { return nv_; }
        std::size_t force_dimension() const noexcept { return force_dimension_; }
        std::size_t entries() const noexcept { return entries_; }
        bool is_direct() const noexcept { return direct_; }
        T* data() noexcept { return buffer_.get(); }
        const T* data() const noexcept { return buffer_.get(); }

    private:
        bool direct_ { false };
        std::size_t entries_ { };
        std::size_t robots_ { };
        std::size_t nv_ { };
        std::size_t force_dimension_ { };
        detail::DeviceBuffer<T> buffer_;
    };

    template <class T>
    void aba_keep_factors(const DeviceModel<T>& model, Batch<T>& batch, AbaFactors<T>& factors,
        cudaStream_t stream = nullptr)
    {
        detail::aba_keep_factors(model, batch, factors.data(), stream);
    }

    template <class T>
    void aba_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const AbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        detail::aba_vjp_from_factors(model, batch, factors.data(), stream);
    }

    template <class T>
    void inverse_mass_matvec_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
        AbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        detail::inverse_mass_matvec_keep_factors(model, batch, factors.data(), stream);
    }

    template <class T>
    void inverse_mass_matvec_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const AbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        detail::inverse_mass_matvec_vjp_from_factors(model, batch, factors.data(), stream);
    }

    template <class T>
    void step_keep_factors(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        AbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        detail::step_keep_factors(model, batch, dt, q_next, v_next, factors.data(), stream);
    }

    template <class T>
    void step_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        const AbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        detail::step_vjp_from_factors(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar,
            v_bar, tau_bar, factors.data(), stream);
    }

    template <class T>
    void constrained_aba_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T* a, T* lambda,
        std::conditional_t<true, const T*, T> references, ConstrainedAbaFactors<T>& factors,
        cudaStream_t stream = nullptr)
    {
        if ((settings.solver == ConstraintSolver::Direct) != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        detail::constrained_aba_keep_factors(
            model, batch, settings, a, lambda, references, factors.data(), stream);
    }

    template <class T>
    void constrained_aba_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, const T* a_bar, const T* lambda_bar, const T* lambda,
        T* q_bar, T* v_bar, T* tau_bar, std::conditional_t<true, const T*, T> references,
        const ConstrainedAbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        if ((settings.solver == ConstraintSolver::Direct) != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        detail::constrained_aba_vjp_from_factors(model, batch, settings, a_bar, lambda_bar, lambda,
            q_bar, v_bar, tau_bar, references, factors.data(), stream);
    }

    template <class T>
    void constrained_step_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda,
        std::conditional_t<true, const T*, T> references, ConstrainedAbaFactors<T>& factors,
        cudaStream_t stream = nullptr)
    {
        if ((settings.solver == ConstraintSolver::Direct) != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        detail::constrained_step_keep_factors(
            model, batch, settings, dt, q_next, v_next, lambda, references, factors.data(), stream);
    }

    template <class T>
    void constrained_step_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, const T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        std::conditional_t<true, const T*, T> references, const ConstrainedAbaFactors<T>& factors,
        cudaStream_t stream = nullptr)
    {
        if ((settings.solver == ConstraintSolver::Direct) != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        detail::constrained_step_vjp_from_factors(model, batch, settings, dt, v_next, q_next_bar,
            v_next_bar, lambda_bar, lambda, q_bar, v_bar, tau_bar, references, factors.data(),
            stream);
    }

    template <class T>
    void impulse_dynamics_keep_factors(const DeviceModel<T>& model, Batch<T>& batch, T restitution,
        const ConstraintSettings<T>& settings, T* v_plus, T* impulse,
        ConstrainedAbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        if ((settings.solver == ConstraintSolver::Direct) != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        detail::impulse_dynamics_keep_factors(
            model, batch, restitution, settings, v_plus, impulse, factors.data(), stream);
    }

    template <class T>
    void impulse_dynamics_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
        T restitution, const ConstraintSettings<T>& settings, const T* v_plus_bar,
        const T* impulse_bar, const T* impulse, T* q_bar, T* v_bar,
        const ConstrainedAbaFactors<T>& factors, cudaStream_t stream = nullptr)
    {
        if ((settings.solver == ConstraintSolver::Direct) != factors.is_direct()) {
            throw std::invalid_argument("ConstrainedAbaFactors solver does not match settings");
        }
        detail::impulse_dynamics_vjp_from_factors(model, batch, restitution, settings, v_plus_bar,
            impulse_bar, impulse, q_bar, v_bar, factors.data(), stream);
    }

} // namespace articulus::cuda
