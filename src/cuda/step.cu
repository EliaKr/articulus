#include <articulus/algorithm/cuda/aba.hpp>
#include <articulus/algorithm/cuda/aba_derivatives.hpp>
#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/aba_vjp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/cuda/detail/constrained_factors.hpp>
#include <articulus/algorithm/cuda/detail/step_factors.hpp>
#include <articulus/algorithm/cuda/step.hpp>
#include <articulus/algorithm/detail/core/step_derivatives.hpp>

#include "detail/exec_policy.hpp"
#include "detail/launch.hpp"

#include <cstddef>

namespace articulus::cuda
{
    namespace detail
    {

        // Reaches the Batch's private launch caches.
        template <class T> struct StepAccess
        {
            static int& threads(Batch<T>& batch, int operation)
            {
                return articulus::cuda::detail::BatchAccess::automatic_step_threads_(
                    batch)[operation];
            }
        };

    } // namespace detail

    namespace
    {

        enum StepKernel
        {
            update_kernel_index,
            update_jvp_kernel_index,
            update_vjp_kernel_index,
            finish_kernel_index,
            derivatives_kernel_index,
        };

        template <class T, class Exec>
        __global__ void step_update_multi_regime_kernel(ModelView<T> model, int batch_size,
            const T* q, const T* v, const T* a, T dt, T* q_next, T* v_next)
        {
            const Exec exec;
            const int robot = exec.env_index();
            if (robot >= batch_size) {
                return;
            }
            const std::size_t nq_size = static_cast<std::size_t>(model.nq);
            const std::size_t nv_size = static_cast<std::size_t>(model.nv);
            exec.par_for(model.nv, [&](int i) {
                const std::size_t entry = static_cast<std::size_t>(robot) * nv_size + i;
                v_next[entry] = v[entry] + dt * a[entry];
            });
            exec.sync();
            exec.par_for(model.njoints, [&](int joint) {
                const int qi = model.q_index[joint];
                if (qi < 0) {
                    return;
                }
                const int vi = model.v_index[joint];
                T joint_q[7] { };
                T joint_v[6] { };
                T joint_q_next[7] { };
                for (int i = 0; i < model.joint_nq[joint]; ++i) {
                    joint_q[i] = q[static_cast<std::size_t>(robot) * nq_size + qi + i];
                }
                for (int i = 0; i < model.joint_nv[joint]; ++i) {
                    joint_v[i] = v_next[static_cast<std::size_t>(robot) * nv_size + vi + i];
                }
                model.joint_models[joint].integrate(joint_q, joint_v, dt, joint_q_next);
                for (int i = 0; i < model.joint_nq[joint]; ++i) {
                    q_next[static_cast<std::size_t>(robot) * nq_size + qi + i] = joint_q_next[i];
                }
            });
        }

        // v_next = v + dt a, then q_next = integrate(q, v_next, dt), for one robot.
        template <class T>
        __global__ void step_update_kernel(ModelView<T> model, int batch_size, const T* q,
            const T* v, const T* a, T dt, T* q_next, T* v_next)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            const std::size_t nq_size = static_cast<std::size_t>(model.nq);
            const std::size_t nv_size = static_cast<std::size_t>(model.nv);
            for (int i = 0; i < model.nv; ++i) {
                const std::size_t entry = robot * nv_size + i;
                v_next[entry] = v[entry] + dt * a[entry];
            }
            for (int joint = 0; joint < model.njoints; ++joint) {
                const int qi = model.q_index[joint];
                if (qi < 0) {
                    continue;
                }
                const int vi = model.v_index[joint];
                T joint_q[7] { };
                T joint_v[6] { };
                T joint_q_next[7] { };
                for (int i = 0; i < model.joint_nq[joint]; ++i) {
                    joint_q[i] = q[robot * nq_size + qi + i];
                }
                for (int i = 0; i < model.joint_nv[joint]; ++i) {
                    joint_v[i] = v_next[robot * nv_size + vi + i];
                }
                model.joint_models[joint].integrate(joint_q, joint_v, dt, joint_q_next);
                for (int i = 0; i < model.joint_nq[joint]; ++i) {
                    q_next[robot * nq_size + qi + i] = joint_q_next[i];
                }
            }
        }

        // dv_next = dv + dt da, then dq_next = d integrate [dq, dv_next] at v_next = v
        // + dt a.
        template <class T>
        __global__ void step_update_jvp_kernel(ModelView<T> model, int batch_size, const T* v,
            const T* a, T dt, const T* dq, const T* dv, const T* da, T* dq_next, T* dv_next)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            const std::size_t nv_size = static_cast<std::size_t>(model.nv);
            for (int i = 0; i < model.nv; ++i) {
                const std::size_t entry = robot * nv_size + i;
                dv_next[entry] = (dv != nullptr ? dv[entry] : T(0)) + dt * da[entry];
            }
            for (int joint = 0; joint < model.njoints; ++joint) {
                if (model.q_index[joint] < 0) {
                    continue;
                }
                const int vi = model.v_index[joint];
                const int count = model.joint_nv[joint];
                T velocity[6] { };
                T tangent[6] { };
                T velocity_tangent[6] { };
                T result[6] { };
                for (int i = 0; i < count; ++i) {
                    const std::size_t entry = robot * nv_size + vi + i;
                    velocity[i] = v[entry] + dt * a[entry];
                    tangent[i] = dq != nullptr ? dq[entry] : T(0);
                    velocity_tangent[i] = dv_next[entry];
                }
                model.joint_models[joint].integrate_jvp(
                    velocity, dt, tangent, velocity_tangent, result);
                for (int i = 0; i < count; ++i) {
                    dq_next[robot * nv_size + vi + i] = result[i];
                }
            }
        }

        // The integration's cotangents: q_bar its q's, v_bar = v_next_bar + its
        // v_next's and a_bar = dt v_bar, the cotangent passed to the dynamics.
        template <class T>
        __global__ void step_update_vjp_kernel(ModelView<T> model, int batch_size, const T* v_next,
            T dt, const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* a_bar)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            const std::size_t nv_size = static_cast<std::size_t>(model.nv);
            for (int joint = 0; joint < model.njoints; ++joint) {
                if (model.q_index[joint] < 0) {
                    continue;
                }
                const int vi = model.v_index[joint];
                const int count = model.joint_nv[joint];
                T velocity[6] { };
                T bar[6] { };
                T joint_q_bar[6] { };
                T joint_v_bar[6] { };
                for (int i = 0; i < count; ++i) {
                    const std::size_t entry = robot * nv_size + vi + i;
                    velocity[i] = v_next[entry];
                    bar[i] = q_next_bar != nullptr ? q_next_bar[entry] : T(0);
                }
                model.joint_models[joint].integrate_vjp(
                    velocity, dt, bar, joint_q_bar, joint_v_bar);
                for (int i = 0; i < count; ++i) {
                    const std::size_t entry = robot * nv_size + vi + i;
                    const T total
                        = joint_v_bar[i] + (v_next_bar != nullptr ? v_next_bar[entry] : T(0));
                    q_bar[entry] = joint_q_bar[i];
                    v_bar[entry] = total;
                    a_bar[entry] = dt * total;
                }
            }
            // Mimic and fixed joints own no coordinates; every tangent entry belongs to a
            // joint visited above.
        }

        // q_bar += the dynamics' q_bar, v_bar += its v_bar.
        template <class T>
        __global__ void step_finish_kernel(int nv, int batch_size, const T* dynamics_q_bar,
            const T* dynamics_v_bar, T* q_bar, T* v_bar)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            const std::size_t nv_size = static_cast<std::size_t>(nv);
            for (int i = 0; i < nv; ++i) {
                const std::size_t entry = robot * nv_size + i;
                q_bar[entry] += dynamics_q_bar[entry];
                v_bar[entry] += dynamics_v_bar[entry];
            }
        }

        template <class T>
        __global__ void step_derivatives_kernel(ModelView<T> model, int batch_size, const T* q,
            const T* v, const T* a, T dt, const T* da_dq, const T* da_dv, const T* da_dtau,
            T* q_next, T* v_next, T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq,
            T* dv_next_dv, T* dv_next_dtau)
        {
            const int robot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (robot >= batch_size) {
                return;
            }
            const std::size_t r = static_cast<std::size_t>(robot);
            const std::size_t nq = static_cast<std::size_t>(model.nq);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            const std::size_t nv2 = nv * nv;
            articulus::detail::algorithm_core::step_compose_derivatives(model,
                q != nullptr ? q + r * nq : nullptr, v + r * nv, a + r * nv, dt,
                da_dq != nullptr ? da_dq + r * nv2 : nullptr,
                da_dv != nullptr ? da_dv + r * nv2 : nullptr,
                da_dtau != nullptr ? da_dtau + r * nv2 : nullptr,
                q_next != nullptr ? q_next + r * nq : nullptr,
                v_next != nullptr ? v_next + r * nv : nullptr,
                dq_next_dq != nullptr ? dq_next_dq + r * nv2 : nullptr,
                dq_next_dv != nullptr ? dq_next_dv + r * nv2 : nullptr,
                dq_next_dtau != nullptr ? dq_next_dtau + r * nv2 : nullptr,
                dv_next_dq != nullptr ? dv_next_dq + r * nv2 : nullptr,
                dv_next_dv != nullptr ? dv_next_dv + r * nv2 : nullptr,
                dv_next_dtau != nullptr ? dv_next_dtau + r * nv2 : nullptr);
        }

        template <class T> void validate_step(const DeviceModel<T>& model, Batch<T>& batch, T dt)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            batch.validate_model(model);
#else
            (void)model;
            (void)batch;
#endif
            articulus::detail::require_finite_nonnegative(dt, "step dt");
        }

        template <class T>
        void update(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
            cudaStream_t stream)
        {
            const ModelView<T> mv = model.view();
            const detail::LaunchRegime regime
                = detail::select_regime(batch.launch_config(), batch.batch_size(), mv.njoints,
                    mv.tree_num_levels, 0, detail::WorkClass::parallel_sweep,
                    std::is_same_v<T, double>, step_update_multi_regime_kernel<T, detail::WarpExec>,
                    step_update_multi_regime_kernel<T, detail::BlockExec>, step_update_kernel<T>);
            if (regime == detail::LaunchRegime::WarpPerItem) {
                detail::launch_warp_per_item(batch.batch_size(), 0,
                    step_update_multi_regime_kernel<T, detail::WarpExec>, stream,
                    "step update warp kernel launch", mv, batch.batch_size(),
                    static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
                    static_cast<const T*>(batch.a_data()), dt, q_next, v_next);
            } else if (regime == detail::LaunchRegime::BlockPerItem) {
                detail::launch_block_per_item(batch.batch_size(),
                    detail::effective_block_threads(
                        batch.launch_config(), detail::WorkClass::parallel_sweep, mv.njoints),
                    0, step_update_multi_regime_kernel<T, detail::BlockExec>, stream,
                    "step update block kernel launch", mv, batch.batch_size(),
                    static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
                    static_cast<const T*>(batch.a_data()), dt, q_next, v_next);
            } else {
                detail::launch_kernel(batch, step_update_kernel<T>,
                    detail::StepAccess<T>::threads(batch, update_kernel_index), stream,
                    "step update kernel launch", mv, batch.batch_size(),
                    static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
                    static_cast<const T*>(batch.a_data()), dt, q_next, v_next);
            }
        }

        // Before update(), which may write v_next over the batch's own v.
        template <class T>
        void update_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* dq_next, T* dv_next,
            cudaStream_t stream)
        {
            detail::launch_kernel(batch, step_update_jvp_kernel<T>,
                detail::StepAccess<T>::threads(batch, update_jvp_kernel_index), stream,
                "step update tangent kernel launch", model.view(), batch.batch_size(),
                static_cast<const T*>(batch.v_data()), static_cast<const T*>(batch.a_data()), dt,
                static_cast<const T*>(batch.dq_data()), static_cast<const T*>(batch.dv_data()),
                static_cast<const T*>(batch.aba_jvp_da_device()), dq_next, dv_next);
        }

        // Direct dual-index step update tangent kernel: `total_rows = batch * count`
        // threads, reading primal v and a at `robot = row / count` without repeat_rows;
        // `da` may alias `dv_next`.
        template <class T>
        __global__ void step_update_jvp_group_kernel(ModelView<T> model, std::size_t total_rows,
            int count, const T* v, const T* a, T dt, const T* dq, const T* dv, const T* da,
            T* dq_next, T* dv_next)
        {
            const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= total_rows) {
                return;
            }
            const std::size_t robot = row / static_cast<std::size_t>(count);
            const std::size_t nv = static_cast<std::size_t>(model.nv);
            for (int body = 0; body < model.njoints; ++body) {
                const int q_offset = model.q_index[body];
                if (q_offset < 0) {
                    continue;
                }
                const int v_offset = model.v_index[body];
                const auto& joint = model.joint_models[body];
                const int dim = joint.nv();
                T joint_v[6];
                T joint_dq[6];
                T joint_dv[6];
                T joint_dq_next[6];
                for (int i = 0; i < dim; ++i) {
                    const std::size_t p = robot * nv + v_offset + i;
                    const std::size_t t = row * nv + v_offset + i;
                    const T dv_in = dv != nullptr ? dv[t] : T(0);
                    const T dv_out = dv_in + dt * da[t];
                    dv_next[t] = dv_out;
                    joint_v[i] = v[p] + dt * a[p];
                    joint_dq[i] = dq != nullptr ? dq[t] : T(0);
                    joint_dv[i] = dv_out;
                }
                joint.integrate_jvp(joint_v, dt, joint_dq, joint_dv, joint_dq_next);
                for (int i = 0; i < dim; ++i) {
                    dq_next[row * nv + v_offset + i] = joint_dq_next[i];
                }
            }
        }

        // update_jvp of a tangent group (count > 1), one row per tangent on its tangent
        // batch, after constrained_aba_jvp left the rows' v and a there.
        template <class T>
        void update_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt,
            const TangentGroup<T>& tangents, const T* da, T* dq_next, T* dv_next,
            cudaStream_t stream)
        {
            Batch<T>& rows = batch.tangent_batch(tangents.count);
            const T* a_rows = rows.scratch_device(detail::tangent_group_a_slot,
                static_cast<std::size_t>(rows.batch_size()) * rows.nv());
            detail::launch_kernel(rows, step_update_jvp_kernel<T>,
                detail::StepAccess<T>::threads(rows, update_jvp_kernel_index), stream,
                "step update tangent kernel launch", model.view(), rows.batch_size(),
                static_cast<const T*>(rows.v_data()), a_rows, dt, tangents.dq, tangents.dv, da,
                dq_next, dv_next);
        }

        // The integration's VJP; leaves a_bar in vjp_a_bar_data() for the dynamics'
        // VJP.
        template <class T>
        void update_vjp(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
            const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, cudaStream_t stream)
        {
            detail::launch_kernel(batch, step_update_vjp_kernel<T>,
                detail::StepAccess<T>::threads(batch, update_vjp_kernel_index), stream,
                "step update cotangent kernel launch", model.view(), batch.batch_size(), v_next, dt,
                q_next_bar, v_next_bar, q_bar, v_bar, batch.vjp_a_bar_data());
        }

        template <class T>
        void finish(Batch<T>& batch, const T* dynamics_q_bar, const T* dynamics_v_bar, T* q_bar,
            T* v_bar, cudaStream_t stream)
        {
            detail::launch_kernel(batch, step_finish_kernel<T>,
                detail::StepAccess<T>::threads(batch, finish_kernel_index), stream,
                "step finish kernel launch", batch.nv(), batch.batch_size(), dynamics_q_bar,
                dynamics_v_bar, q_bar, v_bar);
        }

        // The dynamics' tau_bar to the caller's (a no-op when the caller passes the
        // batch's own).
        template <class T>
        void copy_tau_bar(Batch<T>& batch, T* tau_bar, cudaStream_t stream, const char* label)
        {
            const std::size_t count = static_cast<std::size_t>(batch.nv()) * batch.batch_size();
            if (tau_bar == batch.aba_vjp_tau_bar_device() || count == 0) {
                return;
            }
            detail::check(cudaMemcpyAsync(tau_bar, batch.aba_vjp_tau_bar_device(),
                              sizeof(T) * count, cudaMemcpyDeviceToDevice, stream),
                label);
        }

    } // namespace

    template <class T>
    void step(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        aba(model, batch, stream);
        update(model, batch, dt, q_next, v_next, stream);
    }

    template <class T>
    void step_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        T* dq_next, T* dv_next, cudaStream_t stream)
    {
        step_jvp(
            model, batch, dt, ParameterTangents<T> { }, q_next, v_next, dq_next, dv_next, stream);
    }

    template <class T>
    void step_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt,
        const ParameterTangents<T>& param_tangents, T* q_next, T* v_next, T* dq_next, T* dv_next,
        cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        aba_jvp(model, batch, param_tangents, stream);
        update_jvp(model, batch, dt, dq_next, dv_next, stream);
        update(model, batch, dt, q_next, v_next, stream);
    }

    template <class T>
    void step_jvp(const DeviceModel<T>& model, Batch<T>& batch, T dt,
        const TangentGroup<T>& tangents, T* q_next, T* v_next, T* dq_next, T* dv_next,
        cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        articulus::detail::require_tangent_count(tangents.count, "CUDA step_jvp");
        if (batch.batch_size() == 0) {
            return;
        }
        aba_jvp(model, batch, tangents, dv_next, stream);
        const std::size_t total_rows = static_cast<std::size_t>(batch.batch_size())
            * static_cast<std::size_t>(tangents.count);
        constexpr int block = 128;
        const unsigned blocks = static_cast<unsigned>((total_rows + block - 1) / block);
        step_update_jvp_group_kernel<T><<<blocks, block, 0, stream>>>(model.view(), total_rows,
            tangents.count, static_cast<const T*>(batch.v_data()),
            static_cast<const T*>(batch.a_data()), dt, tangents.dq, tangents.dv, dv_next, dq_next,
            dv_next);
        detail::check(cudaGetLastError(), "step update tangent group kernel launch");
        update(model, batch, dt, q_next, v_next, stream);
    }

    template <class T>
    void step_vjp(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        cudaStream_t stream)
    {
        step_vjp(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, tau_bar,
            ParameterCotangents<T> { }, stream);
    }

    template <class T>
    void step_vjp(const DeviceModel<T>& model, Batch<T>& batch, T dt, const T* v_next,
        const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T> param_cotangents, cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        update_vjp(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, stream);
        aba_vjp(model, batch, param_cotangents, stream);
        copy_tau_bar(batch, tau_bar, stream, "step tau_bar copy");
        finish(batch, batch.aba_vjp_q_bar_device(), batch.aba_vjp_v_bar_device(), q_bar, v_bar,
            stream);
    }

    template <class T>
    void constrained_step(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda,
        const T* references, cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        constrained_aba(model, batch, settings, batch.a_data(), lambda, references, stream);
        update(model, batch, dt, q_next, v_next, stream);
    }

    template <class T>
    void constrained_step_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda, T* dq_next,
        T* dv_next, T* dlambda, const T* references, cudaStream_t stream)
    {
        constrained_step_jvp(model, batch, settings, dt, ParameterTangents<T> { }, q_next, v_next,
            lambda, dq_next, dv_next, dlambda, references, stream);
    }

    template <class T>
    void constrained_step_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const ParameterTangents<T>& param_tangents,
        T* q_next, T* v_next, T* lambda, T* dq_next, T* dv_next, T* dlambda, const T* references,
        cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        constrained_aba_jvp(model, batch, settings, param_tangents, batch.a_data(), lambda,
            batch.aba_jvp_da_device(), dlambda, references, stream);
        update_jvp(model, batch, dt, dq_next, dv_next, stream);
        update(model, batch, dt, q_next, v_next, stream);
    }

    template <class T>
    void constrained_step_jvp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const TangentGroup<T>& tangents, T* q_next,
        T* v_next, T* lambda, T* da, T* dq_next, T* dv_next, T* dlambda, const T* references,
        cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        constrained_aba_jvp(model, batch, settings, tangents, batch.a_data(), lambda, da, dlambda,
            references, stream);
        if (tangents.count == 1) {
            detail::launch_kernel(batch, step_update_jvp_kernel<T>,
                detail::StepAccess<T>::threads(batch, update_jvp_kernel_index), stream,
                "step update tangent kernel launch", model.view(), batch.batch_size(),
                static_cast<const T*>(batch.v_data()), static_cast<const T*>(batch.a_data()), dt,
                tangents.dq, tangents.dv, static_cast<const T*>(da), dq_next, dv_next);
        } else {
            update_jvp(model, batch, dt, tangents, da, dq_next, dv_next, stream);
        }
        update(model, batch, dt, q_next, v_next, stream);
    }

    template <class T>
    void constrained_step_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        const T* references, cudaStream_t stream)
    {
        constrained_step_vjp(model, batch, settings, dt, v_next, q_next_bar, v_next_bar, lambda_bar,
            lambda, q_bar, v_bar, tau_bar, ParameterCotangents<T> { }, references, stream);
    }

    template <class T>
    void constrained_step_vjp(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
        const T* v_next_bar, const T* lambda_bar, T* lambda, T* q_bar, T* v_bar, T* tau_bar,
        ParameterCotangents<T> param_cotangents, const T* references, cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        update_vjp(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, stream);
        T* dynamics_q_bar = batch.aba_vjp_q_bar_device();
        T* dynamics_v_bar = batch.aba_vjp_v_bar_device();
        constrained_aba_vjp(model, batch, settings, batch.vjp_a_bar_data(), lambda_bar,
            batch.a_data(), lambda, dynamics_q_bar, dynamics_v_bar, tau_bar, param_cotangents,
            references, stream);
        finish(batch, dynamics_q_bar, dynamics_v_bar, q_bar, v_bar, stream);
    }

    namespace detail
    {

        template <class T>
        void step_keep_factors(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next,
            T* v_next, T* kept, cudaStream_t stream)
        {
            validate_step(model, batch, dt);
            if (batch.batch_size() == 0) {
                return;
            }
            aba_keep_factors(model, batch, kept, stream);
            update(model, batch, dt, q_next, v_next, stream);
        }

        template <class T>
        void step_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch, T dt,
            const T* v_next, const T* q_next_bar, const T* v_next_bar, T* q_bar, T* v_bar,
            T* tau_bar, const T* kept, cudaStream_t stream)
        {
            validate_step(model, batch, dt);
            if (batch.batch_size() == 0) {
                return;
            }
            update_vjp(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, stream);
            aba_vjp_from_factors(model, batch, kept, stream);
            copy_tau_bar(batch, tau_bar, stream, "kept-factor step tau_bar copy");
            finish(batch, batch.aba_vjp_q_bar_device(), batch.aba_vjp_v_bar_device(), q_bar, v_bar,
                stream);
        }

        template void step_keep_factors<float>(
            const DeviceModel<float>&, Batch<float>&, float, float*, float*, float*, cudaStream_t);
        template void step_keep_factors<double>(const DeviceModel<double>&, Batch<double>&, double,
            double*, double*, double*, cudaStream_t);
        template void step_vjp_from_factors<float>(const DeviceModel<float>&, Batch<float>&, float,
            const float*, const float*, const float*, float*, float*, float*, const float*,
            cudaStream_t);
        template void step_vjp_from_factors<double>(const DeviceModel<double>&, Batch<double>&,
            double, const double*, const double*, const double*, double*, double*, double*,
            const double*, cudaStream_t);

    } // namespace detail

    namespace detail
    {

        template <class T>
        void constrained_step_keep_factors(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda,
            const T* references, T* kept, cudaStream_t stream)
        {
            validate_step(model, batch, dt);
            if (batch.batch_size() == 0) {
                return;
            }
            constrained_aba_keep_factors(
                model, batch, settings, batch.a_data(), lambda, references, kept, stream);
            update(model, batch, dt, q_next, v_next, stream);
        }

        template <class T>
        void constrained_step_vjp_from_factors(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, T dt, const T* v_next, const T* q_next_bar,
            const T* v_next_bar, const T* lambda_bar, const T* lambda, T* q_bar, T* v_bar,
            T* tau_bar, const T* references, const T* kept, cudaStream_t stream)
        {
            validate_step(model, batch, dt);
            if (batch.batch_size() == 0) {
                return;
            }
            update_vjp(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, stream);
            T* dynamics_q_bar = batch.aba_vjp_q_bar_device();
            T* dynamics_v_bar = batch.aba_vjp_v_bar_device();
            constrained_aba_vjp_from_factors(model, batch, settings, batch.vjp_a_bar_data(),
                lambda_bar, lambda, dynamics_q_bar, dynamics_v_bar, tau_bar, references, kept,
                stream);
            finish(batch, dynamics_q_bar, dynamics_v_bar, q_bar, v_bar, stream);
        }

        template <class T>
        void direct_constrained_step_vjp_from_solution(const DeviceModel<T>& model, Batch<T>& batch,
            const ConstraintSettings<T>& settings, T dt, const T* a, const T* v_next,
            const T* q_next_bar, const T* v_next_bar, const T* lambda_bar, const T* lambda,
            T* q_bar, T* v_bar, T* tau_bar, const T* references, cudaStream_t stream)
        {
            validate_step(model, batch, dt);
            if (batch.batch_size() == 0) {
                return;
            }
            update_vjp(model, batch, dt, v_next, q_next_bar, v_next_bar, q_bar, v_bar, stream);
            T* dynamics_q_bar = batch.aba_vjp_q_bar_device();
            T* dynamics_v_bar = batch.aba_vjp_v_bar_device();
            direct_constrained_aba_vjp_from_solution(model, batch, settings, batch.vjp_a_bar_data(),
                lambda_bar, a, lambda, dynamics_q_bar, dynamics_v_bar, tau_bar, references, stream);
            finish(batch, dynamics_q_bar, dynamics_v_bar, q_bar, v_bar, stream);
        }

        template void direct_constrained_step_vjp_from_solution<float>(const DeviceModel<float>&,
            Batch<float>&, const ConstraintSettings<float>&, float, const float*, const float*,
            const float*, const float*, const float*, const float*, float*, float*, float*,
            const float*, cudaStream_t);
        template void direct_constrained_step_vjp_from_solution<double>(const DeviceModel<double>&,
            Batch<double>&, const ConstraintSettings<double>&, double, const double*, const double*,
            const double*, const double*, const double*, const double*, double*, double*, double*,
            const double*, cudaStream_t);

        template void constrained_step_keep_factors<float>(const DeviceModel<float>&, Batch<float>&,
            const ConstraintSettings<float>&, float, float*, float*, float*, const float*, float*,
            cudaStream_t);
        template void constrained_step_keep_factors<double>(const DeviceModel<double>&,
            Batch<double>&, const ConstraintSettings<double>&, double, double*, double*, double*,
            const double*, double*, cudaStream_t);
        template void constrained_step_vjp_from_factors<float>(const DeviceModel<float>&,
            Batch<float>&, const ConstraintSettings<float>&, float, const float*, const float*,
            const float*, const float*, const float*, float*, float*, float*, const float*,
            const float*, cudaStream_t);
        template void constrained_step_vjp_from_factors<double>(const DeviceModel<double>&,
            Batch<double>&, const ConstraintSettings<double>&, double, const double*, const double*,
            const double*, const double*, const double*, double*, double*, double*, const double*,
            const double*, cudaStream_t);

    } // namespace detail

    template <class T>
    void step_derivatives(const DeviceModel<T>& model, Batch<T>& batch, T dt, T* q_next, T* v_next,
        T* dq_next_dq, T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv,
        T* dv_next_dtau, cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        aba_derivatives(model, batch, stream);
        detail::launch_kernel(batch, step_derivatives_kernel<T>,
            detail::StepAccess<T>::threads(batch, derivatives_kernel_index), stream,
            "step derivatives kernel launch", model.view(), batch.batch_size(),
            static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
            static_cast<const T*>(batch.a_data()), dt, static_cast<const T*>(batch.ddq_dq_device()),
            static_cast<const T*>(batch.ddq_dv_device()),
            static_cast<const T*>(batch.inverse_mass_matrix_device()), q_next, v_next, dq_next_dq,
            dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv, dv_next_dtau);
    }

    template <class T>
    void constrained_step_derivatives(const DeviceModel<T>& model, Batch<T>& batch,
        const ConstraintSettings<T>& settings, T dt, T* q_next, T* v_next, T* lambda, T* dq_next_dq,
        T* dq_next_dv, T* dq_next_dtau, T* dv_next_dq, T* dv_next_dv, T* dv_next_dtau,
        T* dlambda_dq, T* dlambda_dv, T* dlambda_dtau, const T* references, cudaStream_t stream)
    {
        validate_step(model, batch, dt);
        if (batch.batch_size() == 0) {
            return;
        }
        const bool need_q = (dq_next_dq != nullptr) || (dv_next_dq != nullptr);
        const bool need_v = (dq_next_dv != nullptr) || (dv_next_dv != nullptr);
        const bool need_tau = (dq_next_dtau != nullptr) || (dv_next_dtau != nullptr);
        T* da_dq = need_q ? (dv_next_dq != nullptr ? dv_next_dq : batch.ddq_dq_device()) : nullptr;
        T* da_dv = need_v ? (dv_next_dv != nullptr ? dv_next_dv : batch.ddq_dv_device()) : nullptr;
        T* da_dtau = need_tau
            ? (dv_next_dtau != nullptr ? dv_next_dtau : batch.inverse_mass_matrix_device())
            : nullptr;
        constrained_aba_derivatives(model, batch, settings, batch.a_data(), lambda, da_dq, da_dv,
            da_dtau, dlambda_dq, dlambda_dv, dlambda_dtau, references, stream);
        detail::launch_kernel(batch, step_derivatives_kernel<T>,
            detail::StepAccess<T>::threads(batch, derivatives_kernel_index), stream,
            "constrained step derivatives kernel launch", model.view(), batch.batch_size(),
            static_cast<const T*>(batch.q_data()), static_cast<const T*>(batch.v_data()),
            static_cast<const T*>(batch.a_data()), dt, static_cast<const T*>(da_dq),
            static_cast<const T*>(da_dv), static_cast<const T*>(da_dtau), q_next, v_next,
            dq_next_dq, dq_next_dv, dq_next_dtau, dv_next_dq, dv_next_dv, dv_next_dtau);
    }

#define ARTICULUS_CUDA_STEP_INSTANTIATE(T)                                                         \
    template void step<T>(const DeviceModel<T>&, Batch<T>&, T, T*, T*, cudaStream_t);              \
    template void step_jvp<T>(const DeviceModel<T>&, Batch<T>&, T, T*, T*, T*, T*, cudaStream_t);  \
    template void step_jvp<T>(const DeviceModel<T>&, Batch<T>&, T, const ParameterTangents<T>&,    \
        T*, T*, T*, T*, cudaStream_t);                                                             \
    template void step_jvp<T>(const DeviceModel<T>&, Batch<T>&, T, const TangentGroup<T>&, T*, T*, \
        T*, T*, cudaStream_t);                                                                     \
    template void step_vjp<T>(const DeviceModel<T>&, Batch<T>&, T, const T*, const T*, const T*,   \
        T*, T*, T*, cudaStream_t);                                                                 \
    template void step_vjp<T>(const DeviceModel<T>&, Batch<T>&, T, const T*, const T*, const T*,   \
        T*, T*, T*, ParameterCotangents<T>, cudaStream_t);                                         \
    template void constrained_step<T>(const DeviceModel<T>&, Batch<T>&,                            \
        const ConstraintSettings<T>&, T, T*, T*, T*, const T*, cudaStream_t);                      \
    template void constrained_step_jvp<T>(const DeviceModel<T>&, Batch<T>&,                        \
        const ConstraintSettings<T>&, T, T*, T*, T*, T*, T*, T*, const T*, cudaStream_t);          \
    template void constrained_step_jvp<T>(const DeviceModel<T>&, Batch<T>&,                        \
        const ConstraintSettings<T>&, T, const ParameterTangents<T>&, T*, T*, T*, T*, T*, T*,      \
        const T*, cudaStream_t);                                                                   \
    template void constrained_step_jvp<T>(const DeviceModel<T>&, Batch<T>&,                        \
        const ConstraintSettings<T>&, T, const TangentGroup<T>&, T*, T*, T*, T*, T*, T*, T*,       \
        const T*, cudaStream_t);                                                                   \
    template void constrained_step_vjp<T>(const DeviceModel<T>&, Batch<T>&,                        \
        const ConstraintSettings<T>&, T, const T*, const T*, const T*, const T*, T*, T*, T*, T*,   \
        const T*, cudaStream_t);                                                                   \
    template void constrained_step_vjp<T>(const DeviceModel<T>&, Batch<T>&,                        \
        const ConstraintSettings<T>&, T, const T*, const T*, const T*, const T*, T*, T*, T*, T*,   \
        ParameterCotangents<T>, const T*, cudaStream_t);                                           \
    template void step_derivatives<T>(                                                             \
        const DeviceModel<T>&, Batch<T>&, T, T*, T*, T*, T*, T*, T*, T*, T*, cudaStream_t);        \
    template void constrained_step_derivatives<T>(const DeviceModel<T>&, Batch<T>&,                \
        const ConstraintSettings<T>&, T, T*, T*, T*, T*, T*, T*, T*, T*, T*, T*, T*, T*, const T*, \
        cudaStream_t);
    ARTICULUS_CUDA_STEP_INSTANTIATE(float)
    ARTICULUS_CUDA_STEP_INSTANTIATE(double)
#undef ARTICULUS_CUDA_STEP_INSTANTIATE

} // namespace articulus::cuda
