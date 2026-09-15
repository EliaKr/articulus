#pragma once

#include <articulus/batch/batch.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace articulus::cuda
{

    namespace detail
    {

        inline void check(cudaError_t status, const char* operation)
        {
            if (status != cudaSuccess) {
                throw std::runtime_error(
                    std::string(operation) + ": " + cudaGetErrorString(status));
            }
        }

        template <class T> T* allocate(std::size_t count)
        {
            if (count == 0) {
                return nullptr;
            }
            T* result = nullptr;
            check(cudaMalloc(reinterpret_cast<void**>(&result), count * sizeof(T)), "cudaMalloc");
            return result;
        }

        template <class T> void copy_to_device(T* destination, const T* source, std::size_t count)
        {
            if (count == 0) {
                return;
            }
            check(cudaMemcpy(destination, source, count * sizeof(T), cudaMemcpyHostToDevice),
                "cudaMemcpy H2D");
        }

    } // namespace detail

    template <class T> class DeviceModel
    {
    public:
        explicit DeviceModel(const Model<T>& model) : njoints_(model.num_bodies())
        {
            const ModelView<T> host = model.view();
            d_parent_ = detail::allocate<std::int32_t>(njoints_);
            d_joint_models_ = detail::allocate<JointModelView<T>>(njoints_);
            d_Xtree_ = detail::allocate<SpatialTransform<T>>(njoints_);
            d_inertia_ = detail::allocate<SpatialInertia<T>>(njoints_);
            d_q_index_ = detail::allocate<std::int32_t>(njoints_);
            d_v_index_ = detail::allocate<std::int32_t>(njoints_);
            detail::copy_to_device(d_parent_, host.parent, njoints_);
            detail::copy_to_device(d_joint_models_, host.joint_models, njoints_);
            detail::copy_to_device(d_Xtree_, host.Xtree, njoints_);
            detail::copy_to_device(d_inertia_, host.inertia, njoints_);
            detail::copy_to_device(d_q_index_, host.q_index, njoints_);
            detail::copy_to_device(d_v_index_, host.v_index, njoints_);
            view_ = { host.njoints, host.nq, host.nv, d_parent_, d_joint_models_, d_Xtree_,
                d_inertia_, d_q_index_, d_v_index_, host.gravity };
        }

        DeviceModel(const DeviceModel&) = delete;
        DeviceModel& operator=(const DeviceModel&) = delete;

        ~DeviceModel()
        {
            cudaFree(d_parent_);
            cudaFree(d_joint_models_);
            cudaFree(d_Xtree_);
            cudaFree(d_inertia_);
            cudaFree(d_q_index_);
            cudaFree(d_v_index_);
        }

        ModelView<T> view() const { return view_; }

    private:
        int njoints_ { };
        std::int32_t* d_parent_ { };
        JointModelView<T>* d_joint_models_ { };
        SpatialTransform<T>* d_Xtree_ { };
        SpatialInertia<T>* d_inertia_ { };
        std::int32_t* d_q_index_ { };
        std::int32_t* d_v_index_ { };
        ModelView<T> view_ { };
    };

    template <class T> class Batch
    {
    public:
        Batch(const DeviceModel<T>& model, int batch_size) :
            model_(model.view()),
            batch_size_(batch_size),
            q_(detail::allocate<T>(static_cast<std::size_t>(model_.nq) * batch_size_)),
            v_device_(detail::allocate<T>(static_cast<std::size_t>(model_.nv) * batch_size_)),
            a_device_(detail::allocate<T>(static_cast<std::size_t>(model_.nv) * batch_size_)),
            tau_(detail::allocate<T>(static_cast<std::size_t>(model_.nv) * batch_size_)),
            Xup_(detail::allocate<SpatialTransform<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            v_(detail::allocate<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            a_(detail::allocate<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            c_(detail::allocate<SpatialMotion<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            f_(detail::allocate<SpatialForce<T>>(
                static_cast<std::size_t>(model_.njoints) * batch_size_)),
            pose_(detail::allocate<SE3<T>>(static_cast<std::size_t>(model_.njoints) * batch_size_))
        { }

        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        ~Batch()
        {
            cudaFree(q_);
            cudaFree(v_device_);
            cudaFree(a_device_);
            cudaFree(tau_);
            cudaFree(Xup_);
            cudaFree(v_);
            cudaFree(a_);
            cudaFree(c_);
            cudaFree(f_);
            cudaFree(pose_);
        }

        int batch_size() const { return batch_size_; }
        BatchWorkspaceView<T> workspace_view()
        {
            return { batch_size_, model_.njoints, Xup_, v_, a_, c_, f_, pose_ };
        }
        T* q_device() { return q_; }
        T* v_device() { return v_device_; }
        T* a_device() { return a_device_; }
        T* tau_device() { return tau_; }

        void upload_state(const articulus::BatchState<T>& state)
        {
            if (state.batch_size != batch_size_) {
                throw std::invalid_argument("CUDA batch size does not match BatchState");
            }
            if (state.nq != model_.nq || state.nv != model_.nv) {
                throw std::invalid_argument("CUDA batch state dimensions do not match DeviceModel");
            }
            detail::copy_to_device(q_, state.q.data(), state.q.size());
            detail::copy_to_device(v_device_, state.v.data(), state.v.size());
            detail::copy_to_device(a_device_, state.a.data(), state.a.size());
        }

        void download_tau(articulus::BatchState<T>& state) const
        {
            if (state.batch_size != batch_size_) {
                throw std::invalid_argument("CUDA batch size does not match BatchState");
            }
            detail::check(cudaMemcpy(state.tau.data(), tau_, state.tau.size() * sizeof(T),
                              cudaMemcpyDeviceToHost),
                "cudaMemcpy D2H");
        }

    private:
        ModelView<T> model_ { };
        int batch_size_ { };
        T* q_ { };
        T* v_device_ { };
        T* a_device_ { };
        T* tau_ { };
        SpatialTransform<T>* Xup_ { };
        SpatialMotion<T>* v_ { };
        SpatialMotion<T>* a_ { };
        SpatialMotion<T>* c_ { };
        SpatialForce<T>* f_ { };
        SE3<T>* pose_ { };

        template <class U>
        friend void forward_kinematics(cudaStream_t, const DeviceModel<U>&, Batch<U>&);
        template <class U> friend void rnea(cudaStream_t, const DeviceModel<U>&, Batch<U>&);
    };

    template <class T>
    void forward_kinematics(cudaStream_t stream, const DeviceModel<T>& model, Batch<T>& batch);

    template <class T> void rnea(cudaStream_t stream, const DeviceModel<T>& model, Batch<T>& batch);

    extern template class DeviceModel<float>;
    extern template class DeviceModel<double>;
    extern template class Batch<float>;
    extern template class Batch<double>;
    extern template void forward_kinematics<float>(
        cudaStream_t, const DeviceModel<float>&, Batch<float>&);
    extern template void forward_kinematics<double>(
        cudaStream_t, const DeviceModel<double>&, Batch<double>&);
    extern template void rnea<float>(cudaStream_t, const DeviceModel<float>&, Batch<float>&);
    extern template void rnea<double>(cudaStream_t, const DeviceModel<double>&, Batch<double>&);

} // namespace articulus::cuda
