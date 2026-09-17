#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/matrix6.hpp>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus
{

    // State arrays use degree-of-freedom-major storage: q[dof * batch + env].
    // This is the layout consumed by SIMD lanes and CUDA threads.
    template <class T> struct BatchState
    {
        int batch_size { };
        int nq { };
        int nv { };
        std::vector<T> q;
        std::vector<T> v;
        std::vector<T> a;
        std::vector<T> tau;

        BatchState(const Model<T>& model, int batch_size_) :
            batch_size(checked_batch_size(batch_size_)),
            nq(model.nq()),
            nv(model.nv()),
            q(static_cast<std::size_t>(nq) * batch_size),
            v(static_cast<std::size_t>(nv) * batch_size),
            a(static_cast<std::size_t>(nv) * batch_size),
            tau(static_cast<std::size_t>(nv) * batch_size)
        {
            std::vector<T> neutral(static_cast<std::size_t>(nq));
            model.neutral_configuration(neutral.data());
            for (int coordinate = 0; coordinate < nq; ++coordinate) {
                for (int env = 0; env < batch_size; ++env) {
                    q_at(coordinate)[env] = neutral[coordinate];
                }
            }
        }

        T* q_at(int dof) { return q.data() + static_cast<std::size_t>(dof) * batch_size; }
        T* v_at(int dof) { return v.data() + static_cast<std::size_t>(dof) * batch_size; }
        T* a_at(int dof) { return a.data() + static_cast<std::size_t>(dof) * batch_size; }
        T* tau_at(int dof) { return tau.data() + static_cast<std::size_t>(dof) * batch_size; }

        const T* q_at(int dof) const
        {
            return q.data() + static_cast<std::size_t>(dof) * batch_size;
        }
        const T* v_at(int dof) const
        {
            return v.data() + static_cast<std::size_t>(dof) * batch_size;
        }
        const T* a_at(int dof) const
        {
            return a.data() + static_cast<std::size_t>(dof) * batch_size;
        }
        const T* tau_at(int dof) const
        {
            return tau.data() + static_cast<std::size_t>(dof) * batch_size;
        }

    private:
        static int checked_batch_size(int value)
        {
            if (value < 0) {
                throw std::invalid_argument("Batch size cannot be negative");
            }
            return value;
        }
    };

    template <class T> struct BatchWorkspaceView
    {
        int batch_size { };
        int njoints { };
        int nframes { };
        SpatialTransform<T>* Xup { };
        SpatialMotion<T>* v { };
        SpatialMotion<T>* a { };
        SpatialMotion<T>* c { };
        SpatialForce<T>* f { };
        SE3<T>* pose { };
        // Frame poses use frame-major storage: frame * batch_size + environment.
        SE3<T>* frame_pose { };
        SpatialMotion<T>* body_jacobian { };
        SpatialMotion<T>* frame_v { };
        SpatialMotion<T>* frame_a { };
        SpatialMatrix6<T>* articulated_inertia { };
        SpatialForce<T>* articulated_U { };
        SpatialForce<T>* articulated_bias { };
        T* articulated_D_factor { };
        T* articulated_D_inverse_scalar { };
        T* articulated_u { };
    };

    template <class T> struct BatchWorkspace
    {
        int batch_size { };
        int njoints { };
        int nframes { };
        std::vector<SpatialTransform<T>> Xup;
        std::vector<SpatialMotion<T>> v;
        std::vector<SpatialMotion<T>> a;
        std::vector<SpatialMotion<T>> c;
        std::vector<SpatialForce<T>> f;
        std::vector<SE3<T>> pose;
        std::vector<SE3<T>> frame_pose;

        BatchWorkspace(const Model<T>& model, int batch_size_) :
            batch_size(batch_size_),
            njoints(model.num_bodies()),
            nframes(model.num_frames()),
            Xup(static_cast<std::size_t>(njoints) * batch_size),
            v(static_cast<std::size_t>(njoints) * batch_size),
            a(static_cast<std::size_t>(njoints) * batch_size),
            c(static_cast<std::size_t>(njoints) * batch_size),
            f(static_cast<std::size_t>(njoints) * batch_size),
            pose(static_cast<std::size_t>(njoints) * batch_size),
            frame_pose(static_cast<std::size_t>(nframes) * batch_size)
        { }

        BatchWorkspaceView<T> view()
        {
            return { batch_size, njoints, nframes, Xup.data(), v.data(), a.data(), c.data(),
                f.data(), pose.data(), frame_pose.data(), nullptr };
        }
    };

} // namespace articulus
