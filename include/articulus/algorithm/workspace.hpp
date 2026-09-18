#pragma once

#include <articulus/model/model.hpp>
#include <articulus/spatial/matrix6.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace articulus
{

    // Per-model scratch storage shared by all single-robot algorithms.  A
    // Workspace object is allocated once and reused across configurations and
    // time steps.
    template <class T> struct Workspace
    {
        int njoints { };
        int nv { };
        std::vector<SpatialTransform<T>> Xup;
        std::vector<SpatialMotion<T>> v;
        std::vector<SpatialMotion<T>> a;
        std::vector<SpatialMotion<T>> c;
        std::vector<SpatialForce<T>> f;
        std::vector<SE3<T>> pose;
        std::vector<SE3<T>> frame_pose;
        // Body motion is always stored in body-local coordinates.  Frame
        // motion is likewise cached locally; algorithms can request a world
        // expression without changing these canonical scratch values.
        std::vector<SpatialMotion<T>> frame_v;
        std::vector<SpatialMotion<T>> frame_a;
        std::vector<SpatialMotion<T>> body_jacobian;
        std::vector<unsigned char> body_jacobian_valid;

        // ABA scratch.  Articulated inertia is a general 6 x 6 operator and
        // therefore cannot be represented by SpatialInertia's physical-link
        // (mass, center, COM inertia) parameterization.
        std::vector<SpatialMatrix6<T>> articulated_inertia;
        std::vector<SpatialForce<T>> articulated_U;
        std::vector<SpatialForce<T>> articulated_bias;
        // Lower-triangular Cholesky factors for multi-DoF joint-space
        // inertias. The one-DoF path keeps its scalar inverse separately.
        std::vector<T> articulated_D_factor;
        std::vector<T> articulated_D_inverse_scalar;
        std::vector<T> articulated_u;

        explicit Workspace(const Model<T>& model) :
            njoints(model.num_bodies()),
            nv(model.nv()),
            Xup(static_cast<std::size_t>(njoints)),
            v(static_cast<std::size_t>(njoints)),
            a(static_cast<std::size_t>(njoints)),
            c(static_cast<std::size_t>(njoints)),
            f(static_cast<std::size_t>(njoints)),
            pose(static_cast<std::size_t>(njoints)),
            frame_pose(static_cast<std::size_t>(model.num_frames())),
            frame_v(static_cast<std::size_t>(model.num_frames())),
            frame_a(static_cast<std::size_t>(model.num_frames())),
            body_jacobian(static_cast<std::size_t>(njoints) * nv),
            body_jacobian_valid(static_cast<std::size_t>(njoints)),
            articulated_inertia(static_cast<std::size_t>(njoints)),
            articulated_U(static_cast<std::size_t>(njoints) * 6),
            articulated_bias(static_cast<std::size_t>(njoints)),
            articulated_D_factor(static_cast<std::size_t>(njoints) * 36),
            articulated_D_inverse_scalar(static_cast<std::size_t>(njoints)),
            articulated_u(static_cast<std::size_t>(njoints) * 6),
            model_(&model)
        { }

        const Model<T>& model() const { return *model_; }

        bool has_body_poses() const { return body_poses_valid_; }
        bool has_body_velocities() const { return body_velocities_valid_; }
        bool has_body_accelerations() const { return body_accelerations_valid_; }
        bool has_body_jacobian(int body) const
        {
            return body_jacobian_valid[static_cast<std::size_t>(body)] != 0;
        }

        bool has_body_jacobians() const
        {
            return std::all_of(body_jacobian_valid.begin(), body_jacobian_valid.end(),
                [](unsigned char valid) { return valid != 0; });
        }

        void mark_body_poses()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            invalidate_body_jacobians();
        }

        void mark_body_velocities()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            body_accelerations_valid_ = false;
            invalidate_body_jacobians();
        }

        void mark_body_accelerations()
        {
            body_poses_valid_ = true;
            body_velocities_valid_ = true;
            body_accelerations_valid_ = true;
            invalidate_body_jacobians();
        }

        void invalidate_body_state()
        {
            body_poses_valid_ = false;
            body_velocities_valid_ = false;
            body_accelerations_valid_ = false;
            invalidate_body_jacobians();
        }

        void mark_body_jacobian(int body)
        {
            body_jacobian_valid[static_cast<std::size_t>(body)] = 1;
        }

        void mark_body_jacobians()
        {
            std::fill(body_jacobian_valid.begin(), body_jacobian_valid.end(), 1);
        }

        void invalidate_body_jacobians()
        {
            std::fill(body_jacobian_valid.begin(), body_jacobian_valid.end(), 0);
        }

        SpatialMotion<T>* body_columns(int body)
        {
            return body_jacobian.data() + static_cast<std::size_t>(body) * nv;
        }

        const SpatialMotion<T>* body_columns(int body) const
        {
            return body_jacobian.data() + static_cast<std::size_t>(body) * nv;
        }

        SpatialForce<T>* articulated_U_columns(int body)
        {
            return articulated_U.data() + static_cast<std::size_t>(body) * 6;
        }

        const SpatialForce<T>* articulated_U_columns(int body) const
        {
            return articulated_U.data() + static_cast<std::size_t>(body) * 6;
        }

        T* articulated_D_factor_block(int body)
        {
            return articulated_D_factor.data() + static_cast<std::size_t>(body) * 36;
        }

        const T* articulated_D_factor_block(int body) const
        {
            return articulated_D_factor.data() + static_cast<std::size_t>(body) * 36;
        }

        T& articulated_D_inverse_scalar_value(int body)
        {
            return articulated_D_inverse_scalar[static_cast<std::size_t>(body)];
        }

        const T& articulated_D_inverse_scalar_value(int body) const
        {
            return articulated_D_inverse_scalar[static_cast<std::size_t>(body)];
        }

        T* articulated_u_block(int body)
        {
            return articulated_u.data() + static_cast<std::size_t>(body) * 6;
        }

        const T* articulated_u_block(int body) const
        {
            return articulated_u.data() + static_cast<std::size_t>(body) * 6;
        }

        Workspace(const Workspace&) = delete;
        Workspace& operator=(const Workspace&) = delete;

    private:
        const Model<T>* model_ { };
        bool body_poses_valid_ { false };
        bool body_velocities_valid_ { false };
        bool body_accelerations_valid_ { false };
    };

    namespace detail
    {

        template <class T>
        void validate_workspace(const ModelView<T>& model, const Workspace<T>& workspace)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            const bool dimensions_match = workspace.njoints == model.njoints
                && workspace.nv == model.nv
                && workspace.pose.size() == static_cast<std::size_t>(model.njoints)
                && workspace.Xup.size() == static_cast<std::size_t>(model.njoints)
                && workspace.v.size() == static_cast<std::size_t>(model.njoints)
                && workspace.a.size() == static_cast<std::size_t>(model.njoints)
                && workspace.c.size() == static_cast<std::size_t>(model.njoints)
                && workspace.f.size() == static_cast<std::size_t>(model.njoints)
                && workspace.frame_pose.size() == static_cast<std::size_t>(model.nframes)
                && workspace.frame_v.size() == static_cast<std::size_t>(model.nframes)
                && workspace.frame_a.size() == static_cast<std::size_t>(model.nframes)
                && workspace.body_jacobian.size()
                    == static_cast<std::size_t>(model.njoints) * model.nv
                && workspace.articulated_inertia.size() == static_cast<std::size_t>(model.njoints)
                && workspace.articulated_U.size() == static_cast<std::size_t>(model.njoints) * 6
                && workspace.articulated_bias.size() == static_cast<std::size_t>(model.njoints)
                && workspace.articulated_D_factor.size()
                    == static_cast<std::size_t>(model.njoints) * 36
                && workspace.articulated_D_inverse_scalar.size()
                    == static_cast<std::size_t>(model.njoints)
                && workspace.articulated_u.size() == static_cast<std::size_t>(model.njoints) * 6;
            if (!dimensions_match) {
                throw std::invalid_argument("Workspace dimensions do not match the model");
            }
#else
            (void)model;
            (void)workspace;
#endif
        }

        template <class T>
        void validate_workspace(const Model<T>& model, const Workspace<T>& workspace)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (&model != &workspace.model()) {
                throw std::invalid_argument("Workspace belongs to a different model");
            }
#else
            (void)model;
            (void)workspace;
#endif
            validate_workspace(model.view(), workspace);
        }

        template <class T> void require_body_poses(const Workspace<T>& workspace, int nframes)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (nframes > 0 && !workspace.has_body_poses()) {
                throw std::logic_error("Body poses must be computed before updating frames");
            }
#else
            (void)workspace;
            (void)nframes;
#endif
        }

        template <class T> void require_body_velocities(const Workspace<T>& workspace, int nframes)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (nframes > 0 && !workspace.has_body_velocities()) {
                throw std::logic_error(
                    "Body velocities must be computed before updating frame velocities");
            }
#else
            (void)workspace;
            (void)nframes;
#endif
        }

        template <class T>
        void require_body_accelerations(const Workspace<T>& workspace, int nframes)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (nframes > 0 && !workspace.has_body_accelerations()) {
                throw std::logic_error(
                    "Body accelerations must be computed before updating frame accelerations");
            }
#else
            (void)workspace;
            (void)nframes;
#endif
        }

    } // namespace detail

} // namespace articulus
