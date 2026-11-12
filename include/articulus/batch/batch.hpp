#pragma once

#include <articulus/model/contacts.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/matrix6.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace articulus
{

    // clang-format off
    /**
     * @brief Host state container shared by SIMD and CUDA batch workflows.
     *
     * Arrays use degree-of-freedom-major, environment-fastest storage:
     * `value[coordinate * batch_size + environment]`. `q` has `nq`
     * coordinates per environment; `v`, `a`, and `tau` have `nv`.
     */
    // clang-format on
    template <class T> struct BatchState
    {
        int batch_size { };
        int nq { };
        int nv { };
        std::vector<T> q;
        std::vector<T> v;
        std::vector<T> a;
        std::vector<T> tau;

        // clang-format off
        /** @brief Allocate and initialize all environments at neutral state. */
        // clang-format on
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

        T* q_at(int dof) { return data_at(q, dof, nq, "q"); }
        T* v_at(int dof) { return data_at(v, dof, nv, "v"); }
        T* a_at(int dof) { return data_at(a, dof, nv, "a"); }
        T* tau_at(int dof) { return data_at(tau, dof, nv, "tau"); }

        const T* q_at(int dof) const { return data_at(q, dof, nq, "q"); }
        const T* v_at(int dof) const { return data_at(v, dof, nv, "v"); }
        const T* a_at(int dof) const { return data_at(a, dof, nv, "a"); }
        const T* tau_at(int dof) const { return data_at(tau, dof, nv, "tau"); }

        // clang-format off
        /** @brief Check dimensions and vector lengths independently of build flags. */
        // clang-format on
        void validate() const
        {
            if (batch_size < 0 || nq < 0 || nv < 0) {
                throw std::invalid_argument("BatchState dimensions must not be negative");
            }
            validate_vector(q, nq, "q");
            validate_vector(v, nv, "v");
            validate_vector(a, nv, "a");
            validate_vector(tau, nv, "tau");
        }

    private:
        static std::size_t expected_size(int dimension, int batch)
        {
            return static_cast<std::size_t>(dimension) * static_cast<std::size_t>(batch);
        }

        template <class Vector>
        void validate_vector(const Vector& values, int dimension, const char* name) const
        {
            if (values.size() != expected_size(dimension, batch_size)) {
                throw std::invalid_argument(
                    std::string("BatchState ") + name + " size does not match its dimensions");
            }
        }

        template <class Vector> T* data_at(Vector& values, int dof, int dimension, const char* name)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (dof < 0 || dof >= dimension) {
                throw std::out_of_range(
                    std::string("BatchState ") + name + " index is out of range");
            }
            if (values.size() != expected_size(dimension, batch_size)) {
                throw std::invalid_argument(
                    std::string("BatchState ") + name + " size does not match its dimensions");
            }
#else
            (void)dimension;
            (void)name;
#endif
            return values.data() + static_cast<std::size_t>(dof) * batch_size;
        }

        template <class Vector>
        const T* data_at(const Vector& values, int dof, int dimension, const char* name) const
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (dof < 0 || dof >= dimension) {
                throw std::out_of_range(
                    std::string("BatchState ") + name + " index is out of range");
            }
            if (values.size() != expected_size(dimension, batch_size)) {
                throw std::invalid_argument(
                    std::string("BatchState ") + name + " size does not match its dimensions");
            }
#else
            (void)dimension;
            (void)name;
#endif
            return values.data() + static_cast<std::size_t>(dof) * batch_size;
        }

        static int checked_batch_size(int value)
        {
            if (value < 0) {
                throw std::invalid_argument("Batch size cannot be negative");
            }
            return value;
        }
    };

    // Per-robot scratch layout of the mimic-cluster algorithms on backends that keep it in flat
    // device buffers (CUDA), plus the tree layout's coordinate map (see DeviceModel). Kept out of
    // ModelView so the view that every context copies stays small.
    template <class T> struct MimicLayout
    {
        int k { }; // open-variable slots
        int k2 { }; // their squares
        int tmp { };
        int e { };
        int y { };
        const std::int32_t* sq_offset { };
        const std::int32_t* e_offset { };
        const std::int32_t* start { };
        // Tree coordinate -> public coordinate and its multiplier (projection kernels).
        const std::int32_t* tree_map { };
        const T* tree_weight { };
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
        SpatialMotion<T>* joint_jacobian { };
        SpatialMotion<T>* frame_v { };
        SpatialMotion<T>* frame_a { };
        SpatialMatrix6<T>* articulated_inertia { };
        SpatialForce<T>* articulated_U { };
        SpatialForce<T>* articulated_bias { };
        T* articulated_D_factor { };
        T* articulated_D_inverse_scalar { };
        T* articulated_u { };
        SpatialInertia<T>* crba_composite_inertia { };
        // World-frame and derivative scratch (see Batch::ensure_*_storage),
        // all element-major with an environment-fastest dimension.
        SpatialTransform<T>* world_transform { };
        SpatialMotion<T>* world_subspace { };
        SpatialForce<T>* subtree_force { };
        SpatialForce<T>* minv_fcrb { };
        SpatialForce<T>* minv_u { };
        SpatialForce<T>* minv_udinv { };
        SpatialMotion<T>* world_v { };
        SpatialMotion<T>* world_a { };
        SpatialMatrix6<T>* inertia6 { };
        SpatialMatrix6<T>* coriolis6 { };
        SpatialMotion<T>* coord_c0 { };
        SpatialMotion<T>* coord_dv { };
        SpatialMotion<T>* coord_e { };
        // Mimic-cluster scratch (see Batch::ensure_mimic_cluster_storage): one contiguous
        // region per environment, laid out as in the ModelView's mimic_* sizes.
        SpatialForce<T>* mimic_force { };
        T* mimic_scalar { };
        MimicLayout<T> mimic_layout { };
        // Center-of-mass subtree scratch (see Batch::ensure_center_of_mass_storage), one entry per
        // body, environment-fastest: [body * batch_size + environment].
        T* com_subtree_mass { };
        Vec3<T>* com_subtree_moment { };
        Vec3<T>* com_subtree_moment_rate { };
        // Time derivative of every cached joint column (same layout as joint_jacobian).
        SpatialMotion<T>* joint_jacobian_rate { };
        // JVP tangent scratch (see Batch::ensure_jvp_scratch_storage): one spatial
        // quantity per body, environment-fastest like v/a/f above.
        SpatialMotion<T>* jvp_tangent_velocity { };
        SpatialMotion<T>* jvp_tangent_acceleration { };
        SpatialForce<T>* jvp_tangent_force { };
        // VJP cotangent scratch (see Batch::ensure_vjp_scratch_storage): one spatial
        // quantity per body, environment-fastest like the JVP scratch above.
        // velocity_cotangent/acceleration_cotangent are force-typed (cotangents of
        // SpatialMotion primal quantities); force_cotangent is motion-typed (cotangent
        // of a SpatialForce primal quantity) -- see detail/core/rnea_vjp.hpp.
        SpatialForce<T>* vjp_velocity_cotangent { };
        SpatialForce<T>* vjp_acceleration_cotangent { };
        SpatialMotion<T>* vjp_force_cotangent { };
        // The dense JVPs (see Batch::ensure_dense_derivative_storage): the tangents of inertia6
        // and coriolis6.
        SpatialMatrix6<T>* tangent_inertia6 { };
        SpatialMatrix6<T>* tangent_coriolis6 { };
        // Contacts (see the CUDA Batch::upload_contacts): the set's device arrays and whether one
        // is attached; the forces, their tangents and cotangents, entry * batch_size +
        // environment, each null when absent; per-body scratch, body * batch_size + environment.
        ContactSetView<T> contact_set { };
        bool has_contacts { false };
        const T* contact_forces { };
        const T* contact_force_tangents { };
        T* contact_force_cotangents { };
        SpatialForce<T>* contact_wrench { };
        SpatialForce<T>* contact_tangent { };
        SpatialMotion<T>* contact_motion { };
        // The constrained dynamics (see the CUDA constrained_dynamics.hpp), allocated on first use:
        // per contact a frame force, its base and an offset, contact * batch_size + environment;
        // the solve's step and base, and `constraint_vector_count` coordinate vectors of scratch,
        // coordinate * batch_size + environment; three contact-value arrays of scratch, entry *
        // batch_size + environment; each robot's status; and `constraint_dense_size` values of
        // dense scratch per robot, environment * constraint_dense_size.
        SpatialForce<T>* constraint_force { };
        SpatialForce<T>* constraint_base_force { };
        SpatialMotion<T>* constraint_offset { };
        T* constraint_step { };
        T* constraint_base { };
        T* constraint_vectors { };
        T* constraint_values { };
        int* constraint_iterations { };
        T* constraint_residual { };
        T* constraint_cotangent_residual { };
        T* constraint_dense { };
        std::size_t constraint_dense_size { };
        // `contact_set` again, in device memory (see the CUDA Batch::upload_contacts), for the
        // kernels' contexts to point at: taking the address of `contact_set` in a kernel would put
        // the whole context in local memory.
        const ContactSetView<T>* contact_set_device { };
    };

    // The coordinate vectors of scratch of BatchWorkspaceView::constraint_vectors.
    inline constexpr int constraint_vector_count = 12;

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
            batch_size(checked_batch_size(batch_size_)),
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

    private:
        static int checked_batch_size(int value)
        {
#if ARTICULUS_ENABLE_RUNTIME_VALIDATION
            if (value < 0) {
                throw std::invalid_argument("Batch workspace size cannot be negative");
            }
#endif
            return value;
        }
    };

} // namespace articulus
