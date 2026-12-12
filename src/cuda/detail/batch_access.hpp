#pragma once

#include <articulus/batch/cuda/batch.hpp>

#include <cuda_runtime_api.h>

#include <utility>

namespace articulus::cuda
{

    // Internal CUDA algorithm entry points shared across src/cuda/*.cu.
    template <class T>
    void rnea_derivatives_at_rest(const DeviceModel<T>&, Batch<T>&, cudaStream_t);
    template <class T>
    void crba_if(const DeviceModel<T>&, Batch<T>&, const int* only_if, cudaStream_t);

    namespace detail
    {

        // Sole friend of DeviceModel<T> and Batch<T>: grants src/cuda/*.cu internal
        // access to occupancy caches, lazy storage allocators, and validity flags
        // without exposing individual algorithm friend declarations in the public
        // header.
        struct BatchAccess
        {
#define ARTICULUS_CUDA_BATCH_FIELD(name)                                                           \
    template <class BatchType> static auto& name(BatchType& b) { return b.name; }
#define ARTICULUS_CUDA_BATCH_MUTATOR(name)                                                         \
    template <class T, class... Args> static decltype(auto) name(Batch<T>& b, Args&&... args)      \
    {                                                                                              \
        return b.name(std::forward<Args>(args)...);                                                \
    }
#define ARTICULUS_CUDA_BATCH_QUERY(name)                                                           \
    template <class T, class... Args>                                                              \
    static decltype(auto) name(const Batch<T>& b, Args&&... args)                                  \
    {                                                                                              \
        return b.name(std::forward<Args>(args)...);                                                \
    }

            ARTICULUS_CUDA_BATCH_FIELD(aba_derivatives_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_derivatives_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_factor_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_keep_state_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_shared_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_aba_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_body_jacobian_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_body_jacobian_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_body_jacobians_time_derivative_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_body_states_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_acceleration_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_jacobian_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_jacobian_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_jacobian_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_velocity_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_center_of_mass_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_dynamics_derivatives_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_rate_matvec_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_rate_matvec_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_rate_transpose_matvec_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_rate_transpose_matvec_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_transpose_matvec_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_map_transpose_matvec_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_keep_center_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_time_variation_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_time_variation_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_time_variation_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_vjp_from_center_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_centroidal_momentum_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_derivative_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_difference_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_distance_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_integrate_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_interpolate_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_neutral_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_random_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_valid_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_configuration_zero_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_constraint_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_contact_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_coriolis_matrix_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_coriolis_matvec_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_coriolis_matvec_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_coriolis_matvec_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_coriolis_transpose_matvec_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_coriolis_transpose_matvec_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_crba_staged_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_crba_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_dense_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_dense_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_dynamics_product_extra_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_forward_accelerations_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_forward_kinematics_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_forward_velocities_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_acceleration_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_jacobian_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_jacobian_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_jacobians_time_derivative_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_kinematics_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_kinematics_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_kinematics_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_frame_velocity_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_generalized_gravity_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_generalized_gravity_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_generalized_gravity_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_inverse_mass_factor_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_inverse_mass_keep_state_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_inverse_mass_matrix_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_inverse_mass_matvec_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_inverse_mass_matvec_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_jacobian_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_jacobian_time_derivative_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_joint_jacobian_rates_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_kinetic_energy_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_kinetic_energy_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_mass_matvec_keep_state_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_mass_matvec_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_mass_matvec_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_nonlinear_effects_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_nonlinear_effects_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_nonlinear_effects_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_potential_energy_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_potential_energy_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_derivatives_at_rest_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_derivatives_mass_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_derivatives_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_jvp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_state_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_rnea_vjp_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_step_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_target_jacobian_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_update_frame_accelerations_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_update_frame_velocities_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_update_frames_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(automatic_velocity_derivatives_threads_)
            ARTICULUS_CUDA_BATCH_FIELD(block_scratch_aba_factor_robots_)
            ARTICULUS_CUDA_BATCH_FIELD(block_scratch_aba_jvp_robots_)
            ARTICULUS_CUDA_BATCH_FIELD(block_scratch_aba_robots_)
            ARTICULUS_CUDA_BATCH_FIELD(block_scratch_aba_vjp_robots_)
            ARTICULUS_CUDA_BATCH_FIELD(body_accelerations_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(body_velocities_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(com_)
            ARTICULUS_CUDA_BATCH_FIELD(com_acceleration_)
            ARTICULUS_CUDA_BATCH_FIELD(com_acceleration_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(com_jacobian_)
            ARTICULUS_CUDA_BATCH_FIELD(com_jacobian_derivative_)
            ARTICULUS_CUDA_BATCH_FIELD(com_jacobian_derivative_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(com_jacobian_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(com_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(com_velocity_)
            ARTICULUS_CUDA_BATCH_FIELD(com_velocity_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(compute_capability_)
            ARTICULUS_CUDA_BATCH_FIELD(constraint_iterations_)
            ARTICULUS_CUDA_BATCH_FIELD(ddq_dq_)
            ARTICULUS_CUDA_BATCH_FIELD(ddq_dv_)
            ARTICULUS_CUDA_BATCH_FIELD(dense_frames_)
            ARTICULUS_CUDA_BATCH_FIELD(dtau_dq_)
            ARTICULUS_CUDA_BATCH_FIELD(dtau_dv_)
            ARTICULUS_CUDA_BATCH_FIELD(jacobian_derivative_)
            ARTICULUS_CUDA_BATCH_FIELD(jacobian_derivative_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(jacobian_rates_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(minv_)
            ARTICULUS_CUDA_BATCH_FIELD(minv_valid_)
            ARTICULUS_CUDA_BATCH_FIELD(rnea_derivatives_valid_)

            ARTICULUS_CUDA_BATCH_QUERY(external_force_tangent_device)
            ARTICULUS_CUDA_BATCH_QUERY(external_forces_device)
            ARTICULUS_CUDA_BATCH_QUERY(require_body_accelerations)
            ARTICULUS_CUDA_BATCH_QUERY(require_body_poses)
            ARTICULUS_CUDA_BATCH_QUERY(require_body_velocities)

            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_center_of_mass_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_dense_derivative_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_derivative_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_frame_pose_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_inverse_mass_matvec_vjp_scratch_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_jacobian_derivative_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_jacobian_rate_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_jacobian_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_jvp_scratch_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_mass_matrix_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_matrix_stage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_mimic_cluster_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_minv_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_vjp_scratch_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(ensure_world_transform_storage)
            ARTICULUS_CUDA_BATCH_MUTATOR(invalidate_computed_state)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_aba_derivatives)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_body_accelerations)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_body_poses)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_body_velocities)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_frame_acceleration_target)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_frame_accelerations)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_frame_poses)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_frame_velocities)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_frame_velocity_target)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_generalized_accelerations)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_inverse_mass_matrix)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_jacobian)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_jacobians)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_mass_matrix)
            ARTICULUS_CUDA_BATCH_MUTATOR(mark_rnea_derivatives)

#undef ARTICULUS_CUDA_BATCH_QUERY
#undef ARTICULUS_CUDA_BATCH_MUTATOR
#undef ARTICULUS_CUDA_BATCH_FIELD
        };

    } // namespace detail

} // namespace articulus::cuda
