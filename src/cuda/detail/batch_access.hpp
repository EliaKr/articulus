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
            template <class T> static auto& aba_derivatives_valid_(Batch<T>& b)
            {
                return b.aba_derivatives_valid_;
            }

            template <class T> static const auto& aba_derivatives_valid_(const Batch<T>& b)
            {
                return b.aba_derivatives_valid_;
            }

            template <class T> static auto& automatic_aba_derivatives_threads_(Batch<T>& b)
            {
                return b.automatic_aba_derivatives_threads_;
            }

            template <class T>
            static const auto& automatic_aba_derivatives_threads_(const Batch<T>& b)
            {
                return b.automatic_aba_derivatives_threads_;
            }

            template <class T> static auto& automatic_aba_factor_threads_(Batch<T>& b)
            {
                return b.automatic_aba_factor_threads_;
            }

            template <class T> static const auto& automatic_aba_factor_threads_(const Batch<T>& b)
            {
                return b.automatic_aba_factor_threads_;
            }

            template <class T> static auto& automatic_aba_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_aba_jvp_threads_;
            }

            template <class T> static const auto& automatic_aba_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_aba_jvp_threads_;
            }

            template <class T> static auto& automatic_aba_shared_threads_(Batch<T>& b)
            {
                return b.automatic_aba_shared_threads_;
            }

            template <class T> static const auto& automatic_aba_shared_threads_(const Batch<T>& b)
            {
                return b.automatic_aba_shared_threads_;
            }

            template <class T> static auto& automatic_aba_threads_(Batch<T>& b)
            {
                return b.automatic_aba_threads_;
            }

            template <class T> static const auto& automatic_aba_threads_(const Batch<T>& b)
            {
                return b.automatic_aba_threads_;
            }

            template <class T> static auto& automatic_aba_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_aba_vjp_threads_;
            }

            template <class T> static const auto& automatic_aba_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_aba_vjp_threads_;
            }

            template <class T> static auto& automatic_body_jacobian_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_body_jacobian_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_body_jacobian_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_body_jacobian_jvp_threads_;
            }

            template <class T> static auto& automatic_body_jacobian_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_body_jacobian_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_body_jacobian_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_body_jacobian_vjp_threads_;
            }

            template <class T> static auto& automatic_body_states_threads_(Batch<T>& b)
            {
                return b.automatic_body_states_threads_;
            }

            template <class T> static const auto& automatic_body_states_threads_(const Batch<T>& b)
            {
                return b.automatic_body_states_threads_;
            }

            template <class T>
            static auto& automatic_center_of_mass_jacobian_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_center_of_mass_jacobian_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_center_of_mass_jacobian_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_center_of_mass_jacobian_jvp_threads_;
            }

            template <class T> static auto& automatic_center_of_mass_jacobian_threads_(Batch<T>& b)
            {
                return b.automatic_center_of_mass_jacobian_threads_;
            }

            template <class T>
            static const auto& automatic_center_of_mass_jacobian_threads_(const Batch<T>& b)
            {
                return b.automatic_center_of_mass_jacobian_threads_;
            }

            template <class T>
            static auto& automatic_center_of_mass_jacobian_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_center_of_mass_jacobian_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_center_of_mass_jacobian_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_center_of_mass_jacobian_vjp_threads_;
            }

            template <class T> static auto& automatic_center_of_mass_threads_(Batch<T>& b)
            {
                return b.automatic_center_of_mass_threads_;
            }

            template <class T>
            static const auto& automatic_center_of_mass_threads_(const Batch<T>& b)
            {
                return b.automatic_center_of_mass_threads_;
            }

            template <class T> static auto& automatic_center_of_mass_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_center_of_mass_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_center_of_mass_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_center_of_mass_vjp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_dynamics_derivatives_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_dynamics_derivatives_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_dynamics_derivatives_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_dynamics_derivatives_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_map_rate_matvec_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_matvec_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_rate_matvec_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_matvec_jvp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_map_rate_matvec_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_matvec_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_rate_matvec_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_matvec_vjp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_map_rate_transpose_matvec_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_transpose_matvec_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_rate_transpose_matvec_jvp_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_transpose_matvec_jvp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_map_rate_transpose_matvec_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_transpose_matvec_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_rate_transpose_matvec_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_map_rate_transpose_matvec_threads_;
            }

            template <class T> static auto& automatic_centroidal_map_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_map_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_map_transpose_matvec_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_transpose_matvec_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_transpose_matvec_jvp_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_map_transpose_matvec_jvp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_map_transpose_matvec_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_map_transpose_matvec_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_map_transpose_matvec_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_map_transpose_matvec_threads_;
            }

            template <class T> static auto& automatic_centroidal_momentum_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_jvp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_momentum_keep_center_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_keep_center_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_keep_center_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_keep_center_threads_;
            }

            template <class T> static auto& automatic_centroidal_momentum_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_momentum_time_variation_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_time_variation_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_time_variation_jvp_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_time_variation_jvp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_momentum_time_variation_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_time_variation_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_time_variation_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_time_variation_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_momentum_time_variation_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_time_variation_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_time_variation_vjp_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_time_variation_vjp_threads_;
            }

            template <class T>
            static auto& automatic_centroidal_momentum_vjp_from_center_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_vjp_from_center_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_vjp_from_center_threads_(
                const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_vjp_from_center_threads_;
            }

            template <class T> static auto& automatic_centroidal_momentum_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_centroidal_momentum_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_centroidal_momentum_vjp_threads_;
            }

            template <class T> static auto& automatic_configuration_derivative_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_derivative_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_derivative_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_derivative_threads_;
            }

            template <class T> static auto& automatic_configuration_difference_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_difference_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_difference_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_difference_threads_;
            }

            template <class T> static auto& automatic_configuration_distance_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_distance_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_distance_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_distance_threads_;
            }

            template <class T> static auto& automatic_configuration_integrate_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_integrate_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_integrate_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_integrate_threads_;
            }

            template <class T>
            static auto& automatic_configuration_interpolate_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_interpolate_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_interpolate_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_interpolate_threads_;
            }

            template <class T> static auto& automatic_configuration_neutral_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_neutral_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_neutral_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_neutral_threads_;
            }

            template <class T> static auto& automatic_configuration_random_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_random_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_random_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_random_threads_;
            }

            template <class T> static auto& automatic_configuration_valid_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_valid_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_valid_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_valid_threads_;
            }

            template <class T> static auto& automatic_configuration_zero_threads_(Batch<T>& b)
            {
                return b.automatic_configuration_zero_threads_;
            }

            template <class T>
            static const auto& automatic_configuration_zero_threads_(const Batch<T>& b)
            {
                return b.automatic_configuration_zero_threads_;
            }

            template <class T> static auto& automatic_constraint_threads_(Batch<T>& b)
            {
                return b.automatic_constraint_threads_;
            }

            template <class T> static const auto& automatic_constraint_threads_(const Batch<T>& b)
            {
                return b.automatic_constraint_threads_;
            }

            template <class T> static auto& automatic_contact_threads_(Batch<T>& b)
            {
                return b.automatic_contact_threads_;
            }

            template <class T> static const auto& automatic_contact_threads_(const Batch<T>& b)
            {
                return b.automatic_contact_threads_;
            }

            template <class T> static auto& automatic_coriolis_matrix_threads_(Batch<T>& b)
            {
                return b.automatic_coriolis_matrix_threads_;
            }

            template <class T>
            static const auto& automatic_coriolis_matrix_threads_(const Batch<T>& b)
            {
                return b.automatic_coriolis_matrix_threads_;
            }

            template <class T> static auto& automatic_coriolis_matvec_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_coriolis_matvec_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_coriolis_matvec_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_coriolis_matvec_jvp_threads_;
            }

            template <class T> static auto& automatic_coriolis_matvec_threads_(Batch<T>& b)
            {
                return b.automatic_coriolis_matvec_threads_;
            }

            template <class T>
            static const auto& automatic_coriolis_matvec_threads_(const Batch<T>& b)
            {
                return b.automatic_coriolis_matvec_threads_;
            }

            template <class T> static auto& automatic_coriolis_matvec_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_coriolis_matvec_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_coriolis_matvec_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_coriolis_matvec_vjp_threads_;
            }

            template <class T>
            static auto& automatic_coriolis_transpose_matvec_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_coriolis_transpose_matvec_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_coriolis_transpose_matvec_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_coriolis_transpose_matvec_jvp_threads_;
            }

            template <class T>
            static auto& automatic_coriolis_transpose_matvec_threads_(Batch<T>& b)
            {
                return b.automatic_coriolis_transpose_matvec_threads_;
            }

            template <class T>
            static const auto& automatic_coriolis_transpose_matvec_threads_(const Batch<T>& b)
            {
                return b.automatic_coriolis_transpose_matvec_threads_;
            }

            template <class T> static auto& automatic_crba_staged_threads_(Batch<T>& b)
            {
                return b.automatic_crba_staged_threads_;
            }

            template <class T> static const auto& automatic_crba_staged_threads_(const Batch<T>& b)
            {
                return b.automatic_crba_staged_threads_;
            }

            template <class T> static auto& automatic_crba_threads_(Batch<T>& b)
            {
                return b.automatic_crba_threads_;
            }

            template <class T> static const auto& automatic_crba_threads_(const Batch<T>& b)
            {
                return b.automatic_crba_threads_;
            }

            template <class T> static auto& automatic_dense_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_dense_jvp_threads_;
            }

            template <class T> static const auto& automatic_dense_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_dense_jvp_threads_;
            }

            template <class T> static auto& automatic_dense_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_dense_vjp_threads_;
            }

            template <class T> static const auto& automatic_dense_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_dense_vjp_threads_;
            }

            template <class T> static auto& automatic_dynamics_product_extra_threads_(Batch<T>& b)
            {
                return b.automatic_dynamics_product_extra_threads_;
            }

            template <class T>
            static const auto& automatic_dynamics_product_extra_threads_(const Batch<T>& b)
            {
                return b.automatic_dynamics_product_extra_threads_;
            }

            template <class T> static auto& automatic_forward_accelerations_threads_(Batch<T>& b)
            {
                return b.automatic_forward_accelerations_threads_;
            }

            template <class T>
            static const auto& automatic_forward_accelerations_threads_(const Batch<T>& b)
            {
                return b.automatic_forward_accelerations_threads_;
            }

            template <class T> static auto& automatic_forward_kinematics_threads_(Batch<T>& b)
            {
                return b.automatic_forward_kinematics_threads_;
            }

            template <class T>
            static const auto& automatic_forward_kinematics_threads_(const Batch<T>& b)
            {
                return b.automatic_forward_kinematics_threads_;
            }

            template <class T> static auto& automatic_forward_velocities_threads_(Batch<T>& b)
            {
                return b.automatic_forward_velocities_threads_;
            }

            template <class T>
            static const auto& automatic_forward_velocities_threads_(const Batch<T>& b)
            {
                return b.automatic_forward_velocities_threads_;
            }

            template <class T> static auto& automatic_frame_acceleration_threads_(Batch<T>& b)
            {
                return b.automatic_frame_acceleration_threads_;
            }

            template <class T>
            static const auto& automatic_frame_acceleration_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_acceleration_threads_;
            }

            template <class T> static auto& automatic_frame_jacobian_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_frame_jacobian_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_frame_jacobian_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_jacobian_jvp_threads_;
            }

            template <class T> static auto& automatic_frame_jacobian_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_frame_jacobian_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_frame_jacobian_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_jacobian_vjp_threads_;
            }

            template <class T> static auto& automatic_frame_kinematics_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_frame_kinematics_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_frame_kinematics_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_kinematics_jvp_threads_;
            }

            template <class T> static auto& automatic_frame_kinematics_threads_(Batch<T>& b)
            {
                return b.automatic_frame_kinematics_threads_;
            }

            template <class T>
            static const auto& automatic_frame_kinematics_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_kinematics_threads_;
            }

            template <class T> static auto& automatic_frame_kinematics_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_frame_kinematics_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_frame_kinematics_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_kinematics_vjp_threads_;
            }

            template <class T> static auto& automatic_frame_velocity_threads_(Batch<T>& b)
            {
                return b.automatic_frame_velocity_threads_;
            }

            template <class T>
            static const auto& automatic_frame_velocity_threads_(const Batch<T>& b)
            {
                return b.automatic_frame_velocity_threads_;
            }

            template <class T> static auto& automatic_generalized_gravity_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_generalized_gravity_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_generalized_gravity_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_generalized_gravity_jvp_threads_;
            }

            template <class T> static auto& automatic_generalized_gravity_threads_(Batch<T>& b)
            {
                return b.automatic_generalized_gravity_threads_;
            }

            template <class T>
            static const auto& automatic_generalized_gravity_threads_(const Batch<T>& b)
            {
                return b.automatic_generalized_gravity_threads_;
            }

            template <class T> static auto& automatic_generalized_gravity_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_generalized_gravity_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_generalized_gravity_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_generalized_gravity_vjp_threads_;
            }

            template <class T> static auto& automatic_inverse_mass_factor_threads_(Batch<T>& b)
            {
                return b.automatic_inverse_mass_factor_threads_;
            }

            template <class T>
            static const auto& automatic_inverse_mass_factor_threads_(const Batch<T>& b)
            {
                return b.automatic_inverse_mass_factor_threads_;
            }

            template <class T> static auto& automatic_inverse_mass_matrix_threads_(Batch<T>& b)
            {
                return b.automatic_inverse_mass_matrix_threads_;
            }

            template <class T>
            static const auto& automatic_inverse_mass_matrix_threads_(const Batch<T>& b)
            {
                return b.automatic_inverse_mass_matrix_threads_;
            }

            template <class T> static auto& automatic_inverse_mass_matvec_threads_(Batch<T>& b)
            {
                return b.automatic_inverse_mass_matvec_threads_;
            }

            template <class T>
            static const auto& automatic_inverse_mass_matvec_threads_(const Batch<T>& b)
            {
                return b.automatic_inverse_mass_matvec_threads_;
            }

            template <class T> static auto& automatic_inverse_mass_matvec_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_inverse_mass_matvec_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_inverse_mass_matvec_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_inverse_mass_matvec_vjp_threads_;
            }

            template <class T> static auto& automatic_jacobian_threads_(Batch<T>& b)
            {
                return b.automatic_jacobian_threads_;
            }

            template <class T> static const auto& automatic_jacobian_threads_(const Batch<T>& b)
            {
                return b.automatic_jacobian_threads_;
            }

            template <class T> static auto& automatic_jacobian_time_derivative_threads_(Batch<T>& b)
            {
                return b.automatic_jacobian_time_derivative_threads_;
            }

            template <class T>
            static const auto& automatic_jacobian_time_derivative_threads_(const Batch<T>& b)
            {
                return b.automatic_jacobian_time_derivative_threads_;
            }

            template <class T> static auto& automatic_joint_jacobian_rates_threads_(Batch<T>& b)
            {
                return b.automatic_joint_jacobian_rates_threads_;
            }

            template <class T>
            static const auto& automatic_joint_jacobian_rates_threads_(const Batch<T>& b)
            {
                return b.automatic_joint_jacobian_rates_threads_;
            }

            template <class T> static auto& automatic_kinetic_energy_threads_(Batch<T>& b)
            {
                return b.automatic_kinetic_energy_threads_;
            }

            template <class T>
            static const auto& automatic_kinetic_energy_threads_(const Batch<T>& b)
            {
                return b.automatic_kinetic_energy_threads_;
            }

            template <class T> static auto& automatic_mass_matvec_threads_(Batch<T>& b)
            {
                return b.automatic_mass_matvec_threads_;
            }

            template <class T> static const auto& automatic_mass_matvec_threads_(const Batch<T>& b)
            {
                return b.automatic_mass_matvec_threads_;
            }

            template <class T> static auto& automatic_mass_matvec_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_mass_matvec_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_mass_matvec_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_mass_matvec_vjp_threads_;
            }

            template <class T> static auto& automatic_nonlinear_effects_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_nonlinear_effects_jvp_threads_;
            }

            template <class T>
            static const auto& automatic_nonlinear_effects_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_nonlinear_effects_jvp_threads_;
            }

            template <class T> static auto& automatic_nonlinear_effects_threads_(Batch<T>& b)
            {
                return b.automatic_nonlinear_effects_threads_;
            }

            template <class T>
            static const auto& automatic_nonlinear_effects_threads_(const Batch<T>& b)
            {
                return b.automatic_nonlinear_effects_threads_;
            }

            template <class T> static auto& automatic_nonlinear_effects_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_nonlinear_effects_vjp_threads_;
            }

            template <class T>
            static const auto& automatic_nonlinear_effects_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_nonlinear_effects_vjp_threads_;
            }

            template <class T> static auto& automatic_potential_energy_threads_(Batch<T>& b)
            {
                return b.automatic_potential_energy_threads_;
            }

            template <class T>
            static const auto& automatic_potential_energy_threads_(const Batch<T>& b)
            {
                return b.automatic_potential_energy_threads_;
            }

            template <class T> static auto& automatic_rnea_derivatives_at_rest_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_derivatives_at_rest_threads_;
            }

            template <class T>
            static const auto& automatic_rnea_derivatives_at_rest_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_derivatives_at_rest_threads_;
            }

            template <class T> static auto& automatic_rnea_derivatives_mass_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_derivatives_mass_threads_;
            }

            template <class T>
            static const auto& automatic_rnea_derivatives_mass_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_derivatives_mass_threads_;
            }

            template <class T> static auto& automatic_rnea_derivatives_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_derivatives_threads_;
            }

            template <class T>
            static const auto& automatic_rnea_derivatives_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_derivatives_threads_;
            }

            template <class T> static auto& automatic_rnea_jvp_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_jvp_threads_;
            }

            template <class T> static const auto& automatic_rnea_jvp_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_jvp_threads_;
            }

            template <class T> static auto& automatic_rnea_state_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_state_threads_;
            }

            template <class T> static const auto& automatic_rnea_state_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_state_threads_;
            }

            template <class T> static auto& automatic_rnea_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_threads_;
            }

            template <class T> static const auto& automatic_rnea_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_threads_;
            }

            template <class T> static auto& automatic_rnea_vjp_threads_(Batch<T>& b)
            {
                return b.automatic_rnea_vjp_threads_;
            }

            template <class T> static const auto& automatic_rnea_vjp_threads_(const Batch<T>& b)
            {
                return b.automatic_rnea_vjp_threads_;
            }

            template <class T> static auto& automatic_step_threads_(Batch<T>& b)
            {
                return b.automatic_step_threads_;
            }

            template <class T> static const auto& automatic_step_threads_(const Batch<T>& b)
            {
                return b.automatic_step_threads_;
            }

            template <class T> static auto& automatic_target_jacobian_threads_(Batch<T>& b)
            {
                return b.automatic_target_jacobian_threads_;
            }

            template <class T>
            static const auto& automatic_target_jacobian_threads_(const Batch<T>& b)
            {
                return b.automatic_target_jacobian_threads_;
            }

            template <class T>
            static auto& automatic_update_frame_accelerations_threads_(Batch<T>& b)
            {
                return b.automatic_update_frame_accelerations_threads_;
            }

            template <class T>
            static const auto& automatic_update_frame_accelerations_threads_(const Batch<T>& b)
            {
                return b.automatic_update_frame_accelerations_threads_;
            }

            template <class T> static auto& automatic_update_frame_velocities_threads_(Batch<T>& b)
            {
                return b.automatic_update_frame_velocities_threads_;
            }

            template <class T>
            static const auto& automatic_update_frame_velocities_threads_(const Batch<T>& b)
            {
                return b.automatic_update_frame_velocities_threads_;
            }

            template <class T> static auto& automatic_update_frames_threads_(Batch<T>& b)
            {
                return b.automatic_update_frames_threads_;
            }

            template <class T>
            static const auto& automatic_update_frames_threads_(const Batch<T>& b)
            {
                return b.automatic_update_frames_threads_;
            }

            template <class T> static auto& automatic_velocity_derivatives_threads_(Batch<T>& b)
            {
                return b.automatic_velocity_derivatives_threads_;
            }

            template <class T>
            static const auto& automatic_velocity_derivatives_threads_(const Batch<T>& b)
            {
                return b.automatic_velocity_derivatives_threads_;
            }

            template <class T> static auto& block_scratch_aba_factor_robots_(Batch<T>& b)
            {
                return b.block_scratch_aba_factor_robots_;
            }

            template <class T>
            static const auto& block_scratch_aba_factor_robots_(const Batch<T>& b)
            {
                return b.block_scratch_aba_factor_robots_;
            }

            template <class T> static auto& block_scratch_aba_jvp_robots_(Batch<T>& b)
            {
                return b.block_scratch_aba_jvp_robots_;
            }

            template <class T> static const auto& block_scratch_aba_jvp_robots_(const Batch<T>& b)
            {
                return b.block_scratch_aba_jvp_robots_;
            }

            template <class T> static auto& block_scratch_aba_robots_(Batch<T>& b)
            {
                return b.block_scratch_aba_robots_;
            }

            template <class T> static const auto& block_scratch_aba_robots_(const Batch<T>& b)
            {
                return b.block_scratch_aba_robots_;
            }

            template <class T> static auto& block_scratch_aba_vjp_robots_(Batch<T>& b)
            {
                return b.block_scratch_aba_vjp_robots_;
            }

            template <class T> static const auto& block_scratch_aba_vjp_robots_(const Batch<T>& b)
            {
                return b.block_scratch_aba_vjp_robots_;
            }

            template <class T> static auto& body_accelerations_valid_(Batch<T>& b)
            {
                return b.body_accelerations_valid_;
            }

            template <class T> static const auto& body_accelerations_valid_(const Batch<T>& b)
            {
                return b.body_accelerations_valid_;
            }

            template <class T> static auto& body_velocities_valid_(Batch<T>& b)
            {
                return b.body_velocities_valid_;
            }

            template <class T> static const auto& body_velocities_valid_(const Batch<T>& b)
            {
                return b.body_velocities_valid_;
            }

            template <class T> static auto& com_(Batch<T>& b) { return b.com_; }

            template <class T> static const auto& com_(const Batch<T>& b) { return b.com_; }

            template <class T> static auto& com_acceleration_(Batch<T>& b)
            {
                return b.com_acceleration_;
            }

            template <class T> static const auto& com_acceleration_(const Batch<T>& b)
            {
                return b.com_acceleration_;
            }

            template <class T> static auto& com_acceleration_valid_(Batch<T>& b)
            {
                return b.com_acceleration_valid_;
            }

            template <class T> static const auto& com_acceleration_valid_(const Batch<T>& b)
            {
                return b.com_acceleration_valid_;
            }

            template <class T> static auto& com_jacobian_(Batch<T>& b) { return b.com_jacobian_; }

            template <class T> static const auto& com_jacobian_(const Batch<T>& b)
            {
                return b.com_jacobian_;
            }

            template <class T> static auto& com_jacobian_derivative_(Batch<T>& b)
            {
                return b.com_jacobian_derivative_;
            }

            template <class T> static const auto& com_jacobian_derivative_(const Batch<T>& b)
            {
                return b.com_jacobian_derivative_;
            }

            template <class T> static auto& com_jacobian_derivative_valid_(Batch<T>& b)
            {
                return b.com_jacobian_derivative_valid_;
            }

            template <class T> static const auto& com_jacobian_derivative_valid_(const Batch<T>& b)
            {
                return b.com_jacobian_derivative_valid_;
            }

            template <class T> static auto& com_jacobian_valid_(Batch<T>& b)
            {
                return b.com_jacobian_valid_;
            }

            template <class T> static const auto& com_jacobian_valid_(const Batch<T>& b)
            {
                return b.com_jacobian_valid_;
            }

            template <class T> static auto& com_valid_(Batch<T>& b) { return b.com_valid_; }

            template <class T> static const auto& com_valid_(const Batch<T>& b)
            {
                return b.com_valid_;
            }

            template <class T> static auto& com_velocity_(Batch<T>& b) { return b.com_velocity_; }

            template <class T> static const auto& com_velocity_(const Batch<T>& b)
            {
                return b.com_velocity_;
            }

            template <class T> static auto& com_velocity_valid_(Batch<T>& b)
            {
                return b.com_velocity_valid_;
            }

            template <class T> static const auto& com_velocity_valid_(const Batch<T>& b)
            {
                return b.com_velocity_valid_;
            }

            template <class T> static auto& compute_capability_(Batch<T>& b)
            {
                return b.compute_capability_;
            }

            template <class T> static const auto& compute_capability_(const Batch<T>& b)
            {
                return b.compute_capability_;
            }

            template <class T> static auto& constraint_iterations_(Batch<T>& b)
            {
                return b.constraint_iterations_;
            }

            template <class T> static const auto& constraint_iterations_(const Batch<T>& b)
            {
                return b.constraint_iterations_;
            }

            template <class T> static auto& ddq_dq_(Batch<T>& b) { return b.ddq_dq_; }

            template <class T> static const auto& ddq_dq_(const Batch<T>& b) { return b.ddq_dq_; }

            template <class T> static auto& ddq_dv_(Batch<T>& b) { return b.ddq_dv_; }

            template <class T> static const auto& ddq_dv_(const Batch<T>& b) { return b.ddq_dv_; }

            template <class T> static auto& dense_frames_(Batch<T>& b) { return b.dense_frames_; }

            template <class T> static const auto& dense_frames_(const Batch<T>& b)
            {
                return b.dense_frames_;
            }

            template <class T> static auto& dtau_dq_(Batch<T>& b) { return b.dtau_dq_; }

            template <class T> static const auto& dtau_dq_(const Batch<T>& b) { return b.dtau_dq_; }

            template <class T> static auto& dtau_dv_(Batch<T>& b) { return b.dtau_dv_; }

            template <class T> static const auto& dtau_dv_(const Batch<T>& b) { return b.dtau_dv_; }

            template <class T> static auto& jacobian_derivative_(Batch<T>& b)
            {
                return b.jacobian_derivative_;
            }

            template <class T> static const auto& jacobian_derivative_(const Batch<T>& b)
            {
                return b.jacobian_derivative_;
            }

            template <class T> static auto& jacobian_derivative_valid_(Batch<T>& b)
            {
                return b.jacobian_derivative_valid_;
            }

            template <class T> static const auto& jacobian_derivative_valid_(const Batch<T>& b)
            {
                return b.jacobian_derivative_valid_;
            }

            template <class T> static auto& jacobian_rates_valid_(Batch<T>& b)
            {
                return b.jacobian_rates_valid_;
            }

            template <class T> static const auto& jacobian_rates_valid_(const Batch<T>& b)
            {
                return b.jacobian_rates_valid_;
            }

            template <class T> static auto& minv_(Batch<T>& b) { return b.minv_; }

            template <class T> static const auto& minv_(const Batch<T>& b) { return b.minv_; }

            template <class T> static auto& minv_valid_(Batch<T>& b) { return b.minv_valid_; }

            template <class T> static const auto& minv_valid_(const Batch<T>& b)
            {
                return b.minv_valid_;
            }

            template <class T> static auto& rnea_derivatives_valid_(Batch<T>& b)
            {
                return b.rnea_derivatives_valid_;
            }

            template <class T> static const auto& rnea_derivatives_valid_(const Batch<T>& b)
            {
                return b.rnea_derivatives_valid_;
            }

            template <class T, class... Args>
            static decltype(auto) ensure_center_of_mass_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_center_of_mass_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_center_of_mass_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_center_of_mass_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_dense_derivative_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_dense_derivative_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_dense_derivative_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_dense_derivative_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jacobian_derivative_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_jacobian_derivative_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jacobian_derivative_storage(
                const Batch<T>& b, Args&&... args)
            {
                return b.ensure_jacobian_derivative_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jacobian_rate_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_jacobian_rate_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jacobian_rate_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_jacobian_rate_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jvp_scratch_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_jvp_scratch_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jvp_scratch_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_jvp_scratch_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_matrix_stage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_matrix_stage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_matrix_stage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_matrix_stage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_mimic_cluster_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_mimic_cluster_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_mimic_cluster_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_mimic_cluster_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_vjp_scratch_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_vjp_scratch_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_vjp_scratch_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_vjp_scratch_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_world_transform_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_world_transform_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_world_transform_storage(const Batch<T>& b, Args&&... args)
            {
                return b.ensure_world_transform_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) external_force_tangent_device(Batch<T>& b, Args&&... args)
            {
                return b.external_force_tangent_device(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) external_force_tangent_device(const Batch<T>& b, Args&&... args)
            {
                return b.external_force_tangent_device(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) external_forces_device(Batch<T>& b, Args&&... args)
            {
                return b.external_forces_device(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) external_forces_device(const Batch<T>& b, Args&&... args)
            {
                return b.external_forces_device(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_aba_derivatives(Batch<T>& b, Args&&... args)
            {
                return b.mark_aba_derivatives(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_aba_derivatives(const Batch<T>& b, Args&&... args)
            {
                return b.mark_aba_derivatives(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_body_accelerations(Batch<T>& b, Args&&... args)
            {
                return b.mark_body_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_body_accelerations(const Batch<T>& b, Args&&... args)
            {
                return b.mark_body_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_body_poses(Batch<T>& b, Args&&... args)
            {
                return b.mark_body_poses(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_body_poses(const Batch<T>& b, Args&&... args)
            {
                return b.mark_body_poses(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_body_velocities(Batch<T>& b, Args&&... args)
            {
                return b.mark_body_velocities(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_body_velocities(const Batch<T>& b, Args&&... args)
            {
                return b.mark_body_velocities(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_acceleration_target(Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_acceleration_target(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_acceleration_target(const Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_acceleration_target(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_accelerations(Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_accelerations(const Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_poses(Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_poses(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_poses(const Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_poses(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_velocities(Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_velocities(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_velocities(const Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_velocities(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_velocity_target(Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_velocity_target(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_frame_velocity_target(const Batch<T>& b, Args&&... args)
            {
                return b.mark_frame_velocity_target(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_generalized_accelerations(Batch<T>& b, Args&&... args)
            {
                return b.mark_generalized_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_generalized_accelerations(const Batch<T>& b, Args&&... args)
            {
                return b.mark_generalized_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_inverse_mass_matrix(Batch<T>& b, Args&&... args)
            {
                return b.mark_inverse_mass_matrix(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_inverse_mass_matrix(const Batch<T>& b, Args&&... args)
            {
                return b.mark_inverse_mass_matrix(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_jacobian(Batch<T>& b, Args&&... args)
            {
                return b.mark_jacobian(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_jacobian(const Batch<T>& b, Args&&... args)
            {
                return b.mark_jacobian(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_jacobians(Batch<T>& b, Args&&... args)
            {
                return b.mark_jacobians(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_jacobians(const Batch<T>& b, Args&&... args)
            {
                return b.mark_jacobians(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_mass_matrix(Batch<T>& b, Args&&... args)
            {
                return b.mark_mass_matrix(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_mass_matrix(const Batch<T>& b, Args&&... args)
            {
                return b.mark_mass_matrix(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_rnea_derivatives(Batch<T>& b, Args&&... args)
            {
                return b.mark_rnea_derivatives(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) mark_rnea_derivatives(const Batch<T>& b, Args&&... args)
            {
                return b.mark_rnea_derivatives(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) require_body_accelerations(Batch<T>& b, Args&&... args)
            {
                return b.require_body_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) require_body_accelerations(const Batch<T>& b, Args&&... args)
            {
                return b.require_body_accelerations(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) require_body_poses(Batch<T>& b, Args&&... args)
            {
                return b.require_body_poses(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) require_body_poses(const Batch<T>& b, Args&&... args)
            {
                return b.require_body_poses(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) require_body_velocities(Batch<T>& b, Args&&... args)
            {
                return b.require_body_velocities(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) require_body_velocities(const Batch<T>& b, Args&&... args)
            {
                return b.require_body_velocities(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_derivative_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_derivative_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_frame_pose_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_frame_pose_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_inverse_mass_matvec_vjp_scratch_storage(
                Batch<T>& b, Args&&... args)
            {
                return b.ensure_inverse_mass_matvec_vjp_scratch_storage(
                    std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_jacobian_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_jacobian_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_mass_matrix_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_mass_matrix_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) ensure_minv_storage(Batch<T>& b, Args&&... args)
            {
                return b.ensure_minv_storage(std::forward<Args>(args)...);
            }

            template <class T, class... Args>
            static decltype(auto) invalidate_computed_state(Batch<T>& b, Args&&... args)
            {
                return b.invalidate_computed_state(std::forward<Args>(args)...);
            }
        };

    } // namespace detail

} // namespace articulus::cuda
