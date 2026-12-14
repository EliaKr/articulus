#pragma once

// clang-format off
/**
 * @file cuda.hpp
 * @brief Umbrella header for CUDA batch algorithms.
 *
 * CUDA algorithms are explicit template instantiations for the supported
 * scalar types and enqueue work on the stream passed to the batch operation.
 */
// clang-format on

#include <articulus/algorithm/cuda/aba.hpp>
#include <articulus/algorithm/cuda/aba_derivatives.hpp>
#include <articulus/algorithm/cuda/aba_jvp.hpp>
#include <articulus/algorithm/cuda/aba_vjp.hpp>
#include <articulus/algorithm/cuda/center_of_mass.hpp>
#include <articulus/algorithm/cuda/center_of_mass_jvp.hpp>
#include <articulus/algorithm/cuda/center_of_mass_vjp.hpp>
#include <articulus/algorithm/cuda/centroidal.hpp>
#include <articulus/algorithm/cuda/centroidal_derivatives.hpp>
#include <articulus/algorithm/cuda/centroidal_jvp.hpp>
#include <articulus/algorithm/cuda/centroidal_vjp.hpp>
#include <articulus/algorithm/cuda/configuration.hpp>
#include <articulus/algorithm/cuda/configuration_derivatives.hpp>
#include <articulus/algorithm/cuda/configuration_jvp.hpp>
#include <articulus/algorithm/cuda/configuration_vjp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/cuda/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/cuda/contacts.hpp>
#include <articulus/algorithm/cuda/contacts_jvp.hpp>
#include <articulus/algorithm/cuda/contacts_vjp.hpp>
#include <articulus/algorithm/cuda/coriolis.hpp>
#include <articulus/algorithm/cuda/coriolis_jvp.hpp>
#include <articulus/algorithm/cuda/coriolis_vjp.hpp>
#include <articulus/algorithm/cuda/crba.hpp>
#include <articulus/algorithm/cuda/energy.hpp>
#include <articulus/algorithm/cuda/energy_jvp.hpp>
#include <articulus/algorithm/cuda/energy_vjp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/cuda/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matrix.hpp>
#include <articulus/algorithm/cuda/inverse_mass_matvec.hpp>
#include <articulus/algorithm/cuda/jacobian.hpp>
#include <articulus/algorithm/cuda/jacobian_time_derivative.hpp>
#include <articulus/algorithm/cuda/kept_factors.hpp>
#include <articulus/algorithm/cuda/kinematics.hpp>
#include <articulus/algorithm/cuda/mass_matvec.hpp>
#include <articulus/algorithm/cuda/mass_matvec_vjp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/cuda/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/cuda/parameter_regressor.hpp>
#include <articulus/algorithm/cuda/rnea.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>
#include <articulus/algorithm/cuda/rnea_vjp.hpp>
#include <articulus/algorithm/cuda/step.hpp>
#include <articulus/algorithm/cuda/step_derivatives.hpp>
#include <articulus/algorithm/cuda/step_jvp.hpp>
#include <articulus/algorithm/cuda/step_vjp.hpp>
