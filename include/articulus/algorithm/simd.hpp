#pragma once

// clang-format off
/**
 * @file simd.hpp
 * @brief Umbrella header for CPU SIMD batch algorithms.
 *
 * Include the individual headers in `algorithm/simd/` for the operations
 * needed by an application, or include this header for the complete SIMD
 * algorithm surface.
 */
// clang-format on

// Kinematics & configuration
#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/simd/configuration.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/jacobian.hpp>
#include <articulus/algorithm/simd/jacobian_time_derivative.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>

// Dynamics
#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>
#include <articulus/algorithm/simd/coriolis.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/simd/inverse_mass_matrix.hpp>
#include <articulus/algorithm/simd/inverse_mass_matvec.hpp>
#include <articulus/algorithm/simd/mass_matvec.hpp>
#include <articulus/algorithm/simd/nonlinear_effects.hpp>
#include <articulus/algorithm/simd/rnea.hpp>

// Contacts & constrained dynamics
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/contacts.hpp>

// Dense derivatives
#include <articulus/algorithm/simd/aba_derivatives.hpp>
#include <articulus/algorithm/simd/centroidal_derivatives.hpp>
#include <articulus/algorithm/simd/configuration_derivatives.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_derivatives.hpp>
#include <articulus/algorithm/simd/frame_kinematics_derivatives.hpp>
#include <articulus/algorithm/simd/parameter_regressor.hpp>
#include <articulus/algorithm/simd/rnea_derivatives.hpp>

// JVPs (forward-mode differentiation)
#include <articulus/algorithm/simd/aba_jvp.hpp>
#include <articulus/algorithm/simd/center_of_mass_jvp.hpp>
#include <articulus/algorithm/simd/centroidal_jvp.hpp>
#include <articulus/algorithm/simd/configuration_jvp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_jvp.hpp>
#include <articulus/algorithm/simd/contacts_jvp.hpp>
#include <articulus/algorithm/simd/coriolis_jvp.hpp>
#include <articulus/algorithm/simd/energy_jvp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_jvp.hpp>
#include <articulus/algorithm/simd/rnea_jvp.hpp>

// VJPs (reverse-mode differentiation)
#include <articulus/algorithm/simd/aba_vjp.hpp>
#include <articulus/algorithm/simd/center_of_mass_vjp.hpp>
#include <articulus/algorithm/simd/centroidal_vjp.hpp>
#include <articulus/algorithm/simd/configuration_vjp.hpp>
#include <articulus/algorithm/simd/constrained_dynamics_vjp.hpp>
#include <articulus/algorithm/simd/contacts_vjp.hpp>
#include <articulus/algorithm/simd/coriolis_vjp.hpp>
#include <articulus/algorithm/simd/energy_vjp.hpp>
#include <articulus/algorithm/simd/frame_kinematics_vjp.hpp>
#include <articulus/algorithm/simd/mass_matvec_vjp.hpp>
#include <articulus/algorithm/simd/nonlinear_effects_vjp.hpp>
#include <articulus/algorithm/simd/rnea_vjp.hpp>

// Simulation steps
#include <articulus/algorithm/simd/step.hpp>
#include <articulus/algorithm/simd/step_derivatives.hpp>
#include <articulus/algorithm/simd/step_jvp.hpp>
#include <articulus/algorithm/simd/step_vjp.hpp>

// Kept factorizations for VJP reuse
#include <articulus/algorithm/simd/kept_factors.hpp>
