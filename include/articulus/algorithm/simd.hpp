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

#include <articulus/algorithm/simd/aba.hpp>
#include <articulus/algorithm/simd/center_of_mass.hpp>
#include <articulus/algorithm/simd/centroidal.hpp>
#include <articulus/algorithm/simd/configuration.hpp>
#include <articulus/algorithm/simd/constrained_dynamics.hpp>
#include <articulus/algorithm/simd/contacts.hpp>
#include <articulus/algorithm/simd/coriolis.hpp>
#include <articulus/algorithm/simd/crba.hpp>
#include <articulus/algorithm/simd/energy.hpp>
#include <articulus/algorithm/simd/frame_kinematics.hpp>
#include <articulus/algorithm/simd/jacobian.hpp>
#include <articulus/algorithm/simd/jacobian_time_derivative.hpp>
#include <articulus/algorithm/simd/kinematics.hpp>
#include <articulus/algorithm/simd/nonlinear_effects.hpp>
#include <articulus/algorithm/simd/rnea.hpp>
