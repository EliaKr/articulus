#pragma once

// clang-format off
/**
 * @file frame_kinematics_derivatives.hpp
 * @brief CUDA dense derivatives of frame velocity, frame acceleration, and frame Jacobian time
 * derivative.
 *
 * Forwarding header providing 1-to-1 header parity with
 * `algorithm/frame_kinematics_derivatives.hpp`.
 */
// clang-format on

#include <articulus/algorithm/cuda/frame_kinematics_jvp.hpp>
#include <articulus/algorithm/cuda/jacobian_time_derivative.hpp>
