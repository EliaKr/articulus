#pragma once

// clang-format off
/**
 * @file step_vjp.hpp
 * @brief CPU SIMD reverse-mode (VJP) entry points for `step` and `constrained_step`.
 *
 * Forwarding header providing 1-to-1 header parity with `algorithm/step_vjp.hpp`;
 * the implementations live in `algorithm/simd/step.hpp`.
 */
// clang-format on

#include <articulus/algorithm/simd/step.hpp>
