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
#include <articulus/algorithm/cuda/configuration.hpp>
#include <articulus/algorithm/cuda/crba.hpp>
#include <articulus/algorithm/cuda/crba_derivatives.hpp>
#include <articulus/algorithm/cuda/crba_jvp.hpp>
#include <articulus/algorithm/cuda/crba_mvp.hpp>
#include <articulus/algorithm/cuda/crba_vjp.hpp>
#include <articulus/algorithm/cuda/jacobian.hpp>
#include <articulus/algorithm/cuda/jacobian_time_derivative.hpp>
#include <articulus/algorithm/cuda/kinematics.hpp>
#include <articulus/algorithm/cuda/rnea.hpp>
#include <articulus/algorithm/cuda/rnea_derivatives.hpp>
#include <articulus/algorithm/cuda/rnea_jvp.hpp>
#include <articulus/algorithm/cuda/rnea_vjp.hpp>
