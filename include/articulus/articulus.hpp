#pragma once

// clang-format off
/**
 * @file articulus.hpp
 * @brief Umbrella header for the dependency-light Articulus core API.
 *
 * Include this header for scalar CPU model construction, fixed-size math,
 * manifold operations, spatial quantities, workspaces, and scalar
 * algorithms. URDF and MJCF loader declarations are included here as well (linking
 * `articulus::io` is still required when used); optional SIMD, CUDA, and
 * visualizer entry points have separate headers and build targets. See the
 * developer guide for their boundaries.
 */
// clang-format on

#include <articulus/algorithm/aba.hpp>
#include <articulus/algorithm/center_of_mass.hpp>
#include <articulus/algorithm/centroidal.hpp>
#include <articulus/algorithm/configuration.hpp>
#include <articulus/algorithm/constrained_dynamics.hpp>
#include <articulus/algorithm/contacts.hpp>
#include <articulus/algorithm/coriolis.hpp>
#include <articulus/algorithm/crba.hpp>
#include <articulus/algorithm/energy.hpp>
#include <articulus/algorithm/frame_kinematics.hpp>
#include <articulus/algorithm/inverse_mass_matrix.hpp>
#include <articulus/algorithm/inverse_mass_matvec.hpp>
#include <articulus/algorithm/jacobian.hpp>
#include <articulus/algorithm/jacobian_time_derivative.hpp>
#include <articulus/algorithm/joint_space_inertia.hpp>
#include <articulus/algorithm/kept_factors.hpp>
#include <articulus/algorithm/kinematics.hpp>
#include <articulus/algorithm/mass_matvec.hpp>
#include <articulus/algorithm/mimic.hpp>
#include <articulus/algorithm/nonlinear_effects.hpp>
#include <articulus/algorithm/parameter_derivatives.hpp>
#include <articulus/algorithm/parameter_regressor.hpp>
#include <articulus/algorithm/rnea.hpp>
#include <articulus/algorithm/step.hpp>
#include <articulus/algorithm/tangent_group.hpp>
#include <articulus/algorithm/workspace.hpp>
#include <articulus/batch/batch.hpp>
#include <articulus/io/mjcf.hpp>
#include <articulus/io/urdf.hpp>
#include <articulus/manifold/quaternion.hpp>
#include <articulus/manifold/se2.hpp>
#include <articulus/manifold/se3.hpp>
#include <articulus/manifold/so2.hpp>
#include <articulus/manifold/so3.hpp>
#include <articulus/math/constants.hpp>
#include <articulus/math/mat3.hpp>
#include <articulus/math/vec2.hpp>
#include <articulus/math/vec3.hpp>
#include <articulus/model/contacts.hpp>
#include <articulus/model/frame.hpp>
#include <articulus/model/joint.hpp>
#include <articulus/model/model.hpp>
#include <articulus/spatial/force.hpp>
#include <articulus/spatial/inertia.hpp>
#include <articulus/spatial/matrix6.hpp>
#include <articulus/spatial/motion.hpp>
#include <articulus/spatial/reference.hpp>
#include <articulus/spatial/transform.hpp>
