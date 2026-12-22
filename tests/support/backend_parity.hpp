#pragma once

// Unified entry point for per-family backend parity headers under tests/support/parity/:
//   - parity/center_of_mass.hpp       (ComForwardOracle, com_vjp_oracle, for_each_random_tree)
//   - parity/branching_tree_batch.hpp (BranchingTreeBatch)
//   - parity/assets.hpp               (AssetFixture, AssetKinematicsOutputs)
//   - parity/derivatives.hpp          (DerivativesOracle)
//   - parity/jvp_vjp.hpp              (JvpOracle, VjpOracle)
//
// Specialized parity headers also live in tests/support/:
//   - dynamics_product_parity.hpp, contact_parity.hpp, constrained_parity.hpp,
//     frame_kinematics_cases.hpp, per_robot_parameters.hpp.
//
// Individual test files should include the specific parity/<family>.hpp header they need to
// minimize rebuild fan-out.

#include "parity/center_of_mass.hpp"
