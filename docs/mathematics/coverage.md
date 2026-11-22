# Derivation coverage

This is a map of the mathematical reference. The separate [API coverage table](../differentiation/coverage.md)
records which operators are exposed on each backend. A mathematical derivative described here does not
by itself imply an additional public API or support for differentiating an operator repeatedly.

Every derivative uses the [stated tangent and frame conventions](conventions.md).
The [products chapter](derivative-products.md) explains dense derivatives, JVPs, VJPs, complexity,
and the independent checks used to verify them.

| Family | Primal derivation | Differential, JVP, and VJP | Verification in the repository |
|---|---|---|---|
| Lie-group primitives and pose decoders | [Manifolds](manifolds.md) | [Geometric operations](differentiating.md) | `tests/core/lie_tests.cpp`, `python/tests/test_torch_se3.py`, `python/tests/test_torch_so3_se2.py` |
| Configuration integration, difference, interpolation | [Manifolds](manifolds.md) | [Configuration derivatives](configuration-derivatives.md) | `tests/core/configuration_tests.cpp`, `python/tests/test_configuration_derivatives.py` |
| Body and frame poses, velocities, accelerations | [Kinematics](kinematics.md) | [Kinematic derivatives](kinematics-derivatives.md) | `tests/core/frame_kinematics_tests.cpp`, `python/tests/test_torch_kinematics.py` |
| Body/frame Jacobians and their time derivatives | [Jacobians](jacobians.md), [time derivatives](center-of-mass.md) | [Kinematic derivatives](kinematics-derivatives.md) | `tests/core/jacobian_tests.cpp`, `tests/pinocchio/kinematics_tests.cpp` |
| Center of mass and COM Jacobian | [Center of mass](center-of-mass.md) | [Kinematic derivatives](kinematics-derivatives.md) | `tests/core/center_of_mass_tests.cpp`, `tests/pinocchio/center_of_mass_tests.cpp` |
| Inverse dynamics | [RNEA](rnea.md) | [Dense derivatives](rnea-derivatives.md), [JVP](jvp.md#sec:rnea-jvp), [VJP](vjp.md#sec:rnea-vjp) | `tests/core/derivatives_tests.cpp`, `tests/core/jvp_tests.cpp`, `tests/core/vjp_tests.cpp` |
| Forward dynamics | [ABA](aba.md) | [Dense derivatives](aba-derivatives.md), [JVP](jvp.md#sec:aba-jvp), [VJP](vjp.md#sec:aba-vjp) | `tests/core/derivatives_tests.cpp`, `tests/core/jvp_tests.cpp`, `tests/core/vjp_tests.cpp` |
| Mass matrix, inverse, and their vector products | [CRBA](crba.md), [inverse mass matrix](inverse-mass-matrix.md) | [Product derivatives](mass-matrix-products.md); dense matrix derivative APIs are not exposed | `tests/support/dynamics_product_checks.hpp`, `tests/core/vjp_tests.cpp` |
| Armature, damping, smooth friction | [Joint dynamics](joint-dynamics.md) | [Diagonal slopes](joint-dynamics.md), [JVP](jvp.md), [VJP](vjp.md) | `tests/core/joint_dynamics_tests.cpp` |
| Gravity, nonlinear effects, energies | [Nonlinear effects and energies](nonlinear-effects.md) | [Quantity derivatives](quantity-derivatives.md), [RNEA products](jvp.md) | `tests/core/coriolis_tests.cpp`, `tests/core/energy_tests.cpp` |
| Coriolis matrix and products | [Nonlinear effects](nonlinear-effects.md) | [Quantity derivatives](quantity-derivatives.md) | `tests/core/coriolis_tests.cpp`, `tests/simd/coriolis_centroidal_tests.cpp` |
| Centroidal momentum, maps, and time variation | [Centroidal dynamics](centroidal.md) | [Quantity derivatives](quantity-derivatives.md) | `tests/core/centroidal_tests.cpp`, `python/tests/test_torch_centroidal.py` |
| Body wrenches and applied contact forces | [Contacts](contacts.md) | [Wrench signs and products](jvp.md), [contact and constraint derivatives](constrained-derivatives.md) | `tests/core/contacts_tests.cpp`, `python/tests/test_torch_external_forces.py`, `python/tests/test_torch_contacts.py` |
| Constrained dynamics and impulses | [Constrained dynamics](constrained-dynamics.md) | [Residual differentiation, transposed solves, rank assumptions](constrained-derivatives.md) | `tests/core/constrained_dynamics_tests.cpp`, `python/tests/test_torch_constrained.py` |
| Mimic joints | [Reduced coordinates](mimic-definition.md), [clustered ABA](mimic-aba.md) | [Reduced derivatives](mimic-derivatives.md) | `tests/core/mimic_tests.cpp`, `python/tests/test_torch_mimic.py` |
| Simulation steps and complete learning pipelines | [Simulation and learning](simulation-and-learning.md) | [Step products, rollout adjoints, policy chain rule](simulation-and-learning.md) | `tests/simd/step_tests.cpp`, `python/tests/test_torch_step.py`; rollout examples and problem benchmarks |

The cited files contain the checks; this table is not a record that every backend or hardware
configuration has been executed in a particular documentation build. The SIMD and CUDA families
provide additional backend comparisons under `tests/simd/` and `tests/cuda/`.

## Boundaries of the derivative contract

- Robot parameters, including masses, inertias, gravity, and randomized per-robot values, are fixed
  during the state/control derivatives. Their values affect the derivatives but do not receive gradients.
- Direct differentiation of the dense CRBA output, the dense inverse mass matrix, and the Delassus
  matrix is not exposed. The mass-product chapter derives the supported product route.
- First derivatives of a Jacobian or a time-varying map are covered where implemented. General
  second-order autodiff through the derivative operators is not supported.
- Constraint derivatives describe the converged residual equation for the supplied constraints and
  the stated rank conditions. Contact-set changes and collision-event times need additional analysis.
- Time-step products hold the supplied time step fixed. Rollout adjoints also require the original
  trajectory or its consistent recomputation.

## How the reference is extended

The RNEA/ABA product chapters give the full assignment-by-assignment derivation. Each family should
use the same standard: assumptions and spaces, primal recursion, local differentials, tangent sweep,
adjoint pairing and accumulation, cost and reuse, then a worked example and independent checks.
The kinematic and quantity-derivative chapters also collect families of related operators; follow their
links to the primal definitions when reconstructing an individual operator.
