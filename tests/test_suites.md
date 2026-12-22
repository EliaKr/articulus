# Test suite reference

This document describes what each test family checks. Each backend builds one executable, and
CMake registers one CTest test per family (`<executable>.<family>`, labelled with the backend and
the family); see [`README.md`](README.md). Within a family every case is reported separately,
usually once per `float`/`double` or SIMD-width variant. The exact, current case list comes from
the executables themselves:

```text
articulus_core_tests --list
articulus_simd_tests --list kinematics
```

Each test function starts with a comment stating what it checks; this document stays at the level
of families so it does not go stale with every test. Shared models, fixtures, and cross-backend
parity oracles live in [`support/`](support) (notably [`support/parity/`](support/parity)).

## Cross-backend parity matrix

The comparison tests use the scalar CPU implementation as the numerical
reference for SIMD and CUDA. Pinocchio comparisons use matching scalar models
and explicitly remap its linear-then-angular spatial/Jacobian layout to
Articulus' angular-then-linear layout.

| Algorithm family | Scalar CPU | SIMD vs scalar | CUDA vs scalar | Pinocchio vs scalar |
| --- | --- | --- | --- | --- |
| `zero`, `neutral`, `random_configuration`, `is_configuration_valid` | Full values, validity, bounds | Values where deterministic; validity/bounds for random values | Values where deterministic; validity/bounds for random values | Validity/geometry semantics; random samples are not expected to match |
| `integrate`, `interpolate`, `difference`, `distance` | Full mixed-manifold coverage | Full batch parity | Full batch parity | Full scalar-chain and Go2 parity |
| Body/frame FK and frame updates | Bodies, frames, split and combined paths | Full body/frame parity | Full body/frame parity | Body and representative frame parity |
| Body/frame velocities and accelerations | Local/world-aligned/world and split/combined paths | Full body/frame parity | Full body/frame parity | Full body/frame parity on the randomized chain |
| Body/frame Jacobians | Local/world-aligned/world, angular-then-linear layout | Full body/frame parity | Full body/frame parity | Full body/frame parity on the randomized chain |
| Body/frame Jacobian time derivatives | Finite differences, $Ja+\dot Jv$ versus spatial acceleration, three conventions, random trees with mimic joints and a floating base | Full body/frame parity | Full body/frame parity | Full body/frame parity on the random chain, Go2 and the URDF assets (free-flyer base, mimic joints through the expanded model) |
| `total_mass`, `center_of_mass` (position, velocity, acceleration), COM Jacobian and its derivative | Brute force, finite differences, hand-checked chain, random trees with mimic joints and a floating base | Full batch parity | Full batch parity | Full parity on the random chain, Go2 and the URDF assets (merged fixed joints) |
| `nonlinear_effects`, `coriolis_matrix`, centroidal momentum, time variation, map and its time variation, their products, JVPs and VJPs, and the dense JVPs and VJPs of `C`, `A_G` and `dA_G` | Identities (`C v + g`, skew `dM/dt - 2C`, `A_G v = h`, `dh = A_G a + dA_G v`), body sums, finite differences and adjoints, the dense derivatives against the products column by column and against differences, their building blocks (rigid-rotation tangent and its dual, `B(v, I)` and its cotangent) on their own, mimic joints, floating base, massive root, joint dynamics | Full batch parity, both layouts | Full batch parity, both layouts | Every function Pinocchio has, on the random chain, Go2, spherical and free joints, and an expanded mimic model |
| `generalized_gravity` with its JVP and VJP, `potential_energy`, `kinetic_energy` and their gradients | `g` against RNEA and the nonlinear effects at rest, `V = -M g . c`, `T = 1/2 v^T M v`, `dT/dv = M v`, finite differences on the manifold and adjoints, mimic joints, floating base, massive root, tilted gravity, joint dynamics | Full batch parity, both layouts | Full batch parity, both layouts | `g`, `dg/dq`, `V` and `T` on the random chain, Go2, spherical and free joints, and an expanded mimic model |
| RNEA and ABA | External-force and edge-case coverage | Full batch parity | Full batch parity | Full scalar-chain and Go2 parity, including external forces on Go2 |

The matrix intentionally does not require identical random-number streams: each
backend may use a different generator and execution order. Random outputs are
instead checked for manifold validity, principal-angle conventions, and bounds.

## Scalar CPU (`articulus_core_tests`, [`core/`](core))

The scalar backend is the numerical reference for every other backend, so its checks rely on
independent oracles: hand-worked values, finite differences, algebraic identities, and
equivalence between algorithms.

| Family | What it checks |
| --- | --- |
| `math` | Type-dependent constants and thresholds; vector, matrix and spatial algebra (cross products, SO(3)/SE(3) exp/log, pose action, force transforms, motion/force duality); the symmetric articulated-inertia kernels against the general formulas. |
| `lie` | SO(2)/SO(3)/quaternion and SE(2)/SE(3) manifold edges and branch cuts; small-angle and small-rotation accuracy in `float` and `double`; quaternion exponential accuracy; the SE(3) integration convention; `integrate` against a `long double` reference; SE(3) `float` logarithm edges. |
| `model` | Batch-state layout and neutral initialisation; the static joint collection, its dimensions, poses and motion subspaces; casting; SO(3)/SE(3) joint layouts and joint manifold properties; free-floating base construction; construction errors, body/frame lookup, and FK through a fixed body. |
| `configuration` | `neutral` and `zero` (including one-sided limits); random configurations (validity, limits, principal angles) with integrate/difference/distance/interpolate round trips; invalid quaternions, invalid sampling ranges, and the empty model. |
| `kinematics` | Frames, body/frame FK and the split and combined velocity and acceleration paths in Local and LocalWorldAligned; the `World` convention; outputs against the workspace; the exact-axis specialisation against a tilted general path. |
| `frame_kinematics` | Dedicated multi-frame kinematics, velocity, acceleration, dense derivative, JVP, and VJP checks across all reference frames. |
| `jacobian` | Body, joint and frame Jacobians and their ordering; finite-difference Jacobians on a random chain; $Jv$ against body/frame velocities; Jacobian time derivatives on random trees (fixed/floating base, mimic joints) against finite differences, the cached-state overload and $Ja+\dot Jv$, including the joint-rate cache. |
| `center_of_mass` | Total mass, COM, its velocity, acceleration, Jacobian and Jacobian derivative on a hand-checked chain and on random trees, against brute force and finite differences. |
| `energy` | Generalized gravity, potential and kinetic energy, and their analytical JVPs/VJPs against finite differences and RNEA/mass-matrix identities. |
| `joint_dynamics` | Armature, damping, and friction across RNEA, ABA, CRBA, inverse mass matrix, nonlinear effects, and their derivatives/JVPs/VJPs. |
| `coriolis` | `nonlinear_effects` against RNEA at `a = 0` (with external forces and joint dynamics); `C v + g`; `dM/dt - 2C` skew-symmetric against differences of the mass matrix; products against the dense matrix; every JVP against central differences and every VJP as its adjoint. |
| `centroidal` | Momentum against the body sum, `A_G v`, `dh = A_G a + dA_G v`, the linear rate against `m a_com` and the free root's wrench against `m (a_com - g)`; the composite inertia against the bodies; `dA_G` against differences of `A_G`; every JVP against central differences and every VJP as its adjoint; a massive root changes nothing. |
| `rnea` | A one-link analytical case with external forces; the static torque as the gravity gradient of the potential energy, and the symmetric mass matrix RNEA applies. |
| `aba` | ABA inverts RNEA (with external forces, and on an empty model); small but valid inertias, light links, singular collinear joints, subtree-local tolerances; failure policy (poisoned outputs, `inverse_mass_matrix`/`aba_derivatives` failures). |
| `crba` | CRBA against RNEA columns and symmetry, the empty model, a branching tree, and a 20-body chain. |
| `contacts` | Point and wrench contact sets, contact Jacobians, Delassus matrix, and contact-force RNEA/ABA/derivatives/JVPs/VJPs. |
| `constrained_dynamics` | Recursive proximal and direct constrained ABA, Baumgarte stabilization, impulse dynamics, and their dense derivatives, JVPs, and VJPs. |
| `derivatives` | `rnea_derivatives` (chain, branching tree with a dirtied workspace and stale outputs, Euler homogeneity, external forces), `inverse_mass_matrix`, `aba_derivatives`, and `step_derivatives` / `constrained_step_derivatives` against finite differences and exact identities. |
| `jvp` | `rnea_jvp`, `mass_matvec`, `aba_jvp` and `inverse_mass_matvec` against the dense analytical Jacobians, finite differences and exact identities, with and without mimic joints. |
| `vjp` | `rnea_vjp`, `aba_vjp`, `mass_matvec_vjp`, `inverse_mass_matvec_vjp`, `step_vjp`, `constrained_step_vjp`, and public `kept_factors.hpp` wrappers against the dense Jacobians and the adjoint dot-product identity with the forward-mode JVPs. |
| `parameter_derivatives` | Analytical parameter JVPs/VJPs (`rnea`, `aba`, `constrained_aba`, `impulse_dynamics`, `step`, `constrained_step`), dense RNEA parameter regressors (`joint_torque_regressor`, `rnea_gravity_jacobian`, `rnea_joint_dynamics_jacobian`), and Log-Cholesky conversions and derivatives against finite differences. |
| `mimic` | Mimic-joint semantics: no public coordinates and resolved chains; kinematics, RNEA ($G^T\mathrm{RNEA}_{\mathrm{full}}$), Jacobians ($J_{\mathrm{full}}G$), ABA and $M^{-1}$ against the reduced dynamics of the independent-joint model; complex clusters and random trees through CRBA, the derivatives and the JVPs; casting keeps the mimic table. |
| `all_joints` | End-to-end coverage across all joint types (revolute, prismatic, screw, cylindrical, planar, translation3, spherical/SO(3), free/SE(3)), including manifold central finite-difference checks for kinematics and dynamics derivatives. |
| `physics` | Standalone physical laws and analytical invariants: simple-pendulum and double-pendulum energy conservation, free-body momentum and angular-momentum conservation, Euler's equations for torque-free asymmetric rigid bodies (Dzhanibekov/intermediate-axis), contact impulse momentum transfer and kinetic-energy bounds, Baumgarte drift damping, and exact Lagrange-multiplier consistency. |
| `degenerate_models` | Empty (0-body), single-fixed-body, zero-DoF, and massless-body models across kinematics, centroidal, CRBA, RNEA, ABA, and step routines. |
| `allocation` | No algorithm call allocates, in `float` and `double`, covering kinematics, frame kinematics, COM, energy, Coriolis, centroidal, RNEA, ABA, CRBA, inverse mass matrix, mass-matrix products, contacts, constrained dynamics, step, derivatives, JVPs/VJPs, and parameter derivatives, with and without mimic joints. |
| `error` | Null and non-finite inputs, diagnostic message checks (`expect_throws_with`), workspace/state ownership and indices, predicates and model metadata, center-of-mass and derivative argument checks, and input-validation policies (`dt >= 0`, `e in [0, 1]`, finite state buffers, quaternion normalization), with runtime validation on. |

## SIMD batch backend (`articulus_simd_tests`, [`simd/`](simd))

Every family compares the batched results with the scalar backend lane by lane, at the native
width and, where useful, at width 1. Each algorithm family also runs on the mimic model of
[`support/simd_mimic_model.hpp`](support/simd_mimic_model.hpp) (`mimic<...>` cases: one and two
threads, fixed and floating base).

| Family | What it checks |
| --- | --- |
| `pack` | Packed arithmetic, the lane test behind ABA's validity check, and packed transcendental functions. |
| `configuration` | Batched integrate and interpolate (up to the quaternion sign), difference and distance, zero and neutral, and random configurations with validity, including branch-cut lanes; packed quaternion exponential and small-rotation accuracy; integration against a reference; the random sequence against the scalar sampler. |
| `kinematics` | Body/frame FK; velocities and accelerations through the workspace API and the `Batch` facade (combined, split, single target frame, Local and LocalWorldAligned); the `World` convention; screw, cylindrical and translation joints; the exact-axis specialisation. |
| `frame_kinematics` | Dedicated multi-frame kinematics, velocity, acceleration, dense derivative, JVP, and VJP checks across all reference frames against scalar. |
| `jacobian` | Body and frame Jacobians (fixed and floating base) and through batch views; Jacobian time derivatives on random trees. |
| `center_of_mass` | COM quantities, the COM Jacobian and its derivative (including the joint-rate cache) and the reduced-output overloads on random trees. |
| `coriolis_centroidal` | Every nonlinear-effects, Coriolis and centroidal function per robot against scalar: both layouts and precisions, odd batches, mimic, floating base, massive root, per-robot parameters, external forces. |
| `rnea` / `aba` / `crba` | RNEA and ABA on a mixed-joint chain; free-floating base batches; ABA numerical edges and per-robot failure; the mass matrix. |
| `contacts` / `constrained_dynamics` | Point/wrench contacts, Delassus matrix, recursive and direct constrained ABA, impulse dynamics, and their derivatives/JVPs/VJPs against scalar. |
| `step` | Semi-implicit Euler `step` and `constrained_step` (primals, dense derivatives, JVPs, and VJPs) against scalar. |
| `derivatives` / `jvp` / `vjp` | The analytical derivatives, JVPs and VJPs against the scalar ones. |
| `parameters` | Every dynamics algorithm with different inertias, gravity, armature, damping, and friction per robot, on plain and mimic models and through a partial last pack, against scalar models built with the same values; partial uploads, clearing, and rejected uploads. |
| `batch` / `thread_team` | The owning `Batch` facade, non-owning views, zero/short/exact-width/tail batch sizes, and `ExternalThreadTeam` dispatch. |
| `umbrella_header` | Verifies that `<articulus/algorithm/simd.hpp>` compiles standalone and exposes the SIMD algorithm family. |
| `allocation` | No algorithm call allocates across thread counts, covering kinematics, dynamics, COM, Coriolis, centroidal, contacts, constrained dynamics, step, derivatives, and JVPs/VJPs. |
| `error` | Null buffers and invalid parameters with diagnostic message checks, batch validation and the download lifecycle, center-of-mass and derivative argument checks. |
| `all_joints` | End-to-end SIMD-vs-scalar parity across all joint types (revolute through free/SE(3)) with tail-lane batch sizes for kinematics, Jacobians, dynamics, derivatives, JVPs, and VJPs. |
| `physics` | Batched pendulum energy conservation, free-body momentum conservation, and contact impulse invariants across multiple lanes. |
| `degenerate_models` | Empty (0-body) and zero-DoF batched models across kinematics, RNEA, ABA, CRBA, and step routines. |
| `asset` | Go2 and Panda: kinematics, RNEA/ABA with external forces, and Jacobians against the scalar backend. |

## CUDA backend (`articulus_cuda_tests`, [`cuda/`](cuda))

Every family compares the device results with the scalar backend robot by robot; the executable
reports a skip when no device is available. Each algorithm family also runs on the mimic model of
[`support/cuda_mimic_batch.hpp`](support/cuda_mimic_batch.hpp) (`mimic<...>` cases, fixed and
floating base). The kinematics, Jacobian, RNEA and ABA families share the spherical/free chain of
[`support/cuda_ball_free_chain.hpp`](support/cuda_ball_free_chain.hpp).

| Family | What it checks |
| --- | --- |
| `lie` | Device SE(3)/SO(3)/SE(2) exponentials and Gram-Schmidt decoders and their derivatives. |
| `model` | Position/velocity/effort limits, damping/friction metadata, expanded coordinate limits and unbounded values, replicated to the `float` and `double` device model views. |
| `configuration` | Integrate and interpolate, difference and distance, zero and neutral, random configurations and validity; small-rotation accuracy; integration against a reference. |
| `kinematics` | State round trip; body/frame FK, velocities and accelerations (combined, split, target frame, Local and LocalWorldAligned); the `World` convention under an explicit launch configuration; the exact-axis specialisation. |
| `frame_kinematics` | Dedicated multi-frame kinematics, velocity, acceleration, dense derivative, JVP, and VJP checks across all reference frames against scalar. |
| `jacobian` | Body and frame Jacobians and the Jacobian cache; Jacobian time derivatives on random trees. |
| `center_of_mass` | COM quantities, the COM Jacobian and its derivative on random trees. |
| `coriolis_centroidal` | Every nonlinear-effects, Coriolis and centroidal kernel per robot against scalar: both layouts of the 6-vector arrays and both precisions, odd batches, mimic, floating base, massive root, per-robot parameters. |
| `rnea` / `aba` / `crba` | RNEA with external forces and independence from the launch configuration; ABA paths (one- and multi-DoF, free-floating base), positive-definite edges, scale-aware tolerances, per-robot failure, external forces; the mass matrix. |
| `contacts` / `constrained_dynamics` | Point/wrench contacts, contact Jacobians and accelerations, Delassus matrix, recursive and direct constrained ABA, impulse dynamics, `constrained_step`, and their derivatives/JVPs/VJPs (including `constrained_step_jvp`) against scalar. |
| `derivatives` / `jvp` / `vjp` | The analytical derivatives, JVPs and VJPs against the scalar ones. |
| `parameters` | The same per-robot parameter checks as the SIMD family, on the device. |
| `batch` | Zero, short and launch-boundary batch sizes. |
| `error` | Buffers, parameters and the download lifecycle; center-of-mass argument checks. |
| `regime` | Thread/warp/block execution regimes, wide branching trees exceeding warp width, and default/explicit regime configuration overrides against scalar. |
| `all_joints` | End-to-end CUDA-vs-scalar parity across all joint types (revolute through free/SE(3)) with non-warp-aligned batches for kinematics, Jacobians, dynamics, `step`, dense derivatives, JVPs, and VJPs. |
| `physics` | Batched pendulum energy conservation, free-body momentum conservation, and contact impulse invariants on the device. |
| `degenerate_models` | Empty (0-body) and zero-DoF device models across `DeviceModel`, `Batch`, kinematics, RNEA, ABA, CRBA, and step routines. |
| `asset` | Go2 and Panda: kinematics, RNEA/ABA with external forces, and Jacobians against the scalar backend. |

In addition, `articulus_cuda_prod_smoke_tests` ([`cuda/prod_smoke_tests.cu`](cuda/prod_smoke_tests.cu))
links directly against the production `articulus::cuda` library (built with
`ARTICULUS_ENABLE_RUNTIME_VALIDATION=0`) to verify unchecked shipped paths: `std::vector` download
resizing, unconditional upload size validation, all-env pose/dynamics/COM-Jacobian parity, and
multi-regime execution.

## I/O: URDF and MJCF (`articulus_io_tests`, [`io/`](io))

| Family | What it checks |
| --- | --- |
| `parser` | Rejection of malformed XML, missing or duplicate links, invalid roots and cycles, unsupported joints, invalid axes, limits, vectors and inertials, and missing files; mimic joints declared before their source. |
| `model` | URDF topology and FK, explicit and synthesized free-floating bases, joint-family selection, limits and dynamics metadata, casting, fixed-joint merging (and opting out), link/visual/collision/inertial frames, and the anchor of a merged fixed-joint component. |
| `mjcf` | MuJoCo XML (MJCF) parsing, `<default>` inheritance, `<include>` resolution and path security, `inertiafromgeom`, `<equality><joint>` mimic constraints, actuators/limits, malformed-input rejection and unnamed body/joint auto-naming, and parity against the bundled URDF robots. |

## Browser viewer (`articulus_viz_tests`, [`viz/`](viz))

Built when `ARTICULUS_BUILD_VIEWER=ON` (CTest label `viz`). [`viz/viewer_tests.cpp`](viz/viewer_tests.cpp) checks the embedded HTTP/WebSocket server, URDF visual/collision geometry loading, mesh-root path containment, multi-robot scene broadcasts, and pose updates.

## Repository robots (`articulus_asset_tests`, [`assets/`](assets))

The `asset` family loads A1, G1, Go2, Panda and Talos: neutral validity, merged/unmerged
dimensions, FK, RNEA and ABA (and `float` against `double`); for Panda and Talos, the constrained
mimic model against the independent-joint model; and Go2 FK/RNEA over standing and random states
with merged and unmerged fixed joints.

## Structural error tests

Sources: [`structural/core_tests.cpp`](structural/core_tests.cpp),
[`structural/simd_tests.cpp`](structural/simd_tests.cpp),
[`structural/cuda_tests.cu`](structural/cuda_tests.cu)

These targets do not define `ARTICULUS_ENABLE_RUNTIME_VALIDATION`, so they run
against the shipped default (per-call validation off) and prove that structural
checks are independent of it. Each prints the macro value it was built with.

- Core (`articulus_structural_tests`):
  - `test_unknown_names` checks that unknown body/frame names throw
    `out_of_range` and that body and frame namespaces are distinct.
  - `test_joint_info_index` checks negative and past-the-end indices.
  - `test_invalid_parent` covers a parent past the end, negative, and equal to the
    new body's own index, through every `add_body` overload, and a model with no
    root.
  - `test_duplicate_and_empty_names` covers duplicate/empty body and frame names,
    cross-collisions between bodies and frames, and frames on missing bodies.
  - `test_single_root` checks a second root and a floating base on a non-empty
    model.
  - `test_joint_limits_and_dynamics` checks inverted, NaN and infinite limits,
    limits on multi-DoF joints, and invalid velocity, effort, damping and
    friction.
  - `test_gravity` and `test_batch_state_size` check non-finite gravity and a
    negative batch size.
  - Every rejected mutation must leave the model unchanged and usable (RNEA still
    runs).
- SIMD (`articulus_simd_structural_tests`) checks negative batch sizes and thread
  counts (`test_sizes`), every null storage pointer of a `BatchView` (`test_null_storage`), and a
  workspace or state built for a different model or batch size
  (`test_mismatched_workspace_and_state`).
- CUDA (`articulus_cuda_structural_tests`, links the production backend) checks a
  negative batch size and a negative or over-limit block size, and that valid
  fixed and automatic launch configurations still work.

## Input validation policies

- **Physical inertias (always on by default, opt-out available):** `Model::add_body`,
  `Model::add_mimic_body`, `Model::add_free_floating_base`, `Model::set_body_inertia`, and host
  `upload_inertias` reject negative masses, non-PSD `inertia_com` tensors, and tensors violating
  the principal-moment triangle inequality ($I_a + I_b \ge I_c$, within URDF/MJCF rounding
  tolerance). Callers that intentionally construct non-physical test models may pass
  `validate_physical = false`; device-to-device GPU `upload_inertias_device` remains zero-overhead.
- **Step size and restitution (`ARTICULUS_ENABLE_RUNTIME_VALIDATION`):** `step` and
  `constrained_step` reject `dt < 0` (`dt == 0` preserves `(q, v)`); `impulse_dynamics` rejects
  `restitution` outside `[0, 1]` or non-finite.
- **Non-finite state buffers (`ARTICULUS_ENABLE_RUNTIME_VALIDATION`):** `rnea`, `aba`, `crba`,
  `step`, and `constrained_dynamics` reject `NaN`/`Inf` entries in `q`, `v`, `a`, and `tau`.
  Non-unit quaternions are normalized on the fly (zero quaternions map to identity) and reported
  invalid by `is_configuration_valid`.

## Coverage

Source-based Clang coverage is available via the `dev-coverage` preset in `CMakePresets.json` and
[`../scripts/coverage.sh`](../scripts/coverage.sh) (pass `--html` to emit an HTML report under
`build/dev-coverage/html`).

## Pinocchio comparisons (`articulus_pinocchio_tests`, [`pinocchio/`](pinocchio))

Optional comparison tests against Pinocchio; not part of the ordinary library tests. They remap
Pinocchio's linear-then-angular layout, quaternion order and free-flyer tangent order.

| Family | What it checks |
| --- | --- |
| `lie` | SE(3) logarithm, exponential and logarithm Jacobians, adjoint; composition, inverse, action and logarithm derivatives and Gram-Schmidt derivatives on SE(3), SO(3) and SE(2). |
| `configuration` | Integrate, difference, interpolate and distance on a random scalar chain, a spherical/free model and Go2; Go2 dimensions, neutral, zero and random validity. |
| `kinematics` | FK, body/frame velocities, accelerations and Jacobians on a random scalar chain (all three reference frames), the spherical/free model and Go2; Jacobian time derivatives on the random chain and Go2. |
| `center_of_mass` | COM quantities, the COM Jacobian and its derivative on the random chain and Go2. |
| `coriolis_centroidal` | `nonLinearEffects`, `computeCoriolisMatrix`, the centroidal momentum, map and time variations, `ccrba`, `dccrba` and the centroidal derivatives, on the random chain, Go2, spherical and free joints, and an expanded mimic model. |
| `dynamics` | RNEA and ABA on the random chain, the spherical/free model, and Go2 (with external forces). |
| `contacts` / `constrained_dynamics` | Point/wrench contact Jacobians, accelerations, Delassus matrices, constrained forward dynamics, and impulse dynamics against Pinocchio. |
| `asset` | The five repository robots, fixed and free-floating: FK, RNEA, ABA, COM quantities and Jacobian derivatives (mimic joints through the expanded model), and Pinocchio's DOF-folding mimic model on Panda and a synthetic branching topology. |

## Shared test helpers and Python suite

- **C++ cross-backend parity helpers ([`support/parity/`](support/parity)):** Shared scalar oracles
  and verifiers reused by both the SIMD and CUDA suites — `assets.hpp`, `branching_tree_batch.hpp`,
  `center_of_mass.hpp`, `derivatives.hpp`, `frame_kinematics.hpp`, `jvp_vjp.hpp`, `parameters.hpp`,
  and `physics.hpp` — alongside degenerate model builders ([`support/no_dof_models.hpp`](support/no_dof_models.hpp))
  and Pinocchio comparison utilities ([`support/pinocchio_common.hpp`](support/pinocchio_common.hpp)).
- **Python / PyTorch / JAX pytest suite ([`../python/tests/`](../python/tests)):** Covers scalar
  and batched NumPy/SIMD/CUDA bindings, autodiff (`articulus.torch` and `articulus.jax`), API
  consistency, validation, and CUDA-graph capture/replay parity and lifecycle checks
  ([`../python/tests/test_torch_cuda_graph.py`](../python/tests/test_torch_cuda_graph.py)). Common
  model builders, deterministic leaf generators, and device/dtype fixtures are centralized in
  [`../python/tests/conftest.py`](../python/tests/conftest.py),
  [`../python/tests/torch_helpers.py`](../python/tests/torch_helpers.py), and
  [`../python/tests/jax_helpers.py`](../python/tests/jax_helpers.py).

## Guided examples

Sources: [`../examples/cpp/`](../examples/cpp), [`../examples/python/`](../examples/python),
[`../examples/pytorch/`](../examples/pytorch) (see [`../docs/examples/index.md`](../docs/examples/index.md));
Python driver: [`../python/tests/test_examples.py`](../python/tests/test_examples.py).

Each example exits non-zero when one of its own self-checks fails; CTest runs the C++ executables
(`articulus_example_<name>`) and pytest runs the Python and PyTorch scripts.

- `01_inverse_kinematics` (C++, Python, PyTorch): damped least-squares / SE(3) IK on Panda, verifying pose and position convergence.
- `02_inverse_dynamics_control` (C++, Python): computed-torque / inverse-dynamics control on Panda against plain PD tracking.
- `03_contact_simulation` (C++, Python, PyTorch): constrained floating-base contact simulation on Go2 with external pushes and upright/contact-force checks.
- `04_zero_copy_batched_rollouts` (C++ CPU & CUDA, Python, PyTorch): batched SIMD/CUDA rollouts checking numerical parity and finiteness.
- `05_trajectory_optimization` (C++, Python): trajectory optimization using dense analytical derivatives.
- `06_jvp_gauss_newton_contacts` (C++, Python, PyTorch): matrix-free JVP Gauss-Newton optimization with contacts on G1.
- `07_vjp_contact_policy_friction` (C++, Python, PyTorch): VJP / BPTT contact policy optimization with friction-cone penalties on G1.
- `08_system_identification` (C++, Python, PyTorch): inertial parameter identification on Panda.
- `09_multi_robot_viewer` (C++, Python): multi-robot/object scene validation and `--viewer` browser visualization.
- `10_pytorch_domain_randomized_learning` (PyTorch): domain-randomized policy training with per-robot parameter overrides.
- `11_pytorch_compile_and_cuda_graphs` (PyTorch): `torch.compile` and CUDA-graph captured rollouts checked against eager execution.

`python/tests/test_examples.py` drives the Python and PyTorch invocations (`test_example_passes_its_own_checks`), while `python/tests/test_viewer_server.py` and the viewer tests in `test_examples.py` cover real-time pacing, HTTP/WebSocket serving, multi-model/object updates, mesh cache headers, and the `/ready` load handshake.
