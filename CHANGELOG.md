# Changelog

All notable changes to Articulus are recorded here. Versions follow [Semantic Versioning](https://semver.org);
until 1.0 a minor version may change the API.

## 0.1.0 (2026-12-22)

The first public release: a rigid-body dynamics and kinematics library whose algorithms are written once, in a
header-only template core, and run on one robot (scalar CPU), on SIMD-packed batches (AVX2), and on thousands of
robots on the GPU (CUDA).

### Models

- Kinematic trees with fixed, revolute, continuous, prismatic, screw, cylindrical, planar (SE(2)), spherical
  (SO(3)), translation and free-flyer (SE(3)) joints; an optional floating base.
- Mimic joints folded into the generalized coordinates on every algorithm, ABA included.
- Joint armature, damping and Coulomb friction.
- Named frames on bodies; merging of fixed joints.
- URDF and MuJoCo XML (MJCF) loading (`articulus::io`, TinyXML2 fetched and embedded
  by the build), supporting MJCF `<include>`, `<compiler>`, `<option gravity>`, nested `<default>` /
  `childclass` inheritance, all orientation attributes, multi-joint bodies with joint `pos` and `ref`,
  analytic `inertiafromgeom` (`fromto` included), `<site>` frames, `<actuator>` effort limits, and linear
  `<equality><joint>` mimic constraints.
- Per-robot parameters on scalar, SIMD, CUDA, PyTorch and JAX, for domain randomization and co-design: inertias,
  parent-to-child body placements (6D `SE(3)` poses or 3D link offsets), gravity, armature, damping and friction,
  uploaded in full or in part (and from device memory on CUDA), or passed as pure functional arrays in `articulus.jax`.
- Physical inertia validation (PSD and principal-moment triangle inequality) enforced at model construction and
  host parameter uploads by default (with `validate_physical = false` opt-out and zero-overhead device-to-device
  CUDA uploads), plus runtime-validated `dt >= 0`, `restitution in [0, 1]`, and finite state/tangent buffer checks
  across kinematics, dynamics, contacts, stepping, and derivative/JVP/VJP algorithms on scalar CPU, SIMD, and CUDA
  when `ARTICULUS_ENABLE_RUNTIME_VALIDATION=ON`.

### Kinematics

- Forward kinematics; frame and body poses, velocities and accelerations in local, local-world-aligned or world
  axes, with per-evaluation world-origin shifting to preserve single-precision accuracy far from the origin.
- Frame, body and center-of-mass Jacobians and their time derivatives; center of mass with velocity and
  acceleration.
- Lie-group operations on `SO(2)`, `SO(3)`, `SE(2)` and `SE(3)`: exponential and logarithm maps, exponential
  Jacobians, dense `SE(3)` log right Jacobian (`SE3::log_right_jacobian` / `articulus.manifold.se3_log6_jacobian`), Gram-Schmidt
  decoders and their derivatives.
- Configuration-space operations on the joint manifolds: `integrate`, `difference`, `interpolate`, random and
  neutral configurations, validity checks.

### Dynamics

- RNEA, ABA, CRBA, the inverse mass matrix and mass-matrix products.
- Nonlinear effects, generalized gravity, the Coriolis matrix and its products, kinetic and potential energy.
- Centroidal momentum, the centroidal map `A_G` (with the inertia at the center of mass) and its time variation.
- Per-body external wrenches on the dynamics algorithms.
- Simulation step: `step` (ABA and semi-implicit Euler on the manifold).

### Contacts and constrained dynamics

- Contact sets of point forces and 6D wrenches at frames, in local, local-world-aligned or world axes, one set
  per batch with per-robot forces, taken by the RNEA and ABA families.
- The stacked contact Jacobian, `J_c^T lambda` and the contact acceleration `J_c a + dJ_c v`.
- Constrained forward dynamics (`constrained_aba`, `constrained_step`): a recursive proximal solver (adaptive
  regularization, warm start) and a direct solver on a tree-sparse factorization of the mass matrix; Baumgarte
  stabilization; least-norm forces for redundant contacts.
- Impulse dynamics and the Delassus matrix.

### Derivatives

- Closed-form first-order derivatives of all of the above, as dense matrices, forward-mode JVPs and reverse-mode
  VJPs (matrix-free where possible), on scalar CPU, SIMD and CUDA — including fused `(q, v)` and `(q, v, a)`
  center-of-mass JVPs/VJPs, `mass_matvec_jvp` / `inverse_mass_matvec_jvp` / `potential_energy_jvp` /
  `kinetic_energy_jvp` in Python and PyTorch (plus native device-resident CUDA C++ energy JVPs and
  `mass_matvec_jvp_cuda`), and full host-NumPy JVP/VJP wrapper parity in `articulus.cuda`.
- Analytical model, inertial and placement parameter derivatives (matrix-free JVP, multi-tangent `TangentGroup`
  JVP, and VJP) on `rnea`, `aba`, `constrained_aba`, `impulse_dynamics`, `step` and `constrained_step` across
  scalar CPU, SIMD, CUDA, Python (`param_tangents=` / `param_grads=`) and `articulus.torch` — covering physical
  `(mass, com, inertia_com)` or standard barycentric `inertial_params`, 6D right-trivialized body placements / 3D
  link offsets, world gravity, and joint armature, damping and friction.
- Dense RNEA parameter regressors and Jacobians: $O(N_b\bar{d})$ `joint_torque_regressor` (with mimic-row folding
  and optional placement, gravity and joint-dynamics Jacobians in the same pass), standalone $O(N_b)$
  `rnea_gravity_jacobian` and $O(n_v)$ `rnea_joint_dynamics_jacobian` on scalar CPU, SIMD, CUDA, Python and
  PyTorch.
- Native Log-Cholesky SPD pseudo-inertia parameterization ($\mathcal{S}_{++}^4 \leftrightarrow \mathbb{R}^{10}$):
  `log_cholesky_to_inertial_params` (plus analytical `_jvp` and `_vjp`), `inertial_params_to_log_cholesky`, and
  `SpatialInertia` converters in C++, Python and differentiable PyTorch for strictly physically consistent inertia
  optimization.
- Multi-tangent (grouped) JVPs (`TangentGroup` in C++, `tangent_group=k` in Python, and the
  `with articulus.torch.tangent_group(k):` context manager in `articulus.torch`) across all articulated-body,
  center-of-mass, configuration, and `SE3` / `SO3` / `SE2` manifold operations, sharing one primal pass and
  factorization across `k` tangents per robot on scalar CPU, SIMD and CUDA.
- Dense body and frame spatial velocity and acceleration derivatives (`frame_velocity_derivatives`,
  `frame_acceleration_derivatives`) in local, local-world-aligned or world axes, and dense `step_derivatives` /
  `constrained_step_derivatives` across scalar CPU, SIMD, CUDA and Python.
- Optional joint-space mass matrix output (`dtau/da = M`) in `rnea_derivatives` across scalar CPU, SIMD, CUDA
  and Python, with zero overhead when omitted.
- Forward-state reuse for reverse-mode VJPs (compact ABA, CRBA, RNEA, centroidal and direct-constraint factors
  kept across forward and backward passes) and fused single-pass primal+tangent evaluation for forward-mode JVPs,
  including public opaque `AbaFactors` and `ConstrainedAbaFactors` handles (`*_keep_factors` / `*_vjp_from_factors`
  in C++ `articulus::`, `articulus::simd::`, and `articulus::cuda::`; `keep_factors=True` / `factors=` on
  `aba`, `step`, `inverse_mass_matvec`, `constrained_aba`, `constrained_step`, and `impulse_dynamics` in
  `articulus.batch` and `articulus.cuda`).
- Constrained dynamics derivatives through the implicit function theorem, including redundant contacts.
- Derivatives of the configuration operations `integrate`, `difference` and `interpolate` (JVPs, VJPs and dense
  Jacobians on every backend, and `at.integrate`, `at.difference`, `at.interpolate` in `articulus.torch`), for
  custom integrators and configuration-residual costs.

### Backends

- **Scalar CPU:** the header-only reference path; no mandatory third-party dependencies, C++17, movable
  workspaces.
- **SIMD CPU:** AVX2 packs of robots (SLEEF built and embedded for vectorized transcendentals), 64-byte aligned
  pack blocks and a fork-safe thread pool respecting process CPU affinity (one worker per physical core by
  default); a portable non-vectorized fallback on other CPUs.
- **CUDA:** one generic kernel per algorithm that reads any model at runtime (no per-robot code generation), float
  and double; automatic **multi-regime execution** (`ThreadPerItem` / `WarpPerItem` / `BlockPerItem`) driven by a
  single-source `Exec` policy and static `TreeSchedule` for 4×–18× (`f32`) and up to 47× (`f64`) speedups at small
  and medium batch sizes, controllable programmatically via `LaunchConfig::regime` (`Batch(..., regime=...)` in
  Python) or `ARTICULUS_CUDA_REGIME={auto,thread,warp,block}`; shared-memory scratch for small batches; RAII device
  memory, zero-copy device-resident bindings, stream-ordered allocations, per-stream batch isolation and CUDA graph
  capture.
- **One batch layout:** every batch array, in C++ (SIMD and CUDA), NumPy, PyTorch and JAX, is batch-first
  (robot-major): robot `r`'s block is exactly the single-robot array, so arrays and tensors pass between the
  backends and the frameworks without transposes.

### Python

- `articulus`: NumPy bindings for one robot, SIMD batches (`articulus.batch`), manifold operations
  (`articulus.manifold`) and CUDA batches (`articulus.cuda`), with every algorithm, configuration helper
  (`distance`, `zero`, `neutral`, `random_configuration`, `is_configuration_valid`), and derivative on every
  surface; zero-copy GPU-tensor overloads (`*_cuda`) on `DeviceModel` and `Batch` with `out=` buffers and
  explicit streams; type stubs.
- `articulus.torch`: differentiable PyTorch operations on CPU and CUDA tensors, with reverse-mode gradients from
  analytical VJPs reusing saved forward factors (`save_for_backward`) and fused forward-mode JVPs; differentiable
  SE(3)/SO(3)/SE(2) poses, configurations, model/inertial/placement parameters (batched or shared across batch),
  and Log-Cholesky SPD inertias; contacts, constrained dynamics, simulation steps, frames and per-robot
  parameters; `out=` buffers, `clear_traced_objects_cache` / `clear_parameter_overrides`, `at.cuda_graph` capture
  and `torch.compile(fullgraph=True)` support. Data never moves between devices behind the caller's back.
- `articulus.jax`: native XLA FFI custom calls (`jax.ffi`) on CPU SIMD and CUDA with zero build-time JAX
  dependency (vendored header-only XLA FFI ABI in `third_party/xla_ffi`), composable with `jax.jit`, `jax.vmap`,
  `jax.jvp`, `jax.vjp`, `jax.grad`, `jax.jacfwd`, `jax.jacrev`, `jax.lax.scan`, `jax.checkpoint`, and
  `jax.shard_map`; automatic multi-tangent `TangentGroup` lowering under `vmap(jvp)` / `jacfwd`; Lie-group PyTrees
  (`SE3`, `SO3`, `SE2`, `Configuration`); pure functional per-robot parameters, dense RNEA/ABA derivatives,
  regressors, and Log-Cholesky SPD inertias; transparent `float32`/`float64` model auto-dispatch; XLA CUDA
  command-buffer compatibility; and `clear_traced_objects_cache`.

### Documentation and tooling

- Browser viewer (`articulus::viz` in C++ and `articulus.viz` in Python) for single- and multi-robot scenes.
- Documentation website (14 tutorials including PyTorch and JAX, guides, core concepts, math lessons, algorithms
  & references overview, C++ and Python API reference), *Mathematics and Algorithms* and *Implementation Guide*
  (PDF), 11 unified examples across C++, Python, PyTorch and JAX (including linear vs. physically-consistent
  Log-Cholesky system identification), and a Doxygen reference.
- Tests: standalone physical-law invariants (`physics`), empty/zero-DoF/massless edge models
  (`degenerate_models`), full-joint-type parity across core, SIMD, and CUDA (`all_joints`), finite-difference and
  adjoint checks, unified backend parity oracles (`tests/support/parity/`), comprehensive zero-allocation checks
  across core and SIMD algorithms, NaN-poisoning and `CudaGraph` unit tests, visualization unit tests
  (`articulus_viz_tests`), and comparisons against Pinocchio.
- Benchmarks of every algorithm on every backend, against Pinocchio, GRiD, frax and Bard, and on whole problems
  (simulation, trajectory optimization, BPTT, inverse kinematics, AD memory scaling).
- CMake package with install rules and development presets (`dev-cuda`, `dev-asan`, `dev-full`, `dev-coverage`
  with `scripts/coverage.sh`); Python wheels on PyPI for Linux x86-64 and CPython 3.10-3.14 (`articulus`,
  `articulus-cuda12`, `articulus-cuda13`), plus Linux archives and CUDA Debian add-on packages.
