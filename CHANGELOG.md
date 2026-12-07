# Changelog

All notable changes to Articulus are recorded here. Versions follow [Semantic Versioning](https://semver.org);
until 1.0 a minor version may change the API.

## 0.1.0 (unreleased)

The first public release: a rigid-body dynamics and kinematics library whose algorithms are written once, in a
header-only template core, and run on one robot (scalar CPU), on SIMD-packed batches (AVX2), and on thousands of
robots on the GPU (CUDA).

### Models

- Kinematic trees with fixed, revolute, continuous, prismatic, screw, cylindrical, planar (SE(2)), spherical
  (SO(3)), translation and free-flyer (SE(3)) joints; an optional floating base.
- Mimic joints folded into the generalized coordinates on every algorithm, ABA included.
- Joint armature, damping and Coulomb friction.
- Named frames on bodies; merging of fixed joints.
- URDF loading (optional, TinyXML2 fetched and embedded by the build).
- Per-robot parameters on SIMD and CUDA batches, for domain randomization: inertias, gravity, armature, damping
  and friction, uploaded in full or in part (and from device memory on CUDA).

### Kinematics

- Forward kinematics; frame and body poses, velocities and accelerations in local, local-world-aligned or world
  axes, with per-evaluation world-origin shifting to preserve single-precision accuracy far from the origin.
- Frame, body and center-of-mass Jacobians and their time derivatives; center of mass with velocity and
  acceleration.
- Lie-group operations on `SO(2)`, `SO(3)`, `SE(2)` and `SE(3)`: exponential and logarithm maps, exponential
  Jacobians, dense `SE(3)` log right Jacobian (`SE3::log_right_jacobian` / `se3_log6_jacobian`), Gram-Schmidt
  decoders and their derivatives.
- Configuration-space operations on the joint manifolds: `integrate`, `difference`, `interpolate`, random and
  neutral configurations, validity checks.

### Dynamics

- RNEA, ABA, CRBA, the inverse mass matrix and mass-matrix products.
- Nonlinear effects, generalized gravity, the Coriolis matrix and its products, kinetic and potential energy.
- Centroidal momentum, the centroidal map `A_G` (with the inertia at the center of mass) and its time variation.
- Per-body external wrenches on the dynamics algorithms.
- Simulation steps: `step` (ABA and semi-implicit Euler on the manifold) and `constrained_step`.

### Contacts and constrained dynamics

- Contact sets of point forces and 6D wrenches at frames, in local, local-world-aligned or world axes, one set
  per batch with per-robot forces, taken by the RNEA and ABA families.
- The stacked contact Jacobian, `J_c^T lambda` and the contact acceleration `J_c a + dJ_c v`.
- Constrained forward dynamics: a recursive proximal solver (adaptive regularization, warm start) and a direct
  solver on a tree-sparse factorization of the mass matrix; Baumgarte stabilization; least-norm forces for
  redundant contacts.
- Impulse dynamics and the Delassus matrix.

### Derivatives

- Closed-form first-order derivatives of all of the above, as dense matrices, forward-mode JVPs and reverse-mode
  VJPs (matrix-free where possible), on scalar CPU, SIMD and CUDA — including fused `(q, v)` and `(q, v, a)`
  center-of-mass JVPs/VJPs, public `mass_matvec_jvp` / `inverse_mass_matvec_jvp` / `potential_energy_jvp` /
  `kinetic_energy_jvp`, and full host-NumPy JVP/VJP wrapper parity in `articulus.cuda`.
- Multi-tangent (grouped) JVPs (`TangentGroup` in C++, `tangent_group=k` in Python, and the
  `with articulus.torch.tangent_group(k):` context manager in `articulus.torch`) across all articulated-body
  algorithms and `SE3` / `SO3` / `SE2` manifold operations, sharing one primal pass and factorization across `k`
  tangents per robot on scalar CPU, SIMD and CUDA.
- Dense body and frame spatial velocity derivatives (`dV/dq`, `dV/dv`) in local, local-world-aligned or world
  axes on scalar CPU, SIMD, CUDA and Python, reusing cached poses, velocities and joint Jacobians when valid.
- Optional joint-space mass matrix output (`dtau/da = M`) in `rnea_derivatives` across scalar CPU, SIMD, CUDA
  and Python, with zero overhead when omitted.
- Forward-state reuse for reverse-mode VJPs (compact ABA, CRBA, RNEA, centroidal and direct-constraint factors
  kept across forward and backward passes) and fused single-pass primal+tangent evaluation for forward-mode JVPs.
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
  and double; shared-memory scratch for small batches; RAII device memory, zero-copy device-resident bindings,
  stream-ordered allocations, per-stream batch isolation and CUDA graph capture.
- **One batch layout:** every batch array, in C++ (SIMD and CUDA), NumPy and PyTorch, is batch-first
  (robot-major): robot `r`'s block is exactly the single-robot array, so arrays and tensors pass between the
  backends and the frameworks without transposes.

### Python

- `articulus`: NumPy bindings for one robot, SIMD batches (`articulus.batch`), manifold operations
  (`articulus.manifold`) and CUDA batches (`articulus.cuda`), with every algorithm and its derivatives on every
  surface; zero-copy GPU-tensor overloads (`*_cuda`) on `DeviceModel` and `Batch` with `out=` buffers and
  explicit streams; type stubs.
- `articulus.torch`: differentiable PyTorch operations on CPU and CUDA tensors, with reverse-mode gradients from
  analytical VJPs reusing saved forward factors (`save_for_backward`) and fused forward-mode JVPs; differentiable
  SE(3)/SO(3)/SE(2) poses and configurations; contacts, constrained dynamics, simulation steps, frames and
  per-robot parameters; `out=` buffers, `at.cuda_graph` capture and `torch.compile(fullgraph=True)` support. Data
  never moves between devices behind the caller's back.
- A browser viewer (`articulus.viz`, and in C++) for single- and multi-robot scenes.

### Documentation and tooling

- Documentation website (tutorials, guides, math lessons, C++ and Python API reference), *Mathematics and
  Algorithms* and *Implementation Guide* (PDF), examples in C++ and Python, and a Doxygen reference.
- Tests: physics identities, finite-difference and adjoint checks, backend parity, allocation and device-residency
  checks, and comparisons against Pinocchio.
- Benchmarks of every algorithm on every backend, against Pinocchio, GRiD, frax and Bard, and on whole problems
  (simulation, trajectory optimization, BPTT, inverse kinematics).
- CMake package with install rules; Python wheels on PyPI for Linux x86-64 and CPython 3.10-3.14: `articulus`
  (CPU) and the CUDA plugins `articulus-cuda12` and `articulus-cuda13` (`pip install articulus[cuda13]`).
