# Articulus Dynamics

<p align="center">
  <img src="docs/assets/articulus_logo.png" alt="Articulus Dynamics" width="760">
</p>

**A dependency-light rigid-body dynamics and kinematics library that runs the same algorithm on
one robot, a SIMD-packed batch, or thousands of robots on the GPU.**

Kinematics, RNEA, ABA, CRBA, contacts and constrained dynamics, centroidal quantities, and their
closed-form analytical derivatives (dense matrices, JVPs and VJPs) are written once, in a shared
template core, and adapted to three execution contexts — ordinary scalar CPU, packed SIMD lanes,
and CUDA device batches — instead of being maintained as three separate implementations. The
public core API is header-only, with no mandatory dependencies.

## Why Articulus

- **One implementation, three backends.** Scalar CPU, SIMD CPU, and CUDA share the same
  algorithm templates and the same `BatchState` layout; a fix or a new algorithm lands on every
  backend at once.
- **State-of-the-art performance or better on scalar CPU, batched CPU, and GPU.** Scalar-CPU
  RNEA/ABA achieve roughly 1.5–2.3x speedups relative to Pinocchio on the benchmarked models;
  SIMD and CUDA provide speedups of 2.0x–73x relative to scalar CPU,
  depending on the algorithm and precision (see [Benchmarks](#benchmarks)).
- **Mimic joints that work on every algorithm, including ABA.** Real DOF folding for mimic
  joints across kinematics, RNEA, ABA, CRBA, and their derivatives (see
  [Mimic joints](docs/concepts/mimic.md)).
- **Analytical derivatives on every backend**, not only on the scalar reference path: dense
  Jacobians, forward-mode JVPs and reverse-mode VJPs, matrix-free where possible.
- **Per-robot parameters for domain randomization.** Every robot of a batch can carry its own
  inertias, gravity, armature, damping and friction, on SIMD and CUDA alike, for every algorithm
  and its state derivatives (see [the benchmarks](docs/benchmarks/parameters.md) for
  the cost).
- **Contacts and constrained dynamics.** Contact forces in RNEA and ABA, a proximal constrained
  ABA and a direct solver, impulse dynamics and the Delassus matrix, all with derivatives on every
  backend.
- **Usable from PyTorch.** The optional `articulus.torch` module exposes batched dynamics as
  differentiable operations on CPU and CUDA tensors, with gradients from the analytical VJPs rather
  than from tracing the computation in PyTorch.
- **A real browser viewer**, in C++ and Python, for visually debugging single- or multi-robot
  scenes.
- **Every algorithm derived and documented.** Two guides ship with the code:
  [Mathematics and Algorithms](docs/articulus_math.pdf) (157 pages) derives every algorithm and
  every derivative from the spatial-algebra conventions up, and the
  [Implementation Guide](docs/articulus_implementation.pdf) (74 pages) maps that mathematics onto
  the shared core and the three backends, with the verification strategy and the performance
  work. Usage guides, twenty-three examples and Doxygen API comments cover the rest (see
  [Documentation](#documentation)).
- **Extensively tested**, with physics identities, finite-difference checks, backend parity
  tests, and comparisons against external references such as Pinocchio (see
  [Test layout](tests/README.md)).

## What's included

- **Kinematics:** forward kinematics, frame poses, velocities and accelerations, frame, body and
  center-of-mass Jacobians and their time derivatives, configuration-space operations
  (integrate, difference, interpolate, random) on the joint manifolds.
- **Dynamics:** RNEA, ABA, CRBA, the inverse mass matrix, mass-matrix products, nonlinear effects,
  generalized gravity, the Coriolis matrix, kinetic and potential energy, centroidal momentum,
  the centroidal map and its time variation; joint armature, damping and friction.
- **Contacts:** point contacts and wrenches at frames in local, local-world-aligned or world
  axes, taken by the RNEA and ABA families; the stacked contact Jacobian, `J_c^T lambda`, and the
  contact acceleration `J_c a + dJ_c v`.
- **Constrained dynamics:** constrained forward dynamics (recursive proximal solver with warm
  start, or a direct solver on the tree-sparse factorization of the mass matrix), Baumgarte
  stabilization, impulse dynamics and the Delassus matrix.
- **Derivatives:** analytical first-order derivatives of all of the above, as dense matrices,
  JVPs and VJPs, on scalar CPU, SIMD and CUDA.
- **Front ends:** the C++ API, Python bindings (NumPy, CPU and CUDA batches), `articulus.torch`
  (differentiable PyTorch ops on CPU and CUDA tensors), URDF loading, and a browser viewer.

**Planned:** MJCF loading, closed kinematic loops, second-order derivatives, code generation,
NEON (ARM, Apple Silicon included) and AVX-512 SIMD backends. Today the SIMD backend uses AVX2 on
x86-64, and other CPUs get a portable, non-vectorized fallback.

## Feature comparison

| | Articulus | [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | [Bard](https://github.com/YueWang996/bard-pytorch-dynamics) | [GRiD](https://github.com/A2R-Lab/GRiD) | [frax](https://github.com/StanfordASL/frax) |
|---|:---:|:---:|:---:|:---:|:---:|
| Header-only C++ core | ✅ | ✅ (optionally precompiled) | ❌ (Python/PyTorch) | ❌ | ❌ (Python/JAX) |
| Zero mandatory third-party dependencies | ✅ | ❌ (Eigen, Boost) | ❌ (PyTorch) | ❌ (CUDA toolkit, codegen tool) | ❌ (JAX, NumPy) |
| Requires per-robot kernel compilation | ❌ | ❌ | ❌ | ✅ (generates and `nvcc`-compiles a kernel per URDF) | ⚠️ (automatic: XLA traces and JIT-compiles each robot and batch shape on first call) |
| CPU batch | ✅ (SIMD lanes)* | ❌ | ✅ (Torch) | ❌ (GPU only) | ✅ (JAX `vmap`) |
| GPU batch | ✅ (CUDA; needs the CUDA toolkit, no per-robot compile step) | ❌ | ✅ (Torch; needs a CUDA-enabled PyTorch) | ✅ (CUDA; needs a per-robot generated/compiled kernel) | ✅ (JAX; needs a CUDA-enabled `jaxlib`) |
| ML lib integration | ✅ PyTorch (optional; custom ops with analytical VJPs, on CPU and CUDA tensors) | ❌ | ✅ PyTorch (written in PyTorch) | ✅ PyTorch and JAX (optional; custom ops that build the dense Jacobian in each backward) | ✅ JAX (written in JAX) |
| Autodiff integration | ✅ Through PyTorch (optional; custom ops with analytical VJPs, on CPU and CUDA tensors) | ✅ Through [CppAD](https://github.com/coin-or/CppAD) and/or [CasADi](https://web.casadi.org/) | ✅ Through PyTorch (written in PyTorch) | ✅ Through PyTorch and JAX (optional; custom ops that build the dense Jacobian in each backward) | ✅ Through JAX (written in JAX) |
| Floating base | ✅ | ✅ | ✅ | ✅ | ✅ |
| RNEA · ABA · CRBA | ✅ | ✅ | ✅ | ✅ | ⚠️ RNEA and CRBA; forward dynamics by CRBA and a dense solve, no ABA |
| Closed-form analytical derivatives | ✅ | ✅ | ❌ (PyTorch autodiff instead) | ✅ | ❌ (JAX autodiff instead) |
| Mimic joints, every algorithm incl. ABA | ✅ | ⚠️ not for ABA | ❌ | ✅ | ❌ |
| URDF loading | ✅ (optional) | ✅ (optional) | ✅ | ✅ (drives the per-robot codegen) | ✅ |

\* The CPU SIMD backend uses SLEEF for vectorized transcendentals, but SLEEF (when not installed)
is fetched, built, and statically embedded during the Articulus build itself: there is nothing to install separately
and no shared SLEEF runtime library to ship.

Pinocchio, Bard, frax, and GRiD are the four libraries Articulus is continuously tested and
benchmarked against (see [Benchmarks](#benchmarks)). Articulus' CUDA backend is a single generic kernel that reads any
model's data at runtime, so it carries no per-robot compilation step either — unlike GRiD, whose
GPU speed comes from generating and compiling a bespoke kernel per URDF. Articulus does not (yet)
have a code-generation path of its own on either backend.

## Quick start

```cpp
#include <articulus/articulus.hpp>

articulus::Model<double> model;
model.add_root();
const auto inertia = articulus::SpatialInertia<double>::from_com(
    1.0, { 0.0, 0.0, 0.0 }, articulus::Mat3<double>::identity());
model.add_body("link", 0, articulus::JointModel<double>::revolute({ 0.0, 0.0, 1.0 }),
    articulus::SE3<double>::identity(), inertia);

articulus::Workspace<double> workspace(model);
double q[] = { 0.2 }, v[] = { 0.0 }, a[] = { 1.0 }, tau[] = { 0.0 };
articulus::rnea(model, workspace, q, v, a, tau);     // inverse dynamics
articulus::aba(model, workspace, q, v, tau, a);      // forward dynamics, the inverse of the above
```

Real robots usually come from a URDF instead:

```cpp
const articulus::Model<double> model = articulus::urdf::load_file("robot.urdf");
```

The Python bindings (`pip install .`) mirror this API 1:1, numpy arrays in and out, no
`Workspace` to manage:

```python
import numpy as np
import articulus as arti

model = arti.Model()
model.add_root()
inertia = arti.Inertia(1.0, np.array([0.0, 0.0, 0.0]), np.eye(3))
model.add_body("link", 0, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), np.eye(4), inertia)

q, v, a = np.array([0.2]), np.array([0.0]), np.array([1.0])
tau = arti.rnea(model, q, v, a)      # inverse dynamics
a2 = arti.aba(model, q, v, tau)      # forward dynamics, the inverse of the above
```

Real robots load the same way: `arti.load_urdf("robot.urdf")`.

With PyTorch installed, `articulus.torch` provides `aba`, `rnea` (both with optional contacts),
`mass_matvec`, `inverse_mass_matvec`, frame poses, velocities, accelerations and Jacobians, the
center of mass, energies, Coriolis and centroidal quantities, `constrained_aba` and
`impulse_dynamics` on `(batch, dims)` tensors, CPU or CUDA, plus differentiable SE(3), SO(3) and
SE(2) poses:

```python
import torch
import articulus.torch as at

q = torch.zeros(256, 1, dtype=torch.float64, requires_grad=True)
v = torch.zeros(256, 1, dtype=torch.float64)
tau = torch.ones(256, 1, dtype=torch.float64)
a = at.aba(model, q, v, tau)
a.sum().backward()                   # q.grad comes from the analytical VJP
```

[Example 18](docs/examples/18_pytorch_randomized_reaching.md) puts these together: backpropagation
through time on robots that each have their own masses, gravity, armature, damping and friction.

The same algorithms run batched on CPU SIMD lanes or on the GPU through the matching
`articulus::simd`/CUDA entry points (C++) or `articulus.cuda` (Python) and a shared
`BatchState` layout; see the [tutorials](docs/tutorials/index.md) and [guides](docs/guides/index.md).
Twenty-three guided examples cover the basics through SIMD/CUDA batches (with and without copies), a
multi-robot viewer, the analytical-derivative APIs and PyTorch training loops (see [Examples](docs/examples/index.md)).

## Benchmarks

The numbers below are a snapshot from the reproducible methodology in
[the benchmark report](docs/benchmarks/index.md) (which has the full tables, every model/pose combination,
and run-to-run variability); treat them as directional, not a guarantee for your own hardware.
Speed-up convention: `P` is Pinocchio time / Articulus scalar-CPU time, one robot on one thread
each. The batched columns compare SIMD (on its fastest of 1, 8 and 16 threads) and CUDA in
double/float against the **best** CPU baseline: Pinocchio or Articulus's own scalar algorithms
looped over the same batch on their fastest of 1, 8 and 16 threads, per robot, at 4096 and at
256 robots. Values
above `1.00x` mean Articulus (or the batched backend) is faster; the f32 columns compare single
precision with double-precision baselines.

**4096 robots**

| Algorithm | vs Pinocchio (`P`) | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1.83x – 2.25x | 2.19x – 3.13x | 1.56x – 1.85x | 3.25x – 3.54x | 1.97x – 2.40x | 7.71x – 11.86x | 4.65x – 8.43x |
| ABA | 1.52x – 1.77x | 2.04x – 2.47x | 1.50x – 1.63x | 2.42x – 2.90x | 1.80x – 1.84x | 3.31x – 3.87x | 2.42x – 2.51x |
| CRBA | 0.94x – 1.25x | 0.78x – 1.75x | 0.62x – 1.58x | 1.85x – 2.57x | 1.52x – 2.06x | 3.52x – 5.40x | 2.89x – 4.80x |

**256 robots** (SIMD only: a CUDA launch is spread over too few robots at this batch size)

| Algorithm | vs Pinocchio (`P`) | SIMD vs best Pinocchio | SIMD vs best CPU |
|---|---:|---:|---:|
| RNEA | 1.83x – 2.25x | 1.31x – 2.49x | 1.08x – 1.50x |
| ABA | 1.52x – 1.77x | 1.53x – 2.28x | 1.21x – 1.47x |
| CRBA | 0.94x – 1.25x | 0.94x – 1.41x | 0.85x – 1.19x |

Scalar-CPU CRBA has runtime comparable to Pinocchio, with time ratios of 0.94x–1.25x (see the
[algorithm tables](docs/benchmarks/algorithms.md#crba) for profiling details). Scalar-CPU RNEA and ABA show
1.52x–2.25x speedups relative to Pinocchio. Against Pinocchio on its fastest thread count, SIMD
is 2.04x–3.13x faster for RNEA and ABA at 4096 robots (0.78x–1.75x for CRBA, which is behind on
Talos) and CUDA 1.85x–11.86x depending on the algorithm and precision. At 256 robots SIMD still leads (1.31x–2.49x for RNEA and ABA).

Cross-library comparisons are in `scripts/benchmarks/`: `cross_library.py` times
[frax](https://github.com/StanfordASL/frax), [Bard](https://github.com/YueWang996/bard-pytorch-dynamics)
and [GRiD](https://github.com/A2R-Lab/GRiD) on the same algorithms and models, and
`problem_benchmark.py` times whole problems on them and on Pinocchio; see
[Running the benchmarks](docs/benchmarks/running.md) for the exact invocations and
[Individual algorithms](docs/benchmarks/algorithms.md) and
[Whole problems](docs/benchmarks/problems.md) for the results. Articulus has lower measured runtimes than Bard except for three configurations
(the G1 double-precision Jacobian on the CPU from 1024 robots). Relative to frax, Articulus has
lower runtimes in every measured CPU configuration (3.1–15x speedups on dynamics, up to 54x on
VJPs at 4096 robots) and all but two GPU configurations (G1 in double precision at one robot);
frax's batched dense forward dynamics has similar runtimes on small GPU batches. Relative to
GRiD, Articulus has lower runtimes for RNEA, ABA and Minv from about 1024 robots, with comparable
CRBA runtimes. GRiD's per-robot-parallel kernels have lower runtimes on small GPU batches, by up
to about 10% for RNEA and ABA in single precision and more in double.

`problem_benchmark.py` times [whole problems](docs/benchmarks/problems.md) instead of
single calls, the same math in Articulus, GRiD, frax and Bard, from 1 to 4096 robots: a PD-controlled
rollout (with and without per-robot inertias), a trajectory-optimization iteration on forward and
on inverse dynamics, backpropagation through time and differentiable IK. On the CPU, Articulus's
SIMD batch has the lowest measured runtime at small batches in every problem but the one-robot Go2
rollouts, where it is level with frax on the CPU; for one G1, a rollout of 100 steps takes 1.8 ms, BPTT 24 ms
against frax's 61 and differentiable IK 4.4 ms against 10.2. On the GPU, GRiD has the lowest trajectory-optimization runtimes up to about a
thousand knots, and Articulus from 2048 on most models. Articulus, with its loops replayed as
CUDA graphs (`at.cuda_graph`), has the lowest rollout and differentiable IK runtimes at almost
every batch size (frax, which compiles each whole problem, has runtimes a few percent lower only
in double-precision BPTT at small batches); frax runs
out of device memory first. Bard, which supports only the rollout and IK, is dispatch-bound on the GPU
(about 1-1.5 s for either at every batch size). With the data already on the GPU, as in a learning
pipeline, Articulus's trajectory-optimization iteration (`arti.cuda`'s `*_cuda` derivatives into
`out=` tensors) is 2.8-4.8x faster than from the host at 4096 robots, and 1.9-2.2x faster than
GRiD's on G1 and on Go2 in double precision.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Everything else — building the examples, the CUDA and viewer backends, installing and using the
CMake package, formatting, the dependency-resolution modes (`AUTO`/`FETCH`/`PREBUILT`), the private
dependency cache, and the optional Pinocchio comparison tests — is in
[Building from source](docs/developers/building.md) (benchmark CLI flags are in
[Running the benchmarks](docs/benchmarks/running.md)).

## Documentation

The documentation site (sources in [`docs/`](docs/index.md), built with `zensical build`; see
[Documentation workflow](docs/developers/documentation.md)) has:

| Section | Covers |
|---|---|
| [Getting started](docs/getting-started/installation.md) | Installation and a five-minute [quickstart](docs/getting-started/quickstart.md) |
| [Tutorials](docs/tutorials/index.md) | Thirteen short lessons, in C++ and Python: models, configurations, kinematics, dynamics, derivatives, JVPs/VJPs, SIMD, CUDA, PyTorch, the viewer, contacts, per-robot parameters, `torch.compile` |
| [Guides](docs/guides/index.md) | Each topic in depth: backends, contacts, constrained dynamics, simulation, per-robot parameters, Python, PyTorch, the viewer, errors |
| [Differentiation](docs/differentiation/index.md) | Dense derivatives, JVPs and VJPs: what exists, on which backend, and how to use them in ML pipelines |
| [Concepts](docs/concepts/workspaces.md) | Workspaces, state layout, configurations and manifolds, frames, backends, mimic joints, precision |
| [Mathematics](docs/mathematics/index.md) | *Robot dynamics from scratch*: a 12-lesson NumPy implementation course covering FK, Jacobians, spatial algebra, RNEA, CRBA, ABA, JVPs, VJPs, and differentiable rollouts |
| [Examples](docs/examples/index.md) | The twenty-three guided examples, one page each |
| [Benchmarks](docs/benchmarks/index.md) | Methodology, results by family, scaling, per-robot parameters, cross-library comparisons |
| [FAQ](docs/faq.md) | Common questions |
| [Developer guide](docs/developers/index.md) | Architecture, conventions, extension workflow, [contributing](docs/developers/contributing.md), [building](docs/developers/building.md), [testing](docs/developers/testing.md) |
| [API](docs/reference/index.md) | C++ API reference generated from the public headers |

The two PDF guides state the conventions and derive each algorithm and its derivatives step by step
([mathematics](docs/articulus_math.pdf), [.tex](docs/articulus_math.tex)), and explain how the code realizes them
on every backend and how they are tested ([implementation](docs/articulus_implementation.pdf),
[.tex](docs/articulus_implementation.tex)). The C++ API reference is generated by Doxygen from the public headers
and is part of the site.

## References and acknowledgments

Articulus builds on established rigid-body dynamics algorithms and develops explicit matrix-free
analytical JVP and VJP recursions. Its algorithmic contribution is the direct computation of derivative
products, reuse of dynamics factorizations, and consistent treatment across kinematics, dynamics,
mass products, centroidal quantities, contacts and mimic joints. These algorithms share scalar CPU,
SIMD and CUDA implementations.
[Mathematics and Algorithms](docs/articulus_math.pdf) cites the sources where each result is used and
ends with two reference lists, the scientific literature and the software and code
(source: [docs/references.bib](docs/references.bib)). The main sources are:

- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008
  ([doi:10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7)): the spatial-vector formulation
  and the ABA/CRBA/RNEA recursions used throughout.
- J. Y. S. Luh, M. W. Walker, R. P. C. Paul, "On-line computational scheme for mechanical manipulators",
  *J. Dyn. Syst. Meas. Control* 102(2), 1980 ([doi:10.1115/1.3149599](https://doi.org/10.1115/1.3149599)): RNEA.
- R. Featherstone, "The calculation of robot dynamics using articulated-body inertias",
  *IJRR* 2(1), 1983 ([doi:10.1177/027836498300200102](https://doi.org/10.1177/027836498300200102)): ABA.
- M. W. Walker, D. E. Orin, "Efficient dynamic computer simulation of robotic mechanisms",
  *J. Dyn. Syst. Meas. Control* 104(3), 1982 ([doi:10.1115/1.3139699](https://doi.org/10.1115/1.3139699)): CRBA.
- J. Carpentier, N. Mansard, "Analytical derivatives of rigid body dynamics algorithms", RSS 2018
  ([doi:10.15607/RSS.2018.XIV.038](https://doi.org/10.15607/RSS.2018.XIV.038)) and J. Carpentier,
  "Analytical inverse of the joint space inertia matrix", 2018
  ([hal-01790934](https://laas.hal.science/hal-01790934)): the dense analytical derivatives and inverse-mass-matrix recursions.
- Y.-L. Qiao, J. Liang, V. Koltun, M. C. Lin, "Efficient differentiable simulation of articulated bodies",
  ICML 2021 ([paper and supplement](https://proceedings.mlr.press/v139/qiao21a.html)):
  prior analytical adjoints of articulated dynamics and spatial operators.
- J. Solà, J. Deray, D. Atchuthan, "A micro Lie theory for state estimation in robotics", 2018
  ([arXiv:1812.01537](https://arxiv.org/abs/1812.01537)): the manifold/Lie-group conventions.
- J. Carpentier et al., "The Pinocchio C++ library", SII 2019
  ([doi:10.1109/SII.2019.8700380](https://doi.org/10.1109/SII.2019.8700380)): the reference implementation used
  by the comparison tests and benchmarks.
- S. Kumar, M. Simnofske, B. Bongardt, A. Müller, F. Kirchner, "Integrating Mimic Joints into Dynamics
  Algorithms: Exemplified by the Hybrid Recupera Exoskeleton", AIR 2017
  ([doi:10.1145/3132446.3134891](https://doi.org/10.1145/3132446.3134891)) and R. Kumar, S. Kumar, A. Müller,
  F. Kirchner, "Modular and Hybrid Numerical-Analytical Approach: A Case Study on Improving Computational
  Efficiency for Series-Parallel Hybrid Robots", IROS 2022
  ([doi:10.1109/IROS47612.2022.9981474](https://doi.org/10.1109/IROS47612.2022.9981474)): mimic/coupled-joint
  and series-parallel hybrid dynamics formulations motivating Articulus' mimic-joint support.
- M. Chignoli, N. Adrian, S. Kim, P. M. Wensing, "A Propagation Perspective on Recursive Forward Dynamics for
  Systems with Kinematic Loops", *IEEE Transactions on Robotics* 41, 2025, pp. 5584–5603
  ([doi:10.1109/TRO.2025.3593081](https://doi.org/10.1109/TRO.2025.3593081),
  [arXiv:2311.13732](https://arxiv.org/abs/2311.13732)): a recursive forward-dynamics formulation for
  closed-loop systems, the more general problem mimic joints are a restricted case of.
- S. Singh, R. P. Russell, P. M. Wensing, "On Second-Order Derivatives of Rigid-Body Dynamics: Theory and
  Implementation", *IEEE Transactions on Robotics* 40, 2024, pp. 2233–2253
  ([doi:10.1109/TRO.2024.3370002](https://doi.org/10.1109/TRO.2024.3370002),
  [arXiv:2302.06001](https://arxiv.org/abs/2302.06001)): analytical second-order rigid-body-dynamics
  derivatives — the kind of result GRiD's own second-order kernels build on; Articulus's analytical
  derivative support is first-order (JVP/VJP) only, included here as context for the wider analytical-
  derivatives literature this project sits alongside.

Third-party code: SLEEF (optional AVX2 sine/cosine), TinyXML2 (URDF loader), Three.js 0.160.0 (MIT, embedded in the
optional browser viewer), the CUDA toolkit (CUDA backend), and, for the optional comparison tests and benchmarks only,
Pinocchio with Eigen, Boost, urdfdom, and console_bridge.
The URDF robot descriptions under `assets/` (Unitree A1, G1, Go2; Franka Emika Panda; TALOS) are third-party
assets and remain subject to their own licenses.

## Use of AI tools

Articulus is developed with the help of LLM coding assistants, for code, tests, derivations and
documentation. We review everything they produce and take full responsibility for the code and the
mathematics. Every algorithm is checked by the test suite against finite differences, closed forms and
Pinocchio. If you find an error, please [open an issue](https://github.com/upatras-lar/articulus/issues).
Contributors may use these tools as well, under the same responsibility (see
[Contributing](CONTRIBUTING.md)).

## License

Articulus is released under the [BSD 3-Clause License](LICENSE). The third-party code and assets
listed above keep their own licenses.

<p align="center">
  <img src="docs/assets/articulus_logo_small.png" alt="Articulus logo mark" height="110">
</p>
