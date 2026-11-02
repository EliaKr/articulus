# Articulus Dynamics

<p align="center">
  <img src="docs/assets/articulus_logo.png" alt="Articulus Dynamics" width="760">
</p>

**A dependency-light rigid-body dynamics and kinematics library that runs the same algorithm on
one robot, a SIMD-packed batch, or thousands of robots on the GPU.**

Forward/inverse kinematics, RNEA, ABA, CRBA, and their closed-form analytical derivatives are
written once, in a shared template core, and adapted to three execution contexts — ordinary
scalar CPU, packed SIMD lanes, and CUDA device batches — instead of being maintained as three
separate implementations. The public core API is header-only, with no mandatory dependencies.

## Why Articulus

- **One implementation, three backends.** Scalar CPU, SIMD CPU, and CUDA share the same
  algorithm templates and the same `BatchState` layout; a fix or a new algorithm lands on every
  backend at once.
- **Faster than Pinocchio before batching even starts.** Scalar-CPU RNEA/ABA beat Pinocchio by
  roughly 1.5–2.2x on the benchmarked models; SIMD and CUDA stack another 1.8x–69x on top,
  depending on the algorithm and precision (see [Benchmarks](#benchmarks)).
- **Mimic joints that work on every algorithm, including ABA.** Real DOF folding for mimic
  joints across kinematics, RNEA, ABA, CRBA, and their derivatives — a gap even Pinocchio's own
  ABA has (its mimic-joint path is an unimplemented stub that silently no-ops in a release
  build; see [docs/core.md](docs/core.md#mimic-joints)).
- **Analytical derivatives on every backend**, not only on the scalar reference path.
- **Usable from PyTorch.** The optional `articulus.torch` module exposes batched dynamics as
  differentiable operations on CPU and CUDA tensors, with gradients from the analytical VJPs rather
  than from tracing the computation in PyTorch.
- **A real browser viewer**, in C++ and Python, for visually debugging single- or multi-robot
  scenes.
- **Checked against Pinocchio continuously**, through an extensive comparison test suite rather
  than a one-off script.

## Feature comparison

| | Articulus | [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | [Bard](https://github.com/YueWang996/bard-pytorch-dynamics) | [GRiD](https://github.com/A2R-Lab/GRiD) |
|---|:---:|:---:|:---:|:---:|
| Header-only C++ core | ✅ | ✅ (optionally precompiled) | ❌ (Python/PyTorch) | ❌ |
| Zero mandatory third-party dependencies | ✅ | ❌ (Eigen, Boost) | ❌ (PyTorch) | ❌ (CUDA toolkit, codegen tool) |
| Requires per-robot kernel compilation | ❌ | ❌ | ❌ | ✅ (generates and `nvcc`-compiles a kernel per URDF) |
| CPU batch | ✅ (SIMD lanes)* | ❌ | ✅ (Torch) | ❌ (GPU only) |
| GPU batch | ✅ (CUDA; needs the CUDA toolkit, no per-robot compile step) | ❌ | ✅ (Torch; needs a CUDA-enabled PyTorch) | ✅ (CUDA; needs a per-robot generated/compiled kernel) |
| PyTorch autograd | ✅ (optional; custom ops with analytical VJPs, on CPU and CUDA tensors) | ❌ | ✅ (written in PyTorch) | ✅ (optional; custom ops that build the dense Jacobian in each backward; also JAX) |
| Floating base | ✅ | ✅ | ✅ | ✅ |
| RNEA · ABA · CRBA | ✅ | ✅ | ✅ | ✅ |
| Closed-form analytical derivatives | ✅ | ✅ | ❌ (autograd instead) | ✅ |
| Mimic joints, every algorithm incl. ABA | ✅ | ⚠️ not for ABA | ❌ | ✅ |
| URDF loading | ✅ (optional) | ✅ (optional) | ✅ | ✅ (drives the per-robot codegen) |

\* The CPU SIMD backend uses SLEEF for vectorized transcendentals, but SLEEF is fetched, built,
and statically embedded during the Articulus build itself: there is nothing to install separately
and no shared SLEEF runtime library to ship.

Pinocchio, Bard, and GRiD are the three libraries Articulus is continuously tested and benchmarked
against (see [Benchmarks](#benchmarks)); the mimic-joint row reflects a real discrepancy found
and documented while building this project's own Pinocchio comparison tests, not a general
claim about Pinocchio. Articulus' CUDA backend is a single generic kernel that reads any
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

With PyTorch installed, `articulus.torch` provides `aba`, `rnea`, `mass_matvec`,
`inverse_mass_matvec`, frame poses, velocities and accelerations, and the center of mass on
`(batch, dims)` tensors, CPU or CUDA, plus differentiable SE(3), SO(3) and SE(2) poses:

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
`BatchState` layout; see [docs/usage.md](docs/usage.md) and [docs/python.md](docs/python.md).
Fourteen guided examples, identical in both languages, cover the basics through SIMD/CUDA
batches, a multi-robot viewer, and the analytical-derivative APIs (see [docs/examples.md](docs/examples.md)).

## Benchmarks

The numbers below are a snapshot from the reproducible methodology in
[docs/benchmarks.md](docs/benchmarks.md) (which has the full tables, every model/pose combination,
and run-to-run variability); treat them as directional, not a guarantee for your own hardware.
Speed-up convention: `P` is Pinocchio time / Articulus scalar-CPU time, `S` is scalar-CPU /
Articulus SIMD time, `C64`/`C32` are scalar-CPU / Articulus CUDA time in double/float. Values
above `1.00x` mean Articulus is faster.

| Algorithm | vs Pinocchio (`P`) | SIMD vs scalar (`S`) | CUDA f64 (`C64`) | CUDA f32 (`C32`) |
|---|---:|---:|---:|---:|
| RNEA | 1.85x – 2.20x | 1.96x – 2.39x | 18.27x – 20.30x | 41.88x – 68.65x |
| ABA | 1.47x – 1.65x | 1.80x – 1.89x | 17.28x – 19.43x | 24.23x – 25.77x |
| CRBA | 0.91x – 1.22x | 0.76x – 1.88x | 12.47x – 17.32x | 27.74x – 42.65x |

CRBA on scalar CPU is roughly on par with Pinocchio rather than a clean win (see
[docs/crba_performance_investigation.md](docs/crba_performance_investigation.md) for that story);
RNEA and ABA are already ahead before SIMD or CUDA get involved, and both backends add a further
order of magnitude on top of all three.

Optional cross-library comparisons are also in `scripts/benchmarks/`: against
[Bard](https://github.com/YueWang996/bard-pytorch-dynamics) in `bard_benchmark.py`, and against
[GRiD](https://github.com/A2R-Lab/GRiD) (RNEA/ABA/CRBA/Minv, fed Articulus's own Go2/G1 URDFs so
both libraries load byte-identical models) in `grid_benchmark.py`; see
[docs/benchmarks.md](docs/benchmarks.md#running-the-benchmark-executables-directly) for the exact
invocations and [Cross-library comparisons](docs/benchmarks.md#cross-library-comparisons) for the
results: Articulus is ahead of Bard in all but one cell at every batch size (the G1 double-precision
Jacobian on the CPU at 4096 robots) and, from about 1024 robots, of GRiD on RNEA, ABA and Minv, with
CRBA level; GRiD's per-robot-parallel kernels are faster on small GPU batches.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Everything else — building the examples, the CUDA and viewer backends, installing and using the
CMake package, formatting, benchmark CLI flags, the dependency-resolution modes
(`AUTO`/`FETCH`/`PREBUILT`), the private dependency cache, and the optional Pinocchio comparison
tests — is in [docs/build.md](docs/build.md).

## Documentation

| Doc | Covers |
|---|---|
| [docs/usage.md](docs/usage.md) | Step-by-step API guide: one robot, a SIMD batch, a CUDA batch |
| [docs/examples.md](docs/examples.md) | The fourteen guided C++/Python examples, one page each in `docs/examples/` |
| [docs/python.md](docs/python.md) | The Python bindings |
| [docs/build.md](docs/build.md) | Every build option, backend, and dependency mode |
| [docs/core.md](docs/core.md) | Implementation contracts: frames, storage layouts, manifolds, limits |
| [docs/developers.md](docs/developers.md) | Architecture, conventions, extension workflow, testing checklist |
| [docs/errors.md](docs/errors.md) | The exception taxonomy and invalid-input rules |
| [docs/benchmarks.md](docs/benchmarks.md) | Full benchmark methodology and tables |
| [docs/crba_performance_investigation.md](docs/crba_performance_investigation.md) | Profiling CRBA against Pinocchio |
| [docs/articulus_math.pdf](docs/articulus_math.pdf) ([.tex](docs/articulus_math.tex)) | Mathematics and algorithms: conventions and derivations |
| [docs/articulus_implementation.pdf](docs/articulus_implementation.pdf) ([.tex](docs/articulus_implementation.tex)) | Implementation guide: architecture, backends, verification, performance |

Public headers carry Doxygen comments; `docs/developers.md` covers generating the HTML reference.

## References and acknowledgments

Articulus implements established rigid-body dynamics algorithms; it does not claim new ones.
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
  ([hal-01790934](https://laas.hal.science/hal-01790934)): the derivative and inverse-mass-matrix recursions.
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

Third-party code: SLEEF (optional AVX2 sine/cosine), TinyXML2 (URDF loader), the CUDA toolkit (CUDA backend), and,
for the optional comparison tests and benchmarks only, Pinocchio with Eigen, Boost, urdfdom, and console_bridge.
The URDF robot descriptions under `assets/` (Unitree A1, G1, Go2; Franka Emika Panda; TALOS) are third-party
assets and remain subject to their own licenses.

## License

Articulus is released under the [BSD 3-Clause License](LICENSE). The third-party code and assets
listed above keep their own licenses.

<p align="center">
  <img src="docs/assets/articulus_logo_small.png" alt="Articulus logo mark" height="110">
</p>
