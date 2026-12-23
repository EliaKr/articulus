# Articulus Dynamics

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/articulus_logo_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/articulus_logo.png">
    <img src="docs/assets/articulus_logo.png" alt="Articulus Dynamics" width="760">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/upatras-lar/articulus/actions/workflows/ci.yml"><img src="https://github.com/upatras-lar/articulus/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/upatras-lar/articulus/actions/workflows/docs.yml"><img src="https://github.com/upatras-lar/articulus/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://pypi.org/project/articulus/"><img src="https://img.shields.io/pypi/v/articulus" alt="PyPI"></a>
  <a href="https://github.com/upatras-lar/articulus/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-BSD_3--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-blue" alt="C++17">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
</p>

<p align="center">
  <a href="https://lar.upatras.gr/articulus/">Docs</a> ·
  <a href="https://lar.upatras.gr/articulus/getting-started/quickstart/">Quickstart</a> ·
  <a href="https://lar.upatras.gr/articulus/benchmarks/">Benchmarks</a> ·
  <a href="https://youtu.be/jFX26gHlG_Y">Video</a> ·
  <a href="https://lar.upatras.gr/articulus/articulus_math.pdf">Math PDF</a> ·
  <a href="https://lar.upatras.gr/articulus/articulus_implementation.pdf">Implementation PDF</a>
</p>

**A dependency-light rigid-body dynamics and kinematics library that runs the same algorithm on
one robot, a SIMD-packed batch, or thousands of robots on the GPU.**

Kinematics, RNEA, ABA, CRBA, contacts, constrained dynamics, centroidal quantities, and their
closed-form analytical derivatives (dense matrices, JVPs, and VJPs) are written once in a shared
C++17 template core and adapted to scalar CPU, packed SIMD lanes, and CUDA device batches. The
public core is header-only with no mandatory dependencies.

## Highlights

- **One core, three backends.** Scalar CPU, AVX2 SIMD CPU, and CUDA share the same algorithm
  templates and robot-major `BatchState` layout, with no per-robot kernel compilation.
- **Full rigid-body suite.** Forward kinematics, frame/body/COM Jacobians and their time
  derivatives, manifold configuration ops, RNEA, ABA, CRBA, $M^{-1}$ and mass products, nonlinear
  effects, Coriolis, energies, centroidal dynamics, and joint armature/damping/friction.
- **Mimic joints everywhere, including ABA.** Real DOF folding across kinematics, RNEA, ABA, CRBA,
  and all derivatives ([Mimic joints](https://lar.upatras.gr/articulus/concepts/mimic/)).
- **Contacts & constrained dynamics.** Point and wrench contacts in RNEA/ABA, proximal and direct
  constrained ABA with Baumgarte stabilization, impulse dynamics, and the Delassus matrix.
- **Analytical derivatives on every backend.** Dense Jacobians, forward-mode JVPs (single- and
  multi-tangent), and reverse-mode VJPs for every algorithm above — including model, inertial, and
  body-placement parameter derivatives, the $O(N_b\bar{d})$ dense `joint_torque_regressor`, and
  native Log-Cholesky SPD inertias — matrix-free where possible.
- **Domain randomization & ML.** Per-robot inertias, body placements, gravity, armature, damping,
  and friction on SIMD and CUDA batches ([benchmarks](https://lar.upatras.gr/articulus/benchmarks/parameters/));
  differentiable CPU/CUDA PyTorch (`articulus.torch`) and JAX XLA FFI (`articulus.jax`) ops powered
  by the analytical JVPs and VJPs; URDF and MuJoCo XML (MJCF) loading; plus an embedded browser
  viewer in C++ and Python.
- **Derived and verified.** Ships with two full PDF guides
  ([Mathematics](https://lar.upatras.gr/articulus/articulus_math.pdf), [Implementation](https://lar.upatras.gr/articulus/articulus_implementation.pdf)),
  guided examples, and a test suite checked against physics identities, finite
  differences, and Pinocchio ([Test layout](tests/README.md)).

*Planned:* unilateral frictional contact, general closed kinematic loops, second-order derivatives,
code generation, and NEON / AVX-512 SIMD backends (see [FAQ](https://lar.upatras.gr/articulus/faq/#what-does-articulus-not-do-yet)).

## Quick start

**Install** (see [Installation](https://lar.upatras.gr/articulus/getting-started/installation/) and
[Building from source](https://lar.upatras.gr/articulus/developers/building/) for CMake options, CUDA, and dependency modes):

```sh
pip install articulus                         # Python: scalar CPU, SIMD batches, URDF/MJCF, viewer
pip install "articulus[jax]"                  # + JAX XLA FFI support (CPU SIMD)
pip install "articulus[cuda13]"               # + CUDA 13 plugin (or articulus[cuda12])
pip install "articulus[cuda13]" "jax[cuda13]" # + CUDA 13 + JAX GPU (or cuda12)
```

**Python, PyTorch & JAX:**

```python
import numpy as np
import articulus as arti

model = arti.load_urdf("robot.urdf")            # add free_floating_base=True for mobile robots
q, v, a = arti.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
tau = arti.rnea(model, q, v, a)                 # inverse dynamics
a2 = arti.aba(model, q, v, tau)                 # forward dynamics

# Batched differentiable dynamics in PyTorch (CPU or CUDA tensors):
import torch, articulus.torch as at
q_b = torch.zeros(256, model.nq, dtype=torch.float64, requires_grad=True)
v_b = torch.zeros(256, model.nv, dtype=torch.float64)
tau_b = torch.ones(256, model.nv, dtype=torch.float64)
at.aba(model, q_b, v_b, tau_b).sum().backward() # q_b.grad from the analytical VJP

# Or in JAX via native XLA FFI (CPU SIMD or CUDA, composable with jit/vmap/grad/lax.scan):
import jax, jax.numpy as jnp, articulus.jax as aj
grad_fn = jax.jit(jax.grad(lambda q, v, tau: aj.aba(model, q, v, tau).sum(), argnums=(0, 1, 2)))
dq, dv, dtau = grad_fn(jnp.zeros((256, model.nq)), jnp.zeros((256, model.nv)), jnp.ones((256, model.nv)))
```

**C++** (header-only core; link `articulus::io` for URDF/MJCF loading):

```cpp
#include <articulus/articulus.hpp>
#include <articulus/io/urdf.hpp>

const auto model = articulus::urdf::load_file("robot.urdf");
articulus::Workspace<double> workspace(model);
std::vector<double> q(model.nq(), 0.0), v(model.nv(), 0.0), a(model.nv(), 0.0), tau(model.nv());
articulus::rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
articulus::aba(model, workspace, q.data(), v.data(), tau.data(), a.data());
```

**Build & test from source:**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

For batched SIMD/CUDA loops, floating-base `Configuration`s, contacts, and training loops, see the
[tutorials](https://lar.upatras.gr/articulus/tutorials/), [guides](https://lar.upatras.gr/articulus/guides/), and
[guided examples](https://lar.upatras.gr/articulus/examples/) (e.g.
[Example 10](https://lar.upatras.gr/articulus/examples/10_pytorch_domain_randomized_learning/) for randomized BPTT).

## Feature comparison

| | Articulus | [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | [Bard](https://github.com/YueWang996/bard-pytorch-dynamics) | [GRiD](https://github.com/A2R-Lab/GRiD) | [frax](https://github.com/StanfordASL/frax) |
|---|:---:|:---:|:---:|:---:|:---:|
| Header-only C++ core | ✅ | ✅ (optionally precompiled) | ❌ (Python/PyTorch) | ❌ | ❌ (Python/JAX) |
| Zero mandatory third-party dependencies | ✅ | ❌ (Eigen, Boost) | ❌ (PyTorch) | ❌ (CUDA toolkit, codegen tool) | ❌ (JAX, NumPy) |
| Requires per-robot kernel compilation | ❌ | ❌ | ❌ | ✅ (generates and `nvcc`-compiles a kernel per URDF) | ⚠️ (automatic: XLA traces and JIT-compiles each robot and batch shape on first call) |
| CPU batch | ✅ (SIMD lanes)* | ❌ | ✅ (Torch) | ❌ (GPU only) | ✅ (JAX `vmap`) |
| GPU batch | ✅ (CUDA; needs the CUDA toolkit, no per-robot compile step) | ❌ | ✅ (Torch; needs a CUDA-enabled PyTorch) | ✅ (CUDA; needs a per-robot generated/compiled kernel) | ✅ (JAX; needs a CUDA-enabled `jaxlib`) |
| ML lib integration | ✅ PyTorch (`articulus.torch`) & JAX (`articulus.jax`, XLA FFI) — optional; analytical JVPs/VJPs on CPU SIMD and CUDA | ❌ | ✅ PyTorch (written in PyTorch) | ✅ PyTorch and JAX (optional; custom ops that build the dense Jacobian in each backward) | ✅ JAX (written in JAX) |
| Autodiff integration | ✅ PyTorch & JAX (`jit`/`vmap`/`jvp`/`vjp`/`grad`/`lax.scan`, optional; analytical JVPs/VJPs on CPU SIMD and CUDA) | ✅ Through [CppAD](https://github.com/coin-or/CppAD) and/or [CasADi](https://web.casadi.org/) | ✅ Through PyTorch (written in PyTorch) | ✅ Through PyTorch and JAX (optional; custom ops that build the dense Jacobian in each backward) | ✅ Through JAX (written in JAX) |
| Floating base | ✅ | ✅ | ✅ | ✅ | ✅ |
| RNEA · ABA · CRBA | ✅ | ✅ | ✅ | ✅ | ⚠️ RNEA and CRBA; forward dynamics by CRBA and a dense solve, no ABA |
| Closed-form analytical derivatives | ✅ | ✅ | ❌ (PyTorch autodiff instead) | ✅ | ❌ (JAX autodiff instead) |
| Mimic joints, every algorithm incl. ABA | ✅ | ⚠️ not for ABA | ❌ | ✅ | ❌ |
| URDF & MJCF loading | ✅ (optional, both) | ✅ (optional, both) | ✅ (URDF) | ✅ (URDF, drives per-robot codegen) | ✅ (URDF) |

\* The CPU SIMD backend uses SLEEF for vectorized transcendentals, but SLEEF (when not installed)
is fetched, built, and statically embedded during the Articulus build itself: there is nothing to install separately
and no shared SLEEF runtime library to ship.

Pinocchio, Bard, frax, and GRiD are the four libraries Articulus is continuously tested and
benchmarked against (see [Benchmarks](#benchmarks)). Articulus's CUDA backend uses generic
multi-regime kernels that read any model's data at runtime, so it carries no per-robot compilation
step — unlike GRiD, whose GPU speed comes from generating and compiling a bespoke kernel per URDF.
Articulus does not (yet) have a code-generation path of its own on either backend.

## Benchmarks

Snapshot from [the benchmark report](https://lar.upatras.gr/articulus/benchmarks/) at **4,096 robots** (treat as
directional; `> 1.00x` means Articulus is faster). `P` is Pinocchio / Articulus on one robot and
one thread; batched columns compare against the fastest of 1, 8, and 16 CPU threads (double
precision).

| Algorithm | vs Pinocchio (`P`) | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2.34x – 2.79x | 3.42x – 4.56x | 1.48x – 1.81x | 2.23x – 2.44x | 0.88x – 1.06x | 5.73x – 10.68x | 2.55x – 4.61x |
| ABA | 1.73x – 2.13x | 2.22x – 2.73x | 1.25x – 1.57x | 1.52x – 1.73x | 0.86x – 1.07x | 1.99x – 7.50x | 1.14x – 4.50x |
| CRBA | 1.43x – 2.20x | 0.78x – 1.47x | 0.61x – 1.16x | 0.78x – 1.14x | 0.62x – 1.16x | 2.07x – 3.58x | 1.15x – 3.87x |

- **vs Pinocchio:** scalar RNEA/ABA are 1.73x–2.79x faster (CRBA 1.43x–2.20x, $M^{-1}$ 0.83x–1.42x);
  packed SIMD leads at both 128 and 4,096 robots, and multi-regime single-precision CUDA extends
  the lead further at large batches (up to 10.68x on RNEA and 7.50x on ABA at 4,096 robots).
- **vs frax, Bard & GRiD (single calls):** faster than frax on every CPU cell and on large GPU
  batches, ahead of Bard across every measured cell, and matching or beating GRiD's per-robot
  generated kernels across every batch size in aggregate with runtime-loaded multi-regime CUDA
  kernels (51/96 `f32` cells at `B = 1`, 52/96 at `B = 128`, 78/96 at `B = 512`, 80/96 at
  `B = 4,096`, and 95/96 `f64` cells at `B = 4,096`, plus leading on VJPs across almost every
  batch).
- **Whole problems** (rollouts, constrained contact sim, domain randomization, trajectory
  optimization, BPTT, differentiable IK): split by surface across C++, Python, PyTorch, and JAX —
  Articulus leads Pinocchio C++/Python across CPU batches, leads GRiD C++ in 112/115 GPU cells
  (median 2.17x), leads Bard everywhere, and beats frax end-to-end inside `jax.jit` +
  `jax.lax.scan` via XLA FFI.

Full tables, 128-robot results, Python/PyTorch/JAX overhead, autodiff memory, per-robot parameter
overhead, and reproduction commands:
[Individual algorithms](https://lar.upatras.gr/articulus/benchmarks/algorithms/) ·
[Whole problems](https://lar.upatras.gr/articulus/benchmarks/problems/) ·
[Python, PyTorch & JAX overhead](https://lar.upatras.gr/articulus/benchmarks/overhead/) ·
[Autodiff memory & JVP vs VJP](https://lar.upatras.gr/articulus/benchmarks/ad_memory/) ·
[Per-robot parameters](https://lar.upatras.gr/articulus/benchmarks/parameters/) ·
[Running the benchmarks](https://lar.upatras.gr/articulus/benchmarks/running/).

## Documentation

Browse the [documentation site](https://lar.upatras.gr/articulus/) (sources in [`docs/`](docs/index.md)):

- **Learn & use:** [Getting started](https://lar.upatras.gr/articulus/getting-started/installation/),
  [Tutorials (C++, Python, PyTorch, JAX, CUDA)](https://lar.upatras.gr/articulus/tutorials/),
  [Topic guides](https://lar.upatras.gr/articulus/guides/),
  [Differentiation](https://lar.upatras.gr/articulus/differentiation/),
  [Concepts](https://lar.upatras.gr/articulus/concepts/workspaces/), and
  [FAQ](https://lar.upatras.gr/articulus/faq/).
- **Examples & benchmarks:** [Guided examples (C++, Python, PyTorch, JAX)](https://lar.upatras.gr/articulus/examples/)
  and the [benchmark report](https://lar.upatras.gr/articulus/benchmarks/).
- **Course & PDFs:** [*Robot dynamics from scratch*](https://lar.upatras.gr/articulus/mathematics/)
  (12-lesson NumPy course), [Algorithms & references](https://lar.upatras.gr/articulus/mathematics/algorithms/),
  [Mathematics and Algorithms](https://lar.upatras.gr/articulus/articulus_math.pdf) ([.tex](docs/articulus_math.tex)),
  and the [Implementation Guide](https://lar.upatras.gr/articulus/articulus_implementation.pdf)
  ([.tex](docs/articulus_implementation.tex)).
- **Reference & development:** [Python API](https://lar.upatras.gr/articulus/reference/python/) and
  [C++ API](https://lar.upatras.gr/articulus/reference/) references,
  [Developer guide](https://lar.upatras.gr/articulus/developers/),
  [Testing](https://lar.upatras.gr/articulus/developers/testing/), and
  [Contributing](CONTRIBUTING.md).

## References and acknowledgments

Articulus builds on established rigid-body dynamics algorithms (Featherstone's spatial-vector
formulation, RNEA, ABA, CRBA, and analytical derivative recursions) and develops matrix-free
analytical JVP and VJP recursions shared across scalar CPU, SIMD, and CUDA. Every derivation cites
its sources in [Mathematics and Algorithms](https://lar.upatras.gr/articulus/articulus_math.pdf)
([docs/references.bib](docs/references.bib)).

<details>
<summary>Key references</summary>

- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008
  ([doi:10.1007/978-1-4899-7560-7](https://doi.org/10.1007/978-1-4899-7560-7)): spatial-vector
  formulation and ABA/CRBA/RNEA recursions.
- J. Y. S. Luh, M. W. Walker, R. P. C. Paul, "On-line computational scheme for mechanical
  manipulators", *J. Dyn. Syst. Meas. Control* 102(2), 1980
  ([doi:10.1115/1.3149599](https://doi.org/10.1115/1.3149599)): RNEA.
- R. Featherstone, "The calculation of robot dynamics using articulated-body inertias", *IJRR*
  2(1), 1983 ([doi:10.1177/027836498300200102](https://doi.org/10.1177/027836498300200102)): ABA.
- M. W. Walker, D. E. Orin, "Efficient dynamic computer simulation of robotic mechanisms", *J. Dyn.
  Syst. Meas. Control* 104(3), 1982
  ([doi:10.1115/1.3139699](https://doi.org/10.1115/1.3139699)): CRBA.
- J. Carpentier, N. Mansard, "Analytical derivatives of rigid body dynamics algorithms", RSS 2018
  ([doi:10.15607/RSS.2018.XIV.038](https://doi.org/10.15607/RSS.2018.XIV.038)) and J. Carpentier,
  "Analytical inverse of the joint space inertia matrix", 2018
  ([hal-01790934](https://laas.hal.science/hal-01790934)): dense analytical derivatives and $M^{-1}$
  recursions.
- Y.-L. Qiao, J. Liang, V. Koltun, M. C. Lin, "Efficient differentiable simulation of articulated
  bodies", ICML 2021 ([paper and supplement](https://proceedings.mlr.press/v139/qiao21a.html)):
  prior analytical adjoints of articulated dynamics and spatial operators.
- J. Solà, J. Deray, D. Atchuthan, "A micro Lie theory for state estimation in robotics", 2018
  ([arXiv:1812.01537](https://arxiv.org/abs/1812.01537)): manifold/Lie-group conventions.
- J. Carpentier et al., "The Pinocchio C++ library", SII 2019
  ([doi:10.1109/SII.2019.8700380](https://doi.org/10.1109/SII.2019.8700380)): reference
  implementation for comparison tests and benchmarks.
- S. Kumar et al., "Integrating Mimic Joints into Dynamics Algorithms", AIR 2017
  ([doi:10.1145/3132446.3134891](https://doi.org/10.1145/3132446.3134891)) and R. Kumar et al.,
  "Modular and Hybrid Numerical-Analytical Approach...", IROS 2022
  ([doi:10.1109/IROS47612.2022.9981474](https://doi.org/10.1109/IROS47612.2022.9981474)): mimic /
  coupled-joint dynamics.
- M. Chignoli, N. Adrian, S. Kim, P. M. Wensing, "A Propagation Perspective on Recursive Forward
  Dynamics for Systems with Kinematic Loops", *IEEE T-RO* 41, 2025
  ([doi:10.1109/TRO.2025.3593081](https://doi.org/10.1109/TRO.2025.3593081),
  [arXiv:2311.13732](https://arxiv.org/abs/2311.13732)): recursive forward dynamics for closed-loop
  systems.
- S. Singh, R. P. Russell, P. M. Wensing, "On Second-Order Derivatives of Rigid-Body Dynamics:
  Theory and Implementation", *IEEE T-RO* 40, 2024
  ([doi:10.1109/TRO.2024.3370002](https://doi.org/10.1109/TRO.2024.3370002),
  [arXiv:2302.06001](https://arxiv.org/abs/2302.06001)): wider analytical-derivatives literature
  context (Articulus computes first-order derivatives only).

</details>

Third-party code: SLEEF (optional AVX2 sine/cosine), TinyXML2 (URDF/MJCF loaders), vendored XLA FFI
headers (Apache 2.0, header-only, used for optional `articulus.jax` with no build-time JAX
dependency), Three.js 0.160.0 (MIT, embedded in the optional browser viewer), the CUDA toolkit
(CUDA backend), and, for the optional comparison tests and benchmarks only, Pinocchio with Eigen,
Boost, urdfdom, and console_bridge. The URDF robot descriptions under `assets/` (Unitree A1, G1,
Go2; Franka Emika Panda; TALOS) are third-party assets and remain subject to their own licenses.

## Authors

Articulus is developed at the [Laboratory of Automation and Robotics (LAR)](https://lar.upatras.gr/)
of the University of Patras by:

- Konstantinos Chatzilygeroudis ([@costashatz](https://github.com/costashatz), <costashatz@upatras.gr>)

## Citing

If you use Articulus in your work, please cite it as

```bibtex
@misc{chatzilygeroudis2026articulus,
  author       = {Chatzilygeroudis, Konstantinos},
  title        = {{Articulus Dynamics: A Dependency-Light Rigid-Body Dynamics Library for Scalar CPU, SIMD, and CUDA}},
  year         = {2026},
  howpublished = {\url{https://github.com/upatras-lar/articulus}},
  note         = {Software}
}
```

## Development status

Articulus is under active alpha development (`v0.x`). While most of the C++17 and Python APIs,
build system, and documentation are not expected to change drastically, breaking changes may still
occur before version 1.0 as we refine the interfaces and restructure to improve performance.

## License

Articulus is released under the [BSD 3-Clause License](LICENSE). The third-party code and assets
listed above keep their own licenses.

<p align="center">
  <img src="docs/assets/articulus_logo_small.png" alt="Articulus logo mark" height="110">
</p>
