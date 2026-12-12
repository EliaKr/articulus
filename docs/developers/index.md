# Developer guide

These pages are for people changing Articulus itself. It explains the
invariants that the public API exposes, the algorithmic choices behind the
implementation, and the workflow for adding a joint, an algorithm, or a new
execution backend.

It is intentionally complementary to the other documents:

* the [Tutorials](../tutorials/index.md) and [Guides](../guides/index.md) are the application-facing, runnable API documentation;
* the [Concepts](../concepts/workspaces.md) pages are the compact contract for workspaces, layouts, frames,
  backends, mimic joints and precision;
* [Errors and invalid input](../guides/errors.md) defines invalid-input and exception behavior.
* [articulus_math.pdf](../articulus_math.pdf) (with the bibliography of scientific and software references in
  `references.bib`) gives the mathematical derivations and notation, and
  [articulus_implementation.pdf](../articulus_implementation.pdf) explains how the code realises them.
* the [Benchmarks](../benchmarks/index.md) record performance methodology and measured
  tradeoffs.

When these documents disagree with an implementation, treat the tests and
the public-header behavior as the immediate truth, then update the contract
documents as part of the same change. A convention that is only present in a
developer's memory is not a maintainable convention.

## The developer pages

| Page | What it covers |
|---|---|
| [Contributing](contributing.md) | how a change gets in, and the review checklist |
| [Building](building.md) | build options, dependencies, presets |
| [Testing](testing.md) | the test suites, validation, and the testing strategy |
| [Architecture](architecture.md) | the layers, the shared core, backend specializations, and why the implementation is shaped this way |
| [Conventions](conventions.md) | model invariants, coordinate layouts, and the mathematical conventions |
| [Extending Articulus](extending.md) | adding a joint, a scalar algorithm, SIMD and CUDA support |
| [Implementation notes](internals.md) | per-robot parameters, mimic joints and the bindings, inside |
| [Documentation](documentation.md) | how the site, the API reference and the PDFs are built and written |
| [Mathematics and implementation guides](guides.md) | the two PDF documents |

## What the project is optimizing for

Articulus is a rigid-body kinematics and dynamics library for workloads where
the same robot model is evaluated repeatedly:

* a control loop evaluating one robot on the CPU;
* a small-to-medium set of independent robots evaluated with CPU SIMD; or
* a large set of independent robots evaluated on a CUDA device.

The central performance assumptions are therefore:

1. the model is static during evaluation;
2. topology, coordinate offsets, sparsity, and constant joint data are known
   before the hot loop;
3. a workspace can be allocated once and reused;
4. each evaluation has no intentional heap allocation;
5. independent robots do not exchange information inside a kinematics or
   dynamics call; and
6. callers who need runtime input checking can enable it, while trusted
   release builds do not pay for repeated checks.

These assumptions explain much of the API. `Model` owns static structure,
`Workspace` owns mutable scratch for one robot, `simd::Batch` packs independent
robots, and `cuda::Batch` keeps the equivalent state and scratch on the
device. The algorithms are expressed once in `algorithm/detail/core`; public
backend wrappers adapt storage, validation, and scheduling.

## Repository map

The useful navigation path is:

```text
include/articulus/
  math/                 fixed-size vectors, matrices, numerical policy
  manifold/             SO(2), SO(3), SE(2), SE(3), quaternion operations
  spatial/               motion, force, transform, inertia, references
  model/                 joints, bodies, frames, topology, limits
  algorithm/             scalar public algorithms and reusable workspaces
    detail/core/         equation-level, backend-independent recursions
    detail/              scalar context and storage adapters
    simd/                packed CPU public entry points and contexts
    cuda/                CUDA public entry points
  batch/                 shared batch state and SIMD/CUDA containers
  io/                    optional URDF and MJCF interfaces
  viz/                   optional viewer interface

src/
  urdf.cpp, mjcf.cpp     optional TinyXML2 URDF and MJCF implementations
  simd/math.cpp          optional private SLEEF bridge
  cuda/*.cu              CUDA kernels and explicit template instantiations
  viz/                   optional viewer implementation

tests/
  core/                   scalar contracts, numerical checks, allocations
  simd/                   packed-layout and backend-equivalence checks
  cuda/                   device/backend checks when CUDA is enabled
  structural/             topology and model invariants
  io/                     URDF and MJCF loader behavior and fixture models
  assets/                 scalar tests on the repository robot assets
  viz/                    optional browser viewer tests
  install/                installed-package consumer CMake smoke test
  support/                shared test fixtures and comparison helpers
  pinocchio/              optional reference comparisons

docs/                     the documentation site (zensical.toml at the root)
  index.md                home page
  getting-started/        installation and quickstart
  tutorials/              the 101 lessons; their programs in tutorials/code/
  guides/                 topic guides (Python and C++ side by side)
  differentiation/        dense derivatives, JVPs, VJPs
  concepts/               workspaces, layouts, frames, backends, mimic joints, precision
  mathematics/            Robot dynamics from scratch course (code in mathematics/code/)
  examples/               one walkthrough per guided example
  benchmarks/             the benchmark report (tables generated by make_tables.py)
  faq.md                  frequently asked questions
  developers/             these pages: contributing, building, testing, architecture, ...
  Doxyfile, reference/    C++ API reference (reference/cpp/ via scripts/doxygen/) and Python API reference (reference/python/ via scripts/prepare_python_docs.py)
  articulus_math.tex            mathematics and algorithms (chapters in math/)
  articulus_implementation.tex  implementation guide (chapters in implementation/)
```

The `detail` namespace is not a second public API. It is where the public
functions assemble contexts and where the shared recursions live. A change to
an internal context should normally be made together with all three adapters
(scalar, SIMD, and CUDA), unless the change is explicitly backend-specific.
