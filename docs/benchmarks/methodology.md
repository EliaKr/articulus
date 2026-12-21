# Methodology

This page documents what the benchmark suite measures, how each library is driven, what fairness
safeguards and cutoffs are enforced, and where structural or environment limitations remain.

## Fairness principles

- **Identical models and inputs.** Every library loads the same URDF files (with the same
  fixed-joint merging policy) and evaluates the same per-robot states, tangents, cotangents, and
  problem parameters.
- **Verified outputs before timing.** Individual-algorithm rows cross-check outputs or robot-0
  checksums across every backend and batch size; whole-problem rows save outputs at `B = 1, 16, 200`
  and verify numerical agreement against Articulus `double` before results are accepted.
- **Each library on its own fastest documented path.** No library is forced through a slow wrapper:
  JAX/XLA compilation, PyTorch tracing, CUDA graph capture, and workspace allocation all run
  **untimed** before measurement starts.
- **Medians over processes, never cherry-picked minimums.** C++ and Python-overhead cells report the
  median over separate OS processes so memory placement and thread scheduling variance are visible
  (full percentiles are published in `docs/benchmarks_data.csv`).
- **Matched compute vs end-to-end accounting.** GPU timings always separate `compute` (inputs
  resident on device, outputs left on device) from `end-to-end` (host-to-device + compute +
  device-to-host). Host backends are timed `compute` only because inputs and outputs already live in
  host memory.
- **Multi-surface C++, Python, PyTorch, and JAX parity.** Every library that exposes a direct C++/CUDA API
  (**Articulus**, **Pinocchio**, **GRiD**) is benchmarked on **both** its pure C++/CUDA path (zero
  Python/PyTorch dispatch) **and** its Python/PyTorch/JAX surfaces, across both individual algorithms and
  whole problems. Python-only libraries (**frax** on JAX, **Bard** on PyTorch) are benchmarked on
  their Python path. For Articulus, native Python bindings (`articulus.batch` / `articulus.cuda`),
  the PyTorch autograd layer (`articulus.torch`), and the JIT-compiled JAX XLA FFI layer
  (`articulus.jax`) are reported separately because they carry distinct dispatch costs, and each
  shared row is measured **once** and reused across both the cross-library tables and
  [Python, PyTorch & JAX overhead](overhead.md).

## Models, poses, and batch sizes

### Robots and URDF policy

Four robots from the repository's URDF assets are benchmarked (the Panda and TALOS robots are
described in Haddadin et al., *IEEE RAM* 29(2), 2022, and Stasse et al., Humanoids 2017; full
references are in [articulus_math.pdf](../articulus_math.pdf)):

| Model | Base variants (individual ops) | Whole-problem base | Mimic handling |
|---|---|---|---|
| **Panda** | fixed (`panda`), fixed w/ mimic (`panda-mimic`) | fixed | `panda_no_mimic.urdf` strips finger mimic tags so every library has identical free coordinates; `panda-mimic` enforces the mimic joint (Articulus, Pinocchio where supported, GRiD) |
| **Go2** | fixed (`go2`), floating (`go2-floating`) | fixed (`sim`, `sim_dr`, `bptt`), floating (`sim_contacts`, `trajopt_*`, `ik`) | no mimic joints |
| **G1** | fixed (`g1`), floating (`g1-floating`) | fixed (`sim`, `sim_dr`, `bptt`), floating (`sim_contacts`, `trajopt_*`, `ik`) | no mimic joints |
| **Talos** | fixed (`talos`), floating (`talos-floating`) | fixed (`sim`, `sim_dr`, `bptt`), floating (`sim_contacts`, `trajopt_*`, `ik`) | `talos_no_mimic.urdf` strips hand mimic tags (`scripts/benchmarks/strip_mimic.py`) |

- **Fixed-joint merging (`--merge-fixed on`).** Matches Pinocchio's standard URDF loader: fixed
  joints are folded into their parent articulated body (shifting and combining link inertias) while
  retaining fixed-link names as queryable frames.
- **Mimic overhead reference.** On Panda (scalar CPU, neutral pose), enforcing the finger mimic
  relation changes RNEA `473 → 487 ns`, ABA `1,158 → 1,580 ns`, CRBA `435 → 528 ns`, and `Minv`
  `1,033 → 1,765 ns`; non-mimic models are unaffected.

### Poses, batch sizes, and precision

- **Batch sizes:** `1, 16, 64, 128, 200, 512, 1024, 2000, 4096` (`200` and `2000` are deliberately
  non-powers of two to expose tail-wave / SIMD-tail behavior). Algorithm tables highlight `1`, `128`,
  and `4,096` in tabs and include all 9 sizes in the sweep tabs, figures, and
  `docs/benchmarks_data.csv`.
- **Precision:** All CPU benchmarks run in **`double` (`float64`)** for every library (`frax` with
  `jax_enable_x64=True`). All GPU benchmarks run in both **`float` (`float32`)** and **`double`
  (`float64`)**. For `frax` on GPU, `JAX_DEFAULT_MATMUL_PRECISION=float32` is set so matmuls use
  IEEE float32 rather than silently downcasting to TF32.
- **Input states (`--pose all`):**
  - **`nominal`:** all robots share the named pose (`standing` for Go2, `neutral` otherwise), while
    velocities, accelerations, and torques vary deterministically by robot index
    ($v_i = 0.2\cos(0.4(i+1)-s)$, $a_i = 0.1\sin(0.3(i+1)+s)$, $\tau_i = 0.15\cos(0.2(i+1)+s)$ with
    $s = (\text{robot} \bmod 1024 + 1) / 1025$).
  - **`random` (`--seed N`):** every robot gets an independent valid random manifold configuration
    within joint limits and $v, a, \tau \sim \mathcal{U}[-1, 1]$.
  - A robot's input depends only on its index and seed, never on the batch size, so robot 0 is
    identical across single-robot and batched runs on every backend.

## Benchmark suites and coverage

### 1. Individual algorithms

Timed by `articulus_benchmarks` and `articulus_cuda_benchmarks` (`run_benchmarks.sh --profile publish`)
for Articulus C++ and Pinocchio C++, by `benchmarks/cuda/grid_single_op.cu` (`run_grid_cpp.py`,
invoked by `run_cross_library.sh`) for GRiD C++/CUDA, and by `scripts/benchmarks/cross_library.py`
(`run_cross_library.sh`) for Articulus native Python (`articulus.batch` / `articulus.cuda`),
Articulus PyTorch (`articulus.torch`), Articulus JAX (`articulus.jax`, JIT-compiled XLA FFI),
Pinocchio Python, `frax`, `Bard`, and GRiD PyTorch:

| Row / family | Articulus (C++, Py, Torch, JAX) | Pinocchio (C++, Py) | frax (JAX; CPU, GPU) | Bard (PyTorch; CPU, GPU) | GRiD (C++/CUDA, Torch) |
|---|---|---|---|---|---|
| `RNEA`, `ABA`, `CRBA` | native | native (Py 8T/16T: `rneaInParallel`, `abaInParallel`) | native (`ABA` = CRBA + Cholesky solve) | native | native |
| `Minv` | native $O(N_b n_v)$ | native | CRBA + Cholesky inverse | - | native |
| `Constrained-ABA` (+ JVP, VJP, deriv) | native (proximal / direct) | - | - | - | - |
| `AG`, `CMM` (+ JVP, VJP, deriv) | native | `AG`, `CMM` (values only) | - | - | `ccrba` (values only) |
| `RNEA-deriv`, `ABA-deriv` | native analytical (C++, Py); `RNEA-deriv` computes all 3 matrices ($\partial\tau/\partial q, \partial\tau/\partial v, M$) | native analytical | `jax.jacrev` | batch-stacked `torch.func.jvp` (fixed base on GPU) | native analytical gradients |
| `RNEA-jvp`, `ABA-jvp` | native matrix-free | - | `jax.jvp` | `torch.func.jvp` (fixed base on GPU) | - |
| `RNEA-vjp`, `ABA-vjp` | native matrix-free | - | `jax.vjp` | - (reverse mode fails on in-place updates) | C++ & Torch: gradient/Minv + contraction (CUDA graph) |
| `M-matvec`, `Minv-matvec` | native matrix-free | matrix $\times x$ (C++ Eigen; Py `dsymv`) | matrix $\times x$ | CRBA $\times x$ / - | matrix $\times x$ |
| `M-matvec-vjp`, `Minv-matvec-vjp` | native matrix-free | - | `jax.vjp` | - | - |

- `frax` and `Bard` do not support URDF mimic joints (`panda-mimic` cells are `-`).
- `Bard`'s floating-base forward-mode derivatives fail on CUDA due to its TorchScript quaternion
  path (left `-`).
- `GRiD` is measured on both surfaces: its pure C++/CUDA harness (`grid_single_op.cu`, compiled
  against each robot's generated `grid.cuh` with GRiD's own flags and timed with CUDA graphs +
  `cudaEventRecord` for `compute` and pinned H2D/D2H for `end-to-end`) and its PyTorch/NumPy
  surface (`GRiD-CUDA-*`, with CUDA graph capture across all rows including `RNEA-vjp`/`ABA-vjp`
  via native gradient/Minv + `bmm`).
- **Single-op PyTorch CUDA graphs:** All PyTorch GPU single-op adapters (`torch-CUDA-*`,
  `GRiD-CUDA-*`, and `Bard-CUDA-*`) capture CUDA graphs via a shared `capture_cuda_graph` helper
  (with clean eager fallback on floating-base Bard rows whose TorchScript kinematics copies an
  unpinned CPU tensor to CUDA during capture).
- `Pinocchio` C++ uses `Convention::WORLD` on `ABA`, contiguous batch inputs, and zero-copy
  `Eigen::Map` output buffers on `RNEA-deriv`; `Pinocchio` Python (`Pinocchio-Python*`) uses
  `Convention.WORLD` on `aba`, `scipy.linalg.blas.dsymv` for symmetric matvecs, and `ModelPool`
  (`rneaInParallel`, `abaInParallel`) for threaded rows.

### 2. Whole problems

Timed on **both** pure C++/CUDA (`articulus_problem_benchmarks`, `articulus_cuda_problem_benchmarks`
via `scripts/benchmarks/run_cpp_problems.py`, and `benchmarks/problems/grid_problems.cu` via
`scripts/benchmarks/run_grid_cpp_problems.py`) and Python/PyTorch
(`scripts/benchmarks/problem_benchmark.py`), all orchestrated by `run_problems.sh` (constants in
`scripts/benchmarks/problems/spec.py`). Every problem runs on the models listed above except
`sim_contacts`, which runs on the three legged robots (`Go2`, `G1`, `Talos`):

| Problem | Definition | Articulus (C++, Py/Torch, JAX) | Pinocchio (C++, Py) | frax (JAX) | Bard (PyTorch) | GRiD (C++/CUDA, Torch) |
|---|---|---|---|---|---|---|
| `sim` | Fixed-base PD control + semi-implicit Euler, **200 steps** ($\Delta t = 1\text{ ms}$) | C++ (CPU, SIMD, CUDA graph) + Py/Torch + JAX (`lax.scan`) | C++ (1, 8, 16T) + Py (1, 8, 16T `abaInParallel`) | yes (`lax.scan`) | yes (GPU: CUDA graph) | C++ & Torch (CUDA graph) |
| `sim_contacts` | Floating-base contact sim on feet/soles, Baumgarte $K_d = 20$, **200 steps** | C++ (CPU, SIMD, CUDA graph) + Py/Torch + JAX (`lax.scan`) | C++ (1, 8, 16T) + Py (1T) | - (no contacts) | - (no contacts) | - (no contacts) |
| `sim_dr` | Same as `sim` with per-robot randomized body masses & inertias ($\pm 20\%$) | C++ (CPU, SIMD, CUDA graph) + Py/Torch + JAX (`lax.scan`) | C++ (1, 8, 16T) + Py (1T) | yes | - (shared inertia only) | - (shared inertia only) |
| `trajopt_fd` | Forward-dynamics trajopt step: $a, \partial a/\partial(q, v, \tau)$ at $B$ knots | C++ (CPU, SIMD, CUDA graph) + Py/CUDA + JAX (`jax.jit`) | C++ (1, 8, 16T) + Py (1T) | yes | forward mode (fixed base on GPU) | C++ & Torch (CUDA graph) |
| `trajopt_id` | Inverse-dynamics trajopt step: $\tau, \partial\tau/\partial(q, v, a)$ at $B$ knots | C++ (CPU, SIMD, CUDA graph) + Py/CUDA + JAX (`jax.jit`) | C++ (1, 8, 16T) + Py (1T) | yes | forward mode (fixed base on GPU) | C++ & Torch (CUDA graph) |
| `bptt` | **10 gradient steps** on an open-loop control sequence over a **50-step** rollout | C++ (CPU, SIMD, CUDA graph) + Py/Torch + JAX (`lax.scan` + `jax.grad`) | - (no autodiff) | yes (`lax.scan` + `jax.grad`) | - (in-place reverse failure) | C++ (manual reverse CUDA graph) + Torch (eager) |
| `ik` | **20 unrolled** damped least-squares iterations ($\lambda = 10^{-2}$) + gradient w.r.t. target poses | C++ (CPU, SIMD, CUDA graph) + Py/Torch + JAX (`lax.scan` + `jax.grad`) | - (no autodiff) | yes (`lax.scan` + `jax.grad`) | yes | C++ (manual reverse CUDA graph) + Torch (eager); Panda, Go2, G1 |

Key implementation notes for whole problems:

- **Articulus C++/CUDA (`CPU-C++*`, `SIMD-C++*`, `CUDA-C++-*`):** Pure C++ and CUDA executables
  (`articulus_problem_benchmarks`, `articulus_cuda_problem_benchmarks`) with zero Python/PyTorch
  dispatch: hand-written C++/CUDA controllers, BPTT reverse-mode loops, and batched Gauss-Newton IK
  with analytic `frame_jacobian_vjp`/`frame_kinematics_vjp` and Cholesky solves, captured into a
  single CUDA graph on GPU (`cudaEventRecord` for `compute`, pinned H2D/D2H for `end-to-end`).
- **Articulus Python/PyTorch (`CPU*`, `SIMD*`, `CUDA-*`):** CPU problems run Python loops over
  `articulus.batch` (`SIMD`) or `_articulus_loops` (`CPU`) with NumPy for the outer algebra
  (chunked across a persistent `ThreadPoolExecutor` for threaded `ik` once
  $\text{robots} \times \text{rows} \ge 4096$ per worker). GPU rollouts, `bptt`, and `ik` run
  through `articulus.torch` captured into a `torch.cuda.CUDAGraph`; `trajopt_fd` and `trajopt_id`
  call the dense `*_cuda` bindings directly.
- **Pinocchio (`Pinocchio-C++*`, `Pinocchio*`):** C++ runs all 5 Pinocchio problems (`sim`,
  `sim_dr`, `sim_contacts`, `trajopt_fd`, `trajopt_id`) on 1, 8, and 16 worker threads (one
  `pinocchio::Data` per worker, `Convention::WORLD` on `aba`). Python (`Pinocchio*`) holds the GIL
  except in `abaInParallel` (`sim`), so the other 4 problems run single-threaded in Python. On
  `sim_contacts`, both libraries' direct Cholesky solvers are slower than their recursive
  proximal-ABA solvers (`1.4×–2.1×` slower for Articulus `Direct` vs `Recursive`; `1.5×–1.7×`
  slower for Pinocchio `constraintDynamics` vs `lcaba`). Articulus uses its default warm-started
  `ConstraintSolver::Recursive` (`tolerance = 1e-10` in double, `1e-5` in float; agrees with exact
  `Direct` to `≤ 1.1e-12` in `q` and `≤ 4.1e-10` in contact forces after 200 double steps).
  Pinocchio uses `pinocchio::lcaba` (`mu = 1e-6`, `tol = 1e-10`, zeroing `data.oa[joint1_id]`
  before each call to work around a Pinocchio 4.1 stale-acceleration bug across consecutive steps)
  on the `CONTACT_6D` models (`G1`, `Talos`), and falls back to `constraintDynamics` on `Go2`
  (`CONTACT_3D`) because Pinocchio 4.1's `lcaba` omits `contact_velocity_error` in its
  `CONTACT_3D` branch, silently dropping Baumgarte velocity damping (`Kd`).
- **GRiD (`GRiD-C++-CUDA-*`, `GRiD-CUDA-*`):** The pure C++/CUDA harness (`grid_problems.cu`)
  calls GRiD's own generated `aba`, `crba`, `minv`, `inverse_dynamics`, gradient, and
  `end_effector_pose`/`_gradient`/`_hessian` kernels with fused manual CUDA reverse-mode loops for
  `bptt` and `ik`, captured into CUDA graphs with zero PyTorch dispatch. Its PyTorch surface
  (`GRiD-CUDA-*`) also captures CUDA graphs on `sim`, `trajopt_fd`, and `trajopt_id` (with untimed
  `triu` symmetrization and contiguous `gradient` D2H), while `bptt` and `ik` remain eager because
  GRiD's autograd backward raises `cudaErrorStreamCaptureUnsupported`.
- **Bard (`Bard-*`):** PyTorch-only; `sim` captures a CUDA graph on GPU and enables
  `enable_compilation(True)` on CPU; `trajopt` uses batch-stacked `torch.func.jvp` with primal
  reuse (eager on GPU because TorchScript floating-base ops reject graph capture); and CUDA
  disables TorchScript's GPU fuser (`_jit_override_can_fuse_on_gpu(False)`) to avoid a crash on
  dual tensors.

### 3. Overhead and per-robot parameter sweeps

- **Python / PyTorch overhead** (`scripts/benchmarks/python_overhead.py`; see
  [Python, PyTorch & JAX overhead](overhead.md)): measures direct Python bindings (`Python-CPU`,
  `Python-SIMD`, `Python-CUDA-f*`) and `articulus.torch` (eager `torch-CPU`, CUDA-graph-captured
  `torch-CUDA-f*`) against the C++ baseline. When paired with `run_cross_library.sh`, passing
  `--overhead-extra-only` to `run_benchmarks.sh` avoids duplicating the 16 cross-library rows:
  `python_overhead.py --extra-only` measures only the scalar `Python-CPU` (`B = 1`) rows and the 7
  Articulus-only rows (`Constrained-ABA*`, `CMM-jvp/vjp`, `Centroidal-deriv`), while
  `make_tables.py` reuses the shared `Python-SIMD`, `Python-CUDA-f*`, `torch-CPU`, and
  `torch-CUDA-f*` rows directly from the cross-library CSVs.
- **Per-robot parameters overhead** (`scripts/benchmarks/parameter_overhead.py`, run automatically at
  the end of `run_benchmarks.sh` into `OUT/parameters/`; see [Per-robot parameters](parameters.md)):
  interleaves `shared` vs `per-robot` parameter paths (3 rounds, fastest round per row) on SIMD 8T
  (`1024, 2048`) and CUDA (`4096, 8192`) in both precisions, measures armature/damping/friction
  overhead (`none` / `on-model` / `per-robot`), and records memory and upload costs via
  `articulus_parameter_cost` and `articulus_cuda_parameter_cost`.

## Backends, threading, and pinning

- **Scalar single-robot (`CPU`, `Pinocchio`):** 1 robot, 1 thread, pinned to a dedicated physical
  core via `taskset`.
- **Threaded scalar loops (`CPU 8T/16T`, `Pinocchio 8T/16T`):** `B ≥ 16`, one robot per call across
  8 P-cores or 16 physical cores (`8P + 8E` on the 24-core Core Ultra 9 285K); each worker owns one
  workspace (`pinocchio::Data`), processes a pack's worth of robots per job, and writes into the
  shared batch-layout output. Cached-kinematics queries keep one pre-filled workspace per robot.
- **Articulus SIMD (`SIMD`, `SIMD 8T`, `SIMD 16T`):** AVX2 packed lanes on 1 P-core, 8 P-cores, and
  16 physical cores (`8P + 8E`).
- **Articulus CUDA (`CUDA f64`, `CUDA f32`):** Automatic batch-aware launch selection and
  shared-memory `BlockScratch` where eligible; the `float` model is cast from the `double` model.
- **External CPU threading:** Every process pins `OPENBLAS_NUM_THREADS=1` to avoid BLAS thread
  oversubscription. `frax` disables XLA intra-op Eigen threading (`--xla_cpu_multi_thread_eigen=false`)
  and shards the batch across `N` JAX host devices (`--xla_force_host_platform_device_count=N`);
  `Bard` sets `torch.set_num_threads(N)` and `OMP_NUM_THREADS=N`.
- **External GPU memory:** `frax` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` so JAX has the same device-memory headroom as PyTorch.

## Timing, repetition, and cutoff rules

### Warmup, sampling, and repetitions

- **Untimed compilation & warmup:** In `cross_library.py` and `problem_benchmark.py`, the **first
  call is completely untimed** (covering XLA/JIT compilation, CUDA graph capture, and buffer
  allocation). A timed calibration call then sizes the untimed warmup loop and sample loop.
- **Sample windows (5 samples per cell, median reported):**
  - C++ single-thread & CUDA (`articulus_benchmarks`, `articulus_cuda_benchmarks`), `cross_library.py`,
    and `python_overhead.py`: **10 ms warmup**, **2 ms per sample** (**5 ms** for threaded CPU
    sweeps across both `run_benchmarks.sh` and `run_cross_library.sh` to cut dispatch noise;
    `cross_library.py` and `python_overhead.py` also run a **200 ms** GPU clock-ramp warmup before
    each CUDA row).
  - Whole problems (`problem_benchmark.py`): **200 ms warmup**, **100 ms per sample**.
  - Whenever a single call lasts longer than the sample window, each sample runs 1 call.
- **Process repetitions:** To capture cross-process memory-layout and scheduling spread rather than
  hiding it behind a minimum:
  - C++ single-robot (`CPU`, `Pinocchio`): **10 separate processes**, run sequentially alone on the
    same pinned physical core as `SIMD 1T` (matched single-core turbo and uncontended L3).
  - C++ SIMD & threaded loops: **5 separate processes**, run alone on the machine.
  - C++ CUDA: **2 separate processes** (run-to-run spread is ~0.2–0.3%).
  - Python overhead: **5 CPU processes** and **5 CUDA processes**.
  - Cross-library & whole-problem sweeps: **1 process** per `(library, device, precision, threads)`
    (each cell is still the median of 5 timed samples after warmup).
- **Host environment:** `scaling_governor=performance` with turbo enabled on the Core Ultra 9 285K
  (the archived `2026-12-01` i7-10700K run used Linux `powersave`). A full from-scratch run takes ~4 hours.

### Compilation, JIT, and autotuning costs (excluded from timed rows)

Every timed cell measures steady-state runtime after one-time setup, compilation, and tuning. In
practice, those upfront costs differ sharply across libraries:

| Library | Per-robot build / JIT | Per-GPU autotuning | When recompilation is needed |
|---|---|---|---|
| **Articulus** (C++, SIMD, CUDA, native Python, `articulus.torch`) | **None (compile-free)** — one generic binary loads any URDF at runtime in `< 5 ms` | **None** (automatic batch-aware CUDA launch selection) | Never (optional CUDA graph capture takes a few ms on first call) |
| **Pinocchio** (C++, Python) | **None (compile-free)** — generic binary loads any URDF at runtime | **None** | Never |
| **GRiD** (C++/CUDA, PyTorch) | **~54–76 s per `(robot, base, precision)`** (`nvcc` codegen, cached per `sm_XX`: ~54 s Panda/Go2, ~59 s G1, ~74–76 s Talos) | **~3.4–32 min per `(robot, base)`** for the 11 benchmarked algos (~3.4–5.5 min Panda/Go2/G1, ~20–32 min Talos; ~92 min total incl. `.so` rebuilds for 6 variants; ~3–5 h for an unfiltered ~35-algo sweep) | Any change to URDF, base type, precision, GPU architecture (`sm_XX`), or algorithm list |
| **`frax`** (JAX/XLA) | **~1.8–4.2 s per single op** on GPU (`g1-floating`, `B = 128`, `f32`: `ABA` 1.77 s, `RNEA` 2.44 s, `ABA-vjp` 2.88 s, `ABA-deriv` 4.21 s); **~2–15 s** per `lax.scan` whole problem | **None** (XLA compiler heuristics) | Any change to URDF, operation/problem, precision, or batch size (unless cached) |
| **Bard** (PyTorch) | Eager on GPU (optional CUDA graph capture takes a few ms); **~few seconds** on CPU kinematics (`torch.compile`) | **None** | CPU `torch.compile` re-traces on topology/shape changes |

- **Articulus's compile-free numbers:** All Articulus C++, native Python, and `articulus.torch`
  results are achieved directly by a single precompiled generic library—no per-robot code
  generation, no per-GPU autotuning sweep, and no per-batch-size JIT warm-up are required.
- **Impact of GRiD autotuning (with vs. without on RTX 3080, `B = 4,096`, `f32`, `compute`):**
  Autotuning GRiD's launch configs (`tier` $\times$ `threads` per algorithm) speeds up GRiD by
  **1.02×–3.14×** relative to its untuned conservative fallback—for example:
  - **Panda:** `ABA` **3.04×** (`97.4 → 32.0 ns/r`), `CRBA` **1.81×** (`50.6 → 27.9 ns/r`),
    `ABA-deriv` **1.66×** (`151.3 → 91.0 ns/r`), `RNEA-deriv` **1.52×** (`84.1 → 55.5 ns/r`).
  - **G1 (fixed):** `RNEA` **1.51×** (`117.5 → 77.6 ns/r`), `ABA` **1.46×** (`219.1 → 149.7 ns/r`),
    `CRBA` **1.45×** (`144.1 → 99.4 ns/r`), `AG`/`CMM` **1.76×** (`1,110 → 630 ns/r`).
  - **Talos (fixed / floating):** `AG`/`CMM` **2.7×–3.1×** (`7,281 → 2,323 ns/r` fixed;
    `9,273 → 3,421 ns/r` floating), `RNEA` **1.28×–1.36×**, `CRBA` **1.45×** (floating),
    `ABA-deriv` **1.36×** (fixed).
  All published GRiD numbers use GPU-autotuned configs across all 8 `(robot, base)` variants
  (RTX 5070 `sm_120` in the current snapshot; RTX 3080 `sm_86` in the archived snapshot).

### Per-call time budget and memory cutoffs

To keep slow O($n^3$) or eager Python paths from stalling the sweep for hours—and to avoid tripping
the OS OOM killer—the Python benchmark runners enforce deterministic cutoffs:

- **Per-call time budget (`--max-call-s`):**
  - **Individual algorithms (`cross_library.py`):** **`4.0 s` per call**.
  - **Whole problems (`problem_benchmark.py` and C++/CUDA problem runners):** **`10.0 s` per call**.
  - If the first post-compilation call exceeds this budget, that single call is recorded as the
    cell's time, and **all larger batch sizes** for that `(library, row/problem, model)` are skipped
    (displayed as `-` in tables).
- **GPU out-of-memory (`OOM`):** Any JAX/XLA (`RESOURCE_EXHAUSTED`) or PyTorch (`OutOfMemoryError`,
  allocation failure) device OOM is recorded explicitly as **`OOM`** in the CSV and tables, and
  larger batch sizes for that `(library, row/problem, model)` are skipped.
- **Host memory extrapolation guard (`problem_benchmark.py`):** After each batch size, the runner
  measures peak RSS (`VmHWM`) growth over the pre-batch baseline (`VmRSS` after resetting
  `/proc/self/clear_refs`), extrapolates linear memory growth to the next batch size, and skips
  larger batches cleanly whenever projected memory exceeds **80% of `MemAvailable + SwapFree`**
  (displayed as `-`).

### Measured run-to-run variability

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the repetitions (processes) that measured it (10 C++, 1 cross-library, 1 problem repetition directories; Reps is how many measured each backend's cells). Every batch size counts as its own cell.

| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|---:|
| CPU | compute | 10 | 432 | 3.1% | 9.1% | 18.8% |
| CPU-16T | compute | 5 | 2944 | 2.8% | 11.7% | 328.0% |
| CPU-8T | compute | 5 | 2944 | 2.1% | 6.6% | 325.7% |
| CUDA-f32 | compute | 2 | 3312 | 0.4% | 0.7% | 2.9% |
| CUDA-f32 | end-to-end | 2 | 3312 | 0.4% | 2.0% | 37.1% |
| CUDA-f64 | compute | 2 | 3312 | 0.4% | 0.6% | 1.6% |
| CUDA-f64 | end-to-end | 2 | 3312 | 0.4% | 1.9% | 19.7% |
| Pinocchio | compute | 10 | 190 | 1.2% | 3.4% | 11.1% |
| Pinocchio-16T | compute | 5 | 1520 | 1.1% | 10.1% | 188.1% |
| Pinocchio-8T | compute | 5 | 1520 | 0.9% | 3.1% | 134.5% |
| Python-CPU | compute | 5 | 184 | 2.5% | 6.7% | 14.1% |
| Python-CUDA-f32 | compute | 5 | 224 | 0.7% | 1.8% | 4.2% |
| Python-CUDA-f64 | compute | 5 | 224 | 0.5% | 0.7% | 1.4% |
| Python-SIMD | compute | 5 | 224 | 2.4% | 5.9% | 12.7% |
| SIMD | compute | 5 | 3888 | 2.7% | 7.0% | 57.3% |
| SIMD-16T | compute | 5 | 3888 | 5.8% | 19.4% | 525.1% |
| SIMD-8T | compute | 5 | 3888 | 4.0% | 11.1% | 294.5% |
| jax-CPU | compute | 5 | 160 | 2.4% | 6.2% | 20.2% |
| jax-CUDA-f32 | compute | 5 | 160 | 2.2% | 6.9% | 13.9% |
| jax-CUDA-f64 | compute | 5 | 160 | 2.4% | 6.4% | 11.3% |
| torch-CPU | compute | 5 | 160 | 4.1% | 9.2% | 17.2% |
| torch-CUDA-f32 | compute | 5 | 160 | 0.6% | 2.0% | 4.7% |
| torch-CUDA-f64 | compute | 5 | 160 | 0.5% | 1.0% | 1.5% |
<!-- bench:end variability -->

- Differences between two cells smaller than their spread are not meaningful.
- Threaded CPU/SIMD sweeps have the largest tail spread at small batches (`16–512` robots), where
  calls last only a few microseconds and OS thread wake-up dominates; 5 ms samples cut the median
  process range at `4,096` robots from ~8.0% down to ~5.1%.

## Correctness and cross-checking

- **C++ & Pinocchio checksums (`make_tables.py`):** Every row computes $\sum (x + x^2)$ over all
  entries of robot 0's output once after timing. This checksum is invariant to DoF numbering and
  angular/linear component ordering (e.g. Talos joint numbering and Pinocchio's linear-first
  convention). Before generating any table, `make_tables.py` requires all backends and batch sizes
  within each repetition to agree within:
  - **`1e-6` relative** in `double` (`5e-3` in `float`);
  - **`1e-4` relative** in `double` (`5e-2` in `float`) for multi-step rollouts.
- **Cross-library checks (`cross_library.py`):** Before timing, each library's output is converted
  to Articulus's layout and compared directly against Articulus `double` (nominal pose for values,
  fixed-base nominal pose for derivatives/products) at tolerances **`(rtol=1e-7, atol=1e-8)`** in
  `double` (hard failure on mismatch) and **`(2e-3, 2e-3)`** in `float` (logged if exceeded).
- **Whole-problem checks (`problem_benchmark.py --check`):** Saves full canonical-layout outputs at
  `B = 1, 16, 200` (with quaternion sign alignment for floating bases) and checks the max absolute
  error divided by $\max(1, \|y_{\text{ref}}\|_\infty)$ against Articulus `double` SIMD:
  - **`double`:** `1e-8` (`sim`, `sim_dr`, `trajopt_fd`, `trajopt_id`), `1e-6` (`bptt`, `ik`),
    `1e-5` (`sim_contacts`, reflecting Articulus's iterative contact solver tolerance vs Pinocchio's
    exact solve).
  - **`float`:** `1e-3` (`sim`, `sim_dr`, `trajopt_id`), `1e-2` (`sim_contacts`, `trajopt_fd`,
    `bptt`, `ik`).

## Known caveats and limitations

- **GRiD autotuning:** All 8 benchmarked `(robot, base)` variants (`panda`, `panda-mimic`, `go2`,
  `go2-floating`, `g1`, `g1-floating`, `talos`, `talos-floating`) have GPU-autotuned launch configs
  (`rtx5070_sm120.json` for the primary RTX 5070 run; `rtx3080_sm86.json` for the archived RTX 3080
  run) baked into `grid_assets/launch_configs/<robot>/` for every algorithm exercised by the suite.
- **GRiD & Bard PyTorch whole-problem loops:** In PyTorch, GRiD captures CUDA graphs on `sim`,
  `trajopt_fd`, and `trajopt_id` (while `bptt` and `ik` remain eager because GRiD's autograd
  backward raises `cudaErrorStreamCaptureUnsupported`; pure C++ `GRiD-C++-CUDA-*` captures all 5),
  and Bard captures CUDA graphs on fixed-base `sim` (while floating-base `trajopt` and `ik` remain
  eager due to TorchScript unpinned host→device copies).
- **Pinocchio in Python problems:** `sim_contacts`, `sim_dr`, `trajopt_fd`, and `trajopt_id` run
  single-threaded in Pinocchio's Python API because the bindings hold the GIL; `sim_contacts` is
  therefore omitted from the multi-library heatmaps and reported in its own table.
- **System PyTorch + GRiD build flags:** On distributions whose system PyTorch headers require
  C++20 and glog export macros (e.g. Arch Linux), GRiD's per-robot kernel codegen requires
  `GRID_RBD_CXX_STD=c++20 NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT`; the benchmark scripts set both
  automatically.
- **Units:** Individual-algorithm tables report **nanoseconds per robot**; whole-problem tables
  report **milliseconds per complete batch**.

## Cross-architecture verification (RTX 3080 vs. RTX 5070)

To verify that the relative rankings hold across CPU and GPU generations, the complete prior
snapshot on **Intel Core i7-10700K (8C/16T) + NVIDIA GeForce RTX 3080 (`sm_86`, 68 SMs, 5 MB L2,
760 GB/s)** (`2026-12-01`, GCC 16.2.1, CUDA 13.4.92, GRiD 0.7.1) is archived in
`docs/benchmarks/archive/benchmarks_data_i7-10700k_rtx3080_2026-12-01.csv` alongside the primary
**Intel Core Ultra 9 285K (8P+16E) + NVIDIA GeForce RTX 5070 (`sm_120`, 48 SMs, 48 MB L2,
672 GB/s)** (`2026-12-03`, GCC 14.2.0, CUDA 13.3.73, GRiD 0.7.3) snapshot (subsequent
i7-10700K + RTX 3080 refreshes are archived in
`docs/benchmarks/archive/benchmarks_data_i7-10700k_rtx3080_2026-12-15.csv` and
`docs/benchmarks/archive/benchmarks_data_i7-10700k_rtx3080_2026-12-18.csv`).

| Comparison (compute, >1× = Articulus faster) | i7-10700K + RTX 3080 (`2026-12-01`) | Core Ultra 9 285K + RTX 5070 (`2026-12-03`) |
|---|---:|---:|
| Pinocchio / Articulus `CPU` (`B = 1`) | 1.22× (69/69 wins) | **1.28×** (62/69 wins) |
| Pinocchio 8T / Articulus `SIMD-8T` (`B ≥ 128`) | 1.79× (351/414 wins) | **2.53×** (340/414 wins) |
| Pinocchio 16T / Articulus `SIMD-16T` (`B ≥ 128`) | 1.66× (315/414 wins) | **1.85×** (297/414 wins) |
| GRiD C++ `f32` / Articulus `CUDA-f32` (`B = 4,096`) | 2.98× (61/72 wins) | **2.25×** (58/72 wins) |
| GRiD C++ `f64` / Articulus `CUDA-f64` (`B = 4,096`) | 4.30× (69/72 wins) | **5.51×** (**72/72 wins**) |
| Whole problems: Pinocchio C++ 16T / `SIMD-C++-16T` | 1.82× (147/152 wins) | **1.84×** (**150/152 wins**) |
| Whole problems: GRiD C++ `f32` / `CUDA-C++-f32` (`B ≥ 128`) | 1.16× (64/114 wins) | **1.24×** (**69/114 wins**) |
| Whole problems: GRiD C++ `f64` / `CUDA-C++-f64` (`B ≥ 128`) | 1.15× (65/114 wins) | **1.22×** (62/114 wins) |
| Whole problems: `frax` `f32` / `CUDA-C++-f32` (`B ≥ 128`) | 2.93× (139/143 wins) | **2.28×** (**140/144 wins**) |
| Whole problems best-vs-best (all surfaces, `f32` GPU + `f64` CPU) | 110/120 wins (>5%) | **115/120 wins (>5%)** |
| Whole problems best-vs-best (`double` only) | 114/120 wins (>5%) | **116/120 wins (>5%)** |

Across the two machines, the architectural trade-offs track hardware specs closely: the 285K speeds
up Articulus `SIMD` by 1.56×–1.71× median (up to 2.5×–3.2× at 16T on dense derivatives, `trajopt`,
and `ik`), while the RTX 5070's 9.6× larger L2 cache (48 MB vs. 5 MB) and ~1.75× higher boost clock
yield 1.28× median `CUDA-f32` speedup (1.5×–2.1× on `RNEA-deriv`, `ABA-deriv`, `Constrained-ABA*`,
`Minv`, and `AG`) despite having 48 vs. 68 SMs (which makes SM-count/bandwidth-bound `CUDA-f64` and
large-batch `ABA`/`sim` slightly slower than on RTX 3080).

## Reproducing the report

The full report is generated by running the suite scripts with their defaults (see
[Running the benchmarks](running.md)):

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results \
    --python VENV/bin/python --overhead-extra-only
scripts/benchmarks/run_cross_library.sh --python VENV/bin/python --articulus build/python --out cross-results
scripts/benchmarks/run_problems.sh --python VENV/bin/python --articulus build/python --out problem-results
scripts/benchmarks/make_tables.py --results bench-results --cross cross-results \
    --problems problem-results --doc docs/benchmarks/*.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
scripts/benchmarks/make_figures.py --results bench-results --cross cross-results \
    --problems problem-results --out docs/benchmarks/figures
```
