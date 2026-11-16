# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-11-14
- Articulus revision: `a06c50a` plus the uncommitted benchmark redesign
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.92
- CUDA launch policy: automatic batch-aware block-size selection

The rows for the derivatives of `integrate`, `difference` and `interpolate` (in the `jvp`
and `vjp` families) were added after this run and have no cells yet.

## At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/batch-dark.svg">
  <img alt="Time per complete batch of RNEA, ABA and the ABA derivatives on Go2, G1 and Talos, for 1 to 4096 robots, on every backend" src="figures/batch-light.svg">
</picture>

Time per complete batch (log scale) for 16 to 4096 robots: Pinocchio and the scalar CPU on
one thread (robot by robot) and on 16 threads, SIMD on 1 and 16 threads, and CUDA. The
labels give the speed-up over Pinocchio of each SIMD bar (Pinocchio on the same number of
threads) and of each CUDA bar (Pinocchio on its fastest thread count; "<1×" where CUDA is
slower), compute only; the hatched caps are what the end-to-end call adds to compute (copies
on the host, transfers on the GPU).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/speedup-dark.svg">
  <img alt="Heatmaps of the speed-up of SIMD 16 threads, CUDA double and CUDA float over a single-threaded Pinocchio loop, per robot, algorithm and batch size" src="figures/speedup-light.svg">
</picture>

Speed-up over Pinocchio running the same batch on as many threads (CUDA: on its fastest
thread count), per robot, algorithm and batch size, compute (top) and end-to-end (bottom).
Blue: Articulus faster; red: Pinocchio faster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/products-dark.svg">
  <img alt="Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot" src="figures/products-light.svg">
</picture>

Matrix-free JVPs and VJPs against the dense Jacobian plus a matrix-vector product, on one
robot (CPU) and on 4096 robots (SIMD, 16 threads).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/problems-dark.svg">
  <img alt="Heatmaps of whole-problem times of GRiD, frax and Bard over Articulus, per problem, robot and batch size" src="figures/problems-light.svg">
</picture>

Whole problems (simulation, trajectory optimization, BPTT, IK) against GRiD, frax and
Bard: their time per batch over Articulus's, in single precision, end-to-end on both
sides (see "Whole problems" below).

The figures are drawn by `scripts/benchmarks/make_figures.py` from the same results as
the tables.

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos (the Panda and TALOS robots are described in
Haddadin et al., *IEEE RAM* 29(2), 2022, and Stasse et al., Humanoids 2017; full references are in the
bibliography of `articulus_math.pdf`). The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose. The multi-step simulation benchmark used 100 semi-implicit Euler
steps at `dt=0.001 s` per timed rollout.

An optional cross-library benchmark is provided by
[`scripts/benchmarks/bard_benchmark.py`](../scripts/benchmarks/bard_benchmark.py).
It compares Bard with Articulus SIMD and CUDA for G1 and Go2, for Jacobians,
RNEA, ABA, and CRBA. Bard's `update_kinematics()` and all NumPy/Torch and
host/device layout conversions are performed before timing; each timed region
contains one algorithm call and does not download outputs. Bard does not support
the mimic joints present in the Panda and Talos assets, so those models are
intentionally excluded. With both backends enabled, the script also performs
untimed checksum and maximum-difference checks, including the necessary
linear/angular Jacobian row-order conversion.

[`scripts/benchmarks/frax_benchmark.py`](../scripts/benchmarks/frax_benchmark.py) compares
the JAX library [frax](https://github.com/StanfordASL/frax) with Articulus SIMD and CUDA for
G1 and Go2, for RNEA, forward dynamics, CRBA, and the VJPs of RNEA and forward dynamics.
Every frax row is one call of a `jax.jit(jax.vmap(...))` of a frax method, compiled during
the warmup, with its inputs already on the device; the timed region ends when the result is
ready. frax computes forward dynamics as CRBA plus a dense solve rather than ABA, and its
VJPs by reverse-mode autodiff (`jax.vjp`), against Articulus's analytical `aba_vjp` and
`rnea_vjp`; both sides return the primal with the cotangents, for an all-ones cotangent.
frax has no public frame Jacobian for an arbitrary frame, so there is no Jacobian row, and,
like Bard, it does not support the mimic joints of Panda and Talos. Every row is also checked
against Articulus, untimed, after converting frax's breadth-first joint order and, with
`--floating-base`, its MuJoCo-style base (position first, `[linear; angular]` velocity, and a
classical rather than spatial base acceleration).

A second, CUDA-only cross-library benchmark is provided by
[`scripts/benchmarks/grid_benchmark.py`](../scripts/benchmarks/grid_benchmark.py), comparing
[GRiD](https://github.com/A2R-Lab/GRiD) with Articulus CUDA for G1 and Go2, for RNEA, ABA, CRBA,
and Minv. It feeds Articulus's own Go2/G1 URDF assets into GRiD's code generator (not GRiD's
bundled copies) so both libraries load byte-identical models, with GRiD registered once per
(model, precision), before any timed region, using an explicit `algorithm_list` restricted to
the four algorithms compared (GRiD's default registration also builds every second-order-
derivative/Hessian kernel, which this benchmark does not need and which, for a floating base,
can take many minutes to compile). There is no Jacobian row: GRiD's analogue is
end-effector-specific, not an arbitrary-frame `frame_jacobian`, so it is intentionally excluded,
the same way the Bard comparison excludes Panda and Talos above. GRiD's numpy handle has no
device-resident/no-download mode, so every GRiD timing is inherently end-to-end; Articulus is
timed in both its compute-only and end-to-end modes for context, but only the end-to-end row is
the fair comparison. GRiD/Pinocchio and Articulus disagree on two floating-base layouts, which
the script converts between outside every timed region: configuration is `[qw,qx,qy,qz,
px,py,pz, joints...]` in Articulus versus `[px,py,pz, qx,qy,qz,qw, joints...]` in GRiD/Pinocchio
(quaternion xyzw, position first), and the floating base's first six tangent entries (velocity,
acceleration, generalized force, and the corresponding rows/columns of `M`/`Minv`) are
`[angular; linear]` in Articulus versus `[linear; angular]` in GRiD/Pinocchio; the joint portion
is identical in both and needs no conversion. Install GRiD separately as described by its
upstream project: https://github.com/A2R-Lab/GRiD. With a system PyTorch whose headers need C++20 and a
glog that needs its export macro (as on Arch Linux), GRiD's per-robot build needs
`GRID_RBD_CXX_STD=c++20 NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT` in the environment.

The main report tables are produced by two scripts (see "Reproducing" at the end),
run with the scripts' own defaults:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
scripts/benchmarks/make_figures.py --results bench-results --out docs/figures \
    --problems PROBLEM_RESULTS
```

**Backends.** Every family runs on every backend:

- Articulus scalar CPU (`CPU`) and Pinocchio, one robot, one thread;
- the same two over a whole batch of 16 robots or more on 8 and 16 threads (`CPU 8T`,
  `CPU 16T`, `Pinocchio 8T`, `Pinocchio 16T`): one robot per call, a pool of workers that
  each own a workspace (or a `pinocchio::Data`), a pack's worth of robots per job, and every
  robot's result copied to its own slot of a batch array, as the batched backends write
  them. They cover the dynamics and derivatives families, compute only;
- Articulus SIMD with 1, 8 and 16 worker threads (`SIMD 1T`, `SIMD 8T`, `SIMD 16T`),
  pinned to one core, the 8 physical cores, and all 16 hardware threads;
- Articulus CUDA in double and single precision (`CUDA f64`, `CUDA f32`; the model is
  built in double and cast, so both use the same inertias and geometry up to rounding),
  with automatic launch selection.

The batched backends sweep 1, 16, 32, 64, 128, 256, 512, 1024, 2048 and 4096 robots. The
family tables show them at the **operating point of 4096 robots**; the figures, the
batch-size sweeps below and `docs/benchmarks_data.csv` have every batch size.

**Timing.** A cell is the median of 5 samples of about 2 ms each, after 10 ms of warmup: a
sample repeats the call until it lasts 2 ms (or once, for a longer call). Noise between the
samples of one process is negligible (a robust coefficient of variation of 0.1-0.3%); what
varies is the process itself, its placement in memory and on the cores. So the suite is
repeated in **separate processes** rather than with more calls, and every table cell is
the **median over the processes**: 10 for the single-robot rows (CPU, Pinocchio), 5 for the
SIMD sweeps and 2 for CUDA (whose processes differ by about 0.1%). The minimum is not
used: it is a fine estimator for a deterministic kernel, but it hides the run-to-run
variation that a reader needs in order to judge which differences are real. For each cell
`docs/benchmarks_data.csv` records the number of processes and the minimum, 10th, 25th,
75th and 90th percentiles and maximum (linear interpolation between order statistics), and
the summary below describes how much the processes differed. A difference between two
cells that is smaller than their spread is not meaningful.

**Processes.** One repetition first runs the single-robot rows as six concurrent
processes of `articulus_benchmarks` (the families split into balanced groups), each pinned
to its own physical core with `taskset`, next to the CUDA sweep on a seventh core (in the
first two repetitions only). Then the three SIMD sweeps run one after another, alone on
the machine. All runs use `--model all --pose all --merge-fixed on`. The CPU frequency
governor was `powersave` (not fixed), which the variability summary reflects. The whole
run took 3 hours.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the repetitions (processes) that measured it (10 repetition directories; the Reps column gives how many measured each backend's cells). Every batch size counts as its own cell.

| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|---:|
| CPU | compute | 10 | 968 | 2.1% | 6.0% | 65.8% |
| CPU | end-to-end | 10 | 800 | 2.1% | 5.0% | 79.0% |
| CPU | rollout | 10 | 21 | 1.9% | 4.2% | 9.9% |
| Pinocchio | compute | 10 | 368 | 1.9% | 4.0% | 29.7% |
| Pinocchio | rollout | 10 | 21 | 2.6% | 4.8% | 9.1% |
| SIMD | compute | 5 | 9680 | 1.6% | 3.7% | 52.2% |
| SIMD | end-to-end | 5 | 8000 | 1.6% | 3.5% | 53.5% |
| SIMD | rollout | 5 | 210 | 1.3% | 2.1% | 4.9% |
| SIMD-8T | compute | 5 | 9680 | 6.3% | 16.0% | 68.5% |
| SIMD-8T | end-to-end | 5 | 8000 | 6.2% | 16.2% | 59.8% |
| SIMD-8T | rollout | 5 | 210 | 4.7% | 8.4% | 15.0% |
| SIMD-16T | compute | 5 | 9680 | 4.1% | 13.2% | 73.2% |
| SIMD-16T | end-to-end | 5 | 8000 | 4.3% | 13.2% | 65.8% |
| SIMD-16T | rollout | 5 | 210 | 3.0% | 6.1% | 31.2% |
| CUDA-f64 | compute | 2 | 9250 | 0.1% | 0.6% | 10.9% |
| CUDA-f64 | end-to-end | 2 | 7570 | 0.1% | 0.7% | 9.3% |
| CUDA-f32 | compute | 2 | 9250 | 0.1% | 0.6% | 3.5% |
| CUDA-f32 | end-to-end | 2 | 7570 | 0.2% | 0.9% | 10.1% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Arm / neutral, CPU x1 CRBA (end-to-end) | 354 | 352 | 631 | 79% |
| Talos / neutral, SIMD-16T x64 CRBA (compute) | 503 | 493 | 861 | 73% |
| G1 / neutral, SIMD-8T x1024 COM-JacDot-cached (compute) | 170 | 157 | 273 | 68% |
| Arm / neutral, CPU x1 JacobianTree (end-to-end) | 190 | 188 | 315 | 67% |
| G1 / neutral, SIMD-16T x32 dAG-vjp (compute) | 1,080 | 1,080 | 1,799 | 66% |
| Arm / neutral, CPU x1 NLE (compute) | 418 | 414 | 689 | 66% |
| Talos / neutral, SIMD-16T x64 CRBA (end-to-end) | 548 | 536 | 896 | 66% |
| Arm / neutral, CPU x1 FK (compute) | 135 | 134 | 223 | 66% |
| Talos / neutral, SIMD-16T x32 AG-vjp (compute) | 1,180 | 1,170 | 1,938 | 65% |
| G1 / neutral, SIMD-16T x32 dAG-vjp (end-to-end) | 1,112 | 1,101 | 1,817 | 64% |
<!-- bench:end variability -->

The threaded SIMD sweeps are the noisiest cells, most of all at 32-512 robots, where a call
lasts only a few microseconds and the threads' dispatch and placement dominate. Longer samples
reduce that spread up to about 5 ms and not beyond (measured on 8 threads, 6 processes:
the median range over the processes went from 8.0% to 5.1% at 4096 robots), so
`run_benchmarks.sh` now times the threaded sweeps with 5 ms samples
(`--threaded-sample-ms`); this snapshot still used 2 ms.

**Input states.** By default (`--state fixed`, used for every published number) all robots
in a batch share one named pose (`neutral`, or `standing`/`crouched` for Go2) as $q$, while
$v$, $a$ and $\tau$ are deterministic sinusoids whose phase depends on the robot index
($v=0.2\cos(0.4(i+1)-s)$, $a=0.1\sin(0.3(i+1)+s)$, $\tau=0.15\cos(0.2(i+1)+s)$
with $s=(\text{robot} \bmod 1024+1)/1025$). `--state random [--seed N]` instead
gives every robot its own random configuration (valid on the manifolds and within joint
limits) and `v`, `a`, `tau` uniform in `[-1, 1]`. In both modes a robot's state depends
only on its index (and the seed), never on the batch size, so robot 0 is identical across
the single-robot CPU, Pinocchio, SIMD and CUDA rows of every process and every batch size,
and their checksums are comparable. The multi-step simulation benchmark always starts
from the fixed pose. Timings do not depend on the values in practice: on Talos, RNEA, ABA,
CRBA and the three derivatives (scalar and SIMD) in `random` and `fixed` mode agree within
run-to-run noise (a few percent). `run_benchmarks.sh` forwards `--state` and `--seed`.

**Checksums** are taken over the whole output of each algorithm for robot 0 (RNEA torques,
ABA accelerations, CRBA/`Minv` matrices, the derivative matrices, the target body's or
frame's pose, motion or Jacobian, the joint-column trees, the products), as the sum of
$x+x^2$ over every entry, computed once after timing. A plain sum over all entries does
not depend on how the DoFs or spatial components are ordered (Talos's joints are numbered
differently in the two libraries, and Pinocchio stores motions linear-first), so Articulus
CPU, SIMD, CUDA and Pinocchio checksums agree to about 13 digits in double precision on
every model and pose, in both state modes; `make_tables.py` checks that on every run and
batch size (see "Important comparison details").

**Units.** The benchmark output reports nanoseconds per batch and nanoseconds per robot;
the tables use nanoseconds per robot. Compute-only timing keeps the state and the results
where the backend holds them: it excludes the host-to-device and device-to-host transfers
for CUDA and the batch-interface copies for SIMD. End-to-end timing includes those
transfers and copies; each family's end-to-end table gives the ratio of the two.
Pinocchio reports compute-only scalar CPU time.

## Important comparison details

Panda and Talos contain URDF mimic joints (gripper fingers, hands). The
benchmarks accept `--mimic independent|constrain`: `independent` (the default
used for all tables below) loads them as free coordinates; `constrain`
enforces the mimic relation. With `constrain` on scalar CPU, ABA costs
1202 vs 1565 ns (Panda, independent vs constrained) and 5747 vs 6858 ns
(Talos); CRBA 458/519 and 2383/2771 ns; Minv 1397/1790 and 10917/9577 ns.
Models without mimic joints are unaffected (within noise) by the mimic support.

The benchmark commands explicitly use `--merge-fixed on`. This matches the
standard Pinocchio URDF loader: fixed joints are not inserted as articulated
degrees of freedom; their link inertias are attached to the parent articulated
joint, while fixed-link/joint frames remain available. Articulus likewise
reduces each fixed-connected component to one articulated body, shifts and
combines its inertia, and retains removed link names as frames. Therefore the
reported Articulus and Pinocchio rows use the matching fixed-joint policy.

`--merge-fixed off` is still useful as a separate structural/performance test
for retaining every URDF link as a model body, but it is not the closer match
to Pinocchio's standard URDF model.

The benchmark uses the same valid configuration pose for the Articulus and
Pinocchio state where the corresponding reference row is present. Pinocchio
is deliberately included only for the single-robot scalar CPU case; it is not
a batched or CUDA competitor in this report.

Every row also reports a checksum of robot 0's whole output (the sum of `x + x^2`
over its entries, which does not depend on how a library orders DoFs or spatial
components), and every robot's input depends only on its index, never on the
batch size. `make_tables.py` cross-checks them before writing anything: within
one repetition, every backend's row of an algorithm (scalar CPU, SIMD, CUDA and
Pinocchio, at every batch size) must agree to a relative 1e-6 in double precision (5e-3 in
single precision; 1e-4 and 5e-2 for the rollouts, which amplify rounding over
their steps), or the script stops. Every cell of a table row therefore timed the
same computation.

## Results by family

Every family has the same layout: one table per robot (click a robot to open it), rows =
the family's algorithms, columns = the backends, compute-only nanoseconds per robot, the
batched backends at 4096 robots, the fastest cell in bold and `-` where a backend has no
such row. Below each, the end-to-end table gives end-to-end time over compute time per
backend (median over the robots, with the range).

**Power-of-two batches.** The batch arrays store each entry as a row of `batch_size` robots,
so at a power-of-two batch size the rows of one robot are a power-of-two stride apart, map to
the same cache sets and evict each other. In this snapshot the SIMD rows of the algorithms
that write large outputs were up to 3 times slower per robot at 4096 robots than at 4000
(Talos CRBA on one thread: 8.2 µs against 3.3 µs). The algorithms with large outputs now
write a tile of robots into a per-worker staging block and copy each entry out in one run
(see "Allocation, memory, and batch size" in the [usage guide](usage.md)), which brings
that to 1.3 times (3.5 µs against 2.8 µs, faster at every batch size); the constrained and
impulse direct solves, their derivatives and the Delassus matrix still read whole-batch
intermediates robot by robot and remain up to 1.8 times slower at 4096 robots. CUDA is not
affected. The next run of this report will show the new numbers.

### Dynamics

RNEA, ABA and CRBA. CRBA is position-only: it reads `q` but not `v`/`a`/`tau`, and writes
the dense joint-space mass matrix. Pinocchio's CRBA is called with its default (`LOCAL`)
convention, which computes the same output; its `WORLD` convention also computes the
centroidal momentum matrix. The scalar CPU CRBA is a world-frame algorithm: composite
inertias are summed in origin-referenced form, and every entry is one 6-term dot product
$\langle S_{W,i}, I^c_{W,j}S_{W,j}\rangle$ of world-frame quantities. The SIMD CRBA uses
the same formulation; the CUDA CRBA keeps the local-frame ancestor walk, since the
world-frame version needs per-thread world transforms in global memory and was measured
slower there.

<!-- bench:begin family-dynamics -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 408 | 713 | 173 | 44.0 | 30.0 | 18.9 | **5.95** |
| ABA | 966 | 1,547 | 478 | 94.7 | 68.0 | 54.4 | **40.1** |
| CRBA | 354 | 356 | 188 | 77.7 | 34.0 | 21.6 | **6.71** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 650 | 1,233 | 294 | 57.7 | 42.1 | 32.9 | **12.0** |
| ABA | 1,646 | 2,502 | 798 | 138 | 104 | 89.3 | **66.3** |
| CRBA | 585 | 549 | 480 | 133 | 49.3 | 32.9 | **12.6** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1,193 | 2,425 | 552 | 89.6 | 71.3 | 61.6 | **26.6** |
| ABA | 3,151 | 5,240 | 1,522 | 235 | 192 | 166 | **126** |
| CRBA | 1,132 | 1,252 | 1,659 | 386 | 215 | 72.0 | **29.5** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 652 | 1,202 | 294 | 53.0 | 40.6 | 33.0 | **12.2** |
| ABA | 1,602 | 2,504 | 791 | 139 | 102 | 89.1 | **66.2** |
| CRBA | 591 | 541 | 513 | 131 | 49.8 | 32.9 | **12.6** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 642 | 1,230 | 293 | 52.5 | 41.7 | 33.0 | **12.2** |
| ABA | 1,626 | 2,499 | 791 | 140 | 103 | 89.7 | **66.1** |
| CRBA | 574 | 534 | 512 | 130 | 49.6 | 32.9 | **12.6** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 658 | 1,235 | 293 | 51.3 | 41.7 | 33.0 | **12.2** |
| ABA | 1,611 | 2,503 | 792 | 139 | 104 | 89.2 | **66.2** |
| CRBA | 593 | 541 | 512 | 128 | 49.4 | 32.9 | **12.6** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 500 | 915 | 210 | 43.3 | 33.0 | 24.4 | **8.64** |
| ABA | 1,253 | 2,015 | 593 | 109 | 80.2 | 68.1 | **50.6** |
| CRBA | 459 | 494 | 352 | 97.3 | 40.8 | 29.3 | **10.9** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2,171 | 4,743 | 1,089 | 164 | 134 | 116 | **52.4** |
| ABA | 5,874 | 10,313 | 2,895 | 432 | 379 | 313 | **238** |
| CRBA | 2,419 | 2,868 | 7,952 | 3,824 | 3,416 | 179 | **75.1** |

</details>
<!-- bench:end family-dynamics -->

<!-- bench:begin family-dynamics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.01x (1.01-1.03) | 1.03x (1.01-1.06) | 1.27x (1.17-1.42) | 1.38x (1.28-1.57) | 3.45x (3.27-3.62) | 4.46x (3.73-5.70) |
| ABA | 1.01x (1.01-1.01) | 1.02x (1.01-1.05) | 1.14x (1.10-1.21) | 1.20x (1.15-1.24) | 2.13x (2.05-2.14) | 1.79x (1.74-1.84) |
| CRBA | 1.01x (1.00-1.01) | 1.01x (1.00-1.02) | 1.10x (1.02-1.17) | 1.21x (1.01-1.37) | 8.47x (5.96-15.42) | 11.62x (9.06-18.39) |
<!-- bench:end family-dynamics-end-to-end -->

### Analytical derivatives

`rnea_derivatives` (`d tau / d q`, `d tau / d v`), `inverse_mass_matrix` (`Minv`) and
`aba_derivatives` (`d a / d q`, `d a / d v`, `d a / d tau`; fused, so it includes its own
`Minv`) against Pinocchio's `computeRNEADerivatives`, `computeMinverse` and
`computeABADerivatives`. The SIMD and CUDA rows leave their results in the batch.

<!-- bench:begin family-derivatives -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,119 | 2,606 | 888 | 169 | 118 | 222 | **105** |
| Minv | 926 | 866 | 531 | 103 | 73.6 | 84.8 | **51.8** |
| ABA-deriv | 3,492 | 3,809 | 1,557 | 276 | 205 | 331 | **184** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,332 | 4,223 | 1,565 | 272 | 196 | 313 | **147** |
| Minv | 1,655 | 1,404 | 965 | 165 | 125 | 129 | **85.7** |
| ABA-deriv | 5,639 | 5,942 | 2,739 | 460 | 363 | 484 | **269** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 6,847 | 8,859 | 5,735 | 1,324 | 916 | 732 | **365** |
| Minv | 3,999 | 3,389 | 2,655 | 479 | 406 | 319 | **207** |
| ABA-deriv | 12,731 | 14,644 | 9,546 | 2,547 | 1,474 | 1,215 | **692** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,338 | 4,233 | 1,570 | 270 | 197 | 311 | **147** |
| Minv | 1,617 | 1,416 | 974 | 166 | 122 | 129 | **85.9** |
| ABA-deriv | 5,589 | 5,937 | 2,762 | 460 | 367 | 482 | **269** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,345 | 4,231 | 1,564 | 267 | 197 | 310 | **147** |
| Minv | 1,604 | 1,398 | 979 | 166 | 124 | 130 | **85.9** |
| ABA-deriv | 5,624 | 5,911 | 2,751 | 460 | 367 | 481 | **269** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,349 | 4,226 | 1,560 | 269 | 196 | 310 | **147** |
| Minv | 1,619 | 1,407 | 969 | 165 | 125 | 129 | **85.9** |
| ABA-deriv | 5,638 | 5,943 | 2,754 | 457 | 367 | 482 | **269** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,775 | 3,471 | 1,201 | 211 | 156 | 300 | **137** |
| Minv | 1,293 | 1,132 | 717 | 131 | 94.4 | 118 | **69.3** |
| ABA-deriv | 4,651 | 5,064 | 2,140 | 358 | 277 | 459 | **248** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 14,078 | 18,172 | 17,327 | 8,270 | 6,652 | 1,605 | **743** |
| Minv | 10,551 | 8,267 | 11,069 | 3,573 | 3,072 | 877 | **544** |
| ABA-deriv | 31,025 | 37,009 | 29,386 | 13,314 | 10,892 | 3,580 | **1,963** |

</details>
<!-- bench:end family-derivatives -->

<!-- bench:begin family-derivatives-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 1.00x (1.00-1.01) | 1.00x (0.99-1.01) | 1.07x (1.01-1.08) | 1.07x (1.01-1.10) | 2.40x (1.80-4.09) | 2.62x (2.04-4.36) |
| Minv | 1.00x (1.00-1.00) | 1.00x (0.98-1.01) | 1.08x (1.04-1.20) | 1.09x (1.02-1.17) | 2.90x (2.25-3.94) | 2.57x (2.25-3.39) |
| ABA-deriv | 1.00x (1.00-1.01) | 1.00x (0.98-1.01) | 1.05x (1.01-1.08) | 1.08x (1.03-1.11) | 2.33x (1.78-3.07) | 2.30x (1.91-2.90) |
<!-- bench:end family-derivatives-end-to-end -->

Articulus time over Pinocchio time on the scalar CPU, over the robots:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.77x - 0.81x |
| Mass-matrix inverse | 1.07x - 1.28x |
| ABA derivatives | 0.84x - 0.95x |
<!-- bench:end derivatives-ranges -->

### Matrix-free products (JVP and VJP)

The `jvp` and `vjp` families time the matrix-free products against the dense alternative a
user would otherwise write on the same backend: assemble the Jacobian with the analytical
derivatives above, then multiply it with a vectorized matrix-vector product
(`benchmarks/host/matvec.hpp`). Directions are uniform in $[-1, 1]$; the `M` products
multiply the `da` direction and the `Minv` products the `dtau` one, on every backend. The
frame, body and COM Jacobian products and the configuration operations (`integrate`,
`difference`, `interpolate`) are in the same families.

Articulus has no dense $\partial M/\partial q$, so the two mass-matrix reverse-mode
baselines get $\bar q$ from central finite differences of `mass_matvec`/`inverse_mass_matvec`
over every coordinate ($2n_v$ calls); they bound what a user without the products would pay
rather than an optimized alternative. Pinocchio has no matrix-free products: its column is
the same dense baseline built from `computeRNEADerivatives` (which also fills `M`) or
`computeABADerivatives` and an Eigen product. The CUDA columns time the product alone (the
dense baselines on the device are the derivatives tables above). Every row checks the
product's output (or $\bar q$) against every other backend.

<!-- bench:begin family-jvp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 954 | - | 398 | 79.0 | 57.4 | 44.4 | **14.3** |
| M-matvec | 235 | - | 116 | 30.7 | 20.3 | 12.3 | **4.00** |
| ABA-jvp | 2,010 | - | 825 | 155 | 116 | 104 | **51.6** |
| Minv-matvec | 776 | - | 388 | 77.0 | 54.7 | 50.3 | **38.2** |
| Frame-jvp | 696 | - | 355 | 61.1 | 44.6 | 25.2 | **10.8** |
| Frame-J-jvp | 237 | - | 174 | 61.5 | 42.4 | 13.3 | **5.23** |
| Body-J-jvp | 233 | - | 173 | 64.0 | 44.0 | 13.3 | **5.17** |
| COM-J-jvp | 312 | - | 174 | 74.7 | 32.0 | 17.3 | **7.38** |
| RNEA-deriv+CRBA+matvec | 2,574 | 2,661 | 1,163 | 308 | **219** | - | - |
| CRBA+matvec | 372 | 387 | 245 | 90.3 | **60.5** | - | - |
| ABA-deriv+matvec | 3,576 | 3,911 | 1,579 | 335 | **266** | - | - |
| Minv+matvec | 966 | 894 | 552 | 121 | **89.7** | - | - |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,539 | - | 656 | 110 | 87.4 | 76.6 | **29.9** |
| M-matvec | 419 | - | 194 | 33.7 | 28.6 | 21.0 | **7.52** |
| ABA-jvp | 3,185 | - | 1,374 | 226 | 180 | 174 | **91.4** |
| Minv-matvec | 1,268 | - | 657 | 107 | 85.4 | 83.4 | **65.1** |
| Frame-jvp | 382 | - | 194 | 39.6 | 28.5 | 13.2 | **4.45** |
| Frame-J-jvp | 143 | - | 91.4 | 37.7 | 31.1 | 6.96 | **3.12** |
| Body-J-jvp | 141 | - | 91.3 | 38.9 | 31.9 | 6.94 | **3.12** |
| COM-J-jvp | 559 | - | 296 | 95.9 | 50.8 | 29.5 | **14.2** |
| RNEA-deriv+CRBA+matvec | 4,093 | 4,336 | 2,250 | 617 | **514** | - | - |
| CRBA+matvec | 605 | 598 | 538 | 187 | **118** | - | - |
| ABA-deriv+matvec | 5,713 | 6,073 | 2,884 | 652 | **589** | - | - |
| Minv+matvec | 1,670 | 1,489 | 997 | 226 | **184** | - | - |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 2,810 | - | 1,250 | 194 | 157 | 143 | **66.4** |
| M-matvec | 745 | - | 377 | 61.7 | 49.6 | 39.9 | **17.2** |
| ABA-jvp | 6,139 | - | 2,621 | 401 | 333 | 320 | **183** |
| Minv-matvec | 2,522 | - | 1,232 | 185 | 154 | 156 | **124** |
| Frame-jvp | 642 | - | 353 | 57.4 | 48.6 | 22.7 | **9.88** |
| Frame-J-jvp | 238 | - | 183 | 80.3 | 54.3 | 14.3 | **5.05** |
| Body-J-jvp | 235 | - | 182 | 85.9 | 54.9 | 14.2 | **5.05** |
| COM-J-jvp | 1,030 | - | 596 | 159 | 94.0 | 56.2 | **29.6** |
| RNEA-deriv+CRBA+matvec | 8,357 | 9,053 | 7,466 | 2,214 | **2,140** | - | - |
| CRBA+matvec | 1,241 | 1,373 | 1,919 | 632 | **476** | - | - |
| ABA-deriv+matvec | 12,951 | 14,979 | 9,277 | 2,833 | **2,513** | - | - |
| Minv+matvec | 4,102 | 3,564 | 2,849 | 735 | **701** | - | - |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,547 | - | 654 | 110 | 88.0 | 76.5 | **30.1** |
| M-matvec | 425 | - | 193 | 33.7 | 28.7 | 21.0 | **8.15** |
| ABA-jvp | 3,191 | - | 1,364 | 227 | 182 | 173 | **91.4** |
| Minv-matvec | 1,256 | - | 653 | 106 | 85.1 | 83.5 | **65.0** |
| Frame-jvp | 384 | - | 196 | 37.2 | 28.4 | 13.2 | **4.46** |
| Frame-J-jvp | 144 | - | 91.7 | 36.9 | 30.9 | 6.97 | **3.12** |
| Body-J-jvp | 144 | - | 91.2 | 39.5 | 31.5 | 6.96 | **3.11** |
| COM-J-jvp | 567 | - | 297 | 95.7 | 50.8 | 29.5 | **14.2** |
| RNEA-deriv+CRBA+matvec | 4,102 | 4,355 | 2,254 | 609 | **513** | - | - |
| CRBA+matvec | 618 | 610 | 538 | 190 | **121** | - | - |
| ABA-deriv+matvec | 5,727 | 6,065 | 2,905 | 652 | **589** | - | - |
| Minv+matvec | 1,668 | 1,480 | 1,021 | 222 | **184** | - | - |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,534 | - | 655 | 110 | 88.5 | 76.5 | **30.1** |
| M-matvec | 413 | - | 197 | 34.5 | 28.7 | 21.0 | **8.12** |
| ABA-jvp | 3,193 | - | 1,366 | 226 | 181 | 174 | **91.4** |
| Minv-matvec | 1,252 | - | 651 | 105 | 84.9 | 83.5 | **65.2** |
| Frame-jvp | 380 | - | 196 | 37.2 | 28.5 | 13.2 | **4.45** |
| Frame-J-jvp | 141 | - | 91.4 | 38.0 | 31.1 | 6.97 | **3.12** |
| Body-J-jvp | 137 | - | 91.3 | 39.4 | 31.5 | 6.96 | **3.12** |
| COM-J-jvp | 563 | - | 298 | 95.1 | 51.3 | 29.5 | **14.2** |
| RNEA-deriv+CRBA+matvec | 4,111 | 4,320 | 2,266 | 612 | **511** | - | - |
| CRBA+matvec | 607 | 590 | 537 | 184 | **120** | - | - |
| ABA-deriv+matvec | 5,727 | 6,071 | 2,905 | 650 | **590** | - | - |
| Minv+matvec | 1,665 | 1,482 | 1,011 | 225 | **187** | - | - |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,558 | - | 654 | 111 | 88.2 | 76.5 | **30.2** |
| M-matvec | 430 | - | 194 | 33.9 | 28.6 | 21.0 | **8.12** |
| ABA-jvp | 3,216 | - | 1,364 | 226 | 180 | 174 | **91.4** |
| Minv-matvec | 1,265 | - | 653 | 105 | 84.4 | 83.4 | **65.1** |
| Frame-jvp | 384 | - | 196 | 37.2 | 28.4 | 13.2 | **4.45** |
| Frame-J-jvp | 143 | - | 91.1 | 38.1 | 30.7 | 6.97 | **3.12** |
| Body-J-jvp | 144 | - | 90.9 | 39.7 | 31.7 | 6.96 | **3.12** |
| COM-J-jvp | 574 | - | 296 | 96.9 | 50.9 | 29.5 | **14.2** |
| RNEA-deriv+CRBA+matvec | 4,118 | 4,329 | 2,253 | 607 | **509** | - | - |
| CRBA+matvec | 615 | 599 | 538 | 185 | **120** | - | - |
| ABA-deriv+matvec | 5,735 | 6,085 | 2,913 | 649 | **590** | - | - |
| Minv+matvec | 1,676 | 1,491 | 1,011 | 225 | **185** | - | - |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,170 | - | 497 | 91.2 | 69.3 | 57.3 | **20.1** |
| M-matvec | 298 | - | 139 | 33.4 | 22.7 | 15.4 | **4.98** |
| ABA-jvp | 2,488 | - | 1,032 | 181 | 140 | 132 | **67.3** |
| Minv-matvec | 972 | - | 485 | 87.9 | 66.3 | 63.0 | **48.4** |
| Frame-jvp | 795 | - | 391 | 64.7 | 50.2 | 28.4 | **12.3** |
| Frame-J-jvp | 281 | - | 199 | 67.9 | 48.2 | 16.4 | **5.86** |
| Body-J-jvp | 280 | - | 198 | 71.4 | 49.7 | 16.3 | **5.83** |
| COM-J-jvp | 405 | - | 217 | 84.6 | 39.2 | 22.3 | **10.0** |
| RNEA-deriv+CRBA+matvec | 3,344 | 3,550 | 1,623 | 409 | **326** | - | - |
| CRBA+matvec | 479 | 524 | 380 | 125 | **85.0** | - | - |
| ABA-deriv+matvec | 4,709 | 5,149 | 2,190 | 456 | **380** | - | - |
| Minv+matvec | 1,317 | 1,183 | 753 | 160 | **131** | - | - |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 5,196 | - | 2,457 | 367 | 310 | 272 | **130** |
| M-matvec | 1,391 | - | 748 | 117 | 95.3 | 75.9 | **35.3** |
| ABA-jvp | 11,615 | - | 5,190 | 755 | 658 | 609 | **352** |
| Minv-matvec | 4,723 | - | 2,435 | 347 | 307 | 295 | **238** |
| Frame-jvp | 1,102 | - | 637 | 99.0 | 81.2 | 38.4 | **17.3** |
| Frame-J-jvp | 436 | - | 390 | 164 | 140 | 26.3 | **12.1** |
| Body-J-jvp | 424 | - | 390 | 164 | 133 | 26.2 | **12.0** |
| COM-J-jvp | 1,973 | - | 1,139 | 245 | 173 | 106 | **58.7** |
| RNEA-deriv+CRBA+matvec | 17,615 | 18,736 | 27,800 | 14,588 | **12,658** | - | - |
| CRBA+matvec | **2,602** | 3,185 | 8,720 | 4,565 | 4,144 | - | - |
| ABA-deriv+matvec | 31,808 | 37,560 | 31,869 | 15,963 | **13,647** | - | - |
| Minv+matvec | 10,858 | 8,457 | 11,886 | 4,248 | **3,954** | - | - |

</details>
<!-- bench:end family-jvp -->

<!-- bench:begin family-jvp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) |
| Frame-J-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.04x (1.00-1.07) | 1.01x (0.96-1.02) |
| Body-J-jvp | 1.00x (1.00-1.01) | 1.00x (0.99-1.00) | 1.00x (1.00-1.05) | 1.00x (0.99-1.02) |
| COM-J-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.01x (0.95-1.12) | 1.00x (0.99-1.01) |
<!-- bench:end family-jvp-end-to-end -->

<!-- bench:begin family-vjp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 908 | - | 390 | 84.3 | 61.6 | 44.7 | **16.9** |
| ABA-vjp | 1,997 | - | 837 | 166 | 115 | 106 | **54.2** |
| M-matvec-vjp | 1,830 | - | 687 | 151 | 107 | 80.2 | **26.7** |
| Minv-matvec-vjp | 3,406 | - | 1,459 | 346 | 223 | 144 | **64.4** |
| Frame-vjp | 728 | - | 386 | 74.0 | 52.9 | 29.5 | **12.3** |
| Frame-J-vjp | 223 | - | 166 | 33.9 | 22.8 | 12.4 | **4.14** |
| Body-J-vjp | 221 | - | 163 | 33.4 | 22.4 | 12.0 | **4.04** |
| COM-J-vjp | 329 | - | 211 | 47.0 | 28.9 | 16.2 | **6.67** |
| RNEA-deriv+CRBA+matvec^T | 2,584 | 2,710 | 1,202 | 303 | **222** | - | - |
| ABA-deriv+matvec^T | 3,546 | 3,950 | 1,558 | 344 | **267** | - | - |
| CRBA+FD(2nv)+matvec | 4,702 | - | 2,423 | 757 | **577** | - | - |
| Minv+FD(2nv)+matvec | 13,163 | - | 6,507 | 1,535 | **1,087** | - | - |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,546 | - | 639 | 118 | 90.0 | 77.6 | **31.6** |
| ABA-vjp | 3,324 | - | 1,374 | 232 | 183 | 179 | **94.8** |
| M-matvec-vjp | 3,104 | - | 1,134 | 211 | 156 | 142 | **57.4** |
| Minv-matvec-vjp | 5,733 | - | 2,415 | 436 | 332 | 245 | **127** |
| Frame-vjp | 400 | - | 218 | 44.9 | 34.9 | 14.9 | **5.54** |
| Frame-J-vjp | 139 | - | 80.8 | 23.8 | 16.8 | 6.08 | **2.56** |
| Body-J-vjp | 135 | - | 80.6 | 23.3 | 16.7 | 5.72 | **2.51** |
| COM-J-vjp | 591 | - | 338 | 65.1 | 44.3 | 27.3 | **12.4** |
| RNEA-deriv+CRBA+matvec^T | 4,134 | 4,310 | 2,234 | 603 | **493** | - | - |
| ABA-deriv+matvec^T | 5,792 | 6,089 | 2,855 | 639 | **578** | - | - |
| CRBA+FD(2nv)+matvec | 13,222 | - | 6,196 | 1,627 | **1,350** | - | - |
| Minv+FD(2nv)+matvec | 35,573 | - | 17,555 | 3,370 | **2,735** | - | - |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 2,854 | - | 1,240 | 205 | 164 | 145 | **70.8** |
| ABA-vjp | 6,469 | - | 2,719 | 413 | 345 | 328 | **191** |
| M-matvec-vjp | 5,695 | - | 2,237 | 357 | 286 | 272 | **134** |
| Minv-matvec-vjp | 10,910 | - | 4,682 | 736 | 601 | 459 | **277** |
| Frame-vjp | 674 | - | 399 | 75.8 | 52.6 | 26.5 | **11.3** |
| Frame-J-vjp | 225 | - | 154 | 34.2 | 24.0 | 11.4 | **3.89** |
| Body-J-vjp | 221 | - | 153 | 34.3 | 24.0 | 11.1 | **3.84** |
| COM-J-vjp | 1,078 | - | 682 | 105 | 79.8 | 52.4 | **25.6** |
| RNEA-deriv+CRBA+matvec^T | 8,425 | 9,109 | 7,418 | 2,197 | **2,162** | - | - |
| ABA-deriv+matvec^T | 13,241 | 14,945 | 9,250 | 2,833 | **2,440** | - | - |
| CRBA+FD(2nv)+matvec | 43,713 | - | 23,724 | 5,744 | **4,885** | - | - |
| Minv+FD(2nv)+matvec | 130,510 | - | 63,714 | 11,961 | **9,938** | - | - |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,513 | - | 643 | 118 | 89.7 | 77.7 | **31.8** |
| ABA-vjp | 3,291 | - | 1,413 | 234 | 184 | 179 | **94.7** |
| M-matvec-vjp | 3,045 | - | 1,152 | 204 | 157 | 142 | **57.6** |
| Minv-matvec-vjp | 5,630 | - | 2,446 | 435 | 331 | 245 | **126** |
| Frame-vjp | 399 | - | 219 | 46.3 | 34.7 | 14.7 | **5.53** |
| Frame-J-vjp | 137 | - | 78.9 | 23.4 | 16.9 | 6.06 | **2.56** |
| Body-J-vjp | 136 | - | 78.1 | 23.4 | 16.7 | 5.84 | **2.51** |
| COM-J-vjp | 603 | - | 339 | 63.9 | 44.6 | 27.3 | **12.6** |
| RNEA-deriv+CRBA+matvec^T | 4,097 | 4,330 | 2,252 | 599 | **498** | - | - |
| ABA-deriv+matvec^T | 5,759 | 6,068 | 2,877 | 640 | **582** | - | - |
| CRBA+FD(2nv)+matvec | 13,168 | - | 6,175 | 1,637 | **1,345** | - | - |
| Minv+FD(2nv)+matvec | 35,384 | - | 17,918 | 3,407 | **2,734** | - | - |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,499 | - | 644 | 119 | 89.4 | 77.7 | **31.8** |
| ABA-vjp | 3,285 | - | 1,397 | 234 | 183 | 179 | **94.7** |
| M-matvec-vjp | 3,021 | - | 1,144 | 209 | 157 | 142 | **57.6** |
| Minv-matvec-vjp | 5,600 | - | 2,437 | 437 | 332 | 245 | **126** |
| Frame-vjp | 392 | - | 218 | 46.8 | 34.5 | 14.8 | **5.53** |
| Frame-J-vjp | 136 | - | 79.6 | 23.4 | 16.9 | 6.07 | **2.56** |
| Body-J-vjp | 133 | - | 78.2 | 23.0 | 16.7 | 5.82 | **2.51** |
| COM-J-vjp | 597 | - | 338 | 64.0 | 44.5 | 27.3 | **12.6** |
| RNEA-deriv+CRBA+matvec^T | 4,067 | 4,294 | 2,242 | 595 | **487** | - | - |
| ABA-deriv+matvec^T | 5,740 | 6,060 | 2,900 | 643 | **583** | - | - |
| CRBA+FD(2nv)+matvec | 12,890 | - | 6,158 | 1,636 | **1,343** | - | - |
| Minv+FD(2nv)+matvec | 34,764 | - | 17,549 | 3,371 | **2,723** | - | - |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,522 | - | 643 | 121 | 89.9 | 77.6 | **31.8** |
| ABA-vjp | 3,304 | - | 1,404 | 236 | 183 | 179 | **94.6** |
| M-matvec-vjp | 3,060 | - | 1,146 | 206 | 154 | 142 | **57.6** |
| Minv-matvec-vjp | 5,694 | - | 2,436 | 436 | 330 | 245 | **126** |
| Frame-vjp | 399 | - | 220 | 46.7 | 34.8 | 14.7 | **5.52** |
| Frame-J-vjp | 138 | - | 79.5 | 23.6 | 17.0 | 6.06 | **2.56** |
| Body-J-vjp | 137 | - | 78.5 | 23.2 | 16.8 | 5.83 | **2.51** |
| COM-J-vjp | 606 | - | 336 | 64.3 | 44.6 | 27.3 | **12.6** |
| RNEA-deriv+CRBA+matvec^T | 4,105 | 4,355 | 2,250 | 599 | **495** | - | - |
| ABA-deriv+matvec^T | 5,710 | 6,144 | 2,876 | 642 | **579** | - | - |
| CRBA+FD(2nv)+matvec | 13,302 | - | 6,160 | 1,627 | **1,344** | - | - |
| Minv+FD(2nv)+matvec | 35,186 | - | 17,823 | 3,384 | **2,732** | - | - |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,156 | - | 475 | 95.1 | 71.1 | 58.3 | **22.6** |
| ABA-vjp | 2,515 | - | 1,039 | 186 | 140 | 135 | **69.9** |
| M-matvec-vjp | 2,313 | - | 842 | 170 | 123 | 106 | **38.7** |
| Minv-matvec-vjp | 4,272 | - | 1,803 | 365 | 261 | 185 | **88.4** |
| Frame-vjp | 831 | - | 425 | 76.9 | 56.4 | 33.1 | **14.1** |
| Frame-J-vjp | 266 | - | 181 | 36.9 | 24.7 | 13.9 | **4.69** |
| Body-J-vjp | 264 | - | 179 | 35.9 | 24.7 | 13.6 | **4.63** |
| COM-J-vjp | 427 | - | 242 | 54.3 | 34.3 | 20.6 | **8.85** |
| RNEA-deriv+CRBA+matvec^T | 3,358 | 3,575 | 1,611 | 413 | **324** | - | - |
| ABA-deriv+matvec^T | 4,692 | 5,242 | 2,198 | 465 | **390** | - | - |
| CRBA+FD(2nv)+matvec | 7,438 | - | 3,404 | 1,070 | **821** | - | - |
| Minv+FD(2nv)+matvec | 20,637 | - | 9,898 | 2,098 | **1,633** | - | - |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 5,340 | - | 2,441 | 376 | 312 | 275 | **137** |
| ABA-vjp | 11,957 | - | 5,324 | 795 | 672 | 627 | **372** |
| M-matvec-vjp | 10,758 | - | 4,352 | 669 | 529 | 519 | **265** |
| Minv-matvec-vjp | 19,996 | - | 9,169 | 1,382 | 1,152 | 870 | **540** |
| Frame-vjp | 1,157 | - | 719 | 122 | 92.2 | 46.1 | **20.6** |
| Frame-J-vjp | 399 | - | 292 | 55.4 | 39.0 | 19.2 | **8.54** |
| Body-J-vjp | 389 | - | 289 | 54.6 | 39.0 | 19.1 | **8.45** |
| COM-J-vjp | 2,049 | - | 1,306 | 192 | 149 | 98.0 | **50.5** |
| RNEA-deriv+CRBA+matvec^T | 17,682 | 18,446 | 28,062 | 14,767 | **12,719** | - | - |
| ABA-deriv+matvec^T | 31,984 | 36,931 | 31,940 | 16,010 | **13,772** | - | - |
| CRBA+FD(2nv)+matvec | 154,028 | - | 94,938 | 24,311 | **20,848** | - | - |
| Minv+FD(2nv)+matvec | 448,101 | - | 245,868 | 44,199 | **39,655** | - | - |

</details>
<!-- bench:end family-vjp -->

<!-- bench:begin family-vjp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) | 1.00x (0.99-1.00) | 1.00x (0.99-1.00) |
| Frame-J-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.00x (0.99-1.02) | 1.00x (1.00-1.01) |
| Body-J-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) |
| COM-J-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) |
<!-- bench:end family-vjp-end-to-end -->

### Kinematics

Forward kinematics, frame poses, and body and frame velocities and accelerations.
`update_frame_velocities` and `update_frame_accelerations` (`FrameVelAll`/`FrameAccAll`)
update every registered frame, while `frame_velocity` and `frame_acceleration`
(`FrameVelTarget`/`FrameAccTarget`) update only the selected target after the body
kinematics are cached. The target rows and Pinocchio's
`getFrameVelocity`/`getFrameAcceleration` are like-for-like; the all-frame rows measure
complete frame-cache production and are compared only between Articulus backends. Every
model gets the same fixed tool frame. The target queries cost a few nanoseconds per robot,
so on the threaded SIMD backends they measure thread dispatch rather than the query.

<!-- bench:begin family-kinematics -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 135 | 150 | 79.3 | 18.7 | 17.0 | 8.69 | **2.60** |
| FramePose | 19.7 | 11.9 | 6.14 | 10.0 | 9.98 | 0.86 | **0.54** |
| FK+Frames | 144 | 164 | 85.3 | 32.4 | 28.7 | 9.59 | **3.14** |
| BodyVel | 214 | 253 | 119 | 41.3 | 35.6 | 12.0 | **3.81** |
| FrameVelAll | 16.0 | - | 4.12 | 9.85 | 9.80 | 0.63 | **0.49** |
| FrameVelTarget | 6.15 | 13.4 | 3.80 | 9.79 | 9.76 | 0.65 | **0.52** |
| BodyAcc | 308 | 430 | 155 | 72.0 | 62.8 | 14.9 | **5.82** |
| FrameAccAll | 16.0 | - | 4.09 | 9.88 | 9.70 | 0.63 | **0.50** |
| FrameAccTarget | 5.32 | 13.4 | 3.75 | 9.86 | 9.81 | 0.65 | **0.52** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 276 | 316 | 134 | 26.9 | 22.9 | 13.7 | **4.37** |
| FramePose | 303 | 213 | 199 | 101 | 91.3 | 14.9 | **6.18** |
| FK+Frames | 568 | 535 | 350 | 217 | 241 | 28.6 | **11.5** |
| BodyVel | 394 | 425 | 206 | 56.1 | 56.0 | 19.7 | **7.80** |
| FrameVelAll | 190 | - | 90.8 | 17.9 | 16.2 | 8.56 | **3.01** |
| FrameVelTarget | 6.09 | 13.4 | 4.02 | 9.84 | 9.86 | 0.63 | **0.52** |
| BodyAcc | 516 | 702 | 280 | 115 | 114 | 25.1 | **10.6** |
| FrameAccAll | 190 | - | 91.1 | 17.7 | 16.0 | 8.59 | **3.33** |
| FrameAccTarget | 5.23 | 13.4 | 4.06 | 9.73 | 9.71 | 0.63 | **0.52** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 479 | 605 | 275 | 88.3 | 89.2 | 24.7 | **9.49** |
| FramePose | 592 | 499 | 575 | 446 | 463 | 30.8 | **11.4** |
| FK+Frames | 1,064 | 1,121 | 874 | 644 | 713 | 55.7 | **21.2** |
| BodyVel | 691 | 885 | 488 | 304 | 323 | 35.7 | **15.9** |
| FrameVelAll | 370 | - | 220 | 94.8 | 81.7 | 16.4 | **7.61** |
| FrameVelTarget | 5.98 | 13.4 | 4.09 | 9.80 | 9.79 | 0.64 | **0.52** |
| BodyAcc | 940 | 1,438 | 688 | 487 | 500 | 45.8 | **23.0** |
| FrameAccAll | 369 | - | 220 | 94.8 | 81.9 | 16.4 | **7.59** |
| FrameAccTarget | 5.14 | 13.4 | 4.15 | 9.69 | 9.75 | 0.64 | **0.52** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 290 | 324 | 134 | 26.8 | 22.5 | 13.7 | **4.39** |
| FramePose | 455 | 361 | 364 | 236 | 245 | 23.7 | **8.60** |
| FK+Frames | 735 | 687 | 490 | 364 | 389 | 37.5 | **13.8** |
| BodyVel | 413 | 431 | 207 | 52.2 | 50.5 | 19.7 | **7.81** |
| FrameVelAll | 285 | - | 145 | 24.5 | 22.5 | 12.4 | **5.82** |
| FrameVelTarget | 6.04 | 13.4 | 4.02 | 9.88 | 9.78 | 0.64 | **0.52** |
| BodyAcc | 536 | 703 | 282 | 110 | 104 | 25.1 | **10.7** |
| FrameAccAll | 284 | - | 146 | 24.6 | 21.7 | 12.3 | **5.87** |
| FrameAccTarget | 5.24 | 13.4 | 4.05 | 9.87 | 9.81 | 0.64 | **0.53** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 267 | 304 | 133 | 26.8 | 22.5 | 13.7 | **4.39** |
| FramePose | 455 | 350 | 366 | 236 | 244 | 23.6 | **8.61** |
| FK+Frames | 712 | 658 | 492 | 362 | 388 | 37.5 | **13.9** |
| BodyVel | 387 | 411 | 207 | 53.3 | 50.3 | 19.7 | **7.80** |
| FrameVelAll | 284 | - | 146 | 24.4 | 22.3 | 12.3 | **5.82** |
| FrameVelTarget | 6.24 | 13.4 | 4.05 | 9.74 | 9.76 | 0.64 | **0.52** |
| BodyAcc | 513 | 699 | 280 | 110 | 104 | 25.1 | **10.7** |
| FrameAccAll | 284 | - | 146 | 23.9 | 21.8 | 12.3 | **5.87** |
| FrameAccTarget | 5.24 | 13.4 | 4.06 | 9.72 | 9.81 | 0.64 | **0.53** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 280 | 313 | 134 | 26.8 | 22.6 | 13.7 | **4.39** |
| FramePose | 454 | 350 | 368 | 236 | 244 | 23.6 | **8.62** |
| FK+Frames | 725 | 672 | 490 | 362 | 388 | 37.5 | **13.8** |
| BodyVel | 401 | 422 | 207 | 52.1 | 51.0 | 19.7 | **7.79** |
| FrameVelAll | 284 | - | 147 | 24.7 | 22.4 | 12.4 | **5.82** |
| FrameVelTarget | 6.24 | 13.4 | 4.03 | 9.89 | 9.81 | 0.64 | **0.52** |
| BodyAcc | 523 | 704 | 281 | 110 | 103 | 25.1 | **10.7** |
| FrameAccAll | 284 | - | 146 | 24.9 | 21.7 | 12.3 | **5.87** |
| FrameAccTarget | 5.23 | 13.4 | 4.06 | 9.80 | 9.78 | 0.64 | **0.53** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 173 | 212 | 93.8 | 21.0 | 17.9 | 10.4 | **3.19** |
| FramePose | 202 | 157 | 81.2 | 19.7 | 18.7 | 10.2 | **4.27** |
| FK+Frames | 363 | 377 | 200 | 79.6 | 71.5 | 20.6 | **8.08** |
| BodyVel | 266 | 324 | 144 | 42.9 | 35.3 | 15.1 | **5.60** |
| FrameVelAll | 127 | - | 58.6 | 14.5 | 13.1 | 5.91 | **1.95** |
| FrameVelTarget | 5.97 | 13.4 | 3.99 | 9.92 | 9.80 | 0.65 | **0.52** |
| BodyAcc | 380 | 551 | 194 | 78.0 | 59.1 | 19.1 | **7.70** |
| FrameAccAll | 127 | - | 58.7 | 14.6 | 13.2 | 5.90 | **1.97** |
| FrameAccTarget | 5.11 | 13.5 | 3.99 | 9.88 | 9.71 | 0.66 | **0.53** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 902 | 1,300 | 641 | 387 | 410 | 45.3 | **18.3** |
| FramePose | 956 | 836 | 982 | 841 | 875 | 46.0 | **18.6** |
| FK+Frames | 1,875 | 2,174 | 1,635 | 1,297 | 1,346 | 91.6 | **37.0** |
| BodyVel | 1,307 | 1,777 | 1,078 | 802 | 829 | 66.5 | **29.9** |
| FrameVelAll | 599 | - | 503 | 349 | 364 | 26.3 | **12.4** |
| FrameVelTarget | 6.17 | 13.4 | 3.97 | 9.83 | 9.82 | 0.66 | **0.52** |
| BodyAcc | 1,719 | 2,779 | 1,487 | 1,140 | 1,161 | 85.9 | **43.9** |
| FrameAccAll | 594 | - | 502 | 344 | 360 | 26.3 | **12.4** |
| FrameAccTarget | 5.32 | 13.4 | 3.99 | 9.91 | 9.81 | 0.65 | **0.52** |

</details>
<!-- bench:end family-kinematics -->

<!-- bench:begin family-kinematics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| FK | 1.07x (1.07-1.10) | 1.82x (1.75-2.00) | 2.87x (2.50-4.39) | 3.23x (2.36-4.55) | 20.49x (20.38-20.91) | 32.54x (25.42-37.14) |
| FramePose | 2.05x (1.79-8.24) | 3.62x (3.37-15.59) | 4.52x (3.28-20.49) | 4.41x (3.29-23.91) | 44.74x (42.53-79.16) | 58.66x (56.22-65.73) |
| FK+Frames | 1.15x (1.08-1.19) | 3.04x (1.77-3.08) | 3.19x (2.09-5.66) | 2.97x (2.45-6.67) | 31.41x (21.42-32.40) | 40.95x (33.64-44.33) |
| BodyVel | 1.05x (1.04-1.06) | 1.41x (1.31-1.42) | 2.09x (1.48-2.39) | 2.21x (1.45-2.57) | 9.44x (9.13-9.96) | 13.11x (10.52-18.01) |
| FrameVelAll | 4.98x (4.33-15.81) | 6.31x (5.04-31.59) | 22.65x (6.17-28.90) | 26.35x (5.91-32.76) | 46.02x (44.58-96.87) | 50.89x (48.51-72.11) |
| FrameVelTarget | 67.20x (36.61-217.99) | 60.01x (35.50-290.66) | 13.72x (9.53-97.25) | 12.54x (8.22-99.75) | 141.30x (92.78-417.42) | 88.07x (60.60-266.02) |
| BodyAcc | 1.07x (1.06-1.07) | 1.33x (1.25-1.36) | 1.69x (1.35-1.87) | 1.85x (1.35-2.04) | 7.62x (7.28-8.16) | 9.84x (7.47-12.04) |
| FrameAccAll | 5.69x (4.75-21.86) | 7.53x (6.09-40.54) | 27.22x (7.18-34.04) | 32.27x (7.02-39.70) | 46.58x (45.00-102.01) | 51.88x (48.48-72.30) |
| FrameAccTarget | 102.38x (60.38-327.51) | 78.12x (45.49-392.42) | 19.73x (13.09-130.03) | 18.64x (11.07-134.38) | 149.34x (98.35-454.56) | 93.81x (64.36-295.50) |
<!-- bench:end family-kinematics-end-to-end -->

### Jacobians and their time derivatives

The body and frame Jacobian rows are target-only. Articulus walks the selected support
path. Pinocchio uses `computeJointJacobian` for the local body row, and
`computeFrameJacobian` for the world body row (through an identity body frame) and both
tool-frame rows. Articulus `ReferenceFrame::LocalWorldAligned` keeps the target origin while
expressing the columns in world axes, so the corresponding Pinocchio reference is
`LOCAL_WORLD_ALIGNED`, not Pinocchio's world-origin `WORLD` convention (Articulus'
`ReferenceFrame::World`). The `JacobianTree` rows compute every joint column, against
Pinocchio's `computeJointJacobians`.

**Row definitions.** A target Jacobian can be timed two ways, and the two differ by about
2-3.5x:

- `BodyJac-*` / `FrameJac-*`: computed from `q`, so the support-path forward kinematics is
  **included**. This is what Pinocchio's `computeJointJacobian(q)` does, and every backend's
  standard row measures it (scalar and SIMD call the `q` overload; CUDA discards the cached
  poses with `Batch::invalidate_body_state()` before each call).
- `BodyJac-L-cached` / `FrameJac-L-cached`: the body poses are already valid, so only the
  Jacobian assembly is timed. Compare cached rows only with cached rows.

The time-derivative rows follow the same rule: the standard rows include the kinematics
(poses and the velocity pass), and the `-cached` rows read the caches that `JacDotTree`
builds. Pinocchio has no single-target time-variation call: its `JacDotTree` is
`computeJointJacobiansTimeVariation` (the whole tree, which also computes the Jacobians), its
`BodyJacDot` / `FrameJacDot` rows are that plus `getJointJacobianTimeVariation` /
`getFrameJacobianTimeVariation`, and its `-cached` rows are the getters alone.

<!-- bench:begin family-jacobian -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 63.0 | 193 | 20.8 | 11.4 | 10.9 | 2.46 | **1.31** |
| BodyJac-L | 228 | 220 | 200 | 74.3 | 42.3 | 11.7 | **3.77** |
| BodyJac-W | 245 | 273 | 200 | 77.2 | 42.0 | 12.2 | **3.80** |
| FrameJac-L | 231 | 218 | 201 | 78.2 | 42.1 | 11.9 | **3.86** |
| FrameJac-W | 248 | 273 | 201 | 77.9 | 42.3 | 12.4 | **3.87** |
| BodyJac-L-cached | 93.8 | - | 109 | 65.3 | 30.3 | 3.55 | **1.52** |
| FrameJac-L-cached | 98.0 | - | 111 | 65.9 | 30.5 | 3.82 | **1.60** |
| JacDotTree | 360 | 403 | 203 | 91.3 | 85.7 | 17.1 | **6.14** |
| BodyJacDot-L | 501 | 654 | 270 | 200 | 115 | 19.5 | **6.03** |
| BodyJacDot-W | 454 | 513 | 260 | 198 | 115 | 17.6 | **5.95** |
| FrameJacDot-L | 503 | 670 | 270 | 199 | 115 | 19.7 | **6.07** |
| FrameJacDot-W | 457 | 534 | 259 | 198 | 115 | 17.8 | **5.99** |
| BodyJacDot-L-cached | 173 | 252 | 130 | 139 | 59.2 | 5.11 | **1.69** |
| FrameJacDot-L-cached | 179 | 254 | 130 | 139 | 57.3 | 5.35 | **1.77** |
| JacobianTree-cached | - | **62.9** | - | - | - | - | - |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.3 | 355 | 35.7 | 13.7 | 12.1 | 4.98 | **1.89** |
| BodyJac-L | 137 | 121 | 153 | 60.6 | 31.9 | 6.22 | **2.33** |
| BodyJac-W | 144 | 142 | 153 | 62.0 | 32.0 | 6.43 | **2.34** |
| FrameJac-L | 141 | 118 | 154 | 62.8 | 32.1 | 6.59 | **2.40** |
| FrameJac-W | 148 | 140 | 154 | 64.6 | 32.3 | 6.81 | **2.41** |
| BodyJac-L-cached | 55.6 | - | 111 | 57.5 | 27.7 | 2.14 | **1.16** |
| FrameJac-L-cached | 60.7 | - | 112 | 57.3 | 27.9 | 2.39 | **1.26** |
| JacDotTree | 638 | 674 | 490 | 283 | 290 | 29.4 | **11.4** |
| BodyJacDot-L | 538 | 792 | 369 | 179 | 141 | 23.4 | **9.07** |
| BodyJacDot-W | 517 | 731 | 368 | 183 | 142 | 22.6 | **9.04** |
| FrameJacDot-L | 541 | 1,036 | 371 | 187 | 142 | 23.7 | **9.08** |
| FrameJacDot-W | 522 | 970 | 365 | 185 | 142 | 22.8 | **9.05** |
| BodyJacDot-L-cached | 102 | 115 | 127 | 90.1 | 41.4 | 2.86 | **1.24** |
| FrameJacDot-L-cached | 105 | 126 | 129 | 90.4 | 41.5 | 3.14 | **1.33** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 176 | 708 | 106 | 29.7 | 17.9 | 8.59 | **4.98** |
| BodyJac-L | 229 | 210 | 302 | 92.8 | 52.2 | 11.7 | **4.39** |
| BodyJac-W | 243 | 262 | 302 | 92.7 | 52.1 | 12.1 | **4.41** |
| FrameJac-L | 234 | 208 | 302 | 92.5 | 52.4 | 12.0 | **4.46** |
| FrameJac-W | 247 | 262 | 303 | 92.6 | 52.3 | 12.4 | **4.48** |
| BodyJac-L-cached | 92.4 | - | 221 | 82.7 | 42.9 | 4.98 | **1.74** |
| FrameJac-L-cached | 97.1 | - | 221 | 82.6 | 43.0 | 5.20 | **1.82** |
| JacDotTree | 1,164 | 1,427 | 1,099 | 781 | 794 | 54.2 | **25.0** |
| BodyJacDot-L | 960 | 1,631 | 868 | 537 | 503 | 42.9 | **18.1** |
| BodyJacDot-W | 919 | 1,512 | 859 | 535 | 504 | 41.4 | **18.0** |
| FrameJacDot-L | 965 | 2,174 | 873 | 536 | 504 | 43.1 | **18.1** |
| FrameJacDot-W | 922 | 2,054 | 867 | 534 | 503 | 41.5 | **18.0** |
| BodyJacDot-L-cached | 162 | 223 | 246 | 115 | 56.7 | 6.23 | **1.85** |
| FrameJacDot-L-cached | 168 | 227 | 247 | 117 | 56.7 | 6.48 | **1.93** |
| JacobianTree-cached | - | **212** | - | - | - | - | - |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 96.9 | 372 | 35.9 | 13.2 | 12.0 | 4.94 | **1.90** |
| BodyJac-L | 141 | 120 | 152 | 59.5 | 31.9 | 6.09 | **2.33** |
| BodyJac-W | 147 | 142 | 155 | 61.1 | 32.0 | 6.30 | **2.34** |
| FrameJac-L | 145 | 118 | 153 | 62.9 | 32.1 | 6.37 | **2.40** |
| FrameJac-W | 151 | 141 | 153 | 62.9 | 32.2 | 6.59 | **2.41** |
| BodyJac-L-cached | 57.1 | - | 110 | 57.0 | 27.7 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.6 | - | 111 | 57.1 | 27.7 | 2.39 | **1.26** |
| JacDotTree | 640 | 718 | 486 | 282 | 298 | 29.3 | **11.4** |
| BodyJacDot-L | 539 | 836 | 366 | 172 | 142 | 23.4 | **9.08** |
| BodyJacDot-W | 521 | 776 | 365 | 172 | 144 | 22.6 | **9.05** |
| FrameJacDot-L | 543 | 1,206 | 365 | 176 | 143 | 23.7 | **9.10** |
| FrameJacDot-W | 524 | 1,140 | 360 | 175 | 146 | 22.8 | **9.06** |
| BodyJacDot-L-cached | 100 | 115 | 126 | 81.7 | 40.6 | 2.92 | **1.24** |
| FrameJacDot-L-cached | 105 | 126 | 127 | 81.9 | 40.6 | 3.14 | **1.33** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.9 | 351 | 35.8 | 13.1 | 12.2 | 4.95 | **1.90** |
| BodyJac-L | 134 | 118 | 152 | 59.5 | 32.0 | 6.08 | **2.33** |
| BodyJac-W | 142 | 139 | 152 | 60.5 | 32.0 | 6.30 | **2.34** |
| FrameJac-L | 141 | 118 | 152 | 61.3 | 32.3 | 6.37 | **2.40** |
| FrameJac-W | 147 | 138 | 153 | 62.2 | 32.2 | 6.59 | **2.41** |
| BodyJac-L-cached | 56.9 | - | 111 | 57.2 | 27.6 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.8 | - | 112 | 57.1 | 27.7 | 2.39 | **1.26** |
| JacDotTree | 630 | 678 | 486 | 280 | 295 | 29.3 | **11.4** |
| BodyJacDot-L | 533 | 791 | 365 | 175 | 143 | 23.4 | **9.09** |
| BodyJacDot-W | 518 | 736 | 359 | 175 | 146 | 22.6 | **9.05** |
| FrameJacDot-L | 535 | 1,168 | 364 | 178 | 144 | 23.7 | **9.10** |
| FrameJacDot-W | 519 | 1,103 | 358 | 175 | 147 | 22.9 | **9.05** |
| BodyJacDot-L-cached | 102 | 115 | 127 | 82.1 | 40.9 | 2.92 | **1.24** |
| FrameJacDot-L-cached | 107 | 126 | 128 | 83.2 | 41.4 | 3.14 | **1.33** |
| JacobianTree-cached | - | **108** | - | - | - | - | - |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 99.8 | 357 | 35.6 | 13.1 | 12.1 | 4.95 | **1.90** |
| BodyJac-L | 142 | 121 | 151 | 60.2 | 32.0 | 6.08 | **2.33** |
| BodyJac-W | 147 | 141 | 152 | 60.9 | 32.0 | 6.30 | **2.34** |
| FrameJac-L | 147 | 119 | 152 | 61.5 | 32.2 | 6.37 | **2.40** |
| FrameJac-W | 154 | 141 | 153 | 64.0 | 32.2 | 6.59 | **2.41** |
| BodyJac-L-cached | 57.5 | - | 110 | 56.0 | 27.7 | 2.14 | **1.16** |
| FrameJac-L-cached | 63.1 | - | 111 | 56.8 | 27.8 | 2.39 | **1.26** |
| JacDotTree | 658 | 676 | 484 | 279 | 295 | 29.3 | **11.4** |
| BodyJacDot-L | 551 | 797 | 364 | 176 | 142 | 23.4 | **9.08** |
| BodyJacDot-W | 531 | 733 | 359 | 176 | 144 | 22.6 | **9.05** |
| FrameJacDot-L | 554 | 1,173 | 362 | 176 | 146 | 23.7 | **9.10** |
| FrameJacDot-W | 534 | 1,106 | 358 | 176 | 145 | 22.8 | **9.06** |
| BodyJacDot-L-cached | 102 | 116 | 127 | 81.3 | 40.4 | 2.92 | **1.24** |
| FrameJacDot-L-cached | 106 | 126 | 127 | 81.2 | 41.1 | 3.14 | **1.33** |
| JacobianTree-cached | - | **108** | - | - | - | - | - |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 77.1 | 245 | 26.5 | 12.0 | 11.3 | 3.52 | **1.56** |
| BodyJac-L | 276 | 250 | 237 | 80.9 | 46.4 | 13.4 | **4.36** |
| BodyJac-W | 295 | 336 | 238 | 82.8 | 46.6 | 14.0 | **4.39** |
| FrameJac-L | 280 | 248 | 238 | 84.1 | 46.5 | 13.6 | **4.46** |
| FrameJac-W | 298 | 337 | 239 | 84.4 | 46.6 | 14.2 | **4.49** |
| BodyJac-L-cached | 104 | - | 137 | 71.8 | 34.5 | 4.11 | **1.74** |
| FrameJac-L-cached | 110 | - | 137 | 72.3 | 34.5 | 4.35 | **1.83** |
| JacDotTree | 456 | 522 | 297 | 131 | 121 | 22.2 | **7.96** |
| BodyJacDot-L | 587 | 811 | 351 | 216 | 114 | 23.7 | **7.91** |
| BodyJacDot-W | 533 | 646 | 338 | 216 | 116 | 21.6 | **7.81** |
| FrameJacDot-L | 592 | 980 | 357 | 218 | 119 | 24.0 | **8.09** |
| FrameJacDot-W | 536 | 819 | 345 | 217 | 127 | 21.8 | **8.00** |
| BodyJacDot-L-cached | 194 | 289 | 158 | 166 | 73.0 | 6.14 | **1.92** |
| FrameJacDot-L-cached | 199 | 288 | 159 | 165 | 74.0 | 6.40 | **2.00** |
| JacobianTree-cached | - | **79.0** | - | - | - | - | - |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 326 | 1,427 | 413 | 175 | 169 | 15.4 | **9.04** |
| BodyJac-L | 396 | 399 | 625 | 163 | 115 | 20.6 | **9.47** |
| BodyJac-W | 422 | 514 | 626 | 162 | 116 | 21.3 | **9.51** |
| FrameJac-L | 401 | 394 | 626 | 161 | 116 | 20.8 | **9.58** |
| FrameJac-W | 427 | 519 | 628 | 162 | 116 | 21.6 | **9.61** |
| BodyJac-L-cached | 142 | - | 435 | 134 | 70.0 | 8.73 | **3.80** |
| FrameJac-L-cached | 149 | - | 435 | 133 | 70.0 | 8.96 | **3.90** |
| JacDotTree | 2,226 | 2,783 | 2,485 | 1,628 | 1,660 | 101 | **48.2** |
| BodyJacDot-L | 1,783 | 3,210 | 1,873 | 1,168 | 1,148 | 81.6 | **35.6** |
| BodyJacDot-W | 1,692 | 2,985 | 1,856 | 1,159 | 1,148 | 78.8 | **35.5** |
| FrameJacDot-L | 1,783 | 4,114 | 1,878 | 1,165 | 1,148 | 81.8 | **35.7** |
| FrameJacDot-W | 1,703 | 3,886 | 1,863 | 1,163 | 1,151 | 79.2 | **35.6** |
| BodyJacDot-L-cached | 261 | 407 | 613 | 185 | 94.4 | 11.8 | **4.33** |
| FrameJacDot-L-cached | 268 | 403 | 612 | 196 | 95.8 | 12.0 | **4.48** |
| JacobianTree-cached | - | **402** | - | - | - | - | - |

</details>
<!-- bench:end family-jacobian -->

<!-- bench:begin family-jacobian-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| JacobianTree | 3.74x (3.01-3.80) | 5.22x (2.75-5.45) | 4.38x (3.59-9.99) | 4.35x (3.60-16.09) | 15.93x (15.33-19.21) | 19.49x (14.09-20.37) |
| BodyJac-L | 1.03x (1.02-1.05) | 1.18x (1.08-1.34) | 1.54x (1.28-2.14) | 1.94x (1.42-2.94) | 27.03x (9.68-27.60) | 38.70x (16.67-40.72) |
| BodyJac-W | 1.03x (1.01-1.05) | 1.18x (1.08-1.34) | 1.54x (1.26-2.15) | 1.93x (1.43-2.93) | 26.02x (9.32-26.64) | 38.54x (16.50-40.58) |
| FrameJac-L | 1.03x (1.01-1.05) | 1.18x (1.08-1.34) | 1.55x (1.26-2.18) | 1.93x (1.43-2.91) | 25.97x (9.51-26.64) | 37.78x (16.28-39.44) |
| FrameJac-W | 1.03x (1.01-1.04) | 1.18x (1.08-1.33) | 1.53x (1.25-2.16) | 1.91x (1.42-2.91) | 25.14x (9.16-25.73) | 37.64x (16.20-39.38) |
| JacDotTree | 1.01x (1.00-1.02) | 1.05x (0.98-1.08) | 1.04x (0.94-1.19) | 0.98x (0.92-1.08) | 2.97x (2.92-3.07) | 3.68x (3.12-4.32) |
| BodyJacDot-L | 1.01x (1.00-1.01) | 1.05x (1.00-1.07) | 1.14x (1.04-1.20) | 1.17x (1.07-1.30) | 7.83x (6.20-7.91) | 10.95x (8.92-11.15) |
| BodyJacDot-W | 1.01x (1.00-1.01) | 1.05x (1.00-1.07) | 1.15x (1.04-1.21) | 1.15x (1.07-1.29) | 8.09x (6.76-8.16) | 11.04x (8.94-11.15) |
| FrameJacDot-L | 1.01x (1.01-1.02) | 1.05x (1.00-1.08) | 1.13x (1.05-1.22) | 1.17x (1.07-1.28) | 7.78x (6.12-7.86) | 10.92x (8.90-11.24) |
| FrameJacDot-W | 1.01x (1.01-1.01) | 1.05x (1.00-1.07) | 1.12x (1.04-1.20) | 1.16x (1.09-1.28) | 8.04x (6.67-8.10) | 10.99x (8.91-11.14) |
<!-- bench:end family-jacobian-end-to-end -->

With the forward kinematics against with the poses cached, body Jacobian (local), ns per
robot:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 228 / 93.8 | 200 / 109 | 74.3 / 65.3 | 42.3 / 30.3 | 11.7 / 3.55 | 3.77 / 1.52 |
| A1 / neutral | 137 / 55.6 | 153 / 111 | 60.6 / 57.5 | 31.9 / 27.7 | 6.22 / 2.14 | 2.33 / 1.16 |
| G1 / neutral | 229 / 92.4 | 302 / 221 | 92.8 / 82.7 | 52.2 / 42.9 | 11.7 / 4.98 | 4.39 / 1.74 |
| Go2 / neutral | 141 / 57.1 | 152 / 110 | 59.5 / 57.0 | 31.9 / 27.7 | 6.09 / 2.14 | 2.33 / 1.16 |
| Go2 / standing | 134 / 56.9 | 152 / 111 | 59.5 / 57.2 | 32.0 / 27.6 | 6.08 / 2.14 | 2.33 / 1.16 |
| Go2 / crouched | 142 / 57.5 | 151 / 110 | 60.2 / 56.0 | 32.0 / 27.7 | 6.08 / 2.14 | 2.33 / 1.16 |
| Panda / neutral | 276 / 104 | 237 / 137 | 80.9 / 71.8 | 46.4 / 34.5 | 13.4 / 4.11 | 4.36 / 1.74 |
| Talos / neutral | 396 / 142 | 625 / 435 | 163 / 134 | 115 / 70.0 | 20.6 / 8.73 | 9.47 / 3.80 |
<!-- bench:end jacobian-cached -->

Frame Jacobian (local), the same:

<!-- bench:begin frame-jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 231 / 98.0 | 201 / 111 | 78.2 / 65.9 | 42.1 / 30.5 | 11.9 / 3.82 | 3.86 / 1.60 |
| A1 / neutral | 141 / 60.7 | 154 / 112 | 62.8 / 57.3 | 32.1 / 27.9 | 6.59 / 2.39 | 2.40 / 1.26 |
| G1 / neutral | 234 / 97.1 | 302 / 221 | 92.5 / 82.6 | 52.4 / 43.0 | 12.0 / 5.20 | 4.46 / 1.82 |
| Go2 / neutral | 145 / 62.6 | 153 / 111 | 62.9 / 57.1 | 32.1 / 27.7 | 6.37 / 2.39 | 2.40 / 1.26 |
| Go2 / standing | 141 / 62.8 | 152 / 112 | 61.3 / 57.1 | 32.3 / 27.7 | 6.37 / 2.39 | 2.40 / 1.26 |
| Go2 / crouched | 147 / 63.1 | 152 / 111 | 61.5 / 56.8 | 32.2 / 27.8 | 6.37 / 2.39 | 2.40 / 1.26 |
| Panda / neutral | 280 / 110 | 238 / 137 | 84.1 / 72.3 | 46.5 / 34.5 | 13.6 / 4.35 | 4.46 / 1.83 |
| Talos / neutral | 401 / 149 | 626 / 435 | 161 / 133 | 116 / 70.0 | 20.8 / 8.96 | 9.58 / 3.90 |
<!-- bench:end frame-jacobian-cached -->

Body Jacobian derivative (local), with the kinematics against with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD 1T with kinematics / cached | SIMD 8T with kinematics / cached | SIMD 16T with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 501 / 173 | 270 / 130 | 200 / 139 | 115 / 59.2 | 19.5 / 5.11 | 6.03 / 1.69 |
| A1 / neutral | 538 / 102 | 369 / 127 | 179 / 90.1 | 141 / 41.4 | 23.4 / 2.86 | 9.07 / 1.24 |
| G1 / neutral | 960 / 162 | 868 / 246 | 537 / 115 | 503 / 56.7 | 42.9 / 6.23 | 18.1 / 1.85 |
| Go2 / neutral | 539 / 100 | 366 / 126 | 172 / 81.7 | 142 / 40.6 | 23.4 / 2.92 | 9.08 / 1.24 |
| Go2 / standing | 533 / 102 | 365 / 127 | 175 / 82.1 | 143 / 40.9 | 23.4 / 2.92 | 9.09 / 1.24 |
| Go2 / crouched | 551 / 102 | 364 / 127 | 176 / 81.3 | 142 / 40.4 | 23.4 / 2.92 | 9.08 / 1.24 |
| Panda / neutral | 587 / 194 | 351 / 158 | 216 / 166 | 114 / 73.0 | 23.7 / 6.14 | 7.91 / 1.92 |
| Talos / neutral | 1,783 / 261 | 1,873 / 613 | 1,168 / 185 | 1,148 / 94.4 | 81.6 / 11.8 | 35.6 / 4.33 |
<!-- bench:end jacobian-derivative-cached -->

### Center of mass

The center of mass, its velocity and acceleration, its Jacobian and the Jacobian's time
derivative. Pinocchio's `COM` and `COM-state` use `centerOfMass` without the subtree COMs,
`COM-Jac` uses `jacobianCenterOfMass` without them, and its `COM-JacDot` is
`computeCentroidalMapTimeVariation`, which also computes the angular rows (the linear rows
are `M` times the COM Jacobian derivative, which is how the two are checked against each
other). The models are loaded with `--merge-fixed on`, so the total mass (mass welded to the
fixed universe is excluded on both sides) and every result agree.

<!-- bench:begin family-center_of_mass -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 181 | 202 | 93.4 | 33.2 | 32.3 | 9.20 | **2.86** |
| COM-state | 398 | 548 | 198 | 108 | 104 | 18.2 | **6.76** |
| COM-Jac | 290 | 280 | 161 | 88.5 | 65.6 | 12.7 | **4.15** |
| COM-JacDot | 499 | 1,028 | 231 | 144 | 110 | 20.0 | **7.23** |
| COM-JacDot-cached | 160 | - | 93.3 | 83.0 | 50.8 | 7.27 | **3.02** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 350 | 386 | 159 | 41.0 | 36.5 | 14.8 | **4.77** |
| COM-state | 659 | 895 | 384 | 169 | 182 | 30.7 | **12.0** |
| COM-Jac | 513 | 528 | 282 | 106 | 62.2 | 21.0 | **7.94** |
| COM-JacDot | 868 | 1,737 | 448 | 240 | 201 | 35.4 | **12.8** |
| COM-JacDot-cached | 253 | - | 220 | 112 | 67.1 | 12.7 | **6.96** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 630 | 742 | 339 | 98.4 | 101 | 27.9 | **11.0** |
| COM-state | 1,197 | 1,813 | 940 | 654 | 686 | 56.3 | **25.2** |
| COM-Jac | 960 | 1,030 | 639 | 271 | 232 | 44.7 | **17.5** |
| COM-JacDot | 1,616 | 3,451 | 1,030 | 637 | 645 | 68.8 | **31.3** |
| COM-JacDot-cached | 473 | - | 549 | 222 | 207 | 26.6 | **15.9** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 356 | 398 | 159 | 40.6 | 36.4 | 14.8 | **4.80** |
| COM-state | 661 | 897 | 383 | 174 | 178 | 30.7 | **12.0** |
| COM-Jac | 522 | 539 | 282 | 107 | 61.9 | 20.9 | **8.50** |
| COM-JacDot | 875 | 1,740 | 451 | 246 | 194 | 35.4 | **12.8** |
| COM-JacDot-cached | 255 | - | 219 | 125 | 65.9 | 12.7 | **6.92** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 345 | 375 | 157 | 40.5 | 36.4 | 14.8 | **4.80** |
| COM-state | 651 | 896 | 381 | 166 | 180 | 30.7 | **12.0** |
| COM-Jac | 515 | 517 | 284 | 109 | 63.0 | 21.0 | **8.50** |
| COM-JacDot | 878 | 1,741 | 447 | 236 | 195 | 35.4 | **12.8** |
| COM-JacDot-cached | 252 | - | 219 | 116 | 66.6 | 12.7 | **6.93** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 361 | 386 | 158 | 40.5 | 36.4 | 14.8 | **4.80** |
| COM-state | 665 | 895 | 383 | 164 | 178 | 30.7 | **12.0** |
| COM-Jac | 528 | 530 | 282 | 109 | 61.8 | 20.9 | **8.50** |
| COM-JacDot | 886 | 1,733 | 448 | 233 | 196 | 35.5 | **12.8** |
| COM-JacDot-cached | 251 | - | 218 | 114 | 65.8 | 12.7 | **6.93** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 230 | 273 | 113 | 34.7 | 34.7 | 11.2 | **3.51** |
| COM-state | 486 | 693 | 263 | 104 | 96.3 | 23.2 | **8.71** |
| COM-Jac | 360 | 388 | 202 | 93.4 | 59.1 | 15.8 | **5.36** |
| COM-JacDot | 630 | 1,314 | 306 | 165 | 110 | 26.2 | **9.16** |
| COM-JacDot-cached | 199 | - | 138 | 95.3 | 51.6 | 9.49 | **4.95** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 1,189 | 1,586 | 840 | 456 | 486 | 51.6 | **22.2** |
| COM-state | 2,198 | 3,562 | 1,940 | 1,441 | 1,501 | 106 | **47.9** |
| COM-Jac | 1,830 | 2,119 | 1,237 | 695 | 725 | 87.2 | **43.2** |
| COM-JacDot | 3,129 | 6,836 | 2,330 | 1,366 | 1,421 | 132 | **65.1** |
| COM-JacDot-cached | 917 | - | 1,362 | 536 | 517 | 52.9 | **35.5** |

</details>
<!-- bench:end family-center_of_mass -->

<!-- bench:begin family-center_of_mass-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| COM | 1.03x (1.02-1.06) | 1.06x (1.04-1.16) | 1.27x (1.20-1.69) | 1.32x (1.23-1.66) | 5.34x (4.92-5.70) | 8.21x (5.78-9.40) |
| COM-state | 1.02x (1.02-1.02) | 1.04x (1.00-1.06) | 1.12x (1.06-1.26) | 1.15x (1.05-1.19) | 3.52x (3.04-4.00) | 4.49x (3.37-5.66) |
| COM-Jac | 1.03x (1.02-1.05) | 1.05x (1.03-1.06) | 1.14x (1.09-1.21) | 1.26x (1.10-1.36) | 6.69x (5.30-6.97) | 8.55x (5.68-10.82) |
| COM-JacDot | 1.02x (1.00-1.04) | 1.04x (0.98-1.05) | 1.11x (1.06-1.15) | 1.14x (1.06-1.20) | 4.37x (3.84-4.69) | 5.99x (4.12-6.55) |
<!-- bench:end family-center_of_mass-end-to-end -->

### Centroidal dynamics

The nonlinear effects, generalized gravity, the energies, the Coriolis matrix, the
centroidal momentum, map and their time variations, with their matrix-free products and
derivatives. Pinocchio has the `NLE`, `Gravity`, `PE`, `KE`, `Coriolis`, `CMM`, `CMM-rate`,
`AG`, `dAG` and `Centroidal-deriv` rows (`nonLinearEffects`, `computeGeneralizedGravity`,
`computePotentialEnergy`, `computeKineticEnergy` (no armature; the benchmark models have
none), `computeCoriolisMatrix`, `computeCentroidalMomentum`,
`computeCentroidalMomentumTimeVariation`, `computeCentroidalMap`,
`computeCentroidalMapTimeVariation`, `computeCentroidalDynamicsDerivatives`).

<!-- bench:begin family-centroidal -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 418 | 695 | 174 | 46.2 | 30.8 | 18.2 | **5.99** |
| NLE-jvp | 1,008 | - | 423 | 84.4 | 67.1 | 42.7 | **13.2** |
| NLE-vjp | 945 | - | 425 | 105 | 74.3 | 43.7 | **15.3** |
| Gravity | 226 | 393 | 116 | 32.5 | 21.5 | 11.7 | **4.09** |
| Gravity-jvp | 524 | - | 235 | 65.8 | 40.3 | 24.3 | **7.87** |
| Gravity-vjp | 443 | - | 211 | 53.3 | 33.3 | 20.8 | **7.73** |
| PE | 235 | 166 | 94.1 | 32.0 | 21.2 | 10.9 | **3.77** |
| KE | 203 | 404 | 112 | 28.1 | 20.1 | 10.3 | **3.44** |
| KE-grad | 359 | - | 177 | 45.1 | 29.2 | 15.3 | **5.65** |
| Coriolis | 1,786 | 1,471 | 714 | 119 | 93.4 | 189 | **88.5** |
| Coriolis-jvp | 4,886 | - | 1,911 | 370 | 286 | 451 | **224** |
| Coriolis-vjp | 3,711 | - | 1,781 | 272 | 234 | 298 | **148** |
| AG-vjp | 1,913 | - | 1,009 | 174 | 137 | 155 | **78.2** |
| dAG-jvp | 4,763 | - | 1,900 | 343 | 269 | 432 | **213** |
| dAG-vjp | 3,768 | - | 1,801 | 270 | 237 | 284 | **148** |
| Coriolis-mv | 547 | - | 216 | 47.9 | 33.6 | 23.2 | **6.65** |
| Coriolis-tmv | 526 | - | 222 | 50.9 | 34.9 | 23.9 | **6.65** |
| Coriolis-mv-jvp | 1,559 | - | 544 | 104 | 74.5 | 55.9 | **15.5** |
| Coriolis-mv-vjp | 1,620 | - | 614 | 118 | 82.7 | 56.8 | **18.1** |
| Coriolis-tmv-jvp | 1,409 | - | 497 | 95.2 | 68.0 | 49.0 | **14.8** |
| Coriolis-tmv-vjp | 1,620 | - | 612 | 119 | 82.8 | 56.9 | **18.0** |
| CMM | 393 | 424 | 156 | 49.0 | 30.7 | 16.1 | **4.92** |
| CMM-jvp | 591 | - | 256 | 67.1 | 39.7 | 24.2 | **9.25** |
| CMM-vjp | 884 | - | 365 | 95.4 | 58.7 | 34.9 | **11.9** |
| CMM-rate | 709 | 821 | 258 | 71.7 | 50.1 | 27.3 | **8.58** |
| CMM-rate-jvp | 1,049 | - | 436 | 103 | 71.1 | 47.5 | **15.2** |
| CMM-rate-vjp | 1,205 | - | 483 | 122 | 82.8 | 51.2 | **16.7** |
| AG | 646 | 386 | 410 | 113 | 72.0 | 46.5 | **34.1** |
| AG-tmv | 371 | - | 153 | 47.8 | 30.8 | 15.8 | **5.19** |
| AG-tmv-jvp | 809 | - | 355 | 92.3 | 58.1 | 33.5 | **11.1** |
| AG-tmv-vjp | 883 | - | 365 | 95.2 | 61.2 | 34.8 | **11.8** |
| dAG | 1,002 | 1,023 | 532 | 158 | 87.9 | 61.4 | **41.2** |
| dAG-mv | 567 | - | 234 | 62.6 | 39.7 | 23.5 | **8.52** |
| dAG-tmv | 674 | - | 281 | 79.8 | 50.1 | 28.2 | **9.28** |
| dAG-mv-jvp | 1,420 | - | 547 | 127 | 78.1 | 52.9 | **17.7** |
| dAG-mv-vjp | 1,951 | - | 777 | 170 | 114 | 69.6 | **25.1** |
| dAG-tmv-jvp | 2,079 | - | 792 | 180 | 113 | 75.2 | **24.6** |
| dAG-tmv-vjp | 1,951 | - | 777 | 170 | 115 | 69.7 | **25.1** |
| Centroidal-deriv | 1,820 | 2,403 | 1,384 | 348 | 187 | 88.8 | **43.6** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 666 | 1,213 | 290 | 50.7 | 42.1 | 32.0 | **11.1** |
| NLE-jvp | 1,629 | - | 699 | 123 | 95.9 | 73.5 | **26.3** |
| NLE-vjp | 1,531 | - | 704 | 129 | 103 | 75.1 | **29.8** |
| Gravity | 402 | 686 | 197 | 42.5 | 30.8 | 19.5 | **7.14** |
| Gravity-jvp | 906 | - | 402 | 83.0 | 59.1 | 41.5 | **15.9** |
| Gravity-vjp | 787 | - | 355 | 68.9 | 49.3 | 35.7 | **14.5** |
| PE | 390 | 339 | 157 | 38.0 | 26.7 | 20.1 | **6.87** |
| KE | 375 | 681 | 184 | 37.8 | 28.2 | 17.3 | **6.37** |
| KE-grad | 645 | - | 296 | 57.9 | 42.5 | 26.0 | **11.0** |
| Coriolis | 2,980 | 2,468 | 1,227 | 194 | 157 | 267 | **130** |
| Coriolis-jvp | 8,143 | - | 3,000 | 519 | 452 | 633 | **309** |
| Coriolis-vjp | 6,167 | - | 2,836 | 404 | 370 | 429 | **226** |
| AG-vjp | 3,260 | - | 1,710 | 255 | 225 | 236 | **123** |
| dAG-jvp | 8,212 | - | 3,247 | 562 | 455 | 633 | **309** |
| dAG-vjp | 6,464 | - | 3,035 | 434 | 396 | 431 | **230** |
| Coriolis-mv | 937 | - | 361 | 63.8 | 49.0 | 38.6 | **13.0** |
| Coriolis-tmv | 905 | - | 373 | 65.9 | 51.2 | 39.8 | **13.9** |
| Coriolis-mv-jvp | 2,609 | - | 910 | 151 | 116 | 92.5 | **28.2** |
| Coriolis-mv-vjp | 2,705 | - | 1,020 | 169 | 131 | 94.7 | **34.2** |
| Coriolis-tmv-jvp | 2,358 | - | 817 | 137 | 108 | 81.5 | **26.1** |
| Coriolis-tmv-vjp | 2,704 | - | 1,018 | 170 | 131 | 94.8 | **34.1** |
| CMM | 628 | 719 | 255 | 55.4 | 39.0 | 28.4 | **10.1** |
| CMM-jvp | 996 | - | 428 | 88.0 | 59.1 | 42.1 | **17.1** |
| CMM-vjp | 1,439 | - | 603 | 119 | 83.6 | 61.9 | **21.4** |
| CMM-rate | 1,086 | 1,363 | 418 | 83.2 | 59.5 | 48.1 | **16.8** |
| CMM-rate-jvp | 1,679 | - | 698 | 130 | 96.7 | 82.2 | **32.5** |
| CMM-rate-vjp | 1,917 | - | 801 | 154 | 110 | 89.3 | **33.9** |
| AG | 1,096 | 731 | 709 | 160 | 111 | 77.5 | **58.9** |
| AG-tmv | 605 | - | 254 | 50.1 | 38.2 | 27.3 | **9.48** |
| AG-tmv-jvp | 1,334 | - | 590 | 112 | 80.8 | 59.5 | **21.3** |
| AG-tmv-vjp | 1,437 | - | 603 | 114 | 82.4 | 61.8 | **21.4** |
| dAG | 1,720 | 1,732 | 920 | 201 | 141 | 106 | **69.8** |
| dAG-mv | 957 | - | 396 | 79.7 | 54.7 | 40.8 | **15.6** |
| dAG-tmv | 1,126 | - | 472 | 94.5 | 67.4 | 49.9 | **17.7** |
| dAG-mv-jvp | 2,357 | - | 918 | 172 | 118 | 90.9 | **33.9** |
| dAG-mv-vjp | 3,256 | - | 1,308 | 230 | 171 | 121 | **46.3** |
| dAG-tmv-jvp | 3,466 | - | 1,356 | 243 | 174 | 132 | **47.8** |
| dAG-tmv-vjp | 3,234 | - | 1,308 | 232 | 171 | 121 | **46.3** |
| Centroidal-deriv | 3,062 | 4,122 | 2,410 | 514 | 299 | 151 | **78.0** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 1,246 | 2,380 | 548 | 87.7 | 71.3 | 59.5 | **25.1** |
| NLE-jvp | 3,045 | - | 1,318 | 207 | 172 | 137 | **59.5** |
| NLE-vjp | 2,901 | - | 1,346 | 213 | 175 | 140 | **68.0** |
| Gravity | 711 | 1,431 | 381 | 61.4 | 52.0 | 37.2 | **16.5** |
| Gravity-jvp | 1,668 | - | 780 | 129 | 102 | 80.1 | **32.4** |
| Gravity-vjp | 1,435 | - | 678 | 110 | 86.5 | 67.0 | **28.8** |
| PE | 725 | 645 | 303 | 57.2 | 42.7 | 44.1 | **17.3** |
| KE | 647 | 1,393 | 351 | 55.7 | 46.7 | 32.3 | **14.4** |
| KE-grad | 1,162 | - | 569 | 95.0 | 74.0 | 49.4 | **23.2** |
| Coriolis | 5,911 | 5,121 | 2,819 | 481 | 438 | 638 | **329** |
| Coriolis-jvp | 16,070 | - | 6,651 | 1,357 | 1,175 | 1,485 | **759** |
| Coriolis-vjp | 12,198 | - | 5,835 | 820 | 755 | 984 | **545** |
| AG-vjp | 6,210 | - | 3,357 | 476 | 439 | 511 | **293** |
| dAG-jvp | 15,758 | - | 6,389 | 1,077 | 918 | 1,440 | **732** |
| dAG-vjp | 12,392 | - | 5,955 | 833 | 773 | 947 | **547** |
| Coriolis-mv | 1,709 | - | 672 | 105 | 85.8 | 71.7 | **24.8** |
| Coriolis-tmv | 1,638 | - | 705 | 109 | 91.1 | 74.5 | **27.9** |
| Coriolis-mv-jvp | 4,886 | - | 1,689 | 257 | 212 | 172 | **55.0** |
| Coriolis-mv-vjp | 5,078 | - | 1,941 | 291 | 240 | 177 | **67.8** |
| Coriolis-tmv-jvp | 4,355 | - | 1,536 | 230 | 198 | 151 | **51.4** |
| Coriolis-tmv-vjp | 5,056 | - | 1,933 | 291 | 240 | 177 | **67.8** |
| CMM | 1,180 | 1,463 | 489 | 81.9 | 66.9 | 58.6 | **23.6** |
| CMM-jvp | 1,820 | - | 805 | 134 | 104 | 83.7 | **37.5** |
| CMM-vjp | 2,716 | - | 1,168 | 193 | 149 | 124 | **51.6** |
| CMM-rate | 2,074 | 2,700 | 799 | 130 | 104 | 95.9 | **43.1** |
| CMM-rate-jvp | 3,132 | - | 1,298 | 209 | 170 | 157 | **74.1** |
| CMM-rate-vjp | 3,633 | - | 1,556 | 238 | 195 | 174 | **82.8** |
| AG | 2,122 | 1,431 | 1,347 | 290 | 212 | 150 | **122** |
| AG-tmv | 1,129 | - | 489 | 80.4 | 65.5 | 56.3 | **22.5** |
| AG-tmv-jvp | 2,483 | - | 1,145 | 184 | 146 | 119 | **51.7** |
| AG-tmv-vjp | 2,691 | - | 1,164 | 188 | 148 | 124 | **51.4** |
| dAG | 3,275 | 3,438 | 1,747 | 365 | 265 | 204 | **143** |
| dAG-mv | 1,740 | - | 754 | 124 | 95.5 | 81.1 | **35.4** |
| dAG-tmv | 2,099 | - | 918 | 153 | 120 | 100.0 | **42.9** |
| dAG-mv-jvp | 4,364 | - | 1,704 | 274 | 216 | 176 | **72.1** |
| dAG-mv-vjp | 6,095 | - | 2,500 | 386 | 315 | 238 | **103** |
| dAG-tmv-jvp | 6,565 | - | 2,545 | 400 | 318 | 257 | **106** |
| dAG-tmv-vjp | 6,077 | - | 2,503 | 386 | 316 | 239 | **103** |
| Centroidal-deriv | 5,888 | 8,232 | 4,777 | 1,005 | 586 | 292 | **156** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 669 | 1,189 | 286 | 51.4 | 42.0 | 32.0 | **11.2** |
| NLE-jvp | 1,648 | - | 695 | 123 | 95.9 | 73.5 | **26.5** |
| NLE-vjp | 1,548 | - | 703 | 129 | 103 | 74.9 | **29.8** |
| Gravity | 403 | 689 | 197 | 41.7 | 30.6 | 19.5 | **7.12** |
| Gravity-jvp | 917 | - | 401 | 80.9 | 59.5 | 41.6 | **15.9** |
| Gravity-vjp | 789 | - | 356 | 69.5 | 49.6 | 35.8 | **14.2** |
| PE | 393 | 345 | 154 | 36.3 | 26.9 | 20.0 | **6.87** |
| KE | 375 | 679 | 183 | 36.2 | 28.4 | 17.3 | **6.39** |
| KE-grad | 649 | - | 293 | 57.7 | 42.6 | 25.9 | **11.1** |
| Coriolis | 2,995 | 2,437 | 1,222 | 194 | 157 | 268 | **129** |
| Coriolis-jvp | 8,173 | - | 3,028 | 518 | 454 | 630 | **309** |
| Coriolis-vjp | 6,189 | - | 2,864 | 405 | 369 | 429 | **226** |
| AG-vjp | 3,267 | - | 1,717 | 256 | 226 | 235 | **123** |
| dAG-jvp | 8,286 | - | 3,269 | 565 | 458 | 632 | **308** |
| dAG-vjp | 6,486 | - | 3,048 | 435 | 396 | 428 | **229** |
| Coriolis-mv | 959 | - | 358 | 62.4 | 49.7 | 38.6 | **13.0** |
| Coriolis-tmv | 910 | - | 371 | 66.0 | 51.9 | 39.9 | **13.7** |
| Coriolis-mv-jvp | 2,622 | - | 904 | 151 | 116 | 92.5 | **28.4** |
| Coriolis-mv-vjp | 2,733 | - | 1,019 | 171 | 131 | 95.0 | **34.5** |
| Coriolis-tmv-jvp | 2,357 | - | 817 | 139 | 108 | 81.3 | **26.2** |
| Coriolis-tmv-vjp | 2,738 | - | 1,021 | 171 | 131 | 94.8 | **34.4** |
| CMM | 637 | 711 | 250 | 52.4 | 39.8 | 28.4 | **10.1** |
| CMM-jvp | 996 | - | 420 | 85.8 | 59.9 | 42.1 | **16.9** |
| CMM-vjp | 1,438 | - | 599 | 114 | 84.8 | 62.0 | **21.5** |
| CMM-rate | 1,094 | 1,387 | 413 | 82.8 | 60.6 | 48.2 | **17.0** |
| CMM-rate-jvp | 1,696 | - | 693 | 130 | 97.9 | 82.1 | **32.8** |
| CMM-rate-vjp | 1,897 | - | 794 | 153 | 111 | 89.5 | **33.9** |
| AG | 1,066 | 720 | 706 | 160 | 112 | 77.3 | **58.8** |
| AG-tmv | 596 | - | 251 | 48.0 | 39.6 | 27.4 | **9.52** |
| AG-tmv-jvp | 1,305 | - | 584 | 111 | 83.5 | 59.5 | **21.5** |
| AG-tmv-vjp | 1,412 | - | 597 | 111 | 85.1 | 61.9 | **21.4** |
| dAG | 1,672 | 1,711 | 909 | 206 | 141 | 106 | **69.8** |
| dAG-mv | 938 | - | 388 | 77.8 | 55.6 | 40.7 | **15.7** |
| dAG-tmv | 1,109 | - | 469 | 91.2 | 69.1 | 50.0 | **17.8** |
| dAG-mv-jvp | 2,306 | - | 906 | 168 | 120 | 90.5 | **33.8** |
| dAG-mv-vjp | 3,179 | - | 1,306 | 228 | 173 | 122 | **46.9** |
| dAG-tmv-jvp | 3,412 | - | 1,342 | 237 | 176 | 132 | **48.1** |
| dAG-tmv-vjp | 3,181 | - | 1,310 | 229 | 173 | 122 | **46.7** |
| Centroidal-deriv | 3,020 | 4,016 | 2,393 | 516 | 304 | 151 | **77.6** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 649 | 1,141 | 288 | 53.2 | 41.9 | 32.0 | **11.2** |
| NLE-jvp | 1,592 | - | 697 | 122 | 95.2 | 73.6 | **26.5** |
| NLE-vjp | 1,509 | - | 703 | 129 | 102 | 74.9 | **29.7** |
| Gravity | 385 | 644 | 196 | 41.9 | 30.5 | 19.5 | **7.11** |
| Gravity-jvp | 879 | - | 401 | 79.5 | 58.5 | 41.6 | **15.9** |
| Gravity-vjp | 761 | - | 355 | 67.0 | 49.3 | 35.8 | **14.2** |
| PE | 370 | 310 | 154 | 37.2 | 26.4 | 20.1 | **6.91** |
| KE | 351 | 631 | 184 | 36.4 | 28.1 | 17.3 | **6.38** |
| KE-grad | 612 | - | 295 | 56.3 | 42.5 | 25.9 | **11.1** |
| Coriolis | 2,890 | 2,325 | 1,225 | 194 | 156 | 268 | **129** |
| Coriolis-jvp | 7,839 | - | 3,007 | 504 | 452 | 632 | **308** |
| Coriolis-vjp | 5,955 | - | 2,843 | 406 | 368 | 429 | **226** |
| AG-vjp | 3,179 | - | 1,712 | 257 | 226 | 236 | **124** |
| dAG-jvp | 7,922 | - | 3,240 | 563 | 456 | 633 | **308** |
| dAG-vjp | 6,268 | - | 3,041 | 434 | 398 | 429 | **229** |
| Coriolis-mv | 895 | - | 360 | 63.1 | 49.3 | 38.6 | **13.1** |
| Coriolis-tmv | 874 | - | 374 | 65.2 | 51.5 | 40.0 | **13.7** |
| Coriolis-mv-jvp | 2,559 | - | 904 | 150 | 116 | 92.6 | **28.3** |
| Coriolis-mv-vjp | 2,652 | - | 1,023 | 169 | 131 | 94.9 | **34.5** |
| Coriolis-tmv-jvp | 2,299 | - | 822 | 137 | 108 | 81.4 | **26.2** |
| Coriolis-tmv-vjp | 2,594 | - | 1,024 | 169 | 131 | 94.9 | **34.4** |
| CMM | 583 | 665 | 252 | 51.7 | 39.2 | 28.4 | **10.1** |
| CMM-jvp | 922 | - | 421 | 83.7 | 59.5 | 42.1 | **16.9** |
| CMM-vjp | 1,359 | - | 603 | 112 | 83.6 | 62.0 | **21.5** |
| CMM-rate | 1,020 | 1,287 | 415 | 81.4 | 61.2 | 48.1 | **16.9** |
| CMM-rate-jvp | 1,570 | - | 696 | 129 | 96.4 | 82.1 | **32.8** |
| CMM-rate-vjp | 1,810 | - | 797 | 152 | 109 | 89.3 | **33.8** |
| AG | 1,013 | 666 | 707 | 162 | 111 | 77.6 | **58.9** |
| AG-tmv | 562 | - | 252 | 47.2 | 38.8 | 27.4 | **9.54** |
| AG-tmv-jvp | 1,254 | - | 586 | 111 | 81.9 | 59.5 | **21.4** |
| AG-tmv-vjp | 1,361 | - | 601 | 111 | 83.4 | 61.9 | **21.4** |
| dAG | 1,610 | 1,613 | 910 | 206 | 142 | 105 | **69.6** |
| dAG-mv | 883 | - | 388 | 77.1 | 56.3 | 40.7 | **15.7** |
| dAG-tmv | 1,071 | - | 469 | 91.6 | 69.2 | 50.0 | **17.8** |
| dAG-mv-jvp | 2,208 | - | 907 | 168 | 121 | 90.6 | **33.8** |
| dAG-mv-vjp | 3,052 | - | 1,315 | 226 | 173 | 122 | **47.0** |
| dAG-tmv-jvp | 3,267 | - | 1,338 | 240 | 177 | 132 | **48.1** |
| dAG-tmv-vjp | 3,052 | - | 1,312 | 230 | 174 | 122 | **46.7** |
| Centroidal-deriv | 2,883 | 3,860 | 2,403 | 522 | 303 | 151 | **78.0** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 633 | 1,148 | 288 | 50.3 | 41.9 | 32.0 | **11.2** |
| NLE-jvp | 1,537 | - | 696 | 122 | 95.7 | 73.5 | **26.5** |
| NLE-vjp | 1,452 | - | 706 | 128 | 103 | 74.8 | **29.7** |
| Gravity | 382 | 647 | 198 | 42.2 | 30.6 | 19.5 | **7.12** |
| Gravity-jvp | 863 | - | 404 | 79.3 | 58.6 | 41.6 | **15.9** |
| Gravity-vjp | 749 | - | 356 | 68.2 | 49.7 | 35.8 | **14.3** |
| PE | 372 | 323 | 157 | 37.0 | 26.5 | 20.1 | **6.87** |
| KE | 353 | 642 | 184 | 36.9 | 28.3 | 17.3 | **6.40** |
| KE-grad | 612 | - | 297 | 57.9 | 42.3 | 25.9 | **11.1** |
| Coriolis | 2,821 | 2,329 | 1,225 | 193 | 157 | 268 | **130** |
| Coriolis-jvp | 7,663 | - | 3,006 | 519 | 456 | 630 | **308** |
| Coriolis-vjp | 5,768 | - | 2,842 | 403 | 371 | 429 | **226** |
| AG-vjp | 3,102 | - | 1,710 | 256 | 227 | 236 | **124** |
| dAG-jvp | 7,723 | - | 3,237 | 570 | 457 | 631 | **308** |
| dAG-vjp | 6,094 | - | 3,032 | 435 | 398 | 428 | **229** |
| Coriolis-mv | 900 | - | 358 | 63.1 | 49.6 | 38.6 | **13.0** |
| Coriolis-tmv | 857 | - | 375 | 66.5 | 51.7 | 40.0 | **13.7** |
| Coriolis-mv-jvp | 2,454 | - | 906 | 150 | 116 | 92.5 | **28.3** |
| Coriolis-mv-vjp | 2,555 | - | 1,022 | 171 | 131 | 94.9 | **34.5** |
| Coriolis-tmv-jvp | 2,215 | - | 821 | 136 | 107 | 81.4 | **26.1** |
| Coriolis-tmv-vjp | 2,552 | - | 1,021 | 169 | 131 | 94.9 | **34.4** |
| CMM | 596 | 672 | 254 | 52.5 | 39.4 | 28.4 | **10.2** |
| CMM-jvp | 936 | - | 424 | 85.2 | 59.5 | 42.1 | **16.9** |
| CMM-vjp | 1,362 | - | 604 | 114 | 84.9 | 62.1 | **21.5** |
| CMM-rate | 1,029 | 1,289 | 416 | 81.6 | 59.5 | 48.1 | **17.0** |
| CMM-rate-jvp | 1,586 | - | 697 | 128 | 95.6 | 82.1 | **32.8** |
| CMM-rate-vjp | 1,816 | - | 811 | 153 | 109 | 89.6 | **33.8** |
| AG | 1,031 | 676 | 707 | 162 | 111 | 77.3 | **59.2** |
| AG-tmv | 573 | - | 255 | 46.2 | 38.6 | 27.4 | **9.55** |
| AG-tmv-jvp | 1,267 | - | 591 | 109 | 81.8 | 59.6 | **21.4** |
| AG-tmv-vjp | 1,362 | - | 604 | 109 | 83.0 | 61.9 | **21.4** |
| dAG | 1,613 | 1,621 | 912 | 204 | 141 | 106 | **69.8** |
| dAG-mv | 901 | - | 392 | 76.8 | 54.8 | 40.8 | **15.7** |
| dAG-tmv | 1,068 | - | 474 | 90.0 | 68.2 | 49.9 | **17.8** |
| dAG-mv-jvp | 2,223 | - | 912 | 166 | 118 | 90.4 | **33.9** |
| dAG-mv-vjp | 3,056 | - | 1,313 | 224 | 172 | 122 | **47.0** |
| dAG-tmv-jvp | 3,260 | - | 1,363 | 236 | 176 | 132 | **48.1** |
| dAG-tmv-vjp | 3,055 | - | 1,310 | 229 | 173 | 122 | **46.8** |
| Centroidal-deriv | 2,888 | 3,860 | 2,397 | 495 | 301 | 151 | **77.8** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 489 | 840 | 209 | 48.5 | 35.1 | 23.6 | **8.07** |
| NLE-jvp | 1,178 | - | 512 | 98.6 | 76.5 | 55.0 | **18.3** |
| NLE-vjp | 1,109 | - | 526 | 115 | 82.4 | 56.2 | **20.8** |
| Gravity | 268 | 478 | 140 | 35.8 | 24.0 | 14.3 | **4.99** |
| Gravity-jvp | 635 | - | 292 | 71.0 | 46.6 | 30.8 | **11.0** |
| Gravity-vjp | 534 | - | 258 | 58.2 | 38.4 | 26.6 | **10.4** |
| PE | 276 | 219 | 111 | 34.5 | 22.0 | 13.6 | **4.85** |
| KE | 244 | 488 | 132 | 31.2 | 22.5 | 12.9 | **4.31** |
| KE-grad | 435 | - | 213 | 48.7 | 33.7 | 19.2 | **6.95** |
| Coriolis | 2,213 | 1,840 | 931 | 152 | **120** | 258 | 120 |
| Coriolis-jvp | 6,059 | - | 2,540 | 494 | 394 | 604 | **304** |
| Coriolis-vjp | 4,600 | - | 2,351 | 342 | 303 | 400 | **203** |
| AG-vjp | 2,334 | - | 1,300 | 207 | 173 | 200 | **108** |
| dAG-jvp | 5,792 | - | 2,430 | 425 | 355 | 572 | **275** |
| dAG-vjp | 4,585 | - | 2,303 | 338 | 302 | 370 | **201** |
| Coriolis-mv | 653 | - | 263 | 53.1 | 38.3 | 29.0 | **9.53** |
| Coriolis-tmv | 628 | - | 273 | 54.1 | 40.1 | 30.0 | **10.0** |
| Coriolis-mv-jvp | 1,841 | - | 670 | 121 | 90.1 | 70.3 | **20.5** |
| Coriolis-mv-vjp | 1,926 | - | 765 | 137 | 100 | 71.5 | **24.8** |
| Coriolis-tmv-jvp | 1,666 | - | 614 | 109 | 82.1 | 61.4 | **19.4** |
| Coriolis-tmv-vjp | 1,923 | - | 763 | 138 | 100 | 71.6 | **24.9** |
| CMM | 461 | 510 | 185 | 51.2 | 32.8 | 20.5 | **6.29** |
| CMM-jvp | 699 | - | 311 | 74.1 | 46.9 | 31.1 | **12.0** |
| CMM-vjp | 1,042 | - | 446 | 102 | 66.9 | 45.3 | **15.2** |
| CMM-rate | 819 | 978 | 312 | 73.8 | 49.5 | 35.4 | **11.7** |
| CMM-rate-jvp | 1,226 | - | 523 | 112 | 79.8 | 61.4 | **21.3** |
| CMM-rate-vjp | 1,412 | - | 606 | 134 | 88.7 | 66.7 | **22.6** |
| AG | 770 | 485 | 525 | 133 | 85.6 | 58.8 | **45.3** |
| AG-tmv | 436 | - | 185 | 48.6 | 31.3 | 19.8 | **6.37** |
| AG-tmv-jvp | 954 | - | 435 | 98.7 | 66.4 | 43.7 | **14.8** |
| AG-tmv-vjp | 1,039 | - | 446 | 100 | 68.2 | 45.3 | **15.3** |
| dAG | 1,210 | 1,239 | 679 | 172 | 107 | 78.2 | **53.8** |
| dAG-mv | 670 | - | 284 | 65.0 | 43.4 | 30.1 | **11.1** |
| dAG-tmv | 796 | - | 346 | 77.4 | 53.3 | 36.6 | **12.3** |
| dAG-mv-jvp | 1,675 | - | 668 | 137 | 92.3 | 67.8 | **24.0** |
| dAG-mv-vjp | 2,322 | - | 979 | 191 | 133 | 90.1 | **33.2** |
| dAG-tmv-jvp | 2,471 | - | 991 | 197 | 135 | 97.6 | **33.2** |
| dAG-tmv-vjp | 2,322 | - | 979 | 192 | 134 | 90.0 | **33.2** |
| Centroidal-deriv | 2,185 | 2,966 | 1,768 | 409 | 230 | 114 | **56.5** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 2,071 | 4,352 | 1,066 | 157 | 132 | 111 | **49.4** |
| NLE-jvp | 5,238 | - | 2,597 | 382 | 325 | 258 | **116** |
| NLE-vjp | 5,102 | - | 2,635 | 388 | 329 | 265 | **132** |
| Gravity | 1,224 | 2,529 | 772 | 116 | 96.5 | 70.0 | **33.3** |
| Gravity-jvp | 2,960 | - | 1,558 | 234 | 194 | 152 | **65.6** |
| Gravity-vjp | 2,582 | - | 1,346 | 198 | 163 | 126 | **57.0** |
| PE | 1,210 | 1,321 | 600 | 89.6 | 75.6 | 81.7 | **38.5** |
| KE | 1,126 | 2,560 | 670 | 98.5 | 85.1 | 60.3 | **28.5** |
| KE-grad | 2,054 | - | 1,113 | 166 | 136 | 93.4 | **46.9** |
| Coriolis | 11,212 | 9,867 | 10,124 | 3,456 | 2,865 | 1,398 | **637** |
| Coriolis-jvp | 30,997 | - | 18,546 | 3,694 | 3,360 | 3,127 | **1,663** |
| Coriolis-vjp | 23,063 | - | 14,095 | 2,050 | 1,821 | 2,068 | **1,159** |
| AG-vjp | 11,215 | - | 6,700 | 943 | 875 | 1,018 | **611** |
| dAG-jvp | 28,180 | - | 13,716 | 2,201 | 1,959 | 2,886 | **1,438** |
| dAG-vjp | 22,400 | - | 11,941 | 1,661 | 1,553 | 1,898 | **1,139** |
| Coriolis-mv | 3,038 | - | 1,310 | 190 | 162 | 135 | **48.0** |
| Coriolis-tmv | 2,901 | - | 1,369 | 197 | 171 | 140 | **54.9** |
| Coriolis-mv-jvp | 8,478 | - | 3,370 | 475 | 409 | 323 | **105** |
| Coriolis-mv-vjp | 8,958 | - | 3,831 | 539 | 463 | 334 | **132** |
| Coriolis-tmv-jvp | 7,660 | - | 3,015 | 427 | 379 | 283 | **98.2** |
| Coriolis-tmv-vjp | 8,956 | - | 3,812 | 539 | 462 | 334 | **132** |
| CMM | 2,003 | 2,653 | 972 | 145 | 121 | 112 | **54.7** |
| CMM-jvp | 3,221 | - | 1,583 | 233 | 195 | 158 | **80.6** |
| CMM-vjp | 4,719 | - | 2,294 | 344 | 282 | 239 | **114** |
| CMM-rate | 3,460 | 4,974 | 1,584 | 237 | 194 | 183 | **93.7** |
| CMM-rate-jvp | 5,373 | - | 2,575 | 379 | 319 | 298 | **149** |
| CMM-rate-vjp | 6,331 | - | 3,070 | 439 | 365 | 332 | **169** |
| AG | 3,702 | 2,732 | 2,905 | 664 | 527 | 281 | **233** |
| AG-tmv | 1,921 | - | 989 | 150 | 124 | 107 | **52.6** |
| AG-tmv-jvp | 4,396 | - | 2,271 | 330 | 277 | 229 | **114** |
| AG-tmv-vjp | 4,720 | - | 2,284 | 342 | 281 | 239 | **114** |
| dAG | 5,828 | 6,360 | 3,666 | 783 | 624 | 377 | **268** |
| dAG-mv | 3,100 | - | 1,471 | 217 | 180 | 153 | **76.4** |
| dAG-tmv | 3,709 | - | 1,819 | 266 | 226 | 191 | **93.1** |
| dAG-mv-jvp | 7,751 | - | 3,419 | 491 | 414 | 335 | **148** |
| dAG-mv-vjp | 10,999 | - | 4,973 | 712 | 610 | 459 | **216** |
| dAG-tmv-jvp | 11,570 | - | 5,147 | 725 | 616 | 495 | **220** |
| dAG-tmv-vjp | 10,892 | - | 4,973 | 718 | 613 | 459 | **216** |
| Centroidal-deriv | 10,521 | 15,236 | 11,695 | 2,247 | 1,626 | 559 | **303** |

</details>
<!-- bench:end family-centroidal -->

<!-- bench:begin family-centroidal-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| NLE | 1.02x (1.02-1.03) | 1.03x (1.02-1.04) | 1.18x (1.10-1.26) | 1.21x (1.18-1.34) | 3.53x (3.36-3.71) | 4.82x (3.91-5.61) |
| NLE-jvp | 1.01x (1.01-1.02) | 1.01x (1.01-1.03) | 1.08x (1.07-1.17) | 1.09x (1.07-1.18) | 2.10x (2.02-2.16) | 2.61x (2.23-3.09) |
| NLE-vjp | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.07x (1.06-1.16) | 1.09x (1.07-1.17) | 2.08x (2.00-2.13) | 2.44x (2.09-2.81) |
| Gravity | 1.04x (1.03-1.05) | 1.05x (1.04-1.06) | 1.20x (1.16-1.40) | 1.28x (1.26-1.40) | 5.14x (4.76-5.33) | 7.08x (5.30-7.97) |
| Gravity-jvp | 1.02x (1.01-1.03) | 1.02x (1.01-1.03) | 1.10x (1.04-1.21) | 1.15x (1.14-1.24) | 2.95x (2.73-3.03) | 3.69x (3.25-4.61) |
| Gravity-vjp | 1.02x (1.01-1.03) | 1.02x (1.02-1.03) | 1.12x (1.11-1.22) | 1.17x (1.16-1.31) | 3.26x (3.08-3.37) | 4.02x (3.51-4.63) |
| PE | 1.03x (1.02-1.05) | 1.05x (1.05-1.06) | 1.23x (1.17-1.36) | 1.32x (1.26-1.41) | 4.03x (3.43-4.55) | 5.78x (3.71-7.17) |
| KE | 1.04x (1.02-1.06) | 1.05x (1.04-1.05) | 1.23x (1.17-1.38) | 1.30x (1.25-1.36) | 4.52x (4.31-4.73) | 6.21x (4.66-7.33) |
| KE-grad | 1.03x (1.01-1.04) | 1.03x (1.03-1.03) | 1.14x (1.10-1.26) | 1.20x (1.19-1.27) | 4.12x (3.81-4.22) | 4.83x (4.05-5.91) |
| Coriolis | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.04x (1.01-1.18) | 1.06x (1.02-1.16) | 1.92x (1.57-2.84) | 2.04x (1.73-3.04) |
| Coriolis-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (0.99-1.05) | 1.03x (1.02-1.06) | 1.39x (1.24-1.82) | 1.44x (1.29-1.78) |
| Coriolis-vjp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.02-1.05) | 1.02x (1.02-1.05) | 1.18x (1.13-1.19) | 1.19x (1.13-1.19) |
| AG-vjp | 1.01x (1.00-1.02) | 1.01x (1.00-1.02) | 1.04x (1.03-1.14) | 1.04x (1.04-1.12) | 1.33x (1.26-1.35) | 1.34x (1.23-1.36) |
| dAG-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.01-1.04) | 1.03x (1.02-1.07) | 1.24x (1.19-1.26) | 1.29x (1.19-1.30) |
| dAG-vjp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.01-1.07) | 1.02x (1.02-1.07) | 1.18x (1.14-1.19) | 1.19x (1.13-1.19) |
| Coriolis-mv | 1.02x (1.01-1.02) | 1.02x (1.02-1.03) | 1.13x (1.08-1.29) | 1.17x (1.16-1.27) | 3.10x (2.95-3.13) | 4.26x (3.98-5.23) |
| Coriolis-tmv | 1.02x (1.01-1.03) | 1.02x (1.02-1.03) | 1.13x (1.13-1.25) | 1.17x (1.16-1.24) | 3.02x (2.89-3.07) | 4.14x (3.61-5.23) |
| Coriolis-mv-jvp | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.05x (1.05-1.13) | 1.08x (1.07-1.13) | 1.88x (1.81-1.89) | 2.51x (2.36-2.78) |
| Coriolis-mv-vjp | 1.01x (0.99-1.01) | 1.02x (1.01-1.02) | 1.05x (1.02-1.11) | 1.07x (1.06-1.14) | 1.85x (1.79-1.88) | 2.24x (2.09-2.58) |
| Coriolis-tmv-jvp | 1.01x (1.00-1.01) | 1.01x (1.01-1.02) | 1.06x (1.05-1.14) | 1.08x (1.08-1.16) | 2.00x (1.93-2.01) | 2.63x (2.46-2.88) |
| Coriolis-tmv-vjp | 1.01x (1.00-1.01) | 1.02x (1.01-1.02) | 1.05x (1.04-1.13) | 1.07x (1.06-1.15) | 1.86x (1.78-1.88) | 2.23x (2.09-2.55) |
| CMM | 1.03x (1.02-1.04) | 1.03x (1.03-1.04) | 1.16x (1.11-1.31) | 1.22x (1.18-1.33) | 3.46x (2.85-3.92) | 4.71x (3.00-6.42) |
| CMM-jvp | 1.02x (1.02-1.03) | 1.02x (1.02-1.03) | 1.10x (1.07-1.22) | 1.14x (1.13-1.22) | 2.65x (2.32-2.95) | 3.19x (2.35-3.85) |
| CMM-vjp | 1.01x (1.00-1.02) | 1.01x (1.01-1.02) | 1.07x (1.05-1.14) | 1.11x (1.09-1.16) | 2.31x (2.10-2.42) | 2.98x (2.25-3.37) |
| CMM-rate | 1.01x (1.00-1.02) | 1.02x (1.01-1.02) | 1.11x (1.07-1.18) | 1.14x (1.12-1.18) | 2.45x (2.13-2.75) | 3.21x (2.17-4.19) |
| CMM-rate-jvp | 1.01x (1.00-1.01) | 1.02x (1.01-1.03) | 1.07x (1.04-1.11) | 1.09x (1.07-1.14) | 1.85x (1.70-2.00) | 2.14x (1.73-2.78) |
| CMM-rate-vjp | 1.01x (1.01-1.01) | 1.00x (1.00-1.01) | 1.05x (1.04-1.13) | 1.08x (1.06-1.15) | 1.91x (1.80-1.97) | 2.26x (1.86-2.68) |
| AG | 1.02x (1.01-1.03) | 1.01x (1.01-1.02) | 1.05x (1.04-1.10) | 1.08x (1.07-1.15) | 3.09x (2.91-3.18) | 2.57x (2.21-2.75) |
| AG-tmv | 1.03x (1.01-1.04) | 1.03x (1.03-1.04) | 1.19x (1.10-1.30) | 1.21x (1.14-1.31) | 3.95x (3.46-4.20) | 5.49x (3.73-6.37) |
| AG-tmv-jvp | 1.02x (1.01-1.03) | 1.01x (1.01-1.02) | 1.09x (1.05-1.20) | 1.10x (1.09-1.18) | 2.36x (2.14-2.48) | 3.01x (2.26-3.48) |
| AG-tmv-vjp | 1.01x (1.01-1.02) | 1.01x (1.01-1.02) | 1.07x (1.05-1.19) | 1.11x (1.06-1.18) | 2.31x (2.10-2.42) | 3.00x (2.25-3.37) |
| dAG | 1.01x (1.01-1.02) | 1.01x (1.01-1.03) | 1.06x (0.96-1.08) | 1.06x (1.06-1.10) | 2.53x (2.42-2.66) | 2.33x (2.05-2.43) |
| dAG-mv | 1.02x (1.02-1.03) | 1.02x (1.02-1.02) | 1.11x (1.07-1.13) | 1.15x (1.13-1.22) | 2.72x (2.35-3.02) | 3.42x (2.43-4.15) |
| dAG-tmv | 1.01x (1.00-1.02) | 1.02x (1.02-1.02) | 1.09x (1.07-1.22) | 1.13x (1.11-1.18) | 2.61x (2.37-2.76) | 3.41x (2.53-4.05) |
| dAG-mv-jvp | 1.01x (1.01-1.01) | 1.01x (1.01-1.01) | 1.05x (1.04-1.11) | 1.07x (1.06-1.10) | 1.77x (1.62-1.90) | 2.10x (1.74-2.50) |
| dAG-mv-vjp | 1.01x (1.00-1.01) | 1.01x (1.01-1.01) | 1.04x (1.03-1.09) | 1.05x (1.05-1.10) | 1.67x (1.57-1.71) | 1.91x (1.66-2.10) |
| dAG-tmv-jvp | 1.00x (0.99-1.01) | 1.01x (1.00-1.01) | 1.04x (1.02-1.11) | 1.05x (1.05-1.12) | 1.61x (1.53-1.66) | 1.89x (1.65-2.14) |
| dAG-tmv-vjp | 1.01x (1.01-1.01) | 1.01x (1.00-1.01) | 1.03x (1.03-1.10) | 1.05x (1.04-1.11) | 1.66x (1.57-1.71) | 1.92x (1.66-2.11) |
| Centroidal-deriv | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.05x (1.01-1.11) | 1.03x (1.03-1.10) | 2.07x (1.96-2.14) | 2.18x (1.92-2.34) |
<!-- bench:end family-centroidal-end-to-end -->

### Contacts

The dynamics with contact forces and the contact functions, with contacts in world axes
(`add_benchmark_contacts` in `benchmarks/support/models.hpp`), so the rows include the
rotation of world-fixed forces: a point at each foot of A1 and Go2, a flat foot (a 6D
wrench) at each sole of G1 and Talos, and a point at the tool of the 7-DoF arm and Panda.
The contacts are never redundant: with velocity, redundant constraints conflict and the
forces grow without bound. Every robot of a batch gets the same tangents, cotangents and
forces, so every backend computes the same quantity and reports the same checksum. The
constrained-dynamics rows use the default settings (the recursive solver unless named) and
no Baumgarte references. There are no Pinocchio rows: Pinocchio takes contact forces as
joint wrenches that the caller computes, and its `constraintDynamics` has no rows yet.

<!-- bench:begin family-contacts -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 492 | 201 | 42.1 | 34.7 | 23.3 | **8.72** |
| RNEA-contacts-jvp | 1,207 | 492 | 109 | 77.8 | 56.1 | **21.2** |
| RNEA-contacts-vjp | 1,183 | 488 | 118 | 84.0 | 55.5 | **22.5** |
| RNEA-contacts-deriv | 2,515 | 974 | 188 | 133 | 238 | **111** |
| ABA-contacts | 1,188 | 514 | 105 | 73.5 | 57.7 | **41.9** |
| ABA-contacts-jvp | 2,391 | 967 | 196 | 141 | 121 | **58.4** |
| ABA-contacts-vjp | 2,408 | 987 | 208 | 144 | 123 | **60.3** |
| Jc | 356 | 160 | 51.4 | 32.7 | 17.1 | **5.94** |
| JcT | 248 | 118 | 32.8 | 22.0 | 12.7 | **4.42** |
| JcT-jvp | 502 | 224 | 55.8 | 35.4 | 22.9 | **9.36** |
| JcT-vjp | 527 | 240 | 56.8 | 37.1 | 22.5 | **9.24** |
| Contact-acc | 332 | 140 | 38.1 | 25.7 | 15.8 | **6.67** |
| Contact-acc-jvp | 721 | 315 | 74.3 | 49.5 | 33.9 | **13.0** |
| Contact-acc-vjp | 756 | 327 | 90.0 | 55.2 | 35.2 | **15.2** |
| Constrained-ABA | 2,125 | 824 | 184 | 123 | 99.9 | **57.7** |
| Constrained-ABA-direct | 1,486 | 943 | 238 | 174 | 123 | **79.3** |
| Constrained-ABA-warm | 1,336 | 565 | 122 | 83.5 | 72.0 | **51.0** |
| Constrained-ABA-jvp | 5,076 | 1,913 | 393 | 284 | 231 | **112** |
| Constrained-ABA-vjp | 5,052 | 1,893 | 386 | 274 | 232 | **116** |
| Constrained-ABA-deriv | 8,327 | 3,118 | 713 | 508 | 640 | **390** |
| Constrained-deriv-direct | 6,624 | 3,055 | 674 | 497 | 663 | **412** |
| Impulse | 1,593 | 667 | 138 | 97.0 | 78.5 | **45.6** |
| Delassus | 846 | 430 | 166 | 105 | 59.0 | **31.7** |
| Impulse-deriv-direct | 4,113 | 2,151 | 582 | 391 | 416 | **246** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 839 | 355 | 63.2 | 50.0 | 41.2 | **16.5** |
| RNEA-contacts-jvp | 2,088 | 868 | 155 | 119 | 99.6 | **42.5** |
| RNEA-contacts-vjp | 2,063 | 876 | 170 | 122 | 99.2 | **42.6** |
| RNEA-contacts-deriv | 3,922 | 1,683 | 278 | 221 | 333 | **156** |
| ABA-contacts | 2,030 | 863 | 149 | 114 | 96.8 | **69.6** |
| ABA-contacts-jvp | 4,030 | 1,678 | 289 | 220 | 206 | **105** |
| ABA-contacts-vjp | 4,085 | 1,734 | 307 | 231 | 211 | **109** |
| Jc | 808 | 316 | 85.0 | 66.5 | 32.6 | **13.1** |
| JcT | 473 | 213 | 39.4 | 31.3 | 22.7 | **9.34** |
| JcT-jvp | 978 | 435 | 77.5 | 57.8 | 43.8 | **18.9** |
| JcT-vjp | 1,004 | 462 | 82.8 | 61.3 | 43.5 | **18.6** |
| Contact-acc | 616 | 254 | 48.5 | 38.2 | 28.6 | **12.0** |
| Contact-acc-jvp | 1,312 | 556 | 106 | 79.5 | 62.5 | **28.7** |
| Contact-acc-vjp | 1,406 | 598 | 122 | 85.8 | 64.9 | **29.3** |
| Constrained-ABA | 3,279 | 1,309 | 245 | 182 | 166 | **96.9** |
| Constrained-ABA-direct | 2,885 | 2,299 | 497 | 384 | 301 | **203** |
| Constrained-ABA-warm | 2,514 | 1,011 | 184 | 139 | 131 | **88.4** |
| Constrained-ABA-jvp | 7,796 | 3,120 | 549 | 420 | 383 | **198** |
| Constrained-ABA-vjp | 7,897 | 3,167 | 552 | 422 | 386 | **201** |
| Constrained-ABA-deriv | 13,264 | 9,414 | 2,157 | 1,881 | 1,384 | **860** |
| Constrained-deriv-direct | 10,941 | 9,904 | 2,216 | 1,945 | 1,521 | **966** |
| Impulse | 2,349 | 1,144 | 205 | 157 | 143 | **86.4** |
| Delassus | 1,654 | 1,547 | 363 | 268 | 203 | **122** |
| Impulse-deriv-direct | 7,058 | 8,531 | 2,017 | 1,702 | 1,041 | **660** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1,426 | 631 | 104 | 83.9 | 74.0 | **33.9** |
| RNEA-contacts-jvp | 3,491 | 1,511 | 242 | 202 | 178 | **87.0** |
| RNEA-contacts-vjp | 3,532 | 1,522 | 256 | 207 | 178 | **90.2** |
| RNEA-contacts-deriv | 7,547 | 5,128 | 1,008 | 1,018 | 762 | **382** |
| ABA-contacts | 3,689 | 1,618 | 245 | 208 | 176 | **131** |
| ABA-contacts-jvp | 7,162 | 3,016 | 459 | 392 | 366 | **207** |
| ABA-contacts-vjp | 7,303 | 3,100 | 481 | 409 | 377 | **217** |
| Jc | 1,251 | 640 | 213 | 181 | 56.6 | **24.6** |
| JcT | 735 | 373 | 60.3 | 50.3 | 38.8 | **18.9** |
| JcT-jvp | 1,477 | 704 | 116 | 92.2 | 72.4 | **36.8** |
| JcT-vjp | 1,536 | 743 | 121 | 98.4 | 73.1 | **38.1** |
| Contact-acc | 963 | 442 | 73.9 | 61.0 | 50.1 | **25.2** |
| Contact-acc-jvp | 2,081 | 949 | 155 | 128 | 108 | **58.4** |
| Contact-acc-vjp | 2,233 | 1,030 | 178 | 140 | 112 | **59.8** |
| Constrained-ABA | 6,243 | 2,609 | 415 | 344 | 311 | **186** |
| Constrained-ABA-direct | 4,910 | 6,797 | 1,455 | 1,217 | 622 | **449** |
| Constrained-ABA-warm | 3,965 | 1,755 | 276 | 231 | 216 | **149** |
| Constrained-ABA-jvp | 14,620 | 5,909 | 925 | 769 | 720 | **406** |
| Constrained-ABA-vjp | 14,845 | 5,993 | 937 | 772 | 732 | **416** |
| Constrained-ABA-deriv | 28,123 | 28,519 | 7,810 | 7,337 | 4,917 | **3,601** |
| Constrained-deriv-direct | 23,389 | 30,670 | 8,333 | 7,691 | 5,221 | **3,861** |
| Impulse | 4,687 | 2,079 | 321 | 274 | 252 | **157** |
| Delassus | 2,846 | 5,158 | 1,184 | 986 | 382 | **250** |
| Impulse-deriv-direct | 14,219 | 25,198 | 5,874 | 5,059 | 3,271 | **2,519** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 829 | 355 | 67.4 | 51.1 | 41.2 | **16.5** |
| RNEA-contacts-jvp | 2,063 | 870 | 159 | 120 | 99.5 | **42.6** |
| RNEA-contacts-vjp | 2,080 | 870 | 173 | 125 | 99.1 | **42.7** |
| RNEA-contacts-deriv | 3,907 | 1,682 | 284 | 223 | 333 | **156** |
| ABA-contacts | 1,983 | 870 | 151 | 115 | 96.9 | **69.4** |
| ABA-contacts-jvp | 3,966 | 1,684 | 285 | 222 | 206 | **105** |
| ABA-contacts-vjp | 4,061 | 1,717 | 312 | 233 | 210 | **109** |
| Jc | 809 | 321 | 83.6 | 69.0 | 32.9 | **13.0** |
| JcT | 467 | 214 | 41.1 | 32.2 | 22.8 | **9.07** |
| JcT-jvp | 968 | 435 | 79.9 | 58.7 | 43.7 | **18.9** |
| JcT-vjp | 995 | 461 | 84.7 | 62.9 | 43.6 | **18.6** |
| Contact-acc | 605 | 256 | 50.7 | 38.6 | 28.7 | **12.2** |
| Contact-acc-jvp | 1,304 | 559 | 112 | 79.9 | 62.5 | **28.3** |
| Contact-acc-vjp | 1,404 | 598 | 129 | 88.3 | 64.9 | **29.3** |
| Constrained-ABA | 3,234 | 1,319 | 253 | 187 | 166 | **96.7** |
| Constrained-ABA-direct | 2,909 | 2,308 | 437 | 394 | 301 | **203** |
| Constrained-ABA-warm | 2,478 | 1,018 | 188 | 141 | 132 | **88.4** |
| Constrained-ABA-jvp | 7,735 | 3,112 | 559 | 429 | 384 | **198** |
| Constrained-ABA-vjp | 7,914 | 3,145 | 565 | 431 | 387 | **201** |
| Constrained-ABA-deriv | 13,371 | 9,455 | 2,035 | 1,878 | 1,383 | **861** |
| Constrained-deriv-direct | 11,114 | 9,934 | 2,096 | 1,950 | 1,520 | **967** |
| Impulse | 2,762 | 1,178 | 210 | 163 | 144 | **86.2** |
| Delassus | 1,673 | 1,548 | 305 | 269 | 203 | **122** |
| Impulse-deriv-direct | 7,125 | 8,556 | 2,027 | 1,691 | 1,043 | **661** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 814 | 356 | 65.1 | 51.4 | 41.2 | **16.5** |
| RNEA-contacts-jvp | 2,047 | 873 | 161 | 121 | 99.5 | **42.6** |
| RNEA-contacts-vjp | 2,033 | 875 | 171 | 125 | 99.3 | **42.8** |
| RNEA-contacts-deriv | 3,920 | 1,685 | 282 | 223 | 332 | **155** |
| ABA-contacts | 1,965 | 869 | 150 | 116 | 96.9 | **69.5** |
| ABA-contacts-jvp | 3,987 | 1,683 | 287 | 224 | 206 | **105** |
| ABA-contacts-vjp | 4,030 | 1,713 | 304 | 233 | 211 | **109** |
| Jc | 798 | 319 | 84.4 | 70.0 | 32.8 | **13.0** |
| JcT | 452 | 214 | 40.9 | 32.1 | 22.8 | **9.06** |
| JcT-jvp | 953 | 435 | 79.6 | 58.9 | 43.8 | **18.9** |
| JcT-vjp | 988 | 460 | 84.9 | 62.6 | 43.6 | **18.6** |
| Contact-acc | 596 | 258 | 50.7 | 38.8 | 28.7 | **12.2** |
| Contact-acc-jvp | 1,289 | 564 | 110 | 80.9 | 62.5 | **28.3** |
| Contact-acc-vjp | 1,373 | 598 | 128 | 88.1 | 64.9 | **29.3** |
| Constrained-ABA | 3,216 | 1,322 | 251 | 186 | 166 | **97.3** |
| Constrained-ABA-direct | 2,871 | 2,304 | 496 | 386 | 301 | **203** |
| Constrained-ABA-warm | 2,446 | 1,016 | 187 | 140 | 131 | **88.2** |
| Constrained-ABA-jvp | 7,720 | 3,112 | 558 | 432 | 383 | **198** |
| Constrained-ABA-vjp | 7,798 | 3,154 | 556 | 433 | 387 | **201** |
| Constrained-ABA-deriv | 13,227 | 9,443 | 2,106 | 1,877 | 1,384 | **862** |
| Constrained-deriv-direct | 10,932 | 9,941 | 2,195 | 1,947 | 1,519 | **967** |
| Impulse | 2,739 | 1,150 | 206 | 159 | 143 | **86.2** |
| Delassus | 1,644 | 1,545 | 368 | 267 | 203 | **122** |
| Impulse-deriv-direct | 7,064 | 8,547 | 2,033 | 1,716 | 1,041 | **661** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 828 | 357 | 68.6 | 51.0 | 41.2 | **16.5** |
| RNEA-contacts-jvp | 2,081 | 876 | 159 | 120 | 99.5 | **42.7** |
| RNEA-contacts-vjp | 2,048 | 872 | 170 | 123 | 99.1 | **42.8** |
| RNEA-contacts-deriv | 3,868 | 1,686 | 285 | 222 | 330 | **156** |
| ABA-contacts | 2,001 | 869 | 149 | 114 | 96.8 | **69.6** |
| ABA-contacts-jvp | 4,029 | 1,687 | 283 | 223 | 207 | **105** |
| ABA-contacts-vjp | 4,049 | 1,705 | 303 | 231 | 211 | **108** |
| Jc | 807 | 319 | 85.3 | 68.4 | 32.9 | **13.0** |
| JcT | 464 | 215 | 40.7 | 32.0 | 22.8 | **9.07** |
| JcT-jvp | 969 | 436 | 79.7 | 58.9 | 43.7 | **18.8** |
| JcT-vjp | 996 | 462 | 84.0 | 63.0 | 43.6 | **18.6** |
| Contact-acc | 607 | 258 | 50.4 | 38.2 | 28.6 | **12.2** |
| Contact-acc-jvp | 1,298 | 562 | 109 | 80.2 | 62.4 | **28.3** |
| Contact-acc-vjp | 1,401 | 598 | 127 | 87.1 | 64.9 | **29.3** |
| Constrained-ABA | 3,265 | 1,314 | 246 | 185 | 166 | **96.7** |
| Constrained-ABA-direct | 2,907 | 2,290 | 439 | 384 | 301 | **203** |
| Constrained-ABA-warm | 2,496 | 1,016 | 188 | 139 | 131 | **88.3** |
| Constrained-ABA-jvp | 7,770 | 3,124 | 556 | 422 | 383 | **198** |
| Constrained-ABA-vjp | 7,868 | 3,142 | 553 | 426 | 388 | **201** |
| Constrained-ABA-deriv | 13,263 | 9,441 | 2,030 | 1,875 | 1,385 | **861** |
| Constrained-deriv-direct | 10,972 | 9,911 | 2,105 | 1,954 | 1,520 | **967** |
| Impulse | 2,778 | 1,181 | 208 | 163 | 144 | **86.3** |
| Delassus | 1,675 | 1,550 | 303 | 269 | 203 | **122** |
| Impulse-deriv-direct | 7,067 | 8,531 | 2,024 | 1,699 | 1,042 | **661** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 596 | 248 | 47.4 | 39.2 | 29.8 | **11.4** |
| RNEA-contacts-jvp | 1,476 | 606 | 121 | 89.3 | 71.7 | **28.8** |
| RNEA-contacts-vjp | 1,474 | 602 | 130 | 91.7 | 71.6 | **29.1** |
| RNEA-contacts-deriv | 3,197 | 1,289 | 228 | 172 | 317 | **142** |
| ABA-contacts | 1,460 | 630 | 117 | 86.2 | 72.5 | **52.8** |
| ABA-contacts-jvp | 2,909 | 1,202 | 220 | 164 | 152 | **75.9** |
| ABA-contacts-vjp | 2,969 | 1,216 | 235 | 168 | 156 | **77.7** |
| Jc | 399 | 162 | 49.5 | 34.6 | 19.0 | **6.59** |
| JcT | 300 | 140 | 31.5 | 23.6 | 15.9 | **5.71** |
| JcT-jvp | 608 | 262 | 55.9 | 39.9 | 29.1 | **12.3** |
| JcT-vjp | 635 | 291 | 56.1 | 41.5 | 28.9 | **12.5** |
| Contact-acc | 403 | 169 | 36.7 | 27.7 | 20.2 | **8.58** |
| Contact-acc-jvp | 869 | 378 | 77.2 | 57.4 | 43.3 | **18.5** |
| Contact-acc-vjp | 907 | 397 | 98.0 | 61.7 | 45.4 | **20.0** |
| Constrained-ABA | 2,519 | 1,015 | 209 | 146 | 126 | **73.6** |
| Constrained-ABA-direct | 1,806 | 1,185 | 289 | 205 | 167 | **109** |
| Constrained-ABA-warm | 1,577 | 697 | 131 | 97.2 | 89.9 | **62.8** |
| Constrained-ABA-jvp | 5,955 | 2,330 | 435 | 328 | 295 | **149** |
| Constrained-ABA-vjp | 6,065 | 2,347 | 425 | 324 | 295 | **153** |
| Constrained-ABA-deriv | 10,002 | 4,449 | 1,000 | 809 | 953 | **606** |
| Constrained-deriv-direct | 7,990 | 4,377 | 946 | 795 | 992 | **640** |
| Impulse | 1,879 | 888 | 171 | 125 | 111 | **63.0** |
| Delassus | 1,040 | 538 | 181 | 123 | 80.9 | **45.3** |
| Impulse-deriv-direct | 4,898 | 3,110 | 746 | 592 | 610 | **393** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 2,546 | 1,263 | 185 | 158 | 138 | **65.7** |
| RNEA-contacts-jvp | 6,290 | 2,978 | 434 | 379 | 334 | **168** |
| RNEA-contacts-vjp | 6,486 | 3,045 | 449 | 388 | 336 | **174** |
| RNEA-contacts-deriv | 14,770 | 17,612 | 7,964 | 6,616 | 1,644 | **758** |
| ABA-contacts | 6,799 | 3,211 | 455 | 407 | 333 | **250** |
| ABA-contacts-jvp | 13,055 | 5,890 | 856 | 755 | 693 | **396** |
| ABA-contacts-vjp | 13,396 | 6,144 | 894 | 790 | 713 | **417** |
| Jc | 1,667 | 929 | 296 | 241 | 82.0 | **37.8** |
| JcT | 1,348 | 731 | 107 | 90.2 | 70.8 | **35.1** |
| JcT-jvp | 2,627 | 1,342 | 199 | 164 | 133 | **68.5** |
| JcT-vjp | 2,763 | 1,424 | 210 | 175 | 135 | **73.9** |
| Contact-acc | 1,661 | 875 | 129 | 110 | 92.6 | **48.5** |
| Contact-acc-jvp | 3,567 | 1,858 | 272 | 234 | 201 | **112** |
| Contact-acc-vjp | 3,942 | 2,016 | 306 | 255 | 209 | **113** |
| Constrained-ABA | 10,801 | 5,132 | 748 | 660 | 586 | **350** |
| Constrained-ABA-direct | 9,481 | 20,165 | 6,730 | 5,992 | 1,573 | **1,115** |
| Constrained-ABA-warm | 7,078 | 3,411 | 491 | 445 | 402 | **277** |
| Constrained-ABA-jvp | 25,112 | 11,448 | 1,676 | 1,447 | 1,353 | **766** |
| Constrained-ABA-vjp | 25,610 | 11,731 | 1,712 | 1,471 | 1,371 | **786** |
| Constrained-ABA-deriv | 62,899 | 98,761 | 38,773 | 32,794 | 17,754 | **10,961** |
| Constrained-deriv-direct | 54,699 | 105,598 | 40,781 | 34,548 | 18,736 | **11,725** |
| Impulse | 7,983 | 4,098 | 591 | 518 | 479 | **326** |
| Delassus | 5,662 | 16,528 | 6,118 | 5,482 | 1,051 | **711** |
| Impulse-deriv-direct | 31,771 | 88,601 | 33,724 | 27,860 | 11,107 | **7,132** |

</details>
<!-- bench:end family-contacts -->

<!-- bench:begin family-contacts-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1.02x (1.01-1.03) | 1.03x (1.02-1.03) | 1.17x (1.13-1.21) | 1.17x (1.14-1.23) | 3.44x (3.37-3.65) | 4.16x (3.70-4.87) |
| RNEA-contacts-jvp | 1.01x (1.00-1.01) | 1.01x (1.01-1.01) | 1.06x (1.05-1.11) | 1.07x (1.07-1.16) | 2.01x (1.98-2.08) | 2.23x (2.06-2.62) |
| RNEA-contacts-vjp | 1.01x (1.01-1.02) | 1.01x (1.01-1.02) | 1.06x (1.05-1.19) | 1.08x (1.05-1.18) | 2.01x (1.97-2.10) | 2.24x (2.02-2.53) |
| RNEA-contacts-deriv | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.03x (1.01-1.04) | 1.05x (1.01-1.06) | 1.80x (1.50-2.60) | 1.93x (1.64-2.76) |
| ABA-contacts | 1.01x (1.00-1.01) | 1.01x (1.01-1.02) | 1.06x (1.05-1.08) | 1.07x (1.07-1.13) | 2.04x (1.98-2.08) | 1.76x (1.71-1.81) |
| ABA-contacts-jvp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.04x (1.02-1.09) | 1.04x (1.03-1.11) | 1.49x (1.48-1.51) | 1.50x (1.45-1.59) |
| ABA-contacts-vjp | 1.01x (1.01-1.01) | 1.01x (1.00-1.01) | 1.03x (1.01-1.11) | 1.04x (1.03-1.12) | 1.48x (1.47-1.50) | 1.49x (1.42-1.57) |
| Jc | 1.02x (1.02-1.04) | 1.03x (1.02-1.04) | 1.11x (1.09-1.14) | 1.13x (1.08-1.22) | 9.08x (6.06-12.18) | 12.03x (8.78-13.56) |
| JcT | 1.04x (1.03-1.06) | 1.04x (1.03-1.05) | 1.22x (1.14-1.40) | 1.28x (1.22-1.44) | 5.52x (5.39-5.82) | 6.81x (6.04-8.91) |
| JcT-jvp | 1.02x (1.01-1.03) | 1.02x (1.02-1.04) | 1.12x (1.09-1.22) | 1.16x (1.14-1.32) | 3.38x (3.28-3.65) | 3.80x (3.59-4.67) |
| JcT-vjp | 1.02x (1.01-1.03) | 1.02x (1.02-1.04) | 1.10x (1.09-1.26) | 1.15x (1.13-1.28) | 3.37x (3.30-3.71) | 3.84x (3.40-4.64) |
| Contact-acc | 1.03x (1.02-1.05) | 1.04x (1.03-1.05) | 1.18x (1.13-1.28) | 1.23x (1.19-1.36) | 4.42x (4.05-4.52) | 5.29x (4.05-5.57) |
| Contact-acc-jvp | 1.02x (1.01-1.02) | 1.02x (1.01-1.02) | 1.08x (1.06-1.20) | 1.11x (1.10-1.19) | 2.59x (2.41-2.61) | 2.85x (2.32-3.36) |
| Contact-acc-vjp | 1.01x (1.01-1.02) | 1.05x (1.03-1.06) | 1.07x (1.05-1.19) | 1.10x (1.09-1.21) | 2.55x (2.54-2.73) | 2.80x (2.57-3.22) |
| Constrained-ABA | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.05x (1.02-1.08) | 1.04x (1.04-1.09) | 1.57x (1.48-1.60) | 1.53x (1.43-1.55) |
| Constrained-ABA-direct | 1.01x (1.00-1.02) | 1.01x (1.00-1.01) | 1.03x (1.01-1.05) | 1.06x (1.02-1.10) | 1.34x (1.18-1.43) | 1.26x (1.13-1.38) |
| Constrained-ABA-warm | 1.01x (1.00-1.02) | 1.01x (1.01-1.02) | 1.05x (1.04-1.13) | 1.07x (1.05-1.10) | 1.76x (1.70-1.77) | 1.59x (1.53-1.60) |
| Constrained-ABA-jvp | 1.00x (1.00-1.01) | 1.01x (1.00-1.01) | 1.02x (1.00-1.04) | 1.02x (1.02-1.05) | 1.26x (1.24-1.27) | 1.27x (1.23-1.30) |
| Constrained-ABA-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.01-1.06) | 1.02x (1.01-1.06) | 1.26x (1.24-1.28) | 1.26x (1.23-1.29) |
| Constrained-ABA-deriv | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.00x (0.95-1.03) | 1.02x (0.99-1.03) | 1.19x (1.15-1.19) | 1.17x (1.11-1.18) |
| Constrained-deriv-direct | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.01x (1.00-1.03) | 1.01x (1.00-1.04) | 1.17x (1.14-1.18) | 1.15x (1.11-1.17) |
| Impulse | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.06x (1.04-1.10) | 1.05x (1.05-1.10) | 1.69x (1.59-1.70) | 1.61x (1.46-1.67) |
| Delassus | 1.01x (1.00-1.02) | 1.01x (1.00-1.01) | 1.06x (1.02-1.12) | 1.09x (1.02-1.12) | 2.20x (1.42-2.31) | 2.16x (1.34-2.18) |
| Impulse-deriv-direct | 1.01x (1.00-1.01) | 1.00x (1.00-1.00) | 1.01x (1.00-1.03) | 1.01x (1.00-1.03) | 1.25x (1.24-1.28) | 1.22x (1.16-1.28) |
<!-- bench:end family-contacts-end-to-end -->

### Multi-step simulation

This family reports the average cost per simulation step of a 100-step rollout: each step
runs a control law that produces $\tau$ (RNEA-based, scenario-dependent, see below),
forward dynamics with ABA, updates velocity with $v_{\mathrm{next}}=v+dt\,a$, and
integrates the configuration with $v_{\mathrm{next}}$, at `dt=0.001 s`. The initial state
is reset before each timed rollout; reset time is excluded. The rollout stands in for the
compute mode in the tables. CUDA has no raw-pointer RNEA entry point the way the
scalar/SIMD backends do, so its zero-velocity gravity-compensation call zeroes the batch's
resident `v`/`a` for that one call and restores the real `v` before ABA; two small
elementwise kernels (`benchmarks/cuda/simulation.cu`) apply the semi-implicit Euler
velocity update and, for `fixed-pid-sine`, the PID correction directly on the device.

The three scenarios are:

- `fixed-gravity-comp`: zero-velocity RNEA gravity compensation followed by ABA;
- `fixed-pid-sine`: a 0.5 Hz, 0.01 rad joint-space sinusoid with conservative PID
  correction ($K_p=5$, $K_d=1$, clamped to $\pm2$) and gravity feedforward. The amplitude
  is deliberately tiny: it keeps every backend inside a checksum-matching regime. The same
  uniform gains are applied to every model regardless of size; for G1 this sits close
  enough to a marginally-damped regime that independent implementations' rounding
  differences, amplified by the closed-loop feedback, can grow with rollout length (the
  checksum magnitude itself stays bounded, this is not runaway instability);
- `floating-gravity-comp`: a *static* contact-force balance, solved once at the rollout's
  initial configuration and held fixed in the contact frame for the whole rollout
  (open-loop: this is not a closed-loop contact simulator). A1 and Go2 use all four foot
  frames; G1 and Talos use both ankle/leg frames; Panda uses `panda_link7`. Force-only
  (3-DoF) contacts are tried first and a full 6-DoF wrench is used when they cannot balance
  the wrench or when the resulting linear system is singular. Every Articulus row solves
  this the same dependency-free way (`benchmarks/support/contact.hpp`, a minimum-norm 6x6
  solve using only Articulus's own `rnea`); the Pinocchio row solves its own copy with
  Eigen's `completeOrthogonalDecomposition()`, so that the redundant two-contact systems of
  Talos and G1 land on the same (minimum-norm) solution on both sides.

**Checksums.** A rollout's checksum is the sum, across every degree of freedom of robot 0,
of the final acceleration + velocity + tau, so it reflects whether the whole chain of
accumulated operations landed in the same place. `make_tables.py` checks every backend's
rollout checksum (relative tolerance `1e-4`, `5e-2` in single precision) before writing the
tables.

<!-- bench:begin family-simulation -->
ns per robot per step, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,428 | 3,849 | 1,126 | 223 | 167 | 129 | **83.6** |
| SE-Euler-fixed-pid-sine | 2,447 | 3,943 | 1,137 | 241 | 181 | 132 | **83.7** |
| SE-Euler-floating-gravity-comp | 3,305 | 4,673 | 1,495 | 274 | 212 | 152 | **96.2** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 4,552 | 7,668 | 2,145 | 369 | 298 | 238 | **160** |
| SE-Euler-fixed-pid-sine | 4,537 | 8,024 | 2,176 | 404 | 328 | 243 | **160** |
| SE-Euler-floating-gravity-comp | 5,467 | 8,572 | 2,653 | 449 | 375 | 261 | **175** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,363 | 3,708 | 1,125 | 224 | 166 | 129 | **83.6** |
| SE-Euler-fixed-pid-sine | 2,446 | 3,907 | 1,145 | 239 | 182 | 132 | **83.8** |
| SE-Euler-floating-gravity-comp | 3,353 | 4,637 | 1,511 | 274 | 212 | 152 | **96.2** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,356 | 3,739 | 1,127 | 227 | 167 | 129 | **83.5** |
| SE-Euler-fixed-pid-sine | 2,421 | 3,918 | 1,146 | 243 | 181 | 132 | **83.8** |
| SE-Euler-floating-gravity-comp | 3,320 | 4,668 | 1,508 | 276 | 211 | 152 | **96.1** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,377 | 3,756 | 1,126 | 231 | 167 | 129 | **83.6** |
| SE-Euler-fixed-pid-sine | 2,450 | 3,954 | 1,144 | 248 | 181 | 132 | **83.7** |
| SE-Euler-floating-gravity-comp | 3,361 | 4,615 | 1,513 | 275 | 210 | 152 | **96.1** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 1,813 | 2,928 | 839 | 191 | 132 | 98.2 | **63.5** |
| SE-Euler-fixed-pid-sine | 1,884 | 3,094 | 852 | 206 | 144 | 100 | **64.0** |
| SE-Euler-floating-gravity-comp | 2,757 | 3,531 | 1,189 | 246 | 174 | 121 | **75.7** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 8,403 | 15,018 | 4,347 | 687 | 584 | 449 | **305** |
| SE-Euler-fixed-pid-sine | 8,640 | 15,638 | 4,360 | 759 | 668 | 458 | **306** |
| SE-Euler-floating-gravity-comp | 9,409 | 16,219 | 5,503 | 982 | 835 | 473 | **322** |

</details>
<!-- bench:end family-simulation -->

<!-- bench:begin family-simulation-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| SE-Euler-fixed-gravity-comp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) |
| SE-Euler-fixed-pid-sine | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) |
| SE-Euler-floating-gravity-comp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) |
<!-- bench:end family-simulation-end-to-end -->

## Batch size

Per-robot time over the whole sweep for G1, ABA and the ABA derivatives (ns per robot):

<!-- bench:begin sweep-g1-aba -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5,986 | 5,878 | 5,853 | 235,157 | 67,289 |
| 16 | 1,479 | 782 | 792 | 14,928 | 4,449 |
| 32 | 1,488 | 474 | 481 | 7,528 | 2,264 |
| 64 | 1,470 | 378 | 403 | 3,771 | 1,130 |
| 128 | 1,498 | 328 | 307 | 1,856 | 564 |
| 256 | 1,515 | 286 | 246 | 1,418 | 277 |
| 512 | 1,521 | 255 | 213 | 773 | 375 |
| 1024 | 1,518 | 241 | 204 | 394 | 226 |
| 2048 | 1,519 | 237 | 193 | 237 | 155 |
| 4096 | 1,522 | 235 | 192 | 166 | 126 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 22,508 | 22,362 | 22,114 | 1,269,248 | 457,856 |
| 16 | 6,131 | 2,305 | 2,344 | 92,608 | 42,912 |
| 32 | 6,540 | 1,644 | 1,784 | 53,248 | 28,607 |
| 64 | 6,624 | 1,324 | 1,135 | 27,001 | 14,318 |
| 128 | 6,731 | 1,257 | 947 | 13,806 | 7,423 |
| 256 | 6,448 | 1,146 | 907 | 7,197 | 3,837 |
| 512 | 7,562 | 1,085 | 931 | 4,047 | 2,084 |
| 1024 | 6,965 | 1,110 | 1,093 | 2,368 | 1,289 |
| 2048 | 7,735 | 1,986 | 1,476 | 1,509 | 892 |
| 4096 | 9,546 | 2,547 | 1,474 | 1,215 | 692 |
<!-- bench:end sweep-g1-aba-deriv -->

A CUDA call costs a launch whatever the batch, so at small batches it is far slower per
robot than the CPU; SIMD's per-robot cost is flat from about 16 robots on one thread and
keeps falling with the threads up to a few hundred robots. Where CUDA in double precision
passes SIMD on 16 threads depends on the algorithm: RNEA and ABA at 2048-4096 robots,
forward kinematics at 512-2048, CRBA around 2048; for some, mostly the centroidal matrix
products, it does not within 4096 robots.

## Speed-ups

The speed-up convention is:

```text
P (CPU vs Pinocchio)   = Pinocchio time / Articulus CPU time
SIMD / CUDA vs CPU     = Articulus CPU time / Articulus batched time per robot
```

All values use compute-only timings, the batched backends at 4096 robots against one
scalar robot; a value above `1.00x` means the second is faster. End-to-end speed-ups are
intentionally not mixed into these values because transfer and copy costs are workload-
and interface-dependent. The ranges are over the robots of the family tables.

<!-- bench:begin speedup-ranges -->
Speed-up ranges over the robots; batched backends at 4096 robots against the single-robot CPU time (per robot).

| Operation | P: Articulus vs Pinocchio | SIMD 1T vs CPU | SIMD 8T vs CPU | SIMD 16T vs CPU | CUDA f64 vs CPU | CUDA f32 vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.75x - 2.19x | 1.99x - 2.38x | 9.26x - 13.31x | 13.61x - 16.74x | 18.76x - 21.60x | 41.45x - 68.49x |
| ABA | 1.52x - 1.76x | 2.02x - 2.11x | 10.20x - 13.60x | 14.20x - 16.43x | 17.77x - 18.98x | 24.07x - 25.06x |
| CRBA | 0.91x - 1.19x | 0.30x - 1.88x | 0.63x - 4.71x | 0.71x - 11.99x | 13.55x - 18.01x | 32.19x - 52.76x |
| RNEA derivatives | 1.23x - 1.29x | 0.81x - 2.39x | 1.70x - 13.16x | 2.12x - 17.95x | 8.77x - 10.80x | 18.78x - 22.84x |
| ABA derivatives | 1.05x - 1.19x | 1.06x - 2.24x | 2.33x - 13.00x | 2.85x - 17.00x | 8.67x - 11.70x | 15.81x - 20.99x |
| Mass-matrix inverse | 0.78x - 0.93x | 0.95x - 1.80x | 2.95x - 10.00x | 3.43x - 13.71x | 10.92x - 12.81x | 17.89x - 19.38x |
| Forward kinematics | 1.11x - 1.44x | 1.41x - 2.17x | 2.33x - 10.85x | 2.20x - 12.89x | 15.52x - 21.16x | 49.41x - 66.06x |
| Frame poses | 0.61x - 0.87x | 0.97x - 3.21x | 1.14x - 10.26x | 1.09x - 10.83x | 19.15x - 22.77x | 36.41x - 52.88x |
| FK + frames | 0.92x - 1.16x | 1.15x - 1.81x | 1.45x - 4.56x | 1.39x - 5.07x | 14.97x - 20.47x | 44.88x - 53.13x |
| Body velocity | 1.04x - 1.36x | 1.21x - 2.00x | 1.63x - 7.92x | 1.58x - 8.18x | 17.62x - 20.93x | 43.53x - 56.06x |
| Target frame velocity | 2.15x - 2.25x | 1.46x - 1.62x | 0.60x - 0.64x | 0.61x - 0.64x | 9.17x - 9.76x | 11.38x - 11.91x |
| Body acceleration | 1.31x - 1.62x | 1.16x - 1.98x | 1.51x - 4.87x | 1.48x - 6.43x | 19.92x - 21.37x | 39.19x - 52.86x |
| Target frame acceleration | 2.52x - 2.64x | 1.24x - 1.42x | 0.52x - 0.54x | 0.53x - 0.54x | 7.80x - 8.32x | 9.72x - 10.19x |
| Jacobian tree (cached) | 1.00x - 1.23x | 0.79x - 3.03x | 1.86x - 7.65x | 1.93x - 9.80x | 19.56x - 25.68x | 35.35x - 52.65x |
| Body Jacobian, local (with FK) | 0.85x - 1.01x | 0.63x - 1.16x | 2.26x - 3.41x | 3.43x - 5.96x | 19.28x - 23.31x | 41.82x - 63.31x |
| Frame Jacobian, local (with FK) | 0.81x - 0.98x | 0.64x - 1.17x | 2.25x - 3.33x | 3.46x - 6.01x | 19.31x - 23.13x | 41.90x - 62.68x |
| COM Jacobian | 0.97x - 1.16x | 1.48x - 1.87x | 2.64x - 4.89x | 2.53x - 8.54x | 21.00x - 25.20x | 42.39x - 69.88x |
| Constrained ABA | - | 2.10x - 2.58x | 11.54x - 15.04x | 16.37x - 18.13x | 18.44x - 21.27x | 30.89x - 36.84x |
| Constrained ABA derivatives | - | 0.64x - 2.67x | 1.62x - 11.67x | 1.92x - 16.41x | 3.54x - 13.02x | 5.74x - 21.33x |
| Centroidal derivatives | 1.32x - 1.45x | 0.90x - 1.32x | 4.68x - 5.95x | 6.47x - 10.25x | 18.81x - 20.51x | 34.71x - 41.75x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.21x - 3.17x | 1.94x - 2.10x |
| ABA | 1.31x - 1.36x | 1.55x - 1.62x |
| CRBA | 2.38x - 3.22x | 1.79x - 1.99x |
| Forward kinematics | 2.48x - 3.35x | 1.82x - 2.01x |
| Frame poses | 1.60x - 2.76x | 1.92x - 2.00x |
| Body velocity | 2.23x - 3.15x | 1.71x - 1.93x |
| Body acceleration | 1.96x - 2.56x | 1.73x - 1.91x |
| Target frame velocity | 1.22x - 1.25x | 1.91x - 1.98x |
| Jacobian tree | 1.70x - 2.63x | 1.97x - 2.01x |
| Body Jacobian, local (with FK) | 2.17x - 3.10x | 1.77x - 1.87x |
| Frame Jacobian, local (with FK) | 2.17x - 3.08x | 1.77x - 1.90x |
<!-- bench:end cuda-precision-gain -->

## Per-robot parameters

Each robot can have its own inertias and gravity, uploaded after the model is built. These numbers cover
the sizes each backend targets: SIMD up to 2,048 robots and CUDA up to 8,192. They compare three variants
on the same machine: the *baseline* (`c6fccfe`, before this feature existed), the current code without
uploads (*shared*), and the current code after uploading the model's own values (*per-robot*). Rounds
interleave the variants and each row keeps its fastest of three, for G1, Talos and Talos with constrained
mimics. SIMD rows use one pinned core or eight workers on eight cores. Measured on 2026-11-01.

Shared results match the baseline to rounding: `double` checksums differ by at most 7e-16 relative, except
the finite-difference row (1e-8), and `float` by at most 5e-7. These checks use 64 robots on SIMD and 1,024
on CUDA. Per-robot and shared runs agree exactly on SIMD. CUDA plain ABA uses a separate kernel for shared
parameters, which changes a few `float` checksums by at most 4e-8 relative.

### How it works

- **Compact inertias.** Each body stores 10 numbers (mass, center of mass, six inertia entries), and the
  algorithms rebuild the spatial inertia when they read it. The same storage serves shared parameters.
- **Per-worker scratch.** Dynamics scratch (forces, articulated inertias) is held once per worker and
  reused across packed groups, so it stays in that worker's cache whatever the batch size.
- **One job per group.** Transforms and dynamics run in the same job, so the thread pool wakes once per
  call and a group's kinematics are still in cache when its dynamics run.

### Time

Nanoseconds per robot in `double`, as baseline / shared / per-robot. The per-robot values come from a
separate run, so small differences from shared are within the spread between runs.

SIMD, eight workers:

| Algorithm | G1, 1,024 | Talos, 1,024 | G1, 2,048 | Talos, 2,048 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 303 / 257 / 255 | 1,426 / 463 / 470 | 748 / 247 / 246 | 2,020 / 462 / 468 |
| ABA JVP | 508 / 450 / 468 | 2,048 / 835 / 852 | 955 / 439 / 450 | 2,377 / 827 / 831 |
| ABA VJP | 620 / 559 / 531 | 2,074 / 986 / 974 | 1,018 / 543 / 508 | 2,391 / 976 / 957 |
| RNEA | 122 / 102 / 103 | 217 / 182 / 186 | 127 / 98 / 100 | 635 / 178 / 183 |
| RNEA VJP | 334 / 307 / 297 | 593 / 546 / 524 | 333 / 294 / 274 | 924 / 526 / 514 |
| ABA derivatives | 2,710 / 1,175 / 1,194 | 12,317 / 8,156 / 8,273 | 3,326 / 2,051 / 2,040 | 15,218 / 12,559 / 12,644 |

CUDA:

| Algorithm | G1, 4,096 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: |
| ABA | 168 / 168 / 182 | 318 / 318 / 345 | 284 / 296 / 334 |
| ABA JVP | 304 / 303 / 308 | 583 / 582 / 591 | 498 / 502 / 510 |
| ABA VJP | 301 / 302 / 307 | 581 / 582 / 592 | 507 / 511 / 517 |
| RNEA | 61 / 61 / 63 | 114 / 115 / 117 | 87 / 86 / 86 |
| RNEA VJP | 145 / 146 / 149 | 274 / 276 / 282 | 213 / 214 / 217 |

Median change of shared against the baseline in `double`, across G1, Talos and Talos with mimics:

| Family | SIMD, 1 core, 64 | SIMD, 1 core, 2,048 | SIMD, 8 workers, 64 | SIMD, 8 workers, 1,024-2,048 | CUDA, 4,096-8,192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamics | -3.2% | -14.6% | -29.5% | -34.9% | +0.2% |
| Derivatives | -1.8% | -4.0% | -8.9% | -20.8% | +0.3% |
| JVP | -3.2% | -14.2% | -21.0% | -51.2% | +0.3% |
| VJP | -1.4% | -12.4% | -17.6% | -31.6% | +0.4% |
| Center of mass | -0.2% | -0.5% | -5.4% | -0.4% | +0.0% |

`float` gains less on SIMD with eight workers at 1,024-2,048 robots (-9% to -16%, outside center of mass),
because its data is half the size. Its CUDA medians stay within 0.2%. The serial CPU medians stay within
about 1%, apart from the noisier runs with eight cores busy.

Median cost of per-robot parameters against shared, with the extremes in brackets:

| Family | SIMD, 8 workers, `double` | SIMD, 8 workers, `float` | CUDA, `double` | CUDA, `float` |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | +1.1% [-7, +11] | +0.6% [-16, +13] | +0.8% [-0.3, +13] | +0.8% [-8, +24] |
| Derivatives | +1.0% [-13, +8] | -0.0% [-10, +5] | +0.2% [-0.1, +0.6] | +0.6% [-1, +1] |
| JVP | +1.6% [-5, +6] | +1.5% [-0.5, +5] | +0.9% [+0.1, +2] | +4.3% [+1.6, +9] |
| VJP | -2.3% [-9, +1] | -0.3% [-4, +7] | +1.7% [+0.9, +3] | +5.3% [+1.8, +9] |
| Center of mass | +6.2% [-13, +68] | +1.5% [-16, +37] | +8.5% [+1.5, +22] | +12.5% [+6, +29] |

Negative SIMD values are measurement spread, because per-robot runs do slightly more work.

Shared rows that got slower than the baseline:

- **SIMD center of mass queries** at 1,024-2,048 robots on eight workers, by up to +34%. The cause was
  not isolated.
- **Talos `float` CRBA** at 1,024 robots on eight workers, by +25%.
- **Talos+mimic `double` CRBA** on one core, by +12% to +15%, though this row varies by up to 20% between
  runs of one binary.
- **CUDA `float` RNEA**, by +6% at 4,096 robots (2-4 ns) and +2% at 8,192. The cause was not isolated.
- **CUDA `double` plain ABA**, by +3% to +4% on G1 and Talos at 8,192 robots.

Per-robot rows that cost more than the tables suggest:

- **CUDA `double` plain ABA.** It costs +8% to +13% over shared on G1 and Talos at 4,096 and 8,192 robots.
  The cause was not isolated. Shared parameters avoid it with a separate kernel, while `float`, the mimic
  kernel and ABA VJP and JVP do not show it.
- **CUDA `float` small kernels.** RNEA costs +7% to +10% (3-4 ns per robot on Talos) and the mass-matrix
  product +13% to +24% (3-6 ns).
- **SIMD center of mass.** Talos COM at 2,048 robots and eight workers takes about twice the shared time
  (151 → 305 ns). Reading 88 B for each of 45 bodies at the 32 GB/s this machine measures would take about
  124 ns, close to the 154 ns added. Heavier algorithms do not show this.

Two more limits apply to both variants:

- **Talos CRBA with eight workers at 256 robots is bimodal.** It lands near 550 or near 1,100 ns per robot
  from run to run.
- **Full derivatives still slow with batch size.** ABA derivatives on Talos go from 3,561 ns per robot at
  64 robots to 12,545 ns at 2,048 with eight workers. ABA VJP goes from 1,231 to 982 ns over the same range.

### Armature, damping and friction

Values on a model are shared by all robots, with one number per velocity coordinate and no per-robot memory. Uploads
hold one number per coordinate and robot for each kind: armature, damping, and two for friction. ABA, RNEA and ABA VJP
in `double`, in nanoseconds per robot, for a model with none of them, armature only, all three on the model, and all
three uploaded per robot:

| Case | Algorithm | None | Armature | All, on the model | All, per robot |
| --- | --- | ---: | ---: | ---: | ---: |
| Talos, SIMD, 8 workers, 2,048 | RNEA | 175 | 182 | 184 | 210 |
| | ABA | 480 | 501 | 506 | 493 |
| | ABA VJP | 883 | 842 | 917 | 868 |
| Talos, CUDA, 8,192 | RNEA | 87 | 92 | 96 | 97 |
| | ABA | 304 | 304 | 307 | 323 |
| | ABA VJP | 477 | 481 | 487 | 512 |
| G1, CUDA, 8,192 | RNEA | 47 | 49 | 51 | 53 |
| | ABA | 159 | 159 | 160 | 168 |
| | ABA VJP | 249 | 251 | 257 | 267 |

The CUDA rows keep the fastest of eight interleaved rounds. The SIMD rows come from one run of six rounds per column, so
their differences of a few percent are near the noise. A model with none of them pays only for a pointer check.
`--joint-dynamics on`, with or without `--parameters per-robot`, runs any benchmark with these values.

### Memory

Nothing is allocated until the first upload, and `clear_parameter_overrides()` frees it again.

| Per robot | `double` | `float` |
| --- | ---: | ---: |
| Inertia data, per body | 88 B | 44 B |
| Gravity | 24 B | 12 B |

Inertia and gravity together for 4,096 robots in `double`, relative to the batch's own memory:

| Model | Bodies | Inertia + gravity | SIMD batch | SIMD | CUDA batch | CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm | 8 | 2.8 MB | 31 MB | +9.1% | 132 MB | +2.2% |
| Panda | 10 | 3.5 MB | 57 MB | +6.2% | 120 MB | +2.9% |
| A1 | 13 | 4.6 MB | 79 MB | +5.8% | 174 MB | +2.6% |
| Go2 | 13 | 4.6 MB | 95 MB | +4.8% | 182 MB | +2.5% |
| G1 | 24 | 8.3 MB | 151 MB | +5.5% | 374 MB | +2.2% |
| Talos | 45 | 15.6 MB | 268 MB | +5.8% | 938 MB | +1.7% |

### Uploads

Uploading inertias to all 4,096 robots, after the allocating first upload, in `double`:

| Model | SIMD | CUDA |
| --- | ---: | ---: |
| arm | 2.5 ms | 1.7 ms |
| Go2 | 3.4 ms | 2.3 ms |
| G1 | 7.2 ms | 5.8 ms |
| Talos | 17.9 ms | 15.6 ms |

The first upload takes 3.4-21.2 ms on SIMD and 3.2-20.3 ms on CUDA. Uploading to 256 robots takes
0.2-1.1 ms on SIMD and 1.6-1.9 ms on CUDA. The first gravity upload takes under 0.3 ms.

## Interpretation

The main conclusions from this snapshot (every range is from the generated tables above;
see the variability summary for how much a single cell can be trusted):

- **One robot, against Pinocchio.** The scalar CPU is faster for RNEA (1.75-2.19x), ABA
  (1.52-1.76x), the RNEA derivatives (1.23-1.29x), the ABA derivatives (1.05-1.19x), the
  centroidal derivatives (1.32-1.45x), forward kinematics (1.11-1.44x), body velocities and
  accelerations, and the target-frame queries (2.2-2.6x). It is level on CRBA (0.91-1.19x)
  and behind on the standalone mass-matrix inverse (0.78-0.93x), on frame poses
  (0.61-0.87x, small cells and among the noisier ones) and on the local-frame target
  Jacobians computed from `q` (0.81-1.01x). Pinocchio is a single-robot scalar reference
  here (Eigen may still vectorize inside one robot, which is not the same thing as packing
  robots across lanes).
- **SIMD.** On one thread, packing four robots per AVX2 lane set gives about 2x per robot
  for RNEA and ABA; the memory-heavier rows gain less. The 8 physical cores add another 5-6x
  on RNEA and ABA, and hyper-threading (16 threads) another 25-50%. The target-frame queries, a few
  nanoseconds per robot, lose on the threaded backends: thread dispatch costs more than the
  query. At the 4096-robot operating point the algorithms with large outputs suffer from the
  power-of-two stride described at the top of "Results by family".
- **CUDA** is 14-22x (double) and 24-68x (single precision) faster per robot than one scalar
  CPU robot for the dynamics at 4096 robots, and the dense derivatives 9-13x and 16-23x.
  Single precision gains the most on the kinematics and RNEA (2-3.4x over double) and the
  least on ABA (1.3x) and the target-frame queries (1.2x). At small batches a CUDA call is
  launch-bound and slower than the CPU (see "Batch size").
- **End-to-end** values show the transfer floor: for small algorithms, moving the state and
  outputs can dominate the device computation. Applications should keep data resident on the
  device when chaining several CUDA algorithms (the Python bindings' `*_cuda` forms and
  `articulus.torch` do).
- **Matrix-free products** beat the dense route on every robot and backend, by more on the
  larger robots (see the products figure): on Talos the RNEA products are 3.4x faster on one
  CPU robot and about 40x on 4096 robots on SIMD (where the dense route also pays the
  power-of-two stride).

## Cross-library comparisons

These tables come from the Python scripts in `scripts/benchmarks/` (see "Running the
benchmark executables directly" below for what each one does), not from the C++ runs above,
and they are kept apart from the main tables for four reasons:

- **Timed from Python.** Every cell, Articulus included, crosses a Python binding, so an
  Articulus cell here is slower than the matching C++ cell above by the binding cost
  ("Python overhead" below).
- **Batch-size sweeps.** Bard, frax and GRiD are built for large batches, so the scripts sweep from
  1 to 4096 robots on their own (the main tables are at one operating point).
- **Modes differ by library.** Bard, frax and Articulus are timed compute-only (results stay
  on the device); GRiD's NumPy handle always returns host arrays, so GRiD is compared with Articulus's
  end-to-end time (the compute-only Articulus time is given for context).
- **Their own states.** Every robot at the neutral configuration with random `v`, `a`, `tau`,
  on G1 and Go2 only (Bard and frax do not support the mimic joints of Panda and Talos; GRiD's
  shipped configurations are G1 and Go2). Every run also checks the two libraries' outputs
  against each other (all checks passed), but their checksums are not comparable with the
  main tables'.

Each cell is a single run (`--warmup 50 --iterations 200` for Bard, frax and GRiD, `20 + 100`
for the backward comparison; GRiD's backward pass is timed at 1, 16, 64, 256, 1024 and
4096 robots), in nanoseconds per robot, written `other / Articulus
(other / Articulus)`: above 1x means Articulus is faster. Snapshot: 2026-11-13, the
machine of the main report, Bard 0.4.3, GRiD (`grid-rbd`) 0.7.0, PyTorch 2.14.1, single
Articulus SIMD thread (`--threads 1`) and single PyTorch CPU thread (`--torch-threads 1`).
frax is 0.2.0 with JAX and `jaxlib` 0.12.0.1 (`jax-cuda12-plugin`), with JAX's CPU backend on
one thread (frax's recommended `XLA_FLAGS`).
frax's own paper timed its CPU results with JAX 0.4.30, and its source notes that JAX versions
before 0.4.32 were faster on the CPU, so its CPU cells may be pessimistic for frax.
Regenerate them with `make_tables.py --compare DIR --doc docs/benchmarks.md
--cross-library-tex docs/implementation/benchmark_cross_library.tex`, where `DIR` holds the
scripts' `--csv` files; the second option also updates the summary in the implementation guide.

### Bard

Bard's PyTorch implementation is compared with Articulus's SIMD batch on the CPU and with
the CUDA batch on the GPU, for a frame Jacobian (`head_link` on G1, `FL_foot` on Go2), RNEA,
ABA and CRBA.

Articulus is faster in every cell but three: from 1024 robots on the CPU, Bard's G1 Jacobian
in double precision is 0.7-0.9x. Bard pays a PyTorch dispatch cost per call that a batch
amortizes, so the CPU gap shrinks from a few hundred times at one robot to 18-78x for the
dynamics algorithms at 4096 robots (0.7-3.8x for the Jacobian). On the GPU, Articulus is
8.8-62x faster at 4096 robots and up to 165x at small batches.

#### Go2 (float)

<!-- bench:begin compare-bard-go2-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 130449 / 1066 (122.4x) | 433921 / 7400 (58.6x) | 605356 / 2302 (263.0x) | 1926064 / 26801 (71.9x) | 1746416 / 4415 (395.6x) | 6073987 / 37026 (164.0x) | 771902 / 1901 (406.1x) | 2895894 / 28477 (101.7x) |
| 16 | 9350 / 103 (90.7x) | 27803 / 479 (58.1x) | 50722 / 215 (235.9x) | 127396 / 1823 (69.9x) | 140427 / 493 (285.1x) | 398060 / 2412 (165.0x) | 66393 / 225 (295.4x) | 189253 / 1867 (101.4x) |
| 32 | 4719 / 80.3 (58.8x) | 13890 / 248 (56.1x) | 30288 / 181 (167.6x) | 64521 / 947 (68.1x) | 82251 / 454 (181.4x) | 199846 / 1286 (155.4x) | 39437 / 206 (191.2x) | 95515 / 1084 (88.1x) |
| 64 | 2516 / 66.0 (38.1x) | 6923 / 141 (49.3x) | 19546 / 164 (119.2x) | 32120 / 543 (59.2x) | 51544 / 430 (119.9x) | 99695 / 698 (142.8x) | 25782 / 200 (128.9x) | 47772 / 544 (87.8x) |
| 128 | 1528 / 64.1 (23.8x) | 3489 / 72.7 (48.0x) | 14124 / 161 (87.9x) | 16218 / 280 (57.9x) | 36002 / 413 (87.2x) | 50383 / 350 (144.1x) | 18744 / 190 (98.5x) | 23808 / 277 (86.0x) |
| 256 | 930 / 64.0 (14.5x) | 1749 / 36.3 (48.1x) | 11332 / 148 (76.8x) | 8099 / 141 (57.6x) | 28272 / 416 (68.0x) | 25117 / 177 (142.3x) | 15125 / 186 (81.2x) | 11921 / 140 (85.1x) |
| 1024 | 489 / 93.8 (5.2x) | 438 / 9.0 (49.0x) | 10662 / 148 (72.2x) | 2024 / 35.6 (56.8x) | 26614 / 403 (66.0x) | 6311 / 115 (55.0x) | 13318 / 237 (56.1x) | 2995 / 35.1 (85.2x) |
| 2048 | 410 / 97.9 (4.2x) | 220 / 4.6 (48.2x) | 11133 / 145 (76.6x) | 1004 / 17.6 (56.9x) | 27466 / 409 (67.2x) | 3163 / 84.5 (37.4x) | 15887 / 241 (65.9x) | 1497 / 15.8 (95.0x) |
| 4096 | 366 / 95.9 (3.8x) | 110 / 2.3 (48.6x) | 11402 / 146 (78.0x) | 512 / 11.9 (43.1x) | 28511 / 411 (69.3x) | 1556 / 65.3 (23.9x) | 16690 / 241 (69.2x) | 748 / 12.4 (60.1x) |
<!-- bench:end compare-bard-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-bard-go2-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 140456 / 944 (148.7x) | 467781 / 16378 (28.6x) | 640375 / 2227 (287.6x) | 2022641 / 77984 (25.9x) | 1811087 / 4578 (395.6x) | 6391628 / 144164 (44.3x) | 780789 / 1892 (412.7x) | 3049316 / 69494 (43.9x) |
| 16 | 9806 / 127 (77.0x) | 29001 / 1044 (27.8x) | 53695 / 359 (149.7x) | 130891 / 4984 (26.3x) | 152908 / 940 (162.6x) | 410519 / 8931 (46.0x) | 69861 / 357 (195.7x) | 193091 / 4343 (44.5x) |
| 32 | 5086 / 113 (45.2x) | 14397 / 535 (26.9x) | 31614 / 317 (99.7x) | 65902 / 2616 (25.2x) | 88741 / 833 (106.5x) | 205543 / 4467 (46.0x) | 42098 / 344 (122.4x) | 96803 / 2324 (41.6x) |
| 64 | 2780 / 107 (25.9x) | 7291 / 272 (26.8x) | 20520 / 310 (66.3x) | 32996 / 1315 (25.1x) | 56368 / 845 (66.7x) | 103315 / 2159 (47.9x) | 27878 / 349 (79.9x) | 48277 / 1053 (45.8x) |
| 128 | 1580 / 117 (13.6x) | 3648 / 122 (29.9x) | 14768 / 299 (49.5x) | 16451 / 591 (27.8x) | 39438 / 807 (48.9x) | 51964 / 1002 (51.8x) | 20448 / 356 (57.5x) | 24255 / 532 (45.5x) |
| 256 | 980 / 124 (7.9x) | 1826 / 61.3 (29.8x) | 12065 / 296 (40.8x) | 8271 / 298 (27.7x) | 31679 / 804 (39.4x) | 25961 / 503 (51.6x) | 16641 / 447 (37.3x) | 12139 / 267 (45.4x) |
| 1024 | 520 / 166 (3.1x) | 461 / 15.1 (30.5x) | 12866 / 294 (43.8x) | 2063 / 74.0 (27.9x) | 31712 / 815 (38.9x) | 6527 / 208 (31.4x) | 18198 / 352 (51.8x) | 3039 / 66.4 (45.8x) |
| 2048 | 429 / 164 (2.6x) | 228 / 7.8 (29.2x) | 13238 / 294 (45.0x) | 1037 / 45.3 (22.9x) | 32328 / 797 (40.6x) | 3249 / 125 (26.1x) | 18807 / 530 (35.5x) | 1512 / 41.8 (36.1x) |
| 4096 | 382 / 170 (2.2x) | 114 / 6.4 (17.7x) | 13753 / 296 (46.5x) | 523 / 32.6 (16.0x) | 33571 / 799 (42.0x) | 1639 / 88.3 (18.6x) | 19476 / 519 (37.5x) | 1160 / 32.5 (35.7x) |
<!-- bench:end compare-bard-go2-double -->

#### G1 (float)

<!-- bench:begin compare-bard-g1-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51580 / 918 (56.2x) | 159307 / 6404 (24.9x) | 919069 / 3419 (268.8x) | 2927740 / 54649 (53.6x) | 2766925 / 7606 (363.8x) | 9965624 / 77170 (129.1x) | 1832338 / 3141 (583.4x) | 7029285 / 70877 (99.2x) |
| 16 | 3636 / 102 (35.5x) | 11179 / 401 (27.8x) | 76719 / 352 (218.3x) | 190773 / 3796 (50.3x) | 225730 / 867 (260.4x) | 650492 / 5095 (127.7x) | 149821 / 490 (306.0x) | 458340 / 4581 (100.1x) |
| 32 | 1827 / 79.9 (22.9x) | 5093 / 206 (24.7x) | 46193 / 311 (148.7x) | 95953 / 2061 (46.6x) | 129796 / 799 (162.4x) | 327973 / 2583 (127.0x) | 85960 / 484 (177.7x) | 230127 / 2358 (97.6x) |
| 64 | 969 / 73.8 (13.1x) | 2595 / 103 (25.1x) | 29613 / 294 (100.6x) | 48033 / 1040 (46.2x) | 81458 / 792 (102.8x) | 163350 / 1271 (128.5x) | 53873 / 479 (112.4x) | 115364 / 1047 (110.1x) |
| 128 | 560 / 74.2 (7.5x) | 1276 / 46.2 (27.6x) | 21523 / 301 (71.6x) | 24183 / 458 (52.8x) | 56906 / 795 (71.6x) | 82317 / 556 (147.9x) | 36843 / 537 (68.6x) | 57666 / 531 (108.7x) |
| 256 | 349 / 76.4 (4.6x) | 637 / 23.3 (27.3x) | 19603 / 283 (69.3x) | 12182 / 235 (51.8x) | 44121 / 778 (56.7x) | 41180 / 277 (148.8x) | 28001 / 582 (48.1x) | 28851 / 266 (108.3x) |
| 1024 | 184 / 128 (1.4x) | 160 / 5.7 (28.0x) | 17614 / 280 (62.9x) | 3047 / 58.8 (51.8x) | 41479 / 765 (54.2x) | 10335 / 226 (45.8x) | 25580 / 723 (35.4x) | 7266 / 72.0 (100.9x) |
| 2048 | 153 / 126 (1.2x) | 80.3 / 2.9 (27.3x) | 17709 / 281 (62.9x) | 1541 / 39.8 (38.8x) | 41621 / 774 (53.8x) | 5145 / 152 (33.8x) | 27049 / 715 (37.8x) | 3623 / 45.2 (80.1x) |
| 4096 | 139 / 124 (1.1x) | 39.9 / 1.8 (22.7x) | 17464 / 285 (61.2x) | 772 / 26.3 (29.3x) | 44055 / 777 (56.7x) | 2538 / 124 (20.5x) | 29631 / 793 (37.3x) | 1809 / 29.3 (61.7x) |
<!-- bench:end compare-bard-g1-float -->

#### G1 (double)

<!-- bench:begin compare-bard-g1-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56616 / 855 (66.2x) | 170597 / 9643 (17.7x) | 976860 / 3380 (289.0x) | 3071384 / 143065 (21.5x) | 2969484 / 7794 (381.0x) | 10526471 / 268831 (39.2x) | 1906661 / 3141 (606.9x) | 7371054 / 154007 (47.9x) |
| 16 | 3825 / 126 (30.4x) | 10929 / 607 (18.0x) | 81423 / 635 (128.2x) | 195541 / 8206 (23.8x) | 245022 / 1674 (146.4x) | 669919 / 14943 (44.8x) | 156828 / 887 (176.7x) | 467044 / 8665 (53.9x) |
| 32 | 1988 / 128 (15.5x) | 5366 / 280 (19.1x) | 48142 / 584 (82.4x) | 98431 / 4439 (22.2x) | 142217 / 1586 (89.7x) | 336410 / 7493 (44.9x) | 90740 / 995 (91.2x) | 233772 / 4731 (49.4x) |
| 64 | 1080 / 126 (8.5x) | 2630 / 140 (18.8x) | 31247 / 565 (55.3x) | 49313 / 2215 (22.3x) | 90110 / 1563 (57.6x) | 168248 / 3740 (45.0x) | 57106 / 1076 (53.1x) | 117023 / 2377 (49.2x) |
| 128 | 613 / 146 (4.2x) | 1321 / 71.8 (18.4x) | 27123 / 558 (48.6x) | 24706 / 1117 (22.1x) | 62035 / 1539 (40.3x) | 84453 / 1840 (45.9x) | 39316 / 1143 (34.4x) | 58262 / 1195 (48.7x) |
| 256 | 389 / 200 (2.0x) | 659 / 36.4 (18.1x) | 23107 / 545 (42.4x) | 12431 / 559 (22.2x) | 52035 / 1554 (33.5x) | 42286 / 1409 (30.0x) | 30627 / 1372 (22.3x) | 29317 / 599 (49.0x) |
| 1024 | 203 / 219 (0.9x) | 167 / 8.8 (19.0x) | 19690 / 558 (35.3x) | 3088 / 171 (18.0x) | 48466 / 1606 (30.2x) | 10629 / 390 (27.2x) | 30848 / 1507 (20.5x) | 7327 / 178 (41.1x) |
| 2048 | 167 / 218 (0.8x) | 82.9 / 4.7 (17.7x) | 20806 / 559 (37.2x) | 1562 / 91.8 (17.0x) | 49646 / 1562 (31.8x) | 5332 / 234 (22.8x) | 32550 / 1809 (18.0x) | 3657 / 95.6 (38.3x) |
| 4096 | 150 / 222 (0.7x) | 41.3 / 4.7 (8.8x) | 21123 / 563 (37.5x) | 786 / 60.5 (13.0x) | 52460 / 1567 (33.5x) | 2601 / 163 (15.9x) | 33584 / 1891 (17.8x) | 1970 / 71.3 (27.6x) |
<!-- bench:end compare-bard-g1-double -->


### frax

frax's JAX implementation (`jax.jit` of `jax.vmap`) is compared with Articulus's SIMD batch
on the CPU and with the CUDA batch on the GPU, for RNEA, forward dynamics (the ABA columns;
frax solves CRBA's mass matrix instead), CRBA, and the VJPs of RNEA and forward dynamics,
where frax differentiates its primal with `jax.vjp`.

Articulus is faster in every CPU cell, 3.1-9.6x for the dynamics at one robot and 5.8-15x at
4096 robots, and further ahead on the VJPs (14-54x at 4096 robots), where frax's `jax.vjp`
replays its dense, mask-based primal backwards while Articulus runs one analytical reverse
pass. On the GPU, frax is ahead in only 2 of the 180 CUDA cells, both on G1 in double precision
at one robot (CRBA and the forward-dynamics VJP, 0.9x). frax computes forward dynamics as
batched dense matrix products and a dense Cholesky solve, one XLA program over the whole batch,
which spreads each robot's work over many GPU threads, while Articulus runs one robot per
thread, so the two stay close at small batches (0.9-2.9x up to 64 robots). From 128 robots
Articulus is ahead in every cell, by 1.7-14x at 4096 robots. Some frax CPU cells do not follow
the batch size smoothly (Go2 float forward dynamics is 3731 ns at 1024 robots and 12885 ns at
2048), which is XLA's CPU code for that shape; each cell is a single run.

#### Go2 (float)

<!-- bench:begin compare-frax-go2-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17649 / 2296 (7.7x) | 66709 / 26857 (2.5x) | 16879 / 4597 (3.7x) | 100231 / 36806 (2.7x) | 11734 / 1922 (6.1x) | 59776 / 28407 (2.1x) | 51249 / 5302 (9.7x) | 123476 / 55457 (2.2x) | 62873 / 8712 (7.2x) | 182449 / 73940 (2.5x) |
| 16 | 3358 / 222 (15.2x) | 4335 / 1828 (2.4x) | 5680 / 484 (11.7x) | 6534 / 2415 (2.7x) | 4182 / 223 (18.7x) | 4162 / 1863 (2.2x) | 18578 / 493 (37.7x) | 8222 / 3810 (2.2x) | 23583 / 896 (26.3x) | 11957 / 4961 (2.4x) |
| 32 | 3065 / 178 (17.2x) | 2252 / 945 (2.4x) | 5189 / 443 (11.7x) | 3378 / 1214 (2.8x) | 4114 / 206 (20.0x) | 2049 / 945 (2.2x) | 17731 / 410 (43.2x) | 4578 / 2012 (2.3x) | 22371 / 810 (27.6x) | 6481 / 2492 (2.6x) |
| 64 | 2902 / 171 (17.0x) | 1193 / 475 (2.5x) | 5082 / 424 (12.0x) | 1780 / 610 (2.9x) | 3762 / 182 (20.7x) | 1052 / 475 (2.2x) | 17343 / 363 (47.7x) | 2477 / 1044 (2.4x) | 26793 / 751 (35.7x) | 3326 / 1237 (2.7x) |
| 128 | 2705 / 152 (17.8x) | 629 / 242 (2.6x) | 5092 / 413 (12.3x) | 908 / 303 (3.0x) | 3947 / 180 (21.9x) | 562 / 241 (2.3x) | 19817 / 339 (58.5x) | 1463 / 550 (2.7x) | 30978 / 725 (42.7x) | 1844 / 625 (3.0x) |
| 256 | 2684 / 157 (17.1x) | 342 / 122 (2.8x) | 4652 / 408 (11.4x) | 490 / 153 (3.2x) | 2977 / 201 (14.8x) | 288 / 121 (2.4x) | 32384 / 332 (97.6x) | 773 / 282 (2.7x) | 48853 / 708 (69.0x) | 1040 / 314 (3.3x) |
| 1024 | 1900 / 155 (12.3x) | 114 / 30.9 (3.7x) | 3731 / 402 (9.3x) | 169 / 101 (1.7x) | 1856 / 211 (8.8x) | 99.4 / 30.3 (3.3x) | 22966 / 345 (66.5x) | 262 / 70.7 (3.7x) | 42583 / 729 (58.4x) | 361 / 187 (1.9x) |
| 2048 | 1709 / 154 (11.1x) | 76.2 / 15.5 (4.9x) | 12885 / 402 (32.0x) | 122 / 81.6 (1.5x) | 1967 / 213 (9.2x) | 66.9 / 15.5 (4.3x) | 21660 / 321 (67.5x) | 188 / 45.9 (4.1x) | 33958 / 702 (48.4x) | 277 / 120 (2.3x) |
| 4096 | 1759 / 143 (12.3x) | 65.4 / 11.8 (5.5x) | 3636 / 403 (9.0x) | 108 / 65.1 (1.7x) | 2103 / 208 (10.1x) | 58.3 / 12.7 (4.6x) | 15174 / 326 (46.5x) | 156 / 31.5 (5.0x) | 18102 / 703 (25.8x) | 250 / 94.1 (2.7x) |
<!-- bench:end compare-frax-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-frax-go2-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20140 / 2107 (9.6x) | 90021 / 68674 (1.3x) | 16616 / 4313 (3.9x) | 223343 / 126759 (1.8x) | 16244 / 1755 (9.3x) | 79712 / 61123 (1.3x) | 39330 / 4817 (8.2x) | 164733 / 157840 (1.0x) | 51663 / 8145 (6.3x) | 353918 / 290455 (1.2x) |
| 16 | 3779 / 342 (11.0x) | 5743 / 4473 (1.3x) | 6171 / 862 (7.2x) | 9572 / 8061 (1.2x) | 5169 / 342 (15.1x) | 5203 / 3912 (1.3x) | 11802 / 783 (15.1x) | 12266 / 10174 (1.2x) | 17488 / 1549 (11.3x) | 19127 / 18500 (1.0x) |
| 32 | 3712 / 312 (11.9x) | 3263 / 2363 (1.4x) | 6162 / 824 (7.5x) | 5106 / 4029 (1.3x) | 5942 / 333 (17.8x) | 2790 / 2093 (1.3x) | 12439 / 691 (18.0x) | 6561 / 5545 (1.2x) | 18517 / 1436 (12.9x) | 9921 / 9292 (1.1x) |
| 64 | 3746 / 295 (12.7x) | 1776 / 1182 (1.5x) | 5918 / 816 (7.3x) | 2696 / 2016 (1.3x) | 4706 / 316 (14.9x) | 1633 / 1050 (1.6x) | 11487 / 656 (17.5x) | 3883 / 2792 (1.4x) | 15414 / 1410 (10.9x) | 5626 / 4708 (1.2x) |
| 128 | 3484 / 294 (11.9x) | 1116 / 599 (1.9x) | 5940 / 787 (7.5x) | 1608 / 1005 (1.6x) | 4233 / 337 (12.6x) | 1020 / 537 (1.9x) | 11494 / 640 (18.0x) | 2396 / 1414 (1.7x) | 15720 / 1373 (11.4x) | 3550 / 2353 (1.5x) |
| 256 | 3166 / 284 (11.1x) | 703 / 301 (2.3x) | 5556 / 797 (7.0x) | 1002 / 506 (2.0x) | 3738 / 421 (8.9x) | 659 / 270 (2.4x) | 10777 / 630 (17.1x) | 1840 / 707 (2.6x) | 14044 / 1377 (10.2x) | 2500 / 1176 (2.1x) |
| 1024 | 2569 / 288 (8.9x) | 439 / 74.7 (5.9x) | 4693 / 787 (6.0x) | 537 / 209 (2.6x) | 2613 / 483 (5.4x) | 386 / 67.8 (5.7x) | 10280 / 626 (16.4x) | 1141 / 201 (5.7x) | 13577 / 1363 (10.0x) | 1388 / 447 (3.1x) |
| 2048 | 2679 / 284 (9.4x) | 393 / 46.0 (8.5x) | 5048 / 802 (6.3x) | 499 / 125 (4.0x) | 2967 / 481 (6.2x) | 356 / 41.7 (8.5x) | 13004 / 634 (20.5x) | 956 / 110 (8.7x) | 16000 / 1398 (11.4x) | 1298 / 250 (5.2x) |
| 4096 | 3335 / 290 (11.5x) | 352 / 32.7 (10.8x) | 8364 / 787 (10.6x) | 482 / 88.8 (5.4x) | 4014 / 339 (11.9x) | 347 / 32.7 (10.6x) | 14638 / 630 (23.2x) | 914 / 76.8 (11.9x) | 18820 / 1363 (13.8x) | 1257 / 177 (7.1x) |
<!-- bench:end compare-frax-go2-double -->

#### G1 (float)

<!-- bench:begin compare-frax-g1-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15214 / 3461 (4.4x) | 106777 / 54739 (2.0x) | 24138 / 7801 (3.1x) | 143229 / 77023 (1.9x) | 17211 / 3215 (5.4x) | 99440 / 70614 (1.4x) | 70890 / 7585 (9.3x) | 204874 / 112648 (1.8x) | 85351 / 13673 (6.2x) | 269474 / 148928 (1.8x) |
| 16 | 5418 / 335 (16.2x) | 6634 / 3703 (1.8x) | 11476 / 837 (13.7x) | 9763 / 4486 (2.2x) | 7776 / 469 (16.6x) | 6259 / 4025 (1.6x) | 39506 / 790 (50.0x) | 13820 / 6989 (2.0x) | 52732 / 1493 (35.3x) | 18523 / 9014 (2.1x) |
| 32 | 5599 / 308 (18.2x) | 3593 / 1809 (2.0x) | 11573 / 791 (14.6x) | 5223 / 2218 (2.4x) | 7688 / 559 (13.8x) | 3314 / 2061 (1.6x) | 38888 / 691 (56.3x) | 7369 / 4297 (1.7x) | 230935 / 1449 (159.4x) | 9813 / 4543 (2.2x) |
| 64 | 5163 / 291 (17.7x) | 1898 / 907 (2.1x) | 10990 / 764 (14.4x) | 2672 / 1113 (2.4x) | 7231 / 444 (16.3x) | 1686 / 1048 (1.6x) | 36112 / 657 (55.0x) | 3946 / 2190 (1.8x) | 90762 / 1385 (65.5x) | 5287 / 2274 (2.3x) |
| 128 | 5142 / 284 (18.1x) | 987 / 466 (2.1x) | 9006 / 779 (11.6x) | 1383 / 564 (2.5x) | 5338 / 481 (11.1x) | 871 / 530 (1.6x) | 65007 / 649 (100.2x) | 2205 / 1131 (1.9x) | 106099 / 1399 (75.8x) | 2897 / 1151 (2.5x) |
| 256 | 4497 / 284 (15.8x) | 549 / 237 (2.3x) | 8419 / 795 (10.6x) | 767 / 278 (2.8x) | 4587 / 565 (8.1x) | 472 / 269 (1.8x) | 63657 / 671 (94.9x) | 1222 / 564 (2.2x) | 143018 / 1394 (102.6x) | 1639 / 578 (2.8x) |
| 1024 | 3167 / 279 (11.4x) | 189 / 59.5 (3.2x) | 20179 / 754 (26.8x) | 314 / 227 (1.4x) | 3757 / 676 (5.6x) | 175 / 71.9 (2.4x) | 43684 / 632 (69.1x) | 459 / 181 (2.5x) | 55861 / 1347 (41.5x) | 669 / 399 (1.7x) |
| 2048 | 3168 / 271 (11.7x) | 147 / 40.4 (3.6x) | 7843 / 746 (10.5x) | 266 / 154 (1.7x) | 4041 / 683 (5.9x) | 147 / 46.5 (3.2x) | 34801 / 629 (55.3x) | 356 / 107 (3.3x) | 42531 / 1325 (32.1x) | 557 / 250 (2.2x) |
| 4096 | 3623 / 273 (13.3x) | 137 / 26.4 (5.2x) | 10982 / 762 (14.4x) | 250 / 125 (2.0x) | 4531 / 774 (5.8x) | 139 / 29.3 (4.7x) | 33192 / 620 (53.5x) | 330 / 70.3 (4.7x) | 44858 / 1349 (33.3x) | 538 / 191 (2.8x) |
<!-- bench:end compare-frax-g1-float -->

#### G1 (double)

<!-- bench:begin compare-frax-g1-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17505 / 3346 (5.2x) | 145039 / 142926 (1.0x) | 25133 / 7487 (3.4x) | 293374 / 269008 (1.1x) | 14726 / 3040 (4.8x) | 132548 / 153864 (0.9x) | 56743 / 7615 (7.5x) | 303242 / 291575 (1.0x) | 72088 / 13938 (5.2x) | 476863 / 536939 (0.9x) |
| 16 | 7252 / 617 (11.8x) | 9648 / 8251 (1.2x) | 13722 / 1598 (8.6x) | 19053 / 15056 (1.3x) | 10452 / 1038 (10.1x) | 8535 / 8725 (1.0x) | 26928 / 1406 (19.2x) | 20100 / 19584 (1.0x) | 37943 / 2915 (13.0x) | 37675 / 34504 (1.1x) |
| 32 | 7585 / 586 (12.9x) | 5155 / 4471 (1.2x) | 13188 / 1579 (8.4x) | 9836 / 7531 (1.3x) | 10242 / 797 (12.9x) | 4804 / 4763 (1.0x) | 25383 / 1306 (19.4x) | 11299 / 10627 (1.1x) | 36273 / 2870 (12.6x) | 19467 / 17353 (1.1x) |
| 64 | 6713 / 592 (11.3x) | 3027 / 2227 (1.4x) | 12192 / 1578 (7.7x) | 5469 / 3768 (1.5x) | 8158 / 923 (8.8x) | 2564 / 2389 (1.1x) | 25379 / 1268 (20.0x) | 6615 / 5331 (1.2x) | 34194 / 2786 (12.3x) | 11430 / 8711 (1.3x) |
| 128 | 6181 / 571 (10.8x) | 1809 / 1129 (1.6x) | 11018 / 1563 (7.1x) | 3169 / 1854 (1.7x) | 6674 / 1183 (5.6x) | 1727 / 1204 (1.4x) | 24237 / 1266 (19.1x) | 4281 / 2691 (1.6x) | 31775 / 2778 (11.4x) | 6688 / 4360 (1.5x) |
| 256 | 5050 / 557 (9.1x) | 1280 / 564 (2.3x) | 9556 / 1622 (5.9x) | 2131 / 1424 (1.5x) | 5186 / 1394 (3.7x) | 1111 / 605 (1.8x) | 21399 / 1345 (15.9x) | 3327 / 1346 (2.5x) | 30326 / 2890 (10.5x) | 4561 / 3126 (1.5x) |
| 1024 | 4588 / 582 (7.9x) | 895 / 172 (5.2x) | 9997 / 1558 (6.4x) | 1438 / 394 (3.7x) | 5477 / 1534 (3.6x) | 820 / 180 (4.6x) | 27411 / 1247 (22.0x) | 2069 / 418 (4.9x) | 40621 / 2754 (14.7x) | 3423 / 875 (3.9x) |
| 2048 | 5771 / 567 (10.2x) | 793 / 92.3 (8.6x) | 16930 / 1566 (10.8x) | 1406 / 235 (6.0x) | 7070 / 1733 (4.1x) | 792 / 96.2 (8.2x) | 32267 / 1255 (25.7x) | 2063 / 223 (9.3x) | 45590 / 2763 (16.5x) | 3404 / 478 (7.1x) |
| 4096 | 8633 / 565 (15.3x) | 751 / 61.0 (12.3x) | 18869 / 1564 (12.1x) | 1367 / 164 (8.3x) | 11995 / 1822 (6.6x) | 771 / 71.8 (10.7x) | 36579 / 1253 (29.2x) | 2050 / 145 (14.2x) | 51395 / 2754 (18.7x) | 3374 / 326 (10.4x) |
<!-- bench:end compare-frax-g1-double -->


### GRiD

GRiD's generated CUDA kernels (`register_robot` with `algorithm_list` restricted to the four
algorithms, floating base, Pinocchio output convention) against the Articulus CUDA batch,
for RNEA, ABA, CRBA and the mass-matrix inverse. GRiD validates single precision; its double
precision build is marked alpha upstream.

The two libraries trade places with the batch size. GRiD's generated kernels parallelize
inside each robot, so at small batches they are faster than Articulus, which runs one robot
per thread and leaves most of the GPU idle: up to 128 robots the cells are 0.2-0.7x for CRBA
and Minv, and 0.3-0.7x for RNEA and ABA in double precision. In single precision RNEA and ABA
are close from one robot (0.7-1.1x up to 128 robots) and Articulus is ahead from 256
(1.1-1.4x). From 1024 robots Articulus is ahead on RNEA, ABA and Minv (1.4-2.8x), and at 4096
by 3.1-4.2x for RNEA, 2.1-4.2x for ABA and 2.8-3.4x for Minv. CRBA is level from 1024
(0.9-1.1x). Articulus's
compute-only column shows how much of its end-to-end time is the download.

#### Go2 (float)

<!-- bench:begin compare-grid-go2-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37944 / 40516 (0.9x) | 30152 | 55170 / 58880 (0.9x) | 48462 | 24360 / 52997 (0.5x) | 42163 | 61470 / 121855 (0.5x) | 111001 |
| 16 | 2475 / 2724 (0.9x) | 2068 | 3528 / 3833 (0.9x) | 3148 | 1860 / 3826 (0.5x) | 2738 | 4717 / 8953 (0.5x) | 7930 |
| 32 | 1275 / 1404 (0.9x) | 1068 | 1789 / 1913 (0.9x) | 1573 | 1092 / 2082 (0.5x) | 1395 | 2774 / 6979 (0.4x) | 6271 |
| 64 | 681 / 716 (1.0x) | 535 | 940 / 957 (1.0x) | 772 | 713 / 1222 (0.6x) | 699 | 1778 / 3632 (0.5x) | 3105 |
| 128 | 410 / 379 (1.1x) | 277 | 537 / 492 (1.1x) | 388 | 599 / 799 (0.7x) | 355 | 1289 / 2040 (0.6x) | 1583 |
| 256 | 255 / 200 (1.3x) | 137 | 311 / 260 (1.2x) | 196 | 468 / 583 (0.8x) | 177 | 1089 / 1210 (0.9x) | 794 |
| 1024 | 190 / 67.6 (2.8x) | 35.6 | 238 / 169 (1.4x) | 137 | 351 / 374 (0.9x) | 44.5 | 886 / 572 (1.5x) | 244 |
| 2048 | 174 / 45.2 (3.9x) | 19.0 | 222 / 120 (1.8x) | 93.0 | 303 / 302 (1.0x) | 28.4 | 1220 / 426 (2.9x) | 151 |
| 4096 | 165 / 39.0 (4.2x) | 14.0 | 209 / 97.5 (2.1x) | 73.0 | 295 / 281 (1.1x) | 18.3 | 1063 / 380 (2.8x) | 116 |
<!-- bench:end compare-grid-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-grid-go2-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42979 / 92225 (0.5x) | 81448 | 114707 / 176245 (0.7x) | 172807 | 29148 / 101121 (0.3x) | 89919 | 85982 / 263666 (0.3x) | 252420 |
| 16 | 2852 / 5761 (0.5x) | 5037 | 7329 / 11021 (0.7x) | 10331 | 2435 / 7168 (0.3x) | 5785 | 6842 / 20076 (0.3x) | 18665 |
| 32 | 1495 / 3038 (0.5x) | 2681 | 3410 / 5531 (0.6x) | 5166 | 1468 / 4169 (0.4x) | 3079 | 3928 / 12413 (0.3x) | 11361 |
| 64 | 790 / 1545 (0.5x) | 1341 | 1759 / 2809 (0.6x) | 2596 | 1206 / 2437 (0.5x) | 1546 | 2718 / 6575 (0.4x) | 5659 |
| 128 | 494 / 800 (0.6x) | 675 | 1005 / 1426 (0.7x) | 1298 | 948 / 1577 (0.6x) | 779 | 2203 / 3698 (0.6x) | 2870 |
| 256 | 361 / 424 (0.9x) | 339 | 927 / 738 (1.3x) | 652 | 827 / 1149 (0.7x) | 390 | 2050 / 2248 (0.9x) | 1466 |
| 1024 | 284 / 140 (2.0x) | 86.0 | 712 / 311 (2.3x) | 258 | 621 / 677 (0.9x) | 111 | 2173 / 997 (2.2x) | 446 |
| 2048 | 270 / 101 (2.7x) | 52.6 | 664 / 199 (3.3x) | 150 | 605 / 585 (1.0x) | 61.0 | 2201 / 789 (2.8x) | 267 |
| 4096 | 261 / 82.4 (3.2x) | 37.0 | 638 / 150 (4.2x) | 104 | 580 / 535 (1.1x) | 45.1 | 2154 / 674 (3.2x) | 188 |
<!-- bench:end compare-grid-go2-double -->

#### G1 (float)

<!-- bench:begin compare-grid-g1-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50300 / 69710 (0.7x) | 59182 | 88346 / 93203 (0.9x) | 91541 | 34475 / 95599 (0.4x) | 84172 | 77243 / 249740 (0.3x) | 238112 |
| 16 | 3163 / 4288 (0.7x) | 3611 | 5679 / 5939 (1.0x) | 5246 | 2938 / 7039 (0.4x) | 5433 | 6874 / 22143 (0.3x) | 20513 |
| 32 | 1631 / 2305 (0.7x) | 1947 | 2882 / 2986 (1.0x) | 2591 | 1873 / 4079 (0.5x) | 2806 | 4627 / 15762 (0.3x) | 14486 |
| 64 | 899 / 1190 (0.8x) | 992 | 1512 / 1502 (1.0x) | 1300 | 1366 / 2518 (0.5x) | 1423 | 3266 / 8355 (0.4x) | 7252 |
| 128 | 527 / 630 (0.8x) | 511 | 809 / 776 (1.0x) | 656 | 1163 / 1788 (0.7x) | 722 | 2950 / 4744 (0.6x) | 3694 |
| 256 | 382 / 333 (1.1x) | 256 | 549 / 397 (1.4x) | 320 | 1021 / 1334 (0.8x) | 364 | 2682 / 2910 (0.9x) | 1947 |
| 1024 | 298 / 109 (2.7x) | 64.0 | 454 / 300 (1.5x) | 254 | 756 / 816 (0.9x) | 112 | 2177 / 1337 (1.6x) | 619 |
| 2048 | 280 / 84.2 (3.3x) | 44.3 | 419 / 206 (2.0x) | 166 | 700 / 710 (1.0x) | 60.0 | 2353 / 1017 (2.3x) | 362 |
| 4096 | 266 / 66.3 (4.0x) | 29.0 | 402 / 169 (2.4x) | 132 | 683 / 665 (1.0x) | 39.2 | 2975 / 877 (3.4x) | 251 |
<!-- bench:end compare-grid-g1-float -->

#### G1 (double)

<!-- bench:begin compare-grid-g1-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55490 / 160822 (0.3x) | 154256 | 188815 / 318318 (0.6x) | 305798 | 39812 / 192925 (0.2x) | 180351 | 110090 / 530497 (0.2x) | 517680 |
| 16 | 3716 / 9644 (0.4x) | 8929 | 12192 / 18142 (0.7x) | 17398 | 3972 / 14220 (0.3x) | 11668 | 9902 / 44150 (0.2x) | 41568 |
| 32 | 1867 / 5245 (0.4x) | 4845 | 5539 / 9119 (0.6x) | 8709 | 2705 / 8482 (0.3x) | 6256 | 6849 / 26060 (0.3x) | 23830 |
| 64 | 1059 / 2651 (0.4x) | 2417 | 2908 / 4622 (0.6x) | 4378 | 2320 / 5169 (0.4x) | 3146 | 5407 / 13962 (0.4x) | 11927 |
| 128 | 703 / 1373 (0.5x) | 1218 | 1690 / 2306 (0.7x) | 2149 | 2015 / 3519 (0.6x) | 1579 | 4683 / 8152 (0.6x) | 6221 |
| 256 | 521 / 723 (0.7x) | 611 | 1162 / 1742 (0.7x) | 1629 | 1613 / 2328 (0.7x) | 797 | 4190 / 4964 (0.8x) | 3387 |
| 1024 | 443 / 266 (1.7x) | 186 | 1078 / 524 (2.1x) | 444 | 1396 / 1543 (0.9x) | 233 | 4463 / 2299 (1.9x) | 1002 |
| 2048 | 431 / 174 (2.5x) | 100.0 | 994 / 336 (3.0x) | 261 | 1366 / 1376 (1.0x) | 125 | 4757 / 1829 (2.6x) | 581 |
| 4096 | 424 / 137 (3.1x) | 65.3 | 951 / 253 (3.8x) | 180 | 1335 / 1321 (1.0x) | 92.5 | 5350 / 1631 (3.3x) | 403 |
<!-- bench:end compare-grid-g1-double -->


### GRiD backward pass

GRiD-torch's autograd backward pass (which forms the dense per-robot Jacobian and contracts
it with the cotangent) against Articulus's matrix-free `aba_vjp`/`rnea_vjp` on the CUDA batch
and the SIMD batch, with an all-ones cotangent. The GRiD time replays only the backward
kernels (the forward graph is built once, untimed).

Articulus's matrix-free products are ahead at every batch size: 1.2-10x for ABA and
1.8-9.7x for RNEA, end-to-end against GRiD-torch's backward call (the narrowest gaps are on
Talos in double precision up to 256 robots). The single-threaded SIMD column is given for
scale: it beats both GPU paths up to 64 robots, and for RNEA (and in double precision on G1
and Talos, for ABA too) up to 256.

#### Go2 (float)

<!-- bench:begin compare-grid-backward-go2-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1025875 / 130588 (7.9x) | 103113 | 10351 | 892395 / 92464 (9.7x) | 65285 | 5794 |
| 16 | 65710 / 8723 (7.5x) | 6958 | 1138 | 57275 / 6303 (9.1x) | 4587 | 569 |
| 64 | 16426 / 2258 (7.3x) | 1743 | 961 | 14435 / 1817 (7.9x) | 1296 | 435 |
| 256 | 4152 / 625 (6.6x) | 436 | 919 | 3667 / 523 (7.0x) | 335 | 385 |
| 1024 | 1049 / 362 (2.9x) | 253 | 915 | 920 / 192 (4.8x) | 83.8 | 395 |
| 4096 | 549 / 202 (2.7x) | 114 | 899 | 301 / 127 (2.4x) | 38.6 | 392 |
<!-- bench:end compare-grid-backward-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-grid-backward-go2-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 997801 / 404654 (2.5x) | 377829 | 10457 | 871003 / 207527 (4.2x) | 180811 | 5797 |
| 16 | 63882 / 25832 (2.5x) | 24039 | 2011 | 56442 / 13633 (4.1x) | 11887 | 936 |
| 64 | 16107 / 6735 (2.4x) | 6140 | 1842 | 14123 / 3805 (3.7x) | 3226 | 804 |
| 256 | 4084 / 1812 (2.3x) | 1540 | 1869 | 3548 / 1086 (3.3x) | 818 | 792 |
| 1024 | 1792 / 754 (2.4x) | 563 | 1852 | 1238 / 427 (2.9x) | 237 | 814 |
| 4096 | 1485 / 384 (3.9x) | 214 | 1875 | 1014 / 258 (3.9x) | 88.3 | 820 |
<!-- bench:end compare-grid-backward-go2-double -->

#### G1 (float)

<!-- bench:begin compare-grid-backward-g1-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1054044 / 192323 (5.5x) | 164966 | 16129 | 940169 / 137607 (6.8x) | 110734 | 8348 |
| 16 | 67151 / 13246 (5.1x) | 11373 | 1814 | 59605 / 9634 (6.2x) | 7889 | 885 |
| 64 | 16961 / 3383 (5.0x) | 2841 | 1682 | 15252 / 3008 (5.1x) | 2460 | 766 |
| 256 | 4320 / 953 (4.5x) | 712 | 1684 | 3732 / 879 (4.2x) | 640 | 724 |
| 1024 | 2179 / 631 (3.5x) | 472 | 1610 | 1332 / 371 (3.6x) | 211 | 723 |
| 4096 | 1963 / 349 (5.6x) | 211 | 1597 | 959 / 221 (4.3x) | 78.4 | 711 |
<!-- bench:end compare-grid-backward-g1-float -->

#### G1 (double)

<!-- bench:begin compare-grid-backward-g1-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1015518 / 660568 (1.5x) | 632565 | 15752 | 891582 / 344114 (2.6x) | 317348 | 8094 |
| 16 | 65462 / 42527 (1.5x) | 40621 | 3382 | 58256 / 23390 (2.5x) | 21527 | 1574 |
| 64 | 16589 / 10997 (1.5x) | 10295 | 3167 | 14414 / 6517 (2.2x) | 5830 | 1386 |
| 256 | 5479 / 3958 (1.4x) | 3581 | 3178 | 3708 / 1843 (2.0x) | 1470 | 1384 |
| 1024 | 4288 / 1299 (3.3x) | 1005 | 3200 | 2629 / 753 (3.5x) | 461 | 1449 |
| 4096 | 3972 / 637 (6.2x) | 365 | 3192 | 2312 / 427 (5.4x) | 157 | 1419 |
<!-- bench:end compare-grid-backward-g1-double -->

#### Talos, reduced (float)

<!-- bench:begin compare-grid-backward-talos_reduced-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1069661 / 229318 (4.7x) | 202033 | 19526 | 944258 / 165437 (5.7x) | 138263 | 10349 |
| 16 | 68421 / 15746 (4.3x) | 13942 | 2256 | 60197 / 12201 (4.9x) | 10434 | 1080 |
| 64 | 17241 / 4102 (4.2x) | 3510 | 2119 | 15201 / 3841 (4.0x) | 3255 | 953 |
| 256 | 5316 / 1175 (4.5x) | 889 | 2073 | 3899 / 1106 (3.5x) | 834 | 931 |
| 1024 | 4100 / 802 (5.1x) | 612 | 2045 | 2453 / 482 (5.1x) | 288 | 930 |
| 4096 | 3756 / 446 (8.4x) | 271 | 2074 | 2207 / 272 (8.1x) | 101 | 925 |
<!-- bench:end compare-grid-backward-talos_reduced-float -->

#### Talos, reduced (double)

<!-- bench:begin compare-grid-backward-talos_reduced-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1044119 / 820321 (1.3x) | 791888 | 18959 | 912144 / 430042 (2.1x) | 403107 | 9622 |
| 16 | 66719 / 53025 (1.3x) | 50966 | 4345 | 58776 / 29764 (2.0x) | 27746 | 1950 |
| 64 | 16681 / 13671 (1.2x) | 12901 | 4069 | 14862 / 8175 (1.8x) | 7424 | 1795 |
| 256 | 8801 / 5031 (1.7x) | 4592 | 4125 | 5123 / 2311 (2.2x) | 1876 | 1854 |
| 1024 | 7990 / 1637 (4.9x) | 1284 | 4053 | 3986 / 953 (4.2x) | 597 | 1807 |
| 4096 | 7783 / 779 (10.0x) | 461 | 4021 | 3676 / 512 (7.2x) | 199 | 1804 |
<!-- bench:end compare-grid-backward-talos_reduced-double -->


### Python overhead

`python_overhead.py` against the C++ executables, for the same model, batch size and
precision: one robot through `articulus.rnea`/`articulus.aba` against the scalar `CPU` row,
the SIMD batch against the `SIMD` row, `articulus.torch` (forward only) against the `SIMD`
row, and the Python CUDA batch against the `CUDA` compute row. `articulus.torch` with the
backward pass has no C++ counterpart.

Crossing the binding costs about 0.8-1.0 µs per scalar call, 34-174 ns per robot for a SIMD
batch at 32 robots, and at most about 100 ns at 4096, where it is often below the run-to-run noise.
`articulus.torch` adds about 0.7-0.8 µs per robot at 32 robots, nearly all of it a fixed cost per call
(about 2 µs per robot for forward plus backward, which an empty `torch.autograd.Function` costs by itself).
At 4096 robots it is within noise of C++ on one core (-5% to +5%), because it reads `(batch, dims)` tensors
in place through `simd::robot_major`.
The Python CUDA rows match C++ to within about 1%, because they launch the same kernels, so
the small negative values in the table are noise.

ABA followed by its VJP on 8 workers at 2,048 robots, in nanoseconds per robot, with `threads=8` from Python and
`torch.set_num_threads(1)`, so that the columns differ only in the layer they go through:

| Model, precision | C++ | Python batch | `articulus.torch` |
| --- | ---: | ---: | ---: |
| G1, `double` | 662 | 713 | 806 |
| Talos, `double` | 1,223 | 1,252 | 1,399 |
| G1, `float` | 334 | 367 | 434 |
| Talos, `float` | 633 | 648 | 726 |

Both sides run in the same 3 rounds, pinned to one core, and each keeps its fastest. The GPU is kept
busy for 0.5 s before each CUDA measurement: from idle it takes about 0.2 s to reach its full clocks,
and a measurement that starts earlier reads over 10% slow, on either side. This table used
`--warmup 20 --iterations 200 --rounds 3 --cpu 3`.

<!-- bench:begin compare-python-overhead -->
| Model | Precision | Algorithm | Python call | Robots | Python ns/robot | C++ ns/robot | Python - C++ |
|---|---|---|---|---:|---:|---:|---:|
| g1 | double | ABA | `python-batch` | 32 | 1576 | 1481 | 95.8 |
| g1 | double | ABA | `python-batch` | 4096 | 1546 | 1498 | 47.9 |
| g1 | double | RNEA | `python-batch` | 32 | 582 | 544 | 37.5 |
| g1 | double | RNEA | `python-batch` | 4096 | 554 | 567 | -12.6 |
| g1 | double | ABA | `python-cuda` | 32 | 7465 | 7466 | -1.4 |
| g1 | double | ABA | `python-cuda` | 4096 | 163 | 163 | 0.3 |
| g1 | double | RNEA | `python-cuda` | 32 | 4438 | 4439 | -1.1 |
| g1 | double | RNEA | `python-cuda` | 4096 | 60.3 | 60.1 | 0.2 |
| g1 | double | ABA | `python-scalar` | 1 | 3708 | 2895 | 813 |
| g1 | double | RNEA | `python-scalar` | 1 | 1886 | 1081 | 804 |
| g1 | double | ABA | `python-torch` | 32 | 2233 | 1481 | 752 |
| g1 | double | ABA | `python-torch` | 4096 | 1522 | 1498 | 23.5 |
| g1 | double | RNEA | `python-torch` | 32 | 1238 | 544 | 694 |
| g1 | double | RNEA | `python-torch` | 4096 | 561 | 567 | -5.9 |
| g1 | double | ABA | `python-torch+grad` | 32 | 7839 | - | - |
| g1 | double | ABA | `python-torch+grad` | 4096 | 4261 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 32 | 5276 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 4096 | 1806 | - | - |
| go2 | double | ABA | `python-batch` | 32 | 946 | 782 | 164 |
| go2 | double | ABA | `python-batch` | 4096 | 805 | 783 | 21.4 |
| go2 | double | RNEA | `python-batch` | 32 | 314 | 279 | 34.6 |
| go2 | double | RNEA | `python-batch` | 4096 | 301 | 289 | 11.2 |
| go2 | double | ABA | `python-cuda` | 32 | 4029 | 4028 | 0.7 |
| go2 | double | ABA | `python-cuda` | 4096 | 88.2 | 88.0 | 0.3 |
| go2 | double | RNEA | `python-cuda` | 32 | 2356 | 2357 | -1.6 |
| go2 | double | RNEA | `python-cuda` | 4096 | 32.3 | 32.4 | -0.1 |
| go2 | double | ABA | `python-scalar` | 1 | 2272 | 1492 | 780 |
| go2 | double | RNEA | `python-scalar` | 1 | 1352 | 584 | 768 |
| go2 | double | ABA | `python-torch` | 32 | 1468 | 782 | 687 |
| go2 | double | ABA | `python-torch` | 4096 | 825 | 783 | 42.2 |
| go2 | double | RNEA | `python-torch` | 32 | 953 | 279 | 674 |
| go2 | double | RNEA | `python-torch` | 4096 | 304 | 289 | 14.8 |
| go2 | double | ABA | `python-torch+grad` | 32 | 5728 | - | - |
| go2 | double | ABA | `python-torch+grad` | 4096 | 2304 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 32 | 4363 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 4096 | 988 | - | - |
| talos | double | ABA | `python-batch` | 32 | 3031 | 2857 | 174 |
| talos | double | ABA | `python-batch` | 4096 | 2987 | 2883 | 104 |
| talos | double | RNEA | `python-batch` | 32 | 1094 | 1060 | 33.8 |
| talos | double | RNEA | `python-batch` | 4096 | 1076 | 1115 | -39.3 |
| talos | double | ABA | `python-cuda` | 32 | 13950 | 13935 | 14.9 |
| talos | double | ABA | `python-cuda` | 4096 | 310 | 307 | 2.5 |
| talos | double | RNEA | `python-cuda` | 32 | 8481 | 8485 | -4.4 |
| talos | double | RNEA | `python-cuda` | 4096 | 113 | 113 | 0.3 |
| talos | double | ABA | `python-scalar` | 1 | 6560 | 5561 | 999 |
| talos | double | RNEA | `python-scalar` | 1 | 2754 | 1971 | 784 |
| talos | double | ABA | `python-torch` | 32 | 3661 | 2857 | 804 |
| talos | double | ABA | `python-torch` | 4096 | 2927 | 2883 | 44.3 |
| talos | double | RNEA | `python-torch` | 32 | 1746 | 1060 | 686 |
| talos | double | RNEA | `python-torch` | 4096 | 1060 | 1115 | -54.9 |
| talos | double | ABA | `python-torch+grad` | 32 | 11701 | - | - |
| talos | double | ABA | `python-torch+grad` | 4096 | 8271 | - | - |
| talos | double | RNEA | `python-torch+grad` | 32 | 6801 | - | - |
| talos | double | RNEA | `python-torch+grad` | 4096 | 3483 | - | - |
<!-- bench:end compare-python-overhead -->

### Whole problems

The tables above time one call. These time whole problems as a user of each library would
write them, on each library's own fastest path, with the same math everywhere: the same
integrator, controller, gains, horizon, targets, solver and seeds, and outputs checked between
the libraries (`problem_benchmark.py --check`; every library agrees with Articulus to 1e-3
relative in float and 1e-8 in double for one-shot problems, 1e-2 and 1e-6 for BPTT and IK). Each
cell is the whole batch's wall time, in milliseconds, from host inputs to synchronized results,
the mean of a 2 s run after one untimed warm-up; the fastest of each row is bold.

| Problem | What one cell does |
|---|---|
| `sim` | 100 steps of 1 ms: PD control, semi-implicit Euler, the floating base integrated on SE(3) |
| `sim_dr` | the same with per-robot masses and inertias (each scaled by 0.8-1.2, domain randomization) |
| `trajopt_fd` | one trajectory-optimization iteration on forward dynamics: `a`, `da/dq`, `da/dv`, `da/dtau` at every knot (batch = knots) |
| `trajopt_id` | the same on inverse dynamics: `tau`, `dtau/dq`, `dtau/dv`, `dtau/da` (= `M`) |
| `bptt` | backpropagation through time: 10 gradient steps on an open-loop torque sequence over a 50-step rollout |
| `ik` | differentiable IK on G1's hands and feet: 20 unrolled damped-least-squares iterations, then the gradient of a loss on the result with respect to the targets |

How each library runs them:

- **Articulus CPU**: the SIMD batch (`articulus.batch`, one thread) for every problem. `sim`,
  `sim_dr` and the trajopt problems call it directly; `bptt` and `ik` run their loops in NumPy,
  with the backward passes written out from the batch's VJPs (`aba_vjp`,
  `frame_kinematics_vjp`, `frame_jacobian_vjp`) and `articulus.manifold`'s SE(3) ones
  (`problems/native_impl.py`).
- **Articulus torch CPU**: `bptt` and `ik` on `articulus.torch` on the CPU (one PyTorch
  thread), differentiated by autograd, so they pay PyTorch's per-op dispatch.
- **Articulus CUDA**: the trajopt problems are one native batched call per derivative; the
  others run `articulus.torch` on CUDA tensors, replayed as a CUDA graph (`at.cuda_graph`, see
  docs/python.md, "CUDA graphs"), with the same code run eagerly beside it ("Articulus CUDA
  eager").
- **GRiD** (0.7.0, `30ccdacf`, CUDA only, its torch handle, float and double, launch
  configurations autotuned for this GPU): eager only, since its ops copy between the host and
  the device inside every call, which no CUDA graph can capture. One inertia table per handle,
  so no `sim_dr`. Its end-effector Jacobian kernel is not differentiable, so `ik`'s backward pass
  goes through its end-effector Hessian (a custom autograd function).
- **frax** (0.2.0, JAX 0.12.0.1): `jax.jit` of the whole cell (`lax.scan` loops), its
  derivatives by `jax.jacfwd`/`jax.grad`, CPU on one thread. Per-robot inertias go through a
  shallow copy of its `Robot` with traced arrays, not a public API. JAX may use 95% of the device
  (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`); with its default 75% cap, a 3.9 GiB scratch buffer
  found no room in its growing pool while almost nothing was in use. OOM marks the batch from
  which it still ran out of device memory.
- **Bard** (0.4.3, PyTorch, CPU and CUDA): `sim` and `ik` only. Its ABA and RNEA are not
  differentiable with respect to `q` (no trajopt or BPTT), and it has one inertia table per model
  (no `sim_dr`). Eager only, like GRiD: its TorchScript copies between the host and the device
  inside every call. Its kinematics return views of buffers that the next call overwrites, so
  `ik` clones them; and its "world" Jacobian of a floating base is not world-aligned, so `ik`
  uses the local one, rotated.

Snapshot: GRiD, frax and Bard 2026-11-09, Articulus 2026-11-13, the machine of the main report,
PyTorch 2.14.1 (CUDA 13.4), single runs.
Regenerate with `make_tables.py --compare DIR --doc docs/benchmarks.md` on a directory of
`problem_benchmark.py --out` results.

What the tables show:

- **CPU.** Articulus's SIMD batch is the fastest of all libraries at small batches in every
  problem but one cell (Go2 `sim` in double at one robot: 1.9 ms against 1.3 for frax on the CPU).
  For one G1 in float, `sim` takes 1.6 ms against 17 ms for frax on the GPU, a trajopt knot
  0.04 ms, `bptt` 24 ms against frax's 61 on the CPU and 332 on the GPU, and `ik` 5.4 ms against
  10.2 and 22.3. It stays the fastest up to 64-256 robots in the rollouts, trajopt and `bptt`; in
  `ik` the GPU takes over from 16 robots in float and 32 in double. frax on the CPU falls behind
  as the batch grows: 5-70 times slower in `sim` and `sim_dr` and 47-250 times in trajopt from
  16 robots, 8-31 times in `bptt` and 12-28 times in `ik` from 256.
- **`articulus.torch` on the CPU** costs 7-9 times the native loop at one robot in `bptt` and
  `ik` (G1 `bptt` in float: 177 ms against 24): about 300 µs of per-op dispatch and autograd
  bookkeeping per `bptt` step, where the whole native step takes about 50 µs. The gap closes as
  the batch grows (about 1.25 times in `bptt` at 4096), and in `ik` from a few hundred robots the
  torch path is up to 1.4 times faster than the native one, whose batched NumPy linear algebra
  (the solves, and products of transposed copies) costs more than PyTorch's.
- **Trajopt on CUDA.** GRiD is fastest up to about a thousand knots, Articulus from 2048 except
  on Go2 in float (G1 `trajopt_fd` float at 4096: 13.8 ms against GRiD's 16.3 and frax's 116).
  At one knot Articulus is 1.3-3.9 times faster than frax, except in G1 `trajopt_fd` in double
  (2.2 ms against 1.8); from a few hundred, frax's dense `jacfwd` derivatives are 4-17 times
  slower than both, and they run out of memory first.
- **Rollouts on CUDA.** Graphed Articulus leads the CUDA columns of `sim` and `sim_dr` at every
  batch size in both precisions (G1 `sim` in float: 11 ms at one robot against frax's 17, and
  58 ms at 4096 against 117), and of `bptt` everywhere except G1 in double up to 32 robots and Go2
  in double at 16, where frax, which compiles each whole cell into one XLA program, is up to 7%
  faster. In `ik`, graphed Articulus leads the CUDA columns at every batch size in both precisions
  (39 ms at 1024 in float against frax's 106); frax runs out of memory from 2048. Without a
  graph, Articulus's rollouts are dispatch-bound, flat at about 28-33 ms (`sim`, up to 128 robots
  in double and 1024 in float) or 80-87 ms (`ik`, up to 1024). GRiD pays the same dispatch and
  cannot be graphed.
- **Bard** is the slowest library on the GPU at every batch size, and slower than Articulus on
  the CPU everywhere. On CUDA its time is flat from one robot to 4096, about 10-15 ms per `sim`
  step and 1.0-1.3 s per `ik` solve, so it is dispatch-bound throughout; on the CPU it costs
  3-4.5 ms per `sim` step at one robot. Its CPU `ik` is faster than frax's from 128 robots in float
  and 64 in double (5.4 s against 42 s at 4096 in float), and it runs `ik` at 2048 and 4096
  robots on the GPU, where frax runs out of memory (1.1 s at 4096; Articulus 122 ms, GRiD
  285 ms).
- **What is left at small batches** is the CUDA kernels' latency in double precision: Articulus
  runs one thread per robot, so a single G1's ABA takes about 93 µs in float, level with GRiD's
  block per robot (88 µs), but 318 µs in double against GRiD's 189 ("GRiD" above).

#### Forward simulation (`sim`)

##### G1 (float)

<!-- bench:begin problems-sim-g1-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.56** | 2.03 | 439 | 11.2 | 30.9 | 85.6 | 16.7 | 1421 |
| 16 | **2.58** | 23.5 | 557 | 10.4 | 31.8 | 87.8 | 17.2 | 1471 |
| 32 | **4.15** | 49.1 | 643 | 10.4 | 31.9 | 88.2 | 18.8 | 1485 |
| 64 | **7.47** | 201 | 787 | 10.4 | 32 | 88.8 | 20.6 | 1483 |
| 128 | 13.6 | 433 | 1088 | **10.5** | 32.2 | 89.7 | 21 | 1488 |
| 256 | 26.4 | 1737 | 1701 | **10.4** | 32.2 | 95.6 | 23.3 | 1490 |
| 1024 | 103 | 2073 | 5891 | **28.4** | 32.3 | 119 | 37.7 | 1499 |
| 2048 | 207 | 2819 | 11913 | **36.6** | 38.8 | 152 | 65.1 | 1499 |
| 4096 | 413 | 5292 | 24711 | **57.7** | 59.9 | 217 | 117 | 1498 |
<!-- bench:end problems-sim-g1-float -->

##### G1 (double)

<!-- bench:begin problems-sim-g1-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.47** | 2.22 | 445 | 30.6 | 33.2 | 88.2 | 31.6 | 1438 |
| 16 | **4.12** | 29.4 | 571 | 30.6 | 32.7 | 88.8 | 33 | 1468 |
| 32 | **7.25** | 58.9 | 659 | 30.7 | 32.7 | 91.9 | 35.7 | 1474 |
| 64 | **13.5** | 110 | 822 | 31 | 33 | 92.9 | 37.9 | 1475 |
| 128 | **26.6** | 199 | 1157 | 30.9 | 33 | 92.9 | 46.2 | 1480 |
| 256 | 52 | 343 | 1950 | **47.8** | 49.1 | 103 | 60.9 | 1488 |
| 1024 | 203 | 1786 | 7159 | **51.1** | 53.3 | 163 | 189 | 1485 |
| 2048 | 409 | 3860 | 14504 | **59.6** | 62 | 244 | 354 | 1495 |
| 4096 | 814 | 8909 | 29714 | **81.5** | 84.1 | 399 | 705 | 1546 |
<!-- bench:end problems-sim-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-sim-go2-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.28** | 1.35 | 306 | 7.9 | 31.1 | 86.6 | 12.7 | 964 |
| 16 | **2.03** | 12 | 382 | 7.15 | 32.2 | 88.5 | 12.5 | 998 |
| 32 | **2.96** | 25.3 | 433 | 7.16 | 32.2 | 88.2 | 13 | 1002 |
| 64 | **4.79** | 50.6 | 534 | 7.22 | 32.2 | 89 | 14.4 | 1010 |
| 128 | 8.52 | 91.1 | 728 | **7.25** | 32.3 | 89.1 | 16 | 1004 |
| 256 | 15.9 | 175 | 1119 | **7.41** | 32.3 | 90 | 17.2 | 1006 |
| 1024 | 61 | 2176 | 3943 | **16.8** | 32.2 | 97.3 | 24.9 | 1016 |
| 2048 | 121 | 3093 | 8017 | **21.5** | 32.3 | 106 | 37.6 | 1009 |
| 4096 | 236 | 2449 | 16841 | **33.1** | 35.2 | 124 | 67.9 | 1011 |
<!-- bench:end problems-sim-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-sim-go2-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.9 | **1.34** | 306 | 19.6 | 28.4 | 86.9 | 26.2 | 1000 |
| 16 | **2.84** | 15.2 | 392 | 19.6 | 29.4 | 89.4 | 20.4 | 1010 |
| 32 | **4.66** | 28.5 | 448 | 19.7 | 29.3 | 89.7 | 21.2 | 1012 |
| 64 | **8.18** | 59.5 | 559 | 20 | 29.5 | 89.9 | 23.3 | 997 |
| 128 | **15.4** | 110 | 775 | 20.5 | 29.7 | 91.1 | 29.2 | 997 |
| 256 | 30 | 197 | 1257 | **22.3** | 29.5 | 96.7 | 37.8 | 1002 |
| 1024 | 120 | 1209 | 4758 | **31.9** | 34.3 | 125 | 103 | 1007 |
| 2048 | 239 | 1605 | 9698 | **36.7** | 39 | 164 | 192 | 1013 |
| 4096 | 475 | 4228 | 20491 | **49.4** | 51.6 | 239 | 366 | 1026 |
<!-- bench:end problems-sim-go2-double -->

#### Domain randomization (`sim_dr`)

##### G1 (float)

<!-- bench:begin problems-sim-dr-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.62** | 2.15 | 10.9 | 31.5 | 16.2 |
| 16 | **2.6** | 23 | 10.2 | 32.4 | 17.1 |
| 32 | **4.25** | 45.7 | 10.1 | 32.6 | 17.5 |
| 64 | **7.33** | 91.9 | 10.2 | 32.5 | 18.7 |
| 128 | 13.7 | 699 | **10.2** | 32.5 | 20 |
| 256 | 26.9 | 1634 | **10.3** | 32.4 | 21.4 |
| 1024 | 102 | 2295 | **28** | 32.7 | 35.3 |
| 2048 | 201 | 2945 | **36.6** | 38.6 | 63.7 |
| 4096 | 410 | 5350 | **58.6** | 60.7 | 114 |
<!-- bench:end problems-sim-dr-g1-float -->

##### G1 (double)

<!-- bench:begin problems-sim-dr-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **2.12** | 2.37 | 31.3 | 32.7 | 31.6 |
| 16 | **4.48** | 29.3 | 31.1 | 33.2 | 33.3 |
| 32 | **7.17** | 57.9 | 31.2 | 33.3 | 35 |
| 64 | **13.4** | 108 | 31.5 | 33.6 | 38.5 |
| 128 | **26.2** | 197 | 31.5 | 33.6 | 46.3 |
| 256 | 51.2 | 1941 | **47.9** | 50.4 | 62.1 |
| 1024 | 202 | 2501 | **50.9** | 53.4 | 196 |
| 2048 | 400 | 3856 | **60.5** | 62.7 | 367 |
| 4096 | 802 | 8863 | **81.9** | 84.3 | 732 |
<!-- bench:end problems-sim-dr-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-sim-dr-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.28** | 1.42 | 7.43 | 31.5 | 11.9 |
| 16 | **1.97** | 11.8 | 6.97 | 32.3 | 11.9 |
| 32 | **2.87** | 23.8 | 6.98 | 32.3 | 12.4 |
| 64 | **4.65** | 49.1 | 7.06 | 32.4 | 12.8 |
| 128 | 8.47 | 90 | **7.12** | 32.4 | 14.3 |
| 256 | 15.6 | 1060 | **7.26** | 32.5 | 15.4 |
| 1024 | 58.8 | 2456 | **16.7** | 32.6 | 22.9 |
| 2048 | 117 | 2818 | **21.4** | 32.6 | 36.4 |
| 4096 | 236 | 3368 | **33.6** | 35.7 | 65.1 |
<!-- bench:end problems-sim-dr-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-sim-dr-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.26** | 1.44 | 19.9 | 28.7 | 25.6 |
| 16 | **2.82** | 14.7 | 19.9 | 29.9 | 20.4 |
| 32 | **4.58** | 28.6 | 20 | 29.8 | 21.2 |
| 64 | **8.33** | 58.6 | 20.2 | 29.9 | 23.4 |
| 128 | **15.1** | 108 | 20.8 | 29.9 | 29.6 |
| 256 | 29.4 | 191 | **22.6** | 29.8 | 39.3 |
| 1024 | 117 | 2013 | **31.9** | 34.1 | 107 |
| 2048 | 233 | 1701 | **37.3** | 39.4 | 200 |
| 4096 | 467 | 4229 | **49.7** | 51.9 | 383 |
<!-- bench:end problems-sim-dr-go2-double -->

#### Forward-dynamics trajopt (`trajopt_fd`)

##### G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0373** | 1.88 | 0.919 | 0.376 | 1.24 |
| 16 | **0.0998** | 14.3 | 1.3 | 0.409 | 1.98 |
| 32 | **0.176** | 39.1 | 1.71 | 0.448 | 2.41 |
| 64 | **0.353** | 82.4 | 1.8 | 0.547 | 3.13 |
| 128 | **0.68** | 165 | 2.05 | 0.766 | 5.09 |
| 256 | **1.33** | 331 | 2.51 | 1.35 | 9.19 |
| 1024 | 6.11 | 1351 | 4.55 | **4.48** | 33 |
| 2048 | 12 | 2557 | **7.86** | 8.18 | 59.5 |
| 4096 | 28.3 | 5038 | **13.8** | 16.3 | 116 |
<!-- bench:end problems-trajopt-fd-g1-float -->

##### G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.036** | 1.95 | 2.19 | 0.55 | 1.8 |
| 16 | **0.179** | 31.1 | 2.73 | 0.631 | 3.67 |
| 32 | **0.327** | 66.5 | 3.32 | 0.724 | 6.39 |
| 64 | **0.67** | 135 | 3.56 | 0.914 | 14 |
| 128 | **1.33** | 273 | 4.08 | 1.43 | 20.6 |
| 256 | 2.74 | 545 | 4.71 | **2.45** | 35.8 |
| 1024 | 11.2 | 2223 | 9.64 | **8.52** | 119 |
| 2048 | 25.1 | 4444 | **15** | 16.9 | 232 |
| 4096 | 56.6 | 8797 | **26.8** | 33.1 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0211** | 1.09 | 0.421 | 0.371 | 1.05 |
| 16 | **0.0404** | 5.8 | 0.571 | 0.414 | 1.28 |
| 32 | **0.0786** | 10.6 | 0.726 | 0.399 | 1.45 |
| 64 | **0.158** | 22.8 | 0.767 | 0.413 | 1.78 |
| 128 | **0.307** | 58.2 | 0.861 | 0.479 | 2.59 |
| 256 | 0.644 | 118 | 1.03 | **0.593** | 3.95 |
| 1024 | 2.62 | 475 | 2.01 | **1.61** | 15.4 |
| 2048 | 5.16 | 952 | 3.04 | **2.69** | 26.1 |
| 4096 | 10.4 | 1867 | 5.48 | **5.15** | 46.3 |
<!-- bench:end problems-trajopt-fd-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0185** | 1.06 | 1.04 | 0.36 | 1.44 |
| 16 | **0.0741** | 6.07 | 1.19 | 0.391 | 2.26 |
| 32 | **0.164** | 14.7 | 1.41 | 0.421 | 3 |
| 64 | **0.299** | 49.1 | 1.5 | 0.495 | 5.08 |
| 128 | **0.612** | 97.1 | 1.68 | 0.678 | 7.22 |
| 256 | 1.23 | 196 | 2.04 | **1.23** | 16.6 |
| 1024 | 4.88 | 800 | 3.69 | **3.58** | 49.6 |
| 2048 | 9.74 | 1601 | **5.84** | 7.18 | 93.5 |
| 4096 | 22 | 3232 | **10.5** | 12.8 | 177 |
<!-- bench:end problems-trajopt-fd-go2-double -->

#### Inverse-dynamics trajopt (`trajopt_id`)

##### G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0279** | 1.21 | 0.431 | 0.357 | 1.19 |
| 16 | **0.0658** | 5.88 | 0.654 | 0.414 | 1.43 |
| 32 | **0.13** | 11.6 | 0.793 | 0.455 | 1.74 |
| 64 | **0.26** | 30.8 | 0.91 | 0.53 | 2.48 |
| 128 | **0.532** | 59 | 1.1 | 0.692 | 3.81 |
| 256 | **1.05** | 125 | 1.52 | 1.16 | 5.75 |
| 1024 | 4.7 | 556 | **3.33** | 3.38 | 21.2 |
| 2048 | 9.72 | 1080 | **5.68** | 6.1 | 39.7 |
| 4096 | 21.9 | 2238 | **10.4** | 11.9 | 69.2 |
<!-- bench:end problems-trajopt-id-g1-float -->

##### G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0275** | 1.19 | 1.12 | 0.372 | 1.42 |
| 16 | **0.116** | 7.68 | 1.31 | 0.449 | 2.8 |
| 32 | **0.238** | 26.2 | 1.6 | 0.534 | 5.96 |
| 64 | **0.503** | 49.3 | 1.81 | 0.717 | 5.74 |
| 128 | **1.04** | 101 | 2.23 | 1.16 | 9.97 |
| 256 | 2.15 | 217 | 2.79 | **1.95** | 22.1 |
| 1024 | 8.71 | 934 | **6.47** | 6.48 | 65.2 |
| 2048 | 21.5 | 1910 | **11.1** | 12.6 | 123 |
| 4096 | 51 | 3841 | **22.8** | 24.6 | 245 |
<!-- bench:end problems-trajopt-id-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0159** | 0.763 | 0.254 | 0.374 | 0.994 |
| 16 | **0.0335** | 3.38 | 0.365 | 0.388 | 1.09 |
| 32 | **0.0603** | 4.78 | 0.438 | 0.415 | 1.24 |
| 64 | **0.114** | 9.02 | 0.475 | 0.44 | 1.46 |
| 128 | **0.238** | 18.4 | 0.559 | 0.493 | 1.77 |
| 256 | **0.508** | 45.6 | 0.72 | 0.611 | 2.73 |
| 1024 | 2.21 | 203 | 1.63 | **1.32** | 7.67 |
| 2048 | 4.35 | 414 | 2.54 | **2.23** | 18.2 |
| 4096 | 8.21 | 830 | 4.67 | **4.28** | 31.4 |
<!-- bench:end problems-trajopt-id-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0153** | 0.778 | 0.627 | 0.365 | 1.16 |
| 16 | **0.0592** | 3 | 0.722 | 0.394 | 1.75 |
| 32 | **0.116** | 5.48 | 0.863 | 0.426 | 2.12 |
| 64 | **0.229** | 12.2 | 0.931 | 0.489 | 3.09 |
| 128 | **0.493** | 37.5 | 1.07 | 0.612 | 4.61 |
| 256 | 0.989 | 77.6 | 1.39 | **0.954** | 7.41 |
| 1024 | 4.04 | 345 | 2.94 | **2.75** | 30.9 |
| 2048 | 7.76 | 711 | **5.07** | 5.52 | 53.1 |
| 4096 | 17.7 | 1417 | **9.13** | 10.1 | 99.2 |
<!-- bench:end problems-trajopt-id-go2-double -->

#### Trajopt with the data on the device

The trajopt tables above time an iteration from host inputs to host outputs. In a pipeline whose
state already lives on the GPU, as PyTorch tensors or JAX arrays, the inputs are uploaded and the
derivatives consumed there: these tables time the same iteration with the inputs already on the
device and the results left there (`problem_benchmark.py --trajopt-io device`). Articulus uploads
with `Batch.upload_cuda` and computes with `aba_derivatives_cuda`, or `rnea_cuda`,
`rnea_derivatives_cuda` and `crba_cuda`, into preallocated `out=` tensors, so the iteration
allocates nothing; GRiD takes device tensors and leaves its outputs on the device; frax's arrays
are placed on the device once. The first column repeats Articulus's host-to-host time from the
tables above. Every output matches the others (`--check`, as above).

- **What staying on the device saves** grows with the batch: at 4096 robots Articulus's
  iteration is 2.7-4.6 times faster than from the host (G1 `trajopt_fd` float 13.8 -> 4.7 ms,
  `trajopt_id` double 22.8 -> 4.9 ms); at a few robots, where the derivative kernels dominate,
  it changes little.
- **Against GRiD**, GRiD's block of threads per robot is fastest up to a few hundred robots;
  from 1024, Articulus is ahead on G1 and on Go2 in double (1.9-2.2 times at 4096). On Go2 in
  float GRiD stays ahead up to 2048 and the two are level at 4096 (2.0 against 2.2 ms for
  `trajopt_fd`, 1.25 against 1.28 ms for `trajopt_id`). frax's dense `jacfwd` derivatives are
  4-43 times slower than both from 256 robots, and run out of memory on G1 in double at 4096.

##### `trajopt_fd`, G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.919 | 0.902 | **0.286** | 0.833 |
| 16 | 1.3 | 1.24 | **0.285** | 1.35 |
| 32 | 1.71 | 1.6 | **0.295** | 2.43 |
| 64 | 1.8 | 1.6 | **0.332** | 3.08 |
| 128 | 2.05 | 1.68 | **0.398** | 5 |
| 256 | 2.51 | 1.77 | **0.712** | 7.55 |
| 1024 | 4.55 | **2.26** | 2.49 | 24.1 |
| 2048 | 7.86 | **3.05** | 4.86 | 45.6 |
| 4096 | 13.8 | **4.69** | 8.67 | 89.1 |
<!-- bench:end problems-trajopt-fd-g1-float-resident -->

##### `trajopt_fd`, G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 2.19 | 2.17 | **0.504** | 2.51 |
| 16 | 2.73 | 2.63 | **0.463** | 4.04 |
| 32 | 3.32 | 3.11 | **0.48** | 5.97 |
| 64 | 3.56 | 3.2 | **0.504** | 8.37 |
| 128 | 4.08 | 3.29 | **0.712** | 15.4 |
| 256 | 4.71 | 3.44 | **1.32** | 28.5 |
| 1024 | 9.64 | **4.62** | 4.85 | 104 |
| 2048 | 15 | **5.58** | 9.44 | 207 |
| 4096 | 26.8 | **8.52** | 18.6 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double-resident -->

##### `trajopt_fd`, Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.421 | 0.407 | **0.269** | 0.565 |
| 16 | 0.571 | 0.542 | **0.272** | 0.839 |
| 32 | 0.726 | 0.69 | **0.275** | 0.938 |
| 64 | 0.767 | 0.69 | **0.275** | 1.28 |
| 128 | 0.861 | 0.692 | **0.276** | 1.78 |
| 256 | 1.03 | 0.738 | **0.275** | 3.47 |
| 1024 | 2.01 | 0.89 | **0.649** | 10.1 |
| 2048 | 3.04 | 1.2 | **1.17** | 18.1 |
| 4096 | 5.48 | **2.02** | 2.18 | 34.4 |
<!-- bench:end problems-trajopt-fd-go2-float-resident -->

##### `trajopt_fd`, Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.04 | 1.02 | **0.266** | 0.971 |
| 16 | 1.19 | 1.15 | **0.27** | 2.47 |
| 32 | 1.41 | 1.33 | **0.269** | 2.2 |
| 64 | 1.5 | 1.33 | **0.283** | 3.58 |
| 128 | 1.68 | 1.36 | **0.34** | 6.27 |
| 256 | 2.04 | 1.45 | **0.64** | 11.6 |
| 1024 | 3.69 | **1.76** | 1.95 | 41.6 |
| 2048 | 5.84 | **2.24** | 4.13 | 81.5 |
| 4096 | 10.5 | **3.74** | 7.91 | 160 |
<!-- bench:end problems-trajopt-fd-go2-double-resident -->

##### `trajopt_id`, G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.431 | 0.419 | **0.273** | 0.727 |
| 16 | 0.654 | 0.592 | **0.275** | 1.03 |
| 32 | 0.793 | 0.679 | **0.278** | 1.8 |
| 64 | 0.91 | 0.705 | **0.273** | 2.43 |
| 128 | 1.1 | 0.724 | **0.296** | 2.4 |
| 256 | 1.52 | 0.766 | **0.476** | 4.75 |
| 1024 | 3.33 | **1.06** | 1.46 | 14.4 |
| 2048 | 5.68 | **1.53** | 2.54 | 25.8 |
| 4096 | 10.4 | **2.46** | 4.68 | 49.8 |
<!-- bench:end problems-trajopt-id-g1-float-resident -->

##### `trajopt_id`, G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.12 | 1.09 | **0.274** | 1.06 |
| 16 | 1.31 | 1.19 | **0.284** | 1.88 |
| 32 | 1.6 | 1.37 | **0.294** | 2.8 |
| 64 | 1.81 | 1.39 | **0.319** | 4.67 |
| 128 | 2.23 | 1.43 | **0.473** | 7.93 |
| 256 | 2.79 | 1.54 | **0.806** | 14.9 |
| 1024 | 6.47 | **2.17** | 2.79 | 52 |
| 2048 | 11.1 | **2.97** | 5.2 | 102 |
| 4096 | 22.8 | **4.94** | 10.2 | OOM |
<!-- bench:end problems-trajopt-id-g1-double-resident -->

##### `trajopt_id`, Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.254 | **0.23** | 0.275 | 0.583 |
| 16 | 0.365 | 0.325 | **0.276** | 0.754 |
| 32 | 0.438 | 0.374 | **0.276** | 1.39 |
| 64 | 0.475 | 0.391 | **0.278** | 1.62 |
| 128 | 0.559 | 0.403 | **0.277** | 1.92 |
| 256 | 0.72 | 0.4 | **0.277** | 2.64 |
| 1024 | 1.63 | 0.518 | **0.409** | 6.29 |
| 2048 | 2.54 | 0.715 | **0.704** | 10.7 |
| 4096 | 4.67 | **1.25** | 1.28 | 19.4 |
<!-- bench:end problems-trajopt-id-go2-float-resident -->

##### `trajopt_id`, Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.627 | 0.6 | **0.271** | 0.821 |
| 16 | 0.722 | 0.647 | **0.265** | 1.15 |
| 32 | 0.863 | 0.741 | **0.263** | 1.54 |
| 64 | 0.931 | 0.742 | **0.262** | 2.18 |
| 128 | 1.07 | 0.753 | **0.262** | 3.48 |
| 256 | 1.39 | 0.778 | **0.355** | 5.83 |
| 1024 | 2.94 | **1.05** | 1.17 | 22.7 |
| 2048 | 5.07 | **1.52** | 2.48 | 42 |
| 4096 | 9.13 | **2.53** | 4.8 | 82 |
<!-- bench:end problems-trajopt-id-go2-double-resident -->

#### Backpropagation through time (`bptt`)

##### G1 (float)

<!-- bench:begin problems-bptt-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **24.3** | 177 | 61 | 144 | 389 | 1919 | 332 |
| 16 | **36.4** | 199 | 532 | 157 | 394 | 1944 | 281 |
| 32 | **58.9** | 226 | 1177 | 159 | 394 | 1941 | 276 |
| 64 | **102** | 277 | 3783 | 158 | 396 | 1947 | 316 |
| 128 | 187 | 375 | 11021 | **159** | 396 | 1956 | 334 |
| 256 | 361 | 582 | 11229 | **162** | 396 | 1972 | 352 |
| 1024 | 1447 | 1776 | 31253 | **416** | 445 | 2589 | 608 |
| 2048 | 2843 | 3607 | 56207 | **528** | 549 | 3576 | 970 |
| 4096 | 5772 | 7337 | 123375 | **815** | 837 | 5457 | OOM |
<!-- bench:end problems-bptt-g1-float -->

##### G1 (double)

<!-- bench:begin problems-bptt-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **22.1** | 164 | 54.9 | 482 | 506 | 1971 | 466 |
| 16 | **53.9** | 210 | 505 | 497 | 522 | 2008 | 466 |
| 32 | **97.1** | 261 | 933 | 500 | 527 | 2019 | 493 |
| 64 | **179** | 357 | 1804 | 507 | 532 | 2028 | 545 |
| 128 | **346** | 549 | 3475 | 517 | 543 | 2010 | 658 |
| 256 | **685** | 940 | 6283 | 734 | 759 | 2189 | 876 |
| 1024 | 2796 | 3552 | 28969 | **835** | 864 | 3759 | 2576 |
| 2048 | 5520 | 7096 | 71845 | **961** | 989 | 5806 | OOM |
| 4096 | 11455 | 14499 | 157628 | **1349** | 1369 | 10569 | OOM |
<!-- bench:end problems-bptt-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-bptt-go2-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **19.7** | 172 | 39.9 | 101 | 392 | 1918 | 245 |
| 16 | **27.5** | 186 | 281 | 107 | 405 | 1949 | 208 |
| 32 | **40.4** | 202 | 530 | 107 | 408 | 1945 | 215 |
| 64 | **65.4** | 233 | 1045 | 107 | 407 | 1955 | 222 |
| 128 | 117 | 291 | 3434 | **107** | 408 | 1960 | 239 |
| 256 | 223 | 403 | 4494 | **110** | 408 | 1961 | 259 |
| 1024 | 822 | 1090 | 20194 | **237** | 411 | 1997 | 388 |
| 2048 | 1675 | 2033 | 32131 | **297** | 407 | 2093 | 581 |
| 4096 | 3304 | 4155 | 61043 | **457** | 478 | 2523 | 1003 |
<!-- bench:end problems-bptt-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-bptt-go2-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **17.8** | 160 | 34 | 303 | 379 | 1979 | 365 |
| 16 | **37.5** | 190 | 258 | 311 | 385 | 2016 | 300 |
| 32 | **62.4** | 220 | 484 | 314 | 387 | 2026 | 320 |
| 64 | **111** | 275 | 913 | 320 | 387 | 2032 | 346 |
| 128 | **209** | 386 | 1726 | 329 | 387 | 2039 | 424 |
| 256 | 408 | 605 | 3186 | **351** | 388 | 2066 | 569 |
| 1024 | 1608 | 1965 | 14538 | **502** | 528 | 2475 | 1422 |
| 2048 | 3228 | 4110 | 32586 | **574** | 601 | 3181 | 2658 |
| 4096 | 6530 | 8265 | 76365 | **804** | 826 | 4591 | OOM |
<!-- bench:end problems-bptt-go2-double -->

#### Differentiable IK (`ik`)

##### G1 (float)

<!-- bench:begin problems-ik-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **5.41** | 37.3 | 10.2 | 485 | 12.7 | 79.7 | 143 | 22.3 | 1043 |
| 16 | 16.7 | 46.8 | 136 | 523 | **13.6** | 81.8 | 146 | 22.7 | 1066 |
| 32 | 28 | 55 | 266 | 551 | **14.3** | 82.3 | 146 | 23.6 | 1069 |
| 64 | 50.2 | 71 | 553 | 595 | **14.8** | 82.2 | 147 | 25.8 | 1078 |
| 128 | 95.5 | 103 | 1149 | 673 | **16.5** | 82.5 | 147 | 31.3 | 1084 |
| 256 | 189 | 166 | 2248 | 800 | **19.8** | 85.9 | 147 | 41.8 | 1089 |
| 1024 | 791 | 580 | 9725 | 1549 | **39** | 86 | 161 | 106 | 1090 |
| 2048 | 1586 | 1180 | 20102 | 2688 | **65.5** | 86.1 | 195 | OOM | 1092 |
| 4096 | 3289 | 2452 | 41634 | 5421 | **122** | 126 | 285 | OOM | 1094 |
<!-- bench:end problems-ik-g1-float -->

##### G1 (double)

<!-- bench:begin problems-ik-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **5.41** | 37.8 | 13.4 | 472 | 23.2 | 82 | 146 | 38.4 | 1060 |
| 16 | **17.6** | 48.7 | 223 | 525 | 23.6 | 84.7 | 150 | 42.6 | 1095 |
| 32 | 29.8 | 58.8 | 461 | 558 | **24.9** | 84.9 | 152 | 40.9 | 1112 |
| 64 | 55 | 78.7 | 984 | 621 | **26.3** | 85.3 | 154 | 51.5 | 1102 |
| 128 | 107 | 119 | 1997 | 694 | **29.9** | 85.3 | 153 | 73.9 | 1104 |
| 256 | 223 | 204 | 4061 | 881 | **36.9** | 85.2 | 155 | 123 | 1093 |
| 1024 | 887 | 784 | 17435 | 2062 | **81.1** | 86.6 | 220 | 411 | 1102 |
| 2048 | 1830 | 1640 | 35789 | 4154 | **143** | 149 | 336 | OOM | 1096 |
| 4096 | 3789 | 3411 | 105497 | 8388 | **269** | 276 | 567 | OOM | 1266 |
<!-- bench:end problems-ik-g1-double -->


## Running the benchmark executables directly

The optional benchmarks are two executables, `articulus_benchmarks` (host) and
`articulus_cuda_benchmarks`, that run the same benchmark families (`--list`
prints them; `--family` and `--filter` select; see
[`benchmarks/README.md`](../benchmarks/README.md) for the layout). They support a
synthetic 7-DoF arm plus the A1, G1, Go2, Panda, and Talos URDFs through
`--model arm|a1|g1|go2|panda|talos|all` (`chain` remains accepted as an alias).
Pinocchio, when enabled with
`-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`, contributes only single-robot
scalar CPU reference rows for every selected model; it is not linked into the
CUDA executable. All URDF assets use a valid neutral configuration; Go2 also
has valid `standing` and `crouched` poses. Select one with `--pose` or run all
available poses with `--pose all`. Use `--merge-fixed on` for the standard
comparison against Pinocchio: both loaders collapse fixed joints into the
articulated model while retaining fixed-link frames. Use `--merge-fixed off`
only to study the unmerged Articulus topology. For floating-root benchmarks,
add `--free-floating-base on`; the host Pinocchio row then uses a free-flyer
too.

`--robots 1,16,256,4096` runs the batched rows once per batch size (the single-robot rows
once); `--samples`, `--sample-ms` and `--warmup-ms` set the timing (5 samples of 2 ms after
10 ms of warmup by default) and `--backends cpu,simd,pinocchio` the host backends. Both
executables accept `--precision float|double|both`; the host one also takes `--threads N`
(`0` means automatic worker selection; any value but 1 runs only the SIMD rows, as
`SIMD-<N>T`) and the CUDA one `--threads-per-block N` for explicit launch geometry.
[docs/usage.md](usage.md#benchmarking) lists every option.

### Bard comparison script

For an optional comparison with the PyTorch-native
[Bard](https://github.com/YueWang996/bard-pytorch-dynamics) library, install
Bard in a separate Python environment and run
`scripts/benchmarks/bard_benchmark.py`:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python \
  python3 scripts/benchmarks/bard_benchmark.py \
  --precision float --device both --backend all
```

The script reports batch and per-robot times for Jacobian, RNEA, ABA, and
CRBA. It prepares Bard's batch-first tensors and Articulus' batch-last
tensors before timing; Bard's `update_kinematics()` and all
transfers/conversions are also outside the timed regions. `--floating-base`
enables the same floating-base model in both libraries, `--threads` controls
Articulus SIMD workers, and `--torch-threads` controls Bard's CPU PyTorch
thread count. CUDA rows use automatic Articulus launch selection and keep
results on the device. With `--backend all`, each row also performs an
untimed checksum/max-difference check against Bard; the Jacobian's
spatial-row ordering is normalized before comparison. As noted above, the
comparison is restricted to G1 and Go2, whose URDFs have no mimic joints.

The Bard, frax and GRiD scripts share `scripts/benchmarks/common.py` and accept
`--csv PATH` to also write their rows in the C++ executables' CSV schema (with
an empty checksum column: their random states differ from the C++ ones).

### frax comparison script

For an optional comparison with the JAX library [frax](https://github.com/StanfordASL/frax),
install frax and a JAX with the backends you want (`jax[cuda12]` for the GPU rows) in a
separate Python environment and run `scripts/benchmarks/frax_benchmark.py`:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python \
  python3 scripts/benchmarks/frax_benchmark.py \
  --precision both --device both --backend all
```

The script reports batch and per-robot times for RNEA, forward dynamics (`ABA`), CRBA and
the two VJPs (`RNEA-VJP`, `ABA-VJP`). Before importing JAX it applies frax's recommended
single-threaded CPU settings (`XLA_FLAGS`, `OPENBLAS_NUM_THREADS`) and turns off JAX's GPU
memory preallocation, which would otherwise starve the Articulus CUDA rows of the same
process; values already set in the environment are kept. Double precision turns on
`jax_enable_x64` and single precision turns it off, so that frax's internal constants
follow the run's precision. `--floating-base` builds both models with a floating base
(frax's quaternion base), and `--threads` controls the Articulus SIMD workers. With
`--backend all`, every row is also checked against frax, untimed, in Articulus's
coordinates, with a tolerance scaled by the output's largest entry: G1's accelerations reach
`1e4`, and its mass matrix is poorly conditioned.

### Problem benchmark script

`scripts/benchmarks/problem_benchmark.py` times the whole problems of "Whole problems" above,
one library per process (each needs its own environment: frax and JAX, GRiD's `grid-rbd`,
Bard):

```sh
for library in articulus grid frax; do
  for precision in float double; do
    PYTHONPATH=build-prebuilt-pinocchio/python python3 scripts/benchmarks/problem_benchmark.py \
      --library $library --precision $precision --device both --out problem-results
  done
done
for precision in float double; do    # the "Articulus torch CPU" rows
  PYTHONPATH=build-prebuilt-pinocchio/python python3 scripts/benchmarks/problem_benchmark.py \
    --library articulus --articulus-cpu torch --device cpu --problems bptt ik \
    --precision $precision --out problem-results
done
python3 scripts/benchmarks/problem_benchmark.py --check problem-results
scripts/benchmarks/make_tables.py --compare problem-results --doc docs/benchmarks.md
```

Every cell appends a row to `<library>-<precision>.csv` and saves its outputs next to it;
`--check` compares every library's outputs with Articulus's. `--problems`, `--models` and
`--robots` restrict a run, `--trajopt-io device` times the trajopt problems on CUDA with their
inputs and outputs on the device (mode `device-resident`), `--cuda-graphs off` times the torch
libraries' CUDA cells eagerly (the CSV's `mode` column says which, and the tables show both), and
`--articulus-cpu torch` runs Articulus's CPU `bptt` and `ik` on `articulus.torch` instead of the
native loops (the backend `Articulus torch-CPU`). A cell that runs out of device
memory ends that model and device's batch sweep with a mode `oom` row. Before importing its
framework the script sets one CPU thread for every library, and for frax its single-threaded
`XLA_FLAGS`, no preallocation, a 95% memory cap and float32 matmuls on the GPU (JAX's default
there is TF32); for GRiD it sets `GRID_RBD_CXX_STD=c++20` and
`NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT`, without which GRiD's per-robot build fails against
a system PyTorch. Every cell loads its own model; `articulus.torch` releases the cached
workspaces of a model once nothing else holds it, so a library's whole run fits in one process.

### Python overhead

`scripts/benchmarks/python_overhead.py` times RNEA and ABA through the Python
bindings (one robot, and a SIMD batch), through `articulus.torch` (forward, and
forward plus the analytic backward pass) and through the Python CUDA batch, and,
given `--build-dir`, runs the C++ executables for the same model, batch size and
precision to print the matching C++ compute time and the difference:

```sh
PYTHONPATH=build/python python3 scripts/benchmarks/python_overhead.py \
  --build-dir build --models go2 g1 --robots 32 --precision both --cpu 3
```

## Reproducing the reported comparison

Build the benchmarks (`-DARTICULUS_BUILD_BENCHMARKS=ON`, plus
`-DARTICULUS_BUILD_CUDA=ON` and `-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` for the
CUDA and Pinocchio rows), then:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
scripts/benchmarks/make_figures.py --results bench-results --out docs/figures \
    --problems PROBLEM_RESULTS
```

`run_benchmarks.sh` writes the `--output csv` rows of every process to
`bench-results/rep<K>/<name>.csv` (the six single-robot groups, `cuda.csv` and
`simd-<N>t.csv`) and a `meta.txt` with the git revision, CPU, GPU, compiler, the exact
arguments, the load average before each repetition and the wall time of every phase. Its
options set the repetitions (`--reps`, `--single-reps`, `--cuda-reps`), the cores
(`--cores`, `--simd-sets`), the batch sizes (`--robots`) and the timing (`--samples`,
`--sample-ms`, `--warmup-ms`); `--help` lists them. It refuses nothing about the machine's
state, so check `meta.txt`: an idle machine, a fixed frequency governor and stable GPU
clocks matter more than the number of repetitions. A full run takes about 3 hours and peaks
at about 1.3 GB of host memory (a SIMD process at 4096 robots).

`make_tables.py` first cross-checks every row's checksum across backends and batch sizes
(see "Important comparison details"; `--check-only` does only that), then rewrites only
the blocks between `<!-- bench:begin ID -->` and `<!-- bench:end ID -->` in this document,
so the prose is never touched, and it refuses to run on fewer than five repetitions
(`--min-reps` overrides that). `--preview DIR` writes every block into a standalone
document instead, for reviewing a run without touching the docs, and
`--operating-point N` changes the batch size of the family tables. `make_figures.py` draws
the figures at the top of this document from the same directory (and the whole-problem
CSVs of `problem_benchmark.py` with `--problems`); its `PICKS` list chooses the robots,
algorithms and batch sizes.

The whole-problem tables come from `problem_benchmark.py` (see "Problem benchmark script"
above), one run per library, and `make_tables.py --compare` on its output directory.

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
