# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-11-17
- Articulus revision: `5a1b175`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.92
- CUDA launch policy: automatic batch-aware block-size selection

## At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/batch-dark.svg">
  <img alt="Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos, for 16 to 4096 robots, on every backend" src="figures/batch-light.svg">
</picture>

Time per complete batch (log scale) for 16 to 4096 robots: Pinocchio and the scalar CPU on
one thread (robot by robot) and on 16 threads, SIMD on 1 and 16 threads, and CUDA. The
labels give the speed-up over Pinocchio of each SIMD bar (Pinocchio on the same number of
threads) and of each CUDA bar (Pinocchio on its fastest thread count; "<1×" where CUDA is
slower), compute only; the hatched caps are what the end-to-end call adds to compute (copies
on the host, transfers on the GPU). Pinocchio has no VJP: in the ABA VJP row its bars are the
ABA derivatives a VJP would be computed from (without the product with the cotangent).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/speedup-dark.svg">
  <img alt="Heatmaps of the speed-up of the scalar CPU on 16 threads, SIMD on 16 threads, CUDA double and CUDA float over Pinocchio, per robot, algorithm and batch size" src="figures/speedup-light.svg">
</picture>

Speed-up over Pinocchio running the same batch on as many threads (CUDA: on its fastest
thread count), per robot, algorithm and batch size, compute (top) and end-to-end (bottom). The
first column is Articulus's scalar algorithms looped over the batch the same way (no SIMD).
Pinocchio has no VJP: the VJP rows compare with the derivatives it would compute them from
(compute only; the products have no end-to-end timing). Blue: Articulus faster; red:
Pinocchio faster.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/problems-best-dark.svg">
  <img alt="Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size" src="figures/problems-best-light.svg">
</picture>

The same problems, best against best: the fastest other library (any backend and timing mode)
over the fastest Articulus scheme. The cell border gives the Articulus scheme (SIMD on one
thread or CUDA), the small line the other library.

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

**Timing.** A cell is the median of 5 samples of about 2 ms each (5 ms for the threaded
SIMD sweeps), after 10 ms of warmup: a sample repeats the call until it lasts that long (or
once, for a longer call). Noise between the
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
run took 4 hours.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the repetitions (processes) that measured it (10 repetition directories; the Reps column gives how many measured each backend's cells). Every batch size counts as its own cell.

| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|---:|
| CPU | compute | 10 | 1064 | 2.3% | 4.7% | 17.5% |
| CPU | end-to-end | 10 | 800 | 2.1% | 4.1% | 10.4% |
| CPU | rollout | 10 | 21 | 3.7% | 4.7% | 5.1% |
| Pinocchio | compute | 10 | 368 | 2.0% | 4.1% | 9.2% |
| Pinocchio | rollout | 10 | 21 | 3.0% | 3.5% | 4.6% |
| CPU-8T | compute | 5 | 432 | 2.3% | 10.5% | 32.5% |
| CPU-16T | compute | 5 | 432 | 0.9% | 2.3% | 9.9% |
| Pinocchio-8T | compute | 5 | 432 | 1.2% | 2.9% | 10.6% |
| Pinocchio-16T | compute | 5 | 432 | 1.0% | 2.6% | 34.8% |
| SIMD | compute | 5 | 10640 | 1.8% | 4.0% | 95.7% |
| SIMD | end-to-end | 5 | 8000 | 1.7% | 3.8% | 57.0% |
| SIMD | rollout | 5 | 210 | 1.7% | 3.0% | 6.8% |
| SIMD-8T | compute | 5 | 10640 | 6.3% | 15.0% | 70.4% |
| SIMD-8T | end-to-end | 5 | 8000 | 6.3% | 15.7% | 47.4% |
| SIMD-8T | rollout | 5 | 210 | 4.2% | 9.6% | 23.0% |
| SIMD-16T | compute | 5 | 10640 | 4.1% | 13.0% | 72.8% |
| SIMD-16T | end-to-end | 5 | 8000 | 4.2% | 14.0% | 56.4% |
| SIMD-16T | rollout | 5 | 210 | 3.0% | 7.4% | 28.2% |
| CUDA-f64 | compute | 2 | 9730 | 0.1% | 0.6% | 11.5% |
| CUDA-f64 | end-to-end | 2 | 7570 | 0.2% | 1.0% | 11.7% |
| CUDA-f32 | compute | 2 | 9730 | 0.1% | 0.7% | 3.8% |
| CUDA-f32 | end-to-end | 2 | 7570 | 0.2% | 1.1% | 13.0% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Talos / neutral, SIMD x1 BodyJac-L-cached (compute) | 803 | 799 | 1,567 | 96% |
| G1 / neutral, SIMD x1 BodyJac-L-cached (compute) | 442 | 441 | 862 | 95% |
| Talos / neutral, SIMD x1 FrameJac-L-cached (compute) | 808 | 805 | 1,571 | 95% |
| G1 / neutral, SIMD x1 FrameJac-L-cached (compute) | 446 | 445 | 865 | 94% |
| Go2 / standing, SIMD x1 BodyJac-L-cached (compute) | 235 | 232 | 453 | 94% |
| Go2 / neutral, SIMD x1 FrameJac-L-cached (compute) | 240 | 239 | 459 | 92% |
| Go2 / standing, SIMD x1 FrameJac-L-cached (compute) | 240 | 238 | 459 | 92% |
| Go2 / crouched, SIMD x1 BodyJac-L-cached (compute) | 235 | 232 | 449 | 92% |
| Go2 / crouched, SIMD x1 FrameJac-L-cached (compute) | 240 | 239 | 459 | 92% |
| Go2 / neutral, SIMD x1 BodyJac-L-cached (compute) | 235 | 232 | 447 | 91% |
<!-- bench:end variability -->

The threaded SIMD sweeps are the noisiest cells, most of all at 32-512 robots, where a call
lasts only a few microseconds and the threads' dispatch and placement dominate. Longer samples
reduce that spread up to about 5 ms and not beyond (measured on 8 threads, 6 processes:
the median range over the processes went from 8.0% to 5.1% at 4096 robots), so
`run_benchmarks.sh` times the threaded sweeps with 5 ms samples
(`--threaded-sample-ms`).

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
has no batched or GPU interface: its rows are one robot per call, on one thread or
looped over a batch on 8 or 16 threads (see "Backends").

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
the same cache sets and evict each other. The algorithms with large outputs therefore write a
tile of robots into a per-worker staging block and copy each entry out in one run (see
"Allocation, memory, and batch size" in the [usage guide](usage.md)). Per-robot time
grows with the batch even so: Talos CRBA on one SIMD thread takes 2.6 µs per robot at 1024
robots, 3.2 µs at 2048 and 3.6 µs at 4096. The Delassus matrix and the constrained direct
solve read whole-batch intermediates robot by robot and are up to 1.8 times slower per robot
at 4096 robots than at 1024 (G1). CUDA is not affected.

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

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 405 | 712 | 60.2 | 46.3 | 95.4 | 62.8 | 168 | 44.1 | 29.4 | 18.9 | **6.14** |
| ABA | 955 | 1,556 | 136 | 100 | 202 | 136 | 468 | 100 | 68.0 | 54.3 | **40.2** |
| CRBA | 350 | 362 | 56.9 | 45.4 | 51.9 | 48.8 | 174 | 41.5 | 29.8 | 21.6 | **6.67** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 649 | 1,235 | 93.2 | 75.9 | 163 | 105 | 288 | 54.0 | 41.5 | 32.9 | **12.1** |
| ABA | 1,650 | 2,507 | 214 | 168 | 323 | 219 | 795 | 137 | 102 | 89.2 | **66.2** |
| CRBA | 582 | 550 | 85.0 | 73.3 | 76.8 | 69.8 | 315 | 54.9 | 43.7 | 32.8 | **12.6** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1,194 | 2,429 | 158 | 129 | 314 | 202 | 558 | 86.7 | 70.1 | 61.5 | **26.7** |
| ABA | 3,170 | 5,245 | 404 | 311 | 668 | 462 | 1,494 | 231 | 191 | 166 | **125** |
| CRBA | 1,131 | 1,270 | 173 | 147 | 189 | 177 | 874 | 182 | 197 | 71.8 | **29.6** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 652 | 1,207 | 91.9 | 76.2 | 160 | 105 | 288 | 55.5 | 38.4 | 32.9 | **12.1** |
| ABA | 1,610 | 2,512 | 213 | 169 | 322 | 221 | 796 | 137 | 100.0 | 89.1 | **66.1** |
| CRBA | 587 | 540 | 86.5 | 73.6 | 76.4 | 69.6 | 326 | 56.5 | 42.9 | 32.9 | **12.7** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 639 | 1,233 | 90.2 | 74.8 | 162 | 105 | 288 | 58.0 | 38.7 | 32.9 | **12.1** |
| ABA | 1,628 | 2,510 | 212 | 167 | 322 | 218 | 803 | 136 | 100 | 89.7 | **66.2** |
| CRBA | 575 | 531 | 84.0 | 72.3 | 74.9 | 69.4 | 326 | 56.6 | 42.8 | 32.8 | **12.7** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 656 | 1,237 | 93.6 | 76.6 | 164 | 105 | 288 | 58.1 | 38.7 | 32.9 | **12.1** |
| ABA | 1,618 | 2,516 | 214 | 168 | 322 | 219 | 798 | 137 | 101 | 89.3 | **66.2** |
| CRBA | 592 | 544 | 86.2 | 74.1 | 76.5 | 69.8 | 328 | 57.7 | 42.5 | 32.8 | **12.7** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 498 | 917 | 72.7 | 56.4 | 122 | 79.1 | 208 | 47.0 | 30.7 | 24.3 | **8.67** |
| ABA | 1,258 | 2,016 | 166 | 126 | 261 | 177 | 595 | 112 | 79.3 | 67.7 | **50.9** |
| CRBA | 457 | 507 | 71.3 | 56.8 | 69.8 | 63.6 | 238 | 44.6 | 34.5 | 29.2 | **10.9** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2,176 | 4,760 | 283 | 238 | 609 | 401 | 1,099 | 166 | 134 | 116 | **52.4** |
| ABA | 5,918 | 10,352 | 760 | 589 | 1,329 | 931 | 2,976 | 432 | 378 | 315 | **237** |
| CRBA | 2,416 | 2,916 | 548 | 612 | 681 | 710 | 3,596 | 1,479 | 1,482 | 178 | **75.4** |

</details>
<!-- bench:end family-dynamics -->

<!-- bench:begin family-dynamics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.02x (1.01-1.03) | 1.02x (1.02-1.06) | 1.25x (1.17-1.43) | 1.47x (1.35-1.58) | 3.45x (3.28-3.61) | 4.49x (3.74-5.50) |
| ABA | 1.01x (1.01-1.01) | 1.01x (0.99-1.03) | 1.14x (1.05-1.24) | 1.21x (1.18-1.24) | 2.11x (2.04-2.14) | 1.79x (1.75-1.84) |
| CRBA | 1.01x (1.00-1.01) | 1.02x (0.98-1.06) | 1.20x (1.02-1.30) | 1.26x (1.06-1.35) | 8.48x (6.06-15.50) | 11.53x (9.12-18.26) |
<!-- bench:end family-dynamics-end-to-end -->

### Analytical derivatives

`rnea_derivatives` (`d tau / d q`, `d tau / d v`), `inverse_mass_matrix` (`Minv`) and
`aba_derivatives` (`d a / d q`, `d a / d v`, `d a / d tau`; fused, so it includes its own
`Minv`) against Pinocchio's `computeRNEADerivatives`, `computeMinverse` and
`computeABADerivatives`. The SIMD and CUDA rows leave their results in the batch.

<!-- bench:begin family-derivatives -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,133 | 2,586 | 285 | 243 | 333 | 240 | 863 | 165 | 119 | 222 | **104** |
| Minv | 964 | 873 | 136 | 110 | 116 | 89.2 | 526 | 101 | 73.4 | 84.7 | **51.6** |
| ABA-deriv | 3,509 | 3,815 | 478 | 391 | 494 | 373 | 1,516 | 271 | 208 | 330 | **183** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,357 | 4,175 | 444 | 379 | 543 | 384 | 1,491 | 243 | 198 | 313 | **147** |
| Minv | 1,737 | 1,424 | 232 | 186 | 187 | 145 | 943 | 149 | 124 | 129 | **85.5** |
| ABA-deriv | 5,685 | 5,926 | 745 | 626 | 771 | 564 | 2,698 | 441 | 431 | 484 | **269** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 6,907 | 8,762 | 965 | 789 | 1,201 | 898 | 4,211 | 908 | 933 | 731 | **365** |
| Minv | 4,120 | 3,427 | 555 | 454 | 460 | 373 | 2,556 | 467 | 502 | 319 | **207** |
| ABA-deriv | 12,887 | 14,649 | 1,735 | 1,471 | 2,007 | 1,576 | 7,736 | 1,634 | 1,634 | 1,212 | **690** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,377 | 4,216 | 444 | 379 | 544 | 386 | 1,487 | 246 | 196 | 313 | **147** |
| Minv | 1,708 | 1,438 | 232 | 187 | 187 | 145 | 943 | 152 | 123 | 129 | **85.7** |
| ABA-deriv | 5,693 | 5,923 | 750 | 627 | 774 | 564 | 2,702 | 448 | 449 | 482 | **269** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,380 | 4,195 | 443 | 378 | 543 | 385 | 1,482 | 250 | 197 | 313 | **148** |
| Minv | 1,690 | 1,422 | 229 | 185 | 188 | 144 | 942 | 149 | 124 | 129 | **85.7** |
| ABA-deriv | 5,691 | 5,919 | 746 | 628 | 778 | 562 | 2,709 | 445 | 444 | 482 | **270** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,390 | 4,211 | 442 | 380 | 542 | 386 | 1,480 | 247 | 196 | 312 | **148** |
| Minv | 1,705 | 1,437 | 230 | 187 | 188 | 145 | 934 | 151 | 124 | 129 | **85.6** |
| ABA-deriv | 5,704 | 5,937 | 745 | 628 | 773 | 565 | 2,701 | 445 | 438 | 482 | **270** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,807 | 3,441 | 370 | 314 | 444 | 319 | 1,150 | 200 | 153 | 299 | **138** |
| Minv | 1,341 | 1,151 | 180 | 145 | 152 | 118 | 720 | 122 | 95.0 | 118 | **69.4** |
| ABA-deriv | 4,666 | 5,057 | 616 | 511 | 651 | 490 | 2,088 | 341 | 277 | 458 | **249** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 14,156 | 18,013 | 2,083 | 1,771 | 2,714 | 2,010 | 12,458 | 4,207 | 4,144 | 1,599 | **744** |
| Minv | 10,814 | 8,305 | 1,514 | 1,275 | 1,224 | 1,017 | 8,519 | 1,991 | 2,077 | 876 | **543** |
| ABA-deriv | 31,252 | 36,975 | 4,415 | 3,905 | 5,235 | 4,196 | 24,606 | 13,306 | 10,924 | 3,571 | **1,964** |

</details>
<!-- bench:end family-derivatives -->

<!-- bench:begin family-derivatives-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 1.00x (1.00-1.01) | 1.01x (1.00-1.02) | 1.08x (0.99-1.12) | 1.11x (1.02-1.14) | 2.38x (1.80-4.10) | 2.61x (2.04-4.35) |
| Minv | 1.00x (1.00-1.00) | 1.01x (0.98-1.03) | 1.08x (1.03-1.10) | 1.10x (1.07-1.12) | 2.90x (2.27-3.93) | 2.56x (2.27-3.40) |
| ABA-deriv | 1.00x (1.00-1.00) | 0.99x (0.98-1.02) | 1.07x (1.01-1.09) | 1.04x (1.03-1.09) | 2.32x (1.79-3.07) | 2.30x (1.87-2.90) |
<!-- bench:end family-derivatives-end-to-end -->

Articulus time over Pinocchio time on the scalar CPU, over the robots:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.79x - 0.83x |
| Mass-matrix inverse | 1.11x - 1.30x |
| ABA derivatives | 0.85x - 0.96x |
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
| RNEA-jvp | 949 | - | 394 | 78.7 | 57.7 | 44.3 | **14.1** |
| M-matvec | 236 | - | 112 | 29.2 | 20.8 | 12.3 | **4.00** |
| ABA-jvp | 2,065 | - | 817 | 169 | 115 | 103 | **51.5** |
| Minv-matvec | 806 | - | 388 | 81.1 | 54.7 | 50.3 | **38.0** |
| Frame-jvp | 712 | - | 349 | 59.6 | 46.2 | 25.1 | **10.8** |
| Frame-J-jvp | 238 | - | 175 | 59.3 | 43.8 | 13.2 | **5.20** |
| Body-J-jvp | 236 | - | 175 | 70.3 | 47.3 | 13.1 | **5.16** |
| COM-J-jvp | 312 | - | 181 | 80.5 | 35.8 | 17.4 | **6.85** |
| Integrate-jvp | 69.2 | - | 58.3 | 16.0 | 14.1 | 3.09 | **2.59** |
| Difference-jvp | 77.0 | - | 62.2 | 16.3 | 16.0 | 3.38 | **2.87** |
| Interpolate-jvp | 116 | - | 93.4 | 20.0 | 18.4 | 4.06 | **3.27** |
| RNEA-deriv+CRBA+matvec | 2,580 | 2,669 | 1,092 | 263 | **204** | - | - |
| CRBA+matvec | 371 | 380 | 194 | 59.3 | **46.2** | - | - |
| ABA-deriv+matvec | 3,595 | 3,925 | 1,549 | 339 | **277** | - | - |
| Minv+matvec | 1,009 | 903 | 534 | 119 | **89.4** | - | - |
| Integrate-deriv+matvec | 121 | - | 144 | 63.0 | **61.6** | - | - |
| Difference-deriv+matvec | 136 | - | 170 | 66.8 | **63.0** | - | - |
| Interpolate-deriv+matvec | 161 | - | 204 | 72.8 | **68.7** | - | - |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,531 | - | 659 | 111 | 86.3 | 76.4 | **29.8** |
| M-matvec | 421 | - | 189 | 35.2 | 29.2 | 20.9 | **7.15** |
| ABA-jvp | 3,295 | - | 1,375 | 232 | 180 | 173 | **91.1** |
| Minv-matvec | 1,316 | - | 655 | 107 | 85.8 | 83.3 | **64.9** |
| Frame-jvp | 386 | - | 189 | 39.6 | 29.9 | 13.1 | **4.42** |
| Frame-J-jvp | 144 | - | 90.6 | 39.2 | 30.8 | 6.96 | **3.09** |
| Body-J-jvp | 139 | - | 90.8 | 41.4 | 31.6 | 6.93 | **3.09** |
| COM-J-jvp | 572 | - | 314 | 109 | 55.7 | 29.4 | **14.3** |
| Integrate-jvp | 106 | - | 93.3 | 20.2 | 19.2 | 4.91 | **4.11** |
| Difference-jvp | 125 | - | 101 | 21.8 | 21.8 | 5.64 | **4.60** |
| Interpolate-jvp | 186 | - | 153 | 28.1 | 26.6 | 6.87 | **5.29** |
| RNEA-deriv+CRBA+matvec | 4,099 | 4,299 | 2,008 | 548 | **546** | - | - |
| CRBA+matvec | 605 | 599 | 346 | 112 | **98.8** | - | - |
| ABA-deriv+matvec | 5,770 | 6,072 | 2,890 | 688 | **687** | - | - |
| Minv+matvec | 1,739 | 1,509 | 973 | 211 | **188** | - | - |
| Integrate-deriv+matvec | 199 | - | 359 | 164 | **158** | - | - |
| Difference-deriv+matvec | 213 | - | 397 | 172 | **164** | - | - |
| Interpolate-deriv+matvec | 257 | - | 445 | 181 | **178** | - | - |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 2,802 | - | 1,269 | 195 | 157 | 143 | **66.3** |
| M-matvec | 749 | - | 370 | 62.7 | 50.1 | 39.9 | **17.2** |
| ABA-jvp | 6,366 | - | 2,658 | 407 | 332 | 317 | **183** |
| Minv-matvec | 2,632 | - | 1,237 | 187 | 156 | 156 | **124** |
| Frame-jvp | 651 | - | 346 | 60.4 | 45.5 | 22.7 | **9.11** |
| Frame-J-jvp | 235 | - | 180 | 82.9 | 53.7 | 14.3 | **5.03** |
| Body-J-jvp | 234 | - | 181 | 87.1 | 56.0 | 14.2 | **5.03** |
| COM-J-jvp | 1,046 | - | 625 | 156 | 103 | 56.3 | **29.7** |
| Integrate-jvp | 195 | - | 185 | 32.4 | 30.4 | 9.46 | **7.42** |
| Difference-jvp | 233 | - | 200 | 34.4 | 35.2 | 12.2 | **8.29** |
| Interpolate-jvp | 339 | - | 294 | 45.1 | 44.5 | 14.8 | **9.59** |
| RNEA-deriv+CRBA+matvec | 8,370 | 9,080 | 5,947 | **1,999** | 2,065 | - | - |
| CRBA+matvec | 1,231 | 1,370 | 1,123 | **457** | 510 | - | - |
| ABA-deriv+matvec | 13,071 | 14,991 | 8,399 | 2,421 | **2,391** | - | - |
| Minv+matvec | 4,264 | 3,597 | 2,783 | **720** | 753 | - | - |
| Integrate-deriv+matvec | **475** | - | 2,092 | 1,151 | 1,177 | - | - |
| Difference-deriv+matvec | **505** | - | 2,130 | 1,169 | 1,191 | - | - |
| Interpolate-deriv+matvec | **589** | - | 2,271 | 1,176 | 1,215 | - | - |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,542 | - | 661 | 113 | 86.8 | 76.3 | **30.0** |
| M-matvec | 424 | - | 190 | 34.3 | 29.3 | 21.0 | **8.09** |
| ABA-jvp | 3,362 | - | 1,374 | 231 | 180 | 173 | **91.3** |
| Minv-matvec | 1,357 | - | 652 | 107 | 85.7 | 83.3 | **65.1** |
| Frame-jvp | 388 | - | 194 | 39.3 | 30.5 | 13.1 | **4.41** |
| Frame-J-jvp | 144 | - | 91.4 | 38.6 | 31.4 | 6.96 | **3.10** |
| Body-J-jvp | 141 | - | 91.7 | 39.3 | 32.7 | 6.93 | **3.09** |
| COM-J-jvp | 571 | - | 318 | 109 | 55.6 | 29.4 | **14.3** |
| Integrate-jvp | 105 | - | 93.6 | 20.2 | 19.2 | 4.88 | **4.10** |
| Difference-jvp | 125 | - | 101 | 21.6 | 21.8 | 5.52 | **4.60** |
| Interpolate-jvp | 186 | - | 152 | 28.3 | 26.6 | 6.67 | **5.28** |
| RNEA-deriv+CRBA+matvec | 4,124 | 4,318 | 2,004 | 547 | **530** | - | - |
| CRBA+matvec | 623 | 593 | 346 | 111 | **98.2** | - | - |
| ABA-deriv+matvec | 5,850 | 6,066 | 2,866 | **685** | 685 | - | - |
| Minv+matvec | 1,791 | 1,492 | 964 | 209 | **187** | - | - |
| Integrate-deriv+matvec | 203 | - | 362 | 164 | **157** | - | - |
| Difference-deriv+matvec | 215 | - | 400 | 173 | **161** | - | - |
| Interpolate-deriv+matvec | 257 | - | 448 | 187 | **174** | - | - |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,533 | - | 663 | 113 | 86.2 | 76.4 | **30.0** |
| M-matvec | 414 | - | 189 | 34.3 | 29.4 | 21.0 | **8.10** |
| ABA-jvp | 3,346 | - | 1,364 | 231 | 180 | 173 | **91.3** |
| Minv-matvec | 1,341 | - | 655 | 107 | 85.3 | 83.3 | **65.1** |
| Frame-jvp | 384 | - | 194 | 39.3 | 30.3 | 13.1 | **4.42** |
| Frame-J-jvp | 141 | - | 91.4 | 37.6 | 30.9 | 6.96 | **3.10** |
| Body-J-jvp | 139 | - | 91.4 | 39.1 | 31.8 | 6.94 | **3.09** |
| COM-J-jvp | 552 | - | 319 | 102 | 55.7 | 29.4 | **14.3** |
| Integrate-jvp | 106 | - | 93.8 | 20.2 | 19.1 | 4.88 | **4.11** |
| Difference-jvp | 125 | - | 101 | 21.8 | 21.8 | 5.53 | **4.59** |
| Interpolate-jvp | 185 | - | 153 | 28.0 | 26.6 | 6.69 | **5.27** |
| RNEA-deriv+CRBA+matvec | 4,088 | 4,314 | 2,012 | 555 | **551** | - | - |
| CRBA+matvec | 601 | 590 | 346 | 111 | **97.2** | - | - |
| ABA-deriv+matvec | 5,824 | 6,073 | 2,869 | 686 | **683** | - | - |
| Minv+matvec | 1,764 | 1,490 | 967 | 211 | **183** | - | - |
| Integrate-deriv+matvec | 201 | - | 362 | 165 | **155** | - | - |
| Difference-deriv+matvec | 214 | - | 397 | 168 | **161** | - | - |
| Interpolate-deriv+matvec | 257 | - | 449 | 178 | **177** | - | - |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,537 | - | 658 | 112 | 85.5 | 76.3 | **30.0** |
| M-matvec | 427 | - | 188 | 34.5 | 29.3 | 21.0 | **8.09** |
| ABA-jvp | 3,333 | - | 1,360 | 231 | 179 | 173 | **91.2** |
| Minv-matvec | 1,339 | - | 654 | 107 | 85.5 | 83.3 | **65.0** |
| Frame-jvp | 390 | - | 193 | 39.5 | 30.6 | 13.1 | **4.41** |
| Frame-J-jvp | 144 | - | 91.4 | 37.3 | 31.5 | 6.96 | **3.10** |
| Body-J-jvp | 141 | - | 91.6 | 38.8 | 32.0 | 6.93 | **3.09** |
| COM-J-jvp | 570 | - | 317 | 104 | 55.6 | 29.4 | **14.3** |
| Integrate-jvp | 106 | - | 93.4 | 20.2 | 19.1 | 4.89 | **4.11** |
| Difference-jvp | 125 | - | 101 | 21.7 | 21.8 | 5.52 | **4.59** |
| Interpolate-jvp | 186 | - | 152 | 28.3 | 26.7 | 6.68 | **5.28** |
| RNEA-deriv+CRBA+matvec | 4,099 | 4,351 | 2,006 | **541** | 541 | - | - |
| CRBA+matvec | 614 | 607 | 349 | 113 | **97.8** | - | - |
| ABA-deriv+matvec | 5,802 | 6,083 | 2,888 | 682 | **675** | - | - |
| Minv+matvec | 1,767 | 1,507 | 964 | 210 | **187** | - | - |
| Integrate-deriv+matvec | 202 | - | 361 | 163 | **156** | - | - |
| Difference-deriv+matvec | 214 | - | 395 | 170 | **163** | - | - |
| Interpolate-deriv+matvec | 260 | - | 449 | 180 | **174** | - | - |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,173 | - | 490 | 94.1 | 68.3 | 57.2 | **19.9** |
| M-matvec | 301 | - | 135 | 32.1 | 23.0 | 15.4 | **4.92** |
| ABA-jvp | 2,553 | - | 1,026 | 189 | 138 | 131 | **67.4** |
| Minv-matvec | 1,012 | - | 484 | 88.9 | 65.9 | 63.0 | **48.3** |
| Frame-jvp | 818 | - | 391 | 68.6 | 51.5 | 28.3 | **12.2** |
| Frame-J-jvp | 283 | - | 200 | 92.3 | 49.3 | 15.9 | **5.84** |
| Body-J-jvp | 282 | - | 201 | 106 | 51.0 | 15.8 | **5.82** |
| COM-J-jvp | 403 | - | 228 | 83.4 | 43.4 | 22.3 | **9.99** |
| Integrate-jvp | 83.2 | - | 74.7 | 17.5 | 15.5 | 3.84 | **3.24** |
| Difference-jvp | 95.8 | - | 77.4 | 18.3 | 17.4 | 4.25 | **3.58** |
| Interpolate-jvp | 151 | - | 117 | 22.9 | 21.3 | 5.08 | **4.10** |
| RNEA-deriv+CRBA+matvec | 3,369 | 3,569 | 1,463 | 368 | **317** | - | - |
| CRBA+matvec | 477 | 531 | 261 | 76.6 | **63.6** | - | - |
| ABA-deriv+matvec | 4,756 | 5,208 | 2,139 | 455 | **404** | - | - |
| Minv+matvec | 1,349 | 1,207 | 721 | 154 | **123** | - | - |
| Integrate-deriv+matvec | 148 | - | 217 | 92.4 | **84.9** | - | - |
| Difference-deriv+matvec | 164 | - | 251 | 95.5 | **89.6** | - | - |
| Interpolate-deriv+matvec | 197 | - | 288 | 105 | **96.7** | - | - |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 5,194 | - | 2,482 | 363 | 304 | 272 | **130** |
| M-matvec | 1,390 | - | 731 | 115 | 95.9 | 76.1 | **35.2** |
| ABA-jvp | 11,849 | - | 5,204 | 760 | 658 | 609 | **352** |
| Minv-matvec | 4,824 | - | 2,429 | 351 | 307 | 294 | **238** |
| Frame-jvp | 1,104 | - | 621 | 95.1 | 78.7 | 38.3 | **17.3** |
| Frame-J-jvp | 423 | - | 401 | 164 | 140 | 26.3 | **12.0** |
| Body-J-jvp | 421 | - | 402 | 168 | 136 | 26.2 | **12.0** |
| COM-J-jvp | 1,981 | - | 1,223 | 249 | 190 | 106 | **58.6** |
| Integrate-jvp | 364 | - | 345 | 59.4 | 48.9 | 21.2 | **13.2** |
| Difference-jvp | 439 | - | 364 | 63.5 | 56.9 | 24.4 | **16.1** |
| Interpolate-jvp | 633 | - | 541 | 85.8 | 76.1 | 28.5 | **19.1** |
| RNEA-deriv+CRBA+matvec | 17,618 | 18,848 | 18,730 | 8,687 | **8,449** | - | - |
| CRBA+matvec | 2,619 | 3,143 | 4,443 | **2,393** | 2,407 | - | - |
| ABA-deriv+matvec | 31,940 | 37,471 | 27,353 | 15,327 | **13,821** | - | - |
| Minv+matvec | 11,021 | 8,609 | 9,285 | **2,819** | 3,027 | - | - |
| Integrate-deriv+matvec | **1,275** | - | 8,999 | 5,600 | 4,749 | - | - |
| Difference-deriv+matvec | **1,361** | - | 8,863 | 4,828 | 5,640 | - | - |
| Interpolate-deriv+matvec | **1,533** | - | 9,129 | 4,905 | 5,683 | - | - |

</details>
<!-- bench:end family-jvp -->

<!-- bench:begin family-jvp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.00x (0.99-1.01) | 1.00x (0.99-1.00) |
| Frame-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.04x (1.01-1.19) | 1.03x (0.98-1.08) |
| Body-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.02x (0.99-1.04) | 1.00x (1.00-1.03) |
| COM-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.00x (0.98-1.05) | 1.00x (0.99-1.00) |
<!-- bench:end family-jvp-end-to-end -->

<!-- bench:begin family-vjp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 924 | - | 374 | 82.7 | 64.4 | 44.6 | **17.0** |
| ABA-vjp | 2,046 | - | 839 | 164 | 120 | 106 | **53.9** |
| M-matvec-vjp | 1,859 | - | 663 | 150 | 118 | 80.0 | **26.6** |
| Minv-matvec-vjp | 3,452 | - | 1,440 | 341 | 227 | 144 | **64.0** |
| Frame-vjp | 722 | - | 360 | 75.8 | 49.6 | 29.3 | **12.4** |
| Frame-J-vjp | 229 | - | 158 | 35.7 | 23.2 | 12.3 | **4.13** |
| Body-J-vjp | 228 | - | 156 | 34.4 | 23.1 | 12.0 | **4.02** |
| COM-J-vjp | 330 | - | 198 | 51.3 | 29.9 | 16.2 | **6.18** |
| Integrate-vjp | 67.9 | - | 52.3 | 17.5 | 13.2 | 2.42 | **2.05** |
| Difference-vjp | 83.5 | - | 59.2 | 18.5 | 14.3 | 2.96 | **2.52** |
| Interpolate-vjp | 123 | - | 95.3 | 23.7 | 20.1 | 3.71 | **2.99** |
| RNEA-deriv+CRBA+matvec^T | 2,609 | 2,679 | 1,081 | 256 | **203** | - | - |
| ABA-deriv+matvec^T | 3,586 | 3,969 | 1,561 | 333 | **275** | - | - |
| CRBA+FD(2nv)+matvec | 4,661 | - | 2,147 | 709 | **559** | - | - |
| Minv+FD(2nv)+matvec | 13,212 | - | 6,298 | 1,440 | **1,087** | - | - |
| Integrate-deriv+matvec^T | 142 | - | 144 | 57.5 | **55.3** | - | - |
| Difference-deriv+matvec^T | 156 | - | 171 | 62.2 | **58.5** | - | - |
| Interpolate-deriv+matvec^T | 179 | - | 203 | 67.0 | **62.6** | - | - |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,512 | - | 626 | 118 | 89.2 | 77.4 | **31.6** |
| ABA-vjp | 3,358 | - | 1,387 | 232 | 183 | 179 | **94.6** |
| M-matvec-vjp | 3,045 | - | 1,114 | 199 | 157 | 142 | **57.4** |
| Minv-matvec-vjp | 5,772 | - | 2,415 | 430 | 333 | 245 | **126** |
| Frame-vjp | 394 | - | 209 | 50.8 | 31.1 | 14.8 | **5.49** |
| Frame-J-vjp | 142 | - | 79.1 | 24.0 | 16.2 | 6.01 | **2.56** |
| Body-J-vjp | 142 | - | 78.3 | 23.7 | 16.2 | 5.70 | **2.52** |
| COM-J-vjp | 603 | - | 344 | 65.6 | 45.2 | 27.3 | **12.4** |
| Integrate-vjp | 111 | - | 84.5 | 23.2 | 17.9 | 3.82 | **3.19** |
| Difference-vjp | 137 | - | 99.1 | 25.4 | 19.7 | 4.68 | **3.97** |
| Interpolate-vjp | 194 | - | 151 | 33.1 | 28.2 | 6.21 | **4.79** |
| RNEA-deriv+CRBA+matvec^T | 4,081 | 4,329 | 1,992 | 535 | **531** | - | - |
| ABA-deriv+matvec^T | 5,766 | 6,140 | 2,884 | **644** | 651 | - | - |
| CRBA+FD(2nv)+matvec | 13,189 | - | 6,026 | 1,607 | **1,334** | - | - |
| Minv+FD(2nv)+matvec | 36,687 | - | 17,647 | 3,417 | **2,740** | - | - |
| Integrate-deriv+matvec^T | 198 | - | 366 | 166 | **158** | - | - |
| Difference-deriv+matvec^T | 216 | - | 403 | 173 | **163** | - | - |
| Interpolate-deriv+matvec^T | 256 | - | 453 | 181 | **171** | - | - |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 2,859 | - | 1,235 | 206 | 163 | 144 | **70.8** |
| ABA-vjp | 6,517 | - | 2,738 | 416 | 345 | 327 | **191** |
| M-matvec-vjp | 5,711 | - | 2,211 | 356 | 282 | 271 | **134** |
| Minv-matvec-vjp | 11,068 | - | 4,650 | 738 | 598 | 455 | **277** |
| Frame-vjp | 672 | - | 384 | 76.2 | 52.7 | 26.6 | **11.4** |
| Frame-J-vjp | 227 | - | 151 | 34.8 | 24.0 | 11.4 | **3.87** |
| Body-J-vjp | 226 | - | 149 | 34.6 | 24.0 | 11.1 | **3.83** |
| COM-J-vjp | 1,080 | - | 684 | 108 | 82.1 | 52.3 | **25.9** |
| Integrate-vjp | 203 | - | 162 | 35.4 | 27.8 | 6.67 | **5.69** |
| Difference-vjp | 257 | - | 190 | 39.2 | 31.5 | 9.96 | **7.19** |
| Interpolate-vjp | 351 | - | 288 | 52.3 | 46.6 | 13.1 | **8.70** |
| RNEA-deriv+CRBA+matvec^T | 8,541 | 9,124 | 5,998 | **1,939** | 2,093 | - | - |
| ABA-deriv+matvec^T | 13,223 | 15,206 | 8,481 | **2,390** | 2,392 | - | - |
| CRBA+FD(2nv)+matvec | 44,408 | - | 23,114 | 5,762 | **5,028** | - | - |
| Minv+FD(2nv)+matvec | 136,196 | - | 64,870 | 11,957 | **10,244** | - | - |
| Integrate-deriv+matvec^T | **545** | - | 2,106 | 1,130 | 1,180 | - | - |
| Difference-deriv+matvec^T | **584** | - | 2,160 | 1,128 | 1,217 | - | - |
| Interpolate-deriv+matvec^T | **652** | - | 2,316 | 1,133 | 1,235 | - | - |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,528 | - | 632 | 116 | 91.0 | 77.3 | **31.9** |
| ABA-vjp | 3,409 | - | 1,404 | 233 | 184 | 178 | **94.6** |
| M-matvec-vjp | 3,075 | - | 1,117 | 198 | 158 | 142 | **57.9** |
| Minv-matvec-vjp | 5,827 | - | 2,410 | 433 | 332 | 245 | **127** |
| Frame-vjp | 398 | - | 208 | 50.1 | 31.0 | 14.7 | **5.57** |
| Frame-J-vjp | 143 | - | 78.1 | 23.1 | 16.1 | 6.02 | **2.56** |
| Body-J-vjp | 141 | - | 77.4 | 23.7 | 16.3 | 5.73 | **2.52** |
| COM-J-vjp | 604 | - | 344 | 65.1 | 45.0 | 27.4 | **12.7** |
| Integrate-vjp | 112 | - | 84.0 | 23.2 | 18.0 | 3.82 | **3.20** |
| Difference-vjp | 136 | - | 99.7 | 25.6 | 19.6 | 4.68 | **3.99** |
| Interpolate-vjp | 194 | - | 152 | 33.2 | 28.0 | 6.18 | **4.80** |
| RNEA-deriv+CRBA+matvec^T | 4,109 | 4,227 | 1,997 | 529 | **517** | - | - |
| ABA-deriv+matvec^T | 5,842 | 6,051 | 2,906 | **642** | 645 | - | - |
| CRBA+FD(2nv)+matvec | 13,311 | - | 6,013 | 1,646 | **1,329** | - | - |
| Minv+FD(2nv)+matvec | 36,866 | - | 17,976 | 3,427 | **2,735** | - | - |
| Integrate-deriv+matvec^T | 201 | - | 368 | 166 | **158** | - | - |
| Difference-deriv+matvec^T | 217 | - | 406 | 173 | **163** | - | - |
| Interpolate-deriv+matvec^T | 255 | - | 455 | 180 | **171** | - | - |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,488 | - | 633 | 117 | 91.1 | 77.3 | **31.9** |
| ABA-vjp | 3,325 | - | 1,397 | 233 | 183 | 178 | **94.7** |
| M-matvec-vjp | 2,996 | - | 1,117 | 195 | 159 | 142 | **57.9** |
| Minv-matvec-vjp | 5,739 | - | 2,405 | 428 | 335 | 244 | **127** |
| Frame-vjp | 378 | - | 207 | 49.3 | 31.1 | 14.7 | **5.58** |
| Frame-J-vjp | 135 | - | 78.8 | 23.4 | 16.2 | 6.05 | **2.56** |
| Body-J-vjp | 134 | - | 77.0 | 23.5 | 16.2 | 5.70 | **2.52** |
| COM-J-vjp | 574 | - | 345 | 65.0 | 45.2 | 27.3 | **12.7** |
| Integrate-vjp | 109 | - | 84.1 | 23.2 | 17.9 | 3.82 | **3.19** |
| Difference-vjp | 134 | - | 100 | 25.3 | 19.6 | 4.68 | **4.00** |
| Interpolate-vjp | 193 | - | 151 | 33.0 | 28.0 | 6.17 | **4.81** |
| RNEA-deriv+CRBA+matvec^T | 4,039 | 4,225 | 2,001 | **522** | 533 | - | - |
| ABA-deriv+matvec^T | 5,679 | 5,962 | 2,887 | **644** | 646 | - | - |
| CRBA+FD(2nv)+matvec | 12,839 | - | 5,978 | 1,618 | **1,327** | - | - |
| Minv+FD(2nv)+matvec | 36,758 | - | 17,676 | 3,428 | **2,748** | - | - |
| Integrate-deriv+matvec^T | 194 | - | 367 | 170 | **158** | - | - |
| Difference-deriv+matvec^T | 213 | - | 407 | 174 | **160** | - | - |
| Interpolate-deriv+matvec^T | 252 | - | 456 | 183 | **171** | - | - |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,500 | - | 632 | 116 | 90.1 | 77.2 | **31.9** |
| ABA-vjp | 3,333 | - | 1,404 | 232 | 183 | 178 | **94.6** |
| M-matvec-vjp | 3,018 | - | 1,118 | 198 | 156 | 142 | **57.9** |
| Minv-matvec-vjp | 5,759 | - | 2,409 | 430 | 332 | 244 | **126** |
| Frame-vjp | 385 | - | 208 | 50.3 | 31.0 | 14.7 | **5.59** |
| Frame-J-vjp | 140 | - | 78.3 | 23.4 | 16.2 | 6.03 | **2.56** |
| Body-J-vjp | 138 | - | 77.5 | 23.3 | 16.3 | 5.71 | **2.52** |
| COM-J-vjp | 592 | - | 344 | 64.8 | 45.1 | 27.3 | **12.7** |
| Integrate-vjp | 108 | - | 84.2 | 23.2 | 17.9 | 3.82 | **3.19** |
| Difference-vjp | 134 | - | 99.7 | 25.3 | 19.6 | 4.68 | **4.00** |
| Interpolate-vjp | 192 | - | 152 | 33.0 | 28.0 | 6.18 | **4.81** |
| RNEA-deriv+CRBA+matvec^T | 4,077 | 4,237 | 2,001 | 529 | **518** | - | - |
| ABA-deriv+matvec^T | 5,706 | 5,945 | 2,911 | 647 | **642** | - | - |
| CRBA+FD(2nv)+matvec | 13,048 | - | 5,993 | 1,610 | **1,326** | - | - |
| Minv+FD(2nv)+matvec | 36,730 | - | 17,785 | 3,418 | **2,753** | - | - |
| Integrate-deriv+matvec^T | 194 | - | 367 | 166 | **158** | - | - |
| Difference-deriv+matvec^T | 213 | - | 405 | 170 | **163** | - | - |
| Interpolate-deriv+matvec^T | 252 | - | 455 | 178 | **171** | - | - |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,160 | - | 469 | 97.2 | 75.5 | 58.2 | **22.4** |
| ABA-vjp | 2,535 | - | 1,049 | 193 | 143 | 135 | **70.0** |
| M-matvec-vjp | 2,332 | - | 836 | 168 | 133 | 106 | **38.7** |
| Minv-matvec-vjp | 4,337 | - | 1,814 | 363 | 271 | 184 | **88.4** |
| Frame-vjp | 814 | - | 410 | 80.7 | 54.8 | 33.1 | **14.1** |
| Frame-J-vjp | 266 | - | 180 | 36.4 | 25.0 | 14.0 | **4.71** |
| Body-J-vjp | 265 | - | 177 | 36.8 | 25.1 | 13.7 | **4.64** |
| COM-J-vjp | 418 | - | 248 | 58.3 | 34.6 | 20.6 | **8.89** |
| Integrate-vjp | 82.1 | - | 63.5 | 19.5 | 15.1 | 3.01 | **2.52** |
| Difference-vjp | 103 | - | 78.2 | 21.4 | 16.9 | 3.67 | **3.11** |
| Interpolate-vjp | 150 | - | 118 | 27.5 | 23.6 | 4.79 | **3.74** |
| RNEA-deriv+CRBA+matvec^T | 3,328 | 3,527 | 1,465 | 368 | **312** | - | - |
| ABA-deriv+matvec^T | 4,638 | 5,123 | 2,137 | 451 | **394** | - | - |
| CRBA+FD(2nv)+matvec | 7,191 | - | 3,325 | 1,024 | **814** | - | - |
| Minv+FD(2nv)+matvec | 20,764 | - | 10,219 | 2,142 | **1,657** | - | - |
| Integrate-deriv+matvec^T | 151 | - | 220 | 94.9 | **87.2** | - | - |
| Difference-deriv+matvec^T | 167 | - | 255 | 101 | **91.9** | - | - |
| Interpolate-deriv+matvec^T | 197 | - | 291 | 111 | **97.5** | - | - |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 5,220 | - | 2,419 | 379 | 309 | 275 | **138** |
| ABA-vjp | 11,928 | - | 5,379 | 805 | 680 | 623 | **372** |
| M-matvec-vjp | 10,317 | - | 4,288 | 654 | 533 | 518 | **265** |
| Minv-matvec-vjp | 19,889 | - | 9,073 | 1,390 | 1,164 | 865 | **539** |
| Frame-vjp | 1,127 | - | 717 | 125 | 94.3 | 46.1 | **20.3** |
| Frame-J-vjp | 383 | - | 291 | 55.3 | 39.8 | 19.2 | **8.71** |
| Body-J-vjp | 384 | - | 288 | 56.3 | 39.7 | 19.1 | **8.67** |
| COM-J-vjp | 1,957 | - | 1,328 | 195 | 154 | 97.8 | **50.6** |
| Integrate-vjp | 369 | - | 310 | 58.6 | 46.7 | 15.7 | **10.4** |
| Difference-vjp | 467 | - | 365 | 66.1 | 54.0 | 20.8 | **13.2** |
| Interpolate-vjp | 630 | - | 544 | 91.0 | 82.6 | 25.0 | **16.7** |
| RNEA-deriv+CRBA+matvec^T | 17,410 | 18,237 | 18,846 | **8,351** | 8,460 | - | - |
| ABA-deriv+matvec^T | 31,176 | 36,552 | 27,679 | 15,401 | **13,851** | - | - |
| CRBA+FD(2nv)+matvec | 147,664 | - | 90,596 | 21,982 | **18,940** | - | - |
| Minv+FD(2nv)+matvec | 461,327 | - | 244,851 | 43,649 | **38,814** | - | - |
| Integrate-deriv+matvec^T | **1,079** | - | 9,052 | 5,532 | 4,587 | - | - |
| Difference-deriv+matvec^T | **1,152** | - | 8,919 | 4,826 | 5,684 | - | - |
| Interpolate-deriv+matvec^T | **1,309** | - | 9,113 | 4,838 | 5,627 | - | - |

</details>
<!-- bench:end family-vjp -->

<!-- bench:begin family-vjp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) |
| Frame-J-vjp | 1.00x (0.99-1.00) | 1.00x (0.99-1.00) | 1.00x (1.00-1.04) | 1.00x (1.00-1.01) |
| Body-J-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.00x (1.00-1.03) |
| COM-J-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) |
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
| FK | 135 | 150 | 80.3 | 19.2 | 16.8 | 8.65 | **2.59** |
| FramePose | 19.7 | 12.1 | 6.41 | 10.3 | 9.26 | 0.88 | **0.54** |
| FK+Frames | 143 | 164 | 86.8 | 32.9 | 27.8 | 9.55 | **3.13** |
| BodyVel | 212 | 254 | 120 | 41.6 | 33.5 | 12.0 | **3.67** |
| FrameVelAll | 16.1 | - | 3.67 | 10.3 | 9.21 | 0.62 | **0.48** |
| FrameVelTarget | 5.50 | 13.4 | 3.74 | 10.1 | 9.24 | 0.65 | **0.52** |
| BodyAcc | 306 | 431 | 158 | 74.4 | 55.4 | 14.8 | **5.71** |
| FrameAccAll | 16.7 | - | 3.57 | 10.3 | 9.22 | 0.62 | **0.50** |
| FrameAccTarget | 5.07 | 13.4 | 3.65 | 10.2 | 9.12 | 0.65 | **0.51** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 277 | 316 | 135 | 27.1 | 22.5 | 13.7 | **4.40** |
| FramePose | 303 | 219 | 194 | 101 | 90.2 | 15.2 | **6.20** |
| FK+Frames | 568 | 533 | 357 | 215 | 234 | 28.9 | **11.5** |
| BodyVel | 393 | 424 | 210 | 53.9 | 54.5 | 19.7 | **8.03** |
| FrameVelAll | 190 | - | 84.0 | 17.7 | 16.0 | 8.57 | **2.89** |
| FrameVelTarget | 5.38 | 13.4 | 4.50 | 10.2 | 9.28 | 0.63 | **0.51** |
| BodyAcc | 516 | 702 | 287 | 111 | 116 | 25.0 | **10.8** |
| FrameAccAll | 190 | - | 84.5 | 17.6 | 16.0 | 8.55 | **2.88** |
| FrameAccTarget | 4.95 | 13.4 | 4.30 | 10.3 | 9.29 | 0.63 | **0.51** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 481 | 599 | 275 | 85.3 | 88.1 | 24.7 | **9.54** |
| FramePose | 592 | 509 | 585 | 418 | 444 | 30.5 | **11.4** |
| FK+Frames | 1,068 | 1,122 | 887 | 635 | 680 | 55.0 | **21.2** |
| BodyVel | 692 | 883 | 491 | 300 | 317 | 35.6 | **15.9** |
| FrameVelAll | 370 | - | 213 | 95.6 | 80.7 | 16.3 | **7.62** |
| FrameVelTarget | 5.27 | 13.4 | 4.59 | 10.2 | 9.21 | 0.65 | **0.51** |
| BodyAcc | 941 | 1,435 | 688 | 474 | 507 | 45.8 | **23.1** |
| FrameAccAll | 369 | - | 214 | 94.6 | 82.1 | 16.3 | **7.67** |
| FrameAccTarget | 4.90 | 13.4 | 4.49 | 10.2 | 9.17 | 0.65 | **0.51** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 292 | 323 | 132 | 27.1 | 22.1 | 13.7 | **4.40** |
| FramePose | 455 | 364 | 361 | 230 | 240 | 23.9 | **8.58** |
| FK+Frames | 737 | 688 | 490 | 361 | 381 | 37.7 | **13.9** |
| BodyVel | 410 | 433 | 206 | 52.5 | 44.3 | 19.7 | **8.05** |
| FrameVelAll | 285 | - | 139 | 23.8 | 21.3 | 12.3 | **5.80** |
| FrameVelTarget | 5.37 | 13.4 | 4.43 | 9.97 | 9.31 | 0.64 | **0.52** |
| BodyAcc | 534 | 701 | 279 | 103 | 97.2 | 25.0 | **10.9** |
| FrameAccAll | 284 | - | 139 | 24.3 | 21.9 | 12.3 | **5.85** |
| FrameAccTarget | 5.19 | 13.4 | 4.32 | 10.4 | 9.26 | 0.64 | **0.52** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 269 | 301 | 132 | 27.0 | 22.0 | 13.7 | **4.40** |
| FramePose | 454 | 349 | 360 | 231 | 238 | 24.0 | **8.59** |
| FK+Frames | 714 | 651 | 490 | 362 | 379 | 37.7 | **13.9** |
| BodyVel | 385 | 413 | 206 | 52.2 | 44.2 | 19.7 | **8.05** |
| FrameVelAll | 284 | - | 140 | 23.9 | 21.6 | 12.3 | **5.79** |
| FrameVelTarget | 5.45 | 13.4 | 4.42 | 10.0 | 9.22 | 0.64 | **0.52** |
| BodyAcc | 510 | 701 | 280 | 102 | 97.1 | 25.0 | **10.8** |
| FrameAccAll | 284 | - | 139 | 24.0 | 21.9 | 12.3 | **5.85** |
| FrameAccTarget | 5.04 | 13.4 | 4.32 | 10.2 | 9.21 | 0.64 | **0.52** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 283 | 312 | 134 | 27.0 | 22.0 | 13.7 | **4.40** |
| FramePose | 454 | 350 | 367 | 231 | 240 | 24.0 | **8.58** |
| FK+Frames | 728 | 663 | 490 | 362 | 377 | 37.7 | **13.9** |
| BodyVel | 400 | 422 | 206 | 51.4 | 44.1 | 19.7 | **8.06** |
| FrameVelAll | 284 | - | 137 | 23.8 | 21.7 | 12.3 | **5.80** |
| FrameVelTarget | 5.45 | 13.4 | 4.44 | 10.1 | 9.17 | 0.64 | **0.52** |
| BodyAcc | 524 | 703 | 279 | 105 | 97.6 | 25.0 | **10.8** |
| FrameAccAll | 284 | - | 139 | 24.1 | 21.9 | 12.3 | **5.85** |
| FrameAccTarget | 5.05 | 13.4 | 4.32 | 10.1 | 9.25 | 0.64 | **0.52** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 173 | 209 | 94.1 | 20.8 | 17.6 | 10.4 | **3.17** |
| FramePose | 202 | 159 | 81.0 | 19.5 | 18.3 | 10.2 | **4.23** |
| FK+Frames | 363 | 370 | 199 | 79.0 | 69.6 | 20.6 | **8.08** |
| BodyVel | 265 | 325 | 145 | 44.4 | 34.4 | 15.1 | **5.54** |
| FrameVelAll | 128 | - | 53.5 | 14.5 | 13.1 | 5.91 | **1.95** |
| FrameVelTarget | 5.26 | 13.4 | 4.28 | 10.2 | 9.21 | 0.65 | **0.52** |
| BodyAcc | 377 | 547 | 194 | 81.8 | 57.8 | 19.1 | **7.71** |
| FrameAccAll | 128 | - | 53.8 | 14.7 | 13.1 | 5.90 | **1.96** |
| FrameAccTarget | 4.93 | 13.4 | 4.27 | 10.3 | 9.22 | 0.65 | **0.52** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 902 | 1,304 | 645 | 383 | 408 | 45.5 | **18.2** |
| FramePose | 953 | 846 | 990 | 842 | 872 | 46.7 | **18.6** |
| FK+Frames | 1,888 | 2,186 | 1,637 | 1,288 | 1,352 | 92.3 | **36.8** |
| BodyVel | 1,307 | 1,794 | 1,100 | 804 | 830 | 66.5 | **29.9** |
| FrameVelAll | 596 | - | 503 | 320 | 327 | 26.2 | **12.3** |
| FrameVelTarget | 5.52 | 13.5 | 4.28 | 10.1 | 9.29 | 0.65 | **0.51** |
| BodyAcc | 1,699 | 2,813 | 1,526 | 1,142 | 1,166 | 85.8 | **43.9** |
| FrameAccAll | 591 | - | 499 | 323 | 326 | 26.3 | **12.2** |
| FrameAccTarget | 5.08 | 13.6 | 4.30 | 10.0 | 9.14 | 0.65 | **0.51** |

</details>
<!-- bench:end family-kinematics -->

<!-- bench:begin family-kinematics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| FK | 1.07x (1.06-1.10) | 1.83x (1.74-2.01) | 2.92x (2.54-4.63) | 3.35x (2.38-4.60) | 20.47x (20.19-20.98) | 32.29x (25.40-37.51) |
| FramePose | 2.07x (1.80-8.24) | 3.69x (3.32-14.92) | 4.55x (3.29-20.88) | 4.53x (3.32-24.29) | 44.95x (42.05-77.00) | 58.88x (56.18-65.11) |
| FK+Frames | 1.14x (1.09-1.18) | 3.02x (1.77-3.08) | 3.15x (2.04-5.70) | 3.10x (2.44-6.79) | 31.27x (21.48-32.27) | 40.86x (33.70-44.14) |
| BodyVel | 1.05x (1.04-1.05) | 1.38x (1.27-1.42) | 2.10x (1.49-2.42) | 2.27x (1.47-3.02) | 9.44x (9.10-9.97) | 12.76x (10.50-18.37) |
| FrameVelAll | 4.96x (4.30-15.62) | 6.62x (5.04-35.72) | 22.55x (6.48-30.18) | 26.56x (6.09-34.40) | 45.91x (44.57-96.82) | 51.17x (48.73-71.91) |
| FrameVelTarget | 75.80x (40.68-240.78) | 54.69x (36.98-269.98) | 13.28x (9.48-94.63) | 13.24x (8.47-105.86) | 141.37x (91.83-421.10) | 90.17x (58.43-272.58) |
| BodyAcc | 1.07x (1.06-1.09) | 1.32x (1.21-1.36) | 1.71x (1.35-2.03) | 1.83x (1.36-2.20) | 7.63x (7.26-8.17) | 9.69x (7.47-12.24) |
| FrameAccAll | 5.67x (4.77-20.89) | 7.69x (5.98-47.51) | 27.75x (7.63-34.29) | 32.22x (7.78-39.74) | 46.67x (44.99-103.60) | 52.19x (48.66-72.22) |
| FrameAccTarget | 106.39x (62.97-342.45) | 73.66x (47.79-364.67) | 18.63x (12.89-128.39) | 19.79x (12.09-144.01) | 149.94x (98.27-450.56) | 95.44x (65.40-299.27) |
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
| JacobianTree | 64.0 | 192 | 23.6 | 11.3 | 10.9 | 2.55 | **1.32** |
| BodyJac-L | 228 | 219 | 139 | 22.2 | 21.5 | 11.7 | **3.77** |
| BodyJac-W | 244 | 271 | 142 | 22.1 | 21.8 | 12.2 | **3.80** |
| FrameJac-L | 231 | 218 | 142 | 22.3 | 21.7 | 11.9 | **3.84** |
| FrameJac-W | 247 | 271 | 145 | 22.7 | 22.0 | 12.4 | **3.87** |
| BodyJac-L-cached | 92.9 | - | 56.6 | 10.5 | 9.32 | 3.54 | **1.51** |
| FrameJac-L-cached | 97.9 | - | 59.5 | 10.8 | 9.51 | 3.79 | **1.61** |
| JacDotTree | 361 | 402 | 223 | 97.9 | 75.9 | 17.1 | **6.05** |
| BodyJacDot-L | 499 | 654 | 225 | 74.5 | 66.6 | 19.4 | **5.88** |
| BodyJacDot-W | 449 | 513 | 215 | 74.0 | 66.1 | 17.5 | **5.79** |
| FrameJacDot-L | 501 | 669 | 227 | 76.0 | 67.7 | 19.6 | **5.91** |
| FrameJacDot-W | 452 | 531 | 216 | 74.5 | 66.3 | 17.7 | **5.83** |
| BodyJacDot-L-cached | 174 | 252 | 94.2 | 16.5 | 13.6 | 5.05 | **1.68** |
| FrameJacDot-L-cached | 179 | 254 | 95.6 | 16.7 | 13.7 | 5.32 | **1.76** |
| JacobianTree-cached | - | **62.8** | - | - | - | - | - |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 98.2 | 351 | 40.5 | 12.7 | 12.2 | 4.98 | **1.90** |
| BodyJac-L | 138 | 120 | 90.4 | 17.0 | 14.9 | 6.17 | **2.31** |
| BodyJac-W | 144 | 141 | 91.9 | 17.3 | 15.0 | 6.39 | **2.32** |
| FrameJac-L | 142 | 119 | 92.7 | 17.7 | 15.1 | 6.64 | **2.39** |
| FrameJac-W | 148 | 140 | 94.2 | 18.5 | 15.2 | 6.86 | **2.39** |
| BodyJac-L-cached | 55.6 | - | 51.9 | 12.3 | 9.77 | 2.14 | **1.16** |
| FrameJac-L-cached | 60.7 | - | 55.1 | 12.5 | 9.93 | 2.39 | **1.25** |
| JacDotTree | 637 | 680 | 546 | 242 | 248 | 29.3 | **11.5** |
| BodyJacDot-L | 540 | 794 | 310 | 111 | 125 | 23.3 | **9.22** |
| BodyJacDot-W | 519 | 735 | 304 | 110 | 124 | 22.5 | **9.19** |
| FrameJacDot-L | 542 | 1,037 | 309 | 111 | 124 | 23.6 | **9.20** |
| FrameJacDot-W | 522 | 975 | 305 | 111 | 124 | 22.8 | **9.18** |
| BodyJacDot-L-cached | 101 | 115 | 71.4 | 14.4 | 11.6 | 2.85 | **1.24** |
| FrameJacDot-L-cached | 106 | 126 | 73.2 | 14.7 | 11.7 | 3.12 | **1.32** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 176 | 704 | 132 | 26.2 | 16.4 | 8.58 | **5.02** |
| BodyJac-L | 229 | 209 | 181 | 31.3 | 26.9 | 11.7 | **4.23** |
| BodyJac-W | 242 | 261 | 183 | 31.5 | 27.1 | 12.1 | **4.25** |
| FrameJac-L | 233 | 207 | 184 | 31.7 | 27.2 | 12.0 | **4.32** |
| FrameJac-W | 246 | 264 | 187 | 32.3 | 27.5 | 12.4 | **4.34** |
| BodyJac-L-cached | 90.8 | - | 104 | 20.4 | 16.3 | 4.95 | **1.72** |
| FrameJac-L-cached | 96.0 | - | 107 | 21.0 | 16.4 | 5.16 | **1.82** |
| JacDotTree | 1,167 | 1,416 | 1,186 | 735 | 735 | 54.1 | **25.0** |
| BodyJacDot-L | 956 | 1,622 | 765 | 502 | 510 | 42.8 | **18.2** |
| BodyJacDot-W | 913 | 1,504 | 756 | 496 | 510 | 41.3 | **18.1** |
| FrameJacDot-L | 960 | 2,170 | 772 | 501 | 509 | 43.1 | **18.2** |
| FrameJacDot-W | 917 | 2,052 | 761 | 498 | 509 | 41.5 | **18.1** |
| BodyJacDot-L-cached | 162 | 223 | 140 | 24.7 | 20.1 | 6.26 | **1.85** |
| FrameJacDot-L-cached | 168 | 227 | 140 | 24.9 | 19.3 | 6.52 | **1.93** |
| JacobianTree-cached | - | **210** | - | - | - | - | - |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.1 | 369 | 40.7 | 13.2 | 11.9 | 4.97 | **1.90** |
| BodyJac-L | 142 | 120 | 90.7 | 16.7 | 14.8 | 6.14 | **2.32** |
| BodyJac-W | 148 | 141 | 92.1 | 17.2 | 14.9 | 6.35 | **2.32** |
| FrameJac-L | 146 | 119 | 92.9 | 17.6 | 15.0 | 6.60 | **2.39** |
| FrameJac-W | 152 | 141 | 94.4 | 18.4 | 15.2 | 6.82 | **2.39** |
| BodyJac-L-cached | 57.2 | - | 51.8 | 12.2 | 9.61 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.4 | - | 55.1 | 12.4 | 9.87 | 2.38 | **1.25** |
| JacDotTree | 639 | 715 | 546 | 280 | 244 | 29.2 | **11.5** |
| BodyJacDot-L | 539 | 835 | 309 | 112 | 111 | 23.4 | **9.21** |
| BodyJacDot-W | 520 | 771 | 307 | 111 | 112 | 22.5 | **9.18** |
| FrameJacDot-L | 543 | 1,207 | 313 | 112 | 111 | 23.6 | **9.20** |
| FrameJacDot-W | 524 | 1,146 | 307 | 112 | 111 | 22.8 | **9.16** |
| BodyJacDot-L-cached | 103 | 115 | 71.7 | 14.6 | 11.5 | 2.87 | **1.24** |
| FrameJacDot-L-cached | 107 | 126 | 73.4 | 14.9 | 11.5 | 3.11 | **1.32** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.5 | 349 | 41.2 | 13.3 | 12.0 | 4.96 | **1.90** |
| BodyJac-L | 136 | 120 | 89.6 | 16.6 | 14.8 | 6.14 | **2.31** |
| BodyJac-W | 142 | 137 | 91.1 | 17.5 | 14.9 | 6.36 | **2.32** |
| FrameJac-L | 141 | 118 | 91.8 | 17.8 | 15.1 | 6.61 | **2.39** |
| FrameJac-W | 148 | 137 | 93.2 | 17.9 | 15.2 | 6.83 | **2.39** |
| BodyJac-L-cached | 57.2 | - | 51.6 | 12.1 | 9.61 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.4 | - | 54.7 | 12.5 | 9.81 | 2.38 | **1.25** |
| JacDotTree | 634 | 676 | 545 | 279 | 242 | 29.2 | **11.5** |
| BodyJacDot-L | 537 | 799 | 304 | 107 | 115 | 23.4 | **9.21** |
| BodyJacDot-W | 516 | 729 | 301 | 106 | 113 | 22.5 | **9.18** |
| FrameJacDot-L | 539 | 1,167 | 305 | 108 | 115 | 23.6 | **9.20** |
| FrameJacDot-W | 521 | 1,107 | 302 | 107 | 114 | 22.7 | **9.16** |
| BodyJacDot-L-cached | 101 | 116 | 71.7 | 14.7 | 11.5 | 2.87 | **1.24** |
| FrameJacDot-L-cached | 106 | 126 | 73.5 | 14.7 | 11.6 | 3.11 | **1.32** |
| JacobianTree-cached | - | **108** | - | - | - | - | - |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 99.6 | 355 | 40.7 | 13.2 | 12.0 | 4.97 | **1.90** |
| BodyJac-L | 143 | 120 | 89.4 | 16.7 | 14.9 | 6.14 | **2.31** |
| BodyJac-W | 150 | 140 | 90.8 | 17.2 | 14.9 | 6.35 | **2.32** |
| FrameJac-L | 149 | 119 | 91.6 | 17.5 | 15.1 | 6.61 | **2.39** |
| FrameJac-W | 153 | 142 | 93.1 | 17.9 | 15.1 | 6.83 | **2.39** |
| BodyJac-L-cached | 57.4 | - | 51.6 | 11.6 | 9.59 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.6 | - | 54.6 | 12.0 | 9.79 | 2.38 | **1.25** |
| JacDotTree | 653 | 684 | 546 | 276 | 244 | 29.2 | **11.5** |
| BodyJacDot-L | 548 | 796 | 305 | 107 | 118 | 23.4 | **9.21** |
| BodyJacDot-W | 529 | 735 | 301 | 106 | 113 | 22.5 | **9.17** |
| FrameJacDot-L | 554 | 1,177 | 305 | 107 | 115 | 23.6 | **9.20** |
| FrameJacDot-W | 533 | 1,118 | 302 | 107 | 114 | 22.8 | **9.17** |
| BodyJacDot-L-cached | 104 | 116 | 71.5 | 14.2 | 11.6 | 2.87 | **1.24** |
| FrameJacDot-L-cached | 107 | 126 | 73.2 | 14.3 | 11.7 | 3.11 | **1.32** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 77.0 | 249 | 30.0 | 11.8 | 11.3 | 3.56 | **1.56** |
| BodyJac-L | 277 | 249 | 159 | 26.3 | 24.1 | 13.4 | **4.43** |
| BodyJac-W | 294 | 340 | 163 | 26.9 | 24.4 | 14.0 | **4.46** |
| FrameJac-L | 279 | 249 | 162 | 26.7 | 24.4 | 13.6 | **4.53** |
| FrameJac-W | 297 | 338 | 166 | 27.2 | 24.7 | 14.2 | **4.56** |
| BodyJac-L-cached | 104 | - | 68.7 | 13.5 | 11.1 | 4.16 | **1.73** |
| FrameJac-L-cached | 110 | - | 72.0 | 13.8 | 11.3 | 4.39 | **1.83** |
| JacDotTree | 456 | 532 | 339 | 139 | 108 | 22.3 | **7.91** |
| BodyJacDot-L | 593 | 822 | 285 | 83.7 | 71.1 | 23.7 | **7.85** |
| BodyJacDot-W | 535 | 653 | 280 | 82.4 | 69.5 | 21.5 | **7.75** |
| FrameJacDot-L | 600 | 980 | 291 | 84.4 | 74.3 | 23.9 | **7.99** |
| FrameJacDot-W | 539 | 829 | 283 | 82.5 | 73.1 | 21.7 | **7.89** |
| BodyJacDot-L-cached | 194 | 290 | 111 | 19.5 | 15.1 | 6.09 | **1.92** |
| FrameJacDot-L-cached | 198 | 289 | 112 | 19.7 | 15.2 | 6.32 | **2.00** |
| JacobianTree-cached | - | **79.0** | - | - | - | - | - |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 326 | 1,424 | 406 | 171 | 163 | 15.4 | **9.09** |
| BodyJac-L | 400 | 397 | 422 | 133 | 141 | 20.6 | **9.54** |
| BodyJac-W | 425 | 512 | 428 | 130 | 141 | 21.4 | **9.57** |
| FrameJac-L | 406 | 398 | 426 | 127 | 143 | 20.9 | **9.64** |
| FrameJac-W | 430 | 513 | 430 | 132 | 142 | 21.7 | **9.69** |
| BodyJac-L-cached | 143 | - | 231 | 48.1 | 38.2 | 8.68 | **3.90** |
| FrameJac-L-cached | 148 | - | 231 | 48.1 | 38.4 | 8.99 | **4.03** |
| JacDotTree | 2,225 | 2,787 | 2,485 | 1,616 | 1,662 | 101 | **48.4** |
| BodyJacDot-L | 1,776 | 3,212 | 1,645 | 1,092 | 1,141 | 81.4 | **35.6** |
| BodyJacDot-W | 1,695 | 2,999 | 1,630 | 1,091 | 1,145 | 78.7 | **35.5** |
| FrameJacDot-L | 1,788 | 4,085 | 1,662 | 1,091 | 1,143 | 81.8 | **35.8** |
| FrameJacDot-W | 1,701 | 3,848 | 1,639 | 1,089 | 1,140 | 79.1 | **35.7** |
| BodyJacDot-L-cached | 261 | 400 | 409 | 82.6 | 58.4 | 11.8 | **4.29** |
| FrameJacDot-L-cached | 268 | 399 | 406 | 83.0 | 58.2 | 12.0 | **4.34** |
| JacobianTree-cached | - | **397** | - | - | - | - | - |

</details>
<!-- bench:end family-jacobian -->

<!-- bench:begin family-jacobian-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| JacobianTree | 3.73x (2.97-3.82) | 4.60x (2.82-4.79) | 4.41x (3.50-12.04) | 4.50x (3.57-19.74) | 15.89x (15.32-18.43) | 19.44x (14.09-20.33) |
| BodyJac-L | 1.03x (1.01-1.05) | 1.34x (1.10-1.63) | 3.02x (1.80-5.31) | 3.08x (1.86-6.21) | 27.01x (9.60-27.33) | 39.59x (16.55-41.08) |
| BodyJac-W | 1.03x (1.01-1.05) | 1.34x (1.10-1.62) | 2.94x (1.85-5.15) | 3.08x (1.85-6.16) | 26.10x (9.23-26.46) | 39.40x (16.43-41.11) |
| FrameJac-L | 1.03x (1.01-1.04) | 1.34x (1.10-1.61) | 2.95x (1.86-5.10) | 3.05x (1.83-6.03) | 25.39x (9.46-26.54) | 38.52x (16.25-39.83) |
| FrameJac-W | 1.03x (1.01-1.04) | 1.34x (1.10-1.60) | 2.90x (1.84-5.11) | 3.03x (1.82-5.93) | 24.70x (9.11-25.62) | 38.38x (16.13-39.79) |
| JacDotTree | 1.01x (1.01-1.01) | 0.93x (0.92-0.99) | 1.06x (0.97-1.28) | 1.32x (1.08-1.35) | 2.97x (2.93-3.07) | 3.69x (3.12-4.37) |
| BodyJacDot-L | 1.01x (1.01-1.02) | 1.08x (1.01-1.11) | 1.23x (1.10-1.41) | 1.25x (1.11-1.41) | 7.86x (6.22-7.94) | 11.02x (8.92-11.05) |
| BodyJacDot-W | 1.01x (1.01-1.02) | 1.07x (1.00-1.11) | 1.24x (1.09-1.41) | 1.26x (1.11-1.42) | 8.11x (6.78-8.19) | 11.07x (8.94-11.24) |
| FrameJacDot-L | 1.01x (1.00-1.01) | 1.08x (1.00-1.11) | 1.23x (1.08-1.40) | 1.26x (1.10-1.41) | 7.79x (6.14-7.86) | 11.03x (8.88-11.13) |
| FrameJacDot-W | 1.01x (1.01-1.02) | 1.07x (0.99-1.12) | 1.23x (1.08-1.40) | 1.26x (1.11-1.43) | 8.06x (6.72-8.10) | 11.08x (8.90-11.17) |
<!-- bench:end family-jacobian-end-to-end -->

With the forward kinematics against with the poses cached, body Jacobian (local), ns per
robot:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 228 / 92.9 | 139 / 56.6 | 22.2 / 10.5 | 21.5 / 9.32 | 11.7 / 3.54 | 3.77 / 1.51 |
| A1 / neutral | 138 / 55.6 | 90.4 / 51.9 | 17.0 / 12.3 | 14.9 / 9.77 | 6.17 / 2.14 | 2.31 / 1.16 |
| G1 / neutral | 229 / 90.8 | 181 / 104 | 31.3 / 20.4 | 26.9 / 16.3 | 11.7 / 4.95 | 4.23 / 1.72 |
| Go2 / neutral | 142 / 57.2 | 90.7 / 51.8 | 16.7 / 12.2 | 14.8 / 9.61 | 6.14 / 2.14 | 2.32 / 1.16 |
| Go2 / standing | 136 / 57.2 | 89.6 / 51.6 | 16.6 / 12.1 | 14.8 / 9.61 | 6.14 / 2.14 | 2.31 / 1.16 |
| Go2 / crouched | 143 / 57.4 | 89.4 / 51.6 | 16.7 / 11.6 | 14.9 / 9.59 | 6.14 / 2.14 | 2.31 / 1.16 |
| Panda / neutral | 277 / 104 | 159 / 68.7 | 26.3 / 13.5 | 24.1 / 11.1 | 13.4 / 4.16 | 4.43 / 1.73 |
| Talos / neutral | 400 / 143 | 422 / 231 | 133 / 48.1 | 141 / 38.2 | 20.6 / 8.68 | 9.54 / 3.90 |
<!-- bench:end jacobian-cached -->

Frame Jacobian (local), the same:

<!-- bench:begin frame-jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 231 / 97.9 | 142 / 59.5 | 22.3 / 10.8 | 21.7 / 9.51 | 11.9 / 3.79 | 3.84 / 1.61 |
| A1 / neutral | 142 / 60.7 | 92.7 / 55.1 | 17.7 / 12.5 | 15.1 / 9.93 | 6.64 / 2.39 | 2.39 / 1.25 |
| G1 / neutral | 233 / 96.0 | 184 / 107 | 31.7 / 21.0 | 27.2 / 16.4 | 12.0 / 5.16 | 4.32 / 1.82 |
| Go2 / neutral | 146 / 62.4 | 92.9 / 55.1 | 17.6 / 12.4 | 15.0 / 9.87 | 6.60 / 2.38 | 2.39 / 1.25 |
| Go2 / standing | 141 / 62.4 | 91.8 / 54.7 | 17.8 / 12.5 | 15.1 / 9.81 | 6.61 / 2.38 | 2.39 / 1.25 |
| Go2 / crouched | 149 / 62.6 | 91.6 / 54.6 | 17.5 / 12.0 | 15.1 / 9.79 | 6.61 / 2.38 | 2.39 / 1.25 |
| Panda / neutral | 279 / 110 | 162 / 72.0 | 26.7 / 13.8 | 24.4 / 11.3 | 13.6 / 4.39 | 4.53 / 1.83 |
| Talos / neutral | 406 / 148 | 426 / 231 | 127 / 48.1 | 143 / 38.4 | 20.9 / 8.99 | 9.64 / 4.03 |
<!-- bench:end frame-jacobian-cached -->

Body Jacobian derivative (local), with the kinematics against with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD 1T with kinematics / cached | SIMD 8T with kinematics / cached | SIMD 16T with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 499 / 174 | 225 / 94.2 | 74.5 / 16.5 | 66.6 / 13.6 | 19.4 / 5.05 | 5.88 / 1.68 |
| A1 / neutral | 540 / 101 | 310 / 71.4 | 111 / 14.4 | 125 / 11.6 | 23.3 / 2.85 | 9.22 / 1.24 |
| G1 / neutral | 956 / 162 | 765 / 140 | 502 / 24.7 | 510 / 20.1 | 42.8 / 6.26 | 18.2 / 1.85 |
| Go2 / neutral | 539 / 103 | 309 / 71.7 | 112 / 14.6 | 111 / 11.5 | 23.4 / 2.87 | 9.21 / 1.24 |
| Go2 / standing | 537 / 101 | 304 / 71.7 | 107 / 14.7 | 115 / 11.5 | 23.4 / 2.87 | 9.21 / 1.24 |
| Go2 / crouched | 548 / 104 | 305 / 71.5 | 107 / 14.2 | 118 / 11.6 | 23.4 / 2.87 | 9.21 / 1.24 |
| Panda / neutral | 593 / 194 | 285 / 111 | 83.7 / 19.5 | 71.1 / 15.1 | 23.7 / 6.09 | 7.85 / 1.92 |
| Talos / neutral | 1,776 / 261 | 1,645 / 409 | 1,092 / 82.6 | 1,141 / 58.4 | 81.4 / 11.8 | 35.6 / 4.29 |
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
| COM | 179 | 201 | 92.8 | 33.7 | 31.5 | 9.15 | **2.84** |
| COM-state | 396 | 548 | 197 | 112 | 102 | 18.1 | **6.34** |
| COM-Jac | 285 | 279 | 139 | 38.0 | 34.0 | 12.6 | **4.11** |
| COM-JacDot | 498 | 1,032 | 222 | 73.7 | 62.7 | 20.0 | **6.45** |
| COM-JacDot-cached | 161 | - | 98.0 | 18.0 | 16.0 | 7.31 | **3.18** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 349 | 380 | 158 | 41.3 | 36.4 | 14.8 | **4.81** |
| COM-state | 656 | 894 | 383 | 177 | 196 | 30.6 | **12.1** |
| COM-Jac | 512 | 525 | 239 | 51.8 | 40.4 | 21.0 | **8.80** |
| COM-JacDot | 867 | 1,747 | 436 | 179 | 207 | 35.4 | **12.8** |
| COM-JacDot-cached | 256 | - | 253 | 64.9 | 55.5 | 12.6 | **6.99** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 625 | 731 | 341 | 101 | 109 | 27.9 | **11.0** |
| COM-state | 1,196 | 1,821 | 937 | 655 | 684 | 56.2 | **25.3** |
| COM-Jac | 958 | 1,026 | 547 | 223 | 249 | 44.7 | **17.7** |
| COM-JacDot | 1,631 | 3,452 | 973 | 610 | 650 | 68.7 | **31.3** |
| COM-JacDot-cached | 480 | - | 597 | 241 | 241 | 26.5 | **16.0** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 351 | 394 | 159 | 41.4 | 36.3 | 14.8 | **4.84** |
| COM-state | 657 | 901 | 384 | 176 | 189 | 30.7 | **12.2** |
| COM-Jac | 521 | 543 | 239 | 51.2 | 40.4 | 20.9 | **8.83** |
| COM-JacDot | 874 | 1,750 | 436 | 177 | 206 | 35.3 | **12.9** |
| COM-JacDot-cached | 259 | - | 251 | 64.5 | 45.2 | 12.6 | **6.92** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 343 | 375 | 157 | 41.2 | 36.4 | 14.8 | **4.84** |
| COM-state | 652 | 893 | 378 | 173 | 197 | 30.6 | **12.2** |
| COM-Jac | 511 | 518 | 235 | 49.7 | 40.5 | 20.9 | **8.83** |
| COM-JacDot | 867 | 1,746 | 432 | 176 | 208 | 35.4 | **12.9** |
| COM-JacDot-cached | 252 | - | 251 | 64.4 | 45.8 | 12.6 | **6.92** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 360 | 384 | 156 | 41.4 | 36.2 | 14.8 | **4.84** |
| COM-state | 665 | 899 | 380 | 174 | 188 | 30.6 | **12.2** |
| COM-Jac | 525 | 534 | 236 | 51.3 | 40.4 | 20.9 | **8.84** |
| COM-JacDot | 881 | 1,743 | 431 | 177 | 207 | 35.4 | **12.9** |
| COM-JacDot-cached | 253 | - | 251 | 65.4 | 45.7 | 12.6 | **6.93** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 229 | 273 | 112 | 35.2 | 34.4 | 11.2 | **3.48** |
| COM-state | 483 | 694 | 256 | 119 | 95.4 | 23.2 | **8.66** |
| COM-Jac | 366 | 389 | 171 | 43.1 | 38.6 | 15.8 | **5.33** |
| COM-JacDot | 630 | 1,332 | 292 | 84.4 | 84.4 | 26.2 | **9.08** |
| COM-JacDot-cached | 200 | - | 156 | 30.1 | 21.0 | 9.56 | **4.95** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 1,184 | 1,564 | 841 | 441 | 470 | 51.7 | **22.2** |
| COM-state | 2,206 | 3,525 | 1,952 | 1,429 | 1,490 | 106 | **47.8** |
| COM-Jac | 1,831 | 2,121 | 1,142 | 668 | 728 | 87.6 | **43.2** |
| COM-JacDot | 3,117 | 6,805 | 2,022 | 1,312 | 1,410 | 132 | **64.8** |
| COM-JacDot-cached | 923 | - | 1,180 | 570 | 588 | 52.9 | **35.2** |

</details>
<!-- bench:end family-center_of_mass -->

<!-- bench:begin family-center_of_mass-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| COM | 1.04x (1.02-1.05) | 1.06x (1.03-1.16) | 1.26x (1.18-1.67) | 1.34x (1.24-1.54) | 5.35x (4.91-5.62) | 8.28x (5.80-9.46) |
| COM-state | 1.02x (1.02-1.03) | 1.04x (0.99-1.06) | 1.11x (1.07-1.15) | 1.09x (1.03-1.31) | 3.53x (3.03-4.04) | 4.47x (3.38-6.03) |
| COM-Jac | 1.03x (1.02-1.03) | 1.06x (1.04-1.06) | 1.26x (1.16-1.39) | 1.36x (1.23-1.41) | 6.69x (5.27-6.96) | 8.30x (5.69-10.60) |
| COM-JacDot | 1.02x (1.01-1.03) | 1.05x (1.00-1.06) | 1.17x (1.09-1.20) | 1.15x (1.08-1.23) | 4.37x (3.84-4.71) | 6.06x (4.13-7.20) |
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
| NLE | 411 | 696 | 168 | 41.7 | 30.9 | 18.3 | **5.50** |
| NLE-jvp | 972 | - | 394 | 95.6 | 63.1 | 42.6 | **12.9** |
| NLE-vjp | 942 | - | 371 | 111 | 72.9 | 43.6 | **15.2** |
| Gravity | 227 | 393 | 116 | 32.2 | 22.1 | 11.6 | **4.11** |
| Gravity-jvp | 528 | - | 230 | 68.5 | 39.7 | 24.2 | **7.44** |
| Gravity-vjp | 444 | - | 199 | 53.4 | 32.1 | 20.8 | **7.22** |
| PE | 233 | 167 | 95.7 | 31.1 | 20.3 | 10.9 | **3.74** |
| KE | 203 | 405 | 111 | 28.6 | 20.7 | 10.2 | **3.42** |
| KE-grad | 361 | - | 164 | 45.4 | 28.9 | 15.3 | **5.62** |
| Coriolis | 1,792 | 1,476 | 698 | 115 | 91.8 | 190 | **88.5** |
| Coriolis-jvp | 4,899 | - | 1,909 | 362 | 285 | 452 | **223** |
| Coriolis-vjp | 3,727 | - | 1,765 | 267 | 232 | 297 | **147** |
| AG-vjp | 1,891 | - | 977 | 173 | 135 | 155 | **78.3** |
| dAG-jvp | 4,770 | - | 1,842 | 319 | 260 | 434 | **211** |
| dAG-vjp | 3,788 | - | 1,753 | 269 | 232 | 283 | **148** |
| Coriolis-mv | 545 | - | 208 | 48.2 | 33.1 | 23.1 | **6.26** |
| Coriolis-tmv | 527 | - | 217 | 50.4 | 34.5 | 23.8 | **6.62** |
| Coriolis-mv-jvp | 1,558 | - | 514 | 107 | 74.0 | 55.7 | **15.5** |
| Coriolis-mv-vjp | 1,619 | - | 571 | 122 | 80.4 | 56.5 | **18.0** |
| Coriolis-tmv-jvp | 1,404 | - | 474 | 99.6 | 67.0 | 48.8 | **14.8** |
| Coriolis-tmv-vjp | 1,619 | - | 570 | 123 | 80.4 | 56.6 | **18.0** |
| CMM | 392 | 422 | 155 | 45.0 | 29.9 | 16.1 | **4.91** |
| CMM-jvp | 589 | - | 251 | 69.3 | 39.6 | 24.3 | **9.28** |
| CMM-vjp | 883 | - | 347 | 98.2 | 57.3 | 34.7 | **11.1** |
| CMM-rate | 706 | 820 | 256 | 79.3 | 45.9 | 27.3 | **8.64** |
| CMM-rate-jvp | 1,046 | - | 422 | 113 | 68.7 | 47.4 | **15.2** |
| CMM-rate-vjp | 1,205 | - | 468 | 135 | 77.4 | 51.2 | **16.6** |
| AG | 640 | 384 | 388 | 124 | 68.0 | 46.4 | **34.2** |
| AG-tmv | 371 | - | 154 | 45.9 | 28.1 | 15.8 | **5.12** |
| AG-tmv-jvp | 810 | - | 336 | 98.2 | 54.9 | 33.4 | **10.4** |
| AG-tmv-vjp | 884 | - | 348 | 101 | 56.8 | 34.8 | **10.8** |
| dAG | 997 | 1,023 | 513 | 155 | 86.6 | 61.3 | **41.4** |
| dAG-mv | 566 | - | 231 | 64.1 | 40.8 | 23.5 | **8.59** |
| dAG-tmv | 670 | - | 274 | 77.3 | 48.7 | 28.1 | **8.60** |
| dAG-mv-jvp | 1,413 | - | 529 | 130 | 79.6 | 52.8 | **17.7** |
| dAG-mv-vjp | 1,948 | - | 724 | 173 | 112 | 69.4 | **24.7** |
| dAG-tmv-jvp | 2,079 | - | 772 | 185 | 110 | 74.9 | **24.8** |
| dAG-tmv-vjp | 1,948 | - | 724 | 175 | 112 | 69.4 | **24.5** |
| Centroidal-deriv | 1,817 | 2,411 | 1,140 | 330 | 173 | 88.4 | **43.5** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 666 | 1,222 | 273 | 52.1 | 37.9 | 31.9 | **11.2** |
| NLE-jvp | 1,580 | - | 650 | 120 | 86.9 | 73.4 | **26.4** |
| NLE-vjp | 1,534 | - | 627 | 122 | 89.0 | 74.8 | **29.8** |
| Gravity | 402 | 686 | 193 | 41.5 | 28.9 | 19.5 | **7.13** |
| Gravity-jvp | 907 | - | 386 | 84.7 | 55.4 | 41.5 | **15.8** |
| Gravity-vjp | 790 | - | 344 | 66.3 | 46.0 | 35.4 | **14.4** |
| PE | 389 | 340 | 156 | 37.8 | 25.5 | 20.1 | **6.67** |
| KE | 374 | 680 | 184 | 37.6 | 27.1 | 17.2 | **6.27** |
| KE-grad | 649 | - | 281 | 57.6 | 40.3 | 25.9 | **10.1** |
| Coriolis | 2,987 | 2,499 | 1,188 | 178 | 151 | 267 | **129** |
| Coriolis-jvp | 8,143 | - | 3,004 | 518 | 455 | 633 | **309** |
| Coriolis-vjp | 6,166 | - | 2,834 | 403 | 367 | 427 | **227** |
| AG-vjp | 3,233 | - | 1,680 | 253 | 220 | 236 | **124** |
| dAG-jvp | 8,227 | - | 3,138 | 527 | 442 | 634 | **310** |
| dAG-vjp | 6,491 | - | 2,998 | 429 | 386 | 425 | **231** |
| Coriolis-mv | 935 | - | 348 | 65.0 | 46.8 | 38.5 | **13.0** |
| Coriolis-tmv | 908 | - | 364 | 67.3 | 49.7 | 39.7 | **13.9** |
| Coriolis-mv-jvp | 2,605 | - | 874 | 151 | 112 | 92.3 | **28.2** |
| Coriolis-mv-vjp | 2,706 | - | 963 | 163 | 122 | 94.6 | **34.2** |
| Coriolis-tmv-jvp | 2,369 | - | 796 | 138 | 102 | 81.3 | **26.2** |
| Coriolis-tmv-vjp | 2,707 | - | 961 | 165 | 122 | 94.6 | **34.2** |
| CMM | 626 | 708 | 256 | 56.8 | 37.3 | 28.4 | **10.2** |
| CMM-jvp | 992 | - | 423 | 90.2 | 56.4 | 42.1 | **17.1** |
| CMM-vjp | 1,437 | - | 577 | 117 | 77.2 | 61.9 | **21.3** |
| CMM-rate | 1,079 | 1,361 | 416 | 88.0 | 56.2 | 48.1 | **16.9** |
| CMM-rate-jvp | 1,666 | - | 681 | 133 | 91.6 | 82.0 | **32.5** |
| CMM-rate-vjp | 1,919 | - | 772 | 161 | 102 | 89.3 | **34.0** |
| AG | 1,095 | 718 | 675 | 152 | 98.0 | 77.7 | **58.5** |
| AG-tmv | 602 | - | 251 | 48.9 | 36.5 | 27.4 | **9.25** |
| AG-tmv-jvp | 1,336 | - | 561 | 113 | 75.9 | 59.4 | **21.6** |
| AG-tmv-vjp | 1,437 | - | 581 | 113 | 77.0 | 61.8 | **21.6** |
| dAG | 1,715 | 1,723 | 877 | 207 | 129 | 106 | **69.3** |
| dAG-mv | 950 | - | 390 | 80.8 | 53.4 | 40.8 | **15.7** |
| dAG-tmv | 1,127 | - | 462 | 96.4 | 63.3 | 49.9 | **17.8** |
| dAG-mv-jvp | 2,351 | - | 894 | 174 | 114 | 90.7 | **33.8** |
| dAG-mv-vjp | 3,229 | - | 1,229 | 228 | 159 | 121 | **46.3** |
| dAG-tmv-jvp | 3,465 | - | 1,316 | 248 | 163 | 132 | **48.0** |
| dAG-tmv-vjp | 3,220 | - | 1,230 | 228 | 159 | 121 | **46.4** |
| Centroidal-deriv | 3,064 | 4,103 | 1,970 | 464 | 254 | 151 | **77.9** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 1,236 | 2,391 | 522 | 84.0 | 65.7 | 59.4 | **25.0** |
| NLE-jvp | 2,926 | - | 1,233 | 199 | 157 | 137 | **59.5** |
| NLE-vjp | 2,872 | - | 1,199 | 196 | 152 | 140 | **68.2** |
| Gravity | 711 | 1,401 | 375 | 61.2 | 49.7 | 37.2 | **16.7** |
| Gravity-jvp | 1,666 | - | 757 | 129 | 98.0 | 80.0 | **32.6** |
| Gravity-vjp | 1,431 | - | 651 | 107 | 84.0 | 66.9 | **28.8** |
| PE | 718 | 646 | 310 | 55.6 | 42.9 | 44.4 | **17.5** |
| KE | 647 | 1,397 | 352 | 57.5 | 46.1 | 32.3 | **14.5** |
| KE-grad | 1,169 | - | 538 | 92.2 | 70.8 | 49.3 | **23.4** |
| Coriolis | 5,903 | 5,153 | 2,685 | 474 | 509 | 636 | **329** |
| Coriolis-jvp | 16,127 | - | 6,633 | 1,347 | 1,177 | 1,486 | **759** |
| Coriolis-vjp | 12,215 | - | 5,802 | 817 | 749 | 979 | **545** |
| AG-vjp | 6,190 | - | 3,242 | 466 | 425 | 509 | **292** |
| dAG-jvp | 15,709 | - | 6,219 | 1,026 | 885 | 1,438 | **730** |
| dAG-vjp | 12,454 | - | 5,840 | 823 | 759 | 943 | **548** |
| Coriolis-mv | 1,684 | - | 658 | 105 | 83.5 | 71.6 | **24.8** |
| Coriolis-tmv | 1,655 | - | 694 | 109 | 89.1 | 74.4 | **27.8** |
| Coriolis-mv-jvp | 4,836 | - | 1,655 | 256 | 209 | 171 | **55.0** |
| Coriolis-mv-vjp | 5,047 | - | 1,829 | 281 | 229 | 176 | **67.8** |
| Coriolis-tmv-jvp | 4,346 | - | 1,503 | 226 | 192 | 150 | **51.3** |
| Coriolis-tmv-vjp | 5,035 | - | 1,829 | 281 | 228 | 176 | **67.8** |
| CMM | 1,171 | 1,418 | 501 | 81.0 | 66.1 | 58.8 | **23.8** |
| CMM-jvp | 1,814 | - | 813 | 133 | 104 | 83.5 | **37.7** |
| CMM-vjp | 2,685 | - | 1,126 | 187 | 144 | 124 | **51.7** |
| CMM-rate | 2,072 | 2,671 | 807 | 131 | 102 | 95.8 | **43.2** |
| CMM-rate-jvp | 3,092 | - | 1,271 | 208 | 166 | 157 | **74.0** |
| CMM-rate-vjp | 3,642 | - | 1,492 | 243 | 186 | 173 | **82.9** |
| AG | 2,117 | 1,410 | 1,272 | 260 | 185 | 150 | **122** |
| AG-tmv | 1,128 | - | 483 | 78.8 | 64.5 | 56.3 | **22.6** |
| AG-tmv-jvp | 2,503 | - | 1,097 | 179 | 139 | 119 | **51.7** |
| AG-tmv-vjp | 2,719 | - | 1,120 | 181 | 143 | 124 | **51.7** |
| dAG | 3,271 | 3,442 | 1,660 | 350 | 246 | 204 | **143** |
| dAG-mv | 1,740 | - | 757 | 125 | 95.7 | 81.0 | **35.5** |
| dAG-tmv | 2,091 | - | 897 | 148 | 115 | 99.8 | **42.8** |
| dAG-mv-jvp | 4,371 | - | 1,687 | 272 | 215 | 176 | **72.0** |
| dAG-mv-vjp | 6,109 | - | 2,371 | 376 | 301 | 238 | **103** |
| dAG-tmv-jvp | 6,534 | - | 2,502 | 397 | 310 | 256 | **106** |
| dAG-tmv-vjp | 6,103 | - | 2,372 | 380 | 303 | 238 | **103** |
| Centroidal-deriv | 5,895 | 8,281 | 3,811 | 789 | 503 | 291 | **156** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 674 | 1,188 | 275 | 52.3 | 38.3 | 31.9 | **11.1** |
| NLE-jvp | 1,602 | - | 651 | 117 | 86.3 | 73.4 | **26.4** |
| NLE-vjp | 1,561 | - | 621 | 121 | 88.8 | 74.7 | **29.7** |
| Gravity | 407 | 692 | 194 | 40.6 | 29.2 | 19.5 | **7.07** |
| Gravity-jvp | 912 | - | 387 | 85.2 | 56.0 | 41.5 | **15.8** |
| Gravity-vjp | 786 | - | 343 | 67.2 | 46.1 | 35.6 | **14.2** |
| PE | 393 | 347 | 159 | 36.4 | 26.0 | 20.1 | **6.67** |
| KE | 377 | 678 | 185 | 37.3 | 27.4 | 17.2 | **6.27** |
| KE-grad | 655 | - | 281 | 56.9 | 40.7 | 25.9 | **10.2** |
| Coriolis | 3,016 | 2,456 | 1,182 | 177 | 151 | 269 | **129** |
| Coriolis-jvp | 8,174 | - | 2,990 | 517 | 458 | 633 | **310** |
| Coriolis-vjp | 6,186 | - | 2,825 | 403 | 367 | 428 | **226** |
| AG-vjp | 3,281 | - | 1,671 | 252 | 221 | 235 | **124** |
| dAG-jvp | 8,295 | - | 3,153 | 522 | 439 | 633 | **311** |
| dAG-vjp | 6,503 | - | 2,978 | 429 | 388 | 428 | **229** |
| Coriolis-mv | 948 | - | 350 | 65.4 | 47.3 | 38.5 | **13.0** |
| Coriolis-tmv | 911 | - | 364 | 66.3 | 49.8 | 39.8 | **13.8** |
| Coriolis-mv-jvp | 2,610 | - | 872 | 153 | 112 | 92.3 | **28.2** |
| Coriolis-mv-vjp | 2,724 | - | 965 | 166 | 122 | 94.7 | **34.3** |
| Coriolis-tmv-jvp | 2,350 | - | 800 | 136 | 103 | 81.0 | **26.1** |
| Coriolis-tmv-vjp | 2,718 | - | 958 | 164 | 121 | 94.5 | **34.2** |
| CMM | 632 | 703 | 256 | 56.7 | 37.2 | 28.4 | **10.0** |
| CMM-jvp | 996 | - | 423 | 90.6 | 56.6 | 42.1 | **16.9** |
| CMM-vjp | 1,425 | - | 574 | 120 | 77.1 | 61.9 | **21.3** |
| CMM-rate | 1,078 | 1,376 | 420 | 89.6 | 56.6 | 48.1 | **16.8** |
| CMM-rate-jvp | 1,653 | - | 682 | 132 | 91.8 | 82.1 | **32.8** |
| CMM-rate-vjp | 1,892 | - | 762 | 156 | 102 | 89.6 | **33.7** |
| AG | 1,066 | 715 | 674 | 153 | 98.9 | 77.8 | **58.8** |
| AG-tmv | 595 | - | 253 | 51.1 | 36.4 | 27.4 | **9.20** |
| AG-tmv-jvp | 1,310 | - | 559 | 111 | 75.3 | 59.5 | **21.7** |
| AG-tmv-vjp | 1,410 | - | 578 | 113 | 76.8 | 61.9 | **21.5** |
| dAG | 1,683 | 1,710 | 879 | 203 | 131 | 106 | **69.3** |
| dAG-mv | 936 | - | 393 | 82.8 | 53.2 | 40.8 | **15.7** |
| dAG-tmv | 1,101 | - | 460 | 99.6 | 62.7 | 50.0 | **17.8** |
| dAG-mv-jvp | 2,302 | - | 889 | 172 | 114 | 90.6 | **33.9** |
| dAG-mv-vjp | 3,165 | - | 1,230 | 227 | 158 | 121 | **46.6** |
| dAG-tmv-jvp | 3,393 | - | 1,295 | 243 | 162 | 132 | **48.4** |
| dAG-tmv-vjp | 3,162 | - | 1,232 | 227 | 160 | 121 | **46.7** |
| Centroidal-deriv | 3,018 | 4,009 | 1,980 | 466 | 253 | 150 | **77.6** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 648 | 1,142 | 275 | 52.0 | 38.1 | 31.9 | **11.1** |
| NLE-jvp | 1,545 | - | 650 | 117 | 86.8 | 73.4 | **26.4** |
| NLE-vjp | 1,519 | - | 622 | 119 | 88.1 | 74.8 | **29.7** |
| Gravity | 386 | 646 | 195 | 40.0 | 29.1 | 19.5 | **7.07** |
| Gravity-jvp | 890 | - | 389 | 85.1 | 55.9 | 41.5 | **15.8** |
| Gravity-vjp | 769 | - | 343 | 66.7 | 46.5 | 35.6 | **14.2** |
| PE | 373 | 311 | 158 | 37.0 | 25.3 | 20.1 | **6.65** |
| KE | 356 | 630 | 184 | 37.5 | 27.5 | 17.2 | **6.24** |
| KE-grad | 624 | - | 281 | 57.0 | 40.7 | 25.9 | **10.2** |
| Coriolis | 2,922 | 2,332 | 1,184 | 177 | 151 | 269 | **128** |
| Coriolis-jvp | 8,025 | - | 2,990 | 518 | 460 | 634 | **310** |
| Coriolis-vjp | 6,065 | - | 2,812 | 404 | 368 | 429 | **227** |
| AG-vjp | 3,185 | - | 1,674 | 252 | 222 | 236 | **124** |
| dAG-jvp | 8,086 | - | 3,146 | 531 | 439 | 633 | **310** |
| dAG-vjp | 6,359 | - | 2,999 | 428 | 389 | 428 | **229** |
| Coriolis-mv | 908 | - | 348 | 66.2 | 47.2 | 38.5 | **13.0** |
| Coriolis-tmv | 890 | - | 365 | 68.8 | 50.3 | 39.8 | **13.7** |
| Coriolis-mv-jvp | 2,545 | - | 872 | 152 | 114 | 92.2 | **28.2** |
| Coriolis-mv-vjp | 2,649 | - | 959 | 165 | 123 | 94.6 | **34.3** |
| Coriolis-tmv-jvp | 2,299 | - | 795 | 138 | 104 | 81.0 | **26.2** |
| Coriolis-tmv-vjp | 2,615 | - | 957 | 167 | 124 | 94.8 | **34.2** |
| CMM | 599 | 652 | 255 | 56.6 | 38.5 | 28.4 | **10.1** |
| CMM-jvp | 943 | - | 422 | 89.1 | 57.7 | 42.2 | **16.9** |
| CMM-vjp | 1,405 | - | 578 | 120 | 79.5 | 61.8 | **21.3** |
| CMM-rate | 1,039 | 1,277 | 419 | 88.1 | 57.7 | 48.1 | **16.9** |
| CMM-rate-jvp | 1,599 | - | 681 | 132 | 93.6 | 82.0 | **32.8** |
| CMM-rate-vjp | 1,860 | - | 768 | 156 | 103 | 89.5 | **33.7** |
| AG | 1,037 | 665 | 681 | 150 | 99.4 | 77.1 | **58.6** |
| AG-tmv | 573 | - | 254 | 48.1 | 37.6 | 27.4 | **9.21** |
| AG-tmv-jvp | 1,291 | - | 560 | 116 | 77.2 | 59.5 | **21.7** |
| AG-tmv-vjp | 1,405 | - | 581 | 116 | 79.1 | 61.9 | **21.5** |
| dAG | 1,644 | 1,613 | 881 | 206 | 132 | 106 | **69.5** |
| dAG-mv | 905 | - | 389 | 83.4 | 54.0 | 40.7 | **15.7** |
| dAG-tmv | 1,070 | - | 460 | 98.1 | 64.9 | 49.9 | **17.8** |
| dAG-mv-jvp | 2,237 | - | 890 | 174 | 116 | 90.5 | **33.9** |
| dAG-mv-vjp | 3,041 | - | 1,240 | 229 | 161 | 121 | **46.6** |
| dAG-tmv-jvp | 3,259 | - | 1,300 | 247 | 166 | 131 | **48.4** |
| dAG-tmv-vjp | 3,040 | - | 1,239 | 229 | 161 | 122 | **46.7** |
| Centroidal-deriv | 2,881 | 3,868 | 1,982 | 467 | 255 | 151 | **77.3** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 632 | 1,147 | 277 | 52.4 | 38.3 | 31.9 | **11.1** |
| NLE-jvp | 1,489 | - | 652 | 118 | 87.3 | 73.5 | **26.3** |
| NLE-vjp | 1,454 | - | 626 | 121 | 89.9 | 74.9 | **29.7** |
| Gravity | 386 | 649 | 195 | 40.1 | 30.1 | 19.5 | **7.07** |
| Gravity-jvp | 861 | - | 391 | 84.8 | 56.7 | 41.6 | **15.8** |
| Gravity-vjp | 755 | - | 343 | 66.3 | 47.0 | 35.6 | **14.2** |
| PE | 373 | 323 | 159 | 36.4 | 26.0 | 20.1 | **6.65** |
| KE | 356 | 641 | 185 | 37.7 | 27.6 | 17.2 | **6.25** |
| KE-grad | 613 | - | 282 | 56.9 | 41.1 | 25.9 | **10.2** |
| Coriolis | 2,825 | 2,341 | 1,183 | 177 | 152 | 269 | **129** |
| Coriolis-jvp | 7,686 | - | 3,000 | 513 | 456 | 633 | **310** |
| Coriolis-vjp | 5,782 | - | 2,816 | 403 | 368 | 429 | **226** |
| AG-vjp | 3,063 | - | 1,680 | 251 | 221 | 235 | **124** |
| dAG-jvp | 7,754 | - | 3,172 | 527 | 438 | 634 | **311** |
| dAG-vjp | 6,100 | - | 2,990 | 429 | 388 | 427 | **229** |
| Coriolis-mv | 889 | - | 346 | 64.8 | 47.5 | 38.5 | **13.0** |
| Coriolis-tmv | 860 | - | 363 | 66.3 | 50.3 | 39.8 | **13.8** |
| Coriolis-mv-jvp | 2,447 | - | 868 | 152 | 112 | 92.3 | **28.2** |
| Coriolis-mv-vjp | 2,564 | - | 960 | 163 | 123 | 94.8 | **34.3** |
| Coriolis-tmv-jvp | 2,219 | - | 800 | 136 | 103 | 81.0 | **26.2** |
| Coriolis-tmv-vjp | 2,560 | - | 954 | 165 | 123 | 94.7 | **34.1** |
| CMM | 595 | 662 | 257 | 57.9 | 38.5 | 28.4 | **10.1** |
| CMM-jvp | 932 | - | 422 | 91.5 | 57.9 | 42.1 | **17.0** |
| CMM-vjp | 1,361 | - | 580 | 122 | 79.8 | 61.9 | **21.3** |
| CMM-rate | 1,023 | 1,282 | 421 | 92.3 | 58.4 | 48.1 | **16.9** |
| CMM-rate-jvp | 1,567 | - | 681 | 135 | 93.4 | 82.0 | **32.8** |
| CMM-rate-vjp | 1,817 | - | 765 | 159 | 103 | 89.6 | **33.7** |
| AG | 1,031 | 674 | 680 | 152 | 100 | 77.4 | **58.8** |
| AG-tmv | 573 | - | 255 | 49.6 | 37.5 | 27.4 | **9.19** |
| AG-tmv-jvp | 1,265 | - | 562 | 111 | 78.2 | 59.5 | **21.7** |
| AG-tmv-vjp | 1,364 | - | 582 | 116 | 79.8 | 61.9 | **21.5** |
| dAG | 1,615 | 1,629 | 880 | 204 | 133 | 106 | **69.7** |
| dAG-mv | 894 | - | 393 | 81.2 | 54.8 | 40.8 | **15.7** |
| dAG-tmv | 1,068 | - | 467 | 96.7 | 65.3 | 49.9 | **17.8** |
| dAG-mv-jvp | 2,212 | - | 894 | 174 | 115 | 90.5 | **33.9** |
| dAG-mv-vjp | 3,045 | - | 1,244 | 227 | 159 | 121 | **46.6** |
| dAG-tmv-jvp | 3,265 | - | 1,300 | 242 | 165 | 131 | **48.4** |
| dAG-tmv-vjp | 3,040 | - | 1,246 | 225 | 159 | 121 | **46.7** |
| Centroidal-deriv | 2,888 | 3,864 | 1,983 | 460 | 256 | 151 | **77.4** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 484 | 839 | 200 | 42.9 | 31.0 | 23.6 | **8.12** |
| NLE-jvp | 1,140 | - | 486 | 96.4 | 69.0 | 54.9 | **18.0** |
| NLE-vjp | 1,113 | - | 463 | 110 | 71.2 | 56.4 | **20.7** |
| Gravity | 269 | 476 | 138 | 35.0 | 23.3 | 14.3 | **4.96** |
| Gravity-jvp | 629 | - | 282 | 71.1 | 45.4 | 30.7 | **11.3** |
| Gravity-vjp | 541 | - | 250 | 57.6 | 36.7 | 26.5 | **10.4** |
| PE | 275 | 219 | 112 | 34.2 | 21.2 | 13.5 | **4.81** |
| KE | 245 | 488 | 134 | 31.1 | 22.0 | 12.9 | **4.27** |
| KE-grad | 438 | - | 203 | 49.9 | 32.6 | 19.2 | **6.92** |
| Coriolis | 2,221 | 1,853 | 907 | 142 | **117** | 256 | 122 |
| Coriolis-jvp | 6,069 | - | 2,545 | 498 | 387 | 602 | **308** |
| Coriolis-vjp | 4,599 | - | 2,304 | 338 | 305 | 401 | **204** |
| AG-vjp | 2,304 | - | 1,259 | 209 | 168 | 200 | **107** |
| dAG-jvp | 5,819 | - | 2,361 | 403 | 331 | 571 | **278** |
| dAG-vjp | 4,583 | - | 2,249 | 333 | 296 | 370 | **202** |
| Coriolis-mv | 655 | - | 256 | 55.2 | 36.7 | 29.0 | **9.64** |
| Coriolis-tmv | 629 | - | 269 | 54.7 | 39.4 | 30.1 | **9.76** |
| Coriolis-mv-jvp | 1,843 | - | 652 | 122 | 86.5 | 70.2 | **20.8** |
| Coriolis-mv-vjp | 1,924 | - | 722 | 135 | 93.6 | 71.4 | **24.8** |
| Coriolis-tmv-jvp | 1,658 | - | 596 | 108 | 79.2 | 61.2 | **19.5** |
| Coriolis-tmv-vjp | 1,923 | - | 720 | 136 | 93.8 | 71.4 | **24.8** |
| CMM | 458 | 504 | 187 | 52.0 | 31.5 | 20.5 | **6.90** |
| CMM-jvp | 702 | - | 314 | 78.6 | 44.8 | 31.3 | **12.3** |
| CMM-vjp | 1,038 | - | 431 | 105 | 63.4 | 45.1 | **15.1** |
| CMM-rate | 820 | 984 | 312 | 81.8 | 47.7 | 35.4 | **11.7** |
| CMM-rate-jvp | 1,224 | - | 516 | 118 | 75.1 | 61.2 | **21.2** |
| CMM-rate-vjp | 1,412 | - | 581 | 144 | 83.2 | 66.6 | **22.5** |
| AG | 768 | 483 | 493 | 139 | 77.2 | 58.8 | **45.3** |
| AG-tmv | 436 | - | 186 | 43.5 | 30.7 | 19.8 | **6.35** |
| AG-tmv-jvp | 949 | - | 416 | 103 | 62.5 | 43.7 | **14.8** |
| AG-tmv-vjp | 1,039 | - | 433 | 100 | 64.3 | 45.2 | **15.3** |
| dAG | 1,205 | 1,244 | 648 | 180 | 101 | 78.5 | **53.7** |
| dAG-mv | 673 | - | 287 | 67.5 | 43.4 | 30.2 | **11.1** |
| dAG-tmv | 795 | - | 339 | 79.6 | 52.9 | 36.6 | **12.3** |
| dAG-mv-jvp | 1,669 | - | 663 | 142 | 88.9 | 67.8 | **24.2** |
| dAG-mv-vjp | 2,318 | - | 916 | 185 | 127 | 89.7 | **33.0** |
| dAG-tmv-jvp | 2,469 | - | 972 | 202 | 129 | 97.4 | **33.0** |
| dAG-tmv-vjp | 2,311 | - | 916 | 190 | 127 | 89.8 | **32.9** |
| Centroidal-deriv | 2,180 | 2,974 | 1,472 | 375 | 202 | 114 | **56.6** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLE | 2,065 | 4,330 | 1,000 | 149 | 122 | 111 | **49.4** |
| NLE-jvp | 5,035 | - | 2,386 | 358 | 301 | 258 | **116** |
| NLE-vjp | 5,080 | - | 2,315 | 350 | 291 | 264 | **132** |
| Gravity | 1,223 | 2,508 | 732 | 111 | 92.0 | 70.2 | **33.3** |
| Gravity-jvp | 2,947 | - | 1,487 | 227 | 186 | 152 | **65.6** |
| Gravity-vjp | 2,543 | - | 1,264 | 191 | 157 | 126 | **56.9** |
| PE | 1,211 | 1,314 | 594 | 91.0 | 74.8 | 81.8 | **38.4** |
| KE | 1,125 | 2,563 | 669 | 98.1 | 83.5 | 60.4 | **28.3** |
| KE-grad | 2,046 | - | 1,036 | 160 | 130 | 93.4 | **46.9** |
| Coriolis | 11,221 | 9,881 | 7,272 | 1,713 | 1,837 | 1,392 | **636** |
| Coriolis-jvp | 31,103 | - | 18,271 | 3,704 | 3,296 | 3,117 | **1,663** |
| Coriolis-vjp | 23,262 | - | 14,041 | 2,033 | 1,823 | 2,062 | **1,157** |
| AG-vjp | 11,285 | - | 6,423 | 904 | 846 | 1,019 | **613** |
| dAG-jvp | 28,284 | - | 13,415 | 2,123 | 1,852 | 2,871 | **1,434** |
| dAG-vjp | 22,428 | - | 11,571 | 1,623 | 1,503 | 1,895 | **1,139** |
| Coriolis-mv | 3,012 | - | 1,254 | 187 | 158 | 134 | **48.0** |
| Coriolis-tmv | 2,891 | - | 1,320 | 195 | 167 | 140 | **54.8** |
| Coriolis-mv-jvp | 8,509 | - | 3,211 | 472 | 408 | 322 | **105** |
| Coriolis-mv-vjp | 8,918 | - | 3,552 | 517 | 444 | 334 | **132** |
| Coriolis-tmv-jvp | 7,641 | - | 2,934 | 420 | 375 | 283 | **98.3** |
| Coriolis-tmv-vjp | 8,919 | - | 3,556 | 513 | 444 | 333 | **132** |
| CMM | 1,985 | 2,630 | 971 | 146 | 121 | 112 | **54.6** |
| CMM-jvp | 3,212 | - | 1,556 | 236 | 195 | 158 | **80.5** |
| CMM-vjp | 4,766 | - | 2,200 | 329 | 269 | 239 | **114** |
| CMM-rate | 3,452 | 4,972 | 1,570 | 235 | 191 | 183 | **93.7** |
| CMM-rate-jvp | 5,326 | - | 2,480 | 371 | 316 | 298 | **149** |
| CMM-rate-vjp | 6,384 | - | 2,919 | 435 | 360 | 331 | **170** |
| AG | 3,722 | 2,703 | 2,699 | 608 | 472 | 282 | **233** |
| AG-tmv | 1,926 | - | 951 | 146 | 119 | 107 | **52.6** |
| AG-tmv-jvp | 4,394 | - | 2,150 | 321 | 262 | 228 | **114** |
| AG-tmv-vjp | 4,702 | - | 2,185 | 324 | 268 | 239 | **114** |
| dAG | 5,791 | 6,404 | 3,456 | 715 | 563 | 377 | **268** |
| dAG-mv | 3,094 | - | 1,447 | 220 | 181 | 153 | **76.5** |
| dAG-tmv | 3,697 | - | 1,762 | 266 | 218 | 191 | **93.0** |
| dAG-mv-jvp | 7,708 | - | 3,305 | 499 | 415 | 335 | **148** |
| dAG-mv-vjp | 10,798 | - | 4,665 | 682 | 584 | 458 | **216** |
| dAG-tmv-jvp | 11,496 | - | 4,918 | 710 | 599 | 492 | **220** |
| dAG-tmv-vjp | 10,824 | - | 4,663 | 691 | 582 | 458 | **216** |
| Centroidal-deriv | 10,422 | 15,289 | 9,720 | 1,877 | 1,462 | 559 | **302** |

</details>
<!-- bench:end family-centroidal -->

<!-- bench:begin family-centroidal-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| NLE | 1.02x (1.02-1.04) | 1.03x (1.02-1.03) | 1.18x (1.17-1.34) | 1.24x (1.14-1.33) | 3.54x (3.36-3.68) | 4.88x (3.91-6.02) |
| NLE-jvp | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.08x (1.06-1.19) | 1.10x (1.08-1.21) | 2.11x (2.02-2.16) | 2.63x (2.23-3.14) |
| NLE-vjp | 1.01x (1.00-1.01) | 1.01x (1.01-1.02) | 1.08x (1.05-1.18) | 1.12x (1.10-1.22) | 2.09x (2.00-2.14) | 2.44x (2.09-2.82) |
| Gravity | 1.03x (1.02-1.04) | 1.04x (1.04-1.05) | 1.20x (1.15-1.45) | 1.30x (1.19-1.48) | 5.14x (4.75-5.35) | 7.16x (5.30-7.65) |
| Gravity-jvp | 1.02x (1.01-1.02) | 1.02x (1.02-1.03) | 1.11x (1.07-1.22) | 1.16x (1.12-1.32) | 2.96x (2.73-3.05) | 3.74x (3.19-4.73) |
| Gravity-vjp | 1.02x (1.01-1.03) | 1.03x (1.02-1.04) | 1.14x (1.09-1.28) | 1.19x (1.15-1.33) | 3.29x (3.09-3.37) | 4.02x (3.52-4.77) |
| PE | 1.03x (1.03-1.05) | 1.05x (1.04-1.06) | 1.22x (1.15-1.42) | 1.33x (1.27-1.43) | 4.02x (3.42-4.55) | 6.04x (3.73-6.85) |
| KE | 1.04x (1.03-1.05) | 1.05x (1.04-1.05) | 1.23x (1.17-1.43) | 1.31x (1.24-1.38) | 4.55x (4.27-4.77) | 6.31x (4.71-7.34) |
| KE-grad | 1.03x (1.01-1.05) | 1.03x (1.03-1.04) | 1.15x (1.11-1.30) | 1.21x (1.17-1.29) | 4.13x (3.81-4.24) | 5.23x (4.06-5.92) |
| Coriolis | 1.01x (1.00-1.01) | 1.01x (1.01-1.03) | 1.05x (1.04-1.11) | 1.06x (1.05-1.11) | 1.91x (1.57-2.85) | 2.05x (1.72-3.04) |
| Coriolis-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.01-1.03) | 1.03x (1.02-1.05) | 1.39x (1.24-1.83) | 1.43x (1.28-1.78) |
| Coriolis-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.02-1.04) | 1.02x (1.02-1.06) | 1.18x (1.13-1.19) | 1.19x (1.13-1.19) |
| AG-vjp | 1.01x (1.00-1.01) | 1.01x (1.00-1.02) | 1.04x (1.03-1.15) | 1.04x (1.04-1.13) | 1.33x (1.25-1.35) | 1.35x (1.23-1.36) |
| dAG-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.01-1.03) | 1.03x (1.03-1.04) | 1.24x (1.19-1.26) | 1.29x (1.20-1.31) |
| dAG-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.02) | 1.02x (1.01-1.06) | 1.02x (1.02-1.06) | 1.18x (1.14-1.20) | 1.19x (1.12-1.19) |
| Coriolis-mv | 1.02x (1.01-1.03) | 1.02x (1.02-1.03) | 1.14x (1.11-1.30) | 1.19x (1.15-1.29) | 3.10x (2.95-3.14) | 4.25x (4.00-5.43) |
| Coriolis-tmv | 1.01x (1.01-1.02) | 1.02x (1.02-1.03) | 1.14x (1.11-1.24) | 1.17x (1.16-1.23) | 3.03x (2.88-3.07) | 4.13x (3.62-5.13) |
| Coriolis-mv-jvp | 1.01x (1.00-1.02) | 1.02x (1.01-1.02) | 1.06x (1.05-1.13) | 1.08x (1.07-1.14) | 1.88x (1.81-1.89) | 2.53x (2.37-2.78) |
| Coriolis-mv-vjp | 1.01x (1.00-1.02) | 1.00x (1.00-1.01) | 1.06x (1.04-1.13) | 1.07x (1.06-1.14) | 1.86x (1.79-1.87) | 2.27x (2.09-2.57) |
| Coriolis-tmv-jvp | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.06x (1.06-1.17) | 1.08x (1.07-1.18) | 2.00x (1.93-2.02) | 2.65x (2.46-2.86) |
| Coriolis-tmv-vjp | 1.01x (1.00-1.02) | 1.01x (1.00-1.04) | 1.05x (1.02-1.16) | 1.07x (1.06-1.15) | 1.86x (1.79-1.87) | 2.27x (2.09-2.57) |
| CMM | 1.02x (1.02-1.03) | 1.04x (1.03-1.04) | 1.12x (1.10-1.25) | 1.23x (1.17-1.35) | 3.46x (2.85-3.94) | 4.77x (3.01-6.45) |
| CMM-jvp | 1.01x (1.00-1.02) | 1.02x (1.02-1.03) | 1.10x (1.09-1.21) | 1.15x (1.12-1.24) | 2.65x (2.31-2.95) | 3.23x (2.36-3.88) |
| CMM-vjp | 1.01x (1.00-1.02) | 1.02x (1.01-1.04) | 1.08x (1.06-1.15) | 1.11x (1.08-1.18) | 2.32x (2.10-2.43) | 3.03x (2.25-3.52) |
| CMM-rate | 1.01x (1.00-1.02) | 1.02x (1.02-1.02) | 1.09x (1.06-1.19) | 1.15x (1.11-1.19) | 2.45x (2.13-2.74) | 3.23x (2.17-4.14) |
| CMM-rate-jvp | 1.01x (1.01-1.01) | 1.02x (1.01-1.03) | 1.07x (1.04-1.17) | 1.10x (1.07-1.16) | 1.85x (1.70-2.00) | 2.15x (1.74-2.80) |
| CMM-rate-vjp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.06x (1.04-1.13) | 1.09x (1.07-1.13) | 1.91x (1.79-1.96) | 2.28x (1.84-2.68) |
| AG | 1.02x (1.01-1.03) | 1.02x (1.01-1.03) | 1.04x (0.91-1.12) | 1.09x (1.08-1.15) | 3.09x (2.90-3.19) | 2.58x (2.21-2.73) |
| AG-tmv | 1.02x (1.01-1.03) | 1.03x (1.03-1.05) | 1.20x (1.11-1.27) | 1.23x (1.18-1.37) | 3.96x (3.45-4.15) | 5.73x (3.73-6.50) |
| AG-tmv-jvp | 1.01x (1.00-1.02) | 1.02x (1.02-1.02) | 1.09x (1.06-1.13) | 1.12x (1.10-1.22) | 2.37x (2.15-2.47) | 3.00x (2.26-3.66) |
| AG-tmv-vjp | 1.01x (1.00-1.01) | 1.02x (1.01-1.02) | 1.09x (1.01-1.21) | 1.11x (1.09-1.20) | 2.31x (2.10-2.42) | 3.01x (2.26-3.52) |
| dAG | 1.01x (1.01-1.03) | 1.01x (1.01-1.02) | 1.00x (0.92-1.09) | 1.07x (1.06-1.12) | 2.53x (2.42-2.66) | 2.33x (2.05-2.42) |
| dAG-mv | 1.02x (1.01-1.02) | 1.02x (1.02-1.03) | 1.12x (1.07-1.19) | 1.16x (1.12-1.23) | 2.72x (2.35-3.01) | 3.38x (2.44-4.15) |
| dAG-tmv | 1.01x (1.01-1.02) | 1.02x (1.01-1.03) | 1.10x (1.07-1.15) | 1.13x (1.11-1.18) | 2.62x (2.37-2.75) | 3.42x (2.54-4.20) |
| dAG-mv-jvp | 1.01x (0.99-1.01) | 1.01x (1.01-1.02) | 1.05x (1.04-1.10) | 1.08x (1.06-1.12) | 1.77x (1.62-1.90) | 2.11x (1.74-2.51) |
| dAG-mv-vjp | 1.01x (1.00-1.01) | 1.01x (1.01-1.01) | 1.04x (1.03-1.06) | 1.06x (1.05-1.11) | 1.67x (1.57-1.71) | 1.93x (1.67-2.13) |
| dAG-tmv-jvp | 1.00x (1.00-1.01) | 1.00x (0.99-1.01) | 1.04x (1.03-1.13) | 1.05x (1.05-1.12) | 1.62x (1.54-1.66) | 1.89x (1.66-2.11) |
| dAG-tmv-vjp | 1.00x (1.00-1.01) | 1.01x (1.01-1.02) | 1.04x (1.03-1.06) | 1.05x (1.05-1.14) | 1.67x (1.57-1.71) | 1.92x (1.67-2.15) |
| Centroidal-deriv | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.02x (1.00-1.11) | 1.04x (1.03-1.14) | 2.07x (1.95-2.15) | 2.19x (1.93-2.36) |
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
| RNEA-contacts | 487 | 196 | 53.5 | 34.2 | 23.3 | **8.71** |
| RNEA-contacts-jvp | 1,201 | 481 | 124 | 79.3 | 55.9 | **21.2** |
| RNEA-contacts-vjp | 1,182 | 471 | 138 | 85.2 | 55.5 | **22.7** |
| RNEA-contacts-deriv | 2,517 | 952 | 189 | 138 | 239 | **112** |
| ABA-contacts | 1,185 | 496 | 103 | 70.6 | 57.5 | **42.2** |
| ABA-contacts-jvp | 2,403 | 953 | 201 | 135 | 120 | **58.3** |
| ABA-contacts-vjp | 2,439 | 958 | 224 | 137 | 122 | **60.1** |
| Jc | 360 | 158 | 50.7 | 32.5 | 17.0 | **5.95** |
| JcT | 245 | 113 | 32.3 | 20.6 | 12.6 | **4.43** |
| JcT-jvp | 497 | 216 | 55.3 | 36.3 | 22.9 | **9.36** |
| JcT-vjp | 519 | 227 | 58.3 | 37.4 | 22.4 | **9.19** |
| Contact-acc | 332 | 136 | 40.8 | 26.2 | 15.8 | **6.48** |
| Contact-acc-jvp | 718 | 302 | 76.2 | 50.5 | 33.7 | **13.0** |
| Contact-acc-vjp | 760 | 317 | 99.0 | 58.1 | 35.2 | **15.0** |
| Constrained-ABA | 2,211 | 844 | 200 | 128 | 99.8 | **57.6** |
| Constrained-ABA-direct | 1,482 | 940 | 231 | 164 | 123 | **79.7** |
| Constrained-ABA-warm | 1,346 | 561 | 130 | 84.3 | 71.7 | **50.7** |
| Constrained-ABA-jvp | 5,217 | 1,924 | 451 | 294 | 231 | **112** |
| Constrained-ABA-vjp | 5,260 | 1,902 | 427 | 285 | 231 | **116** |
| Constrained-ABA-deriv | 8,443 | 3,119 | 671 | 526 | 639 | **391** |
| Constrained-deriv-direct | 6,635 | 3,056 | 653 | 494 | 662 | **411** |
| Impulse | 1,663 | 676 | 154 | 97.4 | 78.3 | **45.5** |
| Delassus | 840 | 438 | 126 | 90.7 | 58.7 | **31.5** |
| Impulse-deriv-direct | 4,098 | 2,164 | 556 | 383 | 415 | **245** |

</details>

<details><summary>A1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 837 | 346 | 68.8 | 47.6 | 41.1 | **16.6** |
| RNEA-contacts-jvp | 2,071 | 848 | 157 | 114 | 99.2 | **42.5** |
| RNEA-contacts-vjp | 2,061 | 850 | 172 | 116 | 99.1 | **42.7** |
| RNEA-contacts-deriv | 3,909 | 1,656 | 272 | 224 | 332 | **155** |
| ABA-contacts | 2,024 | 851 | 148 | 111 | 96.7 | **69.8** |
| ABA-contacts-jvp | 4,084 | 1,652 | 281 | 217 | 206 | **105** |
| ABA-contacts-vjp | 4,144 | 1,723 | 307 | 226 | 210 | **108** |
| Jc | 807 | 314 | 84.8 | 67.6 | 32.5 | **13.2** |
| JcT | 471 | 202 | 36.7 | 29.6 | 22.7 | **9.34** |
| JcT-jvp | 972 | 413 | 76.9 | 54.9 | 43.6 | **18.8** |
| JcT-vjp | 996 | 436 | 80.4 | 58.7 | 43.3 | **18.7** |
| Contact-acc | 617 | 251 | 50.2 | 35.2 | 28.6 | **12.0** |
| Contact-acc-jvp | 1,303 | 545 | 106 | 77.2 | 62.3 | **28.6** |
| Contact-acc-vjp | 1,414 | 583 | 127 | 81.5 | 64.8 | **29.4** |
| Constrained-ABA | 3,416 | 1,328 | 245 | 182 | 166 | **96.8** |
| Constrained-ABA-direct | 2,857 | 2,026 | 424 | 366 | 301 | **203** |
| Constrained-ABA-warm | 2,518 | 1,011 | 183 | 135 | 130 | **88.0** |
| Constrained-ABA-jvp | 8,039 | 3,148 | 558 | 415 | 383 | **198** |
| Constrained-ABA-vjp | 8,242 | 3,162 | 560 | 421 | 385 | **201** |
| Constrained-ABA-deriv | 13,476 | 9,182 | 2,034 | 1,947 | 1,383 | **859** |
| Constrained-deriv-direct | 10,951 | 9,656 | 2,105 | 2,027 | 1,520 | **966** |
| Impulse | 2,463 | 1,157 | 208 | 157 | 143 | **86.2** |
| Delassus | 1,647 | 1,276 | 277 | 265 | 203 | **122** |
| Impulse-deriv-direct | 7,042 | 8,015 | 1,901 | 1,708 | 1,040 | **660** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1,422 | 631 | 108 | 82.1 | 73.8 | **33.9** |
| RNEA-contacts-jvp | 3,480 | 1,495 | 246 | 196 | 177 | **86.9** |
| RNEA-contacts-vjp | 3,537 | 1,511 | 263 | 200 | 177 | **90.3** |
| RNEA-contacts-deriv | 7,553 | 4,435 | 908 | 953 | 764 | **381** |
| ABA-contacts | 3,676 | 1,619 | 250 | 204 | 175 | **131** |
| ABA-contacts-jvp | 7,252 | 3,051 | 466 | 390 | 367 | **206** |
| ABA-contacts-vjp | 7,419 | 3,162 | 491 | 405 | 377 | **217** |
| Jc | 1,252 | 627 | 219 | 179 | 56.5 | **24.6** |
| JcT | 735 | 361 | 60.6 | 48.3 | 38.9 | **19.0** |
| JcT-jvp | 1,475 | 667 | 115 | 88.5 | 72.3 | **36.8** |
| JcT-vjp | 1,533 | 707 | 122 | 94.2 | 72.9 | **38.1** |
| Contact-acc | 963 | 434 | 76.5 | 58.6 | 50.1 | **25.2** |
| Contact-acc-jvp | 2,076 | 939 | 158 | 126 | 107 | **58.4** |
| Contact-acc-vjp | 2,253 | 1,013 | 177 | 138 | 111 | **59.6** |
| Constrained-ABA | 6,574 | 2,733 | 432 | 347 | 311 | **186** |
| Constrained-ABA-direct | 4,887 | 5,863 | 1,340 | 1,261 | 620 | **448** |
| Constrained-ABA-warm | 3,982 | 1,766 | 282 | 227 | 215 | **149** |
| Constrained-ABA-jvp | 15,216 | 6,123 | 956 | 775 | 720 | **405** |
| Constrained-ABA-vjp | 15,564 | 6,146 | 965 | 783 | 730 | **414** |
| Constrained-ABA-deriv | 28,447 | 26,240 | 7,389 | 6,707 | 4,915 | **3,593** |
| Constrained-deriv-direct | 23,452 | 28,335 | 7,959 | 7,293 | 5,225 | **3,851** |
| Impulse | 4,971 | 2,143 | 341 | 276 | 252 | **157** |
| Delassus | 2,855 | 4,237 | 1,081 | 1,054 | 382 | **250** |
| Impulse-deriv-direct | 14,105 | 23,228 | 5,525 | 5,115 | 3,270 | **2,513** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 825 | 345 | 66.1 | 49.5 | 41.0 | **16.6** |
| RNEA-contacts-jvp | 2,051 | 848 | 157 | 117 | 99.3 | **42.8** |
| RNEA-contacts-vjp | 2,084 | 850 | 169 | 120 | 98.9 | **43.1** |
| RNEA-contacts-deriv | 3,888 | 1,650 | 275 | 222 | 331 | **158** |
| ABA-contacts | 1,984 | 859 | 148 | 113 | 96.5 | **69.6** |
| ABA-contacts-jvp | 4,035 | 1,680 | 281 | 221 | 205 | **105** |
| ABA-contacts-vjp | 4,120 | 1,721 | 304 | 230 | 211 | **108** |
| Jc | 800 | 318 | 85.5 | 66.5 | 32.9 | **13.2** |
| JcT | 464 | 199 | 38.6 | 30.3 | 22.7 | **9.28** |
| JcT-jvp | 968 | 410 | 77.4 | 55.6 | 43.6 | **19.0** |
| JcT-vjp | 998 | 432 | 82.4 | 59.6 | 43.4 | **18.8** |
| Contact-acc | 607 | 252 | 52.6 | 36.9 | 28.6 | **12.1** |
| Contact-acc-jvp | 1,293 | 551 | 111 | 79.0 | 62.3 | **28.4** |
| Contact-acc-vjp | 1,413 | 589 | 134 | 85.0 | 64.7 | **29.4** |
| Constrained-ABA | 3,373 | 1,344 | 244 | 187 | 166 | **96.6** |
| Constrained-ABA-direct | 2,878 | 2,049 | 439 | 366 | 300 | **203** |
| Constrained-ABA-warm | 2,483 | 1,016 | 182 | 140 | 132 | **88.2** |
| Constrained-ABA-jvp | 7,955 | 3,154 | 573 | 431 | 382 | **198** |
| Constrained-ABA-vjp | 8,259 | 3,196 | 561 | 433 | 387 | **201** |
| Constrained-ABA-deriv | 13,460 | 9,096 | 2,105 | 1,939 | 1,384 | **863** |
| Constrained-deriv-direct | 11,050 | 9,589 | 2,198 | 2,028 | 1,519 | **967** |
| Impulse | 2,935 | 1,204 | 214 | 164 | 144 | **86.5** |
| Delassus | 1,660 | 1,291 | 290 | 266 | 203 | **122** |
| Impulse-deriv-direct | 7,093 | 7,991 | 1,870 | 1,695 | 1,039 | **660** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 813 | 345 | 67.4 | 48.7 | 41.1 | **16.6** |
| RNEA-contacts-jvp | 2,047 | 850 | 157 | 115 | 99.2 | **42.8** |
| RNEA-contacts-vjp | 2,036 | 851 | 170 | 118 | 98.9 | **43.0** |
| RNEA-contacts-deriv | 3,885 | 1,640 | 274 | 224 | 333 | **157** |
| ABA-contacts | 1,981 | 861 | 149 | 111 | 97.0 | **69.6** |
| ABA-contacts-jvp | 4,039 | 1,678 | 284 | 219 | 206 | **105** |
| ABA-contacts-vjp | 4,069 | 1,704 | 307 | 228 | 210 | **108** |
| Jc | 797 | 316 | 84.9 | 67.8 | 32.8 | **13.1** |
| JcT | 452 | 200 | 37.8 | 30.4 | 22.7 | **9.27** |
| JcT-jvp | 947 | 411 | 77.3 | 56.7 | 43.6 | **19.0** |
| JcT-vjp | 972 | 436 | 81.8 | 59.7 | 43.5 | **18.8** |
| Contact-acc | 593 | 249 | 52.8 | 36.1 | 28.6 | **12.1** |
| Contact-acc-jvp | 1,283 | 545 | 113 | 77.2 | 62.3 | **28.4** |
| Contact-acc-vjp | 1,385 | 585 | 133 | 82.8 | 64.8 | **29.4** |
| Constrained-ABA | 3,359 | 1,335 | 246 | 185 | 166 | **96.8** |
| Constrained-ABA-direct | 2,854 | 2,048 | 438 | 367 | 301 | **203** |
| Constrained-ABA-warm | 2,449 | 1,017 | 184 | 138 | 131 | **88.1** |
| Constrained-ABA-jvp | 7,984 | 3,153 | 562 | 428 | 383 | **198** |
| Constrained-ABA-vjp | 8,097 | 3,178 | 570 | 433 | 387 | **201** |
| Constrained-ABA-deriv | 13,473 | 9,098 | 2,110 | 1,946 | 1,386 | **861** |
| Constrained-deriv-direct | 11,014 | 9,598 | 2,181 | 2,037 | 1,518 | **967** |
| Impulse | 2,913 | 1,167 | 208 | 159 | 143 | **86.6** |
| Delassus | 1,635 | 1,292 | 295 | 267 | 203 | **122** |
| Impulse-deriv-direct | 6,994 | 8,001 | 1,868 | 1,700 | 1,039 | **659** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 822 | 345 | 67.4 | 49.6 | 41.1 | **16.6** |
| RNEA-contacts-jvp | 2,080 | 849 | 159 | 117 | 99.3 | **42.8** |
| RNEA-contacts-vjp | 2,054 | 852 | 174 | 120 | 99.0 | **43.0** |
| RNEA-contacts-deriv | 3,874 | 1,639 | 275 | 223 | 332 | **158** |
| ABA-contacts | 2,012 | 861 | 148 | 114 | 96.8 | **69.6** |
| ABA-contacts-jvp | 4,109 | 1,681 | 280 | 223 | 206 | **105** |
| ABA-contacts-vjp | 4,106 | 1,743 | 306 | 233 | 211 | **108** |
| Jc | 801 | 317 | 85.1 | 67.1 | 32.8 | **13.1** |
| JcT | 460 | 201 | 39.0 | 30.1 | 22.7 | **9.28** |
| JcT-jvp | 960 | 412 | 77.9 | 56.2 | 43.6 | **19.0** |
| JcT-vjp | 996 | 434 | 82.0 | 60.0 | 43.3 | **18.8** |
| Contact-acc | 606 | 249 | 52.9 | 37.3 | 28.6 | **12.1** |
| Contact-acc-jvp | 1,293 | 547 | 113 | 78.0 | 62.3 | **28.4** |
| Contact-acc-vjp | 1,410 | 586 | 134 | 84.3 | 64.8 | **29.4** |
| Constrained-ABA | 3,398 | 1,348 | 244 | 186 | 166 | **96.9** |
| Constrained-ABA-direct | 2,872 | 2,057 | 437 | 367 | 301 | **203** |
| Constrained-ABA-warm | 2,521 | 1,019 | 184 | 138 | 131 | **88.1** |
| Constrained-ABA-jvp | 8,016 | 3,165 | 566 | 425 | 383 | **198** |
| Constrained-ABA-vjp | 8,189 | 3,189 | 570 | 428 | 388 | **201** |
| Constrained-ABA-deriv | 13,452 | 9,113 | 2,113 | 1,940 | 1,383 | **862** |
| Constrained-deriv-direct | 11,032 | 9,599 | 2,196 | 2,009 | 1,519 | **968** |
| Impulse | 2,952 | 1,201 | 212 | 162 | 144 | **86.5** |
| Delassus | 1,677 | 1,297 | 296 | 267 | 204 | **122** |
| Impulse-deriv-direct | 7,044 | 8,043 | 1,882 | 1,704 | 1,040 | **660** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 597 | 242 | 52.6 | 37.2 | 29.8 | **11.3** |
| RNEA-contacts-jvp | 1,468 | 594 | 127 | 86.5 | 71.4 | **28.6** |
| RNEA-contacts-vjp | 1,482 | 586 | 136 | 87.0 | 71.4 | **29.1** |
| RNEA-contacts-deriv | 3,212 | 1,249 | 220 | 173 | 317 | **142** |
| ABA-contacts | 1,453 | 626 | 118 | 85.9 | 72.4 | **52.7** |
| ABA-contacts-jvp | 2,950 | 1,194 | 224 | 164 | 152 | **75.6** |
| ABA-contacts-vjp | 3,005 | 1,228 | 240 | 166 | 155 | **77.6** |
| Jc | 403 | 160 | 49.2 | 33.6 | 19.1 | **6.50** |
| JcT | 299 | 130 | 30.9 | 22.0 | 16.0 | **5.71** |
| JcT-jvp | 606 | 249 | 55.9 | 36.9 | 29.1 | **12.4** |
| JcT-vjp | 627 | 268 | 55.7 | 39.1 | 28.7 | **12.5** |
| Contact-acc | 396 | 165 | 40.2 | 25.8 | 20.1 | **8.60** |
| Contact-acc-jvp | 858 | 370 | 83.2 | 55.4 | 43.2 | **18.4** |
| Contact-acc-vjp | 915 | 389 | 102 | 59.7 | 45.3 | **20.0** |
| Constrained-ABA | 2,643 | 1,048 | 219 | 146 | 126 | **73.5** |
| Constrained-ABA-direct | 1,801 | 1,190 | 245 | 184 | 167 | **109** |
| Constrained-ABA-warm | 1,597 | 696 | 143 | 95.0 | 89.5 | **62.6** |
| Constrained-ABA-jvp | 6,158 | 2,397 | 473 | 329 | 293 | **149** |
| Constrained-ABA-vjp | 6,344 | 2,375 | 458 | 327 | 294 | **152** |
| Constrained-ABA-deriv | 10,183 | 4,418 | 976 | 860 | 951 | **604** |
| Constrained-deriv-direct | 8,002 | 4,353 | 911 | 823 | 989 | **639** |
| Impulse | 1,995 | 927 | 174 | 126 | 110 | **62.8** |
| Delassus | 1,033 | 547 | 138 | 102 | 81.2 | **45.4** |
| Impulse-deriv-direct | 4,863 | 3,055 | 732 | 622 | 610 | **393** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 2,539 | 1,257 | 186 | 156 | 138 | **65.7** |
| RNEA-contacts-jvp | 6,243 | 2,891 | 434 | 377 | 333 | **168** |
| RNEA-contacts-vjp | 6,456 | 2,957 | 452 | 390 | 335 | **174** |
| RNEA-contacts-deriv | 14,746 | 12,733 | 4,245 | 4,347 | 1,641 | **768** |
| ABA-contacts | 6,837 | 3,163 | 455 | 402 | 333 | **248** |
| ABA-contacts-jvp | 13,238 | 5,940 | 858 | 760 | 695 | **397** |
| ABA-contacts-vjp | 13,644 | 6,178 | 914 | 796 | 715 | **417** |
| Jc | 1,684 | 898 | 294 | 243 | 81.9 | **37.8** |
| JcT | 1,333 | 690 | 106 | 86.8 | 70.9 | **35.1** |
| JcT-jvp | 2,616 | 1,259 | 194 | 159 | 132 | **68.4** |
| JcT-vjp | 2,761 | 1,329 | 203 | 170 | 135 | **73.9** |
| Contact-acc | 1,659 | 844 | 133 | 106 | 92.5 | **48.5** |
| Contact-acc-jvp | 3,604 | 1,770 | 271 | 233 | 200 | **112** |
| Contact-acc-vjp | 4,025 | 1,950 | 307 | 257 | 208 | **113** |
| Constrained-ABA | 11,612 | 5,221 | 763 | 664 | 580 | **350** |
| Constrained-ABA-direct | 9,662 | 15,587 | 4,422 | 4,166 | 1,574 | **1,112** |
| Constrained-ABA-warm | 7,148 | 3,390 | 496 | 438 | 402 | **276** |
| Constrained-ABA-jvp | 26,562 | 11,694 | 1,715 | 1,485 | 1,350 | **768** |
| Constrained-ABA-vjp | 27,482 | 11,800 | 1,754 | 1,500 | 1,364 | **782** |
| Constrained-ABA-deriv | 64,695 | 89,223 | 32,211 | 28,548 | 17,773 | **10,960** |
| Constrained-deriv-direct | 55,684 | 95,947 | 34,397 | 30,385 | 18,766 | **11,721** |
| Impulse | 8,792 | 4,113 | 603 | 529 | 478 | **325** |
| Delassus | 5,798 | 12,066 | 3,878 | 3,615 | 1,050 | **709** |
| Impulse-deriv-direct | 32,549 | 76,613 | 27,025 | 23,053 | 11,123 | **7,128** |

</details>
<!-- bench:end family-contacts -->

<!-- bench:begin family-contacts-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1.02x (1.02-1.03) | 1.02x (1.02-1.03) | 1.17x (1.13-1.31) | 1.18x (1.16-1.30) | 3.43x (3.38-3.64) | 4.15x (3.70-4.89) |
| RNEA-contacts-jvp | 1.01x (1.00-1.01) | 1.02x (1.01-1.02) | 1.07x (1.05-1.12) | 1.08x (1.07-1.16) | 2.00x (1.98-2.08) | 2.23x (2.06-2.62) |
| RNEA-contacts-vjp | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.06x (1.04-1.18) | 1.08x (1.07-1.19) | 2.01x (1.98-2.10) | 2.22x (2.06-2.51) |
| RNEA-contacts-deriv | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.04x (0.98-1.06) | 1.06x (1.03-1.09) | 1.79x (1.49-2.61) | 1.92x (1.64-2.74) |
| ABA-contacts | 1.01x (1.00-1.01) | 1.01x (1.01-1.01) | 1.07x (1.06-1.08) | 1.07x (1.05-1.16) | 2.03x (1.98-2.06) | 1.75x (1.71-1.80) |
| ABA-contacts-jvp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.04x (1.03-1.11) | 1.04x (1.03-1.11) | 1.48x (1.47-1.51) | 1.50x (1.44-1.57) |
| ABA-contacts-vjp | 1.01x (1.00-1.01) | 1.01x (1.00-1.02) | 1.03x (1.02-1.09) | 1.04x (1.04-1.13) | 1.48x (1.46-1.50) | 1.49x (1.43-1.57) |
| Jc | 1.03x (1.01-1.05) | 1.03x (1.03-1.04) | 1.11x (1.08-1.14) | 1.13x (1.08-1.21) | 9.06x (6.02-12.21) | 11.95x (8.84-13.59) |
| JcT | 1.04x (1.03-1.07) | 1.04x (1.04-1.05) | 1.25x (1.15-1.36) | 1.29x (1.24-1.43) | 5.52x (5.39-5.82) | 6.69x (6.03-8.71) |
| JcT-jvp | 1.02x (1.02-1.03) | 1.02x (1.02-1.05) | 1.12x (1.11-1.25) | 1.16x (1.12-1.37) | 3.39x (3.29-3.65) | 3.75x (3.60-4.71) |
| JcT-vjp | 1.02x (1.01-1.04) | 1.02x (1.02-1.04) | 1.11x (1.08-1.24) | 1.15x (1.13-1.31) | 3.37x (3.30-3.72) | 3.77x (3.42-4.72) |
| Contact-acc | 1.03x (1.02-1.05) | 1.04x (1.03-1.04) | 1.17x (1.11-1.38) | 1.24x (1.19-1.39) | 4.42x (4.05-4.45) | 5.32x (4.07-5.70) |
| Contact-acc-jvp | 1.02x (1.01-1.02) | 1.02x (1.00-1.02) | 1.08x (1.07-1.20) | 1.11x (1.09-1.19) | 2.58x (2.41-2.59) | 2.84x (2.32-3.38) |
| Contact-acc-vjp | 1.01x (1.01-1.02) | 1.02x (1.02-1.04) | 1.07x (1.06-1.17) | 1.11x (1.08-1.23) | 2.56x (2.54-2.73) | 2.78x (2.57-3.25) |
| Constrained-ABA | 1.01x (1.01-1.01) | 1.01x (1.00-1.01) | 1.04x (1.03-1.07) | 1.05x (1.04-1.09) | 1.56x (1.49-1.60) | 1.53x (1.42-1.55) |
| Constrained-ABA-direct | 1.01x (1.00-1.02) | 1.01x (1.01-1.01) | 1.05x (1.03-1.11) | 1.05x (1.03-1.10) | 1.33x (1.18-1.43) | 1.26x (1.13-1.38) |
| Constrained-ABA-warm | 1.01x (1.00-1.02) | 1.01x (1.01-1.01) | 1.06x (1.04-1.11) | 1.06x (1.06-1.11) | 1.75x (1.71-1.77) | 1.59x (1.53-1.60) |
| Constrained-ABA-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.02x (1.01-1.05) | 1.02x (1.01-1.06) | 1.26x (1.24-1.26) | 1.27x (1.23-1.30) |
| Constrained-ABA-vjp | 1.00x (1.00-1.01) | 1.00x (0.99-1.01) | 1.02x (1.01-1.06) | 1.02x (1.02-1.07) | 1.26x (1.24-1.27) | 1.26x (1.23-1.29) |
| Constrained-ABA-deriv | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.01x (1.00-1.02) | 1.00x (0.98-1.02) | 1.19x (1.15-1.19) | 1.17x (1.11-1.18) |
| Constrained-deriv-direct | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.02x (1.00-1.04) | 1.01x (1.00-1.05) | 1.17x (1.14-1.18) | 1.15x (1.11-1.17) |
| Impulse | 1.01x (1.01-1.02) | 1.01x (1.00-1.01) | 1.05x (1.03-1.11) | 1.06x (1.04-1.10) | 1.69x (1.59-1.70) | 1.61x (1.46-1.67) |
| Delassus | 1.01x (1.01-1.02) | 1.02x (1.01-1.03) | 1.11x (1.02-1.14) | 1.13x (1.04-1.16) | 2.20x (1.43-2.31) | 2.16x (1.34-2.18) |
| Impulse-deriv-direct | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.00-1.06) | 1.00x (1.00-1.06) | 1.25x (1.24-1.29) | 1.22x (1.16-1.29) |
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
| SE-Euler-fixed-gravity-comp | 2,384 | 3,741 | 1,122 | 224 | 161 | 128 | **83.9** |
| SE-Euler-fixed-pid-sine | 2,477 | 3,921 | 1,141 | 239 | 176 | 132 | **84.2** |
| SE-Euler-floating-gravity-comp | 3,308 | 4,638 | 1,543 | 273 | 210 | 152 | **96.4** |

</details>

<details><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 4,501 | 7,669 | 2,169 | 360 | 293 | 237 | **161** |
| SE-Euler-fixed-pid-sine | 4,572 | 8,030 | 2,208 | 392 | 322 | 243 | **161** |
| SE-Euler-floating-gravity-comp | 5,465 | 8,582 | 2,671 | 442 | 370 | 261 | **175** |

</details>

<details><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,381 | 3,720 | 1,121 | 225 | 162 | 129 | **83.8** |
| SE-Euler-fixed-pid-sine | 2,448 | 3,903 | 1,137 | 237 | 176 | 132 | **84.1** |
| SE-Euler-floating-gravity-comp | 3,358 | 4,616 | 1,529 | 274 | 210 | 152 | **96.6** |

</details>

<details><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,348 | 3,738 | 1,124 | 228 | 162 | 129 | **83.8** |
| SE-Euler-fixed-pid-sine | 2,439 | 3,922 | 1,135 | 239 | 177 | 132 | **84.1** |
| SE-Euler-floating-gravity-comp | 3,315 | 4,632 | 1,521 | 277 | 211 | 152 | **96.6** |

</details>

<details><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,368 | 3,746 | 1,119 | 228 | 161 | 129 | **83.7** |
| SE-Euler-fixed-pid-sine | 2,456 | 3,924 | 1,135 | 243 | 177 | 132 | **84.1** |
| SE-Euler-floating-gravity-comp | 3,374 | 4,630 | 1,529 | 279 | 211 | 152 | **96.6** |

</details>

<details><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 1,815 | 2,931 | 836 | 188 | 128 | 98.5 | **64.2** |
| SE-Euler-fixed-pid-sine | 1,902 | 3,093 | 839 | 203 | 139 | 100 | **64.5** |
| SE-Euler-floating-gravity-comp | 2,746 | 3,530 | 1,209 | 231 | 171 | 121 | **75.3** |

</details>

<details><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 8,422 | 14,988 | 4,225 | 675 | 575 | 450 | **306** |
| SE-Euler-fixed-pid-sine | 8,682 | 15,591 | 4,351 | 734 | 655 | 459 | **307** |
| SE-Euler-floating-gravity-comp | 9,421 | 16,159 | 5,507 | 991 | 842 | 473 | **322** |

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
| 1 | 6,153 | 6,174 | 6,335 | 233,902 | 67,013 |
| 16 | 1,474 | 800 | 786 | 14,923 | 4,434 |
| 32 | 1,499 | 475 | 606 | 7,502 | 2,245 |
| 64 | 1,494 | 404 | 404 | 3,771 | 1,128 |
| 128 | 1,500 | 333 | 309 | 1,857 | 563 |
| 256 | 1,515 | 285 | 241 | 1,419 | 277 |
| 512 | 1,487 | 258 | 211 | 775 | 373 |
| 1024 | 1,499 | 247 | 200 | 394 | 227 |
| 2048 | 1,508 | 239 | 192 | 237 | 155 |
| 4096 | 1,494 | 231 | 191 | 166 | 125 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 24,824 | 24,661 | 24,767 | 1,261,984 | 457,164 |
| 16 | 6,533 | 2,661 | 2,588 | 92,544 | 42,895 |
| 32 | 6,592 | 1,689 | 1,687 | 53,016 | 28,492 |
| 64 | 6,607 | 1,777 | 1,143 | 26,816 | 14,321 |
| 128 | 6,669 | 1,603 | 1,079 | 13,823 | 7,284 |
| 256 | 6,632 | 1,219 | 953 | 7,188 | 3,842 |
| 512 | 6,738 | 1,090 | 986 | 4,046 | 2,107 |
| 1024 | 6,806 | 1,254 | 1,512 | 2,372 | 1,287 |
| 2048 | 7,197 | 1,503 | 1,601 | 1,505 | 899 |
| 4096 | 7,736 | 1,634 | 1,634 | 1,212 | 690 |
<!-- bench:end sweep-g1-aba-deriv -->

A CUDA call costs a launch whatever the batch, so at small batches it is far slower per
robot than the CPU; SIMD's per-robot cost is flat from about 16 robots on one thread and
keeps falling with the threads up to a few hundred robots, except for the algorithms with
large outputs (the ABA derivatives above), whose threaded cost rises again past about 512
robots once the outputs no longer fit in the caches. Where CUDA in double precision passes
SIMD on 16 threads depends on the algorithm: RNEA and ABA at 2048-4096 robots, forward
kinematics at 512-2048, CRBA at 1024-2048, the centroidal matrices at 2048-4096; the mass-matrix
inverse and the dense derivatives only on G1 and Talos (512-4096 robots), not on the smaller
robots within 4096.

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
| RNEA | 1.76x - 2.19x | 1.98x - 2.40x | 9.17x - 13.78x | 13.78x - 17.03x | 18.81x - 21.46x | 41.56x - 65.92x |
| ABA | 1.52x - 1.75x | 1.99x - 2.12x | 9.54x - 13.72x | 14.05x - 16.64x | 17.60x - 19.13x | 23.79x - 25.29x |
| CRBA | 0.92x - 1.21x | 0.67x - 2.01x | 1.63x - 10.60x | 1.63x - 13.92x | 13.60x - 18.02x | 32.04x - 52.46x |
| RNEA derivatives | 1.21x - 1.27x | 1.14x - 2.47x | 3.36x - 14.06x | 3.42x - 18.34x | 8.86x - 10.87x | 18.93x - 22.95x |
| ABA derivatives | 1.04x - 1.18x | 1.27x - 2.31x | 2.35x - 13.69x | 2.86x - 16.87x | 8.75x - 11.84x | 15.91x - 21.15x |
| Mass-matrix inverse | 0.77x - 0.90x | 1.27x - 1.86x | 5.43x - 11.67x | 5.21x - 14.12x | 11.35x - 13.46x | 18.67x - 20.31x |
| Forward kinematics | 1.10x - 1.44x | 1.40x - 2.20x | 2.36x - 10.77x | 2.21x - 13.20x | 15.59x - 21.31x | 49.45x - 66.22x |
| Frame poses | 0.62x - 0.89x | 0.96x - 3.07x | 1.13x - 10.32x | 1.09x - 10.99x | 18.96x - 22.30x | 36.13x - 53.00x |
| FK + frames | 0.91x - 1.16x | 1.15x - 1.82x | 1.47x - 4.60x | 1.40x - 5.22x | 14.96x - 20.47x | 44.97x - 52.98x |
| Body velocity | 1.05x - 1.37x | 1.19x - 1.99x | 1.63x - 7.81x | 1.58x - 9.27x | 17.51x - 20.87x | 43.58x - 57.72x |
| Target frame velocity | 2.44x - 2.55x | 1.15x - 1.47x | 0.52x - 0.55x | 0.57x - 0.60x | 8.06x - 8.56x | 10.16x - 10.73x |
| Body acceleration | 1.31x - 1.66x | 1.11x - 1.95x | 1.49x - 5.16x | 1.46x - 6.53x | 19.75x - 21.33x | 38.70x - 53.62x |
| Target frame acceleration | 2.59x - 2.74x | 1.09x - 1.39x | 0.48x - 0.51x | 0.53x - 0.56x | 7.54x - 8.11x | 9.47x - 10.04x |
| Jacobian tree (cached) | 0.98x - 1.22x | 0.80x - 2.71x | 1.90x - 7.70x | 2.00x - 10.73x | 19.55x - 25.12x | 35.16x - 52.44x |
| Body Jacobian, local (with FK) | 0.84x - 0.99x | 0.95x - 1.74x | 3.01x - 10.55x | 2.84x - 11.49x | 19.39x - 23.37x | 41.91x - 62.57x |
| Frame Jacobian, local (with FK) | 0.80x - 0.98x | 0.95x - 1.72x | 3.20x - 10.44x | 2.84x - 11.42x | 19.38x - 22.50x | 42.12x - 62.30x |
| COM Jacobian | 0.98x - 1.16x | 1.60x - 2.23x | 2.74x - 10.28x | 2.52x - 12.99x | 20.91x - 25.10x | 42.34x - 69.39x |
| Constrained ABA | - | 2.22x - 2.62x | 11.08x - 15.23x | 17.32x - 18.97x | 20.01x - 22.16x | 33.14x - 38.38x |
| Constrained ABA derivatives | - | 0.73x - 2.71x | 2.01x - 12.59x | 2.27x - 16.05x | 3.64x - 13.21x | 5.90x - 21.62x |
| Centroidal derivatives | 1.33x - 1.47x | 1.07x - 1.59x | 5.51x - 7.47x | 7.13x - 12.05x | 18.66x - 20.57x | 34.51x - 41.79x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.21x - 3.07x | 1.94x - 2.09x |
| ABA | 1.32x - 1.36x | 1.54x - 1.59x |
| CRBA | 2.36x - 3.24x | 1.83x - 2.00x |
| Forward kinematics | 2.49x - 3.34x | 1.82x - 1.98x |
| Frame poses | 1.62x - 2.79x | 1.92x - 2.00x |
| Body velocity | 2.22x - 3.26x | 1.74x - 1.93x |
| Body acceleration | 1.96x - 2.60x | 1.74x - 1.90x |
| Target frame velocity | 1.22x - 1.27x | 1.94x - 1.99x |
| Jacobian tree | 1.69x - 2.62x | 1.96x - 2.04x |
| Body Jacobian, local (with FK) | 2.16x - 3.11x | 1.75x - 1.90x |
| Frame Jacobian, local (with FK) | 2.17x - 3.11x | 1.75x - 1.90x |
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

- **One robot, against Pinocchio.** The scalar CPU is faster for RNEA (1.76-2.19x), ABA
  (1.52-1.75x), the RNEA derivatives (1.21-1.27x), the ABA derivatives (1.04-1.18x), the
  centroidal derivatives (1.33-1.47x), forward kinematics (1.10-1.44x), body velocities and
  accelerations, and the target-frame queries (2.4-2.7x). It is level on CRBA (0.92-1.21x)
  and behind on the standalone mass-matrix inverse (0.77-0.90x), on frame poses
  (0.62-0.89x, small cells and among the noisier ones) and on the local-frame target
  Jacobians computed from `q` (0.80-0.99x). Pinocchio is a single-robot scalar reference
  here (Eigen may still vectorize inside one robot, which is not the same thing as packing
  robots across lanes).
- **SIMD.** On one thread, packing four robots per AVX2 lane set gives about 2x per robot
  for RNEA and ABA (1.98-2.40x); the memory-heavier rows gain less. The 8 physical cores add
  another 3.8-6.9x on RNEA and ABA, and hyper-threading (16 threads) another 14-53%. The
  target-frame queries, a few nanoseconds per robot, lose on the threaded backends: thread
  dispatch costs more than the query.
- **Threaded batches, against Pinocchio.** Looping Pinocchio over the batch on 16 threads
  is 11-12x faster than one thread for RNEA and ABA at 4096 robots, and SIMD on 16 threads
  is still 2.1-3.0x (RNEA) and 2.0-2.5x (ABA) faster. For CRBA, the mass-matrix inverse and
  the dense derivatives it is 1.2-2.1x faster on the smaller robots (A1, Arm, Go2, Panda) but
  behind on the large outputs: Talos from 1024 robots (0.38-0.49x) and G1 at 4096 (0.74-0.96x).
  There SIMD scales only 2.2-2.4x from 1 to 16 threads (Talos; 6-7.6x on the smaller
  robots) and is slower than Articulus's own scalar loop on 16 threads (Talos CRBA: 0.41x):
  most likely because the coordinate-major batch layout spreads each robot's output over the
  whole batch (tens of megabytes in all), while the loops write one contiguous block per
  robot. The scalar loops keep their single-robot ratios (RNEA 1.36-1.68x, ABA 1.30-1.58x
  over Pinocchio on 16 threads).
- **CUDA** is 14-21x (double) and 24-66x (single precision) faster per robot than one scalar
  CPU robot for the dynamics at 4096 robots, and the dense derivatives 9-12x and 16-23x.
  Single precision gains the most on the kinematics and RNEA (2.2-3.3x over double) and the
  least on ABA (1.3x) and the target-frame queries (1.2x). At small batches a CUDA call is
  launch-bound and slower than the CPU (see "Batch size").
- **End-to-end** values show the transfer floor: for small algorithms, moving the state and
  outputs can dominate the device computation, and for the dense outputs (CRBA, the inverse,
  the derivatives) the transfers leave CUDA behind Pinocchio on 16 threads even at 4096
  robots (see the speed-up figure). Applications should keep data resident on the device
  when chaining several CUDA algorithms (the Python bindings' `*_cuda` forms and
  `articulus.torch` do).
- **Matrix-free products** beat the dense route on every robot and backend, by more on the
  larger robots (see the products figure): the RNEA products are 2.7-3.4x faster on one CPU
  robot and 3.1-28x on 4096 robots on SIMD with 16 threads (Talos 27-28x), the ABA products
  1.7-2.7x and 2.3-21x.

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
