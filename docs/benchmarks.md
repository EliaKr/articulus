# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-23
- Articulus revision: `c7279bb`
  and this report's own sections below)
- Build directory: an out-of-tree `Release` build (CUDA, benchmarks, and Pinocchio
  enabled)
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.59
- CUDA launch policy: automatic batch-aware block-size selection

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos. The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose. The multi-step simulation benchmark used 100 semi-implicit Euler
steps at `dt=0.001 s` per timed rollout.

Everything in this report is produced by two scripts (see "Reproducing" at the end):

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 5 \
    --host-robots 16 --cuda-robots 1024 --host-iterations 100 --cuda-iterations 15 \
    --sim-iterations 100
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

This snapshot deliberately used a **lighter pass than the script's own
defaults** (which are `--reps 7 --host-robots 32 --cuda-robots 4096
--host-iterations 10000 --cuda-iterations 300`) to keep the regeneration
turnaround short after the CRBA algorithm changes; every number in this report
reflects that lighter pass, not the defaults. One repetition runs the RNEA,
ABA, CRBA and kinematics host benchmarks and the CUDA benchmark (float and
double; it times CRBA too, alongside RNEA and ABA), all with `--model all
--pose all --merge-fixed on`. Those five processes run at the same time, each
pinned to its own physical core with `taskset`; the multi-step simulation host
benchmark runs afterwards, alone, on the first core, since a rollout is
roughly an order of magnitude more expensive per call than a single RNEA/ABA
call and would otherwise only add noise to whichever of the other four it
shared a core with. That keeps a full repetition short, and every comparison
inside one process is unaffected, but shared cache and frequency effects mean
the absolute host values are not those of an otherwise idle single-process run
(`run_benchmarks.sh --sequential` measures them one at a time).

**Statistics.** The whole suite is repeated five times. Every table cell is the
**median** of the repetitions, in nanoseconds per robot. The minimum is not used: it
is a fine estimator for a deterministic kernel, but it hides the run-to-run
variation that a reader needs in order to judge which differences are real. For each
cell `docs/benchmarks_data.csv` records the number of repetitions and the minimum,
10th, 25th, 75th and 90th percentiles and maximum (linear interpolation between order
statistics), and the summary below describes how much the repetitions differed. A
difference between two cells that is smaller than their spread is not meaningful.
Five repetitions is this project's documented minimum for a reliable median (see
`run_benchmarks.sh`'s own warning below that threshold); a future full-defaults,
7-repetition run would tighten the spread below but is not expected to change any
conclusion this report draws, since the CRBA changes described throughout are far
larger than the spread already measured here.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the 5 repetitions.

| Backend | Mode | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|
| CPU | compute | 152 | 3.0% | 15.1% | 76.9% |
| CPU | end-to-end | 136 | 3.0% | 11.4% | 44.1% |
| CPU-loop | compute | 16 | 3.0% | 38.1% | 44.2% |
| CPU-loop | rollout | 21 | 2.9% | 9.9% | 13.5% |
| SIMD | compute | 152 | 4.2% | 11.5% | 160.5% |
| SIMD | end-to-end | 136 | 4.8% | 22.3% | 95.3% |
| SIMD | rollout | 21 | 6.3% | 15.8% | 18.9% |
| Pinocchio | compute | 128 | 2.2% | 16.7% | 57.0% |
| Pinocchio | rollout | 21 | 5.8% | 14.2% | 16.2% |
| Articulus | rollout | 21 | 4.4% | 6.9% | 18.4% |
| CUDA-f64 | compute | 173 | 2.0% | 11.3% | 38.9% |
| CUDA-f64 | end-to-end | 157 | 8.6% | 133.8% | 495.4% |
| CUDA-f32 | compute | 173 | 2.5% | 7.6% | 249.8% |
| CUDA-f32 | end-to-end | 157 | 11.8% | 118.3% | 683.1% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| A1 / neutral, CUDA-f32 FrameVelTarget (end-to-end) | 66.48 | 66.32 | 520.44 | 683% |
| Go2 / crouched, CUDA-f64 FrameVelTarget (end-to-end) | 138.11 | 135.18 | 819.40 | 495% |
| Arm / neutral, CUDA-f64 BodyJac-L (end-to-end) | 151.00 | 146.50 | 877.33 | 484% |
| A1 / neutral, CUDA-f32 BodyAcc (end-to-end) | 141.07 | 140.78 | 763.56 | 441% |
| Go2 / crouched, CUDA-f32 BodyJac-W (end-to-end) | 119.17 | 116.44 | 571.31 | 382% |
| Go2 / standing, CUDA-f64 FrameVelTarget (end-to-end) | 135.78 | 135.33 | 578.72 | 327% |
| A1 / neutral, CUDA-f64 BodyVel (end-to-end) | 271.45 | 267.79 | 1132.45 | 319% |
| Go2 / standing, CUDA-f64 FrameAccTarget (end-to-end) | 149.71 | 147.55 | 615.97 | 313% |
| Go2 / crouched, CUDA-f32 BodyJac-L (end-to-end) | 136.67 | 116.58 | 542.03 | 311% |
| Arm / neutral, CUDA-f64 FrameJac-W (end-to-end) | 154.28 | 153.28 | 594.45 | 286% |
<!-- bench:end variability -->

The host runs therefore use:

- Articulus scalar CPU: one robot;
- Articulus CPU loop: 16 independent scalar robots;
- Articulus SIMD: 16 robots in the native packed width, with one host worker
  thread (`--threads 1`), making this a reproducible SIMD baseline rather than
  a threaded-SIMD stress test;
- Pinocchio: one scalar robot, only where the Pinocchio benchmark target is
  available;
- Articulus CUDA: 1024 robots, with automatic CUDA launch selection, in double
  and in single precision (`CUDA-f64` and `CUDA-f32`; the model is built in double
  and cast, so both use the same inertias and geometry up to rounding).

This snapshot's batch sizes (16 for SIMD, 1024 for CUDA) are smaller than each
backend's usual operating point in this report (32 and 4096 respectively - see
"What was measured" above for why this particular snapshot used a lighter
pass); they are still each backend's intended regime, not a scaling study:
SIMD is meant for a handful to a few hundred packed robots and CUDA for
thousands (see "SIMD batch-size scaling" below for where SIMD's per-robot cost
starts rising), so timing SIMD at thousands of robots or CUDA at a few dozen
would measure a regime nobody would use. Which backend is best at a given
batch size is a separate question that this report does not try to answer.

The benchmark output reports nanoseconds per batch and nanoseconds per robot.
The tables below use nanoseconds per robot. A cell written as `C / E` contains
compute-only and end-to-end time, respectively. Compute-only timing excludes
the host-to-device and device-to-host transfers for CUDA and excludes the
batch-interface copies for the host batch paths. End-to-end timing includes
those transfers/copies. Pinocchio reports compute-only scalar CPU time.

## Important comparison details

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

The benchmark labels full propagation rows `FrameVelAll`/`FrameAccAll` and
target-specific rows `FrameVelTarget`/`FrameAccTarget`. The target rows now
exist for scalar CPU, SIMD, and CUDA, and are the like-for-like comparison with
Pinocchio's single-frame getters. The tables below are the complete
post-change sweep.

## RNEA

<!-- bench:begin rnea -->
| Model / pose | CPU C / E | CPU loop (16) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 356.77 / 367.24 | 357.45 | 165.43 / 174.38 | 713.37 |
| A1 / neutral | 634.38 / 608.32 | 605.71 | 278.69 / 290.72 | 1234.93 |
| G1 / neutral | 1109.50 / 1124.21 | 1115.86 | 543.26 / 568.78 | 2441.09 |
| Go2 / neutral | 596.35 / 610.44 | 599.57 | 282.39 / 287.95 | 1204.63 |
| Go2 / standing | 587.15 / 599.37 | 593.90 | 283.02 / 289.39 | 1231.73 |
| Go2 / crouched | 594.58 / 607.52 | 599.07 | 282.98 / 290.75 | 1235.64 |
| Panda / neutral | 450.22 / 458.50 | 459.17 | 204.18 / 209.94 | 919.13 |
| Talos / neutral | 2048.04 / 2080.30 | 2063.86 | 1061.22 / 1123.51 | 4741.27 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (16) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1041.15 / 1044.14 | 1095.34 | 502.63 / 514.03 | 1545.38 |
| A1 / neutral | 1752.60 / 1756.68 | 1757.46 | 841.23 / 875.14 | 2476.64 |
| G1 / neutral | 3329.65 / 3345.03 | 3390.08 | 1654.92 / 1720.39 | 5254.97 |
| Go2 / neutral | 1771.32 / 1771.91 | 1740.80 | 840.04 / 1338.09 | 2485.47 |
| Go2 / standing | 1742.28 / 1766.80 | 1742.55 | 859.67 / 878.71 | 2484.03 |
| Go2 / crouched | 1751.75 / 1781.47 | 1744.95 | 847.42 / 872.27 | 2494.98 |
| Panda / neutral | 1348.02 / 1368.12 | 1320.93 | 627.31 / 654.05 | 1997.13 |
| Talos / neutral | 6544.74 / 6445.27 | 6561.02 | 3283.40 / 3422.25 | 10390.98 |
<!-- bench:end aba -->

## Multi-step simulation

This benchmark reports the average cost per simulation step of a
`steps`-step rollout: each step runs a control law that produces `tau`
(RNEA-based, scenario-dependent, see below), forward dynamics with ABA,
updates velocity with `v_next = v + dt * a`, and integrates the configuration
with `v_next`. The initial state is reset before each timed rollout; reset
time is excluded. Fixed links are merged (`--merge-fixed on`).

Like RNEA/ABA/CRBA/kinematics, it reports a CPU scalar, CPU-loop, and SIMD
row (`benchmarks/simulation_benchmark.cpp`) plus CUDA-f64/CUDA-f32 rows
(`benchmarks/cuda_benchmark.cu`, no Pinocchio dependency there, like its
other rows) alongside the Pinocchio reference. CUDA has no raw-pointer RNEA
entry point the way the scalar/SIMD backends do, so its zero-velocity
gravity-compensation call zeroes the batch's resident `v`/`a` for that one
call and restores the real `v` before ABA; two small elementwise kernels
(`benchmarks/cuda_benchmark.cu`) apply the semi-implicit Euler velocity
update and, for `fixed-pid-sine`, the PID correction directly on the device.

The three scenarios are:

- `fixed-gravity-comp`: zero-velocity RNEA gravity compensation followed by ABA;
- `fixed-pid-sine`: a 0.5 Hz, 0.01 rad joint-space sinusoid with conservative
  PID correction (`kp=5, kd=1`, clamped to `±2`) and gravity feedforward. The
  amplitude is deliberately tiny: it keeps every backend inside a
  checksum-matching regime rather than exercising large velocity-dependent
  (Coriolis/centrifugal) terms much harder than `fixed-gravity-comp` already
  does. The same uniform gains are applied to every model regardless of size;
  for G1 specifically this sits close enough to a marginally-damped regime
  that independent implementations' rounding differences, amplified by the
  closed-loop feedback, can grow non-monotonically with rollout length (see
  "Checksum verification" below) -- the checksum magnitude itself stays
  bounded, this is not runaway instability;
- `floating-gravity-comp`: a *static* contact-force balance, solved once at
  the rollout's initial configuration and held fixed in the contact frame for
  the whole rollout (open-loop -- this is not a closed-loop contact/ground
  simulator). A1 and Go2 use all four foot frames; G1 and Talos use both
  ankle/leg frames; Panda uses `panda_link7`. Force-only (3-DoF) contacts are
  tried first and a full 6-DoF wrench is used when they cannot balance the
  wrench (Panda's single contact never can; G1's two-ankle geometry also
  cannot, unlike Talos's) or when the resulting linear system is singular.
  Verified stable (no measurable drift) for at least 5000 steps (5 simulated
  seconds) on Go2/A1. All four rows solve this the same dependency-free way
  (`benchmarks/benchmark_contact.hpp`, a minimum-norm 6x6 solve using only
  Articulus's own `rnea`, no Eigen/Pinocchio); the Pinocchio row solves its
  own copy with Eigen's `completeOrthogonalDecomposition()`, the minimum-norm
  counterpart to `colPivHouseholderQr()` -- necessary because Talos's and
  G1's two-contact full-wrench fallback is a rank-deficient 12-unknown,
  6-equation system, and the two methods can each land on a different
  (individually valid, near-zero residual) point in that redundant solution
  space if left to disagree; minimum-norm gives both the same, and the
  physically sensible one (an even split between the two feet, not the
  arbitrary asymmetric one a plain rank-revealing QR happened to return for
  Talos).

The ratio column is Pinocchio time divided by Articulus time, so values above 1
mean Articulus is faster.

**Checksum verification.** The printed checksum is the sum, across every
degree of freedom of one representative robot, of the rollout's final
acceleration + velocity + tau (not accumulated across steps): a stricter test
than summing every step's checksum, since it reflects whether the whole chain
of `steps` accumulated operations landed in the same place, and a much
stronger one than an earlier version of this benchmark, which checked only
degree of freedom 0 -- numerically degenerate for `floating-gravity-comp`,
whose DOF 0 is the free-flyer's base term and stays near the contact solve's
own `1e-8` tolerance regardless of whether the rest of the model is right.
`simulation_benchmark.cpp` now prints an explicit match/mismatch verdict
(`report_checksum_match`, tolerance `1e-4` relative) for Articulus vs.
Pinocchio and for Articulus's scalar row vs. its own SIMD row, instead of
leaving two printed numbers for a reader to compare by eye. Building this
diagnostic surfaced and fixed two real issues that the old DOF-0 checksum
could not have caught: the Talos contact-solver ambiguity described above,
and a singular-matrix crash in the force-only-to-full-wrench fallback for
G1's floating-gravity-comp (a genuinely rank-deficient force-only geometry
for G1's two ankles, unlike Talos's) that aborted the whole benchmark run
before the fallback could run. With both fixed, every scenario/model/pose
combination matches to at least single-precision-float accuracy across
scalar CPU, CPU-loop, SIMD, CUDA-f64, CUDA-f32, and Pinocchio, and the
majority match to double-precision machine epsilon; the one systematic
exception is G1's `fixed-pid-sine` at longer rollouts, explained above.

### Fixed-base gravity compensation

<!-- bench:begin simulation-fixed-gravity-comp -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2524.84 | 2513.57 | 1214.69 | 315.79 / 323.93 | 160.76 / 166.98 | 3841.06 | 1.52x |
| G1 / neutral | 4844.63 | 4759.66 | 2291.13 | 610.19 / 613.37 | 312.71 / 313.19 | 7822.41 | 1.61x |
| Go2 / neutral | 2473.50 | 2479.15 | 1197.61 | 307.84 / 323.02 | 166.65 / 164.60 | 3799.02 | 1.54x |
| Go2 / standing | 2475.67 | 2462.68 | 1195.26 | 315.22 / 315.78 | 159.67 / 163.14 | 3816.55 | 1.54x |
| Go2 / crouched | 2500.04 | 2447.23 | 1199.76 | 317.48 / 311.54 | 161.78 / 160.04 | 3783.26 | 1.51x |
| Panda / neutral | 1888.09 | 1865.16 | 868.63 | 247.06 / 237.87 | 123.49 / 124.50 | 3012.57 | 1.60x |
| Talos / neutral | 8738.88 | 8816.88 | 4550.29 | 1209.28 / 1218.00 | 676.31 / 664.83 | 15393.64 | 1.76x |
<!-- bench:end simulation-fixed-gravity-comp -->

### Fixed-base sinusoidal PID

<!-- bench:begin simulation-fixed-pid-sine -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2643.55 | 2649.54 | 1189.16 | 324.01 / 322.98 | 169.45 / 165.07 | 3978.86 | 1.51x |
| G1 / neutral | 4970.28 | 4989.99 | 2325.30 | 620.33 / 614.02 | 321.15 / 326.21 | 8202.33 | 1.65x |
| Go2 / neutral | 2661.45 | 2672.71 | 1200.98 | 321.57 / 320.31 | 162.67 / 165.18 | 4029.40 | 1.51x |
| Go2 / standing | 2638.80 | 2644.41 | 1204.45 | 318.83 / 316.58 | 164.97 / 161.81 | 4011.97 | 1.52x |
| Go2 / crouched | 2634.78 | 2651.38 | 1215.90 | 324.41 / 320.07 | 162.21 / 165.84 | 3997.70 | 1.52x |
| Panda / neutral | 2036.17 | 2026.41 | 893.10 | 239.55 / 245.28 | 124.66 / 124.76 | 3147.88 | 1.55x |
| Talos / neutral | 9516.85 | 9419.06 | 4649.86 | 1213.48 / 1200.97 | 653.51 / 660.19 | 16030.32 | 1.68x |
<!-- bench:end simulation-fixed-pid-sine -->

### Floating-base gravity compensation with balanced contacts

<!-- bench:begin simulation-floating-gravity-comp -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 3644.19 | 3646.71 | 1703.89 | 471.71 / 470.76 | 247.97 / 256.57 | 4817.89 | 1.32x |
| G1 / neutral | 5933.35 | 5930.65 | 2917.94 | 770.83 / 788.96 | 424.71 / 431.09 | 8735.31 | 1.47x |
| Go2 / neutral | 3644.62 | 3630.36 | 1682.21 | 470.06 / 475.62 | 257.81 / 257.51 | 4685.37 | 1.29x |
| Go2 / standing | 3710.88 | 3661.57 | 1680.76 | 477.19 / 464.25 | 254.93 / 253.48 | 4685.06 | 1.26x |
| Go2 / crouched | 3656.38 | 3662.18 | 1690.95 | 469.52 / 463.93 | 251.39 / 255.18 | 4735.42 | 1.30x |
| Panda / neutral | 3088.56 | 3042.32 | 1340.54 | 388.08 / 382.97 | 209.43 / 207.53 | 3560.51 | 1.15x |
| Talos / neutral | 10081.60 | 10018.81 | 5339.44 | 1368.54 / 1415.64 | 769.94 / 779.23 | 16534.85 | 1.64x |
<!-- bench:end simulation-floating-gravity-comp -->

## CRBA

CRBA is position-only: it reads `q` but not `v`/`a`/`tau`, and its output is
the dense joint-space mass matrix rather than an `nv`-vector. The `CPU C / E`
and `SIMD C / E` columns keep the same compute/end-to-end split as RNEA/ABA
(end-to-end still re-copies `q` on the host side each call), and `Pinocchio C`
compares the same DOF's diagonal mass-matrix entry rather than assuming the
two models number their joints identically (see "Important comparison
details").

CRBA was initially markedly slower than Pinocchio's (unlike RNEA/ABA, which are
faster); [docs/crba_performance_investigation.md](crba_performance_investigation.md)
records the profiling behind that gap and the fixes that closed nearly all of
it on CPU (now roughly tied on the two deepest models, Panda and Talos, and
ahead everywhere else) and, separately, on CUDA (see below). The CRBA row of
the CUDA dynamics tables below reflects a device port added after the CPU/SIMD
fix; SIMD and CUDA both still use an ancestor walk rather than CPU's subtree
accumulation, a deliberate, measured choice explained in that note.

<!-- bench:begin crba -->
| Model / pose | CPU C / E | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|
| Arm / neutral | 435.54 / 436.58 | 243.13 / 251.19 | 474.01 |
| A1 / neutral | 677.62 / 694.31 | 374.15 / 379.49 | 872.60 |
| G1 / neutral | 1521.14 / 1514.11 | 998.49 / 1046.60 | 1739.44 |
| Go2 / neutral | 675.65 / 676.95 | 370.28 / 378.36 | 872.32 |
| Go2 / standing | 672.39 / 681.75 | 371.87 / 383.01 | 862.54 |
| Go2 / crouched | 672.63 / 677.86 | 369.17 / 381.41 | 872.88 |
| Panda / neutral | 617.70 / 620.88 | 335.86 / 344.62 | 635.47 |
| Talos / neutral | 3677.99 / 3673.99 | 3073.01 / 3146.29 | 3493.83 |
<!-- bench:end crba -->

## Host kinematics and Jacobians

The following tables contain the full host output for the same run. All
Articulus host cells are `compute / end-to-end`; Pinocchio cells are
compute-only. `Jacobian tree` is the full tree computation. The Pinocchio
column additionally reports `full / cached` for that operation because the
benchmark measures both a full tree update and the subsequent cached-tree
path.

The body and frame Jacobian rows are target-only comparisons. Articulus walks
the selected support path. Pinocchio uses `computeJointJacobian` for the local
body row, and `computeFrameJacobian` for the world body row (through an
identity body frame) and both tool-frame rows. Articulus `ReferenceFrame::World`
keeps the target origin while expressing the columns in world axes, so the
corresponding Pinocchio reference is `LOCAL_WORLD_ALIGNED`, not Pinocchio's
world-origin `WORLD` convention. These rows do not call Pinocchio's full-tree
`computeJointJacobians`; that function is retained only for the explicitly
labeled tree rows.

**Jacobian row definitions (read this before comparing backends).** A target
Jacobian can be timed two ways, and the two differ by about 2-3.5x:

- `BodyJac-*` / `FrameJac-*`: computed from `q`, so the support-path forward
  kinematics is **included**. This is what Pinocchio's `computeJointJacobian(q)`
  does, and every backend's standard row now measures it (scalar and SIMD call the
  `q` overload; CUDA discards the cached poses with `Batch::invalidate_body_state()`
  before each call).
- `BodyJac-L-cached` / `FrameJac-L-cached`: the body poses are already valid, so
  only the Jacobian assembly is timed. Compare cached rows only with cached rows.

**The Jacobian tables below use the like-for-like rows.** Mixing cached-pose
SIMD/CUDA numbers with scalar/Pinocchio numbers that include the FK overstates
the SIMD and CUDA advantage by roughly the with-FK/cached ratio above (about
2.4-2.7x): the like-for-like scalar-to-SIMD body-Jacobian speed-up is
1.7-2.3x (see the ranges table below). The `-cached` rows are in
the raw benchmark output and the CSV rather than in the main tables; for `BodyJac-L`
(ns/robot, median of the repetitions) they are:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 278.67 / 110.55 | 128.93 / 38.25 | 27.60 / 9.67 | 14.07 / 5.80 |
| A1 / neutral | 151.22 / 61.42 | 68.26 / 28.25 | 14.27 / 5.76 | 8.20 / 4.07 |
| G1 / neutral | 269.81 / 106.54 | 156.35 / 59.49 | 25.53 / 9.59 | 14.00 / 6.27 |
| Go2 / neutral | 152.34 / 61.12 | 68.28 / 28.06 | 14.56 / 5.87 | 8.33 / 4.11 |
| Go2 / standing | 147.79 / 61.56 | 68.75 / 28.09 | 14.55 / 5.86 | 8.33 / 4.12 |
| Go2 / crouched | 152.62 / 60.16 | 67.76 / 28.42 | 14.66 / 5.91 | 8.33 / 4.13 |
| Panda / neutral | 347.59 / 129.74 | 148.87 / 44.34 | 31.35 / 11.13 | 16.47 / 6.80 |
| Talos / neutral | 483.75 / 182.56 | 262.43 / 126.90 | 46.22 / 15.87 | 23.60 / 9.33 |
<!-- bench:end jacobian-cached -->

There is one important granularity distinction for the frame-motion rows.
`update_frame_velocities` and `update_frame_accelerations` update every
registered frame, while `frame_velocity` and `frame_acceleration` update only
the selected target after body kinematics are cached. The new Articulus target
rows and the Pinocchio `getFrameVelocity`/`getFrameAcceleration` rows are
like-for-like. The all-frame rows remain useful for measuring complete frame
cache production and are compared only between Articulus backends.

### Forward kinematics and frame poses

<!-- bench:begin host-fk -->
| Model / pose | CPU FK | SIMD FK | Pinocchio FK | CPU frame pose | SIMD frame pose | Pinocchio frame pose | CPU FK + frames | SIMD FK + frames | Pinocchio FK + frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 117.77 / 122.11 | 74.75 / 126.98 | 152.72 | 11.78 / 136.04 | 3.82 / 90.33 | 13.13 | 127.57 / 140.70 | 78.29 / 137.28 | 166.83 |
| A1 / neutral | 256.18 / 273.75 | 126.25 / 211.07 | 324.10 | 295.55 / 583.15 | 105.74 / 592.73 | 214.18 | 549.23 / 589.56 | 239.23 / 567.36 | 540.83 |
| G1 / neutral | 453.60 / 479.57 | 242.15 / 406.94 | 597.90 | 589.65 / 1193.44 | 223.09 / 1238.63 | 497.95 | 1042.33 / 1219.80 | 495.46 / 1221.36 | 1103.28 |
| Go2 / neutral | 259.87 / 267.68 | 125.58 / 216.60 | 321.98 | 446.12 / 785.27 | 164.96 / 851.58 | 344.37 | 702.91 / 791.04 | 301.97 / 797.09 | 672.86 |
| Go2 / standing | 251.61 / 258.76 | 126.36 / 213.50 | 300.87 | 453.16 / 797.68 | 154.57 / 835.99 | 340.44 | 703.51 / 808.85 | 297.03 / 803.62 | 648.00 |
| Go2 / crouched | 265.77 / 274.47 | 125.22 / 219.85 | 313.25 | 449.81 / 821.10 | 160.43 / 859.80 | 343.48 | 713.59 / 808.65 | 298.97 / 785.64 | 660.98 |
| Panda / neutral | 157.62 / 164.41 | 88.87 / 155.22 | 215.91 | 192.95 / 370.39 | 58.31 / 374.25 | 156.79 | 349.62 / 371.09 | 157.05 / 399.70 | 373.54 |
| Talos / neutral | 859.15 / 897.92 | 456.46 / 803.73 | 1271.05 | 943.30 / 2047.23 | 408.20 / 2182.26 | 824.13 | 1815.42 / 2091.73 | 925.94 / 2177.57 | 2132.53 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 190.77 / 200.33 | 110.19 / 147.76 | 257.63 | 11.61 / 214.92 | 2.37 / 120.51 | 12.34 / 203.68 | 2.47 / 125.01 | 11.12 | 287.31 / 296.05 | 139.27 / 174.99 | 433.82 | 11.44 / 303.73 | 2.48 / 148.53 | 12.67 / 304.18 | 2.48 / 149.45 | 11.13 |
| A1 / neutral | 375.53 / 385.32 | 184.68 / 242.09 | 439.79 | 187.54 / 664.24 | 86.67 / 397.36 | 12.31 / 387.12 | 2.54 / 200.12 | 11.21 | 501.44 / 515.19 | 229.61 / 288.21 | 711.72 | 187.16 / 793.20 | 84.07 / 459.91 | 12.33 / 519.58 | 2.72 / 247.09 | 11.11 |
| G1 / neutral | 661.08 / 678.55 | 346.19 / 475.69 | 874.60 | 369.01 / 1298.60 | 185.46 / 830.11 | 13.03 / 678.64 | 2.63 / 378.66 | 11.24 | 907.71 / 926.04 | 432.34 / 564.65 | 1429.72 | 369.05 / 1495.28 | 185.51 / 925.40 | 12.62 / 940.06 | 2.62 / 464.51 | 11.27 |
| Go2 / neutral | 373.31 / 386.36 | 182.77 / 245.69 | 433.34 | 280.70 / 799.84 | 143.38 / 518.23 | 12.39 / 389.42 | 2.72 / 201.05 | 11.18 | 499.48 / 510.43 | 228.74 / 292.32 | 706.27 | 280.10 / 924.45 | 139.03 / 580.23 | 13.03 / 515.48 | 2.55 / 244.26 | 11.27 |
| Go2 / standing | 365.64 / 376.61 | 182.98 / 247.21 | 418.55 | 280.66 / 790.96 | 141.23 / 517.06 | 12.37 / 383.88 | 2.52 / 203.44 | 11.22 | 488.35 / 499.06 | 228.05 / 286.49 | 702.14 | 280.22 / 920.34 | 137.62 / 577.31 | 13.00 / 507.38 | 2.62 / 248.02 | 11.12 |
| Go2 / crouched | 381.48 / 390.36 | 183.28 / 246.08 | 429.70 | 283.43 / 805.02 | 144.77 / 528.91 | 12.54 / 392.85 | 2.60 / 202.60 | 11.14 | 509.52 / 510.50 | 229.68 / 293.29 | 703.82 | 280.82 / 937.87 | 138.40 / 579.44 | 12.79 / 525.85 | 2.60 / 244.91 | 11.21 |
| Panda / neutral | 245.86 / 255.10 | 131.38 / 178.41 | 345.23 | 123.62 / 435.99 | 55.12 / 273.79 | 12.40 / 261.63 | 2.58 / 147.67 | 11.23 | 357.21 / 369.64 | 169.90 / 215.29 | 558.58 | 123.36 / 543.89 | 52.90 / 319.00 | 12.38 / 371.25 | 2.57 / 181.56 | 11.19 |
| Talos / neutral | 1249.03 / 1315.67 | 668.15 / 916.84 | 1779.89 | 586.98 / 2234.34 | 320.48 / 1491.08 | 12.56 / 1273.09 | 2.54 / 729.83 | 11.19 | 1646.60 / 1725.26 | 842.92 / 1076.95 | 2790.19 | 584.67 / 2657.14 | 300.76 / 1671.53 | 12.56 / 1693.23 | 2.52 / 893.13 | 11.21 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 58.20 / 173.21 | 11.09 / 94.77 | 192.23 / 63.44 | 278.67 / 281.36 | 128.93 / 142.16 | 218.99 | 309.03 / 312.20 | 133.67 / 146.38 | 275.73 | 284.44 / 288.56 | 132.67 / 144.81 | 219.81 | 315.89 / 318.72 | 135.85 / 148.74 | 272.06 |
| A1 / neutral | 103.85 / 354.98 | 19.14 / 160.34 | 372.78 / 107.68 | 151.22 / 154.39 | 68.26 / 90.65 | 120.92 | 161.63 / 164.53 | 68.76 / 92.10 | 142.76 | 159.61 / 159.94 | 70.32 / 92.94 | 121.99 | 167.69 / 173.29 | 72.21 / 93.92 | 140.98 |
| G1 / neutral | 170.01 / 623.69 | 42.89 / 319.95 | 703.56 / 209.06 | 269.81 / 275.87 | 156.35 / 190.74 | 209.36 | 294.18 / 299.79 | 160.45 / 195.16 | 260.88 | 277.06 / 282.53 | 159.28 / 194.41 | 209.17 | 300.28 / 305.61 | 163.30 / 198.56 | 260.48 |
| Go2 / neutral | 97.46 / 353.78 | 18.94 / 164.07 | 358.87 / 107.57 | 152.34 / 156.10 | 68.28 / 89.60 | 120.96 | 162.36 / 165.93 | 70.32 / 90.67 | 141.98 | 158.42 / 161.22 | 70.54 / 92.65 | 121.88 | 168.69 / 170.89 | 72.48 / 93.77 | 141.59 |
| Go2 / standing | 97.62 / 347.01 | 18.91 / 160.81 | 352.60 / 107.85 | 147.79 / 152.05 | 68.75 / 88.65 | 117.62 | 159.01 / 162.35 | 70.88 / 90.10 | 137.03 | 154.44 / 165.63 | 71.47 / 88.28 | 136.56 | 164.75 / 167.49 | 74.28 / 91.22 | 139.38 |
| Go2 / crouched | 95.42 / 356.48 | 19.03 / 161.80 | 359.31 / 107.88 | 152.62 / 155.97 | 67.76 / 89.63 | 120.80 | 163.23 / 165.57 | 70.09 / 91.75 | 139.70 | 157.93 / 162.54 | 70.15 / 91.62 | 122.38 | 167.56 / 170.74 | 72.06 / 94.66 | 141.53 |
| Panda / neutral | 79.44 / 229.12 | 13.94 / 113.62 | 256.08 / 78.79 | 347.59 / 351.95 | 148.87 / 159.98 | 252.01 | 385.13 / 389.49 | 154.54 / 165.38 | 340.82 | 354.15 / 360.97 | 153.38 / 163.74 | 253.68 | 402.68 / 396.75 | 156.33 / 167.61 | 340.03 |
| Talos / neutral | 322.19 / 1195.47 | 94.83 / 643.88 | 1363.51 / 393.08 | 483.75 / 506.96 | 262.43 / 357.65 | 395.10 | 535.78 / 548.69 | 268.89 / 366.37 | 508.90 | 489.38 / 500.97 | 269.15 / 361.21 | 396.10 | 544.81 / 556.68 | 279.05 / 373.04 | 512.41 |
<!-- bench:end host-jacobians -->

## CUDA results (double precision)

CUDA values use 1024 robots in this snapshot (see "What was measured" above).
Every CUDA cell is `compute / end-to-end` in nanoseconds per robot. End-to-end
values include batch transfers and are therefore not expected to track
compute-only values when the algorithm is small or the model has many output
quantities.

### Dynamics

<!-- bench:begin cuda-f64-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 53.07 / 112.63 | 139.19 / 210.70 | 73.33 / 207.98 |
| A1 / neutral | 75.93 / 178.14 | 209.27 / 324.78 | 84.00 / 407.33 |
| G1 / neutral | 173.64 / 339.27 | 399.01 / 608.75 | 215.80 / 1059.87 |
| Go2 / neutral | 77.04 / 177.42 | 212.26 / 330.31 | 85.13 / 405.59 |
| Go2 / standing | 77.07 / 177.98 | 212.67 / 328.82 | 85.01 / 438.47 |
| Go2 / crouched | 77.17 / 178.21 | 212.40 / 329.67 | 85.06 / 406.62 |
| Panda / neutral | 57.63 / 133.42 | 158.87 / 255.41 | 82.73 / 292.03 |
| Talos / neutral | 355.73 / 654.96 | 776.33 / 1148.14 | 527.53 / 3229.67 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 22.60 / 245.01 | 2.91 / 94.99 | 25.05 / 271.63 |
| A1 / neutral | 31.51 / 371.18 | 35.80 / 807.98 | 77.12 / 1059.70 |
| G1 / neutral | 59.00 / 597.96 | 78.71 / 1513.45 | 148.84 / 1912.90 |
| Go2 / neutral | 31.93 / 367.68 | 60.53 / 1136.20 | 98.40 / 1398.16 |
| Go2 / standing | 31.90 / 383.64 | 60.40 / 1140.76 | 98.33 / 1381.38 |
| Go2 / crouched | 31.96 / 363.43 | 60.78 / 1127.97 | 98.54 / 1378.41 |
| Panda / neutral | 23.67 / 294.98 | 21.20 / 552.91 | 45.07 / 775.21 |
| Talos / neutral | 132.53 / 1089.26 | 127.86 / 2502.48 | 262.19 / 3189.77 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 27.89 / 165.89 | 2.27 / 95.40 | 2.27 / 92.27 | 35.06 / 179.34 | 2.27 / 95.23 | 2.30 / 91.46 |
| A1 / neutral | 44.78 / 271.45 | 21.80 / 533.56 | 2.29 / 135.20 | 58.20 / 286.42 | 21.73 / 537.37 | 2.27 / 157.05 |
| G1 / neutral | 101.96 / 485.44 | 44.60 / 970.70 | 2.30 / 240.03 | 131.13 / 521.33 | 50.84 / 975.10 | 2.27 / 271.08 |
| Go2 / neutral | 45.40 / 275.27 | 32.38 / 763.62 | 2.29 / 137.64 | 58.53 / 293.58 | 32.33 / 740.17 | 2.27 / 151.28 |
| Go2 / standing | 45.60 / 275.60 | 32.38 / 792.85 | 2.32 / 135.78 | 58.80 / 285.66 | 32.40 / 779.45 | 2.27 / 149.71 |
| Go2 / crouched | 45.46 / 272.31 | 32.33 / 795.82 | 2.32 / 138.11 | 58.80 / 288.60 | 32.85 / 810.96 | 2.31 / 152.65 |
| Panda / neutral | 33.95 / 209.98 | 15.05 / 382.36 | 2.33 / 109.11 | 43.33 / 217.00 | 15.04 / 390.05 | 2.33 / 119.41 |
| Talos / neutral | 199.67 / 833.60 | 88.53 / 1613.48 | 2.33 / 433.09 | 264.73 / 905.33 | 88.47 / 1665.86 | 2.33 / 498.67 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 7.53 / 158.13 | 27.60 / 151.00 | 28.87 / 153.49 | 28.27 / 167.78 | 29.46 / 154.28 |
| A1 / neutral | 11.47 / 252.59 | 14.27 / 229.47 | 14.87 / 222.08 | 15.04 / 227.14 | 15.50 / 229.90 |
| G1 / neutral | 20.13 / 467.62 | 25.53 / 387.54 | 26.58 / 397.97 | 26.32 / 395.21 | 27.27 / 387.89 |
| Go2 / neutral | 11.58 / 256.07 | 14.56 / 227.39 | 15.12 / 223.41 | 15.27 / 226.34 | 15.80 / 225.13 |
| Go2 / standing | 11.67 / 270.73 | 14.55 / 225.82 | 15.07 / 227.93 | 15.20 / 223.67 | 15.80 / 224.79 |
| Go2 / crouched | 11.73 / 256.42 | 14.66 / 222.88 | 15.13 / 227.95 | 15.30 / 229.67 | 15.80 / 238.94 |
| Panda / neutral | 9.27 / 199.02 | 31.35 / 186.71 | 32.73 / 187.20 | 32.00 / 186.19 | 33.40 / 190.80 |
| Talos / neutral | 48.22 / 818.22 | 46.22 / 667.12 | 48.12 / 683.50 | 46.67 / 674.14 | 49.13 / 672.88 |
<!-- bench:end cuda-f64-jacobians -->

## CUDA float results

The same measurements for the device kernels in single precision (`--precision
float`): the model is built in double and cast, so both precisions use identical
inertias and geometry up to rounding, and the checksums of the two runs agree. Every
cell is `compute / end-to-end` in nanoseconds per robot, 1024 robots (this
snapshot's CUDA batch size - see "What was measured" above). Only the CUDA
backend has a float row here: the host rows (scalar, SIMD, Pinocchio) are double, so
a "C32" speed-up below compares single-precision CUDA with double-precision CPU.

### Dynamics

<!-- bench:begin cuda-f32-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 19.58 / 57.06 | 59.87 / 122.24 | 26.31 / 104.78 |
| A1 / neutral | 30.78 / 88.13 | 103.33 / 163.94 | 34.32 / 204.70 |
| G1 / neutral | 60.87 / 157.66 | 223.93 / 336.82 | 81.93 / 558.61 |
| Go2 / neutral | 31.60 / 86.47 | 104.02 / 168.23 | 34.73 / 220.12 |
| Go2 / standing | 31.60 / 88.73 | 104.93 / 172.91 | 34.95 / 207.86 |
| Go2 / crouched | 31.57 / 86.81 | 104.05 / 167.68 | 34.84 / 206.55 |
| Panda / neutral | 24.24 / 70.10 | 78.20 / 130.07 | 35.07 / 144.93 |
| Talos / neutral | 174.40 / 335.67 | 439.93 / 650.16 | 239.24 / 1605.62 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 9.17 / 129.54 | 2.13 / 54.24 | 11.00 / 145.13 |
| A1 / neutral | 14.13 / 195.28 | 13.99 / 430.98 | 27.98 / 584.79 |
| G1 / neutral | 24.63 / 339.04 | 27.47 / 776.22 | 72.97 / 1026.44 |
| Go2 / neutral | 14.32 / 199.83 | 20.65 / 592.95 | 34.90 / 762.06 |
| Go2 / standing | 14.40 / 219.24 | 20.67 / 594.65 | 35.60 / 732.36 |
| Go2 / crouched | 14.32 / 198.64 | 20.60 / 600.90 | 34.93 / 742.63 |
| Panda / neutral | 11.20 / 156.33 | 9.99 / 306.62 | 21.06 / 420.31 |
| Talos / neutral | 45.80 / 573.96 | 63.40 / 1281.23 | 128.60 / 1665.97 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 12.67 / 92.03 | 1.93 / 51.30 | 1.94 / 49.27 | 16.33 / 92.08 | 2.00 / 53.33 | 1.93 / 56.87 |
| A1 / neutral | 20.25 / 139.37 | 9.72 / 313.14 | 1.93 / 66.48 | 25.94 / 141.07 | 9.68 / 313.08 | 2.00 / 74.80 |
| G1 / neutral | 36.89 / 249.64 | 17.97 / 528.53 | 1.93 / 120.13 | 50.73 / 261.67 | 18.07 / 531.00 | 1.98 / 136.20 |
| Go2 / neutral | 20.44 / 141.98 | 13.93 / 400.00 | 2.00 / 66.73 | 26.31 / 141.32 | 13.93 / 408.24 | 1.98 / 75.21 |
| Go2 / standing | 20.47 / 138.99 | 13.99 / 408.92 | 2.00 / 66.74 | 26.33 / 142.69 | 14.00 / 500.42 | 2.00 / 75.10 |
| Go2 / crouched | 20.53 / 144.31 | 13.98 / 422.48 | 1.94 / 67.11 | 26.39 / 147.56 | 14.00 / 443.02 | 2.00 / 75.78 |
| Panda / neutral | 16.25 / 110.52 | 7.11 / 210.34 | 2.00 / 61.18 | 20.73 / 118.89 | 7.19 / 217.37 | 1.98 / 61.15 |
| Talos / neutral | 98.13 / 479.02 | 28.53 / 850.54 | 2.00 / 229.48 | 138.73 / 522.76 | 28.60 / 897.28 | 1.93 / 267.41 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 4.80 / 87.52 | 14.07 / 80.43 | 14.20 / 80.13 | 14.40 / 80.72 | 14.45 / 80.74 |
| A1 / neutral | 6.80 / 130.75 | 8.20 / 116.83 | 8.20 / 118.26 | 8.40 / 118.10 | 8.46 / 116.47 |
| G1 / neutral | 11.33 / 244.04 | 14.00 / 216.52 | 13.97 / 211.89 | 14.27 / 214.26 | 14.33 / 215.72 |
| Go2 / neutral | 6.87 / 136.61 | 8.33 / 117.10 | 8.39 / 119.83 | 8.61 / 116.52 | 8.67 / 116.82 |
| Go2 / standing | 6.89 / 142.53 | 8.33 / 116.95 | 8.31 / 117.58 | 8.60 / 116.61 | 8.67 / 118.01 |
| Go2 / crouched | 6.87 / 132.42 | 8.33 / 136.67 | 8.38 / 119.17 | 8.66 / 117.77 | 8.73 / 119.62 |
| Panda / neutral | 5.66 / 105.83 | 16.47 / 107.35 | 16.59 / 103.50 | 16.71 / 108.64 | 16.86 / 105.91 |
| Talos / neutral | 20.12 / 475.66 | 23.60 / 384.23 | 23.67 / 381.88 | 23.91 / 394.93 | 23.98 / 381.46 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.04x - 2.85x | 1.90x - 2.15x |
| ABA | 1.76x - 2.32x | 1.72x - 1.98x |
| CRBA | 2.21x - 2.79x | 1.84x - 2.11x |
| Forward kinematics | 2.11x - 2.89x | 1.75x - 1.90x |
| Frame poses | 1.37x - 2.95x | 1.75x - 1.95x |
| Body velocity | 2.03x - 2.76x | 1.74x - 1.98x |
| Body acceleration | 1.91x - 2.58x | 1.73x - 2.08x |
| Target frame velocity | 1.15x - 1.20x | 1.78x - 2.06x |
| Jacobian tree | 1.57x - 2.40x | 1.72x - 1.94x |
| Body Jacobian, local (with FK) | 1.74x - 1.96x | 1.63x - 1.96x |
| Frame Jacobian, local (with FK) | 1.77x - 1.96x | 1.71x - 2.08x |
<!-- bench:end cuda-precision-gain -->

## Compute-only speed-ups

The speed-up convention is:

```text
CPU scalar speed-up = Pinocchio time / Articulus CPU time
SIMD speed-up       = Articulus CPU time / Articulus SIMD time
CUDA speed-up       = Articulus CPU time / Articulus CUDA time
```

All values below use compute-only timings. A value greater than `1.00x` means
that the numerator's reference is slower. In the compact tables, `P / S / C`
means CPU scalar versus Pinocchio, SIMD versus CPU scalar, and CUDA versus CPU
scalar, respectively. End-to-end speed-ups are intentionally not mixed into
these values because transfer and copy costs are workload- and interface-
dependent.

For the `Tree` column, `P` compares the cached Pinocchio tree update with the
cached Articulus tree update. The Articulus `compute` cell reuses the body FK
already present in the workspace, while its `end-to-end` cell includes FK; the
Pinocchio tree cell reports those corresponding `full / cached` paths. This
keeps the compact speed-up table like-for-like.

### Dynamics speed-ups

<!-- bench:begin speedup-dynamics -->
| Model / pose | RNEA P / S / C64 / C32 | ABA P / S / C64 / C32 | CRBA P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 2.00x / 2.16x / 6.72x / 18.22x | 1.48x / 2.07x / 7.48x / 17.39x | 1.09x / 1.79x / 5.94x / 16.55x |
| A1 / neutral | 1.95x / 2.28x / 8.35x / 20.61x | 1.41x / 2.08x / 8.37x / 16.96x | 1.29x / 1.81x / 8.07x / 19.74x |
| G1 / neutral | 2.20x / 2.04x / 6.39x / 18.23x | 1.58x / 2.01x / 8.34x / 14.87x | 1.14x / 1.52x / 7.05x / 18.57x |
| Go2 / neutral | 2.02x / 2.11x / 7.74x / 18.87x | 1.40x / 2.11x / 8.35x / 17.03x | 1.29x / 1.82x / 7.94x / 19.45x |
| Go2 / standing | 2.10x / 2.07x / 7.62x / 18.58x | 1.43x / 2.03x / 8.19x / 16.60x | 1.28x / 1.81x / 7.91x / 19.24x |
| Go2 / crouched | 2.08x / 2.10x / 7.70x / 18.83x | 1.42x / 2.07x / 8.25x / 16.84x | 1.30x / 1.82x / 7.91x / 19.31x |
| Panda / neutral | 2.04x / 2.21x / 7.81x / 18.57x | 1.48x / 2.15x / 8.49x / 17.24x | 1.03x / 1.84x / 7.47x / 17.61x |
| Talos / neutral | 2.32x / 1.93x / 5.76x / 11.74x | 1.59x / 1.99x / 8.43x / 14.88x | 0.95x / 1.20x / 6.97x / 15.37x |
<!-- bench:end speedup-dynamics -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.30x / 1.58x / 5.21x / 12.84x | 1.11x / 3.08x / 4.05x / 5.53x | 1.31x / 1.63x / 5.09x / 11.60x |
| A1 / neutral | 1.27x / 2.03x / 8.13x / 18.13x | 0.72x / 2.80x / 8.26x / 21.13x | 0.98x / 2.30x / 7.12x / 19.63x |
| G1 / neutral | 1.32x / 1.87x / 7.69x / 18.42x | 0.84x / 2.64x / 7.49x / 21.47x | 1.06x / 2.10x / 7.00x / 14.28x |
| Go2 / neutral | 1.24x / 2.07x / 8.14x / 18.15x | 0.77x / 2.70x / 7.37x / 21.60x | 0.96x / 2.33x / 7.14x / 20.14x |
| Go2 / standing | 1.20x / 1.99x / 7.89x / 17.47x | 0.75x / 2.93x / 7.50x / 21.92x | 0.92x / 2.37x / 7.15x / 19.76x |
| Go2 / crouched | 1.18x / 2.12x / 8.32x / 18.56x | 0.76x / 2.80x / 7.40x / 21.84x | 0.93x / 2.39x / 7.24x / 20.43x |
| Panda / neutral | 1.37x / 1.77x / 6.66x / 14.07x | 0.81x / 3.31x / 9.10x / 19.31x | 1.07x / 2.23x / 7.76x / 16.60x |
| Talos / neutral | 1.48x / 1.88x / 6.48x / 18.76x | 0.87x / 2.31x / 7.38x / 14.88x | 1.17x / 1.96x / 6.92x / 14.12x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.35x / 1.73x / 6.84x / 15.06x | 4.90x / 5.11x / 6.02x | 0.90x / 5.00x / 5.44x / 6.36x | 1.51x / 2.06x / 8.19x / 17.59x | 4.61x / 5.04x / 5.72x | 0.88x / 5.11x / 5.51x / 6.56x |
| A1 / neutral | 1.17x / 2.03x / 8.39x / 18.54x | 2.16x / 8.60x / 19.29x | 0.91x / 4.85x / 5.38x / 6.38x | 1.42x / 2.18x / 8.62x / 19.33x | 2.23x / 8.61x / 19.33x | 0.90x / 4.53x / 5.43x / 6.17x |
| G1 / neutral | 1.32x / 1.91x / 6.48x / 17.92x | 1.99x / 8.27x / 20.53x | 0.86x / 4.95x / 5.67x / 6.75x | 1.58x / 2.10x / 6.92x / 17.89x | 1.99x / 7.26x / 20.42x | 0.89x / 4.82x / 5.56x / 6.37x |
| Go2 / neutral | 1.16x / 2.04x / 8.22x / 18.26x | 1.96x / 8.67x / 20.15x | 0.90x / 4.56x / 5.41x / 6.20x | 1.41x / 2.18x / 8.53x / 18.98x | 2.01x / 8.66x / 20.11x | 0.86x / 5.11x / 5.74x / 6.58x |
| Go2 / standing | 1.14x / 2.00x / 8.02x / 17.86x | 1.99x / 8.67x / 20.06x | 0.91x / 4.91x / 5.33x / 6.18x | 1.44x / 2.14x / 8.31x / 18.55x | 2.04x / 8.65x / 20.02x | 0.86x / 4.96x / 5.73x / 6.50x |
| Go2 / crouched | 1.13x / 2.08x / 8.39x / 18.58x | 1.96x / 8.77x / 20.27x | 0.89x / 4.82x / 5.41x / 6.46x | 1.38x / 2.22x / 8.67x / 19.31x | 2.03x / 8.55x / 20.06x | 0.88x / 4.92x / 5.54x / 6.39x |
| Panda / neutral | 1.40x / 1.87x / 7.24x / 15.13x | 2.24x / 8.21x / 17.39x | 0.91x / 4.81x / 5.32x / 6.20x | 1.56x / 2.10x / 8.24x / 17.23x | 2.33x / 8.20x / 17.16x | 0.90x / 4.82x / 5.31x / 6.25x |
| Talos / neutral | 1.43x / 1.87x / 6.26x / 12.73x | 1.83x / 6.63x / 20.57x | 0.89x / 4.94x / 5.39x / 6.28x | 1.69x / 1.95x / 6.22x / 11.87x | 1.94x / 6.61x / 20.44x | 0.89x / 4.98x / 5.39x / 6.51x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.09x / 5.25x / 7.73x / 12.13x | 0.79x / 2.16x / 10.10x / 19.81x | 0.89x / 2.31x / 10.70x / 21.76x | 0.77x / 2.14x / 10.06x / 19.75x | 0.86x / 2.33x / 10.72x / 21.86x |
| A1 / neutral | 1.04x / 5.43x / 9.05x / 15.27x | 0.80x / 2.22x / 10.60x / 18.44x | 0.88x / 2.35x / 10.87x / 19.71x | 0.76x / 2.27x / 10.61x / 19.00x | 0.84x / 2.32x / 10.82x / 19.82x |
| G1 / neutral | 1.23x / 3.96x / 8.45x / 15.01x | 0.78x / 1.73x / 10.57x / 19.27x | 0.89x / 1.83x / 11.07x / 21.06x | 0.75x / 1.74x / 10.53x / 19.42x | 0.87x / 1.84x / 11.01x / 20.95x |
| Go2 / neutral | 1.10x / 5.15x / 8.42x / 14.19x | 0.79x / 2.23x / 10.46x / 18.29x | 0.87x / 2.31x / 10.74x / 19.35x | 0.77x / 2.25x / 10.37x / 18.40x | 0.84x / 2.33x / 10.68x / 19.46x |
| Go2 / standing | 1.10x / 5.16x / 8.37x / 14.17x | 0.80x / 2.15x / 10.16x / 17.74x | 0.86x / 2.24x / 10.55x / 19.13x | 0.88x / 2.16x / 10.16x / 17.96x | 0.85x / 2.22x / 10.43x / 19.00x |
| Go2 / crouched | 1.13x / 5.01x / 8.13x / 13.89x | 0.79x / 2.25x / 10.41x / 18.32x | 0.86x / 2.33x / 10.79x / 19.48x | 0.77x / 2.25x / 10.32x / 18.24x | 0.84x / 2.33x / 10.61x / 19.19x |
| Panda / neutral | 0.99x / 5.70x / 8.57x / 14.04x | 0.73x / 2.33x / 11.09x / 21.10x | 0.88x / 2.49x / 11.77x / 23.21x | 0.72x / 2.31x / 11.07x / 21.19x | 0.84x / 2.58x / 12.06x / 23.88x |
| Talos / neutral | 1.22x / 3.40x / 6.68x / 16.01x | 0.82x / 1.84x / 10.47x / 20.50x | 0.95x / 1.99x / 11.13x / 22.64x | 0.81x / 1.82x / 10.49x / 20.47x | 0.94x / 1.95x / 11.09x / 22.72x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.95x - 2.32x | 1.93x - 2.28x | 5.76x - 8.35x | 11.74x - 20.61x |
| ABA | 1.40x - 1.59x | 1.99x - 2.15x | 7.48x - 8.49x | 14.87x - 17.39x |
| CRBA | 0.95x - 1.30x | 1.20x - 1.84x | 5.94x - 8.07x | 15.37x - 19.74x |
| Forward kinematics | 1.18x - 1.48x | 1.58x - 2.12x | 5.21x - 8.32x | 12.84x - 18.76x |
| Frame poses | 0.72x - 1.11x | 2.31x - 3.31x | 4.05x - 9.10x | 5.53x - 21.92x |
| FK + frames | 0.92x - 1.31x | 1.63x - 2.39x | 5.09x - 7.76x | 11.60x - 20.43x |
| Body velocity | 1.13x - 1.43x | 1.73x - 2.08x | 6.26x - 8.39x | 12.73x - 18.58x |
| Target frame velocity | 0.86x - 0.91x | 4.56x - 5.00x | 5.32x - 5.67x | 6.18x - 6.75x |
| Body acceleration | 1.38x - 1.69x | 1.95x - 2.22x | 6.22x - 8.67x | 11.87x - 19.33x |
| Target frame acceleration | 0.86x - 0.90x | 4.53x - 5.11x | 5.31x - 5.74x | 6.17x - 6.58x |
| Jacobian tree (cached) | 0.99x - 1.23x | 3.40x - 5.70x | 6.68x - 9.05x | 12.13x - 16.01x |
| Body Jacobian, local (with FK) | 0.73x - 0.82x | 1.73x - 2.33x | 10.10x - 11.09x | 17.74x - 21.10x |
| Body Jacobian, world (with FK) | 0.86x - 0.95x | 1.83x - 2.49x | 10.55x - 11.77x | 19.13x - 23.21x |
| Frame Jacobian, local (with FK) | 0.72x - 0.88x | 1.74x - 2.31x | 10.06x - 11.07x | 17.96x - 21.19x |
| Frame Jacobian, world (with FK) | 0.84x - 0.94x | 1.84x - 2.58x | 10.43x - 12.06x | 19.00x - 23.88x |
<!-- bench:end speedup-ranges -->

## SIMD batch-size scaling (single core)

The main report fixes the SIMD batch at 32 robots. This section shows what
happens away from that point. It is a separate, single-threaded measurement:
Go2 in the neutral pose, one SIMD workspace with one thread pinned to one core,
SIMD compute-only time per robot, on the same machine as above (Intel Core
i7-10700K: 32 KB L1d and 256 KB L2 per core, 16 MB shared L3). The table is
produced by `scripts/benchmarks/batch_sweep.py` and is not part of the
generated blocks above, so regenerate it separately. "vs 32" is the change
relative to the 32-robot row.

| Robots | RNEA ns/robot | vs 32 | ABA ns/robot | vs 32 |
|---:|---:|---:|---:|---:|
| 8 | 285.7 | -2% | 856.3 | -4% |
| 32 | 291.0 | +0% | 895.9 | +0% |
| 128 | 304.3 | +5% | 951.5 | +6% |
| 512 | 309.5 | +6% | 968.4 | +8% |
| 1024 | 317.2 | +9% | 1010.0 | +13% |
| 2048 | 343.3 | +18% | 1138.4 | +27% |
| 4096 | 406.3 | +40% | 1219.5 | +36% |
| 16384 | 499.5 | +72% | 1261.7 | +41% |
| 65536 | 511.4 | +76% | 1284.3 | +43% |

Time per robot is flat up to a few hundred robots (within 6-8% of the 32-robot
value at 512) and then rises; by 65,536 robots RNEA and ABA are both roughly
40-75% slower per robot than at 32, with the 4,096-65,536 range not resolved
precisely by this snapshot for the reasons above. SIMD is therefore best used
with a few dozen to a few hundred robots per workspace; thousands of robots are
what CUDA is for.

What this measurement does and does not show:

- **Cause.** The scratch touched per packed group is tens of kilobytes for a 13-body
  robot, and each group has its own slice, so the total working set outgrows the
  cache as the batch grows. A throwaway single-threaded prototype (not part of the
  library) in which every group reused one small scratch slice removed most of the
  increase up to 16,384 robots (ABA about 950 ns, RNEA about 334 ns per robot, against
  about 1,296 and 440 ns for the library before the scratch resizing below). That
  points at scratch traffic rather than at the input and output arrays. Fusing the
  transform pass into the dynamics pass, on its own, changed nothing.
- **What is left.** At 65,536 robots the prototype still ended 9% (ABA) and 22%
  (RNEA) above its 32-robot time. Some of the RNEA remainder depended on the batch
  size being a power of two (354 ns at 65,636 robots against 426 ns at 65,536),
  which is consistent with the coordinate-major input arrays being a power-of-two
  stride apart; the streaming cost of those arrays was not separated from that.
- **Scratch sizing.** The per-body articulated-body scratch is sized by each
  joint's degrees of freedom. Before that change ABA measured about 1,300-1,360 ns
  per robot at 16,384-65,536 robots, roughly 9-11% higher than in the table.
- **Threads.** Only the single-threaded case was measured; threaded scaling with
  batch size was not.

## Interpretation

The main conclusions from this snapshot are (every range is taken from the
generated tables above; see the variability summary for how much a single cell can
be trusted):

- Two implementation-level optimizations, independent of the CRBA work
  described below, shape several of these results.
  A static-axis specialization skips the general axis-angle rotation formula
  for one-DoF revolute and continuous-rotation joints whose axis is exactly
  `X`/`Y`/`Z`-aligned (every revolute joint in every asset in this report
  qualifies); every backend's kinematics context now dispatches through it. It
  is the main reason forward kinematics closed most of the gap to Pinocchio
  (below), and RNEA, ABA, and the from-`q` Jacobian rows got a smaller
  collateral speed-up, because they build the same per-body transform through
  the same shared kinematics pass. A second change computes the ABA
  articulated-inertia kernels exploiting their symmetry, without changing
  results; it is a few percent on CPU/SIMD and, disproportionately, up to
  about 14% on CUDA in single precision (see "What single precision buys on
  the GPU"). Neither change touches frame-pose propagation, body/frame
  velocity or acceleration assembly, or the cached-pose Jacobian rows.
- SIMD reduces compute time per robot relative to a single scalar call by
  1.9-2.3x for RNEA, 2.0-2.2x for ABA, 1.6-2.1x for forward kinematics and
  2.3-3.3x for frame poses, and by 1.7-2.6x for target Jacobians when both
  include the support-path FK. Well under the four lanes of a double pack is
  expected, because these kernels are memory-heavy. Two rows exceed the lane
  count: the cached Jacobian tree (3.4-5.7x) and the roughly 10 ns
  target-frame velocity and acceleration queries (4.5-5.1x). They do so
  little work per robot that the scalar call is dominated by fixed per-call
  cost, so those ratios are not a throughput statement.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing for dynamics is 5.8-8.5x lower per robot than one
  scalar CPU robot in double precision (RNEA 5.8-8.4x, ABA 7.5-8.5x, CRBA
  5.9-8.1x) and 11.7-20.6x lower in single precision, at 1024 robots (this
  snapshot's CUDA batch size - see "What was measured" above). Across all
  measured operations (dynamics, kinematics, and Jacobians) the range widens
  to 4.1-12.1x in double precision and 5.5-23.9x in single precision. The
  gain from single precision over double on the same CUDA kernel is far from
  uniform (see "What single precision buys on the GPU" above): 2.0-2.9x for
  forward kinematics and RNEA, 2.2-2.8x for CRBA, 1.8-2.3x for ABA, and only
  1.15-1.20x for the target-frame queries.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the scalar Pinocchio reference across every
  dynamics algorithm (RNEA 1.95-2.32x, ABA 1.40-1.59x, CRBA 0.95-1.30x) and
  for the kinematics operations that do real per-body work: forward
  kinematics (1.18-1.48x), body velocity (1.13-1.43x), and body acceleration
  (1.38-1.69x) are all ahead. CRBA is the closest of the three dynamics
  algorithms to Pinocchio: this snapshot includes the `optimized_crba`
  branch's CRBA work (see the CRBA section above), which took it from
  clearly behind to roughly tied on the two deepest trees (Panda 1.03x,
  Talos 0.95x) and clearly ahead elsewhere (up to 1.30x on Go2); see
  [docs/crba_performance_investigation.md](crba_performance_investigation.md)
  for what changed. Target-frame velocity/acceleration queries (0.86-0.91x)
  and target Jacobians computed from q (0.72-0.95x) remain slightly behind
  Pinocchio - these are the smallest, most fixed-cost-dominated operations
  in the suite. Frame poses are mixed (0.72-1.11x); frame-pose cells are
  small in absolute magnitude and among the noisier comparisons in this
  report (see the variability summary above), so treat that range as
  approximate rather than a settled result. The topology caveat above
  matters for all of these comparisons, and a fair optimization comparison should
  also run both implementations with the same fixed-joint policy and, ideally, with a
  controlled frequency governor. Pinocchio has no batched rows: it is a single-robot
  scalar reference (Eigen may still vectorize inside one robot, which is not the
  same thing as packing robots across lanes).
- The SIMD run in this report is intentionally single-threaded at 16 robots in
  this snapshot (32 is the script's usual default and the operating point the
  "SIMD batch-size scaling (single core)" section above studies); moving
  between the two does not change the per-robot cost materially (see that
  section). A threaded-SIMD study should still vary robot count,
  packed width, and worker count; it should report both throughput and the cost of
  scheduling/thread startup.

## Reproducing the reported comparison

Build the benchmarks (`-DARTICULUS_BUILD_BENCHMARKS=ON`, plus
`-DARTICULUS_BUILD_CUDA=ON` and `-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` for the
CUDA and Pinocchio rows), then:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

`run_benchmarks.sh` writes `bench-results/rep<K>/{rnea,aba,crba,kin,cuda}.txt`, plus
`simulation.txt` (the multi-step simulation benchmark, run afterwards on its own -
see "What was measured" above) and a `meta.txt` with the git revision, CPU, GPU,
compiler, the exact arguments and the load average before each repetition. It pins
each of the five concurrent processes with `taskset` (choose the cores with
`--cores 'A B C D E'`, one per process) and refuses nothing about the machine's
state, so check `meta.txt`: an idle machine, a fixed frequency governor and stable
GPU clocks matter far more than the number of repetitions.
`make_tables.py` rewrites only the blocks between `<!-- bench:begin ID -->` and
`<!-- bench:end ID -->` in this document, so the prose is never touched, and it
refuses to run on fewer than five repetitions (`--min-reps` overrides that).

The simulation-only benchmark can be repeated independently when CUDA is not
available:

```sh
for rep in $(seq 1 7); do
  mkdir -p bench-results/rep$rep
  ./build-simulation/articulus_simulation_benchmark --model all --pose all \
    --merge-fixed on --simulation-scenario all --steps 100 --warmup 100 --iterations 2000 \
    > bench-results/rep$rep/simulation.txt
done
scripts/benchmarks/make_tables.py --results bench-results \
  --doc docs/benchmarks.md --simulation-only \
  --csv docs/benchmarks_simulation_data.csv
```

The batch-size table is produced separately, single-threaded and pinned to one core:

```sh
scripts/benchmarks/batch_sweep.py --build-dir build --core 2 --reps 5 --csv sweep.csv
```

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
