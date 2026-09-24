# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-24
- Articulus revision: `00feda1`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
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

Everything in this report is produced by two scripts (see "Reproducing" at the end),
run with the scripts' own defaults:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

That is 7 repetitions, 32 robots for the SIMD and CPU-loop rows, 4096 robots for CUDA,
2000 warmup + 10000 measured iterations per host cell and 100 + 300 per CUDA cell. The
multi-step simulation rows time a whole 100-step rollout per iteration (about 100 times
the cost of one algorithm call), so they use their own, much smaller counts: 10 warmup +
100 measured rollouts on the host and 3 + 10 on CUDA (`--sim-iterations`,
`--cuda-sim-iterations`). Each rollout already averages 100 steps, and their run-to-run
spread (see the variability summary) is as small as that of the per-call cells. One
repetition runs the RNEA, ABA, CRBA, analytical-derivatives and kinematics host benchmarks
and the CUDA benchmark (float and double; it times CRBA too, alongside RNEA and ABA), all
with `--model all --pose all --merge-fixed on`. Those six processes run at the same time,
each pinned to its own core with `taskset`; the multi-step simulation host benchmark runs
afterwards, alone, on the first core, since a rollout is roughly an order of magnitude more
expensive per call than a single RNEA/ABA call and would otherwise only add noise to
whichever of the other processes it shared a core with. That keeps a full repetition short
(about four and a half minutes), and every comparison inside one process is unaffected, but
shared cache and frequency effects mean the absolute host values are not those of an
otherwise idle single-process run (`run_benchmarks.sh --sequential` measures them one at
a time). The CPU frequency governor was `powersave` (not fixed), which the variability
summary below reflects.

**Statistics.** The whole suite is repeated seven times. Every table cell is the
**median** of the repetitions, in nanoseconds per robot. The minimum is not used: it
is a fine estimator for a deterministic kernel, but it hides the run-to-run
variation that a reader needs in order to judge which differences are real. For each
cell `docs/benchmarks_data.csv` records the number of repetitions and the minimum,
10th, 25th, 75th and 90th percentiles and maximum (linear interpolation between order
statistics), and the summary below describes how much the repetitions differed. A
difference between two cells that is smaller than their spread is not meaningful.
Five repetitions is this project's documented minimum for a reliable median (see
`run_benchmarks.sh`'s own warning below that threshold); this report uses the
default seven.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the 7 repetitions.

| Backend | Mode | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|
| CPU | compute | 176 | 2.7% | 8.5% | 26.2% |
| CPU | end-to-end | 136 | 2.1% | 6.7% | 12.5% |
| CPU-loop | compute | 16 | 1.4% | 2.1% | 2.4% |
| CPU-loop | rollout | 21 | 2.0% | 3.1% | 3.3% |
| SIMD | compute | 152 | 3.1% | 9.8% | 23.5% |
| SIMD | end-to-end | 136 | 3.0% | 17.7% | 23.6% |
| SIMD | rollout | 21 | 1.4% | 2.3% | 3.4% |
| Pinocchio | compute | 152 | 2.3% | 6.6% | 56.8% |
| Pinocchio | rollout | 21 | 1.7% | 3.1% | 3.2% |
| Articulus | rollout | 21 | 3.1% | 3.7% | 4.0% |
| CUDA-f64 | compute | 173 | 0.5% | 1.3% | 9.1% |
| CUDA-f64 | end-to-end | 157 | 0.6% | 1.2% | 2.8% |
| CUDA-f32 | compute | 173 | 0.6% | 1.2% | 4.3% |
| CUDA-f32 | end-to-end | 157 | 0.7% | 2.1% | 3.8% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Go2 / crouched, Pinocchio FrameVelTarget (compute) | 10.65 | 10.43 | 16.48 | 57% |
| Arm / neutral, CPU FramePose (compute) | 11.53 | 11.36 | 14.38 | 26% |
| A1 / neutral, CPU RNEA (compute) | 621.85 | 621.16 | 774.70 | 25% |
| Panda / neutral, Pinocchio FrameAccTarget (compute) | 10.43 | 10.42 | 12.93 | 24% |
| Panda / neutral, SIMD FramePose (end-to-end) | 318.48 | 311.27 | 386.42 | 24% |
| Go2 / crouched, SIMD FrameVelTarget (compute) | 2.28 | 2.26 | 2.79 | 24% |
| Go2 / crouched, SIMD FramePose (end-to-end) | 725.26 | 713.10 | 877.38 | 23% |
| Go2 / neutral, SIMD FramePose (end-to-end) | 719.99 | 712.51 | 874.92 | 23% |
| Go2 / standing, SIMD FramePose (end-to-end) | 718.20 | 709.36 | 870.19 | 22% |
| Panda / neutral, SIMD FK+Frames (end-to-end) | 469.28 | 380.17 | 479.32 | 21% |
<!-- bench:end variability -->

The host runs therefore use:

- Articulus scalar CPU: one robot;
- Articulus CPU loop: 32 independent scalar robots;
- Articulus SIMD: 32 robots in the native packed width, with one host worker
  thread (`--threads 1`), making this a reproducible SIMD baseline rather than
  a threaded-SIMD stress test;
- Pinocchio: one scalar robot, only where the Pinocchio benchmark target is
  available;
- Articulus CUDA: 4096 robots, with automatic CUDA launch selection, in double
  and in single precision (`CUDA-f64` and `CUDA-f32`; the model is built in double
  and cast, so both use the same inertias and geometry up to rounding).

These are each backend's intended regime, not a scaling study: SIMD is meant for a
handful to a few hundred packed robots and CUDA for thousands (see "SIMD batch-size
scaling" below for where SIMD's per-robot cost starts rising), so timing SIMD at
thousands of robots or CUDA at a few dozen would measure a regime nobody would use.
Which backend is best at a given batch size is a separate question that this report
does not try to answer. Note that per-robot CUDA and SIMD costs depend on the batch
size: earlier snapshots of this report used lighter batches (16 SIMD robots, 1024 CUDA
robots), so their absolute CUDA/SIMD numbers are not directly comparable to these.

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
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 371.41 / 379.58 | 372.71 | 167.34 / 172.36 | 714.97 |
| A1 / neutral | 621.85 / 633.30 | 625.49 | 284.26 / 288.54 | 1235.47 |
| G1 / neutral | 1159.85 / 1174.24 | 1164.44 | 545.92 / 565.14 | 2428.43 |
| Go2 / neutral | 628.54 / 639.65 | 633.85 | 283.54 / 290.49 | 1204.83 |
| Go2 / standing | 610.57 / 622.51 | 614.78 | 280.51 / 293.30 | 1233.98 |
| Go2 / crouched | 628.38 / 639.03 | 629.95 | 282.03 / 289.40 | 1239.14 |
| Panda / neutral | 468.26 / 476.53 | 471.25 | 205.20 / 211.36 | 921.32 |
| Talos / neutral | 2128.03 / 2150.29 | 2133.18 | 1118.16 / 1164.37 | 4778.68 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 928.97 / 927.63 | 941.83 | 516.15 / 523.26 | 1545.34 |
| A1 / neutral | 1544.27 / 1549.96 | 1540.13 | 889.32 / 896.27 | 2489.03 |
| G1 / neutral | 3011.26 / 3029.22 | 2975.53 | 1693.72 / 1743.87 | 5174.51 |
| Go2 / neutral | 1576.13 / 1577.69 | 1551.81 | 869.53 / 892.08 | 2439.31 |
| Go2 / standing | 1504.32 / 1509.64 | 1511.23 | 868.60 / 892.55 | 2446.04 |
| Go2 / crouched | 1512.51 / 1516.26 | 1543.27 | 871.77 / 878.10 | 2422.64 |
| Panda / neutral | 1167.05 / 1171.84 | 1185.35 | 644.31 / 655.68 | 1962.22 |
| Talos / neutral | 5575.49 / 5638.46 | 5764.77 | 3294.57 / 3381.19 | 10026.98 |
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
| A1 / neutral | 2263.81 | 2191.51 | 1149.56 | 131.89 / 133.24 | 85.49 / 85.88 | 3593.50 | 1.59x |
| G1 / neutral | 4174.55 | 4211.43 | 2255.50 | 243.85 / 245.01 | 166.64 / 167.16 | 7372.51 | 1.77x |
| Go2 / neutral | 2162.89 | 2170.20 | 1153.36 | 132.73 / 133.30 | 85.45 / 85.79 | 3541.40 | 1.64x |
| Go2 / standing | 2149.77 | 2154.07 | 1151.39 | 132.74 / 133.31 | 85.44 / 85.78 | 3597.56 | 1.67x |
| Go2 / crouched | 2193.22 | 2203.79 | 1160.39 | 132.73 / 133.31 | 85.44 / 85.84 | 3616.99 | 1.65x |
| Panda / neutral | 1632.98 | 1647.26 | 856.13 | 101.44 / 101.89 | 64.95 / 65.12 | 2821.36 | 1.73x |
| Talos / neutral | 7755.34 | 7789.58 | 4443.27 | 460.19 / 463.30 | 318.49 / 319.56 | 14470.08 | 1.87x |
<!-- bench:end simulation-fixed-gravity-comp -->

### Fixed-base sinusoidal PID

<!-- bench:begin simulation-fixed-pid-sine -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2321.56 | 2338.63 | 1169.60 | 135.30 / 135.95 | 85.86 / 85.97 | 3758.94 | 1.62x |
| G1 / neutral | 4484.21 | 4535.87 | 2239.81 | 248.41 / 249.55 | 167.01 / 167.81 | 7762.48 | 1.73x |
| Go2 / neutral | 2378.32 | 2360.26 | 1168.90 | 135.37 / 136.04 | 86.05 / 86.35 | 3744.88 | 1.57x |
| Go2 / standing | 2358.67 | 2378.41 | 1168.46 | 136.13 / 136.71 | 86.12 / 86.38 | 3766.29 | 1.60x |
| Go2 / crouched | 2379.83 | 2399.38 | 1163.88 | 136.17 / 136.78 | 86.15 / 86.38 | 3748.80 | 1.58x |
| Panda / neutral | 1808.10 | 1824.18 | 865.70 | 103.58 / 104.06 | 65.26 / 65.47 | 2964.00 | 1.64x |
| Talos / neutral | 8515.13 | 8550.27 | 4492.85 | 471.58 / 473.86 | 320.56 / 321.67 | 15080.23 | 1.77x |
<!-- bench:end simulation-fixed-pid-sine -->

### Floating-base gravity compensation with balanced contacts

<!-- bench:begin simulation-floating-gravity-comp -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 3346.82 | 3365.79 | 1634.64 | 173.73 / 174.61 | 108.14 / 108.60 | 4460.81 | 1.33x |
| G1 / neutral | 5315.43 | 5335.83 | 2821.49 | 288.54 / 289.92 | 190.77 / 191.48 | 8247.44 | 1.55x |
| Go2 / neutral | 3300.06 | 3335.15 | 1633.28 | 175.69 / 176.64 | 108.81 / 109.23 | 4454.02 | 1.35x |
| Go2 / standing | 3247.77 | 3278.22 | 1629.34 | 175.51 / 176.42 | 108.78 / 109.24 | 4472.64 | 1.38x |
| Go2 / crouched | 3293.51 | 3313.00 | 1627.80 | 175.26 / 176.18 | 108.82 / 109.34 | 4452.75 | 1.35x |
| Panda / neutral | 2747.61 | 2771.16 | 1304.62 | 142.69 / 143.46 | 86.37 / 86.79 | 3362.28 | 1.22x |
| Talos / neutral | 9083.48 | 9173.80 | 5201.67 | 506.47 / 508.82 | 344.33 / 345.67 | 15508.51 | 1.71x |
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
faster). [docs/crba_performance_investigation.md](crba_performance_investigation.md)
records the profiling and the fixes. Two things changed since the previous snapshot of
this report, and the second one matters for how to read the old numbers:

- **The Pinocchio reference is now the like-for-like one.** The benchmark used to call
  `pinocchio::crba(..., Convention::WORLD)`, which additionally computes the centroidal
  momentum matrix and a world-frame Jacobian (about 1.8x more expensive than the default
  `LOCAL` convention on a 12-DoF model, for outputs neither Articulus's `crba()` nor this
  benchmark uses). The RNEA and ABA rows never had this (`pinocchio::rnea` has no
  convention parameter and `aba` was called with its default), so only CRBA was affected.
  It now calls the default convention. Earlier "CRBA ties or beats Pinocchio" statements
  compared against the inflated baseline; against the fair one the previous
  implementation was 15-30% slower.
- **Scalar CPU CRBA is now a world-frame algorithm.** Composite inertias are summed in
  origin-referenced form (mass, first moment, inertia about the origin), which is plain
  addition, and every mass-matrix entry is one 6-term dot product
  `<S_w(i), Ic_w(j) S_w(j)>` (i an ancestor of j) of world-frame quantities, so nothing
  is transformed per (body, column) pair.

Against the fair baseline the scalar CPU CRBA is now 0.99x-1.25x of Pinocchio's time
ratio (`P` column of the speed-up tables): ahead on Arm, G1, Panda and Talos and level
(within 1%) on A1 and Go2. The **SIMD and CUDA CRBA are unchanged**: they still use the
local-frame ancestor walk. As a consequence the SIMD column is no longer faster than the
scalar CPU column on the deepest models (0.68x on Talos, 1.01x on G1 - see the `S`
column below), and bringing the world-frame formulation to those backends is open work.

<!-- bench:begin crba -->
| Model / pose | CPU C / E | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|
| Arm / neutral | 315.07 / 316.93 | 238.26 / 245.00 | 352.41 |
| A1 / neutral | 539.97 / 542.51 | 369.74 / 373.88 | 535.39 |
| G1 / neutral | 1050.90 / 1056.19 | 1042.54 / 1071.36 | 1246.57 |
| Go2 / neutral | 548.94 / 551.05 | 365.26 / 374.78 | 545.53 |
| Go2 / standing | 532.85 / 534.32 | 362.96 / 371.01 | 529.74 |
| Go2 / crouched | 543.78 / 548.32 | 365.54 / 369.44 | 538.87 |
| Panda / neutral | 424.75 / 425.76 | 332.49 / 341.62 | 484.02 |
| Talos / neutral | 2331.29 / 2339.28 | 3434.27 / 3527.24 | 2911.71 |
<!-- bench:end crba -->

## Analytical derivatives

`rnea_derivatives` (`d tau / d q`, `d tau / d v`), `mass_matrix_inverse` (`Minv`) and
`aba_derivatives` (`d a / d q`, `d a / d v`, `d a / d tau`; fused, so it includes its
own `Minv`) are compared with Pinocchio's `computeRNEADerivatives`, `computeMinverse`
and `computeABADerivatives`. SIMD (`benchmarks/derivatives_benchmark.cpp`) and CUDA
(`benchmarks/cuda_benchmark.cu`) batch backends exist and print compute rows, but the
tables below still show Articulus CPU and Pinocchio, both compute-only, until the next
full run.
Every cell is the median compute-only time in nanoseconds per robot (`CPU` is Articulus);
the ratios are in the "Derivatives speed-ups" table and the range table below. The
checksums of the two libraries' outputs agree in every row of the raw benchmark output.

<!-- bench:begin derivatives -->
| Model / pose | RNEA-deriv CPU | RNEA-deriv Pinocchio | Minv CPU | Minv Pinocchio | ABA-deriv CPU | ABA-deriv Pinocchio |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 2057.80 | 2592.73 | 996.11 | 869.16 | 3630.38 | 3798.71 |
| A1 / neutral | 3295.99 | 4189.04 | 1769.80 | 1454.27 | 5767.71 | 5834.92 |
| G1 / neutral | 6715.47 | 8763.64 | 4242.67 | 3565.23 | 12805.26 | 14315.21 |
| Go2 / neutral | 3321.88 | 4209.92 | 1760.51 | 1467.10 | 5720.24 | 5803.44 |
| Go2 / standing | 3298.72 | 4205.15 | 1770.90 | 1459.26 | 5715.30 | 5798.87 |
| Go2 / crouched | 3284.93 | 4169.16 | 1796.93 | 1457.62 | 5746.60 | 5800.12 |
| Panda / neutral | 2714.70 | 3458.24 | 1385.75 | 1162.06 | 4718.54 | 4982.85 |
| Talos / neutral | 13958.88 | 18010.62 | 11159.88 | 8969.97 | 31419.97 | 35530.79 |
<!-- bench:end derivatives -->

Range of the same ratio (Articulus time / Pinocchio time) over the eight model/pose rows:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.77x - 0.79x |
| Mass-matrix inverse | 1.15x - 1.24x |
| ABA derivatives | 0.88x - 0.99x |
<!-- bench:end derivatives-ranges -->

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
| Arm / neutral | 282.46 / 111.55 | 128.17 / 40.76 | 10.93 / 3.37 | 3.83 / 1.57 |
| A1 / neutral | 154.97 / 61.02 | 78.96 / 32.12 | 5.80 / 2.04 | 2.30 / 1.14 |
| G1 / neutral | 267.14 / 102.94 | 142.15 / 68.06 | 10.83 / 4.92 | 4.16 / 1.80 |
| Go2 / neutral | 151.23 / 59.78 | 77.47 / 31.90 | 5.86 / 2.06 | 2.31 / 1.14 |
| Go2 / standing | 149.79 / 59.71 | 77.46 / 32.20 | 5.85 / 2.06 | 2.31 / 1.15 |
| Go2 / crouched | 149.30 / 58.57 | 75.68 / 31.26 | 5.85 / 2.06 | 2.31 / 1.15 |
| Panda / neutral | 330.30 / 119.71 | 146.96 / 47.63 | 12.46 / 3.95 | 4.52 / 1.85 |
| Talos / neutral | 482.04 / 184.79 | 276.14 / 130.27 | 19.44 / 8.58 | 9.68 / 3.91 |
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
| Arm / neutral | 117.24 / 122.08 | 76.71 / 151.37 | 151.54 | 11.53 / 137.39 | 3.67 / 91.76 | 12.98 | 128.59 / 136.22 | 80.51 / 163.45 | 165.96 |
| A1 / neutral | 257.67 / 263.29 | 127.79 / 251.53 | 319.81 | 299.80 / 600.51 | 110.40 / 521.37 | 221.80 | 548.62 / 603.87 | 249.27 / 746.23 | 537.92 |
| G1 / neutral | 450.67 / 468.37 | 247.63 / 491.10 | 580.55 | 591.34 / 1198.35 | 257.86 / 1104.59 | 493.49 | 1046.15 / 1213.66 | 531.60 / 1537.86 | 1090.19 |
| Go2 / neutral | 256.29 / 270.87 | 124.43 / 246.04 | 325.26 | 438.36 / 781.96 | 171.73 / 719.99 | 350.69 | 692.74 / 784.90 | 311.67 / 995.21 | 678.20 |
| Go2 / standing | 242.58 / 257.14 | 126.41 / 248.73 | 296.02 | 439.86 / 766.97 | 175.27 / 718.20 | 357.47 | 680.93 / 780.42 | 313.23 / 993.79 | 653.31 |
| Go2 / crouched | 260.75 / 267.00 | 124.28 / 244.56 | 307.23 | 441.21 / 781.78 | 172.76 / 725.26 | 345.62 | 698.23 / 789.97 | 309.75 / 992.02 | 661.10 |
| Panda / neutral | 148.34 / 154.70 | 85.78 / 178.03 | 207.00 | 186.90 / 353.06 | 55.41 / 318.48 | 155.56 | 335.24 / 361.62 | 149.51 / 469.28 | 359.19 |
| Talos / neutral | 829.67 / 869.25 | 463.40 / 914.81 | 1230.95 | 914.13 / 1972.68 | 437.43 / 1823.99 | 815.95 | 1757.34 / 1995.77 | 930.24 / 2537.22 | 2131.91 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 191.92 / 198.50 | 109.79 / 139.56 | 261.27 | 11.21 / 220.63 | 2.29 / 120.96 | 11.17 / 204.33 | 2.37 / 123.64 | 10.88 | 290.50 / 305.74 | 139.33 / 168.68 | 441.43 | 11.17 / 317.69 | 2.35 / 151.73 | 11.21 / 305.07 | 2.43 / 150.05 | 10.87 |
| A1 / neutral | 372.32 / 384.40 | 184.00 / 237.74 | 425.95 | 186.97 / 664.99 | 85.21 / 416.72 | 11.15 / 385.72 | 2.33 / 207.05 | 10.87 | 504.37 / 525.77 | 234.16 / 284.32 | 703.56 | 186.15 / 798.90 | 84.26 / 470.65 | 11.15 / 517.51 | 2.35 / 251.89 | 10.89 |
| G1 / neutral | 665.02 / 677.13 | 356.20 / 453.28 | 864.08 | 370.96 / 1253.88 | 190.50 / 832.78 | 11.28 / 678.48 | 2.33 / 386.65 | 10.65 | 913.45 / 943.13 | 444.89 / 550.42 | 1413.28 | 371.01 / 1528.47 | 183.42 / 935.05 | 11.40 / 928.56 | 2.31 / 472.74 | 10.67 |
| Go2 / neutral | 365.60 / 379.02 | 179.62 / 232.82 | 426.86 | 275.98 / 796.52 | 138.99 / 529.26 | 11.04 / 384.06 | 2.24 / 200.31 | 10.65 | 495.66 / 511.23 | 230.46 / 277.68 | 695.98 | 274.19 / 928.85 | 138.56 / 584.52 | 11.04 / 509.05 | 2.32 / 242.58 | 10.67 |
| Go2 / standing | 358.98 / 368.60 | 181.29 / 232.65 | 407.95 | 274.91 / 777.41 | 137.49 / 530.81 | 11.04 / 371.38 | 2.32 / 198.76 | 10.65 | 482.49 / 501.00 | 228.92 / 277.44 | 698.93 | 274.73 / 917.75 | 137.06 / 584.45 | 11.05 / 497.68 | 2.40 / 242.58 | 10.64 |
| Go2 / crouched | 373.06 / 383.86 | 180.42 / 230.24 | 417.18 | 277.86 / 791.92 | 138.24 / 529.41 | 10.93 / 387.60 | 2.28 / 200.01 | 10.65 | 502.13 / 522.27 | 229.53 / 274.53 | 692.30 | 275.50 / 931.90 | 136.50 / 576.80 | 10.97 / 517.60 | 2.27 / 237.87 | 10.44 |
| Panda / neutral | 239.19 / 246.89 | 126.39 / 171.07 | 320.86 | 118.49 / 423.29 | 51.60 / 271.02 | 10.66 / 252.19 | 2.34 / 146.55 | 10.44 | 346.93 / 374.36 | 164.08 / 207.42 | 532.72 | 122.64 / 540.94 | 50.37 / 307.27 | 10.64 / 365.61 | 2.30 / 177.72 | 10.43 |
| Talos / neutral | 1205.28 / 1246.51 | 690.04 / 885.97 | 1720.95 | 568.93 / 2126.92 | 301.75 / 1462.40 | 10.77 / 1226.44 | 2.31 / 748.01 | 10.43 | 1594.56 / 1652.14 | 873.10 / 1063.33 | 2723.98 | 567.64 / 2543.66 | 302.34 / 1660.70 | 10.70 / 1629.74 | 2.25 / 930.82 | 10.45 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 59.29 / 172.43 | 12.54 / 95.54 | 195.71 / 64.62 | 282.46 / 284.60 | 128.17 / 143.60 | 220.15 | 311.91 / 314.08 | 133.53 / 148.95 | 275.74 | 287.78 / 290.40 | 131.55 / 147.05 | 218.58 | 317.88 / 320.30 | 135.33 / 150.76 | 272.36 |
| A1 / neutral | 105.10 / 354.34 | 22.24 / 166.34 | 355.56 / 109.49 | 154.97 / 159.37 | 78.96 / 97.51 | 120.79 | 162.61 / 168.90 | 81.06 / 99.53 | 143.20 | 160.34 / 161.23 | 80.88 / 99.58 | 121.39 | 171.29 / 171.74 | 83.00 / 101.80 | 142.07 |
| G1 / neutral | 170.17 / 621.05 | 47.15 / 330.60 | 695.07 / 210.81 | 267.14 / 273.27 | 142.15 / 197.92 | 203.91 | 296.32 / 297.07 | 144.88 / 202.42 | 252.92 | 271.11 / 278.16 | 145.41 / 202.17 | 202.84 | 296.57 / 305.66 | 148.07 / 203.66 | 254.90 |
| Go2 / neutral | 94.95 / 346.85 | 20.73 / 157.87 | 361.06 / 107.34 | 151.23 / 152.60 | 77.47 / 94.45 | 117.74 | 159.14 / 162.45 | 79.60 / 95.95 | 139.08 | 154.87 / 161.61 | 79.58 / 97.95 | 116.99 | 165.96 / 172.16 | 81.42 / 98.41 | 139.51 |
| Go2 / standing | 97.06 / 336.78 | 21.10 / 156.64 | 345.24 / 107.26 | 149.79 / 152.21 | 77.46 / 94.10 | 115.27 | 158.74 / 159.90 | 79.59 / 96.01 | 135.93 | 152.18 / 157.35 | 79.83 / 96.23 | 114.08 | 166.14 / 171.03 | 81.70 / 98.19 | 133.92 |
| Go2 / crouched | 93.55 / 350.25 | 19.99 / 157.03 | 342.04 / 105.27 | 149.30 / 154.68 | 75.68 / 93.43 | 117.82 | 158.78 / 162.53 | 77.27 / 95.15 | 138.82 | 155.44 / 158.20 | 78.43 / 97.10 | 116.01 | 168.95 / 168.08 | 79.62 / 97.95 | 137.72 |
| Panda / neutral | 68.65 / 214.42 | 15.29 / 113.60 | 239.49 / 76.90 | 330.30 / 335.46 | 146.96 / 160.31 | 237.92 | 361.35 / 362.95 | 152.43 / 165.80 | 334.22 | 338.53 / 336.05 | 148.50 / 163.13 | 242.70 | 366.71 / 368.31 | 154.62 / 167.52 | 326.50 |
| Talos / neutral | 310.64 / 1148.82 | 119.83 / 660.32 | 1361.85 / 398.09 | 482.04 / 493.26 | 276.14 / 389.29 | 383.53 | 539.20 / 541.49 | 281.84 / 395.46 | 499.02 | 502.83 / 504.80 | 280.79 / 395.39 | 379.07 | 547.44 / 551.33 | 287.51 / 398.48 | 489.62 |
<!-- bench:end host-jacobians -->

## CUDA results (double precision)

CUDA values use 4096 robots (see "What was measured" above).
Every CUDA cell is `compute / end-to-end` in nanoseconds per robot. End-to-end
values include batch transfers and are therefore not expected to track
compute-only values when the algorithm is small or the model has many output
quantities.

### Dynamics

<!-- bench:begin cuda-f64-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 20.93 / 70.51 | 56.55 / 116.30 | 22.59 / 129.28 |
| A1 / neutral | 32.57 / 114.06 | 92.81 / 192.93 | 33.99 / 281.14 |
| G1 / neutral | 61.24 / 212.01 | 172.34 / 358.59 | 75.69 / 845.80 |
| Go2 / neutral | 32.91 / 113.78 | 93.93 / 193.49 | 34.34 / 281.68 |
| Go2 / standing | 32.76 / 114.01 | 93.40 / 193.48 | 34.17 / 281.19 |
| Go2 / crouched | 32.73 / 113.82 | 93.35 / 193.59 | 34.14 / 281.60 |
| Panda / neutral | 24.43 / 87.33 | 71.34 / 147.81 | 30.84 / 187.43 |
| Talos / neutral | 115.97 / 380.04 | 327.79 / 658.00 | 190.16 / 2778.70 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.46 / 180.40 | 0.86 / 68.05 | 9.40 / 205.91 |
| A1 / neutral | 13.79 / 280.86 | 14.92 / 694.50 | 28.78 / 902.29 |
| G1 / neutral | 24.61 / 506.24 | 30.11 / 1363.53 | 54.73 / 1735.98 |
| Go2 / neutral | 14.00 / 281.02 | 23.91 / 1013.12 | 37.89 / 1221.71 |
| Go2 / standing | 13.91 / 281.39 | 23.79 / 1015.20 | 37.80 / 1222.74 |
| Go2 / crouched | 13.91 / 281.77 | 23.80 / 1013.86 | 37.80 / 1222.94 |
| Panda / neutral | 10.17 / 216.92 | 10.11 / 463.53 | 20.29 / 625.23 |
| Talos / neutral | 45.76 / 923.37 | 46.46 / 2206.61 | 92.19 / 2886.40 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 11.80 / 123.04 | 0.63 / 60.73 | 0.62 / 60.07 | 14.54 / 124.70 | 0.62 / 64.06 | 0.62 / 63.62 |
| A1 / neutral | 19.49 / 190.49 | 8.50 / 471.77 | 0.61 / 90.81 | 24.87 / 195.62 | 8.49 / 472.66 | 0.61 / 96.37 |
| G1 / neutral | 35.37 / 337.47 | 16.31 / 954.90 | 0.62 / 155.80 | 45.49 / 346.20 | 16.30 / 953.15 | 0.62 / 165.97 |
| Go2 / neutral | 19.67 / 189.83 | 12.42 / 697.45 | 0.62 / 90.90 | 25.10 / 195.15 | 12.42 / 698.55 | 0.62 / 95.99 |
| Go2 / standing | 19.57 / 189.80 | 12.35 / 697.71 | 0.62 / 90.39 | 25.00 / 195.21 | 12.34 / 698.02 | 0.62 / 96.15 |
| Go2 / crouched | 19.56 / 189.96 | 12.34 / 699.35 | 0.62 / 90.42 | 25.01 / 194.90 | 12.34 / 697.75 | 0.62 / 95.96 |
| Panda / neutral | 14.94 / 152.89 | 5.92 / 317.77 | 0.63 / 72.47 | 18.85 / 156.66 | 5.92 / 318.81 | 0.63 / 76.62 |
| Talos / neutral | 66.42 / 631.64 | 26.37 / 1551.31 | 0.63 / 274.75 | 85.87 / 632.71 | 26.36 / 1552.52 | 0.63 / 294.54 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.43 / 115.03 | 10.93 / 112.96 | 11.46 / 113.20 | 11.19 / 112.80 | 11.72 / 113.13 |
| A1 / neutral | 4.83 / 182.54 | 5.80 / 167.51 | 6.03 / 167.72 | 6.04 / 168.54 | 6.26 / 168.59 |
| G1 / neutral | 8.48 / 329.40 | 10.83 / 303.15 | 11.29 / 303.33 | 11.08 / 303.73 | 11.53 / 303.33 |
| Go2 / neutral | 4.87 / 182.78 | 5.86 / 167.94 | 6.08 / 167.74 | 6.10 / 167.99 | 6.32 / 168.14 |
| Go2 / standing | 4.85 / 183.39 | 5.85 / 168.22 | 6.07 / 168.38 | 6.08 / 168.40 | 6.31 / 168.18 |
| Go2 / crouched | 4.85 / 183.44 | 5.85 / 168.39 | 6.08 / 168.60 | 6.09 / 168.62 | 6.31 / 167.95 |
| Panda / neutral | 3.60 / 141.87 | 12.46 / 138.12 | 13.07 / 138.89 | 12.72 / 138.30 | 13.32 / 138.59 |
| Talos / neutral | 15.29 / 604.25 | 19.44 / 554.61 | 20.23 / 556.28 | 19.65 / 555.30 | 20.48 / 555.88 |
<!-- bench:end cuda-f64-jacobians -->

## CUDA float results

The same measurements for the device kernels in single precision (`--precision
float`): the model is built in double and cast, so both precisions use identical
inertias and geometry up to rounding, and the checksums of the two runs agree. Every
cell is `compute / end-to-end` in nanoseconds per robot, 4096 robots (see
"What was measured" above). Only the CUDA
backend has a float row here: the host rows (scalar, SIMD, Pinocchio) are double, so
a "C32" speed-up below compares single-precision CUDA with double-precision CPU.

### Dynamics

<!-- bench:begin cuda-f32-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 5.94 / 34.17 | 40.30 / 74.41 | 8.44 / 74.32 |
| A1 / neutral | 12.11 / 54.88 | 67.91 / 120.65 | 13.62 / 148.48 |
| G1 / neutral | 27.97 / 106.25 | 130.79 / 226.95 | 33.06 / 429.86 |
| Go2 / neutral | 12.19 / 54.55 | 68.18 / 120.94 | 13.70 / 149.01 |
| Go2 / standing | 12.17 / 54.60 | 68.17 / 120.80 | 13.69 / 148.73 |
| Go2 / crouched | 12.18 / 54.52 | 68.18 / 120.90 | 13.70 / 148.89 |
| Panda / neutral | 8.74 / 41.80 | 52.01 / 92.82 | 12.69 / 101.39 |
| Talos / neutral | 55.25 / 198.77 | 248.34 / 427.09 | 84.50 / 1395.07 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.57 / 93.96 | 0.54 / 35.75 | 3.10 / 106.21 |
| A1 / neutral | 4.40 / 143.02 | 6.15 / 348.47 | 11.40 / 456.09 |
| G1 / neutral | 9.51 / 254.40 | 11.40 / 686.05 | 21.10 / 873.81 |
| Go2 / neutral | 4.45 / 143.05 | 8.53 / 506.62 | 13.77 / 615.35 |
| Go2 / standing | 4.44 / 143.31 | 8.52 / 507.26 | 13.76 / 614.94 |
| Go2 / crouched | 4.43 / 143.25 | 8.53 / 508.30 | 13.78 / 614.45 |
| Panda / neutral | 3.22 / 118.85 | 4.26 / 241.11 | 8.11 / 331.61 |
| Talos / neutral | 18.24 / 467.16 | 18.75 / 1108.15 | 36.97 / 1453.41 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 3.93 / 71.37 | 0.49 / 32.35 | 0.49 / 31.85 | 5.77 / 73.41 | 0.50 / 34.97 | 0.49 / 33.84 |
| A1 / neutral | 7.84 / 106.07 | 2.80 / 241.57 | 0.49 / 45.90 | 10.71 / 108.54 | 2.88 / 242.04 | 0.49 / 48.91 |
| G1 / neutral | 15.84 / 180.05 | 7.72 / 469.27 | 0.50 / 78.76 | 23.10 / 186.28 | 7.73 / 471.83 | 0.50 / 85.79 |
| Go2 / neutral | 7.86 / 106.77 | 5.73 / 352.14 | 0.50 / 45.71 | 10.79 / 109.60 | 5.74 / 353.77 | 0.51 / 48.89 |
| Go2 / standing | 7.86 / 107.02 | 5.73 / 353.48 | 0.50 / 45.97 | 10.77 / 109.42 | 5.75 / 354.08 | 0.51 / 49.02 |
| Go2 / crouched | 7.86 / 106.62 | 5.74 / 354.69 | 0.50 / 45.85 | 10.77 / 109.73 | 5.74 / 354.07 | 0.51 / 49.01 |
| Panda / neutral | 5.88 / 88.62 | 1.97 / 163.72 | 0.51 / 36.71 | 7.97 / 90.73 | 1.97 / 163.39 | 0.51 / 38.75 |
| Talos / neutral | 29.93 / 324.22 | 12.41 / 778.25 | 0.50 / 139.55 | 43.96 / 332.24 | 12.44 / 779.31 | 0.50 / 153.76 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.30 / 64.84 | 3.83 / 62.12 | 3.83 / 62.16 | 3.90 / 62.15 | 3.92 / 62.03 |
| A1 / neutral | 1.88 / 101.19 | 2.30 / 95.36 | 2.29 / 95.44 | 2.36 / 95.48 | 2.37 / 95.74 |
| G1 / neutral | 5.05 / 174.71 | 4.16 / 161.17 | 4.19 / 161.43 | 4.27 / 162.12 | 4.27 / 162.00 |
| Go2 / neutral | 1.90 / 101.61 | 2.31 / 95.46 | 2.31 / 95.67 | 2.39 / 95.53 | 2.40 / 95.55 |
| Go2 / standing | 1.89 / 101.77 | 2.31 / 95.61 | 2.31 / 95.72 | 2.39 / 95.60 | 2.40 / 95.87 |
| Go2 / crouched | 1.89 / 101.43 | 2.31 / 95.65 | 2.31 / 95.60 | 2.39 / 95.54 | 2.40 / 95.37 |
| Panda / neutral | 1.55 / 80.32 | 4.52 / 78.99 | 4.54 / 79.07 | 4.60 / 79.00 | 4.61 / 78.88 |
| Talos / neutral | 9.10 / 313.32 | 9.68 / 292.74 | 9.70 / 292.57 | 9.76 / 293.07 | 9.78 / 292.43 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.10x - 3.52x | 1.91x - 2.09x |
| ABA | 1.32x - 1.40x | 1.54x - 1.60x |
| CRBA | 2.25x - 2.68x | 1.74x - 1.99x |
| Forward kinematics | 2.51x - 3.29x | 1.83x - 1.99x |
| Frame poses | 1.59x - 2.80x | 1.90x - 2.00x |
| Body velocity | 2.22x - 3.00x | 1.72x - 1.95x |
| Body acceleration | 1.95x - 2.52x | 1.70x - 1.90x |
| Target frame velocity | 1.24x - 1.27x | 1.89x - 1.99x |
| Jacobian tree | 1.68x - 2.57x | 1.77x - 1.93x |
| Body Jacobian, local (with FK) | 2.01x - 2.85x | 1.75x - 1.89x |
| Frame Jacobian, local (with FK) | 2.01x - 2.87x | 1.75x - 1.89x |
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
| Arm / neutral | 1.93x / 2.22x / 17.75x / 62.53x | 1.66x / 1.80x / 16.43x / 23.05x | 1.12x / 1.32x / 13.95x / 37.33x |
| A1 / neutral | 1.99x / 2.19x / 19.09x / 51.35x | 1.61x / 1.74x / 16.64x / 22.74x | 0.99x / 1.46x / 15.89x / 39.65x |
| G1 / neutral | 2.09x / 2.12x / 18.94x / 41.47x | 1.72x / 1.78x / 17.47x / 23.02x | 1.19x / 1.01x / 13.88x / 31.79x |
| Go2 / neutral | 1.92x / 2.22x / 19.10x / 51.56x | 1.55x / 1.81x / 16.78x / 23.12x | 0.99x / 1.50x / 15.99x / 40.07x |
| Go2 / standing | 2.02x / 2.18x / 18.64x / 50.17x | 1.63x / 1.73x / 16.11x / 22.07x | 0.99x / 1.47x / 15.59x / 38.92x |
| Go2 / crouched | 1.97x / 2.23x / 19.20x / 51.59x | 1.60x / 1.73x / 16.20x / 22.18x | 0.99x / 1.49x / 15.93x / 39.69x |
| Panda / neutral | 1.97x / 2.28x / 19.17x / 53.58x | 1.68x / 1.81x / 16.36x / 22.44x | 1.14x / 1.28x / 13.77x / 33.47x |
| Talos / neutral | 2.25x / 1.90x / 18.35x / 38.52x | 1.80x / 1.69x / 17.01x / 22.45x | 1.25x / 0.68x / 12.26x / 27.59x |
<!-- bench:end speedup-dynamics -->

### Derivatives speed-ups

The analytical derivatives are scalar-CPU only, so only the `P` column exists
(Pinocchio time / Articulus CPU time; above `1.00x` means Articulus is faster). This is
the reciprocal of the ratio shown in the "Analytical derivatives" section.

<!-- bench:begin speedup-derivatives -->
| Model / pose | RNEA-deriv P | Minv P | ABA-deriv P |
|---|---:|---:|---:|
| Arm / neutral | 1.26x | 0.87x | 1.05x |
| A1 / neutral | 1.27x | 0.82x | 1.01x |
| G1 / neutral | 1.30x | 0.84x | 1.12x |
| Go2 / neutral | 1.27x | 0.83x | 1.01x |
| Go2 / standing | 1.27x | 0.82x | 1.01x |
| Go2 / crouched | 1.27x | 0.81x | 1.01x |
| Panda / neutral | 1.27x | 0.84x | 1.06x |
| Talos / neutral | 1.29x | 0.80x | 1.13x |
<!-- bench:end speedup-derivatives -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.29x / 1.53x / 13.86x / 45.62x | 1.13x / 3.14x / 13.41x / 21.35x | 1.29x / 1.60x / 13.68x / 41.48x |
| A1 / neutral | 1.24x / 2.02x / 18.69x / 58.56x | 0.74x / 2.72x / 20.09x / 48.75x | 0.98x / 2.20x / 19.06x / 48.12x |
| G1 / neutral | 1.29x / 1.82x / 18.31x / 47.39x | 0.83x / 2.29x / 19.64x / 51.87x | 1.04x / 1.97x / 19.11x / 49.58x |
| Go2 / neutral | 1.27x / 2.06x / 18.31x / 57.59x | 0.80x / 2.55x / 18.33x / 51.39x | 0.98x / 2.22x / 18.28x / 50.31x |
| Go2 / standing | 1.22x / 1.92x / 17.44x / 54.64x | 0.81x / 2.51x / 18.49x / 51.63x | 0.96x / 2.17x / 18.01x / 49.49x |
| Go2 / crouched | 1.18x / 2.10x / 18.75x / 58.86x | 0.78x / 2.55x / 18.54x / 51.72x | 0.95x / 2.25x / 18.47x / 50.67x |
| Panda / neutral | 1.40x / 1.73x / 14.59x / 46.07x | 0.83x / 3.37x / 18.49x / 43.87x | 1.07x / 2.24x / 16.52x / 41.34x |
| Talos / neutral | 1.48x / 1.79x / 18.13x / 45.49x | 0.89x / 2.09x / 19.68x / 48.75x | 1.21x / 1.89x / 19.06x / 47.53x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.36x / 1.75x / 16.26x / 48.83x | 4.90x / 17.79x / 22.88x | 0.97x / 4.71x / 18.02x / 22.80x | 1.52x / 2.08x / 19.98x / 50.35x | 4.75x / 18.02x / 22.34x | 0.97x / 4.61x / 18.08x / 22.88x |
| A1 / neutral | 1.14x / 2.02x / 19.10x / 47.49x | 2.19x / 22.00x / 66.78x | 0.97x / 4.79x / 18.28x / 22.76x | 1.39x / 2.15x / 20.28x / 47.09x | 2.21x / 21.93x / 64.64x | 0.98x / 4.74x / 18.28x / 22.76x |
| G1 / neutral | 1.30x / 1.87x / 18.80x / 41.98x | 1.95x / 22.74x / 48.05x | 0.94x / 4.84x / 18.19x / 22.56x | 1.55x / 2.05x / 20.08x / 39.54x | 2.02x / 22.76x / 48.00x | 0.94x / 4.94x / 18.39x / 22.80x |
| Go2 / neutral | 1.17x / 2.04x / 18.59x / 46.51x | 1.99x / 22.22x / 48.16x | 0.96x / 4.93x / 17.81x / 22.08x | 1.40x / 2.15x / 19.75x / 45.94x | 1.98x / 22.08x / 47.77x | 0.97x / 4.76x / 17.81x / 21.65x |
| Go2 / standing | 1.14x / 1.98x / 18.34x / 45.67x | 2.00x / 22.26x / 47.98x | 0.96x / 4.76x / 17.81x / 22.08x | 1.45x / 2.11x / 19.30x / 44.80x | 2.00x / 22.26x / 47.78x | 0.96x / 4.60x / 17.82x / 21.67x |
| Go2 / crouched | 1.12x / 2.07x / 19.07x / 47.46x | 2.01x / 22.52x / 48.41x | 0.97x / 4.79x / 17.63x / 21.86x | 1.38x / 2.19x / 20.08x / 46.62x | 2.02x / 22.33x / 48.00x | 0.95x / 4.83x / 17.69x / 21.51x |
| Panda / neutral | 1.34x / 1.89x / 16.01x / 40.68x | 2.30x / 20.02x / 60.15x | 0.98x / 4.56x / 16.92x / 20.90x | 1.54x / 2.11x / 18.40x / 43.53x | 2.43x / 20.72x / 62.25x | 0.98x / 4.63x / 16.89x / 20.86x |
| Talos / neutral | 1.43x / 1.75x / 18.15x / 40.27x | 1.89x / 21.57x / 45.84x | 0.97x / 4.66x / 17.10x / 21.54x | 1.71x / 1.83x / 18.57x / 36.27x | 1.88x / 21.53x / 45.63x | 0.98x / 4.76x / 16.98x / 21.40x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.09x / 4.73x / 24.40x / 45.61x | 0.78x / 2.20x / 25.84x / 73.75x | 0.88x / 2.34x / 27.22x / 81.44x | 0.76x / 2.19x / 25.72x / 73.79x | 0.86x / 2.35x / 27.12x / 81.09x |
| A1 / neutral | 1.04x / 4.73x / 21.76x / 55.90x | 0.78x / 1.96x / 26.72x / 67.38x | 0.88x / 2.01x / 26.97x / 71.01x | 0.76x / 1.98x / 26.55x / 67.94x | 0.83x / 2.06x / 27.36x / 72.27x |
| G1 / neutral | 1.24x / 3.61x / 20.07x / 33.70x | 0.76x / 1.88x / 24.67x / 64.22x | 0.85x / 2.05x / 26.25x / 70.72x | 0.75x / 1.86x / 24.47x / 63.49x | 0.86x / 2.00x / 25.72x / 69.45x |
| Go2 / neutral | 1.13x / 4.58x / 19.50x / 49.97x | 0.78x / 1.95x / 25.81x / 65.47x | 0.87x / 2.00x / 26.17x / 68.89x | 0.76x / 1.95x / 25.39x / 64.80x | 0.84x / 2.04x / 26.26x / 69.15x |
| Go2 / standing | 1.11x / 4.60x / 20.01x / 51.35x | 0.77x / 1.93x / 25.61x / 64.84x | 0.86x / 1.99x / 26.15x / 68.72x | 0.75x / 1.91x / 25.03x / 63.67x | 0.81x / 2.03x / 26.33x / 69.22x |
| Go2 / crouched | 1.13x / 4.68x / 19.29x / 49.50x | 0.79x / 1.97x / 25.52x / 64.63x | 0.87x / 2.05x / 26.12x / 68.74x | 0.75x / 1.98x / 25.52x / 65.04x | 0.82x / 2.12x / 26.77x / 70.40x |
| Panda / neutral | 1.12x / 4.49x / 19.07x / 44.29x | 0.72x / 2.25x / 26.51x / 73.08x | 0.92x / 2.37x / 27.65x / 79.59x | 0.72x / 2.28x / 26.61x / 73.59x | 0.89x / 2.37x / 27.53x / 79.55x |
| Talos / neutral | 1.28x / 2.59x / 20.32x / 34.14x | 0.80x / 1.75x / 24.80x / 49.80x | 0.93x / 1.91x / 26.65x / 55.59x | 0.75x / 1.79x / 25.59x / 51.52x | 0.89x / 1.90x / 26.73x / 55.98x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK; the derivative
rows have no SIMD or CUDA backend, hence `n/a`).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.92x - 2.25x | 1.90x - 2.28x | 17.75x - 19.20x | 38.52x - 62.53x |
| ABA | 1.55x - 1.80x | 1.69x - 1.81x | 16.11x - 17.47x | 22.07x - 23.12x |
| CRBA | 0.99x - 1.25x | 0.68x - 1.50x | 12.26x - 15.99x | 27.59x - 40.07x |
| Forward kinematics | 1.18x - 1.48x | 1.53x - 2.10x | 13.86x - 18.75x | 45.49x - 58.86x |
| Frame poses | 0.74x - 1.13x | 2.09x - 3.37x | 13.41x - 20.09x | 21.35x - 51.87x |
| FK + frames | 0.95x - 1.29x | 1.60x - 2.25x | 13.68x - 19.11x | 41.34x - 50.67x |
| Body velocity | 1.12x - 1.43x | 1.75x - 2.07x | 16.01x - 19.10x | 40.27x - 48.83x |
| Target frame velocity | 0.94x - 0.98x | 4.56x - 4.93x | 16.92x - 18.28x | 20.90x - 22.80x |
| Body acceleration | 1.38x - 1.71x | 1.83x - 2.19x | 18.40x - 20.28x | 36.27x - 50.35x |
| Target frame acceleration | 0.94x - 0.98x | 4.60x - 4.94x | 16.89x - 18.39x | 20.86x - 22.88x |
| Jacobian tree (cached) | 1.04x - 1.28x | 2.59x - 4.73x | 19.07x - 24.40x | 33.70x - 55.90x |
| Body Jacobian, local (with FK) | 0.72x - 0.80x | 1.75x - 2.25x | 24.67x - 26.72x | 49.80x - 73.75x |
| Body Jacobian, world (with FK) | 0.85x - 0.93x | 1.91x - 2.37x | 26.12x - 27.65x | 55.59x - 81.44x |
| Frame Jacobian, local (with FK) | 0.72x - 0.76x | 1.79x - 2.28x | 24.47x - 26.61x | 51.52x - 73.79x |
| Frame Jacobian, world (with FK) | 0.81x - 0.89x | 1.90x - 2.37x | 25.72x - 27.53x | 55.98x - 81.09x |
| RNEA derivatives | 1.26x - 1.30x | n/a | n/a | n/a |
| Mass-matrix inverse | 0.80x - 0.87x | n/a | n/a | n/a |
| ABA derivatives | 1.01x - 1.13x | n/a | n/a | n/a |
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
  1.9-2.3x for RNEA, 1.7-1.8x for ABA, 1.5-2.1x for forward kinematics and
  2.1-3.4x for frame poses, and by 1.8-2.4x for target Jacobians when both
  include the support-path FK. CRBA is the exception: 0.68-1.50x, because the
  scalar CPU CRBA was moved to the world-frame algorithm while SIMD kept the
  local-frame ancestor walk (see the CRBA section). Well under the four lanes
  of a double pack is expected, because these kernels are memory-heavy. Two
  rows exceed the lane count: the cached Jacobian tree (2.6-4.7x) and the
  roughly 10 ns target-frame velocity and acceleration queries (4.6-4.9x).
  They do so little work per robot that the scalar call is dominated by fixed
  per-call cost, so those ratios are not a throughput statement.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing for dynamics is 12.3-19.2x lower per robot than one
  scalar CPU robot in double precision (RNEA 17.8-19.2x, ABA 16.1-17.5x, CRBA
  12.3-16.0x) and 22-63x lower in single precision (RNEA 38.5-62.5x, ABA
  22.1-23.1x, CRBA 27.6-40.1x), at 4096 robots (this snapshot's CUDA batch size
  - see "What was measured" above). Across all measured operations (dynamics,
  kinematics, and Jacobians) the range widens to 12.3-27.7x in double
  precision and 20.9-81.4x in single precision. The gain from single precision
  over double on the same CUDA kernel is far from uniform (see "What single
  precision buys on the GPU" above): 2.5-3.3x for forward kinematics, 2.1-3.5x
  for RNEA, 2.3-2.7x for CRBA, 1.3-1.4x for ABA, and only 1.2-1.3x for the
  target-frame queries.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the scalar Pinocchio reference across every
  dynamics algorithm (RNEA 1.92-2.25x, ABA 1.55-1.80x, CRBA 0.99-1.25x) and
  for the kinematics operations that do real per-body work: forward
  kinematics (1.18-1.48x), body velocity (1.12-1.43x), and body acceleration
  (1.38-1.71x) are all ahead. CRBA is the closest of the three dynamics
  algorithms: the scalar CPU version is level with Pinocchio on A1 and Go2
  (0.99x) and ahead on the other models; see the CRBA section for the
  reference-convention correction behind these numbers, and
  [docs/crba_performance_investigation.md](crba_performance_investigation.md)
  for what changed. Target-frame velocity/acceleration queries (0.94-0.98x)
  and target Jacobians computed from q (0.72-0.93x) remain slightly behind
  Pinocchio - these are the smallest, most fixed-cost-dominated operations
  in the suite. Frame poses are mixed (0.74-1.13x); frame-pose cells are
  small in absolute magnitude and among the noisier comparisons in this
  report (see the variability summary above), so treat that range as
  approximate rather than a settled result. The topology caveat above
  matters for all of these comparisons, and a fair optimization comparison should
  also run both implementations with the same fixed-joint policy and, ideally, with a
  controlled frequency governor. Pinocchio has no batched rows: it is a single-robot
  scalar reference (Eigen may still vectorize inside one robot, which is not the
  same thing as packing robots across lanes).
- The analytical derivatives (scalar CPU only; `P` in the derivatives speed-up
  table and the ranges above) are ahead of Pinocchio for RNEA derivatives
  (1.26-1.30x) and for the fused ABA derivatives (1.01-1.13x: level on the small
  quadrupeds, 12-13% faster on G1 and Talos), and behind for the standalone
  mass-matrix inverse (0.80-0.87x, i.e. 1.15-1.24x slower); see the "Analytical
  derivatives" section, where the same data is shown as Articulus / Pinocchio time.
- The SIMD run in this report is intentionally single-threaded at 32 robots
  (the operating point the "SIMD batch-size scaling (single core)" section above
  studies); moving between 16 and 32 changes the per-robot cost only modestly (see
  that section). A threaded-SIMD study should still vary robot count,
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

`run_benchmarks.sh` writes `bench-results/rep<K>/{rnea,aba,crba,derivatives,kin,cuda}.txt`, plus
`simulation.txt` (the multi-step simulation benchmark, run afterwards on its own -
see "What was measured" above) and a `meta.txt` with the git revision, CPU, GPU,
compiler, the exact arguments and the load average before each repetition. It pins
each of the six concurrent processes with `taskset` (choose the cores with
`--cores 'A B C D E F'`, one per process) and refuses nothing about the machine's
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
    --merge-fixed on --simulation-scenario all --steps 100 --warmup 10 --iterations 100 \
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
