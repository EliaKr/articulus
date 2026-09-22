# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-22
- Articulus revision: `e52c7b5` (+ uncommitted CRBA performance changes described in
  [docs/crba_performance_investigation.md](crba_performance_investigation.md))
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
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

One repetition runs the RNEA, ABA, CRBA and kinematics host benchmarks
(`--robots 32 --threads 1 --warmup 2000 --iterations 10000`) and the CUDA
benchmark (`--robots 4096 --warmup 100 --iterations 300 --precision both`, so float
and double; it times CRBA too, alongside RNEA and ABA), all with `--model all --pose
all --merge-fixed on`. The five processes of a repetition run at the same time, each
pinned to its own physical core with `taskset`. That keeps a full repetition short,
and every comparison inside one process is unaffected, but shared cache and frequency
effects mean the absolute host values are not those of an otherwise idle
single-process run (`run_benchmarks.sh --sequential` measures them one at a time).

**Statistics.** The whole suite is repeated seven times. Every table cell is the
**median** of the repetitions, in nanoseconds per robot. The minimum is not used: it
is a fine estimator for a deterministic kernel, but it hides the run-to-run
variation that a reader needs in order to judge which differences are real. For each
cell `docs/benchmarks_data.csv` records the number of repetitions and the minimum,
10th, 25th, 75th and 90th percentiles and maximum (linear interpolation between order
statistics), and the summary below describes how much the repetitions differed. A
difference between two cells that is smaller than their spread is not meaningful.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the 7 repetitions.

| Backend | Mode | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|
| CPU | compute | 152 | 21.6% | 64.3% | 236.1% |
| CPU | end-to-end | 136 | 22.3% | 60.1% | 115.4% |
| CPU-loop | compute | 24 | 5.0% | 25.8% | 65.5% |
| SIMD | compute | 152 | 20.8% | 60.0% | 172.8% |
| SIMD | end-to-end | 136 | 22.7% | 60.6% | 131.8% |
| Pinocchio | compute | 128 | 18.5% | 59.9% | 1043.8% |
| CUDA-f64 | compute | 152 | 5.1% | 26.6% | 57.3% |
| CUDA-f64 | end-to-end | 136 | 12.6% | 35.8% | 71.9% |
| CUDA-f32 | compute | 152 | 4.8% | 25.6% | 76.7% |
| CUDA-f32 | end-to-end | 136 | 12.2% | 39.8% | 75.6% |

Noisiest cells (compute and end-to-end):

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Go2 / neutral, Pinocchio FrameAccTarget (compute) | 10.90 | 10.88 | 124.65 | 1044% |
| Go2 / standing, CPU BodyJac-L-cached (compute) | 59.54 | 59.11 | 199.69 | 236% |
| Go2 / standing, SIMD FrameVelTarget (compute) | 2.37 | 2.34 | 6.44 | 173% |
| Go2 / neutral, SIMD BodyJac-L-cached (compute) | 32.71 | 32.45 | 81.46 | 150% |
| Go2 / standing, CPU JacobianTree (compute) | 95.97 | 93.63 | 231.73 | 144% |
| Go2 / standing, SIMD FK (end-to-end) | 224.15 | 219.28 | 514.64 | 132% |
| Go2 / standing, SIMD FramePose (compute) | 180.03 | 172.57 | 391.21 | 121% |
| Talos / neutral, Pinocchio FramePose (compute) | 1319.73 | 1311.42 | 2906.17 | 121% |
| Go2 / standing, CPU BodyJac-L (end-to-end) | 146.61 | 143.75 | 312.87 | 115% |
| Go2 / neutral, Pinocchio FrameJac-L (compute) | 120.06 | 118.02 | 255.67 | 115% |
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

The batch sizes are each backend's operating point (32 robots for SIMD, 4096 for
CUDA), not a scaling study: SIMD is meant for a handful of packed robots and CUDA
for thousands, so timing SIMD at thousands of robots or CUDA at a few dozen would
measure a regime nobody would use. Which backend is best at a given batch size is a
separate question that this report does not try to answer.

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
| Arm / neutral | 415.90 / 407.64 | 399.73 | 174.00 / 178.23 | 717.25 |
| A1 / neutral | 668.51 / 671.90 | 669.20 | 291.22 / 298.73 | 1236.87 |
| G1 / neutral | 1240.33 / 1251.33 | 1239.87 | 556.99 / 579.87 | 2432.02 |
| Go2 / neutral | 668.20 / 674.79 | 665.03 | 289.57 / 298.81 | 1210.55 |
| Go2 / standing | 666.49 / 671.59 | 662.12 | 291.20 / 301.04 | 1234.24 |
| Go2 / crouched | 663.51 / 668.04 | 662.72 | 288.09 / 300.75 | 1240.91 |
| Panda / neutral | 494.45 / 500.86 | 499.30 | 213.39 / 216.43 | 922.50 |
| Talos / neutral | 2288.47 / 2324.16 | 2342.95 | 1113.32 / 1165.07 | 4761.68 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1074.97 / 1064.84 | 1072.80 | 537.39 / 548.99 | 1538.63 |
| A1 / neutral | 1774.48 / 1785.34 | 1792.96 | 877.63 / 914.23 | 2481.29 |
| G1 / neutral | 3524.43 / 3538.28 | 3419.37 | 1723.34 / 1771.71 | 5206.01 |
| Go2 / neutral | 1802.19 / 1808.15 | 1818.72 | 887.45 / 911.93 | 2487.09 |
| Go2 / standing | 1766.96 / 1779.78 | 1787.18 | 887.08 / 915.05 | 2469.38 |
| Go2 / crouched | 1808.08 / 1813.40 | 1803.28 | 885.98 / 913.98 | 2488.56 |
| Panda / neutral | 1350.16 / 1365.15 | 1354.52 | 650.23 / 685.57 | 2005.35 |
| Talos / neutral | 6827.22 / 6730.57 | 6765.44 | 3356.49 / 3460.59 | 10245.61 |
<!-- bench:end aba -->

## Multi-step simulation

This benchmark measures a resident scalar rollout and reports the average cost
per simulation step. Each step runs forward dynamics with ABA, updates velocity
with `v_next = v + dt * a`, and integrates the configuration with `v_next`.
The initial state is reset before each timed rollout; reset time is excluded.
Fixed links are merged (`--merge-fixed on`).

The three scenarios are:

- `fixed-gravity-comp`: zero-velocity RNEA gravity compensation followed by ABA;
- `fixed-pid-sine`: a 0.5 Hz, 0.01 rad joint-space sinusoid with conservative
  PID correction and gravity feedforward;
- `floating-gravity-comp`: static contact balance, solved from the model's
  six-dimensional base gravity wrench, plus joint gravity compensation. A1 and
  Go2 use all four foot frames; G1 and Talos use both leg frames; Panda uses
  `panda_link7`. Legged contacts use force-only solutions when possible and
  fall back to full frame wrenches when needed for exact six-dimensional
  balance.

The ratio column is Pinocchio time divided by Articulus time, so values above 1
mean Articulus is faster.

All control rollouts in this sweep produced matching Articulus/Pinocchio
checksums; the floating balance cases also remain at near-zero acceleration.

### Fixed-base gravity compensation

<!-- bench:begin simulation-fixed-gravity-comp -->
| Model / pose | Articulus ns/step | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|
| A1 / neutral | 3986.93 | 5361.55 | 1.34x |
| G1 / neutral | 7461.06 | 11309.85 | 1.52x |
| Go2 / neutral | 4027.83 | 5474.42 | 1.36x |
| Go2 / standing | 4060.09 | 5546.19 | 1.37x |
| Go2 / crouched | 3947.56 | 5399.69 | 1.37x |
| Panda / neutral | 2958.36 | 4380.54 | 1.48x |
| Talos / neutral | 14334.45 | 22423.14 | 1.56x |
<!-- bench:end simulation-fixed-gravity-comp -->

### Fixed-base sinusoidal PID

<!-- bench:begin simulation-fixed-pid-sine -->
| Model / pose | Articulus ns/step | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|
| A1 / neutral | 4203.73 | 5748.72 | 1.37x |
| G1 / neutral | 8072.14 | 11934.59 | 1.48x |
| Go2 / neutral | 4324.38 | 5711.90 | 1.32x |
| Go2 / standing | 4324.32 | 5765.80 | 1.33x |
| Go2 / crouched | 4257.83 | 5741.63 | 1.35x |
| Panda / neutral | 3252.36 | 4517.14 | 1.39x |
| Talos / neutral | 15062.34 | 23607.99 | 1.57x |
<!-- bench:end simulation-fixed-pid-sine -->

### Floating-base gravity compensation with balanced contacts

<!-- bench:begin simulation-floating-gravity-comp -->
| Model / pose | Articulus ns/step | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|
| A1 / neutral | 5618.08 | 6710.53 | 1.19x |
| G1 / neutral | 9619.28 | 13115.86 | 1.36x |
| Go2 / neutral | 5621.49 | 6885.59 | 1.22x |
| Go2 / standing | 5706.31 | 6794.36 | 1.19x |
| Go2 / crouched | 5577.25 | 6696.30 | 1.20x |
| Panda / neutral | 4614.72 | 5070.66 | 1.10x |
| Talos / neutral | 15659.49 | 23646.07 | 1.51x |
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
records the profiling behind that gap, the fixes that closed part of it, and
why the rest is a harder, more architectural change than what was done here.

<!-- bench:begin crba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 666.29 / 663.69 | 673.10 | 405.69 / 413.68 | 485.53 |
| A1 / neutral | 945.34 / 946.92 | 956.31 | 641.45 / 655.28 | 871.19 |
| G1 / neutral | 2183.63 / 2192.34 | 2241.87 | 1616.45 / 1636.44 | 1705.17 |
| Go2 / neutral | 935.85 / 928.15 | 965.32 | 648.73 / 654.83 | 870.34 |
| Go2 / standing | 946.20 / 943.94 | 970.70 | 634.65 / 654.95 | 862.84 |
| Go2 / crouched | 946.48 / 947.13 | 959.01 | 643.37 / 652.50 | 866.69 |
| Panda / neutral | 928.56 / 932.06 | 962.09 | 559.52 / 563.49 | 627.32 |
| Talos / neutral | 5702.71 / 5710.89 | 5883.73 | 4639.93 / 4670.53 | 3435.80 |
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

**The Jacobian tables below use the like-for-like rows.** Earlier snapshots put
cached-pose SIMD and CUDA numbers next to scalar and Pinocchio numbers that
included the FK, which overstated the SIMD and CUDA advantage by roughly a factor of
two to three (the scalar-to-SIMD body-Jacobian speed-up was reported as 3-5x;
like-for-like it is 1.4-2.0x, see the ranges table below). The `-cached` rows are in
the raw benchmark output and the CSV rather than in the main tables; for `BodyJac-L`
(ns/robot, median of the repetitions) they are:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 268.56 / 111.43 | 131.02 / 40.51 | 11.04 / 3.39 | 3.85 / 1.58 |
| A1 / neutral | 147.56 / 60.10 | 78.39 / 32.02 | 5.85 / 2.07 | 2.31 / 1.14 |
| G1 / neutral | 259.82 / 106.72 | 149.14 / 69.76 | 10.84 / 4.91 | 4.50 / 1.80 |
| Go2 / neutral | 146.90 / 59.88 | 78.70 / 32.71 | 5.89 / 2.06 | 2.31 / 1.15 |
| Go2 / standing | 142.44 / 59.54 | 78.86 / 31.58 | 5.90 / 2.06 | 2.31 / 1.15 |
| Go2 / crouched | 144.65 / 60.00 | 79.35 / 32.97 | 5.89 / 2.06 | 2.31 / 1.15 |
| Panda / neutral | 325.51 / 131.06 | 153.71 / 50.02 | 12.40 / 3.92 | 4.50 / 1.83 |
| Talos / neutral | 471.74 / 179.20 | 287.01 / 135.59 | 19.39 / 8.59 | 9.78 / 4.14 |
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
| Arm / neutral | 166.32 / 171.03 | 78.73 / 134.24 | 152.30 | 11.88 / 183.23 | 3.68 / 94.96 | 19.12 | 173.06 / 183.49 | 82.69 / 146.56 | 165.99 |
| A1 / neutral | 328.80 / 336.38 | 130.55 / 226.05 | 319.65 | 299.95 / 667.19 | 109.83 / 628.21 | 345.20 | 617.34 / 668.53 | 250.33 / 608.55 | 549.09 |
| G1 / neutral | 580.04 / 602.20 | 259.93 / 441.02 | 623.97 | 589.16 / 1290.06 | 255.24 / 1311.19 | 785.89 | 1160.79 / 1320.73 | 532.87 / 1276.32 | 1146.18 |
| Go2 / neutral | 325.76 / 339.16 | 130.04 / 219.92 | 323.97 | 448.92 / 840.97 | 176.57 / 886.20 | 546.09 | 768.73 / 853.87 | 324.59 / 824.48 | 687.12 |
| Go2 / standing | 315.96 / 329.23 | 131.35 / 224.15 | 306.83 | 447.37 / 849.64 | 180.03 / 899.47 | 552.96 | 759.20 / 854.27 | 327.25 / 843.30 | 675.80 |
| Go2 / crouched | 326.66 / 343.38 | 130.71 / 224.00 | 315.46 | 447.67 / 838.47 | 176.23 / 888.29 | 566.05 | 770.11 / 851.69 | 330.85 / 850.15 | 674.64 |
| Panda / neutral | 218.94 / 227.71 | 92.39 / 164.34 | 223.28 | 194.15 / 443.66 | 58.66 / 395.78 | 249.30 | 409.65 / 448.21 | 162.11 / 408.49 | 387.31 |
| Talos / neutral | 1109.33 / 1176.47 | 475.42 / 838.65 | 1301.23 | 963.08 / 2242.52 | 448.65 / 2191.51 | 1319.73 | 2083.80 / 2390.68 | 993.10 / 2197.40 | 2237.29 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 230.72 / 240.30 | 114.84 / 153.23 | 261.10 | 11.12 / 254.26 | 2.37 / 125.16 | 11.20 / 246.94 | 2.46 / 130.09 | 10.92 | 326.84 / 335.97 | 147.14 / 183.45 | 438.47 | 11.14 / 348.26 | 2.30 / 155.77 | 11.46 / 341.29 | 2.47 / 155.37 | 10.89 |
| A1 / neutral | 445.58 / 455.29 | 183.64 / 250.41 | 430.78 | 186.78 / 724.27 | 86.97 / 416.59 | 11.35 / 475.45 | 2.38 / 207.76 | 10.88 | 566.89 / 591.21 | 231.48 / 298.98 | 712.63 | 186.89 / 850.94 | 83.01 / 472.91 | 11.34 / 584.23 | 2.34 / 252.36 | 10.95 |
| G1 / neutral | 781.84 / 799.02 | 367.49 / 491.25 | 885.38 | 365.79 / 1367.14 | 188.25 / 856.15 | 11.78 / 795.48 | 2.36 / 399.86 | 10.90 | 1021.36 / 1039.55 | 456.52 / 591.28 | 1442.62 | 365.85 / 1619.69 | 187.15 / 952.13 | 11.26 / 1042.04 | 2.31 / 486.54 | 10.89 |
| Go2 / neutral | 436.59 / 450.66 | 186.38 / 250.70 | 435.01 | 280.33 / 862.51 | 142.05 / 542.31 | 11.27 / 452.28 | 2.36 / 205.09 | 10.89 | 568.61 / 570.11 | 234.18 / 299.73 | 706.81 | 282.74 / 991.84 | 138.89 / 602.40 | 11.24 / 575.00 | 2.36 / 252.12 | 10.90 |
| Go2 / standing | 439.32 / 452.16 | 188.59 / 255.32 | 418.10 | 280.50 / 869.51 | 141.16 / 549.84 | 11.17 / 451.45 | 2.37 / 208.54 | 10.91 | 564.89 / 567.13 | 237.31 / 304.91 | 712.45 | 280.45 / 990.15 | 141.26 / 601.36 | 11.20 / 581.57 | 2.36 / 254.09 | 10.91 |
| Go2 / crouched | 440.32 / 450.28 | 188.92 / 253.26 | 427.39 | 282.26 / 860.98 | 142.12 / 550.07 | 11.32 / 460.11 | 2.33 / 211.76 | 10.89 | 569.39 / 573.03 | 235.46 / 303.48 | 706.55 | 282.00 / 985.45 | 139.72 / 603.50 | 11.37 / 579.27 | 2.39 / 255.59 | 10.89 |
| Panda / neutral | 309.33 / 318.77 | 137.31 / 184.32 | 343.78 | 123.48 / 493.92 | 55.49 / 284.38 | 11.36 / 323.31 | 2.44 / 152.57 | 10.89 | 419.65 / 425.25 | 172.45 / 220.63 | 567.70 | 123.48 / 607.07 | 53.67 / 322.81 | 11.59 / 428.94 | 2.38 / 185.45 | 10.89 |
| Talos / neutral | 1501.44 / 1562.54 | 713.61 / 953.75 | 1778.87 | 585.72 / 2475.64 | 314.63 / 1501.56 | 11.38 / 1526.47 | 2.35 / 767.93 | 11.01 | 1913.36 / 1958.42 | 897.23 / 1160.44 | 2791.27 | 585.93 / 2880.07 | 306.57 / 1702.61 | 11.32 / 1940.57 | 2.37 / 957.77 | 10.90 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 59.04 / 221.17 | 12.67 / 100.20 | 195.96 / 65.23 | 268.56 / 271.12 | 131.02 / 146.46 | 220.37 | 301.52 / 306.34 | 141.48 / 151.84 | 274.10 | 274.41 / 278.06 | 139.09 / 150.94 | 218.79 | 308.59 / 310.59 | 137.36 / 153.26 | 271.12 |
| A1 / neutral | 96.32 / 422.52 | 21.07 / 164.53 | 366.35 / 110.41 | 147.56 / 149.30 | 78.39 / 98.45 | 119.96 | 156.41 / 158.75 | 80.00 / 99.84 | 142.52 | 152.54 / 155.95 | 80.55 / 100.09 | 119.49 | 163.16 / 166.67 | 82.59 / 103.42 | 142.28 |
| G1 / neutral | 171.02 / 749.79 | 46.59 / 342.25 | 713.25 / 216.12 | 259.82 / 264.69 | 149.14 / 200.37 | 218.57 | 286.83 / 290.70 | 152.95 / 204.19 | 269.35 | 265.69 / 270.70 | 151.77 / 202.64 | 216.83 | 291.47 / 297.16 | 154.67 / 206.87 | 268.26 |
| Go2 / neutral | 94.34 / 414.44 | 20.99 / 164.97 | 363.02 / 110.45 | 146.90 / 150.60 | 78.70 / 96.02 | 120.71 | 156.74 / 159.98 | 80.70 / 98.29 | 142.90 | 153.50 / 163.67 | 80.80 / 99.54 | 120.06 | 166.95 / 167.95 | 82.91 / 100.79 | 142.86 |
| Go2 / standing | 95.97 / 408.15 | 22.41 / 167.98 | 352.33 / 109.76 | 142.44 / 146.61 | 78.86 / 98.04 | 120.24 | 152.13 / 155.68 | 80.73 / 100.26 | 140.71 | 147.95 / 151.66 | 81.45 / 100.17 | 118.91 | 158.88 / 161.83 | 83.68 / 101.95 | 139.21 |
| Go2 / crouched | 95.26 / 415.87 | 22.22 / 168.86 | 355.74 / 110.35 | 144.65 / 149.16 | 79.35 / 97.49 | 120.83 | 156.16 / 159.36 | 81.12 / 99.60 | 142.98 | 152.61 / 155.82 | 81.92 / 100.21 | 123.31 | 161.41 / 165.19 | 83.61 / 101.86 | 141.19 |
| Panda / neutral | 74.34 / 291.68 | 16.58 / 118.87 | 263.79 / 80.83 | 325.51 / 329.36 | 153.71 / 167.38 | 259.08 | 360.25 / 364.37 | 158.15 / 172.79 | 350.25 | 329.41 / 331.31 | 156.30 / 169.85 | 259.67 | 369.73 / 371.46 | 161.35 / 173.17 | 348.97 |
| Talos / neutral | 320.93 / 1438.24 | 123.56 / 701.14 | 1404.48 / 412.79 | 471.74 / 476.55 | 287.01 / 397.66 | 395.37 | 518.66 / 529.49 | 293.82 / 405.09 | 514.41 | 478.82 / 482.21 | 290.96 / 400.64 | 399.48 | 530.32 / 535.25 | 297.90 / 407.37 | 516.33 |
<!-- bench:end host-jacobians -->

## CUDA results (double precision)

CUDA values use 4096 robots. Every CUDA cell is `compute / end-to-end` in
nanoseconds per robot. End-to-end values include batch transfers and are
therefore not expected to track compute-only values when the algorithm is
small or the model has many output quantities.

### Dynamics

<!-- bench:begin cuda-f64-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 19.31 / 69.51 | 57.29 / 119.18 | 43.64 / 155.23 |
| A1 / neutral | 32.79 / 113.69 | 93.39 / 194.33 | 66.46 / 316.30 |
| G1 / neutral | 61.61 / 238.70 | 184.79 / 385.96 | 141.20 / 1020.04 |
| Go2 / neutral | 32.98 / 113.72 | 93.52 / 194.79 | 66.41 / 316.47 |
| Go2 / standing | 33.40 / 114.64 | 93.40 / 196.41 | 66.38 / 317.22 |
| Go2 / crouched | 33.58 / 116.84 | 96.19 / 195.65 | 66.46 / 320.03 |
| Panda / neutral | 24.28 / 87.08 | 71.12 / 148.15 | 56.14 / 213.32 |
| Talos / neutral | 115.42 / 385.40 | 326.12 / 660.38 | 300.16 / 2915.51 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.54 / 184.55 | 0.86 / 69.07 | 9.51 / 207.59 |
| A1 / neutral | 13.94 / 282.55 | 15.06 / 708.08 | 31.38 / 939.01 |
| G1 / neutral | 24.70 / 603.08 | 30.32 / 1571.40 | 63.16 / 1965.73 |
| Go2 / neutral | 13.97 / 284.74 | 23.95 / 1018.73 | 37.91 / 1228.50 |
| Go2 / standing | 13.94 / 286.82 | 24.67 / 1023.09 | 37.94 / 1233.61 |
| Go2 / crouched | 13.97 / 286.44 | 23.86 / 1019.86 | 38.13 / 1228.08 |
| Panda / neutral | 10.10 / 220.27 | 10.19 / 467.11 | 20.27 / 629.44 |
| Talos / neutral | 45.54 / 933.30 | 46.77 / 2229.15 | 92.23 / 2915.10 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 11.91 / 124.64 | 0.62 / 61.81 | 0.62 / 60.16 | 14.69 / 126.51 | 0.62 / 64.71 | 0.62 / 63.73 |
| A1 / neutral | 19.75 / 197.06 | 8.55 / 528.92 | 0.61 / 115.60 | 25.91 / 239.24 | 8.73 / 602.71 | 0.61 / 107.58 |
| G1 / neutral | 35.31 / 365.45 | 16.30 / 1155.11 | 0.62 / 160.94 | 45.52 / 360.58 | 16.30 / 973.86 | 0.62 / 167.96 |
| Go2 / neutral | 19.57 / 192.33 | 12.34 / 720.74 | 0.62 / 94.19 | 25.14 / 233.71 | 12.34 / 707.78 | 0.62 / 96.78 |
| Go2 / standing | 19.58 / 197.90 | 12.35 / 709.75 | 0.62 / 91.61 | 25.18 / 197.78 | 12.32 / 710.97 | 0.62 / 96.93 |
| Go2 / crouched | 19.56 / 194.42 | 12.32 / 706.07 | 0.62 / 91.25 | 25.05 / 199.36 | 12.36 / 705.72 | 0.62 / 96.21 |
| Panda / neutral | 15.00 / 154.21 | 5.89 / 322.03 | 0.62 / 72.57 | 18.77 / 157.06 | 5.90 / 319.63 | 0.62 / 76.63 |
| Talos / neutral | 66.41 / 654.46 | 26.25 / 1578.87 | 0.63 / 277.27 | 85.94 / 650.93 | 26.21 / 1586.03 | 0.62 / 296.93 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.49 / 116.38 | 11.04 / 115.27 | 11.57 / 117.85 | 11.30 / 113.81 | 11.83 / 115.31 |
| A1 / neutral | 4.87 / 222.23 | 5.85 / 212.06 | 6.21 / 196.74 | 6.09 / 194.32 | 6.28 / 197.35 |
| G1 / neutral | 8.44 / 337.48 | 10.84 / 307.31 | 11.29 / 309.60 | 11.07 / 311.13 | 11.58 / 323.10 |
| Go2 / neutral | 4.83 / 186.91 | 5.89 / 170.51 | 6.14 / 170.45 | 6.13 / 170.30 | 6.36 / 172.44 |
| Go2 / standing | 4.83 / 186.55 | 5.90 / 171.58 | 6.29 / 171.26 | 6.15 / 171.68 | 6.38 / 171.98 |
| Go2 / crouched | 4.90 / 183.76 | 5.89 / 168.82 | 6.10 / 171.17 | 6.13 / 171.77 | 6.35 / 169.77 |
| Panda / neutral | 3.60 / 141.55 | 12.40 / 137.92 | 13.01 / 139.36 | 12.64 / 138.94 | 13.26 / 139.46 |
| Talos / neutral | 15.29 / 610.82 | 19.39 / 563.63 | 20.21 / 564.18 | 19.65 / 565.98 | 20.46 / 562.82 |
<!-- bench:end cuda-f64-jacobians -->

## CUDA float results

The same measurements for the device kernels in single precision (`--precision
float`): the model is built in double and cast, so both precisions use identical
inertias and geometry up to rounding, and the checksums of the two runs agree. Every
cell is `compute / end-to-end` in nanoseconds per robot, 4096 robots. Only the CUDA
backend has a float row here: the host rows (scalar, SIMD, Pinocchio) are double, so
a "C32" speed-up below compares single-precision CUDA with double-precision CPU.

### Dynamics

<!-- bench:begin cuda-f32-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 6.21 / 33.64 | 40.62 / 74.57 | 28.99 / 93.92 |
| A1 / neutral | 12.55 / 59.98 | 69.92 / 123.96 | 51.57 / 196.85 |
| G1 / neutral | 28.23 / 106.47 | 135.66 / 238.23 | 109.28 / 530.64 |
| Go2 / neutral | 12.23 / 57.23 | 70.43 / 123.94 | 51.45 / 189.12 |
| Go2 / standing | 12.22 / 55.79 | 68.98 / 122.66 | 52.36 / 188.46 |
| Go2 / crouched | 12.22 / 55.69 | 68.67 / 122.75 | 51.15 / 189.68 |
| Panda / neutral | 8.67 / 42.15 | 51.64 / 93.06 | 40.04 / 129.55 |
| Talos / neutral | 55.16 / 199.36 | 247.71 / 428.81 | 225.86 / 1545.21 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.60 / 94.76 | 0.54 / 35.78 | 3.13 / 108.89 |
| A1 / neutral | 4.45 / 147.04 | 6.14 / 352.15 | 11.42 / 465.86 |
| G1 / neutral | 9.54 / 262.61 | 11.50 / 704.12 | 21.27 / 900.07 |
| Go2 / neutral | 4.45 / 148.45 | 8.52 / 509.99 | 13.93 / 622.37 |
| Go2 / standing | 4.47 / 147.18 | 8.53 / 516.85 | 13.90 / 620.52 |
| Go2 / crouched | 4.45 / 145.56 | 8.53 / 513.60 | 13.85 / 618.11 |
| Panda / neutral | 3.18 / 119.24 | 4.34 / 243.29 | 8.20 / 333.51 |
| Talos / neutral | 18.28 / 469.67 | 18.71 / 1119.46 | 36.94 / 1462.06 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 3.98 / 70.87 | 0.49 / 32.81 | 0.49 / 32.69 | 5.97 / 72.71 | 0.49 / 34.24 | 0.49 / 33.37 |
| A1 / neutral | 7.88 / 111.16 | 2.90 / 248.90 | 0.49 / 47.68 | 10.70 / 132.04 | 3.00 / 249.26 | 0.49 / 49.10 |
| G1 / neutral | 15.90 / 205.76 | 7.75 / 518.63 | 0.49 / 81.53 | 23.55 / 196.50 | 7.82 / 492.35 | 0.49 / 86.18 |
| Go2 / neutral | 7.91 / 109.49 | 5.81 / 380.02 | 0.50 / 47.24 | 10.84 / 111.95 | 5.75 / 356.80 | 0.50 / 49.99 |
| Go2 / standing | 7.91 / 111.18 | 5.79 / 358.61 | 0.50 / 46.51 | 10.73 / 112.06 | 5.75 / 362.05 | 0.50 / 49.84 |
| Go2 / crouched | 7.92 / 109.22 | 5.76 / 357.90 | 0.50 / 46.08 | 10.76 / 111.67 | 5.75 / 359.86 | 0.50 / 49.19 |
| Panda / neutral | 5.81 / 89.56 | 1.94 / 165.81 | 0.50 / 37.28 | 7.90 / 91.63 | 1.95 / 164.96 | 0.50 / 39.53 |
| Talos / neutral | 29.95 / 329.02 | 12.38 / 785.81 | 0.50 / 142.04 | 44.07 / 336.38 | 12.41 / 794.02 | 0.49 / 154.26 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.31 / 65.22 | 3.85 / 63.07 | 3.86 / 63.26 | 3.95 / 63.81 | 3.96 / 63.66 |
| A1 / neutral | 1.90 / 106.97 | 2.31 / 107.60 | 2.33 / 96.21 | 2.40 / 113.17 | 2.40 / 108.87 |
| G1 / neutral | 5.03 / 176.21 | 4.50 / 165.52 | 4.54 / 167.86 | 4.61 / 164.60 | 4.61 / 164.58 |
| Go2 / neutral | 1.90 / 101.80 | 2.31 / 96.27 | 2.33 / 99.65 | 2.40 / 96.08 | 2.40 / 96.94 |
| Go2 / standing | 1.89 / 104.06 | 2.31 / 96.35 | 2.32 / 101.48 | 2.39 / 97.54 | 2.41 / 97.21 |
| Go2 / crouched | 1.89 / 101.96 | 2.31 / 96.18 | 2.31 / 95.75 | 2.39 / 96.15 | 2.40 / 95.60 |
| Panda / neutral | 1.54 / 81.17 | 4.50 / 80.13 | 4.52 / 79.27 | 4.57 / 79.40 | 4.59 / 79.90 |
| Talos / neutral | 9.18 / 317.76 | 9.78 / 294.28 | 9.73 / 298.80 | 9.86 / 296.32 | 9.92 / 295.44 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.09x - 3.11x | 1.90x - 2.24x |
| ABA | 1.32x - 1.41x | 1.54x - 1.62x |
| CRBA | 1.27x - 1.51x | 1.61x - 1.92x |
| Forward kinematics | 2.49x - 3.28x | 1.85x - 2.30x |
| Frame poses | 1.59x - 2.89x | 1.92x - 2.23x |
| Body velocity | 2.22x - 2.99x | 1.72x - 1.99x |
| Body acceleration | 1.93x - 2.46x | 1.71x - 2.09x |
| Target frame velocity | 1.24x - 1.27x | 1.84x - 2.42x |
| Jacobian tree | 1.67x - 2.59x | 1.74x - 2.08x |
| Body Jacobian, local (with FK) | 1.98x - 2.87x | 1.72x - 1.97x |
| Frame Jacobian, local (with FK) | 1.99x - 2.86x | 1.72x - 1.91x |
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
| Arm / neutral | 1.72x / 2.39x / 21.54x / 66.97x | 1.43x / 2.00x / 18.76x / 26.46x | 0.73x / 1.64x / 15.27x / 22.98x |
| A1 / neutral | 1.85x / 2.30x / 20.39x / 53.27x | 1.40x / 2.02x / 19.00x / 25.38x | 0.92x / 1.47x / 14.22x / 18.33x |
| G1 / neutral | 1.96x / 2.23x / 20.13x / 43.94x | 1.48x / 2.05x / 19.07x / 25.98x | 0.78x / 1.35x / 15.46x / 19.98x |
| Go2 / neutral | 1.81x / 2.31x / 20.26x / 54.64x | 1.38x / 2.03x / 19.27x / 25.59x | 0.93x / 1.44x / 14.09x / 18.19x |
| Go2 / standing | 1.85x / 2.29x / 19.95x / 54.54x | 1.40x / 1.99x / 18.92x / 25.62x | 0.91x / 1.49x / 14.25x / 18.07x |
| Go2 / crouched | 1.87x / 2.30x / 19.76x / 54.30x | 1.38x / 2.04x / 18.80x / 26.33x | 0.92x / 1.47x / 14.24x / 18.50x |
| Panda / neutral | 1.87x / 2.32x / 20.36x / 57.03x | 1.49x / 2.08x / 18.98x / 26.15x | 0.68x / 1.66x / 16.54x / 23.19x |
| Talos / neutral | 2.08x / 2.06x / 19.83x / 41.49x | 1.50x / 2.03x / 20.93x / 27.56x | 0.60x / 1.23x / 19.00x / 25.25x |
<!-- bench:end speedup-dynamics -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 0.92x / 2.11x / 19.48x / 63.97x | 1.61x / 3.23x / 13.81x / 22.00x | 0.96x / 2.09x / 18.20x / 55.29x |
| A1 / neutral | 0.97x / 2.52x / 23.59x / 73.89x | 1.15x / 2.73x / 19.92x / 48.85x | 0.89x / 2.47x / 19.67x / 54.06x |
| G1 / neutral | 1.08x / 2.23x / 23.48x / 60.80x | 1.33x / 2.31x / 19.43x / 51.23x | 0.99x / 2.18x / 18.38x / 54.57x |
| Go2 / neutral | 0.99x / 2.51x / 23.32x / 73.20x | 1.22x / 2.54x / 18.74x / 52.69x | 0.89x / 2.37x / 20.28x / 55.19x |
| Go2 / standing | 0.97x / 2.41x / 22.67x / 70.68x | 1.24x / 2.48x / 18.13x / 52.45x | 0.89x / 2.32x / 20.01x / 54.62x |
| Go2 / crouched | 0.97x / 2.50x / 23.38x / 73.41x | 1.26x / 2.54x / 18.76x / 52.48x | 0.88x / 2.33x / 20.20x / 55.60x |
| Panda / neutral | 1.02x / 2.37x / 21.68x / 68.85x | 1.28x / 3.31x / 19.05x / 44.74x | 0.95x / 2.53x / 20.21x / 49.96x |
| Talos / neutral | 1.17x / 2.33x / 24.36x / 60.69x | 1.37x / 2.15x / 20.59x / 51.47x | 1.07x / 2.10x / 22.59x / 56.41x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.13x / 2.01x / 19.37x / 57.97x | 4.69x / 17.94x / 22.69x | 0.98x / 4.55x / 18.06x / 22.86x | 1.34x / 2.22x / 22.25x / 54.75x | 4.84x / 17.97x / 22.73x | 0.95x / 4.64x / 18.48x / 23.39x |
| A1 / neutral | 0.97x / 2.43x / 22.56x / 56.55x | 2.15x / 21.85x / 64.41x | 0.96x / 4.77x / 18.61x / 23.16x | 1.26x / 2.45x / 21.88x / 52.98x | 2.25x / 21.41x / 62.30x | 0.97x / 4.85x / 18.59x / 23.14x |
| G1 / neutral | 1.13x / 2.13x / 22.14x / 49.17x | 1.94x / 22.44x / 47.20x | 0.93x / 4.99x / 19.00x / 24.04x | 1.41x / 2.24x / 22.44x / 43.37x | 1.95x / 22.44x / 46.78x | 0.97x / 4.87x / 18.16x / 22.98x |
| Go2 / neutral | 1.00x / 2.34x / 22.31x / 55.19x | 1.97x / 22.72x / 48.25x | 0.97x / 4.78x / 18.18x / 22.54x | 1.24x / 2.43x / 22.62x / 52.45x | 2.04x / 22.91x / 49.17x | 0.97x / 4.76x / 18.13x / 22.48x |
| Go2 / standing | 0.95x / 2.33x / 22.44x / 55.54x | 1.99x / 22.71x / 48.45x | 0.98x / 4.71x / 18.02x / 22.34x | 1.26x / 2.38x / 22.43x / 52.65x | 1.99x / 22.76x / 48.77x | 0.97x / 4.75x / 18.06x / 22.40x |
| Go2 / crouched | 0.97x / 2.33x / 22.51x / 55.60x | 1.99x / 22.91x / 49.00x | 0.96x / 4.86x / 18.26x / 22.64x | 1.24x / 2.42x / 22.73x / 52.92x | 2.02x / 22.82x / 49.04x | 0.96x / 4.76x / 18.34x / 22.74x |
| Panda / neutral | 1.11x / 2.25x / 20.62x / 53.24x | 2.23x / 20.96x / 63.65x | 0.96x / 4.66x / 18.32x / 22.72x | 1.35x / 2.43x / 22.36x / 53.12x | 2.30x / 20.93x / 63.32x | 0.94x / 4.87x / 18.69x / 23.18x |
| Talos / neutral | 1.18x / 2.10x / 22.61x / 50.13x | 1.86x / 22.31x / 47.31x | 0.97x / 4.84x / 18.06x / 22.76x | 1.46x / 2.13x / 22.26x / 43.42x | 1.91x / 22.36x / 47.21x | 0.96x / 4.78x / 18.26x / 23.10x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.10x / 4.66x / 23.71x / 45.07x | 0.82x / 2.05x / 24.33x / 69.76x | 0.91x / 2.13x / 26.06x / 78.11x | 0.80x / 1.97x / 24.28x / 69.47x | 0.88x / 2.25x / 26.09x / 77.93x |
| A1 / neutral | 1.15x / 4.57x / 19.78x / 50.69x | 0.81x / 1.88x / 25.22x / 63.88x | 0.91x / 1.96x / 25.19x / 67.13x | 0.78x / 1.89x / 25.05x / 63.56x | 0.87x / 1.98x / 25.98x / 67.98x |
| G1 / neutral | 1.26x / 3.67x / 20.26x / 34.00x | 0.84x / 1.74x / 23.97x / 57.74x | 0.94x / 1.88x / 25.41x / 63.18x | 0.82x / 1.75x / 24.00x / 57.63x | 0.92x / 1.88x / 25.17x / 63.23x |
| Go2 / neutral | 1.17x / 4.49x / 19.53x / 49.65x | 0.82x / 1.87x / 24.94x / 63.59x | 0.91x / 1.94x / 25.53x / 67.27x | 0.78x / 1.90x / 25.04x / 63.96x | 0.86x / 2.01x / 26.25x / 69.56x |
| Go2 / standing | 1.14x / 4.28x / 19.87x / 50.78x | 0.84x / 1.81x / 24.14x / 61.66x | 0.92x / 1.88x / 24.19x / 65.57x | 0.80x / 1.82x / 24.06x / 61.90x | 0.88x / 1.90x / 24.90x / 65.93x |
| Go2 / crouched | 1.16x / 4.29x / 19.44x / 50.40x | 0.84x / 1.82x / 24.56x / 62.62x | 0.92x / 1.93x / 25.60x / 67.60x | 0.81x / 1.86x / 24.90x / 63.85x | 0.87x / 1.93x / 25.42x / 67.25x |
| Panda / neutral | 1.09x / 4.48x / 20.65x / 48.27x | 0.80x / 2.12x / 26.25x / 72.34x | 0.97x / 2.28x / 27.69x / 79.70x | 0.79x / 2.11x / 26.06x / 72.08x | 0.94x / 2.29x / 27.88x / 80.55x |
| Talos / neutral | 1.29x / 2.60x / 20.99x / 34.96x | 0.84x / 1.64x / 24.33x / 48.24x | 0.99x / 1.77x / 25.66x / 53.31x | 0.83x / 1.65x / 24.37x / 48.56x | 0.97x / 1.78x / 25.92x / 53.46x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.72x - 2.08x | 2.06x - 2.39x | 19.76x - 21.54x | 41.49x - 66.97x |
| ABA | 1.38x - 1.50x | 1.99x - 2.08x | 18.76x - 20.93x | 25.38x - 27.56x |
| CRBA | 0.60x - 0.93x | 1.23x - 1.66x | 14.09x - 19.00x | 18.07x - 25.25x |
| Forward kinematics | 0.92x - 1.17x | 2.11x - 2.52x | 19.48x - 24.36x | 60.69x - 73.89x |
| Frame poses | 1.15x - 1.61x | 2.15x - 3.31x | 13.81x - 20.59x | 22.00x - 52.69x |
| FK + frames | 0.88x - 1.07x | 2.09x - 2.53x | 18.20x - 22.59x | 49.96x - 56.41x |
| Body velocity | 0.95x - 1.18x | 2.01x - 2.43x | 19.37x - 22.61x | 49.17x - 57.97x |
| Target frame velocity | 0.93x - 0.98x | 4.55x - 4.99x | 18.02x - 19.00x | 22.34x - 24.04x |
| Body acceleration | 1.24x - 1.46x | 2.13x - 2.45x | 21.88x - 22.73x | 43.37x - 54.75x |
| Target frame acceleration | 0.94x - 0.97x | 4.64x - 4.87x | 18.06x - 18.69x | 22.40x - 23.39x |
| Jacobian tree (cached) | 1.09x - 1.29x | 2.60x - 4.66x | 19.44x - 23.71x | 34.00x - 50.78x |
| Body Jacobian, local (with FK) | 0.80x - 0.84x | 1.64x - 2.12x | 23.97x - 26.25x | 48.24x - 72.34x |
| Body Jacobian, world (with FK) | 0.91x - 0.99x | 1.77x - 2.28x | 24.19x - 27.69x | 53.31x - 79.70x |
| Frame Jacobian, local (with FK) | 0.78x - 0.83x | 1.65x - 2.11x | 24.00x - 26.06x | 48.56x - 72.08x |
| Frame Jacobian, world (with FK) | 0.86x - 0.97x | 1.78x - 2.29x | 24.90x - 27.88x | 53.46x - 80.55x |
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

- Two implementation changes landed since the previous snapshot (`8a9eee2`).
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
  2.0-2.4x for RNEA, 2.0-2.1x for ABA, 2.1-2.5x for forward kinematics and
  2.1-3.2x for frame poses, and by 1.7-2.3x for target Jacobians when both
  include the support-path FK. Well under the four lanes of a double pack is
  expected, because these kernels are memory-heavy. Two rows exceed the lane
  count: the cached Jacobian tree (2.7-4.8x) and the roughly 10 ns
  target-frame velocity and acceleration queries (4.5-4.9x). They do so
  little work per robot that the scalar call is dominated by fixed per-call
  cost, so those ratios are not a throughput statement.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing is 13-28x lower per robot than one scalar CPU robot in
  double precision (RNEA 19-21x, ABA 18-20x) and 21-82x lower in single precision,
  at 4096 robots. The gain from single precision is far from uniform (see "What
  single precision buys on the GPU"): 2.5-3.3x for forward kinematics and 2.1-3.3x
  for RNEA, about 1.35-1.40x for ABA, and about 1.2x for the target-frame queries.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Scalar forward kinematics, which was the weakest comparison in the previous
  snapshot (0.60-0.99x), is now near or above parity with Pinocchio
  (0.91-1.15x): Talos and G1 are faster, Go2 and Panda are within 5%, and the
  7-DoF arm (still the noisiest FK cell) is at 0.91x. Articulus is faster than
  the scalar Pinocchio reference for dynamics (RNEA 1.7-2.1x, ABA 1.4-1.5x)
  and body acceleration (1.2-1.5x), body velocity is now slightly faster
  (1.0-1.2x, up from about even), target-frame queries remain at parity
  (0.93-1.00x), and target Jacobians computed from q are close to parity
  (0.76-0.99x, up from 0.70-0.92x). CRBA is the one dynamics algorithm where
  Pinocchio still wins (0.60-0.93x, worst on the deepest trees Panda/Talos,
  best on the shallow Go2/A1 pair); see
  [docs/crba_performance_investigation.md](crba_performance_investigation.md)
  for why CRBA behaves differently from RNEA/ABA here and what was done about
  it. Frame poses moved the other way, spanning
  0.73-1.17x against 1.14-1.62x previously, even though no code on that path
  changed; frame-pose cells are small in absolute magnitude and were already
  among the noisier comparisons, and this snapshot's CUDA-adjacent variability
  note above (busier machine) plausibly extends to this host comparison too,
  so treat the frame-pose range as unreliable rather than as a regression. The topology caveat above
  matters for all of these comparisons, and a fair optimization comparison should
  also run both implementations with the same fixed-joint policy and, ideally, with a
  controlled frequency governor. Pinocchio has no batched rows: it is a single-robot
  scalar reference (Eigen may still vectorize inside one robot, which is not the
  same thing as packing robots across lanes).
- The SIMD run in this report is intentionally single-threaded at 32 robots, its
  intended operating point; "SIMD batch-size scaling (single core)" above shows the
  cost of moving away from it. A threaded-SIMD study should still vary robot count,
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

`run_benchmarks.sh` writes `bench-results/rep<K>/{rnea,aba,kin,cuda}.txt` plus a
`meta.txt` with the git revision, CPU, GPU, compiler, the exact arguments and the
load average before each repetition. It pins each process with `taskset` (choose the
cores with `--cores 'A B C D'`, one per process) and refuses nothing about the
machine's state, so check `meta.txt`: an idle machine, a fixed frequency governor and
stable GPU clocks matter far more than the number of repetitions.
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
