# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-21
- Articulus revision: `8a9eee2`
- Build directory: an out-of-tree `Release` build (CUDA, benchmarks, and Pinocchio
  enabled)
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.59
- CUDA launch policy: automatic batch-aware block-size selection

The GPU was idle apart from the benchmark process at the time of the CUDA
runs. GPU clocks reported immediately before the first repetition were 210 MHz core and
405 MHz memory (an idle power state); these are included for provenance but
should not be treated as a performance target because clock state can change
during a run.

The machine was idle apart from the benchmark processes themselves (load average
0.09 before the first repetition; `meta.txt` of the run records the load before every
repetition). Each repetition ran four benchmark processes at once, so the absolute host
values are those of a lightly loaded machine rather than of a single process on an
otherwise empty one; the comparisons inside one process (Articulus versus Pinocchio,
scalar versus SIMD) are unaffected.

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos. The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose.

Everything in this report is produced by two scripts (see "Reproducing" at the end):

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

One repetition runs the RNEA, ABA and kinematics host benchmarks
(`--robots 32 --threads 1 --warmup 2000 --iterations 10000`) and the CUDA
benchmark (`--robots 4096 --warmup 100 --iterations 300 --precision both`, so float
and double), all with `--model all --pose all --merge-fixed on`. The four processes of
a repetition run at the same time, each pinned to its own physical core with
`taskset`. That keeps a full repetition short, and every comparison inside one
process is unaffected, but shared cache and frequency effects mean the absolute host
values are not those of an otherwise idle single-process run
(`run_benchmarks.sh --sequential` measures them one at a time).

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
| CPU | compute | 144 | 3.7% | 11.7% | 50.6% |
| CPU | end-to-end | 128 | 3.9% | 9.3% | 22.3% |
| CPU-loop | compute | 16 | 1.2% | 2.0% | 2.1% |
| SIMD | compute | 144 | 2.7% | 7.6% | 21.9% |
| SIMD | end-to-end | 128 | 3.3% | 14.5% | 18.0% |
| Pinocchio | compute | 120 | 2.5% | 6.5% | 38.0% |
| CUDA-f64 | compute | 144 | 1.0% | 1.6% | 5.0% |
| CUDA-f64 | end-to-end | 128 | 0.8% | 1.4% | 3.0% |
| CUDA-f32 | compute | 144 | 1.2% | 2.9% | 9.2% |
| CUDA-f32 | end-to-end | 128 | 1.2% | 2.3% | 3.9% |

Noisiest cells (compute and end-to-end):

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Arm / neutral, CPU FrameAccAll (compute) | 11.13 | 10.54 | 16.17 | 51% |
| Arm / neutral, CPU FK (compute) | 251.64 | 198.02 | 311.95 | 45% |
| Go2 / crouched, Pinocchio FrameVelTarget (compute) | 10.45 | 10.43 | 14.40 | 38% |
| G1 / neutral, CPU FrameVelTarget (compute) | 10.69 | 10.69 | 14.56 | 36% |
| Arm / neutral, CPU BodyAcc (end-to-end) | 376.00 | 367.62 | 451.62 | 22% |
| Go2 / neutral, SIMD FrameVelTarget (compute) | 2.59 | 2.34 | 2.90 | 22% |
| Panda / neutral, SIMD FrameVelTarget (compute) | 2.41 | 2.24 | 2.71 | 19% |
| Arm / neutral, CPU BodyAcc (compute) | 363.74 | 354.38 | 424.74 | 19% |
| Arm / neutral, CPU JacobianTree (end-to-end) | 257.94 | 245.48 | 293.41 | 19% |
| Panda / neutral, SIMD FK+Frames (end-to-end) | 491.74 | 407.68 | 496.38 | 18% |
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
| Arm / neutral | 503.34 / 418.24 | 383.29 | 194.50 / 197.91 | 703.49 |
| A1 / neutral | 741.24 / 698.44 | 657.56 | 325.39 / 329.11 | 1232.86 |
| G1 / neutral | 1366.53 / 1298.56 | 1243.31 | 632.24 / 648.49 | 2390.14 |
| Go2 / neutral | 739.63 / 717.78 | 664.47 | 322.83 / 329.38 | 1198.38 |
| Go2 / standing | 742.48 / 690.90 | 654.44 | 326.67 / 336.88 | 1224.04 |
| Go2 / crouched | 731.62 / 703.45 | 659.57 | 324.42 / 335.61 | 1230.48 |
| Panda / neutral | 535.46 / 503.94 | 476.69 | 230.79 / 237.44 | 907.87 |
| Talos / neutral | 2555.60 / 2429.34 | 2281.80 | 1259.79 / 1328.15 | 4674.42 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1132.64 / 1111.99 | 1095.11 | 563.77 / 567.94 | 1531.84 |
| A1 / neutral | 1852.63 / 1857.72 | 1858.28 | 967.86 / 968.07 | 2511.88 |
| G1 / neutral | 3509.74 / 3555.39 | 3543.58 | 1873.01 / 1889.39 | 5111.02 |
| Go2 / neutral | 1870.80 / 1871.28 | 1869.54 | 966.16 / 964.29 | 2439.09 |
| Go2 / standing | 1834.58 / 1852.51 | 1816.62 | 960.26 / 971.74 | 2431.63 |
| Go2 / crouched | 1817.72 / 1824.20 | 1835.95 | 963.80 / 969.09 | 2452.07 |
| Panda / neutral | 1375.81 / 1378.83 | 1369.96 | 712.40 / 717.86 | 1971.35 |
| Talos / neutral | 6740.63 / 6808.34 | 6695.59 | 3661.89 / 3733.49 | 10045.21 |
<!-- bench:end aba -->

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
| Arm / neutral | 280.31 / 111.20 | 160.55 / 39.97 | 12.03 / 3.42 | 3.67 / 1.43 |
| A1 / neutral | 157.04 / 59.58 | 84.16 / 30.38 | 6.33 / 2.08 | 2.21 / 1.09 |
| G1 / neutral | 272.61 / 100.63 | 183.39 / 83.21 | 11.64 / 4.91 | 3.98 / 1.65 |
| Go2 / neutral | 155.22 / 59.47 | 85.26 / 30.28 | 6.37 / 2.08 | 2.21 / 1.09 |
| Go2 / standing | 150.54 / 59.58 | 84.92 / 30.34 | 6.37 / 2.08 | 2.21 / 1.09 |
| Go2 / crouched | 153.03 / 59.45 | 84.24 / 30.08 | 6.36 / 2.08 | 2.21 / 1.09 |
| Panda / neutral | 341.07 / 124.03 | 168.22 / 46.40 | 13.43 / 3.93 | 4.26 / 1.65 |
| Talos / neutral | 494.23 / 174.46 | 344.64 / 157.83 | 20.81 / 8.52 | 9.25 / 3.74 |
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
| Arm / neutral | 251.64 / 204.61 | 111.30 / 179.01 | 150.04 | 11.15 / 220.93 | 3.65 / 127.74 | 18.08 | 219.97 / 213.91 | 113.72 / 188.66 | 167.53 |
| A1 / neutral | 387.31 / 390.51 | 178.37 / 290.32 | 309.73 | 295.41 / 725.49 | 109.95 / 665.51 | 335.77 | 681.86 / 722.72 | 294.54 / 770.03 | 656.77 |
| G1 / neutral | 677.10 / 707.28 | 338.85 / 561.14 | 587.98 | 580.87 / 1394.04 | 249.07 / 1363.05 | 757.78 | 1261.54 / 1404.70 | 618.93 / 1557.68 | 1375.17 |
| Go2 / neutral | 383.41 / 389.08 | 175.66 / 291.89 | 317.55 | 436.97 / 902.88 | 170.60 / 918.01 | 539.65 | 817.19 / 906.76 | 363.92 / 1027.41 | 852.55 |
| Go2 / standing | 376.40 / 385.66 | 177.89 / 287.93 | 296.90 | 445.03 / 890.94 | 171.40 / 921.75 | 531.19 | 820.85 / 890.81 | 365.86 / 1025.16 | 830.54 |
| Go2 / crouched | 385.02 / 391.57 | 176.33 / 285.13 | 306.39 | 438.28 / 902.94 | 170.06 / 918.98 | 544.84 | 822.56 / 905.89 | 368.08 / 1027.99 | 848.86 |
| Panda / neutral | 240.46 / 242.49 | 116.79 / 202.63 | 206.60 | 185.14 / 456.30 | 57.60 / 411.17 | 240.01 | 419.15 / 449.92 | 181.19 / 491.74 | 443.39 |
| Talos / neutral | 1283.69 / 1345.89 | 643.24 / 1077.95 | 1265.71 | 910.97 / 2365.16 | 430.21 / 2264.41 | 1274.41 | 2210.07 / 2466.03 | 1117.36 / 2629.38 | 2603.21 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 263.33 / 276.22 | 141.65 / 174.05 | 252.43 | 10.47 / 290.08 | 2.32 / 157.98 | 10.94 / 278.13 | 2.37 / 159.84 | 10.65 | 363.74 / 376.00 | 172.73 / 206.32 | 426.22 | 11.13 / 380.64 | 2.30 / 188.74 | 10.91 / 368.13 | 2.37 / 186.66 | 10.65 |
| A1 / neutral | 498.47 / 506.96 | 233.58 / 283.55 | 416.56 | 183.51 / 793.13 | 87.89 / 465.07 | 10.65 / 512.32 | 2.34 / 255.50 | 10.65 | 632.60 / 634.71 | 276.52 / 333.30 | 691.91 | 182.26 / 914.69 | 84.33 / 515.02 | 10.71 / 649.46 | 2.32 / 297.77 | 10.67 |
| G1 / neutral | 878.03 / 898.23 | 444.82 / 556.07 | 860.44 | 364.05 / 1463.57 | 184.92 / 942.69 | 10.69 / 893.32 | 2.39 / 488.43 | 10.66 | 1133.05 / 1155.43 | 537.88 / 650.90 | 1396.93 | 361.53 / 1721.36 | 184.76 / 1048.42 | 10.69 / 1148.05 | 2.33 / 572.96 | 10.66 |
| Go2 / neutral | 487.87 / 499.94 | 229.04 / 294.53 | 425.07 | 275.12 / 904.36 | 139.60 / 591.76 | 10.69 / 502.99 | 2.59 / 253.86 | 10.66 | 627.30 / 630.49 | 276.27 / 332.19 | 697.70 | 273.84 / 1038.11 | 137.28 / 642.81 | 10.69 / 640.61 | 2.36 / 298.50 | 10.65 |
| Go2 / standing | 482.54 / 494.22 | 229.15 / 285.86 | 406.05 | 273.83 / 901.53 | 137.97 / 593.13 | 10.75 / 501.99 | 2.39 / 255.15 | 10.65 | 617.40 / 626.22 | 276.92 / 334.83 | 695.32 | 273.55 / 1039.36 | 137.63 / 642.94 | 10.80 / 627.76 | 2.32 / 297.28 | 10.64 |
| Go2 / crouched | 493.79 / 505.28 | 229.61 / 284.98 | 412.23 | 276.65 / 919.69 | 138.81 / 590.97 | 10.75 / 510.20 | 2.36 / 256.02 | 10.45 | 625.09 / 636.68 | 277.11 / 326.48 | 695.59 | 275.47 / 1058.42 | 137.44 / 637.31 | 10.80 / 638.55 | 2.28 / 296.26 | 10.43 |
| Panda / neutral | 322.97 / 332.25 | 156.72 / 199.49 | 313.08 | 117.69 / 502.47 | 52.75 / 307.69 | 10.50 / 333.62 | 2.41 / 177.28 | 10.44 | 436.54 / 440.11 | 192.59 / 240.82 | 529.55 | 118.52 / 623.92 | 50.13 / 343.36 | 10.49 / 442.85 | 2.33 / 210.55 | 10.43 |
| Talos / neutral | 1659.00 / 1705.80 | 866.03 / 1081.97 | 1727.36 | 570.85 / 2634.77 | 302.45 / 1668.45 | 10.58 / 1689.46 | 2.32 / 950.61 | 10.45 | 2069.00 / 2112.09 | 1056.36 / 1259.74 | 2745.42 | 564.85 / 3026.20 | 300.95 / 1856.05 | 10.52 / 2080.35 | 2.32 / 1128.30 | 10.45 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 56.29 / 257.94 | 11.73 / 125.70 | 190.04 / 63.64 | 280.31 / 290.84 | 160.55 / 173.88 | 216.60 | 309.32 / 321.34 | 164.55 / 177.95 | 267.09 | 286.90 / 290.52 | 163.40 / 174.21 | 215.89 | 319.02 / 317.83 | 166.63 / 178.88 | 269.37 |
| A1 / neutral | 96.03 / 480.52 | 21.56 / 208.80 | 345.67 / 107.04 | 157.04 / 162.05 | 84.16 / 111.02 | 115.90 | 175.40 / 179.18 | 86.38 / 113.66 | 142.27 | 166.64 / 168.28 | 88.25 / 112.60 | 117.49 | 177.85 / 180.86 | 88.34 / 115.57 | 139.10 |
| G1 / neutral | 163.67 / 850.82 | 46.44 / 424.00 | 682.05 / 206.65 | 272.61 / 283.34 | 183.39 / 220.32 | 203.67 | 301.80 / 306.00 | 187.18 / 224.24 | 255.56 | 279.14 / 285.07 | 188.36 / 222.96 | 202.92 | 305.18 / 310.42 | 191.03 / 229.27 | 256.22 |
| Go2 / neutral | 95.10 / 474.91 | 20.61 / 207.85 | 350.59 / 106.89 | 155.22 / 159.81 | 85.26 / 111.44 | 116.99 | 172.31 / 174.55 | 87.30 / 113.27 | 137.63 | 161.76 / 165.32 | 88.75 / 112.69 | 116.87 | 178.12 / 178.49 | 89.13 / 114.59 | 137.62 |
| Go2 / standing | 94.97 / 470.50 | 21.58 / 211.03 | 339.48 / 105.56 | 150.54 / 157.14 | 84.92 / 112.11 | 114.67 | 167.21 / 170.86 | 86.24 / 113.84 | 134.51 | 159.77 / 168.44 | 88.69 / 114.16 | 113.86 | 174.47 / 178.30 | 89.38 / 116.49 | 134.77 |
| Go2 / crouched | 94.91 / 477.43 | 21.38 / 205.98 | 340.94 / 103.58 | 153.03 / 158.33 | 84.24 / 110.50 | 113.90 | 168.87 / 172.71 | 86.51 / 112.29 | 134.57 | 162.43 / 169.19 | 87.64 / 112.80 | 113.91 | 175.92 / 180.97 | 88.63 / 114.65 | 134.84 |
| Panda / neutral | 70.76 / 309.34 | 16.05 / 142.37 | 235.75 / 75.86 | 341.07 / 346.75 | 168.22 / 191.73 | 239.09 | 382.57 / 380.83 | 173.40 / 197.36 | 328.74 | 347.98 / 346.47 | 171.20 / 196.63 | 245.04 | 376.50 / 378.62 | 176.12 / 201.19 | 324.77 |
| Talos / neutral | 310.36 / 1602.47 | 116.85 / 846.33 | 1348.73 / 392.28 | 494.23 / 503.91 | 344.64 / 426.75 | 381.48 | 542.34 / 551.33 | 349.27 / 431.90 | 498.07 | 500.63 / 506.69 | 348.17 / 436.54 | 384.27 | 559.60 / 552.24 | 351.67 / 436.25 | 496.38 |
<!-- bench:end host-jacobians -->

## CUDA results (double precision)

CUDA values use 4096 robots. Every CUDA cell is `compute / end-to-end` in
nanoseconds per robot. End-to-end values include batch transfers and are
therefore not expected to track compute-only values when the algorithm is
small or the model has many output quantities.

### Dynamics

<!-- bench:begin cuda-f64-dynamics -->
| Model / pose | RNEA | ABA |
|---|---:|---:|
| Arm / neutral | 19.27 / 69.22 | 57.76 / 118.50 |
| A1 / neutral | 33.54 / 113.86 | 96.36 / 196.74 |
| G1 / neutral | 62.77 / 213.35 | 179.42 / 364.65 |
| Go2 / neutral | 33.55 / 114.05 | 96.36 / 196.26 |
| Go2 / standing | 33.54 / 113.96 | 96.33 / 196.67 |
| Go2 / crouched | 33.54 / 113.98 | 96.33 / 196.54 |
| Panda / neutral | 24.62 / 87.59 | 72.14 / 148.72 |
| Talos / neutral | 118.19 / 383.22 | 340.32 / 673.48 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 9.20 / 183.02 | 0.89 / 68.63 | 10.14 / 205.93 |
| A1 / neutral | 14.48 / 281.08 | 14.77 / 695.27 | 29.35 / 902.82 |
| G1 / neutral | 26.28 / 508.81 | 30.06 / 1367.39 | 56.33 / 1739.35 |
| Go2 / neutral | 14.50 / 282.85 | 23.34 / 1020.58 | 38.01 / 1230.28 |
| Go2 / standing | 14.49 / 282.87 | 23.37 / 1020.59 | 38.01 / 1230.39 |
| Go2 / crouched | 14.53 / 283.30 | 23.37 / 1019.58 | 37.97 / 1229.57 |
| Panda / neutral | 10.93 / 219.45 | 10.08 / 467.84 | 21.00 / 630.12 |
| Talos / neutral | 48.93 / 932.64 | 46.63 / 2224.93 | 95.61 / 2913.40 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 13.62 / 125.27 | 0.61 / 63.12 | 0.61 / 61.84 | 15.63 / 127.45 | 0.61 / 65.24 | 0.61 / 63.88 |
| A1 / neutral | 21.95 / 191.62 | 8.51 / 472.15 | 0.60 / 92.58 | 26.65 / 197.08 | 8.48 / 471.33 | 0.60 / 97.23 |
| G1 / neutral | 39.69 / 339.23 | 16.21 / 959.25 | 0.61 / 159.88 | 48.45 / 348.37 | 16.20 / 957.22 | 0.61 / 168.30 |
| Go2 / neutral | 21.95 / 193.66 | 12.29 / 700.20 | 0.61 / 92.95 | 26.67 / 197.80 | 12.23 / 699.82 | 0.61 / 97.32 |
| Go2 / standing | 21.95 / 193.86 | 12.25 / 702.04 | 0.61 / 93.11 | 26.67 / 197.91 | 12.24 / 702.62 | 0.61 / 97.37 |
| Go2 / crouched | 21.93 / 194.44 | 12.24 / 701.94 | 0.61 / 92.84 | 26.70 / 198.47 | 12.23 / 701.63 | 0.61 / 97.32 |
| Panda / neutral | 16.67 / 156.14 | 5.90 / 321.25 | 0.61 / 74.49 | 19.96 / 158.54 | 5.91 / 320.25 | 0.61 / 76.71 |
| Talos / neutral | 73.95 / 636.22 | 26.22 / 1565.71 | 0.61 / 283.17 | 91.19 / 642.65 | 26.21 / 1565.62 | 0.61 / 299.95 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.46 / 116.32 | 12.03 / 113.38 | 12.58 / 114.26 | 12.29 / 113.88 | 12.83 / 114.43 |
| A1 / neutral | 4.90 / 182.55 | 6.33 / 167.88 | 6.56 / 168.57 | 6.57 / 168.93 | 6.81 / 170.00 |
| G1 / neutral | 8.37 / 332.44 | 11.64 / 305.53 | 12.09 / 305.70 | 11.87 / 305.96 | 12.32 / 305.56 |
| Go2 / neutral | 4.86 / 184.20 | 6.37 / 168.74 | 6.62 / 170.24 | 6.63 / 169.91 | 6.85 / 170.41 |
| Go2 / standing | 4.88 / 184.65 | 6.37 / 168.27 | 6.61 / 170.12 | 6.62 / 170.38 | 6.87 / 170.20 |
| Go2 / crouched | 4.86 / 184.07 | 6.36 / 168.46 | 6.61 / 169.79 | 6.61 / 169.98 | 6.85 / 169.93 |
| Panda / neutral | 3.57 / 143.55 | 13.43 / 139.17 | 14.06 / 140.40 | 13.69 / 139.76 | 14.30 / 140.25 |
| Talos / neutral | 15.32 / 611.24 | 20.81 / 560.94 | 21.67 / 561.44 | 21.07 / 561.64 | 21.90 / 561.22 |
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
| Model / pose | RNEA | ABA |
|---|---:|---:|
| Arm / neutral | 5.86 / 34.16 | 45.16 / 79.13 |
| A1 / neutral | 11.96 / 54.39 | 78.07 / 130.80 |
| G1 / neutral | 27.84 / 105.79 | 153.77 / 250.10 |
| Go2 / neutral | 12.11 / 54.58 | 78.13 / 131.21 |
| Go2 / standing | 12.11 / 54.46 | 78.14 / 131.27 |
| Go2 / crouched | 12.11 / 54.56 | 78.16 / 131.13 |
| Panda / neutral | 8.67 / 41.76 | 58.76 / 99.53 |
| Talos / neutral | 54.88 / 197.92 | 287.23 / 464.58 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.56 / 92.65 | 0.53 / 35.31 | 3.08 / 104.78 |
| A1 / neutral | 4.42 / 142.50 | 6.08 / 347.25 | 11.35 / 454.75 |
| G1 / neutral | 9.36 / 255.88 | 11.40 / 689.86 | 21.03 / 878.55 |
| Go2 / neutral | 4.44 / 143.55 | 8.51 / 510.39 | 13.95 / 619.34 |
| Go2 / standing | 4.44 / 143.51 | 8.50 / 510.09 | 13.98 / 619.79 |
| Go2 / crouched | 4.46 / 143.57 | 8.50 / 510.88 | 13.97 / 618.92 |
| Panda / neutral | 3.17 / 118.53 | 4.22 / 241.91 | 8.08 / 332.85 |
| Talos / neutral | 18.19 / 468.82 | 18.76 / 1114.67 | 36.97 / 1462.51 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 4.11 / 71.33 | 0.49 / 32.01 | 0.48 / 31.61 | 5.90 / 72.90 | 0.49 / 34.27 | 0.48 / 33.54 |
| A1 / neutral | 7.83 / 105.88 | 3.03 / 241.50 | 0.48 / 45.61 | 10.70 / 108.45 | 3.06 / 241.47 | 0.48 / 48.67 |
| G1 / neutral | 15.63 / 181.27 | 7.68 / 475.06 | 0.48 / 79.05 | 22.78 / 188.05 | 7.69 / 474.17 | 0.48 / 86.06 |
| Go2 / neutral | 7.99 / 107.54 | 5.80 / 353.16 | 0.49 / 45.46 | 10.75 / 109.54 | 5.81 / 353.61 | 0.50 / 48.92 |
| Go2 / standing | 7.96 / 107.90 | 5.80 / 353.63 | 0.49 / 45.41 | 10.73 / 109.82 | 5.82 / 354.20 | 0.49 / 49.02 |
| Go2 / crouched | 7.98 / 107.89 | 5.78 / 354.54 | 0.49 / 45.40 | 10.74 / 109.39 | 5.82 / 353.17 | 0.49 / 48.87 |
| Panda / neutral | 5.59 / 88.76 | 1.94 / 164.44 | 0.49 / 36.62 | 7.85 / 90.61 | 1.94 / 164.90 | 0.49 / 39.12 |
| Talos / neutral | 29.78 / 326.58 | 12.40 / 785.09 | 0.48 / 139.47 | 43.76 / 333.58 | 12.39 / 786.39 | 0.48 / 154.18 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.30 / 64.74 | 3.67 / 62.05 | 3.68 / 61.95 | 3.74 / 62.30 | 3.75 / 62.07 |
| A1 / neutral | 1.88 / 100.45 | 2.21 / 94.55 | 2.21 / 94.85 | 2.27 / 95.06 | 2.28 / 95.21 |
| G1 / neutral | 5.07 / 175.29 | 3.98 / 162.56 | 4.00 / 162.69 | 4.07 / 162.53 | 4.10 / 162.74 |
| Go2 / neutral | 1.88 / 101.56 | 2.21 / 95.32 | 2.21 / 95.44 | 2.28 / 95.74 | 2.29 / 95.79 |
| Go2 / standing | 1.88 / 101.68 | 2.21 / 94.92 | 2.21 / 95.56 | 2.28 / 95.74 | 2.28 / 95.40 |
| Go2 / crouched | 1.88 / 100.79 | 2.21 / 95.36 | 2.21 / 95.01 | 2.28 / 95.59 | 2.28 / 95.57 |
| Panda / neutral | 1.53 / 81.38 | 4.26 / 78.32 | 4.27 / 78.81 | 4.33 / 79.22 | 4.34 / 79.02 |
| Talos / neutral | 9.10 / 314.88 | 9.25 / 294.18 | 9.28 / 294.21 | 9.42 / 293.95 | 9.45 / 293.67 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.15x - 3.29x | 1.94x - 2.10x |
| ABA | 1.17x - 1.28x | 1.45x - 1.50x |
| Forward kinematics | 2.69x - 3.59x | 1.85x - 1.99x |
| Frame poses | 1.68x - 2.75x | 1.93x - 2.00x |
| Body velocity | 2.48x - 3.31x | 1.76x - 1.95x |
| Body acceleration | 2.08x - 2.65x | 1.75x - 1.93x |
| Target frame velocity | 1.24x - 1.27x | 1.96x - 2.05x |
| Jacobian tree | 1.65x - 2.61x | 1.76x - 1.94x |
| Body Jacobian, local (with FK) | 2.25x - 3.28x | 1.77x - 1.91x |
| Frame Jacobian, local (with FK) | 2.24x - 3.29x | 1.76x - 1.91x |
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
| Model / pose | RNEA P / S / C64 / C32 | ABA P / S / C64 / C32 |
|---|---:|---:|
| Arm / neutral | 1.40x / 2.59x / 26.12x / 85.89x | 1.35x / 2.01x / 19.61x / 25.08x |
| A1 / neutral | 1.66x / 2.28x / 22.10x / 61.98x | 1.36x / 1.91x / 19.23x / 23.73x |
| G1 / neutral | 1.75x / 2.16x / 21.77x / 49.09x | 1.46x / 1.87x / 19.56x / 22.82x |
| Go2 / neutral | 1.62x / 2.29x / 22.05x / 61.08x | 1.30x / 1.94x / 19.41x / 23.94x |
| Go2 / standing | 1.65x / 2.27x / 22.14x / 61.31x | 1.33x / 1.91x / 19.04x / 23.48x |
| Go2 / crouched | 1.68x / 2.26x / 21.81x / 60.41x | 1.35x / 1.89x / 18.87x / 23.26x |
| Panda / neutral | 1.70x / 2.32x / 21.75x / 61.76x | 1.43x / 1.93x / 19.07x / 23.41x |
| Talos / neutral | 1.83x / 2.03x / 21.62x / 46.57x | 1.49x / 1.84x / 19.81x / 23.47x |
<!-- bench:end speedup-dynamics -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 0.60x / 2.26x / 27.35x / 98.30x | 1.62x / 3.05x / 12.53x / 21.04x | 0.76x / 1.93x / 21.69x / 71.42x |
| A1 / neutral | 0.80x / 2.17x / 26.75x / 87.63x | 1.14x / 2.69x / 20.00x / 48.59x | 0.96x / 2.31x / 23.23x / 60.08x |
| G1 / neutral | 0.87x / 2.00x / 25.76x / 72.34x | 1.30x / 2.33x / 19.32x / 50.95x | 1.09x / 2.04x / 22.40x / 59.99x |
| Go2 / neutral | 0.83x / 2.18x / 26.44x / 86.35x | 1.23x / 2.56x / 18.72x / 51.35x | 1.04x / 2.25x / 21.50x / 58.58x |
| Go2 / standing | 0.79x / 2.12x / 25.98x / 84.77x | 1.19x / 2.60x / 19.04x / 52.36x | 1.01x / 2.24x / 21.60x / 58.72x |
| Go2 / crouched | 0.80x / 2.18x / 26.50x / 86.33x | 1.24x / 2.58x / 18.75x / 51.56x | 1.03x / 2.23x / 21.66x / 58.88x |
| Panda / neutral | 0.86x / 2.06x / 22.00x / 75.85x | 1.30x / 3.21x / 18.37x / 43.87x | 1.06x / 2.31x / 19.96x / 51.88x |
| Talos / neutral | 0.99x / 2.00x / 26.24x / 70.57x | 1.40x / 2.12x / 19.54x / 48.56x | 1.18x / 1.98x / 23.12x / 59.78x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 0.96x / 1.86x / 19.33x / 64.07x | 4.51x / 17.16x / 21.37x | 0.97x / 4.62x / 17.93x / 22.79x | 1.17x / 2.11x / 23.27x / 61.65x | 4.84x / 18.25x / 22.71x | 0.98x / 4.60x / 17.89x / 22.73x |
| A1 / neutral | 0.84x / 2.13x / 22.71x / 63.66x | 2.09x / 21.56x / 60.56x | 1.00x / 4.55x / 17.75x / 22.19x | 1.09x / 2.29x / 23.74x / 59.12x | 2.16x / 21.49x / 59.56x | 1.00x / 4.62x / 17.85x / 22.31x |
| G1 / neutral | 0.98x / 1.97x / 22.12x / 56.18x | 1.97x / 22.46x / 47.40x | 1.00x / 4.47x / 17.52x / 22.27x | 1.23x / 2.11x / 23.39x / 49.74x | 1.96x / 22.32x / 47.01x | 1.00x / 4.59x / 17.52x / 22.27x |
| Go2 / neutral | 0.87x / 2.13x / 22.23x / 61.06x | 1.97x / 22.39x / 47.43x | 1.00x / 4.13x / 17.52x / 21.82x | 1.11x / 2.27x / 23.52x / 58.35x | 1.99x / 22.39x / 47.13x | 1.00x / 4.53x / 17.52x / 21.38x |
| Go2 / standing | 0.84x / 2.11x / 21.98x / 60.62x | 1.98x / 22.35x / 47.21x | 0.99x / 4.50x / 17.62x / 21.94x | 1.13x / 2.23x / 23.15x / 57.54x | 1.99x / 22.35x / 47.00x | 0.99x / 4.66x / 17.70x / 22.04x |
| Go2 / crouched | 0.83x / 2.15x / 22.52x / 61.88x | 1.99x / 22.60x / 47.86x | 0.97x / 4.56x / 17.62x / 21.94x | 1.11x / 2.26x / 23.41x / 58.20x | 2.00x / 22.52x / 47.33x | 0.97x / 4.74x / 17.70x / 22.04x |
| Panda / neutral | 0.97x / 2.06x / 19.37x / 57.78x | 2.23x / 19.95x / 60.66x | 0.99x / 4.36x / 17.21x / 21.43x | 1.21x / 2.27x / 21.87x / 55.61x | 2.36x / 20.05x / 61.09x | 0.99x / 4.50x / 17.20x / 21.41x |
| Talos / neutral | 1.04x / 1.92x / 22.43x / 55.71x | 1.89x / 21.77x / 46.04x | 0.99x / 4.56x / 17.34x / 22.04x | 1.33x / 1.96x / 22.69x / 47.28x | 1.88x / 21.55x / 45.59x | 0.99x / 4.53x / 17.25x / 21.92x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.13x / 4.80x / 22.88x / 43.30x | 0.77x / 1.75x / 23.30x / 76.38x | 0.86x / 1.88x / 24.59x / 84.05x | 0.75x / 1.76x / 23.34x / 76.71x | 0.84x / 1.91x / 24.87x / 85.07x |
| A1 / neutral | 1.11x / 4.45x / 19.60x / 51.08x | 0.74x / 1.87x / 24.81x / 71.06x | 0.81x / 2.03x / 26.74x / 79.37x | 0.71x / 1.89x / 25.36x / 73.41x | 0.78x / 2.01x / 26.12x / 78.00x |
| G1 / neutral | 1.26x / 3.52x / 19.55x / 32.28x | 0.75x / 1.49x / 23.42x / 68.49x | 0.85x / 1.61x / 24.96x / 75.45x | 0.73x / 1.48x / 23.52x / 68.58x | 0.84x / 1.60x / 24.77x / 74.43x |
| Go2 / neutral | 1.12x / 4.61x / 19.57x / 50.59x | 0.75x / 1.82x / 24.37x / 70.24x | 0.80x / 1.97x / 26.03x / 77.97x | 0.72x / 1.82x / 24.40x / 70.95x | 0.77x / 2.00x / 26.00x / 77.78x |
| Go2 / standing | 1.11x / 4.40x / 19.46x / 50.52x | 0.76x / 1.77x / 23.63x / 68.12x | 0.80x / 1.94x / 25.30x / 75.66x | 0.71x / 1.80x / 24.13x / 70.07x | 0.77x / 1.95x / 25.40x / 76.52x |
| Go2 / crouched | 1.09x / 4.44x / 19.53x / 50.48x | 0.74x / 1.82x / 24.06x / 69.24x | 0.80x / 1.95x / 25.55x / 76.41x | 0.70x / 1.85x / 24.57x / 71.24x | 0.77x / 1.98x / 25.68x / 77.16x |
| Panda / neutral | 1.07x / 4.41x / 19.82x / 46.25x | 0.70x / 2.03x / 25.40x / 80.06x | 0.86x / 2.21x / 27.21x / 89.59x | 0.70x / 2.03x / 25.42x / 80.36x | 0.86x / 2.14x / 26.33x / 86.75x |
| Talos / neutral | 1.26x / 2.66x / 20.26x / 34.11x | 0.77x / 1.43x / 23.75x / 53.43x | 0.92x / 1.55x / 25.03x / 58.44x | 0.77x / 1.44x / 23.76x / 53.15x | 0.89x / 1.59x / 25.55x / 59.22x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.40x - 1.83x | 2.03x - 2.59x | 21.62x - 26.12x | 46.57x - 85.89x |
| ABA | 1.30x - 1.49x | 1.84x - 2.01x | 18.87x - 19.81x | 22.82x - 25.08x |
| Forward kinematics | 0.60x - 0.99x | 2.00x - 2.26x | 22.00x - 27.35x | 70.57x - 98.30x |
| Frame poses | 1.14x - 1.62x | 2.12x - 3.21x | 12.53x - 20.00x | 21.04x - 52.36x |
| FK + frames | 0.76x - 1.18x | 1.93x - 2.31x | 19.96x - 23.23x | 51.88x - 71.42x |
| Body velocity | 0.83x - 1.04x | 1.86x - 2.15x | 19.33x - 22.71x | 55.71x - 64.07x |
| Target frame velocity | 0.97x - 1.00x | 4.13x - 4.62x | 17.21x - 17.93x | 21.43x - 22.79x |
| Body acceleration | 1.09x - 1.33x | 1.96x - 2.29x | 21.87x - 23.74x | 47.28x - 61.65x |
| Target frame acceleration | 0.97x - 1.00x | 4.50x - 4.74x | 17.20x - 17.89x | 21.38x - 22.73x |
| Jacobian tree (cached) | 1.07x - 1.26x | 2.66x - 4.80x | 19.46x - 22.88x | 32.28x - 51.08x |
| Body Jacobian, local (with FK) | 0.70x - 0.77x | 1.43x - 2.03x | 23.30x - 25.40x | 53.43x - 80.06x |
| Body Jacobian, world (with FK) | 0.80x - 0.92x | 1.55x - 2.21x | 24.59x - 27.21x | 58.44x - 89.59x |
| Frame Jacobian, local (with FK) | 0.70x - 0.77x | 1.44x - 2.03x | 23.34x - 25.42x | 53.15x - 80.36x |
| Frame Jacobian, world (with FK) | 0.77x - 0.89x | 1.59x - 2.14x | 24.77x - 26.33x | 59.22x - 86.75x |
<!-- bench:end speedup-ranges -->

## SIMD batch-size scaling (single core)

The main report fixes the SIMD batch at 32 robots. This section shows what
happens away from that point. It is a separate, single-threaded measurement:
Go2 in the neutral pose, one SIMD workspace with one thread pinned to one core,
median of 5 repetitions per point, SIMD compute-only time per robot, on the
same machine as above (Intel Core i7-10700K: 32 KB L1d and 256 KB L2 per core,
16 MB shared L3). The table is produced by `scripts/benchmarks/batch_sweep.py`
and is not part of the generated blocks above, so regenerate it separately.
"vs 32" is the change relative to the 32-robot row.

| Robots | RNEA ns/robot | vs 32 | ABA ns/robot | vs 32 |
|---:|---:|---:|---:|---:|
| 8 | 326.4 | +1% | 853.0 | -6% |
| 32 | 323.2 | +0% | 904.8 | +0% |
| 128 | 327.0 | +1% | 932.7 | +3% |
| 512 | 330.2 | +2% | 933.2 | +3% |
| 1024 | 333.9 | +3% | 927.4 | +2% |
| 2048 | 335.3 | +4% | 987.5 | +9% |
| 4096 | 358.8 | +11% | 1114.6 | +23% |
| 16384 | 437.3 | +35% | 1191.5 | +32% |
| 65536 | 475.5 | +47% | 1225.4 | +35% |

Time per robot is flat up to about 1,000 robots (within 3% of the 32-robot value for
both algorithms at 1,024) and then rises: by 4,096 robots RNEA is 11% and ABA 23%
slower per robot, and by 65,536 robots 47% and 35%. SIMD is therefore best used
with a few dozen to a few hundred robots per workspace; thousands of robots are what
CUDA is for.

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
- **Other machines.** The knee depends on the cache sizes and the model. Treat the
  numbers as one machine's measurement, not as a library constant.

## Interpretation

The main conclusions from this snapshot are (every range is taken from the
generated tables above; see the variability summary for how much a single cell can
be trusted):

- SIMD reduces compute time per robot relative to a single scalar call by
  2.0-2.6x for RNEA, 1.8-2.0x for ABA, 2.0-2.3x for forward kinematics and 2.1-3.2x
  for frame poses, and by 1.4-2.2x for target Jacobians when both include the
  support-path FK. Well under the four lanes of a double pack is expected, because
  these kernels are memory-heavy. Two rows exceed the lane count: the cached
  Jacobian tree (2.7-4.8x) and the roughly 10 ns target-frame velocity and
  acceleration queries (4.1-4.7x). They do so little work per robot that the scalar
  call is dominated by fixed per-call cost, so those ratios are not a throughput
  statement.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing is 12-27x lower per robot than one scalar CPU robot in
  double precision (RNEA 22-26x, ABA 19-20x) and 21-98x lower in single precision,
  at 4096 robots. The gain from single precision is far from uniform (see "What
  single precision buys on the GPU"): 2.7-3.6x for forward kinematics and 2.2-3.3x
  for RNEA, but only about 1.2x for ABA and for the target-frame queries. This is a
  GeForce card whose double-precision rate is a small fraction of its single-precision
  rate, so the double-precision gap would be smaller on a data-centre GPU, and the
  algorithms that gain little are presumably limited by something other than
  arithmetic (this report does not establish what). The 1.4-2.1x end-to-end gain
  tracks the halved transfer volume.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the scalar Pinocchio reference for dynamics (RNEA
  1.4-1.8x, ABA 1.3-1.5x), for frame poses (1.1-1.6x) and for body acceleration
  (1.1-1.3x). Scalar forward kinematics is slower (0.60-0.99x; the low end is the
  7-DoF arm, whose FK cell is among the noisiest in this report), body velocity is
  about even (0.83-1.04x), target-frame queries are at parity (0.97-1.00x), and target
  Jacobians computed from q are slower (0.70-0.92x). The topology caveat above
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

The batch-size table is produced separately, single-threaded and pinned to one core:

```sh
scripts/benchmarks/batch_sweep.py --build-dir build --core 2 --reps 5 --csv sweep.csv
```

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
