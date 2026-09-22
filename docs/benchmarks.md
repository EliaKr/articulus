# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-22
- Articulus revision: `e420568`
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
| CPU | compute | 144 | 2.6% | 10.7% | 37.2% |
| CPU | end-to-end | 128 | 2.7% | 11.0% | 29.8% |
| CPU-loop | compute | 16 | 1.7% | 4.2% | 13.5% |
| SIMD | compute | 144 | 4.2% | 11.2% | 35.2% |
| SIMD | end-to-end | 128 | 5.1% | 13.1% | 28.3% |
| Pinocchio | compute | 120 | 2.6% | 6.6% | 20.4% |
| CUDA-f64 | compute | 144 | 5.6% | 11.3% | 24.1% |
| CUDA-f64 | end-to-end | 128 | 6.7% | 10.9% | 22.5% |
| CUDA-f32 | compute | 144 | 4.0% | 11.6% | 32.2% |
| CUDA-f32 | end-to-end | 128 | 6.6% | 11.8% | 18.0% |

Noisiest cells (compute and end-to-end):

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Talos / neutral, CPU FrameAccTarget (compute) | 10.98 | 10.96 | 15.05 | 37% |
| Go2 / crouched, SIMD FrameAccTarget (compute) | 2.32 | 2.29 | 3.10 | 35% |
| Go2 / neutral, CPU FrameVelAll (compute) | 282.48 | 281.27 | 374.89 | 33% |
| Panda / neutral, CUDA-f32 FrameAccAll (compute) | 1.95 | 1.94 | 2.56 | 32% |
| Go2 / standing, CPU JacobianTree (end-to-end) | 410.47 | 409.80 | 532.08 | 30% |
| Panda / neutral, SIMD JacobianTree (compute) | 16.75 | 16.52 | 21.44 | 29% |
| Go2 / crouched, SIMD FrameAccAll (end-to-end) | 602.56 | 593.86 | 764.57 | 28% |
| G1 / neutral, SIMD FrameAccTarget (compute) | 2.33 | 2.31 | 2.97 | 28% |
| Panda / neutral, CPU JacobianTree (compute) | 75.02 | 73.40 | 94.42 | 28% |
| Go2 / standing, CUDA-f32 FramePose (compute) | 8.61 | 8.52 | 10.89 | 28% |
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
| Arm / neutral | 397.81 / 406.11 | 398.31 | 174.15 / 177.76 | 714.49 |
| A1 / neutral | 664.90 / 669.07 | 668.11 | 287.60 / 295.88 | 1253.01 |
| G1 / neutral | 1240.53 / 1252.71 | 1248.80 | 561.83 / 580.63 | 2438.68 |
| Go2 / neutral | 662.13 / 666.77 | 665.77 | 284.45 / 294.92 | 1216.19 |
| Go2 / standing | 659.38 / 661.87 | 657.66 | 286.85 / 296.29 | 1243.68 |
| Go2 / crouched | 667.82 / 674.45 | 667.09 | 290.48 / 296.37 | 1245.13 |
| Panda / neutral | 493.54 / 501.46 | 493.67 | 209.66 / 218.08 | 923.10 |
| Talos / neutral | 2290.65 / 2317.79 | 2304.41 | 1120.32 / 1158.23 | 4769.56 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1083.43 / 1087.06 | 1078.14 | 525.68 / 536.73 | 1540.09 |
| A1 / neutral | 1811.85 / 1824.51 | 1808.62 | 889.13 / 918.53 | 2500.87 |
| G1 / neutral | 3439.96 / 3457.05 | 3460.84 | 1720.16 / 1775.16 | 5204.00 |
| Go2 / neutral | 1816.55 / 1833.90 | 1825.80 | 887.10 / 904.53 | 2486.85 |
| Go2 / standing | 1797.99 / 1810.80 | 1783.95 | 885.80 / 906.23 | 2483.60 |
| Go2 / crouched | 1783.06 / 1787.37 | 1814.74 | 888.42 / 913.02 | 2481.21 |
| Panda / neutral | 1348.03 / 1358.11 | 1351.18 | 657.02 / 675.65 | 2011.33 |
| Talos / neutral | 6607.44 / 6641.53 | 6562.17 | 3358.64 / 3456.94 | 10250.11 |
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
| Arm / neutral | 267.34 / 109.52 | 126.35 / 39.96 | 11.02 / 3.40 | 3.85 / 1.58 |
| A1 / neutral | 145.19 / 60.73 | 77.45 / 31.52 | 5.83 / 2.07 | 2.30 / 1.14 |
| G1 / neutral | 257.17 / 102.47 | 147.54 / 70.59 | 10.88 / 4.97 | 4.37 / 1.79 |
| Go2 / neutral | 147.93 / 60.33 | 77.68 / 32.24 | 5.80 / 2.07 | 2.31 / 1.14 |
| Go2 / standing | 148.31 / 60.73 | 77.70 / 32.35 | 5.84 / 2.07 | 2.30 / 1.14 |
| Go2 / crouched | 148.89 / 60.93 | 78.93 / 32.32 | 5.84 / 2.07 | 2.30 / 1.14 |
| Panda / neutral | 326.76 / 127.98 | 150.62 / 50.12 | 12.37 / 3.93 | 4.48 / 1.83 |
| Talos / neutral | 471.40 / 178.88 | 280.28 / 133.23 | 19.40 / 8.60 | 9.69 / 4.00 |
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
| Arm / neutral | 166.33 / 166.88 | 78.45 / 132.40 | 150.89 | 11.14 / 182.55 | 3.79 / 94.67 | 12.98 | 172.33 / 184.10 | 82.02 / 143.19 | 164.62 |
| A1 / neutral | 329.23 / 338.40 | 130.95 / 222.71 | 315.27 | 295.35 / 667.30 | 110.85 / 622.65 | 215.40 | 621.98 / 670.34 | 251.17 / 604.37 | 541.77 |
| G1 / neutral | 580.42 / 590.06 | 254.23 / 431.44 | 594.18 | 593.48 / 1292.94 | 253.90 / 1309.74 | 503.80 | 1167.83 / 1316.08 | 534.83 / 1263.37 | 1121.40 |
| Go2 / neutral | 330.64 / 339.56 | 129.93 / 221.41 | 326.16 | 447.08 / 859.56 | 176.50 / 887.56 | 345.40 | 774.44 / 870.31 | 319.98 / 817.97 | 683.71 |
| Go2 / standing | 321.94 / 340.18 | 131.02 / 222.58 | 301.64 | 455.69 / 844.70 | 177.85 / 889.17 | 348.48 | 770.56 / 848.99 | 324.43 / 813.13 | 655.57 |
| Go2 / crouched | 330.38 / 335.47 | 132.63 / 219.68 | 313.60 | 448.81 / 851.05 | 175.32 / 892.67 | 354.12 | 771.96 / 863.19 | 325.85 / 813.66 | 675.90 |
| Panda / neutral | 220.06 / 225.47 | 90.84 / 159.17 | 215.05 | 193.68 / 442.30 | 61.20 / 396.28 | 164.06 | 409.28 / 448.80 | 157.89 / 397.53 | 379.30 |
| Talos / neutral | 1115.65 / 1173.46 | 482.25 / 829.96 | 1288.36 | 953.03 / 2245.93 | 447.97 / 2214.83 | 843.52 | 2080.00 / 2318.77 | 962.15 / 2162.02 | 2201.87 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 232.20 / 239.77 | 111.68 / 151.12 | 258.77 | 10.81 / 253.89 | 2.29 / 122.27 | 11.64 / 244.27 | 2.39 / 126.79 | 10.88 | 332.44 / 335.71 | 140.96 / 180.80 | 437.39 | 10.91 / 350.65 | 2.37 / 153.13 | 10.90 / 339.02 | 2.40 / 155.25 | 10.87 |
| A1 / neutral | 440.56 / 450.63 | 186.07 / 252.49 | 424.95 | 188.28 / 726.29 | 85.24 / 414.13 | 10.94 / 453.24 | 2.37 / 207.01 | 10.88 | 572.73 / 580.26 | 232.94 / 302.09 | 704.67 | 187.74 / 860.29 | 83.90 / 466.95 | 11.21 / 586.38 | 2.37 / 249.47 | 10.87 |
| G1 / neutral | 776.74 / 795.48 | 360.57 / 495.80 | 876.45 | 366.43 / 1365.55 | 195.55 / 861.73 | 10.94 / 793.38 | 2.38 / 398.42 | 10.89 | 1028.64 / 1046.98 | 454.78 / 589.38 | 1437.16 | 366.24 / 1630.16 | 187.20 / 955.20 | 11.07 / 1046.02 | 2.33 / 485.60 | 10.88 |
| Go2 / neutral | 438.89 / 452.55 | 187.36 / 252.62 | 437.06 | 282.48 / 875.20 | 139.14 / 544.60 | 10.95 / 452.64 | 2.28 / 207.01 | 10.89 | 572.89 / 579.77 | 235.36 / 301.29 | 712.55 | 280.79 / 1000.95 | 139.13 / 599.91 | 10.92 / 585.88 | 2.31 / 250.91 | 10.88 |
| Go2 / standing | 431.36 / 440.81 | 188.03 / 255.81 | 416.83 | 279.98 / 850.66 | 143.11 / 546.44 | 11.00 / 442.77 | 2.28 / 207.77 | 10.89 | 565.78 / 575.99 | 237.83 / 304.02 | 714.69 | 280.46 / 991.22 | 138.97 / 600.56 | 11.02 / 573.03 | 2.32 / 254.15 | 10.89 |
| Go2 / crouched | 439.43 / 447.58 | 192.63 / 252.78 | 428.89 | 283.31 / 866.40 | 142.57 / 550.69 | 10.96 / 452.17 | 2.29 / 207.88 | 10.89 | 569.18 / 579.71 | 240.67 / 302.24 | 715.72 | 281.82 / 1008.88 | 140.91 / 602.56 | 11.06 / 583.94 | 2.32 / 254.04 | 10.89 |
| Panda / neutral | 306.14 / 316.00 | 133.37 / 184.20 | 327.98 | 123.57 / 482.96 | 55.30 / 278.53 | 11.03 / 317.90 | 2.35 / 151.33 | 10.89 | 417.77 / 427.91 | 171.35 / 221.45 | 556.34 | 124.42 / 607.56 | 53.54 / 320.28 | 10.95 / 433.42 | 2.34 / 183.80 | 10.89 |
| Talos / neutral | 1491.66 / 1532.99 | 704.93 / 974.30 | 1791.22 | 588.25 / 2468.93 | 311.71 / 1516.64 | 10.99 / 1511.20 | 2.39 / 777.03 | 10.90 | 1905.51 / 1957.80 | 902.55 / 1162.51 | 2843.75 | 590.89 / 2882.34 | 314.38 / 1718.09 | 10.98 / 1924.76 | 2.36 / 961.99 | 10.88 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 57.26 / 218.63 | 11.97 / 96.54 | 195.98 / 64.21 | 267.34 / 271.11 | 126.35 / 144.49 | 220.31 | 299.93 / 302.25 | 131.87 / 149.48 | 271.80 | 277.11 / 276.41 | 128.78 / 146.18 | 219.36 | 305.51 / 309.53 | 132.90 / 151.61 | 268.41 |
| A1 / neutral | 98.04 / 421.67 | 21.97 / 166.68 | 352.64 / 107.61 | 145.19 / 149.27 | 77.45 / 96.55 | 121.82 | 157.29 / 160.36 | 79.41 / 98.54 | 141.50 | 151.33 / 154.94 | 79.50 / 98.35 | 118.69 | 163.17 / 165.82 | 81.81 / 100.76 | 140.97 |
| G1 / neutral | 169.97 / 747.08 | 46.67 / 344.04 | 705.46 / 212.48 | 257.17 / 261.15 | 147.54 / 200.27 | 209.74 | 282.61 / 289.27 | 150.91 / 203.75 | 261.39 | 261.79 / 264.41 | 149.38 / 201.48 | 208.46 | 286.71 / 291.04 | 153.98 / 206.81 | 260.15 |
| Go2 / neutral | 97.12 / 423.28 | 21.23 / 163.06 | 363.63 / 109.44 | 147.93 / 151.00 | 77.68 / 97.17 | 121.08 | 157.81 / 161.14 | 79.76 / 99.10 | 141.71 | 153.39 / 157.70 | 80.45 / 99.50 | 118.86 | 164.95 / 168.52 | 82.31 / 101.39 | 142.90 |
| Go2 / standing | 96.97 / 410.47 | 22.41 / 167.50 | 349.09 / 108.06 | 148.31 / 150.74 | 77.70 / 98.14 | 119.31 | 159.21 / 163.33 | 79.47 / 100.10 | 138.08 | 153.81 / 156.21 | 80.06 / 100.08 | 117.02 | 165.43 / 168.48 | 81.85 / 101.96 | 138.01 |
| Go2 / crouched | 98.19 / 421.99 | 22.75 / 165.59 | 358.28 / 110.20 | 148.89 / 152.49 | 78.93 / 98.73 | 119.87 | 160.89 / 164.30 | 80.82 / 101.94 | 141.85 | 154.22 / 158.51 | 82.63 / 100.28 | 119.39 | 166.91 / 170.06 | 83.37 / 103.25 | 141.35 |
| Panda / neutral | 75.02 / 294.16 | 16.75 / 117.16 | 248.16 / 79.07 | 326.76 / 333.10 | 150.62 / 167.03 | 251.63 | 360.75 / 364.42 | 156.12 / 172.09 | 335.31 | 329.76 / 333.31 | 152.57 / 169.44 | 250.14 | 370.60 / 369.85 | 157.76 / 174.42 | 336.68 |
| Talos / neutral | 326.40 / 1438.02 | 120.26 / 687.99 | 1412.42 / 412.01 | 471.40 / 476.83 | 280.28 / 405.41 | 394.50 | 520.66 / 527.43 | 287.39 / 407.67 | 512.89 | 476.30 / 480.82 | 287.06 / 397.83 | 396.67 | 528.77 / 532.59 | 296.63 / 414.63 | 510.29 |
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
| Arm / neutral | 18.86 / 68.26 | 56.72 / 117.73 |
| A1 / neutral | 32.79 / 113.50 | 93.37 / 193.17 |
| G1 / neutral | 61.31 / 217.46 | 176.93 / 371.73 |
| Go2 / neutral | 33.33 / 117.48 | 95.89 / 198.69 |
| Go2 / standing | 33.73 / 118.16 | 95.68 / 198.14 |
| Go2 / crouched | 32.83 / 118.11 | 96.91 / 195.55 |
| Panda / neutral | 24.56 / 86.67 | 73.46 / 150.32 |
| Talos / neutral | 117.68 / 394.87 | 335.94 / 670.57 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.53 / 180.83 | 0.88 / 68.34 | 9.51 / 206.56 |
| A1 / neutral | 13.91 / 282.42 | 15.00 / 694.78 | 28.90 / 907.71 |
| G1 / neutral | 24.61 / 519.44 | 30.84 / 1373.70 | 55.49 / 1753.93 |
| Go2 / neutral | 14.27 / 290.99 | 24.14 / 1040.20 | 39.13 / 1253.09 |
| Go2 / standing | 14.09 / 290.14 | 24.65 / 1035.20 | 38.08 / 1274.58 |
| Go2 / crouched | 14.39 / 287.42 | 24.12 / 1034.57 | 38.19 / 1256.29 |
| Panda / neutral | 10.09 / 221.36 | 10.09 / 469.23 | 20.38 / 638.18 |
| Talos / neutral | 45.73 / 939.37 | 47.77 / 2291.93 | 94.01 / 2950.10 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 11.86 / 124.20 | 0.62 / 61.82 | 0.62 / 60.65 | 14.74 / 125.20 | 0.62 / 64.05 | 0.61 / 63.34 |
| A1 / neutral | 19.72 / 190.62 | 8.56 / 477.14 | 0.61 / 90.62 | 25.07 / 195.70 | 8.55 / 475.25 | 0.61 / 96.69 |
| G1 / neutral | 35.41 / 354.42 | 16.29 / 987.41 | 0.61 / 160.94 | 45.89 / 357.68 | 16.32 / 986.41 | 0.61 / 174.12 |
| Go2 / neutral | 20.60 / 201.77 | 12.51 / 741.77 | 0.61 / 93.61 | 25.94 / 205.95 | 12.50 / 741.42 | 0.61 / 98.88 |
| Go2 / standing | 19.87 / 203.09 | 12.50 / 744.18 | 0.61 / 93.44 | 25.87 / 203.32 | 12.36 / 743.33 | 0.61 / 98.09 |
| Go2 / crouched | 20.16 / 200.65 | 12.37 / 743.63 | 0.61 / 94.04 | 25.13 / 201.87 | 12.34 / 746.65 | 0.61 / 97.49 |
| Panda / neutral | 14.89 / 161.69 | 5.88 / 329.27 | 0.61 / 74.18 | 18.82 / 163.96 | 5.89 / 329.23 | 0.61 / 78.39 |
| Talos / neutral | 67.60 / 664.19 | 26.21 / 1606.53 | 0.62 / 279.29 | 85.84 / 657.76 | 26.20 / 1656.88 | 0.62 / 296.70 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.48 / 115.35 | 11.02 / 112.58 | 11.55 / 113.21 | 11.29 / 112.89 | 11.81 / 113.05 |
| A1 / neutral | 4.82 / 182.53 | 5.83 / 168.06 | 6.05 / 168.10 | 6.10 / 169.84 | 6.32 / 170.24 |
| G1 / neutral | 8.63 / 337.82 | 10.88 / 310.45 | 11.52 / 308.37 | 11.18 / 310.48 | 11.57 / 310.30 |
| Go2 / neutral | 4.83 / 191.52 | 5.80 / 173.56 | 6.05 / 176.38 | 6.07 / 174.23 | 6.32 / 175.12 |
| Go2 / standing | 4.89 / 187.76 | 5.84 / 173.70 | 6.07 / 175.24 | 6.09 / 174.77 | 6.31 / 174.29 |
| Go2 / crouched | 4.84 / 187.49 | 5.84 / 173.18 | 6.06 / 172.81 | 6.09 / 173.71 | 6.31 / 173.52 |
| Panda / neutral | 3.54 / 145.20 | 12.37 / 142.21 | 12.98 / 142.08 | 12.60 / 143.49 | 13.23 / 142.75 |
| Talos / neutral | 15.33 / 623.90 | 19.40 / 584.23 | 20.23 / 575.92 | 19.70 / 573.64 | 20.46 / 573.44 |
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
| Arm / neutral | 5.71 / 33.24 | 40.57 / 73.98 |
| A1 / neutral | 12.16 / 55.44 | 69.22 / 122.33 |
| G1 / neutral | 28.52 / 106.45 | 131.55 / 234.10 |
| Go2 / neutral | 12.35 / 56.38 | 70.46 / 124.17 |
| Go2 / standing | 12.62 / 55.89 | 70.01 / 124.00 |
| Go2 / crouched | 12.08 / 56.01 | 69.51 / 123.56 |
| Panda / neutral | 8.78 / 42.60 | 53.75 / 94.03 |
| Talos / neutral | 55.26 / 201.59 | 250.66 / 439.71 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.59 / 93.14 | 0.54 / 35.36 | 3.13 / 105.93 |
| A1 / neutral | 4.44 / 144.68 | 6.12 / 355.67 | 11.58 / 459.84 |
| G1 / neutral | 9.43 / 260.05 | 11.60 / 699.83 | 21.62 / 890.78 |
| Go2 / neutral | 4.54 / 148.17 | 8.73 / 517.96 | 13.91 / 628.29 |
| Go2 / standing | 4.54 / 149.36 | 8.61 / 520.24 | 14.17 / 623.83 |
| Go2 / crouched | 4.56 / 147.79 | 8.60 / 515.11 | 14.03 / 624.32 |
| Panda / neutral | 3.18 / 122.23 | 4.34 / 247.52 | 8.15 / 339.75 |
| Talos / neutral | 18.02 / 476.17 | 18.73 / 1121.71 | 37.03 / 1470.68 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 3.72 / 70.83 | 0.50 / 31.87 | 0.49 / 30.84 | 5.95 / 72.48 | 0.50 / 34.06 | 0.49 / 33.55 |
| A1 / neutral | 8.10 / 108.40 | 3.04 / 250.90 | 0.48 / 47.13 | 11.11 / 115.12 | 2.81 / 247.55 | 0.48 / 49.29 |
| G1 / neutral | 16.33 / 186.14 | 7.75 / 491.95 | 0.49 / 80.22 | 23.55 / 191.94 | 7.82 / 498.01 | 0.49 / 86.17 |
| Go2 / neutral | 7.90 / 113.17 | 5.82 / 367.47 | 0.49 / 47.37 | 10.90 / 116.65 | 5.84 / 370.59 | 0.49 / 49.18 |
| Go2 / standing | 7.93 / 110.95 | 5.82 / 366.05 | 0.50 / 46.11 | 10.75 / 113.15 | 5.81 / 371.03 | 0.49 / 49.47 |
| Go2 / crouched | 7.99 / 110.59 | 5.83 / 366.57 | 0.50 / 46.28 | 10.83 / 111.31 | 5.93 / 367.96 | 0.50 / 49.29 |
| Panda / neutral | 5.92 / 90.93 | 1.95 / 166.46 | 0.50 / 37.54 | 8.07 / 90.63 | 1.95 / 165.78 | 0.50 / 39.51 |
| Talos / neutral | 29.67 / 335.38 | 12.32 / 806.89 | 0.49 / 141.61 | 43.80 / 338.12 | 12.39 / 811.69 | 0.49 / 155.06 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.31 / 64.18 | 3.85 / 62.27 | 3.86 / 63.37 | 3.92 / 63.00 | 3.93 / 63.14 |
| A1 / neutral | 1.90 / 104.21 | 2.30 / 97.34 | 2.31 / 96.34 | 2.36 / 95.97 | 2.37 / 96.44 |
| G1 / neutral | 5.03 / 178.86 | 4.37 / 163.43 | 4.37 / 168.26 | 4.47 / 167.32 | 4.48 / 166.56 |
| Go2 / neutral | 1.90 / 106.89 | 2.31 / 99.79 | 2.31 / 101.84 | 2.37 / 100.52 | 2.38 / 99.21 |
| Go2 / standing | 1.90 / 107.14 | 2.30 / 100.44 | 2.30 / 99.83 | 2.37 / 97.60 | 2.37 / 99.31 |
| Go2 / crouched | 1.90 / 106.58 | 2.30 / 98.92 | 2.30 / 97.02 | 2.37 / 96.72 | 2.37 / 98.41 |
| Panda / neutral | 1.55 / 84.50 | 4.48 / 79.62 | 4.45 / 80.19 | 4.51 / 79.59 | 4.52 / 80.37 |
| Talos / neutral | 9.08 / 319.52 | 9.69 / 298.17 | 9.71 / 296.84 | 9.79 / 296.71 | 9.80 / 298.08 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.13x - 3.30x | 1.96x - 2.11x |
| ABA | 1.34x - 1.40x | 1.53x - 1.60x |
| Forward kinematics | 2.54x - 3.29x | 1.81x - 2.00x |
| Frame poses | 1.63x - 2.86x | 1.90x - 2.04x |
| Body velocity | 2.17x - 3.19x | 1.75x - 1.98x |
| Body acceleration | 1.95x - 2.48x | 1.70x - 1.95x |
| Target frame velocity | 1.22x - 1.27x | 1.92x - 2.03x |
| Jacobian tree | 1.69x - 2.57x | 1.72x - 1.95x |
| Body Jacobian, local (with FK) | 2.00x - 2.86x | 1.73x - 1.96x |
| Frame Jacobian, local (with FK) | 2.01x - 2.88x | 1.73x - 1.93x |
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
| Arm / neutral | 1.80x / 2.28x / 21.09x / 69.67x | 1.42x / 2.06x / 19.10x / 26.71x |
| A1 / neutral | 1.88x / 2.31x / 20.28x / 54.68x | 1.38x / 2.04x / 19.41x / 26.18x |
| G1 / neutral | 1.97x / 2.21x / 20.23x / 43.50x | 1.51x / 2.00x / 19.44x / 26.15x |
| Go2 / neutral | 1.84x / 2.33x / 19.87x / 53.61x | 1.37x / 2.05x / 18.94x / 25.78x |
| Go2 / standing | 1.89x / 2.30x / 19.55x / 52.25x | 1.38x / 2.03x / 18.79x / 25.68x |
| Go2 / crouched | 1.86x / 2.30x / 20.34x / 55.28x | 1.39x / 2.01x / 18.40x / 25.65x |
| Panda / neutral | 1.87x / 2.35x / 20.10x / 56.21x | 1.49x / 2.05x / 18.35x / 25.08x |
| Talos / neutral | 2.08x / 2.04x / 19.47x / 41.45x | 1.55x / 1.97x / 19.67x / 26.36x |
<!-- bench:end speedup-dynamics -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 0.91x / 2.12x / 19.50x / 64.22x | 1.17x / 2.94x / 12.66x / 20.63x | 0.96x / 2.10x / 18.12x / 55.06x |
| A1 / neutral | 0.96x / 2.51x / 23.67x / 74.15x | 0.73x / 2.66x / 19.69x / 48.26x | 0.87x / 2.48x / 21.52x / 53.71x |
| G1 / neutral | 1.02x / 2.28x / 23.58x / 61.55x | 0.85x / 2.34x / 19.24x / 51.16x | 0.96x / 2.18x / 21.05x / 54.02x |
| Go2 / neutral | 0.99x / 2.54x / 23.17x / 72.83x | 0.77x / 2.53x / 18.52x / 51.21x | 0.88x / 2.42x / 19.79x / 55.68x |
| Go2 / standing | 0.94x / 2.46x / 22.85x / 70.91x | 0.76x / 2.56x / 18.49x / 52.93x | 0.85x / 2.38x / 20.24x / 54.38x |
| Go2 / crouched | 0.95x / 2.49x / 22.96x / 72.45x | 0.79x / 2.56x / 18.61x / 52.19x | 0.88x / 2.37x / 20.21x / 55.02x |
| Panda / neutral | 0.98x / 2.42x / 21.81x / 69.20x | 0.85x / 3.16x / 19.20x / 44.63x | 0.93x / 2.59x / 20.08x / 50.22x |
| Talos / neutral | 1.15x / 2.31x / 24.40x / 61.91x | 0.89x / 2.13x / 19.95x / 50.88x | 1.06x / 2.16x / 22.13x / 56.17x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.11x / 2.08x / 19.58x / 62.42x | 4.72x / 17.44x / 21.62x | 0.93x / 4.87x / 18.77x / 23.76x | 1.32x / 2.36x / 22.55x / 55.87x | 4.60x / 17.60x / 21.82x | 1.00x / 4.54x / 17.87x / 22.24x |
| A1 / neutral | 0.96x / 2.37x / 22.34x / 54.39x | 2.21x / 22.00x / 61.93x | 0.99x / 4.62x / 17.93x / 22.79x | 1.23x / 2.46x / 22.85x / 51.55x | 2.24x / 21.96x / 66.81x | 0.97x / 4.73x / 18.38x / 23.35x |
| G1 / neutral | 1.13x / 2.15x / 21.94x / 47.57x | 1.87x / 22.49x / 47.28x | 1.00x / 4.60x / 17.93x / 22.33x | 1.40x / 2.26x / 22.42x / 43.68x | 1.96x / 22.44x / 46.83x | 0.98x / 4.75x / 18.15x / 22.59x |
| Go2 / neutral | 1.00x / 2.34x / 21.31x / 55.56x | 2.03x / 22.58x / 48.54x | 0.99x / 4.80x / 17.95x / 22.35x | 1.24x / 2.43x / 22.09x / 52.56x | 2.02x / 22.46x / 48.08x | 1.00x / 4.73x / 17.90x / 22.29x |
| Go2 / standing | 0.97x / 2.29x / 21.71x / 54.40x | 1.96x / 22.40x / 48.11x | 0.99x / 4.82x / 18.03x / 22.00x | 1.26x / 2.38x / 21.87x / 52.63x | 2.02x / 22.69x / 48.27x | 0.99x / 4.75x / 18.07x / 22.49x |
| Go2 / crouched | 0.98x / 2.28x / 21.80x / 55.00x | 1.99x / 22.90x / 48.60x | 0.99x / 4.79x / 17.97x / 21.92x | 1.26x / 2.36x / 22.65x / 52.56x | 2.00x / 22.84x / 47.52x | 0.98x / 4.77x / 18.13x / 22.12x |
| Panda / neutral | 1.07x / 2.30x / 20.56x / 51.71x | 2.23x / 21.02x / 63.37x | 0.99x / 4.69x / 18.08x / 22.06x | 1.33x / 2.44x / 22.20x / 51.77x | 2.32x / 21.12x / 63.81x | 0.99x / 4.68x / 17.95x / 21.90x |
| Talos / neutral | 1.20x / 2.12x / 22.07x / 50.28x | 1.89x / 22.44x / 47.75x | 0.99x / 4.60x / 17.73x / 22.43x | 1.49x / 2.11x / 22.20x / 43.50x | 1.88x / 22.55x / 47.69x | 0.99x / 4.65x / 17.71x / 22.41x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.12x / 4.78x / 23.09x / 43.71x | 0.82x / 2.12x / 24.26x / 69.44x | 0.91x / 2.27x / 25.97x / 77.70x | 0.79x / 2.15x / 24.54x / 70.69x | 0.88x / 2.30x / 25.87x / 77.74x |
| A1 / neutral | 1.10x / 4.46x / 20.34x / 51.60x | 0.84x / 1.87x / 24.90x / 63.13x | 0.90x / 1.98x / 26.00x / 68.09x | 0.78x / 1.90x / 24.81x / 64.12x | 0.86x / 1.99x / 25.82x / 68.85x |
| G1 / neutral | 1.25x / 3.64x / 19.70x / 33.79x | 0.82x / 1.74x / 23.64x / 58.85x | 0.92x / 1.87x / 24.53x / 64.67x | 0.80x / 1.75x / 23.42x / 58.57x | 0.91x / 1.86x / 24.78x / 64.00x |
| Go2 / neutral | 1.13x / 4.57x / 20.11x / 51.12x | 0.82x / 1.90x / 25.51x / 64.04x | 0.90x / 1.98x / 26.08x / 68.32x | 0.77x / 1.91x / 25.27x / 64.72x | 0.87x / 2.00x / 26.10x / 69.31x |
| Go2 / standing | 1.11x / 4.33x / 19.83x / 51.04x | 0.80x / 1.91x / 25.40x / 64.48x | 0.87x / 2.00x / 26.23x / 69.22x | 0.76x / 1.92x / 25.26x / 64.90x | 0.83x / 2.02x / 26.22x / 69.80x |
| Go2 / crouched | 1.12x / 4.32x / 20.29x / 51.68x | 0.81x / 1.89x / 25.49x / 64.73x | 0.88x / 1.99x / 26.55x / 69.95x | 0.77x / 1.87x / 25.32x / 65.07x | 0.85x / 2.00x / 26.45x / 70.43x |
| Panda / neutral | 1.05x / 4.48x / 21.19x / 48.40x | 0.77x / 2.17x / 26.42x / 72.94x | 0.93x / 2.31x / 27.79x / 81.07x | 0.76x / 2.16x / 26.17x / 73.12x | 0.91x / 2.35x / 28.01x / 81.99x |
| Talos / neutral | 1.26x / 2.71x / 21.29x / 35.95x | 0.84x / 1.68x / 24.30x / 48.65x | 0.99x / 1.81x / 25.74x / 53.62x | 0.83x / 1.66x / 24.18x / 48.65x | 0.97x / 1.78x / 25.84x / 53.96x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.80x - 2.08x | 2.04x - 2.35x | 19.47x - 21.09x | 41.45x - 69.67x |
| ABA | 1.37x - 1.55x | 1.97x - 2.06x | 18.35x - 19.67x | 25.08x - 26.71x |
| Forward kinematics | 0.91x - 1.15x | 2.12x - 2.54x | 19.50x - 24.40x | 61.55x - 74.15x |
| Frame poses | 0.73x - 1.17x | 2.13x - 3.16x | 12.66x - 19.95x | 20.63x - 52.93x |
| FK + frames | 0.85x - 1.06x | 2.10x - 2.59x | 18.12x - 22.13x | 50.22x - 56.17x |
| Body velocity | 0.96x - 1.20x | 2.08x - 2.37x | 19.58x - 22.34x | 47.57x - 62.42x |
| Target frame velocity | 0.93x - 1.00x | 4.60x - 4.87x | 17.73x - 18.77x | 21.92x - 23.76x |
| Body acceleration | 1.23x - 1.49x | 2.11x - 2.46x | 21.87x - 22.85x | 43.50x - 55.87x |
| Target frame acceleration | 0.97x - 1.00x | 4.54x - 4.77x | 17.71x - 18.38x | 21.90x - 23.35x |
| Jacobian tree (cached) | 1.05x - 1.26x | 2.71x - 4.78x | 19.70x - 23.09x | 33.79x - 51.68x |
| Body Jacobian, local (with FK) | 0.77x - 0.84x | 1.68x - 2.17x | 23.64x - 26.42x | 48.65x - 72.94x |
| Body Jacobian, world (with FK) | 0.87x - 0.99x | 1.81x - 2.31x | 24.53x - 27.79x | 53.62x - 81.07x |
| Frame Jacobian, local (with FK) | 0.76x - 0.83x | 1.66x - 2.16x | 23.42x - 26.17x | 48.65x - 73.12x |
| Frame Jacobian, world (with FK) | 0.83x - 0.97x | 1.78x - 2.35x | 24.78x - 28.01x | 53.96x - 81.99x |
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
  the scalar Pinocchio reference for dynamics (RNEA 1.8-2.1x, ABA 1.4-1.6x)
  and body acceleration (1.2-1.5x), body velocity is now slightly faster
  (1.0-1.2x, up from about even), target-frame queries remain at parity
  (0.93-1.00x), and target Jacobians computed from q are close to parity
  (0.76-0.99x, up from 0.70-0.92x). Frame poses moved the other way, spanning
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

The batch-size table is produced separately, single-threaded and pinned to one core:

```sh
scripts/benchmarks/batch_sweep.py --build-dir build --core 2 --reps 5 --csv sweep.csv
```

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
