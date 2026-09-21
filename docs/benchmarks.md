# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-21
- Articulus revision: `d90f7a2`
- Build directory: an out-of-tree `Release` build with the same options as before
  (CUDA, benchmarks, and Pinocchio enabled)
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.59
- CUDA launch policy: automatic batch-aware block-size selection

The GPU was idle apart from the benchmark process at the time of the CUDA
run. GPU clocks reported immediately before the run were 690 MHz core and
810 MHz memory (an idle power state); these are included for provenance but
should not be treated as a performance target because clock state can change
during a run.

The host was not idle: other processes kept the load average between about 1.5
and 4 during the runs. Absolute numbers therefore carry more noise than on a
quiet machine, and the comparisons inside one run (Articulus versus Pinocchio,
scalar versus SIMD) are more reliable than the absolute values.

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos. The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose.

The host command lines were (each run three times, every process pinned to its
own physical core with `taskset -c N`):

```sh
taskset -c 1 ./articulus_rnea_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000

taskset -c 2 ./articulus_aba_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000

taskset -c 3 ./articulus_kinematics_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000
```

The CUDA command line was (run four times, back to back, with nothing else running):

```sh
taskset -c 4 ./articulus_cuda_benchmark \
  --model all --pose all --merge-fixed on --robots 4096 \
  --warmup 100 --iterations 300
```

The three host benchmarks ran at the same time, on different cores. That saves
wall-clock time and every comparison inside one process is unaffected, but shared
cache and frequency effects mean the absolute host values are not those of an
otherwise idle single-process run.

**Statistics.** Every host cell is the **minimum of three runs**, which is the
low-noise estimator for a deterministic kernel; earlier snapshots reported a
single sample, and a single sample on this machine varied by up to 60% (one
Talos Jacobian sample came out at 825 ns against a typical 510 ns). CUDA cells
are also the **minimum of four runs**, each with fewer iterations than before (300
rather than 1000, to fit the time available), run sequentially on an otherwise
idle machine. Run-to-run spread, as `max/min - 1` per cell: host compute cells
median 2.2% and worst 63.6%; CUDA compute cells median 5.1% and worst
75.7%. Differences smaller than the spread are not meaningful.

The host runs therefore use:

- Articulus scalar CPU: one robot;
- Articulus CPU loop: 32 independent scalar robots;
- Articulus SIMD: 32 robots in the native packed width, with one host worker
  thread (`--threads 1`), making this a reproducible SIMD baseline rather than
  a threaded-SIMD stress test;
- Pinocchio: one scalar robot, only where the Pinocchio benchmark target is
  available;
- Articulus CUDA: 4096 robots, with automatic CUDA launch selection.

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

| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 439.50 / 410.07 | 386.85 | 195.40 / 200.83 | 713.42 |
| A1 / neutral | 738.71 / 721.33 | 669.13 | 325.98 / 340.70 | 1258.05 |
| G1 / neutral | 1380.66 / 1320.91 | 1260.29 | 633.70 / 656.32 | 2437.74 |
| Go2 / neutral | 745.18 / 719.60 | 674.10 | 327.62 / 337.14 | 1208.90 |
| Go2 / standing | 733.36 / 701.55 | 660.76 | 329.52 / 338.37 | 1246.81 |
| Go2 / crouched | 747.17 / 720.67 | 672.58 | 329.67 / 334.46 | 1242.97 |
| Panda / neutral | 546.86 / 517.02 | 485.68 | 235.38 / 241.23 | 918.77 |
| Talos / neutral | 2588.83 / 2461.18 | 2331.19 | 1291.55 / 1337.45 | 4769.70 |

## ABA

| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1114.43 / 1120.08 | 1104.60 | 565.28 / 580.86 | 1535.69 |
| A1 / neutral | 1871.34 / 1877.60 | 1891.78 | 976.75 / 979.60 | 2498.69 |
| G1 / neutral | 3579.23 / 3584.16 | 3588.21 | 1892.05 / 1912.94 | 5212.08 |
| Go2 / neutral | 1892.43 / 1923.24 | 1900.60 | 976.85 / 980.03 | 2499.05 |
| Go2 / standing | 1868.14 / 1875.10 | 1863.83 | 970.81 / 981.35 | 2481.66 |
| Go2 / crouched | 1848.08 / 1858.22 | 1878.27 | 972.80 / 985.84 | 2481.31 |
| Panda / neutral | 1392.39 / 1403.25 | 1394.15 | 716.02 / 732.05 | 1994.44 |
| Talos / neutral | 6856.89 / 6871.91 | 6790.51 | 3726.55 / 3788.53 | 10238.36 |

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
Jacobian can be timed two ways, and the two differ by 2-5x:

- `BodyJac-*` / `FrameJac-*`: computed from `q`, so the support-path forward
  kinematics is **included**. This is what Pinocchio's `computeJointJacobian(q)`
  does, and every backend's standard row now measures it (scalar and SIMD call the
  `q` overload; CUDA discards the cached poses with `Batch::invalidate_body_state()`
  before each call).
- `BodyJac-L-cached` / `FrameJac-L-cached`: the body poses are already valid, so
  only the Jacobian assembly is timed. Compare cached rows only with cached rows.

**The Jacobian tables below use the like-for-like rows.** Earlier snapshots put
cached-pose SIMD and CUDA numbers next to scalar and Pinocchio numbers that
included the FK, which overstated the SIMD and CUDA advantage (the scalar-to-SIMD
body-Jacobian speed-up was reported as 3-5x). Measured like-for-like it is about
1.8x on Go2 and 1.4x on Talos. The `-cached` rows are in the raw benchmark
output and not in the tables; for `BodyJac-L` (ns/robot, host: min of 3, CUDA: min of 4) they are:

| Model | CPU with FK / cached | SIMD with FK / cached | CUDA with FK / cached |
|---|---:|---:|---:|
| Go2 / neutral | 156.1 / 59.9 | 86.7 / 31.1 | 6.30 / 2.06 |
| Talos / neutral | 500.4 / 178.2 | 353.3 / 162.5 | 20.88 / 8.59 |

There is one important granularity distinction for the frame-motion rows.
`update_frame_velocities` and `update_frame_accelerations` update every
registered frame, while `frame_velocity` and `frame_acceleration` update only
the selected target after body kinematics are cached. The new Articulus target
rows and the Pinocchio `getFrameVelocity`/`getFrameAcceleration` rows are
like-for-like. The all-frame rows remain useful for measuring complete frame
cache production and are compared only between Articulus backends.

### Forward kinematics and frame poses

| Model / pose | CPU FK | SIMD FK | Pinocchio FK | CPU frame pose | SIMD frame pose | Pinocchio frame pose | CPU FK + frames | SIMD FK + frames | Pinocchio FK + frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 195.39 / 197.40 | 111.51 / 169.28 | 150.24 | 11.13 / 214.45 | 3.70 / 131.63 | 18.58 | 207.64 / 211.73 | 115.02 / 176.03 | 169.47 |
| A1 / neutral | 393.83 / 399.88 | 177.90 / 261.37 | 312.53 | 294.62 / 732.45 | 107.62 / 577.87 | 344.45 | 690.05 / 728.32 | 296.54 / 651.91 | 650.33 |
| G1 / neutral | 708.17 / 704.51 | 339.22 / 514.77 | 592.27 | 593.60 / 1419.49 | 257.60 / 1201.48 | 774.48 | 1313.89 / 1425.67 | 633.66 / 1326.99 | 1401.31 |
| Go2 / neutral | 391.01 / 404.71 | 178.33 / 265.06 | 324.74 | 450.23 / 922.85 | 168.03 / 797.67 | 543.33 | 836.53 / 922.67 | 367.97 / 866.15 | 867.05 |
| Go2 / standing | 384.08 / 387.77 | 180.15 / 265.83 | 301.07 | 454.70 / 904.20 | 175.99 / 796.51 | 544.03 | 836.73 / 899.74 | 373.99 / 878.20 | 848.51 |
| Go2 / crouched | 393.12 / 397.10 | 178.87 / 263.94 | 311.44 | 448.12 / 920.78 | 169.94 / 792.84 | 544.73 | 840.14 / 923.86 | 366.86 / 864.39 | 861.35 |
| Panda / neutral | 248.48 / 250.23 | 120.08 / 190.01 | 214.17 | 192.23 / 468.56 | 58.84 / 367.57 | 247.00 | 436.04 / 469.24 | 184.25 / 423.33 | 459.19 |
| Talos / neutral | 1331.50 / 1414.71 | 657.04 / 1021.76 | 1283.05 | 944.66 / 2449.10 | 447.88 / 2032.74 | 1306.56 | 2292.70 / 2526.90 | 1144.98 / 2299.71 | 2668.99 |

### Body/frame velocities and accelerations

| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 263.96 / 270.44 | 142.99 / 174.91 | 258.87 | 10.69 / 287.29 | 2.33 / 160.49 | 10.90 / 280.10 | 2.42 / 164.22 | 10.87 | 359.94 / 367.14 | 171.25 / 203.41 | 435.16 | 10.68 / 378.94 | 2.30 / 191.73 | 10.84 / 374.21 | 2.40 / 187.80 | 10.88 |
| A1 / neutral | 502.41 / 515.21 | 229.79 / 286.90 | 422.70 | 188.10 / 784.85 | 85.33 / 469.35 | 10.92 / 516.87 | 2.34 / 255.18 | 10.87 | 633.12 / 645.85 | 279.40 / 336.25 | 701.72 | 185.98 / 924.15 | 82.25 / 523.87 | 10.93 / 650.84 | 2.34 / 300.68 | 10.88 |
| G1 / neutral | 894.03 / 914.98 | 447.50 / 562.09 | 869.56 | 365.20 / 1488.62 | 187.45 / 960.43 | 10.95 / 906.73 | 2.37 / 501.89 | 10.87 | 1137.12 / 1159.10 | 538.04 / 654.34 | 1429.62 | 365.10 / 1746.96 | 187.48 / 1062.81 | 10.83 / 1157.32 | 2.37 / 589.05 | 10.87 |
| Go2 / neutral | 499.13 / 511.40 | 235.26 / 291.07 | 433.04 | 281.12 / 918.22 | 143.09 / 602.51 | 10.93 / 509.95 | 2.31 / 258.59 | 10.88 | 631.23 / 640.22 | 282.74 / 337.31 | 707.58 | 279.84 / 1057.10 | 136.47 / 660.03 | 10.91 / 651.61 | 2.29 / 312.64 | 10.87 |
| Go2 / standing | 492.66 / 504.00 | 232.95 / 285.34 | 412.83 | 280.01 / 915.09 | 141.13 / 597.77 | 10.92 / 503.99 | 2.37 / 258.30 | 10.87 | 625.72 / 638.70 | 282.19 / 333.73 | 701.50 | 279.62 / 1057.16 | 137.78 / 654.49 | 10.94 / 640.59 | 2.34 / 306.64 | 10.87 |
| Go2 / crouched | 502.83 / 513.07 | 235.86 / 285.44 | 423.40 | 282.80 / 934.75 | 141.32 / 601.25 | 10.93 / 520.55 | 2.40 / 258.64 | 10.87 | 626.97 / 645.07 | 285.07 / 331.94 | 706.07 | 281.12 / 1077.53 | 138.59 / 654.36 | 10.91 / 652.67 | 2.36 / 303.13 | 10.87 |
| Panda / neutral | 328.90 / 337.86 | 159.46 / 197.32 | 327.29 | 122.60 / 510.26 | 53.35 / 315.55 | 10.93 / 342.64 | 2.45 / 181.55 | 10.88 | 443.89 / 455.26 | 199.21 / 234.52 | 549.80 | 123.35 / 629.23 | 51.79 / 351.66 | 10.86 / 455.63 | 2.41 / 215.37 | 10.88 |
| Talos / neutral | 1710.11 / 1753.91 | 884.39 / 1101.47 | 1773.09 | 587.19 / 2701.70 | 311.52 / 1717.12 | 11.19 / 1738.08 | 2.41 / 970.30 | 10.88 | 2123.66 / 2171.82 | 1088.15 / 1282.73 | 2796.81 | 586.06 / 3107.34 | 303.99 / 1916.61 | 10.97 / 2163.09 | 2.32 / 1155.24 | 10.89 |

### Jacobians

| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 57.06 / 250.95 | 11.86 / 129.19 | 196.85 / 65.01 | 282.93 / 286.25 | 161.97 / 174.52 | 218.99 | 314.75 / 316.95 | 164.06 / 179.51 | 270.77 | 291.48 / 298.67 | 163.20 / 177.67 | 218.18 | 322.87 / 324.77 | 167.46 / 182.23 | 269.79 |
| A1 / neutral | 96.20 / 490.97 | 22.14 / 208.28 | 355.17 / 110.67 | 156.09 / 159.69 | 85.39 / 112.35 | 119.68 | 168.45 / 172.04 | 88.16 / 114.38 | 140.07 | 162.21 / 167.17 | 89.53 / 114.81 | 118.57 | 175.39 / 179.44 | 88.95 / 116.58 | 140.65 |
| G1 / neutral | 169.07 / 855.63 | 44.90 / 430.52 | 707.25 / 213.42 | 271.92 / 277.45 | 186.31 / 230.94 | 207.25 | 297.38 / 302.03 | 189.62 / 226.72 | 259.82 | 276.88 / 283.36 | 191.14 / 228.88 | 206.90 | 303.73 / 308.53 | 192.49 / 229.93 | 260.07 |
| Go2 / neutral | 95.75 / 484.78 | 21.02 / 210.96 | 364.77 / 110.47 | 156.10 / 160.68 | 86.72 / 112.76 | 121.36 | 168.06 / 171.18 | 88.71 / 114.67 | 141.13 | 162.80 / 167.16 | 90.97 / 115.38 | 119.40 | 175.78 / 179.04 | 90.10 / 118.28 | 141.14 |
| Go2 / standing | 97.01 / 476.82 | 21.84 / 211.69 | 348.81 / 110.20 | 152.66 / 157.96 | 86.15 / 113.73 | 117.17 | 165.30 / 168.72 | 88.41 / 115.99 | 137.13 | 162.31 / 165.97 | 90.38 / 115.04 | 116.50 | 174.84 / 178.33 | 90.42 / 117.42 | 137.05 |
| Go2 / crouched | 101.89 / 487.49 | 22.02 / 208.48 | 356.44 / 110.40 | 155.30 / 159.34 | 86.13 / 114.23 | 119.28 | 168.69 / 173.24 | 88.19 / 115.66 | 140.24 | 164.40 / 169.23 | 90.42 / 115.07 | 120.41 | 177.62 / 181.59 | 90.79 / 117.49 | 140.03 |
| Panda / neutral | 73.30 / 318.97 | 16.62 / 141.91 | 246.14 / 80.75 | 336.74 / 339.66 | 173.53 / 197.16 | 248.05 | 374.22 / 377.31 | 181.23 / 202.36 | 342.43 | 344.47 / 348.36 | 177.48 / 201.67 | 248.16 | 382.05 / 384.72 | 182.76 / 212.29 | 338.52 |
| Talos / neutral | 317.57 / 1673.24 | 117.01 / 866.18 | 1409.41 / 409.89 | 500.41 / 505.54 | 353.29 / 436.04 | 391.64 | 558.92 / 555.22 | 360.87 / 441.55 | 515.84 | 503.93 / 518.21 | 361.12 / 440.19 | 393.39 | 556.58 / 565.05 | 363.47 / 446.06 | 513.75 |

## CUDA results

CUDA values use 4096 robots. Every CUDA cell is `compute / end-to-end` in
nanoseconds per robot. End-to-end values include batch transfers and are
therefore not expected to track compute-only values when the algorithm is
small or the model has many output quantities.

### Dynamics

| Model / pose | RNEA | ABA |
|---|---:|---:|
| Arm / neutral | 19.45 / 68.69 | 58.01 / 118.17 |
| A1 / neutral | 33.26 / 114.49 | 95.53 / 197.29 |
| G1 / neutral | 63.27 / 212.63 | 180.56 / 370.05 |
| Go2 / neutral | 33.76 / 114.49 | 96.85 / 199.36 |
| Go2 / standing | 33.48 / 114.12 | 96.35 / 196.98 |
| Go2 / crouched | 33.51 / 115.19 | 96.33 / 195.06 |
| Panda / neutral | 24.83 / 86.86 | 72.49 / 149.74 |
| Talos / neutral | 118.09 / 381.90 | 344.73 / 677.29 |

### Forward kinematics and frame poses

| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.94 / 186.43 | 0.86 / 70.72 | 9.89 / 206.87 |
| A1 / neutral | 14.50 / 284.97 | 14.87 / 711.46 | 29.99 / 912.70 |
| G1 / neutral | 26.55 / 511.71 | 30.14 / 1374.84 | 56.28 / 1749.01 |
| Go2 / neutral | 14.24 / 284.38 | 23.38 / 1013.72 | 37.87 / 1228.82 |
| Go2 / standing | 14.47 / 282.54 | 23.57 / 1016.98 | 38.59 / 1226.09 |
| Go2 / crouched | 14.48 / 283.45 | 23.65 / 1014.32 | 38.48 / 1221.44 |
| Panda / neutral | 10.86 / 218.89 | 10.08 / 464.80 | 21.25 / 625.99 |
| Talos / neutral | 49.32 / 932.26 | 46.71 / 2217.53 | 97.87 / 2916.24 |

### Body/frame velocities and accelerations

| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 13.69 / 127.15 | 0.61 / 63.78 | 0.60 / 62.45 | 15.67 / 130.89 | 0.61 / 67.09 | 0.60 / 64.01 |
| A1 / neutral | 22.51 / 195.83 | 8.43 / 478.89 | 0.60 / 92.48 | 27.11 / 199.53 | 8.44 / 484.29 | 0.60 / 98.87 |
| G1 / neutral | 39.39 / 344.95 | 16.07 / 977.00 | 0.60 / 160.12 | 48.09 / 358.39 | 16.11 / 979.79 | 0.60 / 168.75 |
| Go2 / neutral | 21.73 / 192.30 | 12.18 / 707.39 | 0.60 / 91.44 | 26.66 / 196.14 | 12.25 / 707.09 | 0.60 / 96.64 |
| Go2 / standing | 21.76 / 195.08 | 12.26 / 708.46 | 0.60 / 92.14 | 26.54 / 196.41 | 12.31 / 704.71 | 0.60 / 99.28 |
| Go2 / crouched | 21.84 / 193.54 | 12.23 / 703.23 | 0.60 / 91.75 | 26.81 / 198.53 | 12.26 / 705.25 | 0.60 / 98.56 |
| Panda / neutral | 16.67 / 156.34 | 5.86 / 322.14 | 0.60 / 73.27 | 20.03 / 159.51 | 5.84 / 322.53 | 0.60 / 77.10 |
| Talos / neutral | 73.97 / 650.93 | 26.20 / 1574.70 | 0.60 / 286.95 | 91.21 / 647.16 | 26.19 / 1578.85 | 0.62 / 301.81 |

### Jacobians

| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.44 / 119.81 | 12.11 / 116.59 | 12.66 / 115.92 | 12.34 / 115.51 | 13.03 / 115.17 |
| A1 / neutral | 4.76 / 184.67 | 6.30 / 172.14 | 6.49 / 169.62 | 6.50 / 171.63 | 6.90 / 170.24 |
| G1 / neutral | 8.50 / 330.29 | 11.73 / 304.03 | 12.00 / 305.25 | 11.80 / 303.50 | 12.25 / 310.43 |
| Go2 / neutral | 4.79 / 182.45 | 6.30 / 168.48 | 6.54 / 168.52 | 6.54 / 170.31 | 6.78 / 171.13 |
| Go2 / standing | 4.78 / 185.20 | 6.38 / 170.81 | 6.55 / 170.87 | 6.54 / 170.33 | 6.78 / 170.94 |
| Go2 / crouched | 4.81 / 185.75 | 6.30 / 170.13 | 6.53 / 171.00 | 6.65 / 172.06 | 6.79 / 171.37 |
| Panda / neutral | 3.40 / 144.77 | 13.39 / 137.81 | 14.00 / 138.89 | 13.62 / 140.11 | 14.52 / 140.32 |
| Talos / neutral | 15.47 / 611.12 | 20.88 / 562.78 | 21.71 / 564.66 | 21.16 / 560.37 | 22.03 / 565.88 |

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

| Model / pose | RNEA P / S / C | ABA P / S / C |
|---|---:|---:|
| Arm / neutral | 1.62x / 2.25x / 22.60x | 1.38x / 1.97x / 19.21x |
| A1 / neutral | 1.70x / 2.27x / 22.21x | 1.34x / 1.92x / 19.59x |
| G1 / neutral | 1.77x / 2.18x / 21.82x | 1.46x / 1.89x / 19.82x |
| Go2 / neutral | 1.62x / 2.27x / 22.07x | 1.32x / 1.94x / 19.54x |
| Go2 / standing | 1.70x / 2.23x / 21.90x | 1.33x / 1.92x / 19.39x |
| Go2 / crouched | 1.66x / 2.27x / 22.30x | 1.34x / 1.90x / 19.18x |
| Panda / neutral | 1.68x / 2.32x / 22.02x | 1.43x / 1.94x / 19.21x |
| Talos / neutral | 1.84x / 2.00x / 21.92x | 1.49x / 1.84x / 19.89x |

### Kinematics speed-ups: pose propagation

| Model / pose | FK P / S / C | Frame pose P / S / C | FK + frames P / S / C |
|---|---:|---:|---:|
| Arm / neutral | 0.77x / 1.75x / 21.86x | 1.67x / 3.01x / 12.94x | 0.82x / 1.81x / 20.99x |
| A1 / neutral | 0.79x / 2.21x / 27.16x | 1.17x / 2.74x / 19.81x | 0.94x / 2.33x / 23.01x |
| G1 / neutral | 0.84x / 2.09x / 26.67x | 1.30x / 2.30x / 19.69x | 1.07x / 2.07x / 23.35x |
| Go2 / neutral | 0.83x / 2.19x / 27.46x | 1.21x / 2.68x / 19.26x | 1.04x / 2.27x / 22.09x |
| Go2 / standing | 0.78x / 2.13x / 26.54x | 1.20x / 2.58x / 19.29x | 1.01x / 2.24x / 21.68x |
| Go2 / crouched | 0.79x / 2.20x / 27.15x | 1.22x / 2.64x / 18.95x | 1.03x / 2.29x / 21.83x |
| Panda / neutral | 0.86x / 2.07x / 22.88x | 1.28x / 3.27x / 19.07x | 1.05x / 2.37x / 20.52x |
| Talos / neutral | 0.96x / 2.03x / 27.00x | 1.38x / 2.11x / 20.22x | 1.16x / 2.00x / 23.43x |

### Kinematics speed-ups: motion propagation

| Model / pose | Body velocity P / S / C | Frame velocity all S / C | Frame velocity target P / S / C | Body acceleration P / S / C | Frame acceleration all S / C | Frame acceleration target P / S / C |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 0.98x / 1.85x / 19.28x | 4.59x / 17.52x | 1.00x / 4.50x / 18.17x | 1.21x / 2.10x / 22.97x | 4.64x / 17.51x | 1.00x / 4.52x / 18.07x |
| A1 / neutral | 0.84x / 2.19x / 22.32x | 2.20x / 22.31x | 1.00x / 4.67x / 18.20x | 1.11x / 2.27x / 23.35x | 2.26x / 22.04x | 1.00x / 4.67x / 18.22x |
| G1 / neutral | 0.97x / 2.00x / 22.70x | 1.95x / 22.73x | 0.99x / 4.62x / 18.25x | 1.26x / 2.11x / 23.65x | 1.95x / 22.66x | 1.00x / 4.57x / 18.05x |
| Go2 / neutral | 0.87x / 2.12x / 22.97x | 1.96x / 23.08x | 1.00x / 4.73x / 18.22x | 1.12x / 2.23x / 23.68x | 2.05x / 22.84x | 1.00x / 4.76x / 18.18x |
| Go2 / standing | 0.84x / 2.11x / 22.64x | 1.98x / 22.84x | 1.00x / 4.61x / 18.20x | 1.12x / 2.22x / 23.58x | 2.03x / 22.71x | 0.99x / 4.68x / 18.23x |
| Go2 / crouched | 0.84x / 2.13x / 23.02x | 2.00x / 23.12x | 0.99x / 4.55x / 18.22x | 1.13x / 2.20x / 23.39x | 2.03x / 22.93x | 1.00x / 4.62x / 18.18x |
| Panda / neutral | 1.00x / 2.06x / 19.73x | 2.30x / 20.92x | 1.00x / 4.46x / 18.22x | 1.24x / 2.23x / 22.16x | 2.38x / 21.12x | 1.00x / 4.51x / 18.10x |
| Talos / neutral | 1.04x / 1.93x / 23.12x | 1.88x / 22.41x | 0.97x / 4.64x / 18.65x | 1.32x / 1.95x / 23.28x | 1.93x / 22.38x | 0.99x / 4.73x / 17.69x |

### Kinematics speed-ups: Jacobians

| Model / pose | Tree P / S / C | Body J-L P / S / C | Body J-W P / S / C | Frame J-L P / S / C | Frame J-W P / S / C |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.14x / 4.81x / 23.39x | 0.77x / 1.75x / 23.36x | 0.86x / 1.92x / 24.86x | 0.75x / 1.79x / 23.62x | 0.84x / 1.93x / 24.78x |
| A1 / neutral | 1.15x / 4.35x / 20.21x | 0.77x / 1.83x / 24.78x | 0.83x / 1.91x / 25.96x | 0.73x / 1.81x / 24.96x | 0.80x / 1.97x / 25.42x |
| G1 / neutral | 1.26x / 3.77x / 19.89x | 0.76x / 1.46x / 23.18x | 0.87x / 1.57x / 24.78x | 0.75x / 1.45x / 23.46x | 0.86x / 1.58x / 24.79x |
| Go2 / neutral | 1.15x / 4.56x / 19.99x | 0.78x / 1.80x / 24.78x | 0.84x / 1.89x / 25.70x | 0.73x / 1.79x / 24.89x | 0.80x / 1.95x / 25.93x |
| Go2 / standing | 1.14x / 4.44x / 20.29x | 0.77x / 1.77x / 23.93x | 0.83x / 1.87x / 25.24x | 0.72x / 1.80x / 24.82x | 0.78x / 1.93x / 25.79x |
| Go2 / crouched | 1.08x / 4.63x / 21.18x | 0.77x / 1.80x / 24.65x | 0.83x / 1.91x / 25.83x | 0.73x / 1.82x / 24.72x | 0.79x / 1.96x / 26.16x |
| Panda / neutral | 1.10x / 4.41x / 21.56x | 0.74x / 1.94x / 25.15x | 0.92x / 2.06x / 26.73x | 0.72x / 1.94x / 25.29x | 0.89x / 2.09x / 26.31x |
| Talos / neutral | 1.29x / 2.71x / 20.53x | 0.78x / 1.42x / 23.97x | 0.92x / 1.55x / 25.74x | 0.78x / 1.40x / 23.82x | 0.92x / 1.53x / 25.26x |

## Interpretation

The main conclusions from this snapshot are:

- SIMD reduces compute time per robot relative to a single scalar call, by
  about 2x for RNEA and ABA (1.8-2.3x), for forward kinematics and frame
  poses (1.8-3.3x), and by about 1.4-2.1x for target Jacobians when both
  include the support-path FK. The exact factor depends on topology and output
  size. Only the cached tree computation reaches 2.7-4.8x, because it does the
  least work per robot. A 4-lane double pack cannot exceed 4x, and these
  kernels are memory-heavy, so well under 4x is expected.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing is much lower per robot at 4096 robots. The
  end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
- Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the Pinocchio reference rows in this particular
  build for the listed scalar dynamics (RNEA 1.6-1.8x, ABA 1.3-1.5x). Scalar
  forward kinematics is 4-23% slower than Pinocchio (0.77-0.96x) while frame
  poses are 1.2-1.7x faster, and scalar target Jacobians computed with the FK are
  slower than Pinocchio's (0.72-0.92x). Kinematics results vary by operation:
  cached/reference paths, frame output, and transfer/copy behavior can change
  which implementation is faster. The topology caveat above matters for all
  of these comparisons. A fair optimization comparison should also run both
  implementations with the same fixed-joint policy and, ideally, with CPU
  affinity and a controlled frequency governor.
- The SIMD run in this report is intentionally single-threaded. A separate
  threaded-SIMD study should vary robot count, packed width, and worker count;
  it should report both throughput and the cost of scheduling/thread startup.

## Reproducing the reported comparison

The host command below reproduces the fixed-joint policy used for this report:

```sh
./build-prebuilt-pinocchio/articulus_rnea_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000
```

Repeat the same option set for `articulus_aba_benchmark` and
`articulus_kinematics_benchmark`. For CUDA, use the same `--merge-fixed on`
option and keep the CUDA batch size large enough to amortize launch overhead.

To measure the cost and behavior of retaining the original URDF body graph,
repeat the runs with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.

For statistically stronger results, run each executable several times after a
single warm-up run, record the median and an interval (for example, the 10th
and 90th percentiles), and record CPU affinity, governor, GPU clocks, and
background load alongside the result.
