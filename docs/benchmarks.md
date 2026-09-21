# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-21
- Articulus revision: `067ab4d` plus the target-frame velocity/acceleration
  changes in the working tree
- Build directory: `build-prebuilt-pinocchio`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.59
- CUDA launch policy: automatic batch-aware block-size selection

The GPU was idle apart from the benchmark process at the time of the CUDA
run. GPU clocks reported immediately before the run were 210 MHz core and
405 MHz memory; these are included for provenance but should not be treated
as a performance target because clock state can change during a run.

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos. The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose.

The host command lines were:

```sh
./build-prebuilt-pinocchio/articulus_rnea_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000

./build-prebuilt-pinocchio/articulus_aba_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000

./build-prebuilt-pinocchio/articulus_kinematics_benchmark \
  --model all --pose all --merge-fixed on --robots 32 --threads 1 \
  --warmup 2000 --iterations 10000
```

The CUDA command line was:

```sh
./build-prebuilt-pinocchio/articulus_cuda_benchmark \
  --model all --pose all --merge-fixed on --robots 4096 \
  --warmup 200 --iterations 1000
```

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
| Arm / neutral | 438.89 / 423.08 | 395.84 | 196.25 / 202.54 | 728.81 |
| A1 / neutral | 738.77 / 732.07 | 667.50 | 336.64 / 339.16 | 1242.36 |
| G1 / neutral | 1379.62 / 1319.92 | 1237.13 | 642.69 / 657.75 | 2424.46 |
| Go2 / neutral | 729.32 / 722.47 | 668.11 | 337.27 / 345.41 | 1225.46 |
| Go2 / standing | 737.13 / 725.07 | 652.93 | 336.01 / 345.29 | 1242.16 |
| Go2 / crouched | 726.46 / 719.27 | 669.65 | 337.31 / 340.65 | 1246.63 |
| Panda / neutral | 554.76 / 531.31 | 501.26 | 234.43 / 240.82 | 907.84 |
| Talos / neutral | 2576.31 / 2473.68 | 2296.36 | 1265.79 / 1303.85 | 4749.10 |

## ABA

| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1157.82 / 1106.62 | 1111.46 | 595.31 / 602.39 | 1555.50 |
| A1 / neutral | 1909.47 / 1893.09 | 1857.97 | 1007.83 / 1017.43 | 2465.95 |
| G1 / neutral | 3534.91 / 3559.78 | 3578.93 | 1901.68 / 1959.89 | 5158.94 |
| Go2 / neutral | 1853.46 / 1842.05 | 1858.98 | 986.51 / 1016.57 | 2472.88 |
| Go2 / standing | 1918.91 / 1900.13 | 1854.19 | 994.51 / 1001.11 | 2454.29 |
| Go2 / crouched | 1845.19 / 1865.56 | 1871.63 | 990.88 / 1022.29 | 2507.93 |
| Panda / neutral | 1413.98 / 1366.99 | 1378.18 | 746.22 / 753.98 | 1975.69 |
| Talos / neutral | 6868.67 / 6872.04 | 6853.80 | 3782.45 / 3850.22 | 10162.03 |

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

**The Jacobian tables in this snapshot predate that fix.** Their SIMD and CUDA
"compute" cells are cached-pose numbers, set against scalar and Pinocchio cells that
include the FK, so they overstate the SIMD and CUDA advantage. Re-measured
like-for-like (single runs, so treat them as indicative): the scalar-to-SIMD
body-Jacobian speed-up is about 1.8x on Go2 (it was reported as 4-5x) and about 1.3x
on Talos, and the CUDA Go2 body Jacobian is about 10 ns/robot with the FK (2 ns
cached). The tables will be regenerated with repeated runs; until then, use these
ratios rather than the Jacobian columns.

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
| Arm / neutral | 196.05 / 204.90 | 105.34 / 157.06 | 148.63 | 11.00 / 217.64 | 3.56 / 129.52 | 18.32 | 210.82 / 209.63 | 113.34 / 193.82 | 168.18 |
| A1 / neutral | 490.29 / 502.22 | 177.36 / 261.35 | 308.05 | 289.91 / 835.19 | 108.93 / 658.49 | 340.32 | 798.70 / 819.64 | 302.90 / 778.70 | 646.87 |
| G1 / neutral | 876.16 / 935.13 | 354.64 / 498.88 | 602.29 | 576.54 / 1621.88 | 245.86 / 1348.31 | 759.14 | 1455.59 / 1601.18 | 624.12 / 1550.98 | 1368.36 |
| Go2 / neutral | 490.33 / 495.40 | 178.43 / 256.62 | 318.12 | 454.00 / 1020.66 | 168.65 / 915.34 | 547.50 | 927.41 / 1003.18 | 366.81 / 1030.60 | 864.65 |
| Go2 / standing | 489.14 / 487.39 | 180.89 / 252.83 | 301.49 | 440.31 / 1030.00 | 169.27 / 927.75 | 559.84 | 913.35 / 977.22 | 374.80 / 1034.83 | 867.45 |
| Go2 / crouched | 495.94 / 522.27 | 177.67 / 252.40 | 314.73 | 454.09 / 1013.75 | 169.54 / 928.78 | 564.09 | 923.45 / 1004.85 | 371.59 / 1039.18 | 872.04 |
| Panda / neutral | 315.70 / 324.55 | 118.90 / 178.82 | 236.42 | 192.29 / 536.45 | 57.37 / 420.17 | 253.15 | 504.59 / 528.33 | 188.16 / 500.79 | 458.56 |
| Talos / neutral | 1702.30 / 1763.34 | 657.07 / 972.68 | 1304.85 | 961.41 / 2884.14 | 438.86 / 2303.10 | 1339.40 | 2702.76 / 2844.62 | 1138.56 / 2694.04 | 2715.43 |

### Body/frame velocities and accelerations

| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 262.12 / 270.86 | 140.36 / 172.90 | 252.41 | 10.49 / 278.65 | 2.53 / 157.09 | 10.75 / 268.05 | 2.53 / 154.99 | 10.80 | 351.03 / 359.17 | 166.19 / 200.80 | 425.91 | 10.54 / 465.59 | 2.43 / 184.94 | 10.57 / 378.50 | 2.51 / 187.45 | 10.67 |
| A1 / neutral | 519.04 / 540.94 | 232.44 / 275.29 | 415.55 | 190.48 / 821.00 | 81.72 / 458.83 | 10.61 / 545.31 | 2.39 / 245.13 | 10.66 | 738.23 / 642.32 | 281.52 / 333.34 | 692.36 | 187.44 / 974.74 | 82.75 / 505.86 | 10.83 / 656.14 | 2.47 / 296.86 | 10.65 |
| G1 / neutral | 876.32 / 907.80 | 455.66 / 545.88 | 862.62 | 359.90 / 1465.02 | 189.24 / 936.23 | 10.50 / 883.41 | 2.40 / 476.26 | 10.67 | 1313.45 / 1138.57 | 550.83 / 634.99 | 1449.92 | 363.71 / 1710.36 | 185.44 / 1032.57 | 10.47 / 1130.35 | 2.50 / 570.04 | 10.66 |
| Go2 / neutral | 496.57 / 506.49 | 238.57 / 273.23 | 428.17 | 274.31 / 918.24 | 144.43 / 581.51 | 10.64 / 517.97 | 2.43 / 241.22 | 10.65 | 718.45 / 628.94 | 281.66 / 327.16 | 698.20 | 286.20 / 1047.24 | 140.47 / 631.83 | 10.79 / 633.60 | 2.43 / 298.63 | 10.64 |
| Go2 / standing | 485.37 / 495.54 | 238.56 / 286.50 | 415.00 | 278.63 / 915.39 | 146.25 / 584.72 | 10.82 / 504.84 | 3.14 / 248.87 | 10.91 | 710.97 / 631.80 | 279.11 / 331.56 | 707.19 | 277.46 / 1036.18 | 140.51 / 642.86 | 10.83 / 633.52 | 2.44 / 298.00 | 10.86 |
| Go2 / crouched | 501.63 / 514.76 | 231.49 / 278.04 | 429.47 | 275.20 / 903.46 | 144.35 / 602.91 | 10.64 / 505.47 | 3.10 / 249.24 | 10.96 | 715.50 / 626.52 | 290.44 / 336.01 | 717.78 | 275.51 / 1055.61 | 141.73 / 646.39 | 10.66 / 635.97 | 2.53 / 300.01 | 10.85 |
| Panda / neutral | 335.20 / 344.33 | 161.79 / 198.15 | 330.42 | 123.53 / 526.48 | 56.70 / 301.49 | 10.65 / 347.00 | 2.57 / 176.12 | 10.89 | 504.72 / 449.73 | 203.76 / 234.38 | 551.49 | 121.77 / 653.15 | 52.09 / 337.28 | 10.49 / 450.51 | 2.40 / 211.68 | 10.88 |
| Talos / neutral | 1699.29 / 1746.48 | 877.43 / 1074.07 | 1788.96 | 584.34 / 2694.79 | 305.56 / 1678.98 | 10.86 / 1731.05 | 2.49 / 944.64 | 10.89 | 2499.10 / 2168.74 | 1079.29 / 1267.48 | 2844.18 | 584.91 / 3112.75 | 303.16 / 1868.87 | 10.80 / 2143.34 | 2.56 / 1132.07 | 10.91 |

### Jacobians

| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 59.87 / 250.00 | 12.45 / 131.54 | 190.38 / 62.39 | 245.76 / 248.77 | 30.03 / 173.52 | 214.78 | 262.36 / 266.56 | 33.68 / 177.20 | 265.07 | 252.49 / 257.10 | 30.78 / 177.50 | 213.07 | 279.16 / 272.57 | 35.15 / 183.19 | 263.56 |
| A1 / neutral | 97.30 / 594.30 | 21.27 / 211.73 | 347.87 / 108.21 | 146.03 / 148.95 | 26.88 / 111.10 | 120.36 | 154.14 / 157.39 | 28.03 / 113.34 | 143.70 | 150.71 / 153.92 | 27.48 / 113.63 | 121.42 | 157.81 / 161.97 | 29.31 / 115.68 | 139.77 |
| G1 / neutral | 171.36 / 1054.41 | 44.57 / 424.25 | 697.86 / 210.77 | 244.89 / 247.97 | 76.69 / 223.96 | 204.87 | 263.26 / 262.27 | 78.27 / 223.87 | 267.32 | 250.86 / 255.79 | 75.69 / 221.62 | 212.59 | 265.16 / 270.50 | 79.68 / 226.28 | 257.85 |
| Go2 / neutral | 106.16 / 573.67 | 21.18 / 204.29 | 361.84 / 110.01 | 142.51 / 149.16 | 25.72 / 111.86 | 118.01 | 149.23 / 152.57 | 27.61 / 113.44 | 143.22 | 148.31 / 151.79 | 27.29 / 112.94 | 122.53 | 155.76 / 160.06 | 29.78 / 114.84 | 139.33 |
| Go2 / standing | 92.06 / 569.05 | 20.98 / 211.84 | 350.85 / 110.17 | 138.70 / 145.49 | 25.31 / 111.69 | 118.93 | 145.73 / 148.75 | 28.30 / 113.60 | 143.05 | 145.20 / 148.81 | 27.54 / 115.17 | 121.44 | 152.43 / 158.97 | 28.99 / 116.17 | 139.63 |
| Go2 / crouched | 92.07 / 577.15 | 20.91 / 210.10 | 359.70 / 110.60 | 138.72 / 142.22 | 25.65 / 111.89 | 120.97 | 145.82 / 150.29 | 27.59 / 116.43 | 146.63 | 144.90 / 149.49 | 28.53 / 114.83 | 124.19 | 152.05 / 161.30 | 30.47 / 118.95 | 142.73 |
| Panda / neutral | 68.84 / 379.77 | 15.81 / 146.30 | 253.63 / 80.99 | 303.15 / 301.25 | 35.52 / 207.26 | 250.92 | 315.67 / 318.65 | 40.83 / 204.21 | 341.52 | 303.11 / 305.97 | 36.20 / 202.73 | 251.40 | 322.85 / 326.11 | 42.99 / 211.60 | 337.07 |
| Talos / neutral | 328.92 / 2071.58 | 115.94 / 851.04 | 1445.26 / 413.60 | 459.04 / 467.33 | 158.49 / 433.67 | 394.88 | 488.37 / 494.22 | 161.85 / 440.01 | 535.68 | 463.81 / 475.36 | 161.85 / 442.19 | 405.67 | 493.69 / 502.02 | 167.45 / 448.60 | 523.13 |

## CUDA results

CUDA values use 4096 robots. Every CUDA cell is `compute / end-to-end` in
nanoseconds per robot. End-to-end values include batch transfers and are
therefore not expected to track compute-only values when the algorithm is
small or the model has many output quantities.

### Dynamics

| Model / pose | RNEA | ABA |
|---|---:|---:|
| Arm / neutral | 22.77 / 72.18 | 61.34 / 127.10 |
| A1 / neutral | 35.72 / 127.53 | 104.06 / 211.94 |
| G1 / neutral | 67.99 / 230.93 | 195.94 / 394.30 |
| Go2 / neutral | 33.58 / 115.87 | 96.99 / 198.38 |
| Go2 / standing | 33.67 / 140.83 | 110.43 / 258.34 |
| Go2 / crouched | 34.36 / 115.95 | 100.41 / 197.86 |
| Panda / neutral | 25.05 / 87.80 | 73.88 / 148.97 |
| Talos / neutral | 120.05 / 408.44 | 359.34 / 720.17 |

### Forward kinematics and frame poses

| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 9.34 / 195.82 | 0.85 / 72.84 | 10.51 / 216.82 |
| A1 / neutral | 15.36 / 302.37 | 16.15 / 737.71 | 31.91 / 1002.93 |
| G1 / neutral | 27.64 / 533.55 | 31.99 / 1421.30 | 57.72 / 1837.39 |
| Go2 / neutral | 14.78 / 285.05 | 23.93 / 1032.34 | 38.79 / 1343.94 |
| Go2 / standing | 14.64 / 341.23 | 38.19 / 1374.13 | 38.70 / 1265.03 |
| Go2 / crouched | 14.58 / 285.43 | 23.64 / 1020.84 | 38.10 / 1226.59 |
| Panda / neutral | 10.99 / 218.97 | 10.25 / 468.21 | 21.33 / 631.89 |
| Talos / neutral | 49.74 / 944.28 | 47.30 / 2233.92 | 95.87 / 2912.33 |

### Body/frame velocities and accelerations

| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 14.17 / 132.91 | 0.61 / 65.60 | 0.61 / 64.35 | 16.34 / 136.78 | 0.90 / 70.62 | 0.61 / 68.37 |
| A1 / neutral | 23.54 / 245.56 | 9.15 / 523.31 | 0.58 / 98.31 | 29.20 / 214.65 | 9.06 / 519.71 | 0.63 / 103.90 |
| G1 / neutral | 44.22 / 342.38 | 16.34 / 978.48 | 0.61 / 161.91 | 48.44 / 351.96 | 16.18 / 969.69 | 0.61 / 171.99 |
| Go2 / neutral | 22.14 / 195.74 | 13.45 / 708.51 | 0.65 / 95.42 | 26.78 / 205.86 | 12.28 / 716.80 | 0.64 / 98.92 |
| Go2 / standing | 29.58 / 194.76 | 12.42 / 709.92 | 0.61 / 96.55 | 27.75 / 209.85 | 13.66 / 716.07 | 0.60 / 99.07 |
| Go2 / crouched | 23.12 / 194.75 | 12.43 / 706.12 | 0.60 / 94.57 | 27.54 / 203.08 | 12.28 / 704.71 | 0.59 / 98.49 |
| Panda / neutral | 16.78 / 158.84 | 5.90 / 329.09 | 0.62 / 80.78 | 20.82 / 159.52 | 5.96 / 324.77 | 0.61 / 77.26 |
| Talos / neutral | 74.36 / 654.12 | 26.18 / 1579.70 | 0.62 / 286.62 | 91.29 / 653.41 | 26.21 / 1580.82 | 0.62 / 304.35 |

### Jacobians

| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.50 / 122.96 | 2.10 / 125.43 | 13.65 / 124.40 | 13.19 / 129.10 | 14.62 / 126.71 |
| A1 / neutral | 4.94 / 197.33 | 1.52 / 183.60 | 7.04 / 187.25 | 7.38 / 186.84 | 7.05 / 184.39 |
| G1 / neutral | 8.52 / 333.82 | 3.87 / 307.15 | 12.21 / 307.21 | 11.89 / 307.85 | 12.36 / 307.39 |
| Go2 / neutral | 4.83 / 185.64 | 1.53 / 175.04 | 6.68 / 176.30 | 6.73 / 179.26 | 6.99 / 175.41 |
| Go2 / standing | 4.85 / 185.89 | 1.53 / 169.23 | 6.59 / 171.19 | 6.59 / 172.00 | 7.08 / 174.82 |
| Go2 / crouched | 4.86 / 184.54 | 1.53 / 168.85 | 6.62 / 170.32 | 6.62 / 171.01 | 6.86 / 172.95 |
| Panda / neutral | 3.61 / 145.56 | 2.67 / 139.18 | 14.08 / 140.43 | 13.68 / 140.11 | 14.43 / 145.08 |
| Talos / neutral | 15.48 / 619.24 | 6.80 / 568.10 | 22.13 / 572.69 | 21.55 / 573.90 | 22.27 / 565.97 |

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
| Arm / neutral | 1.66x / 2.24x / 19.27x | 1.34x / 1.94x / 18.88x |
| A1 / neutral | 1.68x / 2.19x / 20.68x | 1.29x / 1.89x / 18.35x |
| G1 / neutral | 1.76x / 2.15x / 20.29x | 1.46x / 1.86x / 18.04x |
| Go2 / neutral | 1.68x / 2.16x / 21.72x | 1.33x / 1.88x / 19.11x |
| Go2 / standing | 1.69x / 2.19x / 21.89x | 1.28x / 1.93x / 17.38x |
| Go2 / crouched | 1.72x / 2.15x / 21.14x | 1.36x / 1.86x / 18.38x |
| Panda / neutral | 1.64x / 2.37x / 22.15x | 1.40x / 1.89x / 19.14x |
| Talos / neutral | 1.84x / 2.04x / 21.46x | 1.48x / 1.82x / 19.11x |

### Kinematics speed-ups: pose propagation

| Model / pose | FK P / S / C | Frame pose P / S / C | FK + frames P / S / C |
|---|---:|---:|---:|
| Arm / neutral | 0.76x / 1.86x / 20.99x | 1.67x / 3.09x / 12.94x | 0.80x / 1.86x / 20.06x |
| A1 / neutral | 0.63x / 2.76x / 31.92x | 1.17x / 2.66x / 17.95x | 0.81x / 2.64x / 25.03x |
| G1 / neutral | 0.69x / 2.47x / 31.70x | 1.32x / 2.34x / 18.02x | 0.94x / 2.33x / 25.22x |
| Go2 / neutral | 0.65x / 2.75x / 33.18x | 1.21x / 2.69x / 18.97x | 0.93x / 2.53x / 23.91x |
| Go2 / standing | 0.62x / 2.70x / 33.41x | 1.27x / 2.60x / 11.53x | 0.95x / 2.44x / 23.60x |
| Go2 / crouched | 0.63x / 2.79x / 34.02x | 1.24x / 2.68x / 19.21x | 0.94x / 2.49x / 24.24x |
| Panda / neutral | 0.75x / 2.66x / 28.73x | 1.32x / 3.35x / 18.76x | 0.91x / 2.68x / 23.66x |
| Talos / neutral | 0.77x / 2.59x / 34.22x | 1.39x / 2.19x / 20.33x | 1.00x / 2.37x / 28.19x |

### Kinematics speed-ups: motion propagation

| Model / pose | Body velocity P / S / C | Frame velocity all S / C | Frame velocity target P / S / C | Body acceleration P / S / C | Frame acceleration all S / C | Frame acceleration target P / S / C |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 0.96x / 1.87x / 18.50x | 4.15x / 17.20x | 1.00x / 4.25x / 17.62x | 1.21x / 2.11x / 21.48x | 4.34x / 11.71x | 1.01x / 4.21x / 17.33x |
| A1 / neutral | 0.80x / 2.23x / 22.05x | 2.33x / 20.82x | 1.00x / 4.44x / 18.29x | 0.94x / 2.62x / 25.28x | 2.27x / 20.69x | 0.98x / 4.38x / 17.19x |
| G1 / neutral | 0.98x / 1.92x / 19.82x | 1.90x / 22.03x | 1.02x / 4.38x / 17.21x | 1.10x / 2.38x / 27.11x | 1.96x / 22.48x | 1.02x / 4.19x / 17.16x |
| Go2 / neutral | 0.86x / 2.08x / 22.43x | 1.90x / 20.39x | 1.00x / 4.38x / 16.37x | 0.97x / 2.55x / 26.83x | 2.04x / 23.31x | 0.99x / 4.44x / 16.86x |
| Go2 / standing | 0.86x / 2.03x / 16.41x | 1.91x / 22.43x | 1.01x / 3.45x / 17.74x | 0.99x / 2.55x / 25.62x | 1.97x / 20.31x | 1.00x / 4.44x / 18.05x |
| Go2 / crouched | 0.86x / 2.17x / 21.70x | 1.91x / 22.14x | 1.03x / 3.43x / 17.73x | 1.00x / 2.46x / 25.98x | 1.94x / 22.44x | 1.02x / 4.21x / 18.07x |
| Panda / neutral | 0.99x / 2.07x / 19.98x | 2.18x / 20.94x | 1.02x / 4.14x / 17.18x | 1.09x / 2.48x / 24.24x | 2.34x / 20.43x | 1.04x / 4.37x / 17.20x |
| Talos / neutral | 1.05x / 1.94x / 22.85x | 1.91x / 22.32x | 1.00x / 4.36x / 17.52x | 1.14x / 2.32x / 27.38x | 1.93x / 22.32x | 1.01x / 4.22x / 17.42x |

### Kinematics speed-ups: Jacobians

| Model / pose | Tree P / S / C | Body J-L P / S / C | Body J-W P / S / C | Frame J-L P / S / C | Frame J-W P / S / C |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.04x / 4.81x / 23.95x | 0.87x / 8.18x / 117.03x | 1.01x / 7.79x / 19.22x | 0.84x / 8.20x / 19.14x | 0.94x / 7.94x / 19.09x |
| A1 / neutral | 1.11x / 4.57x / 19.70x | 0.82x / 5.43x / 96.07x | 0.93x / 5.50x / 21.89x | 0.81x / 5.48x / 20.42x | 0.89x / 5.38x / 22.38x |
| G1 / neutral | 1.23x / 3.84x / 20.11x | 0.84x / 3.19x / 63.28x | 1.02x / 3.36x / 21.56x | 0.85x / 3.31x / 21.10x | 0.97x / 3.33x / 21.45x |
| Go2 / neutral | 1.04x / 5.01x / 21.98x | 0.83x / 5.54x / 93.14x | 0.96x / 5.40x / 22.34x | 0.83x / 5.43x / 22.04x | 0.89x / 5.23x / 22.28x |
| Go2 / standing | 1.20x / 4.39x / 18.98x | 0.86x / 5.48x / 90.65x | 0.98x / 5.15x / 22.11x | 0.84x / 5.27x / 22.03x | 0.92x / 5.26x / 21.53x |
| Go2 / crouched | 1.20x / 4.40x / 18.94x | 0.87x / 5.41x / 90.67x | 1.01x / 5.29x / 22.03x | 0.86x / 5.08x / 21.89x | 0.94x / 4.99x / 22.16x |
| Panda / neutral | 1.18x / 4.35x / 19.07x | 0.83x / 8.53x / 113.54x | 1.08x / 7.73x / 22.42x | 0.83x / 8.37x / 22.16x | 1.04x / 7.51x / 22.37x |
| Talos / neutral | 1.26x / 2.84x / 21.25x | 0.86x / 2.90x / 67.51x | 1.10x / 3.02x / 22.07x | 0.87x / 2.87x / 21.52x | 1.06x / 2.95x / 22.17x |

## Interpretation

The main conclusions from this snapshot are:

- SIMD reduces compute time per robot substantially relative to a single
  scalar call. The reduction is particularly visible in RNEA, ABA, and the
  body Jacobian paths, although the exact factor depends on topology and
  output size.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing is much lower per robot at 4096 robots. The
  end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
- Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the Pinocchio reference rows in this particular
  build for the listed scalar dynamics. Kinematics results vary by operation:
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
