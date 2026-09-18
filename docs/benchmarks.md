# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-18
- Articulus revision: `7dd49b6`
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
  --warmup 1000 --iterations 5000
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

The benchmark now labels the original full propagation rows
`FrameVelAll`/`FrameAccAll` and adds `FrameVelTarget`/`FrameAccTarget` for the
target-specific CPU-versus-Pinocchio comparison. The full matrix below is the
baseline snapshot collected before those target rows were added; the first
target-path spot check after the change was:

| Model / pose | Articulus FrameVelTarget | Pinocchio FrameVelTarget | Articulus FrameAccTarget | Pinocchio FrameAccTarget |
|---|---:|---:|---:|---:|
| A1 / neutral | 10.17 ns | 16.05 ns | 10.44 ns | 16.35 ns |

This gives target-frame speed-ups of `1.58x` for velocity and `1.57x` for
acceleration in that spot check. A complete post-change matrix should be
collected before using target-frame values for final cross-robot conclusions.

## RNEA

| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 432.54 / 444.46 | 435.27 | 185.83 / 189.02 | 688.34 |
| A1 / neutral | 748.36 / 761.97 | 751.58 | 302.76 / 307.91 | 1192.83 |
| G1 / neutral | 1393.27 / 1389.42 | 1390.86 | 597.42 / 615.28 | 2362.51 |
| Go2 / neutral | 726.77 / 766.15 | 756.15 | 312.34 / 318.09 | 1154.32 |
| Go2 / standing | 729.07 / 736.54 | 731.84 | 312.09 / 313.29 | 1189.02 |
| Go2 / crouched | 737.11 / 743.92 | 737.91 | 316.48 / 318.81 | 1201.67 |
| Panda / neutral | 525.67 / 526.88 | 534.36 | 214.08 / 221.41 | 884.64 |
| Talos / neutral | 2579.46 / 2650.01 | 2594.88 | 1211.23 / 1228.08 | 4601.71 |

## ABA

| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 1143.49 / 1148.83 | 1117.17 | 530.55 / 536.85 | 1451.68 |
| A1 / neutral | 1993.52 / 2016.86 | 1914.15 | 934.30 / 919.68 | 2387.07 |
| G1 / neutral | 3587.76 / 3602.14 | 3592.57 | 1793.29 / 1830.54 | 5077.67 |
| Go2 / neutral | 1900.81 / 1899.50 | 1950.21 | 900.13 / 910.39 | 2372.39 |
| Go2 / standing | 1881.45 / 1863.77 | 1897.07 | 906.72 / 907.37 | 2333.42 |
| Go2 / crouched | 1875.93 / 1927.51 | 1902.85 | 903.84 / 918.84 | 2372.55 |
| Panda / neutral | 1417.79 / 1426.47 | 1397.76 | 695.08 / 699.56 | 1918.80 |
| Talos / neutral | 6919.47 / 6872.31 | 6818.51 | 3553.61 / 3599.78 | 9664.80 |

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
identity body frame) and both tool-frame rows. They no longer call
Pinocchio's full-tree `computeJointJacobians`; that function is retained only
for the explicitly labeled tree rows.

There is one important granularity caveat for the frame-motion rows. Articulus
`update_frame_velocities` and `update_frame_accelerations` update every
registered frame, while the Pinocchio rows currently time one
`getFrameVelocity` or `getFrameAcceleration` query for the selected target
frame after body kinematics are cached. Consequently, the Pinocchio values for
frame velocity/acceleration are target-query timings, not all-frame update
timings. Articulus SIMD/CUDA comparisons remain all-frame comparisons; the
Pinocchio scalar comparison for these two families should not be interpreted
as a like-for-like speed-up.

### Forward kinematics and frame poses

| Model / pose | CPU FK | SIMD FK | Pinocchio FK | CPU frame pose | SIMD frame pose | Pinocchio frame pose | CPU FK + frames | SIMD FK + frames | Pinocchio FK + frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 192.40 / 195.74 | 109.56 / 161.75 | 140.85 | 12.25 / 208.11 | 3.35 / 123.69 | 6.40 | 198.90 / 209.06 | 113.33 / 167.14 | 148.82 |
| A1 / neutral | 342.28 / 353.21 | 170.94 / 247.36 | 304.77 | 285.47 / 664.42 | 114.52 / 555.88 | 200.21 | 625.31 / 694.79 | 290.56 / 632.42 | 508.20 |
| G1 / neutral | 594.16 / 619.21 | 319.99 / 482.22 | 581.15 | 567.49 / 1277.22 | 261.33 / 1138.48 | 459.30 | 1166.59 / 1287.67 | 610.50 / 1288.68 | 1026.41 |
| Go2 / neutral | 328.69 / 341.21 | 174.06 / 247.02 | 315.41 | 421.07 / 829.33 | 181.27 / 760.15 | 321.05 | 768.81 / 825.73 | 373.25 / 840.75 | 682.41 |
| Go2 / standing | 327.94 / 331.59 | 169.11 / 251.69 | 295.60 | 419.49 / 819.48 | 188.00 / 754.86 | 341.63 | 755.36 / 836.86 | 372.61 / 836.98 | 636.24 |
| Go2 / crouched | 344.57 / 358.36 | 175.11 / 249.74 | 301.44 | 435.39 / 850.13 | 181.91 / 769.90 | 323.95 | 769.93 / 867.23 | 379.03 / 846.69 | 639.55 |
| Panda / neutral | 228.37 / 216.40 | 116.34 / 171.86 | 203.57 | 183.99 / 426.05 | 65.02 / 347.98 | 141.51 | 393.82 / 409.05 | 186.80 / 405.81 | 358.71 |
| Talos / neutral | 1164.46 / 1209.39 | 633.35 / 944.85 | 1243.68 | 907.03 / 2283.83 | 447.60 / 1948.31 | 786.87 | 2087.83 / 2354.41 | 1115.94 / 2217.66 | 2085.11 |

### Body/frame velocities and accelerations

| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 276.99 / 279.60 | 141.82 / 167.96 | 244.93 | 11.43 / 289.95 | 1.64 / 154.24 | 15.54 | 343.23 / 341.54 | 165.35 / 209.34 | 470.82 | 10.07 / 345.57 | 1.51 / 230.31 | 16.39 |
| A1 / neutral | 466.99 / 474.82 | 228.54 / 273.60 | 405.71 | 179.02 / 661.19 | 55.77 / 551.40 | 15.84 | 590.65 / 591.01 | 274.77 / 337.85 | 681.89 | 178.04 / 780.33 | 55.39 / 610.52 | 15.72 |
| G1 / neutral | 809.56 / 820.30 | 439.27 / 545.56 | 830.13 | 353.25 / 1245.82 | 153.53 / 1167.18 | 20.34 | 1029.17 / 1096.50 | 525.79 / 673.00 | 1398.57 | 343.78 / 1478.29 | 143.12 / 1258.41 | 18.89 |
| Go2 / neutral | 467.58 / 469.12 | 227.91 / 287.90 | 410.55 | 290.62 / 777.71 | 109.39 / 736.39 | 15.40 | 564.40 / 579.92 | 275.04 / 343.02 | 695.59 | 270.08 / 888.69 | 102.77 / 791.90 | 15.51 |
| Go2 / standing | 457.04 / 456.92 | 226.79 / 284.04 | 410.39 | 268.60 / 756.06 | 106.37 / 738.93 | 16.04 | 575.86 / 570.88 | 272.46 / 348.14 | 702.18 | 271.73 / 882.83 | 102.48 / 803.35 | 15.82 |
| Go2 / crouched | 482.31 / 486.40 | 232.38 / 281.21 | 404.47 | 269.75 / 779.84 | 102.01 / 729.19 | 15.51 | 612.51 / 608.85 | 275.07 / 345.11 | 670.65 | 284.59 / 883.15 | 101.95 / 816.38 | 15.40 |
| Panda / neutral | 295.03 / 304.06 | 159.40 / 198.39 | 306.61 | 115.91 / 422.35 | 34.92 / 363.97 | 15.40 | 398.87 / 429.38 | 193.66 / 245.24 | 523.12 | 115.88 / 562.86 | 35.07 / 408.86 | 15.40 |
| Talos / neutral | 1584.79 / 1602.77 | 875.53 / 1044.45 | 1738.53 | 561.46 / 2288.21 | 252.64 / 2003.07 | 16.04 | 1951.69 / 2070.94 | 1069.84 / 1323.30 | 2711.64 | 567.18 / 2692.36 | 253.93 / 2210.75 | 15.72 |

### Jacobians

| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 59.46 / 221.61 | 14.55 / 125.98 | 205.97 / 63.23 | 302.78 / 308.48 | 35.70 / 163.63 | 265.81 | 302.71 / 304.49 | 39.38 / 167.92 | 204.13 | 338.54 / 340.25 | 39.24 / 171.58 | 211.36 | 373.76 / 375.93 | 43.29 / 176.36 | 196.81 |
| A1 / neutral | 96.96 / 437.40 | 25.52 / 204.99 | 339.76 / 104.93 | 173.76 / 168.42 | 29.08 / 103.84 | 114.82 | 160.57 / 162.47 | 31.17 / 105.87 | 98.26 | 200.52 / 202.43 | 30.71 / 106.45 | 114.94 | 250.80 / 252.63 | 34.43 / 111.05 | 98.25 |
| G1 / neutral | 204.04 / 767.90 | 51.57 / 411.88 | 660.14 / 197.44 | 288.80 / 298.25 | 80.81 / 217.49 | 200.48 | 277.11 / 279.86 | 83.74 / 222.00 | 191.89 | 351.99 / 355.19 | 83.46 / 225.20 | 212.29 | 435.81 / 459.56 | 87.05 / 226.06 | 195.19 |
| Go2 / neutral | 100.95 / 436.57 | 25.40 / 217.82 | 375.21 / 106.53 | 166.06 / 168.23 | 29.74 / 104.67 | 116.65 | 160.09 / 162.07 | 30.89 / 106.24 | 98.93 | 199.99 / 202.66 | 31.38 / 104.57 | 113.45 | 252.91 / 250.66 | 32.74 / 106.18 | 98.18 |
| Go2 / standing | 97.23 / 432.79 | 25.64 / 210.97 | 347.16 / 104.91 | 167.65 / 169.94 | 28.33 / 102.55 | 123.61 | 157.45 / 159.49 | 30.11 / 104.37 | 94.84 | 197.43 / 199.57 | 32.54 / 105.26 | 111.85 | 247.67 / 249.64 | 32.48 / 108.05 | 98.47 |
| Go2 / crouched | 96.85 / 437.77 | 26.53 / 208.22 | 337.04 / 102.83 | 164.30 / 169.94 | 29.48 / 101.11 | 112.44 | 158.46 / 160.63 | 31.07 / 102.72 | 93.92 | 201.90 / 201.52 | 30.42 / 103.43 | 110.29 | 248.60 / 251.66 | 33.43 / 105.36 | 93.93 |
| Panda / neutral | 75.58 / 284.43 | 18.91 / 143.01 | 239.28 / 93.98 | 349.57 / 409.09 | 41.39 / 182.74 | 247.96 | 334.84 / 337.21 | 47.30 / 185.25 | 236.05 | 406.41 / 386.84 | 47.73 / 187.08 | 237.68 | 427.46 / 430.65 | 52.91 / 191.71 | 232.79 |
| Talos / neutral | 339.74 / 1455.36 | 122.98 / 836.48 | 1404.12 / 384.51 | 513.66 / 533.28 | 158.08 / 415.11 | 377.07 | 512.29 / 501.57 | 162.76 / 422.95 | 346.95 | 670.35 / 640.16 | 160.56 / 427.87 | 381.40 | 812.62 / 796.51 | 168.52 / 436.57 | 353.90 |

## CUDA results

CUDA values use 4096 robots. Every CUDA cell is `compute / end-to-end` in
nanoseconds per robot. End-to-end values include batch transfers and are
therefore not expected to track compute-only values when the algorithm is
small or the model has many output quantities.

### Dynamics

| Model / pose | RNEA | ABA |
|---|---:|---:|
| Arm / neutral | 18.81 / 68.82 | 74.39 / 136.39 |
| A1 / neutral | 30.45 / 111.16 | 124.50 / 224.18 |
| G1 / neutral | 56.95 / 206.36 | 234.85 / 420.83 |
| Go2 / neutral | 30.87 / 111.52 | 125.18 / 224.84 |
| Go2 / standing | 30.99 / 111.38 | 124.30 / 223.85 |
| Go2 / crouched | 31.09 / 111.69 | 125.19 / 224.67 |
| Panda / neutral | 23.29 / 85.14 | 94.38 / 171.19 |
| Talos / neutral | 107.85 / 371.35 | 443.57 / 773.79 |

### Forward kinematics and frame poses

| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 10.98 / 185.51 | 0.92 / 71.22 | 12.00 / 209.67 |
| A1 / neutral | 17.03 / 284.96 | 15.97 / 701.79 | 33.15 / 910.26 |
| G1 / neutral | 30.47 / 512.85 | 32.13 / 1373.87 | 62.20 / 1749.32 |
| Go2 / neutral | 17.42 / 286.26 | 25.58 / 1023.52 | 43.10 / 1231.44 |
| Go2 / standing | 17.36 / 285.31 | 25.62 / 1022.97 | 42.99 / 1231.84 |
| Go2 / crouched | 17.41 / 285.40 | 25.57 / 1021.44 | 43.09 / 1234.00 |
| Panda / neutral | 13.22 / 220.88 | 10.73 / 468.33 | 23.96 / 631.85 |
| Talos / neutral | 55.60 / 932.64 | 49.57 / 2220.08 | 104.94 / 2901.63 |

### Body/frame velocities and accelerations

| Model / pose | Body velocity | Frame velocity all | Body acceleration | Frame acceleration all |
|---|---:|---:|---:|---:|
| Arm / neutral | 11.97 / 124.51 | 0.61 / 61.96 | 14.15 / 126.32 | 0.61 / 63.82 |
| A1 / neutral | 19.18 / 189.54 | 8.43 / 474.14 | 23.19 / 194.37 | 8.48 / 475.38 |
| G1 / neutral | 35.02 / 338.86 | 16.17 / 953.81 | 42.17 / 341.81 | 16.17 / 954.67 |
| Go2 / neutral | 19.47 / 190.56 | 12.31 / 704.60 | 23.44 / 194.64 | 12.28 / 703.19 |
| Go2 / standing | 19.46 / 191.18 | 12.31 / 704.15 | 23.44 / 195.02 | 12.30 / 703.52 |
| Go2 / crouched | 19.47 / 197.14 | 12.31 / 707.42 | 23.45 / 194.12 | 12.28 / 703.94 |
| Panda / neutral | 14.65 / 153.47 | 5.90 / 320.67 | 17.55 / 156.24 | 5.92 / 319.84 |
| Talos / neutral | 65.60 / 632.91 | 26.21 / 1562.28 | 78.69 / 632.81 | 26.19 / 1561.29 |

### Jacobians

| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.43 / 119.02 | 2.08 / 116.61 | 14.01 / 116.28 | 14.48 / 116.45 | 14.96 / 117.60 |
| A1 / neutral | 4.89 / 187.39 | 1.51 / 170.56 | 8.13 / 170.09 | 8.37 / 170.15 | 8.57 / 170.99 |
| G1 / neutral | 8.54 / 335.31 | 3.64 / 307.00 | 15.39 / 307.68 | 15.87 / 308.50 | 16.28 / 308.25 |
| Go2 / neutral | 4.91 / 186.90 | 1.52 / 169.95 | 8.32 / 170.16 | 8.58 / 169.96 | 8.79 / 169.96 |
| Go2 / standing | 4.86 / 187.17 | 1.52 / 170.02 | 8.06 / 170.41 | 8.31 / 170.29 | 8.51 / 170.65 |
| Go2 / crouched | 4.90 / 186.34 | 1.52 / 169.93 | 8.30 / 169.91 | 8.57 / 170.00 | 8.76 / 169.86 |
| Panda / neutral | 3.15 / 145.76 | 2.45 / 144.74 | 15.77 / 142.25 | 16.25 / 142.34 | 16.82 / 142.43 |
| Talos / neutral | 15.68 / 613.23 | 6.49 / 564.59 | 28.33 / 565.33 | 29.09 / 565.69 | 29.84 / 567.10 |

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
| Arm / neutral | 1.59x / 2.33x / 23.00x | 1.27x / 2.16x / 15.37x |
| A1 / neutral | 1.59x / 2.47x / 24.58x | 1.20x / 2.13x / 16.01x |
| G1 / neutral | 1.70x / 2.33x / 24.46x | 1.42x / 2.00x / 15.28x |
| Go2 / neutral | 1.59x / 2.33x / 23.54x | 1.25x / 2.11x / 15.18x |
| Go2 / standing | 1.63x / 2.34x / 23.53x | 1.24x / 2.08x / 15.14x |
| Go2 / crouched | 1.63x / 2.33x / 23.71x | 1.26x / 2.08x / 14.98x |
| Panda / neutral | 1.68x / 2.46x / 22.57x | 1.35x / 2.04x / 15.02x |
| Talos / neutral | 1.78x / 2.13x / 23.92x | 1.40x / 1.95x / 15.60x |

### Kinematics speed-ups: pose propagation

| Model / pose | FK P / S / C | Frame pose P / S / C | FK + frames P / S / C |
|---|---:|---:|---:|
| Arm / neutral | 0.73x / 1.76x / 17.52x | 0.52x / 3.66x / 13.32x | 0.75x / 1.76x / 16.57x |
| A1 / neutral | 0.89x / 2.00x / 20.10x | 0.70x / 2.49x / 17.88x | 0.81x / 2.15x / 18.86x |
| G1 / neutral | 0.98x / 1.86x / 19.50x | 0.81x / 2.17x / 17.66x | 0.88x / 1.91x / 18.76x |
| Go2 / neutral | 0.96x / 1.89x / 18.87x | 0.76x / 2.32x / 16.46x | 0.89x / 2.06x / 17.84x |
| Go2 / standing | 0.90x / 1.94x / 18.89x | 0.81x / 2.23x / 16.37x | 0.84x / 2.03x / 17.57x |
| Go2 / crouched | 0.87x / 1.97x / 19.79x | 0.74x / 2.39x / 17.03x | 0.83x / 2.03x / 17.87x |
| Panda / neutral | 0.89x / 1.96x / 17.27x | 0.77x / 2.83x / 17.15x | 0.91x / 2.11x / 16.44x |
| Talos / neutral | 1.07x / 1.84x / 20.94x | 0.87x / 2.03x / 18.30x | 1.00x / 1.87x / 19.90x |

### Kinematics speed-ups: motion propagation

| Model / pose | Body velocity P / S / C | Frame velocity* P / S / C | Body acceleration P / S / C | Frame acceleration* P / S / C |
|---|---:|---:|---:|---:|
| Arm / neutral | 0.88x / 1.95x / 23.14x | 1.36x / 6.97x / 18.74x | 1.37x / 2.08x / 24.26x | 1.63x / 6.67x / 16.51x |
| A1 / neutral | 0.87x / 2.04x / 24.35x | 0.09x / 3.21x / 21.24x | 1.15x / 2.15x / 25.47x | 0.09x / 3.21x / 21.00x |
| G1 / neutral | 1.03x / 1.84x / 23.12x | 0.06x / 2.30x / 21.85x | 1.36x / 1.96x / 24.41x | 0.05x / 2.40x / 21.26x |
| Go2 / neutral | 0.88x / 2.05x / 24.02x | 0.05x / 2.66x / 23.61x | 1.23x / 2.05x / 24.08x | 0.06x / 2.63x / 21.99x |
| Go2 / standing | 0.90x / 2.02x / 23.49x | 0.06x / 2.53x / 21.82x | 1.22x / 2.11x / 24.57x | 0.06x / 2.65x / 22.09x |
| Go2 / crouched | 0.84x / 2.08x / 24.77x | 0.06x / 2.64x / 21.91x | 1.09x / 2.23x / 26.12x | 0.05x / 2.79x / 23.18x |
| Panda / neutral | 1.04x / 1.85x / 20.14x | 0.13x / 3.32x / 19.65x | 1.31x / 2.06x / 22.73x | 0.13x / 3.30x / 19.57x |
| Talos / neutral | 1.10x / 1.81x / 24.16x | 0.03x / 2.22x / 21.42x | 1.39x / 1.82x / 24.80x | 0.03x / 2.23x / 21.66x |

\* The `P` component for frame velocity/acceleration is not a like-for-like
comparison: it compares an all-frame Articulus update with one Pinocchio frame
getter. The `S` and `C` components compare all-frame Articulus paths with each
other.

### Kinematics speed-ups: Jacobians

| Model / pose | Tree P / S / C | Body J-L P / S / C | Body J-W P / S / C | Frame J-L P / S / C | Frame J-W P / S / C |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.06x / 4.09x / 24.47x | 0.88x / 8.48x / 145.57x | 0.67x / 7.69x / 21.61x | 0.62x / 8.63x / 23.38x | 0.53x / 8.63x / 24.98x |
| A1 / neutral | 1.08x / 3.80x / 19.83x | 0.66x / 5.98x / 115.07x | 0.61x / 5.15x / 19.75x | 0.57x / 6.53x / 23.96x | 0.39x / 7.28x / 29.26x |
| G1 / neutral | 0.97x / 3.96x / 23.89x | 0.69x / 3.57x / 79.34x | 0.69x / 3.31x / 18.01x | 0.60x / 4.22x / 22.18x | 0.45x / 5.01x / 26.77x |
| Go2 / neutral | 1.06x / 3.97x / 20.56x | 0.70x / 5.58x / 109.25x | 0.62x / 5.18x / 19.24x | 0.57x / 6.37x / 23.31x | 0.39x / 7.72x / 28.77x |
| Go2 / standing | 1.08x / 3.79x / 20.01x | 0.74x / 5.92x / 110.30x | 0.60x / 5.23x / 19.53x | 0.57x / 6.07x / 23.76x | 0.40x / 7.63x / 29.10x |
| Go2 / crouched | 1.06x / 3.65x / 19.77x | 0.68x / 5.57x / 108.09x | 0.59x / 5.10x / 19.09x | 0.55x / 6.64x / 23.56x | 0.38x / 7.44x / 28.38x |
| Panda / neutral | 1.24x / 4.00x / 23.99x | 0.71x / 8.45x / 142.68x | 0.70x / 7.08x / 21.23x | 0.58x / 8.51x / 25.01x | 0.54x / 8.08x / 25.41x |
| Talos / neutral | 1.13x / 2.76x / 21.67x | 0.73x / 3.25x / 79.15x | 0.68x / 3.15x / 18.08x | 0.57x / 4.18x / 23.04x | 0.44x / 4.82x / 27.23x |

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
