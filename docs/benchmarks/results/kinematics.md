---
hide:
  - toc
---

# Kinematics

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

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 136 | 155 | 78.2 | 19.0 | 17.3 | 8.36 | **2.44** |
| FramePose | 19.6 | 12.4 | 6.04 | 10.6 | 9.57 | 0.89 | **0.54** |
| FK+Frames | 144 | 167 | 83.8 | 32.7 | 28.6 | 9.31 | **2.97** |
| BodyVel | 211 | 255 | 120 | 43.1 | 34.6 | 11.8 | **3.56** |
| FrameVelAll | 16.1 | - | 4.17 | 10.6 | 9.30 | 0.63 | **0.50** |
| FrameVelTarget | 5.50 | 13.4 | 4.21 | 10.6 | 9.30 | 0.63 | **0.52** |
| BodyAcc | 306 | 434 | 160 | 76.6 | 57.0 | 14.6 | **4.66** |
| FrameAccAll | 16.1 | - | 4.10 | 10.6 | 9.31 | 0.63 | **0.49** |
| FrameAccTarget | 5.10 | 13.4 | 4.13 | 10.6 | 9.28 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 273 | 322 | 132 | 26.3 | 23.1 | 13.1 | **3.87** |
| FramePose | 302 | 221 | 199 | 102 | 89.8 | 15.1 | **6.18** |
| FK+Frames | 564 | 542 | 357 | 215 | 235 | 28.4 | **10.8** |
| BodyVel | 393 | 436 | 208 | 56.9 | 55.9 | 18.6 | **7.18** |
| FrameVelAll | 190 | - | 84.3 | 17.8 | 16.1 | 8.58 | **2.90** |
| FrameVelTarget | 5.39 | 13.4 | 4.50 | 10.6 | 9.32 | 0.63 | **0.52** |
| BodyAcc | 516 | 710 | 283 | 113 | 110 | 24.2 | **9.20** |
| FrameAccAll | 190 | - | 83.9 | 18.0 | 16.1 | 8.57 | **2.88** |
| FrameAccTarget | 5.08 | 13.4 | 4.47 | 10.6 | 9.36 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 481 | 597 | 266 | 90.7 | 89.0 | 25.0 | **8.64** |
| FramePose | 592 | 500 | 578 | 424 | 450 | 30.5 | **11.6** |
| FK+Frames | 1,068 | 1,111 | 875 | 632 | 656 | 55.6 | **20.8** |
| BodyVel | 692 | 868 | 483 | 300 | 313 | 36.2 | **15.2** |
| FrameVelAll | 369 | - | 213 | 94.5 | 82.7 | 16.3 | **7.70** |
| FrameVelTarget | 5.39 | 13.4 | 4.58 | 10.6 | 9.32 | 0.63 | **0.52** |
| BodyAcc | 938 | 1,421 | 658 | 457 | 478 | 47.2 | **20.6** |
| FrameAccAll | 371 | - | 212 | 94.3 | 82.2 | 16.3 | **7.78** |
| FrameAccTarget | 5.05 | 13.4 | 4.49 | 10.5 | 9.35 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 278 | 326 | 128 | 26.3 | 23.0 | 13.1 | **3.87** |
| FramePose | 454 | 355 | 372 | 231 | 237 | 24.0 | **8.64** |
| FK+Frames | 722 | 685 | 487 | 361 | 383 | 37.4 | **13.3** |
| BodyVel | 397 | 437 | 202 | 54.6 | 49.6 | 18.7 | **7.19** |
| FrameVelAll | 284 | - | 140 | 24.1 | 22.2 | 12.4 | **5.82** |
| FrameVelTarget | 5.37 | 13.4 | 4.50 | 10.6 | 9.37 | 0.63 | **0.52** |
| BodyAcc | 521 | 703 | 278 | 107 | 101 | 24.2 | **9.21** |
| FrameAccAll | 284 | - | 137 | 23.9 | 21.9 | 12.4 | **5.89** |
| FrameAccTarget | 5.14 | 13.4 | 4.51 | 10.4 | 9.39 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 269 | 310 | 127 | 26.5 | 23.0 | 13.1 | **3.87** |
| FramePose | 454 | 353 | 359 | 232 | 237 | 24.1 | **8.66** |
| FK+Frames | 713 | 665 | 485 | 360 | 380 | 37.5 | **13.4** |
| BodyVel | 387 | 416 | 202 | 54.3 | 49.1 | 18.7 | **7.20** |
| FrameVelAll | 284 | - | 140 | 24.1 | 22.1 | 12.4 | **5.82** |
| FrameVelTarget | 5.38 | 13.4 | 4.49 | 10.6 | 9.33 | 0.63 | **0.52** |
| BodyAcc | 510 | 698 | 278 | 110 | 104 | 24.2 | **9.21** |
| FrameAccAll | 284 | - | 137 | 23.9 | 21.8 | 12.4 | **5.89** |
| FrameAccTarget | 5.20 | 13.4 | 4.49 | 10.6 | 9.40 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 282 | 314 | 127 | 26.3 | 22.7 | 13.1 | **3.87** |
| FramePose | 454 | 353 | 363 | 229 | 237 | 24.0 | **8.65** |
| FK+Frames | 725 | 672 | 485 | 360 | 383 | 37.5 | **13.4** |
| BodyVel | 401 | 424 | 201 | 54.1 | 49.3 | 18.6 | **7.20** |
| FrameVelAll | 284 | - | 141 | 24.0 | 21.9 | 12.3 | **5.82** |
| FrameVelTarget | 5.38 | 13.4 | 4.49 | 10.5 | 9.35 | 0.63 | **0.52** |
| BodyAcc | 523 | 704 | 278 | 109 | 99.8 | 24.2 | **9.22** |
| FrameAccAll | 284 | - | 137 | 23.9 | 21.8 | 12.4 | **5.89** |
| FrameAccTarget | 5.17 | 13.4 | 4.51 | 10.6 | 9.31 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 173 | 211 | 91.7 | 20.4 | 18.1 | 10.2 | **2.98** |
| FramePose | 202 | 161 | 80.3 | 19.6 | 18.5 | 10.1 | **4.28** |
| FK+Frames | 362 | 371 | 195 | 79.8 | 70.0 | 20.4 | **7.61** |
| BodyVel | 267 | 323 | 144 | 44.4 | 36.0 | 14.7 | **4.80** |
| FrameVelAll | 127 | - | 53.8 | 14.9 | 13.2 | 5.91 | **1.96** |
| FrameVelTarget | 5.42 | 13.4 | 4.31 | 10.7 | 9.31 | 0.63 | **0.52** |
| BodyAcc | 379 | 548 | 195 | 82.2 | 60.2 | 19.0 | **6.78** |
| FrameAccAll | 128 | - | 53.8 | 15.0 | 13.2 | 5.90 | **1.97** |
| FrameAccTarget | 5.01 | 13.4 | 4.38 | 10.7 | 9.31 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FK | 907 | 1,330 | 631 | 378 | 402 | 43.9 | **16.3** |
| FramePose | 954 | 842 | 974 | 850 | 878 | 47.3 | **18.7** |
| FK+Frames | 1,875 | 2,203 | 1,601 | 1,294 | 1,344 | 91.4 | **35.0** |
| BodyVel | 1,311 | 1,773 | 1,098 | 789 | 810 | 63.6 | **27.4** |
| FrameVelAll | 594 | - | 500 | 325 | 339 | 26.3 | **12.3** |
| FrameVelTarget | 5.44 | 13.4 | 4.71 | 10.6 | 9.37 | 0.63 | **0.52** |
| BodyAcc | 1,719 | 2,817 | 1,532 | 1,084 | 1,102 | 84.0 | **37.4** |
| FrameAccAll | 591 | - | 498 | 327 | 338 | 26.3 | **12.2** |
| FrameAccTarget | 5.07 | 13.4 | 4.75 | 10.5 | 9.52 | 0.63 | **0.52** |

</details>
<!-- bench:end family-kinematics -->

<!-- bench:begin family-kinematics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| FK | 1.07x (1.07-1.08) | 1.88x (1.74-2.11) | 4.07x (2.58-4.35) | 3.81x (2.45-4.15) | 31.97x (30.77-39.53) | 54.04x (44.71-56.77) |
| FramePose | 2.04x (1.76-8.22) | 3.30x (3.16-15.97) | 4.67x (3.17-21.42) | 4.53x (3.17-23.00) | 88.18x (84.77-113.37) | 125.48x (75.16-130.64) |
| FK+Frames | 1.12x (1.08-1.19) | 2.62x (1.79-3.04) | 3.32x (2.39-6.36) | 3.15x (2.37-6.36) | 66.22x (31.78-75.46) | 90.31x (51.96-97.03) |
| BodyVel | 1.04x (1.03-1.05) | 1.42x (1.27-1.48) | 2.58x (1.51-2.90) | 2.59x (1.50-3.16) | 13.68x (13.15-16.32) | 19.28x (16.03-25.13) |
| FrameVelAll | 4.98x (4.33-15.64) | 6.03x (4.80-32.00) | 22.78x (6.42-29.39) | 26.53x (6.29-32.61) | 91.66x (70.26-103.88) | 85.05x (68.24-112.58) |
| FrameVelTarget | 75.63x (40.32-247.45) | 54.21x (32.94-236.30) | 12.90x (9.08-90.66) | 12.94x (8.19-104.06) | 143.93x (95.84-431.55) | 87.64x (60.03-263.50) |
| BodyAcc | 1.08x (1.06-1.09) | 1.36x (1.18-1.41) | 1.92x (1.40-2.11) | 2.05x (1.41-2.24) | 10.74x (10.29-12.55) | 15.29x (12.10-19.41) |
| FrameAccAll | 5.67x (4.80-21.80) | 7.42x (5.84-42.67) | 27.22x (7.41-33.52) | 31.28x (7.29-38.58) | 92.23x (70.98-110.12) | 84.33x (71.77-113.52) |
| FrameAccTarget | 104.27x (62.49-345.19) | 72.07x (43.61-322.46) | 18.38x (12.67-122.38) | 19.29x (11.71-135.72) | 152.20x (101.79-462.96) | 90.32x (63.33-284.46) |
<!-- bench:end family-kinematics-end-to-end -->
