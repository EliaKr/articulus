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

<details markdown="1"><summary>A1 / neutral</summary>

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

<details markdown="1"><summary>G1 / neutral</summary>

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

<details markdown="1"><summary>Go2 / neutral</summary>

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

<details markdown="1"><summary>Go2 / standing</summary>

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

<details markdown="1"><summary>Go2 / crouched</summary>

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

<details markdown="1"><summary>Panda / neutral</summary>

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

<details markdown="1"><summary>Talos / neutral</summary>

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
