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

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 134 | 150 | 25.3 | 20.8 | 34.4 | 23.6 | 77.4 | 18.7 | 17.5 | 8.43 | **2.43** |
| FramePose | 17.8 | 11.9 | 12.4 | 11.0 | 11.9 | 11.3 | 5.33 | 10.3 | 9.69 | 0.89 | **0.53** |
| FK+Frames | 144 | 163 | 31.3 | 22.2 | 33.3 | 26.0 | 83.7 | 30.9 | 28.4 | 9.37 | **2.95** |
| BodyVel | 211 | 254 | 35.7 | 28.5 | 39.9 | 30.8 | 120 | 39.4 | 33.4 | 11.9 | **3.64** |
| FrameVelAll | 4.69 | - | 11.5 | 10.4 | - | - | 3.90 | 10.1 | 9.48 | 0.63 | **0.49** |
| FrameVelTarget | 9.17 | 13.4 | 10.4 | 10.1 | 11.7 | 11.0 | 3.94 | 10.2 | 9.54 | 0.63 | **0.52** |
| BodyAcc | 308 | 431 | 46.2 | 35.6 | 60.8 | 44.5 | 158 | 72.3 | 62.0 | 14.7 | **4.92** |
| FrameAccAll | 4.69 | - | 11.6 | 10.4 | - | - | 3.96 | 10.2 | 9.54 | 0.63 | **0.49** |
| FrameAccTarget | 9.16 | 13.4 | 10.4 | 10.2 | 11.6 | 10.9 | 3.73 | 10.2 | 9.53 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 278 | 315 | 43.9 | 36.2 | 55.8 | 40.2 | 130 | 25.9 | 22.7 | 13.1 | **3.87** |
| FramePose | 300 | 213 | 158 | 126 | 160 | 123 | 195 | 101 | 91.9 | 15.0 | **6.20** |
| FK+Frames | 570 | 534 | 138 | 120 | 137 | 122 | 347 | 220 | 235 | 28.3 | **11.1** |
| BodyVel | 395 | 429 | 57.6 | 48.7 | 61.1 | 50.0 | 206 | 55.5 | 52.6 | 18.8 | **7.28** |
| FrameVelAll | 181 | - | 47.4 | 31.5 | - | - | 84.5 | 17.5 | 15.9 | 8.59 | **2.80** |
| FrameVelTarget | 9.16 | 13.4 | 10.6 | 10.3 | 11.9 | 11.1 | 4.26 | 10.4 | 9.52 | 0.63 | **0.52** |
| BodyAcc | 519 | 701 | 74.3 | 59.2 | 94.0 | 71.7 | 280 | 112 | 108 | 24.3 | **9.30** |
| FrameAccAll | 182 | - | 47.2 | 31.3 | - | - | 84.5 | 17.7 | 16.0 | 8.59 | **3.03** |
| FrameAccTarget | 9.16 | 13.4 | 10.6 | 10.4 | 11.8 | 11.0 | 3.92 | 10.2 | 9.51 | 0.63 | **0.52** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 481 | 595 | 71.8 | 59.4 | 94.6 | 75.1 | 270 | 100 | 90.6 | 25.2 | **8.78** |
| FramePose | 591 | 482 | 461 | 465 | 516 | 513 | 537 | 415 | 447 | 30.5 | **11.4** |
| FK+Frames | 1,065 | 1,098 | 459 | 475 | 509 | 512 | 802 | 627 | 658 | 55.7 | **20.8** |
| BodyVel | 691 | 884 | 97.4 | 80.2 | 119 | 97.2 | 486 | 301 | 318 | 36.2 | **15.4** |
| FrameVelAll | 362 | - | 175 | 141 | - | - | 215 | 95.8 | 81.3 | 16.4 | **7.75** |
| FrameVelTarget | 9.16 | 13.4 | 10.7 | 10.4 | 11.8 | 11.2 | 4.32 | 10.3 | 9.54 | 0.63 | **0.52** |
| BodyAcc | 941 | 1,440 | 127 | 99.5 | 187 | 141 | 665 | 464 | 485 | 47.3 | **20.8** |
| FrameAccAll | 361 | - | 174 | 139 | - | - | 215 | 95.1 | 80.5 | 16.4 | **7.75** |
| FrameAccTarget | 9.16 | 13.4 | 10.7 | 10.4 | 11.9 | 11.2 | 4.05 | 10.2 | 9.56 | 0.63 | **0.53** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 278 | 324 | 44.8 | 36.8 | 57.0 | 41.7 | 131 | 25.3 | 22.7 | 13.1 | **3.87** |
| FramePose | 461 | 350 | 288 | 285 | 298 | 289 | 337 | 234 | 248 | 23.7 | **8.71** |
| FK+Frames | 730 | 681 | 252 | 267 | 257 | 272 | 475 | 364 | 388 | 37.0 | **13.5** |
| BodyVel | 396 | 435 | 58.5 | 48.6 | 61.8 | 51.1 | 206 | 54.9 | 52.4 | 18.8 | **7.29** |
| FrameVelAll | 273 | - | 93.1 | 56.3 | - | - | 141 | 23.7 | 21.9 | 12.4 | **5.89** |
| FrameVelTarget | 9.16 | 13.4 | 10.6 | 10.3 | 11.8 | 11.2 | 4.26 | 10.3 | 9.54 | 0.63 | **0.53** |
| BodyAcc | 521 | 698 | 75.2 | 59.8 | 95.3 | 75.5 | 280 | 111 | 108 | 24.3 | **9.34** |
| FrameAccAll | 273 | - | 92.9 | 56.1 | - | - | 140 | 23.6 | 21.9 | 12.4 | **5.96** |
| FrameAccTarget | 9.16 | 13.4 | 10.6 | 10.4 | 11.7 | 11.2 | 3.95 | 10.3 | 9.52 | 0.63 | **0.53** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 270 | 301 | 43.3 | 35.3 | 53.5 | 39.8 | 131 | 25.7 | 22.6 | 13.1 | **3.87** |
| FramePose | 458 | 348 | 287 | 284 | 301 | 290 | 336 | 233 | 247 | 23.8 | **8.70** |
| FK+Frames | 717 | 651 | 252 | 274 | 262 | 272 | 478 | 363 | 391 | 37.2 | **13.5** |
| BodyVel | 387 | 412 | 58.3 | 47.4 | 59.1 | 49.3 | 207 | 56.9 | 51.9 | 18.8 | **7.28** |
| FrameVelAll | 273 | - | 92.9 | 55.8 | - | - | 139 | 23.6 | 21.9 | 12.4 | **5.88** |
| FrameVelTarget | 9.16 | 13.4 | 10.6 | 10.3 | 11.9 | 11.2 | 4.26 | 10.3 | 9.52 | 0.63 | **0.53** |
| BodyAcc | 511 | 699 | 73.2 | 58.3 | 93.6 | 71.5 | 281 | 113 | 108 | 24.3 | **9.34** |
| FrameAccAll | 274 | - | 92.1 | 55.4 | - | - | 140 | 23.5 | 22.0 | 12.4 | **5.96** |
| FrameAccTarget | 9.16 | 13.4 | 10.5 | 10.4 | 11.9 | 11.2 | 3.94 | 10.2 | 9.52 | 0.63 | **0.53** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 279 | 313 | 45.1 | 37.0 | 54.9 | 40.4 | 131 | 25.7 | 22.7 | 13.1 | **3.87** |
| FramePose | 458 | 347 | 287 | 284 | 301 | 291 | 341 | 233 | 247 | 23.8 | **8.70** |
| FK+Frames | 729 | 668 | 251 | 268 | 259 | 272 | 477 | 365 | 386 | 37.0 | **13.6** |
| BodyVel | 399 | 426 | 59.3 | 49.2 | 60.2 | 49.9 | 208 | 56.8 | 52.5 | 18.8 | **7.28** |
| FrameVelAll | 275 | - | 92.0 | 56.2 | - | - | 140 | 23.6 | 21.8 | 12.4 | **5.89** |
| FrameVelTarget | 9.16 | 13.4 | 10.6 | 10.3 | 11.7 | 11.1 | 4.26 | 10.2 | 9.50 | 0.63 | **0.53** |
| BodyAcc | 524 | 703 | 74.1 | 60.2 | 94.3 | 71.7 | 281 | 113 | 107 | 24.3 | **9.35** |
| FrameAccAll | 274 | - | 91.3 | 55.9 | - | - | 139 | 23.6 | 21.9 | 12.4 | **5.96** |
| FrameAccTarget | 9.16 | 13.4 | 10.7 | 10.4 | 11.8 | 11.1 | 3.95 | 10.1 | 9.54 | 0.63 | **0.53** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 171 | 215 | 30.3 | 25.1 | 41.7 | 29.7 | 93.8 | 20.7 | 18.0 | 10.2 | **2.97** |
| FramePose | 199 | 158 | 73.3 | 37.0 | 90.3 | 49.5 | 89.9 | 21.1 | 19.1 | 10.1 | **4.35** |
| FK+Frames | 362 | 371 | 62.6 | 51.3 | 73.6 | 56.8 | 205 | 87.5 | 78.5 | 20.5 | **7.86** |
| BodyVel | 263 | 329 | 43.2 | 34.8 | 47.7 | 38.2 | 145 | 42.8 | 34.5 | 14.8 | **4.91** |
| FrameVelAll | 118 | - | 26.2 | 21.3 | - | - | 54.0 | 14.5 | 13.1 | 5.94 | **1.96** |
| FrameVelTarget | 9.25 | 13.5 | 10.6 | 10.3 | 11.7 | 11.0 | 4.10 | 10.1 | 9.54 | 0.63 | **0.53** |
| BodyAcc | 379 | 551 | 56.8 | 43.6 | 75.7 | 55.2 | 196 | 76.9 | 58.8 | 19.1 | **6.71** |
| FrameAccAll | 116 | - | 26.2 | 21.3 | - | - | 53.7 | 14.6 | 13.2 | 5.94 | **1.95** |
| FrameAccTarget | 9.29 | 13.5 | 10.5 | 10.4 | 11.7 | 10.9 | 3.90 | 10.3 | 9.48 | 0.63 | **0.53** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FK | 915 | 1,295 | 146 | 121 | 203 | 171 | 632 | 380 | 402 | 44.1 | **16.3** |
| FramePose | 968 | 838 | 885 | 895 | 973 | 986 | 958 | 836 | 870 | 46.8 | **18.6** |
| FK+Frames | 1,888 | 2,189 | 929 | 948 | 1,003 | 1,020 | 1,551 | 1,261 | 1,314 | 91.0 | **34.9** |
| BodyVel | 1,310 | 1,783 | 178 | 147 | 241 | 196 | 1,059 | 776 | 815 | 63.6 | **27.3** |
| FrameVelAll | 584 | - | 410 | 400 | - | - | 493 | 330 | 345 | 26.4 | **12.3** |
| FrameVelTarget | 9.26 | 13.5 | 10.7 | 10.4 | 12.0 | 11.3 | 4.17 | 10.2 | 9.69 | 0.63 | **0.52** |
| BodyAcc | 1,730 | 2,812 | 229 | 184 | 373 | 287 | 1,447 | 1,092 | 1,102 | 84.0 | **37.4** |
| FrameAccAll | 580 | - | 401 | 396 | - | - | 492 | 333 | 342 | 26.4 | **12.3** |
| FrameAccTarget | 9.29 | 13.4 | 10.7 | 10.5 | 12.0 | 11.3 | 3.92 | 10.2 | 9.56 | 0.63 | **0.52** |

</details>
<!-- bench:end family-kinematics -->

<!-- bench:begin family-kinematics-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| FK | 31.93x (30.78-39.32) | 54.41x (44.82-57.03) |
| FramePose | 88.73x (83.83-113.48) | 124.08x (76.02-130.62) |
| FK+Frames | 66.47x (31.63-75.41) | 90.06x (51.98-95.38) |
| BodyVel | 13.46x (13.13-16.28) | 18.98x (16.30-24.40) |
| FrameVelAll | 90.70x (70.56-103.91) | 84.47x (69.84-119.17) |
| FrameVelTarget | 144.07x (95.61-430.44) | 86.35x (60.39-262.41) |
| BodyAcc | 10.69x (10.30-12.44) | 15.02x (12.32-18.52) |
| FrameAccAll | 91.31x (71.34-110.24) | 84.43x (72.64-111.84) |
| FrameAccTarget | 153.07x (101.86-462.55) | 90.52x (63.74-282.74) |
<!-- bench:end family-kinematics-end-to-end -->
