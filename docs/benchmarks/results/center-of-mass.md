---
hide:
  - toc
---

# Center of mass

The center of mass, its velocity and acceleration, its Jacobian and the Jacobian's time
derivative. Pinocchio's `COM` and `COM-state` use `centerOfMass` without the subtree COMs,
`COM-Jac` uses `jacobianCenterOfMass` without them, and its `COM-JacDot` is
`computeCentroidalMapTimeVariation`, which also computes the angular rows (the linear rows
are `M` times the COM Jacobian derivative, which is how the two are checked against each
other). The models are loaded with `--merge-fixed on`, so the total mass (mass welded to the
fixed universe is excluded on both sides) and every result agree.

<!-- bench:begin family-center_of_mass -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 179 | 201 | 92.8 | 33.7 | 31.5 | 9.15 | **2.84** |
| COM-state | 396 | 548 | 197 | 112 | 102 | 18.1 | **6.34** |
| COM-Jac | 285 | 279 | 139 | 38.0 | 34.0 | 12.6 | **4.11** |
| COM-JacDot | 498 | 1,032 | 222 | 73.7 | 62.7 | 20.0 | **6.45** |
| COM-JacDot-cached | 161 | - | 98.0 | 18.0 | 16.0 | 7.31 | **3.18** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 349 | 380 | 158 | 41.3 | 36.4 | 14.8 | **4.81** |
| COM-state | 656 | 894 | 383 | 177 | 196 | 30.6 | **12.1** |
| COM-Jac | 512 | 525 | 239 | 51.8 | 40.4 | 21.0 | **8.80** |
| COM-JacDot | 867 | 1,747 | 436 | 179 | 207 | 35.4 | **12.8** |
| COM-JacDot-cached | 256 | - | 253 | 64.9 | 55.5 | 12.6 | **6.99** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 625 | 731 | 341 | 101 | 109 | 27.9 | **11.0** |
| COM-state | 1,196 | 1,821 | 937 | 655 | 684 | 56.2 | **25.3** |
| COM-Jac | 958 | 1,026 | 547 | 223 | 249 | 44.7 | **17.7** |
| COM-JacDot | 1,631 | 3,452 | 973 | 610 | 650 | 68.7 | **31.3** |
| COM-JacDot-cached | 480 | - | 597 | 241 | 241 | 26.5 | **16.0** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 351 | 394 | 159 | 41.4 | 36.3 | 14.8 | **4.84** |
| COM-state | 657 | 901 | 384 | 176 | 189 | 30.7 | **12.2** |
| COM-Jac | 521 | 543 | 239 | 51.2 | 40.4 | 20.9 | **8.83** |
| COM-JacDot | 874 | 1,750 | 436 | 177 | 206 | 35.3 | **12.9** |
| COM-JacDot-cached | 259 | - | 251 | 64.5 | 45.2 | 12.6 | **6.92** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 343 | 375 | 157 | 41.2 | 36.4 | 14.8 | **4.84** |
| COM-state | 652 | 893 | 378 | 173 | 197 | 30.6 | **12.2** |
| COM-Jac | 511 | 518 | 235 | 49.7 | 40.5 | 20.9 | **8.83** |
| COM-JacDot | 867 | 1,746 | 432 | 176 | 208 | 35.4 | **12.9** |
| COM-JacDot-cached | 252 | - | 251 | 64.4 | 45.8 | 12.6 | **6.92** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 360 | 384 | 156 | 41.4 | 36.2 | 14.8 | **4.84** |
| COM-state | 665 | 899 | 380 | 174 | 188 | 30.6 | **12.2** |
| COM-Jac | 525 | 534 | 236 | 51.3 | 40.4 | 20.9 | **8.84** |
| COM-JacDot | 881 | 1,743 | 431 | 177 | 207 | 35.4 | **12.9** |
| COM-JacDot-cached | 253 | - | 251 | 65.4 | 45.7 | 12.6 | **6.93** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 229 | 273 | 112 | 35.2 | 34.4 | 11.2 | **3.48** |
| COM-state | 483 | 694 | 256 | 119 | 95.4 | 23.2 | **8.66** |
| COM-Jac | 366 | 389 | 171 | 43.1 | 38.6 | 15.8 | **5.33** |
| COM-JacDot | 630 | 1,332 | 292 | 84.4 | 84.4 | 26.2 | **9.08** |
| COM-JacDot-cached | 200 | - | 156 | 30.1 | 21.0 | 9.56 | **4.95** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 1,184 | 1,564 | 841 | 441 | 470 | 51.7 | **22.2** |
| COM-state | 2,206 | 3,525 | 1,952 | 1,429 | 1,490 | 106 | **47.8** |
| COM-Jac | 1,831 | 2,121 | 1,142 | 668 | 728 | 87.6 | **43.2** |
| COM-JacDot | 3,117 | 6,805 | 2,022 | 1,312 | 1,410 | 132 | **64.8** |
| COM-JacDot-cached | 923 | - | 1,180 | 570 | 588 | 52.9 | **35.2** |

</details>
<!-- bench:end family-center_of_mass -->

<!-- bench:begin family-center_of_mass-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| COM | 1.04x (1.02-1.05) | 1.06x (1.03-1.16) | 1.26x (1.18-1.67) | 1.34x (1.24-1.54) | 5.35x (4.91-5.62) | 8.28x (5.80-9.46) |
| COM-state | 1.02x (1.02-1.03) | 1.04x (0.99-1.06) | 1.11x (1.07-1.15) | 1.09x (1.03-1.31) | 3.53x (3.03-4.04) | 4.47x (3.38-6.03) |
| COM-Jac | 1.03x (1.02-1.03) | 1.06x (1.04-1.06) | 1.26x (1.16-1.39) | 1.36x (1.23-1.41) | 6.69x (5.27-6.96) | 8.30x (5.69-10.60) |
| COM-JacDot | 1.02x (1.01-1.03) | 1.05x (1.00-1.06) | 1.17x (1.09-1.20) | 1.15x (1.08-1.23) | 4.37x (3.84-4.71) | 6.06x (4.13-7.20) |
<!-- bench:end family-center_of_mass-end-to-end -->
