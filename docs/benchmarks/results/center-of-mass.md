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

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 180 | 206 | 55.6 | 22.0 | 41.7 | 25.3 | 91.5 | 33.6 | 33.3 | 8.88 | **2.67** |
| COM-state | 395 | 551 | - | - | - | - | 198 | 102 | 105 | 17.8 | **5.48** |
| COM-Jac | 286 | 281 | 54.5 | 34.6 | 44.1 | 35.2 | 137 | 54.7 | 43.0 | 13.1 | **4.47** |
| COM-JacDot | 501 | 1,024 | - | - | - | - | 223 | 98.6 | 74.7 | 20.5 | **6.79** |
| COM-JacDot-cached | 160 | - | - | - | - | - | 89.0 | 36.4 | 20.1 | 7.78 | **3.24** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 348 | 396 | 55.4 | 38.8 | 65.5 | 43.5 | 156 | 42.6 | 38.2 | 14.3 | **4.29** |
| COM-state | 667 | 906 | - | - | - | - | 374 | 177 | 183 | 29.6 | **10.9** |
| COM-Jac | 517 | 538 | 75.4 | 59.2 | 76.1 | 59.3 | 234 | 64.4 | 45.3 | 21.6 | **9.95** |
| COM-JacDot | 872 | 1,755 | - | - | - | - | 415 | 178 | 192 | 35.6 | **14.1** |
| COM-JacDot-cached | 255 | - | - | - | - | - | 214 | 61.3 | 43.9 | 13.4 | **8.28** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 627 | 747 | 84.3 | 65.0 | 111 | 81.2 | 329 | 103 | 109 | 28.2 | **10.5** |
| COM-state | 1,210 | 1,814 | - | - | - | - | 897 | 638 | 672 | 57.2 | **24.5** |
| COM-Jac | 954 | 1,018 | 129 | 103 | 143 | 113 | 520 | 223 | 230 | 45.6 | **20.0** |
| COM-JacDot | 1,617 | 3,455 | - | - | - | - | 930 | 602 | 625 | 70.2 | **32.6** |
| COM-JacDot-cached | 480 | - | - | - | - | - | 545 | 205 | 221 | 28.1 | **17.3** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 355 | 403 | 50.5 | 39.0 | 66.3 | 44.2 | 155 | 40.0 | 36.8 | 14.3 | **4.29** |
| COM-state | 663 | 895 | - | - | - | - | 372 | 172 | 181 | 29.7 | **10.9** |
| COM-Jac | 525 | 545 | 73.7 | 60.1 | 78.0 | 60.3 | 234 | 60.0 | 43.9 | 21.6 | **9.91** |
| COM-JacDot | 885 | 1,755 | - | - | - | - | 415 | 177 | 191 | 35.6 | **14.1** |
| COM-JacDot-cached | 254 | - | - | - | - | - | 213 | 60.5 | 44.1 | 13.4 | **8.22** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 345 | 383 | 50.0 | 37.6 | 63.4 | 42.9 | 156 | 40.4 | 36.8 | 14.3 | **4.29** |
| COM-state | 652 | 895 | - | - | - | - | 373 | 172 | 180 | 29.6 | **10.9** |
| COM-Jac | 511 | 523 | 74.4 | 57.9 | 75.0 | 58.9 | 234 | 60.4 | 44.0 | 21.6 | **9.91** |
| COM-JacDot | 862 | 1,749 | - | - | - | - | 413 | 177 | 193 | 35.5 | **14.1** |
| COM-JacDot-cached | 255 | - | - | - | - | - | 212 | 59.9 | 44.7 | 13.4 | **8.23** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 356 | 393 | 51.6 | 39.6 | 65.4 | 43.2 | 154 | 40.0 | 37.0 | 14.3 | **4.29** |
| COM-state | 664 | 904 | - | - | - | - | 374 | 172 | 181 | 29.6 | **10.9** |
| COM-Jac | 523 | 533 | 74.6 | 60.4 | 76.3 | 58.9 | 234 | 60.6 | 44.2 | 21.6 | **9.91** |
| COM-JacDot | 875 | 1,752 | - | - | - | - | 414 | 176 | 191 | 35.6 | **14.1** |
| COM-JacDot-cached | 256 | - | - | - | - | - | 212 | 60.1 | 44.8 | 13.4 | **8.24** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 227 | 277 | 37.9 | 27.1 | 51.7 | 32.0 | 111 | 36.1 | 35.6 | 11.0 | **3.28** |
| COM-state | 484 | 685 | - | - | - | - | 252 | 113 | 96.3 | 23.0 | **8.00** |
| COM-Jac | 360 | 387 | 58.8 | 42.7 | 57.0 | 44.1 | 169 | 59.4 | 41.5 | 16.3 | **5.99** |
| COM-JacDot | 626 | 1,310 | - | - | - | - | 283 | 104 | 79.9 | 27.0 | **9.36** |
| COM-JacDot-cached | 202 | - | - | - | - | - | 130 | 44.4 | 24.3 | 10.2 | **5.46** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| COM | 1,166 | 1,544 | 153 | 117 | 215 | 163 | 802 | 434 | 461 | 49.8 | **20.3** |
| COM-state | 2,159 | 3,479 | - | - | - | - | 1,820 | 1,364 | 1,420 | 103 | **44.3** |
| COM-Jac | 1,782 | 2,076 | 245 | 191 | 284 | 223 | 1,080 | 628 | 655 | 85.9 | **44.0** |
| COM-JacDot | 3,005 | 6,679 | - | - | - | - | 1,858 | 1,241 | 1,301 | 131 | **65.2** |
| COM-JacDot-cached | 907 | - | - | - | - | - | 1,167 | 542 | 548 | 56.0 | **37.2** |

</details>
<!-- bench:end family-center_of_mass -->

<!-- bench:begin family-center_of_mass-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| COM | 5.53x (5.02-5.77) | 9.34x (6.31-10.11) |
| COM-state | 3.63x (3.08-4.07) | 4.92x (3.59-6.78) |
| COM-Jac | 6.55x (5.35-6.80) | 7.50x (5.59-9.92) |
| COM-JacDot | 4.37x (3.85-4.64) | 5.59x (4.09-7.00) |
<!-- bench:end family-center_of_mass-end-to-end -->
