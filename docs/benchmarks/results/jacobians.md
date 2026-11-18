---
hide:
  - toc
---

# Jacobians and their time derivatives

The body and frame Jacobian rows are target-only. Articulus walks the selected support
path. Pinocchio uses `computeJointJacobian` for the local body row, and
`computeFrameJacobian` for the world body row (through an identity body frame) and both
tool-frame rows. Articulus `ReferenceFrame::LocalWorldAligned` keeps the target origin while
expressing the columns in world axes, so the corresponding Pinocchio reference is
`LOCAL_WORLD_ALIGNED`, not Pinocchio's world-origin `WORLD` convention (Articulus'
`ReferenceFrame::World`). The `JacobianTree` rows compute every joint column, against
Pinocchio's `computeJointJacobians`.

**Row definitions.** A target Jacobian can be timed two ways, and the two differ by about
2-3.5x:

- `BodyJac-*` / `FrameJac-*`: computed from `q`, so the support-path forward kinematics is
  **included**. This is what Pinocchio's `computeJointJacobian(q)` does, and every backend's
  standard row measures it (scalar and SIMD call the `q` overload; CUDA discards the cached
  poses with `Batch::invalidate_body_state()` before each call).
- `BodyJac-L-cached` / `FrameJac-L-cached`: the body poses are already valid, so only the
  Jacobian assembly is timed. Compare cached rows only with cached rows.

The time-derivative rows follow the same rule: the standard rows include the kinematics
(poses and the velocity pass), and the `-cached` rows read the caches that `JacDotTree`
builds. Pinocchio has no single-target time-variation call: its `JacDotTree` is
`computeJointJacobiansTimeVariation` (the whole tree, which also computes the Jacobians), its
`BodyJacDot` / `FrameJacDot` rows are that plus `getJointJacobianTimeVariation` /
`getFrameJacobianTimeVariation`, and its `-cached` rows are the getters alone.

<!-- bench:begin family-jacobian -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 63.8 | 194 | 23.5 | 11.1 | 11.0 | 2.55 | **1.32** |
| BodyJac-L | 227 | 219 | 131 | 33.0 | 24.9 | 13.4 | **6.17** |
| BodyJac-W | 244 | 272 | 135 | 34.8 | 25.1 | 14.0 | **6.19** |
| FrameJac-L | 231 | 218 | 134 | 34.9 | 25.1 | 13.7 | **6.24** |
| FrameJac-W | 247 | 272 | 138 | 35.6 | 25.4 | 14.2 | **6.26** |
| BodyJac-L-cached | 91.6 | - | 57.2 | 18.5 | 13.3 | 5.76 | **4.06** |
| FrameJac-L-cached | 97.0 | - | 61.0 | 19.1 | 13.3 | 5.97 | **4.13** |
| JacDotTree | 358 | 402 | 223 | 102 | 76.1 | 16.8 | **5.69** |
| BodyJacDot-L | 497 | 653 | 221 | 91.0 | 73.6 | 20.5 | **7.64** |
| BodyJacDot-W | 448 | 512 | 211 | 94.6 | 72.7 | 18.6 | **7.56** |
| FrameJacDot-L | 500 | 668 | 225 | 95.9 | 74.2 | 20.7 | **7.69** |
| FrameJacDot-W | 452 | 531 | 214 | 94.2 | 75.0 | 18.9 | **7.60** |
| BodyJacDot-L-cached | 174 | 252 | 90.5 | 27.0 | 16.9 | 6.88 | **4.18** |
| FrameJacDot-L-cached | 179 | 254 | 92.3 | 27.3 | 17.0 | 7.08 | **4.22** |
| JacobianTree-cached | - | **63.3** | - | - | - | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 96.9 | 361 | 40.8 | 13.3 | 12.4 | 4.97 | **1.91** |
| BodyJac-L | 138 | 119 | 92.7 | 25.7 | 17.9 | 8.82 | **5.24** |
| BodyJac-W | 144 | 142 | 94.1 | 26.3 | 18.1 | 9.03 | **5.25** |
| FrameJac-L | 142 | 119 | 94.2 | 26.9 | 18.3 | 9.09 | **5.33** |
| FrameJac-W | 149 | 141 | 95.8 | 27.2 | 18.3 | 9.30 | **5.34** |
| BodyJac-L-cached | 56.4 | - | 55.5 | 17.6 | 12.9 | 4.78 | **4.14** |
| FrameJac-L-cached | 62.4 | - | 57.5 | 17.9 | 13.1 | 5.00 | **4.21** |
| JacDotTree | 636 | 682 | 539 | 276 | 281 | 28.5 | **10.9** |
| BodyJacDot-L | 536 | 798 | 307 | 115 | 112 | 24.7 | **11.5** |
| BodyJacDot-W | 516 | 738 | 303 | 114 | 111 | 23.9 | **11.5** |
| FrameJacDot-L | 539 | 1,039 | 312 | 115 | 112 | 24.9 | **11.5** |
| FrameJacDot-W | 520 | 975 | 306 | 114 | 111 | 24.1 | **11.5** |
| BodyJacDot-L-cached | 101 | 115 | 72.4 | 20.6 | 14.8 | 5.48 | **4.03** |
| FrameJacDot-L-cached | 105 | 126 | 76.4 | 20.7 | 14.8 | 5.67 | **4.08** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 174 | 709 | 129 | 28.6 | 17.3 | 8.59 | **5.02** |
| BodyJac-L | 230 | 210 | 171 | 35.6 | 28.4 | 16.2 | **9.53** |
| BodyJac-W | 243 | 259 | 174 | 36.2 | 28.4 | 16.6 | **9.53** |
| FrameJac-L | 234 | 208 | 173 | 36.0 | 28.7 | 16.4 | **9.59** |
| FrameJac-W | 247 | 260 | 176 | 36.6 | 28.6 | 16.9 | **9.60** |
| BodyJac-L-cached | 90.9 | - | 89.9 | 20.9 | 16.7 | 8.96 | **7.56** |
| FrameJac-L-cached | 96.3 | - | 93.5 | 21.1 | 17.0 | 9.17 | **7.59** |
| JacDotTree | 1,151 | 1,425 | 1,159 | 770 | 795 | 54.6 | **24.4** |
| BodyJacDot-L | 952 | 1,632 | 727 | 462 | 481 | 47.1 | **23.4** |
| BodyJacDot-W | 910 | 1,511 | 726 | 461 | 480 | 45.6 | **23.3** |
| FrameJacDot-L | 959 | 2,166 | 732 | 464 | 480 | 47.5 | **23.5** |
| FrameJacDot-W | 917 | 2,048 | 729 | 460 | 481 | 46.0 | **23.5** |
| BodyJacDot-L-cached | 163 | 223 | 120 | 25.6 | 21.0 | 10.0 | **7.46** |
| FrameJacDot-L-cached | 166 | 227 | 121 | 25.6 | 21.1 | 10.2 | **7.50** |
| JacobianTree-cached | - | **211** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.7 | 369 | 41.0 | 13.3 | 12.4 | 4.96 | **1.90** |
| BodyJac-L | 139 | 121 | 92.1 | 25.4 | 17.9 | 8.80 | **5.26** |
| BodyJac-W | 146 | 142 | 93.5 | 26.2 | 18.1 | 9.01 | **5.27** |
| FrameJac-L | 143 | 120 | 93.9 | 26.4 | 18.2 | 9.07 | **5.34** |
| FrameJac-W | 149 | 141 | 95.4 | 26.5 | 18.3 | 9.29 | **5.34** |
| BodyJac-L-cached | 55.9 | - | 55.8 | 17.3 | 13.0 | 4.87 | **4.14** |
| FrameJac-L-cached | 60.5 | - | 58.0 | 17.6 | 13.2 | 5.09 | **4.21** |
| JacDotTree | 638 | 712 | 539 | 273 | 285 | 28.5 | **10.9** |
| BodyJacDot-L | 536 | 828 | 306 | 113 | 107 | 24.7 | **11.5** |
| BodyJacDot-W | 517 | 768 | 302 | 112 | 107 | 23.9 | **11.4** |
| FrameJacDot-L | 539 | 1,213 | 311 | 113 | 107 | 24.9 | **11.5** |
| FrameJacDot-W | 521 | 1,149 | 306 | 112 | 106 | 24.1 | **11.5** |
| BodyJacDot-L-cached | 101 | 115 | 73.2 | 20.2 | 14.7 | 5.42 | **4.05** |
| FrameJacDot-L-cached | 104 | 126 | 75.1 | 20.5 | 14.8 | 5.62 | **4.07** |
| JacobianTree-cached | - | **108** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.2 | 361 | 40.9 | 13.2 | 12.3 | 4.97 | **1.90** |
| BodyJac-L | 135 | 118 | 91.8 | 25.0 | 17.9 | 8.78 | **5.26** |
| BodyJac-W | 142 | 141 | 93.2 | 25.8 | 18.0 | 9.00 | **5.27** |
| FrameJac-L | 138 | 119 | 93.3 | 26.1 | 18.2 | 9.05 | **5.33** |
| FrameJac-W | 145 | 142 | 94.7 | 26.6 | 18.3 | 9.27 | **5.34** |
| BodyJac-L-cached | 56.3 | - | 55.7 | 17.3 | 12.8 | 4.86 | **4.14** |
| FrameJac-L-cached | 60.7 | - | 57.7 | 17.6 | 13.0 | 5.09 | **4.21** |
| JacDotTree | 630 | 688 | 537 | 273 | 282 | 28.5 | **10.9** |
| BodyJacDot-L | 534 | 808 | 304 | 107 | 106 | 24.7 | **11.5** |
| BodyJacDot-W | 512 | 746 | 299 | 107 | 105 | 23.9 | **11.4** |
| FrameJacDot-L | 533 | 1,188 | 308 | 108 | 106 | 25.0 | **11.5** |
| FrameJacDot-W | 516 | 1,124 | 303 | 108 | 105 | 24.1 | **11.5** |
| BodyJacDot-L-cached | 102 | 116 | 73.1 | 20.3 | 14.8 | 5.42 | **4.05** |
| FrameJacDot-L-cached | 106 | 126 | 74.9 | 20.5 | 14.9 | 5.62 | **4.07** |
| JacobianTree-cached | - | **108** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 100.0 | 363 | 40.9 | 13.6 | 12.3 | 4.97 | **1.90** |
| BodyJac-L | 140 | 120 | 91.7 | 25.1 | 17.9 | 8.80 | **5.26** |
| BodyJac-W | 147 | 140 | 93.0 | 25.9 | 18.0 | 9.01 | **5.27** |
| FrameJac-L | 143 | 119 | 93.3 | 26.3 | 18.1 | 9.07 | **5.33** |
| FrameJac-W | 150 | 140 | 94.9 | 26.8 | 18.3 | 9.29 | **5.34** |
| BodyJac-L-cached | 55.2 | - | 55.7 | 17.5 | 12.9 | 4.87 | **4.14** |
| FrameJac-L-cached | 60.5 | - | 57.6 | 17.8 | 13.0 | 5.09 | **4.21** |
| JacDotTree | 649 | 696 | 535 | 270 | 282 | 28.5 | **10.9** |
| BodyJacDot-L | 544 | 803 | 305 | 110 | 106 | 24.7 | **11.5** |
| BodyJacDot-W | 522 | 743 | 301 | 109 | 105 | 23.9 | **11.4** |
| FrameJacDot-L | 543 | 1,182 | 308 | 110 | 106 | 24.9 | **11.5** |
| FrameJacDot-W | 526 | 1,118 | 302 | 109 | 106 | 24.1 | **11.5** |
| BodyJacDot-L-cached | 100 | 115 | 73.2 | 20.2 | 14.8 | 5.42 | **4.05** |
| FrameJacDot-L-cached | 105 | 126 | 75.1 | 20.4 | 14.8 | 5.62 | **4.07** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 77.4 | 246 | 30.1 | 11.7 | 11.5 | 3.56 | **1.56** |
| BodyJac-L | 276 | 250 | 157 | 36.8 | 26.8 | 15.6 | **7.37** |
| BodyJac-W | 293 | 338 | 161 | 37.3 | 27.0 | 16.2 | **7.39** |
| FrameJac-L | 278 | 249 | 159 | 37.0 | 27.1 | 15.9 | **7.44** |
| FrameJac-W | 297 | 337 | 164 | 37.6 | 27.3 | 16.4 | **7.46** |
| BodyJac-L-cached | 103 | - | 71.4 | 20.3 | 14.3 | 6.78 | **4.83** |
| FrameJac-L-cached | 108 | - | 74.1 | 20.7 | 14.4 | 7.02 | **4.88** |
| JacDotTree | 456 | 530 | 337 | 134 | 117 | 22.0 | **7.51** |
| BodyJacDot-L | 590 | 815 | 295 | 97.3 | 72.0 | 25.1 | **10.2** |
| BodyJacDot-W | 535 | 656 | 281 | 96.8 | 71.1 | 23.0 | **10.1** |
| FrameJacDot-L | 593 | 984 | 304 | 97.8 | 81.6 | 25.4 | **10.3** |
| FrameJacDot-W | 538 | 831 | 284 | 96.7 | 80.4 | 23.3 | **10.2** |
| BodyJacDot-L-cached | 193 | 287 | 111 | 27.7 | 18.2 | 8.23 | **4.88** |
| FrameJacDot-L-cached | 197 | 289 | 113 | 27.7 | 18.5 | 8.41 | **4.93** |
| JacobianTree-cached | - | **79.4** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 321 | 1,409 | 409 | 172 | 162 | 15.4 | **9.10** |
| BodyJac-L | 408 | 396 | 418 | 123 | 108 | 28.7 | **18.4** |
| BodyJac-W | 433 | 511 | 424 | 123 | 108 | 29.5 | **18.5** |
| FrameJac-L | 416 | 397 | 421 | 123 | 108 | 29.1 | **18.5** |
| FrameJac-W | 443 | 512 | 425 | 124 | 107 | 29.8 | **18.5** |
| BodyJac-L-cached | 155 | - | 207 | 41.3 | 31.0 | 16.3 | **13.2** |
| FrameJac-L-cached | 161 | - | 209 | 41.8 | 31.3 | 16.5 | **13.3** |
| JacDotTree | 2,165 | 2,791 | 2,307 | 1,565 | 1,611 | 99.3 | **45.9** |
| BodyJacDot-L | 1,788 | 3,214 | 1,524 | 991 | 1,015 | 86.0 | **43.3** |
| BodyJacDot-W | 1,708 | 2,963 | 1,500 | 985 | 1,011 | 83.0 | **43.2** |
| FrameJacDot-L | 1,787 | 4,075 | 1,518 | 986 | 1,014 | 86.2 | **43.4** |
| FrameJacDot-W | 1,714 | 3,853 | 1,505 | 990 | 1,012 | 83.2 | **43.3** |
| BodyJacDot-L-cached | 272 | 400 | 324 | 72.0 | 49.2 | 18.4 | **13.5** |
| FrameJacDot-L-cached | 276 | 396 | 313 | 70.8 | 49.2 | 18.6 | **13.6** |
| JacobianTree-cached | - | **404** | - | - | - | - | - |

</details>
<!-- bench:end family-jacobian -->

<!-- bench:begin family-jacobian-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| JacobianTree | 3.72x (2.96-3.86) | 4.51x (2.74-4.70) | 4.24x (3.63-10.43) | 4.27x (3.61-17.32) | 15.77x (15.15-18.56) | 19.52x (13.88-20.39) |
| BodyJac-L | 1.03x (1.01-1.03) | 1.28x (1.10-1.64) | 2.36x (1.56-4.25) | 2.77x (1.74-4.91) | 19.32x (8.56-19.58) | 18.00x (10.40-18.50) |
| BodyJac-W | 1.03x (1.01-1.03) | 1.28x (1.09-1.63) | 2.32x (1.57-4.10) | 2.78x (1.73-4.89) | 18.86x (8.39-19.07) | 17.92x (10.38-18.62) |
| FrameJac-L | 1.03x (1.02-1.04) | 1.29x (1.09-1.63) | 2.32x (1.58-4.13) | 2.78x (1.74-4.85) | 18.73x (8.38-19.36) | 17.77x (10.34-18.41) |
| FrameJac-W | 1.03x (1.01-1.04) | 1.28x (1.10-1.63) | 2.35x (1.57-4.07) | 2.76x (1.72-4.86) | 18.29x (8.16-18.98) | 17.76x (10.36-18.36) |
| JacDotTree | 1.01x (1.01-1.01) | 0.95x (0.93-1.05) | 1.02x (0.98-1.10) | 1.00x (0.96-1.13) | 3.00x (2.96-3.13) | 3.90x (3.24-4.59) |
| BodyJacDot-L | 1.01x (1.01-1.01) | 1.07x (1.01-1.08) | 1.21x (1.10-1.34) | 1.25x (1.09-1.36) | 7.35x (5.95-7.52) | 8.93x (7.50-9.12) |
| BodyJacDot-W | 1.01x (1.01-1.02) | 1.07x (1.01-1.08) | 1.21x (1.07-1.33) | 1.25x (1.09-1.36) | 7.58x (6.39-7.78) | 8.97x (7.51-9.14) |
| FrameJacDot-L | 1.01x (1.01-1.02) | 1.07x (1.00-1.08) | 1.20x (1.08-1.34) | 1.20x (1.11-1.35) | 7.32x (5.89-7.46) | 8.88x (7.51-9.11) |
| FrameJacDot-W | 1.01x (1.01-1.01) | 1.07x (1.00-1.08) | 1.22x (1.08-1.33) | 1.22x (1.10-1.34) | 7.54x (6.34-7.69) | 8.95x (7.51-9.12) |
<!-- bench:end family-jacobian-end-to-end -->

With the forward kinematics against with the poses cached, body Jacobian (local), ns per
robot:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 227 / 91.6 | 131 / 57.2 | 33.0 / 18.5 | 24.9 / 13.3 | 13.4 / 5.76 | 6.17 / 4.06 |
| A1 / neutral | 138 / 56.4 | 92.7 / 55.5 | 25.7 / 17.6 | 17.9 / 12.9 | 8.82 / 4.78 | 5.24 / 4.14 |
| G1 / neutral | 230 / 90.9 | 171 / 89.9 | 35.6 / 20.9 | 28.4 / 16.7 | 16.2 / 8.96 | 9.53 / 7.56 |
| Go2 / neutral | 139 / 55.9 | 92.1 / 55.8 | 25.4 / 17.3 | 17.9 / 13.0 | 8.80 / 4.87 | 5.26 / 4.14 |
| Go2 / standing | 135 / 56.3 | 91.8 / 55.7 | 25.0 / 17.3 | 17.9 / 12.8 | 8.78 / 4.86 | 5.26 / 4.14 |
| Go2 / crouched | 140 / 55.2 | 91.7 / 55.7 | 25.1 / 17.5 | 17.9 / 12.9 | 8.80 / 4.87 | 5.26 / 4.14 |
| Panda / neutral | 276 / 103 | 157 / 71.4 | 36.8 / 20.3 | 26.8 / 14.3 | 15.6 / 6.78 | 7.37 / 4.83 |
| Talos / neutral | 408 / 155 | 418 / 207 | 123 / 41.3 | 108 / 31.0 | 28.7 / 16.3 | 18.4 / 13.2 |
<!-- bench:end jacobian-cached -->

Frame Jacobian (local), the same:

<!-- bench:begin frame-jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 231 / 97.0 | 134 / 61.0 | 34.9 / 19.1 | 25.1 / 13.3 | 13.7 / 5.97 | 6.24 / 4.13 |
| A1 / neutral | 142 / 62.4 | 94.2 / 57.5 | 26.9 / 17.9 | 18.3 / 13.1 | 9.09 / 5.00 | 5.33 / 4.21 |
| G1 / neutral | 234 / 96.3 | 173 / 93.5 | 36.0 / 21.1 | 28.7 / 17.0 | 16.4 / 9.17 | 9.59 / 7.59 |
| Go2 / neutral | 143 / 60.5 | 93.9 / 58.0 | 26.4 / 17.6 | 18.2 / 13.2 | 9.07 / 5.09 | 5.34 / 4.21 |
| Go2 / standing | 138 / 60.7 | 93.3 / 57.7 | 26.1 / 17.6 | 18.2 / 13.0 | 9.05 / 5.09 | 5.33 / 4.21 |
| Go2 / crouched | 143 / 60.5 | 93.3 / 57.6 | 26.3 / 17.8 | 18.1 / 13.0 | 9.07 / 5.09 | 5.33 / 4.21 |
| Panda / neutral | 278 / 108 | 159 / 74.1 | 37.0 / 20.7 | 27.1 / 14.4 | 15.9 / 7.02 | 7.44 / 4.88 |
| Talos / neutral | 416 / 161 | 421 / 209 | 123 / 41.8 | 108 / 31.3 | 29.1 / 16.5 | 18.5 / 13.3 |
<!-- bench:end frame-jacobian-cached -->

Body Jacobian derivative (local), with the kinematics against with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD 1T with kinematics / cached | SIMD 8T with kinematics / cached | SIMD 16T with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 497 / 174 | 221 / 90.5 | 91.0 / 27.0 | 73.6 / 16.9 | 20.5 / 6.88 | 7.64 / 4.18 |
| A1 / neutral | 536 / 101 | 307 / 72.4 | 115 / 20.6 | 112 / 14.8 | 24.7 / 5.48 | 11.5 / 4.03 |
| G1 / neutral | 952 / 163 | 727 / 120 | 462 / 25.6 | 481 / 21.0 | 47.1 / 10.0 | 23.4 / 7.46 |
| Go2 / neutral | 536 / 101 | 306 / 73.2 | 113 / 20.2 | 107 / 14.7 | 24.7 / 5.42 | 11.5 / 4.05 |
| Go2 / standing | 534 / 102 | 304 / 73.1 | 107 / 20.3 | 106 / 14.8 | 24.7 / 5.42 | 11.5 / 4.05 |
| Go2 / crouched | 544 / 100 | 305 / 73.2 | 110 / 20.2 | 106 / 14.8 | 24.7 / 5.42 | 11.5 / 4.05 |
| Panda / neutral | 590 / 193 | 295 / 111 | 97.3 / 27.7 | 72.0 / 18.2 | 25.1 / 8.23 | 10.2 / 4.88 |
| Talos / neutral | 1,788 / 272 | 1,524 / 324 | 991 / 72.0 | 1,015 / 49.2 | 86.0 / 18.4 | 43.3 / 13.5 |
<!-- bench:end jacobian-derivative-cached -->
