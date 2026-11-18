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
| JacobianTree | 64.0 | 192 | 23.6 | 11.3 | 10.9 | 2.55 | **1.32** |
| BodyJac-L | 228 | 219 | 139 | 22.2 | 21.5 | 11.7 | **3.77** |
| BodyJac-W | 244 | 271 | 142 | 22.1 | 21.8 | 12.2 | **3.80** |
| FrameJac-L | 231 | 218 | 142 | 22.3 | 21.7 | 11.9 | **3.84** |
| FrameJac-W | 247 | 271 | 145 | 22.7 | 22.0 | 12.4 | **3.87** |
| BodyJac-L-cached | 92.9 | - | 56.6 | 10.5 | 9.32 | 3.54 | **1.51** |
| FrameJac-L-cached | 97.9 | - | 59.5 | 10.8 | 9.51 | 3.79 | **1.61** |
| JacDotTree | 361 | 402 | 223 | 97.9 | 75.9 | 17.1 | **6.05** |
| BodyJacDot-L | 499 | 654 | 225 | 74.5 | 66.6 | 19.4 | **5.88** |
| BodyJacDot-W | 449 | 513 | 215 | 74.0 | 66.1 | 17.5 | **5.79** |
| FrameJacDot-L | 501 | 669 | 227 | 76.0 | 67.7 | 19.6 | **5.91** |
| FrameJacDot-W | 452 | 531 | 216 | 74.5 | 66.3 | 17.7 | **5.83** |
| BodyJacDot-L-cached | 174 | 252 | 94.2 | 16.5 | 13.6 | 5.05 | **1.68** |
| FrameJacDot-L-cached | 179 | 254 | 95.6 | 16.7 | 13.7 | 5.32 | **1.76** |
| JacobianTree-cached | - | **62.8** | - | - | - | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 98.2 | 351 | 40.5 | 12.7 | 12.2 | 4.98 | **1.90** |
| BodyJac-L | 138 | 120 | 90.4 | 17.0 | 14.9 | 6.17 | **2.31** |
| BodyJac-W | 144 | 141 | 91.9 | 17.3 | 15.0 | 6.39 | **2.32** |
| FrameJac-L | 142 | 119 | 92.7 | 17.7 | 15.1 | 6.64 | **2.39** |
| FrameJac-W | 148 | 140 | 94.2 | 18.5 | 15.2 | 6.86 | **2.39** |
| BodyJac-L-cached | 55.6 | - | 51.9 | 12.3 | 9.77 | 2.14 | **1.16** |
| FrameJac-L-cached | 60.7 | - | 55.1 | 12.5 | 9.93 | 2.39 | **1.25** |
| JacDotTree | 637 | 680 | 546 | 242 | 248 | 29.3 | **11.5** |
| BodyJacDot-L | 540 | 794 | 310 | 111 | 125 | 23.3 | **9.22** |
| BodyJacDot-W | 519 | 735 | 304 | 110 | 124 | 22.5 | **9.19** |
| FrameJacDot-L | 542 | 1,037 | 309 | 111 | 124 | 23.6 | **9.20** |
| FrameJacDot-W | 522 | 975 | 305 | 111 | 124 | 22.8 | **9.18** |
| BodyJacDot-L-cached | 101 | 115 | 71.4 | 14.4 | 11.6 | 2.85 | **1.24** |
| FrameJacDot-L-cached | 106 | 126 | 73.2 | 14.7 | 11.7 | 3.12 | **1.32** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 176 | 704 | 132 | 26.2 | 16.4 | 8.58 | **5.02** |
| BodyJac-L | 229 | 209 | 181 | 31.3 | 26.9 | 11.7 | **4.23** |
| BodyJac-W | 242 | 261 | 183 | 31.5 | 27.1 | 12.1 | **4.25** |
| FrameJac-L | 233 | 207 | 184 | 31.7 | 27.2 | 12.0 | **4.32** |
| FrameJac-W | 246 | 264 | 187 | 32.3 | 27.5 | 12.4 | **4.34** |
| BodyJac-L-cached | 90.8 | - | 104 | 20.4 | 16.3 | 4.95 | **1.72** |
| FrameJac-L-cached | 96.0 | - | 107 | 21.0 | 16.4 | 5.16 | **1.82** |
| JacDotTree | 1,167 | 1,416 | 1,186 | 735 | 735 | 54.1 | **25.0** |
| BodyJacDot-L | 956 | 1,622 | 765 | 502 | 510 | 42.8 | **18.2** |
| BodyJacDot-W | 913 | 1,504 | 756 | 496 | 510 | 41.3 | **18.1** |
| FrameJacDot-L | 960 | 2,170 | 772 | 501 | 509 | 43.1 | **18.2** |
| FrameJacDot-W | 917 | 2,052 | 761 | 498 | 509 | 41.5 | **18.1** |
| BodyJacDot-L-cached | 162 | 223 | 140 | 24.7 | 20.1 | 6.26 | **1.85** |
| FrameJacDot-L-cached | 168 | 227 | 140 | 24.9 | 19.3 | 6.52 | **1.93** |
| JacobianTree-cached | - | **210** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.1 | 369 | 40.7 | 13.2 | 11.9 | 4.97 | **1.90** |
| BodyJac-L | 142 | 120 | 90.7 | 16.7 | 14.8 | 6.14 | **2.32** |
| BodyJac-W | 148 | 141 | 92.1 | 17.2 | 14.9 | 6.35 | **2.32** |
| FrameJac-L | 146 | 119 | 92.9 | 17.6 | 15.0 | 6.60 | **2.39** |
| FrameJac-W | 152 | 141 | 94.4 | 18.4 | 15.2 | 6.82 | **2.39** |
| BodyJac-L-cached | 57.2 | - | 51.8 | 12.2 | 9.61 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.4 | - | 55.1 | 12.4 | 9.87 | 2.38 | **1.25** |
| JacDotTree | 639 | 715 | 546 | 280 | 244 | 29.2 | **11.5** |
| BodyJacDot-L | 539 | 835 | 309 | 112 | 111 | 23.4 | **9.21** |
| BodyJacDot-W | 520 | 771 | 307 | 111 | 112 | 22.5 | **9.18** |
| FrameJacDot-L | 543 | 1,207 | 313 | 112 | 111 | 23.6 | **9.20** |
| FrameJacDot-W | 524 | 1,146 | 307 | 112 | 111 | 22.8 | **9.16** |
| BodyJacDot-L-cached | 103 | 115 | 71.7 | 14.6 | 11.5 | 2.87 | **1.24** |
| FrameJacDot-L-cached | 107 | 126 | 73.4 | 14.9 | 11.5 | 3.11 | **1.32** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.5 | 349 | 41.2 | 13.3 | 12.0 | 4.96 | **1.90** |
| BodyJac-L | 136 | 120 | 89.6 | 16.6 | 14.8 | 6.14 | **2.31** |
| BodyJac-W | 142 | 137 | 91.1 | 17.5 | 14.9 | 6.36 | **2.32** |
| FrameJac-L | 141 | 118 | 91.8 | 17.8 | 15.1 | 6.61 | **2.39** |
| FrameJac-W | 148 | 137 | 93.2 | 17.9 | 15.2 | 6.83 | **2.39** |
| BodyJac-L-cached | 57.2 | - | 51.6 | 12.1 | 9.61 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.4 | - | 54.7 | 12.5 | 9.81 | 2.38 | **1.25** |
| JacDotTree | 634 | 676 | 545 | 279 | 242 | 29.2 | **11.5** |
| BodyJacDot-L | 537 | 799 | 304 | 107 | 115 | 23.4 | **9.21** |
| BodyJacDot-W | 516 | 729 | 301 | 106 | 113 | 22.5 | **9.18** |
| FrameJacDot-L | 539 | 1,167 | 305 | 108 | 115 | 23.6 | **9.20** |
| FrameJacDot-W | 521 | 1,107 | 302 | 107 | 114 | 22.7 | **9.16** |
| BodyJacDot-L-cached | 101 | 116 | 71.7 | 14.7 | 11.5 | 2.87 | **1.24** |
| FrameJacDot-L-cached | 106 | 126 | 73.5 | 14.7 | 11.6 | 3.11 | **1.32** |
| JacobianTree-cached | - | **108** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 99.6 | 355 | 40.7 | 13.2 | 12.0 | 4.97 | **1.90** |
| BodyJac-L | 143 | 120 | 89.4 | 16.7 | 14.9 | 6.14 | **2.31** |
| BodyJac-W | 150 | 140 | 90.8 | 17.2 | 14.9 | 6.35 | **2.32** |
| FrameJac-L | 149 | 119 | 91.6 | 17.5 | 15.1 | 6.61 | **2.39** |
| FrameJac-W | 153 | 142 | 93.1 | 17.9 | 15.1 | 6.83 | **2.39** |
| BodyJac-L-cached | 57.4 | - | 51.6 | 11.6 | 9.59 | 2.14 | **1.16** |
| FrameJac-L-cached | 62.6 | - | 54.6 | 12.0 | 9.79 | 2.38 | **1.25** |
| JacDotTree | 653 | 684 | 546 | 276 | 244 | 29.2 | **11.5** |
| BodyJacDot-L | 548 | 796 | 305 | 107 | 118 | 23.4 | **9.21** |
| BodyJacDot-W | 529 | 735 | 301 | 106 | 113 | 22.5 | **9.17** |
| FrameJacDot-L | 554 | 1,177 | 305 | 107 | 115 | 23.6 | **9.20** |
| FrameJacDot-W | 533 | 1,118 | 302 | 107 | 114 | 22.8 | **9.17** |
| BodyJacDot-L-cached | 104 | 116 | 71.5 | 14.2 | 11.6 | 2.87 | **1.24** |
| FrameJacDot-L-cached | 107 | 126 | 73.2 | 14.3 | 11.7 | 3.11 | **1.32** |
| JacobianTree-cached | - | **107** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 77.0 | 249 | 30.0 | 11.8 | 11.3 | 3.56 | **1.56** |
| BodyJac-L | 277 | 249 | 159 | 26.3 | 24.1 | 13.4 | **4.43** |
| BodyJac-W | 294 | 340 | 163 | 26.9 | 24.4 | 14.0 | **4.46** |
| FrameJac-L | 279 | 249 | 162 | 26.7 | 24.4 | 13.6 | **4.53** |
| FrameJac-W | 297 | 338 | 166 | 27.2 | 24.7 | 14.2 | **4.56** |
| BodyJac-L-cached | 104 | - | 68.7 | 13.5 | 11.1 | 4.16 | **1.73** |
| FrameJac-L-cached | 110 | - | 72.0 | 13.8 | 11.3 | 4.39 | **1.83** |
| JacDotTree | 456 | 532 | 339 | 139 | 108 | 22.3 | **7.91** |
| BodyJacDot-L | 593 | 822 | 285 | 83.7 | 71.1 | 23.7 | **7.85** |
| BodyJacDot-W | 535 | 653 | 280 | 82.4 | 69.5 | 21.5 | **7.75** |
| FrameJacDot-L | 600 | 980 | 291 | 84.4 | 74.3 | 23.9 | **7.99** |
| FrameJacDot-W | 539 | 829 | 283 | 82.5 | 73.1 | 21.7 | **7.89** |
| BodyJacDot-L-cached | 194 | 290 | 111 | 19.5 | 15.1 | 6.09 | **1.92** |
| FrameJacDot-L-cached | 198 | 289 | 112 | 19.7 | 15.2 | 6.32 | **2.00** |
| JacobianTree-cached | - | **79.0** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 326 | 1,424 | 406 | 171 | 163 | 15.4 | **9.09** |
| BodyJac-L | 400 | 397 | 422 | 133 | 141 | 20.6 | **9.54** |
| BodyJac-W | 425 | 512 | 428 | 130 | 141 | 21.4 | **9.57** |
| FrameJac-L | 406 | 398 | 426 | 127 | 143 | 20.9 | **9.64** |
| FrameJac-W | 430 | 513 | 430 | 132 | 142 | 21.7 | **9.69** |
| BodyJac-L-cached | 143 | - | 231 | 48.1 | 38.2 | 8.68 | **3.90** |
| FrameJac-L-cached | 148 | - | 231 | 48.1 | 38.4 | 8.99 | **4.03** |
| JacDotTree | 2,225 | 2,787 | 2,485 | 1,616 | 1,662 | 101 | **48.4** |
| BodyJacDot-L | 1,776 | 3,212 | 1,645 | 1,092 | 1,141 | 81.4 | **35.6** |
| BodyJacDot-W | 1,695 | 2,999 | 1,630 | 1,091 | 1,145 | 78.7 | **35.5** |
| FrameJacDot-L | 1,788 | 4,085 | 1,662 | 1,091 | 1,143 | 81.8 | **35.8** |
| FrameJacDot-W | 1,701 | 3,848 | 1,639 | 1,089 | 1,140 | 79.1 | **35.7** |
| BodyJacDot-L-cached | 261 | 400 | 409 | 82.6 | 58.4 | 11.8 | **4.29** |
| FrameJacDot-L-cached | 268 | 399 | 406 | 83.0 | 58.2 | 12.0 | **4.34** |
| JacobianTree-cached | - | **397** | - | - | - | - | - |

</details>
<!-- bench:end family-jacobian -->

<!-- bench:begin family-jacobian-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| JacobianTree | 3.73x (2.97-3.82) | 4.60x (2.82-4.79) | 4.41x (3.50-12.04) | 4.50x (3.57-19.74) | 15.89x (15.32-18.43) | 19.44x (14.09-20.33) |
| BodyJac-L | 1.03x (1.01-1.05) | 1.34x (1.10-1.63) | 3.02x (1.80-5.31) | 3.08x (1.86-6.21) | 27.01x (9.60-27.33) | 39.59x (16.55-41.08) |
| BodyJac-W | 1.03x (1.01-1.05) | 1.34x (1.10-1.62) | 2.94x (1.85-5.15) | 3.08x (1.85-6.16) | 26.10x (9.23-26.46) | 39.40x (16.43-41.11) |
| FrameJac-L | 1.03x (1.01-1.04) | 1.34x (1.10-1.61) | 2.95x (1.86-5.10) | 3.05x (1.83-6.03) | 25.39x (9.46-26.54) | 38.52x (16.25-39.83) |
| FrameJac-W | 1.03x (1.01-1.04) | 1.34x (1.10-1.60) | 2.90x (1.84-5.11) | 3.03x (1.82-5.93) | 24.70x (9.11-25.62) | 38.38x (16.13-39.79) |
| JacDotTree | 1.01x (1.01-1.01) | 0.93x (0.92-0.99) | 1.06x (0.97-1.28) | 1.32x (1.08-1.35) | 2.97x (2.93-3.07) | 3.69x (3.12-4.37) |
| BodyJacDot-L | 1.01x (1.01-1.02) | 1.08x (1.01-1.11) | 1.23x (1.10-1.41) | 1.25x (1.11-1.41) | 7.86x (6.22-7.94) | 11.02x (8.92-11.05) |
| BodyJacDot-W | 1.01x (1.01-1.02) | 1.07x (1.00-1.11) | 1.24x (1.09-1.41) | 1.26x (1.11-1.42) | 8.11x (6.78-8.19) | 11.07x (8.94-11.24) |
| FrameJacDot-L | 1.01x (1.00-1.01) | 1.08x (1.00-1.11) | 1.23x (1.08-1.40) | 1.26x (1.10-1.41) | 7.79x (6.14-7.86) | 11.03x (8.88-11.13) |
| FrameJacDot-W | 1.01x (1.01-1.02) | 1.07x (0.99-1.12) | 1.23x (1.08-1.40) | 1.26x (1.11-1.43) | 8.06x (6.72-8.10) | 11.08x (8.90-11.17) |
<!-- bench:end family-jacobian-end-to-end -->

With the forward kinematics against with the poses cached, body Jacobian (local), ns per
robot:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 228 / 92.9 | 139 / 56.6 | 22.2 / 10.5 | 21.5 / 9.32 | 11.7 / 3.54 | 3.77 / 1.51 |
| A1 / neutral | 138 / 55.6 | 90.4 / 51.9 | 17.0 / 12.3 | 14.9 / 9.77 | 6.17 / 2.14 | 2.31 / 1.16 |
| G1 / neutral | 229 / 90.8 | 181 / 104 | 31.3 / 20.4 | 26.9 / 16.3 | 11.7 / 4.95 | 4.23 / 1.72 |
| Go2 / neutral | 142 / 57.2 | 90.7 / 51.8 | 16.7 / 12.2 | 14.8 / 9.61 | 6.14 / 2.14 | 2.32 / 1.16 |
| Go2 / standing | 136 / 57.2 | 89.6 / 51.6 | 16.6 / 12.1 | 14.8 / 9.61 | 6.14 / 2.14 | 2.31 / 1.16 |
| Go2 / crouched | 143 / 57.4 | 89.4 / 51.6 | 16.7 / 11.6 | 14.9 / 9.59 | 6.14 / 2.14 | 2.31 / 1.16 |
| Panda / neutral | 277 / 104 | 159 / 68.7 | 26.3 / 13.5 | 24.1 / 11.1 | 13.4 / 4.16 | 4.43 / 1.73 |
| Talos / neutral | 400 / 143 | 422 / 231 | 133 / 48.1 | 141 / 38.2 | 20.6 / 8.68 | 9.54 / 3.90 |
<!-- bench:end jacobian-cached -->

Frame Jacobian (local), the same:

<!-- bench:begin frame-jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 231 / 97.9 | 142 / 59.5 | 22.3 / 10.8 | 21.7 / 9.51 | 11.9 / 3.79 | 3.84 / 1.61 |
| A1 / neutral | 142 / 60.7 | 92.7 / 55.1 | 17.7 / 12.5 | 15.1 / 9.93 | 6.64 / 2.39 | 2.39 / 1.25 |
| G1 / neutral | 233 / 96.0 | 184 / 107 | 31.7 / 21.0 | 27.2 / 16.4 | 12.0 / 5.16 | 4.32 / 1.82 |
| Go2 / neutral | 146 / 62.4 | 92.9 / 55.1 | 17.6 / 12.4 | 15.0 / 9.87 | 6.60 / 2.38 | 2.39 / 1.25 |
| Go2 / standing | 141 / 62.4 | 91.8 / 54.7 | 17.8 / 12.5 | 15.1 / 9.81 | 6.61 / 2.38 | 2.39 / 1.25 |
| Go2 / crouched | 149 / 62.6 | 91.6 / 54.6 | 17.5 / 12.0 | 15.1 / 9.79 | 6.61 / 2.38 | 2.39 / 1.25 |
| Panda / neutral | 279 / 110 | 162 / 72.0 | 26.7 / 13.8 | 24.4 / 11.3 | 13.6 / 4.39 | 4.53 / 1.83 |
| Talos / neutral | 406 / 148 | 426 / 231 | 127 / 48.1 | 143 / 38.4 | 20.9 / 8.99 | 9.64 / 4.03 |
<!-- bench:end frame-jacobian-cached -->

Body Jacobian derivative (local), with the kinematics against with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD 1T with kinematics / cached | SIMD 8T with kinematics / cached | SIMD 16T with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 499 / 174 | 225 / 94.2 | 74.5 / 16.5 | 66.6 / 13.6 | 19.4 / 5.05 | 5.88 / 1.68 |
| A1 / neutral | 540 / 101 | 310 / 71.4 | 111 / 14.4 | 125 / 11.6 | 23.3 / 2.85 | 9.22 / 1.24 |
| G1 / neutral | 956 / 162 | 765 / 140 | 502 / 24.7 | 510 / 20.1 | 42.8 / 6.26 | 18.2 / 1.85 |
| Go2 / neutral | 539 / 103 | 309 / 71.7 | 112 / 14.6 | 111 / 11.5 | 23.4 / 2.87 | 9.21 / 1.24 |
| Go2 / standing | 537 / 101 | 304 / 71.7 | 107 / 14.7 | 115 / 11.5 | 23.4 / 2.87 | 9.21 / 1.24 |
| Go2 / crouched | 548 / 104 | 305 / 71.5 | 107 / 14.2 | 118 / 11.6 | 23.4 / 2.87 | 9.21 / 1.24 |
| Panda / neutral | 593 / 194 | 285 / 111 | 83.7 / 19.5 | 71.1 / 15.1 | 23.7 / 6.09 | 7.85 / 1.92 |
| Talos / neutral | 1,776 / 261 | 1,645 / 409 | 1,092 / 82.6 | 1,141 / 58.4 | 81.4 / 11.8 | 35.6 / 4.29 |
<!-- bench:end jacobian-derivative-cached -->
