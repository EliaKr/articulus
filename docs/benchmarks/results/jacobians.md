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

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 63.4 | 196 | 21.0 | 15.6 | - | - | 20.8 | 11.4 | 10.9 | 2.51 | **1.32** |
| BodyJac-L | 227 | 223 | 42.6 | 31.4 | 38.9 | 27.9 | 131 | 30.3 | 23.9 | 13.5 | **6.16** |
| BodyJac-W | 244 | 276 | 44.3 | 33.1 | 52.6 | 34.3 | 134 | 31.0 | 24.2 | 14.0 | **6.18** |
| FrameJac-L | 231 | 223 | 42.4 | 32.0 | 42.3 | 27.4 | 133 | 31.8 | 24.2 | 13.8 | **6.23** |
| FrameJac-W | 246 | 277 | 45.1 | 33.4 | 56.3 | 34.0 | 136 | 32.1 | 24.3 | 14.3 | **6.25** |
| BodyJac-L-cached | 92.6 | - | - | - | - | - | 56.7 | 16.5 | 12.7 | 5.78 | **4.08** |
| FrameJac-L-cached | 97.2 | - | - | - | - | - | 58.9 | 16.9 | 12.8 | 5.99 | **4.14** |
| JacDotTree | 358 | 404 | - | - | - | - | 204 | 93.8 | 72.6 | 16.9 | **5.39** |
| BodyJacDot-L | 498 | 665 | - | - | - | - | 223 | 83.9 | 72.5 | 20.6 | **7.83** |
| BodyJacDot-W | 452 | 523 | - | - | - | - | 211 | 82.9 | 71.7 | 18.7 | **7.75** |
| FrameJacDot-L | 500 | 685 | - | - | - | - | 223 | 87.4 | 72.8 | 20.8 | **7.88** |
| FrameJacDot-W | 455 | 547 | - | - | - | - | 213 | 86.0 | 71.9 | 19.0 | **7.78** |
| BodyJacDot-L-cached | 174 | 261 | - | - | - | - | 89.8 | 22.6 | 15.7 | 6.87 | **4.17** |
| FrameJacDot-L-cached | 179 | 263 | - | - | - | - | 90.9 | 22.8 | 15.7 | 7.05 | **4.21** |
| JacobianTree-cached | - | 62.8 | - | - | 22.6 | **15.9** | - | - | - | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 97.2 | 352 | 41.7 | 24.4 | - | - | 37.7 | 13.2 | 12.1 | 4.96 | **1.90** |
| BodyJac-L | 138 | 119 | 34.6 | 21.5 | 25.3 | 19.2 | 90.4 | 25.3 | 17.6 | 8.88 | **5.25** |
| BodyJac-W | 144 | 142 | 35.5 | 22.2 | 37.1 | 20.8 | 91.6 | 25.6 | 17.6 | 9.09 | **5.26** |
| FrameJac-L | 141 | 118 | 33.1 | 22.0 | 30.3 | 19.0 | 91.8 | 26.2 | 17.6 | 9.16 | **5.34** |
| FrameJac-W | 147 | 142 | 34.0 | 22.7 | 41.9 | 20.9 | 93.8 | 26.3 | 17.7 | 9.37 | **5.35** |
| BodyJac-L-cached | 55.8 | - | - | - | - | - | 55.9 | 17.4 | 12.7 | 4.82 | **4.16** |
| FrameJac-L-cached | 60.6 | - | - | - | - | - | 58.5 | 17.8 | 12.9 | 5.09 | **4.22** |
| JacDotTree | 639 | 674 | - | - | - | - | 476 | 232 | 233 | 28.6 | **11.0** |
| BodyJacDot-L | 538 | 790 | - | - | - | - | 303 | 112 | 108 | 24.8 | **11.5** |
| BodyJacDot-W | 521 | 730 | - | - | - | - | 298 | 111 | 107 | 24.0 | **11.4** |
| FrameJacDot-L | 543 | 1,161 | - | - | - | - | 304 | 113 | 107 | 25.1 | **11.5** |
| FrameJacDot-W | 525 | 1,098 | - | - | - | - | 299 | 113 | 107 | 24.3 | **11.5** |
| BodyJacDot-L-cached | 100 | 115 | - | - | - | - | 70.8 | 20.6 | 14.2 | 5.53 | **4.05** |
| FrameJacDot-L-cached | 105 | 126 | - | - | - | - | 72.9 | 20.9 | 14.2 | 5.73 | **4.10** |
| JacobianTree-cached | - | 107 | - | - | 67.2 | **30.0** | - | - | - | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 179 | 708 | 136 | 98.3 | - | - | 107 | 25.4 | 17.8 | 8.63 | **5.09** |
| BodyJac-L | 223 | 211 | 43.7 | 32.0 | 39.4 | 28.7 | 170 | 33.4 | 28.9 | 16.2 | **10.2** |
| BodyJac-W | 237 | 266 | 45.3 | 33.2 | 48.0 | 33.9 | 172 | 33.8 | 29.0 | 16.6 | **10.2** |
| FrameJac-L | 228 | 210 | 42.5 | 32.6 | 40.8 | 28.6 | 172 | 34.2 | 29.0 | 16.4 | **10.3** |
| FrameJac-W | 241 | 266 | 43.9 | 33.8 | 54.3 | 34.0 | 174 | 34.6 | 29.2 | 16.9 | **10.3** |
| BodyJac-L-cached | 88.6 | - | - | - | - | - | 91.6 | 20.2 | 17.0 | 8.98 | **7.59** |
| FrameJac-L-cached | 93.7 | - | - | - | - | - | 94.9 | 20.6 | 17.2 | 9.20 | **7.66** |
| JacDotTree | 1,166 | 1,414 | - | - | - | - | 1,068 | 730 | 793 | 54.6 | **24.6** |
| BodyJacDot-L | 954 | 1,620 | - | - | - | - | 729 | 476 | 483 | 47.2 | **23.4** |
| BodyJacDot-W | 914 | 1,499 | - | - | - | - | 718 | 474 | 478 | 45.7 | **23.4** |
| FrameJacDot-L | 956 | 2,464 | - | - | - | - | 721 | 474 | 478 | 47.6 | **23.6** |
| FrameJacDot-W | 914 | 2,344 | - | - | - | - | 716 | 474 | 477 | 46.0 | **23.5** |
| BodyJacDot-L-cached | 161 | 224 | - | - | - | - | 117 | 23.4 | 21.2 | 10.1 | **7.47** |
| FrameJacDot-L-cached | 167 | 227 | - | - | - | - | 119 | 23.6 | 21.2 | 10.3 | **7.54** |
| JacobianTree-cached | - | 210 | - | - | 232 | **148** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 98.8 | 361 | 43.0 | 24.5 | - | - | 37.9 | 13.4 | 12.3 | 4.98 | **1.90** |
| BodyJac-L | 142 | 120 | 32.9 | 21.7 | 26.1 | 19.0 | 89.3 | 23.1 | 17.4 | 8.88 | **5.27** |
| BodyJac-W | 148 | 140 | 33.8 | 22.5 | 37.9 | 20.7 | 91.1 | 23.5 | 17.5 | 9.10 | **5.27** |
| FrameJac-L | 147 | 118 | 32.2 | 22.3 | 28.9 | 18.9 | 91.7 | 24.0 | 17.6 | 9.18 | **5.33** |
| FrameJac-W | 152 | 140 | 33.7 | 22.9 | 42.4 | 20.8 | 93.2 | 24.3 | 17.7 | 9.38 | **5.34** |
| BodyJac-L-cached | 57.3 | - | - | - | - | - | 55.7 | 16.9 | 12.5 | 4.82 | **4.15** |
| FrameJac-L-cached | 62.4 | - | - | - | - | - | 57.9 | 17.2 | 12.7 | 5.09 | **4.22** |
| JacDotTree | 647 | 702 | - | - | - | - | 477 | 232 | 235 | 28.6 | **11.0** |
| BodyJacDot-L | 544 | 821 | - | - | - | - | 305 | 112 | 113 | 24.8 | **11.5** |
| BodyJacDot-W | 524 | 760 | - | - | - | - | 300 | 111 | 110 | 24.0 | **11.5** |
| FrameJacDot-L | 546 | 1,398 | - | - | - | - | 306 | 112 | 112 | 25.1 | **11.6** |
| FrameJacDot-W | 532 | 1,338 | - | - | - | - | 301 | 111 | 111 | 24.3 | **11.5** |
| BodyJacDot-L-cached | 102 | 116 | - | - | - | - | 71.6 | 19.7 | 14.1 | 5.45 | **4.05** |
| FrameJacDot-L-cached | 106 | 127 | - | - | - | - | 73.4 | 19.9 | 14.1 | 5.65 | **4.08** |
| JacobianTree-cached | - | 107 | - | - | 67.1 | **31.0** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 99.4 | 359 | 41.2 | 24.5 | - | - | 37.4 | 13.2 | 12.0 | 4.98 | **1.90** |
| BodyJac-L | 138 | 125 | 33.6 | 21.3 | 25.9 | 18.8 | 89.4 | 24.3 | 17.4 | 8.89 | **5.27** |
| BodyJac-W | 143 | 145 | 35.6 | 21.9 | 35.9 | 20.6 | 91.0 | 24.4 | 17.5 | 9.10 | **5.27** |
| FrameJac-L | 139 | 125 | 32.4 | 21.7 | 29.7 | 18.6 | 91.5 | 25.3 | 17.6 | 9.16 | **5.33** |
| FrameJac-W | 147 | 145 | 33.0 | 22.5 | 38.3 | 20.5 | 93.0 | 25.4 | 17.7 | 9.39 | **5.34** |
| BodyJac-L-cached | 58.7 | - | - | - | - | - | 55.8 | 16.7 | 12.5 | 4.83 | **4.16** |
| FrameJac-L-cached | 63.3 | - | - | - | - | - | 57.9 | 17.2 | 12.7 | 5.09 | **4.22** |
| JacDotTree | 638 | 683 | - | - | - | - | 476 | 232 | 236 | 28.6 | **11.0** |
| BodyJacDot-L | 535 | 803 | - | - | - | - | 303 | 113 | 109 | 24.8 | **11.5** |
| BodyJacDot-W | 519 | 742 | - | - | - | - | 298 | 113 | 108 | 24.0 | **11.5** |
| FrameJacDot-L | 539 | 1,430 | - | - | - | - | 304 | 114 | 109 | 25.1 | **11.6** |
| FrameJacDot-W | 520 | 1,365 | - | - | - | - | 300 | 112 | 108 | 24.3 | **11.5** |
| BodyJacDot-L-cached | 102 | 116 | - | - | - | - | 71.1 | 19.6 | 14.0 | 5.45 | **4.05** |
| FrameJacDot-L-cached | 106 | 127 | - | - | - | - | 73.3 | 19.8 | 14.1 | 5.65 | **4.08** |
| JacobianTree-cached | - | 108 | - | - | 68.5 | **30.1** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 98.3 | 364 | 42.0 | 24.5 | - | - | 37.9 | 13.1 | 12.1 | 4.98 | **1.90** |
| BodyJac-L | 142 | 129 | 33.2 | 21.7 | 26.0 | 19.0 | 89.5 | 24.2 | 17.3 | 8.88 | **5.27** |
| BodyJac-W | 147 | 149 | 34.3 | 22.4 | 36.6 | 20.7 | 91.3 | 24.4 | 17.4 | 9.10 | **5.27** |
| FrameJac-L | 147 | 126 | 32.3 | 22.3 | 28.9 | 18.9 | 91.6 | 25.3 | 17.6 | 9.17 | **5.33** |
| FrameJac-W | 152 | 149 | 33.3 | 23.0 | 41.0 | 20.8 | 93.2 | 25.4 | 17.7 | 9.38 | **5.34** |
| BodyJac-L-cached | 57.3 | - | - | - | - | - | 55.8 | 16.8 | 12.6 | 4.83 | **4.16** |
| FrameJac-L-cached | 62.5 | - | - | - | - | - | 58.1 | 17.0 | 12.6 | 5.09 | **4.22** |
| JacDotTree | 650 | 692 | - | - | - | - | 477 | 232 | 236 | 28.6 | **11.0** |
| BodyJacDot-L | 550 | 808 | - | - | - | - | 304 | 112 | 111 | 24.8 | **11.5** |
| BodyJacDot-W | 529 | 741 | - | - | - | - | 299 | 111 | 109 | 24.0 | **11.5** |
| FrameJacDot-L | 550 | 1,433 | - | - | - | - | 305 | 113 | 112 | 25.1 | **11.6** |
| FrameJacDot-W | 533 | 1,363 | - | - | - | - | 300 | 112 | 109 | 24.3 | **11.5** |
| BodyJacDot-L-cached | 101 | 116 | - | - | - | - | 71.4 | 19.8 | 14.2 | 5.45 | **4.05** |
| FrameJacDot-L-cached | 105 | 126 | - | - | - | - | 73.3 | 20.0 | 14.1 | 5.65 | **4.08** |
| JacobianTree-cached | - | 108 | - | - | 67.0 | **30.2** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 77.0 | 248 | 28.1 | 18.5 | - | - | 27.9 | 12.2 | 11.4 | 3.52 | **1.55** |
| BodyJac-L | 275 | 249 | 49.3 | 36.0 | 45.6 | 31.0 | 154 | 34.6 | 25.9 | 15.8 | **7.31** |
| BodyJac-W | 295 | 338 | 50.4 | 37.6 | 63.5 | 39.5 | 158 | 35.0 | 26.1 | 16.3 | **7.33** |
| FrameJac-L | 280 | 248 | 47.2 | 36.5 | 45.5 | 30.9 | 157 | 35.6 | 26.1 | 16.0 | **7.37** |
| FrameJac-W | 300 | 339 | 49.0 | 38.1 | 66.6 | 39.2 | 162 | 36.0 | 26.5 | 16.6 | **7.40** |
| BodyJac-L-cached | 104 | - | - | - | - | - | 73.1 | 19.4 | 13.8 | 6.83 | **4.86** |
| FrameJac-L-cached | 109 | - | - | - | - | - | 75.3 | 19.8 | 13.9 | 7.03 | **4.92** |
| JacDotTree | 452 | 532 | - | - | - | - | 294 | 124 | 101 | 22.0 | **7.51** |
| BodyJacDot-L | 592 | 823 | - | - | - | - | 276 | 94.6 | 70.1 | 25.2 | **10.4** |
| BodyJacDot-W | 537 | 654 | - | - | - | - | 265 | 93.5 | 69.8 | 23.1 | **10.3** |
| FrameJacDot-L | 595 | 1,064 | - | - | - | - | 277 | 95.0 | 71.2 | 25.5 | **10.5** |
| FrameJacDot-W | 541 | 909 | - | - | - | - | 265 | 93.4 | 69.9 | 23.4 | **10.5** |
| BodyJacDot-L-cached | 193 | 287 | - | - | - | - | 109 | 25.9 | 17.1 | 8.26 | **4.90** |
| FrameJacDot-L-cached | 197 | 284 | - | - | - | - | 111 | 26.2 | 17.1 | 8.45 | **4.94** |
| JacobianTree-cached | - | 78.5 | - | - | 33.7 | **19.4** | - | - | - | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| JacobianTree | 319 | 1,386 | 364 | 344 | - | - | 405 | 170 | 163 | 15.5 | **9.14** |
| BodyJac-L | 391 | 390 | 65.6 | 51.8 | 71.0 | 51.1 | 401 | 126 | 114 | 28.6 | **18.4** |
| BodyJac-W | 414 | 504 | 68.3 | 54.1 | 84.8 | 62.0 | 400 | 126 | 113 | 29.3 | **18.5** |
| FrameJac-L | 394 | 390 | 65.5 | 52.6 | 68.6 | 50.7 | 398 | 126 | 114 | 28.9 | **18.5** |
| FrameJac-W | 419 | 502 | 68.2 | 54.8 | 82.8 | 62.2 | 402 | 127 | 114 | 29.7 | **18.6** |
| BodyJac-L-cached | 139 | - | - | - | - | - | 212 | 39.4 | 31.5 | 16.4 | **13.4** |
| FrameJac-L-cached | 148 | - | - | - | - | - | 212 | 39.7 | 31.7 | 16.6 | **13.4** |
| JacDotTree | 2,133 | 2,724 | - | - | - | - | 2,303 | 1,567 | 1,611 | 99.6 | **46.0** |
| BodyJacDot-L | 1,762 | 3,140 | - | - | - | - | 1,462 | 976 | 1,009 | 86.2 | **43.2** |
| BodyJacDot-W | 1,659 | 2,922 | - | - | - | - | 1,421 | 969 | 999 | 83.3 | **43.1** |
| FrameJacDot-L | 1,745 | 4,476 | - | - | - | - | 1,436 | 971 | 996 | 86.5 | **43.3** |
| FrameJacDot-W | 1,664 | 4,276 | - | - | - | - | 1,419 | 965 | 995 | 83.5 | **43.3** |
| BodyJacDot-L-cached | 256 | 400 | - | - | - | - | 319 | 70.0 | 50.0 | 18.6 | **13.7** |
| FrameJacDot-L-cached | 260 | 397 | - | - | - | - | 308 | 69.4 | 49.8 | 18.7 | **13.7** |
| JacobianTree-cached | - | **393** | - | - | 522 | 423 | - | - | - | - | - |

</details>
<!-- bench:end family-jacobian -->

<!-- bench:begin family-jacobian-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| JacobianTree | 15.95x (15.43-18.73) | 19.20x (13.72-20.14) |
| BodyJac-L | 19.25x (8.51-19.67) | 17.48x (10.37-18.78) |
| BodyJac-W | 18.79x (8.27-19.18) | 17.55x (10.33-18.76) |
| FrameJac-L | 18.68x (8.40-19.45) | 17.31x (10.34-18.44) |
| FrameJac-W | 18.25x (8.11-18.93) | 17.31x (10.30-18.49) |
| JacDotTree | 3.04x (2.95-3.09) | 3.84x (3.23-4.77) |
| BodyJacDot-L | 7.34x (5.91-7.65) | 8.76x (7.52-9.23) |
| BodyJacDot-W | 7.56x (6.37-7.74) | 8.83x (7.52-9.16) |
| FrameJacDot-L | 7.30x (5.88-7.46) | 8.73x (7.51-9.06) |
| FrameJacDot-W | 7.52x (6.29-7.67) | 8.81x (7.51-9.09) |
<!-- bench:end family-jacobian-end-to-end -->

With the forward kinematics against with the poses cached, body Jacobian (local), ns per
robot:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 227 / 92.6 | 131 / 56.7 | 30.3 / 16.5 | 23.9 / 12.7 | 13.5 / 5.78 | 6.16 / 4.08 |
| A1 / neutral | 138 / 55.8 | 90.4 / 55.9 | 25.3 / 17.4 | 17.6 / 12.7 | 8.88 / 4.82 | 5.25 / 4.16 |
| G1 / neutral | 223 / 88.6 | 170 / 91.6 | 33.4 / 20.2 | 28.9 / 17.0 | 16.2 / 8.98 | 10.2 / 7.59 |
| Go2 / neutral | 142 / 57.3 | 89.3 / 55.7 | 23.1 / 16.9 | 17.4 / 12.5 | 8.88 / 4.82 | 5.27 / 4.15 |
| Go2 / standing | 138 / 58.7 | 89.4 / 55.8 | 24.3 / 16.7 | 17.4 / 12.5 | 8.89 / 4.83 | 5.27 / 4.16 |
| Go2 / crouched | 142 / 57.3 | 89.5 / 55.8 | 24.2 / 16.8 | 17.3 / 12.6 | 8.88 / 4.83 | 5.27 / 4.16 |
| Panda / neutral | 275 / 104 | 154 / 73.1 | 34.6 / 19.4 | 25.9 / 13.8 | 15.8 / 6.83 | 7.31 / 4.86 |
| Talos / neutral | 391 / 139 | 401 / 212 | 126 / 39.4 | 114 / 31.5 | 28.6 / 16.4 | 18.4 / 13.4 |
<!-- bench:end jacobian-cached -->

Frame Jacobian (local), the same:

<!-- bench:begin frame-jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD 1T with FK / cached | SIMD 8T with FK / cached | SIMD 16T with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 231 / 97.2 | 133 / 58.9 | 31.8 / 16.9 | 24.2 / 12.8 | 13.8 / 5.99 | 6.23 / 4.14 |
| A1 / neutral | 141 / 60.6 | 91.8 / 58.5 | 26.2 / 17.8 | 17.6 / 12.9 | 9.16 / 5.09 | 5.34 / 4.22 |
| G1 / neutral | 228 / 93.7 | 172 / 94.9 | 34.2 / 20.6 | 29.0 / 17.2 | 16.4 / 9.20 | 10.3 / 7.66 |
| Go2 / neutral | 147 / 62.4 | 91.7 / 57.9 | 24.0 / 17.2 | 17.6 / 12.7 | 9.18 / 5.09 | 5.33 / 4.22 |
| Go2 / standing | 139 / 63.3 | 91.5 / 57.9 | 25.3 / 17.2 | 17.6 / 12.7 | 9.16 / 5.09 | 5.33 / 4.22 |
| Go2 / crouched | 147 / 62.5 | 91.6 / 58.1 | 25.3 / 17.0 | 17.6 / 12.6 | 9.17 / 5.09 | 5.33 / 4.22 |
| Panda / neutral | 280 / 109 | 157 / 75.3 | 35.6 / 19.8 | 26.1 / 13.9 | 16.0 / 7.03 | 7.37 / 4.92 |
| Talos / neutral | 394 / 148 | 398 / 212 | 126 / 39.7 | 114 / 31.7 | 28.9 / 16.6 | 18.5 / 13.4 |
<!-- bench:end frame-jacobian-cached -->

Body Jacobian derivative (local), with the kinematics against with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD 1T with kinematics / cached | SIMD 8T with kinematics / cached | SIMD 16T with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 498 / 174 | 223 / 89.8 | 83.9 / 22.6 | 72.5 / 15.7 | 20.6 / 6.87 | 7.83 / 4.17 |
| A1 / neutral | 538 / 100 | 303 / 70.8 | 112 / 20.6 | 108 / 14.2 | 24.8 / 5.53 | 11.5 / 4.05 |
| G1 / neutral | 954 / 161 | 729 / 117 | 476 / 23.4 | 483 / 21.2 | 47.2 / 10.1 | 23.4 / 7.47 |
| Go2 / neutral | 544 / 102 | 305 / 71.6 | 112 / 19.7 | 113 / 14.1 | 24.8 / 5.45 | 11.5 / 4.05 |
| Go2 / standing | 535 / 102 | 303 / 71.1 | 113 / 19.6 | 109 / 14.0 | 24.8 / 5.45 | 11.5 / 4.05 |
| Go2 / crouched | 550 / 101 | 304 / 71.4 | 112 / 19.8 | 111 / 14.2 | 24.8 / 5.45 | 11.5 / 4.05 |
| Panda / neutral | 592 / 193 | 276 / 109 | 94.6 / 25.9 | 70.1 / 17.1 | 25.2 / 8.26 | 10.4 / 4.90 |
| Talos / neutral | 1,762 / 256 | 1,462 / 319 | 976 / 70.0 | 1,009 / 50.0 | 86.2 / 18.6 | 43.2 / 13.7 |
<!-- bench:end jacobian-derivative-cached -->
