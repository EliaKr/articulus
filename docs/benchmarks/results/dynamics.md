---
hide:
  - toc
---

# Dynamics

RNEA, ABA and CRBA. CRBA is position-only: it reads `q` but not `v`/`a`/`tau`, and writes
the dense joint-space mass matrix. Pinocchio's CRBA is called with its default (`LOCAL`)
convention, which computes the same output; its `WORLD` convention also computes the
centroidal momentum matrix. The scalar CPU CRBA is a world-frame algorithm: composite
inertias are summed in origin-referenced form, and every entry is one 6-term dot product
$\langle S_{W,i}, I^c_{W,j}S_{W,j}\rangle$ of world-frame quantities. The SIMD CRBA uses
the same formulation; the CUDA CRBA keeps the local-frame ancestor walk, since the
world-frame version needs per-thread world transforms in global memory and was measured
slower there.

<!-- bench:begin family-dynamics -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 405 | 712 | 60.2 | 46.3 | 95.4 | 62.8 | 168 | 44.1 | 29.4 | 18.9 | **6.14** |
| ABA | 955 | 1,556 | 136 | 100 | 202 | 136 | 468 | 100 | 68.0 | 54.3 | **40.2** |
| CRBA | 350 | 362 | 56.9 | 45.4 | 51.9 | 48.8 | 174 | 41.5 | 29.8 | 21.6 | **6.67** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 649 | 1,235 | 93.2 | 75.9 | 163 | 105 | 288 | 54.0 | 41.5 | 32.9 | **12.1** |
| ABA | 1,650 | 2,507 | 214 | 168 | 323 | 219 | 795 | 137 | 102 | 89.2 | **66.2** |
| CRBA | 582 | 550 | 85.0 | 73.3 | 76.8 | 69.8 | 315 | 54.9 | 43.7 | 32.8 | **12.6** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1,194 | 2,429 | 158 | 129 | 314 | 202 | 558 | 86.7 | 70.1 | 61.5 | **26.7** |
| ABA | 3,170 | 5,245 | 404 | 311 | 668 | 462 | 1,494 | 231 | 191 | 166 | **125** |
| CRBA | 1,131 | 1,270 | 173 | 147 | 189 | 177 | 874 | 182 | 197 | 71.8 | **29.6** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 652 | 1,207 | 91.9 | 76.2 | 160 | 105 | 288 | 55.5 | 38.4 | 32.9 | **12.1** |
| ABA | 1,610 | 2,512 | 213 | 169 | 322 | 221 | 796 | 137 | 100.0 | 89.1 | **66.1** |
| CRBA | 587 | 540 | 86.5 | 73.6 | 76.4 | 69.6 | 326 | 56.5 | 42.9 | 32.9 | **12.7** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 639 | 1,233 | 90.2 | 74.8 | 162 | 105 | 288 | 58.0 | 38.7 | 32.9 | **12.1** |
| ABA | 1,628 | 2,510 | 212 | 167 | 322 | 218 | 803 | 136 | 100 | 89.7 | **66.2** |
| CRBA | 575 | 531 | 84.0 | 72.3 | 74.9 | 69.4 | 326 | 56.6 | 42.8 | 32.8 | **12.7** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 656 | 1,237 | 93.6 | 76.6 | 164 | 105 | 288 | 58.1 | 38.7 | 32.9 | **12.1** |
| ABA | 1,618 | 2,516 | 214 | 168 | 322 | 219 | 798 | 137 | 101 | 89.3 | **66.2** |
| CRBA | 592 | 544 | 86.2 | 74.1 | 76.5 | 69.8 | 328 | 57.7 | 42.5 | 32.8 | **12.7** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 498 | 917 | 72.7 | 56.4 | 122 | 79.1 | 208 | 47.0 | 30.7 | 24.3 | **8.67** |
| ABA | 1,258 | 2,016 | 166 | 126 | 261 | 177 | 595 | 112 | 79.3 | 67.7 | **50.9** |
| CRBA | 457 | 507 | 71.3 | 56.8 | 69.8 | 63.6 | 238 | 44.6 | 34.5 | 29.2 | **10.9** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2,176 | 4,760 | 283 | 238 | 609 | 401 | 1,099 | 166 | 134 | 116 | **52.4** |
| ABA | 5,918 | 10,352 | 760 | 589 | 1,329 | 931 | 2,976 | 432 | 378 | 315 | **237** |
| CRBA | 2,416 | 2,916 | 548 | 612 | 681 | 710 | 3,596 | 1,479 | 1,482 | 178 | **75.4** |

</details>
<!-- bench:end family-dynamics -->

<!-- bench:begin family-dynamics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.02x (1.01-1.03) | 1.02x (1.02-1.06) | 1.25x (1.17-1.43) | 1.47x (1.35-1.58) | 3.45x (3.28-3.61) | 4.49x (3.74-5.50) |
| ABA | 1.01x (1.01-1.01) | 1.01x (0.99-1.03) | 1.14x (1.05-1.24) | 1.21x (1.18-1.24) | 2.11x (2.04-2.14) | 1.79x (1.75-1.84) |
| CRBA | 1.01x (1.00-1.01) | 1.02x (0.98-1.06) | 1.20x (1.02-1.30) | 1.26x (1.06-1.35) | 8.48x (6.06-15.50) | 11.53x (9.12-18.26) |
<!-- bench:end family-dynamics-end-to-end -->
