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
| RNEA | 408 | 714 | 86.7 | 46.6 | 95.1 | 63.1 | 170 | 40.3 | 29.8 | 18.6 | **5.49** |
| ABA | 1,000 | 1,561 | 139 | 101 | 202 | 136 | 468 | 94.0 | 68.9 | 54.6 | **39.5** |
| CRBA | 350 | 356 | 92.8 | 46.3 | 50.9 | 48.6 | 173 | 47.7 | 30.9 | 24.2 | **8.79** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 654 | 1,240 | 109 | 75.6 | 163 | 106 | 275 | 58.8 | 41.6 | 32.1 | **10.5** |
| ABA | 1,610 | 2,512 | 219 | 168 | 322 | 218 | 774 | 137 | 104 | 89.3 | **65.5** |
| CRBA | 587 | 541 | 103 | 73.9 | 76.0 | 70.7 | 306 | 62.3 | 45.2 | 37.4 | **16.8** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1,202 | 2,422 | 163 | 130 | 314 | 203 | 534 | 90.6 | 70.1 | 62.3 | **26.2** |
| ABA | 3,104 | 5,268 | 400 | 311 | 671 | 461 | 1,469 | 234 | 187 | 168 | **126** |
| CRBA | 1,138 | 1,267 | 178 | 148 | 188 | 174 | 761 | 125 | 108 | 93.1 | **48.9** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 656 | 1,202 | 102 | 76.0 | 159 | 106 | 277 | 54.3 | 40.9 | 32.1 | **10.3** |
| ABA | 1,642 | 2,510 | 221 | 169 | 323 | 221 | 772 | 136 | 104 | 89.5 | **65.5** |
| CRBA | 597 | 539 | 100.0 | 73.8 | 75.4 | 70.0 | 309 | 61.3 | 45.5 | 37.4 | **16.8** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 645 | 1,235 | 100 | 74.6 | 162 | 105 | 277 | 54.9 | 40.9 | 32.1 | **10.3** |
| ABA | 1,605 | 2,504 | 218 | 168 | 322 | 218 | 769 | 136 | 103 | 89.4 | **65.5** |
| CRBA | 581 | 535 | 102 | 72.7 | 75.1 | 69.8 | 308 | 61.3 | 45.8 | 37.4 | **16.8** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 659 | 1,240 | 111 | 76.2 | 163 | 106 | 277 | 55.2 | 40.3 | 32.1 | **10.3** |
| ABA | 1,661 | 2,513 | 221 | 169 | 323 | 219 | 770 | 136 | 103 | 89.9 | **65.5** |
| CRBA | 587 | 543 | 102 | 74.2 | 76.1 | 70.5 | 308 | 61.5 | 45.8 | 37.4 | **16.8** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 494 | 919 | 92.2 | 56.8 | 122 | 79.7 | 207 | 47.2 | 33.2 | 24.3 | **7.63** |
| ABA | 1,238 | 2,018 | 173 | 126 | 260 | 177 | 583 | 112 | 81.9 | 67.8 | **49.8** |
| CRBA | 467 | 502 | 102 | 57.7 | 68.8 | 63.2 | 230 | 52.9 | 36.8 | 34.3 | **14.0** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2,178 | 4,767 | 286 | 239 | 609 | 404 | 1,027 | 162 | 128 | 113 | **49.1** |
| ABA | 5,995 | 10,422 | 754 | 590 | 1,342 | 925 | 2,864 | 419 | 367 | 317 | **238** |
| CRBA | 2,430 | 2,936 | 552 | 607 | 686 | 714 | 2,408 | 890 | 923 | 267 | **168** |

</details>
<!-- bench:end family-dynamics -->

<!-- bench:begin family-dynamics-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.02x (1.01-1.02) | 1.03x (1.03-1.05) | 1.31x (1.21-1.50) | 1.38x (1.33-1.62) | 3.49x (3.34-3.67) | 5.07x (3.92-5.99) |
| ABA | 1.01x (1.01-1.01) | 1.02x (1.01-1.02) | 1.19x (1.14-1.23) | 1.17x (1.12-1.27) | 2.11x (2.03-2.13) | 1.81x (1.75-1.86) |
| CRBA | 1.01x (1.00-1.01) | 1.04x (1.02-1.07) | 1.16x (1.08-1.41) | 1.22x (1.12-1.50) | 7.54x (5.41-10.66) | 9.03x (7.37-9.05) |
<!-- bench:end family-dynamics-end-to-end -->
