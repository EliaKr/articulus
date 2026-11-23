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
$\langle \boldsymbol{\mathcal{S}}_{W,i}, \boldsymbol{\mathcal{I}}^c_{W,j}\boldsymbol{\mathcal{S}}_{W,j}\rangle$ of world-frame quantities. The SIMD CRBA uses
the same formulation; the CUDA CRBA keeps the local-frame ancestor walk, since the
world-frame version needs per-thread world transforms in global memory and was measured
slower there.

<!-- bench:begin family-dynamics -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 388 | 712 | 88.8 | 44.6 | 98.7 | 62.7 | 173 | 43.0 | 28.7 | 18.6 | **5.29** |
| ABA | 993 | 1,547 | 137 | 98.9 | 203 | 135 | 460 | 92.5 | 66.0 | 54.9 | **39.6** |
| CRBA | 336 | 349 | 48.5 | 43.1 | 54.3 | 48.5 | 174 | 43.9 | 31.2 | 24.3 | **8.98** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 639 | 1,233 | 113 | 71.9 | 166 | 106 | 282 | 61.6 | 39.9 | 32.2 | **10.5** |
| ABA | 1,630 | 2,483 | 214 | 165 | 322 | 218 | 760 | 134 | 101 | 89.7 | **65.7** |
| CRBA | 555 | 538 | 76.7 | 69.0 | 79.2 | 70.4 | 294 | 59.8 | 45.0 | 37.5 | **16.9** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1,147 | 2,425 | 161 | 123 | 318 | 203 | 536 | 91.4 | 69.6 | 62.3 | **26.3** |
| ABA | 3,043 | 5,231 | 404 | 304 | 667 | 458 | 1,478 | 227 | 190 | 167 | **126** |
| CRBA | 1,080 | 1,246 | 163 | 141 | 191 | 172 | 782 | 128 | 108 | 93.1 | **48.9** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 637 | 1,204 | 113 | 71.6 | 162 | 106 | 282 | 57.9 | 39.0 | 32.2 | **10.4** |
| ABA | 1,631 | 2,502 | 214 | 165 | 323 | 218 | 767 | 136 | 101 | 89.6 | **65.7** |
| CRBA | 568 | 542 | 76.7 | 69.2 | 79.1 | 70.7 | 291 | 59.2 | 43.7 | 37.4 | **17.0** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 627 | 1,230 | 114 | 71.2 | 165 | 105 | 281 | 61.2 | 39.4 | 32.2 | **10.4** |
| ABA | 1,588 | 2,490 | 214 | 164 | 322 | 217 | 772 | 137 | 101 | 89.7 | **65.5** |
| CRBA | 556 | 525 | 76.2 | 68.1 | 77.6 | 70.0 | 290 | 59.5 | 44.1 | 37.4 | **17.0** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 635 | 1,235 | 113 | 71.5 | 166 | 106 | 282 | 57.9 | 38.8 | 32.2 | **10.4** |
| ABA | 1,598 | 2,494 | 214 | 165 | 322 | 217 | 767 | 137 | 101 | 89.2 | **65.5** |
| CRBA | 562 | 537 | 77.3 | 69.0 | 78.9 | 70.4 | 291 | 59.2 | 43.8 | 37.4 | **17.0** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 483 | 918 | 103 | 54.2 | 125 | 80.2 | 207 | 50.0 | 32.2 | 24.4 | **7.69** |
| ABA | 1,205 | 2,008 | 171 | 124 | 261 | 176 | 582 | 111 | 80.2 | 68.2 | **50.0** |
| CRBA | 439 | 487 | 60.8 | 54.5 | 73.6 | 64.1 | 231 | 52.5 | 36.6 | 34.2 | **14.1** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2,109 | 4,748 | 279 | 228 | 611 | 402 | 1,036 | 164 | 129 | 113 | **49.0** |
| ABA | 5,823 | 10,314 | 747 | 581 | 1,328 | 919 | 2,867 | 423 | 372 | 317 | **238** |
| CRBA | 2,295 | 2,865 | 551 | 614 | 685 | 717 | 2,309 | 882 | 940 | 267 | **168** |

</details>
<!-- bench:end family-dynamics -->

<!-- bench:begin family-dynamics-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| RNEA | 3.53x (3.32-3.72) | 5.11x (3.93-6.21) |
| ABA | 2.11x (2.03-2.13) | 1.80x (1.74-1.86) |
| CRBA | 7.56x (5.40-10.63) | 8.96x (7.29-9.05) |
<!-- bench:end family-dynamics-end-to-end -->
