---
hide:
  - toc
---

# Analytical derivatives

`rnea_derivatives` (`d tau / d q`, `d tau / d v`), `inverse_mass_matrix` (`Minv`) and
`aba_derivatives` (`d a / d q`, `d a / d v`, `d a / d tau`; fused, so it includes its own
`Minv`) against Pinocchio's `computeRNEADerivatives`, `computeMinverse` and
`computeABADerivatives`. The SIMD and CUDA rows leave their results in the batch.

<!-- bench:begin family-derivatives -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,133 | 2,586 | 285 | 243 | 333 | 240 | 863 | 165 | 119 | 222 | **104** |
| Minv | 964 | 873 | 136 | 110 | 116 | 89.2 | 526 | 101 | 73.4 | 84.7 | **51.6** |
| ABA-deriv | 3,509 | 3,815 | 478 | 391 | 494 | 373 | 1,516 | 271 | 208 | 330 | **183** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,357 | 4,175 | 444 | 379 | 543 | 384 | 1,491 | 243 | 198 | 313 | **147** |
| Minv | 1,737 | 1,424 | 232 | 186 | 187 | 145 | 943 | 149 | 124 | 129 | **85.5** |
| ABA-deriv | 5,685 | 5,926 | 745 | 626 | 771 | 564 | 2,698 | 441 | 431 | 484 | **269** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 6,907 | 8,762 | 965 | 789 | 1,201 | 898 | 4,211 | 908 | 933 | 731 | **365** |
| Minv | 4,120 | 3,427 | 555 | 454 | 460 | 373 | 2,556 | 467 | 502 | 319 | **207** |
| ABA-deriv | 12,887 | 14,649 | 1,735 | 1,471 | 2,007 | 1,576 | 7,736 | 1,634 | 1,634 | 1,212 | **690** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,377 | 4,216 | 444 | 379 | 544 | 386 | 1,487 | 246 | 196 | 313 | **147** |
| Minv | 1,708 | 1,438 | 232 | 187 | 187 | 145 | 943 | 152 | 123 | 129 | **85.7** |
| ABA-deriv | 5,693 | 5,923 | 750 | 627 | 774 | 564 | 2,702 | 448 | 449 | 482 | **269** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,380 | 4,195 | 443 | 378 | 543 | 385 | 1,482 | 250 | 197 | 313 | **148** |
| Minv | 1,690 | 1,422 | 229 | 185 | 188 | 144 | 942 | 149 | 124 | 129 | **85.7** |
| ABA-deriv | 5,691 | 5,919 | 746 | 628 | 778 | 562 | 2,709 | 445 | 444 | 482 | **270** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,390 | 4,211 | 442 | 380 | 542 | 386 | 1,480 | 247 | 196 | 312 | **148** |
| Minv | 1,705 | 1,437 | 230 | 187 | 188 | 145 | 934 | 151 | 124 | 129 | **85.6** |
| ABA-deriv | 5,704 | 5,937 | 745 | 628 | 773 | 565 | 2,701 | 445 | 438 | 482 | **270** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,807 | 3,441 | 370 | 314 | 444 | 319 | 1,150 | 200 | 153 | 299 | **138** |
| Minv | 1,341 | 1,151 | 180 | 145 | 152 | 118 | 720 | 122 | 95.0 | 118 | **69.4** |
| ABA-deriv | 4,666 | 5,057 | 616 | 511 | 651 | 490 | 2,088 | 341 | 277 | 458 | **249** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 14,156 | 18,013 | 2,083 | 1,771 | 2,714 | 2,010 | 12,458 | 4,207 | 4,144 | 1,599 | **744** |
| Minv | 10,814 | 8,305 | 1,514 | 1,275 | 1,224 | 1,017 | 8,519 | 1,991 | 2,077 | 876 | **543** |
| ABA-deriv | 31,252 | 36,975 | 4,415 | 3,905 | 5,235 | 4,196 | 24,606 | 13,306 | 10,924 | 3,571 | **1,964** |

</details>
<!-- bench:end family-derivatives -->

<!-- bench:begin family-derivatives-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 1.00x (1.00-1.01) | 1.01x (1.00-1.02) | 1.08x (0.99-1.12) | 1.11x (1.02-1.14) | 2.38x (1.80-4.10) | 2.61x (2.04-4.35) |
| Minv | 1.00x (1.00-1.00) | 1.01x (0.98-1.03) | 1.08x (1.03-1.10) | 1.10x (1.07-1.12) | 2.90x (2.27-3.93) | 2.56x (2.27-3.40) |
| ABA-deriv | 1.00x (1.00-1.00) | 0.99x (0.98-1.02) | 1.07x (1.01-1.09) | 1.04x (1.03-1.09) | 2.32x (1.79-3.07) | 2.30x (1.87-2.90) |
<!-- bench:end family-derivatives-end-to-end -->

Articulus time over Pinocchio time on the scalar CPU, over the robots:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.79x - 0.83x |
| Mass-matrix inverse | 1.11x - 1.30x |
| ABA derivatives | 0.85x - 0.96x |
<!-- bench:end derivatives-ranges -->
