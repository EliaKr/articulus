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
| RNEA-deriv | 2,131 | 2,603 | 282 | 240 | 335 | 239 | 839 | 165 | 118 | 227 | **107** |
| Minv | 920 | 870 | 135 | 104 | 117 | 88.8 | 524 | 107 | 76.1 | 91.4 | **55.1** |
| ABA-deriv | 3,484 | 3,782 | 470 | 387 | 489 | 372 | 1,492 | 263 | 208 | 336 | **187** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,379 | 4,234 | 440 | 375 | 542 | 385 | 1,445 | 240 | 198 | 322 | **151** |
| Minv | 1,603 | 1,419 | 221 | 175 | 185 | 145 | 933 | 160 | 122 | 139 | **90.3** |
| ABA-deriv | 5,600 | 5,779 | 738 | 615 | 757 | 567 | 2,623 | 406 | 351 | 494 | **274** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 6,844 | 8,779 | 934 | 777 | 1,195 | 889 | 3,552 | 557 | 590 | 760 | **381** |
| Minv | 3,948 | 3,409 | 532 | 430 | 457 | 368 | 2,393 | 353 | 325 | 392 | **258** |
| ABA-deriv | 12,654 | 14,104 | 1,720 | 1,442 | 1,948 | 1,585 | 6,838 | 1,072 | 1,028 | 1,254 | **715** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,358 | 4,211 | 439 | 375 | 544 | 385 | 1,450 | 244 | 197 | 322 | **150** |
| Minv | 1,603 | 1,415 | 217 | 175 | 186 | 144 | 922 | 160 | 124 | 139 | **90.5** |
| ABA-deriv | 5,598 | 5,788 | 735 | 617 | 755 | 566 | 2,616 | 407 | 351 | 495 | **274** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,366 | 4,187 | 437 | 374 | 541 | 385 | 1,446 | 240 | 197 | 323 | **151** |
| Minv | 1,588 | 1,412 | 220 | 174 | 185 | 144 | 923 | 158 | 123 | 139 | **90.5** |
| ABA-deriv | 5,610 | 5,791 | 736 | 616 | 754 | 566 | 2,611 | 409 | 352 | 495 | **274** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,334 | 4,204 | 440 | 376 | 543 | 386 | 1,453 | 245 | 199 | 322 | **151** |
| Minv | 1,604 | 1,415 | 217 | 175 | 186 | 144 | 926 | 161 | 124 | 139 | **90.6** |
| ABA-deriv | 5,574 | 5,796 | 737 | 618 | 757 | 565 | 2,602 | 408 | 349 | 494 | **274** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,782 | 3,449 | 368 | 309 | 444 | 318 | 1,133 | 201 | 154 | 305 | **139** |
| Minv | 1,272 | 1,165 | 174 | 140 | 151 | 117 | 706 | 125 | 96.2 | 127 | **75.4** |
| ABA-deriv | 4,604 | 4,964 | 616 | 505 | 644 | 488 | 2,053 | 336 | 276 | 467 | **252** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 14,156 | 18,096 | 2,076 | 1,754 | 2,728 | 1,998 | 9,386 | 1,910 | 2,049 | 1,693 | **787** |
| Minv | 10,626 | 8,335 | 1,453 | 1,180 | 1,224 | 1,009 | 7,224 | 1,120 | 1,116 | 1,116 | **698** |
| ABA-deriv | 31,009 | 35,641 | 4,370 | 3,876 | 5,050 | 4,219 | 19,486 | 3,316 | 4,181 | 3,711 | **2,050** |

</details>
<!-- bench:end family-derivatives -->

<!-- bench:begin family-derivatives-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 1.00x (1.00-1.00) | 1.01x (1.01-1.04) | 1.06x (1.04-1.09) | 1.07x (1.04-1.08) | 2.35x (1.78-3.93) | 2.58x (2.03-4.18) |
| Minv | 1.00x (1.00-1.00) | 1.01x (1.00-1.02) | 1.05x (1.01-1.10) | 1.08x (1.06-1.13) | 2.77x (2.17-3.30) | 2.49x (2.19-2.86) |
| ABA-deriv | 1.00x (1.00-1.01) | 1.01x (1.00-1.03) | 1.07x (1.05-1.11) | 1.07x (1.04-1.10) | 2.29x (1.77-2.99) | 2.28x (1.87-2.82) |
<!-- bench:end family-derivatives-end-to-end -->

Articulus time over Pinocchio time on the scalar CPU, over the robots:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.78x - 0.82x |
| Mass-matrix inverse | 1.06x - 1.27x |
| ABA derivatives | 0.87x - 0.97x |
<!-- bench:end derivatives-ranges -->
