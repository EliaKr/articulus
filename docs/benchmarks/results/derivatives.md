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
| RNEA-deriv | 2,141 | 2,614 | 288 | 240 | 338 | 240 | 855 | 168 | 121 | 226 | **108** |
| Minv | 906 | 865 | 128 | 105 | 116 | 87.8 | 528 | 104 | 76.5 | 91.8 | **55.3** |
| ABA-deriv | 3,488 | 3,778 | 477 | 387 | 489 | 376 | 1,512 | 266 | 209 | 337 | **187** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,391 | 4,204 | 444 | 375 | 544 | 383 | 1,426 | 238 | 194 | 324 | **151** |
| Minv | 1,657 | 1,413 | 215 | 175 | 187 | 144 | 904 | 152 | 123 | 139 | **90.7** |
| ABA-deriv | 5,691 | 5,760 | 747 | 615 | 752 | 564 | 2,665 | 409 | 352 | 495 | **275** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 6,853 | 8,857 | 954 | 778 | 1,219 | 890 | 3,556 | 555 | 571 | 761 | **382** |
| Minv | 3,919 | 3,413 | 525 | 425 | 457 | 366 | 2,375 | 353 | 329 | 393 | **258** |
| ABA-deriv | 12,625 | 14,207 | 1,731 | 1,443 | 1,937 | 1,584 | 6,766 | 1,040 | 1,035 | 1,253 | **715** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,376 | 4,221 | 444 | 374 | 545 | 385 | 1,421 | 237 | 192 | 322 | **151** |
| Minv | 1,655 | 1,424 | 213 | 175 | 187 | 144 | 905 | 153 | 123 | 139 | **91.0** |
| ABA-deriv | 5,704 | 5,794 | 738 | 615 | 752 | 566 | 2,628 | 411 | 351 | 496 | **273** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,368 | 4,218 | 443 | 374 | 545 | 383 | 1,428 | 238 | 194 | 323 | **151** |
| Minv | 1,621 | 1,412 | 213 | 174 | 186 | 143 | 901 | 153 | 123 | 139 | **91.0** |
| ABA-deriv | 5,662 | 5,777 | 740 | 618 | 753 | 564 | 2,615 | 409 | 351 | 497 | **274** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 3,375 | 4,215 | 443 | 374 | 545 | 385 | 1,424 | 238 | 194 | 323 | **151** |
| Minv | 1,638 | 1,420 | 214 | 175 | 188 | 144 | 900 | 154 | 123 | 139 | **90.9** |
| ABA-deriv | 5,693 | 5,782 | 741 | 613 | 755 | 567 | 2,620 | 411 | 349 | 495 | **274** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 2,798 | 3,505 | 370 | 310 | 448 | 318 | 1,139 | 201 | 157 | 305 | **139** |
| Minv | 1,258 | 1,133 | 173 | 139 | 153 | 117 | 705 | 129 | 97.1 | 128 | **75.9** |
| ABA-deriv | 4,642 | 4,958 | 615 | 505 | 642 | 492 | 2,049 | 338 | 279 | 467 | **252** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-deriv | 14,079 | 18,110 | 2,086 | 1,754 | 2,719 | 1,996 | 9,360 | 1,928 | 2,070 | 1,691 | **785** |
| Minv | 10,404 | 8,276 | 1,457 | 1,179 | 1,224 | 1,016 | 7,214 | 1,131 | 1,133 | 1,117 | **698** |
| ABA-deriv | 30,718 | 35,425 | 4,373 | 3,861 | 5,103 | 4,161 | 19,196 | 3,348 | 4,353 | 3,715 | **2,046** |

</details>
<!-- bench:end family-derivatives -->

<!-- bench:begin family-derivatives-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| RNEA-deriv | 2.34x (1.79-3.94) | 2.58x (2.03-4.18) |
| Minv | 2.77x (2.17-3.30) | 2.49x (2.18-2.86) |
| ABA-deriv | 2.29x (1.77-2.99) | 2.28x (1.86-2.83) |
<!-- bench:end family-derivatives-end-to-end -->

Articulus time over Pinocchio time on the scalar CPU, over the robots:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.77x - 0.82x |
| Mass-matrix inverse | 1.05x - 1.26x |
| ABA derivatives | 0.87x - 0.99x |
<!-- bench:end derivatives-ranges -->
