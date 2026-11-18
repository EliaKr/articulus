---
hide:
  - toc
---

# Matrix-free products (JVP and VJP)

The `jvp` and `vjp` families time the matrix-free products against the dense alternative a
user would otherwise write on the same backend: assemble the Jacobian with the analytical
derivatives above, then multiply it with a vectorized matrix-vector product
(`benchmarks/host/matvec.hpp`). Directions are uniform in $[-1, 1]$; the `M` products
multiply the `da` direction and the `Minv` products the `dtau` one, on every backend. The
frame, body and COM Jacobian products and the configuration operations (`integrate`,
`difference`, `interpolate`) are in the same families.

Articulus has no dense $\partial M/\partial q$, so the two mass-matrix reverse-mode
baselines get $\bar q$ from central finite differences of `mass_matvec`/`inverse_mass_matvec`
over every coordinate ($2n_v$ calls); they bound what a user without the products would pay
rather than an optimized alternative. Pinocchio has no matrix-free products: its column is
the same dense baseline built from `computeRNEADerivatives` (which also fills `M`) or
`computeABADerivatives` and an Eigen product. The CUDA columns time the product alone (the
dense baselines on the device are the derivatives tables above). Every row checks the
product's output (or $\bar q$) against every other backend.

<!-- bench:begin family-jvp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 949 | - | 394 | 78.7 | 57.7 | 44.3 | **14.1** |
| M-matvec | 236 | - | 112 | 29.2 | 20.8 | 12.3 | **4.00** |
| ABA-jvp | 2,065 | - | 817 | 169 | 115 | 103 | **51.5** |
| Minv-matvec | 806 | - | 388 | 81.1 | 54.7 | 50.3 | **38.0** |
| Frame-jvp | 712 | - | 349 | 59.6 | 46.2 | 25.1 | **10.8** |
| Frame-J-jvp | 238 | - | 175 | 59.3 | 43.8 | 13.2 | **5.20** |
| Body-J-jvp | 236 | - | 175 | 70.3 | 47.3 | 13.1 | **5.16** |
| COM-J-jvp | 312 | - | 181 | 80.5 | 35.8 | 17.4 | **6.85** |
| Integrate-jvp | 69.2 | - | 58.3 | 16.0 | 14.1 | 3.09 | **2.59** |
| Difference-jvp | 77.0 | - | 62.2 | 16.3 | 16.0 | 3.38 | **2.87** |
| Interpolate-jvp | 116 | - | 93.4 | 20.0 | 18.4 | 4.06 | **3.27** |
| RNEA-deriv+CRBA+matvec | 2,580 | 2,669 | 1,092 | 263 | **204** | - | - |
| CRBA+matvec | 371 | 380 | 194 | 59.3 | **46.2** | - | - |
| ABA-deriv+matvec | 3,595 | 3,925 | 1,549 | 339 | **277** | - | - |
| Minv+matvec | 1,009 | 903 | 534 | 119 | **89.4** | - | - |
| Integrate-deriv+matvec | 121 | - | 144 | 63.0 | **61.6** | - | - |
| Difference-deriv+matvec | 136 | - | 170 | 66.8 | **63.0** | - | - |
| Interpolate-deriv+matvec | 161 | - | 204 | 72.8 | **68.7** | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,531 | - | 659 | 111 | 86.3 | 76.4 | **29.8** |
| M-matvec | 421 | - | 189 | 35.2 | 29.2 | 20.9 | **7.15** |
| ABA-jvp | 3,295 | - | 1,375 | 232 | 180 | 173 | **91.1** |
| Minv-matvec | 1,316 | - | 655 | 107 | 85.8 | 83.3 | **64.9** |
| Frame-jvp | 386 | - | 189 | 39.6 | 29.9 | 13.1 | **4.42** |
| Frame-J-jvp | 144 | - | 90.6 | 39.2 | 30.8 | 6.96 | **3.09** |
| Body-J-jvp | 139 | - | 90.8 | 41.4 | 31.6 | 6.93 | **3.09** |
| COM-J-jvp | 572 | - | 314 | 109 | 55.7 | 29.4 | **14.3** |
| Integrate-jvp | 106 | - | 93.3 | 20.2 | 19.2 | 4.91 | **4.11** |
| Difference-jvp | 125 | - | 101 | 21.8 | 21.8 | 5.64 | **4.60** |
| Interpolate-jvp | 186 | - | 153 | 28.1 | 26.6 | 6.87 | **5.29** |
| RNEA-deriv+CRBA+matvec | 4,099 | 4,299 | 2,008 | 548 | **546** | - | - |
| CRBA+matvec | 605 | 599 | 346 | 112 | **98.8** | - | - |
| ABA-deriv+matvec | 5,770 | 6,072 | 2,890 | 688 | **687** | - | - |
| Minv+matvec | 1,739 | 1,509 | 973 | 211 | **188** | - | - |
| Integrate-deriv+matvec | 199 | - | 359 | 164 | **158** | - | - |
| Difference-deriv+matvec | 213 | - | 397 | 172 | **164** | - | - |
| Interpolate-deriv+matvec | 257 | - | 445 | 181 | **178** | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 2,802 | - | 1,269 | 195 | 157 | 143 | **66.3** |
| M-matvec | 749 | - | 370 | 62.7 | 50.1 | 39.9 | **17.2** |
| ABA-jvp | 6,366 | - | 2,658 | 407 | 332 | 317 | **183** |
| Minv-matvec | 2,632 | - | 1,237 | 187 | 156 | 156 | **124** |
| Frame-jvp | 651 | - | 346 | 60.4 | 45.5 | 22.7 | **9.11** |
| Frame-J-jvp | 235 | - | 180 | 82.9 | 53.7 | 14.3 | **5.03** |
| Body-J-jvp | 234 | - | 181 | 87.1 | 56.0 | 14.2 | **5.03** |
| COM-J-jvp | 1,046 | - | 625 | 156 | 103 | 56.3 | **29.7** |
| Integrate-jvp | 195 | - | 185 | 32.4 | 30.4 | 9.46 | **7.42** |
| Difference-jvp | 233 | - | 200 | 34.4 | 35.2 | 12.2 | **8.29** |
| Interpolate-jvp | 339 | - | 294 | 45.1 | 44.5 | 14.8 | **9.59** |
| RNEA-deriv+CRBA+matvec | 8,370 | 9,080 | 5,947 | **1,999** | 2,065 | - | - |
| CRBA+matvec | 1,231 | 1,370 | 1,123 | **457** | 510 | - | - |
| ABA-deriv+matvec | 13,071 | 14,991 | 8,399 | 2,421 | **2,391** | - | - |
| Minv+matvec | 4,264 | 3,597 | 2,783 | **720** | 753 | - | - |
| Integrate-deriv+matvec | **475** | - | 2,092 | 1,151 | 1,177 | - | - |
| Difference-deriv+matvec | **505** | - | 2,130 | 1,169 | 1,191 | - | - |
| Interpolate-deriv+matvec | **589** | - | 2,271 | 1,176 | 1,215 | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,542 | - | 661 | 113 | 86.8 | 76.3 | **30.0** |
| M-matvec | 424 | - | 190 | 34.3 | 29.3 | 21.0 | **8.09** |
| ABA-jvp | 3,362 | - | 1,374 | 231 | 180 | 173 | **91.3** |
| Minv-matvec | 1,357 | - | 652 | 107 | 85.7 | 83.3 | **65.1** |
| Frame-jvp | 388 | - | 194 | 39.3 | 30.5 | 13.1 | **4.41** |
| Frame-J-jvp | 144 | - | 91.4 | 38.6 | 31.4 | 6.96 | **3.10** |
| Body-J-jvp | 141 | - | 91.7 | 39.3 | 32.7 | 6.93 | **3.09** |
| COM-J-jvp | 571 | - | 318 | 109 | 55.6 | 29.4 | **14.3** |
| Integrate-jvp | 105 | - | 93.6 | 20.2 | 19.2 | 4.88 | **4.10** |
| Difference-jvp | 125 | - | 101 | 21.6 | 21.8 | 5.52 | **4.60** |
| Interpolate-jvp | 186 | - | 152 | 28.3 | 26.6 | 6.67 | **5.28** |
| RNEA-deriv+CRBA+matvec | 4,124 | 4,318 | 2,004 | 547 | **530** | - | - |
| CRBA+matvec | 623 | 593 | 346 | 111 | **98.2** | - | - |
| ABA-deriv+matvec | 5,850 | 6,066 | 2,866 | **685** | 685 | - | - |
| Minv+matvec | 1,791 | 1,492 | 964 | 209 | **187** | - | - |
| Integrate-deriv+matvec | 203 | - | 362 | 164 | **157** | - | - |
| Difference-deriv+matvec | 215 | - | 400 | 173 | **161** | - | - |
| Interpolate-deriv+matvec | 257 | - | 448 | 187 | **174** | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,533 | - | 663 | 113 | 86.2 | 76.4 | **30.0** |
| M-matvec | 414 | - | 189 | 34.3 | 29.4 | 21.0 | **8.10** |
| ABA-jvp | 3,346 | - | 1,364 | 231 | 180 | 173 | **91.3** |
| Minv-matvec | 1,341 | - | 655 | 107 | 85.3 | 83.3 | **65.1** |
| Frame-jvp | 384 | - | 194 | 39.3 | 30.3 | 13.1 | **4.42** |
| Frame-J-jvp | 141 | - | 91.4 | 37.6 | 30.9 | 6.96 | **3.10** |
| Body-J-jvp | 139 | - | 91.4 | 39.1 | 31.8 | 6.94 | **3.09** |
| COM-J-jvp | 552 | - | 319 | 102 | 55.7 | 29.4 | **14.3** |
| Integrate-jvp | 106 | - | 93.8 | 20.2 | 19.1 | 4.88 | **4.11** |
| Difference-jvp | 125 | - | 101 | 21.8 | 21.8 | 5.53 | **4.59** |
| Interpolate-jvp | 185 | - | 153 | 28.0 | 26.6 | 6.69 | **5.27** |
| RNEA-deriv+CRBA+matvec | 4,088 | 4,314 | 2,012 | 555 | **551** | - | - |
| CRBA+matvec | 601 | 590 | 346 | 111 | **97.2** | - | - |
| ABA-deriv+matvec | 5,824 | 6,073 | 2,869 | 686 | **683** | - | - |
| Minv+matvec | 1,764 | 1,490 | 967 | 211 | **183** | - | - |
| Integrate-deriv+matvec | 201 | - | 362 | 165 | **155** | - | - |
| Difference-deriv+matvec | 214 | - | 397 | 168 | **161** | - | - |
| Interpolate-deriv+matvec | 257 | - | 449 | 178 | **177** | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,537 | - | 658 | 112 | 85.5 | 76.3 | **30.0** |
| M-matvec | 427 | - | 188 | 34.5 | 29.3 | 21.0 | **8.09** |
| ABA-jvp | 3,333 | - | 1,360 | 231 | 179 | 173 | **91.2** |
| Minv-matvec | 1,339 | - | 654 | 107 | 85.5 | 83.3 | **65.0** |
| Frame-jvp | 390 | - | 193 | 39.5 | 30.6 | 13.1 | **4.41** |
| Frame-J-jvp | 144 | - | 91.4 | 37.3 | 31.5 | 6.96 | **3.10** |
| Body-J-jvp | 141 | - | 91.6 | 38.8 | 32.0 | 6.93 | **3.09** |
| COM-J-jvp | 570 | - | 317 | 104 | 55.6 | 29.4 | **14.3** |
| Integrate-jvp | 106 | - | 93.4 | 20.2 | 19.1 | 4.89 | **4.11** |
| Difference-jvp | 125 | - | 101 | 21.7 | 21.8 | 5.52 | **4.59** |
| Interpolate-jvp | 186 | - | 152 | 28.3 | 26.7 | 6.68 | **5.28** |
| RNEA-deriv+CRBA+matvec | 4,099 | 4,351 | 2,006 | **541** | 541 | - | - |
| CRBA+matvec | 614 | 607 | 349 | 113 | **97.8** | - | - |
| ABA-deriv+matvec | 5,802 | 6,083 | 2,888 | 682 | **675** | - | - |
| Minv+matvec | 1,767 | 1,507 | 964 | 210 | **187** | - | - |
| Integrate-deriv+matvec | 202 | - | 361 | 163 | **156** | - | - |
| Difference-deriv+matvec | 214 | - | 395 | 170 | **163** | - | - |
| Interpolate-deriv+matvec | 260 | - | 449 | 180 | **174** | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,173 | - | 490 | 94.1 | 68.3 | 57.2 | **19.9** |
| M-matvec | 301 | - | 135 | 32.1 | 23.0 | 15.4 | **4.92** |
| ABA-jvp | 2,553 | - | 1,026 | 189 | 138 | 131 | **67.4** |
| Minv-matvec | 1,012 | - | 484 | 88.9 | 65.9 | 63.0 | **48.3** |
| Frame-jvp | 818 | - | 391 | 68.6 | 51.5 | 28.3 | **12.2** |
| Frame-J-jvp | 283 | - | 200 | 92.3 | 49.3 | 15.9 | **5.84** |
| Body-J-jvp | 282 | - | 201 | 106 | 51.0 | 15.8 | **5.82** |
| COM-J-jvp | 403 | - | 228 | 83.4 | 43.4 | 22.3 | **9.99** |
| Integrate-jvp | 83.2 | - | 74.7 | 17.5 | 15.5 | 3.84 | **3.24** |
| Difference-jvp | 95.8 | - | 77.4 | 18.3 | 17.4 | 4.25 | **3.58** |
| Interpolate-jvp | 151 | - | 117 | 22.9 | 21.3 | 5.08 | **4.10** |
| RNEA-deriv+CRBA+matvec | 3,369 | 3,569 | 1,463 | 368 | **317** | - | - |
| CRBA+matvec | 477 | 531 | 261 | 76.6 | **63.6** | - | - |
| ABA-deriv+matvec | 4,756 | 5,208 | 2,139 | 455 | **404** | - | - |
| Minv+matvec | 1,349 | 1,207 | 721 | 154 | **123** | - | - |
| Integrate-deriv+matvec | 148 | - | 217 | 92.4 | **84.9** | - | - |
| Difference-deriv+matvec | 164 | - | 251 | 95.5 | **89.6** | - | - |
| Interpolate-deriv+matvec | 197 | - | 288 | 105 | **96.7** | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 5,194 | - | 2,482 | 363 | 304 | 272 | **130** |
| M-matvec | 1,390 | - | 731 | 115 | 95.9 | 76.1 | **35.2** |
| ABA-jvp | 11,849 | - | 5,204 | 760 | 658 | 609 | **352** |
| Minv-matvec | 4,824 | - | 2,429 | 351 | 307 | 294 | **238** |
| Frame-jvp | 1,104 | - | 621 | 95.1 | 78.7 | 38.3 | **17.3** |
| Frame-J-jvp | 423 | - | 401 | 164 | 140 | 26.3 | **12.0** |
| Body-J-jvp | 421 | - | 402 | 168 | 136 | 26.2 | **12.0** |
| COM-J-jvp | 1,981 | - | 1,223 | 249 | 190 | 106 | **58.6** |
| Integrate-jvp | 364 | - | 345 | 59.4 | 48.9 | 21.2 | **13.2** |
| Difference-jvp | 439 | - | 364 | 63.5 | 56.9 | 24.4 | **16.1** |
| Interpolate-jvp | 633 | - | 541 | 85.8 | 76.1 | 28.5 | **19.1** |
| RNEA-deriv+CRBA+matvec | 17,618 | 18,848 | 18,730 | 8,687 | **8,449** | - | - |
| CRBA+matvec | 2,619 | 3,143 | 4,443 | **2,393** | 2,407 | - | - |
| ABA-deriv+matvec | 31,940 | 37,471 | 27,353 | 15,327 | **13,821** | - | - |
| Minv+matvec | 11,021 | 8,609 | 9,285 | **2,819** | 3,027 | - | - |
| Integrate-deriv+matvec | **1,275** | - | 8,999 | 5,600 | 4,749 | - | - |
| Difference-deriv+matvec | **1,361** | - | 8,863 | 4,828 | 5,640 | - | - |
| Interpolate-deriv+matvec | **1,533** | - | 9,129 | 4,905 | 5,683 | - | - |

</details>
<!-- bench:end family-jvp -->

<!-- bench:begin family-jvp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.00x (0.99-1.01) | 1.00x (0.99-1.00) |
| Frame-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.04x (1.01-1.19) | 1.03x (0.98-1.08) |
| Body-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.02x (0.99-1.04) | 1.00x (1.00-1.03) |
| COM-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.00x (0.98-1.05) | 1.00x (0.99-1.00) |
<!-- bench:end family-jvp-end-to-end -->

<!-- bench:begin family-vjp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 924 | - | 374 | 82.7 | 64.4 | 44.6 | **17.0** |
| ABA-vjp | 2,046 | - | 839 | 164 | 120 | 106 | **53.9** |
| M-matvec-vjp | 1,859 | - | 663 | 150 | 118 | 80.0 | **26.6** |
| Minv-matvec-vjp | 3,452 | - | 1,440 | 341 | 227 | 144 | **64.0** |
| Frame-vjp | 722 | - | 360 | 75.8 | 49.6 | 29.3 | **12.4** |
| Frame-J-vjp | 229 | - | 158 | 35.7 | 23.2 | 12.3 | **4.13** |
| Body-J-vjp | 228 | - | 156 | 34.4 | 23.1 | 12.0 | **4.02** |
| COM-J-vjp | 330 | - | 198 | 51.3 | 29.9 | 16.2 | **6.18** |
| Integrate-vjp | 67.9 | - | 52.3 | 17.5 | 13.2 | 2.42 | **2.05** |
| Difference-vjp | 83.5 | - | 59.2 | 18.5 | 14.3 | 2.96 | **2.52** |
| Interpolate-vjp | 123 | - | 95.3 | 23.7 | 20.1 | 3.71 | **2.99** |
| RNEA-deriv+CRBA+matvec^T | 2,609 | 2,679 | 1,081 | 256 | **203** | - | - |
| ABA-deriv+matvec^T | 3,586 | 3,969 | 1,561 | 333 | **275** | - | - |
| CRBA+FD(2nv)+matvec | 4,661 | - | 2,147 | 709 | **559** | - | - |
| Minv+FD(2nv)+matvec | 13,212 | - | 6,298 | 1,440 | **1,087** | - | - |
| Integrate-deriv+matvec^T | 142 | - | 144 | 57.5 | **55.3** | - | - |
| Difference-deriv+matvec^T | 156 | - | 171 | 62.2 | **58.5** | - | - |
| Interpolate-deriv+matvec^T | 179 | - | 203 | 67.0 | **62.6** | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,512 | - | 626 | 118 | 89.2 | 77.4 | **31.6** |
| ABA-vjp | 3,358 | - | 1,387 | 232 | 183 | 179 | **94.6** |
| M-matvec-vjp | 3,045 | - | 1,114 | 199 | 157 | 142 | **57.4** |
| Minv-matvec-vjp | 5,772 | - | 2,415 | 430 | 333 | 245 | **126** |
| Frame-vjp | 394 | - | 209 | 50.8 | 31.1 | 14.8 | **5.49** |
| Frame-J-vjp | 142 | - | 79.1 | 24.0 | 16.2 | 6.01 | **2.56** |
| Body-J-vjp | 142 | - | 78.3 | 23.7 | 16.2 | 5.70 | **2.52** |
| COM-J-vjp | 603 | - | 344 | 65.6 | 45.2 | 27.3 | **12.4** |
| Integrate-vjp | 111 | - | 84.5 | 23.2 | 17.9 | 3.82 | **3.19** |
| Difference-vjp | 137 | - | 99.1 | 25.4 | 19.7 | 4.68 | **3.97** |
| Interpolate-vjp | 194 | - | 151 | 33.1 | 28.2 | 6.21 | **4.79** |
| RNEA-deriv+CRBA+matvec^T | 4,081 | 4,329 | 1,992 | 535 | **531** | - | - |
| ABA-deriv+matvec^T | 5,766 | 6,140 | 2,884 | **644** | 651 | - | - |
| CRBA+FD(2nv)+matvec | 13,189 | - | 6,026 | 1,607 | **1,334** | - | - |
| Minv+FD(2nv)+matvec | 36,687 | - | 17,647 | 3,417 | **2,740** | - | - |
| Integrate-deriv+matvec^T | 198 | - | 366 | 166 | **158** | - | - |
| Difference-deriv+matvec^T | 216 | - | 403 | 173 | **163** | - | - |
| Interpolate-deriv+matvec^T | 256 | - | 453 | 181 | **171** | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 2,859 | - | 1,235 | 206 | 163 | 144 | **70.8** |
| ABA-vjp | 6,517 | - | 2,738 | 416 | 345 | 327 | **191** |
| M-matvec-vjp | 5,711 | - | 2,211 | 356 | 282 | 271 | **134** |
| Minv-matvec-vjp | 11,068 | - | 4,650 | 738 | 598 | 455 | **277** |
| Frame-vjp | 672 | - | 384 | 76.2 | 52.7 | 26.6 | **11.4** |
| Frame-J-vjp | 227 | - | 151 | 34.8 | 24.0 | 11.4 | **3.87** |
| Body-J-vjp | 226 | - | 149 | 34.6 | 24.0 | 11.1 | **3.83** |
| COM-J-vjp | 1,080 | - | 684 | 108 | 82.1 | 52.3 | **25.9** |
| Integrate-vjp | 203 | - | 162 | 35.4 | 27.8 | 6.67 | **5.69** |
| Difference-vjp | 257 | - | 190 | 39.2 | 31.5 | 9.96 | **7.19** |
| Interpolate-vjp | 351 | - | 288 | 52.3 | 46.6 | 13.1 | **8.70** |
| RNEA-deriv+CRBA+matvec^T | 8,541 | 9,124 | 5,998 | **1,939** | 2,093 | - | - |
| ABA-deriv+matvec^T | 13,223 | 15,206 | 8,481 | **2,390** | 2,392 | - | - |
| CRBA+FD(2nv)+matvec | 44,408 | - | 23,114 | 5,762 | **5,028** | - | - |
| Minv+FD(2nv)+matvec | 136,196 | - | 64,870 | 11,957 | **10,244** | - | - |
| Integrate-deriv+matvec^T | **545** | - | 2,106 | 1,130 | 1,180 | - | - |
| Difference-deriv+matvec^T | **584** | - | 2,160 | 1,128 | 1,217 | - | - |
| Interpolate-deriv+matvec^T | **652** | - | 2,316 | 1,133 | 1,235 | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,528 | - | 632 | 116 | 91.0 | 77.3 | **31.9** |
| ABA-vjp | 3,409 | - | 1,404 | 233 | 184 | 178 | **94.6** |
| M-matvec-vjp | 3,075 | - | 1,117 | 198 | 158 | 142 | **57.9** |
| Minv-matvec-vjp | 5,827 | - | 2,410 | 433 | 332 | 245 | **127** |
| Frame-vjp | 398 | - | 208 | 50.1 | 31.0 | 14.7 | **5.57** |
| Frame-J-vjp | 143 | - | 78.1 | 23.1 | 16.1 | 6.02 | **2.56** |
| Body-J-vjp | 141 | - | 77.4 | 23.7 | 16.3 | 5.73 | **2.52** |
| COM-J-vjp | 604 | - | 344 | 65.1 | 45.0 | 27.4 | **12.7** |
| Integrate-vjp | 112 | - | 84.0 | 23.2 | 18.0 | 3.82 | **3.20** |
| Difference-vjp | 136 | - | 99.7 | 25.6 | 19.6 | 4.68 | **3.99** |
| Interpolate-vjp | 194 | - | 152 | 33.2 | 28.0 | 6.18 | **4.80** |
| RNEA-deriv+CRBA+matvec^T | 4,109 | 4,227 | 1,997 | 529 | **517** | - | - |
| ABA-deriv+matvec^T | 5,842 | 6,051 | 2,906 | **642** | 645 | - | - |
| CRBA+FD(2nv)+matvec | 13,311 | - | 6,013 | 1,646 | **1,329** | - | - |
| Minv+FD(2nv)+matvec | 36,866 | - | 17,976 | 3,427 | **2,735** | - | - |
| Integrate-deriv+matvec^T | 201 | - | 368 | 166 | **158** | - | - |
| Difference-deriv+matvec^T | 217 | - | 406 | 173 | **163** | - | - |
| Interpolate-deriv+matvec^T | 255 | - | 455 | 180 | **171** | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,488 | - | 633 | 117 | 91.1 | 77.3 | **31.9** |
| ABA-vjp | 3,325 | - | 1,397 | 233 | 183 | 178 | **94.7** |
| M-matvec-vjp | 2,996 | - | 1,117 | 195 | 159 | 142 | **57.9** |
| Minv-matvec-vjp | 5,739 | - | 2,405 | 428 | 335 | 244 | **127** |
| Frame-vjp | 378 | - | 207 | 49.3 | 31.1 | 14.7 | **5.58** |
| Frame-J-vjp | 135 | - | 78.8 | 23.4 | 16.2 | 6.05 | **2.56** |
| Body-J-vjp | 134 | - | 77.0 | 23.5 | 16.2 | 5.70 | **2.52** |
| COM-J-vjp | 574 | - | 345 | 65.0 | 45.2 | 27.3 | **12.7** |
| Integrate-vjp | 109 | - | 84.1 | 23.2 | 17.9 | 3.82 | **3.19** |
| Difference-vjp | 134 | - | 100 | 25.3 | 19.6 | 4.68 | **4.00** |
| Interpolate-vjp | 193 | - | 151 | 33.0 | 28.0 | 6.17 | **4.81** |
| RNEA-deriv+CRBA+matvec^T | 4,039 | 4,225 | 2,001 | **522** | 533 | - | - |
| ABA-deriv+matvec^T | 5,679 | 5,962 | 2,887 | **644** | 646 | - | - |
| CRBA+FD(2nv)+matvec | 12,839 | - | 5,978 | 1,618 | **1,327** | - | - |
| Minv+FD(2nv)+matvec | 36,758 | - | 17,676 | 3,428 | **2,748** | - | - |
| Integrate-deriv+matvec^T | 194 | - | 367 | 170 | **158** | - | - |
| Difference-deriv+matvec^T | 213 | - | 407 | 174 | **160** | - | - |
| Interpolate-deriv+matvec^T | 252 | - | 456 | 183 | **171** | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,500 | - | 632 | 116 | 90.1 | 77.2 | **31.9** |
| ABA-vjp | 3,333 | - | 1,404 | 232 | 183 | 178 | **94.6** |
| M-matvec-vjp | 3,018 | - | 1,118 | 198 | 156 | 142 | **57.9** |
| Minv-matvec-vjp | 5,759 | - | 2,409 | 430 | 332 | 244 | **126** |
| Frame-vjp | 385 | - | 208 | 50.3 | 31.0 | 14.7 | **5.59** |
| Frame-J-vjp | 140 | - | 78.3 | 23.4 | 16.2 | 6.03 | **2.56** |
| Body-J-vjp | 138 | - | 77.5 | 23.3 | 16.3 | 5.71 | **2.52** |
| COM-J-vjp | 592 | - | 344 | 64.8 | 45.1 | 27.3 | **12.7** |
| Integrate-vjp | 108 | - | 84.2 | 23.2 | 17.9 | 3.82 | **3.19** |
| Difference-vjp | 134 | - | 99.7 | 25.3 | 19.6 | 4.68 | **4.00** |
| Interpolate-vjp | 192 | - | 152 | 33.0 | 28.0 | 6.18 | **4.81** |
| RNEA-deriv+CRBA+matvec^T | 4,077 | 4,237 | 2,001 | 529 | **518** | - | - |
| ABA-deriv+matvec^T | 5,706 | 5,945 | 2,911 | 647 | **642** | - | - |
| CRBA+FD(2nv)+matvec | 13,048 | - | 5,993 | 1,610 | **1,326** | - | - |
| Minv+FD(2nv)+matvec | 36,730 | - | 17,785 | 3,418 | **2,753** | - | - |
| Integrate-deriv+matvec^T | 194 | - | 367 | 166 | **158** | - | - |
| Difference-deriv+matvec^T | 213 | - | 405 | 170 | **163** | - | - |
| Interpolate-deriv+matvec^T | 252 | - | 455 | 178 | **171** | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,160 | - | 469 | 97.2 | 75.5 | 58.2 | **22.4** |
| ABA-vjp | 2,535 | - | 1,049 | 193 | 143 | 135 | **70.0** |
| M-matvec-vjp | 2,332 | - | 836 | 168 | 133 | 106 | **38.7** |
| Minv-matvec-vjp | 4,337 | - | 1,814 | 363 | 271 | 184 | **88.4** |
| Frame-vjp | 814 | - | 410 | 80.7 | 54.8 | 33.1 | **14.1** |
| Frame-J-vjp | 266 | - | 180 | 36.4 | 25.0 | 14.0 | **4.71** |
| Body-J-vjp | 265 | - | 177 | 36.8 | 25.1 | 13.7 | **4.64** |
| COM-J-vjp | 418 | - | 248 | 58.3 | 34.6 | 20.6 | **8.89** |
| Integrate-vjp | 82.1 | - | 63.5 | 19.5 | 15.1 | 3.01 | **2.52** |
| Difference-vjp | 103 | - | 78.2 | 21.4 | 16.9 | 3.67 | **3.11** |
| Interpolate-vjp | 150 | - | 118 | 27.5 | 23.6 | 4.79 | **3.74** |
| RNEA-deriv+CRBA+matvec^T | 3,328 | 3,527 | 1,465 | 368 | **312** | - | - |
| ABA-deriv+matvec^T | 4,638 | 5,123 | 2,137 | 451 | **394** | - | - |
| CRBA+FD(2nv)+matvec | 7,191 | - | 3,325 | 1,024 | **814** | - | - |
| Minv+FD(2nv)+matvec | 20,764 | - | 10,219 | 2,142 | **1,657** | - | - |
| Integrate-deriv+matvec^T | 151 | - | 220 | 94.9 | **87.2** | - | - |
| Difference-deriv+matvec^T | 167 | - | 255 | 101 | **91.9** | - | - |
| Interpolate-deriv+matvec^T | 197 | - | 291 | 111 | **97.5** | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 5,220 | - | 2,419 | 379 | 309 | 275 | **138** |
| ABA-vjp | 11,928 | - | 5,379 | 805 | 680 | 623 | **372** |
| M-matvec-vjp | 10,317 | - | 4,288 | 654 | 533 | 518 | **265** |
| Minv-matvec-vjp | 19,889 | - | 9,073 | 1,390 | 1,164 | 865 | **539** |
| Frame-vjp | 1,127 | - | 717 | 125 | 94.3 | 46.1 | **20.3** |
| Frame-J-vjp | 383 | - | 291 | 55.3 | 39.8 | 19.2 | **8.71** |
| Body-J-vjp | 384 | - | 288 | 56.3 | 39.7 | 19.1 | **8.67** |
| COM-J-vjp | 1,957 | - | 1,328 | 195 | 154 | 97.8 | **50.6** |
| Integrate-vjp | 369 | - | 310 | 58.6 | 46.7 | 15.7 | **10.4** |
| Difference-vjp | 467 | - | 365 | 66.1 | 54.0 | 20.8 | **13.2** |
| Interpolate-vjp | 630 | - | 544 | 91.0 | 82.6 | 25.0 | **16.7** |
| RNEA-deriv+CRBA+matvec^T | 17,410 | 18,237 | 18,846 | **8,351** | 8,460 | - | - |
| ABA-deriv+matvec^T | 31,176 | 36,552 | 27,679 | 15,401 | **13,851** | - | - |
| CRBA+FD(2nv)+matvec | 147,664 | - | 90,596 | 21,982 | **18,940** | - | - |
| Minv+FD(2nv)+matvec | 461,327 | - | 244,851 | 43,649 | **38,814** | - | - |
| Integrate-deriv+matvec^T | **1,079** | - | 9,052 | 5,532 | 4,587 | - | - |
| Difference-deriv+matvec^T | **1,152** | - | 8,919 | 4,826 | 5,684 | - | - |
| Interpolate-deriv+matvec^T | **1,309** | - | 9,113 | 4,838 | 5,627 | - | - |

</details>
<!-- bench:end family-vjp -->

<!-- bench:begin family-vjp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-vjp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) |
| Frame-J-vjp | 1.00x (0.99-1.00) | 1.00x (0.99-1.00) | 1.00x (1.00-1.04) | 1.00x (1.00-1.01) |
| Body-J-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.00x (1.00-1.03) |
| COM-J-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) |
<!-- bench:end family-vjp-end-to-end -->
