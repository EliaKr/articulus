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

Articulus has no dense $\partial \boldsymbol{M}/\partial \boldsymbol{q}$, so the two mass-matrix reverse-mode
baselines get $\bar{\boldsymbol{q}}$ from central finite differences of `mass_matvec`/`inverse_mass_matvec`
over every coordinate ($2n_v$ calls); they bound what a user without the products would pay
rather than an optimized alternative. Pinocchio has no matrix-free products: its column is
the same dense baseline built from `computeRNEADerivatives` (which also fills `M`) or
`computeABADerivatives` and an Eigen product. The CUDA columns time the product alone (the
dense baselines on the device are the derivatives tables above). Every row checks the
product's output (or $\bar{\boldsymbol{q}}$) against every other backend.

<!-- bench:begin family-jvp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 950 | - | 389 | 76.8 | 58.6 | 42.7 | **12.1** |
| M-matvec | 236 | - | 113 | 24.8 | 20.0 | 12.2 | **3.79** |
| ABA-jvp | 2,017 | - | 818 | 161 | 116 | 102 | **49.5** |
| Minv-matvec | 778 | - | 384 | 71.6 | 54.3 | 50.5 | **37.7** |
| Frame-jvp | 664 | - | 314 | 56.7 | 43.4 | 25.2 | **9.18** |
| Frame-J-jvp | 239 | - | 177 | 46.2 | 34.2 | 12.6 | **4.93** |
| Body-J-jvp | 235 | - | 175 | 46.4 | 33.8 | 12.5 | **4.87** |
| COM-J-jvp | 313 | - | 166 | 52.6 | 34.0 | 16.1 | **5.55** |
| Integrate-jvp | 79.6 | - | 68.1 | 15.4 | 13.4 | 2.83 | **1.87** |
| Difference-jvp | 91.0 | - | 78.8 | 16.5 | 14.5 | 3.10 | **1.96** |
| Interpolate-jvp | 108 | - | 94.9 | 19.0 | 16.6 | 3.82 | **2.36** |
| RNEA-deriv+CRBA+matvec | 2,553 | 2,686 | 1,084 | 285 | **222** | - | - |
| CRBA+matvec | 358 | 376 | 194 | 68.1 | **54.3** | - | - |
| ABA-deriv+matvec | 3,570 | 3,866 | 1,552 | 350 | **288** | - | - |
| Minv+matvec | 956 | 899 | 544 | 123 | **96.8** | - | - |
| Integrate-deriv+matvec | 118 | - | 125 | 73.9 | **64.2** | - | - |
| Difference-deriv+matvec | 128 | - | 133 | 75.8 | **64.7** | - | - |
| Interpolate-deriv+matvec | 157 | - | 163 | 82.1 | **69.4** | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,523 | - | 630 | 110 | 85.0 | 72.2 | **24.4** |
| M-matvec | 421 | - | 189 | 33.6 | 28.7 | 20.7 | **7.65** |
| ABA-jvp | 3,180 | - | 1,339 | 227 | 176 | 170 | **86.5** |
| Minv-matvec | 1,247 | - | 639 | 107 | 83.9 | 83.2 | **64.1** |
| Frame-jvp | 366 | - | 162 | 33.3 | 25.8 | 12.9 | **4.27** |
| Frame-J-jvp | 142 | - | 93.7 | 35.2 | 31.3 | 6.89 | **3.08** |
| Body-J-jvp | 138 | - | 92.9 | 36.7 | 32.0 | 6.88 | **3.07** |
| COM-J-jvp | 567 | - | 278 | 70.7 | 50.1 | 27.1 | **12.2** |
| Integrate-jvp | 123 | - | 109 | 20.7 | 18.2 | 4.61 | **2.98** |
| Difference-jvp | 143 | - | 128 | 22.8 | 20.1 | 4.78 | **3.16** |
| Interpolate-jvp | 170 | - | 155 | 27.1 | 23.9 | 6.03 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,043 | 4,306 | 1,930 | 512 | **464** | - | - |
| CRBA+matvec | 583 | 594 | 340 | 106 | **88.4** | - | - |
| ABA-deriv+matvec | 5,729 | 5,937 | 2,773 | 629 | **564** | - | - |
| Minv+matvec | 1,642 | 1,494 | 953 | 209 | **174** | - | - |
| Integrate-deriv+matvec | 196 | - | 235 | 127 | **118** | - | - |
| Difference-deriv+matvec | 214 | - | 250 | 131 | **120** | - | - |
| Interpolate-deriv+matvec | 253 | - | 294 | 144 | **126** | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 2,812 | - | 1,194 | 190 | 153 | 147 | **63.6** |
| M-matvec | 753 | - | 369 | 61.0 | 48.6 | 40.7 | **17.2** |
| ABA-jvp | 6,190 | - | 2,577 | 393 | 327 | 325 | **179** |
| Minv-matvec | 2,517 | - | 1,193 | 185 | 153 | 157 | **124** |
| Frame-jvp | 610 | - | 295 | 51.3 | 41.7 | 24.4 | **10.4** |
| Frame-J-jvp | 239 | - | 178 | 60.1 | 53.9 | 13.9 | **5.19** |
| Body-J-jvp | 235 | - | 176 | 60.4 | 54.6 | 13.8 | **5.18** |
| COM-J-jvp | 1,054 | - | 535 | 108 | 86.9 | 54.9 | **26.3** |
| Integrate-jvp | 219 | - | 200 | 32.6 | 28.4 | 11.1 | **6.83** |
| Difference-jvp | 258 | - | 238 | 37.0 | 32.3 | 13.3 | **7.41** |
| Interpolate-jvp | 308 | - | 285 | 44.0 | 39.1 | 15.8 | **8.85** |
| RNEA-deriv+CRBA+matvec | 8,228 | 9,099 | 5,074 | **1,524** | 1,541 | - | - |
| CRBA+matvec | 1,167 | 1,372 | 1,008 | 353 | **339** | - | - |
| ABA-deriv+matvec | 12,920 | 14,570 | 7,447 | 1,787 | **1,759** | - | - |
| Minv+matvec | 4,019 | 3,592 | 2,577 | 593 | **557** | - | - |
| Integrate-deriv+matvec | **476** | - | 1,051 | 756 | 773 | - | - |
| Difference-deriv+matvec | **507** | - | 1,085 | 768 | 776 | - | - |
| Interpolate-deriv+matvec | **584** | - | 1,173 | 783 | 809 | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,537 | - | 629 | 111 | 85.9 | 72.3 | **24.4** |
| M-matvec | 426 | - | 185 | 35.4 | 28.8 | 20.6 | **7.75** |
| ABA-jvp | 3,237 | - | 1,335 | 231 | 177 | 170 | **86.4** |
| Minv-matvec | 1,288 | - | 632 | 108 | 84.0 | 83.2 | **64.5** |
| Frame-jvp | 368 | - | 163 | 34.5 | 25.8 | 13.0 | **4.27** |
| Frame-J-jvp | 144 | - | 93.2 | 36.3 | 30.9 | 6.97 | **3.08** |
| Body-J-jvp | 140 | - | 92.9 | 36.6 | 32.0 | 6.96 | **3.08** |
| COM-J-jvp | 576 | - | 278 | 68.3 | 49.8 | 27.1 | **12.1** |
| Integrate-jvp | 123 | - | 109 | 20.8 | 18.2 | 4.58 | **2.97** |
| Difference-jvp | 143 | - | 128 | 22.7 | 20.2 | 4.77 | **3.17** |
| Interpolate-jvp | 170 | - | 155 | 27.0 | 23.9 | 6.09 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,061 | 4,343 | 1,908 | 507 | **465** | - | - |
| CRBA+matvec | 592 | 603 | 339 | 105 | **88.3** | - | - |
| ABA-deriv+matvec | 5,774 | 5,919 | 2,752 | 626 | **569** | - | - |
| Minv+matvec | 1,672 | 1,499 | 964 | 212 | **172** | - | - |
| Integrate-deriv+matvec | 193 | - | 236 | 128 | **118** | - | - |
| Difference-deriv+matvec | 212 | - | 251 | 130 | **120** | - | - |
| Interpolate-deriv+matvec | 252 | - | 295 | 141 | **128** | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,527 | - | 630 | 111 | 85.4 | 72.4 | **24.4** |
| M-matvec | 418 | - | 185 | 35.1 | 28.7 | 20.6 | **7.73** |
| ABA-jvp | 3,185 | - | 1,334 | 229 | 176 | 171 | **86.2** |
| Minv-matvec | 1,250 | - | 633 | 108 | 83.9 | 83.3 | **64.5** |
| Frame-jvp | 364 | - | 164 | 34.6 | 25.8 | 12.9 | **4.27** |
| Frame-J-jvp | 142 | - | 93.3 | 35.9 | 31.7 | 6.97 | **3.08** |
| Body-J-jvp | 138 | - | 92.9 | 36.5 | 32.1 | 6.97 | **3.07** |
| COM-J-jvp | 561 | - | 278 | 68.0 | 49.7 | 27.2 | **12.1** |
| Integrate-jvp | 123 | - | 109 | 20.7 | 18.2 | 4.61 | **2.98** |
| Difference-jvp | 143 | - | 128 | 22.8 | 20.0 | 4.80 | **3.17** |
| Interpolate-jvp | 172 | - | 156 | 27.0 | 23.8 | 6.08 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,043 | 4,363 | 1,900 | 515 | **461** | - | - |
| CRBA+matvec | 585 | 589 | 339 | 104 | **89.3** | - | - |
| ABA-deriv+matvec | 5,724 | 5,961 | 2,765 | 626 | **568** | - | - |
| Minv+matvec | 1,644 | 1,497 | 960 | 212 | **175** | - | - |
| Integrate-deriv+matvec | 193 | - | 235 | 126 | **116** | - | - |
| Difference-deriv+matvec | 216 | - | 251 | 132 | **120** | - | - |
| Interpolate-deriv+matvec | 256 | - | 296 | 142 | **126** | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,545 | - | 630 | 109 | 85.1 | 72.4 | **24.4** |
| M-matvec | 432 | - | 185 | 35.4 | 28.9 | 20.6 | **7.75** |
| ABA-jvp | 3,205 | - | 1,340 | 230 | 176 | 170 | **86.3** |
| Minv-matvec | 1,268 | - | 634 | 108 | 84.2 | 83.3 | **64.6** |
| Frame-jvp | 370 | - | 162 | 35.3 | 25.8 | 12.9 | **4.27** |
| Frame-J-jvp | 146 | - | 93.5 | 36.0 | 31.6 | 6.97 | **3.08** |
| Body-J-jvp | 141 | - | 93.0 | 36.2 | 32.0 | 6.96 | **3.07** |
| COM-J-jvp | 580 | - | 278 | 68.1 | 49.8 | 27.1 | **12.1** |
| Integrate-jvp | 124 | - | 110 | 20.7 | 18.2 | 4.59 | **2.98** |
| Difference-jvp | 144 | - | 128 | 22.8 | 20.1 | 4.81 | **3.17** |
| Interpolate-jvp | 172 | - | 155 | 27.0 | 23.8 | 6.07 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,084 | 4,375 | 1,908 | 516 | **460** | - | - |
| CRBA+matvec | 600 | 600 | 341 | 105 | **88.9** | - | - |
| ABA-deriv+matvec | 5,798 | 5,953 | 2,760 | 625 | **566** | - | - |
| Minv+matvec | 1,670 | 1,510 | 964 | 212 | **172** | - | - |
| Integrate-deriv+matvec | 193 | - | 235 | 127 | **118** | - | - |
| Difference-deriv+matvec | 212 | - | 250 | 133 | **119** | - | - |
| Interpolate-deriv+matvec | 252 | - | 294 | 143 | **127** | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,167 | - | 483 | 86.0 | 69.2 | 55.6 | **17.0** |
| M-matvec | 301 | - | 135 | 28.7 | 22.5 | 15.3 | **4.80** |
| ABA-jvp | 2,476 | - | 1,012 | 183 | 139 | 130 | **64.5** |
| Minv-matvec | 957 | - | 480 | 82.8 | 65.7 | 63.2 | **48.0** |
| Frame-jvp | 760 | - | 351 | 59.6 | 48.3 | 28.9 | **10.6** |
| Frame-J-jvp | 285 | - | 200 | 50.1 | 39.2 | 15.4 | **5.60** |
| Body-J-jvp | 283 | - | 198 | 50.4 | 39.0 | 15.4 | **5.56** |
| COM-J-jvp | 415 | - | 201 | 55.8 | 39.3 | 20.9 | **8.54** |
| Integrate-jvp | 100 | - | 86.7 | 17.7 | 15.3 | 3.67 | **2.40** |
| Difference-jvp | 112 | - | 98.6 | 19.0 | 16.5 | 3.96 | **2.55** |
| Interpolate-jvp | 134 | - | 119 | 22.3 | 19.4 | 4.93 | **3.05** |
| RNEA-deriv+CRBA+matvec | 3,333 | 3,593 | 1,438 | 367 | **304** | - | - |
| CRBA+matvec | 464 | 530 | 252 | 81.1 | **65.3** | - | - |
| ABA-deriv+matvec | 4,753 | 5,080 | 2,126 | 454 | **388** | - | - |
| Minv+matvec | 1,278 | 1,199 | 724 | 161 | **128** | - | - |
| Integrate-deriv+matvec | 145 | - | 161 | 90.6 | **82.0** | - | - |
| Difference-deriv+matvec | 164 | - | 177 | 94.5 | **83.8** | - | - |
| Interpolate-deriv+matvec | 193 | - | 211 | 101 | **89.4** | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 5,196 | - | 2,333 | 344 | 287 | 261 | **119** |
| M-matvec | 1,385 | - | 710 | 106 | 88.4 | 75.2 | **35.0** |
| ABA-jvp | 11,536 | - | 5,098 | 721 | 632 | 603 | **341** |
| Minv-matvec | 4,738 | - | 2,336 | 334 | 298 | 294 | **236** |
| Frame-jvp | 1,046 | - | 503 | 80.5 | 66.3 | 40.7 | **18.6** |
| Frame-J-jvp | 428 | - | 434 | 151 | 115 | 24.2 | **11.1** |
| Body-J-jvp | 420 | - | 430 | 149 | 115 | 24.1 | **11.1** |
| COM-J-jvp | 1,987 | - | 1,036 | 188 | 158 | 99.0 | **50.2** |
| Integrate-jvp | 405 | - | 375 | 55.2 | 48.5 | 17.1 | **10.3** |
| Difference-jvp | 481 | - | 446 | 64.3 | 56.3 | 19.6 | **13.2** |
| Interpolate-jvp | 570 | - | 533 | 76.6 | 68.7 | 23.8 | **15.8** |
| RNEA-deriv+CRBA+matvec | 17,492 | 18,872 | 14,084 | **5,219** | 5,505 | - | - |
| CRBA+matvec | 2,510 | 3,179 | 3,031 | **1,574** | 1,636 | - | - |
| ABA-deriv+matvec | 31,563 | 36,075 | 21,487 | **5,697** | 6,591 | - | - |
| Minv+matvec | 10,650 | 8,556 | 7,874 | **1,870** | 1,894 | - | - |
| Integrate-deriv+matvec | **1,376** | - | 3,096 | 2,540 | 2,644 | - | - |
| Difference-deriv+matvec | **1,457** | - | 3,160 | 2,555 | 2,650 | - | - |
| Interpolate-deriv+matvec | **1,633** | - | 3,349 | 2,592 | 2,695 | - | - |

</details>
<!-- bench:end family-jvp -->

<!-- bench:begin family-jvp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 0.99x (0.96-1.00) | 1.00x (1.00-1.00) |
| Frame-J-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.01x (0.94-1.03) | 1.00x (1.00-1.01) |
| Body-J-jvp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.01x (1.00-1.03) | 1.00x (1.00-1.00) |
| COM-J-jvp | 1.00x (0.99-1.00) | 1.00x (1.00-1.00) | 1.01x (0.99-1.05) | 1.00x (0.99-1.01) |
<!-- bench:end family-jvp-end-to-end -->

<!-- bench:begin family-vjp -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 923 | - | 126 | 105 | - | - | 371 | 86.2 | 67.3 | 44.9 | **14.6** |
| ABA-vjp | 2,016 | - | 273 | 207 | - | - | 826 | 179 | 119 | 107 | **52.3** |
| M-matvec-vjp | 1,845 | - | - | - | - | - | 658 | 153 | 113 | 80.6 | **24.9** |
| Minv-matvec-vjp | 3,398 | - | - | - | - | - | 1,417 | 357 | 227 | 144 | **61.4** |
| Frame-vjp | 730 | - | - | - | - | - | 350 | 73.2 | 50.1 | 29.3 | **10.9** |
| Frame-J-vjp | 226 | - | - | - | - | - | 140 | 30.6 | 22.2 | 12.4 | **3.93** |
| Body-J-vjp | 221 | - | - | - | - | - | 139 | 30.2 | 22.0 | 12.3 | **3.82** |
| COM-J-vjp | 331 | - | - | - | - | - | 181 | 48.5 | 28.2 | 15.6 | **5.23** |
| Integrate-vjp | 75.9 | - | - | - | - | - | 63.6 | 16.1 | 12.7 | 2.26 | **1.56** |
| Difference-vjp | 86.9 | - | - | - | - | - | 74.5 | 17.7 | 14.0 | 2.73 | **1.80** |
| Interpolate-vjp | 110 | - | - | - | - | - | 97.1 | 22.3 | 17.5 | 3.67 | **2.26** |
| RNEA-deriv+CRBA+matvec^T | 2,578 | 2,674 | - | - | 361 | **251** | 1,116 | 329 | 265 | - | - |
| ABA-deriv+matvec^T | 3,603 | 3,836 | - | - | 518 | 390 | 1,603 | 381 | **320** | - | - |
| CRBA+FD(2nv)+matvec | 4,704 | - | - | - | - | - | 2,254 | 756 | **554** | - | - |
| Minv+FD(2nv)+matvec | 13,087 | - | - | - | - | - | 6,385 | 1,580 | **1,084** | - | - |
| Integrate-deriv+matvec^T | 139 | - | - | - | - | - | 144 | 93.4 | **84.2** | - | - |
| Difference-deriv+matvec^T | 148 | - | - | - | - | - | 151 | 94.2 | **84.8** | - | - |
| Interpolate-deriv+matvec^T | 173 | - | - | - | - | - | 180 | 99.3 | **88.6** | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,486 | - | 200 | 170 | - | - | 614 | 125 | 86.3 | 76.5 | **27.8** |
| ABA-vjp | 3,254 | - | 429 | 339 | - | - | 1,380 | 235 | 179 | 178 | **91.5** |
| M-matvec-vjp | 2,964 | - | - | - | - | - | 1,105 | 226 | 153 | 141 | **50.6** |
| Minv-matvec-vjp | 5,784 | - | - | - | - | - | 2,366 | 488 | 324 | 244 | **120** |
| Frame-vjp | 386 | - | - | - | - | - | 185 | 39.0 | 30.6 | 14.6 | **5.70** |
| Frame-J-vjp | 133 | - | - | - | - | - | 70.7 | 18.3 | 14.8 | 6.40 | **2.53** |
| Body-J-vjp | 131 | - | - | - | - | - | 70.4 | 18.2 | 14.6 | 6.42 | **2.47** |
| COM-J-vjp | 586 | - | - | - | - | - | 304 | 64.1 | 40.9 | 26.3 | **11.2** |
| Integrate-vjp | 114 | - | - | - | - | - | 103 | 21.3 | 16.7 | 3.49 | **2.55** |
| Difference-vjp | 135 | - | - | - | - | - | 122 | 23.9 | 19.5 | 4.40 | **2.94** |
| Interpolate-vjp | 173 | - | - | - | - | - | 158 | 30.8 | 25.0 | 5.85 | **3.71** |
| RNEA-deriv+CRBA+matvec^T | 3,964 | 4,244 | - | - | 571 | **394** | 1,922 | 499 | 453 | - | - |
| ABA-deriv+matvec^T | 5,656 | 5,838 | - | - | 779 | 571 | 2,799 | 623 | **557** | - | - |
| CRBA+FD(2nv)+matvec | 12,763 | - | - | - | - | - | 6,146 | 1,565 | **1,210** | - | - |
| Minv+FD(2nv)+matvec | 36,179 | - | - | - | - | - | 17,526 | 3,572 | **2,607** | - | - |
| Integrate-deriv+matvec^T | 192 | - | - | - | - | - | 228 | 124 | **112** | - | - |
| Difference-deriv+matvec^T | 209 | - | - | - | - | - | 242 | 130 | **116** | - | - |
| Interpolate-deriv+matvec^T | 247 | - | - | - | - | - | 284 | 137 | **122** | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 2,798 | - | 364 | 308 | - | - | 1,179 | 203 | 155 | 151 | **67.5** |
| ABA-vjp | 6,227 | - | 820 | 632 | - | - | 2,652 | 405 | 333 | 336 | **189** |
| M-matvec-vjp | 5,605 | - | - | - | - | - | 2,151 | 361 | 273 | 289 | **129** |
| Minv-matvec-vjp | 10,602 | - | - | - | - | - | 4,571 | 770 | 586 | 476 | **275** |
| Frame-vjp | 676 | - | - | - | - | - | 339 | 65.0 | 49.0 | 28.7 | **12.9** |
| Frame-J-vjp | 218 | - | - | - | - | - | 136 | 26.1 | 20.6 | 11.8 | **4.37** |
| Body-J-vjp | 219 | - | - | - | - | - | 135 | 26.2 | 20.7 | 11.6 | **4.35** |
| COM-J-vjp | 1,081 | - | - | - | - | - | 588 | 99.5 | 71.4 | 52.8 | **24.9** |
| Integrate-vjp | 205 | - | - | - | - | - | 189 | 31.7 | 25.7 | 7.16 | **5.43** |
| Difference-vjp | 243 | - | - | - | - | - | 226 | 37.1 | 31.2 | 11.3 | **6.79** |
| Interpolate-vjp | 311 | - | - | - | - | - | 293 | 48.2 | 40.7 | 14.9 | **8.21** |
| RNEA-deriv+CRBA+matvec^T | 8,260 | 8,974 | - | - | 1,214 | **841** | 5,130 | 1,543 | 1,583 | - | - |
| ABA-deriv+matvec^T | 12,795 | 14,285 | - | - | 1,892 | **1,479** | 7,499 | 1,834 | 1,786 | - | - |
| CRBA+FD(2nv)+matvec | 43,205 | - | - | - | - | - | 22,338 | 4,842 | **3,929** | - | - |
| Minv+FD(2nv)+matvec | 125,871 | - | - | - | - | - | 63,152 | 11,001 | **8,842** | - | - |
| Integrate-deriv+matvec^T | **611** | - | - | - | - | - | 1,064 | 768 | 783 | - | - |
| Difference-deriv+matvec^T | **642** | - | - | - | - | - | 1,097 | 782 | 798 | - | - |
| Interpolate-deriv+matvec^T | **720** | - | - | - | - | - | 1,177 | 800 | 812 | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,520 | - | 201 | 171 | - | - | 604 | 121 | 87.5 | 76.5 | **27.8** |
| ABA-vjp | 3,313 | - | 435 | 341 | - | - | 1,349 | 234 | 180 | 178 | **91.6** |
| M-matvec-vjp | 3,032 | - | - | - | - | - | 1,087 | 212 | 154 | 141 | **50.4** |
| Minv-matvec-vjp | 5,680 | - | - | - | - | - | 2,354 | 481 | 330 | 244 | **120** |
| Frame-vjp | 389 | - | - | - | - | - | 179 | 38.7 | 30.5 | 14.6 | **5.71** |
| Frame-J-vjp | 136 | - | - | - | - | - | 70.4 | 18.2 | 14.8 | 6.44 | **2.52** |
| Body-J-vjp | 136 | - | - | - | - | - | 72.0 | 18.1 | 14.8 | 6.43 | **2.47** |
| COM-J-vjp | 597 | - | - | - | - | - | 302 | 64.3 | 40.8 | 26.4 | **11.1** |
| Integrate-vjp | 115 | - | - | - | - | - | 103 | 21.4 | 16.7 | 3.51 | **2.56** |
| Difference-vjp | 135 | - | - | - | - | - | 122 | 24.0 | 19.4 | 4.35 | **2.94** |
| Interpolate-vjp | 171 | - | - | - | - | - | 158 | 30.7 | 24.9 | 5.82 | **3.71** |
| RNEA-deriv+CRBA+matvec^T | 3,970 | 4,253 | - | - | 570 | **394** | 1,908 | 501 | 453 | - | - |
| ABA-deriv+matvec^T | 5,659 | 5,873 | - | - | 780 | 572 | 2,802 | 616 | **552** | - | - |
| CRBA+FD(2nv)+matvec | 12,961 | - | - | - | - | - | 6,024 | 1,539 | **1,208** | - | - |
| Minv+FD(2nv)+matvec | 35,659 | - | - | - | - | - | 17,433 | 3,501 | **2,645** | - | - |
| Integrate-deriv+matvec^T | 193 | - | - | - | - | - | 228 | 125 | **113** | - | - |
| Difference-deriv+matvec^T | 211 | - | - | - | - | - | 242 | 131 | **117** | - | - |
| Interpolate-deriv+matvec^T | 247 | - | - | - | - | - | 284 | 138 | **122** | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,493 | - | 200 | 169 | - | - | 605 | 122 | 87.7 | 76.6 | **27.8** |
| ABA-vjp | 3,281 | - | 433 | 338 | - | - | 1,354 | 238 | 181 | 178 | **91.5** |
| M-matvec-vjp | 2,995 | - | - | - | - | - | 1,094 | 216 | 155 | 141 | **50.4** |
| Minv-matvec-vjp | 5,621 | - | - | - | - | - | 2,354 | 490 | 329 | 245 | **120** |
| Frame-vjp | 384 | - | - | - | - | - | 178 | 38.7 | 30.3 | 14.6 | **5.72** |
| Frame-J-vjp | 130 | - | - | - | - | - | 70.5 | 18.1 | 14.9 | 6.42 | **2.52** |
| Body-J-vjp | 130 | - | - | - | - | - | 70.1 | 18.0 | 14.9 | 6.42 | **2.47** |
| COM-J-vjp | 576 | - | - | - | - | - | 302 | 60.4 | 40.8 | 26.4 | **11.1** |
| Integrate-vjp | 114 | - | - | - | - | - | 103 | 21.3 | 16.7 | 3.56 | **2.56** |
| Difference-vjp | 132 | - | - | - | - | - | 122 | 24.0 | 19.5 | 4.31 | **2.94** |
| Interpolate-vjp | 168 | - | - | - | - | - | 158 | 30.9 | 25.0 | 5.84 | **3.72** |
| RNEA-deriv+CRBA+matvec^T | 3,973 | 4,182 | - | - | 566 | **392** | 1,926 | 492 | 451 | - | - |
| ABA-deriv+matvec^T | 5,649 | 5,768 | - | - | 774 | 573 | 2,790 | 623 | **553** | - | - |
| CRBA+FD(2nv)+matvec | 12,796 | - | - | - | - | - | 6,045 | 1,568 | **1,221** | - | - |
| Minv+FD(2nv)+matvec | 35,889 | - | - | - | - | - | 17,347 | 3,473 | **2,641** | - | - |
| Integrate-deriv+matvec^T | 194 | - | - | - | - | - | 228 | 125 | **113** | - | - |
| Difference-deriv+matvec^T | 210 | - | - | - | - | - | 242 | 127 | **115** | - | - |
| Interpolate-deriv+matvec^T | 249 | - | - | - | - | - | 283 | 138 | **120** | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,469 | - | 201 | 171 | - | - | 611 | 123 | 87.2 | 76.5 | **27.9** |
| ABA-vjp | 3,183 | - | 434 | 340 | - | - | 1,368 | 236 | 179 | 178 | **91.6** |
| M-matvec-vjp | 2,951 | - | - | - | - | - | 1,108 | 218 | 154 | 141 | **50.4** |
| Minv-matvec-vjp | 5,493 | - | - | - | - | - | 2,370 | 485 | 328 | 243 | **120** |
| Frame-vjp | 381 | - | - | - | - | - | 179 | 38.9 | 30.8 | 14.6 | **5.72** |
| Frame-J-vjp | 132 | - | - | - | - | - | 70.3 | 17.5 | 14.8 | 6.43 | **2.52** |
| Body-J-vjp | 132 | - | - | - | - | - | 69.6 | 17.8 | 14.5 | 6.44 | **2.47** |
| COM-J-vjp | 598 | - | - | - | - | - | 304 | 61.6 | 40.5 | 26.4 | **11.1** |
| Integrate-vjp | 113 | - | - | - | - | - | 103 | 21.2 | 16.7 | 3.49 | **2.56** |
| Difference-vjp | 133 | - | - | - | - | - | 122 | 24.1 | 19.5 | 4.32 | **2.95** |
| Interpolate-vjp | 169 | - | - | - | - | - | 158 | 30.8 | 24.9 | 5.82 | **3.71** |
| RNEA-deriv+CRBA+matvec^T | 3,924 | 4,164 | - | - | 571 | **393** | 1,925 | 505 | 452 | - | - |
| ABA-deriv+matvec^T | 5,543 | 5,732 | - | - | 780 | 571 | 2,827 | 625 | **551** | - | - |
| CRBA+FD(2nv)+matvec | 12,762 | - | - | - | - | - | 6,080 | 1,556 | **1,216** | - | - |
| Minv+FD(2nv)+matvec | 34,205 | - | - | - | - | - | 17,579 | 3,515 | **2,637** | - | - |
| Integrate-deriv+matvec^T | 199 | - | - | - | - | - | 228 | 124 | **114** | - | - |
| Difference-deriv+matvec^T | 212 | - | - | - | - | - | 242 | 133 | **116** | - | - |
| Interpolate-deriv+matvec^T | 252 | - | - | - | - | - | 283 | 140 | **121** | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,120 | - | 156 | 129 | - | - | 461 | 109 | 75.4 | 58.5 | **20.2** |
| ABA-vjp | 2,454 | - | 334 | 257 | - | - | 1,023 | 196 | 143 | 136 | **67.8** |
| M-matvec-vjp | 2,248 | - | - | - | - | - | 827 | 185 | 138 | 107 | **34.6** |
| Minv-matvec-vjp | 4,183 | - | - | - | - | - | 1,780 | 397 | 275 | 185 | **84.7** |
| Frame-vjp | 802 | - | - | - | - | - | 388 | 74.3 | 55.5 | 33.4 | **13.3** |
| Frame-J-vjp | 257 | - | - | - | - | - | 155 | 30.5 | 23.0 | 14.1 | **4.60** |
| Body-J-vjp | 255 | - | - | - | - | - | 154 | 30.2 | 22.9 | 14.0 | **4.52** |
| COM-J-vjp | 409 | - | - | - | - | - | 223 | 50.3 | 32.4 | 20.0 | **7.84** |
| Integrate-vjp | 89.1 | - | - | - | - | - | 79.1 | 18.8 | 14.1 | 2.95 | **2.05** |
| Difference-vjp | 104 | - | - | - | - | - | 93.5 | 20.7 | 16.1 | 3.51 | **2.35** |
| Interpolate-vjp | 132 | - | - | - | - | - | 122 | 26.2 | 20.4 | 4.62 | **2.94** |
| RNEA-deriv+CRBA+matvec^T | 3,204 | 3,450 | - | - | 471 | 330 | 1,464 | 381 | **317** | - | - |
| ABA-deriv+matvec^T | 4,547 | 4,913 | - | - | 673 | 506 | 2,118 | 464 | **398** | - | - |
| CRBA+FD(2nv)+matvec | 7,053 | - | - | - | - | - | 3,527 | 957 | **776** | - | - |
| Minv+FD(2nv)+matvec | 19,825 | - | - | - | - | - | 10,044 | 2,238 | **1,619** | - | - |
| Integrate-deriv+matvec^T | 146 | - | - | - | - | - | 171 | 101 | **90.4** | - | - |
| Difference-deriv+matvec^T | 160 | - | - | - | - | - | 185 | 102 | **92.8** | - | - |
| Interpolate-deriv+matvec^T | 189 | - | - | - | - | - | 218 | 108 | **96.6** | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 5,128 | - | 676 | 579 | - | - | 2,356 | 367 | 298 | 276 | **129** |
| ABA-vjp | 11,637 | - | 1,525 | 1,202 | - | - | 5,264 | 765 | 670 | 630 | **361** |
| M-matvec-vjp | 10,267 | - | - | - | - | - | 4,298 | 647 | 528 | 526 | **247** |
| Minv-matvec-vjp | 19,641 | - | - | - | - | - | 9,018 | 1,323 | 1,144 | 877 | **528** |
| Frame-vjp | 1,119 | - | - | - | - | - | 622 | 109 | 79.2 | 48.7 | **23.6** |
| Frame-J-vjp | 382 | - | - | - | - | - | 251 | 44.7 | 32.8 | 20.0 | **9.16** |
| Body-J-vjp | 374 | - | - | - | - | - | 250 | 43.9 | 32.5 | 20.0 | **9.12** |
| COM-J-vjp | 1,990 | - | - | - | - | - | 1,141 | 179 | 132 | 97.3 | **48.4** |
| Integrate-vjp | 372 | - | - | - | - | - | 355 | 53.5 | 43.2 | 13.3 | **8.73** |
| Difference-vjp | 443 | - | - | - | - | - | 426 | 63.2 | 53.7 | 17.6 | **11.2** |
| Interpolate-vjp | 569 | - | - | - | - | - | 551 | 82.2 | 71.3 | 22.6 | **14.8** |
| RNEA-deriv+CRBA+matvec^T | 16,990 | 18,262 | - | - | 2,479 | **1,815** | 14,107 | 5,154 | 5,379 | - | - |
| ABA-deriv+matvec^T | 30,884 | 35,048 | - | - | 4,701 | **3,846** | 21,778 | 5,539 | 6,720 | - | - |
| CRBA+FD(2nv)+matvec | 147,225 | - | - | - | - | - | 83,065 | 16,015 | **13,728** | - | - |
| Minv+FD(2nv)+matvec | 442,692 | - | - | - | - | - | 233,882 | 36,702 | **32,620** | - | - |
| Integrate-deriv+matvec^T | **1,228** | - | - | - | - | - | 3,056 | 2,472 | 2,591 | - | - |
| Difference-deriv+matvec^T | **1,300** | - | - | - | - | - | 3,122 | 2,495 | 2,608 | - | - |
| Interpolate-deriv+matvec^T | **1,465** | - | - | - | - | - | 3,297 | 2,524 | 2,631 | - | - |

</details>
<!-- bench:end family-vjp -->

<!-- bench:begin family-vjp-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T |
|---|---:|---:|---:|---:|
| Frame-vjp | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.00x (0.98-1.01) | 1.00x (0.99-1.02) |
| Frame-J-vjp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.00x (1.00-1.03) | 1.01x (0.99-1.02) |
| Body-J-vjp | 1.00x (1.00-1.01) | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.00x (0.99-1.00) |
| COM-J-vjp | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) | 1.00x (0.99-1.01) | 1.00x (1.00-1.00) |
<!-- bench:end family-vjp-end-to-end -->
