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
| RNEA-jvp | 946 | - | 396 | 79.4 | 62.3 | 42.6 | **12.2** |
| M-matvec | 234 | - | 113 | 28.2 | 20.3 | 11.9 | **3.81** |
| ABA-jvp | 2,003 | - | 818 | 169 | 119 | 102 | **49.2** |
| Minv-matvec | 780 | - | 386 | 73.3 | 55.1 | 50.1 | **37.5** |
| Frame-jvp | 663 | - | 311 | 58.8 | 44.3 | 25.1 | **9.09** |
| Frame-J-jvp | 239 | - | 174 | 45.3 | 33.6 | 12.6 | **4.93** |
| Body-J-jvp | 236 | - | 175 | 46.3 | 34.1 | 12.5 | **4.86** |
| COM-J-jvp | 312 | - | 164 | 59.2 | 34.3 | 16.0 | **5.64** |
| Integrate-jvp | 79.6 | - | 67.9 | 15.6 | 13.2 | 2.80 | **1.87** |
| Difference-jvp | 92.4 | - | 79.7 | 16.8 | 14.3 | 3.04 | **1.97** |
| Interpolate-jvp | 108 | - | 94.7 | 19.2 | 16.4 | 3.83 | **2.37** |
| RNEA-deriv+CRBA+matvec | 2,575 | 2,674 | 1,090 | 292 | **221** | - | - |
| CRBA+matvec | 373 | 378 | 191 | 69.8 | **54.8** | - | - |
| ABA-deriv+matvec | 3,559 | 3,860 | 1,570 | 348 | **284** | - | - |
| Minv+matvec | 958 | 905 | 544 | 126 | **96.7** | - | - |
| Integrate-deriv+matvec | 118 | - | 124 | 74.5 | **63.7** | - | - |
| Difference-deriv+matvec | 128 | - | 132 | 75.8 | **64.7** | - | - |
| Interpolate-deriv+matvec | 157 | - | 162 | 83.4 | **69.4** | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,531 | - | 620 | 112 | 86.9 | 72.1 | **24.2** |
| M-matvec | 419 | - | 183 | 34.0 | 28.1 | 20.5 | **6.42** |
| ABA-jvp | 3,192 | - | 1,345 | 229 | 179 | 169 | **86.3** |
| Minv-matvec | 1,249 | - | 633 | 105 | 84.0 | 82.9 | **64.0** |
| Frame-jvp | 365 | - | 161 | 36.0 | 27.0 | 12.8 | **4.34** |
| Frame-J-jvp | 143 | - | 91.5 | 36.2 | 31.4 | 6.83 | **3.08** |
| Body-J-jvp | 139 | - | 91.7 | 37.0 | 31.5 | 6.82 | **3.08** |
| COM-J-jvp | 556 | - | 277 | 70.8 | 49.9 | 27.0 | **12.1** |
| Integrate-jvp | 123 | - | 109 | 21.0 | 17.8 | 4.58 | **2.98** |
| Difference-jvp | 146 | - | 130 | 23.3 | 20.0 | 4.73 | **3.17** |
| Interpolate-jvp | 170 | - | 155 | 27.3 | 23.8 | 6.02 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,070 | 4,317 | 1,920 | 512 | **460** | - | - |
| CRBA+matvec | 612 | 593 | 339 | 106 | **89.8** | - | - |
| ABA-deriv+matvec | 5,719 | 5,904 | 2,763 | 626 | **569** | - | - |
| Minv+matvec | 1,644 | 1,489 | 957 | 211 | **173** | - | - |
| Integrate-deriv+matvec | 192 | - | 233 | 128 | **116** | - | - |
| Difference-deriv+matvec | 214 | - | 249 | 133 | **118** | - | - |
| Interpolate-deriv+matvec | 251 | - | 292 | 145 | **125** | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 2,804 | - | 1,191 | 195 | 153 | 147 | **63.4** |
| M-matvec | 744 | - | 358 | 61.2 | 48.8 | 40.7 | **17.2** |
| ABA-jvp | 6,160 | - | 2,588 | 397 | 326 | 324 | **179** |
| Minv-matvec | 2,536 | - | 1,209 | 185 | 153 | 157 | **124** |
| Frame-jvp | 611 | - | 298 | 52.4 | 43.9 | 24.3 | **10.4** |
| Frame-J-jvp | 236 | - | 176 | 60.1 | 55.1 | 13.8 | **5.18** |
| Body-J-jvp | 237 | - | 177 | 60.6 | 54.8 | 13.8 | **5.16** |
| COM-J-jvp | 1,036 | - | 543 | 110 | 87.5 | 54.7 | **26.3** |
| Integrate-jvp | 220 | - | 200 | 32.7 | 28.3 | 10.9 | **6.84** |
| Difference-jvp | 263 | - | 243 | 37.7 | 32.3 | 13.2 | **7.41** |
| Interpolate-jvp | 308 | - | 284 | 44.3 | 38.9 | 15.7 | **8.85** |
| RNEA-deriv+CRBA+matvec | 8,326 | 9,086 | 5,113 | **1,517** | 1,577 | - | - |
| CRBA+matvec | 1,228 | 1,352 | 1,019 | 351 | **339** | - | - |
| ABA-deriv+matvec | 12,997 | 14,445 | 7,541 | 1,795 | **1,733** | - | - |
| Minv+matvec | 4,148 | 3,546 | 2,589 | 592 | **556** | - | - |
| Integrate-deriv+matvec | **471** | - | 1,051 | 756 | 770 | - | - |
| Difference-deriv+matvec | **500** | - | 1,084 | 765 | 784 | - | - |
| Interpolate-deriv+matvec | **578** | - | 1,169 | 787 | 805 | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,535 | - | 626 | 115 | 86.3 | 72.1 | **24.2** |
| M-matvec | 424 | - | 184 | 37.0 | 28.2 | 20.5 | **7.28** |
| ABA-jvp | 3,227 | - | 1,326 | 229 | 179 | 170 | **86.2** |
| Minv-matvec | 1,300 | - | 637 | 107 | 84.3 | 83.0 | **64.2** |
| Frame-jvp | 369 | - | 163 | 35.3 | 26.8 | 12.9 | **4.29** |
| Frame-J-jvp | 145 | - | 92.3 | 36.5 | 31.4 | 6.86 | **3.08** |
| Body-J-jvp | 142 | - | 91.7 | 37.4 | 31.6 | 6.85 | **3.08** |
| COM-J-jvp | 582 | - | 276 | 70.5 | 50.0 | 27.1 | **12.1** |
| Integrate-jvp | 123 | - | 109 | 21.0 | 17.9 | 4.53 | **2.97** |
| Difference-jvp | 146 | - | 130 | 23.3 | 20.0 | 4.89 | **3.17** |
| Interpolate-jvp | 170 | - | 154 | 27.4 | 23.8 | 6.17 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,084 | 4,313 | 1,939 | 506 | **464** | - | - |
| CRBA+matvec | 621 | 586 | 345 | 106 | **89.0** | - | - |
| ABA-deriv+matvec | 5,726 | 5,926 | 2,776 | 633 | **575** | - | - |
| Minv+matvec | 1,668 | 1,488 | 957 | 208 | **171** | - | - |
| Integrate-deriv+matvec | 193 | - | 234 | 129 | **117** | - | - |
| Difference-deriv+matvec | 212 | - | 249 | 137 | **118** | - | - |
| Interpolate-deriv+matvec | 252 | - | 291 | 148 | **127** | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,523 | - | 628 | 114 | 86.7 | 72.1 | **24.2** |
| M-matvec | 412 | - | 184 | 36.9 | 28.1 | 20.5 | **7.29** |
| ABA-jvp | 3,200 | - | 1,333 | 229 | 179 | 170 | **86.2** |
| Minv-matvec | 1,272 | - | 641 | 108 | 83.9 | 82.9 | **64.2** |
| Frame-jvp | 364 | - | 163 | 36.2 | 26.9 | 12.9 | **4.30** |
| Frame-J-jvp | 144 | - | 91.4 | 36.1 | 31.4 | 6.86 | **3.09** |
| Body-J-jvp | 141 | - | 91.7 | 36.9 | 31.4 | 6.85 | **3.08** |
| COM-J-jvp | 554 | - | 276 | 70.4 | 49.9 | 27.0 | **12.1** |
| Integrate-jvp | 123 | - | 109 | 20.9 | 17.9 | 4.55 | **2.97** |
| Difference-jvp | 146 | - | 130 | 23.3 | 20.0 | 4.88 | **3.17** |
| Interpolate-jvp | 171 | - | 154 | 27.3 | 23.8 | 6.18 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,064 | 4,320 | 1,941 | 511 | **460** | - | - |
| CRBA+matvec | 600 | 589 | 345 | 106 | **90.5** | - | - |
| ABA-deriv+matvec | 5,751 | 5,907 | 2,790 | 628 | **576** | - | - |
| Minv+matvec | 1,652 | 1,488 | 961 | 211 | **174** | - | - |
| Integrate-deriv+matvec | 197 | - | 237 | 128 | **117** | - | - |
| Difference-deriv+matvec | 218 | - | 251 | 134 | **119** | - | - |
| Interpolate-deriv+matvec | 258 | - | 294 | 143 | **127** | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,534 | - | 627 | 115 | 86.1 | 72.1 | **24.2** |
| M-matvec | 427 | - | 184 | 37.5 | 28.0 | 20.5 | **7.28** |
| ABA-jvp | 3,191 | - | 1,325 | 230 | 177 | 170 | **86.2** |
| Minv-matvec | 1,270 | - | 635 | 107 | 84.3 | 82.9 | **64.1** |
| Frame-jvp | 368 | - | 162 | 35.9 | 26.9 | 12.9 | **4.29** |
| Frame-J-jvp | 143 | - | 91.3 | 36.0 | 31.3 | 6.86 | **3.08** |
| Body-J-jvp | 141 | - | 91.9 | 37.1 | 31.5 | 6.85 | **3.08** |
| COM-J-jvp | 571 | - | 276 | 70.9 | 50.2 | 27.0 | **12.1** |
| Integrate-jvp | 123 | - | 109 | 20.9 | 17.9 | 4.50 | **2.97** |
| Difference-jvp | 146 | - | 130 | 23.3 | 20.0 | 4.88 | **3.17** |
| Interpolate-jvp | 171 | - | 155 | 27.4 | 23.8 | 6.17 | **3.80** |
| RNEA-deriv+CRBA+matvec | 4,082 | 4,324 | 1,945 | 509 | **463** | - | - |
| CRBA+matvec | 618 | 594 | 346 | 106 | **90.0** | - | - |
| ABA-deriv+matvec | 5,701 | 5,965 | 2,775 | 630 | **568** | - | - |
| Minv+matvec | 1,634 | 1,489 | 967 | 212 | **175** | - | - |
| Integrate-deriv+matvec | 193 | - | 234 | 129 | **117** | - | - |
| Difference-deriv+matvec | 214 | - | 252 | 135 | **118** | - | - |
| Interpolate-deriv+matvec | 252 | - | 292 | 145 | **126** | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 1,181 | - | 480 | 91.9 | 71.1 | 55.3 | **16.9** |
| M-matvec | 304 | - | 134 | 30.2 | 22.5 | 15.3 | **4.81** |
| ABA-jvp | 2,524 | - | 1,019 | 187 | 142 | 130 | **64.3** |
| Minv-matvec | 992 | - | 481 | 84.3 | 66.2 | 63.1 | **47.9** |
| Frame-jvp | 770 | - | 348 | 63.8 | 48.3 | 28.7 | **10.5** |
| Frame-J-jvp | 282 | - | 199 | 50.5 | 38.7 | 14.8 | **5.59** |
| Body-J-jvp | 280 | - | 199 | 50.7 | 38.9 | 14.7 | **5.55** |
| COM-J-jvp | 409 | - | 203 | 59.7 | 39.5 | 20.7 | **7.82** |
| Integrate-jvp | 99.1 | - | 87.3 | 18.1 | 15.2 | 3.69 | **2.40** |
| Difference-jvp | 114 | - | 100 | 19.4 | 16.4 | 3.88 | **2.55** |
| Interpolate-jvp | 135 | - | 119 | 22.5 | 19.1 | 5.01 | **3.05** |
| RNEA-deriv+CRBA+matvec | 3,358 | 3,575 | 1,440 | 361 | **305** | - | - |
| CRBA+matvec | 486 | 534 | 253 | 85.2 | **67.3** | - | - |
| ABA-deriv+matvec | 4,764 | 5,102 | 2,111 | 453 | **392** | - | - |
| Minv+matvec | 1,297 | 1,204 | 721 | 163 | **130** | - | - |
| Integrate-deriv+matvec | 147 | - | 162 | 89.5 | **80.9** | - | - |
| Difference-deriv+matvec | 165 | - | 177 | 92.0 | **83.2** | - | - |
| Interpolate-deriv+matvec | 194 | - | 210 | 101 | **88.5** | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA-jvp | 5,249 | - | 2,299 | 342 | 287 | 261 | **118** |
| M-matvec | 1,396 | - | 704 | 107 | 88.7 | 75.2 | **34.7** |
| ABA-jvp | 11,609 | - | 4,999 | 721 | 632 | 601 | **341** |
| Minv-matvec | 4,709 | - | 2,317 | 335 | 298 | 293 | **236** |
| Frame-jvp | 1,056 | - | 527 | 82.6 | 68.5 | 40.6 | **18.7** |
| Frame-J-jvp | 431 | - | 431 | 151 | 117 | 24.2 | **11.2** |
| Body-J-jvp | 425 | - | 433 | 142 | 116 | 24.1 | **11.2** |
| COM-J-jvp | 1,992 | - | 1,046 | 189 | 158 | 99.1 | **50.1** |
| Integrate-jvp | 404 | - | 376 | 55.5 | 48.6 | 17.0 | **10.7** |
| Difference-jvp | 489 | - | 456 | 65.5 | 56.4 | 19.6 | **13.5** |
| Interpolate-jvp | 570 | - | 534 | 77.1 | 69.1 | 23.8 | **16.4** |
| RNEA-deriv+CRBA+matvec | 17,616 | 18,946 | 14,119 | **5,240** | 5,517 | - | - |
| CRBA+matvec | 2,629 | 3,144 | 3,121 | **1,577** | 1,638 | - | - |
| ABA-deriv+matvec | 31,751 | 36,056 | 21,901 | **5,625** | 6,900 | - | - |
| Minv+matvec | 10,631 | 8,530 | 7,919 | **1,860** | 1,908 | - | - |
| Integrate-deriv+matvec | **1,258** | - | 3,106 | 2,539 | 2,669 | - | - |
| Difference-deriv+matvec | **1,339** | - | 3,181 | 2,554 | 2,683 | - | - |
| Interpolate-deriv+matvec | **1,515** | - | 3,364 | 2,594 | 2,718 | - | - |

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
| RNEA-vjp | 921 | - | 122 | 106 | - | - | 368 | 93.8 | 69.5 | 44.9 | **15.1** |
| ABA-vjp | 2,043 | - | 263 | 208 | - | - | 824 | 170 | 118 | 107 | **52.2** |
| M-matvec-vjp | 1,849 | - | - | - | - | - | 654 | 173 | 113 | 80.2 | **24.8** |
| Minv-matvec-vjp | 3,428 | - | - | - | - | - | 1,412 | 332 | 230 | 144 | **61.2** |
| Frame-vjp | 706 | - | - | - | - | - | 341 | 77.5 | 49.6 | 29.0 | **10.8** |
| Frame-J-vjp | 225 | - | - | - | - | - | 141 | 29.3 | 22.0 | 12.2 | **3.93** |
| Body-J-vjp | 222 | - | - | - | - | - | 140 | 28.9 | 21.8 | 12.2 | **3.82** |
| COM-J-vjp | 329 | - | - | - | - | - | 179 | 43.4 | 28.2 | 15.5 | **5.47** |
| Integrate-vjp | 77.9 | - | - | - | - | - | 64.6 | 16.0 | 12.6 | 2.27 | **1.57** |
| Difference-vjp | 92.9 | - | - | - | - | - | 79.4 | 18.0 | 14.4 | 2.73 | **1.80** |
| Interpolate-vjp | 111 | - | - | - | - | - | 96.0 | 22.2 | 17.5 | 3.59 | **2.25** |
| RNEA-deriv+CRBA+matvec^T | 2,586 | 2,710 | - | - | 360 | **251** | 1,114 | 325 | 258 | - | - |
| ABA-deriv+matvec^T | 3,581 | 3,921 | - | - | 517 | 386 | 1,611 | 381 | **316** | - | - |
| CRBA+FD(2nv)+matvec | 4,800 | - | - | - | - | - | 2,253 | 662 | **552** | - | - |
| Minv+FD(2nv)+matvec | 13,139 | - | - | - | - | - | 6,364 | 1,397 | **1,090** | - | - |
| Integrate-deriv+matvec^T | 141 | - | - | - | - | - | 145 | 93.7 | **83.9** | - | - |
| Difference-deriv+matvec^T | 151 | - | - | - | - | - | 152 | 94.5 | **84.9** | - | - |
| Interpolate-deriv+matvec^T | 176 | - | - | - | - | - | 180 | 99.5 | **88.9** | - | - |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,531 | - | 197 | 170 | - | - | 609 | 119 | 86.3 | 76.4 | **27.6** |
| ABA-vjp | 3,301 | - | 429 | 338 | - | - | 1,354 | 236 | 180 | 178 | **91.1** |
| M-matvec-vjp | 3,055 | - | - | - | - | - | 1,102 | 212 | 154 | 141 | **50.5** |
| Minv-matvec-vjp | 5,658 | - | - | - | - | - | 2,388 | 438 | 330 | 244 | **120** |
| Frame-vjp | 381 | - | - | - | - | - | 185 | 41.2 | 29.5 | 14.6 | **5.66** |
| Frame-J-vjp | 136 | - | - | - | - | - | 72.2 | 17.9 | 14.4 | 6.34 | **2.52** |
| Body-J-vjp | 136 | - | - | - | - | - | 71.9 | 17.7 | 14.3 | 6.38 | **2.49** |
| COM-J-vjp | 587 | - | - | - | - | - | 302 | 58.3 | 40.2 | 26.3 | **11.2** |
| Integrate-vjp | 122 | - | - | - | - | - | 105 | 21.5 | 16.7 | 3.47 | **2.54** |
| Difference-vjp | 149 | - | - | - | - | - | 130 | 24.6 | 19.9 | 4.38 | **2.94** |
| Interpolate-vjp | 176 | - | - | - | - | - | 157 | 30.7 | 24.7 | 5.87 | **3.76** |
| RNEA-deriv+CRBA+matvec^T | 4,078 | 4,371 | - | - | 567 | **394** | 1,932 | 495 | 448 | - | - |
| ABA-deriv+matvec^T | 5,684 | 6,012 | - | - | 771 | 574 | 2,793 | 615 | **547** | - | - |
| CRBA+FD(2nv)+matvec | 13,135 | - | - | - | - | - | 6,132 | 1,457 | **1,217** | - | - |
| Minv+FD(2nv)+matvec | 34,941 | - | - | - | - | - | 17,529 | 3,289 | **2,628** | - | - |
| Integrate-deriv+matvec^T | 189 | - | - | - | - | - | 226 | 124 | **113** | - | - |
| Difference-deriv+matvec^T | 207 | - | - | - | - | - | 243 | 128 | **116** | - | - |
| Interpolate-deriv+matvec^T | 246 | - | - | - | - | - | 281 | 136 | **121** | - | - |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 2,847 | - | 363 | 308 | - | - | 1,192 | 196 | 157 | 151 | **67.5** |
| ABA-vjp | 6,415 | - | 821 | 630 | - | - | 2,640 | 402 | 337 | 334 | **188** |
| M-matvec-vjp | 5,716 | - | - | - | - | - | 2,151 | 350 | 277 | 288 | **128** |
| Minv-matvec-vjp | 10,882 | - | - | - | - | - | 4,525 | 732 | 590 | 475 | **274** |
| Frame-vjp | 674 | - | - | - | - | - | 334 | 65.3 | 45.1 | 28.6 | **12.9** |
| Frame-J-vjp | 228 | - | - | - | - | - | 136 | 26.4 | 19.6 | 11.8 | **4.52** |
| Body-J-vjp | 227 | - | - | - | - | - | 135 | 26.6 | 19.6 | 11.6 | **4.47** |
| COM-J-vjp | 1,106 | - | - | - | - | - | 587 | 92.2 | 70.1 | 52.8 | **25.0** |
| Integrate-vjp | 215 | - | - | - | - | - | 194 | 32.4 | 25.6 | 7.32 | **5.43** |
| Difference-vjp | 268 | - | - | - | - | - | 241 | 38.8 | 32.3 | 11.4 | **6.83** |
| Interpolate-vjp | 321 | - | - | - | - | - | 292 | 48.1 | 40.5 | 14.9 | **8.22** |
| RNEA-deriv+CRBA+matvec^T | 8,404 | 9,168 | - | - | 1,210 | **843** | 5,115 | 1,544 | 1,585 | - | - |
| ABA-deriv+matvec^T | 13,182 | 14,527 | - | - | 1,892 | **1,466** | 7,544 | 1,814 | 1,772 | - | - |
| CRBA+FD(2nv)+matvec | 44,020 | - | - | - | - | - | 22,353 | 4,540 | **3,940** | - | - |
| Minv+FD(2nv)+matvec | 128,943 | - | - | - | - | - | 62,257 | 10,557 | **8,855** | - | - |
| Integrate-deriv+matvec^T | **547** | - | - | - | - | - | 1,068 | 775 | 781 | - | - |
| Difference-deriv+matvec^T | **577** | - | - | - | - | - | 1,104 | 780 | 798 | - | - |
| Interpolate-deriv+matvec^T | **654** | - | - | - | - | - | 1,176 | 796 | 817 | - | - |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,544 | - | 198 | 170 | - | - | 610 | 121 | 87.3 | 76.2 | **27.9** |
| ABA-vjp | 3,327 | - | 428 | 337 | - | - | 1,364 | 232 | 179 | 178 | **90.9** |
| M-matvec-vjp | 3,076 | - | - | - | - | - | 1,095 | 215 | 155 | 140 | **50.3** |
| Minv-matvec-vjp | 5,717 | - | - | - | - | - | 2,364 | 460 | 328 | 243 | **120** |
| Frame-vjp | 384 | - | - | - | - | - | 178 | 45.1 | 29.8 | 14.7 | **5.69** |
| Frame-J-vjp | 138 | - | - | - | - | - | 70.1 | 18.0 | 14.3 | 6.33 | **2.53** |
| Body-J-vjp | 138 | - | - | - | - | - | 70.0 | 17.9 | 14.4 | 6.35 | **2.49** |
| COM-J-vjp | 596 | - | - | - | - | - | 300 | 58.0 | 40.1 | 26.3 | **11.1** |
| Integrate-vjp | 121 | - | - | - | - | - | 105 | 21.7 | 16.7 | 3.53 | **2.54** |
| Difference-vjp | 147 | - | - | - | - | - | 130 | 24.8 | 19.7 | 4.35 | **2.94** |
| Interpolate-vjp | 172 | - | - | - | - | - | 157 | 30.9 | 24.7 | 5.85 | **3.70** |
| RNEA-deriv+CRBA+matvec^T | 4,088 | 4,283 | - | - | 568 | **395** | 1,923 | 508 | 447 | - | - |
| ABA-deriv+matvec^T | 5,726 | 5,822 | - | - | 776 | 572 | 2,807 | 615 | **548** | - | - |
| CRBA+FD(2nv)+matvec | 13,097 | - | - | - | - | - | 6,044 | 1,450 | **1,210** | - | - |
| Minv+FD(2nv)+matvec | 35,197 | - | - | - | - | - | 17,450 | 3,280 | **2,640** | - | - |
| Integrate-deriv+matvec^T | 196 | - | - | - | - | - | 226 | 124 | **113** | - | - |
| Difference-deriv+matvec^T | 212 | - | - | - | - | - | 243 | 128 | **115** | - | - |
| Interpolate-deriv+matvec^T | 250 | - | - | - | - | - | 282 | 135 | **121** | - | - |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,477 | - | 196 | 169 | - | - | 608 | 121 | 87.3 | 76.2 | **27.9** |
| ABA-vjp | 3,252 | - | 425 | 336 | - | - | 1,351 | 235 | 178 | 178 | **90.9** |
| M-matvec-vjp | 2,961 | - | - | - | - | - | 1,091 | 214 | 153 | 140 | **50.3** |
| Minv-matvec-vjp | 5,549 | - | - | - | - | - | 2,354 | 452 | 327 | 243 | **120** |
| Frame-vjp | 370 | - | - | - | - | - | 178 | 43.9 | 30.6 | 14.7 | **5.69** |
| Frame-J-vjp | 132 | - | - | - | - | - | 70.0 | 18.1 | 14.6 | 6.36 | **2.53** |
| Body-J-vjp | 130 | - | - | - | - | - | 70.5 | 18.0 | 14.6 | 6.38 | **2.49** |
| COM-J-vjp | 575 | - | - | - | - | - | 300 | 58.7 | 40.4 | 26.3 | **11.1** |
| Integrate-vjp | 118 | - | - | - | - | - | 105 | 21.5 | 16.8 | 3.47 | **2.55** |
| Difference-vjp | 143 | - | - | - | - | - | 130 | 24.8 | 19.7 | 4.34 | **2.94** |
| Interpolate-vjp | 172 | - | - | - | - | - | 157 | 30.8 | 24.6 | 5.87 | **3.70** |
| RNEA-deriv+CRBA+matvec^T | 3,977 | 4,231 | - | - | 565 | **392** | 1,924 | 501 | 440 | - | - |
| ABA-deriv+matvec^T | 5,582 | 5,859 | - | - | 775 | 569 | 2,790 | 612 | **548** | - | - |
| CRBA+FD(2nv)+matvec | 12,687 | - | - | - | - | - | 6,027 | 1,436 | **1,209** | - | - |
| Minv+FD(2nv)+matvec | 34,796 | - | - | - | - | - | 17,335 | 3,267 | **2,628** | - | - |
| Integrate-deriv+matvec^T | 188 | - | - | - | - | - | 226 | 124 | **113** | - | - |
| Difference-deriv+matvec^T | 205 | - | - | - | - | - | 242 | 127 | **115** | - | - |
| Interpolate-deriv+matvec^T | 241 | - | - | - | - | - | 280 | 137 | **121** | - | - |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,503 | - | 198 | 171 | - | - | 610 | 122 | 87.9 | 76.2 | **27.9** |
| ABA-vjp | 3,288 | - | 429 | 338 | - | - | 1,361 | 235 | 178 | 178 | **91.1** |
| M-matvec-vjp | 3,009 | - | - | - | - | - | 1,092 | 212 | 153 | 141 | **50.2** |
| Minv-matvec-vjp | 5,616 | - | - | - | - | - | 2,358 | 437 | 325 | 243 | **120** |
| Frame-vjp | 374 | - | - | - | - | - | 178 | 43.4 | 29.9 | 14.7 | **5.69** |
| Frame-J-vjp | 135 | - | - | - | - | - | 70.0 | 18.1 | 14.6 | 6.34 | **2.53** |
| Body-J-vjp | 135 | - | - | - | - | - | 69.8 | 18.7 | 14.6 | 6.36 | **2.49** |
| COM-J-vjp | 593 | - | - | - | - | - | 301 | 59.0 | 40.2 | 26.3 | **11.1** |
| Integrate-vjp | 118 | - | - | - | - | - | 105 | 21.5 | 16.7 | 3.47 | **2.54** |
| Difference-vjp | 143 | - | - | - | - | - | 130 | 24.8 | 19.7 | 4.36 | **2.94** |
| Interpolate-vjp | 172 | - | - | - | - | - | 157 | 30.8 | 24.6 | 5.86 | **3.71** |
| RNEA-deriv+CRBA+matvec^T | 4,012 | 4,216 | - | - | 566 | **394** | 1,926 | 506 | 447 | - | - |
| ABA-deriv+matvec^T | 5,618 | 5,798 | - | - | 771 | 568 | 2,788 | 613 | **547** | - | - |
| CRBA+FD(2nv)+matvec | 13,009 | - | - | - | - | - | 6,051 | 1,428 | **1,203** | - | - |
| Minv+FD(2nv)+matvec | 35,132 | - | - | - | - | - | 17,292 | 3,252 | **2,611** | - | - |
| Integrate-deriv+matvec^T | 191 | - | - | - | - | - | 226 | 124 | **112** | - | - |
| Difference-deriv+matvec^T | 207 | - | - | - | - | - | 243 | 129 | **116** | - | - |
| Interpolate-deriv+matvec^T | 248 | - | - | - | - | - | 281 | 137 | **121** | - | - |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 1,146 | - | 153 | 130 | - | - | 453 | 103 | 72.6 | 58.3 | **20.1** |
| ABA-vjp | 2,515 | - | 332 | 257 | - | - | 1,013 | 193 | 139 | 136 | **67.8** |
| M-matvec-vjp | 2,310 | - | - | - | - | - | 818 | 193 | 126 | 106 | **34.6** |
| Minv-matvec-vjp | 4,272 | - | - | - | - | - | 1,759 | 383 | 268 | 185 | **84.4** |
| Frame-vjp | 811 | - | - | - | - | - | 391 | 77.0 | 52.9 | 33.3 | **13.1** |
| Frame-J-vjp | 259 | - | - | - | - | - | 156 | 30.8 | 22.7 | 14.0 | **4.75** |
| Body-J-vjp | 259 | - | - | - | - | - | 156 | 30.4 | 22.7 | 14.0 | **4.68** |
| COM-J-vjp | 418 | - | - | - | - | - | 222 | 48.6 | 31.4 | 19.9 | **7.98** |
| Integrate-vjp | 92.9 | - | - | - | - | - | 80.7 | 18.8 | 14.2 | 2.97 | **2.05** |
| Difference-vjp | 112 | - | - | - | - | - | 99.6 | 20.9 | 16.4 | 3.46 | **2.36** |
| Interpolate-vjp | 133 | - | - | - | - | - | 121 | 25.9 | 20.3 | 4.74 | **2.95** |
| RNEA-deriv+CRBA+matvec^T | 3,288 | 3,472 | - | - | 467 | 329 | 1,469 | 377 | **319** | - | - |
| ABA-deriv+matvec^T | 4,640 | 4,998 | - | - | 672 | 501 | 2,134 | 466 | **397** | - | - |
| CRBA+FD(2nv)+matvec | 7,194 | - | - | - | - | - | 3,409 | 966 | **784** | - | - |
| Minv+FD(2nv)+matvec | 20,535 | - | - | - | - | - | 9,977 | 2,093 | **1,617** | - | - |
| Integrate-deriv+matvec^T | 151 | - | - | - | - | - | 171 | 99.0 | **90.5** | - | - |
| Difference-deriv+matvec^T | 166 | - | - | - | - | - | 185 | 101 | **91.7** | - | - |
| Interpolate-deriv+matvec^T | 194 | - | - | - | - | - | 218 | 106 | **96.1** | - | - |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | CPU 8T | CPU 16T | Pinocchio 8T | Pinocchio 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-vjp | 5,167 | - | 675 | 579 | - | - | 2,294 | 347 | 291 | 276 | **129** |
| ABA-vjp | 11,378 | - | 1,529 | 1,201 | - | - | 5,218 | 745 | 651 | 629 | **362** |
| M-matvec-vjp | 10,183 | - | - | - | - | - | 4,258 | 623 | 514 | 525 | **247** |
| Minv-matvec-vjp | 19,086 | - | - | - | - | - | 8,878 | 1,296 | 1,121 | 876 | **528** |
| Frame-vjp | 1,108 | - | - | - | - | - | 620 | 103 | 75.3 | 48.7 | **23.6** |
| Frame-J-vjp | 382 | - | - | - | - | - | 250 | 41.6 | 31.4 | 20.0 | **9.21** |
| Body-J-vjp | 386 | - | - | - | - | - | 248 | 42.2 | 31.5 | 20.0 | **9.17** |
| COM-J-vjp | 1,989 | - | - | - | - | - | 1,136 | 168 | 131 | 96.9 | **48.1** |
| Integrate-vjp | 381 | - | - | - | - | - | 365 | 54.0 | 43.7 | 12.9 | **8.69** |
| Difference-vjp | 475 | - | - | - | - | - | 455 | 66.2 | 56.5 | 17.7 | **11.2** |
| Interpolate-vjp | 571 | - | - | - | - | - | 550 | 81.5 | 71.3 | 22.7 | **14.9** |
| RNEA-deriv+CRBA+matvec^T | 17,088 | 18,154 | - | - | 2,471 | **1,823** | 14,043 | 5,165 | 5,423 | - | - |
| ABA-deriv+matvec^T | 30,193 | 35,054 | - | - | 4,670 | **3,837** | 21,924 | 5,573 | 6,762 | - | - |
| CRBA+FD(2nv)+matvec | 147,535 | - | - | - | - | - | 82,025 | 15,762 | **13,691** | - | - |
| Minv+FD(2nv)+matvec | 427,150 | - | - | - | - | - | 230,750 | 36,480 | **32,358** | - | - |
| Integrate-deriv+matvec^T | **1,101** | - | - | - | - | - | 3,063 | 2,483 | 2,612 | - | - |
| Difference-deriv+matvec^T | **1,179** | - | - | - | - | - | 3,137 | 2,504 | 2,622 | - | - |
| Interpolate-deriv+matvec^T | **1,352** | - | - | - | - | - | 3,316 | 2,524 | 2,670 | - | - |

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
