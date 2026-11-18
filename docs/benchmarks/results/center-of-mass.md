---
hide:
  - toc
---

# Center of mass

The center of mass, its velocity and acceleration, its Jacobian and the Jacobian's time
derivative. Pinocchio's `COM` and `COM-state` use `centerOfMass` without the subtree COMs,
`COM-Jac` uses `jacobianCenterOfMass` without them, and its `COM-JacDot` is
`computeCentroidalMapTimeVariation`, which also computes the angular rows (the linear rows
are `M` times the COM Jacobian derivative, which is how the two are checked against each
other). The models are loaded with `--merge-fixed on`, so the total mass (mass welded to the
fixed universe is excluded on both sides) and every result agree.

<!-- bench:begin family-center_of_mass -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 180 | 202 | 92.6 | 34.2 | 32.6 | 8.82 | **2.68** |
| COM-state | 392 | 544 | 197 | 113 | 90.7 | 17.8 | **5.26** |
| COM-Jac | 286 | 280 | 139 | 56.1 | 44.1 | 12.9 | **4.47** |
| COM-JacDot | 502 | 1,037 | 223 | 100 | 79.1 | 20.3 | **5.96** |
| COM-JacDot-cached | 162 | - | 97.1 | 40.8 | 21.5 | 7.81 | **3.27** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 355 | 387 | 153 | 40.9 | 37.3 | 14.2 | **4.29** |
| COM-state | 655 | 899 | 380 | 169 | 174 | 29.5 | **10.7** |
| COM-Jac | 530 | 528 | 235 | 63.4 | 45.2 | 21.5 | **9.90** |
| COM-JacDot | 883 | 1,748 | 421 | 177 | 186 | 35.4 | **14.0** |
| COM-JacDot-cached | 266 | - | 212 | 70.6 | 52.3 | 13.4 | **8.24** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 631 | 732 | 331 | 102 | 108 | 28.1 | **10.3** |
| COM-state | 1,197 | 1,789 | 897 | 630 | 661 | 56.9 | **24.3** |
| COM-Jac | 956 | 1,027 | 530 | 222 | 228 | 45.5 | **19.8** |
| COM-JacDot | 1,634 | 3,456 | 934 | 592 | 618 | 70.1 | **32.5** |
| COM-JacDot-cached | 480 | - | 536 | 224 | 217 | 28.0 | **17.4** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 356 | 394 | 154 | 40.6 | 37.1 | 14.2 | **4.30** |
| COM-state | 660 | 896 | 377 | 171 | 176 | 29.6 | **10.8** |
| COM-Jac | 528 | 537 | 238 | 64.4 | 45.1 | 21.5 | **9.87** |
| COM-JacDot | 878 | 1,789 | 424 | 178 | 190 | 35.4 | **14.1** |
| COM-JacDot-cached | 262 | - | 245 | 71.0 | 51.1 | 13.4 | **8.20** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 346 | 369 | 153 | 40.4 | 37.0 | 14.2 | **4.30** |
| COM-state | 650 | 895 | 372 | 167 | 174 | 29.5 | **10.8** |
| COM-Jac | 524 | 513 | 237 | 64.6 | 44.7 | 21.5 | **9.88** |
| COM-JacDot | 880 | 1,732 | 419 | 175 | 188 | 35.4 | **14.1** |
| COM-JacDot-cached | 262 | - | 245 | 69.6 | 52.0 | 13.4 | **8.20** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 359 | 377 | 153 | 40.7 | 37.1 | 14.2 | **4.30** |
| COM-state | 664 | 897 | 371 | 164 | 172 | 29.5 | **10.8** |
| COM-Jac | 534 | 519 | 236 | 62.7 | 44.4 | 21.5 | **9.88** |
| COM-JacDot | 890 | 1,759 | 421 | 174 | 188 | 35.4 | **14.1** |
| COM-JacDot-cached | 259 | - | 245 | 69.4 | 50.1 | 13.4 | **8.20** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 229 | 274 | 111 | 35.8 | 35.2 | 10.9 | **3.28** |
| COM-state | 487 | 694 | 258 | 118 | 100 | 22.9 | **7.74** |
| COM-Jac | 362 | 390 | 170 | 58.4 | 46.4 | 16.1 | **6.06** |
| COM-JacDot | 628 | 1,330 | 289 | 110 | 87.8 | 26.9 | **9.39** |
| COM-JacDot-cached | 203 | - | 152 | 47.1 | 28.2 | 10.3 | **5.36** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| COM | 1,189 | 1,560 | 801 | 435 | 460 | 49.8 | **20.3** |
| COM-state | 2,208 | 3,505 | 1,862 | 1,356 | 1,410 | 103 | **44.4** |
| COM-Jac | 1,836 | 2,131 | 1,145 | 628 | 654 | 86.0 | **44.0** |
| COM-JacDot | 3,126 | 6,792 | 1,928 | 1,239 | 1,299 | 131 | **65.1** |
| COM-JacDot-cached | 910 | - | 1,183 | 535 | 543 | 56.1 | **37.1** |

</details>
<!-- bench:end family-center_of_mass -->

<!-- bench:begin family-center_of_mass-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| COM | 1.03x (1.02-1.06) | 1.06x (1.04-1.19) | 1.25x (1.16-1.66) | 1.30x (1.21-1.57) | 5.46x (5.06-5.89) | 9.23x (6.28-10.09) |
| COM-state | 1.02x (1.01-1.03) | 1.05x (1.02-1.07) | 1.14x (1.10-1.18) | 1.22x (1.11-1.26) | 3.61x (3.10-4.11) | 4.97x (3.58-6.90) |
| COM-Jac | 1.03x (1.02-1.04) | 1.05x (1.04-1.09) | 1.20x (1.09-1.42) | 1.33x (1.15-1.40) | 6.52x (5.35-6.88) | 7.55x (5.59-9.96) |
| COM-JacDot | 1.01x (1.01-1.03) | 1.05x (1.03-1.07) | 1.15x (1.10-1.22) | 1.20x (1.11-1.27) | 4.36x (3.86-4.69) | 5.63x (4.10-7.78) |
<!-- bench:end family-center_of_mass-end-to-end -->
