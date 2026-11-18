---
hide:
  - toc
---

# Contacts

The dynamics with contact forces and the contact functions, with contacts in world axes
(`add_benchmark_contacts` in `benchmarks/support/models.hpp`), so the rows include the
rotation of world-fixed forces: a point at each foot of A1 and Go2, a flat foot (a 6D
wrench) at each sole of G1 and Talos, and a point at the tool of the 7-DoF arm and Panda.
The contacts are never redundant: with velocity, redundant constraints conflict and the
forces grow without bound. Every robot of a batch gets the same tangents, cotangents and
forces, so every backend computes the same quantity and reports the same checksum. The
constrained-dynamics rows use the default settings (the recursive solver unless named) and
no Baumgarte references. There are no Pinocchio rows: Pinocchio takes contact forces as
joint wrenches that the caller computes, and its `constraintDynamics` has no rows yet.

<!-- bench:begin family-contacts -->
ns per robot, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>Arm / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 484 | 199 | 49.1 | 38.9 | 23.2 | **7.76** |
| RNEA-contacts-jvp | 1,200 | 492 | 120 | 83.0 | 54.1 | **18.5** |
| RNEA-contacts-vjp | 1,179 | 472 | 142 | 93.4 | 55.6 | **20.6** |
| RNEA-contacts-deriv | 2,529 | 954 | 192 | 136 | 242 | **113** |
| ABA-contacts | 1,190 | 496 | 107 | 76.2 | 58.1 | **41.3** |
| ABA-contacts-jvp | 2,373 | 957 | 207 | 149 | 119 | **55.7** |
| ABA-contacts-vjp | 2,395 | 964 | 222 | 152 | 123 | **57.9** |
| Jc | 355 | 138 | 49.5 | 31.0 | 16.3 | **5.29** |
| JcT | 242 | 111 | 29.7 | 21.5 | 12.5 | **4.15** |
| JcT-jvp | 501 | 204 | 55.2 | 35.3 | 22.6 | **8.05** |
| JcT-vjp | 521 | 217 | 58.3 | 36.0 | 22.0 | **8.26** |
| Contact-acc | 331 | 138 | 40.1 | 27.9 | 15.2 | **5.55** |
| Contact-acc-jvp | 715 | 304 | 78.9 | 55.3 | 31.8 | **11.2** |
| Contact-acc-vjp | 758 | 306 | 103 | 63.0 | 35.0 | **13.4** |
| Constrained-ABA | 2,122 | 799 | 221 | 132 | 99.9 | **57.2** |
| Constrained-ABA-direct | 1,463 | 892 | 224 | 165 | 127 | **80.9** |
| Constrained-ABA-warm | 1,330 | 549 | 141 | 88.2 | 72.3 | **50.4** |
| Constrained-ABA-jvp | 4,972 | 1,887 | 411 | 306 | 227 | **106** |
| Constrained-ABA-vjp | 5,028 | 1,891 | 406 | 293 | 231 | **111** |
| Constrained-ABA-deriv | 8,236 | 2,939 | 655 | 499 | 651 | **401** |
| Constrained-deriv-direct | 6,559 | 2,832 | 629 | 468 | 679 | **424** |
| Impulse | 1,571 | 655 | 156 | 101 | 77.5 | **44.9** |
| Delassus | 831 | 392 | 117 | 87.3 | 62.2 | **33.6** |
| Impulse-deriv-direct | 4,061 | 1,945 | 502 | 368 | 428 | **254** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 827 | 339 | 69.8 | 50.4 | 40.4 | **14.9** |
| RNEA-contacts-jvp | 2,063 | 849 | 163 | 114 | 94.5 | **36.3** |
| RNEA-contacts-vjp | 2,059 | 831 | 174 | 115 | 98.1 | **38.0** |
| RNEA-contacts-deriv | 3,905 | 1,605 | 261 | 214 | 342 | **160** |
| ABA-contacts | 2,014 | 842 | 153 | 113 | 96.9 | **68.7** |
| ABA-contacts-jvp | 4,006 | 1,624 | 289 | 218 | 201 | **99.2** |
| ABA-contacts-vjp | 4,079 | 1,669 | 297 | 226 | 209 | **104** |
| Jc | 801 | 293 | 82.4 | 70.9 | 33.1 | **12.8** |
| JcT | 460 | 197 | 40.5 | 30.6 | 22.0 | **8.41** |
| JcT-jvp | 974 | 395 | 78.7 | 55.7 | 42.2 | **16.5** |
| JcT-vjp | 990 | 413 | 80.9 | 56.9 | 42.4 | **16.1** |
| Contact-acc | 605 | 239 | 51.9 | 37.1 | 27.9 | **10.9** |
| Contact-acc-jvp | 1,296 | 526 | 105 | 77.5 | 58.4 | **23.3** |
| Contact-acc-vjp | 1,399 | 553 | 124 | 84.8 | 63.5 | **25.4** |
| Constrained-ABA | 3,256 | 1,262 | 251 | 182 | 165 | **95.8** |
| Constrained-ABA-direct | 2,847 | 1,979 | 411 | 336 | 301 | **199** |
| Constrained-ABA-warm | 2,485 | 985 | 187 | 135 | 132 | **87.8** |
| Constrained-ABA-jvp | 7,624 | 3,039 | 547 | 412 | 372 | **185** |
| Constrained-ABA-vjp | 7,870 | 3,068 | 543 | 416 | 382 | **190** |
| Constrained-ABA-deriv | 13,295 | 6,682 | 1,591 | 1,457 | 1,389 | **851** |
| Constrained-deriv-direct | 10,961 | 7,069 | 1,655 | 1,526 | 1,524 | **954** |
| Impulse | 2,328 | 1,117 | 215 | 154 | 141 | **85.5** |
| Delassus | 1,669 | 1,186 | 256 | 213 | 205 | **120** |
| Impulse-deriv-direct | 7,116 | 5,228 | 1,393 | 1,275 | 1,040 | **643** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1,427 | 618 | 106 | 82.6 | 74.8 | **33.4** |
| RNEA-contacts-jvp | 3,497 | 1,495 | 240 | 194 | 182 | **83.3** |
| RNEA-contacts-vjp | 3,576 | 1,509 | 255 | 197 | 184 | **87.1** |
| RNEA-contacts-deriv | 7,571 | 3,786 | 591 | 615 | 790 | **393** |
| ABA-contacts | 3,681 | 1,580 | 249 | 203 | 178 | **131** |
| ABA-contacts-jvp | 7,144 | 2,972 | 457 | 384 | 373 | **202** |
| ABA-contacts-vjp | 7,345 | 3,095 | 475 | 399 | 385 | **213** |
| Jc | 1,248 | 642 | 192 | 172 | 58.8 | **24.3** |
| JcT | 731 | 352 | 59.3 | 47.9 | 39.1 | **18.3** |
| JcT-jvp | 1,492 | 656 | 109 | 83.8 | 74.1 | **35.2** |
| JcT-vjp | 1,551 | 689 | 116 | 88.1 | 74.7 | **37.1** |
| Contact-acc | 962 | 425 | 73.6 | 58.3 | 50.8 | **24.7** |
| Contact-acc-jvp | 2,076 | 906 | 149 | 120 | 111 | **55.5** |
| Contact-acc-vjp | 2,253 | 973 | 174 | 132 | 116 | **57.0** |
| Constrained-ABA | 6,227 | 2,559 | 411 | 332 | 319 | **184** |
| Constrained-ABA-direct | 4,870 | 3,960 | 836 | 772 | 655 | **469** |
| Constrained-ABA-warm | 3,959 | 1,706 | 276 | 222 | 218 | **149** |
| Constrained-ABA-jvp | 14,426 | 5,847 | 915 | 743 | 742 | **399** |
| Constrained-ABA-vjp | 14,903 | 5,992 | 904 | 754 | 758 | **407** |
| Constrained-ABA-deriv | 28,030 | 17,169 | **3,701** | 3,727 | 4,993 | 3,779 |
| Constrained-deriv-direct | 23,333 | 17,725 | **3,881** | 3,899 | 5,333 | 4,063 |
| Impulse | 4,703 | 2,077 | 328 | 268 | 259 | **158** |
| Delassus | 2,836 | 2,330 | 550 | 535 | 414 | **275** |
| Impulse-deriv-direct | 14,182 | 12,548 | 3,197 | 3,227 | 3,348 | **2,641** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 828 | 348 | 68.6 | 51.6 | 40.3 | **14.9** |
| RNEA-contacts-jvp | 2,068 | 869 | 159 | 117 | 94.2 | **36.2** |
| RNEA-contacts-vjp | 2,062 | 836 | 173 | 120 | 98.0 | **38.1** |
| RNEA-contacts-deriv | 3,912 | 1,618 | 266 | 217 | 340 | **160** |
| ABA-contacts | 2,028 | 856 | 157 | 113 | 97.1 | **68.6** |
| ABA-contacts-jvp | 4,006 | 1,668 | 296 | 218 | 201 | **99.0** |
| ABA-contacts-vjp | 4,059 | 1,694 | 293 | 224 | 209 | **104** |
| Jc | 811 | 295 | 80.9 | 71.9 | 33.5 | **12.9** |
| JcT | 471 | 197 | 40.6 | 30.8 | 22.1 | **8.38** |
| JcT-jvp | 985 | 396 | 79.5 | 56.6 | 42.1 | **16.5** |
| JcT-vjp | 1,005 | 413 | 83.1 | 58.1 | 42.3 | **16.2** |
| Contact-acc | 612 | 240 | 52.6 | 39.0 | 27.9 | **10.8** |
| Contact-acc-jvp | 1,301 | 526 | 108 | 79.8 | 58.1 | **23.8** |
| Contact-acc-vjp | 1,401 | 555 | 128 | 85.5 | 63.3 | **25.4** |
| Constrained-ABA | 3,266 | 1,288 | 250 | 187 | 166 | **95.8** |
| Constrained-ABA-direct | 2,854 | 1,966 | 415 | 340 | 301 | **199** |
| Constrained-ABA-warm | 2,496 | 1,000 | 186 | 137 | 132 | **87.9** |
| Constrained-ABA-jvp | 7,619 | 3,058 | 540 | 419 | 371 | **186** |
| Constrained-ABA-vjp | 7,905 | 3,134 | 538 | 426 | 382 | **191** |
| Constrained-ABA-deriv | 13,402 | 6,693 | 1,588 | 1,464 | 1,389 | **852** |
| Constrained-deriv-direct | 11,010 | 7,078 | 1,681 | 1,519 | 1,524 | **955** |
| Impulse | 2,789 | 1,154 | 209 | 163 | 142 | **85.4** |
| Delassus | 1,688 | 1,188 | 251 | 211 | 205 | **120** |
| Impulse-deriv-direct | 7,094 | 5,248 | 1,405 | 1,272 | 1,037 | **644** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 808 | 343 | 70.6 | 51.6 | 40.3 | **14.9** |
| RNEA-contacts-jvp | 2,050 | 856 | 162 | 114 | 94.2 | **36.2** |
| RNEA-contacts-vjp | 2,028 | 827 | 178 | 118 | 98.0 | **38.1** |
| RNEA-contacts-deriv | 3,902 | 1,615 | 263 | 217 | 340 | **161** |
| ABA-contacts | 2,003 | 850 | 157 | 113 | 97.2 | **68.7** |
| ABA-contacts-jvp | 3,974 | 1,647 | 291 | 218 | 202 | **99.1** |
| ABA-contacts-vjp | 4,030 | 1,689 | 300 | 222 | 209 | **104** |
| Jc | 794 | 294 | 81.2 | 71.3 | 33.5 | **12.9** |
| JcT | 450 | 198 | 39.9 | 30.6 | 22.0 | **8.36** |
| JcT-jvp | 964 | 397 | 78.7 | 56.3 | 42.1 | **16.5** |
| JcT-vjp | 976 | 412 | 81.0 | 57.8 | 42.4 | **16.2** |
| Contact-acc | 594 | 240 | 53.5 | 38.3 | 27.9 | **10.8** |
| Contact-acc-jvp | 1,289 | 527 | 111 | 80.6 | 58.1 | **23.8** |
| Contact-acc-vjp | 1,398 | 556 | 130 | 87.3 | 63.4 | **25.4** |
| Constrained-ABA | 3,251 | 1,293 | 249 | 184 | 166 | **95.8** |
| Constrained-ABA-direct | 2,839 | 1,984 | 414 | 330 | 301 | **199** |
| Constrained-ABA-warm | 2,469 | 994 | 189 | 138 | 132 | **87.7** |
| Constrained-ABA-jvp | 7,581 | 3,053 | 543 | 418 | 372 | **186** |
| Constrained-ABA-vjp | 7,840 | 3,113 | 532 | 420 | 382 | **191** |
| Constrained-ABA-deriv | 13,157 | 6,683 | 1,589 | 1,466 | 1,390 | **853** |
| Constrained-deriv-direct | 10,940 | 7,052 | 1,658 | 1,513 | 1,525 | **956** |
| Impulse | 2,758 | 1,121 | 206 | 157 | 141 | **85.3** |
| Delassus | 1,647 | 1,185 | 252 | 211 | 205 | **120** |
| Impulse-deriv-direct | 6,999 | 5,213 | 1,386 | 1,260 | 1,037 | **644** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 834 | 346 | 71.0 | 50.9 | 40.3 | **14.8** |
| RNEA-contacts-jvp | 2,061 | 855 | 161 | 116 | 94.1 | **36.2** |
| RNEA-contacts-vjp | 2,066 | 837 | 176 | 121 | 98.0 | **38.1** |
| RNEA-contacts-deriv | 3,940 | 1,618 | 262 | 215 | 340 | **161** |
| ABA-contacts | 2,007 | 850 | 157 | 115 | 96.9 | **68.6** |
| ABA-contacts-jvp | 4,013 | 1,653 | 292 | 220 | 201 | **99.1** |
| ABA-contacts-vjp | 4,076 | 1,685 | 304 | 227 | 209 | **104** |
| Jc | 807 | 295 | 81.1 | 71.3 | 33.5 | **13.0** |
| JcT | 464 | 197 | 40.6 | 30.9 | 22.0 | **8.37** |
| JcT-jvp | 973 | 398 | 79.1 | 55.9 | 42.1 | **16.5** |
| JcT-vjp | 995 | 412 | 83.5 | 57.5 | 42.3 | **16.3** |
| Contact-acc | 610 | 240 | 53.2 | 38.9 | 27.9 | **10.8** |
| Contact-acc-jvp | 1,301 | 528 | 108 | 79.6 | 58.2 | **23.8** |
| Contact-acc-vjp | 1,405 | 559 | 123 | 86.4 | 63.3 | **25.4** |
| Constrained-ABA | 3,267 | 1,286 | 256 | 181 | 166 | **95.6** |
| Constrained-ABA-direct | 2,868 | 1,973 | 414 | 331 | 301 | **199** |
| Constrained-ABA-warm | 2,493 | 1,000 | 185 | 136 | 132 | **87.8** |
| Constrained-ABA-jvp | 7,609 | 3,050 | 555 | 412 | 372 | **186** |
| Constrained-ABA-vjp | 7,903 | 3,127 | 538 | 418 | 382 | **190** |
| Constrained-ABA-deriv | 13,367 | 6,684 | 1,585 | 1,461 | 1,389 | **853** |
| Constrained-deriv-direct | 10,980 | 7,071 | 1,649 | 1,513 | 1,524 | **956** |
| Impulse | 2,809 | 1,153 | 215 | 160 | 142 | **85.4** |
| Delassus | 1,680 | 1,184 | 252 | 208 | 204 | **120** |
| Impulse-deriv-direct | 7,114 | 5,205 | 1,397 | 1,247 | 1,037 | **644** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 598 | 238 | 60.1 | 39.3 | 29.7 | **10.1** |
| RNEA-contacts-jvp | 1,478 | 597 | 130 | 87.8 | 69.8 | **24.8** |
| RNEA-contacts-vjp | 1,466 | 581 | 152 | 91.0 | 71.6 | **26.8** |
| RNEA-contacts-deriv | 3,222 | 1,236 | 220 | 170 | 321 | **147** |
| ABA-contacts | 1,487 | 615 | 128 | 87.2 | 72.5 | **52.0** |
| ABA-contacts-jvp | 2,948 | 1,172 | 222 | 163 | 151 | **72.3** |
| ABA-contacts-vjp | 2,988 | 1,199 | 228 | 166 | 156 | **74.9** |
| Jc | 400 | 151 | 46.2 | 32.6 | 18.7 | **6.18** |
| JcT | 293 | 130 | 32.5 | 22.1 | 15.8 | **5.12** |
| JcT-jvp | 611 | 245 | 57.5 | 37.7 | 28.5 | **10.7** |
| JcT-vjp | 625 | 262 | 59.7 | 39.2 | 28.5 | **11.2** |
| Contact-acc | 399 | 163 | 39.6 | 28.3 | 19.9 | **7.65** |
| Contact-acc-jvp | 857 | 368 | 80.9 | 57.9 | 41.5 | **15.3** |
| Contact-acc-vjp | 911 | 376 | 97.9 | 64.4 | 45.1 | **17.6** |
| Constrained-ABA | 2,538 | 992 | 220 | 145 | 127 | **72.9** |
| Constrained-ABA-direct | 1,803 | 1,118 | 239 | 179 | 175 | **112** |
| Constrained-ABA-warm | 1,597 | 673 | 136 | 97.0 | 90.9 | **62.5** |
| Constrained-ABA-jvp | 5,937 | 2,302 | 437 | 328 | 290 | **141** |
| Constrained-ABA-vjp | 6,042 | 2,311 | 427 | 322 | 293 | **146** |
| Constrained-ABA-deriv | 10,080 | 4,049 | 832 | 653 | 972 | **618** |
| Constrained-deriv-direct | 8,048 | 3,944 | 784 | **645** | 1,019 | 658 |
| Impulse | 1,900 | 876 | 176 | 124 | 109 | **62.4** |
| Delassus | 1,037 | 491 | 128 | 96.1 | 88.1 | **49.3** |
| Impulse-deriv-direct | 4,901 | 2,642 | 617 | 477 | 630 | **405** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 2,512 | 1,198 | 184 | 152 | 136 | **62.3** |
| RNEA-contacts-jvp | 6,203 | 2,898 | 422 | 362 | 323 | **156** |
| RNEA-contacts-vjp | 6,341 | 2,954 | 440 | 368 | 336 | **165** |
| RNEA-contacts-deriv | 14,737 | 9,665 | 1,937 | 2,074 | 1,733 | **802** |
| ABA-contacts | 6,807 | 3,188 | 446 | 397 | 334 | **248** |
| ABA-contacts-jvp | 12,921 | 5,811 | 832 | 737 | 691 | **382** |
| ABA-contacts-vjp | 13,259 | 6,053 | 888 | 770 | 719 | **409** |
| Jc | 1,615 | 895 | 259 | 245 | 83.2 | **36.3** |
| JcT | 1,291 | 667 | 102 | 83.9 | 69.7 | **33.2** |
| JcT-jvp | 2,579 | 1,237 | 185 | 150 | 130 | **62.8** |
| JcT-vjp | 2,720 | 1,293 | 193 | 157 | 134 | **69.1** |
| Contact-acc | 1,647 | 819 | 123 | 103 | 90.4 | **44.9** |
| Contact-acc-jvp | 3,584 | 1,738 | 252 | 219 | 189 | **102** |
| Contact-acc-vjp | 3,963 | 1,880 | 291 | 241 | 207 | **105** |
| Constrained-ABA | 11,100 | 4,975 | 732 | 637 | 593 | **346** |
| Constrained-ABA-direct | 9,389 | 8,745 | 2,327 | 2,357 | 1,629 | **1,125** |
| Constrained-ABA-warm | 7,114 | 3,348 | 481 | 425 | 402 | **275** |
| Constrained-ABA-jvp | 25,345 | 11,270 | 1,632 | 1,410 | 1,344 | **741** |
| Constrained-ABA-vjp | 26,018 | 11,446 | 1,652 | 1,428 | 1,388 | **763** |
| Constrained-ABA-deriv | 61,378 | 52,671 | **10,767** | 10,795 | 17,884 | 10,862 |
| Constrained-deriv-direct | 52,890 | 53,958 | **11,290** | 11,453 | 18,934 | 11,643 |
| Impulse | 8,215 | 3,987 | 577 | 508 | 483 | **326** |
| Delassus | 5,645 | 5,238 | 1,792 | 1,876 | 1,105 | **705** |
| Impulse-deriv-direct | 30,830 | 35,861 | 9,403 | 9,659 | 11,253 | **7,073** |

</details>
<!-- bench:end family-contacts -->

<!-- bench:begin family-contacts-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1.02x (1.01-1.03) | 1.03x (1.02-1.03) | 1.15x (1.09-1.25) | 1.17x (1.11-1.31) | 3.48x (3.41-3.66) | 4.56x (3.85-5.33) |
| RNEA-contacts-jvp | 1.01x (1.00-1.02) | 1.01x (1.01-1.02) | 1.06x (1.05-1.14) | 1.08x (1.07-1.16) | 2.06x (2.01-2.14) | 2.47x (2.13-2.85) |
| RNEA-contacts-vjp | 1.01x (1.00-1.01) | 1.01x (1.01-1.02) | 1.07x (1.02-1.09) | 1.08x (1.06-1.16) | 2.02x (1.98-2.10) | 2.39x (2.08-2.67) |
| RNEA-contacts-deriv | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.04x (1.02-1.06) | 1.04x (1.03-1.07) | 1.78x (1.49-2.53) | 1.90x (1.63-2.67) |
| ABA-contacts | 1.01x (1.01-1.02) | 1.01x (1.00-1.01) | 1.05x (1.05-1.09) | 1.08x (1.07-1.15) | 2.03x (1.98-2.07) | 1.77x (1.72-1.82) |
| ABA-contacts-jvp | 1.00x (1.00-1.01) | 1.01x (1.00-1.02) | 1.04x (0.99-1.10) | 1.04x (1.03-1.10) | 1.50x (1.48-1.52) | 1.54x (1.47-1.60) |
| ABA-contacts-vjp | 1.01x (1.00-1.01) | 1.01x (1.00-1.02) | 1.04x (1.03-1.09) | 1.04x (1.04-1.11) | 1.48x (1.46-1.50) | 1.51x (1.43-1.59) |
| Jc | 1.02x (1.02-1.03) | 1.03x (1.02-1.04) | 1.12x (1.09-1.18) | 1.16x (1.06-1.21) | 8.92x (6.29-12.01) | 12.18x (9.67-14.08) |
| JcT | 1.03x (1.03-1.05) | 1.05x (1.04-1.05) | 1.22x (1.17-1.38) | 1.28x (1.23-1.45) | 5.63x (5.53-5.90) | 7.30x (6.23-9.17) |
| JcT-jvp | 1.02x (1.01-1.03) | 1.03x (1.02-1.03) | 1.11x (1.08-1.26) | 1.15x (1.15-1.34) | 3.44x (3.38-3.71) | 4.20x (3.74-5.28) |
| JcT-vjp | 1.02x (1.02-1.03) | 1.02x (1.01-1.03) | 1.11x (1.07-1.25) | 1.15x (1.14-1.33) | 3.42x (3.37-3.79) | 4.26x (3.57-5.13) |
| Contact-acc | 1.02x (1.02-1.04) | 1.07x (1.06-1.07) | 1.17x (1.13-1.33) | 1.23x (1.17-1.39) | 4.56x (4.13-4.57) | 5.88x (4.32-6.44) |
| Contact-acc-jvp | 1.01x (1.01-1.02) | 1.03x (1.02-1.04) | 1.08x (1.06-1.18) | 1.11x (1.09-1.18) | 2.71x (2.49-2.72) | 3.23x (2.46-3.70) |
| Contact-acc-vjp | 1.01x (1.00-1.02) | 1.05x (1.04-1.05) | 1.08x (1.03-1.20) | 1.10x (1.08-1.22) | 2.59x (2.58-2.75) | 3.09x (2.69-3.52) |
| Constrained-ABA | 1.01x (1.00-1.01) | 1.00x (0.99-1.01) | 1.04x (1.02-1.08) | 1.04x (1.03-1.09) | 1.57x (1.48-1.61) | 1.54x (1.43-1.56) |
| Constrained-ABA-direct | 1.01x (1.01-1.01) | 1.00x (1.00-1.01) | 1.05x (1.03-1.08) | 1.06x (1.03-1.09) | 1.33x (1.17-1.43) | 1.27x (1.13-1.38) |
| Constrained-ABA-warm | 1.01x (1.00-1.01) | 1.01x (1.01-1.01) | 1.06x (1.04-1.12) | 1.07x (1.06-1.14) | 1.76x (1.71-1.76) | 1.60x (1.54-1.61) |
| Constrained-ABA-jvp | 1.01x (1.00-1.01) | 1.00x (1.00-1.00) | 1.02x (1.00-1.05) | 1.02x (1.02-1.04) | 1.27x (1.24-1.27) | 1.29x (1.24-1.32) |
| Constrained-ABA-vjp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.03x (1.01-1.05) | 1.03x (1.02-1.06) | 1.26x (1.24-1.26) | 1.28x (1.23-1.30) |
| Constrained-ABA-deriv | 1.00x (1.00-1.01) | 1.00x (0.99-1.01) | 1.02x (0.97-1.02) | 1.02x (0.95-1.05) | 1.19x (1.15-1.19) | 1.17x (1.11-1.17) |
| Constrained-deriv-direct | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.01x (0.99-1.03) | 1.02x (1.01-1.03) | 1.17x (1.14-1.18) | 1.15x (1.10-1.17) |
| Impulse | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.05x (1.03-1.10) | 1.06x (1.05-1.10) | 1.70x (1.58-1.73) | 1.62x (1.46-1.68) |
| Delassus | 1.01x (1.01-1.01) | 1.01x (1.00-1.02) | 1.10x (1.07-1.14) | 1.15x (1.06-1.18) | 2.17x (1.40-2.30) | 2.14x (1.34-2.21) |
| Impulse-deriv-direct | 1.01x (1.00-1.01) | 1.00x (0.99-1.01) | 1.02x (1.01-1.05) | 1.04x (1.01-1.05) | 1.25x (1.24-1.28) | 1.22x (1.16-1.28) |
<!-- bench:end family-contacts-end-to-end -->
