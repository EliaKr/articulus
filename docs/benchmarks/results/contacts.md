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
| RNEA-contacts | 487 | 196 | 53.5 | 34.2 | 23.3 | **8.71** |
| RNEA-contacts-jvp | 1,201 | 481 | 124 | 79.3 | 55.9 | **21.2** |
| RNEA-contacts-vjp | 1,182 | 471 | 138 | 85.2 | 55.5 | **22.7** |
| RNEA-contacts-deriv | 2,517 | 952 | 189 | 138 | 239 | **112** |
| ABA-contacts | 1,185 | 496 | 103 | 70.6 | 57.5 | **42.2** |
| ABA-contacts-jvp | 2,403 | 953 | 201 | 135 | 120 | **58.3** |
| ABA-contacts-vjp | 2,439 | 958 | 224 | 137 | 122 | **60.1** |
| Jc | 360 | 158 | 50.7 | 32.5 | 17.0 | **5.95** |
| JcT | 245 | 113 | 32.3 | 20.6 | 12.6 | **4.43** |
| JcT-jvp | 497 | 216 | 55.3 | 36.3 | 22.9 | **9.36** |
| JcT-vjp | 519 | 227 | 58.3 | 37.4 | 22.4 | **9.19** |
| Contact-acc | 332 | 136 | 40.8 | 26.2 | 15.8 | **6.48** |
| Contact-acc-jvp | 718 | 302 | 76.2 | 50.5 | 33.7 | **13.0** |
| Contact-acc-vjp | 760 | 317 | 99.0 | 58.1 | 35.2 | **15.0** |
| Constrained-ABA | 2,211 | 844 | 200 | 128 | 99.8 | **57.6** |
| Constrained-ABA-direct | 1,482 | 940 | 231 | 164 | 123 | **79.7** |
| Constrained-ABA-warm | 1,346 | 561 | 130 | 84.3 | 71.7 | **50.7** |
| Constrained-ABA-jvp | 5,217 | 1,924 | 451 | 294 | 231 | **112** |
| Constrained-ABA-vjp | 5,260 | 1,902 | 427 | 285 | 231 | **116** |
| Constrained-ABA-deriv | 8,443 | 3,119 | 671 | 526 | 639 | **391** |
| Constrained-deriv-direct | 6,635 | 3,056 | 653 | 494 | 662 | **411** |
| Impulse | 1,663 | 676 | 154 | 97.4 | 78.3 | **45.5** |
| Delassus | 840 | 438 | 126 | 90.7 | 58.7 | **31.5** |
| Impulse-deriv-direct | 4,098 | 2,164 | 556 | 383 | 415 | **245** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 837 | 346 | 68.8 | 47.6 | 41.1 | **16.6** |
| RNEA-contacts-jvp | 2,071 | 848 | 157 | 114 | 99.2 | **42.5** |
| RNEA-contacts-vjp | 2,061 | 850 | 172 | 116 | 99.1 | **42.7** |
| RNEA-contacts-deriv | 3,909 | 1,656 | 272 | 224 | 332 | **155** |
| ABA-contacts | 2,024 | 851 | 148 | 111 | 96.7 | **69.8** |
| ABA-contacts-jvp | 4,084 | 1,652 | 281 | 217 | 206 | **105** |
| ABA-contacts-vjp | 4,144 | 1,723 | 307 | 226 | 210 | **108** |
| Jc | 807 | 314 | 84.8 | 67.6 | 32.5 | **13.2** |
| JcT | 471 | 202 | 36.7 | 29.6 | 22.7 | **9.34** |
| JcT-jvp | 972 | 413 | 76.9 | 54.9 | 43.6 | **18.8** |
| JcT-vjp | 996 | 436 | 80.4 | 58.7 | 43.3 | **18.7** |
| Contact-acc | 617 | 251 | 50.2 | 35.2 | 28.6 | **12.0** |
| Contact-acc-jvp | 1,303 | 545 | 106 | 77.2 | 62.3 | **28.6** |
| Contact-acc-vjp | 1,414 | 583 | 127 | 81.5 | 64.8 | **29.4** |
| Constrained-ABA | 3,416 | 1,328 | 245 | 182 | 166 | **96.8** |
| Constrained-ABA-direct | 2,857 | 2,026 | 424 | 366 | 301 | **203** |
| Constrained-ABA-warm | 2,518 | 1,011 | 183 | 135 | 130 | **88.0** |
| Constrained-ABA-jvp | 8,039 | 3,148 | 558 | 415 | 383 | **198** |
| Constrained-ABA-vjp | 8,242 | 3,162 | 560 | 421 | 385 | **201** |
| Constrained-ABA-deriv | 13,476 | 9,182 | 2,034 | 1,947 | 1,383 | **859** |
| Constrained-deriv-direct | 10,951 | 9,656 | 2,105 | 2,027 | 1,520 | **966** |
| Impulse | 2,463 | 1,157 | 208 | 157 | 143 | **86.2** |
| Delassus | 1,647 | 1,276 | 277 | 265 | 203 | **122** |
| Impulse-deriv-direct | 7,042 | 8,015 | 1,901 | 1,708 | 1,040 | **660** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1,422 | 631 | 108 | 82.1 | 73.8 | **33.9** |
| RNEA-contacts-jvp | 3,480 | 1,495 | 246 | 196 | 177 | **86.9** |
| RNEA-contacts-vjp | 3,537 | 1,511 | 263 | 200 | 177 | **90.3** |
| RNEA-contacts-deriv | 7,553 | 4,435 | 908 | 953 | 764 | **381** |
| ABA-contacts | 3,676 | 1,619 | 250 | 204 | 175 | **131** |
| ABA-contacts-jvp | 7,252 | 3,051 | 466 | 390 | 367 | **206** |
| ABA-contacts-vjp | 7,419 | 3,162 | 491 | 405 | 377 | **217** |
| Jc | 1,252 | 627 | 219 | 179 | 56.5 | **24.6** |
| JcT | 735 | 361 | 60.6 | 48.3 | 38.9 | **19.0** |
| JcT-jvp | 1,475 | 667 | 115 | 88.5 | 72.3 | **36.8** |
| JcT-vjp | 1,533 | 707 | 122 | 94.2 | 72.9 | **38.1** |
| Contact-acc | 963 | 434 | 76.5 | 58.6 | 50.1 | **25.2** |
| Contact-acc-jvp | 2,076 | 939 | 158 | 126 | 107 | **58.4** |
| Contact-acc-vjp | 2,253 | 1,013 | 177 | 138 | 111 | **59.6** |
| Constrained-ABA | 6,574 | 2,733 | 432 | 347 | 311 | **186** |
| Constrained-ABA-direct | 4,887 | 5,863 | 1,340 | 1,261 | 620 | **448** |
| Constrained-ABA-warm | 3,982 | 1,766 | 282 | 227 | 215 | **149** |
| Constrained-ABA-jvp | 15,216 | 6,123 | 956 | 775 | 720 | **405** |
| Constrained-ABA-vjp | 15,564 | 6,146 | 965 | 783 | 730 | **414** |
| Constrained-ABA-deriv | 28,447 | 26,240 | 7,389 | 6,707 | 4,915 | **3,593** |
| Constrained-deriv-direct | 23,452 | 28,335 | 7,959 | 7,293 | 5,225 | **3,851** |
| Impulse | 4,971 | 2,143 | 341 | 276 | 252 | **157** |
| Delassus | 2,855 | 4,237 | 1,081 | 1,054 | 382 | **250** |
| Impulse-deriv-direct | 14,105 | 23,228 | 5,525 | 5,115 | 3,270 | **2,513** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 825 | 345 | 66.1 | 49.5 | 41.0 | **16.6** |
| RNEA-contacts-jvp | 2,051 | 848 | 157 | 117 | 99.3 | **42.8** |
| RNEA-contacts-vjp | 2,084 | 850 | 169 | 120 | 98.9 | **43.1** |
| RNEA-contacts-deriv | 3,888 | 1,650 | 275 | 222 | 331 | **158** |
| ABA-contacts | 1,984 | 859 | 148 | 113 | 96.5 | **69.6** |
| ABA-contacts-jvp | 4,035 | 1,680 | 281 | 221 | 205 | **105** |
| ABA-contacts-vjp | 4,120 | 1,721 | 304 | 230 | 211 | **108** |
| Jc | 800 | 318 | 85.5 | 66.5 | 32.9 | **13.2** |
| JcT | 464 | 199 | 38.6 | 30.3 | 22.7 | **9.28** |
| JcT-jvp | 968 | 410 | 77.4 | 55.6 | 43.6 | **19.0** |
| JcT-vjp | 998 | 432 | 82.4 | 59.6 | 43.4 | **18.8** |
| Contact-acc | 607 | 252 | 52.6 | 36.9 | 28.6 | **12.1** |
| Contact-acc-jvp | 1,293 | 551 | 111 | 79.0 | 62.3 | **28.4** |
| Contact-acc-vjp | 1,413 | 589 | 134 | 85.0 | 64.7 | **29.4** |
| Constrained-ABA | 3,373 | 1,344 | 244 | 187 | 166 | **96.6** |
| Constrained-ABA-direct | 2,878 | 2,049 | 439 | 366 | 300 | **203** |
| Constrained-ABA-warm | 2,483 | 1,016 | 182 | 140 | 132 | **88.2** |
| Constrained-ABA-jvp | 7,955 | 3,154 | 573 | 431 | 382 | **198** |
| Constrained-ABA-vjp | 8,259 | 3,196 | 561 | 433 | 387 | **201** |
| Constrained-ABA-deriv | 13,460 | 9,096 | 2,105 | 1,939 | 1,384 | **863** |
| Constrained-deriv-direct | 11,050 | 9,589 | 2,198 | 2,028 | 1,519 | **967** |
| Impulse | 2,935 | 1,204 | 214 | 164 | 144 | **86.5** |
| Delassus | 1,660 | 1,291 | 290 | 266 | 203 | **122** |
| Impulse-deriv-direct | 7,093 | 7,991 | 1,870 | 1,695 | 1,039 | **660** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 813 | 345 | 67.4 | 48.7 | 41.1 | **16.6** |
| RNEA-contacts-jvp | 2,047 | 850 | 157 | 115 | 99.2 | **42.8** |
| RNEA-contacts-vjp | 2,036 | 851 | 170 | 118 | 98.9 | **43.0** |
| RNEA-contacts-deriv | 3,885 | 1,640 | 274 | 224 | 333 | **157** |
| ABA-contacts | 1,981 | 861 | 149 | 111 | 97.0 | **69.6** |
| ABA-contacts-jvp | 4,039 | 1,678 | 284 | 219 | 206 | **105** |
| ABA-contacts-vjp | 4,069 | 1,704 | 307 | 228 | 210 | **108** |
| Jc | 797 | 316 | 84.9 | 67.8 | 32.8 | **13.1** |
| JcT | 452 | 200 | 37.8 | 30.4 | 22.7 | **9.27** |
| JcT-jvp | 947 | 411 | 77.3 | 56.7 | 43.6 | **19.0** |
| JcT-vjp | 972 | 436 | 81.8 | 59.7 | 43.5 | **18.8** |
| Contact-acc | 593 | 249 | 52.8 | 36.1 | 28.6 | **12.1** |
| Contact-acc-jvp | 1,283 | 545 | 113 | 77.2 | 62.3 | **28.4** |
| Contact-acc-vjp | 1,385 | 585 | 133 | 82.8 | 64.8 | **29.4** |
| Constrained-ABA | 3,359 | 1,335 | 246 | 185 | 166 | **96.8** |
| Constrained-ABA-direct | 2,854 | 2,048 | 438 | 367 | 301 | **203** |
| Constrained-ABA-warm | 2,449 | 1,017 | 184 | 138 | 131 | **88.1** |
| Constrained-ABA-jvp | 7,984 | 3,153 | 562 | 428 | 383 | **198** |
| Constrained-ABA-vjp | 8,097 | 3,178 | 570 | 433 | 387 | **201** |
| Constrained-ABA-deriv | 13,473 | 9,098 | 2,110 | 1,946 | 1,386 | **861** |
| Constrained-deriv-direct | 11,014 | 9,598 | 2,181 | 2,037 | 1,518 | **967** |
| Impulse | 2,913 | 1,167 | 208 | 159 | 143 | **86.6** |
| Delassus | 1,635 | 1,292 | 295 | 267 | 203 | **122** |
| Impulse-deriv-direct | 6,994 | 8,001 | 1,868 | 1,700 | 1,039 | **659** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 822 | 345 | 67.4 | 49.6 | 41.1 | **16.6** |
| RNEA-contacts-jvp | 2,080 | 849 | 159 | 117 | 99.3 | **42.8** |
| RNEA-contacts-vjp | 2,054 | 852 | 174 | 120 | 99.0 | **43.0** |
| RNEA-contacts-deriv | 3,874 | 1,639 | 275 | 223 | 332 | **158** |
| ABA-contacts | 2,012 | 861 | 148 | 114 | 96.8 | **69.6** |
| ABA-contacts-jvp | 4,109 | 1,681 | 280 | 223 | 206 | **105** |
| ABA-contacts-vjp | 4,106 | 1,743 | 306 | 233 | 211 | **108** |
| Jc | 801 | 317 | 85.1 | 67.1 | 32.8 | **13.1** |
| JcT | 460 | 201 | 39.0 | 30.1 | 22.7 | **9.28** |
| JcT-jvp | 960 | 412 | 77.9 | 56.2 | 43.6 | **19.0** |
| JcT-vjp | 996 | 434 | 82.0 | 60.0 | 43.3 | **18.8** |
| Contact-acc | 606 | 249 | 52.9 | 37.3 | 28.6 | **12.1** |
| Contact-acc-jvp | 1,293 | 547 | 113 | 78.0 | 62.3 | **28.4** |
| Contact-acc-vjp | 1,410 | 586 | 134 | 84.3 | 64.8 | **29.4** |
| Constrained-ABA | 3,398 | 1,348 | 244 | 186 | 166 | **96.9** |
| Constrained-ABA-direct | 2,872 | 2,057 | 437 | 367 | 301 | **203** |
| Constrained-ABA-warm | 2,521 | 1,019 | 184 | 138 | 131 | **88.1** |
| Constrained-ABA-jvp | 8,016 | 3,165 | 566 | 425 | 383 | **198** |
| Constrained-ABA-vjp | 8,189 | 3,189 | 570 | 428 | 388 | **201** |
| Constrained-ABA-deriv | 13,452 | 9,113 | 2,113 | 1,940 | 1,383 | **862** |
| Constrained-deriv-direct | 11,032 | 9,599 | 2,196 | 2,009 | 1,519 | **968** |
| Impulse | 2,952 | 1,201 | 212 | 162 | 144 | **86.5** |
| Delassus | 1,677 | 1,297 | 296 | 267 | 204 | **122** |
| Impulse-deriv-direct | 7,044 | 8,043 | 1,882 | 1,704 | 1,040 | **660** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 597 | 242 | 52.6 | 37.2 | 29.8 | **11.3** |
| RNEA-contacts-jvp | 1,468 | 594 | 127 | 86.5 | 71.4 | **28.6** |
| RNEA-contacts-vjp | 1,482 | 586 | 136 | 87.0 | 71.4 | **29.1** |
| RNEA-contacts-deriv | 3,212 | 1,249 | 220 | 173 | 317 | **142** |
| ABA-contacts | 1,453 | 626 | 118 | 85.9 | 72.4 | **52.7** |
| ABA-contacts-jvp | 2,950 | 1,194 | 224 | 164 | 152 | **75.6** |
| ABA-contacts-vjp | 3,005 | 1,228 | 240 | 166 | 155 | **77.6** |
| Jc | 403 | 160 | 49.2 | 33.6 | 19.1 | **6.50** |
| JcT | 299 | 130 | 30.9 | 22.0 | 16.0 | **5.71** |
| JcT-jvp | 606 | 249 | 55.9 | 36.9 | 29.1 | **12.4** |
| JcT-vjp | 627 | 268 | 55.7 | 39.1 | 28.7 | **12.5** |
| Contact-acc | 396 | 165 | 40.2 | 25.8 | 20.1 | **8.60** |
| Contact-acc-jvp | 858 | 370 | 83.2 | 55.4 | 43.2 | **18.4** |
| Contact-acc-vjp | 915 | 389 | 102 | 59.7 | 45.3 | **20.0** |
| Constrained-ABA | 2,643 | 1,048 | 219 | 146 | 126 | **73.5** |
| Constrained-ABA-direct | 1,801 | 1,190 | 245 | 184 | 167 | **109** |
| Constrained-ABA-warm | 1,597 | 696 | 143 | 95.0 | 89.5 | **62.6** |
| Constrained-ABA-jvp | 6,158 | 2,397 | 473 | 329 | 293 | **149** |
| Constrained-ABA-vjp | 6,344 | 2,375 | 458 | 327 | 294 | **152** |
| Constrained-ABA-deriv | 10,183 | 4,418 | 976 | 860 | 951 | **604** |
| Constrained-deriv-direct | 8,002 | 4,353 | 911 | 823 | 989 | **639** |
| Impulse | 1,995 | 927 | 174 | 126 | 110 | **62.8** |
| Delassus | 1,033 | 547 | 138 | 102 | 81.2 | **45.4** |
| Impulse-deriv-direct | 4,863 | 3,055 | 732 | 622 | 610 | **393** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 2,539 | 1,257 | 186 | 156 | 138 | **65.7** |
| RNEA-contacts-jvp | 6,243 | 2,891 | 434 | 377 | 333 | **168** |
| RNEA-contacts-vjp | 6,456 | 2,957 | 452 | 390 | 335 | **174** |
| RNEA-contacts-deriv | 14,746 | 12,733 | 4,245 | 4,347 | 1,641 | **768** |
| ABA-contacts | 6,837 | 3,163 | 455 | 402 | 333 | **248** |
| ABA-contacts-jvp | 13,238 | 5,940 | 858 | 760 | 695 | **397** |
| ABA-contacts-vjp | 13,644 | 6,178 | 914 | 796 | 715 | **417** |
| Jc | 1,684 | 898 | 294 | 243 | 81.9 | **37.8** |
| JcT | 1,333 | 690 | 106 | 86.8 | 70.9 | **35.1** |
| JcT-jvp | 2,616 | 1,259 | 194 | 159 | 132 | **68.4** |
| JcT-vjp | 2,761 | 1,329 | 203 | 170 | 135 | **73.9** |
| Contact-acc | 1,659 | 844 | 133 | 106 | 92.5 | **48.5** |
| Contact-acc-jvp | 3,604 | 1,770 | 271 | 233 | 200 | **112** |
| Contact-acc-vjp | 4,025 | 1,950 | 307 | 257 | 208 | **113** |
| Constrained-ABA | 11,612 | 5,221 | 763 | 664 | 580 | **350** |
| Constrained-ABA-direct | 9,662 | 15,587 | 4,422 | 4,166 | 1,574 | **1,112** |
| Constrained-ABA-warm | 7,148 | 3,390 | 496 | 438 | 402 | **276** |
| Constrained-ABA-jvp | 26,562 | 11,694 | 1,715 | 1,485 | 1,350 | **768** |
| Constrained-ABA-vjp | 27,482 | 11,800 | 1,754 | 1,500 | 1,364 | **782** |
| Constrained-ABA-deriv | 64,695 | 89,223 | 32,211 | 28,548 | 17,773 | **10,960** |
| Constrained-deriv-direct | 55,684 | 95,947 | 34,397 | 30,385 | 18,766 | **11,721** |
| Impulse | 8,792 | 4,113 | 603 | 529 | 478 | **325** |
| Delassus | 5,798 | 12,066 | 3,878 | 3,615 | 1,050 | **709** |
| Impulse-deriv-direct | 32,549 | 76,613 | 27,025 | 23,053 | 11,123 | **7,128** |

</details>
<!-- bench:end family-contacts -->

<!-- bench:begin family-contacts-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CPU | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1.02x (1.02-1.03) | 1.02x (1.02-1.03) | 1.17x (1.13-1.31) | 1.18x (1.16-1.30) | 3.43x (3.38-3.64) | 4.15x (3.70-4.89) |
| RNEA-contacts-jvp | 1.01x (1.00-1.01) | 1.02x (1.01-1.02) | 1.07x (1.05-1.12) | 1.08x (1.07-1.16) | 2.00x (1.98-2.08) | 2.23x (2.06-2.62) |
| RNEA-contacts-vjp | 1.01x (1.01-1.01) | 1.01x (1.01-1.02) | 1.06x (1.04-1.18) | 1.08x (1.07-1.19) | 2.01x (1.98-2.10) | 2.22x (2.06-2.51) |
| RNEA-contacts-deriv | 1.01x (1.00-1.01) | 1.01x (1.00-1.01) | 1.04x (0.98-1.06) | 1.06x (1.03-1.09) | 1.79x (1.49-2.61) | 1.92x (1.64-2.74) |
| ABA-contacts | 1.01x (1.00-1.01) | 1.01x (1.01-1.01) | 1.07x (1.06-1.08) | 1.07x (1.05-1.16) | 2.03x (1.98-2.06) | 1.75x (1.71-1.80) |
| ABA-contacts-jvp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.04x (1.03-1.11) | 1.04x (1.03-1.11) | 1.48x (1.47-1.51) | 1.50x (1.44-1.57) |
| ABA-contacts-vjp | 1.01x (1.00-1.01) | 1.01x (1.00-1.02) | 1.03x (1.02-1.09) | 1.04x (1.04-1.13) | 1.48x (1.46-1.50) | 1.49x (1.43-1.57) |
| Jc | 1.03x (1.01-1.05) | 1.03x (1.03-1.04) | 1.11x (1.08-1.14) | 1.13x (1.08-1.21) | 9.06x (6.02-12.21) | 11.95x (8.84-13.59) |
| JcT | 1.04x (1.03-1.07) | 1.04x (1.04-1.05) | 1.25x (1.15-1.36) | 1.29x (1.24-1.43) | 5.52x (5.39-5.82) | 6.69x (6.03-8.71) |
| JcT-jvp | 1.02x (1.02-1.03) | 1.02x (1.02-1.05) | 1.12x (1.11-1.25) | 1.16x (1.12-1.37) | 3.39x (3.29-3.65) | 3.75x (3.60-4.71) |
| JcT-vjp | 1.02x (1.01-1.04) | 1.02x (1.02-1.04) | 1.11x (1.08-1.24) | 1.15x (1.13-1.31) | 3.37x (3.30-3.72) | 3.77x (3.42-4.72) |
| Contact-acc | 1.03x (1.02-1.05) | 1.04x (1.03-1.04) | 1.17x (1.11-1.38) | 1.24x (1.19-1.39) | 4.42x (4.05-4.45) | 5.32x (4.07-5.70) |
| Contact-acc-jvp | 1.02x (1.01-1.02) | 1.02x (1.00-1.02) | 1.08x (1.07-1.20) | 1.11x (1.09-1.19) | 2.58x (2.41-2.59) | 2.84x (2.32-3.38) |
| Contact-acc-vjp | 1.01x (1.01-1.02) | 1.02x (1.02-1.04) | 1.07x (1.06-1.17) | 1.11x (1.08-1.23) | 2.56x (2.54-2.73) | 2.78x (2.57-3.25) |
| Constrained-ABA | 1.01x (1.01-1.01) | 1.01x (1.00-1.01) | 1.04x (1.03-1.07) | 1.05x (1.04-1.09) | 1.56x (1.49-1.60) | 1.53x (1.42-1.55) |
| Constrained-ABA-direct | 1.01x (1.00-1.02) | 1.01x (1.01-1.01) | 1.05x (1.03-1.11) | 1.05x (1.03-1.10) | 1.33x (1.18-1.43) | 1.26x (1.13-1.38) |
| Constrained-ABA-warm | 1.01x (1.00-1.02) | 1.01x (1.01-1.01) | 1.06x (1.04-1.11) | 1.06x (1.06-1.11) | 1.75x (1.71-1.77) | 1.59x (1.53-1.60) |
| Constrained-ABA-jvp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) | 1.02x (1.01-1.05) | 1.02x (1.01-1.06) | 1.26x (1.24-1.26) | 1.27x (1.23-1.30) |
| Constrained-ABA-vjp | 1.00x (1.00-1.01) | 1.00x (0.99-1.01) | 1.02x (1.01-1.06) | 1.02x (1.02-1.07) | 1.26x (1.24-1.27) | 1.26x (1.23-1.29) |
| Constrained-ABA-deriv | 1.00x (1.00-1.01) | 1.00x (1.00-1.01) | 1.01x (1.00-1.02) | 1.00x (0.98-1.02) | 1.19x (1.15-1.19) | 1.17x (1.11-1.18) |
| Constrained-deriv-direct | 1.00x (0.99-1.01) | 1.00x (1.00-1.01) | 1.02x (1.00-1.04) | 1.01x (1.00-1.05) | 1.17x (1.14-1.18) | 1.15x (1.11-1.17) |
| Impulse | 1.01x (1.01-1.02) | 1.01x (1.00-1.01) | 1.05x (1.03-1.11) | 1.06x (1.04-1.10) | 1.69x (1.59-1.70) | 1.61x (1.46-1.67) |
| Delassus | 1.01x (1.01-1.02) | 1.02x (1.01-1.03) | 1.11x (1.02-1.14) | 1.13x (1.04-1.16) | 2.20x (1.43-2.31) | 2.16x (1.34-2.18) |
| Impulse-deriv-direct | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) | 1.02x (1.00-1.06) | 1.00x (1.00-1.06) | 1.25x (1.24-1.29) | 1.22x (1.16-1.29) |
<!-- bench:end family-contacts-end-to-end -->
