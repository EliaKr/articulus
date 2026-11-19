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

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 465 | - | - | 200 | 44.6 | 34.3 | 23.3 | **7.85** |
| RNEA-contacts-jvp | 1,183 | - | - | 481 | 101 | 79.4 | 54.3 | **18.6** |
| RNEA-contacts-vjp | 1,183 | - | - | 472 | 115 | 86.7 | 55.9 | **20.3** |
| RNEA-contacts-deriv | 2,540 | - | - | 950 | 179 | 133 | 243 | **113** |
| ABA-contacts | 1,105 | - | - | 491 | 106 | 74.1 | 58.3 | **41.4** |
| ABA-contacts-jvp | 2,308 | - | - | 957 | 195 | 145 | 119 | **55.9** |
| ABA-contacts-vjp | 2,332 | - | - | 950 | 204 | 148 | 123 | **58.0** |
| Jc | 338 | - | - | 137 | 48.0 | 31.3 | 16.5 | **5.25** |
| JcT | 225 | - | - | 115 | 27.5 | 19.8 | 12.6 | **4.13** |
| JcT-jvp | 480 | - | - | 204 | 46.8 | 34.0 | 22.8 | **8.02** |
| JcT-vjp | 504 | - | - | 217 | 50.1 | 34.6 | 22.5 | **8.28** |
| Contact-acc | 314 | - | - | 138 | 36.5 | 24.9 | 15.3 | **5.59** |
| Contact-acc-jvp | 700 | - | - | 308 | 72.4 | 50.6 | 31.9 | **11.1** |
| Contact-acc-vjp | 756 | - | - | 313 | 88.1 | 56.6 | 35.1 | **13.5** |
| Constrained-ABA | 2,011 | 272 | 191 | 782 | 187 | 117 | 100 | **57.1** |
| Constrained-ABA-direct | 1,428 | - | - | 879 | 224 | 161 | 127 | **80.4** |
| Constrained-ABA-warm | 1,222 | - | - | 548 | 124 | 82.7 | 72.7 | **50.6** |
| Constrained-ABA-jvp | 4,882 | - | - | 1,821 | 383 | 281 | 227 | **106** |
| Constrained-ABA-vjp | 4,949 | - | - | 1,826 | 378 | 276 | 231 | **111** |
| Constrained-ABA-deriv | 8,224 | 1,090 | 917 | 2,910 | 625 | 463 | 654 | **399** |
| Constrained-deriv-direct | 6,612 | - | - | 2,817 | 601 | 460 | 681 | **423** |
| Impulse | 1,532 | - | - | 645 | 139 | 94.1 | 77.8 | **45.0** |
| Delassus | 837 | - | - | 391 | 110 | 83.5 | 62.6 | **33.0** |
| Impulse-deriv-direct | 4,064 | - | - | 1,904 | 499 | 357 | 427 | **254** |

</details>

<details markdown="1"><summary>A1 / neutral</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 792 | - | - | 344 | 64.6 | 48.9 | 40.6 | **14.9** |
| RNEA-contacts-jvp | 2,016 | - | - | 830 | 154 | 112 | 94.6 | **36.5** |
| RNEA-contacts-vjp | 2,054 | - | - | 823 | 160 | 112 | 98.4 | **38.3** |
| RNEA-contacts-deriv | 3,903 | - | - | 1,609 | 263 | 216 | 342 | **160** |
| ABA-contacts | 1,814 | - | - | 832 | 149 | 110 | 97.3 | **69.0** |
| ABA-contacts-jvp | 3,837 | - | - | 1,632 | 281 | 215 | 202 | **99.5** |
| ABA-contacts-vjp | 3,926 | - | - | 1,658 | 288 | 218 | 211 | **104** |
| Jc | 764 | - | - | 288 | 79.6 | 71.2 | 33.3 | **12.9** |
| JcT | 436 | - | - | 201 | 36.6 | 30.6 | 22.2 | **8.57** |
| JcT-jvp | 932 | - | - | 395 | 71.1 | 55.1 | 42.4 | **16.7** |
| JcT-vjp | 960 | - | - | 410 | 74.1 | 56.7 | 42.6 | **16.2** |
| Contact-acc | 573 | - | - | 243 | 45.7 | 35.5 | 28.0 | **11.0** |
| Contact-acc-jvp | 1,260 | - | - | 529 | 97.4 | 75.1 | 58.5 | **23.5** |
| Contact-acc-vjp | 1,394 | - | - | 562 | 111 | 78.4 | 63.7 | **25.5** |
| Constrained-ABA | 3,055 | 407 | 305 | 1,248 | 230 | 173 | 165 | **95.7** |
| Constrained-ABA-direct | 2,799 | - | - | 1,949 | 409 | 335 | 302 | **200** |
| Constrained-ABA-warm | 2,262 | - | - | 978 | 176 | 131 | 131 | **87.9** |
| Constrained-ABA-jvp | 7,467 | - | - | 2,974 | 510 | 397 | 374 | **185** |
| Constrained-ABA-vjp | 7,706 | - | - | 3,036 | 504 | 403 | 382 | **191** |
| Constrained-ABA-deriv | 13,109 | 1,725 | 1,513 | 6,670 | 1,582 | 1,467 | 1,392 | **853** |
| Constrained-deriv-direct | 11,076 | - | - | 7,102 | 1,664 | 1,527 | 1,527 | **957** |
| Impulse | 2,243 | - | - | 1,102 | 194 | 151 | 141 | **85.5** |
| Delassus | 1,653 | - | - | 1,238 | 258 | 214 | 205 | **121** |
| Impulse-deriv-direct | 7,076 | - | - | 5,204 | 1,357 | 1,262 | 1,040 | **644** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 1,384 | - | - | 627 | 101 | 82.6 | 75.0 | **33.5** |
| RNEA-contacts-jvp | 3,463 | - | - | 1,475 | 236 | 194 | 182 | **83.6** |
| RNEA-contacts-vjp | 3,594 | - | - | 1,496 | 243 | 198 | 184 | **87.4** |
| RNEA-contacts-deriv | 7,567 | - | - | 3,786 | 582 | 608 | 789 | **392** |
| ABA-contacts | 3,449 | - | - | 1,569 | 242 | 204 | 177 | **132** |
| ABA-contacts-jvp | 7,015 | - | - | 2,983 | 455 | 385 | 373 | **203** |
| ABA-contacts-vjp | 7,195 | - | - | 3,066 | 466 | 400 | 387 | **213** |
| Jc | 1,214 | - | - | 631 | 191 | 173 | 58.8 | **24.3** |
| JcT | 696 | - | - | 355 | 58.0 | 48.0 | 39.2 | **18.4** |
| JcT-jvp | 1,454 | - | - | 647 | 106 | 83.1 | 74.1 | **35.4** |
| JcT-vjp | 1,517 | - | - | 686 | 112 | 88.6 | 74.8 | **37.1** |
| Contact-acc | 925 | - | - | 428 | 68.2 | 59.0 | 50.8 | **24.8** |
| Contact-acc-jvp | 2,038 | - | - | 931 | 145 | 122 | 111 | **55.4** |
| Contact-acc-vjp | 2,281 | - | - | 997 | 166 | 135 | 116 | **57.1** |
| Constrained-ABA | 6,022 | 781 | 550 | 2,462 | 397 | 328 | 320 | **186** |
| Constrained-ABA-direct | 4,766 | - | - | 3,949 | 830 | 735 | 655 | **469** |
| Constrained-ABA-warm | 3,729 | - | - | 1,671 | 267 | 223 | 219 | **150** |
| Constrained-ABA-jvp | 14,303 | - | - | 5,715 | 882 | 736 | 743 | **398** |
| Constrained-ABA-vjp | 14,728 | - | - | 5,853 | 889 | 743 | 760 | **409** |
| Constrained-ABA-deriv | 28,116 | 3,763 | **3,269** | 17,175 | 3,698 | 3,752 | 5,003 | 3,783 |
| Constrained-deriv-direct | 23,653 | - | - | 17,725 | **3,889** | 3,898 | 5,342 | 4,068 |
| Impulse | 4,587 | - | - | 2,053 | 316 | 269 | 259 | **158** |
| Delassus | 2,840 | - | - | 2,353 | 553 | 540 | 415 | **276** |
| Impulse-deriv-direct | 14,220 | - | - | 12,490 | 3,212 | 3,270 | 3,349 | **2,642** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 806 | - | - | 344 | 65.2 | 49.7 | 40.4 | **14.9** |
| RNEA-contacts-jvp | 2,043 | - | - | 829 | 156 | 114 | 94.5 | **36.5** |
| RNEA-contacts-vjp | 2,054 | - | - | 827 | 165 | 113 | 98.3 | **38.1** |
| RNEA-contacts-deriv | 3,915 | - | - | 1,596 | 263 | 216 | 339 | **161** |
| ABA-contacts | 1,828 | - | - | 828 | 151 | 111 | 97.3 | **68.9** |
| ABA-contacts-jvp | 3,882 | - | - | 1,640 | 286 | 216 | 201 | **99.4** |
| ABA-contacts-vjp | 3,952 | - | - | 1,681 | 294 | 220 | 209 | **104** |
| Jc | 778 | - | - | 289 | 79.1 | 72.3 | 33.8 | **13.1** |
| JcT | 440 | - | - | 200 | 37.2 | 31.6 | 22.2 | **8.42** |
| JcT-jvp | 942 | - | - | 396 | 70.4 | 57.1 | 42.2 | **16.7** |
| JcT-vjp | 967 | - | - | 412 | 76.7 | 58.1 | 42.5 | **16.4** |
| Contact-acc | 584 | - | - | 242 | 47.7 | 36.2 | 28.0 | **10.9** |
| Contact-acc-jvp | 1,275 | - | - | 530 | 99.9 | 76.2 | 58.3 | **23.9** |
| Contact-acc-vjp | 1,410 | - | - | 561 | 117 | 81.4 | 63.5 | **25.4** |
| Constrained-ABA | 3,068 | 406 | 306 | 1,261 | 240 | 175 | 166 | **95.7** |
| Constrained-ABA-direct | 2,788 | - | - | 1,955 | 408 | 332 | 302 | **200** |
| Constrained-ABA-warm | 2,280 | - | - | 978 | 181 | 133 | 132 | **88.1** |
| Constrained-ABA-jvp | 7,516 | - | - | 2,973 | 519 | 404 | 372 | **187** |
| Constrained-ABA-vjp | 7,714 | - | - | 3,020 | 514 | 406 | 384 | **191** |
| Constrained-ABA-deriv | 13,154 | 1,726 | 1,513 | 6,637 | 1,572 | 1,469 | 1,393 | **854** |
| Constrained-deriv-direct | 11,020 | - | - | 7,049 | 1,653 | 1,528 | 1,528 | **957** |
| Impulse | 2,657 | - | - | 1,136 | 198 | 156 | 143 | **85.3** |
| Delassus | 1,649 | - | - | 1,232 | 258 | 215 | 205 | **121** |
| Impulse-deriv-direct | 7,113 | - | - | 5,188 | 1,367 | 1,272 | 1,039 | **645** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 794 | - | - | 347 | 66.5 | 49.5 | 40.4 | **14.9** |
| RNEA-contacts-jvp | 2,019 | - | - | 829 | 155 | 114 | 94.5 | **36.5** |
| RNEA-contacts-vjp | 2,063 | - | - | 829 | 164 | 111 | 98.2 | **38.1** |
| RNEA-contacts-deriv | 3,889 | - | - | 1,606 | 263 | 216 | 340 | **161** |
| ABA-contacts | 1,843 | - | - | 848 | 151 | 110 | 97.2 | **68.8** |
| ABA-contacts-jvp | 3,866 | - | - | 1,665 | 282 | 214 | 201 | **99.4** |
| ABA-contacts-vjp | 3,972 | - | - | 1,691 | 288 | 218 | 210 | **104** |
| Jc | 774 | - | - | 290 | 78.9 | 70.8 | 33.8 | **13.1** |
| JcT | 432 | - | - | 200 | 37.7 | 31.5 | 22.2 | **8.42** |
| JcT-jvp | 946 | - | - | 394 | 72.1 | 56.9 | 42.2 | **16.7** |
| JcT-vjp | 973 | - | - | 412 | 76.4 | 58.0 | 42.4 | **16.3** |
| Contact-acc | 573 | - | - | 244 | 47.8 | 36.4 | 28.0 | **10.9** |
| Contact-acc-jvp | 1,257 | - | - | 532 | 102 | 76.0 | 58.3 | **23.9** |
| Contact-acc-vjp | 1,417 | - | - | 563 | 120 | 80.1 | 63.5 | **25.4** |
| Constrained-ABA | 3,089 | 404 | 306 | 1,257 | 238 | 174 | 166 | **95.7** |
| Constrained-ABA-direct | 2,760 | - | - | 1,970 | 408 | 334 | 302 | **199** |
| Constrained-ABA-warm | 2,304 | - | - | 993 | 180 | 132 | 132 | **88.0** |
| Constrained-ABA-jvp | 7,544 | - | - | 3,005 | 518 | 401 | 374 | **186** |
| Constrained-ABA-vjp | 7,721 | - | - | 3,049 | 517 | 405 | 383 | **191** |
| Constrained-ABA-deriv | 13,219 | 1,722 | 1,513 | 6,650 | 1,571 | 1,461 | 1,392 | **854** |
| Constrained-deriv-direct | 11,021 | - | - | 7,066 | 1,658 | 1,516 | 1,528 | **957** |
| Impulse | 2,671 | - | - | 1,114 | 194 | 151 | 142 | **85.4** |
| Delassus | 1,642 | - | - | 1,234 | 256 | 216 | 205 | **121** |
| Impulse-deriv-direct | 7,045 | - | - | 5,160 | 1,371 | 1,280 | 1,038 | **644** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 815 | - | - | 346 | 66.6 | 50.0 | 40.5 | **14.9** |
| RNEA-contacts-jvp | 2,046 | - | - | 829 | 154 | 114 | 94.5 | **36.5** |
| RNEA-contacts-vjp | 2,078 | - | - | 827 | 162 | 113 | 98.3 | **38.1** |
| RNEA-contacts-deriv | 3,936 | - | - | 1,607 | 264 | 215 | 340 | **161** |
| ABA-contacts | 1,803 | - | - | 830 | 152 | 110 | 96.8 | **68.8** |
| ABA-contacts-jvp | 3,873 | - | - | 1,641 | 286 | 214 | 202 | **99.4** |
| ABA-contacts-vjp | 3,941 | - | - | 1,670 | 290 | 221 | 210 | **104** |
| Jc | 787 | - | - | 289 | 80.0 | 72.0 | 33.7 | **13.1** |
| JcT | 443 | - | - | 200 | 38.2 | 31.7 | 22.2 | **8.43** |
| JcT-jvp | 954 | - | - | 393 | 72.8 | 56.4 | 42.2 | **16.7** |
| JcT-vjp | 979 | - | - | 411 | 76.7 | 57.5 | 42.5 | **16.4** |
| Contact-acc | 586 | - | - | 243 | 47.3 | 36.1 | 28.0 | **10.9** |
| Contact-acc-jvp | 1,270 | - | - | 531 | 100 | 75.4 | 58.3 | **23.9** |
| Contact-acc-vjp | 1,418 | - | - | 566 | 117 | 79.3 | 63.6 | **25.4** |
| Constrained-ABA | 3,114 | 403 | 306 | 1,258 | 241 | 175 | 166 | **96.0** |
| Constrained-ABA-direct | 2,789 | - | - | 1,955 | 406 | 335 | 302 | **199** |
| Constrained-ABA-warm | 2,267 | - | - | 983 | 179 | 132 | 132 | **87.9** |
| Constrained-ABA-jvp | 7,483 | - | - | 2,970 | 517 | 400 | 374 | **186** |
| Constrained-ABA-vjp | 7,849 | - | - | 3,025 | 520 | 401 | 383 | **191** |
| Constrained-ABA-deriv | 13,240 | 1,721 | 1,515 | 6,658 | 1,577 | 1,460 | 1,393 | **854** |
| Constrained-deriv-direct | 11,119 | - | - | 7,066 | 1,656 | 1,529 | 1,526 | **957** |
| Impulse | 2,728 | - | - | 1,142 | 201 | 157 | 142 | **85.2** |
| Delassus | 1,674 | - | - | 1,234 | 259 | 216 | 205 | **121** |
| Impulse-deriv-direct | 7,140 | - | - | 5,186 | 1,356 | 1,276 | 1,040 | **645** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 579 | - | - | 242 | 50.5 | 39.1 | 29.9 | **10.3** |
| RNEA-contacts-jvp | 1,461 | - | - | 589 | 114 | 84.6 | 69.8 | **25.1** |
| RNEA-contacts-vjp | 1,471 | - | - | 584 | 125 | 87.3 | 71.9 | **27.0** |
| RNEA-contacts-deriv | 3,210 | - | - | 1,255 | 214 | 171 | 321 | **147** |
| ABA-contacts | 1,344 | - | - | 612 | 115 | 86.7 | 73.1 | **52.1** |
| ABA-contacts-jvp | 2,845 | - | - | 1,193 | 215 | 162 | 151 | **72.4** |
| ABA-contacts-vjp | 2,879 | - | - | 1,203 | 223 | 166 | 156 | **75.1** |
| Jc | 377 | - | - | 148 | 44.3 | 32.7 | 19.0 | **6.40** |
| JcT | 278 | - | - | 131 | 28.1 | 22.3 | 15.8 | **5.19** |
| JcT-jvp | 592 | - | - | 241 | 50.1 | 37.1 | 28.8 | **10.8** |
| JcT-vjp | 619 | - | - | 258 | 53.7 | 38.5 | 28.8 | **11.1** |
| Contact-acc | 387 | - | - | 163 | 34.0 | 26.0 | 20.1 | **7.45** |
| Contact-acc-jvp | 867 | - | - | 373 | 71.7 | 54.8 | 41.6 | **15.5** |
| Contact-acc-vjp | 934 | - | - | 384 | 88.9 | 58.3 | 45.1 | **17.8** |
| Constrained-ABA | 2,459 | 332 | 231 | 980 | 194 | 140 | 127 | **73.0** |
| Constrained-ABA-direct | 1,807 | - | - | 1,109 | 240 | 181 | 175 | **113** |
| Constrained-ABA-warm | 1,490 | - | - | 665 | 132 | 94.8 | 90.7 | **62.7** |
| Constrained-ABA-jvp | 5,990 | - | - | 2,253 | 417 | 312 | 290 | **141** |
| Constrained-ABA-vjp | 6,015 | - | - | 2,289 | 409 | 309 | 295 | **146** |
| Constrained-ABA-deriv | 10,135 | 1,333 | 1,125 | 4,062 | 794 | 652 | 972 | **617** |
| Constrained-deriv-direct | 8,163 | - | - | 3,962 | 770 | **643** | 1,020 | 657 |
| Impulse | 1,854 | - | - | 879 | 169 | 120 | 110 | **62.7** |
| Delassus | 1,066 | - | - | 491 | 123 | 94.6 | 88.3 | **49.5** |
| Impulse-deriv-direct | 5,011 | - | - | 2,626 | 592 | 464 | 630 | **405** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | CPU 8T | CPU 16T | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNEA-contacts | 2,537 | - | - | 1,214 | 179 | 153 | 137 | **62.2** |
| RNEA-contacts-jvp | 6,299 | - | - | 2,822 | 410 | 361 | 323 | **156** |
| RNEA-contacts-vjp | 6,541 | - | - | 2,942 | 422 | 366 | 336 | **164** |
| RNEA-contacts-deriv | 15,121 | - | - | 9,733 | 1,927 | 2,089 | 1,731 | **801** |
| ABA-contacts | 6,450 | - | - | 3,101 | 448 | 401 | 335 | **248** |
| ABA-contacts-jvp | 12,868 | - | - | 5,792 | 821 | 736 | 693 | **383** |
| ABA-contacts-vjp | 13,237 | - | - | 6,070 | 852 | 766 | 721 | **407** |
| Jc | 1,618 | - | - | 885 | 266 | 244 | 83.4 | **36.2** |
| JcT | 1,274 | - | - | 669 | 100 | 84.3 | 69.7 | **33.1** |
| JcT-jvp | 2,600 | - | - | 1,201 | 179 | 148 | 130 | **62.7** |
| JcT-vjp | 2,744 | - | - | 1,279 | 191 | 158 | 134 | **69.0** |
| Contact-acc | 1,631 | - | - | 828 | 122 | 105 | 90.2 | **44.9** |
| Contact-acc-jvp | 3,606 | - | - | 1,758 | 248 | 221 | 190 | **102** |
| Contact-acc-vjp | 4,059 | - | - | 1,934 | 284 | 241 | 208 | **105** |
| Constrained-ABA | 10,672 | 1,421 | 1,028 | 4,816 | 711 | 617 | 589 | **349** |
| Constrained-ABA-direct | 9,479 | - | - | 8,620 | 2,341 | 2,366 | 1,634 | **1,124** |
| Constrained-ABA-warm | 6,754 | - | - | 3,251 | 480 | 425 | 405 | **275** |
| Constrained-ABA-jvp | 25,111 | - | - | 10,875 | 1,557 | 1,377 | 1,346 | **741** |
| Constrained-ABA-vjp | 25,988 | - | - | 11,151 | 1,587 | 1,392 | 1,393 | **762** |
| Constrained-ABA-deriv | 62,593 | 8,693 | **7,628** | 52,655 | 10,824 | 10,823 | 17,894 | 10,880 |
| Constrained-deriv-direct | 54,408 | - | - | 54,062 | **11,433** | 11,448 | 18,923 | 11,655 |
| Impulse | 8,034 | - | - | 3,923 | 570 | 505 | 485 | **326** |
| Delassus | 5,711 | - | - | 5,243 | 1,791 | 1,866 | 1,105 | **706** |
| Impulse-deriv-direct | 31,595 | - | - | 35,758 | 9,537 | 9,642 | 11,260 | **7,082** |

</details>
<!-- bench:end family-contacts -->

<!-- bench:begin family-contacts-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| RNEA-contacts | 3.47x (3.39-3.64) | 4.55x (3.84-5.32) |
| RNEA-contacts-jvp | 2.05x (2.01-2.13) | 2.45x (2.14-2.79) |
| RNEA-contacts-vjp | 2.02x (1.97-2.09) | 2.39x (2.08-2.70) |
| RNEA-contacts-deriv | 1.78x (1.49-2.53) | 1.90x (1.64-2.66) |
| ABA-contacts | 2.03x (1.97-2.06) | 1.76x (1.72-1.81) |
| ABA-contacts-jvp | 1.50x (1.47-1.51) | 1.53x (1.46-1.60) |
| ABA-contacts-vjp | 1.48x (1.46-1.50) | 1.51x (1.44-1.59) |
| Jc | 8.85x (6.18-11.98) | 12.01x (9.87-14.12) |
| JcT | 5.59x (5.46-5.86) | 7.24x (6.20-9.32) |
| JcT-jvp | 3.43x (3.35-3.66) | 4.16x (3.71-5.29) |
| JcT-vjp | 3.40x (3.34-3.71) | 4.23x (3.57-5.14) |
| Contact-acc | 4.54x (4.13-4.56) | 5.82x (4.30-6.37) |
| Contact-acc-jvp | 2.70x (2.49-2.71) | 3.20x (2.46-3.73) |
| Contact-acc-vjp | 2.58x (2.56-2.73) | 3.07x (2.68-3.50) |
| Constrained-ABA | 1.57x (1.48-1.61) | 1.53x (1.43-1.55) |
| Constrained-ABA-direct | 1.33x (1.17-1.42) | 1.27x (1.13-1.37) |
| Constrained-ABA-warm | 1.75x (1.70-1.78) | 1.59x (1.54-1.60) |
| Constrained-ABA-jvp | 1.27x (1.24-1.27) | 1.28x (1.24-1.32) |
| Constrained-ABA-vjp | 1.26x (1.23-1.26) | 1.27x (1.23-1.31) |
| Constrained-ABA-deriv | 1.19x (1.15-1.19) | 1.17x (1.11-1.18) |
| Constrained-deriv-direct | 1.17x (1.14-1.18) | 1.15x (1.10-1.17) |
| Impulse | 1.70x (1.58-1.71) | 1.61x (1.46-1.67) |
| Delassus | 2.16x (1.40-2.29) | 2.14x (1.34-2.20) |
| Impulse-deriv-direct | 1.25x (1.23-1.28) | 1.22x (1.16-1.28) |
<!-- bench:end family-contacts-end-to-end -->
