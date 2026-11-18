---
hide:
  - toc
---

# Cross-library comparisons

These tables come from the Python scripts in `scripts/benchmarks/` (see "Running the
benchmark executables directly" below for what each one does), not from the C++ runs above,
and they are kept apart from the main tables for four reasons:

- **Timed from Python.** Every cell, Articulus included, crosses a Python binding, so an
  Articulus cell here is slower than the matching C++ cell above by the binding cost
  ("Python overhead" below).
- **Batch-size sweeps.** Bard, frax and GRiD are built for large batches, so the scripts sweep from
  1 to 4096 robots on their own (the main tables are at one operating point).
- **Modes differ by library.** Bard, frax and Articulus are timed compute-only (results stay
  on the device); GRiD's NumPy handle always returns host arrays, so GRiD is compared with Articulus's
  end-to-end time (the compute-only Articulus time is given for context).
- **Their own states.** Every robot at the neutral configuration with random `v`, `a`, `tau`,
  on G1 and Go2 only (Bard and frax do not support the mimic joints of Panda and Talos; GRiD's
  shipped configurations are G1 and Go2). Every run also checks the two libraries' outputs
  against each other (all checks passed), but their checksums are not comparable with the
  main tables'.

Each cell is a single run (`--warmup 50 --iterations 200` for Bard, frax and GRiD, `20 + 100`
for the backward comparison; GRiD's backward pass is timed at 1, 16, 64, 256, 1024 and
4096 robots), in nanoseconds per robot, written `other / Articulus
(other / Articulus)`: above 1x means Articulus is faster. Snapshot: 2026-11-13, the
machine of the main report, Bard 0.4.3, GRiD (`grid-rbd`) 0.7.0, PyTorch 2.14.1, single
Articulus SIMD thread (`--threads 1`) and single PyTorch CPU thread (`--torch-threads 1`).
frax is 0.2.0 with JAX and `jaxlib` 0.12.0.1 (`jax-cuda12-plugin`), with JAX's CPU backend on
one thread (frax's recommended `XLA_FLAGS`).
frax's own paper timed its CPU results with JAX 0.4.30, and its source notes that JAX versions
before 0.4.32 were faster on the CPU, so its CPU cells may be pessimistic for frax.
Regenerate them with `make_tables.py --compare DIR --doc docs/benchmarks/*.md docs/benchmarks/results/*.md
--cross-library-tex docs/implementation/benchmark_cross_library.tex`, where `DIR` holds the
scripts' `--csv` files; the second option also updates the summary in the implementation guide.

## Bard

Bard's PyTorch implementation is compared with Articulus's SIMD batch on the CPU and with
the CUDA batch on the GPU, for a frame Jacobian (`head_link` on G1, `FL_foot` on Go2), RNEA,
ABA and CRBA.

Articulus is faster in every cell but three: from 1024 robots on the CPU, Bard's G1 Jacobian
in double precision is 0.7-0.9x. Bard pays a PyTorch dispatch cost per call that a batch
amortizes, so the CPU gap shrinks from a few hundred times at one robot to 18-78x for the
dynamics algorithms at 4096 robots (0.7-3.8x for the Jacobian). On the GPU, Articulus is
8.8-62x faster at 4096 robots and up to 165x at small batches.

### Go2 (float)

<!-- bench:begin compare-bard-go2-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 130449 / 1066 (122.4x) | 433921 / 7400 (58.6x) | 605356 / 2302 (263.0x) | 1926064 / 26801 (71.9x) | 1746416 / 4415 (395.6x) | 6073987 / 37026 (164.0x) | 771902 / 1901 (406.1x) | 2895894 / 28477 (101.7x) |
| 16 | 9350 / 103 (90.7x) | 27803 / 479 (58.1x) | 50722 / 215 (235.9x) | 127396 / 1823 (69.9x) | 140427 / 493 (285.1x) | 398060 / 2412 (165.0x) | 66393 / 225 (295.4x) | 189253 / 1867 (101.4x) |
| 32 | 4719 / 80.3 (58.8x) | 13890 / 248 (56.1x) | 30288 / 181 (167.6x) | 64521 / 947 (68.1x) | 82251 / 454 (181.4x) | 199846 / 1286 (155.4x) | 39437 / 206 (191.2x) | 95515 / 1084 (88.1x) |
| 64 | 2516 / 66.0 (38.1x) | 6923 / 141 (49.3x) | 19546 / 164 (119.2x) | 32120 / 543 (59.2x) | 51544 / 430 (119.9x) | 99695 / 698 (142.8x) | 25782 / 200 (128.9x) | 47772 / 544 (87.8x) |
| 128 | 1528 / 64.1 (23.8x) | 3489 / 72.7 (48.0x) | 14124 / 161 (87.9x) | 16218 / 280 (57.9x) | 36002 / 413 (87.2x) | 50383 / 350 (144.1x) | 18744 / 190 (98.5x) | 23808 / 277 (86.0x) |
| 256 | 930 / 64.0 (14.5x) | 1749 / 36.3 (48.1x) | 11332 / 148 (76.8x) | 8099 / 141 (57.6x) | 28272 / 416 (68.0x) | 25117 / 177 (142.3x) | 15125 / 186 (81.2x) | 11921 / 140 (85.1x) |
| 1024 | 489 / 93.8 (5.2x) | 438 / 9.0 (49.0x) | 10662 / 148 (72.2x) | 2024 / 35.6 (56.8x) | 26614 / 403 (66.0x) | 6311 / 115 (55.0x) | 13318 / 237 (56.1x) | 2995 / 35.1 (85.2x) |
| 2048 | 410 / 97.9 (4.2x) | 220 / 4.6 (48.2x) | 11133 / 145 (76.6x) | 1004 / 17.6 (56.9x) | 27466 / 409 (67.2x) | 3163 / 84.5 (37.4x) | 15887 / 241 (65.9x) | 1497 / 15.8 (95.0x) |
| 4096 | 366 / 95.9 (3.8x) | 110 / 2.3 (48.6x) | 11402 / 146 (78.0x) | 512 / 11.9 (43.1x) | 28511 / 411 (69.3x) | 1556 / 65.3 (23.9x) | 16690 / 241 (69.2x) | 748 / 12.4 (60.1x) |
<!-- bench:end compare-bard-go2-float -->

### Go2 (double)

<!-- bench:begin compare-bard-go2-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 140456 / 944 (148.7x) | 467781 / 16378 (28.6x) | 640375 / 2227 (287.6x) | 2022641 / 77984 (25.9x) | 1811087 / 4578 (395.6x) | 6391628 / 144164 (44.3x) | 780789 / 1892 (412.7x) | 3049316 / 69494 (43.9x) |
| 16 | 9806 / 127 (77.0x) | 29001 / 1044 (27.8x) | 53695 / 359 (149.7x) | 130891 / 4984 (26.3x) | 152908 / 940 (162.6x) | 410519 / 8931 (46.0x) | 69861 / 357 (195.7x) | 193091 / 4343 (44.5x) |
| 32 | 5086 / 113 (45.2x) | 14397 / 535 (26.9x) | 31614 / 317 (99.7x) | 65902 / 2616 (25.2x) | 88741 / 833 (106.5x) | 205543 / 4467 (46.0x) | 42098 / 344 (122.4x) | 96803 / 2324 (41.6x) |
| 64 | 2780 / 107 (25.9x) | 7291 / 272 (26.8x) | 20520 / 310 (66.3x) | 32996 / 1315 (25.1x) | 56368 / 845 (66.7x) | 103315 / 2159 (47.9x) | 27878 / 349 (79.9x) | 48277 / 1053 (45.8x) |
| 128 | 1580 / 117 (13.6x) | 3648 / 122 (29.9x) | 14768 / 299 (49.5x) | 16451 / 591 (27.8x) | 39438 / 807 (48.9x) | 51964 / 1002 (51.8x) | 20448 / 356 (57.5x) | 24255 / 532 (45.5x) |
| 256 | 980 / 124 (7.9x) | 1826 / 61.3 (29.8x) | 12065 / 296 (40.8x) | 8271 / 298 (27.7x) | 31679 / 804 (39.4x) | 25961 / 503 (51.6x) | 16641 / 447 (37.3x) | 12139 / 267 (45.4x) |
| 1024 | 520 / 166 (3.1x) | 461 / 15.1 (30.5x) | 12866 / 294 (43.8x) | 2063 / 74.0 (27.9x) | 31712 / 815 (38.9x) | 6527 / 208 (31.4x) | 18198 / 352 (51.8x) | 3039 / 66.4 (45.8x) |
| 2048 | 429 / 164 (2.6x) | 228 / 7.8 (29.2x) | 13238 / 294 (45.0x) | 1037 / 45.3 (22.9x) | 32328 / 797 (40.6x) | 3249 / 125 (26.1x) | 18807 / 530 (35.5x) | 1512 / 41.8 (36.1x) |
| 4096 | 382 / 170 (2.2x) | 114 / 6.4 (17.7x) | 13753 / 296 (46.5x) | 523 / 32.6 (16.0x) | 33571 / 799 (42.0x) | 1639 / 88.3 (18.6x) | 19476 / 519 (37.5x) | 1160 / 32.5 (35.7x) |
<!-- bench:end compare-bard-go2-double -->

### G1 (float)

<!-- bench:begin compare-bard-g1-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51580 / 918 (56.2x) | 159307 / 6404 (24.9x) | 919069 / 3419 (268.8x) | 2927740 / 54649 (53.6x) | 2766925 / 7606 (363.8x) | 9965624 / 77170 (129.1x) | 1832338 / 3141 (583.4x) | 7029285 / 70877 (99.2x) |
| 16 | 3636 / 102 (35.5x) | 11179 / 401 (27.8x) | 76719 / 352 (218.3x) | 190773 / 3796 (50.3x) | 225730 / 867 (260.4x) | 650492 / 5095 (127.7x) | 149821 / 490 (306.0x) | 458340 / 4581 (100.1x) |
| 32 | 1827 / 79.9 (22.9x) | 5093 / 206 (24.7x) | 46193 / 311 (148.7x) | 95953 / 2061 (46.6x) | 129796 / 799 (162.4x) | 327973 / 2583 (127.0x) | 85960 / 484 (177.7x) | 230127 / 2358 (97.6x) |
| 64 | 969 / 73.8 (13.1x) | 2595 / 103 (25.1x) | 29613 / 294 (100.6x) | 48033 / 1040 (46.2x) | 81458 / 792 (102.8x) | 163350 / 1271 (128.5x) | 53873 / 479 (112.4x) | 115364 / 1047 (110.1x) |
| 128 | 560 / 74.2 (7.5x) | 1276 / 46.2 (27.6x) | 21523 / 301 (71.6x) | 24183 / 458 (52.8x) | 56906 / 795 (71.6x) | 82317 / 556 (147.9x) | 36843 / 537 (68.6x) | 57666 / 531 (108.7x) |
| 256 | 349 / 76.4 (4.6x) | 637 / 23.3 (27.3x) | 19603 / 283 (69.3x) | 12182 / 235 (51.8x) | 44121 / 778 (56.7x) | 41180 / 277 (148.8x) | 28001 / 582 (48.1x) | 28851 / 266 (108.3x) |
| 1024 | 184 / 128 (1.4x) | 160 / 5.7 (28.0x) | 17614 / 280 (62.9x) | 3047 / 58.8 (51.8x) | 41479 / 765 (54.2x) | 10335 / 226 (45.8x) | 25580 / 723 (35.4x) | 7266 / 72.0 (100.9x) |
| 2048 | 153 / 126 (1.2x) | 80.3 / 2.9 (27.3x) | 17709 / 281 (62.9x) | 1541 / 39.8 (38.8x) | 41621 / 774 (53.8x) | 5145 / 152 (33.8x) | 27049 / 715 (37.8x) | 3623 / 45.2 (80.1x) |
| 4096 | 139 / 124 (1.1x) | 39.9 / 1.8 (22.7x) | 17464 / 285 (61.2x) | 772 / 26.3 (29.3x) | 44055 / 777 (56.7x) | 2538 / 124 (20.5x) | 29631 / 793 (37.3x) | 1809 / 29.3 (61.7x) |
<!-- bench:end compare-bard-g1-float -->

### G1 (double)

<!-- bench:begin compare-bard-g1-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56616 / 855 (66.2x) | 170597 / 9643 (17.7x) | 976860 / 3380 (289.0x) | 3071384 / 143065 (21.5x) | 2969484 / 7794 (381.0x) | 10526471 / 268831 (39.2x) | 1906661 / 3141 (606.9x) | 7371054 / 154007 (47.9x) |
| 16 | 3825 / 126 (30.4x) | 10929 / 607 (18.0x) | 81423 / 635 (128.2x) | 195541 / 8206 (23.8x) | 245022 / 1674 (146.4x) | 669919 / 14943 (44.8x) | 156828 / 887 (176.7x) | 467044 / 8665 (53.9x) |
| 32 | 1988 / 128 (15.5x) | 5366 / 280 (19.1x) | 48142 / 584 (82.4x) | 98431 / 4439 (22.2x) | 142217 / 1586 (89.7x) | 336410 / 7493 (44.9x) | 90740 / 995 (91.2x) | 233772 / 4731 (49.4x) |
| 64 | 1080 / 126 (8.5x) | 2630 / 140 (18.8x) | 31247 / 565 (55.3x) | 49313 / 2215 (22.3x) | 90110 / 1563 (57.6x) | 168248 / 3740 (45.0x) | 57106 / 1076 (53.1x) | 117023 / 2377 (49.2x) |
| 128 | 613 / 146 (4.2x) | 1321 / 71.8 (18.4x) | 27123 / 558 (48.6x) | 24706 / 1117 (22.1x) | 62035 / 1539 (40.3x) | 84453 / 1840 (45.9x) | 39316 / 1143 (34.4x) | 58262 / 1195 (48.7x) |
| 256 | 389 / 200 (2.0x) | 659 / 36.4 (18.1x) | 23107 / 545 (42.4x) | 12431 / 559 (22.2x) | 52035 / 1554 (33.5x) | 42286 / 1409 (30.0x) | 30627 / 1372 (22.3x) | 29317 / 599 (49.0x) |
| 1024 | 203 / 219 (0.9x) | 167 / 8.8 (19.0x) | 19690 / 558 (35.3x) | 3088 / 171 (18.0x) | 48466 / 1606 (30.2x) | 10629 / 390 (27.2x) | 30848 / 1507 (20.5x) | 7327 / 178 (41.1x) |
| 2048 | 167 / 218 (0.8x) | 82.9 / 4.7 (17.7x) | 20806 / 559 (37.2x) | 1562 / 91.8 (17.0x) | 49646 / 1562 (31.8x) | 5332 / 234 (22.8x) | 32550 / 1809 (18.0x) | 3657 / 95.6 (38.3x) |
| 4096 | 150 / 222 (0.7x) | 41.3 / 4.7 (8.8x) | 21123 / 563 (37.5x) | 786 / 60.5 (13.0x) | 52460 / 1567 (33.5x) | 2601 / 163 (15.9x) | 33584 / 1891 (17.8x) | 1970 / 71.3 (27.6x) |
<!-- bench:end compare-bard-g1-double -->


## frax

frax's JAX implementation (`jax.jit` of `jax.vmap`) is compared with Articulus's SIMD batch
on the CPU and with the CUDA batch on the GPU, for RNEA, forward dynamics (the ABA columns;
frax solves CRBA's mass matrix instead), CRBA, and the VJPs of RNEA and forward dynamics,
where frax differentiates its primal with `jax.vjp`.

Articulus is faster in every CPU cell, 3.1-9.6x for the dynamics at one robot and 5.8-15x at
4096 robots, and further ahead on the VJPs (14-54x at 4096 robots), where frax's `jax.vjp`
replays its dense, mask-based primal backwards while Articulus runs one analytical reverse
pass. On the GPU, frax is ahead in only 2 of the 180 CUDA cells, both on G1 in double precision
at one robot (CRBA and the forward-dynamics VJP, 0.9x). frax computes forward dynamics as
batched dense matrix products and a dense Cholesky solve, one XLA program over the whole batch,
which spreads each robot's work over many GPU threads, while Articulus runs one robot per
thread, so the two stay close at small batches (0.9-2.9x up to 64 robots). From 128 robots
Articulus is ahead in every cell, by 1.7-14x at 4096 robots. Some frax CPU cells do not follow
the batch size smoothly (Go2 float forward dynamics is 3731 ns at 1024 robots and 12885 ns at
2048), which is XLA's CPU code for that shape; each cell is a single run.

### Go2 (float)

<!-- bench:begin compare-frax-go2-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17649 / 2296 (7.7x) | 66709 / 26857 (2.5x) | 16879 / 4597 (3.7x) | 100231 / 36806 (2.7x) | 11734 / 1922 (6.1x) | 59776 / 28407 (2.1x) | 51249 / 5302 (9.7x) | 123476 / 55457 (2.2x) | 62873 / 8712 (7.2x) | 182449 / 73940 (2.5x) |
| 16 | 3358 / 222 (15.2x) | 4335 / 1828 (2.4x) | 5680 / 484 (11.7x) | 6534 / 2415 (2.7x) | 4182 / 223 (18.7x) | 4162 / 1863 (2.2x) | 18578 / 493 (37.7x) | 8222 / 3810 (2.2x) | 23583 / 896 (26.3x) | 11957 / 4961 (2.4x) |
| 32 | 3065 / 178 (17.2x) | 2252 / 945 (2.4x) | 5189 / 443 (11.7x) | 3378 / 1214 (2.8x) | 4114 / 206 (20.0x) | 2049 / 945 (2.2x) | 17731 / 410 (43.2x) | 4578 / 2012 (2.3x) | 22371 / 810 (27.6x) | 6481 / 2492 (2.6x) |
| 64 | 2902 / 171 (17.0x) | 1193 / 475 (2.5x) | 5082 / 424 (12.0x) | 1780 / 610 (2.9x) | 3762 / 182 (20.7x) | 1052 / 475 (2.2x) | 17343 / 363 (47.7x) | 2477 / 1044 (2.4x) | 26793 / 751 (35.7x) | 3326 / 1237 (2.7x) |
| 128 | 2705 / 152 (17.8x) | 629 / 242 (2.6x) | 5092 / 413 (12.3x) | 908 / 303 (3.0x) | 3947 / 180 (21.9x) | 562 / 241 (2.3x) | 19817 / 339 (58.5x) | 1463 / 550 (2.7x) | 30978 / 725 (42.7x) | 1844 / 625 (3.0x) |
| 256 | 2684 / 157 (17.1x) | 342 / 122 (2.8x) | 4652 / 408 (11.4x) | 490 / 153 (3.2x) | 2977 / 201 (14.8x) | 288 / 121 (2.4x) | 32384 / 332 (97.6x) | 773 / 282 (2.7x) | 48853 / 708 (69.0x) | 1040 / 314 (3.3x) |
| 1024 | 1900 / 155 (12.3x) | 114 / 30.9 (3.7x) | 3731 / 402 (9.3x) | 169 / 101 (1.7x) | 1856 / 211 (8.8x) | 99.4 / 30.3 (3.3x) | 22966 / 345 (66.5x) | 262 / 70.7 (3.7x) | 42583 / 729 (58.4x) | 361 / 187 (1.9x) |
| 2048 | 1709 / 154 (11.1x) | 76.2 / 15.5 (4.9x) | 12885 / 402 (32.0x) | 122 / 81.6 (1.5x) | 1967 / 213 (9.2x) | 66.9 / 15.5 (4.3x) | 21660 / 321 (67.5x) | 188 / 45.9 (4.1x) | 33958 / 702 (48.4x) | 277 / 120 (2.3x) |
| 4096 | 1759 / 143 (12.3x) | 65.4 / 11.8 (5.5x) | 3636 / 403 (9.0x) | 108 / 65.1 (1.7x) | 2103 / 208 (10.1x) | 58.3 / 12.7 (4.6x) | 15174 / 326 (46.5x) | 156 / 31.5 (5.0x) | 18102 / 703 (25.8x) | 250 / 94.1 (2.7x) |
<!-- bench:end compare-frax-go2-float -->

### Go2 (double)

<!-- bench:begin compare-frax-go2-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20140 / 2107 (9.6x) | 90021 / 68674 (1.3x) | 16616 / 4313 (3.9x) | 223343 / 126759 (1.8x) | 16244 / 1755 (9.3x) | 79712 / 61123 (1.3x) | 39330 / 4817 (8.2x) | 164733 / 157840 (1.0x) | 51663 / 8145 (6.3x) | 353918 / 290455 (1.2x) |
| 16 | 3779 / 342 (11.0x) | 5743 / 4473 (1.3x) | 6171 / 862 (7.2x) | 9572 / 8061 (1.2x) | 5169 / 342 (15.1x) | 5203 / 3912 (1.3x) | 11802 / 783 (15.1x) | 12266 / 10174 (1.2x) | 17488 / 1549 (11.3x) | 19127 / 18500 (1.0x) |
| 32 | 3712 / 312 (11.9x) | 3263 / 2363 (1.4x) | 6162 / 824 (7.5x) | 5106 / 4029 (1.3x) | 5942 / 333 (17.8x) | 2790 / 2093 (1.3x) | 12439 / 691 (18.0x) | 6561 / 5545 (1.2x) | 18517 / 1436 (12.9x) | 9921 / 9292 (1.1x) |
| 64 | 3746 / 295 (12.7x) | 1776 / 1182 (1.5x) | 5918 / 816 (7.3x) | 2696 / 2016 (1.3x) | 4706 / 316 (14.9x) | 1633 / 1050 (1.6x) | 11487 / 656 (17.5x) | 3883 / 2792 (1.4x) | 15414 / 1410 (10.9x) | 5626 / 4708 (1.2x) |
| 128 | 3484 / 294 (11.9x) | 1116 / 599 (1.9x) | 5940 / 787 (7.5x) | 1608 / 1005 (1.6x) | 4233 / 337 (12.6x) | 1020 / 537 (1.9x) | 11494 / 640 (18.0x) | 2396 / 1414 (1.7x) | 15720 / 1373 (11.4x) | 3550 / 2353 (1.5x) |
| 256 | 3166 / 284 (11.1x) | 703 / 301 (2.3x) | 5556 / 797 (7.0x) | 1002 / 506 (2.0x) | 3738 / 421 (8.9x) | 659 / 270 (2.4x) | 10777 / 630 (17.1x) | 1840 / 707 (2.6x) | 14044 / 1377 (10.2x) | 2500 / 1176 (2.1x) |
| 1024 | 2569 / 288 (8.9x) | 439 / 74.7 (5.9x) | 4693 / 787 (6.0x) | 537 / 209 (2.6x) | 2613 / 483 (5.4x) | 386 / 67.8 (5.7x) | 10280 / 626 (16.4x) | 1141 / 201 (5.7x) | 13577 / 1363 (10.0x) | 1388 / 447 (3.1x) |
| 2048 | 2679 / 284 (9.4x) | 393 / 46.0 (8.5x) | 5048 / 802 (6.3x) | 499 / 125 (4.0x) | 2967 / 481 (6.2x) | 356 / 41.7 (8.5x) | 13004 / 634 (20.5x) | 956 / 110 (8.7x) | 16000 / 1398 (11.4x) | 1298 / 250 (5.2x) |
| 4096 | 3335 / 290 (11.5x) | 352 / 32.7 (10.8x) | 8364 / 787 (10.6x) | 482 / 88.8 (5.4x) | 4014 / 339 (11.9x) | 347 / 32.7 (10.6x) | 14638 / 630 (23.2x) | 914 / 76.8 (11.9x) | 18820 / 1363 (13.8x) | 1257 / 177 (7.1x) |
<!-- bench:end compare-frax-go2-double -->

### G1 (float)

<!-- bench:begin compare-frax-g1-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15214 / 3461 (4.4x) | 106777 / 54739 (2.0x) | 24138 / 7801 (3.1x) | 143229 / 77023 (1.9x) | 17211 / 3215 (5.4x) | 99440 / 70614 (1.4x) | 70890 / 7585 (9.3x) | 204874 / 112648 (1.8x) | 85351 / 13673 (6.2x) | 269474 / 148928 (1.8x) |
| 16 | 5418 / 335 (16.2x) | 6634 / 3703 (1.8x) | 11476 / 837 (13.7x) | 9763 / 4486 (2.2x) | 7776 / 469 (16.6x) | 6259 / 4025 (1.6x) | 39506 / 790 (50.0x) | 13820 / 6989 (2.0x) | 52732 / 1493 (35.3x) | 18523 / 9014 (2.1x) |
| 32 | 5599 / 308 (18.2x) | 3593 / 1809 (2.0x) | 11573 / 791 (14.6x) | 5223 / 2218 (2.4x) | 7688 / 559 (13.8x) | 3314 / 2061 (1.6x) | 38888 / 691 (56.3x) | 7369 / 4297 (1.7x) | 230935 / 1449 (159.4x) | 9813 / 4543 (2.2x) |
| 64 | 5163 / 291 (17.7x) | 1898 / 907 (2.1x) | 10990 / 764 (14.4x) | 2672 / 1113 (2.4x) | 7231 / 444 (16.3x) | 1686 / 1048 (1.6x) | 36112 / 657 (55.0x) | 3946 / 2190 (1.8x) | 90762 / 1385 (65.5x) | 5287 / 2274 (2.3x) |
| 128 | 5142 / 284 (18.1x) | 987 / 466 (2.1x) | 9006 / 779 (11.6x) | 1383 / 564 (2.5x) | 5338 / 481 (11.1x) | 871 / 530 (1.6x) | 65007 / 649 (100.2x) | 2205 / 1131 (1.9x) | 106099 / 1399 (75.8x) | 2897 / 1151 (2.5x) |
| 256 | 4497 / 284 (15.8x) | 549 / 237 (2.3x) | 8419 / 795 (10.6x) | 767 / 278 (2.8x) | 4587 / 565 (8.1x) | 472 / 269 (1.8x) | 63657 / 671 (94.9x) | 1222 / 564 (2.2x) | 143018 / 1394 (102.6x) | 1639 / 578 (2.8x) |
| 1024 | 3167 / 279 (11.4x) | 189 / 59.5 (3.2x) | 20179 / 754 (26.8x) | 314 / 227 (1.4x) | 3757 / 676 (5.6x) | 175 / 71.9 (2.4x) | 43684 / 632 (69.1x) | 459 / 181 (2.5x) | 55861 / 1347 (41.5x) | 669 / 399 (1.7x) |
| 2048 | 3168 / 271 (11.7x) | 147 / 40.4 (3.6x) | 7843 / 746 (10.5x) | 266 / 154 (1.7x) | 4041 / 683 (5.9x) | 147 / 46.5 (3.2x) | 34801 / 629 (55.3x) | 356 / 107 (3.3x) | 42531 / 1325 (32.1x) | 557 / 250 (2.2x) |
| 4096 | 3623 / 273 (13.3x) | 137 / 26.4 (5.2x) | 10982 / 762 (14.4x) | 250 / 125 (2.0x) | 4531 / 774 (5.8x) | 139 / 29.3 (4.7x) | 33192 / 620 (53.5x) | 330 / 70.3 (4.7x) | 44858 / 1349 (33.3x) | 538 / 191 (2.8x) |
<!-- bench:end compare-frax-g1-float -->

### G1 (double)

<!-- bench:begin compare-frax-g1-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17505 / 3346 (5.2x) | 145039 / 142926 (1.0x) | 25133 / 7487 (3.4x) | 293374 / 269008 (1.1x) | 14726 / 3040 (4.8x) | 132548 / 153864 (0.9x) | 56743 / 7615 (7.5x) | 303242 / 291575 (1.0x) | 72088 / 13938 (5.2x) | 476863 / 536939 (0.9x) |
| 16 | 7252 / 617 (11.8x) | 9648 / 8251 (1.2x) | 13722 / 1598 (8.6x) | 19053 / 15056 (1.3x) | 10452 / 1038 (10.1x) | 8535 / 8725 (1.0x) | 26928 / 1406 (19.2x) | 20100 / 19584 (1.0x) | 37943 / 2915 (13.0x) | 37675 / 34504 (1.1x) |
| 32 | 7585 / 586 (12.9x) | 5155 / 4471 (1.2x) | 13188 / 1579 (8.4x) | 9836 / 7531 (1.3x) | 10242 / 797 (12.9x) | 4804 / 4763 (1.0x) | 25383 / 1306 (19.4x) | 11299 / 10627 (1.1x) | 36273 / 2870 (12.6x) | 19467 / 17353 (1.1x) |
| 64 | 6713 / 592 (11.3x) | 3027 / 2227 (1.4x) | 12192 / 1578 (7.7x) | 5469 / 3768 (1.5x) | 8158 / 923 (8.8x) | 2564 / 2389 (1.1x) | 25379 / 1268 (20.0x) | 6615 / 5331 (1.2x) | 34194 / 2786 (12.3x) | 11430 / 8711 (1.3x) |
| 128 | 6181 / 571 (10.8x) | 1809 / 1129 (1.6x) | 11018 / 1563 (7.1x) | 3169 / 1854 (1.7x) | 6674 / 1183 (5.6x) | 1727 / 1204 (1.4x) | 24237 / 1266 (19.1x) | 4281 / 2691 (1.6x) | 31775 / 2778 (11.4x) | 6688 / 4360 (1.5x) |
| 256 | 5050 / 557 (9.1x) | 1280 / 564 (2.3x) | 9556 / 1622 (5.9x) | 2131 / 1424 (1.5x) | 5186 / 1394 (3.7x) | 1111 / 605 (1.8x) | 21399 / 1345 (15.9x) | 3327 / 1346 (2.5x) | 30326 / 2890 (10.5x) | 4561 / 3126 (1.5x) |
| 1024 | 4588 / 582 (7.9x) | 895 / 172 (5.2x) | 9997 / 1558 (6.4x) | 1438 / 394 (3.7x) | 5477 / 1534 (3.6x) | 820 / 180 (4.6x) | 27411 / 1247 (22.0x) | 2069 / 418 (4.9x) | 40621 / 2754 (14.7x) | 3423 / 875 (3.9x) |
| 2048 | 5771 / 567 (10.2x) | 793 / 92.3 (8.6x) | 16930 / 1566 (10.8x) | 1406 / 235 (6.0x) | 7070 / 1733 (4.1x) | 792 / 96.2 (8.2x) | 32267 / 1255 (25.7x) | 2063 / 223 (9.3x) | 45590 / 2763 (16.5x) | 3404 / 478 (7.1x) |
| 4096 | 8633 / 565 (15.3x) | 751 / 61.0 (12.3x) | 18869 / 1564 (12.1x) | 1367 / 164 (8.3x) | 11995 / 1822 (6.6x) | 771 / 71.8 (10.7x) | 36579 / 1253 (29.2x) | 2050 / 145 (14.2x) | 51395 / 2754 (18.7x) | 3374 / 326 (10.4x) |
<!-- bench:end compare-frax-g1-double -->


## GRiD

GRiD's generated CUDA kernels (`register_robot` with `algorithm_list` restricted to the four
algorithms, floating base, Pinocchio output convention) against the Articulus CUDA batch,
for RNEA, ABA, CRBA and the mass-matrix inverse. GRiD validates single precision; its double
precision build is marked alpha upstream.

The two libraries trade places with the batch size. GRiD's generated kernels parallelize
inside each robot, so at small batches they are faster than Articulus, which runs one robot
per thread and leaves most of the GPU idle: up to 128 robots the cells are 0.2-0.7x for CRBA
and Minv, and 0.3-0.7x for RNEA and ABA in double precision. In single precision RNEA and ABA
are close from one robot (0.7-1.1x up to 128 robots) and Articulus is ahead from 256
(1.1-1.4x). From 1024 robots Articulus is ahead on RNEA, ABA and Minv (1.4-2.8x), and at 4096
by 3.1-4.2x for RNEA, 2.1-4.2x for ABA and 2.8-3.4x for Minv. CRBA is level from 1024
(0.9-1.1x). Articulus's
compute-only column shows how much of its end-to-end time is the download.

### Go2 (float)

<!-- bench:begin compare-grid-go2-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37944 / 40516 (0.9x) | 30152 | 55170 / 58880 (0.9x) | 48462 | 24360 / 52997 (0.5x) | 42163 | 61470 / 121855 (0.5x) | 111001 |
| 16 | 2475 / 2724 (0.9x) | 2068 | 3528 / 3833 (0.9x) | 3148 | 1860 / 3826 (0.5x) | 2738 | 4717 / 8953 (0.5x) | 7930 |
| 32 | 1275 / 1404 (0.9x) | 1068 | 1789 / 1913 (0.9x) | 1573 | 1092 / 2082 (0.5x) | 1395 | 2774 / 6979 (0.4x) | 6271 |
| 64 | 681 / 716 (1.0x) | 535 | 940 / 957 (1.0x) | 772 | 713 / 1222 (0.6x) | 699 | 1778 / 3632 (0.5x) | 3105 |
| 128 | 410 / 379 (1.1x) | 277 | 537 / 492 (1.1x) | 388 | 599 / 799 (0.7x) | 355 | 1289 / 2040 (0.6x) | 1583 |
| 256 | 255 / 200 (1.3x) | 137 | 311 / 260 (1.2x) | 196 | 468 / 583 (0.8x) | 177 | 1089 / 1210 (0.9x) | 794 |
| 1024 | 190 / 67.6 (2.8x) | 35.6 | 238 / 169 (1.4x) | 137 | 351 / 374 (0.9x) | 44.5 | 886 / 572 (1.5x) | 244 |
| 2048 | 174 / 45.2 (3.9x) | 19.0 | 222 / 120 (1.8x) | 93.0 | 303 / 302 (1.0x) | 28.4 | 1220 / 426 (2.9x) | 151 |
| 4096 | 165 / 39.0 (4.2x) | 14.0 | 209 / 97.5 (2.1x) | 73.0 | 295 / 281 (1.1x) | 18.3 | 1063 / 380 (2.8x) | 116 |
<!-- bench:end compare-grid-go2-float -->

### Go2 (double)

<!-- bench:begin compare-grid-go2-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42979 / 92225 (0.5x) | 81448 | 114707 / 176245 (0.7x) | 172807 | 29148 / 101121 (0.3x) | 89919 | 85982 / 263666 (0.3x) | 252420 |
| 16 | 2852 / 5761 (0.5x) | 5037 | 7329 / 11021 (0.7x) | 10331 | 2435 / 7168 (0.3x) | 5785 | 6842 / 20076 (0.3x) | 18665 |
| 32 | 1495 / 3038 (0.5x) | 2681 | 3410 / 5531 (0.6x) | 5166 | 1468 / 4169 (0.4x) | 3079 | 3928 / 12413 (0.3x) | 11361 |
| 64 | 790 / 1545 (0.5x) | 1341 | 1759 / 2809 (0.6x) | 2596 | 1206 / 2437 (0.5x) | 1546 | 2718 / 6575 (0.4x) | 5659 |
| 128 | 494 / 800 (0.6x) | 675 | 1005 / 1426 (0.7x) | 1298 | 948 / 1577 (0.6x) | 779 | 2203 / 3698 (0.6x) | 2870 |
| 256 | 361 / 424 (0.9x) | 339 | 927 / 738 (1.3x) | 652 | 827 / 1149 (0.7x) | 390 | 2050 / 2248 (0.9x) | 1466 |
| 1024 | 284 / 140 (2.0x) | 86.0 | 712 / 311 (2.3x) | 258 | 621 / 677 (0.9x) | 111 | 2173 / 997 (2.2x) | 446 |
| 2048 | 270 / 101 (2.7x) | 52.6 | 664 / 199 (3.3x) | 150 | 605 / 585 (1.0x) | 61.0 | 2201 / 789 (2.8x) | 267 |
| 4096 | 261 / 82.4 (3.2x) | 37.0 | 638 / 150 (4.2x) | 104 | 580 / 535 (1.1x) | 45.1 | 2154 / 674 (3.2x) | 188 |
<!-- bench:end compare-grid-go2-double -->

### G1 (float)

<!-- bench:begin compare-grid-g1-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50300 / 69710 (0.7x) | 59182 | 88346 / 93203 (0.9x) | 91541 | 34475 / 95599 (0.4x) | 84172 | 77243 / 249740 (0.3x) | 238112 |
| 16 | 3163 / 4288 (0.7x) | 3611 | 5679 / 5939 (1.0x) | 5246 | 2938 / 7039 (0.4x) | 5433 | 6874 / 22143 (0.3x) | 20513 |
| 32 | 1631 / 2305 (0.7x) | 1947 | 2882 / 2986 (1.0x) | 2591 | 1873 / 4079 (0.5x) | 2806 | 4627 / 15762 (0.3x) | 14486 |
| 64 | 899 / 1190 (0.8x) | 992 | 1512 / 1502 (1.0x) | 1300 | 1366 / 2518 (0.5x) | 1423 | 3266 / 8355 (0.4x) | 7252 |
| 128 | 527 / 630 (0.8x) | 511 | 809 / 776 (1.0x) | 656 | 1163 / 1788 (0.7x) | 722 | 2950 / 4744 (0.6x) | 3694 |
| 256 | 382 / 333 (1.1x) | 256 | 549 / 397 (1.4x) | 320 | 1021 / 1334 (0.8x) | 364 | 2682 / 2910 (0.9x) | 1947 |
| 1024 | 298 / 109 (2.7x) | 64.0 | 454 / 300 (1.5x) | 254 | 756 / 816 (0.9x) | 112 | 2177 / 1337 (1.6x) | 619 |
| 2048 | 280 / 84.2 (3.3x) | 44.3 | 419 / 206 (2.0x) | 166 | 700 / 710 (1.0x) | 60.0 | 2353 / 1017 (2.3x) | 362 |
| 4096 | 266 / 66.3 (4.0x) | 29.0 | 402 / 169 (2.4x) | 132 | 683 / 665 (1.0x) | 39.2 | 2975 / 877 (3.4x) | 251 |
<!-- bench:end compare-grid-g1-float -->

### G1 (double)

<!-- bench:begin compare-grid-g1-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55490 / 160822 (0.3x) | 154256 | 188815 / 318318 (0.6x) | 305798 | 39812 / 192925 (0.2x) | 180351 | 110090 / 530497 (0.2x) | 517680 |
| 16 | 3716 / 9644 (0.4x) | 8929 | 12192 / 18142 (0.7x) | 17398 | 3972 / 14220 (0.3x) | 11668 | 9902 / 44150 (0.2x) | 41568 |
| 32 | 1867 / 5245 (0.4x) | 4845 | 5539 / 9119 (0.6x) | 8709 | 2705 / 8482 (0.3x) | 6256 | 6849 / 26060 (0.3x) | 23830 |
| 64 | 1059 / 2651 (0.4x) | 2417 | 2908 / 4622 (0.6x) | 4378 | 2320 / 5169 (0.4x) | 3146 | 5407 / 13962 (0.4x) | 11927 |
| 128 | 703 / 1373 (0.5x) | 1218 | 1690 / 2306 (0.7x) | 2149 | 2015 / 3519 (0.6x) | 1579 | 4683 / 8152 (0.6x) | 6221 |
| 256 | 521 / 723 (0.7x) | 611 | 1162 / 1742 (0.7x) | 1629 | 1613 / 2328 (0.7x) | 797 | 4190 / 4964 (0.8x) | 3387 |
| 1024 | 443 / 266 (1.7x) | 186 | 1078 / 524 (2.1x) | 444 | 1396 / 1543 (0.9x) | 233 | 4463 / 2299 (1.9x) | 1002 |
| 2048 | 431 / 174 (2.5x) | 100.0 | 994 / 336 (3.0x) | 261 | 1366 / 1376 (1.0x) | 125 | 4757 / 1829 (2.6x) | 581 |
| 4096 | 424 / 137 (3.1x) | 65.3 | 951 / 253 (3.8x) | 180 | 1335 / 1321 (1.0x) | 92.5 | 5350 / 1631 (3.3x) | 403 |
<!-- bench:end compare-grid-g1-double -->


## GRiD backward pass

GRiD-torch's autograd backward pass (which forms the dense per-robot Jacobian and contracts
it with the cotangent) against Articulus's matrix-free `aba_vjp`/`rnea_vjp` on the CUDA batch
and the SIMD batch, with an all-ones cotangent. The GRiD time replays only the backward
kernels (the forward graph is built once, untimed).

Articulus's matrix-free products are ahead at every batch size: 1.2-10x for ABA and
1.8-9.7x for RNEA, end-to-end against GRiD-torch's backward call (the narrowest gaps are on
Talos in double precision up to 256 robots). The single-threaded SIMD column is given for
scale: it beats both GPU paths up to 64 robots, and for RNEA (and in double precision on G1
and Talos, for ABA too) up to 256.

### Go2 (float)

<!-- bench:begin compare-grid-backward-go2-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1025875 / 130588 (7.9x) | 103113 | 10351 | 892395 / 92464 (9.7x) | 65285 | 5794 |
| 16 | 65710 / 8723 (7.5x) | 6958 | 1138 | 57275 / 6303 (9.1x) | 4587 | 569 |
| 64 | 16426 / 2258 (7.3x) | 1743 | 961 | 14435 / 1817 (7.9x) | 1296 | 435 |
| 256 | 4152 / 625 (6.6x) | 436 | 919 | 3667 / 523 (7.0x) | 335 | 385 |
| 1024 | 1049 / 362 (2.9x) | 253 | 915 | 920 / 192 (4.8x) | 83.8 | 395 |
| 4096 | 549 / 202 (2.7x) | 114 | 899 | 301 / 127 (2.4x) | 38.6 | 392 |
<!-- bench:end compare-grid-backward-go2-float -->

### Go2 (double)

<!-- bench:begin compare-grid-backward-go2-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 997801 / 404654 (2.5x) | 377829 | 10457 | 871003 / 207527 (4.2x) | 180811 | 5797 |
| 16 | 63882 / 25832 (2.5x) | 24039 | 2011 | 56442 / 13633 (4.1x) | 11887 | 936 |
| 64 | 16107 / 6735 (2.4x) | 6140 | 1842 | 14123 / 3805 (3.7x) | 3226 | 804 |
| 256 | 4084 / 1812 (2.3x) | 1540 | 1869 | 3548 / 1086 (3.3x) | 818 | 792 |
| 1024 | 1792 / 754 (2.4x) | 563 | 1852 | 1238 / 427 (2.9x) | 237 | 814 |
| 4096 | 1485 / 384 (3.9x) | 214 | 1875 | 1014 / 258 (3.9x) | 88.3 | 820 |
<!-- bench:end compare-grid-backward-go2-double -->

### G1 (float)

<!-- bench:begin compare-grid-backward-g1-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1054044 / 192323 (5.5x) | 164966 | 16129 | 940169 / 137607 (6.8x) | 110734 | 8348 |
| 16 | 67151 / 13246 (5.1x) | 11373 | 1814 | 59605 / 9634 (6.2x) | 7889 | 885 |
| 64 | 16961 / 3383 (5.0x) | 2841 | 1682 | 15252 / 3008 (5.1x) | 2460 | 766 |
| 256 | 4320 / 953 (4.5x) | 712 | 1684 | 3732 / 879 (4.2x) | 640 | 724 |
| 1024 | 2179 / 631 (3.5x) | 472 | 1610 | 1332 / 371 (3.6x) | 211 | 723 |
| 4096 | 1963 / 349 (5.6x) | 211 | 1597 | 959 / 221 (4.3x) | 78.4 | 711 |
<!-- bench:end compare-grid-backward-g1-float -->

### G1 (double)

<!-- bench:begin compare-grid-backward-g1-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1015518 / 660568 (1.5x) | 632565 | 15752 | 891582 / 344114 (2.6x) | 317348 | 8094 |
| 16 | 65462 / 42527 (1.5x) | 40621 | 3382 | 58256 / 23390 (2.5x) | 21527 | 1574 |
| 64 | 16589 / 10997 (1.5x) | 10295 | 3167 | 14414 / 6517 (2.2x) | 5830 | 1386 |
| 256 | 5479 / 3958 (1.4x) | 3581 | 3178 | 3708 / 1843 (2.0x) | 1470 | 1384 |
| 1024 | 4288 / 1299 (3.3x) | 1005 | 3200 | 2629 / 753 (3.5x) | 461 | 1449 |
| 4096 | 3972 / 637 (6.2x) | 365 | 3192 | 2312 / 427 (5.4x) | 157 | 1419 |
<!-- bench:end compare-grid-backward-g1-double -->

### Talos, reduced (float)

<!-- bench:begin compare-grid-backward-talos_reduced-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1069661 / 229318 (4.7x) | 202033 | 19526 | 944258 / 165437 (5.7x) | 138263 | 10349 |
| 16 | 68421 / 15746 (4.3x) | 13942 | 2256 | 60197 / 12201 (4.9x) | 10434 | 1080 |
| 64 | 17241 / 4102 (4.2x) | 3510 | 2119 | 15201 / 3841 (4.0x) | 3255 | 953 |
| 256 | 5316 / 1175 (4.5x) | 889 | 2073 | 3899 / 1106 (3.5x) | 834 | 931 |
| 1024 | 4100 / 802 (5.1x) | 612 | 2045 | 2453 / 482 (5.1x) | 288 | 930 |
| 4096 | 3756 / 446 (8.4x) | 271 | 2074 | 2207 / 272 (8.1x) | 101 | 925 |
<!-- bench:end compare-grid-backward-talos_reduced-float -->

### Talos, reduced (double)

<!-- bench:begin compare-grid-backward-talos_reduced-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1044119 / 820321 (1.3x) | 791888 | 18959 | 912144 / 430042 (2.1x) | 403107 | 9622 |
| 16 | 66719 / 53025 (1.3x) | 50966 | 4345 | 58776 / 29764 (2.0x) | 27746 | 1950 |
| 64 | 16681 / 13671 (1.2x) | 12901 | 4069 | 14862 / 8175 (1.8x) | 7424 | 1795 |
| 256 | 8801 / 5031 (1.7x) | 4592 | 4125 | 5123 / 2311 (2.2x) | 1876 | 1854 |
| 1024 | 7990 / 1637 (4.9x) | 1284 | 4053 | 3986 / 953 (4.2x) | 597 | 1807 |
| 4096 | 7783 / 779 (10.0x) | 461 | 4021 | 3676 / 512 (7.2x) | 199 | 1804 |
<!-- bench:end compare-grid-backward-talos_reduced-double -->


## Python overhead

`python_overhead.py` against the C++ executables, for the same model, batch size and
precision: one robot through `articulus.rnea`/`articulus.aba` against the scalar `CPU` row,
the SIMD batch against the `SIMD` row, `articulus.torch` (forward only) against the `SIMD`
row, and the Python CUDA batch against the `CUDA` compute row. `articulus.torch` with the
backward pass has no C++ counterpart.

Crossing the binding costs about 0.8-1.0 µs per scalar call, 34-174 ns per robot for a SIMD
batch at 32 robots, and at most about 100 ns at 4096, where it is often below the run-to-run noise.
`articulus.torch` adds about 0.7-0.8 µs per robot at 32 robots, nearly all of it a fixed cost per call
(about 2 µs per robot for forward plus backward, which an empty `torch.autograd.Function` costs by itself).
At 4096 robots it is within noise of C++ on one core (-5% to +5%), because it reads `(batch, dims)` tensors
in place, the SIMD functions' own layout.
The Python CUDA rows match C++ to within about 1%, because they launch the same kernels, so
the small negative values in the table are noise.

ABA followed by its VJP on 8 workers at 2,048 robots, in nanoseconds per robot, with `threads=8` from Python and
`torch.set_num_threads(1)`, so that the columns differ only in the layer they go through:

| Model, precision | C++ | Python batch | `articulus.torch` |
| --- | ---: | ---: | ---: |
| G1, `double` | 662 | 713 | 806 |
| Talos, `double` | 1,223 | 1,252 | 1,399 |
| G1, `float` | 334 | 367 | 434 |
| Talos, `float` | 633 | 648 | 726 |

Both sides run in the same 3 rounds, pinned to one core, and each keeps its fastest. The GPU is kept
busy for 0.5 s before each CUDA measurement: from idle it takes about 0.2 s to reach its full clocks,
and a measurement that starts earlier reads over 10% slow, on either side. This table used
`--warmup 20 --iterations 200 --rounds 3 --cpu 3`.

<!-- bench:begin compare-python-overhead -->
| Model | Precision | Algorithm | Python call | Robots | Python ns/robot | C++ ns/robot | Python - C++ |
|---|---|---|---|---:|---:|---:|---:|
| g1 | double | ABA | `python-batch` | 32 | 1576 | 1481 | 95.8 |
| g1 | double | ABA | `python-batch` | 4096 | 1546 | 1498 | 47.9 |
| g1 | double | RNEA | `python-batch` | 32 | 582 | 544 | 37.5 |
| g1 | double | RNEA | `python-batch` | 4096 | 554 | 567 | -12.6 |
| g1 | double | ABA | `python-cuda` | 32 | 7465 | 7466 | -1.4 |
| g1 | double | ABA | `python-cuda` | 4096 | 163 | 163 | 0.3 |
| g1 | double | RNEA | `python-cuda` | 32 | 4438 | 4439 | -1.1 |
| g1 | double | RNEA | `python-cuda` | 4096 | 60.3 | 60.1 | 0.2 |
| g1 | double | ABA | `python-scalar` | 1 | 3708 | 2895 | 813 |
| g1 | double | RNEA | `python-scalar` | 1 | 1886 | 1081 | 804 |
| g1 | double | ABA | `python-torch` | 32 | 2233 | 1481 | 752 |
| g1 | double | ABA | `python-torch` | 4096 | 1522 | 1498 | 23.5 |
| g1 | double | RNEA | `python-torch` | 32 | 1238 | 544 | 694 |
| g1 | double | RNEA | `python-torch` | 4096 | 561 | 567 | -5.9 |
| g1 | double | ABA | `python-torch+grad` | 32 | 7839 | - | - |
| g1 | double | ABA | `python-torch+grad` | 4096 | 4261 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 32 | 5276 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 4096 | 1806 | - | - |
| go2 | double | ABA | `python-batch` | 32 | 946 | 782 | 164 |
| go2 | double | ABA | `python-batch` | 4096 | 805 | 783 | 21.4 |
| go2 | double | RNEA | `python-batch` | 32 | 314 | 279 | 34.6 |
| go2 | double | RNEA | `python-batch` | 4096 | 301 | 289 | 11.2 |
| go2 | double | ABA | `python-cuda` | 32 | 4029 | 4028 | 0.7 |
| go2 | double | ABA | `python-cuda` | 4096 | 88.2 | 88.0 | 0.3 |
| go2 | double | RNEA | `python-cuda` | 32 | 2356 | 2357 | -1.6 |
| go2 | double | RNEA | `python-cuda` | 4096 | 32.3 | 32.4 | -0.1 |
| go2 | double | ABA | `python-scalar` | 1 | 2272 | 1492 | 780 |
| go2 | double | RNEA | `python-scalar` | 1 | 1352 | 584 | 768 |
| go2 | double | ABA | `python-torch` | 32 | 1468 | 782 | 687 |
| go2 | double | ABA | `python-torch` | 4096 | 825 | 783 | 42.2 |
| go2 | double | RNEA | `python-torch` | 32 | 953 | 279 | 674 |
| go2 | double | RNEA | `python-torch` | 4096 | 304 | 289 | 14.8 |
| go2 | double | ABA | `python-torch+grad` | 32 | 5728 | - | - |
| go2 | double | ABA | `python-torch+grad` | 4096 | 2304 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 32 | 4363 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 4096 | 988 | - | - |
| talos | double | ABA | `python-batch` | 32 | 3031 | 2857 | 174 |
| talos | double | ABA | `python-batch` | 4096 | 2987 | 2883 | 104 |
| talos | double | RNEA | `python-batch` | 32 | 1094 | 1060 | 33.8 |
| talos | double | RNEA | `python-batch` | 4096 | 1076 | 1115 | -39.3 |
| talos | double | ABA | `python-cuda` | 32 | 13950 | 13935 | 14.9 |
| talos | double | ABA | `python-cuda` | 4096 | 310 | 307 | 2.5 |
| talos | double | RNEA | `python-cuda` | 32 | 8481 | 8485 | -4.4 |
| talos | double | RNEA | `python-cuda` | 4096 | 113 | 113 | 0.3 |
| talos | double | ABA | `python-scalar` | 1 | 6560 | 5561 | 999 |
| talos | double | RNEA | `python-scalar` | 1 | 2754 | 1971 | 784 |
| talos | double | ABA | `python-torch` | 32 | 3661 | 2857 | 804 |
| talos | double | ABA | `python-torch` | 4096 | 2927 | 2883 | 44.3 |
| talos | double | RNEA | `python-torch` | 32 | 1746 | 1060 | 686 |
| talos | double | RNEA | `python-torch` | 4096 | 1060 | 1115 | -54.9 |
| talos | double | ABA | `python-torch+grad` | 32 | 11701 | - | - |
| talos | double | ABA | `python-torch+grad` | 4096 | 8271 | - | - |
| talos | double | RNEA | `python-torch+grad` | 32 | 6801 | - | - |
| talos | double | RNEA | `python-torch+grad` | 4096 | 3483 | - | - |
<!-- bench:end compare-python-overhead -->
