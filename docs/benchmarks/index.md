# Benchmarks

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-12-01
- Articulus revision: `f97c8ea`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads (`scaling_governor=performance`, `EPP=performance`, turbo enabled)
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6 (persistence mode enabled)
- CUDA toolkit: 13.4.92
- CUDA launch policy: automatic batch-aware block-size selection
- Comparison libraries: Pinocchio 4.1.0, frax 0.2.0 (JAX 0.12.1), Bard 0.4.3 (PyTorch 2.14.1), GRiD 0.7.1 (launch configs autotuned on this RTX 3080 for all 8 benchmarked robot/base variants)

## At a glance

The fastest scheme of every library on each value row, one model; every table is in [Individual algorithms](algorithms.md), the whole problems in [Whole problems](problems.md) and what Python adds in [Python and PyTorch overhead](overhead.md).

<!-- bench:begin headline -->
G1 (floating), neutral pose, compute: the fastest scheme of each library and surface, ns per robot (the scheme in parentheses; GPU columns in either precision).

=== "1 robot"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 1,137 (CPU (C++)) | 3,248 (SIMD (Py)) | 56,967 (Torch) | 2,501 (Pin (C++)) | 2,900 (Pin (Py)) | 27,779 (frax) | 1,746,315 (Bard) | 54,968 (Articulus C++ f32) | 56,556 (Articulus Py f32) | 59,054 (Articulus Torch f32) | 28,311 (GRiD C++ f32) | 31,199 (GRiD Torch f32) | 104,690 (frax f32) | 5,137,937 (Bard f32) |
    | ABA | 3,154 (CPU (C++)) | 7,819 (SIMD (Py)) | 62,433 (Torch) | 4,829 (Pin (C++)) | 5,670 (Pin (Py)) | 39,002 (frax) | 3,684,941 (Bard) | 69,754 (Articulus C++ f32) | 71,650 (Articulus Py f32) | 74,587 (Articulus Torch f32) | 59,671 (GRiD C++ f32) | 64,988 (GRiD Torch f32) | 142,668 (frax f32) | 12,412,672 (Bard f32) |
    | CRBA | 1,341 (CPU (C++)) | 6,524 (SIMD (Py)) | - | 1,437 (Pin (C++)) | 3,904 (Pin (Py)) | 26,388 (frax) | 2,428,574 (Bard) | 79,066 (Articulus C++ f32) | 81,072 (Articulus Py f32) | - | 15,413 (GRiD C++ f32) | 19,867 (GRiD Torch f32) | 114,764 (frax f32) | 759,961 (Bard f32) |
    | Minv | 3,779 (CPU (C++)) | 10,810 (SIMD (Py)) | - | 3,925 (Pin (C++)) | 6,383 (Pin (Py)) | 51,651 (frax) | - | 186,182 (Articulus C++ f32) | 191,162 (Articulus Py f32) | - | 32,520 (GRiD C++ f32) | 41,883 (GRiD Torch f32) | 153,544 (frax f32) | - |
    | Constrained-ABA | 5,400 (CPU (C++)) | 11,922 (SIMD (Py)) | 81,022 (Torch) | - | - | - | - | 231,237 (Articulus C++ f32) | 236,892 (Articulus Py f32) | 240,430 (Articulus Torch f32) | - | - | - | - |
    | AG | 927 (CPU (C++)) | 3,049 (SIMD (Py)) | 70,953 (Torch) | 1,442 (Pin (C++)) | 2,554 (Pin (Py)) | - | - | 46,962 (Articulus C++ f32) | 48,000 (Articulus Py f32) | 53,605 (Articulus Torch f32) | 228,352 (GRiD C++ f32) | 237,758 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 8,450 (CPU (C++)) | 20,593 (SIMD (Py)) | - | 10,005 (Pin (C++)) | 14,937 (Pin (Py)) | 510,736 (frax) | 20,520,262 (Bard) | 249,874 (Articulus C++ f32) | 257,623 (Articulus Py f32) | - | 65,498 (GRiD C++ f32) | 74,818 (GRiD Torch f32) | 330,294 (frax f32) | 26,470,654 (Bard f32) |
    | ABA-deriv | 14,888 (CPU (C++)) | 34,293 (SIMD (Py)) | - | 17,715 (Pin (C++)) | 27,653 (Pin (Py)) | 705,915 (frax) | 46,214,421 (Bard) | 822,792 (Articulus C++ f32) | 852,451 (Articulus Py f32) | - | 99,179 (GRiD C++ f32) | 107,065 (GRiD Torch f32) | 360,438 (frax f32) | 61,202,748 (Bard f32) |
    | RNEA-vjp | 2,825 (CPU (C++)) | 7,405 (SIMD (Py)) | 158,749 (Torch) | - | 19,410 (Pin (Py)) | 75,638 (frax) | - | 107,636 (Articulus C++ f32) | 110,923 (Articulus Py f32) | 127,264 (Articulus Torch f32) | 68,502 (GRiD C++ f32) | 107,843 (GRiD Torch f32) | 212,751 (frax f32) | - |
    | ABA-vjp | 6,312 (CPU (C++)) | 14,366 (SIMD (Py)) | 175,434 (Torch) | - | 32,504 (Pin (Py)) | 108,675 (frax) | - | 158,169 (Articulus C++ f32) | 163,612 (Articulus Py f32) | 205,135 (Articulus Torch f32) | 137,216 (GRiD C++ f32) | 221,433 (GRiD Torch f32) | 250,239 (frax f32) | - |

=== "128 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 68.8 (SIMD 16T (C++)) | 96.7 (SIMD 16T (Py)) | 608 (Torch 8T) | 222 (Pin 16T (C++)) | 292 (Pin 16T (Py)) | 1,604 (frax 8T) | 35,859 (Bard 8T) | 507 (Articulus C++ f32) | 522 (Articulus Py f32) | 564 (Articulus Torch f32) | 239 (GRiD C++ f32) | 293 (GRiD Torch f32) | 1,113 (frax f32) | 42,075 (Bard f32) |
    | ABA | 201 (SIMD 16T (C++)) | 228 (SIMD 16T (Py)) | 771 (Torch 8T) | 489 (Pin 16T (C++)) | 552 (Pin 16T (Py)) | 3,272 (frax 16T) | 76,527 (Bard 8T) | 562 (Articulus C++ f32) | 567 (Articulus Py f32) | 612 (Articulus Torch f32) | 539 (GRiD C++ f32) | 590 (GRiD Torch f32) | 1,479 (frax f32) | 102,402 (Bard f32) |
    | CRBA | 134 (SIMD 16T (C++)) | 443 (SIMD 8T (Py)) | - | 195 (Pin 16T (C++)) | 3,756 (Pin (Py)) | 2,382 (frax 16T) | 53,151 (Bard 8T) | 725 (Articulus C++ f32) | 728 (Articulus Py f32) | - | 159 (GRiD C++ f32) | 196 (GRiD Torch f32) | 921 (frax f32) | 6,948 (Bard f32) |
    | Minv | 329 (SIMD 16T (C++)) | 630 (SIMD 8T (Py)) | - | 453 (Pin 16T (C++)) | 6,224 (Pin (Py)) | 5,339 (frax 16T) | - | 3,069 (Articulus C++ f32) | 3,116 (Articulus Py f32) | - | 301 (GRiD C++ f32) | 385 (GRiD Torch f32) | 1,582 (frax f32) | - |
    | Constrained-ABA | 323 (SIMD 16T (C++)) | 2,400 (SIMD (Py)) | 3,108 (Torch) | - | - | - | - | 3,109 (Articulus C++ f32) | 3,157 (Articulus Py f32) | 3,211 (Articulus Torch f32) | - | - | - | - |
    | AG | 66.5 (SIMD 16T (C++)) | 159 (SIMD 16T (Py)) | 909 (Torch 8T) | 165 (Pin 16T (C++)) | 2,431 (Pin (Py)) | - | - | 714 (Articulus C++ f32) | 727 (Articulus Py f32) | 781 (Articulus Torch f32) | 1,846 (GRiD C++ f32) | 1,907 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 667 (SIMD 16T (C++)) | 1,275 (SIMD 8T (Py)) | - | 987 (Pin 16T (C++)) | 14,612 (Pin (Py)) | 670,617 (frax 8T) | 5,235,682 (Bard 8T) | 4,209 (Articulus C++ f32) | 4,260 (Articulus Py f32) | - | 1,161 (GRiD C++ f32) | 1,271 (GRiD Torch f32) | 8,967 (frax f32) | 840,704 (Bard f32) |
    | ABA-deriv | 1,108 (SIMD 16T (C++)) | 1,758 (SIMD 16T (Py)) | - | 2,039 (Pin 16T (C++)) | 27,536 (Pin (Py)) | 858,919 (frax 8T) | 14,537,033 (Bard 8T) | 11,995 (Articulus C++ f32) | 12,277 (Articulus Py f32) | - | 1,550 (GRiD C++ f32) | 1,648 (GRiD Torch f32) | 14,234 (frax f32) | 2,896,824 (Bard f32) |
    | RNEA-vjp | 162 (SIMD 16T (C++)) | 244 (SIMD 16T (Py)) | 1,737 (Torch 8T) | - | 19,099 (Pin (Py)) | 6,386 (frax 16T) | - | 1,214 (Articulus C++ f32) | 1,243 (Articulus Py f32) | 1,311 (Articulus Torch f32) | 1,203 (GRiD C++ f32) | 1,595 (GRiD Torch f32) | 2,537 (frax f32) | - |
    | ABA-vjp | 365 (SIMD 16T (C++)) | 441 (SIMD 16T (Py)) | 2,033 (Torch 8T) | - | 32,061 (Pin (Py)) | 9,489 (frax 16T) | - | 1,233 (Articulus C++ f32) | 1,269 (Articulus Py f32) | 1,730 (Articulus Torch f32) | 1,908 (GRiD C++ f32) | 2,765 (GRiD Torch f32) | 3,147 (frax f32) | - |

=== "4,096 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 64.5 (SIMD 16T (C++)) | 74.3 (SIMD 16T (Py)) | 122 (Torch 16T) | 217 (Pin 16T (C++)) | 270 (Pin 16T (Py)) | 6,917 (frax 16T) | 20,383 (Bard 8T) | 28.9 (Articulus C++ f32) | 29.1 (Articulus Py f32) | 31.1 (Articulus Torch f32) | 134 (GRiD C++ f32) | 140 (GRiD Torch f32) | 170 (frax f32) | 1,324 (Bard f32) |
    | ABA | 190 (SIMD 16T (C++)) | 206 (SIMD 16T (Py)) | 243 (Torch 16T) | 484 (Pin 16T (C++)) | 532 (Pin 16T (Py)) | 12,509 (frax 8T) | 28,454 (Bard 8T) | 69.9 (Articulus C++ f32) | 70.1 (Articulus Py f32) | 76.5 (Articulus Torch f32) | 290 (GRiD C++ f32) | 305 (GRiD Torch f32) | 357 (frax f32) | 3,213 (Bard f32) |
    | CRBA | 205 (SIMD 16T (C++)) | 428 (SIMD 16T (Py)) | - | 192 (Pin 16T (C++)) | 3,899 (Pin (Py)) | 8,178 (frax 8T) | 18,894 (Bard 8T) | 47.7 (Articulus C++ f32) | 48.1 (Articulus Py f32) | - | 73.3 (GRiD C++ f32) | 86.1 (GRiD Torch f32) | 187 (frax f32) | 1,244 (Bard f32) |
    | Minv | 372 (SIMD 16T (C++)) | 559 (SIMD 16T (Py)) | - | 449 (Pin 16T (C++)) | 6,385 (Pin (Py)) | 12,680 (frax 16T) | - | 235 (Articulus C++ f32) | 236 (Articulus Py f32) | - | 269 (GRiD C++ f32) | 319 (GRiD Torch f32) | 423 (frax f32) | - |
    | Constrained-ABA | 307 (SIMD 16T (C++)) | - | - | - | - | - | - | 204 (Articulus C++ f32) | - | - | - | - | - | - |
    | AG | 60.9 (SIMD 16T (C++)) | 104 (SIMD 16T (Py)) | 247 (Torch 16T) | 160 (Pin 16T (C++)) | 2,456 (Pin (Py)) | - | - | 63.8 (Articulus C++ f32) | 64.4 (Articulus Py f32) | 68.2 (Articulus Torch f32) | 1,218 (GRiD C++ f32) | 1,232 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 880 (SIMD 16T (C++)) | 1,480 (SIMD 16T (Py)) | - | 1,110 (Pin 16T (C++)) | 15,178 (Pin (Py)) | - | - | 483 (Articulus C++ f32) | 490 (Articulus Py f32) | - | 822 (GRiD C++ f32) | 869 (GRiD Torch f32) | 5,720 (frax f32) | 390,828 (Bard f32) |
    | ABA-deriv | 1,307 (SIMD 16T (C++)) | 1,899 (SIMD 16T (Py)) | - | 2,185 (Pin 16T (C++)) | 28,352 (Pin (Py)) | 1,630,483 (frax) | - | 1,054 (Articulus C++ f32) | 1,062 (Articulus Py f32) | - | 1,506 (GRiD C++ f32) | 1,545 (GRiD Torch f32) | 8,785 (frax f32) | - |
    | RNEA-vjp | 152 (SIMD 16T (C++)) | 175 (SIMD 16T (Py)) | 336 (Torch 16T) | - | 19,074 (Pin (Py)) | 30,546 (frax 8T) | - | 75.4 (Articulus C++ f32) | 76.5 (Articulus Py f32) | 80.3 (Articulus Torch f32) | 842 (GRiD C++ f32) | 1,023 (GRiD Torch f32) | 574 (frax f32) | - |
    | ABA-vjp | 347 (SIMD 16T (C++)) | 372 (SIMD 16T (Py)) | 573 (Torch 16T) | - | 32,266 (Pin (Py)) | 39,540 (frax 8T) | - | 199 (Articulus C++ f32) | 202 (Articulus Py f32) | 175 (Articulus Torch f32) | 1,811 (GRiD C++ f32) | 2,219 (GRiD Torch f32) | 867 (frax f32) | - |
<!-- bench:end headline -->

![Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos with a floating base, for 16 to 4096 robots, on every Articulus backend and Pinocchio](figures/batch-light.svg#only-light)
![Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos with a floating base, for 16 to 4096 robots, on every Articulus backend and Pinocchio](figures/batch-dark.svg#only-dark)

Time per complete batch (log scale): Pinocchio and the scalar CPU on one thread (robot by robot) and on 16 threads, SIMD on 1 and 16 threads, and CUDA. The labels give the speed-up over Pinocchio of each SIMD bar (Pinocchio on the same number of threads) and of each CUDA bar (Pinocchio on its fastest thread count; "<1×" where CUDA is slower), compute only; the hatched caps on the CUDA bars are what the end-to-end call adds to compute. Pinocchio has no VJP: in the ABA VJP row its bars are the ABA derivatives followed by the products with the cotangent.

![Heatmaps of the speed-up of the scalar CPU on 16 threads, SIMD on 16 threads, CUDA double and CUDA float over Pinocchio, per robot, algorithm and batch size](figures/speedup-light.svg#only-light)
![Heatmaps of the speed-up of the scalar CPU on 16 threads, SIMD on 16 threads, CUDA double and CUDA float over Pinocchio, per robot, algorithm and batch size](figures/speedup-dark.svg#only-dark)

Speed-up over Pinocchio running the same batch on as many threads (CUDA: on its fastest thread count), per robot, algorithm and batch size, compute only. The first column is Articulus's scalar algorithms looped over the batch the same way (no SIMD). Blue: Articulus faster; red: Pinocchio faster.

![Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot](figures/products-light.svg#only-light)
![Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot](figures/products-dark.svg#only-dark)

Matrix-free JVPs and VJPs against the dense Jacobian plus a matrix-vector product, on one robot (CPU) and on 4096 robots (SIMD, 16 threads).

![Heatmaps of frax, Bard and GRiD time over Articulus time on RNEA, ABA, CRBA, the ABA derivatives and the ABA VJP, per robot and batch size](figures/libraries-light.svg#only-light)
![Heatmaps of frax, Bard and GRiD time over Articulus time on RNEA, ABA, CRBA, the ABA derivatives and the ABA VJP, per robot and batch size](figures/libraries-dark.svg#only-dark)

frax, Bard and GRiD against Articulus on the individual algorithms: their time per robot over Articulus's, on the CPU on one thread each and on the GPU in single precision, compute only.

![Heatmaps of whole-problem times of Pinocchio, frax, Bard and GRiD over Articulus, per problem, robot and batch size](figures/problems-light.svg#only-light)
![Heatmaps of whole-problem times of Pinocchio, frax, Bard and GRiD over Articulus, per problem, robot and batch size](figures/problems-dark.svg#only-dark)

Whole problems against the other libraries on the matching backend (the same thread count, the same GPU precision): their time per batch over Articulus's, compute. Libraries with a C++ surface (`Pinocchio C++`, `GRiD C++`) and Python-only libraries (`frax`, `Bard`) are compared against Articulus C++; `GRiD Torch` is also shown against Articulus PyTorch. Contact simulation (`sim_contacts`) is left out of the heatmaps because among the other libraries only Pinocchio has contact dynamics and it runs on one thread in Python; see [its table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size, in three regimes: all surfaces GPU float32 + CPU double, all surfaces double only, and Python / PyTorch only](figures/problems-best-light.svg#only-light)
![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size, in three regimes: all surfaces GPU float32 + CPU double, all surfaces double only, and Python / PyTorch only](figures/problems-best-dark.svg#only-dark)

The same problems, best against best in three regimes: **All surfaces (GPU f32 + CPU f64)** (left; all CPU backends run in `double`), **All surfaces (double only)** (center; CPU `double` and GPU `float64`), and **Python / PyTorch only (GPU f32 + CPU f64)** (right; Python/PyTorch/JAX interfaces only, excluding C++ harnesses). Each cell shows the fastest other library over the fastest Articulus scheme; the cell border gives the Articulus scheme and surface (solid for C++, dashed for Python/PyTorch) and the small line gives the other library. As above, `sim_contacts` is omitted from the heatmap and reported in [the problem table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Two-panel bar chart of Python and PyTorch overhead over the C++ call on G1 (floating) at 1 and 1,024 robots, plotted as median excess in percent of the C++ call on a shared log axis with microsecond labels](figures/overhead-light.svg#only-light)
![Two-panel bar chart of Python and PyTorch overhead over the C++ call on G1 (floating) at 1 and 1,024 robots, plotted as median excess in percent of the C++ call on a shared log axis with microsecond labels](figures/overhead-dark.svg#only-dark)

What calling from Python adds to the C++ call on G1 (floating) in two panels (1 robot and 1,024 robots): each bar is the median excess per kind of row in % of the C++ call on a shared log axis, and its label gives that median excess in µs.

The figures are drawn by `scripts/benchmarks/make_figures.py` from the same results as the tables.

## Interpretation

- **Single-robot and batched CPU against Pinocchio.** On one robot and one thread (nominal pose), Articulus is faster on RNEA (1.95×–2.33×), ABA (1.48×–1.71×), RNEA derivatives (1.14×–1.24×), ABA derivatives (1.11×–1.25×), the inverse mass matrix (1.01×–1.22×), and centroidal dynamics (1.35×–1.88×), and ranges from 0.89× on floating Go2 to 1.27× on Panda on CRBA. Over a 4,096-robot batch on up to 16 threads, packed SIMD extends the lead over the fastest threaded Pinocchio loop to 3.03×–3.56× on RNEA, 2.31×–2.57× on ABA, 1.59×–1.98× on ABA derivatives, 2.12×–2.67× on `A_G`, 2.73×–3.26× on CMM, and 1.55×–2.02× on arm/quadruped/fixed-G1 CRBA (0.86×–0.94× on deep-tree floating G1 and Talos CRBA), and outperforms Articulus's own best threaded scalar loops by 1.57×–2.18× across dynamics, JVPs, VJPs, constrained ABA, and centroidal dynamics (1.10×–2.10× on CRBA, `Minv`, and dense RNEA/ABA derivatives).
- **CPU-to-GPU crossover and precision.** CUDA pays a fixed kernel launch cost regardless of batch size, so multi-threaded SIMD leads at small and medium batches (on G1 floating ABA at 128 robots: 201 ns/robot on SIMD 16T versus 562 ns on CUDA f32 and 1,844 ns on CUDA f64). Single-precision CUDA overtakes SIMD 16T between 512 and 2,000 robots on most algorithms (up to 4,096 on dense derivatives) and reaches 7.53×–10.33× over best Pinocchio on RNEA and 4.15×–15.39× on ABA at 4,096 robots; double-precision CUDA overtakes SIMD 16T at 4,096 robots on ABA, JVPs, ABA VJP, and centroidal derivatives, and at 1,024–4,096 on CRBA (except Panda), while SIMD 16T stays ahead on `A_G`, dense RNEA/ABA derivatives, and most `Minv` models through 4,096 robots. Across the 4,096-robot nominal rows, GPU float32 is 1.19×–5.67× faster than float64 on compute and 1.38×–2.70× faster end-to-end.
- **Matrix-free JVPs and VJPs.** Computing directional derivatives and vector-Jacobian products directly beats forming the dense Jacobian and multiplying by 1.84×–4.16× on one robot (scalar CPU) and by 2.86×–19.41× at 4,096 robots (SIMD 16T), with the largest gains on high-DoF humanoids where dense derivative matrices spill out of cache.
- **Cross-library algorithms.** Across every measured nominal compute cell, Articulus C++ is more than 5% faster in 4,024 of 4,178 frax cells (every CPU cell, and GPU rows at large batches) and in all 2,305 Bard cells, where PyTorch per-op dispatch dominates. On the GPU, frax's dense XLA products can beat Articulus on small batches (1–128 robots) for CRBA, `Minv`, and dense derivatives before Articulus takes over at 4,096 robots. Against GRiD (825 of 1,725 PyTorch cells and 751 of 1,728 C++ cells faster by >5%), per-robot generated kernels that parallelize within each robot keep GRiD ahead on small and medium GPU batches (and up to 4,096 on dense derivatives for tuned models), while Articulus's generic one-robot-per-thread kernels overtake GRiD on RNEA, ABA, and CRBA at 4,096 robots and lead on VJPs across almost every batch where GRiD's autograd builds dense Jacobians.
- **Whole problems.** Best-against-best across the six multi-library problems (120 problem × robot × batch cells across 1, 16, 128, 1,024, and 4,096 robots, compute): allowing GPU `float32` alongside `double` CPU across all surfaces, Articulus leads by more than 5% in **110 of 120 cells**, ties within 5% in 5, and trails in only 5 (`GRiD` C++ on Panda `trajopt_fd`/`trajopt_id` at 1,024–4,096 and Go2 `trajopt_id` at 1,024). Restricted to **double precision** (CPU `double` + GPU `float64`), Articulus leads by more than 5% in **114 of 120 cells**, ties within 5% in 5, and trails in only 1 (`Pinocchio` C++ on Talos `trajopt_id` at 1,024). Restricted to **Python / PyTorch / JAX interfaces only** (GPU `float32` + CPU `double`), Articulus leads by more than 5% in **103 of 120 cells**, ties within 5% in 3, and trails in 14 (`GRiD` PyTorch on Panda/Go2 `trajopt` and `frax` CPU on small-batch `ik`). On floating-base contact simulation (`sim_contacts`), Pinocchio is the only other library with contact dynamics; on one robot, Articulus C++ is 1.68× faster than Pinocchio C++ on Go2 and matches it on G1 and Talos (1.00×–1.01×; 2.19×–4.63× faster than Pinocchio Python), while batched SIMD and CUDA scale through 4,096 robots.
- **Python and PyTorch overhead.** Direct Python bindings add 0.5–6.4 µs on 1-robot CPU/SIMD calls (median 0.6%–3.0% at 1,024 robots on SIMD for value, JVP, and VJP rows; 4.9% on dense derivatives) and 0.8%–2.1% on CUDA at 1,024 robots. For `articulus.torch`, eager CPU execution carries PyTorch's fixed autograd dispatch floor (median ~43 µs for 1-robot CPU values and ~77–125 µs for CPU JVPs/VJPs), which amortizes at larger batches; on GPU, CUDA-graph capture (`torch-CUDA`) eliminates eager launch overhead, bringing single-call excess down to median ~3–5 µs for values, ~5–8 µs for JVPs, and ~35–60 µs for VJPs (and amortizing further inside multi-step CUDA-graphed GPU rollouts).
