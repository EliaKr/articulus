# Benchmarks

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-12-03
- Articulus revision: `2dcae36`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 14.2.0 (`-O3 -march=native`)
- Host: Intel Core Ultra 9 285K, 24 cores (8 P-cores + 16 E-cores; 1T/8T pinned to P-cores, 16T to 8P + 8E; `scaling_governor=performance`, turbo enabled)
- GPU: NVIDIA GeForce RTX 5070, compute capability 12.0 (48 SMs, 48 MB L2, persistence mode enabled)
- CUDA toolkit: 13.3.73
- CUDA launch policy: automatic batch-aware block-size selection
- Comparison libraries: Pinocchio 4.1.0, frax 0.2.0 (JAX 0.12.1), Bard 0.4.3 (PyTorch 2.14.1), GRiD 0.7.3 (launch configs autotuned on this RTX 5070 for all 8 benchmarked robot/base variants)
- Previous hardware snapshot: Intel Core i7-10700K + RTX 3080 (`2026-12-01`) archived in `docs/benchmarks/archive/benchmarks_data_i7-10700k_rtx3080_2026-12-01.csv` (see [Cross-architecture verification](methodology.md#cross-architecture-verification-rtx-3080-vs-rtx-5070)).

## At a glance

The fastest scheme of every library on each value row, one model; every table is in [Individual algorithms](algorithms.md), the whole problems in [Whole problems](problems.md), autodiff GPU memory and JVP-vs-VJP scaling in [Autodiff memory & JVP vs VJP](ad_memory.md), and what Python/PyTorch/JAX add in [Python, PyTorch & JAX overhead](overhead.md).

<!-- bench:begin headline -->
G1 (floating), neutral pose, compute: the fastest scheme of each library and surface, ns per robot (the scheme in parentheses; GPU columns in either precision).

=== "1 robot"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 985 (CPU (C++)) | 1,551 (SIMD (Py)) | 17,770 (Torch) | 2,474 (Pin (C++)) | 2,188 (Pin (Py)) | 15,148 (frax) | 632,819 (Bard) | 47,827 (Articulus C++ f32) | 48,260 (Articulus Py f32) | 51,340 (Articulus Torch f32) | 12,283 (GRiD C++ f32) | 16,416 (GRiD Torch f32) | 65,252 (frax f32) | 1,942,457 (Bard f32) |
    | ABA | 2,400 (CPU (C++)) | 4,352 (SIMD (Py)) | 21,274 (Torch) | 4,169 (Pin (C++)) | 4,070 (Pin (Py)) | 19,274 (frax) | 1,301,167 (Bard) | 65,764 (Articulus C++ f32) | 66,504 (Articulus Py f32) | 69,700 (Articulus Torch f32) | 43,030 (GRiD C++ f32) | 47,372 (GRiD Torch f32) | 100,834 (frax f32) | 5,222,976 (Bard f32) |
    | CRBA | 759 (CPU (C++)) | 3,276 (SIMD (Py)) | - | 1,378 (Pin (C++)) | 2,250 (Pin (Py)) | 13,487 (frax) | 933,642 (Bard) | 61,497 (Articulus C++ f32) | 61,890 (Articulus Py f32) | - | 10,236 (GRiD C++ f32) | 14,349 (GRiD Torch f32) | 70,309 (frax f32) | 535,227 (Bard f32) |
    | Minv | 3,002 (CPU (C++)) | 6,158 (SIMD (Py)) | - | 3,071 (Pin (C++)) | 3,463 (Pin (Py)) | 20,864 (frax) | - | 138,641 (Articulus C++ f32) | 139,571 (Articulus Py f32) | - | 26,621 (GRiD C++ f32) | 32,850 (GRiD Torch f32) | 103,407 (frax f32) | - |
    | Constrained-ABA | 4,455 (CPU (C++)) | 6,778 (SIMD (Py)) | 27,920 (Torch) | - | - | - | - | 123,754 (Articulus C++ f32) | 124,077 (Articulus Py f32) | 129,506 (Articulus Torch f32) | - | - | - | - |
    | AG | 855 (CPU (C++)) | 1,520 (SIMD (Py)) | 21,162 (Torch) | 1,658 (Pin (C++)) | 1,364 (Pin (Py)) | - | - | 40,058 (Articulus C++ f32) | 40,388 (Articulus Py f32) | 45,125 (Articulus Torch f32) | 147,589 (GRiD C++ f32) | 149,651 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 8,977 (CPU (C++)) | 11,156 (SIMD (Py)) | - | 9,617 (Pin (C++)) | 9,416 (Pin (Py)) | 325,298 (frax) | 9,601,681 (Bard) | 186,143 (Articulus C++ f32) | 187,568 (Articulus Py f32) | - | 55,630 (GRiD C++ f32) | 65,794 (GRiD Torch f32) | 194,439 (frax f32) | 12,088,887 (Bard f32) |
    | ABA-deriv | 14,080 (CPU (C++)) | 18,857 (SIMD (Py)) | - | 13,938 (Pin (C++)) | 16,321 (Pin (Py)) | 410,255 (frax) | 23,039,542 (Bard) | 581,141 (Articulus C++ f32) | 586,190 (Articulus Py f32) | - | 86,445 (GRiD C++ f32) | 92,164 (GRiD Torch f32) | 202,655 (frax f32) | - |
    | RNEA-vjp | 2,035 (CPU (C++)) | 3,824 (SIMD (Py)) | 60,960 (Torch) | - | 10,900 (Pin (Py)) | 44,385 (frax) | - | 93,064 (Articulus C++ f32) | 93,557 (Articulus Py f32) | 112,806 (Articulus Torch f32) | 58,447 (GRiD C++ f32) | 81,932 (GRiD Torch f32) | 119,163 (frax f32) | - |
    | ABA-vjp | 4,881 (CPU (C++)) | 7,909 (SIMD (Py)) | 68,245 (Torch) | - | 17,937 (Pin (Py)) | 53,558 (frax) | - | 134,345 (Articulus C++ f32) | 136,108 (Articulus Py f32) | 191,652 (Articulus Torch f32) | 116,068 (GRiD C++ f32) | 176,330 (GRiD Torch f32) | 165,007 (frax f32) | - |

=== "128 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 63.9 (SIMD 16T (C++)) | 76.9 (SIMD 16T (Py)) | 235 (Torch 16T) | 163 (Pin 16T (C++)) | 253 (Pin 16T (Py)) | 798 (frax 16T) | 17,761 (Bard 8T) | 479 (Articulus C++ f32) | 483 (Articulus Py f32) | 527 (Articulus Torch f32) | 96.0 (GRiD C++ f32) | 128 (GRiD Torch f32) | 544 (frax f32) | 15,936 (Bard f32) |
    | ABA | 148 (SIMD 16T (C++)) | 159 (SIMD 16T (Py)) | 326 (Torch 16T) | 285 (Pin 16T (C++)) | 389 (Pin 16T (Py)) | 2,323 (frax 16T) | 42,749 (Bard 8T) | 532 (Articulus C++ f32) | 539 (Articulus Py f32) | 584 (Articulus Torch f32) | 380 (GRiD C++ f32) | 417 (GRiD Torch f32) | 905 (frax f32) | 42,387 (Bard f32) |
    | CRBA | 73.8 (CPU 16T (C++)) | 789 (SIMD (Py)) | - | 98.4 (Pin 16T (C++)) | 1,969 (Pin (Py)) | 1,151 (frax 16T) | 29,030 (Bard) | 609 (Articulus C++ f32) | 603 (Articulus Py f32) | - | 80.1 (GRiD C++ f32) | 112 (GRiD Torch f32) | 507 (frax f32) | 7,781 (Bard f32) |
    | Minv | 188 (SIMD 16T (C++)) | 1,652 (SIMD (Py)) | - | 228 (Pin 16T (C++)) | 3,374 (Pin (Py)) | 2,926 (frax 16T) | - | 2,381 (Articulus C++ f32) | 2,379 (Articulus Py f32) | - | 240 (GRiD C++ f32) | 304 (GRiD Torch f32) | 884 (frax f32) | - |
    | Constrained-ABA | 240 (SIMD 16T (C++)) | 1,502 (SIMD (Py)) | 1,674 (Torch) | - | - | - | - | 1,973 (Articulus C++ f32) | 1,947 (Articulus Py f32) | 2,035 (Articulus Torch f32) | - | - | - | - |
    | AG | 65.7 (SIMD 16T (C++)) | 183 (SIMD 8T (Py)) | 399 (Torch 16T) | 111 (Pin 16T (C++)) | 1,298 (Pin (Py)) | - | - | 435 (Articulus C++ f32) | 441 (Articulus Py f32) | 497 (Articulus Torch f32) | 1,475 (GRiD C++ f32) | 1,507 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 342 (SIMD 16T (C++)) | 3,094 (SIMD (Py)) | - | 630 (Pin 16T (C++)) | 9,435 (Pin (Py)) | 231,469 (frax 8T) | 2,562,682 (Bard 16T) | 2,842 (Articulus C++ f32) | 2,874 (Articulus Py f32) | - | 850 (GRiD C++ f32) | 920 (GRiD Torch f32) | 6,229 (frax f32) | 374,689 (Bard f32) |
    | ABA-deriv | 602 (SIMD 16T (C++)) | 3,297 (SIMD 16T (Py)) | - | 1,027 (Pin 16T (C++)) | 16,835 (Pin (Py)) | 298,487 (frax 8T) | 7,642,703 (Bard 16T) | 8,987 (Articulus C++ f32) | 9,039 (Articulus Py f32) | - | 1,115 (GRiD C++ f32) | 1,183 (GRiD Torch f32) | 9,121 (frax f32) | - |
    | RNEA-vjp | 149 (SIMD 16T (C++)) | 180 (SIMD 16T (Py)) | 726 (Torch 16T) | - | 11,677 (Pin (Py)) | 3,544 (frax 16T) | - | 1,170 (Articulus C++ f32) | 1,172 (Articulus Py f32) | 1,266 (Articulus Torch f32) | 874 (GRiD C++ f32) | 1,055 (GRiD Torch f32) | 1,282 (frax f32) | - |
    | ABA-vjp | 280 (SIMD 16T (C++)) | 300 (SIMD 16T (Py)) | 902 (Torch 16T) | - | 17,884 (Pin (Py)) | 5,526 (frax 16T) | - | 1,093 (Articulus C++ f32) | 1,105 (Articulus Py f32) | 1,694 (Articulus Torch f32) | 1,386 (GRiD C++ f32) | 1,942 (GRiD Torch f32) | 1,943 (frax f32) | - |

=== "4,096 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 45.2 (SIMD 16T (C++)) | 51.7 (SIMD 16T (Py)) | 122 (Torch 16T) | 151 (Pin 16T (C++)) | 229 (Pin 16T (Py)) | 1,066 (frax 16T) | 7,597 (Bard 16T) | 23.1 (Articulus C++ f32) | 23.4 (Articulus Py f32) | 25.4 (Articulus Torch f32) | 27.0 (GRiD C++ f32) | 31.4 (GRiD Torch f32) | 102 (frax f32) | 689 (Bard f32) |
    | ABA | 115 (SIMD 16T (C++)) | 150 (SIMD 16T (Py)) | 148 (Torch 16T) | 270 (Pin 16T (C++)) | 367 (Pin 16T (Py)) | 2,636 (frax 16T) | 12,062 (Bard 16T) | 79.4 (Articulus C++ f32) | 79.5 (Articulus Py f32) | 81.7 (Articulus Torch f32) | 146 (GRiD C++ f32) | 161 (GRiD Torch f32) | 229 (frax f32) | 1,452 (Bard f32) |
    | CRBA | 64.3 (CPU 16T (C++)) | 318 (SIMD 16T (Py)) | - | 94.8 (Pin 16T (C++)) | 2,075 (Pin (Py)) | 1,397 (frax 16T) | 8,831 (Bard 16T) | 35.9 (Articulus C++ f32) | 35.8 (Articulus Py f32) | - | 36.9 (GRiD C++ f32) | 41.6 (GRiD Torch f32) | 103 (frax f32) | 733 (Bard f32) |
    | Minv | 152 (SIMD 16T (C++)) | 345 (SIMD 16T (Py)) | - | 210 (Pin 16T (C++)) | 3,495 (Pin (Py)) | 3,120 (frax 16T) | - | 138 (Articulus C++ f32) | 138 (Articulus Py f32) | - | 132 (GRiD C++ f32) | 166 (GRiD Torch f32) | 279 (frax f32) | - |
    | Constrained-ABA | 182 (SIMD 16T (C++)) | - | - | - | - | - | - | 119 (Articulus C++ f32) | - | - | - | - | - | - |
    | AG | 45.9 (SIMD 16T (C++)) | 121 (SIMD 16T (Py)) | 243 (Torch 8T) | 104 (Pin 16T (C++)) | 1,305 (Pin (Py)) | - | - | 30.1 (Articulus C++ f32) | 30.3 (Articulus Py f32) | 33.4 (Articulus Torch f32) | 571 (GRiD C++ f32) | 573 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 359 (SIMD 16T (C++)) | 1,424 (SIMD 16T (Py)) | - | 667 (Pin 16T (C++)) | 10,221 (Pin (Py)) | 354,033 (frax 8T) | 1,609,996 (Bard 8T) | 277 (Articulus C++ f32) | 279 (Articulus Py f32) | - | 662 (GRiD C++ f32) | 700 (GRiD Torch f32) | 5,584 (frax f32) | 172,387 (Bard f32) |
    | ABA-deriv | 521 (SIMD 16T (C++)) | 1,759 (SIMD 16T (Py)) | - | 1,059 (Pin 16T (C++)) | 17,076 (Pin (Py)) | 407,363 (frax 8T) | - | 772 (Articulus C++ f32) | 772 (Articulus Py f32) | - | 881 (GRiD C++ f32) | 943 (GRiD Torch f32) | 8,359 (frax f32) | - |
    | RNEA-vjp | 106 (SIMD 16T (C++)) | 129 (SIMD 16T (Py)) | 281 (Torch 16T) | - | 10,887 (Pin (Py)) | 5,613 (frax 16T) | - | 47.0 (Articulus C++ f32) | 47.3 (Articulus Py f32) | 52.7 (Articulus Torch f32) | 679 (GRiD C++ f32) | 736 (GRiD Torch f32) | 300 (frax f32) | - |
    | ABA-vjp | 204 (SIMD 16T (C++)) | 227 (SIMD 16T (Py)) | 312 (Torch 16T) | - | 18,377 (Pin (Py)) | 8,308 (frax 16T) | - | 133 (Articulus C++ f32) | 133 (Articulus Py f32) | 159 (Articulus Torch f32) | 1,051 (GRiD C++ f32) | 1,304 (GRiD Torch f32) | 570 (frax f32) | - |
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

![Heatmaps of frax, Bard and GRiD time over Articulus C++, PyTorch and JAX time on RNEA, ABA, CRBA, the ABA derivatives and the ABA VJP, per robot and batch size](figures/libraries-light.svg#only-light)
![Heatmaps of frax, Bard and GRiD time over Articulus C++, PyTorch and JAX time on RNEA, ABA, CRBA, the ABA derivatives and the ABA VJP, per robot and batch size](figures/libraries-dark.svg#only-dark)

frax, Bard and GRiD against Articulus (C++, PyTorch and JIT-compiled JAX) on the individual algorithms: their time per robot over Articulus's, on the CPU on one thread each and on the GPU in single precision, compute only.

![Heatmaps of whole-problem times of Pinocchio, frax, Bard and GRiD over Articulus, split into C++ only, Python only, PyTorch only and JAX only, per problem, robot and batch size](figures/problems-light.svg#only-light)
![Heatmaps of whole-problem times of Pinocchio, frax, Bard and GRiD over Articulus, split into C++ only, Python only, PyTorch only and JAX only, per problem, robot and batch size](figures/problems-dark.svg#only-dark)

Whole problems against the other libraries on the matching backend, grouped by surface: **C++ only** (`Pinocchio C++`, `GRiD C++` vs Articulus C++/CUDA), **Python only** (`Pinocchio Py` vs Articulus `articulus.batch`, excluding PyTorch and JAX), **PyTorch only** (`GRiD Torch`, `Bard` vs `articulus.torch`), and **JAX only** (`frax` vs `articulus.jax`). Contact simulation (`sim_contacts`) is left out of the heatmaps because among the other libraries only Pinocchio has contact dynamics; see [its table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size, in four surface regimes: C++ only, Python only, PyTorch only, and JAX only](figures/problems-best-light.svg#only-light)
![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size, in four surface regimes: C++ only, Python only, PyTorch only, and JAX only](figures/problems-best-dark.svg#only-dark)

The same problems, best against best in four surface regimes: **C++ only (GPU f32 + CPU f64)**, **Python only (CPU f64, no PyTorch/JAX)**, **PyTorch only (GPU f32)**, and **JAX only (GPU f32 + CPU f64)**. Each cell shows the fastest other library over the fastest Articulus scheme within that surface; the cell border gives the Articulus scheme (solid for C++, dashed for Python/PyTorch, dotted for JAX) and the small line gives the other library. As above, `sim_contacts` is omitted from the heatmap and reported in [the problem table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Two-panel bar chart of Python, PyTorch and JAX overhead over the C++ call on G1 (floating) at 1 and 1,024 robots, plotted as median excess in percent of the C++ call on a shared log axis with microsecond labels](figures/overhead-light.svg#only-light)
![Two-panel bar chart of Python, PyTorch and JAX overhead over the C++ call on G1 (floating) at 1 and 1,024 robots, plotted as median excess in percent of the C++ call on a shared log axis with microsecond labels](figures/overhead-dark.svg#only-dark)

What calling from Python, PyTorch (`articulus.torch`) and JIT-compiled JAX (`articulus.jax`) adds to the C++ call on G1 (floating) in two panels (1 robot and 1,024 robots): each bar is the median excess per kind of row in % of the C++ call on a shared log axis, and its label gives that median excess in µs.

The figures are drawn by `scripts/benchmarks/make_figures.py` from the same results as the tables.

## Interpretation

- **Single-robot and batched CPU against Pinocchio.** On one robot and one thread (nominal pose), Articulus is faster on RNEA (2.28×–2.77×), ABA (1.72×–2.03×), CRBA (1.43×–2.20×), and centroidal dynamics (1.64×–2.01× on `A_G`, 1.94×–2.60× on CMM), and ranges from 0.99×–1.35× on RNEA derivatives, 0.98×–1.19× on ABA derivatives, and 0.85×–1.42× on `Minv`. Over a 4,096-robot batch on up to 16 threads, packed SIMD extends the lead over the fastest threaded Pinocchio loop to 3.26×–4.42× on RNEA, 2.27×–2.78× on ABA, 1.55×–2.78× on RNEA derivatives, 1.85×–2.24× on ABA derivatives, 1.05×–1.59× on `Minv`, 2.10×–2.81× on `A_G`, 2.53×–3.43× on CMM, and 1.17×–1.54× on arm/quadruped/G1 CRBA (0.75×–0.86× on deep-tree Talos CRBA).
- **CPU-to-GPU crossover and precision.** CUDA pays a fixed kernel launch cost regardless of batch size, so multi-threaded SIMD leads at small and medium batches (on G1 floating ABA at 128 robots: 148 ns/robot on SIMD 16T versus 532 ns on CUDA f32 and 3,273 ns on CUDA f64). Single-precision CUDA overtakes SIMD 16T between 512 and 2,000 robots on most algorithms (up to 4,096 on dense derivatives) and reaches 5.81×–6.84× over best Pinocchio on RNEA and 2.00×–7.17× on ABA at 4,096 robots; on this RTX 5070 (48 SMs, 48 MB L2), `CUDA-f32` is up to 4.54× faster than `CUDA-f64` on compute (up to 3.16× end-to-end) at 4,096 robots, while `SIMD-16T` on the 285K stays competitive or ahead of `CUDA-f64` through 4,096 robots on several dense derivative and centroidal rows.
- **Matrix-free JVPs and VJPs.** Computing directional derivatives and vector-Jacobian products directly beats forming the dense Jacobian and multiplying by 2.06×–5.67× on one robot (scalar CPU) and by 3.00×–25.04× at 4,096 robots (SIMD 16T), with the largest gains on high-DoF humanoids where dense derivative matrices spill out of cache.
- **Cross-library algorithms.** Across individual algorithms, Articulus C++ leads `frax` on every CPU cell and on large-batch GPU rows, and leads `Bard` across every measured cell. Comparing JAX-to-JAX (`articulus.jax` under `jax.jit` vs `frax`), XLA FFI dispatches directly into Articulus's C++ SIMD and CUDA kernels—including analytical dense derivatives and matrix-free JVPs/VJPs—avoiding XLA's tracing overhead through per-joint loops and dense Cholesky factorizations. Against GRiD, per-robot generated kernels that parallelize within each robot keep GRiD ahead on small and medium GPU batches, while Articulus's generic one-robot-per-thread kernels lead at 4,096 robots across 58/72 `f32` cells (median 2.25×) and all 72/72 `f64` cells (median 5.51×), and lead on VJPs across almost every batch where GRiD's autograd builds dense Jacobians.
- **Whole problems (split by surface).** Comparing each ecosystem on its own surface clarifies where framework dispatch ends and kernel performance begins:
  - **C++ only:** Articulus C++/CUDA leads `Pinocchio C++` across CPU batches and leads `GRiD C++` on large-batch GPU rollouts, `bptt`, `ik`, and `trajopt` (with `GRiD C++` ahead on small-to-medium GPU batches of `sim` and `trajopt`).
  - **Python only (no PyTorch/JAX):** `articulus.batch` SIMD and scalar loops scale cleanly across threads and beat `Pinocchio` Python across every robot and batch size.
  - **PyTorch only:** CUDA-graph-captured `articulus.torch` leads `Bard` across every cell and overtakes `GRiD Torch` at large batches and on autodiff problems (`bptt`, `ik`) where GRiD's autograd falls back to eager execution.
  - **JAX only:** End-to-end `jax.jit` + `jax.lax.scan` over `articulus.jax` XLA FFI compares directly against `frax` on both CPU and GPU without leaving JAX, combining Articulus's native SIMD/CUDA kernels and $O(n_v)$ analytical VJPs with XLA GPU command buffers.
  - On floating-base contact simulation (`sim_contacts`), Pinocchio is the only other library with contact dynamics; on one robot, Articulus C++ beats Pinocchio C++ on all three robots (1.40× on Go2, 1.04× on G1, 1.09× on Talos; 1.52×–2.60× faster than Pinocchio Python), while batched SIMD, CUDA, and JAX scale through 4,096 robots.
- **Python, PyTorch, and JAX overhead.** Direct Python bindings add sub-microsecond to low-microsecond overhead on 1-robot CPU/SIMD calls (amortizing to low single-digit percent at 1,024 robots on SIMD and CUDA). For `articulus.torch`, eager CPU execution carries PyTorch's fixed autograd dispatch floor, which amortizes at larger batches; on GPU, CUDA-graph capture (`torch-CUDA`) eliminates eager launch overhead and amortizes further inside multi-step CUDA-graphed GPU rollouts. For `articulus.jax`, JIT-compiled XLA FFI calls (`jax-CPU`, `jax-CUDA`) incur XLA's fixed host-dispatch floor on single-op calls (amortizing at larger batches) and fuse into single XLA executables / GPU command buffers inside `jax.lax.scan` rollouts.
