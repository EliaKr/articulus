# Benchmarks

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-12-15
- Articulus revision: `491d465`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 14.2.0 (`-O3 -march=native`)
- Host: Intel Core Ultra 9 285K, 24 cores (8 P-cores + 16 E-cores; 1T/8T pinned to P-cores, 16T to 8P + 8E; `scaling_governor=performance`, turbo enabled)
- GPU: NVIDIA GeForce RTX 5070, compute capability 12.0 (48 SMs, 48 MB L2, persistence mode enabled)
- CUDA toolkit: 13.3.73
- CUDA launch policy: automatic batch-aware block-size selection
- Comparison libraries: Pinocchio 4.1.0, frax 0.2.0 (JAX 0.12.1), Bard 0.4.3 (PyTorch 2.14.1), GRiD 0.7.3 (launch configs autotuned on this RTX 5070 for all 8 benchmarked robot/base variants)
- Secondary hardware snapshot: Intel Core i7-10700K + RTX 3080 (`2026-12-15`) archived in `docs/benchmarks/archive/benchmarks_data_i7-10700k_rtx3080_2026-12-15.csv` (see [Cross-architecture verification](methodology.md#cross-architecture-verification-rtx-3080-vs-rtx-5070)).

## At a glance

The fastest scheme of every library on each value row, one model; every table is in [Individual algorithms](algorithms.md), the whole problems in [Whole problems](problems.md), autodiff GPU memory and JVP-vs-VJP scaling in [Autodiff memory & JVP vs VJP](ad_memory.md), and what Python/PyTorch/JAX add in [Python, PyTorch & JAX overhead](overhead.md).

<!-- bench:begin headline -->
G1 (floating), neutral pose, compute: the fastest scheme of each library and surface, ns per robot (the scheme in parentheses; GPU columns in either precision).

=== "1 robot"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Articulus CPU (JAX) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | Articulus GPU (JAX) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 966 (CPU (C++)) | 1,457 (SIMD (Py)) | 18,552 (Torch) | 4,741 (JAX) | 2,467 (Pin (C++)) | 2,188 (Pin (Py)) | 15,148 (frax) | 632,819 (Bard) | 48,312 (Articulus C++ f32) | 48,575 (Articulus Py f32) | 51,343 (Articulus Torch f32) | 51,933 (Articulus JAX f32) | 12,283 (GRiD C++ f32) | 16,416 (GRiD Torch f32) | 65,252 (frax f32) | 1,942,460 (Bard f32) |
    | ABA | 2,343 (CPU (C++)) | 4,444 (SIMD (Py)) | 22,361 (Torch) | 5,959 (JAX) | 4,163 (Pin (C++)) | 4,070 (Pin (Py)) | 19,274 (frax) | 1,301,170 (Bard) | 67,398 (Articulus C++ f32) | 67,347 (Articulus Py f32) | 69,807 (Articulus Torch f32) | 69,964 (Articulus JAX f32) | 43,030 (GRiD C++ f32) | 47,372 (GRiD Torch f32) | 100,834 (frax f32) | 5,222,980 (Bard f32) |
    | CRBA | 750 (CPU (C++)) | 3,233 (SIMD (Py)) | - | 3,827 (JAX) | 1,381 (Pin (C++)) | 2,250 (Pin (Py)) | 13,487 (frax) | 933,642 (Bard) | 65,763 (Articulus C++ f32) | 66,048 (Articulus Py f32) | - | 68,538 (Articulus JAX f32) | 10,236 (GRiD C++ f32) | 14,349 (GRiD Torch f32) | 70,310 (frax f32) | 535,227 (Bard f32) |
    | Minv | 3,093 (CPU (C++)) | 6,028 (SIMD (Py)) | - | 28,217 (JAX) | 3,020 (Pin (C++)) | 3,463 (Pin (Py)) | 20,864 (frax) | - | 140,481 (Articulus C++ f32) | 140,995 (Articulus Py f32) | - | 129,369 (Articulus JAX f32) | 26,621 (GRiD C++ f32) | 32,850 (GRiD Torch f32) | 103,407 (frax f32) | - |
    | Constrained-ABA | 4,489 (CPU (C++)) | 6,767 (SIMD (Py)) | 32,137 (Torch) | 11,937 (JAX) | - | - | - | - | 127,296 (Articulus C++ f32) | 128,080 (Articulus Py f32) | 133,448 (Articulus Torch f32) | 132,587 (Articulus JAX f32) | - | - | - | - |
    | AG | 867 (CPU (C++)) | 1,501 (SIMD (Py)) | 21,445 (Torch) | 4,832 (JAX) | 1,669 (Pin (C++)) | 1,364 (Pin (Py)) | - | - | 40,960 (Articulus C++ f32) | 41,040 (Articulus Py f32) | 45,146 (Articulus Torch f32) | 195,712 (Articulus JAX f32) | 147,589 (GRiD C++ f32) | 149,651 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 8,858 (CPU (C++)) | 10,883 (SIMD (Py)) | - | 16,894 (JAX) | 9,558 (Pin (C++)) | 9,416 (Pin (Py)) | 325,298 (frax) | 9,601,680 (Bard) | 188,001 (Articulus C++ f32) | 189,446 (Articulus Py f32) | - | 198,151 (Articulus JAX f32) | 55,630 (GRiD C++ f32) | 65,794 (GRiD Torch f32) | 194,439 (frax f32) | 12,088,900 (Bard f32) |
    | ABA-deriv | 14,089 (CPU (C++)) | 18,700 (SIMD (Py)) | - | 19,321 (JAX) | 13,990 (Pin (C++)) | 16,321 (Pin (Py)) | 410,255 (frax) | 23,039,500 (Bard) | 585,595 (Articulus C++ f32) | 590,454 (Articulus Py f32) | - | 675,727 (Articulus JAX f32) | 86,444 (GRiD C++ f32) | 92,164 (GRiD Torch f32) | 202,655 (frax f32) | - |
    | RNEA-vjp | 2,106 (CPU (C++)) | 3,723 (SIMD (Py)) | 60,070 (Torch) | 9,878 (JAX) | - | 10,900 (Pin (Py)) | 44,385 (frax) | - | 97,947 (Articulus C++ f32) | 98,402 (Articulus Py f32) | 110,801 (Articulus Torch f32) | 164,899 (Articulus JAX f32) | 58,447 (GRiD C++ f32) | 81,932 (GRiD Torch f32) | 119,163 (frax f32) | - |
    | ABA-vjp | 5,077 (CPU (C++)) | 7,971 (SIMD (Py)) | 68,962 (Torch) | 14,219 (JAX) | - | 17,937 (Pin (Py)) | 53,558 (frax) | - | 136,884 (Articulus C++ f32) | 138,973 (Articulus Py f32) | 195,858 (Articulus Torch f32) | 220,739 (Articulus JAX f32) | 116,068 (GRiD C++ f32) | 176,330 (GRiD Torch f32) | 165,007 (frax f32) | - |

=== "128 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Articulus CPU (JAX) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | Articulus GPU (JAX) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 61.0 (SIMD 16T (C++)) | 80.1 (SIMD 16T (Py)) | 270 (Torch 8T) | 95.0 (JAX 16T) | 162 (Pin 16T (C++)) | 253 (Pin 16T (Py)) | 798 (frax 16T) | 17,761 (Bard 8T) | 485 (Articulus C++ f32) | 483 (Articulus Py f32) | 529 (Articulus Torch f32) | 505 (Articulus JAX f32) | 96.0 (GRiD C++ f32) | 128 (GRiD Torch f32) | 544 (frax f32) | 15,936 (Bard f32) |
    | ABA | 149 (SIMD 16T (C++)) | 167 (SIMD 16T (Py)) | 382 (Torch 16T) | 185 (JAX 16T) | 286 (Pin 16T (C++)) | 389 (Pin 16T (Py)) | 2,323 (frax 16T) | 42,749 (Bard 8T) | 546 (Articulus C++ f32) | 545 (Articulus Py f32) | 593 (Articulus Torch f32) | 570 (Articulus JAX f32) | 380 (GRiD C++ f32) | 417 (GRiD Torch f32) | 905 (frax f32) | 42,387 (Bard f32) |
    | CRBA | 74.4 (CPU 16T (C++)) | 834 (SIMD (Py)) | - | 115 (JAX 16T) | 98.4 (Pin 16T (C++)) | 1,969 (Pin (Py)) | 1,151 (frax 16T) | 29,030 (Bard) | 622 (Articulus C++ f32) | 620 (Articulus Py f32) | - | 648 (Articulus JAX f32) | 80.1 (GRiD C++ f32) | 112 (GRiD Torch f32) | 507 (frax f32) | 7,781 (Bard f32) |
    | Minv | 188 (SIMD 16T (C++)) | 1,630 (SIMD (Py)) | - | 7,705 (JAX 16T) | 232 (Pin 16T (C++)) | 3,374 (Pin (Py)) | 2,926 (frax 16T) | - | 2,389 (Articulus C++ f32) | 2,403 (Articulus Py f32) | - | 2,552 (Articulus JAX f32) | 240 (GRiD C++ f32) | 304 (GRiD Torch f32) | 884 (frax f32) | - |
    | Constrained-ABA | 240 (SIMD 16T (C++)) | 1,486 (SIMD (Py)) | 1,705 (Torch) | 1,503 (JAX) | - | - | - | - | 1,986 (Articulus C++ f32) | 2,012 (Articulus Py f32) | 2,066 (Articulus Torch f32) | 2,222 (Articulus JAX f32) | - | - | - | - |
    | AG | 61.7 (SIMD 16T (C++)) | 146 (SIMD 16T (Py)) | 435 (Torch 16T) | 158 (JAX 16T) | 113 (Pin 16T (C++)) | 1,298 (Pin (Py)) | - | - | 443 (Articulus C++ f32) | 441 (Articulus Py f32) | 507 (Articulus Torch f32) | 1,712 (Articulus JAX f32) | 1,475 (GRiD C++ f32) | 1,507 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 334 (SIMD 16T (C++)) | 2,474 (SIMD 8T (Py)) | - | 387 (JAX 16T) | 625 (Pin 16T (C++)) | 9,435 (Pin (Py)) | 231,469 (frax 8T) | 2,562,680 (Bard 16T) | 2,874 (Articulus C++ f32) | 2,891 (Articulus Py f32) | - | 3,129 (Articulus JAX f32) | 850 (GRiD C++ f32) | 920 (GRiD Torch f32) | 6,229 (frax f32) | 374,689 (Bard f32) |
    | ABA-deriv | 612 (SIMD 16T (C++)) | 3,017 (SIMD 8T (Py)) | - | 855 (JAX 8T) | 1,030 (Pin 16T (C++)) | 16,835 (Pin (Py)) | 298,487 (frax 8T) | 7,642,700 (Bard 16T) | 9,001 (Articulus C++ f32) | 9,077 (Articulus Py f32) | - | 9,841 (Articulus JAX f32) | 1,115 (GRiD C++ f32) | 1,183 (GRiD Torch f32) | 9,121 (frax f32) | - |
    | RNEA-vjp | 150 (SIMD 16T (C++)) | 189 (SIMD 16T (Py)) | 1,529 (Torch) | 552 (JAX 8T) | - | 11,677 (Pin (Py)) | 3,544 (frax 16T) | - | 1,213 (Articulus C++ f32) | 1,210 (Articulus Py f32) | 1,251 (Articulus Torch f32) | 1,961 (Articulus JAX f32) | 874 (GRiD C++ f32) | 1,055 (GRiD Torch f32) | 1,282 (frax f32) | - |
    | ABA-vjp | 281 (SIMD 16T (C++)) | 277 (SIMD 16T (Py)) | 991 (Torch 16T) | 955 (JAX 8T) | - | 17,884 (Pin (Py)) | 5,526 (frax 16T) | - | 1,121 (Articulus C++ f32) | 1,127 (Articulus Py f32) | 1,698 (Articulus Torch f32) | 1,830 (Articulus JAX f32) | 1,386 (GRiD C++ f32) | 1,942 (GRiD Torch f32) | 1,943 (frax f32) | - |

=== "4,096 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Articulus CPU (JAX) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | Articulus GPU (JAX) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 44.4 (SIMD 16T (C++)) | 52.3 (SIMD 16T (Py)) | 97.5 (Torch 16T) | 46.1 (JAX 16T) | 151 (Pin 16T (C++)) | 229 (Pin 16T (Py)) | 1,066 (frax 16T) | 7,597 (Bard 16T) | 23.6 (Articulus C++ f32) | 23.6 (Articulus Py f32) | 25.4 (Articulus Torch f32) | 24.6 (Articulus JAX f32) | 27.0 (GRiD C++ f32) | 31.4 (GRiD Torch f32) | 102 (frax f32) | 689 (Bard f32) |
    | ABA | 114 (SIMD 16T (C++)) | 124 (SIMD 16T (Py)) | 147 (Torch 16T) | 115 (JAX 16T) | 271 (Pin 16T (C++)) | 367 (Pin 16T (Py)) | 2,636 (frax 16T) | 12,062 (Bard 16T) | 80.3 (Articulus C++ f32) | 81.0 (Articulus Py f32) | 81.7 (Articulus Torch f32) | 87.8 (Articulus JAX f32) | 146 (GRiD C++ f32) | 161 (GRiD Torch f32) | 229 (frax f32) | 1,452 (Bard f32) |
    | CRBA | 65.1 (CPU 16T (C++)) | 293 (SIMD 8T (Py)) | - | 144 (JAX 16T) | 95.0 (Pin 16T (C++)) | 2,075 (Pin (Py)) | 1,397 (frax 16T) | 8,831 (Bard 16T) | 36.9 (Articulus C++ f32) | 37.1 (Articulus Py f32) | - | 38.4 (Articulus JAX f32) | 36.9 (GRiD C++ f32) | 41.6 (GRiD Torch f32) | 103 (frax f32) | 733 (Bard f32) |
    | Minv | 151 (SIMD 16T (C++)) | 373 (SIMD 16T (Py)) | - | 4,045 (JAX 16T) | 215 (Pin 16T (C++)) | 3,495 (Pin (Py)) | 3,120 (frax 16T) | - | 138 (Articulus C++ f32) | 138 (Articulus Py f32) | - | 2,220 (Articulus JAX f32) | 132 (GRiD C++ f32) | 166 (GRiD Torch f32) | 279 (frax f32) | - |
    | Constrained-ABA | 181 (SIMD 16T (C++)) | - | - | - | - | - | - | - | 122 (Articulus C++ f32) | - | - | - | - | - | - | - |
    | AG | 45.0 (SIMD 16T (C++)) | 141 (SIMD 8T (Py)) | 237 (Torch 16T) | 164 (JAX 16T) | 104 (Pin 16T (C++)) | 1,305 (Pin (Py)) | - | - | 30.0 (Articulus C++ f32) | 30.1 (Articulus Py f32) | 33.6 (Articulus Torch f32) | 60.0 (Articulus JAX f32) | 571 (GRiD C++ f32) | 573 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 316 (SIMD 16T (C++)) | 1,489 (SIMD 16T (Py)) | - | 642 (JAX 16T) | 649 (Pin 16T (C++)) | 10,221 (Pin (Py)) | 354,033 (frax 8T) | 1,610,000 (Bard 8T) | 285 (Articulus C++ f32) | 280 (Articulus Py f32) | - | 304 (Articulus JAX f32) | 662 (GRiD C++ f32) | 700 (GRiD Torch f32) | 5,584 (frax f32) | 172,387 (Bard f32) |
    | ABA-deriv | 506 (SIMD 16T (C++)) | 1,843 (SIMD 16T (Py)) | - | 582 (JAX 16T) | 1,040 (Pin 16T (C++)) | 17,076 (Pin (Py)) | 407,363 (frax 8T) | - | 763 (Articulus C++ f32) | 773 (Articulus Py f32) | - | 860 (Articulus JAX f32) | 881 (GRiD C++ f32) | 943 (GRiD Torch f32) | 8,359 (frax f32) | - |
    | RNEA-vjp | 114 (SIMD 16T (C++)) | 140 (SIMD 16T (Py)) | 296 (Torch 16T) | 459 (JAX 8T) | - | 10,887 (Pin (Py)) | 5,613 (frax 16T) | - | 48.0 (Articulus C++ f32) | 48.4 (Articulus Py f32) | 52.5 (Articulus Torch f32) | 83.4 (Articulus JAX f32) | 679 (GRiD C++ f32) | 736 (GRiD Torch f32) | 300 (frax f32) | - |
    | ABA-vjp | 205 (SIMD 16T (C++)) | 234 (SIMD 16T (Py)) | 322 (Torch 16T) | 706 (JAX 16T) | - | 18,377 (Pin (Py)) | 8,308 (frax 16T) | - | 136 (Articulus C++ f32) | 136 (Articulus Py f32) | 163 (Articulus Torch f32) | 262 (Articulus JAX f32) | 1,051 (GRiD C++ f32) | 1,304 (GRiD Torch f32) | 570 (frax f32) | - |
<!-- bench:end headline -->

![Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos with a floating base, for 16 to 4096 robots, on every Articulus backend and Pinocchio](figures/batch-light.svg#only-light)
![Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos with a floating base, for 16 to 4096 robots, on every Articulus backend and Pinocchio](figures/batch-dark.svg#only-dark)

Time per complete batch (log scale): Pinocchio and the scalar CPU on one thread (robot by robot) and on 16 threads, SIMD on 1 and 16 threads, and CUDA. The labels give the speed-up over Pinocchio of each SIMD bar (Pinocchio on the same number of threads) and of each CUDA bar (Pinocchio on its fastest thread count; "<1×" where CUDA is slower), compute only; the hatched caps on the CUDA bars are what the end-to-end call adds to compute. Pinocchio has no VJP: in the ABA VJP row its bars are the ABA derivatives followed by the products with the cotangent.

![Heatmaps of the speed-up of the scalar CPU on 16 threads and SIMD on 16 threads over Pinocchio, per robot, algorithm and batch size](figures/speedup-light.svg#only-light)
![Heatmaps of the speed-up of the scalar CPU on 16 threads and SIMD on 16 threads over Pinocchio, per robot, algorithm and batch size](figures/speedup-dark.svg#only-dark)

Speed-up over Pinocchio running the same batch on as many threads (16 threads, float64), per robot, algorithm and batch size. The first column is Articulus's scalar algorithms looped over the batch the same way (no SIMD). Blue: Articulus faster; red: Pinocchio faster.

![Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot](figures/products-light.svg#only-light)
![Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot](figures/products-dark.svg#only-dark)

Matrix-free JVPs and VJPs against the dense Jacobian plus a matrix-vector product, on one robot (CPU) and on 4096 robots (SIMD, 16 threads).

![Heatmaps of frax, Bard and GRiD time over Articulus C++, PyTorch and JAX time on RNEA, ABA, CRBA, the ABA derivatives and the ABA VJP, per robot and batch size](figures/libraries-light.svg#only-light)
![Heatmaps of frax, Bard and GRiD time over Articulus C++, PyTorch and JAX time on RNEA, ABA, CRBA, the ABA derivatives and the ABA VJP, per robot and batch size](figures/libraries-dark.svg#only-dark)

frax, Bard and GRiD against Articulus (C++, PyTorch and JIT-compiled JAX) on the individual algorithms: their time per robot over Articulus's, on the CPU on one thread each and on the GPU in single precision, compute only.

![Heatmaps of whole-problem times of Pinocchio, frax, Bard and GRiD over Articulus, split into C++ only, Python only, PyTorch only and JAX only, per problem, robot and batch size](figures/problems-light.svg#only-light)
![Heatmaps of whole-problem times of Pinocchio, frax, Bard and GRiD over Articulus, split into C++ only, Python only, PyTorch only and JAX only, per problem, robot and batch size](figures/problems-dark.svg#only-dark)

Whole problems against the other libraries on the matching backend, grouped by surface: **C++ only** (`Pinocchio C++`, `GRiD C++` vs Articulus C++/CUDA), **Python only** (`Pinocchio Py` vs Articulus `articulus.batch`, excluding PyTorch and JAX), **PyTorch only** (`GRiD Torch`, `Bard` vs `articulus.torch`), and **JAX only** (`frax` vs `articulus.jax`). Contact simulation (`sim_contacts`) is left out of the heatmaps because among the other libraries only Pinocchio has contact dynamics; see [its table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size, across all surfaces and four per-surface regimes: C++ only, Python only, PyTorch only, and JAX only](figures/problems-best-light.svg#only-light)
![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size, across all surfaces and four per-surface regimes: C++ only, Python only, PyTorch only, and JAX only](figures/problems-best-dark.svg#only-dark)

The same problems, best against best across **Best of all surfaces (GPU f32 + CPU f64)** and four per-surface regimes: **C++ only (GPU f32 + CPU f64)**, **Python only (CPU f64, no PyTorch/JAX)**, **PyTorch only (GPU f32)**, and **JAX only (GPU f32 + CPU f64)**. Each cell shows the fastest other library over the fastest Articulus scheme within that regime; the cell border gives the Articulus scheme (solid for C++, dashed for Python/PyTorch, dotted for JAX) and the small line gives the other library. As above, `sim_contacts` is omitted from the heatmap and reported in [the problem table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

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
