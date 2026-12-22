# Benchmarks

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-12-21
- Articulus revision: `1beb452`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 14.2.0 (`-O3 -march=native`)
- Host: Intel Core Ultra 9 285K, 24 cores (8 P-cores + 16 E-cores; 1T/8T pinned to P-cores, 16T to 8P + 8E; `scaling_governor=performance`, turbo enabled)
- GPU: NVIDIA GeForce RTX 5070, compute capability 12.0 (48 SMs, 48 MB L2, persistence mode enabled)
- CUDA toolkit: 13.3.73
- CUDA launch policy: automatic multi-regime selection (`WarpPerItem`, `BlockPerItem`, `ThreadPerItem`)
- Comparison libraries: Pinocchio 4.1.0, frax 0.2.0 (JAX 0.12.1), Bard 0.4.3 (PyTorch 2.14.1), GRiD 0.7.3 (launch configs autotuned on this RTX 5070 for all 8 benchmarked robot/base variants)
- Secondary hardware snapshot: Intel Core i7-10700K + RTX 3080 (`2026-12-18`) archived in `docs/benchmarks/archive/benchmarks_data_i7-10700k_rtx3080_2026-12-18.csv` (see [Cross-architecture verification](methodology.md#cross-architecture-verification-rtx-3080-vs-rtx-5070)).

## At a glance

The fastest scheme of every library on each value row, one model; every table is in [Individual algorithms](algorithms.md), the whole problems in [Whole problems](problems.md), autodiff GPU memory and JVP-vs-VJP scaling in [Autodiff memory & JVP vs VJP](ad_memory.md), and what Python/PyTorch/JAX add in [Python, PyTorch & JAX overhead](overhead.md).

<!-- bench:begin headline -->
G1 (floating), neutral pose, compute: the fastest scheme of each library and surface, ns per robot (the scheme in parentheses; GPU columns in either precision).

=== "1 robot"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Articulus CPU (JAX) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | Articulus GPU (JAX) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 949 (CPU (C++)) | 1,420 (SIMD (Py)) | 17,837 (Torch) | 4,751 (JAX) | 2,465 (Pin (C++)) | 2,188 (Pin (Py)) | 15,148 (frax) | 632,819 (Bard) | 14,727 (Articulus C++ f32) | 14,720 (Articulus Py f32) | 18,468 (Articulus Torch f32) | 17,714 (Articulus JAX f32) | 12,283 (GRiD C++ f32) | 16,416 (GRiD Torch f32) | 65,252 (frax f32) | 1,942,460 (Bard f32) |
    | ABA | 2,270 (CPU (C++)) | 4,199 (SIMD (Py)) | 20,990 (Torch) | 5,969 (JAX) | 4,149 (Pin (C++)) | 4,070 (Pin (Py)) | 19,274 (frax) | 1,301,170 (Bard) | 28,442 (Articulus C++ f32) | 28,829 (Articulus Py f32) | 30,797 (Articulus Torch f32) | 31,054 (Articulus JAX f32) | 43,030 (GRiD C++ f32) | 47,372 (GRiD Torch f32) | 100,834 (frax f32) | 5,222,980 (Bard f32) |
    | CRBA | 759 (CPU (C++)) | 3,217 (SIMD (Py)) | - | 3,794 (JAX) | 1,380 (Pin (C++)) | 2,250 (Pin (Py)) | 13,487 (frax) | 933,642 (Bard) | 13,933 (Articulus C++ f32) | 13,896 (Articulus Py f32) | - | 17,108 (Articulus JAX f32) | 10,236 (GRiD C++ f32) | 14,349 (GRiD Torch f32) | 70,310 (frax f32) | 535,227 (Bard f32) |
    | Minv | 3,123 (CPU (C++)) | 6,129 (SIMD (Py)) | - | 6,074 (JAX) | 2,942 (Pin (C++)) | 3,463 (Pin (Py)) | 20,864 (frax) | - | 34,451 (Articulus C++ f32) | 34,659 (Articulus Py f32) | - | 37,328 (Articulus JAX f32) | 26,621 (GRiD C++ f32) | 32,850 (GRiD Torch f32) | 103,407 (frax f32) | - |
    | Constrained-ABA | 4,455 (CPU (C++)) | 6,780 (SIMD (Py)) | 31,059 (Torch) | 12,119 (JAX) | - | - | - | - | 63,754 (Articulus C++ f32) | 63,787 (Articulus Py f32) | 69,700 (Articulus Torch f32) | 66,779 (Articulus JAX f32) | - | - | - | - |
    | AG | 845 (CPU (C++)) | 1,416 (SIMD (Py)) | 20,363 (Torch) | 4,243 (JAX) | 1,659 (Pin (C++)) | 1,364 (Pin (Py)) | - | - | 11,106 (Articulus C++ f32) | 11,079 (Articulus Py f32) | 16,432 (Articulus Torch f32) | 20,084 (Articulus JAX f32) | 147,589 (GRiD C++ f32) | 149,651 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 8,326 (CPU (C++)) | 11,021 (SIMD (Py)) | - | 13,788 (JAX) | 9,580 (Pin (C++)) | 9,416 (Pin (Py)) | 325,298 (frax) | 9,601,680 (Bard) | 28,649 (Articulus C++ f32) | 28,536 (Articulus Py f32) | - | 31,275 (Articulus JAX f32) | 55,630 (GRiD C++ f32) | 65,794 (GRiD Torch f32) | 194,439 (frax f32) | 12,088,900 (Bard f32) |
    | ABA-deriv | 13,678 (CPU (C++)) | 19,875 (SIMD (Py)) | - | 19,871 (JAX) | 13,939 (Pin (C++)) | 16,321 (Pin (Py)) | 410,255 (frax) | 23,039,500 (Bard) | 75,275 (Articulus C++ f32) | 75,909 (Articulus Py f32) | - | 78,701 (Articulus JAX f32) | 86,444 (GRiD C++ f32) | 92,164 (GRiD Torch f32) | 202,655 (frax f32) | - |
    | RNEA-vjp | 2,023 (CPU (C++)) | 3,687 (SIMD (Py)) | 57,670 (Torch) | 11,139 (JAX) | - | 10,900 (Pin (Py)) | 44,385 (frax) | - | 28,135 (Articulus C++ f32) | 28,363 (Articulus Py f32) | 38,950 (Articulus Torch f32) | 47,971 (Articulus JAX f32) | 58,447 (GRiD C++ f32) | 81,932 (GRiD Torch f32) | 119,163 (frax f32) | - |
    | ABA-vjp | 4,747 (CPU (C++)) | 8,140 (SIMD (Py)) | 66,558 (Torch) | 17,011 (JAX) | - | 17,937 (Pin (Py)) | 53,558 (frax) | - | 57,374 (Articulus C++ f32) | 58,062 (Articulus Py f32) | 73,799 (Articulus Torch f32) | 82,093 (Articulus JAX f32) | 116,068 (GRiD C++ f32) | 176,330 (GRiD Torch f32) | 165,007 (frax f32) | - |

=== "128 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Articulus CPU (JAX) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | Articulus GPU (JAX) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 62.2 (SIMD 16T (C++)) | 76.2 (SIMD 16T (Py)) | 269 (Torch 16T) | 93.0 (JAX 16T) | 162 (Pin 16T (C++)) | 253 (Pin 16T (Py)) | 798 (frax 16T) | 17,761 (Bard 8T) | 122 (Articulus C++ f32) | 122 (Articulus Py f32) | 176 (Articulus Torch f32) | 146 (Articulus JAX f32) | 96.0 (GRiD C++ f32) | 128 (GRiD Torch f32) | 544 (frax f32) | 15,936 (Bard f32) |
    | ABA | 146 (SIMD 16T (C++)) | 161 (SIMD 16T (Py)) | 355 (Torch 16T) | 182 (JAX 16T) | 283 (Pin 16T (C++)) | 389 (Pin 16T (Py)) | 2,323 (frax 16T) | 42,749 (Bard 8T) | 266 (Articulus C++ f32) | 266 (Articulus Py f32) | 319 (Articulus Torch f32) | 291 (Articulus JAX f32) | 380 (GRiD C++ f32) | 417 (GRiD Torch f32) | 905 (frax f32) | 42,387 (Bard f32) |
    | CRBA | 74.9 (CPU 16T (C++)) | 879 (SIMD (Py)) | - | 111 (JAX 16T) | 98.0 (Pin 16T (C++)) | 1,969 (Pin (Py)) | 1,151 (frax 16T) | 29,030 (Bard) | 117 (Articulus C++ f32) | 117 (Articulus Py f32) | - | 137 (Articulus JAX f32) | 80.1 (GRiD C++ f32) | 112 (GRiD Torch f32) | 507 (frax f32) | 7,781 (Bard f32) |
    | Minv | 192 (SIMD 16T (C++)) | 1,637 (SIMD (Py)) | - | 220 (JAX 16T) | 231 (Pin 16T (C++)) | 3,374 (Pin (Py)) | 2,926 (frax 16T) | - | 283 (Articulus C++ f32) | 285 (Articulus Py f32) | - | 310 (Articulus JAX f32) | 240 (GRiD C++ f32) | 304 (GRiD Torch f32) | 884 (frax f32) | - |
    | Constrained-ABA | 242 (SIMD 16T (C++)) | 1,520 (SIMD (Py)) | 1,691 (Torch) | 1,527 (JAX) | - | - | - | - | 575 (Articulus C++ f32) | 584 (Articulus Py f32) | 639 (Articulus Torch f32) | 608 (Articulus JAX f32) | - | - | - | - |
    | AG | 62.2 (SIMD 16T (C++)) | 140 (SIMD 16T (Py)) | 412 (Torch 16T) | 154 (JAX 16T) | 111 (Pin 16T (C++)) | 1,298 (Pin (Py)) | - | - | 94.6 (Articulus C++ f32) | 94.5 (Articulus Py f32) | 160 (Articulus Torch f32) | 142 (Articulus JAX f32) | 1,475 (GRiD C++ f32) | 1,507 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 345 (SIMD 16T (C++)) | 2,935 (SIMD 8T (Py)) | - | 402 (JAX 16T) | 623 (Pin 16T (C++)) | 9,435 (Pin (Py)) | 231,469 (frax 8T) | 2,562,680 (Bard 16T) | 257 (Articulus C++ f32) | 257 (Articulus Py f32) | - | 276 (Articulus JAX f32) | 850 (GRiD C++ f32) | 920 (GRiD Torch f32) | 6,229 (frax f32) | 374,689 (Bard f32) |
    | ABA-deriv | 617 (SIMD 16T (C++)) | 3,225 (SIMD 16T (Py)) | - | 858 (JAX 8T) | 1,031 (Pin 16T (C++)) | 16,835 (Pin (Py)) | 298,487 (frax 8T) | 7,642,700 (Bard 16T) | 617 (Articulus C++ f32) | 618 (Articulus Py f32) | - | 646 (Articulus JAX f32) | 1,115 (GRiD C++ f32) | 1,183 (GRiD Torch f32) | 9,121 (frax f32) | - |
    | RNEA-vjp | 144 (SIMD 16T (C++)) | 203 (SIMD 16T (Py)) | 873 (Torch 8T) | 568 (JAX 8T) | - | 11,677 (Pin (Py)) | 3,544 (frax 16T) | - | 227 (Articulus C++ f32) | 227 (Articulus Py f32) | 353 (Articulus Torch f32) | 414 (Articulus JAX f32) | 874 (GRiD C++ f32) | 1,055 (GRiD Torch f32) | 1,282 (frax f32) | - |
    | ABA-vjp | 273 (SIMD 16T (C++)) | 327 (SIMD 16T (Py)) | 909 (Torch 16T) | 706 (JAX 8T) | - | 17,884 (Pin (Py)) | 5,526 (frax 16T) | - | 506 (Articulus C++ f32) | 512 (Articulus Py f32) | 690 (Articulus Torch f32) | 762 (Articulus JAX f32) | 1,386 (GRiD C++ f32) | 1,942 (GRiD Torch f32) | 1,943 (frax f32) | - |

=== "4,096 robots"

    | Row | Articulus CPU (C++) | Articulus CPU (Py) | Articulus CPU (Torch) | Articulus CPU (JAX) | Pinocchio (C++) | Pinocchio (Py) | frax CPU | Bard CPU | Articulus GPU (C++) | Articulus GPU (Py) | Articulus GPU (Torch) | Articulus GPU (JAX) | GRiD (C++) | GRiD (Torch) | frax GPU | Bard GPU |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 42.6 (SIMD 16T (C++)) | 52.0 (SIMD 16T (Py)) | 93.4 (Torch 16T) | 44.9 (JAX 16T) | 151 (Pin 16T (C++)) | 229 (Pin 16T (Py)) | 1,066 (frax 16T) | 7,597 (Bard 16T) | 23.6 (Articulus C++ f32) | 23.5 (Articulus Py f32) | 25.5 (Articulus Torch f32) | 24.4 (Articulus JAX f32) | 27.0 (GRiD C++ f32) | 31.4 (GRiD Torch f32) | 102 (frax f32) | 689 (Bard f32) |
    | ABA | 114 (SIMD 16T (C++)) | 137 (SIMD 16T (Py)) | 148 (Torch 16T) | 115 (JAX 16T) | 270 (Pin 16T (C++)) | 367 (Pin 16T (Py)) | 2,636 (frax 16T) | 12,062 (Bard 16T) | 80.0 (Articulus C++ f32) | 80.1 (Articulus Py f32) | 81.7 (Articulus Torch f32) | 83.2 (Articulus JAX f32) | 146 (GRiD C++ f32) | 161 (GRiD Torch f32) | 229 (frax f32) | 1,452 (Bard f32) |
    | CRBA | 66.0 (CPU 16T (C++)) | 358 (SIMD 8T (Py)) | - | 144 (JAX 8T) | 95.1 (Pin 16T (C++)) | 2,075 (Pin (Py)) | 1,397 (frax 16T) | 8,831 (Bard 16T) | 35.9 (Articulus C++ f32) | 36.0 (Articulus Py f32) | - | 37.7 (Articulus JAX f32) | 36.9 (GRiD C++ f32) | 41.6 (GRiD Torch f32) | 103 (frax f32) | 733 (Bard f32) |
    | Minv | 152 (SIMD 16T (C++)) | 402 (SIMD 16T (Py)) | - | 209 (JAX 16T) | 210 (Pin 16T (C++)) | 3,495 (Pin (Py)) | 3,120 (frax 16T) | - | 173 (Articulus C++ f32) | 174 (Articulus Py f32) | - | 193 (Articulus JAX f32) | 132 (GRiD C++ f32) | 166 (GRiD Torch f32) | 279 (frax f32) | - |
    | Constrained-ABA | 184 (SIMD 16T (C++)) | - | - | - | - | - | - | - | 122 (Articulus C++ f32) | - | - | - | - | - | - | - |
    | AG | 43.7 (SIMD 16T (C++)) | 123 (SIMD 16T (Py)) | 249 (Torch 8T) | 144 (JAX 16T) | 104 (Pin 16T (C++)) | 1,305 (Pin (Py)) | - | - | 17.1 (Articulus C++ f32) | 17.1 (Articulus Py f32) | 20.1 (Articulus Torch f32) | 18.6 (Articulus JAX f32) | 571 (GRiD C++ f32) | 573 (GRiD Torch f32) | - | - |
    | RNEA-deriv | 320 (SIMD 16T (C++)) | 1,411 (SIMD 16T (Py)) | - | 717 (JAX 16T) | 660 (Pin 16T (C++)) | 10,221 (Pin (Py)) | 354,033 (frax 8T) | 1,610,000 (Bard 8T) | 135 (Articulus C++ f32) | 135 (Articulus Py f32) | - | 145 (Articulus JAX f32) | 662 (GRiD C++ f32) | 700 (GRiD Torch f32) | 5,584 (frax f32) | 172,387 (Bard f32) |
    | ABA-deriv | 522 (SIMD 16T (C++)) | 1,951 (SIMD 16T (Py)) | - | 724 (JAX 16T) | 1,055 (Pin 16T (C++)) | 17,076 (Pin (Py)) | 407,363 (frax 8T) | - | 542 (Articulus C++ f32) | 541 (Articulus Py f32) | - | 632 (Articulus JAX f32) | 881 (GRiD C++ f32) | 943 (GRiD Torch f32) | 8,359 (frax f32) | - |
    | RNEA-vjp | 106 (SIMD 16T (C++)) | 131 (SIMD 16T (Py)) | 252 (Torch 16T) | 382 (JAX 16T) | - | 10,887 (Pin (Py)) | 5,613 (frax 16T) | - | 45.0 (Articulus C++ f32) | 44.9 (Articulus Py f32) | 62.6 (Articulus Torch f32) | 66.4 (Articulus JAX f32) | 679 (GRiD C++ f32) | 736 (GRiD Torch f32) | 300 (frax f32) | - |
    | ABA-vjp | 201 (SIMD 16T (C++)) | 228 (SIMD 16T (Py)) | 317 (Torch 16T) | 524 (JAX 16T) | - | 18,377 (Pin (Py)) | 8,308 (frax 16T) | - | 132 (Articulus C++ f32) | 132 (Articulus Py f32) | 159 (Articulus Torch f32) | 175 (Articulus JAX f32) | 1,051 (GRiD C++ f32) | 1,304 (GRiD Torch f32) | 570 (frax f32) | - |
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

- **Single-robot and batched CPU against Pinocchio.** On one robot and one thread (nominal pose), Articulus is faster on RNEA (2.33×–2.79×), ABA (1.73×–2.13×), CRBA (1.43×–2.20×), and centroidal dynamics (1.68×–2.03× on `A_G`, 1.93×–2.61× on CMM), and ranges from 1.04×–1.48× on RNEA derivatives, 1.02×–1.26× on ABA derivatives, and 0.83×–1.42× on `Minv`. Over a 4,096-robot batch on up to 16 threads, packed SIMD extends the lead over the fastest threaded Pinocchio loop to 3.42×–4.56× on RNEA, 2.22×–2.74× on ABA, 1.58×–2.67× on RNEA derivatives, 1.99×–2.24× on ABA derivatives, 1.04×–1.57× on `Minv`, 2.15×–2.90× on `A_G`, 2.64×–3.53× on CMM, and 1.11×–1.48× on arm/quadruped/G1 CRBA (0.78×–0.84× on deep-tree Talos CRBA).
- **CPU-to-GPU crossover and precision.** CUDA pays a fixed kernel launch cost regardless of batch size, so multi-threaded SIMD still leads at small batches (on G1 floating ABA at 128 robots: 146 ns/robot on SIMD 16T versus 266 ns on multi-regime CUDA f32 and 1,079 ns on CUDA f64). Automatic multi-regime cooperative CUDA (`WarpPerItem` / `BlockPerItem`) cuts small- and medium-batch GPU latency by 2×–5×, bringing single-precision CUDA past SIMD 16T around 200–1,024 robots on most algorithms (even by 128 robots on dense `RNEA-deriv` and fixed-base G1 `ABA`/`ABA-deriv`) and reaching 5.72×–10.67× over best Pinocchio on RNEA and 1.99×–7.51× on ABA at 4,096 robots; on this RTX 5070 (48 SMs, 48 MB L2), `CUDA-f32` is up to 4.74× faster than `CUDA-f64` on compute (up to 3.25× end-to-end) at 4,096 robots, while `SIMD-16T` on the 285K stays ahead of `CUDA-f64` through 4,096 robots across RNEA, ABA, dense derivative, and centroidal rows.
- **Matrix-free JVPs and VJPs.** Computing directional derivatives and vector-Jacobian products directly beats forming the dense Jacobian and multiplying by 1.94×–5.31× on one robot (scalar CPU) and by 3.14×–27.06× at 4,096 robots (SIMD 16T), with the largest gains on high-DoF humanoids where dense derivative matrices spill out of cache.
- **Cross-library algorithms.** Across individual algorithms, Articulus C++ leads `frax` on every CPU cell and on large-batch GPU rows, and leads `Bard` across every measured cell. Comparing JAX-to-JAX (`articulus.jax` under `jax.jit` vs `frax`), XLA FFI dispatches directly into Articulus's C++ SIMD and CUDA kernels—including analytical dense derivatives and matrix-free JVPs/VJPs—avoiding XLA's tracing overhead through per-joint loops and dense Cholesky factorizations. Against GRiD, Articulus's runtime-loaded multi-regime kernels match or beat GRiD's per-robot generated kernels across every batch size in aggregate (all 96 nominal-pose cells across 8 models and 12 shared algorithms)—leading in 51/96 `f32` cells at `B = 1` (median 1.04×), 52/96 at `B = 128` (median 1.12×), 78/96 at `B = 512` (median 1.70×), 80/96 at `B = 4,096` (median 2.16×), and 95/96 `f64` cells at `B = 4,096` (median 4.17×)—while leading on VJPs across almost every batch where GRiD's autograd builds dense Jacobians.
- **Whole problems (split by surface).** Comparing each ecosystem on its own surface clarifies where framework dispatch ends and kernel performance begins:

    - **C++ only:** Articulus C++/CUDA leads `Pinocchio C++` across CPU batches and leads `GRiD C++` across nearly all GPU rollouts, `bptt`, `ik`, and `trajopt` (winning 112/115 cells by >5%, median 2.17×).
    - **Python only (no PyTorch/JAX):** `articulus.batch` SIMD and scalar loops scale cleanly across threads and beat `Pinocchio` Python across every robot and batch size.
    - **PyTorch only:** CUDA-graph-captured `articulus.torch` leads `Bard` across every cell and overtakes `GRiD Torch` at large batches and on autodiff problems (`bptt`, `ik`) where GRiD's autograd falls back to eager execution.
    - **JAX only:** End-to-end `jax.jit` + `jax.lax.scan` over `articulus.jax` XLA FFI compares directly against `frax` on both CPU and GPU without leaving JAX, combining Articulus's native SIMD/CUDA kernels and $O(n_v)$ analytical VJPs with XLA GPU command buffers.
    - On floating-base contact simulation (`sim_contacts`), Pinocchio is the only other library with contact dynamics; on one robot, Articulus C++ beats Pinocchio C++ on all three robots (1.45× on Go2, 1.04× on G1, 1.07× on Talos; 1.48×–2.67× faster than Pinocchio Python), while batched SIMD, CUDA, and JAX scale through 4,096 robots.
- **Python, PyTorch, and JAX overhead.** Direct Python bindings add sub-microsecond to low-microsecond overhead on 1-robot CPU/SIMD calls (amortizing to low single-digit percent at 1,024 robots on SIMD and CUDA). For `articulus.torch`, eager CPU execution carries PyTorch's fixed autograd dispatch floor, which amortizes at larger batches; on GPU, CUDA-graph capture (`torch-CUDA`) eliminates eager launch overhead and amortizes further inside multi-step CUDA-graphed GPU rollouts. For `articulus.jax`, JIT-compiled XLA FFI calls (`jax-CPU`, `jax-CUDA`) incur XLA's fixed host-dispatch floor on single-op calls (amortizing at larger batches) and fuse into single XLA executables / GPU command buffers inside `jax.lax.scan` rollouts.
