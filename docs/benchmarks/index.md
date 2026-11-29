# Benchmarks

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-11-29
- Articulus revision: `9db71ae`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.92
- CUDA launch policy: automatic batch-aware block-size selection
- Comparison libraries: Pinocchio 4.1.0, frax 0.2.0 (JAX 0.12.1), Bard 0.4.3 (PyTorch 2.14.1), GRiD 0.7.1 (launch configs autotuned for floating-base Go2 and G1 on this GPU; other robot/base pairs use GRiD's fallback)

## At a glance

The fastest scheme of every library on each value row, one model; every table is in [Individual algorithms](algorithms.md), the whole problems in [Whole problems](problems.md) and what Python adds in [Python and PyTorch overhead](overhead.md).

<!-- bench:begin headline -->
G1 (floating), neutral pose, compute: the fastest scheme of each library, ns per robot (the scheme in parentheses; GPU columns in either precision).

=== "1 robot"

    | Row | Articulus CPU | Pinocchio | frax CPU | Bard CPU | Articulus GPU | frax GPU | Bard GPU | GRiD |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 1,211 (CPU) | 2,636 (Pinocchio) | 28,191 (frax) | 1,663,333 (Bard) | 56,023 (Articulus f32) | 111,613 (frax f32) | 4,958,202 (Bard f32) | 35,287 (GRiD f32) |
    | ABA | 3,439 (CPU) | 5,167 (Pinocchio) | 39,891 (frax) | 3,636,615 (Bard) | 70,850 (Articulus f32) | 166,503 (frax f32) | 12,450,033 (Bard f32) | 73,594 (GRiD f32) |
    | CRBA | 1,424 (CPU) | 1,516 (Pinocchio) | 26,097 (frax) | 2,377,565 (Bard) | 80,118 (Articulus f32) | 112,259 (frax f32) | 8,908,221 (Bard f32) | 22,457 (GRiD f32) |
    | Minv | 4,005 (CPU) | 4,186 (Pinocchio) | 50,184 (frax) | - | 189,746 (Articulus f32) | 155,333 (frax f32) | - | 47,394 (GRiD f32) |
    | Constrained-ABA | 5,759 (CPU) | - | - | - | 234,660 (Articulus f32) | - | - | - |
    | AG | 987 (CPU) | 1,538 (Pinocchio) | - | - | 47,531 (Articulus f32) | - | - | 234,345 (GRiD f32) |
    | RNEA-deriv | 8,624 (CPU) | 10,444 (Pinocchio) | 515,397 (frax) | 887,003,825 (Bard) | 247,800 (Articulus f32) | 311,401 (frax f32) | - | 73,777 (GRiD f32) |
    | ABA-deriv | 15,735 (CPU) | 18,642 (Pinocchio) | 717,032 (frax) | 2,657,393,566 (Bard) | 838,832 (Articulus f32) | 393,672 (frax f32) | - | 105,683 (GRiD f32) |
    | RNEA-vjp | 2,994 (CPU) | - | 76,159 (frax) | - | 108,927 (Articulus f32) | 218,121 (frax f32) | - | 969,845 (GRiD f32) |
    | ABA-vjp | 6,746 (CPU) | - | 97,991 (frax) | - | 160,701 (Articulus f32) | 286,475 (frax f32) | - | 1,099,632 (GRiD f32) |

=== "128 robots"

    | Row | Articulus CPU | Pinocchio | frax CPU | Bard CPU | Articulus GPU | frax GPU | Bard GPU | GRiD |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 70.3 (SIMD 16T) | 220 (Pinocchio 16T) | 1,631 (frax 16T) | 35,450 (Bard 8T) | 506 (Articulus f32) | 1,089 (frax f32) | 40,746 (Bard f32) | 290 (GRiD f32) |
    | ABA | 197 (SIMD 16T) | 489 (Pinocchio 16T) | 3,673 (frax 16T) | 77,214 (Bard 8T) | 557 (Articulus f32) | 1,737 (frax f32) | 101,611 (Bard f32) | 584 (GRiD f32) |
    | CRBA | 135 (SIMD 16T) | 199 (Pinocchio 16T) | 2,491 (frax 16T) | 53,591 (Bard 8T) | 725 (Articulus f32) | 967 (frax f32) | 71,778 (Bard f32) | 195 (GRiD f32) |
    | Minv | 326 (SIMD 16T) | 460 (Pinocchio 16T) | 5,588 (frax 16T) | - | 3,073 (Articulus f32) | 1,586 (frax f32) | - | 380 (GRiD f32) |
    | Constrained-ABA | 320 (SIMD 16T) | - | - | - | 3,144 (Articulus f32) | - | - | - |
    | AG | 65.8 (SIMD 16T) | 167 (Pinocchio 16T) | - | - | 716 (Articulus f32) | - | - | 1,883 (GRiD f32) |
    | RNEA-deriv | 560 (SIMD 16T) | 1,048 (Pinocchio 16T) | 679,426 (frax 8T) | 11,083,055 (Bard 8T) | 3,991 (Articulus f32) | 11,782 (frax f32) | - | 1,372 (GRiD f32) |
    | ABA-deriv | 1,099 (SIMD 16T) | 2,046 (Pinocchio 16T) | 859,777 (frax 8T) | - | 11,904 (Articulus f32) | 14,419 (frax f32) | - | 1,648 (GRiD f32) |
    | RNEA-vjp | 162 (SIMD 16T) | - | 7,022 (frax 16T) | - | 1,216 (Articulus f32) | 2,564 (frax f32) | - | 8,099 (GRiD f64) |
    | ABA-vjp | 360 (SIMD 16T) | - | 9,220 (frax 16T) | - | 1,236 (Articulus f32) | 3,558 (frax f32) | - | 10,053 (GRiD f32) |

=== "4,096 robots"

    | Row | Articulus CPU | Pinocchio | frax CPU | Bard CPU | Articulus GPU | frax GPU | Bard GPU | GRiD |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | RNEA | 63.9 (SIMD 16T) | 216 (Pinocchio 16T) | 6,816 (frax 16T) | 20,421 (Bard 8T) | 28.9 (Articulus f32) | 194 (frax f32) | 1,297 (Bard f32) | 138 (GRiD f32) |
    | ABA | 192 (SIMD 16T) | 479 (Pinocchio 16T) | 12,402 (frax 8T) | 28,320 (Bard 8T) | 69.7 (Articulus f32) | 376 (frax f32) | 3,178 (Bard f32) | 303 (GRiD f32) |
    | CRBA | 200 (SIMD 16T) | 304 (Pinocchio 8T) | 8,035 (frax 8T) | 18,753 (Bard 8T) | 48.1 (Articulus f32) | 198 (frax f32) | 2,220 (Bard f32) | 85.5 (GRiD f32) |
    | Minv | 367 (SIMD 16T) | 491 (Pinocchio 16T) | 12,764 (frax 16T) | - | 235 (Articulus f32) | 466 (frax f32) | - | 316 (GRiD f32) |
    | Constrained-ABA | 305 (SIMD 16T) | - | - | - | 205 (Articulus f32) | - | - | - |
    | AG | 61.3 (SIMD 16T) | 158 (Pinocchio 16T) | - | - | 64.3 (Articulus f32) | - | - | 1,279 (GRiD f32) |
    | RNEA-deriv | 656 (SIMD 8T) | 1,174 (Pinocchio 16T) | 818,848 (frax 8T) | - | 462 (Articulus f32) | 6,270 (frax f32) | - | 874 (GRiD f32) |
    | ABA-deriv | 1,307 (SIMD 16T) | 2,245 (Pinocchio 16T) | 966,530 (frax 8T) | - | 1,056 (Articulus f32) | 9,055 (frax f32) | - | 1,540 (GRiD f32) |
    | RNEA-vjp | 153 (SIMD 16T) | - | 30,735 (frax 8T) | - | 75.3 (Articulus f32) | 628 (frax f32) | - | 1,110 (GRiD f32) |
    | ABA-vjp | 345 (SIMD 16T) | - | 40,417 (frax 8T) | - | 200 (Articulus f32) | 872 (frax f32) | - | 2,281 (GRiD f32) |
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

Whole problems against the other libraries on the matching backend (the same thread count, the same GPU precision): their time per batch over Articulus's, compute. Contact simulation (`sim_contacts`) is left out of the heatmaps because among the other libraries only Pinocchio has contact dynamics and it runs on one thread; see [its table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size](figures/problems-best-light.svg#only-light)
![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size](figures/problems-best-dark.svg#only-dark)

The same problems, best against best: the fastest other library (any backend, precision and timing mode) over the fastest Articulus scheme. The cell border gives the Articulus scheme, the small line the other library. As above, `sim_contacts` is omitted from the heatmap and reported in [the problem table](problems.md#floating-base-simulation-with-contacts-sim_contacts).

![Two-panel bar chart of Python and PyTorch overhead over the C++ call on G1 (floating) at 1 and 1,024 robots, plotted as median excess in percent of the C++ call on a shared log axis with microsecond labels](figures/overhead-light.svg#only-light)
![Two-panel bar chart of Python and PyTorch overhead over the C++ call on G1 (floating) at 1 and 1,024 robots, plotted as median excess in percent of the C++ call on a shared log axis with microsecond labels](figures/overhead-dark.svg#only-dark)

What calling from Python adds to the C++ call on G1 (floating) in two panels (1 robot and 1,024 robots): each bar is the median excess per kind of row in % of the C++ call on a shared log axis, and its label gives that median excess in µs.

The figures are drawn by `scripts/benchmarks/make_figures.py` from the same results as the tables.

## Interpretation

- **Single-robot and batched CPU against Pinocchio.** On one robot and one thread, Articulus is faster on RNEA (1.94×–2.31×), ABA (1.44×–1.64×), RNEA derivatives (1.18×–1.26×), ABA derivatives (1.12×–1.24×), the inverse mass matrix (1.01×–1.21×), and centroidal dynamics (1.34×–1.86×), and within 4%–11% on quadruped CRBA while leading on the arm and humanoids (0.89×–1.26× overall). Over a 4,096-robot batch on up to 16 threads, packed SIMD extends the lead over the fastest threaded Pinocchio loop to 3.01×–3.50× on RNEA, 2.37×–2.57× on ABA, 1.32×–1.99× on CRBA, 1.58×–1.96× on ABA derivatives, 2.17×–2.65× on `A_G`, and 2.72×–3.30× on CMM, and outperforms Articulus's own best threaded scalar loops by 1.64×–2.13× across dynamics, JVPs, VJPs, constrained ABA, and centroidal dynamics (1.08×–2.18× on CRBA, `Minv`, and dense RNEA/ABA derivatives).
- **CPU-to-GPU crossover and precision.** CUDA pays a fixed kernel launch cost regardless of batch size, so multi-threaded SIMD leads at small and medium batches (on G1 floating ABA at 128 robots: 197 ns/robot on SIMD 16T versus 603 ns on CUDA f32 and 1,903 ns on CUDA f64). Single-precision CUDA overtakes SIMD 16T between 512 and 2,000 robots on most algorithms (up to 4,096 on dense derivatives, while SIMD 16T remains ahead on fixed-base humanoid `A_G`) and reaches 7.49×–10.34× over best Pinocchio on RNEA and 3.81×–13.26× on ABA at 4,096 robots; double-precision CUDA overtakes SIMD 16T at 4,096 robots on ABA, JVPs, ABA VJP, and centroidal derivatives, and at 1,024–4,096 on CRBA (except Panda), while SIMD 16T stays ahead on `A_G`, dense RNEA/ABA derivatives, and nearly all `Minv` models through 4,096 robots. Across the 4,096-robot rows, GPU float32 is 1.27×–5.13× faster than float64 on compute and 1.38×–2.70× faster end-to-end.
- **Matrix-free JVPs and VJPs.** Computing directional derivatives and vector-Jacobian products directly beats forming the dense Jacobian and multiplying by 1.84×–4.13× on one robot (scalar CPU) and by 2.84×–19.32× at 4,096 robots (SIMD 16T), with the largest gains on high-DoF humanoids where dense derivative matrices spill out of cache.
- **Cross-library algorithms.** Across every measured algorithm cell, Articulus is more than 5% faster in 894 of 992 frax cells (every CPU cell, and all GPU rows at 4,096 robots) and in all 496 Bard cells, where PyTorch per-op dispatch dominates. On the GPU, frax's dense XLA products can beat Articulus on small batches (1–128 robots) for CRBA, `Minv`, and dense derivatives before Articulus takes over at 4,096 robots. Against GRiD (325 of 741 cells faster), per-robot generated kernels that parallelize within each robot keep GRiD ahead on small and medium GPU batches (1–128 robots, and up to 4,096 on dense derivatives for tuned models), while Articulus's generic one-robot-per-thread kernels overtake GRiD on RNEA, ABA, and CRBA at 4,096 robots and lead on VJPs across almost every batch where GRiD's autograd builds dense Jacobians.
- **Whole problems.** Best-against-best across the six multi-library problems (120 problem × robot × batch cells across 1, 16, 128, 1,024, and 4,096 robots), Articulus leads by more than 5% in 112 cells, ties within 5% in 4, and trails in 4 (GRiD on Go2 `trajopt` at 1,024; frax CPU on Panda `ik` at 1–16 robots where Articulus's single-threaded NumPy glue dominates). On floating-base contact simulation (`sim_contacts`), Pinocchio is the only other library with contact dynamics and runs on one thread in Python, so it is reported separately in the problem tables (on one robot, Articulus is 1.8×–1.9× faster, and batched SIMD/CUDA scale through 4,096 robots).
- **Python and PyTorch overhead.** Direct Python bindings add 0.6–6.5 µs on small CPU/SIMD calls (median 2%–4% at 1,024 robots for value, JVP, and VJP rows) and 0.2%–3.6% on CUDA. Eager `articulus.torch` carries PyTorch's fixed autograd dispatch floor (~60–76 µs for CPU values and 149–201 µs for CPU JVPs/VJPs; ~26–86 µs for CUDA values and 40–227 µs for CUDA JVPs/VJPs), which amortizes at larger batches and disappears inside CUDA-graph-captured GPU rollouts.
