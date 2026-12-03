---
hide:
  - toc
---

# Batch size and speed-ups

## Batch size

Per-robot time over the whole sweep for G1 (floating), neutral pose, ABA and the ABA derivatives (ns per robot):

<!-- bench:begin sweep-g1-aba -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|
| 1 | 3,918 | 3,915 | 4,000 | 415,482 | 65,764 |
| 16 | 975 | 477 | 606 | 26,131 | 4,196 |
| 64 | 971 | 244 | 155 | 6,533 | 1,043 |
| 128 | 974 | 229 | 148 | 3,273 | 532 |
| 200 | 971 | 221 | 142 | 2,096 | 344 |
| 512 | 968 | 210 | 123 | 1,057 | 137 |
| 1024 | 977 | 206 | 119 | 528 | 128 |
| 2000 | 976 | 206 | 119 | 297 | 97.2 |
| 4096 | 974 | 205 | 115 | 181 | 79.4 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|
| 1 | 17,652 | 17,741 | 18,717 | 2,950,576 | 581,141 |
| 16 | 4,700 | 1,676 | 2,375 | 215,242 | 48,438 |
| 64 | 4,718 | 838 | 609 | 60,747 | 16,881 |
| 128 | 4,752 | 803 | 602 | 31,627 | 8,987 |
| 200 | 4,810 | 790 | 546 | 20,432 | 6,555 |
| 512 | 4,805 | 747 | 472 | 7,978 | 2,243 |
| 1024 | 4,814 | 728 | 681 | 4,072 | 1,155 |
| 2000 | 4,877 | 733 | 502 | 2,260 | 810 |
| 4096 | 4,758 | 730 | 521 | 1,242 | 772 |
<!-- bench:end sweep-g1-aba-deriv -->

A CUDA call costs a fixed kernel launch whatever the batch, so at small batches it is far slower per
robot than the CPU; SIMD's per-robot cost is flat from 16 robots on one thread and keeps falling with
the worker threads up to 64–128 robots, except for algorithms with large outputs (the ABA derivatives
above), whose threaded cost rises again past 128–512 robots once the outputs spill out of cache.
Where CUDA in double precision passes SIMD on 16 threads depends on the algorithm: ABA, the RNEA and
ABA JVPs, ABA VJP, and centroidal derivatives at 4,096 robots; CRBA at 1,024–4,096 robots (except
Panda); and `Minv` only on fixed-base Talos at 4,096 robots. On RNEA and RNEA VJP, CUDA f64 passes
SIMD 16T at 4,096 robots on the smaller fixed-base models while SIMD 16T stays ahead on the humanoids
and floating models; on `A_G` and the dense RNEA and ABA derivatives, SIMD 16T remains ahead of
CUDA f64 through 4,096 robots. CUDA f32 passes SIMD 16T by 512–2,000 robots on dynamics, JVPs, VJPs,
constrained ABA, and centroidal derivatives, and by 2,000–4,096 robots on `Minv` and dense RNEA/ABA
derivatives (while SIMD 16T stays ahead of CUDA f32 on `A_G` for fixed-base G1 and Talos).

## Speed-ups

The speed-up convention is:

```text
P (CPU vs Pinocchio)        = Pinocchio time / Articulus CPU time        one robot, one thread each
X vs best Pinocchio         = best Pinocchio time / X time per robot
X vs best CPU               = best Articulus CPU time / X time per robot
```

`X` is SIMD on its fastest thread count (1, 8 or 16), CUDA f64 or CUDA f32. "Best" is the
fastest of 1, 8 and 16 threads of the scalar algorithm looped over the same batch, one robot
per call (`Pinocchio`, `Pinocchio 8T`, `Pinocchio 16T`, and the same for `CPU`): a batched
backend is never credited with a speed-up over a single CPU thread. All values use
compute-only timings, in two tables: at 128 robots, SIMD only (a CUDA launch is spread over
too few robots there; the sweeps above show where CUDA takes over), and at 4,096 robots, the
large-batch operating point of the algorithm tables; a value above `1.00x` means `X` (or, for `P`, Articulus)
is faster. The CUDA f32 columns compare single precision with double-precision baselines.
End-to-end speed-ups are intentionally not mixed into these values because transfer and copy
costs are workload- and interface-dependent. The ranges are over the model variants of the algorithm
tables.

<!-- bench:begin speedup-ranges -->
Speed-up ranges over the model variants (nominal pose), compute, per robot. P: one robot on one thread each. The batched columns: the best Pinocchio or the best Articulus scalar CPU, each over the same batch on its fastest of 1, 8 and 16 threads, against the batched backend (SIMD on its fastest thread count).

**128 robots**

| Row | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU |
|---|---:|---:|---:|
| RNEA | 2.28x - 2.77x | 2.42x - 3.30x | 1.12x - 1.45x |
| ABA | 1.72x - 2.03x | 1.66x - 2.29x | 1.14x - 1.40x |
| CRBA | 1.43x - 2.20x | 0.71x - 1.42x | 0.45x - 0.85x |
| Minv | 0.85x - 1.42x | 1.05x - 1.22x | 1.08x - 1.23x |
| RNEA-deriv | 0.99x - 1.35x | 1.65x - 2.13x | 0.89x - 1.74x |
| ABA-deriv | 0.98x - 1.19x | 1.46x - 1.90x | 0.91x - 1.58x |
| RNEA-jvp | - | - | 1.04x - 1.39x |
| ABA-jvp | - | - | 1.32x - 1.43x |
| RNEA-vjp | - | - | 0.96x - 1.32x |
| ABA-vjp | - | - | 1.18x - 1.47x |
| Constrained-ABA | - | - | 1.28x - 1.50x |
| Constrained-ABA-deriv | - | - | 0.71x - 1.18x |
| AG | 1.64x - 2.01x | 1.36x - 2.30x | 0.97x - 1.45x |
| CMM | 1.94x - 2.60x | 1.88x - 2.57x | 0.93x - 1.43x |
| Centroidal-deriv | 2.10x - 2.27x | 2.09x - 2.83x | 1.11x - 1.42x |

**4,096 robots**

| Row | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 2.28x - 2.77x | 3.26x - 4.42x | 1.45x - 1.78x | 2.15x - 2.36x | 0.87x - 1.10x | 5.81x - 6.84x | 2.66x - 2.96x |
| ABA | 1.72x - 2.03x | 2.27x - 2.78x | 1.35x - 1.58x | 1.49x - 1.75x | 0.89x - 1.09x | 2.00x - 7.17x | 1.16x - 4.47x |
| CRBA | 1.43x - 2.20x | 0.75x - 1.54x | 0.66x - 1.11x | 0.80x - 1.16x | 0.63x - 1.20x | 2.03x - 2.87x | 1.33x - 3.01x |
| Minv | 0.85x - 1.42x | 1.05x - 1.59x | 1.08x - 1.49x | 0.57x - 0.96x | 0.60x - 0.99x | 1.10x - 1.84x | 1.23x - 1.77x |
| RNEA-deriv | 0.99x - 1.35x | 1.55x - 2.78x | 1.30x - 1.91x | 1.34x - 1.62x | 1.02x - 1.44x | 1.15x - 3.56x | 1.14x - 2.45x |
| ABA-deriv | 0.98x - 1.19x | 1.85x - 2.24x | 1.21x - 1.93x | 0.64x - 1.21x | 0.56x - 1.01x | 1.12x - 2.70x | 0.98x - 2.24x |
| RNEA-jvp | - | - | 1.32x - 1.61x | - | 0.76x - 0.93x | - | 2.91x - 3.54x |
| ABA-jvp | - | - | 1.35x - 1.76x | - | 1.00x - 1.14x | - | 1.92x - 4.00x |
| RNEA-vjp | - | - | 1.19x - 1.69x | - | 0.76x - 0.90x | - | 2.88x - 3.53x |
| ABA-vjp | - | - | 1.50x - 1.91x | - | 0.99x - 1.10x | - | 2.27x - 3.81x |
| Constrained-ABA | - | - | 1.56x - 2.00x | - | 1.12x - 1.32x | - | 2.61x - 3.19x |
| Constrained-ABA-deriv | - | - | 0.59x - 1.46x | - | 0.22x - 0.89x | - | 0.21x - 1.56x |
| AG | 1.64x - 2.01x | 2.10x - 2.81x | 1.27x - 1.66x | 1.42x - 1.61x | 0.86x - 1.02x | 3.08x - 3.53x | 1.96x - 2.24x |
| CMM | 1.94x - 2.60x | 2.53x - 3.43x | 1.22x - 1.43x | 1.87x - 2.35x | 0.83x - 1.06x | 4.05x - 5.12x | 1.89x - 2.29x |
| Centroidal-deriv | 2.10x - 2.27x | 2.79x - 3.28x | 1.47x - 1.63x | 1.67x - 1.78x | 0.85x - 0.93x | 4.39x - 5.10x | 2.14x - 2.59x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Row (4,096 robots) | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.69x - 3.06x | 2.09x - 2.47x |
| ABA | 1.30x - 4.54x | 1.38x - 3.16x |
| CRBA | 1.96x - 2.84x | 1.87x - 2.55x |
| Minv | 1.79x - 2.08x | 1.78x - 2.31x |
| RNEA-deriv | 0.79x - 2.20x | 1.53x - 2.01x |
| ABA-deriv | 1.47x - 2.33x | 1.73x - 2.11x |
| RNEA-jvp | 3.57x - 3.90x | 2.68x - 2.89x |
| ABA-jvp | 1.81x - 3.67x | 1.86x - 2.95x |
| RNEA-vjp | 3.69x - 3.91x | 2.63x - 2.82x |
| ABA-vjp | 2.12x - 3.58x | 2.05x - 2.80x |
| Constrained-ABA | 2.07x - 2.43x | 2.04x - 2.32x |
| Constrained-ABA-deriv | 0.78x - 1.76x | 0.85x - 1.75x |
| AG | 2.11x - 2.35x | 1.87x - 2.16x |
| CMM | 2.16x - 2.27x | 1.88x - 2.28x |
| Centroidal-deriv | 2.50x - 2.90x | 2.34x - 2.54x |
<!-- bench:end cuda-precision-gain -->
