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
| 1 | 6,258 | 6,244 | 6,063 | 230,864 | 69,754 |
| 16 | 1,544 | 500 | 497 | 14,532 | 4,434 |
| 64 | 1,554 | 252 | 204 | 3,675 | 1,114 |
| 128 | 1,544 | 246 | 201 | 1,844 | 562 |
| 200 | 1,530 | 254 | 226 | 1,181 | 364 |
| 512 | 1,533 | 234 | 201 | 464 | 145 |
| 1024 | 1,539 | 233 | 196 | 430 | 73.2 |
| 2000 | 1,532 | 230 | 192 | 264 | 71.6 |
| 4096 | 1,557 | 233 | 190 | 177 | 69.9 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|
| 1 | 30,435 | 30,393 | 29,528 | 1,968,672 | 822,792 |
| 16 | 7,991 | 2,472 | 2,464 | 146,392 | 69,915 |
| 64 | 7,980 | 1,212 | 1,114 | 45,649 | 23,039 |
| 128 | 8,047 | 1,198 | 1,108 | 23,588 | 11,995 |
| 200 | 8,008 | 1,257 | 1,209 | 16,214 | 8,649 |
| 512 | 8,039 | 1,160 | 1,138 | 6,742 | 3,402 |
| 1024 | 8,134 | 1,240 | 1,357 | 4,226 | 1,971 |
| 2000 | 7,908 | 1,410 | 1,360 | 2,741 | 1,497 |
| 4096 | 7,938 | 1,350 | 1,307 | 2,018 | 1,054 |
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
| RNEA | 1.95x - 2.33x | 2.36x - 3.32x | 1.58x - 1.90x |
| ABA | 1.48x - 1.71x | 2.05x - 2.52x | 1.43x - 1.73x |
| CRBA | 0.89x - 1.27x | 1.10x - 1.75x | 0.86x - 1.53x |
| Minv | 1.01x - 1.22x | 1.25x - 1.64x | 1.22x - 1.54x |
| RNEA-deriv | 1.14x - 1.24x | 1.24x - 1.86x | 1.24x - 1.90x |
| ABA-deriv | 1.11x - 1.25x | 1.70x - 1.94x | 1.24x - 1.79x |
| RNEA-jvp | - | - | 1.69x - 1.95x |
| ABA-jvp | - | - | 1.65x - 1.99x |
| RNEA-vjp | - | - | 1.63x - 2.06x |
| ABA-vjp | - | - | 1.65x - 1.88x |
| Constrained-ABA | - | - | 1.59x - 1.89x |
| Constrained-ABA-deriv | - | - | 0.65x - 1.74x |
| AG | 1.44x - 1.68x | 1.82x - 2.63x | 1.49x - 1.83x |
| CMM | 1.55x - 1.88x | 2.35x - 3.18x | 1.74x - 1.97x |
| Centroidal-deriv | 1.35x - 1.45x | 1.98x - 2.11x | 1.73x - 1.92x |

**4,096 robots**

| Row | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1.95x - 2.33x | 3.03x - 3.56x | 1.88x - 2.05x | 3.17x - 3.54x | 1.85x - 2.21x | 7.53x - 10.33x | 4.16x - 6.78x |
| ABA | 1.48x - 1.71x | 2.31x - 2.57x | 1.57x - 1.86x | 2.63x - 2.99x | 1.77x - 2.11x | 4.15x - 15.39x | 2.59x - 10.43x |
| CRBA | 0.89x - 1.27x | 0.86x - 2.02x | 1.11x - 1.74x | 1.71x - 2.05x | 1.48x - 2.61x | 3.79x - 5.12x | 2.73x - 6.00x |
| Minv | 1.01x - 1.22x | 1.13x - 1.72x | 1.10x - 1.73x | 1.16x - 1.49x | 1.15x - 1.58x | 1.90x - 2.29x | 1.78x - 2.54x |
| RNEA-deriv | 1.14x - 1.24x | 1.09x - 2.04x | 1.14x - 2.10x | 0.98x - 1.23x | 0.98x - 1.16x | 2.14x - 2.64x | 1.93x - 2.50x |
| ABA-deriv | 1.11x - 1.25x | 1.59x - 1.98x | 1.41x - 1.92x | 0.99x - 1.29x | 0.90x - 1.22x | 1.72x - 2.30x | 1.58x - 2.23x |
| RNEA-jvp | - | - | 1.91x - 2.06x | - | 1.99x - 2.45x | - | 4.38x - 7.27x |
| ABA-jvp | - | - | 1.74x - 2.18x | - | 2.00x - 2.55x | - | 3.24x - 9.56x |
| RNEA-vjp | - | - | 1.93x - 2.13x | - | 1.98x - 2.25x | - | 4.18x - 6.32x |
| ABA-vjp | - | - | 1.81x - 2.13x | - | 2.00x - 2.20x | - | 3.16x - 9.35x |
| Constrained-ABA | - | - | 1.76x - 2.10x | - | 1.76x - 2.12x | - | 2.71x - 3.63x |
| Constrained-ABA-deriv | - | - | 0.78x - 1.79x | - | 0.29x - 1.30x | - | 0.44x - 2.00x |
| AG | 1.44x - 1.68x | 2.12x - 2.67x | 1.71x - 1.93x | 1.73x - 1.84x | 1.22x - 1.48x | 2.29x - 4.38x | 1.56x - 3.53x |
| CMM | 1.55x - 1.88x | 2.73x - 3.26x | 1.92x - 2.09x | 2.63x - 2.96x | 1.64x - 2.08x | 5.56x - 9.08x | 3.31x - 6.47x |
| Centroidal-deriv | 1.35x - 1.45x | 2.01x - 2.18x | 1.79x - 2.03x | 2.24x - 2.51x | 2.07x - 2.22x | 4.31x - 4.59x | 3.82x - 4.20x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Row (4,096 robots) | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.23x - 3.13x | 1.90x - 2.13x |
| ABA | 1.37x - 5.67x | 1.52x - 2.70x |
| CRBA | 1.85x - 2.61x | 1.70x - 2.01x |
| Minv | 1.52x - 1.68x | 1.64x - 1.89x |
| RNEA-deriv | 1.98x - 2.18x | 1.82x - 2.01x |
| ABA-deriv | 1.75x - 1.94x | 1.80x - 1.94x |
| RNEA-jvp | 2.10x - 3.20x | 1.93x - 2.17x |
| ABA-jvp | 1.42x - 4.55x | 1.56x - 2.63x |
| RNEA-vjp | 2.07x - 2.91x | 1.84x - 2.13x |
| ABA-vjp | 1.55x - 4.43x | 1.64x - 2.64x |
| Constrained-ABA | 1.54x - 1.83x | 1.68x - 1.86x |
| Constrained-ABA-deriv | 1.31x - 1.64x | 1.38x - 1.68x |
| AG | 1.26x - 2.48x | 1.70x - 1.87x |
| CMM | 2.02x - 3.31x | 1.91x - 2.09x |
| Centroidal-deriv | 1.82x - 1.94x | 1.77x - 1.89x |
<!-- bench:end cuda-precision-gain -->
