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
| 1 | 6,184 | 6,099 | 6,069 | 235,426 | 70,850 |
| 16 | 1,522 | 498 | 511 | 14,744 | 4,450 |
| 64 | 1,522 | 252 | 206 | 3,655 | 1,102 |
| 128 | 1,534 | 240 | 197 | 1,840 | 557 |
| 200 | 1,524 | 250 | 222 | 1,187 | 363 |
| 512 | 1,552 | 235 | 198 | 465 | 144 |
| 1024 | 1,532 | 230 | 193 | 430 | 72.9 |
| 2000 | 1,533 | 229 | 191 | 263 | 71.1 |
| 4096 | 1,540 | 229 | 192 | 177 | 69.7 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|
| 1 | 30,442 | 30,190 | 29,782 | 2,005,888 | 838,832 |
| 16 | 7,980 | 2,446 | 2,478 | 148,832 | 70,618 |
| 64 | 8,024 | 1,205 | 1,112 | 45,501 | 23,022 |
| 128 | 8,009 | 1,184 | 1,099 | 23,609 | 11,904 |
| 200 | 8,003 | 1,244 | 1,194 | 16,271 | 8,755 |
| 512 | 8,007 | 1,160 | 1,131 | 6,733 | 3,416 |
| 1024 | 8,081 | 1,234 | 1,348 | 4,231 | 1,973 |
| 2000 | 7,878 | 1,362 | 1,347 | 2,756 | 1,495 |
| 4096 | 7,912 | 1,332 | 1,307 | 2,017 | 1,056 |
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
| RNEA | 1.94x - 2.31x | 2.39x - 3.33x | 1.60x - 1.87x |
| ABA | 1.44x - 1.64x | 2.06x - 2.53x | 1.46x - 1.72x |
| CRBA | 0.89x - 1.26x | 1.10x - 1.74x | 0.84x - 1.57x |
| Minv | 1.01x - 1.21x | 1.30x - 1.61x | 1.24x - 1.55x |
| RNEA-deriv | 1.18x - 1.26x | 1.69x - 2.02x | 1.40x - 2.02x |
| ABA-deriv | 1.12x - 1.24x | 1.75x - 1.97x | 1.24x - 1.79x |
| RNEA-jvp | - | - | 1.69x - 1.92x |
| ABA-jvp | - | - | 1.66x - 1.95x |
| RNEA-vjp | - | - | 1.75x - 2.05x |
| ABA-vjp | - | - | 1.71x - 1.92x |
| Constrained-ABA | - | - | 1.56x - 1.90x |
| Constrained-ABA-deriv | - | - | 0.64x - 1.68x |
| AG | 1.43x - 1.70x | 1.67x - 2.66x | 1.37x - 1.83x |
| CMM | 1.57x - 1.86x | 2.20x - 3.24x | 1.59x - 1.96x |
| Centroidal-deriv | 1.34x - 1.46x | 1.88x - 2.07x | 1.74x - 2.20x |

**4,096 robots**

| Row | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1.94x - 2.31x | 3.01x - 3.50x | 1.88x - 2.04x | 3.17x - 3.51x | 1.85x - 2.23x | 7.48x - 10.23x | 4.16x - 6.68x |
| ABA | 1.44x - 1.64x | 2.37x - 2.57x | 1.64x - 1.86x | 2.56x - 3.02x | 1.85x - 2.11x | 4.14x - 15.27x | 2.71x - 10.63x |
| CRBA | 0.89x - 1.26x | 1.32x - 1.99x | 1.08x - 1.74x | 1.80x - 3.12x | 1.48x - 2.57x | 3.77x - 7.10x | 2.72x - 5.84x |
| Minv | 1.01x - 1.21x | 1.21x - 1.76x | 1.11x - 1.71x | 1.14x - 1.47x | 1.15x - 1.54x | 1.92x - 2.24x | 1.76x - 2.49x |
| RNEA-deriv | 1.18x - 1.26x | 1.53x - 2.23x | 1.35x - 2.18x | 1.03x - 1.20x | 0.98x - 1.15x | 2.24x - 2.57x | 2.00x - 2.47x |
| ABA-deriv | 1.12x - 1.24x | 1.58x - 1.96x | 1.39x - 1.92x | 1.00x - 1.33x | 0.90x - 1.23x | 1.75x - 2.34x | 1.58x - 2.25x |
| RNEA-jvp | - | - | 1.90x - 2.07x | - | 2.00x - 2.44x | - | 4.32x - 7.23x |
| ABA-jvp | - | - | 1.76x - 2.11x | - | 2.01x - 2.49x | - | 3.31x - 9.72x |
| RNEA-vjp | - | - | 1.79x - 2.13x | - | 1.97x - 2.24x | - | 4.17x - 6.25x |
| ABA-vjp | - | - | 1.84x - 2.12x | - | 2.03x - 2.18x | - | 3.20x - 9.47x |
| Constrained-ABA | - | - | 1.80x - 2.05x | - | 1.77x - 2.11x | - | 2.73x - 3.58x |
| Constrained-ABA-deriv | - | - | 0.77x - 1.78x | - | 0.29x - 1.29x | - | 0.44x - 1.97x |
| AG | 1.43x - 1.70x | 2.17x - 2.65x | 1.78x - 1.92x | 1.71x - 1.82x | 1.22x - 1.48x | 2.31x - 4.35x | 1.56x - 3.54x |
| CMM | 1.57x - 1.86x | 2.72x - 3.30x | 1.88x - 2.06x | 2.66x - 2.95x | 1.63x - 2.09x | 5.55x - 8.82x | 3.33x - 6.19x |
| Centroidal-deriv | 1.34x - 1.46x | 2.01x - 2.17x | 1.77x - 2.03x | 2.23x - 2.51x | 2.08x - 2.24x | 4.29x - 4.58x | 3.83x - 4.22x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Row (4,096 robots) | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.23x - 3.12x | 1.90x - 2.12x |
| ABA | 1.38x - 5.67x | 1.52x - 2.68x |
| CRBA | 1.84x - 2.59x | 1.70x - 2.02x |
| Minv | 1.52x - 1.68x | 1.65x - 1.90x |
| RNEA-deriv | 1.99x - 2.18x | 1.88x - 2.03x |
| ABA-deriv | 1.75x - 1.96x | 1.79x - 1.95x |
| RNEA-jvp | 2.08x - 3.19x | 1.94x - 2.21x |
| ABA-jvp | 1.41x - 4.55x | 1.56x - 2.63x |
| RNEA-vjp | 2.06x - 2.91x | 1.86x - 2.18x |
| ABA-vjp | 1.55x - 4.42x | 1.63x - 2.63x |
| Constrained-ABA | 1.54x - 1.82x | 1.67x - 1.85x |
| Constrained-ABA-deriv | 1.31x - 1.63x | 1.38x - 1.67x |
| AG | 1.27x - 2.49x | 1.70x - 1.86x |
| CMM | 2.02x - 3.22x | 1.91x - 2.07x |
| Centroidal-deriv | 1.83x - 1.94x | 1.77x - 1.89x |
<!-- bench:end cuda-precision-gain -->
