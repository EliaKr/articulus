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
| 1 | 6,146 | 6,098 | 6,263 | 243,218 | 73,940 |
| 16 | 1,530 | 503 | 495 | 15,324 | 4,670 |
| 64 | 1,543 | 253 | 206 | 3,834 | 1,169 |
| 128 | 1,539 | 247 | 196 | 1,901 | 591 |
| 200 | 1,539 | 253 | 223 | 1,947 | 374 |
| 512 | 1,561 | 237 | 195 | 846 | 414 |
| 1024 | 1,561 | 232 | 194 | 432 | 244 |
| 2000 | 1,552 | 232 | 190 | 266 | 167 |
| 4096 | 1,545 | 231 | 191 | 178 | 131 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|
| 1 | 35,976 | 35,676 | 35,607 | 1,997,088 | 842,240 |
| 16 | 9,008 | 2,719 | 2,720 | 148,929 | 70,778 |
| 64 | 9,008 | 1,324 | 1,224 | 46,070 | 23,269 |
| 128 | 8,986 | 1,310 | 1,212 | 23,792 | 11,992 |
| 200 | 8,966 | 1,382 | 1,322 | 16,351 | 8,785 |
| 512 | 9,074 | 1,301 | 1,294 | 6,776 | 3,424 |
| 1024 | 9,154 | 1,370 | 1,485 | 4,248 | 1,978 |
| 2000 | 9,416 | 1,469 | 1,553 | 2,738 | 1,498 |
| 4096 | 9,484 | 1,557 | 1,497 | 2,010 | 1,058 |
<!-- bench:end sweep-g1-aba-deriv -->

A CUDA call costs a fixed kernel launch whatever the batch, so at small batches it is far slower per
robot than the CPU; SIMD's per-robot cost is flat from 16 robots on one thread and keeps falling with
the worker threads up to 64–128 robots, except for algorithms with large outputs (the ABA derivatives
above), whose threaded cost rises again past 128–512 robots once the outputs spill out of cache.
Where CUDA in double precision passes SIMD on 16 threads depends on the algorithm: ABA, the RNEA and
ABA JVPs, ABA VJP, and centroidal derivatives at 4,096 robots (Talos floating centroidal derivatives
at 2,000); CRBA at 1,024–4,096 robots (except Panda); `A_G` at 2,000–4,096; `Minv` on G1 floating
and Talos at 4,096; and the dense RNEA and ABA derivatives only on Talos (2,000–4,096 robots). On
RNEA and RNEA VJP, CUDA f64 passes SIMD 16T at 4,096 robots on the smaller fixed-base models while
SIMD 16T remains level or slightly ahead on the humanoids and floating models; CUDA f32 passes
SIMD 16T well before 4,096 robots on every algorithm.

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
| RNEA | 1.95x - 2.32x | 2.30x - 3.36x | 1.53x - 1.90x |
| ABA | 1.44x - 1.64x | 2.07x - 2.54x | 1.44x - 1.71x |
| CRBA | 0.90x - 1.29x | 1.13x - 1.78x | 0.85x - 1.62x |
| Minv | 1.00x - 1.22x | 1.11x - 1.54x | 1.07x - 1.53x |
| RNEA-deriv | 1.18x - 1.27x | 1.26x - 1.94x | 1.13x - 1.91x |
| ABA-deriv | 1.11x - 1.25x | 1.47x - 1.80x | 1.22x - 1.75x |
| RNEA-jvp | - | - | 1.65x - 1.94x |
| ABA-jvp | - | - | 1.66x - 1.92x |
| RNEA-vjp | - | - | 1.66x - 2.04x |
| ABA-vjp | - | - | 1.72x - 1.96x |
| Constrained-ABA | - | - | 1.59x - 1.85x |
| Constrained-ABA-deriv | - | - | 0.62x - 1.72x |
| AG | 1.43x - 1.67x | 0.89x - 1.27x | 0.72x - 0.87x |
| CMM | 1.56x - 1.87x | 2.27x - 3.16x | 1.62x - 1.95x |
| Centroidal-deriv | 1.34x - 1.45x | 1.66x - 1.84x | 1.50x - 1.65x |

**4,096 robots**

| Row | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1.95x - 2.32x | 2.92x - 3.45x | 1.87x - 2.04x | 3.17x - 3.49x | 1.86x - 2.22x | 7.44x - 10.18x | 4.13x - 6.66x |
| ABA | 1.44x - 1.64x | 2.33x - 2.57x | 1.61x - 1.86x | 2.55x - 2.86x | 1.78x - 2.11x | 3.54x - 3.82x | 2.41x - 2.91x |
| CRBA | 0.90x - 1.29x | 0.73x - 2.03x | 0.61x - 1.78x | 1.80x - 3.11x | 1.44x - 2.57x | 3.83x - 7.08x | 2.69x - 5.86x |
| Minv | 1.00x - 1.22x | 0.95x - 1.63x | 0.88x - 1.67x | 1.09x - 1.38x | 1.10x - 1.55x | 1.82x - 2.13x | 1.71x - 2.50x |
| RNEA-deriv | 1.18x - 1.27x | 0.97x - 2.16x | 0.85x - 2.10x | 1.02x - 1.20x | 0.99x - 1.15x | 2.23x - 2.56x | 2.02x - 2.47x |
| ABA-deriv | 1.11x - 1.25x | 1.24x - 1.89x | 1.13x - 1.86x | 0.99x - 1.31x | 0.90x - 1.23x | 1.74x - 2.34x | 1.58x - 2.25x |
| RNEA-jvp | - | - | 1.89x - 2.10x | - | 1.98x - 2.43x | - | 4.31x - 7.19x |
| ABA-jvp | - | - | 1.77x - 2.11x | - | 1.99x - 2.50x | - | 3.30x - 3.91x |
| RNEA-vjp | - | - | 1.85x - 2.15x | - | 1.98x - 2.23x | - | 4.18x - 6.29x |
| ABA-vjp | - | - | 1.83x - 2.13x | - | 2.00x - 2.21x | - | 3.22x - 3.84x |
| Constrained-ABA | - | - | 1.77x - 2.05x | - | 1.76x - 2.10x | - | 2.73x - 3.58x |
| Constrained-ABA-deriv | - | - | 0.69x - 1.78x | - | 0.29x - 1.29x | - | 0.44x - 1.97x |
| AG | 1.43x - 1.67x | 1.23x - 1.62x | 0.85x - 1.17x | 1.71x - 1.83x | 1.22x - 1.47x | 2.30x - 4.34x | 1.54x - 3.49x |
| CMM | 1.56x - 1.87x | 2.78x - 3.26x | 1.90x - 2.04x | 2.63x - 2.99x | 1.64x - 2.05x | 5.56x - 8.82x | 3.34x - 6.26x |
| Centroidal-deriv | 1.34x - 1.45x | 1.56x - 1.78x | 1.38x - 1.70x | 2.18x - 2.40x | 2.01x - 2.18x | 4.11x - 4.25x | 3.69x - 4.16x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Row (4,096 robots) | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.23x - 3.12x | 1.90x - 2.11x |
| ABA | 1.34x - 1.41x | 1.52x - 1.65x |
| CRBA | 1.86x - 2.61x | 1.71x - 2.01x |
| Minv | 1.52x - 1.67x | 1.64x - 1.89x |
| RNEA-deriv | 2.00x - 2.18x | 1.89x - 2.03x |
| ABA-deriv | 1.75x - 1.98x | 1.80x - 1.94x |
| RNEA-jvp | 2.09x - 3.18x | 1.92x - 2.17x |
| ABA-jvp | 1.42x - 1.84x | 1.56x - 1.86x |
| RNEA-vjp | 2.07x - 2.92x | 1.84x - 2.12x |
| ABA-vjp | 1.56x - 1.81x | 1.65x - 1.88x |
| Constrained-ABA | 1.55x - 1.83x | 1.67x - 1.85x |
| Constrained-ABA-deriv | 1.31x - 1.63x | 1.37x - 1.67x |
| AG | 1.26x - 2.40x | 1.69x - 1.88x |
| CMM | 2.02x - 3.22x | 1.91x - 2.07x |
| Centroidal-deriv | 1.77x - 1.91x | 1.78x - 1.85x |
<!-- bench:end cuda-precision-gain -->
