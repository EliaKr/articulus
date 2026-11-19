---
hide:
  - toc
---

# Batch size and speed-ups

## Batch size

Per-robot time over the whole sweep for G1, ABA and the ABA derivatives (ns per robot):

<!-- bench:begin sweep-g1-aba -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 6,234 | 5,877 | 5,843 | 236,231 | 67,038 |
| 16 | 1,462 | 784 | 780 | 14,877 | 4,277 |
| 32 | 1,484 | 463 | 594 | 7,475 | 2,144 |
| 64 | 1,471 | 374 | 397 | 3,738 | 1,075 |
| 128 | 1,456 | 316 | 301 | 1,847 | 537 |
| 256 | 1,491 | 288 | 244 | 1,430 | 269 |
| 512 | 1,466 | 254 | 214 | 780 | 374 |
| 1024 | 1,499 | 240 | 199 | 399 | 226 |
| 2048 | 1,465 | 236 | 195 | 240 | 153 |
| 4096 | 1,478 | 227 | 190 | 167 | 126 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 26,003 | 25,575 | 25,747 | 1,277,856 | 478,940 |
| 16 | 6,510 | 2,366 | 2,340 | 93,216 | 43,985 |
| 32 | 6,601 | 1,204 | 1,217 | 53,772 | 28,915 |
| 64 | 6,577 | 1,123 | 1,056 | 27,062 | 14,443 |
| 128 | 6,572 | 1,068 | 972 | 13,896 | 7,370 |
| 256 | 6,652 | 1,025 | 902 | 7,250 | 3,854 |
| 512 | 6,532 | 973 | 879 | 4,095 | 2,087 |
| 1024 | 6,589 | 961 | 909 | 2,437 | 1,295 |
| 2048 | 6,754 | 1,015 | 1,033 | 1,549 | 906 |
| 4096 | 6,766 | 1,040 | 1,035 | 1,253 | 715 |
<!-- bench:end sweep-g1-aba-deriv -->

A CUDA call costs a launch whatever the batch, so at small batches it is far slower per
robot than the CPU; SIMD's per-robot cost is flat from about 16 robots on one thread and
keeps falling with the threads up to a few hundred robots, except for the algorithms with
large outputs (the ABA derivatives above), whose threaded cost rises again past about 512
robots once the outputs no longer fit in the caches. Where CUDA in double precision passes
SIMD on 16 threads depends on the algorithm: RNEA at 2048-4096 robots, ABA at 4096, forward
kinematics at 512-2048, CRBA and the centroidal matrices at 2048-4096; the mass-matrix inverse and the dense derivatives only on Talos (2048-4096
robots), not on the other robots within 4096.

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
compute-only timings, in two tables: at 256 robots, SIMD only (a CUDA launch is spread over
too few robots there; the sweeps above show where CUDA takes over), and at 4096 robots, the
operating point of the family tables; a value above `1.00x` means `X` (or, for `P`, Articulus)
is faster. The CUDA f32 columns compare single precision with double-precision baselines.
End-to-end speed-ups are intentionally not mixed into these values because transfer and copy
costs are workload- and interface-dependent. The ranges are over the robots of the family
tables.

<!-- bench:begin speedup-ranges -->
Speed-up ranges over the robots, compute only, per robot. P: one robot on one thread each (the same in both tables). The batched columns: the best Pinocchio or the best Articulus scalar CPU, each looping over the same batch on its fastest of 1, 8 and 16 threads, against the batched backend (SIMD on its fastest thread count).

**256 robots**

| Operation | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU |
|---|---:|---:|---:|
| RNEA | 1.83x - 2.25x | 1.31x - 2.49x | 1.08x - 1.50x |
| ABA | 1.52x - 1.77x | 1.53x - 2.28x | 1.21x - 1.47x |
| CRBA | 0.94x - 1.25x | 0.94x - 1.41x | 0.85x - 1.19x |
| RNEA derivatives | 1.22x - 1.29x | 1.45x - 1.76x | 1.26x - 1.70x |
| ABA derivatives | 1.01x - 1.15x | 1.39x - 1.69x | 1.19x - 1.64x |
| Mass-matrix inverse | 0.80x - 0.95x | 1.02x - 1.11x | 1.15x - 1.27x |
| Forward kinematics | 1.11x - 1.41x | 1.12x - 2.05x | 0.96x - 1.59x |
| Frame poses | 0.67x - 0.87x | 1.07x - 3.44x | 1.11x - 5.13x |
| FK + frames | 0.91x - 1.16x | 0.75x - 1.59x | 0.72x - 1.44x |
| Body velocity | 1.06x - 1.36x | 0.57x - 1.32x | 0.54x - 1.06x |
| Target frame velocity | 1.46x - 1.47x | 4.53x - 5.15x | 3.09x - 3.52x |
| Body acceleration | 1.34x - 1.63x | 0.54x - 1.00x | 0.43x - 0.68x |
| Target frame acceleration | 1.44x - 1.47x | 4.51x - 5.37x | 3.12x - 3.66x |
| Jacobian tree (cached) | 0.99x - 1.23x | 1.34x - 2.64x | 1.25x - 2.84x |
| Body Jacobian, local (with FK) | 0.84x - 1.00x | 0.88x - 1.03x | 0.95x - 0.99x |
| Frame Jacobian, local (with FK) | 0.81x - 0.99x | 0.89x - 1.01x | 0.91x - 0.95x |
| COM Jacobian | 0.98x - 1.17x | 0.50x - 1.15x | 0.51x - 1.01x |
| Constrained ABA | - | - | 1.45x - 1.59x |
| Constrained ABA derivatives | - | - | 0.66x - 1.36x |
| Centroidal derivatives | 1.34x - 1.46x | 1.40x - 1.80x | 1.34x - 1.57x |

**4096 robots**

| Operation | P: Articulus vs Pinocchio | SIMD vs best Pinocchio | SIMD vs best CPU | CUDA f64 vs best Pinocchio | CUDA f64 vs best CPU | CUDA f32 vs best Pinocchio | CUDA f32 vs best CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNEA | 1.83x - 2.25x | 2.19x - 3.13x | 1.56x - 1.85x | 3.25x - 3.54x | 1.97x - 2.40x | 7.71x - 11.86x | 4.65x - 8.43x |
| ABA | 1.52x - 1.77x | 2.04x - 2.47x | 1.50x - 1.63x | 2.42x - 2.90x | 1.80x - 1.84x | 3.31x - 3.87x | 2.42x - 2.51x |
| CRBA | 0.94x - 1.25x | 0.78x - 1.75x | 0.62x - 1.58x | 1.85x - 2.57x | 1.52x - 2.06x | 3.52x - 5.40x | 2.89x - 4.80x |
| RNEA derivatives | 1.22x - 1.29x | 1.03x - 2.03x | 0.91x - 1.99x | 1.04x - 1.20x | 1.02x - 1.16x | 2.23x - 2.55x | 2.04x - 2.49x |
| ABA derivatives | 1.01x - 1.15x | 1.24x - 1.80x | 1.15x - 1.85x | 1.05x - 1.26x | 1.04x - 1.24x | 1.95x - 2.22x | 1.89x - 2.25x |
| Mass-matrix inverse | 0.80x - 0.95x | 0.90x - 1.20x | 1.04x - 1.43x | 0.91x - 1.04x | 1.06x - 1.26x | 1.42x - 1.59x | 1.64x - 1.93x |
| Forward kinematics | 1.11x - 1.41x | 0.45x - 1.84x | 0.32x - 1.63x | 2.80x - 3.87x | 2.36x - 2.82x | 8.56x - 10.76x | 6.76x - 9.56x |
| Frame poses | 0.67x - 0.87x | 1.00x - 2.59x | 1.06x - 2.07x | 4.89x - 17.89x | 3.65x - 18.90x | 11.39x - 45.16x | 8.51x - 47.71x |
| FK + frames | 0.91x - 1.16x | 0.56x - 0.91x | 0.55x - 0.78x | 2.77x - 11.03x | 2.37x - 10.21x | 7.23x - 28.77x | 6.53x - 26.65x |
| Body velocity | 1.06x - 1.36x | 0.25x - 1.11x | 0.19x - 1.01x | 2.57x - 3.07x | 2.21x - 2.61x | 6.33x - 8.46x | 5.22x - 7.83x |
| Target frame velocity | 1.46x - 1.47x | 2.59x - 2.79x | 2.12x - 2.33x | 17.31x - 18.02x | 14.56x - 14.72x | 20.84x - 21.65x | 17.40x - 17.68x |
| Body acceleration | 1.34x - 1.63x | 0.26x - 0.94x | 0.17x - 0.74x | 2.89x - 3.42x | 2.10x - 2.48x | 6.80x - 9.04x | 4.79x - 7.24x |
| Target frame acceleration | 1.44x - 1.47x | 2.77x - 2.92x | 2.26x - 2.46x | 17.31x - 17.89x | 14.57x - 14.76x | 20.75x - 21.55x | 17.41x - 17.75x |
| Jacobian tree (cached) | 0.99x - 1.23x | 1.46x - 8.32x | 1.44x - 5.53x | 5.52x - 25.39x | 4.91x - 20.59x | 12.03x - 43.03x | 11.84x - 34.91x |
| Body Jacobian, local (with FK) | 0.84x - 1.00x | 0.45x - 1.20x | 0.45x - 1.39x | 1.78x - 2.16x | 1.81x - 2.45x | 2.77x - 4.52x | 2.81x - 5.10x |
| Frame Jacobian, local (with FK) | 0.81x - 0.99x | 0.44x - 1.19x | 0.46x - 1.40x | 1.74x - 2.07x | 1.82x - 2.44x | 2.74x - 4.40x | 2.84x - 5.13x |
| COM Jacobian | 0.98x - 1.17x | 0.35x - 1.37x | 0.30x - 1.37x | 2.48x - 2.79x | 2.23x - 2.79x | 5.06x - 7.86x | 4.36x - 7.74x |
| Constrained ABA | - | - | 1.63x - 1.76x | - | 1.72x - 1.91x | - | 2.95x - 3.35x |
| Constrained ABA derivatives | - | - | 0.70x - 1.98x | - | 0.43x - 1.40x | - | 0.70x - 2.30x |
| Centroidal derivatives | 1.34x - 1.46x | 1.58x - 1.75x | 1.45x - 1.64x | 2.28x - 2.46x | 2.09x - 2.19x | 4.05x - 4.21x | 3.64x - 4.03x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.31x - 3.52x | 1.95x - 2.14x |
| ABA | 1.33x - 1.38x | 1.55x - 1.60x |
| CRBA | 1.59x - 2.71x | 1.76x - 1.94x |
| Forward kinematics | 2.71x - 3.47x | 1.85x - 2.25x |
| Frame poses | 1.69x - 2.74x | 1.93x - 2.37x |
| Body velocity | 2.33x - 3.27x | 1.81x - 2.21x |
| Body acceleration | 2.25x - 3.00x | 1.80x - 2.18x |
| Target frame velocity | 1.19x - 1.20x | 1.90x - 2.01x |
| Jacobian tree | 1.70x - 2.62x | 1.98x - 2.06x |
| Body Jacobian, local (with FK) | 1.55x - 2.19x | 1.69x - 1.88x |
| Frame Jacobian, local (with FK) | 1.56x - 2.21x | 1.71x - 1.88x |
<!-- bench:end cuda-precision-gain -->
