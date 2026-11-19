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
| 1 | 5,935 | 5,944 | 5,935 | 235,292 | 66,886 |
| 16 | 1,474 | 758 | 756 | 14,884 | 4,265 |
| 32 | 1,483 | 467 | 606 | 7,478 | 2,141 |
| 64 | 1,461 | 381 | 401 | 3,743 | 1,073 |
| 128 | 1,471 | 332 | 303 | 1,850 | 538 |
| 256 | 1,466 | 299 | 241 | 1,425 | 270 |
| 512 | 1,481 | 259 | 209 | 779 | 377 |
| 1024 | 1,462 | 247 | 200 | 397 | 225 |
| 2048 | 1,473 | 238 | 192 | 240 | 154 |
| 4096 | 1,469 | 234 | 187 | 168 | 126 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 26,048 | 25,948 | 26,144 | 1,271,640 | 478,944 |
| 16 | 6,575 | 2,345 | 2,337 | 93,138 | 43,932 |
| 32 | 6,552 | 1,208 | 1,852 | 53,712 | 28,879 |
| 64 | 6,564 | 1,146 | 1,053 | 27,032 | 14,443 |
| 128 | 6,585 | 1,077 | 959 | 13,873 | 7,334 |
| 256 | 6,552 | 1,033 | 911 | 7,238 | 3,843 |
| 512 | 6,610 | 972 | 881 | 4,073 | 2,058 |
| 1024 | 6,669 | 954 | 912 | 2,427 | 1,276 |
| 2048 | 6,729 | 1,016 | 1,029 | 1,553 | 904 |
| 4096 | 6,838 | 1,072 | 1,028 | 1,254 | 715 |
<!-- bench:end sweep-g1-aba-deriv -->

A CUDA call costs a launch whatever the batch, so at small batches it is far slower per
robot than the CPU; SIMD's per-robot cost is flat from about 16 robots on one thread and
keeps falling with the threads up to a few hundred robots, except for the algorithms with
large outputs (the ABA derivatives above), whose threaded cost rises again past about 512
robots once the outputs no longer fit in the caches. Where CUDA in double precision passes
SIMD on 16 threads depends on the algorithm: RNEA and ABA at 2048-4096 robots, forward
kinematics at 512-2048, CRBA at 1024-2048, the centroidal matrices at 2048-4096; the mass-matrix
inverse and the dense derivatives only on G1 and Talos (512-4096 robots), not on the smaller
robots within 4096.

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
Speed-up ranges over the robots; batched backends at 4096 robots against the single-robot CPU time (per robot).

| Operation | P: Articulus vs Pinocchio | SIMD 1T vs CPU | SIMD 8T vs CPU | SIMD 16T vs CPU | CUDA f64 vs CPU | CUDA f32 vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.75x - 2.19x | 2.12x - 2.40x | 10.12x - 13.46x | 13.67x - 17.14x | 19.20x - 21.95x | 44.33x - 74.22x |
| ABA | 1.51x - 1.74x | 2.08x - 2.16x | 10.64x - 14.32x | 14.51x - 16.56x | 17.96x - 18.94x | 24.51x - 25.36x |
| CRBA | 0.90x - 1.21x | 1.01x - 2.03x | 2.73x - 9.74x | 2.63x - 13.13x | 9.09x - 15.98x | 14.47x - 39.79x |
| RNEA derivatives | 1.22x - 1.28x | 1.51x - 2.54x | 7.41x - 14.08x | 6.91x - 18.10x | 8.36x - 10.51x | 17.96x - 22.42x |
| ABA derivatives | 1.03x - 1.15x | 1.59x - 2.33x | 9.35x - 13.78x | 7.42x - 16.75x | 8.36x - 11.34x | 15.13x - 20.50x |
| Mass-matrix inverse | 0.78x - 0.95x | 1.47x - 1.80x | 8.59x - 11.19x | 9.52x - 13.23x | 9.52x - 11.54x | 15.23x - 17.75x |
| Forward kinematics | 1.11x - 1.47x | 1.44x - 2.22x | 2.40x - 10.71x | 2.26x - 12.40x | 16.22x - 21.55x | 55.62x - 72.74x |
| Frame poses | 0.63x - 0.88x | 0.98x - 3.24x | 1.12x - 10.31x | 1.09x - 10.92x | 18.85x - 21.99x | 36.43x - 52.55x |
| FK + frames | 0.93x - 1.18x | 1.17x - 1.86x | 1.45x - 4.54x | 1.40x - 5.17x | 15.47x - 20.52x | 47.56x - 54.22x |
| Body velocity | 1.06x - 1.35x | 1.19x - 1.99x | 1.66x - 7.42x | 1.62x - 8.14x | 17.98x - 21.51x | 45.59x - 59.34x |
| Target frame velocity | 2.44x - 2.50x | 1.16x - 1.31x | 0.51x - 0.52x | 0.57x - 0.59x | 8.56x - 8.75x | 10.25x - 10.58x |
| Body acceleration | 1.35x - 1.64x | 1.12x - 1.94x | 1.59x - 4.86x | 1.56x - 6.29x | 19.85x - 21.61x | 45.64x - 65.81x |
| Target frame acceleration | 2.58x - 2.68x | 1.07x - 1.24x | 0.47x - 0.49x | 0.53x - 0.56x | 7.96x - 8.27x | 9.57x - 9.92x |
| Jacobian tree (cached) | 0.99x - 1.26x | 0.78x - 2.72x | 1.86x - 7.37x | 1.98x - 10.01x | 19.48x - 25.00x | 34.57x - 52.54x |
| Body Jacobian, local (with FK) | 0.86x - 0.97x | 0.98x - 1.76x | 3.32x - 7.50x | 3.79x - 10.32x | 14.21x - 17.73x | 22.15x - 37.48x |
| Frame Jacobian, local (with FK) | 0.83x - 0.95x | 0.99x - 1.74x | 3.38x - 7.51x | 3.84x - 10.28x | 14.21x - 17.54x | 22.51x - 37.40x |
| COM Jacobian | 0.97x - 1.16x | 1.60x - 2.26x | 2.92x - 8.51x | 2.81x - 12.03x | 21.01x - 24.81x | 41.75x - 63.94x |
| Constrained ABA | - | 2.23x - 2.66x | 9.58x - 15.16x | 16.13x - 18.75x | 18.73x - 21.25x | 32.11x - 37.08x |
| Constrained ABA derivatives | - | 1.17x - 2.80x | 5.70x - 12.57x | 5.69x - 16.50x | 3.43x - 12.65x | 5.65x - 20.55x |
| Centroidal derivatives | 1.32x - 1.46x | 1.56x - 1.80x | 8.62x - 11.17x | 11.70x - 13.98x | 17.82x - 19.73x | 30.29x - 36.03x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.31x - 3.38x | 1.97x - 2.14x |
| ABA | 1.33x - 1.38x | 1.55x - 1.60x |
| CRBA | 1.59x - 2.76x | 1.76x - 1.94x |
| Forward kinematics | 2.69x - 3.43x | 1.86x - 2.33x |
| Frame poses | 1.66x - 2.78x | 1.94x - 2.42x |
| Body velocity | 2.32x - 3.30x | 1.80x - 2.21x |
| Body acceleration | 2.24x - 3.14x | 1.82x - 2.20x |
| Target frame velocity | 1.20x - 1.22x | 1.93x - 2.01x |
| Jacobian tree | 1.70x - 2.61x | 1.94x - 2.02x |
| Body Jacobian, local (with FK) | 1.56x - 2.18x | 1.70x - 1.88x |
| Frame Jacobian, local (with FK) | 1.57x - 2.20x | 1.73x - 1.88x |
<!-- bench:end cuda-precision-gain -->
