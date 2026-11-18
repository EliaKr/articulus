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
| 1 | 6,153 | 6,174 | 6,335 | 233,902 | 67,013 |
| 16 | 1,474 | 800 | 786 | 14,923 | 4,434 |
| 32 | 1,499 | 475 | 606 | 7,502 | 2,245 |
| 64 | 1,494 | 404 | 404 | 3,771 | 1,128 |
| 128 | 1,500 | 333 | 309 | 1,857 | 563 |
| 256 | 1,515 | 285 | 241 | 1,419 | 277 |
| 512 | 1,487 | 258 | 211 | 775 | 373 |
| 1024 | 1,499 | 247 | 200 | 394 | 227 |
| 2048 | 1,508 | 239 | 192 | 237 | 155 |
| 4096 | 1,494 | 231 | 191 | 166 | 125 |
<!-- bench:end sweep-g1-aba -->

<!-- bench:begin sweep-g1-aba-deriv -->
| Robots | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 24,824 | 24,661 | 24,767 | 1,261,984 | 457,164 |
| 16 | 6,533 | 2,661 | 2,588 | 92,544 | 42,895 |
| 32 | 6,592 | 1,689 | 1,687 | 53,016 | 28,492 |
| 64 | 6,607 | 1,777 | 1,143 | 26,816 | 14,321 |
| 128 | 6,669 | 1,603 | 1,079 | 13,823 | 7,284 |
| 256 | 6,632 | 1,219 | 953 | 7,188 | 3,842 |
| 512 | 6,738 | 1,090 | 986 | 4,046 | 2,107 |
| 1024 | 6,806 | 1,254 | 1,512 | 2,372 | 1,287 |
| 2048 | 7,197 | 1,503 | 1,601 | 1,505 | 899 |
| 4096 | 7,736 | 1,634 | 1,634 | 1,212 | 690 |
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
P (CPU vs Pinocchio)   = Pinocchio time / Articulus CPU time
SIMD / CUDA vs CPU     = Articulus CPU time / Articulus batched time per robot
```

All values use compute-only timings, the batched backends at 4096 robots against one
scalar robot; a value above `1.00x` means the second is faster. End-to-end speed-ups are
intentionally not mixed into these values because transfer and copy costs are workload-
and interface-dependent. The ranges are over the robots of the family tables.

<!-- bench:begin speedup-ranges -->
Speed-up ranges over the robots; batched backends at 4096 robots against the single-robot CPU time (per robot).

| Operation | P: Articulus vs Pinocchio | SIMD 1T vs CPU | SIMD 8T vs CPU | SIMD 16T vs CPU | CUDA f64 vs CPU | CUDA f32 vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| RNEA | 1.76x - 2.19x | 1.98x - 2.40x | 9.17x - 13.78x | 13.78x - 17.03x | 18.81x - 21.46x | 41.56x - 65.92x |
| ABA | 1.52x - 1.75x | 1.99x - 2.12x | 9.54x - 13.72x | 14.05x - 16.64x | 17.60x - 19.13x | 23.79x - 25.29x |
| CRBA | 0.92x - 1.21x | 0.67x - 2.01x | 1.63x - 10.60x | 1.63x - 13.92x | 13.60x - 18.02x | 32.04x - 52.46x |
| RNEA derivatives | 1.21x - 1.27x | 1.14x - 2.47x | 3.36x - 14.06x | 3.42x - 18.34x | 8.86x - 10.87x | 18.93x - 22.95x |
| ABA derivatives | 1.04x - 1.18x | 1.27x - 2.31x | 2.35x - 13.69x | 2.86x - 16.87x | 8.75x - 11.84x | 15.91x - 21.15x |
| Mass-matrix inverse | 0.77x - 0.90x | 1.27x - 1.86x | 5.43x - 11.67x | 5.21x - 14.12x | 11.35x - 13.46x | 18.67x - 20.31x |
| Forward kinematics | 1.10x - 1.44x | 1.40x - 2.20x | 2.36x - 10.77x | 2.21x - 13.20x | 15.59x - 21.31x | 49.45x - 66.22x |
| Frame poses | 0.62x - 0.89x | 0.96x - 3.07x | 1.13x - 10.32x | 1.09x - 10.99x | 18.96x - 22.30x | 36.13x - 53.00x |
| FK + frames | 0.91x - 1.16x | 1.15x - 1.82x | 1.47x - 4.60x | 1.40x - 5.22x | 14.96x - 20.47x | 44.97x - 52.98x |
| Body velocity | 1.05x - 1.37x | 1.19x - 1.99x | 1.63x - 7.81x | 1.58x - 9.27x | 17.51x - 20.87x | 43.58x - 57.72x |
| Target frame velocity | 2.44x - 2.55x | 1.15x - 1.47x | 0.52x - 0.55x | 0.57x - 0.60x | 8.06x - 8.56x | 10.16x - 10.73x |
| Body acceleration | 1.31x - 1.66x | 1.11x - 1.95x | 1.49x - 5.16x | 1.46x - 6.53x | 19.75x - 21.33x | 38.70x - 53.62x |
| Target frame acceleration | 2.59x - 2.74x | 1.09x - 1.39x | 0.48x - 0.51x | 0.53x - 0.56x | 7.54x - 8.11x | 9.47x - 10.04x |
| Jacobian tree (cached) | 0.98x - 1.22x | 0.80x - 2.71x | 1.90x - 7.70x | 2.00x - 10.73x | 19.55x - 25.12x | 35.16x - 52.44x |
| Body Jacobian, local (with FK) | 0.84x - 0.99x | 0.95x - 1.74x | 3.01x - 10.55x | 2.84x - 11.49x | 19.39x - 23.37x | 41.91x - 62.57x |
| Frame Jacobian, local (with FK) | 0.80x - 0.98x | 0.95x - 1.72x | 3.20x - 10.44x | 2.84x - 11.42x | 19.38x - 22.50x | 42.12x - 62.30x |
| COM Jacobian | 0.98x - 1.16x | 1.60x - 2.23x | 2.74x - 10.28x | 2.52x - 12.99x | 20.91x - 25.10x | 42.34x - 69.39x |
| Constrained ABA | - | 2.22x - 2.62x | 11.08x - 15.23x | 17.32x - 18.97x | 20.01x - 22.16x | 33.14x - 38.38x |
| Constrained ABA derivatives | - | 0.73x - 2.71x | 2.01x - 12.59x | 2.27x - 16.05x | 3.64x - 13.21x | 5.90x - 21.62x |
| Centroidal derivatives | 1.33x - 1.47x | 1.07x - 1.59x | 5.51x - 7.47x | 7.13x - 12.05x | 18.66x - 20.57x | 34.51x - 41.79x |
<!-- bench:end speedup-ranges -->

How many times faster the float kernels are than the double kernels on the GPU (same model,
same inputs; the range is over the robots):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.21x - 3.07x | 1.94x - 2.09x |
| ABA | 1.32x - 1.36x | 1.54x - 1.59x |
| CRBA | 2.36x - 3.24x | 1.83x - 2.00x |
| Forward kinematics | 2.49x - 3.34x | 1.82x - 1.98x |
| Frame poses | 1.62x - 2.79x | 1.92x - 2.00x |
| Body velocity | 2.22x - 3.26x | 1.74x - 1.93x |
| Body acceleration | 1.96x - 2.60x | 1.74x - 1.90x |
| Target frame velocity | 1.22x - 1.27x | 1.94x - 1.99x |
| Jacobian tree | 1.69x - 2.62x | 1.96x - 2.04x |
| Body Jacobian, local (with FK) | 2.16x - 3.11x | 1.75x - 1.90x |
| Frame Jacobian, local (with FK) | 2.17x - 3.11x | 1.75x - 1.90x |
<!-- bench:end cuda-precision-gain -->
