# Benchmarks

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-11-17
- Articulus revision: `5a1b175`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.92
- CUDA launch policy: automatic batch-aware block-size selection

## At a glance

![Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos, for 16 to 4096 robots, on every backend](figures/batch-light.svg#only-light)
![Time per complete batch of RNEA, ABA, the ABA derivatives and the ABA VJP on Go2, G1 and Talos, for 16 to 4096 robots, on every backend](figures/batch-dark.svg#only-dark)

Time per complete batch (log scale) for 16 to 4096 robots: Pinocchio and the scalar CPU on
one thread (robot by robot) and on 16 threads, SIMD on 1 and 16 threads, and CUDA. The
labels give the speed-up over Pinocchio of each SIMD bar (Pinocchio on the same number of
threads) and of each CUDA bar (Pinocchio on its fastest thread count; "<1×" where CUDA is
slower), compute only; the hatched caps are what the end-to-end call adds to compute (copies
on the host, transfers on the GPU). Pinocchio has no VJP: in the ABA VJP row its bars are the
ABA derivatives followed by the products with the cotangent.

![Heatmaps of the speed-up of the scalar CPU on 16 threads, SIMD on 16 threads, CUDA double and CUDA float over Pinocchio, per robot, algorithm and batch size](figures/speedup-light.svg#only-light)
![Heatmaps of the speed-up of the scalar CPU on 16 threads, SIMD on 16 threads, CUDA double and CUDA float over Pinocchio, per robot, algorithm and batch size](figures/speedup-dark.svg#only-dark)

Speed-up over Pinocchio running the same batch on as many threads (CUDA: on its fastest
thread count), per robot, algorithm and batch size, compute (top) and end-to-end (bottom). The
first column is Articulus's scalar algorithms looped over the batch the same way (no SIMD).
Pinocchio has no VJP: the VJP rows compare with its derivatives followed by the products with
the cotangent (compute only; the products have no end-to-end timing). Blue: Articulus faster; red:
Pinocchio faster.

![Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot](figures/products-light.svg#only-light)
![Heatmaps of the speed-up of the matrix-free RNEA and ABA JVPs and VJPs over the dense Jacobian route, per robot](figures/products-dark.svg#only-dark)

Matrix-free JVPs and VJPs against the dense Jacobian plus a matrix-vector product, on one
robot (CPU) and on 4096 robots (SIMD, 16 threads).

![Heatmaps of whole-problem times of GRiD, frax and Bard over Articulus, per problem, robot and batch size](figures/problems-light.svg#only-light)
![Heatmaps of whole-problem times of GRiD, frax and Bard over Articulus, per problem, robot and batch size](figures/problems-dark.svg#only-dark)

Whole problems (simulation, trajectory optimization, BPTT, IK) against GRiD, frax and
Bard: their time per batch over Articulus's, in single precision, end-to-end on both
sides (see "Whole problems" below).

![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size](figures/problems-best-light.svg#only-light)
![Heatmap of the fastest other library's time over the fastest Articulus scheme's, per problem, robot and batch size](figures/problems-best-dark.svg#only-dark)

The same problems, best against best: the fastest other library (any backend and timing mode)
over the fastest Articulus scheme. The cell border gives the Articulus scheme (SIMD on one
thread or CUDA), the small line the other library.

The figures are drawn by `scripts/benchmarks/make_figures.py` from the same results as
the tables.

## Interpretation

The main conclusions from this snapshot (every range is from the generated tables above;
see the variability summary for how much a single cell can be trusted):

- **One robot, against Pinocchio.** The scalar CPU is faster for RNEA (1.76-2.19x), ABA
  (1.52-1.75x), the RNEA derivatives (1.21-1.27x), the ABA derivatives (1.04-1.18x), the
  centroidal derivatives (1.33-1.47x), forward kinematics (1.10-1.44x), body velocities and
  accelerations, and the target-frame queries (2.4-2.7x). It is level on CRBA (0.92-1.21x)
  and behind on the standalone mass-matrix inverse (0.77-0.90x), on frame poses
  (0.62-0.89x, small cells and among the noisier ones) and on the local-frame target
  Jacobians computed from `q` (0.80-0.99x). Pinocchio is a single-robot scalar reference
  here (Eigen may still vectorize inside one robot, which is not the same thing as packing
  robots across lanes).
- **SIMD.** On one thread, packing four robots per AVX2 lane set gives about 2x per robot
  for RNEA and ABA (1.98-2.40x); the memory-heavier rows gain less. The 8 physical cores add
  another 3.8-6.9x on RNEA and ABA, and hyper-threading (16 threads) another 14-53%. The
  target-frame queries, a few nanoseconds per robot, lose on the threaded backends: thread
  dispatch costs more than the query.
- **Threaded batches, against Pinocchio.** Looping Pinocchio over the batch on 16 threads
  is 11-12x faster than one thread for RNEA and ABA at 4096 robots, and SIMD on 16 threads
  is still 2.1-3.0x (RNEA) and 2.0-2.5x (ABA) faster. For CRBA, the mass-matrix inverse and
  the dense derivatives it is 1.2-2.1x faster on the smaller robots (A1, Arm, Go2, Panda) but
  behind on the large outputs: Talos from 1024 robots (0.38-0.49x) and G1 at 4096 (0.74-0.96x).
  There SIMD scales only 2.2-2.4x from 1 to 16 threads (Talos; 6-7.6x on the smaller
  robots) and is slower than Articulus's own scalar loop on 16 threads (Talos CRBA: 0.41x):
  most likely because the coordinate-major batch layout spreads each robot's output over the
  whole batch (tens of megabytes in all), while the loops write one contiguous block per
  robot. The scalar loops keep their single-robot ratios (RNEA 1.36-1.68x, ABA 1.30-1.58x
  over Pinocchio on 16 threads).
- **CUDA** is 14-21x (double) and 24-66x (single precision) faster per robot than one scalar
  CPU robot for the dynamics at 4096 robots, and the dense derivatives 9-12x and 16-23x.
  Single precision gains the most on the kinematics and RNEA (2.2-3.3x over double) and the
  least on ABA (1.3x) and the target-frame queries (1.2x). At small batches a CUDA call is
  launch-bound and slower than the CPU (see "Batch size").
- **End-to-end** values show the transfer floor: for small algorithms, moving the state and
  outputs can dominate the device computation, and for the dense outputs (CRBA, the inverse,
  the derivatives) the transfers leave CUDA behind Pinocchio on 16 threads even at 4096
  robots (see the speed-up figure). Applications should keep data resident on the device
  when chaining several CUDA algorithms (the Python bindings' `*_cuda` forms and
  `articulus.torch` do).
- **Matrix-free products** beat the dense route on every robot and backend, by more on the
  larger robots (see the products figure): the RNEA products are 2.7-3.4x faster on one CPU
  robot and 3.1-28x on 4096 robots on SIMD with 16 threads (Talos 27-28x), the ABA products
  1.7-2.7x and 2.3-21x.
