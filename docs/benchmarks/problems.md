---
hide:
  - toc
---

# Whole problems

The tables above time one call. These time whole problems as a user of each library would
write them, on each library's own fastest path, with the same math everywhere: the same
integrator, controller, gains, horizon, targets, solver and seeds, and outputs checked between
the libraries (`problem_benchmark.py --check`; every library agrees with Articulus to 1e-3
relative in float and 1e-8 in double for one-shot problems, 1e-2 and 1e-6 for BPTT and IK). Each
cell is the whole batch's wall time, in milliseconds, from host inputs to synchronized results,
the mean of a 2 s run after one untimed warm-up; the fastest of each row is bold.

| Problem | What one cell does |
|---|---|
| `sim` | 100 steps of 1 ms: PD control, semi-implicit Euler, the floating base integrated on SE(3) |
| `sim_dr` | the same with per-robot masses and inertias (each scaled by 0.8-1.2, domain randomization) |
| `trajopt_fd` | one trajectory-optimization iteration on forward dynamics: `a`, `da/dq`, `da/dv`, `da/dtau` at every knot (batch = knots) |
| `trajopt_id` | the same on inverse dynamics: `tau`, `dtau/dq`, `dtau/dv`, `dtau/da` (= `M`) |
| `bptt` | backpropagation through time: 10 gradient steps on an open-loop torque sequence over a 50-step rollout |
| `ik` | differentiable IK on G1's hands and feet: 20 unrolled damped-least-squares iterations, then the gradient of a loss on the result with respect to the targets |

How each library runs them:

- **Articulus CPU**: the SIMD batch (`articulus.batch`, one thread) for every problem. `sim`,
  `sim_dr` and the trajopt problems call it directly; `bptt` and `ik` run their loops in NumPy,
  with the backward passes written out from the batch's VJPs (`aba_vjp`,
  `frame_kinematics_vjp`, `frame_jacobian_vjp`) and `articulus.manifold`'s SE(3) ones
  (`problems/native_impl.py`).
- **Articulus torch CPU**: `bptt` and `ik` on `articulus.torch` on the CPU (one PyTorch
  thread), differentiated by autograd, so they pay PyTorch's per-op dispatch.
- **Articulus CUDA**: the trajopt problems are one native batched call per derivative; the
  others run `articulus.torch` on CUDA tensors, replayed as a CUDA graph (`at.cuda_graph`, see
  [PyTorch: CUDA graphs](../guides/pytorch.md#cuda-graphs)), with the same code run eagerly beside it ("Articulus CUDA
  eager").
- **GRiD** (0.7.0, `30ccdacf`, CUDA only, its torch handle, float and double, launch
  configurations autotuned for this GPU): eager only, since its ops copy between the host and
  the device inside every call, which no CUDA graph can capture. One inertia table per handle,
  so no `sim_dr`. Its end-effector Jacobian kernel is not differentiable, so `ik`'s backward pass
  goes through its end-effector Hessian (a custom autograd function).
- **frax** (0.2.0, JAX 0.12.0.1): `jax.jit` of the whole cell (`lax.scan` loops), its
  derivatives by `jax.jacfwd`/`jax.grad`, CPU on one thread. Per-robot inertias go through a
  shallow copy of its `Robot` with traced arrays, not a public API. JAX may use 95% of the device
  (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`); with its default 75% cap, a 3.9 GiB scratch buffer
  found no room in its growing pool while almost nothing was in use. OOM marks the batch from
  which it still ran out of device memory.
- **Bard** (0.4.3, PyTorch, CPU and CUDA): `sim` and `ik` only. Its ABA and RNEA are not
  differentiable with respect to `q` (no trajopt or BPTT), and it has one inertia table per model
  (no `sim_dr`). Eager only, like GRiD: its TorchScript copies between the host and the device
  inside every call. Its kinematics return views of buffers that the next call overwrites, so
  `ik` clones them; and its "world" Jacobian of a floating base is not world-aligned, so `ik`
  uses the local one, rotated.

Snapshot: GRiD, frax and Bard 2026-11-09, Articulus 2026-11-18, the machine of the main report,
PyTorch 2.14.1 (CUDA 13.4), single runs.
Regenerate with `make_tables.py --compare DIR --doc docs/benchmarks/*.md docs/benchmarks/results/*.md` on a directory of
`problem_benchmark.py --out` results.

What the tables show:

- **CPU.** Articulus's SIMD batch is the fastest of all libraries at small batches in every
  problem but one cell (Go2 `sim` in float at one robot: 1.37 ms against 1.35 for frax on the
  CPU; level in double). For one G1 in float, `sim` takes 1.7 ms against 17 ms for frax on the
  GPU, a trajopt knot 0.04 ms, `bptt` 24 ms against frax's 61 on the CPU and 332 on the GPU, and
  `ik` 4.4 ms against 10.2 and 22.3. It stays the fastest up to 64-256 robots in the rollouts, trajopt and `bptt`; in
  `ik` the GPU takes over from 16 robots in float and 32 in double. frax on the CPU falls behind
  as the batch grows: 5-66 times slower in `sim` and `sim_dr` and 46-260 times in trajopt from
  16 robots, 8-31 times in `bptt` and 13-32 times in `ik` from 256.
- **`articulus.torch` on the CPU** costs 7-9 times the native loop at one robot in `bptt` and
  `ik` (G1 `bptt` in float: 179 ms against 24): about 300 µs of per-op dispatch and autograd
  bookkeeping per `bptt` step, where the whole native step takes about 50 µs. The gap closes as
  the batch grows (about 1.25 times in `bptt` at 4096), and in `ik` from a few hundred robots the
  torch path is up to 1.3 times faster than the native one, whose batched NumPy linear algebra
  (the solves, and products of transposed copies) costs more than PyTorch's.
- **Trajopt on CUDA.** GRiD is fastest up to about a thousand knots, Articulus from 2048 except
  on Go2 in float (G1 `trajopt_fd` float at 4096: 12.8 ms against GRiD's 16.3 and frax's 116).
  At one knot Articulus is 1.3-4.0 times faster than frax, except in G1 `trajopt_fd` in double
  (2.5 ms against 1.8); from a few hundred, frax's dense `jacfwd` derivatives are 3.7-14 times
  slower than both, and they run out of memory first.
- **Rollouts on CUDA.** Graphed Articulus leads the CUDA columns of `sim` and `sim_dr` at every
  batch size in both precisions (G1 `sim` in float: 11 ms at one robot against frax's 17, and
  57 ms at 4096 against 117), and of `bptt` everywhere except G1 in double up to 32 robots and Go2
  in double at 16, where frax, which compiles each whole cell into one XLA program, is up to 7%
  faster. In `ik`, graphed Articulus leads the CUDA columns at every batch size in both precisions
  (39 ms at 1024 in float against frax's 106); frax runs out of memory from 2048. Without a
  graph, Articulus's rollouts are dispatch-bound, flat at about 30-33 ms (`sim`, up to 128 robots
  in double and 1024 in float) or 81-86 ms (`ik`, up to 1024). GRiD pays the same dispatch and
  cannot be graphed.
- **Bard** is the slowest library on the GPU at every batch size, and slower than Articulus on
  the CPU everywhere. On CUDA its time is flat from one robot to 4096, about 10-15 ms per `sim`
  step and 1.0-1.3 s per `ik` solve, so it is dispatch-bound throughout; on the CPU it costs
  3-4.5 ms per `sim` step at one robot. Its CPU `ik` is faster than frax's from 128 robots in float
  and 64 in double (5.4 s against 42 s at 4096 in float), and it runs `ik` at 2048 and 4096
  robots on the GPU, where frax runs out of memory (1.1 s at 4096; Articulus 120 ms, GRiD
  285 ms).
- **What is left at small batches** is the CUDA kernels' latency in double precision: Articulus
  runs one thread per robot, so a single G1's ABA takes about 93 µs in float, level with GRiD's
  block per robot (88 µs), but 318 µs in double against GRiD's 189 ("GRiD" above).

## Forward simulation (`sim`)

### G1 (float)

<!-- bench:begin problems-sim-g1-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.71** | 2.03 | 439 | 11.3 | 31.3 | 85.6 | 16.7 | 1421 |
| 16 | **2.64** | 23.5 | 557 | 10.3 | 32.2 | 87.8 | 17.2 | 1471 |
| 32 | **4.26** | 49.1 | 643 | 10.3 | 32.3 | 88.2 | 18.8 | 1485 |
| 64 | **7.52** | 201 | 787 | 10.3 | 32.5 | 88.8 | 20.6 | 1483 |
| 128 | 13.4 | 433 | 1088 | **10.4** | 32.5 | 89.7 | 21 | 1488 |
| 256 | 26.2 | 1737 | 1701 | **10.5** | 32.6 | 95.6 | 23.3 | 1490 |
| 1024 | 100 | 2073 | 5891 | **28.5** | 32.7 | 119 | 37.7 | 1499 |
| 2048 | 204 | 2819 | 11913 | **36.8** | 38.6 | 152 | 65.1 | 1499 |
| 4096 | 396 | 5292 | 24711 | **56.9** | 59.1 | 217 | 117 | 1498 |
<!-- bench:end problems-sim-g1-float -->

### G1 (double)

<!-- bench:begin problems-sim-g1-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.67** | 2.22 | 445 | 31.2 | 33.4 | 88.2 | 31.6 | 1438 |
| 16 | **4.16** | 29.4 | 571 | 30.5 | 32.5 | 88.8 | 33 | 1468 |
| 32 | **7.19** | 58.9 | 659 | 30.6 | 32.6 | 91.9 | 35.7 | 1474 |
| 64 | **13.6** | 110 | 822 | 30.9 | 32.7 | 92.9 | 37.9 | 1475 |
| 128 | **25.9** | 199 | 1157 | 30.9 | 32.8 | 92.9 | 46.2 | 1480 |
| 256 | 50.3 | 343 | 1950 | **47.8** | 49.1 | 103 | 60.9 | 1488 |
| 1024 | 200 | 1786 | 7159 | **50.8** | 53.3 | 163 | 189 | 1485 |
| 2048 | 400 | 3860 | 14504 | **59.5** | 61.6 | 244 | 354 | 1495 |
| 4096 | 804 | 8909 | 29714 | **81.3** | 84 | 399 | 705 | 1546 |
<!-- bench:end problems-sim-g1-double -->

### Go2 (float)

<!-- bench:begin problems-sim-go2-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.37 | **1.35** | 306 | 8.03 | 29.9 | 86.6 | 12.7 | 964 |
| 16 | **1.94** | 12 | 382 | 7.16 | 30.9 | 88.5 | 12.5 | 998 |
| 32 | **2.91** | 25.3 | 433 | 7.12 | 31 | 88.2 | 13 | 1002 |
| 64 | **4.79** | 50.6 | 534 | 7.22 | 31 | 89 | 14.4 | 1010 |
| 128 | 8.34 | 91.1 | 728 | **7.26** | 31.3 | 89.1 | 16 | 1004 |
| 256 | 15.8 | 175 | 1119 | **7.44** | 31.1 | 90 | 17.2 | 1006 |
| 1024 | 59.5 | 2176 | 3943 | **16.8** | 31.1 | 97.3 | 24.9 | 1016 |
| 2048 | 119 | 3093 | 8017 | **21.1** | 31.3 | 106 | 37.6 | 1009 |
| 4096 | 235 | 2449 | 16841 | **32.7** | 34.6 | 124 | 67.9 | 1011 |
<!-- bench:end problems-sim-go2-float -->

### Go2 (double)

<!-- bench:begin problems-sim-go2-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.34** | 1.34 | 306 | 19.9 | 29.5 | 86.9 | 26.2 | 1000 |
| 16 | **2.9** | 15.2 | 392 | 19.6 | 30.6 | 89.4 | 20.4 | 1010 |
| 32 | **4.83** | 28.5 | 448 | 19.7 | 30.9 | 89.7 | 21.2 | 1012 |
| 64 | **8.48** | 59.5 | 559 | 20 | 30.7 | 89.9 | 23.3 | 997 |
| 128 | **15.7** | 110 | 775 | 20.5 | 31 | 91.1 | 29.2 | 997 |
| 256 | 29.8 | 197 | 1257 | **22.3** | 30.6 | 96.7 | 37.8 | 1002 |
| 1024 | 119 | 1209 | 4758 | **31.8** | 34.1 | 125 | 103 | 1007 |
| 2048 | 231 | 1605 | 9698 | **36.6** | 38.9 | 164 | 192 | 1013 |
| 4096 | 469 | 4228 | 20491 | **49** | 51.4 | 239 | 366 | 1026 |
<!-- bench:end problems-sim-go2-double -->

## Domain randomization (`sim_dr`)

### G1 (float)

<!-- bench:begin problems-sim-dr-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.72** | 2.15 | 11.3 | 30.5 | 16.2 |
| 16 | **2.65** | 23 | 9.95 | 31.3 | 17.1 |
| 32 | **4.24** | 45.7 | 9.99 | 31.4 | 17.5 |
| 64 | **7.5** | 91.9 | 9.97 | 31.4 | 18.7 |
| 128 | 13.7 | 699 | **10.1** | 31.5 | 20 |
| 256 | 26.4 | 1634 | **10.2** | 31.5 | 21.4 |
| 1024 | 105 | 2295 | **27.9** | 31.8 | 35.3 |
| 2048 | 199 | 2945 | **36.2** | 38.3 | 63.7 |
| 4096 | 401 | 5350 | **57.7** | 59.9 | 114 |
<!-- bench:end problems-sim-dr-g1-float -->

### G1 (double)

<!-- bench:begin problems-sim-dr-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.67** | 2.37 | 30.7 | 32.3 | 31.6 |
| 16 | **4.16** | 29.3 | 30.6 | 32.6 | 33.3 |
| 32 | **7.35** | 57.9 | 30.7 | 32.8 | 35 |
| 64 | **13.6** | 108 | 30.9 | 32.9 | 38.5 |
| 128 | **26.2** | 197 | 31 | 33 | 46.3 |
| 256 | 52 | 1941 | **48.4** | 50.8 | 62.1 |
| 1024 | 203 | 2501 | **51.3** | 53.7 | 196 |
| 2048 | 395 | 3856 | **60.4** | 62.7 | 367 |
| 4096 | 807 | 8863 | **82.1** | 84.3 | 732 |
<!-- bench:end problems-sim-dr-g1-double -->

### Go2 (float)

<!-- bench:begin problems-sim-dr-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.34** | 1.42 | 7.91 | 30.3 | 11.9 |
| 16 | **1.96** | 11.8 | 6.93 | 31.1 | 11.9 |
| 32 | **2.96** | 23.8 | 6.88 | 31.4 | 12.4 |
| 64 | **4.78** | 49.1 | 6.97 | 31.4 | 12.8 |
| 128 | 8.65 | 90 | **7.05** | 31.6 | 14.3 |
| 256 | 16 | 1060 | **7.23** | 31.4 | 15.4 |
| 1024 | 60.7 | 2456 | **16.8** | 31.5 | 22.9 |
| 2048 | 119 | 2818 | **21** | 31.8 | 36.4 |
| 4096 | 235 | 3368 | **33.2** | 35.1 | 65.1 |
<!-- bench:end problems-sim-dr-go2-float -->

### Go2 (double)

<!-- bench:begin problems-sim-dr-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.32** | 1.44 | 19.8 | 30.1 | 25.6 |
| 16 | **2.85** | 14.7 | 19.7 | 31 | 20.4 |
| 32 | **4.66** | 28.6 | 19.7 | 31.1 | 21.2 |
| 64 | **8.32** | 58.6 | 20 | 31.1 | 23.4 |
| 128 | **15.6** | 108 | 20.6 | 31.2 | 29.6 |
| 256 | 30.7 | 191 | **22.4** | 31 | 39.3 |
| 1024 | 119 | 2013 | **32.2** | 34 | 107 |
| 2048 | 232 | 1701 | **37.4** | 39.5 | 200 |
| 4096 | 467 | 4229 | **49.5** | 51.7 | 383 |
<!-- bench:end problems-sim-dr-go2-double -->

## Forward-dynamics trajopt (`trajopt_fd`)

### G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0419** | 1.88 | 0.943 | 0.376 | 1.24 |
| 16 | **0.083** | 14.3 | 1.3 | 0.409 | 1.98 |
| 32 | **0.162** | 39.1 | 1.72 | 0.448 | 2.41 |
| 64 | **0.319** | 82.4 | 1.8 | 0.547 | 3.13 |
| 128 | **0.638** | 165 | 2.06 | 0.766 | 5.09 |
| 256 | **1.29** | 331 | 2.5 | 1.35 | 9.19 |
| 1024 | 5.27 | 1351 | 4.51 | **4.48** | 33 |
| 2048 | 10.7 | 2557 | **8.18** | 8.18 | 59.5 |
| 4096 | 23.7 | 5038 | **13.9** | 16.3 | 116 |
<!-- bench:end problems-trajopt-fd-g1-float -->

### G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0424** | 1.95 | 2.18 | 0.55 | 1.8 |
| 16 | **0.161** | 31.1 | 2.73 | 0.631 | 3.67 |
| 32 | **0.32** | 66.5 | 3.31 | 0.724 | 6.39 |
| 64 | **0.63** | 135 | 3.59 | 0.914 | 14 |
| 128 | **1.26** | 273 | 4.06 | 1.43 | 20.6 |
| 256 | 2.51 | 545 | 4.68 | **2.45** | 35.8 |
| 1024 | 10.7 | 2223 | 9.68 | **8.52** | 119 |
| 2048 | 21.7 | 4444 | **15.2** | 16.9 | 232 |
| 4096 | 46.1 | 8797 | **27.1** | 33.1 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double -->

### Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0228** | 1.09 | 0.432 | 0.371 | 1.05 |
| 16 | **0.04** | 5.8 | 0.58 | 0.414 | 1.28 |
| 32 | **0.0761** | 10.6 | 0.727 | 0.399 | 1.45 |
| 64 | **0.146** | 22.8 | 0.766 | 0.413 | 1.78 |
| 128 | **0.29** | 58.2 | 0.845 | 0.479 | 2.59 |
| 256 | **0.569** | 118 | 1.03 | 0.593 | 3.95 |
| 1024 | 2.29 | 475 | 1.99 | **1.61** | 15.4 |
| 2048 | 4.65 | 952 | 3.05 | **2.69** | 26.1 |
| 4096 | 9.38 | 1867 | 5.53 | **5.15** | 46.3 |
<!-- bench:end problems-trajopt-fd-go2-float -->

### Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0229** | 1.06 | 1.04 | 0.36 | 1.44 |
| 16 | **0.0826** | 6.07 | 1.19 | 0.391 | 2.26 |
| 32 | **0.16** | 14.7 | 1.42 | 0.421 | 3 |
| 64 | **0.313** | 49.1 | 1.5 | 0.495 | 5.08 |
| 128 | **0.651** | 97.1 | 1.67 | 0.678 | 7.22 |
| 256 | 1.32 | 196 | 2.05 | **1.23** | 16.6 |
| 1024 | 4.76 | 800 | 3.64 | **3.58** | 49.6 |
| 2048 | 9.73 | 1601 | **5.88** | 7.18 | 93.5 |
| 4096 | 19.7 | 3232 | **10.5** | 12.8 | 177 |
<!-- bench:end problems-trajopt-fd-go2-double -->

## Inverse-dynamics trajopt (`trajopt_id`)

### G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0324** | 1.21 | 0.426 | 0.357 | 1.19 |
| 16 | **0.0609** | 5.88 | 0.643 | 0.414 | 1.43 |
| 32 | **0.112** | 11.6 | 0.819 | 0.455 | 1.74 |
| 64 | **0.219** | 30.8 | 0.922 | 0.53 | 2.48 |
| 128 | **0.434** | 59 | 1.13 | 0.692 | 3.81 |
| 256 | **0.882** | 125 | 1.53 | 1.16 | 5.75 |
| 1024 | 3.52 | 556 | **3.36** | 3.38 | 21.2 |
| 2048 | 7.15 | 1080 | **5.7** | 6.1 | 39.7 |
| 4096 | 15.2 | 2238 | **10.8** | 11.9 | 69.2 |
<!-- bench:end problems-trajopt-id-g1-float -->

### G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0331** | 1.19 | 1.11 | 0.372 | 1.42 |
| 16 | **0.113** | 7.68 | 1.31 | 0.449 | 2.8 |
| 32 | **0.218** | 26.2 | 1.63 | 0.534 | 5.96 |
| 64 | **0.441** | 49.3 | 1.83 | 0.717 | 5.74 |
| 128 | **0.882** | 101 | 2.24 | 1.16 | 9.97 |
| 256 | **1.76** | 217 | 2.8 | 1.95 | 22.1 |
| 1024 | 7.13 | 934 | 6.49 | **6.48** | 65.2 |
| 2048 | 14.9 | 1910 | **11.2** | 12.6 | 123 |
| 4096 | 32.5 | 3841 | **23.1** | 24.6 | 245 |
<!-- bench:end problems-trajopt-id-g1-double -->

### Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0187** | 0.763 | 0.256 | 0.374 | 0.994 |
| 16 | **0.0313** | 3.38 | 0.358 | 0.388 | 1.09 |
| 32 | **0.0597** | 4.78 | 0.436 | 0.415 | 1.24 |
| 64 | **0.105** | 9.02 | 0.477 | 0.44 | 1.46 |
| 128 | **0.207** | 18.4 | 0.561 | 0.493 | 1.77 |
| 256 | **0.403** | 45.6 | 0.701 | 0.611 | 2.73 |
| 1024 | 1.67 | 203 | 1.59 | **1.32** | 7.67 |
| 2048 | 3.33 | 414 | 2.53 | **2.23** | 18.2 |
| 4096 | 6.8 | 830 | 4.71 | **4.28** | 31.4 |
<!-- bench:end problems-trajopt-id-go2-float -->

### Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0195** | 0.778 | 0.634 | 0.365 | 1.16 |
| 16 | **0.0626** | 3 | 0.704 | 0.394 | 1.75 |
| 32 | **0.118** | 5.48 | 0.849 | 0.426 | 2.12 |
| 64 | **0.238** | 12.2 | 0.924 | 0.489 | 3.09 |
| 128 | **0.459** | 37.5 | 1.08 | 0.612 | 4.61 |
| 256 | **0.927** | 77.6 | 1.4 | 0.954 | 7.41 |
| 1024 | 3.35 | 345 | 2.94 | **2.75** | 30.9 |
| 2048 | 6.72 | 711 | **5.05** | 5.52 | 53.1 |
| 4096 | 14.3 | 1417 | **9.29** | 10.1 | 99.2 |
<!-- bench:end problems-trajopt-id-go2-double -->

## Trajopt with the data on the device

The trajopt tables above time an iteration from host inputs to host outputs. In a pipeline whose
state already lives on the GPU, as PyTorch tensors or JAX arrays, the inputs are uploaded and the
derivatives consumed there: these tables time the same iteration with the inputs already on the
device and the results left there (`problem_benchmark.py --trajopt-io device`). Articulus passes
the `DeviceModel` and the input tensors to `aba_derivatives_cuda`, or `rnea_cuda`,
`rnea_derivatives_cuda` and `crba_cuda`, which read them in place and write into preallocated
`out=` tensors, so the iteration copies and allocates nothing; GRiD takes device tensors and
leaves its outputs on the device; frax's arrays are placed on the device once. The first column repeats Articulus's host-to-host time from the
tables above. Every output matches the others (`--check`, as above).

- **What staying on the device saves** grows with the batch: at 4096 robots Articulus's
  iteration is 2.7-4.6 times faster than from the host (G1 `trajopt_fd` float 12.8 -> 4.6 ms,
  `trajopt_id` double 24.1 -> 5.2 ms); at a few robots, where the derivative kernels dominate,
  it changes little.
- **Against GRiD**, GRiD's block of threads per robot is fastest up to a few hundred robots;
  from 1024, Articulus is ahead on G1 and on Go2 in double (1.8-2.1 times at 4096). On Go2 in
  float GRiD stays ahead up to 1024 and the two are level at 2048; at 4096 Articulus is ahead in
  `trajopt_fd` (2.0 against 2.2 ms) and level in `trajopt_id` (1.26 against 1.28 ms). frax's
  dense `jacfwd` derivatives are 3.8-22 times slower than both from 256 robots, and run out of memory on G1 in double at 4096.

### `trajopt_fd`, G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.943 | 0.943 | **0.286** | 0.833 |
| 16 | 1.3 | 1.26 | **0.285** | 1.35 |
| 32 | 1.72 | 1.77 | **0.295** | 2.43 |
| 64 | 1.8 | 1.84 | **0.332** | 3.08 |
| 128 | 2.06 | 1.91 | **0.398** | 5 |
| 256 | 2.5 | 1.98 | **0.712** | 7.55 |
| 1024 | 4.51 | **2.43** | 2.49 | 24.1 |
| 2048 | 8.18 | **3** | 4.86 | 45.6 |
| 4096 | 13.9 | **4.61** | 8.67 | 89.1 |
<!-- bench:end problems-trajopt-fd-g1-float-resident -->

### `trajopt_fd`, G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 2.18 | 2.17 | **0.504** | 2.51 |
| 16 | 2.73 | 2.63 | **0.463** | 4.04 |
| 32 | 3.31 | 3.11 | **0.48** | 5.97 |
| 64 | 3.59 | 3.19 | **0.504** | 8.37 |
| 128 | 4.06 | 3.29 | **0.712** | 15.4 |
| 256 | 4.68 | 3.41 | **1.32** | 28.5 |
| 1024 | 9.68 | **4.62** | 4.85 | 104 |
| 2048 | 15.2 | **5.62** | 9.44 | 207 |
| 4096 | 27.1 | **8.68** | 18.6 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double-resident -->

### `trajopt_fd`, Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.432 | 0.424 | **0.269** | 0.565 |
| 16 | 0.58 | 0.557 | **0.272** | 0.839 |
| 32 | 0.727 | 0.684 | **0.275** | 0.938 |
| 64 | 0.766 | 0.688 | **0.275** | 1.28 |
| 128 | 0.845 | 0.697 | **0.276** | 1.78 |
| 256 | 1.03 | 0.729 | **0.275** | 3.47 |
| 1024 | 1.99 | 0.881 | **0.649** | 10.1 |
| 2048 | 3.05 | 1.18 | **1.17** | 18.1 |
| 4096 | 5.53 | **1.98** | 2.18 | 34.4 |
<!-- bench:end problems-trajopt-fd-go2-float-resident -->

### `trajopt_fd`, Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.04 | 1.03 | **0.266** | 0.971 |
| 16 | 1.19 | 1.15 | **0.27** | 2.47 |
| 32 | 1.42 | 1.33 | **0.269** | 2.2 |
| 64 | 1.5 | 1.33 | **0.283** | 3.58 |
| 128 | 1.67 | 1.36 | **0.34** | 6.27 |
| 256 | 2.05 | 1.41 | **0.64** | 11.6 |
| 1024 | 3.64 | **1.75** | 1.95 | 41.6 |
| 2048 | 5.88 | **2.25** | 4.13 | 81.5 |
| 4096 | 10.5 | **3.85** | 7.91 | 160 |
<!-- bench:end problems-trajopt-fd-go2-double-resident -->

### `trajopt_id`, G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.426 | 0.407 | **0.273** | 0.727 |
| 16 | 0.643 | 0.58 | **0.275** | 1.03 |
| 32 | 0.819 | 0.714 | **0.278** | 1.8 |
| 64 | 0.922 | 0.72 | **0.273** | 2.43 |
| 128 | 1.13 | 0.747 | **0.296** | 2.4 |
| 256 | 1.53 | 0.777 | **0.476** | 4.75 |
| 1024 | 3.36 | **1.06** | 1.46 | 14.4 |
| 2048 | 5.7 | **1.53** | 2.54 | 25.8 |
| 4096 | 10.8 | **2.51** | 4.68 | 49.8 |
<!-- bench:end problems-trajopt-id-g1-float-resident -->

### `trajopt_id`, G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.11 | 1.09 | **0.274** | 1.06 |
| 16 | 1.31 | 1.19 | **0.284** | 1.88 |
| 32 | 1.63 | 1.41 | **0.294** | 2.8 |
| 64 | 1.83 | 1.43 | **0.319** | 4.67 |
| 128 | 2.24 | 1.47 | **0.473** | 7.93 |
| 256 | 2.8 | 1.57 | **0.806** | 14.9 |
| 1024 | 6.49 | **2.23** | 2.79 | 52 |
| 2048 | 11.2 | **3.06** | 5.2 | 102 |
| 4096 | 23.1 | **5.23** | 10.2 | OOM |
<!-- bench:end problems-trajopt-id-g1-double-resident -->

### `trajopt_id`, Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.256 | **0.235** | 0.275 | 0.583 |
| 16 | 0.358 | 0.327 | **0.276** | 0.754 |
| 32 | 0.436 | 0.387 | **0.276** | 1.39 |
| 64 | 0.477 | 0.39 | **0.278** | 1.62 |
| 128 | 0.561 | 0.4 | **0.277** | 1.92 |
| 256 | 0.701 | 0.407 | **0.277** | 2.64 |
| 1024 | 1.59 | 0.503 | **0.409** | 6.29 |
| 2048 | 2.53 | **0.689** | 0.704 | 10.7 |
| 4096 | 4.71 | **1.26** | 1.28 | 19.4 |
<!-- bench:end problems-trajopt-id-go2-float-resident -->

### `trajopt_id`, Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.634 | 0.603 | **0.271** | 0.821 |
| 16 | 0.704 | 0.651 | **0.265** | 1.15 |
| 32 | 0.849 | 0.757 | **0.263** | 1.54 |
| 64 | 0.924 | 0.763 | **0.262** | 2.18 |
| 128 | 1.08 | 0.773 | **0.262** | 3.48 |
| 256 | 1.4 | 0.793 | **0.355** | 5.83 |
| 1024 | 2.94 | **1.06** | 1.17 | 22.7 |
| 2048 | 5.05 | **1.53** | 2.48 | 42 |
| 4096 | 9.29 | **2.64** | 4.8 | 82 |
<!-- bench:end problems-trajopt-id-go2-double-resident -->

## Backpropagation through time (`bptt`)

### G1 (float)

<!-- bench:begin problems-bptt-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **23.9** | 179 | 61 | 147 | 394 | 1919 | 332 |
| 16 | **39.3** | 201 | 532 | 148 | 399 | 1944 | 281 |
| 32 | **61.1** | 226 | 1177 | 148 | 400 | 1941 | 276 |
| 64 | **104** | 275 | 3783 | 148 | 401 | 1947 | 316 |
| 128 | 190 | 370 | 11021 | **150** | 402 | 1956 | 334 |
| 256 | 361 | 565 | 11229 | **155** | 401 | 1972 | 352 |
| 1024 | 1390 | 1763 | 31253 | **412** | 438 | 2589 | 608 |
| 2048 | 2791 | 3554 | 56207 | **519** | 541 | 3576 | 970 |
| 4096 | 5648 | 7179 | 123375 | **797** | 822 | 5457 | OOM |
<!-- bench:end problems-bptt-g1-float -->

### G1 (double)

<!-- bench:begin problems-bptt-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **22.7** | 171 | 54.9 | 485 | 508 | 1971 | 466 |
| 16 | **59.2** | 215 | 505 | 490 | 514 | 2008 | 466 |
| 32 | **102** | 264 | 933 | 492 | 517 | 2019 | 493 |
| 64 | **188** | 359 | 1804 | 500 | 523 | 2028 | 545 |
| 128 | **352** | 550 | 3475 | 510 | 536 | 2010 | 658 |
| 256 | **706** | 923 | 6283 | 735 | 764 | 2189 | 876 |
| 1024 | 2742 | 3431 | 28969 | **839** | 868 | 3759 | 2576 |
| 2048 | 5501 | 7080 | 71845 | **966** | 992 | 5806 | OOM |
| 4096 | 11281 | 14171 | 157628 | **1367** | 1385 | 10569 | OOM |
<!-- bench:end problems-bptt-g1-double -->

### Go2 (float)

<!-- bench:begin problems-bptt-go2-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **19.5** | 174 | 39.9 | 103 | 398 | 1918 | 245 |
| 16 | **30.4** | 188 | 281 | 103 | 400 | 1949 | 208 |
| 32 | **43.4** | 203 | 530 | 103 | 405 | 1945 | 215 |
| 64 | **69** | 234 | 1045 | 103 | 403 | 1955 | 222 |
| 128 | 120 | 288 | 3434 | **104** | 404 | 1960 | 239 |
| 256 | 222 | 399 | 4494 | **106** | 404 | 1961 | 259 |
| 1024 | 829 | 1068 | 20194 | **229** | 405 | 1997 | 388 |
| 2048 | 1623 | 1969 | 32131 | **288** | 403 | 2093 | 581 |
| 4096 | 3274 | 4036 | 61043 | **446** | 466 | 2523 | 1003 |
<!-- bench:end problems-bptt-go2-float -->

### Go2 (double)

<!-- bench:begin problems-bptt-go2-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **18.2** | 165 | 34 | 305 | 380 | 1979 | 365 |
| 16 | **41.2** | 194 | 258 | 308 | 387 | 2016 | 300 |
| 32 | **66.5** | 222 | 484 | 312 | 387 | 2026 | 320 |
| 64 | **116** | 276 | 913 | 316 | 390 | 2032 | 346 |
| 128 | **215** | 386 | 1726 | 325 | 389 | 2039 | 424 |
| 256 | 412 | 608 | 3186 | **347** | 391 | 2066 | 569 |
| 1024 | 1599 | 1938 | 14538 | **498** | 524 | 2475 | 1422 |
| 2048 | 3199 | 3965 | 32586 | **572** | 596 | 3181 | 2658 |
| 4096 | 6391 | 8114 | 76365 | **801** | 824 | 4591 | OOM |
<!-- bench:end problems-bptt-go2-double -->

## Differentiable IK (`ik`)

### G1 (float)

<!-- bench:begin problems-ik-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **4.42** | 39.1 | 10.2 | 485 | 13.4 | 81.5 | 143 | 22.3 | 1043 |
| 16 | 14.9 | 47.8 | 136 | 523 | **13.2** | 83.7 | 146 | 22.7 | 1066 |
| 32 | 25.5 | 55.7 | 266 | 551 | **14.4** | 84.2 | 146 | 23.6 | 1069 |
| 64 | 46.7 | 71.1 | 553 | 595 | **14.9** | 84.4 | 147 | 25.8 | 1078 |
| 128 | 89.4 | 102 | 1149 | 673 | **16.6** | 84.8 | 147 | 31.3 | 1084 |
| 256 | 174 | 163 | 2248 | 800 | **19.7** | 84.9 | 147 | 41.8 | 1089 |
| 1024 | 718 | 549 | 9725 | 1549 | **38.5** | 84.9 | 161 | 106 | 1090 |
| 2048 | 1437 | 1114 | 20102 | 2688 | **64.8** | 84.9 | 195 | OOM | 1092 |
| 4096 | 2920 | 2309 | 41634 | 5421 | **120** | 126 | 285 | OOM | 1094 |
<!-- bench:end problems-ik-g1-float -->

### G1 (double)

<!-- bench:begin problems-ik-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **4.42** | 39.3 | 13.4 | 472 | 23.1 | 81.1 | 146 | 38.4 | 1060 |
| 16 | **15.5** | 49.8 | 223 | 525 | 23.1 | 83.1 | 150 | 42.6 | 1095 |
| 32 | 26.9 | 58.9 | 461 | 558 | **24.8** | 83.1 | 152 | 40.9 | 1112 |
| 64 | 51.1 | 78 | 984 | 621 | **26.2** | 83.6 | 154 | 51.5 | 1102 |
| 128 | 98.2 | 116 | 1997 | 694 | **29.8** | 83.9 | 153 | 73.9 | 1104 |
| 256 | 192 | 196 | 4061 | 881 | **36.7** | 83.9 | 155 | 123 | 1093 |
| 1024 | 796 | 747 | 17435 | 2062 | **80.7** | 86.1 | 220 | 411 | 1102 |
| 2048 | 1627 | 1574 | 35789 | 4154 | **142** | 148 | 336 | OOM | 1096 |
| 4096 | 3284 | 3245 | 105497 | 8388 | **272** | 278 | 567 | OOM | 1266 |
<!-- bench:end problems-ik-g1-double -->
