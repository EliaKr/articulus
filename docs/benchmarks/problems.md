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

Snapshot: GRiD, frax and Bard 2026-11-09, Articulus 2026-11-19, the machine of the main report,
PyTorch 2.14.1 (CUDA 13.4), single runs.
Regenerate with `make_tables.py --compare DIR --doc docs/benchmarks/*.md docs/benchmarks/results/*.md` on a directory of
`problem_benchmark.py --out` results.

What the tables show:

- **CPU.** Articulus's SIMD batch is the fastest of all libraries at small batches in every
  problem but the one-robot Go2 rollouts, where it is level with frax on the CPU (`sim` and
  `sim_dr`: 1.39-1.51 ms against 1.34-1.44; these cells vary by about 8% between runs). For one
  G1 in float, `sim` takes 1.8 ms against 17 ms for frax on the
  GPU, a trajopt knot 0.04 ms, `bptt` 24 ms against frax's 61 on the CPU and 332 on the GPU, and
  `ik` 4.4 ms against 10.2 and 22.3. It stays the fastest up to 64-256 robots in the rollouts, trajopt and `bptt`; in
  `ik` the GPU takes over from 16 robots in float and 32 in double. frax on the CPU falls behind
  as the batch grows: 5-66 times slower in `sim` and `sim_dr` and 48-250 times in trajopt from
  16 robots, 8-31 times in `bptt` and 13-32 times in `ik` from 256.
- **`articulus.torch` on the CPU** costs 7-10 times the native loop at one robot in `bptt` and
  `ik` (G1 `bptt` in float: 180 ms against 24): about 300 µs of per-op dispatch and autograd
  bookkeeping per `bptt` step, where the whole native step takes about 50 µs. The gap closes as
  the batch grows (about 1.25 times in `bptt` at 4096), and in `ik` from a few hundred robots the
  torch path is up to 1.3 times faster than the native one, whose batched NumPy linear algebra
  (the solves, and products of transposed copies) costs more than PyTorch's.
- **Trajopt on CUDA.** GRiD is fastest up to about a thousand knots, Articulus from 2048 except
  on Go2 in float (G1 `trajopt_fd` float at 4096: 12.9 ms against GRiD's 16.3 and frax's 116).
  At one knot Articulus is 1.3-3.9 times faster than frax, except in G1 `trajopt_fd` in double
  (2.2 ms against 1.8); from a few hundred, frax's dense `jacfwd` derivatives are 3.7-14 times
  slower than both, and they run out of memory first.
- **Rollouts on CUDA.** Graphed Articulus leads the CUDA columns of `sim` and `sim_dr` at every
  batch size in both precisions (G1 `sim` in float: 11 ms at one robot against frax's 17, and
  56 ms at 4096 against 117), and of `bptt` everywhere except G1 in double up to 16 robots and Go2
  in double at 16, where frax, which compiles each whole cell into one XLA program, is up to 4%
  faster. In `ik`, graphed Articulus leads the CUDA columns at every batch size in both precisions
  (39 ms at 1024 in float against frax's 106); frax runs out of memory from 2048. Without a
  graph, Articulus's rollouts are dispatch-bound, flat at about 28-32 ms (`sim`, up to 128 robots
  in double and 1024 in float) or 80-87 ms (`ik`, up to 1024). GRiD pays the same dispatch and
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
| 1 | **1.83** | 2.03 | 439 | 10.9 | 30.4 | 85.6 | 16.7 | 1421 |
| 16 | **2.76** | 23.5 | 557 | 9.72 | 31.5 | 87.8 | 17.2 | 1471 |
| 32 | **4.39** | 49.1 | 643 | 9.69 | 31.5 | 88.2 | 18.8 | 1485 |
| 64 | **7.41** | 201 | 787 | 9.69 | 31.7 | 88.8 | 20.6 | 1483 |
| 128 | 13.9 | 433 | 1088 | **9.79** | 31.7 | 89.7 | 21 | 1488 |
| 256 | 26.6 | 1737 | 1701 | **9.84** | 31.7 | 95.6 | 23.3 | 1490 |
| 1024 | 101 | 2073 | 5891 | **27.5** | 31.8 | 119 | 37.7 | 1499 |
| 2048 | 203 | 2819 | 11913 | **35.9** | 37.8 | 152 | 65.1 | 1499 |
| 4096 | 405 | 5292 | 24711 | **56.2** | 58.3 | 217 | 117 | 1498 |
<!-- bench:end problems-sim-g1-float -->

### G1 (double)

<!-- bench:begin problems-sim-g1-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.69** | 2.22 | 445 | 31 | 32.3 | 88.2 | 31.6 | 1438 |
| 16 | **4.22** | 29.4 | 571 | 30.5 | 31.9 | 88.8 | 33 | 1468 |
| 32 | **7.45** | 58.9 | 659 | 30.5 | 32.1 | 91.9 | 35.7 | 1474 |
| 64 | **13.9** | 110 | 822 | 30.8 | 32.2 | 92.9 | 37.9 | 1475 |
| 128 | **26.7** | 199 | 1157 | 30.8 | 32.2 | 92.9 | 46.2 | 1480 |
| 256 | 51.4 | 343 | 1950 | **47.6** | 49.5 | 103 | 60.9 | 1488 |
| 1024 | 204 | 1786 | 7159 | **50.3** | 52.5 | 163 | 189 | 1485 |
| 2048 | 405 | 3860 | 14504 | **58.9** | 60.9 | 244 | 354 | 1495 |
| 4096 | 804 | 8909 | 29714 | **80** | 82.3 | 399 | 705 | 1546 |
<!-- bench:end problems-sim-g1-double -->

### Go2 (float)

<!-- bench:begin problems-sim-go2-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.51 | **1.35** | 306 | 7.45 | 30.6 | 86.6 | 12.7 | 964 |
| 16 | **2.14** | 12 | 382 | 6.61 | 31.5 | 88.5 | 12.5 | 998 |
| 32 | **3.07** | 25.3 | 433 | 6.59 | 31.9 | 88.2 | 13 | 1002 |
| 64 | **5.05** | 50.6 | 534 | 6.65 | 31.9 | 89 | 14.4 | 1010 |
| 128 | 8.69 | 91.1 | 728 | **6.69** | 31.9 | 89.1 | 16 | 1004 |
| 256 | 16.1 | 175 | 1119 | **6.87** | 31.6 | 90 | 17.2 | 1006 |
| 1024 | 59.8 | 2176 | 3943 | **16.3** | 32.1 | 97.3 | 24.9 | 1016 |
| 2048 | 119 | 3093 | 8017 | **20.7** | 32.1 | 106 | 37.6 | 1009 |
| 4096 | 244 | 2449 | 16841 | **32** | 33.9 | 124 | 67.9 | 1011 |
<!-- bench:end problems-sim-go2-float -->

### Go2 (double)

<!-- bench:begin problems-sim-go2-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.44 | **1.34** | 306 | 19.2 | 28 | 86.9 | 26.2 | 1000 |
| 16 | **2.95** | 15.2 | 392 | 19.1 | 29.2 | 89.4 | 20.4 | 1010 |
| 32 | **4.87** | 28.5 | 448 | 19.2 | 29.2 | 89.7 | 21.2 | 1012 |
| 64 | **8.43** | 59.5 | 559 | 19.4 | 29.2 | 89.9 | 23.3 | 997 |
| 128 | **15.5** | 110 | 775 | 20 | 29.4 | 91.1 | 29.2 | 997 |
| 256 | 30.5 | 197 | 1257 | **21.7** | 29.4 | 96.7 | 37.8 | 1002 |
| 1024 | 116 | 1209 | 4758 | **31.1** | 33.4 | 125 | 103 | 1007 |
| 2048 | 234 | 1605 | 9698 | **36** | 38.2 | 164 | 192 | 1013 |
| 4096 | 464 | 4228 | 20491 | **48.2** | 50.5 | 239 | 366 | 1026 |
<!-- bench:end problems-sim-go2-double -->

## Domain randomization (`sim_dr`)

### G1 (float)

<!-- bench:begin problems-sim-dr-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.86** | 2.15 | 10.7 | 31.2 | 16.2 |
| 16 | **2.92** | 23 | 9.53 | 32.1 | 17.1 |
| 32 | **4.58** | 45.7 | 9.5 | 32.1 | 17.5 |
| 64 | **7.77** | 91.9 | 9.47 | 32 | 18.7 |
| 128 | 14 | 699 | **9.58** | 32.1 | 20 |
| 256 | 26.6 | 1634 | **9.69** | 32.2 | 21.4 |
| 1024 | 102 | 2295 | **27.4** | 32.3 | 35.3 |
| 2048 | 201 | 2945 | **35.6** | 37.5 | 63.7 |
| 4096 | 406 | 5350 | **56.4** | 59.1 | 114 |
<!-- bench:end problems-sim-dr-g1-float -->

### G1 (double)

<!-- bench:begin problems-sim-dr-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.78** | 2.37 | 30.6 | 31.8 | 31.6 |
| 16 | **4.33** | 29.3 | 30.2 | 32 | 33.3 |
| 32 | **7.51** | 57.9 | 30.2 | 32.1 | 35 |
| 64 | **13.4** | 108 | 30.5 | 32.3 | 38.5 |
| 128 | **26.7** | 197 | 30.6 | 32.4 | 46.3 |
| 256 | 51.1 | 1941 | **48** | 50.3 | 62.1 |
| 1024 | 203 | 2501 | **50.6** | 53 | 196 |
| 2048 | 411 | 3856 | **59.5** | 61.8 | 367 |
| 4096 | 816 | 8863 | **80.7** | 82.9 | 732 |
<!-- bench:end problems-sim-dr-g1-double -->

### Go2 (float)

<!-- bench:begin problems-sim-dr-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.51 | **1.42** | 7 | 31.3 | 11.9 |
| 16 | **2.1** | 11.8 | 6.43 | 32 | 11.9 |
| 32 | **3.13** | 23.8 | 6.41 | 32.1 | 12.4 |
| 64 | **4.98** | 49.1 | 6.46 | 32.2 | 12.8 |
| 128 | 8.72 | 90 | **6.51** | 32.2 | 14.3 |
| 256 | 16 | 1060 | **6.69** | 32.2 | 15.4 |
| 1024 | 59.8 | 2456 | **16.1** | 32.4 | 22.9 |
| 2048 | 119 | 2818 | **20.5** | 32.5 | 36.4 |
| 4096 | 234 | 3368 | **32.4** | 34.4 | 65.1 |
<!-- bench:end problems-sim-dr-go2-float -->

### Go2 (double)

<!-- bench:begin problems-sim-dr-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.39** | 1.44 | 19.3 | 28.3 | 25.6 |
| 16 | **3.03** | 14.7 | 19 | 29.5 | 20.4 |
| 32 | **4.93** | 28.6 | 19.1 | 29.4 | 21.2 |
| 64 | **8.61** | 58.6 | 19.4 | 29.6 | 23.4 |
| 128 | **16** | 108 | 20 | 29.6 | 29.6 |
| 256 | 30.6 | 191 | **21.7** | 29.5 | 39.3 |
| 1024 | 119 | 2013 | **31.3** | 33.4 | 107 |
| 2048 | 239 | 1701 | **36.5** | 38.7 | 200 |
| 4096 | 484 | 4229 | **48.7** | 50.8 | 383 |
<!-- bench:end problems-sim-dr-go2-double -->

## Forward-dynamics trajopt (`trajopt_fd`)

### G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0447** | 1.88 | 0.948 | 0.376 | 1.24 |
| 16 | **0.0866** | 14.3 | 1.3 | 0.409 | 1.98 |
| 32 | **0.173** | 39.1 | 1.72 | 0.448 | 2.41 |
| 64 | **0.371** | 82.4 | 1.82 | 0.547 | 3.13 |
| 128 | **0.676** | 165 | 2.07 | 0.766 | 5.09 |
| 256 | 1.35 | 331 | 2.52 | **1.35** | 9.19 |
| 1024 | 5.4 | 1351 | 4.56 | **4.48** | 33 |
| 2048 | 10.7 | 2557 | **8.08** | 8.18 | 59.5 |
| 4096 | 23.1 | 5038 | **14** | 16.3 | 116 |
<!-- bench:end problems-trajopt-fd-g1-float -->

### G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.048** | 1.95 | 2.19 | 0.55 | 1.8 |
| 16 | **0.188** | 31.1 | 2.74 | 0.631 | 3.67 |
| 32 | **0.378** | 66.5 | 3.31 | 0.724 | 6.39 |
| 64 | **0.749** | 135 | 3.61 | 0.914 | 14 |
| 128 | 1.48 | 273 | 4.06 | **1.43** | 20.6 |
| 256 | 2.79 | 545 | 4.7 | **2.45** | 35.8 |
| 1024 | 11 | 2223 | 9.53 | **8.52** | 119 |
| 2048 | 22.1 | 4444 | **15.2** | 16.9 | 232 |
| 4096 | 46.9 | 8797 | **27.1** | 33.1 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double -->

### Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0207** | 1.09 | 0.435 | 0.371 | 1.05 |
| 16 | **0.0416** | 5.8 | 0.583 | 0.414 | 1.28 |
| 32 | **0.078** | 10.6 | 0.736 | 0.399 | 1.45 |
| 64 | **0.152** | 22.8 | 0.776 | 0.413 | 1.78 |
| 128 | **0.312** | 58.2 | 0.866 | 0.479 | 2.59 |
| 256 | 0.615 | 118 | 1.06 | **0.593** | 3.95 |
| 1024 | 2.46 | 475 | 2.03 | **1.61** | 15.4 |
| 2048 | 4.84 | 952 | 3.09 | **2.69** | 26.1 |
| 4096 | 9.29 | 1867 | 5.64 | **5.15** | 46.3 |
<!-- bench:end problems-trajopt-fd-go2-float -->

### Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0232** | 1.06 | 1.04 | 0.36 | 1.44 |
| 16 | **0.0795** | 6.07 | 1.2 | 0.391 | 2.26 |
| 32 | **0.159** | 14.7 | 1.42 | 0.421 | 3 |
| 64 | **0.322** | 49.1 | 1.51 | 0.495 | 5.08 |
| 128 | **0.64** | 97.1 | 1.68 | 0.678 | 7.22 |
| 256 | 1.24 | 196 | 2.07 | **1.23** | 16.6 |
| 1024 | 5.07 | 800 | 3.67 | **3.58** | 49.6 |
| 2048 | 9.86 | 1601 | **5.86** | 7.18 | 93.5 |
| 4096 | 20 | 3232 | **10.6** | 12.8 | 177 |
<!-- bench:end problems-trajopt-fd-go2-double -->

## Inverse-dynamics trajopt (`trajopt_id`)

### G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0363** | 1.21 | 0.436 | 0.357 | 1.19 |
| 16 | **0.0618** | 5.88 | 0.655 | 0.414 | 1.43 |
| 32 | **0.116** | 11.6 | 0.832 | 0.455 | 1.74 |
| 64 | **0.235** | 30.8 | 0.952 | 0.53 | 2.48 |
| 128 | **0.466** | 59 | 1.16 | 0.692 | 3.81 |
| 256 | **0.924** | 125 | 1.58 | 1.16 | 5.75 |
| 1024 | 3.76 | 556 | 3.4 | **3.38** | 21.2 |
| 2048 | 7.38 | 1080 | **5.77** | 6.1 | 39.7 |
| 4096 | 14.9 | 2238 | **10.7** | 11.9 | 69.2 |
<!-- bench:end problems-trajopt-id-g1-float -->

### G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0347** | 1.19 | 1.12 | 0.372 | 1.42 |
| 16 | **0.117** | 7.68 | 1.32 | 0.449 | 2.8 |
| 32 | **0.266** | 26.2 | 1.63 | 0.534 | 5.96 |
| 64 | **0.494** | 49.3 | 1.83 | 0.717 | 5.74 |
| 128 | **0.949** | 101 | 2.26 | 1.16 | 9.97 |
| 256 | **1.89** | 217 | 2.82 | 1.95 | 22.1 |
| 1024 | 7.46 | 934 | 6.52 | **6.48** | 65.2 |
| 2048 | 15.1 | 1910 | **11.3** | 12.6 | 123 |
| 4096 | 32.4 | 3841 | **23.1** | 24.6 | 245 |
<!-- bench:end problems-trajopt-id-g1-double -->

### Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.018** | 0.763 | 0.258 | 0.374 | 0.994 |
| 16 | **0.034** | 3.38 | 0.366 | 0.388 | 1.09 |
| 32 | **0.0611** | 4.78 | 0.444 | 0.415 | 1.24 |
| 64 | **0.118** | 9.02 | 0.481 | 0.44 | 1.46 |
| 128 | **0.242** | 18.4 | 0.581 | 0.493 | 1.77 |
| 256 | **0.419** | 45.6 | 0.729 | 0.611 | 2.73 |
| 1024 | 1.74 | 203 | 1.68 | **1.32** | 7.67 |
| 2048 | 3.52 | 414 | 2.6 | **2.23** | 18.2 |
| 4096 | 6.74 | 830 | 4.77 | **4.28** | 31.4 |
<!-- bench:end problems-trajopt-id-go2-float -->

### Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0202** | 0.778 | 0.622 | 0.365 | 1.16 |
| 16 | **0.0609** | 3 | 0.709 | 0.394 | 1.75 |
| 32 | **0.114** | 5.48 | 0.855 | 0.426 | 2.12 |
| 64 | **0.216** | 12.2 | 0.935 | 0.489 | 3.09 |
| 128 | **0.432** | 37.5 | 1.08 | 0.612 | 4.61 |
| 256 | **0.902** | 77.6 | 1.41 | 0.954 | 7.41 |
| 1024 | 3.58 | 345 | 2.95 | **2.75** | 30.9 |
| 2048 | 7.03 | 711 | **5.1** | 5.52 | 53.1 |
| 4096 | 14.5 | 1417 | **9.28** | 10.1 | 99.2 |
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
  iteration is 2.8-4.8 times faster than from the host (G1 `trajopt_fd` float 12.9 -> 4.5 ms,
  `trajopt_id` double 23.9 -> 5.0 ms); at a few robots, where the derivative kernels dominate,
  it changes little.
- **Against GRiD**, GRiD's block of threads per robot is fastest up to a few hundred robots;
  from 1024, Articulus is ahead on G1 and on Go2 in double (1.9-2.2 times at 4096). On Go2 in
  float GRiD stays ahead up to 1024 (except `trajopt_id` at one robot) and Articulus is slightly
  ahead from 2048; at 4096 it takes 1.9 against 2.2 ms in `trajopt_fd` and 1.18 against 1.28 ms in
  `trajopt_id`. frax's dense `jacfwd` derivatives are 4.3-22 times slower than both from 256 robots, and run out of memory on G1 in double at 4096.

### `trajopt_fd`, G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.948 | 0.919 | **0.286** | 0.833 |
| 16 | 1.3 | 1.23 | **0.285** | 1.35 |
| 32 | 1.72 | 1.6 | **0.295** | 2.43 |
| 64 | 1.82 | 1.6 | **0.332** | 3.08 |
| 128 | 2.07 | 1.67 | **0.398** | 5 |
| 256 | 2.52 | 1.74 | **0.712** | 7.55 |
| 1024 | 4.56 | **2.17** | 2.49 | 24.1 |
| 2048 | 8.08 | **2.91** | 4.86 | 45.6 |
| 4096 | 14 | **4.48** | 8.67 | 89.1 |
<!-- bench:end problems-trajopt-fd-g1-float-resident -->

### `trajopt_fd`, G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 2.19 | 2.33 | **0.504** | 2.51 |
| 16 | 2.74 | 2.95 | **0.463** | 4.04 |
| 32 | 3.31 | 3.48 | **0.48** | 5.97 |
| 64 | 3.61 | 3.28 | **0.504** | 8.37 |
| 128 | 4.06 | 3.27 | **0.712** | 15.4 |
| 256 | 4.7 | 3.39 | **1.32** | 28.5 |
| 1024 | 9.53 | **4.56** | 4.85 | 104 |
| 2048 | 15.2 | **5.51** | 9.44 | 207 |
| 4096 | 27.1 | **8.44** | 18.6 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double-resident -->

### `trajopt_fd`, Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.435 | 0.408 | **0.269** | 0.565 |
| 16 | 0.583 | 0.543 | **0.272** | 0.839 |
| 32 | 0.736 | 0.667 | **0.275** | 0.938 |
| 64 | 0.776 | 0.672 | **0.275** | 1.28 |
| 128 | 0.866 | 0.68 | **0.276** | 1.78 |
| 256 | 1.06 | 0.711 | **0.275** | 3.47 |
| 1024 | 2.03 | 0.854 | **0.649** | 10.1 |
| 2048 | 3.09 | **1.15** | 1.17 | 18.1 |
| 4096 | 5.64 | **1.92** | 2.18 | 34.4 |
<!-- bench:end problems-trajopt-fd-go2-float-resident -->

### `trajopt_fd`, Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.04 | 1.01 | **0.266** | 0.971 |
| 16 | 1.2 | 1.14 | **0.27** | 2.47 |
| 32 | 1.42 | 1.32 | **0.269** | 2.2 |
| 64 | 1.51 | 1.32 | **0.283** | 3.58 |
| 128 | 1.68 | 1.35 | **0.34** | 6.27 |
| 256 | 2.07 | 1.4 | **0.64** | 11.6 |
| 1024 | 3.67 | **1.71** | 1.95 | 41.6 |
| 2048 | 5.86 | **2.2** | 4.13 | 81.5 |
| 4096 | 10.6 | **3.73** | 7.91 | 160 |
<!-- bench:end problems-trajopt-fd-go2-double-resident -->

### `trajopt_id`, G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.436 | 0.388 | **0.273** | 0.727 |
| 16 | 0.655 | 0.56 | **0.275** | 1.03 |
| 32 | 0.832 | 0.694 | **0.278** | 1.8 |
| 64 | 0.952 | 0.699 | **0.273** | 2.43 |
| 128 | 1.16 | 0.725 | **0.296** | 2.4 |
| 256 | 1.58 | 0.758 | **0.476** | 4.75 |
| 1024 | 3.4 | **1.01** | 1.46 | 14.4 |
| 2048 | 5.77 | **1.44** | 2.54 | 25.8 |
| 4096 | 10.7 | **2.37** | 4.68 | 49.8 |
<!-- bench:end problems-trajopt-id-g1-float-resident -->

### `trajopt_id`, G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.12 | 1.07 | **0.274** | 1.06 |
| 16 | 1.32 | 1.17 | **0.284** | 1.88 |
| 32 | 1.63 | 1.39 | **0.294** | 2.8 |
| 64 | 1.83 | 1.4 | **0.319** | 4.67 |
| 128 | 2.26 | 1.46 | **0.473** | 7.93 |
| 256 | 2.82 | 1.53 | **0.806** | 14.9 |
| 1024 | 6.52 | **2.14** | 2.79 | 52 |
| 2048 | 11.3 | **2.93** | 5.2 | 102 |
| 4096 | 23.1 | **4.98** | 10.2 | OOM |
<!-- bench:end problems-trajopt-id-g1-double-resident -->

### `trajopt_id`, Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.258 | **0.219** | 0.275 | 0.583 |
| 16 | 0.366 | 0.306 | **0.276** | 0.754 |
| 32 | 0.444 | 0.366 | **0.276** | 1.39 |
| 64 | 0.481 | 0.375 | **0.278** | 1.62 |
| 128 | 0.581 | 0.376 | **0.277** | 1.92 |
| 256 | 0.729 | 0.385 | **0.277** | 2.64 |
| 1024 | 1.68 | 0.475 | **0.409** | 6.29 |
| 2048 | 2.6 | **0.657** | 0.704 | 10.7 |
| 4096 | 4.77 | **1.18** | 1.28 | 19.4 |
<!-- bench:end problems-trajopt-id-go2-float-resident -->

### `trajopt_id`, Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.622 | 0.584 | **0.271** | 0.821 |
| 16 | 0.709 | 0.631 | **0.265** | 1.15 |
| 32 | 0.855 | 0.739 | **0.263** | 1.54 |
| 64 | 0.935 | 0.744 | **0.262** | 2.18 |
| 128 | 1.08 | 0.751 | **0.262** | 3.48 |
| 256 | 1.41 | 0.775 | **0.355** | 5.83 |
| 1024 | 2.95 | **1.02** | 1.17 | 22.7 |
| 2048 | 5.1 | **1.48** | 2.48 | 42 |
| 4096 | 9.28 | **2.53** | 4.8 | 82 |
<!-- bench:end problems-trajopt-id-go2-double-resident -->

## Backpropagation through time (`bptt`)

### G1 (float)

<!-- bench:begin problems-bptt-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **24.1** | 180 | 61 | 140 | 385 | 1919 | 332 |
| 16 | **39.6** | 202 | 532 | 140 | 391 | 1944 | 281 |
| 32 | **61.5** | 228 | 1177 | 140 | 391 | 1941 | 276 |
| 64 | **105** | 275 | 3783 | 139 | 393 | 1947 | 316 |
| 128 | 190 | 371 | 11021 | **142** | 394 | 1956 | 334 |
| 256 | 362 | 567 | 11229 | **148** | 394 | 1972 | 352 |
| 1024 | 1395 | 1753 | 31253 | **404** | 430 | 2589 | 608 |
| 2048 | 2784 | 3550 | 56207 | **509** | 532 | 3576 | 970 |
| 4096 | 5608 | 7116 | 123375 | **783** | 805 | 5457 | OOM |
<!-- bench:end problems-bptt-g1-float -->

### G1 (double)

<!-- bench:begin problems-bptt-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **22.9** | 174 | 54.9 | 479 | 499 | 1971 | 466 |
| 16 | **59.4** | 219 | 505 | 482 | 505 | 2008 | 466 |
| 32 | **103** | 270 | 933 | 485 | 509 | 2019 | 493 |
| 64 | **187** | 362 | 1804 | 491 | 515 | 2028 | 545 |
| 128 | **353** | 550 | 3475 | 503 | 527 | 2010 | 658 |
| 256 | **702** | 939 | 6283 | 732 | 759 | 2189 | 876 |
| 1024 | 2785 | 3505 | 28969 | **826** | 856 | 3759 | 2576 |
| 2048 | 5576 | 7026 | 71845 | **954** | 978 | 5806 | OOM |
| 4096 | 11460 | 14489 | 157628 | **1335** | 1360 | 10569 | OOM |
<!-- bench:end problems-bptt-g1-double -->

### Go2 (float)

<!-- bench:begin problems-bptt-go2-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **19.8** | 177 | 39.9 | 96 | 385 | 1918 | 245 |
| 16 | **31.3** | 191 | 281 | 95.5 | 388 | 1949 | 208 |
| 32 | **43.9** | 206 | 530 | 95.5 | 390 | 1945 | 215 |
| 64 | **68.9** | 236 | 1045 | 95.3 | 391 | 1955 | 222 |
| 128 | 118 | 292 | 3434 | **96.6** | 393 | 1960 | 239 |
| 256 | 218 | 402 | 4494 | **99.7** | 392 | 1961 | 259 |
| 1024 | 825 | 1072 | 20194 | **223** | 392 | 1997 | 388 |
| 2048 | 1628 | 1979 | 32131 | **280** | 392 | 2093 | 581 |
| 4096 | 3269 | 4075 | 61043 | **435** | 454 | 2523 | 1003 |
<!-- bench:end problems-bptt-go2-float -->

### Go2 (double)

<!-- bench:begin problems-bptt-go2-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **18.9** | 169 | 34 | 298 | 356 | 1979 | 365 |
| 16 | **41.5** | 197 | 258 | 301 | 360 | 2016 | 300 |
| 32 | **66.4** | 226 | 484 | 304 | 360 | 2026 | 320 |
| 64 | **116** | 280 | 913 | 307 | 359 | 2032 | 346 |
| 128 | **216** | 390 | 1726 | 317 | 360 | 2039 | 424 |
| 256 | 409 | 617 | 3186 | **339** | 365 | 2066 | 569 |
| 1024 | 1625 | 1961 | 14538 | **486** | 512 | 2475 | 1422 |
| 2048 | 3204 | 4027 | 32586 | **560** | 584 | 3181 | 2658 |
| 4096 | 6466 | 8053 | 76365 | **783** | 807 | 4591 | OOM |
<!-- bench:end problems-bptt-go2-double -->

## Differentiable IK (`ik`)

### G1 (float)

<!-- bench:begin problems-ik-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **4.42** | 39.7 | 10.2 | 485 | 12.7 | 84.2 | 143 | 22.3 | 1043 |
| 16 | 14.9 | 48.8 | 136 | 523 | **13.3** | 86.6 | 146 | 22.7 | 1066 |
| 32 | 25.5 | 56.5 | 266 | 551 | **14.5** | 85.7 | 146 | 23.6 | 1069 |
| 64 | 46.5 | 72 | 553 | 595 | **15** | 84 | 147 | 25.8 | 1078 |
| 128 | 88.7 | 102 | 1149 | 673 | **16.6** | 84.4 | 147 | 31.3 | 1084 |
| 256 | 173 | 163 | 2248 | 800 | **19.9** | 84.5 | 147 | 41.8 | 1089 |
| 1024 | 717 | 554 | 9725 | 1549 | **38.6** | 84.7 | 161 | 106 | 1090 |
| 2048 | 1420 | 1116 | 20102 | 2688 | **64.9** | 88.2 | 195 | OOM | 1092 |
| 4096 | 2901 | 2311 | 41634 | 5421 | **120** | 126 | 285 | OOM | 1094 |
<!-- bench:end problems-ik-g1-float -->

### G1 (double)

<!-- bench:begin problems-ik-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **4.22** | 40.1 | 13.4 | 472 | 23.3 | 79.9 | 146 | 38.4 | 1060 |
| 16 | **15.2** | 50.5 | 223 | 525 | 23.2 | 82.5 | 150 | 42.6 | 1095 |
| 32 | 26.5 | 60 | 461 | 558 | **24.8** | 82.6 | 152 | 40.9 | 1112 |
| 64 | 49.6 | 79.1 | 984 | 621 | **26.2** | 83 | 154 | 51.5 | 1102 |
| 128 | 96 | 117 | 1997 | 694 | **29.7** | 83.2 | 153 | 73.9 | 1104 |
| 256 | 188 | 197 | 4061 | 881 | **36.6** | 83.2 | 155 | 123 | 1093 |
| 1024 | 777 | 749 | 17435 | 2062 | **80.4** | 86 | 220 | 411 | 1102 |
| 2048 | 1586 | 1560 | 35789 | 4154 | **142** | 148 | 336 | OOM | 1096 |
| 4096 | 3268 | 3214 | 105497 | 8388 | **272** | 279 | 567 | OOM | 1266 |
<!-- bench:end problems-ik-g1-double -->
