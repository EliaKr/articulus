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

Snapshot: GRiD, frax and Bard 2026-11-09, Articulus 2026-11-13, the machine of the main report,
PyTorch 2.14.1 (CUDA 13.4), single runs.
Regenerate with `make_tables.py --compare DIR --doc docs/benchmarks/*.md docs/benchmarks/results/*.md` on a directory of
`problem_benchmark.py --out` results.

What the tables show:

- **CPU.** Articulus's SIMD batch is the fastest of all libraries at small batches in every
  problem but one cell (Go2 `sim` in double at one robot: 1.9 ms against 1.3 for frax on the CPU).
  For one G1 in float, `sim` takes 1.6 ms against 17 ms for frax on the GPU, a trajopt knot
  0.04 ms, `bptt` 24 ms against frax's 61 on the CPU and 332 on the GPU, and `ik` 5.4 ms against
  10.2 and 22.3. It stays the fastest up to 64-256 robots in the rollouts, trajopt and `bptt`; in
  `ik` the GPU takes over from 16 robots in float and 32 in double. frax on the CPU falls behind
  as the batch grows: 5-70 times slower in `sim` and `sim_dr` and 47-250 times in trajopt from
  16 robots, 8-31 times in `bptt` and 12-28 times in `ik` from 256.
- **`articulus.torch` on the CPU** costs 7-9 times the native loop at one robot in `bptt` and
  `ik` (G1 `bptt` in float: 177 ms against 24): about 300 µs of per-op dispatch and autograd
  bookkeeping per `bptt` step, where the whole native step takes about 50 µs. The gap closes as
  the batch grows (about 1.25 times in `bptt` at 4096), and in `ik` from a few hundred robots the
  torch path is up to 1.4 times faster than the native one, whose batched NumPy linear algebra
  (the solves, and products of transposed copies) costs more than PyTorch's.
- **Trajopt on CUDA.** GRiD is fastest up to about a thousand knots, Articulus from 2048 except
  on Go2 in float (G1 `trajopt_fd` float at 4096: 13.8 ms against GRiD's 16.3 and frax's 116).
  At one knot Articulus is 1.3-3.9 times faster than frax, except in G1 `trajopt_fd` in double
  (2.2 ms against 1.8); from a few hundred, frax's dense `jacfwd` derivatives are 4-17 times
  slower than both, and they run out of memory first.
- **Rollouts on CUDA.** Graphed Articulus leads the CUDA columns of `sim` and `sim_dr` at every
  batch size in both precisions (G1 `sim` in float: 11 ms at one robot against frax's 17, and
  58 ms at 4096 against 117), and of `bptt` everywhere except G1 in double up to 32 robots and Go2
  in double at 16, where frax, which compiles each whole cell into one XLA program, is up to 7%
  faster. In `ik`, graphed Articulus leads the CUDA columns at every batch size in both precisions
  (39 ms at 1024 in float against frax's 106); frax runs out of memory from 2048. Without a
  graph, Articulus's rollouts are dispatch-bound, flat at about 28-33 ms (`sim`, up to 128 robots
  in double and 1024 in float) or 80-87 ms (`ik`, up to 1024). GRiD pays the same dispatch and
  cannot be graphed.
- **Bard** is the slowest library on the GPU at every batch size, and slower than Articulus on
  the CPU everywhere. On CUDA its time is flat from one robot to 4096, about 10-15 ms per `sim`
  step and 1.0-1.3 s per `ik` solve, so it is dispatch-bound throughout; on the CPU it costs
  3-4.5 ms per `sim` step at one robot. Its CPU `ik` is faster than frax's from 128 robots in float
  and 64 in double (5.4 s against 42 s at 4096 in float), and it runs `ik` at 2048 and 4096
  robots on the GPU, where frax runs out of memory (1.1 s at 4096; Articulus 122 ms, GRiD
  285 ms).
- **What is left at small batches** is the CUDA kernels' latency in double precision: Articulus
  runs one thread per robot, so a single G1's ABA takes about 93 µs in float, level with GRiD's
  block per robot (88 µs), but 318 µs in double against GRiD's 189 ("GRiD" above).

## Forward simulation (`sim`)

### G1 (float)

<!-- bench:begin problems-sim-g1-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.56** | 2.03 | 439 | 11.2 | 30.9 | 85.6 | 16.7 | 1421 |
| 16 | **2.58** | 23.5 | 557 | 10.4 | 31.8 | 87.8 | 17.2 | 1471 |
| 32 | **4.15** | 49.1 | 643 | 10.4 | 31.9 | 88.2 | 18.8 | 1485 |
| 64 | **7.47** | 201 | 787 | 10.4 | 32 | 88.8 | 20.6 | 1483 |
| 128 | 13.6 | 433 | 1088 | **10.5** | 32.2 | 89.7 | 21 | 1488 |
| 256 | 26.4 | 1737 | 1701 | **10.4** | 32.2 | 95.6 | 23.3 | 1490 |
| 1024 | 103 | 2073 | 5891 | **28.4** | 32.3 | 119 | 37.7 | 1499 |
| 2048 | 207 | 2819 | 11913 | **36.6** | 38.8 | 152 | 65.1 | 1499 |
| 4096 | 413 | 5292 | 24711 | **57.7** | 59.9 | 217 | 117 | 1498 |
<!-- bench:end problems-sim-g1-float -->

### G1 (double)

<!-- bench:begin problems-sim-g1-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.47** | 2.22 | 445 | 30.6 | 33.2 | 88.2 | 31.6 | 1438 |
| 16 | **4.12** | 29.4 | 571 | 30.6 | 32.7 | 88.8 | 33 | 1468 |
| 32 | **7.25** | 58.9 | 659 | 30.7 | 32.7 | 91.9 | 35.7 | 1474 |
| 64 | **13.5** | 110 | 822 | 31 | 33 | 92.9 | 37.9 | 1475 |
| 128 | **26.6** | 199 | 1157 | 30.9 | 33 | 92.9 | 46.2 | 1480 |
| 256 | 52 | 343 | 1950 | **47.8** | 49.1 | 103 | 60.9 | 1488 |
| 1024 | 203 | 1786 | 7159 | **51.1** | 53.3 | 163 | 189 | 1485 |
| 2048 | 409 | 3860 | 14504 | **59.6** | 62 | 244 | 354 | 1495 |
| 4096 | 814 | 8909 | 29714 | **81.5** | 84.1 | 399 | 705 | 1546 |
<!-- bench:end problems-sim-g1-double -->

### Go2 (float)

<!-- bench:begin problems-sim-go2-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.28** | 1.35 | 306 | 7.9 | 31.1 | 86.6 | 12.7 | 964 |
| 16 | **2.03** | 12 | 382 | 7.15 | 32.2 | 88.5 | 12.5 | 998 |
| 32 | **2.96** | 25.3 | 433 | 7.16 | 32.2 | 88.2 | 13 | 1002 |
| 64 | **4.79** | 50.6 | 534 | 7.22 | 32.2 | 89 | 14.4 | 1010 |
| 128 | 8.52 | 91.1 | 728 | **7.25** | 32.3 | 89.1 | 16 | 1004 |
| 256 | 15.9 | 175 | 1119 | **7.41** | 32.3 | 90 | 17.2 | 1006 |
| 1024 | 61 | 2176 | 3943 | **16.8** | 32.2 | 97.3 | 24.9 | 1016 |
| 2048 | 121 | 3093 | 8017 | **21.5** | 32.3 | 106 | 37.6 | 1009 |
| 4096 | 236 | 2449 | 16841 | **33.1** | 35.2 | 124 | 67.9 | 1011 |
<!-- bench:end problems-sim-go2-float -->

### Go2 (double)

<!-- bench:begin problems-sim-go2-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.9 | **1.34** | 306 | 19.6 | 28.4 | 86.9 | 26.2 | 1000 |
| 16 | **2.84** | 15.2 | 392 | 19.6 | 29.4 | 89.4 | 20.4 | 1010 |
| 32 | **4.66** | 28.5 | 448 | 19.7 | 29.3 | 89.7 | 21.2 | 1012 |
| 64 | **8.18** | 59.5 | 559 | 20 | 29.5 | 89.9 | 23.3 | 997 |
| 128 | **15.4** | 110 | 775 | 20.5 | 29.7 | 91.1 | 29.2 | 997 |
| 256 | 30 | 197 | 1257 | **22.3** | 29.5 | 96.7 | 37.8 | 1002 |
| 1024 | 120 | 1209 | 4758 | **31.9** | 34.3 | 125 | 103 | 1007 |
| 2048 | 239 | 1605 | 9698 | **36.7** | 39 | 164 | 192 | 1013 |
| 4096 | 475 | 4228 | 20491 | **49.4** | 51.6 | 239 | 366 | 1026 |
<!-- bench:end problems-sim-go2-double -->

## Domain randomization (`sim_dr`)

### G1 (float)

<!-- bench:begin problems-sim-dr-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.62** | 2.15 | 10.9 | 31.5 | 16.2 |
| 16 | **2.6** | 23 | 10.2 | 32.4 | 17.1 |
| 32 | **4.25** | 45.7 | 10.1 | 32.6 | 17.5 |
| 64 | **7.33** | 91.9 | 10.2 | 32.5 | 18.7 |
| 128 | 13.7 | 699 | **10.2** | 32.5 | 20 |
| 256 | 26.9 | 1634 | **10.3** | 32.4 | 21.4 |
| 1024 | 102 | 2295 | **28** | 32.7 | 35.3 |
| 2048 | 201 | 2945 | **36.6** | 38.6 | 63.7 |
| 4096 | 410 | 5350 | **58.6** | 60.7 | 114 |
<!-- bench:end problems-sim-dr-g1-float -->

### G1 (double)

<!-- bench:begin problems-sim-dr-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **2.12** | 2.37 | 31.3 | 32.7 | 31.6 |
| 16 | **4.48** | 29.3 | 31.1 | 33.2 | 33.3 |
| 32 | **7.17** | 57.9 | 31.2 | 33.3 | 35 |
| 64 | **13.4** | 108 | 31.5 | 33.6 | 38.5 |
| 128 | **26.2** | 197 | 31.5 | 33.6 | 46.3 |
| 256 | 51.2 | 1941 | **47.9** | 50.4 | 62.1 |
| 1024 | 202 | 2501 | **50.9** | 53.4 | 196 |
| 2048 | 400 | 3856 | **60.5** | 62.7 | 367 |
| 4096 | 802 | 8863 | **81.9** | 84.3 | 732 |
<!-- bench:end problems-sim-dr-g1-double -->

### Go2 (float)

<!-- bench:begin problems-sim-dr-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.28** | 1.42 | 7.43 | 31.5 | 11.9 |
| 16 | **1.97** | 11.8 | 6.97 | 32.3 | 11.9 |
| 32 | **2.87** | 23.8 | 6.98 | 32.3 | 12.4 |
| 64 | **4.65** | 49.1 | 7.06 | 32.4 | 12.8 |
| 128 | 8.47 | 90 | **7.12** | 32.4 | 14.3 |
| 256 | 15.6 | 1060 | **7.26** | 32.5 | 15.4 |
| 1024 | 58.8 | 2456 | **16.7** | 32.6 | 22.9 |
| 2048 | 117 | 2818 | **21.4** | 32.6 | 36.4 |
| 4096 | 236 | 3368 | **33.6** | 35.7 | 65.1 |
<!-- bench:end problems-sim-dr-go2-float -->

### Go2 (double)

<!-- bench:begin problems-sim-dr-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.26** | 1.44 | 19.9 | 28.7 | 25.6 |
| 16 | **2.82** | 14.7 | 19.9 | 29.9 | 20.4 |
| 32 | **4.58** | 28.6 | 20 | 29.8 | 21.2 |
| 64 | **8.33** | 58.6 | 20.2 | 29.9 | 23.4 |
| 128 | **15.1** | 108 | 20.8 | 29.9 | 29.6 |
| 256 | 29.4 | 191 | **22.6** | 29.8 | 39.3 |
| 1024 | 117 | 2013 | **31.9** | 34.1 | 107 |
| 2048 | 233 | 1701 | **37.3** | 39.4 | 200 |
| 4096 | 467 | 4229 | **49.7** | 51.9 | 383 |
<!-- bench:end problems-sim-dr-go2-double -->

## Forward-dynamics trajopt (`trajopt_fd`)

### G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0373** | 1.88 | 0.919 | 0.376 | 1.24 |
| 16 | **0.0998** | 14.3 | 1.3 | 0.409 | 1.98 |
| 32 | **0.176** | 39.1 | 1.71 | 0.448 | 2.41 |
| 64 | **0.353** | 82.4 | 1.8 | 0.547 | 3.13 |
| 128 | **0.68** | 165 | 2.05 | 0.766 | 5.09 |
| 256 | **1.33** | 331 | 2.51 | 1.35 | 9.19 |
| 1024 | 6.11 | 1351 | 4.55 | **4.48** | 33 |
| 2048 | 12 | 2557 | **7.86** | 8.18 | 59.5 |
| 4096 | 28.3 | 5038 | **13.8** | 16.3 | 116 |
<!-- bench:end problems-trajopt-fd-g1-float -->

### G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.036** | 1.95 | 2.19 | 0.55 | 1.8 |
| 16 | **0.179** | 31.1 | 2.73 | 0.631 | 3.67 |
| 32 | **0.327** | 66.5 | 3.32 | 0.724 | 6.39 |
| 64 | **0.67** | 135 | 3.56 | 0.914 | 14 |
| 128 | **1.33** | 273 | 4.08 | 1.43 | 20.6 |
| 256 | 2.74 | 545 | 4.71 | **2.45** | 35.8 |
| 1024 | 11.2 | 2223 | 9.64 | **8.52** | 119 |
| 2048 | 25.1 | 4444 | **15** | 16.9 | 232 |
| 4096 | 56.6 | 8797 | **26.8** | 33.1 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double -->

### Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0211** | 1.09 | 0.421 | 0.371 | 1.05 |
| 16 | **0.0404** | 5.8 | 0.571 | 0.414 | 1.28 |
| 32 | **0.0786** | 10.6 | 0.726 | 0.399 | 1.45 |
| 64 | **0.158** | 22.8 | 0.767 | 0.413 | 1.78 |
| 128 | **0.307** | 58.2 | 0.861 | 0.479 | 2.59 |
| 256 | 0.644 | 118 | 1.03 | **0.593** | 3.95 |
| 1024 | 2.62 | 475 | 2.01 | **1.61** | 15.4 |
| 2048 | 5.16 | 952 | 3.04 | **2.69** | 26.1 |
| 4096 | 10.4 | 1867 | 5.48 | **5.15** | 46.3 |
<!-- bench:end problems-trajopt-fd-go2-float -->

### Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0185** | 1.06 | 1.04 | 0.36 | 1.44 |
| 16 | **0.0741** | 6.07 | 1.19 | 0.391 | 2.26 |
| 32 | **0.164** | 14.7 | 1.41 | 0.421 | 3 |
| 64 | **0.299** | 49.1 | 1.5 | 0.495 | 5.08 |
| 128 | **0.612** | 97.1 | 1.68 | 0.678 | 7.22 |
| 256 | 1.23 | 196 | 2.04 | **1.23** | 16.6 |
| 1024 | 4.88 | 800 | 3.69 | **3.58** | 49.6 |
| 2048 | 9.74 | 1601 | **5.84** | 7.18 | 93.5 |
| 4096 | 22 | 3232 | **10.5** | 12.8 | 177 |
<!-- bench:end problems-trajopt-fd-go2-double -->

## Inverse-dynamics trajopt (`trajopt_id`)

### G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0279** | 1.21 | 0.431 | 0.357 | 1.19 |
| 16 | **0.0658** | 5.88 | 0.654 | 0.414 | 1.43 |
| 32 | **0.13** | 11.6 | 0.793 | 0.455 | 1.74 |
| 64 | **0.26** | 30.8 | 0.91 | 0.53 | 2.48 |
| 128 | **0.532** | 59 | 1.1 | 0.692 | 3.81 |
| 256 | **1.05** | 125 | 1.52 | 1.16 | 5.75 |
| 1024 | 4.7 | 556 | **3.33** | 3.38 | 21.2 |
| 2048 | 9.72 | 1080 | **5.68** | 6.1 | 39.7 |
| 4096 | 21.9 | 2238 | **10.4** | 11.9 | 69.2 |
<!-- bench:end problems-trajopt-id-g1-float -->

### G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0275** | 1.19 | 1.12 | 0.372 | 1.42 |
| 16 | **0.116** | 7.68 | 1.31 | 0.449 | 2.8 |
| 32 | **0.238** | 26.2 | 1.6 | 0.534 | 5.96 |
| 64 | **0.503** | 49.3 | 1.81 | 0.717 | 5.74 |
| 128 | **1.04** | 101 | 2.23 | 1.16 | 9.97 |
| 256 | 2.15 | 217 | 2.79 | **1.95** | 22.1 |
| 1024 | 8.71 | 934 | **6.47** | 6.48 | 65.2 |
| 2048 | 21.5 | 1910 | **11.1** | 12.6 | 123 |
| 4096 | 51 | 3841 | **22.8** | 24.6 | 245 |
<!-- bench:end problems-trajopt-id-g1-double -->

### Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0159** | 0.763 | 0.254 | 0.374 | 0.994 |
| 16 | **0.0335** | 3.38 | 0.365 | 0.388 | 1.09 |
| 32 | **0.0603** | 4.78 | 0.438 | 0.415 | 1.24 |
| 64 | **0.114** | 9.02 | 0.475 | 0.44 | 1.46 |
| 128 | **0.238** | 18.4 | 0.559 | 0.493 | 1.77 |
| 256 | **0.508** | 45.6 | 0.72 | 0.611 | 2.73 |
| 1024 | 2.21 | 203 | 1.63 | **1.32** | 7.67 |
| 2048 | 4.35 | 414 | 2.54 | **2.23** | 18.2 |
| 4096 | 8.21 | 830 | 4.67 | **4.28** | 31.4 |
<!-- bench:end problems-trajopt-id-go2-float -->

### Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0153** | 0.778 | 0.627 | 0.365 | 1.16 |
| 16 | **0.0592** | 3 | 0.722 | 0.394 | 1.75 |
| 32 | **0.116** | 5.48 | 0.863 | 0.426 | 2.12 |
| 64 | **0.229** | 12.2 | 0.931 | 0.489 | 3.09 |
| 128 | **0.493** | 37.5 | 1.07 | 0.612 | 4.61 |
| 256 | 0.989 | 77.6 | 1.39 | **0.954** | 7.41 |
| 1024 | 4.04 | 345 | 2.94 | **2.75** | 30.9 |
| 2048 | 7.76 | 711 | **5.07** | 5.52 | 53.1 |
| 4096 | 17.7 | 1417 | **9.13** | 10.1 | 99.2 |
<!-- bench:end problems-trajopt-id-go2-double -->

## Trajopt with the data on the device

The trajopt tables above time an iteration from host inputs to host outputs. In a pipeline whose
state already lives on the GPU, as PyTorch tensors or JAX arrays, the inputs are uploaded and the
derivatives consumed there: these tables time the same iteration with the inputs already on the
device and the results left there (`problem_benchmark.py --trajopt-io device`). Articulus uploads
with `Batch.upload_cuda` and computes with `aba_derivatives_cuda`, or `rnea_cuda`,
`rnea_derivatives_cuda` and `crba_cuda`, into preallocated `out=` tensors, so the iteration
allocates nothing; GRiD takes device tensors and leaves its outputs on the device; frax's arrays
are placed on the device once. The first column repeats Articulus's host-to-host time from the
tables above. Every output matches the others (`--check`, as above).

- **What staying on the device saves** grows with the batch: at 4096 robots Articulus's
  iteration is 2.7-4.6 times faster than from the host (G1 `trajopt_fd` float 13.8 -> 4.7 ms,
  `trajopt_id` double 22.8 -> 4.9 ms); at a few robots, where the derivative kernels dominate,
  it changes little.
- **Against GRiD**, GRiD's block of threads per robot is fastest up to a few hundred robots;
  from 1024, Articulus is ahead on G1 and on Go2 in double (1.9-2.2 times at 4096). On Go2 in
  float GRiD stays ahead up to 2048 and the two are level at 4096 (2.0 against 2.2 ms for
  `trajopt_fd`, 1.25 against 1.28 ms for `trajopt_id`). frax's dense `jacfwd` derivatives are
  4-43 times slower than both from 256 robots, and run out of memory on G1 in double at 4096.

### `trajopt_fd`, G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.919 | 0.902 | **0.286** | 0.833 |
| 16 | 1.3 | 1.24 | **0.285** | 1.35 |
| 32 | 1.71 | 1.6 | **0.295** | 2.43 |
| 64 | 1.8 | 1.6 | **0.332** | 3.08 |
| 128 | 2.05 | 1.68 | **0.398** | 5 |
| 256 | 2.51 | 1.77 | **0.712** | 7.55 |
| 1024 | 4.55 | **2.26** | 2.49 | 24.1 |
| 2048 | 7.86 | **3.05** | 4.86 | 45.6 |
| 4096 | 13.8 | **4.69** | 8.67 | 89.1 |
<!-- bench:end problems-trajopt-fd-g1-float-resident -->

### `trajopt_fd`, G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 2.19 | 2.17 | **0.504** | 2.51 |
| 16 | 2.73 | 2.63 | **0.463** | 4.04 |
| 32 | 3.32 | 3.11 | **0.48** | 5.97 |
| 64 | 3.56 | 3.2 | **0.504** | 8.37 |
| 128 | 4.08 | 3.29 | **0.712** | 15.4 |
| 256 | 4.71 | 3.44 | **1.32** | 28.5 |
| 1024 | 9.64 | **4.62** | 4.85 | 104 |
| 2048 | 15 | **5.58** | 9.44 | 207 |
| 4096 | 26.8 | **8.52** | 18.6 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double-resident -->

### `trajopt_fd`, Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.421 | 0.407 | **0.269** | 0.565 |
| 16 | 0.571 | 0.542 | **0.272** | 0.839 |
| 32 | 0.726 | 0.69 | **0.275** | 0.938 |
| 64 | 0.767 | 0.69 | **0.275** | 1.28 |
| 128 | 0.861 | 0.692 | **0.276** | 1.78 |
| 256 | 1.03 | 0.738 | **0.275** | 3.47 |
| 1024 | 2.01 | 0.89 | **0.649** | 10.1 |
| 2048 | 3.04 | 1.2 | **1.17** | 18.1 |
| 4096 | 5.48 | **2.02** | 2.18 | 34.4 |
<!-- bench:end problems-trajopt-fd-go2-float-resident -->

### `trajopt_fd`, Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.04 | 1.02 | **0.266** | 0.971 |
| 16 | 1.19 | 1.15 | **0.27** | 2.47 |
| 32 | 1.41 | 1.33 | **0.269** | 2.2 |
| 64 | 1.5 | 1.33 | **0.283** | 3.58 |
| 128 | 1.68 | 1.36 | **0.34** | 6.27 |
| 256 | 2.04 | 1.45 | **0.64** | 11.6 |
| 1024 | 3.69 | **1.76** | 1.95 | 41.6 |
| 2048 | 5.84 | **2.24** | 4.13 | 81.5 |
| 4096 | 10.5 | **3.74** | 7.91 | 160 |
<!-- bench:end problems-trajopt-fd-go2-double-resident -->

### `trajopt_id`, G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.431 | 0.419 | **0.273** | 0.727 |
| 16 | 0.654 | 0.592 | **0.275** | 1.03 |
| 32 | 0.793 | 0.679 | **0.278** | 1.8 |
| 64 | 0.91 | 0.705 | **0.273** | 2.43 |
| 128 | 1.1 | 0.724 | **0.296** | 2.4 |
| 256 | 1.52 | 0.766 | **0.476** | 4.75 |
| 1024 | 3.33 | **1.06** | 1.46 | 14.4 |
| 2048 | 5.68 | **1.53** | 2.54 | 25.8 |
| 4096 | 10.4 | **2.46** | 4.68 | 49.8 |
<!-- bench:end problems-trajopt-id-g1-float-resident -->

### `trajopt_id`, G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.12 | 1.09 | **0.274** | 1.06 |
| 16 | 1.31 | 1.19 | **0.284** | 1.88 |
| 32 | 1.6 | 1.37 | **0.294** | 2.8 |
| 64 | 1.81 | 1.39 | **0.319** | 4.67 |
| 128 | 2.23 | 1.43 | **0.473** | 7.93 |
| 256 | 2.79 | 1.54 | **0.806** | 14.9 |
| 1024 | 6.47 | **2.17** | 2.79 | 52 |
| 2048 | 11.1 | **2.97** | 5.2 | 102 |
| 4096 | 22.8 | **4.94** | 10.2 | OOM |
<!-- bench:end problems-trajopt-id-g1-double-resident -->

### `trajopt_id`, Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.254 | **0.23** | 0.275 | 0.583 |
| 16 | 0.365 | 0.325 | **0.276** | 0.754 |
| 32 | 0.438 | 0.374 | **0.276** | 1.39 |
| 64 | 0.475 | 0.391 | **0.278** | 1.62 |
| 128 | 0.559 | 0.403 | **0.277** | 1.92 |
| 256 | 0.72 | 0.4 | **0.277** | 2.64 |
| 1024 | 1.63 | 0.518 | **0.409** | 6.29 |
| 2048 | 2.54 | 0.715 | **0.704** | 10.7 |
| 4096 | 4.67 | **1.25** | 1.28 | 19.4 |
<!-- bench:end problems-trajopt-id-go2-float-resident -->

### `trajopt_id`, Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.627 | 0.6 | **0.271** | 0.821 |
| 16 | 0.722 | 0.647 | **0.265** | 1.15 |
| 32 | 0.863 | 0.741 | **0.263** | 1.54 |
| 64 | 0.931 | 0.742 | **0.262** | 2.18 |
| 128 | 1.07 | 0.753 | **0.262** | 3.48 |
| 256 | 1.39 | 0.778 | **0.355** | 5.83 |
| 1024 | 2.94 | **1.05** | 1.17 | 22.7 |
| 2048 | 5.07 | **1.52** | 2.48 | 42 |
| 4096 | 9.13 | **2.53** | 4.8 | 82 |
<!-- bench:end problems-trajopt-id-go2-double-resident -->

## Backpropagation through time (`bptt`)

### G1 (float)

<!-- bench:begin problems-bptt-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **24.3** | 177 | 61 | 144 | 389 | 1919 | 332 |
| 16 | **36.4** | 199 | 532 | 157 | 394 | 1944 | 281 |
| 32 | **58.9** | 226 | 1177 | 159 | 394 | 1941 | 276 |
| 64 | **102** | 277 | 3783 | 158 | 396 | 1947 | 316 |
| 128 | 187 | 375 | 11021 | **159** | 396 | 1956 | 334 |
| 256 | 361 | 582 | 11229 | **162** | 396 | 1972 | 352 |
| 1024 | 1447 | 1776 | 31253 | **416** | 445 | 2589 | 608 |
| 2048 | 2843 | 3607 | 56207 | **528** | 549 | 3576 | 970 |
| 4096 | 5772 | 7337 | 123375 | **815** | 837 | 5457 | OOM |
<!-- bench:end problems-bptt-g1-float -->

### G1 (double)

<!-- bench:begin problems-bptt-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **22.1** | 164 | 54.9 | 482 | 506 | 1971 | 466 |
| 16 | **53.9** | 210 | 505 | 497 | 522 | 2008 | 466 |
| 32 | **97.1** | 261 | 933 | 500 | 527 | 2019 | 493 |
| 64 | **179** | 357 | 1804 | 507 | 532 | 2028 | 545 |
| 128 | **346** | 549 | 3475 | 517 | 543 | 2010 | 658 |
| 256 | **685** | 940 | 6283 | 734 | 759 | 2189 | 876 |
| 1024 | 2796 | 3552 | 28969 | **835** | 864 | 3759 | 2576 |
| 2048 | 5520 | 7096 | 71845 | **961** | 989 | 5806 | OOM |
| 4096 | 11455 | 14499 | 157628 | **1349** | 1369 | 10569 | OOM |
<!-- bench:end problems-bptt-g1-double -->

### Go2 (float)

<!-- bench:begin problems-bptt-go2-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **19.7** | 172 | 39.9 | 101 | 392 | 1918 | 245 |
| 16 | **27.5** | 186 | 281 | 107 | 405 | 1949 | 208 |
| 32 | **40.4** | 202 | 530 | 107 | 408 | 1945 | 215 |
| 64 | **65.4** | 233 | 1045 | 107 | 407 | 1955 | 222 |
| 128 | 117 | 291 | 3434 | **107** | 408 | 1960 | 239 |
| 256 | 223 | 403 | 4494 | **110** | 408 | 1961 | 259 |
| 1024 | 822 | 1090 | 20194 | **237** | 411 | 1997 | 388 |
| 2048 | 1675 | 2033 | 32131 | **297** | 407 | 2093 | 581 |
| 4096 | 3304 | 4155 | 61043 | **457** | 478 | 2523 | 1003 |
<!-- bench:end problems-bptt-go2-float -->

### Go2 (double)

<!-- bench:begin problems-bptt-go2-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **17.8** | 160 | 34 | 303 | 379 | 1979 | 365 |
| 16 | **37.5** | 190 | 258 | 311 | 385 | 2016 | 300 |
| 32 | **62.4** | 220 | 484 | 314 | 387 | 2026 | 320 |
| 64 | **111** | 275 | 913 | 320 | 387 | 2032 | 346 |
| 128 | **209** | 386 | 1726 | 329 | 387 | 2039 | 424 |
| 256 | 408 | 605 | 3186 | **351** | 388 | 2066 | 569 |
| 1024 | 1608 | 1965 | 14538 | **502** | 528 | 2475 | 1422 |
| 2048 | 3228 | 4110 | 32586 | **574** | 601 | 3181 | 2658 |
| 4096 | 6530 | 8265 | 76365 | **804** | 826 | 4591 | OOM |
<!-- bench:end problems-bptt-go2-double -->

## Differentiable IK (`ik`)

### G1 (float)

<!-- bench:begin problems-ik-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **5.41** | 37.3 | 10.2 | 485 | 12.7 | 79.7 | 143 | 22.3 | 1043 |
| 16 | 16.7 | 46.8 | 136 | 523 | **13.6** | 81.8 | 146 | 22.7 | 1066 |
| 32 | 28 | 55 | 266 | 551 | **14.3** | 82.3 | 146 | 23.6 | 1069 |
| 64 | 50.2 | 71 | 553 | 595 | **14.8** | 82.2 | 147 | 25.8 | 1078 |
| 128 | 95.5 | 103 | 1149 | 673 | **16.5** | 82.5 | 147 | 31.3 | 1084 |
| 256 | 189 | 166 | 2248 | 800 | **19.8** | 85.9 | 147 | 41.8 | 1089 |
| 1024 | 791 | 580 | 9725 | 1549 | **39** | 86 | 161 | 106 | 1090 |
| 2048 | 1586 | 1180 | 20102 | 2688 | **65.5** | 86.1 | 195 | OOM | 1092 |
| 4096 | 3289 | 2452 | 41634 | 5421 | **122** | 126 | 285 | OOM | 1094 |
<!-- bench:end problems-ik-g1-float -->

### G1 (double)

<!-- bench:begin problems-ik-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **5.41** | 37.8 | 13.4 | 472 | 23.2 | 82 | 146 | 38.4 | 1060 |
| 16 | **17.6** | 48.7 | 223 | 525 | 23.6 | 84.7 | 150 | 42.6 | 1095 |
| 32 | 29.8 | 58.8 | 461 | 558 | **24.9** | 84.9 | 152 | 40.9 | 1112 |
| 64 | 55 | 78.7 | 984 | 621 | **26.3** | 85.3 | 154 | 51.5 | 1102 |
| 128 | 107 | 119 | 1997 | 694 | **29.9** | 85.3 | 153 | 73.9 | 1104 |
| 256 | 223 | 204 | 4061 | 881 | **36.9** | 85.2 | 155 | 123 | 1093 |
| 1024 | 887 | 784 | 17435 | 2062 | **81.1** | 86.6 | 220 | 411 | 1102 |
| 2048 | 1830 | 1640 | 35789 | 4154 | **143** | 149 | 336 | OOM | 1096 |
| 4096 | 3789 | 3411 | 105497 | 8388 | **269** | 276 | 567 | OOM | 1266 |
<!-- bench:end problems-ik-g1-double -->
