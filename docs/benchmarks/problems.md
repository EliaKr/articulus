---
hide:
  - toc
---

# Whole problems

Seven problems, each solved by every library that can on its own fastest path — across **both** pure C++/CUDA (`articulus_problem_benchmarks`, `articulus_cuda_problem_benchmarks`, `benchmarks/problems/grid_problems.cu`) and Python/PyTorch (`scripts/benchmarks/problem_benchmark.py`) for libraries that expose C++/CUDA APIs (Articulus, Pinocchio, GRiD), and on Python for Python-only libraries (`frax`, `Bard`). Every constant is in `scripts/benchmarks/problems/spec.py`, on Panda, Go2, G1 and Talos:

| Problem | What is timed |
|---|---|
| `sim` | 200 steps of 1 ms, semi-implicit Euler under a PD controller, fixed base |
| `sim_contacts` | the same on a floating base standing on its feet: constrained dynamics with a Baumgarte velocity term (Go2, G1, Talos) |
| `sim_dr` | the fixed-base simulation with per-robot inertias (domain randomization) |
| `trajopt_fd` | one iteration of trajectory optimization on forward dynamics: a, da/dq, da/dv, da/dtau at every knot (batch = knots) |
| `trajopt_id` | the same on inverse dynamics: tau, dtau/dq, dtau/dv and M |
| `bptt` | backpropagation through time on a fixed base: 10 gradient steps on an open-loop control sequence over a 50-step rollout |
| `ik` | 20 unrolled damped least-squares iterations to the robot's end-effector targets, then the gradient of a loss on the result with respect to the targets |

Times are milliseconds per whole batch. CPU cells are double precision; GPU cells are compute (inputs and results on the device), with end-to-end (host inputs to host outputs) in the collapsibles, in single and double precision. Every library's outputs are checked against Articulus's in double precision. `OOM`: the device ran out of memory; an empty cell is a problem the library cannot run (see [Methodology](methodology.md)) or a batch past the run's time budget.

**Reading the results:**

- **Regimes.** Across `sim`, `sim_dr`, `trajopt_fd`, `trajopt_id`, and `bptt`, Articulus's scalar CPU leads at 1 robot, multi-threaded SIMD (8T/16T) leads through 128–512 robots, and CUDA-graph-captured `articulus.torch` / pure C++ `CUDA-C++-*` (or device-resident `*_cuda` derivatives for `trajopt`) leads at 1,024–4,096 robots. On `sim_contacts`, Pinocchio is the only other library with contact dynamics. Articulus uses its default warm-started `Recursive` proximal solver (`tolerance = 1e-10` in double, `1e-5` in float), which agrees with its exact `Direct` Cholesky solver to `≤ 1.1e-12` in `q` and `≤ 4.1e-10` in contact forces after 200 double-precision steps while running `1.4×–2.1×` faster than `Direct`. Likewise, Pinocchio's direct Cholesky solver (`constraintDynamics`) is `1.5×–1.7×` slower than its recursive proximal-ABA solver (`lcaba`), so Pinocchio uses `lcaba` (`mu = 1e-6`, `tol = 1e-10`) on the `CONTACT_6D` models (`G1`, `Talos`) and falls back to `constraintDynamics` on `Go2` (`CONTACT_3D`) because Pinocchio 4.1's `lcaba` omits `contact_velocity_error` in its `CONTACT_3D` branch, dropping Baumgarte velocity damping (`Kd`).
- **IK on CPU.** In pure C++ (`CPU-C++*`, `SIMD-C++*`), the damped least-squares linear algebra (`J J^T`, batched Cholesky solves, and analytic `frame_jacobian_vjp`/`frame_kinematics_vjp` backward pass) runs natively across all worker threads. In the Python harness (`CPU*`, `SIMD*`), the NumPy linear algebra is chunked across a persistent `ThreadPoolExecutor` once `robots * rows >= 4096` per worker (so smaller batches stay single-threaded in NumPy, while larger batches scale across threads). On CUDA, `ik` runs inside a captured CUDA graph and leads from 128 robots onward (where frax runs out of memory on the 4,096-robot humanoids).
- **GRiD & Bard CUDA graphs.** On GPU, GRiD's PyTorch `sim`, `trajopt_fd`, and `trajopt_id` capture CUDA graphs (matching its pure C++/CUDA harness), while `bptt` and `ik` run eagerly because GRiD's autograd backward triggers `cudaErrorStreamCaptureUnsupported`; Bard's fixed-base `sim` also captures a CUDA graph (while its floating-base `trajopt` and `ik` run eagerly). GRiD's PyTorch surface carves a per-model device arena from PyTorch's allocator (several gigabytes on Talos at max batch 4,096), so the harness keeps one GRiD handle per model and releases it before moving to the next robot. All 8 benchmarked `(robot, base)` variants use RTX 3080 (`sm_86`) autotuned GRiD launch configs.

## Fixed-base simulation (`sim`)

<!-- bench:begin problem-sim -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.455 | 0.24 | 1.68 | 1.35 | 0.333 | 1.52 | 1.46 | 384 |
    | Go2 | 0.548 | 0.271 | 1.78 | 1.42 | 0.406 | 1.65 | 1.68 | 439 |
    | G1 | 1.14 | 0.567 | 2.46 | 1.74 | 0.837 | 2.22 | 3.27 | 705 |
    | Talos | 2.27 | 1.11 | 3.7 | 2.35 | 1.62 | 3.15 | 7.44 | 1,364 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 6.25 | 17.3 | 7.69 | 18.8 | 3.53 | 7.13 | 5.4 | 9.16 | 17 | 36.8 | 148 | 238 |
    | Go2 | 7.75 | 20.9 | 9.12 | 22.4 | 3.44 | 7.17 | 4.99 | 7.77 | 17.9 | 40.1 | 138 | 269 |
    | G1 | 14.1 | 42 | 15.5 | 43.5 | 6.17 | 14.1 | 8.6 | 14.5 | 25.6 | 52.4 | 227 | 426 |
    | Talos | 26.3 | 81.9 | 27.9 | 83.4 | 11.3 | 22.6 | 12.8 | 25.1 | 40.3 | 76.1 | 408 | 751 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 6.26 | 17.3 | 7.7 | 18.8 | 3.54 | 7.14 | 5.41 | 9.17 | 17.5 | 37.4 | 149 | 238 |
        | Go2 | 7.76 | 20.9 | 9.13 | 22.4 | 3.45 | 6.27 | 5 | 7.78 | 18.5 | 40.7 | 138 | 269 |
        | G1 | 14.1 | 42 | 15.6 | 43.5 | 6.18 | 12.3 | 8.61 | 14.5 | 26.1 | 53 | 227 | 426 |
        | Talos | 26.3 | 81.9 | 27.9 | 83.4 | 9.83 | 22.6 | 12.8 | 25.1 | 40.9 | 76.6 | 408 | 751 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 14.3 | 3.23 | 2.37 | 29.8 | 4.2 | 3.2 | 16.7 | 5.17 | 5.9 | 31.6 | 6.53 | 6.69 | 40.4 | 5.6 | 3.92 | 45.4 | 8.53 | 7.88 | 118 | 17.5 | 15.3 | 827 | - |
    | Go2 | 18.7 | 3.81 | 2.86 | 35.6 | 5.17 | 4.03 | 19.9 | 5.85 | 7.19 | 38.3 | 7.69 | 8.08 | 52.3 | 8.11 | 4.94 | 58.3 | 10.4 | 9.34 | 159 | 23.5 | 19.9 | 1,432 | - |
    | G1 | 36.4 | 6.61 | 5.5 | 73 | 10.5 | 7.61 | 38.9 | 9.57 | 11.5 | 76.7 | 14 | 14.8 | 108 | 14.8 | 10.6 | 119 | 19.8 | 16.9 | 350 | 54.5 | 44.3 | 2,175 | - |
    | Talos | 73 | 11.8 | 10.8 | 142 | 20.4 | 15.1 | 78.9 | 17 | 18.7 | 145 | 25.9 | 24.6 | 209 | 29.4 | 21.4 | 234 | 36.7 | 30.6 | 846 | 121 | 109 | 3,942 | 9,595 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 6.44 | 17.8 | 8.01 | 19.4 | 3.99 | 8.82 | 6.01 | 10.4 | 17.4 | 32.9 | 196 | 224 |
    | Go2 | 7.98 | 21.3 | 9.51 | 22.9 | 4.43 | 8.4 | 5.82 | 8.95 | 22 | 39.8 | 183 | 224 |
    | G1 | 15.5 | 43.7 | 17 | 45.2 | 9.93 | 16.9 | 10 | 18.1 | 32.3 | 73.8 | 296 | 355 |
    | Talos | 28 | 84.1 | 29.5 | 85.2 | 15.6 | 46.9 | 18.1 | 55.1 | 58.2 | 148 | 528 | 629 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 6.46 | 17.8 | 8.06 | 19.5 | 4.01 | 8.85 | 6.02 | 10.4 | 18.1 | 33.4 | 197 | 224 |
        | Go2 | 8 | 21.3 | 9.53 | 23 | 4.45 | 8.45 | 5.84 | 8.97 | 22.6 | 40.5 | 183 | 224 |
        | G1 | 15.6 | 43.7 | 17 | 45.2 | 9.96 | 17 | 10 | 18.1 | 33 | 74.4 | 296 | 355 |
        | Talos | 28.1 | 84.1 | 29.5 | 85.2 | 15.6 | 46.9 | 18.1 | 55.2 | 58.8 | 148 | 528 | 629 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 456 | 101 | 73 | 941 | 129 | 100 | 479 | 115 | 94.9 | 982 | 167 | 143 | 1,297 | 175 | 123 | 1,441 | 228 | 180 | 4,739 | 1,198 | 920 |
    | Go2 | 558 | 111 | 82.1 | 1,124 | 155 | 120 | 578 | 136 | 117 | 1,173 | 223 | 173 | 1,658 | 225 | 159 | 1,863 | 327 | 280 | 7,154 | 2,380 | 2,265 |
    | G1 | 1,169 | 193 | 163 | 2,337 | 319 | 243 | 1,189 | 249 | 224 | 2,483 | 492 | 411 | 3,455 | 461 | 336 | 3,820 | 662 | 548 | 17,653 | 7,435 | 7,111 |
    | Talos | 2,331 | 361 | 326 | 4,561 | 615 | 474 | 2,389 | 464 | 432 | 4,746 | 936 | 778 | 6,664 | 893 | 663 | 7,546 | 1,289 | 1,095 | - | 19,219 | 19,416 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 10.2 | 51.9 | 11.8 | 53.9 | 24.5 | 134 | 39.9 | 137 | 62.6 | 337 | 507 | 849 |
    | Go2 | 12.6 | 61.1 | 14.3 | 63.2 | 38.7 | 131 | 34 | 113 | 83.4 | 412 | 852 | 1,559 |
    | G1 | 44 | 128 | 46.3 | 132 | 126 | 370 | 142 | 368 | 202 | 1,147 | 1,305 | 2,347 |
    | Talos | 146 | 246 | 155 | 251 | 273 | 1,210 | 392 | 1,640 | 432 | 2,553 | 2,268 | 4,057 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 10.3 | 52.2 | 11.9 | 54.1 | 24.6 | 134 | 40 | 138 | 63.3 | 338 | 507 | 850 |
        | Go2 | 12.7 | 61.3 | 14.4 | 63.5 | 38.9 | 131 | 34.2 | 113 | 84.2 | 416 | 855 | 1,559 |
        | G1 | 44.2 | 129 | 46.7 | 132 | 126 | 370 | 143 | 368 | 203 | 1,148 | 1,305 | 2,348 |
        | Talos | 146 | 247 | 155 | 252 | 274 | 1,211 | 392 | 1,641 | 434 | 2,556 | 2,268 | 4,057 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.455 | - | - | 0.24 | - | - | 1.68 | - | - | 1.35 | - | - | 0.333 | - | - | 1.52 | - | - | 1.46 | - | - | 384 | - | - | 6.25 | 17.3 | 7.69 | 18.8 | 3.53 | 7.13 | 5.4 | 9.16 | 17 | 36.8 | 148 | 238 |
        | 16 | 1.77 | 0.76 | 0.773 | 3.89 | 1.04 | 1.05 | 3.28 | 2.2 | 2.15 | 4.99 | 2.6 | 3.55 | 5.33 | 1.39 | 1.4 | 6.91 | 2.33 | 2.84 | 14.2 | 2.99 | 3.31 | 474 | 480 | 454 | 6.3 | 17.6 | 7.84 | 19.2 | 3.18 | 7.6 | 5.75 | 9.53 | 15.9 | 24.2 | 162 | 179 |
        | 64 | 7.33 | 1.66 | 1.25 | 14.7 | 2.01 | 1.58 | 8.97 | 3.45 | 3.82 | 16.3 | 4.01 | 4.29 | 20.7 | 2.78 | 1.95 | 23.5 | 5.05 | 5.09 | 57.4 | 9.41 | 8.68 | 635 | 16,057 | 23,750 | 6.43 | 17.8 | 7.89 | 19.3 | 3.48 | 7.92 | 5.88 | 9.66 | 16.8 | 28 | 184 | 206 |
        | 128 | 14.3 | 3.23 | 2.37 | 29.8 | 4.2 | 3.2 | 16.7 | 5.17 | 5.9 | 31.6 | 6.53 | 6.69 | 40.4 | 5.6 | 3.92 | 45.4 | 8.53 | 7.88 | 118 | 17.5 | 15.3 | 827 | - | - | 6.44 | 17.8 | 8.01 | 19.4 | 3.99 | 8.82 | 6.01 | 10.4 | 17.4 | 32.9 | 196 | 224 |
        | 200 | 22 | 4.73 | 4.03 | 45.6 | 7.02 | 6.21 | 25.6 | 7.44 | 8.54 | 48.4 | 10 | 11.1 | 63.6 | 9.58 | 7.17 | 69.6 | 12.4 | 11.1 | 187 | 25.7 | 24.6 | 1,050 | - | - | 6.44 | 17.9 | 8.12 | 19.5 | 4.19 | 9.91 | 6.34 | 11.4 | 20 | 40.3 | 206 | 246 |
        | 512 | 57.4 | 12.3 | 9.59 | 118 | 16.4 | 12.6 | 62 | 16.2 | 16.4 | 123 | 22.6 | 22 | 163 | 22 | 15.6 | 178 | 29.1 | 24.4 | 490 | 76.6 | 57.3 | 2,967 | - | - | 6.48 | 18 | 8.02 | 19.6 | 5.71 | 20.3 | 9.5 | 21.3 | 23.6 | 60.1 | 237 | 299 |
        | 1,024 | 114 | 24.3 | 18.6 | 237 | 32.3 | 25.1 | 122 | 30.4 | 27.6 | 245 | 42.6 | 38.1 | 324 | 43.9 | 31.6 | 356 | 56.3 | 46.2 | 991 | 138 | 127 | 5,404 | - | - | 6.51 | 18.1 | 8.06 | 19.7 | 9.12 | 39.2 | 14.6 | 38.3 | 26.4 | 100 | 280 | 383 |
        | 2,000 | 226 | 48.1 | 37.2 | 469 | 63 | 49.6 | 236 | 57 | 47.9 | 476 | 80.8 | 68.8 | 639 | 85.1 | 60.9 | 698 | 111 | 87.4 | 1,968 | 272 | 222 | 10,231 | - | - | 6.57 | 42.1 | 8.15 | 37.8 | 14 | 66.6 | 21.8 | 71.7 | 35.5 | 174 | 355 | 523 |
        | 4,096 | 456 | 101 | 73 | 941 | 129 | 100 | 479 | 115 | 94.9 | 982 | 167 | 143 | 1,297 | 175 | 123 | 1,441 | 228 | 180 | 4,739 | 1,198 | 920 | - | - | - | 10.2 | 51.9 | 11.8 | 53.9 | 24.5 | 134 | 39.9 | 137 | 62.6 | 337 | 507 | 849 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.548 | - | - | 0.271 | - | - | 1.78 | - | - | 1.42 | - | - | 0.406 | - | - | 1.65 | - | - | 1.68 | - | - | 439 | - | - | 7.75 | 20.9 | 9.12 | 22.4 | 3.44 | 7.17 | 4.99 | 7.77 | 17.9 | 40.1 | 138 | 269 |
        | 16 | 2.18 | 0.885 | 0.891 | 4.32 | 1.3 | 1.23 | 3.66 | 2.39 | 2.36 | 5.83 | 2.84 | 3.57 | 6.45 | 1.76 | 1.79 | 8.44 | 2.58 | 3.07 | 18.8 | 4.4 | 3.8 | 610 | 17,495 | 21,417 | 7.82 | 21 | 9.26 | 22.7 | 3.12 | 6.42 | 5.31 | 8.12 | 17.9 | 27.5 | 158 | 178 |
        | 64 | 8.87 | 1.98 | 1.47 | 17.9 | 2.72 | 2.01 | 10.8 | 3.73 | 4.16 | 19.4 | 4.45 | 4.83 | 25.8 | 3.53 | 2.48 | 29.8 | 5.91 | 5.91 | 78.4 | 12.1 | 11 | 956 | - | - | 8 | 21.3 | 9.4 | 22.9 | 3.54 | 6.88 | 5.57 | 8.39 | 19.2 | 31.9 | 172 | 200 |
        | 128 | 18.7 | 3.81 | 2.86 | 35.6 | 5.17 | 4.03 | 19.9 | 5.85 | 7.19 | 38.3 | 7.69 | 8.08 | 52.3 | 8.11 | 4.94 | 58.3 | 10.4 | 9.34 | 159 | 23.5 | 19.9 | 1,432 | - | - | 7.98 | 21.3 | 9.51 | 22.9 | 4.43 | 8.4 | 5.82 | 8.95 | 22 | 39.8 | 183 | 224 |
        | 200 | 27.1 | 5.73 | 4.72 | 54.4 | 8.51 | 7.44 | 30.3 | 8.41 | 10.2 | 59.3 | 11.6 | 12.9 | 81.3 | 12.1 | 9.07 | 90.4 | 15.2 | 13.7 | 252 | 38.7 | 31.5 | 2,088 | - | - | 8 | 21.4 | 9.53 | 23 | 4.79 | 9.57 | 6.12 | 9.81 | 21.7 | 43 | 193 | 258 |
        | 512 | 69.9 | 14.1 | 11.4 | 142 | 20.1 | 16.1 | 78.2 | 19.6 | 19 | 148 | 26.1 | 25.1 | 207 | 27.9 | 20.1 | 229 | 37.2 | 31.1 | 664 | 107 | 76.4 | 5,613 | - | - | 8.05 | 21.4 | 9.49 | 23.1 | 7.86 | 19.3 | 9.63 | 18.1 | 27.4 | 72.5 | 250 | 351 |
        | 1,024 | 140 | 28.1 | 21.1 | 288 | 39.4 | 31 | 150 | 36.4 | 32.3 | 290 | 50.5 | 46.3 | 414 | 55.7 | 39.7 | 455 | 72 | 59.2 | 1,386 | 183 | 173 | 10,902 | - | - | 8.09 | 21.6 | 9.55 | 23.2 | 13.1 | 35.8 | 13.1 | 31.9 | 31 | 120 | 330 | 524 |
        | 2,000 | 279 | 54.2 | 42.1 | 546 | 76.2 | 59.8 | 289 | 68.5 | 56 | 571 | 96 | 83.4 | 804 | 108 | 79 | 892 | 140 | 113 | 2,743 | 573 | 441 | - | - | - | 8.16 | 49.3 | 9.73 | 44.7 | 20.6 | 67.1 | 19.8 | 58.9 | 44.1 | 211 | 490 | 838 |
        | 4,096 | 558 | 111 | 82.1 | 1,124 | 155 | 120 | 578 | 136 | 117 | 1,173 | 223 | 173 | 1,658 | 225 | 159 | 1,863 | 327 | 280 | 7,154 | 2,380 | 2,265 | - | - | - | 12.6 | 61.1 | 14.3 | 63.2 | 38.7 | 131 | 34 | 113 | 83.4 | 412 | 852 | 1,559 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.14 | - | - | 0.567 | - | - | 2.46 | - | - | 1.74 | - | - | 0.837 | - | - | 2.22 | - | - | 3.27 | - | - | 705 | - | - | 14.1 | 42 | 15.5 | 43.5 | 6.17 | 14.1 | 8.6 | 14.5 | 25.6 | 52.4 | 227 | 426 |
        | 16 | 4.46 | 1.6 | 1.56 | 9.17 | 2.69 | 2.56 | 6.43 | 3.18 | 3.15 | 10.5 | 4.25 | 6.56 | 13.4 | 3.73 | 3.62 | 16.1 | 3.76 | 4.03 | 40.1 | 8.4 | 6.77 | 1,043 | 19,907 | 25,007 | 14.9 | 43 | 16.4 | 44.7 | 7.83 | 14.3 | 8.99 | 14.9 | 27.3 | 54.3 | 256 | 285 |
        | 64 | 17.9 | 3.35 | 2.79 | 36.3 | 5.34 | 3.84 | 20.7 | 5.57 | 6.74 | 38.9 | 7.48 | 7.5 | 53.9 | 7.45 | 5.33 | 60 | 10.5 | 9.7 | 170 | 27.3 | 22.3 | 1,532 | - | - | 15.5 | 43.6 | 16.8 | 45 | 8.62 | 15 | 9.06 | 15.2 | 31 | 65.2 | 280 | 321 |
        | 128 | 36.4 | 6.61 | 5.5 | 73 | 10.5 | 7.61 | 38.9 | 9.57 | 11.5 | 76.7 | 14 | 14.8 | 108 | 14.8 | 10.6 | 119 | 19.8 | 16.9 | 350 | 54.5 | 44.3 | 2,175 | - | - | 15.5 | 43.7 | 17 | 45.2 | 9.93 | 16.9 | 10 | 18.1 | 32.3 | 73.8 | 296 | 355 |
        | 200 | 55.2 | 10.7 | 9.43 | 117 | 17.3 | 13.8 | 61.4 | 14.7 | 16.3 | 117 | 22.9 | 21.4 | 168 | 25.1 | 20.5 | 186 | 29.4 | 25.3 | 547 | 83.4 | 73.6 | 3,006 | - | - | 15.7 | 44.1 | 17.2 | 45.6 | 11 | 28.5 | 11.2 | 22 | 33.7 | 87.7 | 313 | 407 |
        | 512 | 144 | 25.6 | 21.4 | 289 | 41.7 | 30.6 | 157 | 33.8 | 32.6 | 299 | 54 | 44.8 | 435 | 58.4 | 42.7 | 473 | 73 | 59.1 | 1,536 | 201 | 175 | 6,951 | - | - | 16.1 | 44.4 | 17.5 | 45.9 | 19.7 | 52.1 | 22.3 | 55.9 | 43 | 167 | 392 | 543 |
        | 1,024 | 291 | 49.9 | 43.2 | 588 | 81.9 | 61.5 | 307 | 63.3 | 58.6 | 611 | 100 | 84.2 | 859 | 117 | 86.1 | 949 | 145 | 118 | 3,270 | 543 | 485 | 13,510 | - | - | 16.2 | 103 | 17.6 | 80 | 35.1 | 98.8 | 40 | 104 | 58.8 | 304 | 512 | 803 |
        | 2,000 | 565 | 97.3 | 80.4 | 1,176 | 158 | 120 | 617 | 125 | 113 | 1,167 | 200 | 162 | 1,673 | 227 | 165 | 1,865 | 321 | 264 | 7,103 | 2,316 | 2,194 | - | - | - | 25.3 | 104 | 27.1 | 93.2 | 65.5 | 182 | 74.3 | 179 | 98.1 | 568 | 757 | 1,276 |
        | 4,096 | 1,169 | 193 | 163 | 2,337 | 319 | 243 | 1,189 | 249 | 224 | 2,483 | 492 | 411 | 3,455 | 461 | 336 | 3,820 | 662 | 548 | 17,653 | 7,435 | 7,111 | - | - | - | 44 | 128 | 46.3 | 132 | 126 | 370 | 142 | 368 | 202 | 1,147 | 1,305 | 2,347 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.27 | - | - | 1.11 | - | - | 3.7 | - | - | 2.35 | - | - | 1.62 | - | - | 3.15 | - | - | 7.44 | - | - | 1,364 | - | - | 26.3 | 81.9 | 27.9 | 83.4 | 11.3 | 22.6 | 12.8 | 25.1 | 40.3 | 76.1 | 408 | 751 |
        | 16 | 8.92 | 2.74 | 2.84 | 17.7 | 5.42 | 5.12 | 11.2 | 4.72 | 4.67 | 19.8 | 7.24 | 8.94 | 26 | 7.25 | 6.95 | 30.4 | 6.04 | 6.05 | 100 | 18.9 | 17.9 | 1,809 | 11,145 | 4,578 | 27 | 82.6 | 28.8 | 84.4 | 10.6 | 23.3 | 13.1 | 25.5 | 50 | 98.5 | 461 | 514 |
        | 64 | 37.1 | 6.09 | 5.53 | 71.2 | 10.3 | 7.46 | 40.4 | 9.08 | 11.8 | 73.6 | 13 | 14.4 | 104 | 16.8 | 10.5 | 116 | 19.3 | 16.4 | 419 | 65.2 | 59.2 | 2,665 | - | 7,637 | 27.8 | 84 | 29.4 | 85.1 | 12.2 | 24.9 | 13 | 28.6 | 54.4 | 118 | 507 | 575 |
        | 128 | 73 | 11.8 | 10.8 | 142 | 20.4 | 15.1 | 78.9 | 17 | 18.7 | 145 | 25.9 | 24.6 | 209 | 29.4 | 21.4 | 234 | 36.7 | 30.6 | 846 | 121 | 109 | 3,942 | - | 9,595 | 28 | 84.1 | 29.5 | 85.2 | 15.6 | 46.9 | 18.1 | 55.1 | 58.2 | 148 | 528 | 629 |
        | 200 | 114 | 19.5 | 18.8 | 222 | 35 | 26.8 | 123 | 25.8 | 26.6 | 229 | 43.4 | 37.7 | 328 | 49.1 | 37.7 | 363 | 56.4 | 46.1 | 1,313 | 191 | 177 | 5,530 | - | 10,220 | 28.4 | 84.6 | 29.8 | 85.6 | 24 | 65.8 | 20.3 | 81.4 | 61.4 | 180 | 560 | 719 |
        | 512 | 291 | 45.8 | 42.8 | 568 | 80.4 | 59.9 | 306 | 60 | 57.5 | 579 | 97.7 | 79.8 | 833 | 118 | 84 | 925 | 142 | 114 | 3,972 | 784 | 660 | 12,402 | - | - | 28.6 | 194 | 30.2 | 149 | 40.8 | 160 | 54.7 | 210 | 84 | 367 | 692 | 955 |
        | 1,024 | 581 | 91.2 | 83.6 | 1,149 | 157 | 121 | 591 | 121 | 114 | 1,172 | 200 | 162 | 1,681 | 229 | 170 | 1,850 | 280 | 228 | 9,364 | 3,024 | 2,769 | - | - | - | 47.6 | 197 | 49.8 | 154 | 74 | 312 | 106 | 415 | 135 | 677 | 909 | 1,409 |
        | 2,000 | 1,133 | 176 | 161 | 2,293 | 303 | 233 | 1,178 | 228 | 209 | 2,317 | 475 | 392 | 3,272 | 441 | 328 | 3,647 | 628 | 520 | 19,083 | 8,133 | 7,516 | - | - | - | 68.6 | 197 | 72.1 | 176 | 133 | 600 | 186 | 801 | 230 | 1,271 | 1,336 | 2,238 |
        | 4,096 | 2,331 | 361 | 326 | 4,561 | 615 | 474 | 2,389 | 464 | 432 | 4,746 | 936 | 778 | 6,664 | 893 | 663 | 7,546 | 1,289 | 1,095 | - | 19,219 | 19,416 | - | - | - | 146 | 246 | 155 | 251 | 273 | 1,210 | 392 | 1,640 | 432 | 2,553 | 2,268 | 4,057 |

<!-- bench:end problem-sim -->

## Floating-base simulation with contacts (`sim_contacts`)

<!-- bench:begin problem-sim_contacts -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|
    | Go2 | 1.2 | 0.721 | 2.86 | 2.12 | 1.21 | 3.34 |
    | G1 | 1.98 | 1.15 | 3.68 | 2.57 | 1.15 | 3.3 |
    | Talos | 3.68 | 1.98 | 5.46 | 3.46 | 2 | 4.35 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
    |---|---:|---:|---:|---:|
    | Go2 | 28.3 | 67.4 | 31.4 | 70.4 |
    | G1 | 44.5 | 106 | 47.6 | 108 |
    | Talos | 77.8 | 185 | 80.4 | 188 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|
        | Go2 | 28.3 | 67.4 | 31.4 | 70.4 |
        | G1 | 44.5 | 106 | 47.6 | 108 |
        | Talos | 77.8 | 185 | 80.4 | 188 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 38.7 | 8.68 | 6.72 | 92.2 | 13.3 | 9.56 | 43.8 | 12.5 | 13.4 | 95.2 | 16.7 | 16.6 | 154 | 22.1 | 17.2 | 309 |
    | G1 | 62.6 | 11.9 | 10 | 145 | 21 | 14.7 | 67.9 | 17.2 | 17.4 | 151 | 25.7 | 22.3 | 146 | 20.1 | 15 | 317 |
    | Talos | 119 | 20.3 | 18.3 | 254 | 36.8 | 26.7 | 127 | 27.1 | 27.8 | 261 | 42.4 | 36.5 | 257 | 36.2 | 27.3 | 448 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
    |---|---:|---:|---:|---:|
    | Go2 | 55.5 | 124 | 48.1 | 96.9 |
    | G1 | 93.9 | 199 | 78 | 155 |
    | Talos | 172 | 369 | 141 | 283 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|
        | Go2 | 55.5 | 124 | 48.2 | 96.9 |
        | G1 | 93.9 | 199 | 78.1 | 155 |
        | Talos | 172 | 369 | 141 | 283 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 1,272 | 248 | 186 | 3,021 | 415 | 305 | 1,291 | 279 | 240 | 3,044 | 484 | 368 | 4,869 | 661 | 553 | 9,808 |
    | G1 | 2,016 | 344 | 285 | 4,707 | 655 | 468 | 2,111 | 424 | 377 | 4,857 | 757 | 619 | 4,672 | 622 | 478 | 10,070 |
    | Talos | 3,861 | 602 | 548 | 8,184 | 1,123 | 841 | 4,023 | 759 | 709 | 8,523 | 1,465 | 1,180 | 8,194 | 1,094 | 860 | 14,642 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
    |---|---:|---:|---:|---:|
    | Go2 | 87.9 | 163 | 93.4 | 168 |
    | G1 | 152 | 267 | 157 | 273 |
    | Talos | 284 | 490 | 292 | 498 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|
        | Go2 | 88.6 | 163 | 93.8 | 168 |
        | G1 | 152 | 267 | 157 | 274 |
        | Talos | 284 | 491 | 293 | 501 |


=== "Batch sweep"

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.2 | - | - | 0.721 | - | - | 2.86 | - | - | 2.12 | - | - | 1.21 | - | - | 3.34 | 28.3 | 67.4 | 31.4 | 70.4 |
        | 16 | 4.97 | 2.02 | 2.06 | 11.6 | 3.39 | 3.27 | 6.97 | 3.9 | 3.88 | 13.5 | 5.69 | 7.4 | 19.5 | 5.3 | 5.22 | 39.9 | 32.9 | 77.7 | 36.4 | 80.8 |
        | 64 | 19.5 | 4.54 | 3.63 | 46.1 | 6.62 | 4.87 | 22.5 | 7.15 | 7.77 | 49.6 | 9.17 | 9.88 | 76.9 | 10.6 | 8.89 | 155 | 55.4 | 122 | 47.1 | 95.9 |
        | 128 | 38.7 | 8.68 | 6.72 | 92.2 | 13.3 | 9.56 | 43.8 | 12.5 | 13.4 | 95.2 | 16.7 | 16.6 | 154 | 22.1 | 17.2 | 309 | 55.5 | 124 | 48.1 | 96.9 |
        | 200 | 63 | 12.8 | 10.9 | 145 | 22.3 | 18.6 | 65.6 | 18.2 | 18 | 149 | 26.9 | 24.6 | 241 | 35.7 | 31 | 482 | 55.9 | 124 | 48.8 | 98 |
        | 512 | 158 | 35 | 25.6 | 379 | 52.7 | 38.6 | 163 | 40 | 35.7 | 382 | 60.6 | 50.3 | 619 | 85.3 | 68.9 | 1,231 | 57.8 | 129 | 49.8 | 102 |
        | 1,024 | 317 | 63.8 | 48.1 | 744 | 105 | 77 | 322 | 80.1 | 67.1 | 756 | 120 | 97.3 | 1,226 | 167 | 137 | 2,455 | 61 | 135 | 53.9 | 112 |
        | 2,000 | 610 | 137 | 97.2 | 1,459 | 203 | 150 | 632 | 140 | 120 | 1,476 | 233 | 184 | 2,426 | 322 | 272 | 4,813 | 66.2 | 141 | 64.5 | 123 |
        | 4,096 | 1,272 | 248 | 186 | 3,021 | 415 | 305 | 1,291 | 279 | 240 | 3,044 | 484 | 368 | 4,869 | 661 | 553 | 9,808 | 87.9 | 163 | 93.4 | 168 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.98 | - | - | 1.15 | - | - | 3.68 | - | - | 2.57 | - | - | 1.15 | - | - | 3.3 | 44.5 | 106 | 47.6 | 108 |
        | 16 | 7.98 | 2.93 | 2.74 | 19.1 | 5.42 | 5.2 | 10.1 | 4.87 | 4.93 | 20.5 | 7.63 | 9.27 | 18.3 | 4.99 | 4.92 | 40.7 | 54.6 | 127 | 58.1 | 130 |
        | 64 | 31.7 | 6.19 | 5.14 | 72.7 | 10.6 | 7.5 | 35.9 | 9.26 | 10.5 | 75.7 | 13.2 | 13.6 | 73.2 | 10 | 7.61 | 159 | 93.7 | 199 | 76.6 | 153 |
        | 128 | 62.6 | 11.9 | 10 | 145 | 21 | 14.7 | 67.9 | 17.2 | 17.4 | 151 | 25.7 | 22.3 | 146 | 20.1 | 15 | 317 | 93.9 | 199 | 78 | 155 |
        | 200 | 100 | 18.8 | 17.3 | 228 | 35.6 | 27.3 | 107 | 25.8 | 25.1 | 234 | 41.3 | 35.7 | 258 | 33.6 | 29 | 495 | 95 | 202 | 79.6 | 158 |
        | 512 | 248 | 46.7 | 38.7 | 596 | 83.9 | 58.5 | 267 | 57.1 | 52.2 | 603 | 96.3 | 75 | 597 | 80.4 | 60.2 | 1,264 | 101 | 214 | 83.8 | 170 |
        | 1,024 | 510 | 92.3 | 77.1 | 1,192 | 167 | 118 | 531 | 111 | 100 | 1,187 | 193 | 150 | 1,163 | 159 | 120 | 2,531 | 107 | 221 | 91.5 | 182 |
        | 2,000 | 987 | 171 | 142 | 2,306 | 324 | 229 | 1,021 | 209 | 186 | 2,304 | 369 | 281 | 2,307 | 314 | 237 | 4,922 | 114 | 230 | 109 | 199 |
        | 4,096 | 2,016 | 344 | 285 | 4,707 | 655 | 468 | 2,111 | 424 | 377 | 4,857 | 757 | 619 | 4,672 | 622 | 478 | 10,070 | 152 | 267 | 157 | 273 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.68 | - | - | 1.98 | - | - | 5.46 | - | - | 3.46 | - | - | 2 | - | - | 4.35 | 77.8 | 185 | 80.4 | 188 |
        | 16 | 15 | 4.79 | 4.8 | 32.2 | 9.12 | 8.78 | 17.3 | 7.11 | 6.99 | 34.5 | 11.7 | 13.2 | 32.5 | 8.8 | 8.66 | 57.3 | 102 | 229 | 106 | 232 |
        | 64 | 60.3 | 10.4 | 9.38 | 130 | 18.6 | 13.4 | 64.7 | 15.3 | 16.3 | 132 | 22.3 | 20.6 | 130 | 17.9 | 13.7 | 225 | 172 | 358 | 139 | 272 |
        | 128 | 119 | 20.3 | 18.3 | 254 | 36.8 | 26.7 | 127 | 27.1 | 27.8 | 261 | 42.4 | 36.5 | 257 | 36.2 | 27.3 | 448 | 172 | 369 | 141 | 283 |
        | 200 | 187 | 31.7 | 36.1 | 400 | 60.8 | 47.1 | 198 | 41.4 | 43.6 | 408 | 69.9 | 60.6 | 401 | 59.8 | 51.9 | 696 | 177 | 367 | 145 | 290 |
        | 512 | 481 | 77.3 | 71.2 | 1,021 | 147 | 105 | 494 | 99 | 91.1 | 1,034 | 170 | 136 | 1,039 | 140 | 106 | 1,785 | 191 | 395 | 158 | 315 |
        | 1,024 | 945 | 151 | 139 | 2,043 | 285 | 211 | 979 | 192 | 185 | 2,065 | 334 | 259 | 2,082 | 275 | 219 | 3,568 | 203 | 423 | 173 | 335 |
        | 2,000 | 1,855 | 290 | 263 | 3,981 | 555 | 409 | 1,920 | 368 | 339 | 4,012 | 642 | 490 | 4,010 | 538 | 422 | 7,004 | 215 | 424 | 207 | 362 |
        | 4,096 | 3,861 | 602 | 548 | 8,184 | 1,123 | 841 | 4,023 | 759 | 709 | 8,523 | 1,465 | 1,180 | 8,194 | 1,094 | 860 | 14,642 | 284 | 490 | 292 | 498 |

<!-- bench:end problem-sim_contacts -->

## Domain-randomized simulation (`sim_dr`)

<!-- bench:begin problem-sim_dr -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.45 | 0.228 | 1.66 | 1.35 | 0.315 | 1.7 | 1.39 |
    | Go2 | 0.56 | 0.272 | 1.8 | 1.43 | 0.405 | 1.77 | 1.7 |
    | G1 | 1.13 | 0.57 | 2.43 | 1.76 | 0.836 | 2.45 | 3.2 |
    | Talos | 2.28 | 1.12 | 3.69 | 2.37 | 1.63 | 3.57 | 7.54 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 6.29 | 17.4 | 7.77 | 19.1 | 17.5 | 37 |
    | Go2 | 7.76 | 21 | 9.24 | 22.5 | 18.3 | 40.1 |
    | G1 | 14 | 42.3 | 15.6 | 43.7 | 25.9 | 52.4 |
    | Talos | 26.2 | 81.9 | 27.9 | 83.4 | 40.6 | 76.2 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 6.3 | 17.4 | 7.78 | 19.1 | 18.1 | 37.7 |
        | Go2 | 7.77 | 21 | 9.25 | 22.6 | 18.9 | 40.7 |
        | G1 | 14.1 | 42.3 | 15.7 | 43.8 | 26.5 | 53.1 |
        | Talos | 26.2 | 81.9 | 27.9 | 83.4 | 41.1 | 76.8 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 14.5 | 3.41 | 2.49 | 29.5 | 4.05 | 3.19 | 16.7 | 5.41 | 5.61 | 32.8 | 7.13 | 7.19 | 40.5 | 6.38 | 3.88 | 117 | 117 | 18.4 | 18.2 |
    | Go2 | 17.2 | 3.69 | 2.8 | 35.3 | 4.93 | 3.85 | 19.9 | 6.48 | 6.81 | 39.8 | 7.82 | 9.79 | 51.7 | 7.03 | 4.97 | 130 | 159 | 22.3 | 21.6 |
    | G1 | 36 | 6.33 | 5.63 | 72.7 | 10.4 | 7.86 | 39 | 9.82 | 11.7 | 79.8 | 14.6 | 15.2 | 107 | 14.8 | 10.7 | 210 | 348 | 53.6 | 45.4 |
    | Talos | 73.3 | 11.9 | 11 | 142 | 20.8 | 15.2 | 77.2 | 16.9 | 18.3 | 151 | 26.2 | 24.8 | 209 | 29.3 | 21.3 | 350 | 847 | 128 | 110 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 6.43 | 17.9 | 8.12 | 19.5 | 17.3 | 33.6 |
    | Go2 | 7.94 | 21.5 | 9.63 | 23.1 | 22 | 40.9 |
    | G1 | 15.5 | 44 | 17.1 | 45.4 | 32 | 75.7 |
    | Talos | 27.8 | 84.2 | 29.5 | 85.6 | 57.7 | 152 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 6.45 | 17.9 | 8.13 | 19.6 | 18 | 34.3 |
        | Go2 | 7.96 | 21.5 | 9.65 | 23.1 | 22.7 | 41.5 |
        | G1 | 15.5 | 44 | 17.1 | 45.4 | 32.8 | 76.4 |
        | Talos | 27.9 | 84.3 | 29.6 | 85.6 | 58.5 | 153 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 463 | 101 | 73.6 | 944 | 128 | 102 | 485 | 119 | 96.6 | 1,360 | 317 | 300 | 1,296 | 174 | 124 | 3,850 | 4,819 | 1,174 | 900 |
    | Go2 | 570 | 108 | 81.9 | 1,150 | 152 | 123 | 587 | 141 | 119 | 1,620 | 400 | 388 | 1,659 | 221 | 159 | 4,345 | 7,200 | 2,538 | 2,319 |
    | G1 | 1,155 | 194 | 163 | 2,330 | 319 | 245 | 1,208 | 254 | 219 | 3,218 | 772 | 742 | 3,477 | 462 | 333 | 6,974 | 17,635 | 7,486 | 7,393 |
    | Talos | 2,370 | 378 | 334 | 4,682 | 613 | 483 | 2,469 | 483 | 437 | 5,925 | 1,444 | 1,385 | 6,699 | 893 | 663 | 11,580 | - | 18,845 | 19,887 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 11.1 | 52.4 | 13 | 54.4 | 62.9 | 356 |
    | Go2 | 14.8 | 61.4 | 17.3 | 63.8 | 83.1 | 439 |
    | G1 | 56.4 | 129 | 59.1 | 132 | 200 | 1,195 |
    | Talos | 169 | 246 | 176 | 253 | 429 | 2,662 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 11.2 | 52.6 | 13.1 | 54.6 | 64 | 357 |
        | Go2 | 14.9 | 61.7 | 17.4 | 64.1 | 84.1 | 441 |
        | G1 | 56.6 | 129 | 59.4 | 133 | 201 | 1,197 |
        | Talos | 170 | 247 | 177 | 254 | 428 | 2,666 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.45 | - | - | 0.228 | - | - | 1.66 | - | - | 1.35 | - | - | 0.315 | - | - | 1.7 | 1.39 | - | - | 6.29 | 17.4 | 7.77 | 19.1 | 17.5 | 37 |
        | 16 | 1.8 | 0.815 | 0.796 | 3.63 | 1.02 | 1.03 | 3.29 | 2.17 | 2.13 | 5.39 | 2.65 | 3.78 | 5.08 | 1.38 | 1.97 | 15.4 | 14.1 | 4.28 | 3.11 | 6.29 | 17.7 | 8 | 19.3 | 16.1 | 24.4 |
        | 64 | 7.11 | 1.78 | 1.29 | 14.8 | 2.01 | 1.95 | 9.04 | 3.47 | 3.74 | 17.3 | 4.19 | 4.62 | 20.3 | 2.85 | 1.94 | 59.5 | 56.6 | 10.3 | 10.7 | 6.41 | 17.9 | 8.03 | 19.4 | 17 | 28.4 |
        | 128 | 14.5 | 3.41 | 2.49 | 29.5 | 4.05 | 3.19 | 16.7 | 5.41 | 5.61 | 32.8 | 7.13 | 7.19 | 40.5 | 6.38 | 3.88 | 117 | 117 | 18.4 | 18.2 | 6.43 | 17.9 | 8.12 | 19.5 | 17.3 | 33.6 |
        | 200 | 21.9 | 5.2 | 4.17 | 45.7 | 6.9 | 6.3 | 25.3 | 7.35 | 8.59 | 50.7 | 10.4 | 11.3 | 63.5 | 9.45 | 7.14 | 182 | 186 | 32.5 | 28.7 | 6.48 | 18 | 8.16 | 19.6 | 19.9 | 41.4 |
        | 512 | 58 | 12.8 | 9.63 | 118 | 16.4 | 12.8 | 61.7 | 16.6 | 16.8 | 130 | 22.8 | 22.9 | 161 | 22.3 | 15.6 | 471 | 489 | 78.2 | 57.5 | 6.53 | 18.1 | 8.16 | 19.7 | 23.4 | 62.7 |
        | 1,024 | 120 | 25.4 | 18.7 | 239 | 32.4 | 25.6 | 121 | 30.5 | 27.8 | 274 | 47 | 41.8 | 324 | 43.8 | 31.3 | 943 | 998 | 133 | 130 | 6.6 | 18.3 | 8.24 | 19.9 | 26.1 | 106 |
        | 2,000 | 228 | 48.9 | 36.1 | 464 | 63.4 | 50.3 | 237 | 58.5 | 48 | 595 | 118 | 108 | 630 | 85.1 | 60.9 | 1,834 | 1,938 | 268 | 220 | 6.78 | 42.6 | 8.41 | 38.5 | 35.4 | 184 |
        | 4,096 | 463 | 101 | 73.6 | 944 | 128 | 102 | 485 | 119 | 96.6 | 1,360 | 317 | 300 | 1,296 | 174 | 124 | 3,850 | 4,819 | 1,174 | 900 | 11.1 | 52.4 | 13 | 54.4 | 62.9 | 356 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.56 | - | - | 0.272 | - | - | 1.8 | - | - | 1.43 | - | - | 0.405 | - | - | 1.77 | 1.7 | - | - | 7.76 | 21 | 9.24 | 22.5 | 18.3 | 40.1 |
        | 16 | 2.23 | 0.884 | 0.897 | 4.34 | 1.27 | 1.93 | 3.64 | 2.36 | 2.34 | 6.13 | 2.89 | 3.59 | 6.47 | 1.81 | 1.77 | 17.1 | 18.6 | 5.43 | 3.7 | 7.78 | 21.2 | 9.44 | 22.8 | 18 | 27.6 |
        | 64 | 8.63 | 1.9 | 1.4 | 17.7 | 2.46 | 1.93 | 10.6 | 3.82 | 4.03 | 20.2 | 4.71 | 4.86 | 25.9 | 3.55 | 2.49 | 65.2 | 77.5 | 13.3 | 12.9 | 7.95 | 21.4 | 9.57 | 23 | 19.2 | 32.3 |
        | 128 | 17.2 | 3.69 | 2.8 | 35.3 | 4.93 | 3.85 | 19.9 | 6.48 | 6.81 | 39.8 | 7.82 | 9.79 | 51.7 | 7.03 | 4.97 | 130 | 159 | 22.3 | 21.6 | 7.94 | 21.5 | 9.63 | 23.1 | 22 | 40.9 |
        | 200 | 27.4 | 5.46 | 4.8 | 55.5 | 8.33 | 7.55 | 30.1 | 8.58 | 9.85 | 62 | 12 | 13.6 | 80.7 | 12.2 | 9.12 | 204 | 252 | 38.2 | 34.4 | 8.03 | 21.5 | 9.7 | 23.2 | 21.7 | 44.5 |
        | 512 | 70.5 | 13.9 | 11.4 | 141 | 19.7 | 15.3 | 73.5 | 19.3 | 19.3 | 158 | 27.8 | 25.4 | 208 | 28 | 20 | 523 | 664 | 106 | 75.5 | 8.09 | 21.7 | 9.66 | 23.3 | 27.4 | 76.3 |
        | 1,024 | 141 | 26.7 | 21.8 | 284 | 38.8 | 30.8 | 146 | 36.7 | 32.8 | 336 | 56.2 | 52.9 | 415 | 56 | 39.8 | 1,044 | 1,390 | 180 | 173 | 8.14 | 22.1 | 9.77 | 23.7 | 31 | 127 |
        | 2,000 | 275 | 53.6 | 40.4 | 551 | 75.2 | 60.7 | 288 | 68.8 | 58.1 | 734 | 160 | 150 | 806 | 109 | 78.4 | 2,026 | 2,759 | 569 | 431 | 8.69 | 50 | 10.4 | 45.2 | 44 | 225 |
        | 4,096 | 570 | 108 | 81.9 | 1,150 | 152 | 123 | 587 | 141 | 119 | 1,620 | 400 | 388 | 1,659 | 221 | 159 | 4,345 | 7,200 | 2,538 | 2,319 | 14.8 | 61.4 | 17.3 | 63.8 | 83.1 | 439 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.13 | - | - | 0.57 | - | - | 2.43 | - | - | 1.76 | - | - | 0.836 | - | - | 2.45 | 3.2 | - | - | 14 | 42.3 | 15.6 | 43.7 | 25.9 | 52.4 |
        | 16 | 4.47 | 1.52 | 1.52 | 9.2 | 2.65 | 2.58 | 6.06 | 3.18 | 3.09 | 11 | 4.42 | 6.66 | 13.5 | 3.75 | 3.57 | 27 | 39.9 | 9.47 | 7.19 | 14.8 | 43.3 | 16.5 | 44.9 | 27.3 | 54.7 |
        | 64 | 17.8 | 3.25 | 2.78 | 36.3 | 5.25 | 3.94 | 20.3 | 5.59 | 6.05 | 39.8 | 7.87 | 9.41 | 54.5 | 7.55 | 5.28 | 105 | 170 | 27.4 | 25.2 | 15.4 | 43.9 | 16.9 | 45.2 | 30.8 | 66.3 |
        | 128 | 36 | 6.33 | 5.63 | 72.7 | 10.4 | 7.86 | 39 | 9.82 | 11.7 | 79.8 | 14.6 | 15.2 | 107 | 14.8 | 10.7 | 210 | 348 | 53.6 | 45.4 | 15.5 | 44 | 17.1 | 45.4 | 32 | 75.7 |
        | 200 | 56.2 | 10.4 | 9.38 | 116 | 17.6 | 14 | 60 | 15 | 15.8 | 123 | 23.1 | 22.2 | 169 | 25.1 | 20.4 | 330 | 539 | 83.8 | 73 | 15.7 | 44.4 | 17.4 | 45.9 | 33.4 | 90.7 |
        | 512 | 144 | 25.2 | 21.3 | 291 | 41.4 | 31.1 | 150 | 33.5 | 32 | 326 | 54.6 | 47.1 | 430 | 58.8 | 41.9 | 834 | 1,517 | 190 | 181 | 16.2 | 45.4 | 17.8 | 46.6 | 42.6 | 174 |
        | 1,024 | 291 | 49.2 | 43.3 | 584 | 81.7 | 62.7 | 300 | 63.4 | 58 | 716 | 138 | 127 | 864 | 117 | 84 | 1,669 | 3,288 | 523 | 474 | 17.2 | 103 | 18.7 | 80.1 | 58.4 | 318 |
        | 2,000 | 569 | 94.9 | 82.6 | 1,139 | 157 | 121 | 590 | 127 | 112 | 1,527 | 343 | 324 | 1,684 | 226 | 165 | 3,322 | 7,137 | 2,457 | 2,315 | 28.9 | 105 | 31.4 | 92.4 | 98.1 | 594 |
        | 4,096 | 1,155 | 194 | 163 | 2,330 | 319 | 245 | 1,208 | 254 | 219 | 3,218 | 772 | 742 | 3,477 | 462 | 333 | 6,974 | 17,635 | 7,486 | 7,393 | 56.4 | 129 | 59.1 | 132 | 200 | 1,195 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.28 | - | - | 1.12 | - | - | 3.69 | - | - | 2.37 | - | - | 1.63 | - | - | 3.57 | 7.54 | - | - | 26.2 | 81.9 | 27.9 | 83.4 | 40.6 | 76.2 |
        | 16 | 9.1 | 2.8 | 2.86 | 17.9 | 5.11 | 4.8 | 11.4 | 4.66 | 4.59 | 19.7 | 7.28 | 9.2 | 26.2 | 7.23 | 6.91 | 44.7 | 100 | 19.9 | 19.5 | 26.8 | 82.6 | 28.6 | 84.3 | 49.9 | 99.5 |
        | 64 | 37 | 6.08 | 5.65 | 71.6 | 10.3 | 7.65 | 39.3 | 9.17 | 11.7 | 76 | 13.3 | 15 | 105 | 14.7 | 10.6 | 176 | 419 | 66.9 | 61 | 27.7 | 83.9 | 29.3 | 84.9 | 54.2 | 121 |
        | 128 | 73.3 | 11.9 | 11 | 142 | 20.8 | 15.2 | 77.2 | 16.9 | 18.3 | 151 | 26.2 | 24.8 | 209 | 29.3 | 21.3 | 350 | 847 | 128 | 110 | 27.8 | 84.2 | 29.5 | 85.6 | 57.7 | 152 |
        | 200 | 113 | 19.2 | 18.8 | 224 | 33.1 | 26.9 | 123 | 25.7 | 26.9 | 235 | 42.1 | 38.4 | 329 | 49.3 | 37.8 | 548 | 1,311 | 197 | 180 | 28.4 | 85.4 | 29.8 | 86.3 | 60.8 | 185 |
        | 512 | 286 | 45.7 | 42.8 | 568 | 80.4 | 60.1 | 298 | 60.2 | 58.3 | 654 | 120 | 109 | 837 | 117 | 87.9 | 1,403 | 4,009 | 856 | 835 | 29.7 | 195 | 31.5 | 149 | 83.3 | 381 |
        | 1,024 | 573 | 92.9 | 84.5 | 1,131 | 157 | 119 | 609 | 125 | 113 | 1,412 | 313 | 292 | 1,673 | 228 | 168 | 2,827 | 9,407 | 3,236 | 3,170 | 50 | 198 | 52 | 154 | 134 | 704 |
        | 2,000 | 1,142 | 176 | 160 | 2,221 | 302 | 236 | 1,201 | 232 | 214 | 2,849 | 671 | 646 | 3,281 | 438 | 330 | 5,554 | 19,063 | 8,463 | 8,084 | 78.8 | 199 | 81.7 | 174 | 236 | 1,321 |
        | 4,096 | 2,370 | 378 | 334 | 4,682 | 613 | 483 | 2,469 | 483 | 437 | 5,925 | 1,444 | 1,385 | 6,699 | 893 | 663 | 11,580 | - | 18,845 | 19,887 | 169 | 246 | 176 | 253 | 429 | 2,662 |

<!-- bench:end problem-sim_dr -->

## Trajectory optimization on forward dynamics (`trajopt_fd`)

<!-- bench:begin problem-trajopt_fd -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.00738 | 0.00424 | 0.0106 | 0.00697 | 0.00476 | 0.00996 | 0.105 | 47.7 |
    | Go2 | 0.0141 | 0.00782 | 0.0178 | 0.0111 | 0.0089 | 0.0157 | 0.255 | 57.3 |
    | G1 | 0.0305 | 0.0149 | 0.0346 | 0.0188 | 0.0184 | 0.0293 | 0.749 | 88.9 |
    | Talos | 0.079 | 0.0357 | 0.0814 | 0.0405 | 0.0449 | 0.0726 | 4.62 | 161 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.17 | 0.453 | 0.189 | 0.471 | 0.0491 | 0.113 | 0.075 | 0.139 | 0.217 | 0.375 | 73.8 | 75.9 |
    | Go2 | 0.358 | 0.902 | 0.378 | 0.922 | 0.0839 | 0.215 | 0.106 | 0.21 | 0.32 | 0.597 | 86 | 88.7 |
    | G1 | 0.831 | 2 | 0.853 | 2.02 | 0.176 | 0.437 | 0.191 | 0.393 | 0.387 | 0.838 | 130 | 134 |
    | Talos | 2.65 | 5.7 | 2.7 | 5.73 | 0.407 | 0.965 | 0.355 | 0.863 | 0.619 | 1.31 | 220 | 224 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.184 | 0.467 | 0.212 | 0.494 | 0.0626 | 0.127 | 0.111 | 0.178 | 0.944 | 1.09 | 73.8 | 75.8 |
        | Go2 | 0.376 | 0.914 | 0.4 | 0.944 | 0.102 | 0.234 | 0.145 | 0.254 | 1.07 | 1.36 | 86.2 | 88.8 |
        | G1 | 0.843 | 2.02 | 0.877 | 2.05 | 0.193 | 0.458 | 0.23 | 0.436 | 1.11 | 1.59 | 130 | 134 |
        | Talos | 2.67 | 5.72 | 2.72 | 5.76 | 0.401 | 0.996 | 0.397 | 0.916 | 1.41 | 2 | 220 | 224 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.238 | 0.0447 | 0.0341 | 0.534 | 0.0759 | 0.0617 | 0.249 | 0.0582 | 0.0534 | 0.551 | 0.0895 | 0.0757 | 0.618 | 0.0838 | 0.0651 | 1.09 | 6.3 | 1.39 | 1.28 | 315 | 283 | 374 |
    | Go2 | 0.474 | 0.0765 | 0.0654 | 1.01 | 0.146 | 0.117 | 0.496 | 0.116 | 0.113 | 1.04 | 0.179 | 0.16 | 1.16 | 0.154 | 0.123 | 1.8 | 42.6 | 21.8 | 21.8 | 936 | 683 | 900 |
    | G1 | 1.03 | 0.159 | 0.142 | 1.93 | 0.264 | 0.229 | 1.08 | 0.232 | 0.23 | 2 | 0.342 | 0.308 | 2.36 | 0.324 | 0.263 | 3.52 | 171 | 110 | 127 | 2,300 | 1,715 | 2,231 |
    | Talos | 2.68 | 0.412 | 0.649 | 4.58 | 0.647 | 0.575 | 2.79 | 0.648 | 0.984 | 4.75 | 0.882 | 0.822 | 5.73 | 0.809 | 0.672 | 9.09 | 843 | 511 | 682 | 6,602 | 5,129 | 6,454 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.386 | 0.826 | 0.337 | 0.612 | 0.053 | 0.127 | 0.0822 | 0.155 | 0.32 | 0.876 | 111 | 114 |
    | Go2 | 0.744 | 1.67 | 0.623 | 1.22 | 0.0985 | 0.287 | 0.124 | 0.286 | 0.825 | 3.1 | 209 | 216 |
    | G1 | 1.89 | 3.86 | 1.55 | 3.05 | 0.295 | 0.678 | 0.314 | 0.655 | 1.61 | 6.45 | 377 | 390 |
    | Talos | 5.93 | 10.9 | 5.32 | 9.57 | 0.811 | 2.03 | 0.828 | 2.11 | 4.48 | 19 | 1,197 | 1,220 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.427 | 0.896 | 0.391 | 0.695 | 0.101 | 0.201 | 0.151 | 0.254 | 1.09 | 1.68 | 111 | 114 |
        | Go2 | 0.851 | 1.86 | 0.767 | 1.47 | 0.214 | 0.484 | 0.278 | 0.555 | 1.6 | 4.12 | 209 | 216 |
        | G1 | 2.1 | 4.28 | 1.86 | 3.67 | 0.539 | 1.13 | 0.647 | 1.22 | 2.73 | 8.11 | 378 | 391 |
        | Talos | 6.54 | 12.1 | 6.15 | 11 | 1.46 | 3.28 | 1.58 | 3.47 | 6.48 | 22.1 | 1,197 | 1,221 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 7.73 | 1.31 | 1.04 | 17.1 | 2.35 | 1.95 | 7.83 | 1.5 | 1.24 | 17.4 | 2.67 | 2.16 | 19.9 | 2.65 | 2.03 | 34.9 | 438 | 235 | 241 | 5,663 | 2,713 | 3,140 |
    | Go2 | 14.8 | 2.41 | 2.38 | 32.6 | 4.53 | 3.8 | 16 | 3.27 | 3.05 | 34.2 | 5.86 | 5.12 | 37.4 | 5.07 | 4.13 | 59 | 2,001 | 1,120 | 1,255 | - | 11,213 | 12,860 |
    | G1 | 32.6 | 5.57 | 5.3 | 63 | 8.82 | 7.66 | 40.4 | 7.65 | 7.88 | 70.7 | 15.3 | 14.2 | 79.1 | 10.9 | 9.21 | 116 | 6,673 | 3,957 | 4,515 | - | - | - |
    | Talos | 84.6 | 14.8 | 13.7 | 151 | 21.4 | 20.2 | 106 | 36.7 | 35.3 | 174 | 43.2 | 41.8 | 191 | 26.6 | 22 | 299 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.973 | 1.84 | 0.991 | 1.85 | 0.569 | 2.72 | 0.699 | 2.84 | 3.58 | 15.3 | 996 | 1,029 |
    | Go2 | 1.79 | 3.58 | 1.81 | 3.59 | 2.05 | 7.12 | 2.16 | 7.05 | 22.7 | 75.8 | 2,212 | 2,294 |
    | G1 | 4.28 | 8.23 | 4.34 | 8.23 | 8.13 | 17.4 | 8.73 | 18.6 | 59.6 | 172 | 5,552 | 5,656 |
    | Talos | 12.6 | 22.2 | 12.7 | 22.2 | 23 | 64 | 24.6 | - | 150 | OOM | - | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.68 | 3.24 | 1.92 | 3.45 | 1.29 | 4.13 | 1.55 | 4.4 | 5.55 | 18.7 | 997 | 1,030 |
        | Go2 | 4.41 | 8.81 | 4.73 | 10.6 | 4.69 | 12.4 | 4.98 | 12.5 | 30.1 | 87.5 | 2,217 | 2,299 |
        | G1 | 10.9 | 21.4 | 12.3 | 23.1 | 14.7 | 30.5 | 15.5 | 32.5 | 72.9 | 195 | 5,560 | 5,668 |
        | Talos | 31.8 | 60.6 | 34.1 | 63.7 | 42 | 102 | 45 | - | 186 | OOM | - | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00738 | - | - | 0.00424 | - | - | 0.0106 | - | - | 0.00697 | - | - | 0.00476 | - | - | 0.00996 | 0.105 | - | - | 47.7 | - | - | 0.17 | 0.453 | 0.189 | 0.471 | 0.0491 | 0.113 | 0.075 | 0.139 | 0.217 | 0.375 | 73.8 | 75.9 |
        | 16 | 0.0289 | 0.0107 | 0.0105 | 0.0664 | 0.0188 | 0.0258 | 0.0353 | 0.0153 | 0.0154 | 0.0711 | 0.0246 | 0.033 | 0.077 | 0.0213 | 0.0295 | 0.138 | 0.779 | 0.292 | 0.276 | 62 | 106 | 125 | 0.228 | 0.497 | 0.251 | 0.515 | 0.0494 | 0.113 | 0.078 | 0.141 | 0.262 | 0.378 | 74.2 | 76.3 |
        | 64 | 0.117 | 0.0221 | 0.0171 | 0.266 | 0.0377 | 0.0309 | 0.126 | 0.0331 | 0.0309 | 0.276 | 0.0481 | 0.0418 | 0.307 | 0.0424 | 0.0324 | 0.546 | 3.15 | 0.781 | 0.654 | 181 | 165 | 217 | 0.385 | 0.822 | 0.334 | 0.609 | 0.05 | 0.114 | 0.0792 | 0.142 | 0.29 | 0.668 | 74.4 | 76.6 |
        | 128 | 0.238 | 0.0447 | 0.0341 | 0.534 | 0.0759 | 0.0617 | 0.249 | 0.0582 | 0.0534 | 0.551 | 0.0895 | 0.0757 | 0.618 | 0.0838 | 0.0651 | 1.09 | 6.3 | 1.39 | 1.28 | 315 | 283 | 374 | 0.386 | 0.826 | 0.337 | 0.612 | 0.053 | 0.127 | 0.0822 | 0.155 | 0.32 | 0.876 | 111 | 114 |
        | 200 | 0.377 | 0.0679 | 0.0586 | 0.861 | 0.127 | 0.121 | 0.395 | 0.0835 | 0.0802 | 0.856 | 0.146 | 0.134 | 0.96 | 0.146 | 0.126 | 1.7 | 10.3 | 2.67 | 2.52 | 522 | 473 | 624 | 0.391 | 0.836 | 0.346 | 0.629 | 0.057 | 0.149 | 0.0867 | 0.176 | 0.369 | 1.24 | 111 | 114 |
        | 512 | 0.977 | 0.16 | 0.132 | 2.14 | 0.297 | 0.245 | 0.984 | 0.196 | 0.172 | 2.18 | 0.348 | 0.286 | 2.57 | 0.346 | 0.258 | 4.38 | 36.3 | 12.4 | 11.5 | 1,148 | 970 | 1,289 | 0.403 | 0.88 | 0.35 | 0.658 | 0.104 | 0.386 | 0.145 | 0.415 | 0.62 | 2.37 | 296 | 305 |
        | 1,024 | 1.94 | 0.308 | 0.264 | 4.29 | 0.592 | 0.493 | 1.95 | 0.374 | 0.318 | 4.36 | 0.68 | 0.548 | 4.92 | 0.681 | 0.512 | 8.68 | 90 | 40.1 | 40.2 | 1,721 | 1,186 | 1,589 | 0.443 | 1.02 | 0.382 | 0.825 | 0.169 | 0.751 | 0.221 | 0.779 | 1 | 4.21 | 518 | 532 |
        | 2,000 | 3.79 | 0.616 | 0.517 | 8.35 | 1.15 | 0.961 | 3.84 | 0.721 | 0.603 | 8.54 | 1.29 | 1.07 | 9.64 | 1.3 | 0.997 | 17 | 196 | 98.3 | 103 | 2,894 | 1,648 | 2,155 | 0.606 | 1.31 | 0.594 | 1.11 | 0.29 | 1.33 | 0.368 | 1.4 | 1.8 | 7.87 | 1,001 | 1,031 |
        | 4,096 | 7.73 | 1.31 | 1.04 | 17.1 | 2.35 | 1.95 | 7.83 | 1.5 | 1.24 | 17.4 | 2.67 | 2.16 | 19.9 | 2.65 | 2.03 | 34.9 | 438 | 235 | 241 | 5,663 | 2,713 | 3,140 | 0.973 | 1.84 | 0.991 | 1.85 | 0.569 | 2.72 | 0.699 | 2.84 | 3.58 | 15.3 | 996 | 1,029 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0141 | - | - | 0.00782 | - | - | 0.0178 | - | - | 0.0111 | - | - | 0.0089 | - | - | 0.0157 | 0.255 | - | - | 57.3 | - | - | 0.358 | 0.902 | 0.378 | 0.922 | 0.0839 | 0.215 | 0.106 | 0.21 | 0.32 | 0.597 | 86 | 88.7 |
        | 16 | 0.0585 | 0.0195 | 0.0184 | 0.125 | 0.0361 | 0.0443 | 0.0658 | 0.0277 | 0.0297 | 0.131 | 0.0435 | 0.0529 | 0.143 | 0.0398 | 0.048 | 0.227 | 3.89 | 1.24 | 1.26 | 147 | 121 | 158 | 0.481 | 0.989 | 0.503 | 1.01 | 0.084 | 0.216 | 0.108 | 0.213 | 0.385 | 0.869 | 87 | 89.7 |
        | 64 | 0.236 | 0.0398 | 0.0331 | 0.508 | 0.0713 | 0.0592 | 0.25 | 0.0682 | 0.0694 | 0.52 | 0.095 | 0.0898 | 0.572 | 0.079 | 0.0616 | 0.911 | 19.4 | 8.51 | 8.83 | 493 | 372 | 490 | 0.751 | 1.65 | 0.616 | 1.22 | 0.0849 | 0.226 | 0.11 | 0.229 | 0.574 | 1.69 | 122 | 126 |
        | 128 | 0.474 | 0.0765 | 0.0654 | 1.01 | 0.146 | 0.117 | 0.496 | 0.116 | 0.113 | 1.04 | 0.179 | 0.16 | 1.16 | 0.154 | 0.123 | 1.8 | 42.6 | 21.8 | 21.8 | 936 | 683 | 900 | 0.744 | 1.67 | 0.623 | 1.22 | 0.0985 | 0.287 | 0.124 | 0.286 | 0.825 | 3.1 | 209 | 216 |
        | 200 | 0.738 | 0.121 | 0.123 | 1.57 | 0.24 | 0.215 | 0.776 | 0.171 | 0.167 | 1.62 | 0.288 | 0.273 | 1.81 | 0.267 | 0.235 | 2.83 | 70.6 | 38 | 41.6 | 1,571 | 1,208 | 1,593 | 0.809 | 1.7 | 0.693 | 1.34 | 0.139 | 0.402 | 0.164 | 0.441 | 1.03 | 4.17 | 245 | 253 |
        | 512 | 1.9 | 0.301 | 0.259 | 4.06 | 0.56 | 0.468 | 1.98 | 0.395 | 0.369 | 4.14 | 0.671 | 0.597 | 4.61 | 0.626 | 0.503 | 7.23 | 215 | 126 | 142 | 3,657 | 2,669 | 3,482 | 0.811 | 1.81 | 0.676 | 1.37 | 0.291 | 1 | 0.33 | 0.977 | 2.38 | 10.2 | 575 | 595 |
        | 1,024 | 3.78 | 0.604 | 0.517 | 8.18 | 1.11 | 0.942 | 3.96 | 0.824 | 0.711 | 8.28 | 1.33 | 1.17 | 9.06 | 1.24 | 0.98 | 14.5 | 471 | 265 | 302 | 6,184 | 3,589 | 4,606 | 0.921 | 2 | 0.783 | 1.59 | 0.561 | 1.96 | 0.604 | 1.9 | 5.48 | 19.7 | 1,101 | 1,136 |
        | 2,000 | 7.6 | 1.18 | 1.03 | 15.8 | 2.16 | 1.84 | 7.86 | 1.69 | 1.51 | 16.4 | 2.63 | 2.3 | 18 | 2.42 | 1.97 | 28.7 | 937 | 530 | 606 | 11,333 | 5,663 | 6,899 | 1.19 | 2.61 | 1.1 | 2.16 | 1.04 | 3.51 | 1.1 | 3.48 | 11.2 | 37.6 | 2,208 | 2,291 |
        | 4,096 | 14.8 | 2.41 | 2.38 | 32.6 | 4.53 | 3.8 | 16 | 3.27 | 3.05 | 34.2 | 5.86 | 5.12 | 37.4 | 5.07 | 4.13 | 59 | 2,001 | 1,120 | 1,255 | - | 11,213 | 12,860 | 1.79 | 3.58 | 1.81 | 3.59 | 2.05 | 7.12 | 2.16 | 7.05 | 22.7 | 75.8 | 2,212 | 2,294 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0305 | - | - | 0.0149 | - | - | 0.0346 | - | - | 0.0188 | - | - | 0.0184 | - | - | 0.0293 | 0.749 | - | - | 88.9 | - | - | 0.831 | 2 | 0.853 | 2.02 | 0.176 | 0.437 | 0.191 | 0.393 | 0.387 | 0.838 | 130 | 134 |
        | 16 | 0.129 | 0.0404 | 0.037 | 0.24 | 0.0679 | 0.0753 | 0.138 | 0.053 | 0.0529 | 0.254 | 0.0804 | 0.0914 | 0.296 | 0.0806 | 0.0882 | 0.441 | 16.7 | 7.46 | 7.65 | 292 | 222 | 286 | 1.12 | 2.37 | 1.14 | 2.39 | 0.177 | 0.431 | 0.193 | 0.402 | 0.677 | 1.56 | 131 | 135 |
        | 64 | 0.511 | 0.0812 | 0.0714 | 0.959 | 0.134 | 0.114 | 0.544 | 0.13 | 0.133 | 1.01 | 0.18 | 0.166 | 1.18 | 0.161 | 0.132 | 1.77 | 77.1 | 51.8 | 44.7 | 1,168 | 884 | 1,140 | 1.83 | 3.8 | 1.5 | 2.98 | 0.229 | 0.473 | 0.245 | 0.446 | 1.12 | 3.35 | 189 | 195 |
        | 128 | 1.03 | 0.159 | 0.142 | 1.93 | 0.264 | 0.229 | 1.08 | 0.232 | 0.23 | 2 | 0.342 | 0.308 | 2.36 | 0.324 | 0.263 | 3.52 | 171 | 110 | 127 | 2,300 | 1,715 | 2,231 | 1.89 | 3.86 | 1.55 | 3.05 | 0.295 | 0.678 | 0.314 | 0.655 | 1.61 | 6.45 | 377 | 390 |
        | 200 | 1.61 | 0.25 | 0.242 | 2.99 | 0.452 | 0.451 | 1.68 | 0.362 | 0.352 | 3.13 | 0.562 | 0.55 | 3.68 | 0.544 | 0.52 | 5.53 | 285 | 173 | 211 | 3,865 | 3,033 | 3,959 | 1.96 | 3.91 | 1.76 | 3.29 | 0.492 | 1.13 | 0.556 | 1.17 | 2.38 | 9.55 | 568 | 587 |
        | 512 | 4.11 | 0.617 | 0.582 | 7.71 | 1.07 | 0.914 | 4.31 | 0.911 | 0.864 | 8.03 | 1.38 | 1.25 | 9.48 | 1.31 | 1.07 | 14.1 | 801 | 470 | 546 | 8,910 | 6,916 | 8,599 | 2.1 | 4.19 | 1.74 | 3.47 | 1.07 | 2.42 | 1.15 | 2.45 | 7.12 | 23.3 | 1,458 | 1,505 |
        | 1,024 | 8.29 | 1.27 | 1.33 | 15.5 | 2.13 | 1.86 | 8.94 | 2.07 | 2.24 | 16.5 | 2.87 | 2.66 | 19.4 | 2.65 | 2.21 | 28.7 | 1,646 | 957 | 1,118 | 14,990 | 9,019 | 11,424 | 2.38 | 5 | 2.02 | 4.36 | 2.11 | 4.64 | 2.26 | 4.81 | 15.3 | 42.9 | 2,789 | 2,890 |
        | 2,000 | 15.8 | 2.83 | 2.6 | 30.6 | 4.31 | 3.78 | 17.2 | 3.78 | 3.87 | 35.8 | 9.04 | 8.6 | 38 | 5.3 | 4.54 | 56.3 | 3,238 | 1,898 | 2,188 | - | 14,357 | - | 3.14 | 6.38 | 2.98 | 5.52 | 3.95 | 8.52 | 4.28 | 9.02 | 29.7 | 86.4 | 5,537 | 5,734 |
        | 4,096 | 32.6 | 5.57 | 5.3 | 63 | 8.82 | 7.66 | 40.4 | 7.65 | 7.88 | 70.7 | 15.3 | 14.2 | 79.1 | 10.9 | 9.21 | 116 | 6,673 | 3,957 | 4,515 | - | - | - | 4.28 | 8.23 | 4.34 | 8.23 | 8.13 | 17.4 | 8.73 | 18.6 | 59.6 | 172 | 5,552 | 5,656 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.079 | - | - | 0.0357 | - | - | 0.0814 | - | - | 0.0405 | - | - | 0.0449 | - | - | 0.0726 | 4.62 | - | - | 161 | - | - | 2.65 | 5.7 | 2.7 | 5.73 | 0.407 | 0.965 | 0.355 | 0.863 | 0.619 | 1.31 | 220 | 224 |
        | 16 | 0.333 | 0.0908 | 0.0916 | 0.576 | 0.162 | 0.166 | 0.355 | 0.133 | 0.13 | 0.599 | 0.188 | 0.298 | 0.724 | 0.195 | 0.202 | 1.14 | 83.1 | 61.3 | 50.5 | 904 | 737 | 928 | 3.96 | 7.9 | 4.02 | 7.92 | 0.424 | 0.995 | 0.417 | 0.9 | 1.19 | 3.56 | 222 | 227 |
        | 64 | 1.34 | 0.208 | 0.243 | 2.3 | 0.324 | 0.29 | 1.4 | 0.311 | 0.301 | 2.38 | 0.459 | 0.394 | 2.88 | 0.394 | 0.332 | 4.53 | 399 | 262 | 312 | 3,368 | 2,644 | 3,347 | 5.79 | 10.7 | 5.14 | 9.2 | 0.558 | 1.14 | 0.563 | 1.06 | 2.39 | 9.94 | 647 | 661 |
        | 128 | 2.68 | 0.412 | 0.649 | 4.58 | 0.647 | 0.575 | 2.79 | 0.648 | 0.984 | 4.75 | 0.882 | 0.822 | 5.73 | 0.809 | 0.672 | 9.09 | 843 | 511 | 682 | 6,602 | 5,129 | 6,454 | 5.93 | 10.9 | 5.32 | 9.57 | 0.811 | 2.03 | 0.828 | 2.11 | 4.48 | 19 | 1,197 | 1,220 |
        | 200 | 4.17 | 0.671 | 1.05 | 7.21 | 1.08 | 1.14 | 4.41 | 1 | 1.76 | 7.42 | 1.4 | 1.4 | 8.94 | 1.38 | 1.28 | 14.2 | 1,315 | 812 | 1,003 | 11,232 | 9,385 | 11,818 | 6.14 | 11.3 | 5.82 | 10.1 | 1.3 | 3.19 | 1.44 | 4.02 | 7.04 | 29.1 | 1,629 | 1,671 |
        | 512 | 10.4 | 2 | 1.99 | 18.5 | 2.73 | 2.6 | 11.2 | 2.87 | 2.72 | 19.9 | 3.94 | 3.78 | 23.9 | 3.45 | 2.89 | 37 | 3,593 | 2,134 | 2,497 | - | 20,247 | - | 7.2 | 13.3 | 6.56 | 12.2 | 2.97 | 8.04 | 3.24 | 8.27 | 18.2 | 78.4 | 4,130 | 4,240 |
        | 1,024 | 21 | 3.89 | 4.01 | 37.8 | 5.54 | 5.15 | 22.5 | 5.39 | 5.54 | 44.2 | 11.6 | 11.8 | 47.9 | 6.84 | 5.69 | 74.1 | - | 4,314 | 5,001 | - | - | - | 8.16 | 15.7 | 7.51 | 14.7 | 5.88 | 16.1 | 6.34 | 16.4 | 38.4 | 154 | 8,150 | 8,354 |
        | 2,000 | 41.2 | 7.24 | 6.58 | 73.3 | 10.5 | 9.96 | 51.9 | 18.1 | 17.6 | 85 | 21.3 | 20.4 | 93.1 | 13.1 | 10.9 | 145 | - | - | - | - | - | - | 10 | 18.1 | 9.72 | 17.1 | 11.4 | 31.2 | 12.2 | 32.7 | 73.1 | 299 | 16,526 | 16,815 |
        | 4,096 | 84.6 | 14.8 | 13.7 | 151 | 21.4 | 20.2 | 106 | 36.7 | 35.3 | 174 | 43.2 | 41.8 | 191 | 26.6 | 22 | 299 | - | - | - | - | - | - | 12.6 | 22.2 | 12.7 | 22.2 | 23 | 64 | 24.6 | - | 150 | OOM | - | - |

<!-- bench:end problem-trajopt_fd -->

## Trajectory optimization on inverse dynamics (`trajopt_id`)

<!-- bench:begin problem-trajopt_id -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.00532 | 0.00319 | 0.0101 | 0.00734 | 0.00325 | 0.00808 | 0.0929 | 32 |
    | Go2 | 0.00996 | 0.00528 | 0.0161 | 0.0101 | 0.0053 | 0.0109 | 0.209 | 32.1 |
    | G1 | 0.0196 | 0.00969 | 0.0282 | 0.0153 | 0.01 | 0.0168 | 0.588 | 44.3 |
    | Talos | 0.0441 | 0.0192 | 0.0579 | 0.027 | 0.0194 | 0.0287 | 3.99 | 75.8 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.103 | 0.293 | 0.155 | 0.364 | 0.0304 | 0.0591 | 0.0524 | 0.0817 | 0.186 | 0.269 | 52.4 | 53 |
    | Go2 | 0.167 | 0.491 | 0.222 | 0.579 | 0.0437 | 0.0854 | 0.0662 | 0.108 | 0.279 | 0.64 | 50.9 | 51.6 |
    | G1 | 0.306 | 0.906 | 0.401 | 1.06 | 0.0981 | 0.196 | 0.121 | 0.22 | 0.561 | 0.77 | 70.5 | 71.4 |
    | Talos | 0.617 | 1.78 | 0.805 | 2.11 | 0.199 | 0.485 | 0.224 | 0.513 | 0.817 | 1.1 | 119 | 121 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.117 | 0.306 | 0.194 | 0.401 | 0.0462 | 0.0782 | 0.0876 | 0.12 | 0.906 | 1 | 52.4 | 53.2 |
        | Go2 | 0.183 | 0.504 | 0.262 | 0.618 | 0.062 | 0.104 | 0.105 | 0.148 | 1.02 | 1.31 | 50.9 | 51.6 |
        | G1 | 0.323 | 0.923 | 0.442 | 1.11 | 0.121 | 0.221 | 0.163 | 0.264 | 1.16 | 1.48 | 70.5 | 71.7 |
        | Talos | 0.633 | 1.81 | 0.849 | 2.16 | 0.226 | 0.522 | 0.266 | 0.567 | 1.54 | 1.86 | 119 | 121 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.175 | 0.0326 | 0.0248 | 0.415 | 0.0581 | 0.0482 | 0.197 | 0.0551 | 0.0466 | 0.474 | 0.0799 | 0.0705 | 0.424 | 0.0589 | 0.0403 | 0.857 | 4.87 | 1.12 | 1 | 148 | 142 | 175 |
    | Go2 | 0.329 | 0.0561 | 0.0462 | 0.71 | 0.0949 | 0.0804 | 0.372 | 0.101 | 0.0913 | 0.796 | 0.148 | 0.135 | 0.684 | 0.0938 | 0.067 | 1.19 | 33 | 17.8 | 17.7 | 392 | 316 | 402 |
    | G1 | 0.653 | 0.106 | 0.0949 | 1.28 | 0.177 | 0.148 | 0.756 | 0.183 | 0.194 | 1.46 | 0.278 | 0.25 | 1.28 | 0.182 | 0.242 | 1.93 | 138 | 95.3 | 114 | 897 | 702 | 887 |
    | Talos | 1.58 | 0.263 | 0.285 | 2.55 | 0.354 | 0.302 | 1.76 | 0.442 | 0.494 | 2.93 | 0.587 | 0.544 | 2.54 | 0.36 | 0.256 | 3.43 | 690 | 456 | 641 | 2,551 | 1,877 | 2,308 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.228 | 0.553 | 0.24 | 0.45 | 0.0348 | 0.0699 | 0.0591 | 0.0952 | 0.259 | 0.825 | 53.1 | 53.6 |
    | Go2 | 0.371 | 0.925 | 0.367 | 0.731 | 0.0581 | 0.146 | 0.0833 | 0.173 | 0.728 | 1.96 | 97.7 | 99 |
    | G1 | 0.717 | 1.76 | 0.685 | 1.41 | 0.192 | 0.386 | 0.222 | 0.416 | 1.18 | 4.29 | 133 | 134 |
    | Talos | 1.51 | 3.6 | 1.44 | 2.98 | 0.561 | 1.17 | 0.605 | 1.24 | 3.47 | 12.5 | 396 | 401 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.272 | 0.623 | 0.31 | 0.554 | 0.0816 | 0.147 | 0.126 | 0.197 | 1 | 1.58 | 53.1 | 53.7 |
        | Go2 | 0.48 | 1.11 | 0.529 | 1.01 | 0.181 | 0.347 | 0.237 | 0.442 | 1.48 | 2.98 | 98.1 | 99.4 |
        | G1 | 0.947 | 2.19 | 1.02 | 2.04 | 0.446 | 0.839 | 0.556 | 0.98 | 2.22 | 5.91 | 133 | 135 |
        | Talos | 2.12 | 4.82 | 2.29 | 4.37 | 1.21 | 2.43 | 1.36 | 2.6 | 5.4 | 15.5 | 397 | 403 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.58 | 0.975 | 0.75 | 13.7 | 1.8 | 1.54 | 6.18 | 1.28 | 1.01 | 15 | 2.27 | 1.89 | 13.7 | 1.84 | 1.28 | 27.7 | 339 | 198 | 203 | 2,431 | 1,375 | 1,575 |
    | Go2 | 10.6 | 1.73 | 1.69 | 24 | 3.18 | 2.7 | 12.9 | 3.33 | 3.31 | 26.9 | 4.69 | 4.12 | 22.1 | 3.05 | 2.24 | 39 | 1,579 | 952 | 1,099 | 10,425 | 5,909 | 6,841 |
    | G1 | 21 | 3.78 | 3.86 | 42.7 | 5.97 | 5.04 | 30 | 6.52 | 6.31 | 53.1 | 13.4 | 12.3 | 41.6 | 6.26 | 4.69 | 64.5 | 5,457 | 3,463 | 4,068 | - | 14,131 | 15,708 |
    | Talos | 48.2 | 9.45 | 11 | 84.7 | 12.7 | 11.1 | 72.3 | 33.2 | 33.3 | 115 | 36.3 | 34.8 | 82.1 | 13.4 | 11.3 | 119 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.617 | 1.37 | 0.673 | 1.49 | 0.412 | 1.53 | 0.473 | 1.63 | 2.56 | 12.5 | 438 | 444 |
    | Go2 | 1.05 | 2.33 | 1.14 | 2.48 | 1.11 | 3.98 | 1.25 | 4.22 | 14.3 | 48.7 | 850 | 867 |
    | G1 | 2.09 | 4.52 | 2.23 | 4.81 | 4.1 | 9.5 | 4.39 | 10.2 | 40.5 | 125 | 1,804 | 1,816 |
    | Talos | 4.35 | 9.31 | 4.65 | 10 | 15.6 | 36.7 | 16.4 | 37.7 | 111 | 404 | 4,695 | 4,751 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.33 | 2.77 | 1.63 | 3.11 | 1.13 | 2.95 | 1.32 | 3.2 | 4.62 | 16 | 440 | 446 |
        | Go2 | 3.67 | 7.55 | 4.09 | 8.07 | 3.75 | 9.23 | 4.07 | 9.67 | 19.9 | 57.4 | 854 | 872 |
        | G1 | 8.69 | 17.7 | 11 | 19.7 | 10.7 | 22.7 | 11.2 | 24.1 | 54.5 | 149 | 1,808 | 1,831 |
        | Talos | 23.6 | 47.7 | 26.1 | 51.3 | 34.8 | 75.2 | 36.8 | OOM | 147 | 474 | 4,714 | 4,787 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00532 | - | - | 0.00319 | - | - | 0.0101 | - | - | 0.00734 | - | - | 0.00325 | - | - | 0.00808 | 0.0929 | - | - | 32 | - | - | 0.103 | 0.293 | 0.155 | 0.364 | 0.0304 | 0.0591 | 0.0524 | 0.0817 | 0.186 | 0.269 | 52.4 | 53 |
        | 16 | 0.0214 | 0.00787 | 0.008 | 0.0516 | 0.0146 | 0.0252 | 0.0282 | 0.0148 | 0.0148 | 0.0632 | 0.0232 | 0.0346 | 0.0526 | 0.0153 | 0.0171 | 0.109 | 0.604 | 0.256 | 0.241 | 38.5 | 40.1 | 49 | 0.154 | 0.317 | 0.197 | 0.389 | 0.0306 | 0.0592 | 0.0544 | 0.0835 | 0.206 | 0.342 | 52.8 | 53.2 |
        | 64 | 0.0853 | 0.0169 | 0.0127 | 0.207 | 0.0305 | 0.0244 | 0.101 | 0.031 | 0.0308 | 0.24 | 0.0435 | 0.0407 | 0.221 | 0.0296 | 0.0204 | 0.433 | 2.5 | 0.661 | 0.563 | 90.2 | 88.2 | 108 | 0.225 | 0.55 | 0.235 | 0.447 | 0.0319 | 0.0605 | 0.056 | 0.0851 | 0.231 | 0.674 | 53.1 | 53.5 |
        | 128 | 0.175 | 0.0326 | 0.0248 | 0.415 | 0.0581 | 0.0482 | 0.197 | 0.0551 | 0.0466 | 0.474 | 0.0799 | 0.0705 | 0.424 | 0.0589 | 0.0403 | 0.857 | 4.87 | 1.12 | 1 | 148 | 142 | 175 | 0.228 | 0.553 | 0.24 | 0.45 | 0.0348 | 0.0699 | 0.0591 | 0.0952 | 0.259 | 0.825 | 53.1 | 53.6 |
        | 200 | 0.273 | 0.0493 | 0.0426 | 0.648 | 0.0984 | 0.0925 | 0.306 | 0.0764 | 0.0702 | 0.736 | 0.128 | 0.122 | 0.657 | 0.1 | 0.0776 | 1.34 | 7.85 | 1.97 | 1.66 | 237 | 232 | 287 | 0.231 | 0.556 | 0.243 | 0.456 | 0.038 | 0.105 | 0.0627 | 0.131 | 0.29 | 1.03 | 53.1 | 53.8 |
        | 512 | 0.707 | 0.121 | 0.0968 | 1.68 | 0.231 | 0.192 | 0.771 | 0.172 | 0.145 | 1.88 | 0.297 | 0.255 | 1.69 | 0.236 | 0.161 | 3.46 | 26 | 9.36 | 8.42 | 494 | 457 | 567 | 0.233 | 0.584 | 0.241 | 0.479 | 0.0723 | 0.217 | 0.099 | 0.248 | 0.59 | 2 | 149 | 151 |
        | 1,024 | 1.4 | 0.237 | 0.192 | 3.34 | 0.452 | 0.384 | 1.54 | 0.343 | 0.267 | 3.76 | 0.569 | 0.494 | 3.37 | 0.463 | 0.325 | 6.98 | 64.3 | 32.4 | 33.3 | 730 | 565 | 706 | 0.266 | 0.702 | 0.276 | 0.616 | 0.123 | 0.408 | 0.153 | 0.448 | 0.804 | 3.47 | 246 | 249 |
        | 2,000 | 2.67 | 0.475 | 0.369 | 6.52 | 0.879 | 0.758 | 3.02 | 0.65 | 0.519 | 7.29 | 1.08 | 0.938 | 6.69 | 0.905 | 0.628 | 13.5 | 145 | 79.7 | 87.3 | 1,228 | 809 | 987 | 0.377 | 0.938 | 0.403 | 0.861 | 0.207 | 0.747 | 0.251 | 0.802 | 1.33 | 6.39 | 438 | 445 |
        | 4,096 | 5.58 | 0.975 | 0.75 | 13.7 | 1.8 | 1.54 | 6.18 | 1.28 | 1.01 | 15 | 2.27 | 1.89 | 13.7 | 1.84 | 1.28 | 27.7 | 339 | 198 | 203 | 2,431 | 1,375 | 1,575 | 0.617 | 1.37 | 0.673 | 1.49 | 0.412 | 1.53 | 0.473 | 1.63 | 2.56 | 12.5 | 438 | 444 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00996 | - | - | 0.00528 | - | - | 0.0161 | - | - | 0.0101 | - | - | 0.0053 | - | - | 0.0109 | 0.209 | - | - | 32.1 | - | - | 0.167 | 0.491 | 0.222 | 0.579 | 0.0437 | 0.0854 | 0.0662 | 0.108 | 0.279 | 0.64 | 50.9 | 51.6 |
        | 16 | 0.0408 | 0.0143 | 0.0132 | 0.0851 | 0.0249 | 0.0331 | 0.0516 | 0.024 | 0.0234 | 0.102 | 0.0371 | 0.0578 | 0.0854 | 0.0245 | 0.0316 | 0.152 | 3.09 | 1.16 | 1.15 | 60.7 | 54 | 69.1 | 0.25 | 0.533 | 0.305 | 0.625 | 0.044 | 0.0855 | 0.068 | 0.11 | 0.327 | 0.762 | 51.4 | 51.8 |
        | 64 | 0.165 | 0.0289 | 0.0234 | 0.346 | 0.0524 | 0.0403 | 0.19 | 0.0587 | 0.0553 | 0.398 | 0.0768 | 0.0715 | 0.338 | 0.048 | 0.0341 | 0.604 | 15.4 | 7.26 | 7.42 | 210 | 176 | 223 | 0.374 | 0.918 | 0.362 | 0.723 | 0.0453 | 0.0869 | 0.0701 | 0.112 | 0.598 | 1.31 | 51.5 | 51.8 |
        | 128 | 0.329 | 0.0561 | 0.0462 | 0.71 | 0.0949 | 0.0804 | 0.372 | 0.101 | 0.0913 | 0.796 | 0.148 | 0.135 | 0.684 | 0.0938 | 0.067 | 1.19 | 33 | 17.8 | 17.7 | 392 | 316 | 402 | 0.371 | 0.925 | 0.367 | 0.731 | 0.0581 | 0.146 | 0.0833 | 0.173 | 0.728 | 1.96 | 97.7 | 99 |
        | 200 | 0.525 | 0.0859 | 0.0826 | 1.09 | 0.238 | 0.158 | 0.579 | 0.145 | 0.138 | 1.24 | 0.236 | 0.224 | 1.07 | 0.161 | 0.135 | 1.88 | 54 | 32.2 | 34.1 | 641 | 529 | 670 | 0.382 | 0.941 | 0.38 | 0.75 | 0.0769 | 0.206 | 0.103 | 0.237 | 0.839 | 2.67 | 98.3 | 99.4 |
        | 512 | 1.33 | 0.209 | 0.182 | 2.79 | 0.385 | 0.322 | 1.48 | 0.33 | 0.304 | 3.17 | 0.54 | 0.48 | 2.79 | 0.382 | 0.268 | 4.81 | 164 | 106 | 123 | 1,513 | 1,181 | 1,504 | 0.4 | 1.01 | 0.391 | 0.831 | 0.166 | 0.527 | 0.203 | 0.574 | 1.82 | 6.31 | 238 | 242 |
        | 1,024 | 2.64 | 0.43 | 0.361 | 5.56 | 0.767 | 0.645 | 2.94 | 0.638 | 0.591 | 6.37 | 1.09 | 0.956 | 5.47 | 0.755 | 0.54 | 9.65 | 363 | 221 | 258 | 2,614 | 1,740 | 2,124 | 0.484 | 1.19 | 0.467 | 1.02 | 0.311 | 1.04 | 0.36 | 1.13 | 3.62 | 12.5 | 426 | 432 |
        | 2,000 | 5.19 | 0.849 | 0.723 | 11 | 1.5 | 1.28 | 5.89 | 1.46 | 1.31 | 12.5 | 2.18 | 1.92 | 10.7 | 1.47 | 1.07 | 19 | 732 | 456 | 526 | 5,029 | 2,865 | 3,472 | 0.619 | 1.59 | 0.641 | 1.48 | 0.566 | 1.97 | 0.647 | 2.11 | 7.23 | 24.4 | 847 | 861 |
        | 4,096 | 10.6 | 1.73 | 1.69 | 24 | 3.18 | 2.7 | 12.9 | 3.33 | 3.31 | 26.9 | 4.69 | 4.12 | 22.1 | 3.05 | 2.24 | 39 | 1,579 | 952 | 1,099 | 10,425 | 5,909 | 6,841 | 1.05 | 2.33 | 1.14 | 2.48 | 1.11 | 3.98 | 1.25 | 4.22 | 14.3 | 48.7 | 850 | 867 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0196 | - | - | 0.00969 | - | - | 0.0282 | - | - | 0.0153 | - | - | 0.01 | - | - | 0.0168 | 0.588 | - | - | 44.3 | - | - | 0.306 | 0.906 | 0.401 | 1.06 | 0.0981 | 0.196 | 0.121 | 0.22 | 0.561 | 0.77 | 70.5 | 71.4 |
        | 16 | 0.0842 | 0.0239 | 0.025 | 0.158 | 0.0444 | 0.0527 | 0.0996 | 0.0412 | 0.0409 | 0.185 | 0.0649 | 0.0802 | 0.16 | 0.0462 | 0.0525 | 0.245 | 13.8 | 6.9 | 7.05 | 114 | 90.5 | 114 | 0.474 | 0.996 | 0.559 | 1.16 | 0.0994 | 0.197 | 0.124 | 0.224 | 0.649 | 1.18 | 71 | 71.9 |
        | 64 | 0.339 | 0.0533 | 0.0479 | 0.636 | 0.0867 | 0.0747 | 0.378 | 0.101 | 0.108 | 0.728 | 0.148 | 0.135 | 0.64 | 0.091 | 0.0644 | 0.968 | 61.9 | 43.1 | 38.3 | 448 | 352 | 444 | 0.71 | 1.7 | 0.675 | 1.36 | 0.124 | 0.232 | 0.151 | 0.261 | 0.868 | 2.55 | 71.4 | 72.2 |
        | 128 | 0.653 | 0.106 | 0.0949 | 1.28 | 0.177 | 0.148 | 0.756 | 0.183 | 0.194 | 1.46 | 0.278 | 0.25 | 1.28 | 0.182 | 0.242 | 1.93 | 138 | 95.3 | 114 | 897 | 702 | 887 | 0.717 | 1.76 | 0.685 | 1.41 | 0.192 | 0.386 | 0.222 | 0.416 | 1.18 | 4.29 | 133 | 134 |
        | 200 | 1.05 | 0.163 | 0.181 | 2.1 | 0.31 | 0.267 | 1.18 | 0.283 | 0.288 | 2.3 | 0.447 | 0.41 | 2.02 | 0.302 | 0.24 | 3.02 | 228 | 153 | 193 | 1,474 | 1,192 | 1,524 | 0.748 | 1.79 | 0.72 | 1.46 | 0.303 | 0.643 | 0.336 | 0.685 | 1.68 | 6.31 | 194 | 196 |
        | 512 | 2.68 | 0.405 | 0.376 | 5.12 | 0.715 | 0.595 | 2.97 | 0.667 | 0.675 | 5.87 | 1.1 | 0.963 | 5.15 | 0.728 | 0.512 | 7.81 | 643 | 403 | 482 | 3,469 | 2,648 | 3,335 | 0.856 | 1.94 | 0.81 | 1.68 | 0.667 | 1.35 | 0.721 | 1.44 | 4.58 | 15.9 | 499 | 506 |
        | 1,024 | 5.45 | 0.927 | 0.991 | 10.6 | 1.5 | 1.28 | 6.18 | 1.67 | 1.72 | 12 | 2.34 | 2.07 | 10.4 | 1.45 | 1.05 | 15.9 | 1,335 | 837 | 999 | 6,152 | 3,899 | 4,636 | 1 | 2.33 | 1.01 | 2.13 | 1.25 | 2.59 | 1.33 | 2.75 | 9.43 | 31.9 | 934 | 941 |
        | 2,000 | 10.3 | 1.92 | 1.95 | 21.4 | 2.94 | 2.5 | 12.2 | 3.54 | 3.54 | 24 | 4.62 | 4.11 | 20.1 | 2.89 | 2.14 | 31.2 | 2,633 | 1,668 | 1,964 | 11,915 | 6,909 | 7,872 | 1.34 | 3.07 | 1.38 | 2.89 | 2.15 | 4.77 | 2.32 | 5.07 | 20.2 | 65.1 | 1,799 | 1,821 |
        | 4,096 | 21 | 3.78 | 3.86 | 42.7 | 5.97 | 5.04 | 30 | 6.52 | 6.31 | 53.1 | 13.4 | 12.3 | 41.6 | 6.26 | 4.69 | 64.5 | 5,457 | 3,463 | 4,068 | - | 14,131 | 15,708 | 2.09 | 4.52 | 2.23 | 4.81 | 4.1 | 9.5 | 4.39 | 10.2 | 40.5 | 125 | 1,804 | 1,816 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0441 | - | - | 0.0192 | - | - | 0.0579 | - | - | 0.027 | - | - | 0.0194 | - | - | 0.0287 | 3.99 | - | - | 75.8 | - | - | 0.617 | 1.78 | 0.805 | 2.11 | 0.199 | 0.485 | 0.224 | 0.513 | 0.817 | 1.1 | 119 | 121 |
        | 16 | 0.197 | 0.0613 | 0.0547 | 0.316 | 0.0879 | 0.0961 | 0.228 | 0.087 | 0.0883 | 0.368 | 0.126 | 0.148 | 0.319 | 0.0889 | 0.0938 | 0.435 | 66.5 | 51.3 | 45.9 | 344 | 268 | 333 | 0.951 | 2.01 | 1.14 | 2.38 | 0.218 | 0.505 | 0.248 | 0.537 | 0.945 | 2.61 | 121 | 121 |
        | 64 | 0.777 | 0.129 | 0.112 | 1.28 | 0.176 | 0.151 | 0.891 | 0.236 | 0.238 | 1.45 | 0.299 | 0.282 | 1.32 | 0.178 | 0.128 | 1.72 | 329 | 238 | 291 | 1,307 | 978 | 1,204 | 1.44 | 3.48 | 1.37 | 2.83 | 0.344 | 0.622 | 0.378 | 0.663 | 1.87 | 6.7 | 213 | 215 |
        | 128 | 1.58 | 0.263 | 0.285 | 2.55 | 0.354 | 0.302 | 1.76 | 0.442 | 0.494 | 2.93 | 0.587 | 0.544 | 2.54 | 0.36 | 0.256 | 3.43 | 690 | 456 | 641 | 2,551 | 1,877 | 2,308 | 1.51 | 3.6 | 1.44 | 2.98 | 0.561 | 1.17 | 0.605 | 1.24 | 3.47 | 12.5 | 396 | 401 |
        | 200 | 2.45 | 0.398 | 0.594 | 3.99 | 0.592 | 0.527 | 2.8 | 0.732 | 1.1 | 4.57 | 1 | 0.939 | 3.92 | 0.582 | 0.501 | 5.43 | 1,106 | 723 | 933 | 4,190 | 3,308 | 4,114 | 1.6 | 3.64 | 1.55 | 3.07 | 0.873 | 1.8 | 0.933 | 2.31 | 5.37 | 19.2 | 489 | 498 |
        | 512 | 6.07 | 1.34 | 1.44 | 10.6 | 1.65 | 1.52 | 7.92 | 3 | 3.24 | 12.5 | 2.91 | 2.73 | 10.2 | 1.49 | 1.1 | 14.6 | 3,000 | 1,937 | 2,308 | 10,109 | 7,336 | 9,017 | 1.8 | 3.91 | 1.78 | 3.45 | 2.03 | 4.66 | 2.14 | 4.77 | 13.8 | 52.4 | 1,235 | 1,251 |
        | 1,024 | 12.5 | 2.99 | 3.3 | 21.2 | 3.23 | 2.87 | 14.8 | 5.01 | 5.17 | 29.6 | 9.98 | 10 | 20.4 | 3.05 | 2.46 | 29.2 | 6,220 | 3,890 | 4,637 | - | 11,684 | 13,621 | 2.08 | 4.62 | 2.08 | 4.25 | 3.97 | 9.29 | 4.18 | 9.45 | 28.9 | 102 | 2,341 | 2,387 |
        | 2,000 | 23.3 | 4.67 | 5.3 | 41.6 | 6.39 | 5.49 | 35.8 | 16.2 | 16 | 56.9 | 18.1 | 16.9 | 39.9 | 6.41 | 5.25 | 57.2 | - | - | - | - | - | - | 2.75 | 6.21 | 2.8 | 5.93 | 7.68 | 17.8 | 8.04 | 18.8 | 55.3 | 199 | 4,702 | 4,768 |
        | 4,096 | 48.2 | 9.45 | 11 | 84.7 | 12.7 | 11.1 | 72.3 | 33.2 | 33.3 | 115 | 36.3 | 34.8 | 82.1 | 13.4 | 11.3 | 119 | - | - | - | - | - | - | 4.35 | 9.31 | 4.65 | 10 | 15.6 | 36.7 | 16.4 | 37.7 | 111 | 404 | 4,695 | 4,751 |

<!-- bench:end problem-trajopt_id -->

## Backpropagation through time (`bptt`)

<!-- bench:begin problem-bptt -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | frax |
    |---|---:|---:|---:|---:|---:|
    | Panda | 3.08 | 1.75 | 12.5 | 10.6 | 15.6 |
    | Go2 | 3.81 | 2.13 | 13.4 | 11 | 17.9 |
    | G1 | 7.69 | 4.33 | 17.8 | 13.5 | 35.3 |
    | Talos | 15.3 | 8.28 | 26.2 | 18.1 | 75.4 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 50.4 | 139 | 57.3 | 128 | 29 | 64.4 | 271 | 267 | 184 | 232 |
    | Go2 | 61.2 | 171 | 67.9 | 159 | 25.4 | 53.5 | 269 | 270 | 207 | 237 |
    | G1 | 107 | 332 | 110 | 291 | 61.2 | 129 | 269 | 286 | 353 | 362 |
    | Talos | 195 | 640 | 192 | 549 | 146 | 326 | 308 | 390 | 667 | 609 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 50.5 | 139 | 57.3 | 128 | 29.1 | 64.4 | 270 | 267 | 185 | 232 |
        | Go2 | 61.2 | 171 | 67.9 | 159 | 25.4 | 53.5 | 269 | 270 | 209 | 237 |
        | G1 | 107 | 332 | 110 | 291 | 61.2 | 129 | 268 | 286 | 353 | 362 |
        | Talos | 195 | 640 | 192 | 549 | 146 | 326 | 308 | 390 | 669 | 610 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 100 | 26.2 | 19.1 | 224 | 31.4 | 24 | 117 | 38 | 38.1 | 239 | 49.1 | 51 | 943 | 173 | 162 |
    | Go2 | 127 | 29.7 | 23.4 | 275 | 38.3 | 30 | 140 | 43.5 | 43.9 | 289 | 55 | 61.1 | 1,235 | 223 | 213 |
    | G1 | 258 | 50.8 | 43.6 | 553 | 77.2 | 59.6 | 275 | 66.7 | 73.5 | 566 | 101 | 98.2 | 3,016 | 525 | 497 |
    | Talos | 518 | 90 | 85.9 | 1,054 | 148 | 112 | 535 | 115 | 122 | 1,070 | 182 | 166 | 7,992 | 1,803 | 1,817 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 50.6 | 142 | 58.5 | 133 | 36.2 | 77.6 | 275 | 270 | 137 | 260 |
    | Go2 | 61.7 | 174 | 70 | 163 | 44.9 | 79.1 | 273 | 273 | 162 | 296 |
    | G1 | 115 | 345 | 121 | 308 | 106 | 234 | 272 | 351 | 255 | 558 |
    | Talos | 208 | 652 | 216 | 587 | 434 | 733 | 367 | 579 | 722 | 1,018 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 50.6 | 142 | 58.6 | 133 | 36.2 | 77.7 | 274 | 270 | 137 | 260 |
        | Go2 | 61.8 | 174 | 70 | 164 | 44.9 | 79.2 | 273 | 274 | 163 | 296 |
        | G1 | 115 | 346 | 121 | 308 | 106 | 234 | 272 | 351 | 256 | 559 |
        | Talos | 208 | 653 | 217 | 588 | 434 | 733 | 366 | 580 | 723 | 1,020 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 3,264 | 722 | 572 | 7,161 | 965 | 765 | 3,414 | 813 | 689 | 7,324 | 1,294 | 1,035 | 18,514 | 18,294 |
    | Go2 | 4,209 | 831 | 680 | 8,731 | 1,192 | 936 | 4,228 | 993 | 847 | 9,068 | 1,549 | 1,280 | 26,563 | 26,454 |
    | G1 | 8,431 | 1,533 | 1,330 | 17,822 | 2,389 | 1,844 | 8,585 | 1,868 | 1,659 | 18,126 | 3,282 | 2,667 | - | - |
    | Talos | 17,003 | 3,006 | 2,795 | - | 4,488 | 3,555 | 17,359 | 3,742 | 3,570 | - | 6,162 | 5,093 | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 88.7 | 370 | 126 | 347 | 303 | 1,386 | 452 | 1,536 | 650 | 2,498 |
    | Go2 | 141 | 450 | 189 | 436 | 319 | 1,115 | 411 | 1,253 | 850 | 3,123 |
    | G1 | 499 | 944 | 396 | 879 | 1,456 | 4,810 | 1,688 | 5,176 | 1,939 | OOM |
    | Talos | 1,134 | 1,790 | 909 | 1,601 | 4,899 | 15,301 | 5,419 | OOM | OOM | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 89.9 | 373 | 127 | 349 | 304 | 1,388 | 453 | 1,538 | 653 | 2,502 |
        | Go2 | 142 | 453 | 191 | 439 | 321 | 1,120 | 412 | 1,259 | 853 | 3,128 |
        | G1 | 502 | 950 | 399 | 886 | 1,459 | 4,816 | 1,691 | 5,216 | 1,946 | OOM |
        | Talos | 1,140 | 1,802 | 915 | 1,614 | 4,909 | 15,313 | 5,424 | OOM | OOM | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.08 | - | - | 1.75 | - | - | 12.5 | - | - | 10.6 | - | - | 15.6 | - | - | 50.4 | 139 | 57.3 | 128 | 29 | 64.4 | 271 | 267 | 184 | 232 |
        | 16 | 12.7 | 5.83 | 5.79 | 27.8 | 7.61 | 10.6 | 23.3 | 16.2 | 16.2 | 38 | 19.7 | 26.3 | 108 | 26.1 | 31.1 | 50.4 | 140 | 57.3 | 130 | 29.9 | 66 | 274 | 271 | 195 | 197 |
        | 64 | 50.4 | 14.1 | 11.3 | 112 | 15.7 | 12 | 62.9 | 24.9 | 27.2 | 124 | 29.3 | 32 | 473 | 84 | 84.8 | 51.1 | 141 | 58.2 | 131 | 31.6 | 68.2 | 275 | 269 | 205 | 193 |
        | 128 | 100 | 26.2 | 19.1 | 224 | 31.4 | 24 | 117 | 38 | 38.1 | 239 | 49.1 | 51 | 943 | 173 | 162 | 50.6 | 142 | 58.5 | 133 | 36.2 | 77.6 | 275 | 270 | 137 | 260 |
        | 200 | 158 | 35.1 | 30.3 | 349 | 52.7 | 42.8 | 178 | 50 | 52.9 | 365 | 72.1 | 74.6 | 1,501 | 274 | 267 | 50.9 | 143 | 59.3 | 135 | 38.2 | 88.3 | 275 | 276 | 238 | 270 |
        | 512 | 406 | 85.3 | 71.4 | 891 | 124 | 96.6 | 427 | 112 | 102 | 924 | 164 | 146 | 3,976 | 754 | 705 | 51.7 | 145 | 59.5 | 140 | 62.4 | 208 | 276 | 356 | 274 | 470 |
        | 1,024 | 817 | 170 | 148 | 1,797 | 247 | 193 | 859 | 217 | 182 | 1,830 | 316 | 271 | 8,290 | 1,963 | 1,976 | 52.4 | 145 | 64.7 | 151 | 95.1 | 390 | 292 | 489 | 317 | 729 |
        | 2,000 | 1,579 | 380 | 299 | 3,495 | 474 | 379 | 1,674 | 421 | 335 | 3,573 | 607 | 502 | 17,690 | 6,073 | 6,140 | 53.5 | 310 | 77 | 238 | 156 | 683 | 333 | 782 | 416 | 1,286 |
        | 4,096 | 3,264 | 722 | 572 | 7,161 | 965 | 765 | 3,414 | 813 | 689 | 7,324 | 1,294 | 1,035 | - | 18,514 | 18,294 | 88.7 | 370 | 126 | 347 | 303 | 1,386 | 452 | 1,536 | 650 | 2,498 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.81 | - | - | 2.13 | - | - | 13.4 | - | - | 11 | - | - | 17.9 | - | - | 61.2 | 171 | 67.9 | 159 | 25.4 | 53.5 | 269 | 270 | 207 | 237 |
        | 16 | 16.1 | 6.94 | 6.73 | 34 | 9.47 | 9.23 | 26.5 | 17.2 | 16.6 | 44.2 | 21.1 | 29.5 | 139 | 33.5 | 37.1 | 61.3 | 172 | 68 | 160 | 27.7 | 55.5 | 272 | 273 | 137 | 167 |
        | 64 | 64.4 | 16.1 | 12.7 | 137 | 20.3 | 15.1 | 77.4 | 27.1 | 28.6 | 148 | 32.6 | 38.6 | 596 | 111 | 108 | 62.4 | 174 | 69.5 | 162 | 34.2 | 63.2 | 272 | 273 | 136 | 253 |
        | 128 | 127 | 29.7 | 23.4 | 275 | 38.3 | 30 | 140 | 43.5 | 43.9 | 289 | 55 | 61.1 | 1,235 | 223 | 213 | 61.7 | 174 | 70 | 163 | 44.9 | 79.1 | 273 | 273 | 162 | 296 |
        | 200 | 196 | 45 | 39 | 427 | 65.1 | 52.2 | 215 | 59.3 | 63.9 | 443 | 84.5 | 87.5 | 1,933 | 365 | 352 | 62.2 | 175 | 70.5 | 166 | 47.6 | 88.4 | 273 | 274 | 160 | 347 |
        | 512 | 509 | 108 | 88.9 | 1,099 | 157 | 122 | 531 | 135 | 120 | 1,121 | 195 | 177 | 5,187 | 1,027 | 973 | 62.9 | 177 | 71 | 176 | 73.1 | 176 | 274 | 318 | 301 | 571 |
        | 1,024 | 1,032 | 215 | 184 | 2,201 | 304 | 242 | 1,063 | 265 | 220 | 2,272 | 381 | 332 | 11,267 | 3,069 | 3,061 | 63.9 | 299 | 83.1 | 217 | 111 | 318 | 280 | 403 | 358 | 887 |
        | 2,000 | 1,991 | 444 | 340 | 4,290 | 584 | 461 | 2,082 | 502 | 405 | 4,440 | 764 | 627 | - | 9,266 | 9,341 | 94.8 | 379 | 124 | 296 | 175 | 565 | 310 | 642 | 489 | 1,570 |
        | 4,096 | 4,209 | 831 | 680 | 8,731 | 1,192 | 936 | 4,228 | 993 | 847 | 9,068 | 1,549 | 1,280 | - | 26,563 | 26,454 | 141 | 450 | 189 | 436 | 319 | 1,115 | 411 | 1,253 | 850 | 3,123 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 7.69 | - | - | 4.33 | - | - | 17.8 | - | - | 13.5 | - | - | 35.3 | - | - | 107 | 332 | 110 | 291 | 61.2 | 129 | 269 | 286 | 353 | 362 |
        | 16 | 32.4 | 11.1 | 11.7 | 69.2 | 18.9 | 18.9 | 43.4 | 22.6 | 22.6 | 79 | 32.7 | 47.7 | 354 | 74.1 | 73.6 | 112 | 338 | 116 | 301 | 68.5 | 135 | 271 | 291 | 211 | 385 |
        | 64 | 129 | 25.9 | 22.7 | 277 | 38.8 | 29 | 143 | 40 | 47.3 | 286 | 57.9 | 60.4 | 1,481 | 269 | 249 | 114 | 343 | 119 | 304 | 79.8 | 150 | 272 | 296 | 221 | 447 |
        | 128 | 258 | 50.8 | 43.6 | 553 | 77.2 | 59.6 | 275 | 66.7 | 73.5 | 566 | 101 | 98.2 | 3,016 | 525 | 497 | 115 | 345 | 121 | 308 | 106 | 234 | 272 | 351 | 255 | 558 |
        | 200 | 403 | 80 | 76 | 868 | 128 | 104 | 427 | 99.4 | 107 | 876 | 161 | 151 | 4,756 | 863 | 854 | 118 | 351 | 124 | 319 | 137 | 323 | 295 | 402 | 431 | 650 |
        | 512 | 1,037 | 198 | 183 | 2,208 | 306 | 230 | 1,084 | 238 | 222 | 2,254 | 379 | 324 | 13,428 | 3,396 | 3,311 | 124 | 601 | 143 | 408 | 247 | 698 | 355 | 755 | 535 | 1,171 |
        | 1,024 | 2,108 | 396 | 341 | 4,439 | 604 | 466 | 2,165 | 464 | 416 | 4,489 | 767 | 632 | - | 9,953 | 9,948 | 290 | 764 | 205 | 528 | 422 | 1,297 | 498 | 1,426 | 664 | 2,100 |
        | 2,000 | 4,109 | 759 | 657 | 8,652 | 1,172 | 904 | 4,188 | 908 | 821 | 8,808 | 1,504 | 1,216 | - | 26,948 | 26,704 | 338 | 788 | 272 | 618 | 745 | 2,382 | 886 | 2,580 | 1,034 | 4,075 |
        | 4,096 | 8,431 | 1,533 | 1,330 | 17,822 | 2,389 | 1,844 | 8,585 | 1,868 | 1,659 | 18,126 | 3,282 | 2,667 | - | - | - | 499 | 944 | 396 | 879 | 1,456 | 4,810 | 1,688 | 5,176 | 1,939 | OOM |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 15.3 | - | - | 8.28 | - | - | 26.2 | - | - | 18.1 | - | - | 75.4 | - | - | 195 | 640 | 192 | 549 | 146 | 326 | 308 | 390 | 667 | 609 |
        | 16 | 64.1 | 20.1 | 20.5 | 132 | 36.5 | 35 | 76.5 | 32.9 | 33.3 | 144 | 51.1 | 61.6 | 892 | 175 | 169 | 198 | 639 | 206 | 556 | 176 | 351 | 312 | 402 | 575 | 653 |
        | 64 | 253 | 47.8 | 43.6 | 531 | 74.4 | 57 | 273 | 63.7 | 73.7 | 540 | 96.5 | 94.9 | 3,786 | 664 | 633 | 204 | 653 | 211 | 565 | 281 | 441 | 332 | 423 | 676 | 794 |
        | 128 | 518 | 90 | 85.9 | 1,054 | 148 | 112 | 535 | 115 | 122 | 1,070 | 182 | 166 | 7,992 | 1,803 | 1,817 | 208 | 652 | 216 | 587 | 434 | 733 | 367 | 579 | 722 | 1,018 |
        | 200 | 829 | 151 | 156 | 1,661 | 244 | 200 | 850 | 183 | 193 | 1,683 | 301 | 275 | 12,679 | 3,180 | 3,346 | 211 | 661 | 222 | 596 | 518 | 1,064 | 416 | 957 | 751 | 1,251 |
        | 512 | 2,086 | 368 | 348 | 4,249 | 569 | 442 | 2,143 | 435 | 408 | 4,319 | 745 | 613 | - | 11,648 | 11,694 | 532 | 1,428 | 251 | 914 | 845 | 2,088 | 777 | 2,191 | 1,029 | 2,544 |
        | 1,024 | 4,205 | 743 | 682 | 8,506 | 1,130 | 917 | 4,352 | 897 | 834 | 8,641 | 1,471 | 1,221 | - | - | - | 616 | 1,469 | 447 | 1e+03 | 1,438 | 3,913 | 1,488 | 4,285 | 1,435 | 4,880 |
        | 2,000 | 8,296 | 1,443 | 1,325 | 16,810 | 2,199 | 1,756 | 8,287 | 1,726 | 1,599 | 16,794 | 3,047 | 2,493 | - | - | - | 711 | 1,492 | 582 | 1,134 | 2,502 | 7,453 | 2,777 | 8,352 | 2,406 | OOM |
        | 4,096 | 17,003 | 3,006 | 2,795 | - | 4,488 | 3,555 | 17,359 | 3,742 | 3,570 | - | 6,162 | 5,093 | - | - | - | 1,134 | 1,790 | 909 | 1,601 | 4,899 | 15,301 | 5,419 | OOM | OOM | - |

<!-- bench:end problem-bptt -->

## Differentiable IK (`ik`)

<!-- bench:begin problem-ik -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0569 | 0.0332 | 2.01 | 1.83 | 0.376 | 142 |
    | Go2 | 0.286 | 0.174 | 2.59 | 2.35 | 1.3 | 361 |
    | G1 | 0.417 | 0.238 | 2.72 | 2.44 | 1.76 | 577 |
    | Talos | 0.607 | 0.358 | 2.91 | 2.62 | 2.88 | 843 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1.77 | 3.28 | 2.99 | 4.76 | 1.13 | 2.46 | 45.2 | 45.3 | 4.25 | 4.77 | 290 | 290 |
    | Go2 | 3.97 | 8.38 | 5.03 | 11.1 | 10.4 | 26.7 | 138 | 132 | 8.22 | 9.88 | 734 | 760 |
    | G1 | 5.72 | 12 | 6.47 | 14.1 | 19.8 | 49.7 | 136 | 135 | 10.8 | 12.2 | 1,155 | 1,181 |
    | Talos | 7.28 | 15.1 | 7.44 | 16.4 | - | - | - | - | 13.4 | 15.5 | 1,745 | 1,716 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.79 | 3.29 | 3 | 4.78 | 1.14 | 2.47 | 45.1 | 45.1 | 4.9 | 5.4 | 346 | 344 |
        | Go2 | 3.98 | 8.38 | 5.02 | 11 | 10.4 | 26.7 | 138 | 133 | 9.02 | 10.6 | 1,001 | 987 |
        | G1 | 5.73 | 12.1 | 6.47 | 14.1 | 19.9 | 49.7 | 136 | 135 | 11.7 | 13 | 1,502 | 1,565 |
        | Talos | 7.3 | 15.1 | 7.44 | 16.4 | - | - | - | - | 14.4 | 16.3 | 2,322 | 2,402 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 3.25 | 0.433 | 0.304 | 4.32 | 0.718 | 0.49 | 8.97 | 8.23 | 9.21 | 11.4 | 8.97 | 9.67 | 18.8 | 4.33 | 4.13 | 190 | 239 | 358 |
    | Go2 | 24.3 | 4.43 | 4.28 | 25.9 | 3.03 | 2.36 | 48.8 | 51.4 | 51 | 51.8 | 50 | 49.5 | 66 | 11.8 | 11.9 | 499 | 615 | 923 |
    | G1 | 33.3 | 6.8 | 6.38 | 36.5 | 4.13 | 3.31 | 58.4 | 61.5 | 60.2 | 62.7 | 60.9 | 60 | 111 | 19.7 | 18.3 | 794 | 948 | 1,380 |
    | Talos | 50.2 | 10.3 | 10.6 | 45.8 | 7.2 | 5.36 | 77.5 | 82.1 | 80.7 | 84.7 | 79.7 | 79 | 230 | 48.9 | 46.4 | 1,167 | 1,454 | 2,220 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 2.06 | 4.64 | 3.1 | 4.81 | 2.34 | 4.11 | 44.7 | 44.8 | 4.53 | 5.69 | 314 | 322 |
    | Go2 | 5.39 | 12.4 | 5.74 | 12 | 52.5 | 76 | 140 | 136 | 9.31 | 14.6 | 782 | 797 |
    | G1 | 8.12 | 18.3 | 7.58 | 15.7 | 89.2 | 126 | 138 | 137 | 12.2 | 18.4 | 1,222 | 1,218 |
    | Talos | 11 | 23.9 | 9.24 | 19 | - | - | - | - | 17.7 | 26.1 | 1,714 | 1,788 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 2.09 | 4.68 | 3.12 | 4.84 | 2.37 | 4.13 | 44.8 | 44.5 | 5.16 | 6.35 | 370 | 380 |
        | Go2 | 5.42 | 12.4 | 5.74 | 12 | 52.5 | 76.1 | 142 | 136 | 10.1 | 15.5 | 1,006 | 1,013 |
        | G1 | 8.16 | 18.4 | 7.59 | 15.7 | 89.2 | 126 | 138 | 138 | 12.8 | 19.2 | 1,529 | 1,543 |
        | Talos | 11.1 | 23.9 | 9.24 | 19.1 | - | - | - | - | 18.5 | 26.9 | 2,315 | 2,414 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 112 | 28.3 | 29.7 | 137 | 20 | 15.5 | 214 | 54.5 | 53.7 | 284 | 61.5 | 61.2 | 726 | 162 | 132 | 1,250 | 930 | 1,296 |
    | Go2 | 806 | 222 | 230 | 716 | 96.7 | 73.8 | 1,586 | 345 | 340 | 1,680 | 329 | 327 | 3,014 | 1,294 | 1,348 | 5,150 | 3,826 | 4,954 |
    | G1 | 1,131 | 332 | 340 | 984 | 132 | 103 | 1,953 | 459 | 459 | 2,095 | 444 | 439 | 5,287 | 2,610 | 2,728 | 8,508 | 6,811 | 8,554 |
    | Talos | 1,768 | 548 | 559 | 1,711 | 228 | 169 | 2,832 | 705 | 684 | 3,048 | 695 | 673 | 11,428 | 6,486 | 6,841 | 13,830 | 11,792 | 15,115 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 2.93 | 6.77 | 4.82 | 13 | 6.08 | 22.7 | 45.2 | 57.2 | 8.26 | 36.4 | 321 | 340 |
    | Go2 | 11.3 | 39 | 23.3 | 73.5 | 93 | 200 | 177 | 369 | 28.7 | 140 | 818 | 955 |
    | G1 | 16.4 | 48.9 | 29 | 83.3 | 172 | 347 | 236 | OOM | 38.6 | 201 | 1,202 | 1,426 |
    | Talos | 23.2 | 63 | 36.9 | 106 | - | - | - | - | 59.6 | 354 | 1,848 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 3.04 | 6.96 | 4.95 | 13.2 | 6.18 | 22.9 | 45.1 | 57.6 | 9.07 | 37.4 | 371 | 390 |
        | Go2 | 11.6 | 39.9 | 23.6 | 74.2 | 93.3 | 201 | 177 | 370 | 30 | 142 | 976 | 1,203 |
        | G1 | 16.8 | 49.6 | 29.4 | 84.1 | 173 | 349 | 237 | OOM | 40.1 | 203 | 1,505 | 1,752 |
        | Talos | 23.7 | 63.9 | 37.4 | 107 | - | - | - | - | 61.5 | 356 | 2,336 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0569 | - | - | 0.0332 | - | - | 2.01 | - | - | 1.83 | - | - | 0.376 | - | - | 142 | - | - | 1.77 | 3.28 | 2.99 | 4.76 | 1.13 | 2.46 | 45.2 | 45.3 | 4.25 | 4.77 | 290 | 290 |
        | 16 | 0.384 | 0.0983 | 0.1 | 0.542 | 0.15 | 0.156 | 3.01 | 3.15 | 3.16 | 3.09 | 3.19 | 3.97 | 2.54 | 1.2 | 1.11 | 158 | 166 | 152 | 1.81 | 3.4 | 3.02 | 4.47 | 1.48 | 2.89 | 44.6 | 44.2 | 4.26 | 4.89 | 310 | 302 |
        | 64 | 1.67 | 0.195 | 0.158 | 2.14 | 0.382 | 0.244 | 5.64 | 5.47 | 6.29 | 6.39 | 5.48 | 6.3 | 9.36 | 2.61 | 2.4 | 173 | 186 | 237 | 2.12 | 4.57 | 3.11 | 4.64 | 1.9 | 3.51 | 44.9 | 44.3 | 4.44 | 5.2 | 311 | 314 |
        | 128 | 3.25 | 0.433 | 0.304 | 4.32 | 0.718 | 0.49 | 8.97 | 8.23 | 9.21 | 11.4 | 8.97 | 9.67 | 18.8 | 4.33 | 4.13 | 190 | 239 | 358 | 2.06 | 4.64 | 3.1 | 4.81 | 2.34 | 4.11 | 44.7 | 44.8 | 4.53 | 5.69 | 314 | 322 |
        | 200 | 5.16 | 0.772 | 0.574 | 6.68 | 1.01 | 0.875 | 12.5 | 11.3 | 12.1 | 16.3 | 12.5 | 13.3 | 30.7 | 5.63 | 5.79 | 212 | 256 | 388 | 2.09 | 4.72 | 3.18 | 4.95 | 2.4 | 4.53 | 45.6 | 44.9 | 4.66 | 6.1 | 316 | 320 |
        | 512 | 12.8 | 1.98 | 1.54 | 17.3 | 2.72 | 1.96 | 28.5 | 24.6 | 25.4 | 37.4 | 28.4 | 28.6 | 83.9 | 12.9 | 11.8 | 283 | 325 | 475 | 2.24 | 5.16 | 3.22 | 5.4 | 2.63 | 5.88 | 45.2 | 44.7 | 4.94 | 8.59 | 323 | 327 |
        | 1,024 | 26.2 | 4.75 | 4.4 | 34.6 | 5.07 | 3.91 | 55.2 | 51.1 | 49.6 | 73.5 | 51.6 | 49.5 | 171 | 28.9 | 23.9 | 411 | 418 | 602 | 2.27 | 5.2 | 3.37 | 6.28 | 3.03 | 8.85 | 45 | 45.2 | 5.41 | 12.4 | 320 | 322 |
        | 2,000 | 51.4 | 10.9 | 9.75 | 67.2 | 9.29 | 7.61 | 105 | 56.8 | 58 | 139 | 71 | 70.9 | 332 | 52.4 | 46.3 | 666 | 614 | 935 | 2.35 | 5.42 | 3.79 | 8.16 | 4.34 | 13.2 | 46 | 48.8 | 6.4 | 19.6 | 321 | 322 |
        | 4,096 | 112 | 28.3 | 29.7 | 137 | 20 | 15.5 | 214 | 54.5 | 53.7 | 284 | 61.5 | 61.2 | 726 | 162 | 132 | 1,250 | 930 | 1,296 | 2.93 | 6.77 | 4.82 | 13 | 6.08 | 22.7 | 45.2 | 57.2 | 8.26 | 36.4 | 321 | 340 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.286 | - | - | 0.174 | - | - | 2.59 | - | - | 2.35 | - | - | 1.3 | - | - | 361 | - | - | 3.97 | 8.38 | 5.03 | 11.1 | 10.4 | 26.7 | 138 | 132 | 8.22 | 9.88 | 734 | 760 |
        | 16 | 3.2 | 0.856 | 0.837 | 2.8 | 0.774 | 0.781 | 8.22 | 8.15 | 8.35 | 8.36 | 8.35 | 9.29 | 7.85 | 3.02 | 3.37 | 394 | 403 | 498 | 4.24 | 8.78 | 5.16 | 11 | 19.1 | 35.3 | 139 | 134 | 8.55 | 12.5 | 768 | 778 |
        | 64 | 11.8 | 1.88 | 1.45 | 12 | 1.52 | 1.21 | 25.6 | 24.9 | 26 | 26.6 | 24.7 | 25.6 | 32.4 | 6.92 | 7.35 | 444 | 454 | 629 | 5.35 | 12.3 | 5.51 | 11.6 | 37.3 | 56.5 | 140 | 135 | 9.41 | 13 | 776 | 793 |
        | 128 | 24.3 | 4.43 | 4.28 | 25.9 | 3.03 | 2.36 | 48.8 | 51.4 | 51 | 51.8 | 50 | 49.5 | 66 | 11.8 | 11.9 | 499 | 615 | 923 | 5.39 | 12.4 | 5.74 | 12 | 52.5 | 76 | 140 | 136 | 9.31 | 14.6 | 782 | 797 |
        | 200 | 37.7 | 7.59 | 7.69 | 34.9 | 5.28 | 4.6 | 75.2 | 77.9 | 78 | 86 | 76.8 | 77.2 | 103 | 18.3 | 18.6 | 562 | 651 | 1,001 | 5.45 | 12.6 | 5.93 | 12.6 | 53.8 | 78.1 | 142 | 139 | 9.95 | 16.1 | 794 | 804 |
        | 512 | 95.4 | 20.2 | 21 | 104 | 12.2 | 9.48 | 194 | 72 | 72.2 | 216 | 76.7 | 76.8 | 270 | 52.3 | 49.5 | 846 | 855 | 1,302 | 5.66 | 14.4 | 6.92 | 16 | 57.1 | 88.2 | 143 | 139 | 11.3 | 24.6 | 795 | 799 |
        | 1,024 | 190 | 45.2 | 46 | 205 | 24.4 | 19 | 389 | 89.2 | 89.8 | 417 | 90.5 | 90.4 | 619 | 160 | 154 | 1,340 | 1,180 | 1,718 | 6.24 | 18.2 | 8.53 | 24.3 | 62.4 | 103 | 142 | 158 | 12.6 | 40.8 | 797 | 801 |
        | 2,000 | 378 | 98.3 | 99.6 | 349 | 47.6 | 36.3 | 761 | 152 | 169 | 810 | 153 | 171 | 1,319 | 438 | 458 | 2,476 | 2,169 | 2,977 | 7.53 | 23.5 | 12.7 | 39.9 | 71 | 132 | 149 | 218 | 17.4 | 73.8 | 799 | 808 |
        | 4,096 | 806 | 222 | 230 | 716 | 96.7 | 73.8 | 1,586 | 345 | 340 | 1,680 | 329 | 327 | 3,014 | 1,294 | 1,348 | 5,150 | 3,826 | 4,954 | 11.3 | 39 | 23.3 | 73.5 | 93 | 200 | 177 | 369 | 28.7 | 140 | 818 | 955 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.417 | - | - | 0.238 | - | - | 2.72 | - | - | 2.44 | - | - | 1.76 | - | - | 577 | - | - | 5.72 | 12 | 6.47 | 14.1 | 19.8 | 49.7 | 136 | 135 | 10.8 | 12.2 | 1,155 | 1,181 |
        | 16 | 4.37 | 1.17 | 1.16 | 3.82 | 1.06 | 1.09 | 9.28 | 9.26 | 9.12 | 9.78 | 9.48 | 10.3 | 12.8 | 4.47 | 4.42 | 628 | 638 | 766 | 6.19 | 12.7 | 6.82 | 14.2 | 27.5 | 60 | 136 | 136 | 11.2 | 15.8 | 1,222 | 1,198 |
        | 64 | 16.5 | 2.81 | 2.43 | 16.6 | 2.07 | 1.62 | 30.3 | 29.6 | 30.7 | 32.9 | 29.3 | 29.9 | 55.6 | 10.5 | 10.6 | 702 | 749 | 991 | 8.04 | 18.1 | 7.32 | 15.1 | 59.1 | 97.8 | 137 | 137 | 12.2 | 16.3 | 1,211 | 1,236 |
        | 128 | 33.3 | 6.8 | 6.38 | 36.5 | 4.13 | 3.31 | 58.4 | 61.5 | 60.2 | 62.7 | 60.9 | 60 | 111 | 19.7 | 18.3 | 794 | 948 | 1,380 | 8.12 | 18.3 | 7.58 | 15.7 | 89.2 | 126 | 138 | 137 | 12.2 | 18.4 | 1,222 | 1,218 |
        | 200 | 51.4 | 11.2 | 10.6 | 57.6 | 7.28 | 6.33 | 89.1 | 92.2 | 92.9 | 96.2 | 90 | 89.4 | 174 | 30.8 | 29.2 | 893 | 1,019 | 1,484 | 8.19 | 18.5 | 7.84 | 16.5 | 90.2 | 130 | 140 | 140 | 13.5 | 20.8 | 1,209 | 1,255 |
        | 512 | 131 | 29.2 | 30.3 | 146 | 16.7 | 13 | 227 | 85.6 | 86.8 | 263 | 92.2 | 92.2 | 481 | 111 | 97.6 | 1,331 | 1,352 | 1,947 | 8.65 | 21.5 | 9.19 | 20.5 | 97.8 | 146 | 138 | 155 | 14.5 | 32.8 | 1,215 | 1,256 |
        | 1,024 | 266 | 67.5 | 69.8 | 294 | 33.3 | 25.9 | 464 | 113 | 112 | 516 | 111 | 111 | 1,088 | 303 | 301 | 2,174 | 1,912 | 2,706 | 9.92 | 25.2 | 11.4 | 29.6 | 107 | 173 | 147 | 190 | 16.9 | 56.3 | 1,231 | 1,257 |
        | 2,000 | 535 | 150 | 153 | 564 | 64.6 | 50.2 | 948 | 220 | 225 | 1,023 | 202 | 209 | 2,411 | 955 | 825 | 4,201 | 3,850 | 5,063 | 11.2 | 31.7 | 17.4 | 46.3 | 125 | 223 | 172 | 283 | 23.9 | 106 | 1,267 | 1,264 |
        | 4,096 | 1,131 | 332 | 340 | 984 | 132 | 103 | 1,953 | 459 | 459 | 2,095 | 444 | 439 | 5,287 | 2,610 | 2,728 | 8,508 | 6,811 | 8,554 | 16.4 | 48.9 | 29 | 83.3 | 172 | 347 | 236 | OOM | 38.6 | 201 | 1,202 | 1,426 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.607 | - | - | 0.358 | - | - | 2.91 | - | - | 2.62 | - | - | 2.88 | - | - | 843 | - | - | 7.28 | 15.1 | 7.44 | 16.4 | 13.4 | 15.5 | 1,745 | 1,716 |
        | 16 | 6.31 | 1.83 | 1.75 | 5.75 | 1.86 | 1.86 | 11.8 | 11.6 | 11.6 | 12.5 | 11.9 | 12.7 | 26.3 | 6.84 | 6.86 | 918 | 970 | 1,150 | 8.16 | 15.9 | 8.11 | 16.5 | 14.6 | 19.9 | 1,797 | 1,755 |
        | 64 | 25.1 | 4.93 | 4.59 | 23.1 | 3.63 | 2.69 | 40.3 | 39.6 | 40.7 | 43.2 | 41 | 39.3 | 110 | 18.2 | 17.4 | 1,028 | 1,086 | 1,480 | 11 | 23.5 | 8.82 | 17.8 | 16.1 | 22.3 | 1,760 | 1,784 |
        | 128 | 50.2 | 10.3 | 10.6 | 45.8 | 7.2 | 5.36 | 77.5 | 82.1 | 80.7 | 84.7 | 79.7 | 79 | 230 | 48.9 | 46.4 | 1,167 | 1,454 | 2,220 | 11 | 23.9 | 9.24 | 19 | 17.7 | 26.1 | 1,714 | 1,788 |
        | 200 | 75.8 | 17.3 | 16.2 | 83.8 | 12.4 | 10.1 | 119 | 122 | 121 | 130 | 119 | 117 | 365 | 88.5 | 87.9 | 1,332 | 1,620 | 2,377 | 11.1 | 24.1 | 9.74 | 20.2 | 17.4 | 31.6 | 1,784 | 1,794 |
        | 512 | 200 | 50 | 50.2 | 222 | 28.8 | 21.4 | 311 | 122 | 120 | 351 | 127 | 127 | 1,009 | 293 | 269 | 2,033 | 2,104 | 3,095 | 12.1 | 29.1 | 11.5 | 26.4 | 20.7 | 52.5 | 1,781 | 1,783 |
        | 1,024 | 412 | 117 | 119 | 440 | 57.4 | 42.7 | 661 | 168 | 172 | 729 | 177 | 169 | 2,366 | 689 | 685 | 3,698 | 3,642 | 5,074 | 13.8 | 33.8 | 15.3 | 37.4 | 25.4 | 99.2 | 1,777 | 1,787 |
        | 2,000 | 823 | 243 | 254 | 824 | 112 | 82.7 | 1,304 | 323 | 329 | 1,418 | 328 | 309 | 5,151 | 2,656 | 2,890 | 6,772 | 6,563 | 8,680 | 15.6 | 40.5 | 22.1 | 58.5 | 35.8 | 181 | 1,782 | OOM |
        | 4,096 | 1,768 | 548 | 559 | 1,711 | 228 | 169 | 2,832 | 705 | 684 | 3,048 | 695 | 673 | 11,428 | 6,486 | 6,841 | 13,830 | 11,792 | 15,115 | 23.2 | 63 | 36.9 | 106 | 59.6 | 354 | 1,848 | - |

<!-- bench:end problem-ik -->
