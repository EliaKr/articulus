---
hide:
  - toc
---

# Whole problems

Seven problems, each solved by every library that can on its own fastest path — across pure C++/CUDA (`articulus_problem_benchmarks`, `articulus_cuda_problem_benchmarks`, `benchmarks/problems/grid_problems.cu`), Python/PyTorch (`scripts/benchmarks/problem_benchmark.py`), and JIT-compiled JAX (`articulus.jax` via `problem_benchmark.py --library articulus-jax`) for libraries that expose those surfaces (Articulus, Pinocchio, GRiD), and on Python for Python-only libraries (`frax`, `Bard`). Every constant is in `scripts/benchmarks/problems/spec.py`, on Panda, Go2, G1 and Talos:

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

- **Regimes.** Across `sim`, `sim_dr`, `trajopt_fd`, `trajopt_id`, and `bptt`, Articulus's scalar CPU leads at 1 robot, multi-threaded SIMD (8T/16T) leads through 128–512 robots, and CUDA-graph-captured `articulus.torch` / pure C++ `CUDA-C++-*` / XLA-compiled `articulus.jax` (`JAX-CUDA-*`) leads at 1,024–4,096 robots. In `articulus.jax`, all seven problems compile end-to-end with `jax.jit` and `jax.lax.scan` over XLA FFI (calling SIMD on CPU and CUDA kernels with XLA GPU command buffers on GPU), enabling direct JAX-to-JAX comparison against `frax`. On `sim_contacts`, Pinocchio is the only other library with contact dynamics. Articulus uses its default warm-started `Recursive` proximal solver (`tolerance = 1e-10` in double, `1e-5` in float), which agrees with its exact `Direct` Cholesky solver to `≤ 1.1e-12` in `q` and `≤ 4.1e-10` in contact forces after 200 double-precision steps while running `1.4×–2.1×` faster than `Direct`. Likewise, Pinocchio's direct Cholesky solver (`constraintDynamics`) is `1.5×–1.7×` slower than its recursive proximal-ABA solver (`lcaba`), so Pinocchio uses `lcaba` (`mu = 1e-6`, `tol = 1e-10`) on the `CONTACT_6D` models (`G1`, `Talos`) and falls back to `constraintDynamics` on `Go2` (`CONTACT_3D`) because Pinocchio 4.1's `lcaba` omits `contact_velocity_error` in its `CONTACT_3D` branch, dropping Baumgarte velocity damping (`Kd`).
- **IK on CPU.** In pure C++ (`CPU-C++*`, `SIMD-C++*`), the damped least-squares linear algebra (`J J^T`, batched Cholesky solves, and analytic `frame_jacobian_vjp`/`frame_kinematics_vjp` backward pass) runs natively across all worker threads. In the Python harness (`CPU*`, `SIMD*`), the NumPy linear algebra is chunked across a persistent `ThreadPoolExecutor` once `robots * rows >= 4096` per worker (so smaller batches stay single-threaded in NumPy, while larger batches scale across threads). On CUDA, `ik` runs inside a captured CUDA graph and leads from 128 robots onward (where frax runs out of memory on the 4,096-robot humanoids).
- **GRiD & Bard CUDA graphs.** On GPU, GRiD's PyTorch `sim`, `trajopt_fd`, and `trajopt_id` capture CUDA graphs (matching its pure C++/CUDA harness), while `bptt` and `ik` run eagerly because GRiD's autograd backward triggers `cudaErrorStreamCaptureUnsupported`; Bard's fixed-base `sim` also captures a CUDA graph (while its floating-base `trajopt` and `ik` run eagerly). GRiD's PyTorch surface carves a per-model device arena from PyTorch's allocator (several gigabytes on Talos at max batch 4,096), so the harness keeps one GRiD handle per model and releases it before moving to the next robot. All 8 benchmarked `(robot, base)` variants use RTX 5070 (`sm_120`) autotuned GRiD launch configs.

## Fixed-base simulation (`sim`)

<!-- bench:begin problem-sim -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.254 | 0.166 | 0.704 | 0.622 | 0.304 | 0.742 | 0.669 | 165 |
    | Go2 | 0.325 | 0.194 | 0.769 | 0.661 | 0.396 | 0.817 | 0.783 | 199 |
    | G1 | 0.686 | 0.415 | 1.14 | 0.881 | 0.779 | 1.19 | 1.55 | 318 |
    | Talos | 1.39 | 0.823 | 1.84 | 1.24 | 1.53 | 1.86 | 3.73 | 604 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.49 | 30.1 | 6.48 | 31.1 | 2.58 | 7.06 | 4.31 | 8.71 | 12.9 | 27.1 | 110 | 180 |
    | Go2 | 6.77 | 34.9 | 7.77 | 35.9 | 2.37 | 6.56 | 3.98 | 8.12 | 13.2 | 29.5 | 103 | 213 |
    | G1 | 12.4 | 73.4 | 13.3 | 74.3 | 5.02 | 12.8 | 7.25 | 16.7 | 18.5 | 38.6 | 165 | 333 |
    | Talos | 23.2 | 144 | 24.3 | 145 | 8.44 | 22.3 | 12.7 | 29.3 | 28 | 60 | 295 | 580 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.5 | 30.1 | 6.48 | 31.1 | 2.59 | 7.06 | 4.32 | 8.72 | 13.2 | 27.4 | 110 | 180 |
        | Go2 | 6.78 | 34.9 | 7.79 | 35.9 | 2.37 | 6.57 | 3.99 | 8.13 | 13.6 | 29.8 | 103 | 213 |
        | G1 | 12.4 | 73.4 | 13.4 | 74.3 | 5.03 | 12.8 | 7.26 | 16.7 | 18.9 | 38.9 | 165 | 332 |
        | Talos | 23.2 | 144 | 24.3 | 145 | 8.45 | 22.3 | 12.7 | 29.3 | 28.7 | 60 | 295 | 580 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 8.14 | 2.11 | 1.89 | 21.5 | 3 | 1.88 | 8.96 | 3.38 | 3.48 | 22.8 | 4.78 | 3.51 | 38.6 | 4.96 | 3.14 | 35.4 | 7.02 | 5.94 | 61.5 | 30.3 | 36 | 581 | 477 | 519 |
    | Go2 | 9.86 | 2.36 | 2.14 | 25.7 | 3.68 | 2.21 | 10.9 | 4.03 | 4.11 | 26.8 | 5.94 | 4.1 | 50.4 | 6.66 | 3.46 | 45.3 | 8.36 | 6.94 | 82.8 | 30.7 | 38 | 1,615 | 948 | 928 |
    | G1 | 22.2 | 6.77 | 4.27 | 58.5 | 7.24 | 4.6 | 23.6 | 7.65 | 7.36 | 55.9 | 10.1 | 10.3 | 99.8 | 13.4 | 6.9 | 91.2 | 15 | 11.1 | 178 | 36.3 | 45.2 | 1,214 | 1,353 | 1,485 |
    | Talos | 44.7 | 9.66 | 6.96 | 105 | 14.4 | 8.27 | 46.7 | 11.5 | 11.2 | 101 | 17.3 | 12.3 | 198 | 25.5 | 13.2 | 179 | 28.2 | 18.4 | 449 | 68 | 61.5 | 2,091 | 2,141 | 2,610 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.72 | 30.7 | 6.85 | 31.8 | 2.86 | 8.15 | 4.54 | 9.32 | 11.5 | 26.7 | 166 | 201 |
    | Go2 | 7.12 | 35.5 | 8.31 | 36.5 | 2.79 | 7.59 | 4.39 | 9.11 | 13.5 | 29.5 | 175 | 255 |
    | G1 | 13.8 | 75.7 | 15.1 | 76.5 | 8.15 | 17.8 | 8.26 | 19 | 20.6 | 59 | 271 | 387 |
    | Talos | 25.2 | 147 | 26.4 | 147 | 18.3 | 64.4 | 14.2 | 83.7 | 38.1 | 116 | 550 | 765 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.74 | 30.7 | 6.87 | 31.8 | 2.87 | 8.16 | 4.55 | 9.33 | 11.8 | 27 | 166 | 202 |
        | Go2 | 7.14 | 35.5 | 8.32 | 36.5 | 2.8 | 7.59 | 4.4 | 9.13 | 13.8 | 29.8 | 175 | 255 |
        | G1 | 13.8 | 75.7 | 15.2 | 76.6 | 8.16 | 17.8 | 8.27 | 19 | 21 | 59.3 | 271 | 387 |
        | Talos | 25.2 | 147 | 26.4 | 147 | 18.3 | 64.4 | 14.2 | 83.8 | 38.4 | 116 | 551 | 765 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 275 | 60.7 | 62.7 | 671 | 90.4 | 50.1 | 273 | 86.9 | 78.1 | 709 | 113 | 103 | 1,235 | 158 | 76 | 1,115 | 202 | 154 | 2,607 | 924 | 1,096 | 6,517 | 10,903 |
    | Go2 | 328 | 92.5 | 50 | 798 | 104 | 58.5 | 341 | 95.8 | 91 | 828 | 134 | 102 | 1,603 | 205 | 97.2 | 1,480 | 284 | 186 | 3,934 | 956 | 1,147 | - | - |
    | G1 | 734 | 195 | 118 | 1,739 | 224 | 123 | 767 | 206 | 138 | 1,737 | 280 | 176 | 3,254 | 409 | 200 | 2,992 | 601 | 423 | 9,757 | 1,445 | 1,366 | - | - |
    | Talos | 1,460 | 284 | 173 | 3,394 | 424 | 233 | 1,501 | 350 | 250 | 3,453 | 654 | 583 | 6,410 | 807 | 389 | 5,894 | 1,082 | 874 | - | 6,120 | 4,628 | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 12 | 54.4 | 13.1 | 52.2 | 24.9 | 139 | 45.7 | 159 | 47.7 | 340 | 318 | 470 |
    | Go2 | 15.4 | 62.8 | 16.6 | 60.3 | 27.6 | 150 | 34 | 152 | 56.6 | 412 | 492 | 827 |
    | G1 | 50.1 | 135 | 51.2 | 138 | 95.5 | 303 | 99.8 | 466 | 127 | 1,067 | 805 | 1,326 |
    | Talos | 171 | 262 | 174 | 257 | 310 | 1,656 | 335 | 2,350 | 300 | 2,407 | 1,578 | 2,442 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 12 | 54.4 | 13.2 | 52.2 | 25 | 139 | 45.7 | 159 | 48.1 | 340 | 318 | 471 |
        | Go2 | 15.4 | 63 | 16.6 | 60.4 | 27.6 | 150 | 34.1 | 152 | 56.9 | 412 | 492 | 830 |
        | G1 | 50.1 | 135 | 51.3 | 138 | 95.5 | 303 | 99.9 | 466 | 128 | 1,072 | 806 | 1,326 |
        | Talos | 171 | 262 | 174 | 257 | 310 | 1,656 | 335 | 2,350 | 301 | 2,412 | 1,578 | 2,441 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.254 | - | - | 0.166 | - | - | 0.704 | - | - | 0.622 | - | - | 0.304 | - | - | 0.742 | - | - | 0.669 | - | - | 165 | - | - | 5.49 | 30.1 | 6.48 | 31.1 | 2.58 | 7.06 | 4.31 | 8.71 | 12.9 | 27.1 | 110 | 180 |
        | 16 | 1.05 | 0.527 | 0.629 | 2.64 | 1.97 | 0.971 | 1.58 | 1.11 | 1.18 | 3.21 | 1.54 | 1.64 | 4.86 | 3.15 | 3.77 | 4.87 | 2.49 | 3.37 | 7.44 | 4.19 | 5.22 | 235 | 213 | 194 | 5.61 | 30.4 | 6.63 | 31.4 | 2.65 | 7.48 | 4.54 | 8.96 | 10.2 | 18 | 122 | 156 |
        | 64 | 4.09 | 1.08 | 1.05 | 10.9 | 1.56 | 1.19 | 4.72 | 2.12 | 2.1 | 11.6 | 2.77 | 2.2 | 19.3 | 2.71 | 1.71 | 18 | 4.52 | 4.54 | 30.9 | 15.5 | 18.7 | 386 | 335 | 350 | 5.67 | 30.5 | 6.72 | 31.5 | 2.7 | 7.61 | 4.6 | 9.02 | 10.6 | 21.3 | 148 | 182 |
        | 128 | 8.14 | 2.11 | 1.89 | 21.5 | 3 | 1.88 | 8.96 | 3.38 | 3.48 | 22.8 | 4.78 | 3.51 | 38.6 | 4.96 | 3.14 | 35.4 | 7.02 | 5.94 | 61.5 | 30.3 | 36 | 581 | 477 | 519 | 5.72 | 30.7 | 6.85 | 31.8 | 2.86 | 8.15 | 4.54 | 9.32 | 11.5 | 26.7 | 166 | 201 |
        | 200 | 13.1 | 2.98 | 2.33 | 32.9 | 4.71 | 2.96 | 13.9 | 4.75 | 4.3 | 34 | 7.26 | 5.76 | 61.2 | 8.62 | 4.62 | 54.6 | 9.94 | 7.98 | 98.3 | 46.1 | 57.3 | 995 | 548 | 597 | 5.77 | 30.8 | 6.97 | 31.8 | 3.12 | 9.66 | 6.63 | 16.1 | 12.7 | 31.6 | 171 | 210 |
        | 512 | 33.6 | 7.78 | 5.55 | 93.9 | 11.5 | 6.83 | 34.4 | 9.04 | 7.37 | 88.9 | 17 | 11.3 | 156 | 20.1 | 10.2 | 140 | 22.7 | 15.4 | 250 | 107 | 139 | 2,468 | 1,240 | 1,667 | 5.82 | 30.9 | 6.89 | 31.8 | 5.28 | 23.6 | 8.61 | 23.9 | 16.8 | 59.7 | 183 | 234 |
        | 1,024 | 66.9 | 15.3 | 10.9 | 174 | 22.4 | 12.7 | 69.1 | 18.6 | 16.5 | 171 | 28.8 | 20.2 | 312 | 39.6 | 19.7 | 280 | 43.8 | 37.3 | 533 | 232 | 271 | 5,363 | 2,115 | 3,212 | 5.85 | 30.9 | 6.86 | 31.9 | 7.81 | 39.3 | 14.2 | 45.2 | 20.1 | 102 | 201 | 268 |
        | 2,000 | 127 | 29.1 | 21.5 | 329 | 44.8 | 24.6 | 133 | 33.2 | 28.1 | 342 | 78.7 | 36.3 | 604 | 77.7 | 37.4 | 547 | 131 | 106 | 1,190 | 450 | 542 | 10,871 | 3,537 | 5,766 | 8.63 | 43.4 | 9.79 | 44.5 | 13.5 | 70.6 | 24.4 | 81 | 30.7 | 183 | 243 | 328 |
        | 4,096 | 275 | 60.7 | 62.7 | 671 | 90.4 | 50.1 | 273 | 86.9 | 78.1 | 709 | 113 | 103 | 1,235 | 158 | 76 | 1,115 | 202 | 154 | 2,607 | 924 | 1,096 | - | 6,517 | 10,903 | 12 | 54.4 | 13.1 | 52.2 | 24.9 | 139 | 45.7 | 159 | 47.7 | 340 | 318 | 470 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.325 | - | - | 0.194 | - | - | 0.769 | - | - | 0.661 | - | - | 0.396 | - | - | 0.817 | - | - | 0.783 | - | - | 199 | - | - | 6.77 | 34.9 | 7.77 | 35.9 | 2.37 | 6.56 | 3.98 | 8.12 | 13.2 | 29.5 | 103 | 213 |
        | 16 | 1.27 | 0.63 | 1.04 | 3.11 | 0.857 | 1.09 | 1.81 | 1.33 | 1.39 | 3.72 | 1.72 | 1.93 | 6.28 | 1.74 | 1.44 | 6.13 | 2.61 | 3.51 | 10.2 | 4.27 | 5.35 | 389 | 314 | 306 | 6.98 | 35.1 | 7.99 | 36.1 | 2.46 | 6.68 | 4.19 | 8.33 | 11.1 | 20.1 | 124 | 191 |
        | 64 | 5.14 | 1.25 | 1.15 | 12.9 | 1.87 | 1.15 | 5.8 | 2.57 | 2.29 | 13.3 | 3.14 | 2.42 | 25.2 | 3.34 | 1.75 | 22.8 | 5.16 | 4.95 | 42.3 | 14.5 | 17.4 | 928 | 602 | 578 | 7.05 | 35.2 | 8.15 | 36.3 | 2.56 | 6.98 | 4.37 | 8.81 | 11.9 | 24.2 | 152 | 217 |
        | 128 | 9.86 | 2.36 | 2.14 | 25.7 | 3.68 | 2.21 | 10.9 | 4.03 | 4.11 | 26.8 | 5.94 | 4.1 | 50.4 | 6.66 | 3.46 | 45.3 | 8.36 | 6.94 | 82.8 | 30.7 | 38 | 1,615 | 948 | 928 | 7.12 | 35.5 | 8.31 | 36.5 | 2.79 | 7.59 | 4.39 | 9.11 | 13.5 | 29.5 | 175 | 255 |
        | 200 | 16.5 | 3.56 | 2.84 | 40.4 | 5.94 | 3.5 | 16.5 | 5.72 | 6.21 | 41.4 | 8.43 | 7.29 | 78.7 | 11.2 | 5.85 | 71.1 | 12.1 | 9.36 | 133 | 45.4 | 60.8 | 2,406 | 1,139 | 1,104 | 7.14 | 35.5 | 8.31 | 36.5 | 3.18 | 13.8 | 4.52 | 15.7 | 13.9 | 37.3 | 182 | 264 |
        | 512 | 42 | 8.37 | 6.37 | 103 | 13.9 | 7.92 | 42.7 | 11 | 11 | 105 | 18.6 | 14.2 | 201 | 25.8 | 13.1 | 180 | 28.8 | 18.4 | 346 | 109 | 149 | 7,273 | 2,408 | 2,322 | 7.21 | 35.6 | 8.23 | 36.5 | 5.35 | 22 | 7.6 | 22.9 | 18.4 | 68.9 | 200 | 304 |
        | 1,024 | 83.7 | 17.2 | 12.6 | 206 | 27.1 | 14.9 | 83.6 | 23 | 17.9 | 209 | 34.9 | 23.2 | 401 | 51.4 | 24.7 | 360 | 81 | 87.6 | 758 | 241 | 293 | 15,129 | 5,720 | 5,838 | 7.24 | 50.2 | 8.26 | 46.8 | 8.49 | 42.1 | 11.2 | 43.1 | 22.5 | 118 | 235 | 370 |
        | 2,000 | 157 | 32.4 | 23.5 | 395 | 51 | 28.8 | 167 | 66.6 | 35.3 | 429 | 90.1 | 49.3 | 784 | 101 | 47.8 | 701 | 158 | 108 | 1,659 | 461 | 572 | - | 10,277 | 10,113 | 10.8 | 50.5 | 11.9 | 51.7 | 14.5 | 75.7 | 18.6 | 77.1 | 35.6 | 211 | 312 | 504 |
        | 4,096 | 328 | 92.5 | 50 | 798 | 104 | 58.5 | 341 | 95.8 | 91 | 828 | 134 | 102 | 1,603 | 205 | 97.2 | 1,480 | 284 | 186 | 3,934 | 956 | 1,147 | - | - | - | 15.4 | 62.8 | 16.6 | 60.3 | 27.6 | 150 | 34 | 152 | 56.6 | 412 | 492 | 827 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.686 | - | - | 0.415 | - | - | 1.14 | - | - | 0.881 | - | - | 0.779 | - | - | 1.19 | - | - | 1.55 | - | - | 318 | - | - | 12.4 | 73.4 | 13.3 | 74.3 | 5.02 | 12.8 | 7.25 | 16.7 | 18.5 | 38.6 | 165 | 333 |
        | 16 | 2.71 | 1.81 | 1.83 | 6.66 | 2.02 | 2.19 | 3.48 | 2.4 | 2.45 | 7.73 | 2.82 | 3.18 | 12.8 | 3.18 | 3.03 | 12.1 | 3.52 | 3.96 | 21.6 | 5.15 | 6.09 | 469 | 479 | 481 | 13.3 | 74.4 | 14.3 | 75.4 | 6.57 | 14.4 | 7.65 | 17.1 | 16.8 | 40.3 | 194 | 292 |
        | 64 | 11.2 | 3.66 | 2.06 | 26 | 3.74 | 2.35 | 12.2 | 5.18 | 3.86 | 26.5 | 5.33 | 4 | 50.8 | 6.63 | 4.06 | 45.6 | 8.47 | 6.83 | 90.1 | 19.1 | 22.9 | 786 | 851 | 908 | 13.5 | 74.8 | 14.6 | 75.9 | 7.22 | 16 | 7.73 | 17.8 | 19.7 | 49.6 | 238 | 344 |
        | 128 | 22.2 | 6.77 | 4.27 | 58.5 | 7.24 | 4.6 | 23.6 | 7.65 | 7.36 | 55.9 | 10.1 | 10.3 | 99.8 | 13.4 | 6.9 | 91.2 | 15 | 11.1 | 178 | 36.3 | 45.2 | 1,214 | 1,353 | 1,485 | 13.8 | 75.7 | 15.1 | 76.5 | 8.15 | 17.8 | 8.26 | 19 | 20.6 | 59 | 271 | 387 |
        | 200 | 34.5 | 10.2 | 6.22 | 84 | 11.9 | 6.97 | 36.2 | 10.8 | 8.84 | 86 | 15.5 | 12 | 157 | 22.4 | 11.8 | 145 | 22.7 | 15.8 | 287 | 55.6 | 72.2 | 1,702 | 1,616 | 1,768 | 14.2 | 75.9 | 15.3 | 76.6 | 9.18 | 21.4 | 8.82 | 34.5 | 22.5 | 83.2 | 283 | 403 |
        | 512 | 90.2 | 25.3 | 14.7 | 230 | 28.7 | 16.7 | 93.2 | 27.2 | 18.8 | 221 | 64.5 | 36.6 | 404 | 51.6 | 26.3 | 366 | 79.5 | 86.7 | 800 | 150 | 174 | 4,508 | 3,613 | 5,969 | 14.4 | 104 | 15.3 | 97.8 | 16 | 51.4 | 15.4 | 66.2 | 30.7 | 160 | 310 | 464 |
        | 1,024 | 175 | 49.2 | 28.3 | 443 | 57.5 | 31.5 | 185 | 56.3 | 58.5 | 450 | 91.6 | 80 | 811 | 102 | 51.2 | 726 | 160 | 120 | 1,753 | 282 | 344 | 10,387 | 8,285 | 9,441 | 22.2 | 104 | 23.1 | 97.9 | 27.5 | 85.5 | 28.2 | 129 | 43.1 | 291 | 368 | 589 |
        | 2,000 | 352 | 112 | 65.7 | 848 | 110 | 60.7 | 361 | 102 | 84.8 | 846 | 132 | 96.1 | 1,560 | 200 | 99 | 1,466 | 288 | 203 | 3,722 | 577 | 669 | - | 14,730 | 15,670 | 31.3 | 105 | 32.8 | 106 | 47 | 154 | 49 | 229 | 69.3 | 553 | 506 | 814 |
        | 4,096 | 734 | 195 | 118 | 1,739 | 224 | 123 | 767 | 206 | 138 | 1,737 | 280 | 176 | 3,254 | 409 | 200 | 2,992 | 601 | 423 | 9,757 | 1,445 | 1,366 | - | - | - | 50.1 | 135 | 51.2 | 138 | 95.5 | 303 | 99.8 | 466 | 127 | 1,067 | 805 | 1,326 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.39 | - | - | 0.823 | - | - | 1.84 | - | - | 1.24 | - | - | 1.53 | - | - | 1.86 | - | - | 3.73 | - | - | 604 | - | - | 23.2 | 144 | 24.3 | 145 | 8.44 | 22.3 | 12.7 | 29.3 | 28 | 60 | 295 | 580 |
        | 16 | 5.66 | 2.52 | 3.12 | 13.2 | 3.52 | 4.38 | 6.51 | 3.43 | 3.63 | 13.4 | 4.72 | 5.57 | 25 | 6.52 | 6.21 | 22.7 | 5.11 | 4.94 | 52.9 | 11.7 | 8.35 | 815 | 797 | 877 | 24.2 | 145 | 25.5 | 146 | 9.41 | 22.8 | 13.3 | 29.9 | 31.5 | 73.3 | 349 | 514 |
        | 64 | 23 | 5.13 | 3.52 | 54.8 | 7.33 | 4.19 | 23.7 | 6.56 | 6.73 | 53.3 | 9.56 | 7.45 | 97.6 | 12.9 | 6.6 | 89.2 | 14.6 | 10.9 | 215 | 32.4 | 31.1 | 1,375 | 1,343 | 1,605 | 24.8 | 146 | 26 | 147 | 10.2 | 42.9 | 13.6 | 56.5 | 34.4 | 91.3 | 451 | 628 |
        | 128 | 44.7 | 9.66 | 6.96 | 105 | 14.4 | 8.27 | 46.7 | 11.5 | 11.2 | 101 | 17.3 | 12.3 | 198 | 25.5 | 13.2 | 179 | 28.2 | 18.4 | 449 | 68 | 61.5 | 2,091 | 2,141 | 2,610 | 25.2 | 147 | 26.4 | 147 | 18.3 | 64.4 | 14.2 | 83.7 | 38.1 | 116 | 550 | 765 |
        | 200 | 71.5 | 14.8 | 9.93 | 162 | 22.7 | 13.1 | 75.3 | 18.4 | 19.2 | 158 | 27.7 | 19.1 | 309 | 43.7 | 23.4 | 285 | 43.7 | 28.4 | 736 | 93.8 | 100 | 2,971 | 2,518 | 3,394 | 25.5 | 147 | 26.5 | 148 | 25.6 | 103 | 25.3 | 137 | 41.4 | 170 | 572 | 795 |
        | 512 | 180 | 35.9 | 25.3 | 425 | 53.9 | 31.3 | 190 | 55.9 | 60.8 | 420 | 63.8 | 78.9 | 789 | 106 | 51.6 | 730 | 158 | 114 | 2,075 | 241 | 216 | 8,643 | 5,918 | 10,094 | 42 | 200 | 43.3 | 188 | 48.5 | 220 | 48.2 | 301 | 58 | 327 | 619 | 919 |
        | 1,024 | 365 | 72.9 | 65.7 | 861 | 107 | 59.3 | 373 | 93.3 | 86.5 | 830 | 126 | 99.1 | 1,576 | 205 | 99.9 | 1,440 | 253 | 177 | 4,641 | 539 | 427 | 18,995 | 10,279 | - | 60.1 | 199 | 61.4 | 189 | 86.2 | 432 | 93.5 | 594 | 88 | 618 | 737 | 1,147 |
        | 2,000 | 710 | 138 | 97 | 1,656 | 210 | 115 | 726 | 167 | 117 | 1,631 | 253 | 233 | 3,088 | 397 | 193 | 2,877 | 542 | 375 | 10,569 | 1,714 | 1,109 | - | - | - | 96.2 | 218 | 97.8 | 219 | 161 | 812 | 168 | 1,147 | 148 | 1,142 | 989 | 1,557 |
        | 4,096 | 1,460 | 284 | 173 | 3,394 | 424 | 233 | 1,501 | 350 | 250 | 3,453 | 654 | 583 | 6,410 | 807 | 389 | 5,894 | 1,082 | 874 | - | 6,120 | 4,628 | - | - | - | 171 | 262 | 174 | 257 | 310 | 1,656 | 335 | 2,350 | 300 | 2,407 | 1,578 | 2,442 |

<!-- bench:end problem-sim -->

## Floating-base simulation with contacts (`sim_contacts`)

<!-- bench:begin problem-sim_contacts -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|
    | Go2 | 0.739 | 0.599 | 1.31 | 1.11 | 0.842 | 1.56 |
    | G1 | 1.24 | 0.921 | 1.83 | 1.46 | 0.959 | 1.64 |
    | Talos | 2.3 | 1.53 | 2.85 | 2.05 | 1.67 | 2.32 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
    |---|---:|---:|---:|---:|
    | Go2 | 15.5 | 89.7 | 17.3 | 91.4 |
    | G1 | 23.6 | 142 | 25.3 | 144 |
    | Talos | 40.8 | 256 | 42.6 | 256 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|
        | Go2 | 15.5 | 89.8 | 17.3 | 91.4 |
        | G1 | 23.5 | 143 | 25.3 | 144 |
        | Talos | 40.9 | 256 | 42.6 | 256 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 23.8 | 5.64 | 4.8 | 73.6 | 10.1 | 5.6 | 25.6 | 7.99 | 6.86 | 75.2 | 13.4 | 8.64 | 110 | 14.3 | 8.1 | 155 |
    | G1 | 39.4 | 10.1 | 7.08 | 119 | 15.6 | 8.87 | 41.5 | 12.4 | 9.49 | 120 | 24.3 | 13.5 | 127 | 15.7 | 8.36 | 168 |
    | Talos | 76.8 | 14.8 | 11.5 | 205 | 26.2 | 14.6 | 78.4 | 19.8 | 16.6 | 205 | 31.3 | 20.5 | 212 | 27.5 | 14.6 | 259 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
    |---|---:|---:|---:|---:|
    | Go2 | 34.2 | 110 | 28.7 | 107 |
    | G1 | 59.9 | 178 | 48.1 | 171 |
    | Talos | 109 | 326 | 89.7 | 311 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|
        | Go2 | 34.2 | 110 | 28.7 | 107 |
        | G1 | 60 | 178 | 48.1 | 171 |
        | Talos | 110 | 326 | 89.7 | 311 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 772 | 161 | 110 | 2,336 | 308 | 163 | 798 | 220 | 162 | 2,390 | 357 | 221 | 3,585 | 438 | 237 | 4,989 |
    | G1 | 1,320 | 286 | 200 | 3,768 | 480 | 258 | 1,315 | 345 | 260 | 3,813 | 574 | 355 | 3,890 | 495 | 252 | 5,413 |
    | Talos | 2,443 | 437 | 300 | 6,705 | 819 | 436 | 2,554 | 526 | 402 | 6,547 | 1,019 | 722 | 6,824 | 868 | 440 | 8,214 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
    |---|---:|---:|---:|---:|
    | Go2 | 62 | 138 | 54.8 | 129 |
    | G1 | 108 | 226 | 95.7 | 212 |
    | Talos | 204 | 434 | 181 | 412 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|
        | Go2 | 62 | 138 | 54.9 | 129 |
        | G1 | 108 | 226 | 95.8 | 212 |
        | Talos | 204 | 434 | 181 | 412 |


=== "Batch sweep"

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.739 | - | - | 0.599 | - | - | 1.31 | - | - | 1.11 | - | - | 0.842 | - | - | 1.56 | 15.5 | 89.7 | 17.3 | 91.4 |
        | 16 | 2.95 | 1.51 | 2.5 | 9.1 | 2.67 | 2.94 | 3.74 | 2.45 | 2.26 | 9.95 | 3.66 | 3.84 | 13.8 | 3.54 | 3.96 | 19.9 | 17.1 | 95.6 | 18.6 | 97.3 |
        | 64 | 12 | 3.1 | 2.85 | 36.9 | 5.02 | 3.12 | 13.3 | 4.41 | 4.15 | 37.1 | 6.85 | 5 | 53.6 | 7.09 | 4.16 | 77.8 | 30 | 108 | 27.7 | 105 |
        | 128 | 23.8 | 5.64 | 4.8 | 73.6 | 10.1 | 5.6 | 25.6 | 7.99 | 6.86 | 75.2 | 13.4 | 8.64 | 110 | 14.3 | 8.1 | 155 | 34.2 | 110 | 28.7 | 107 |
        | 200 | 37.4 | 8.76 | 6.46 | 115 | 17.1 | 9.87 | 39.2 | 11.2 | 9 | 117 | 20 | 16.7 | 167 | 24 | 14 | 246 | 35.1 | 111 | 29.4 | 107 |
        | 512 | 98.8 | 20.5 | 15 | 295 | 39.7 | 21.2 | 101 | 26.8 | 20.7 | 300 | 76.3 | 57.7 | 435 | 56.4 | 31.4 | 613 | 36.1 | 113 | 28.4 | 106 |
        | 1,024 | 192 | 42.8 | 30 | 587 | 80.4 | 42.9 | 199 | 50.3 | 38.5 | 599 | 96.8 | 81.8 | 874 | 112 | 61 | 1,251 | 35.7 | 113 | 28.1 | 106 |
        | 2,000 | 374 | 80 | 55.7 | 1,179 | 151 | 79.8 | 392 | 104 | 75.4 | 1,170 | 172 | 112 | 1,774 | 215 | 117 | 2,467 | 36.3 | 113 | 38.4 | 115 |
        | 4,096 | 772 | 161 | 110 | 2,336 | 308 | 163 | 798 | 220 | 162 | 2,390 | 357 | 221 | 3,585 | 438 | 237 | 4,989 | 62 | 138 | 54.8 | 129 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.24 | - | - | 0.921 | - | - | 1.83 | - | - | 1.46 | - | - | 0.959 | - | - | 1.64 | 23.6 | 142 | 25.3 | 144 |
        | 16 | 5.09 | 2.42 | 3.38 | 14.8 | 3.94 | 4.43 | 5.75 | 3.43 | 3.61 | 15.4 | 5.29 | 5.79 | 15.2 | 4.14 | 4.28 | 21.4 | 28.8 | 156 | 31 | 157 |
        | 64 | 20.1 | 4.94 | 3.9 | 58.6 | 8.05 | 4.47 | 21.6 | 6.59 | 5.57 | 60.6 | 10.5 | 7.14 | 60.9 | 8.04 | 4.24 | 84.5 | 50.6 | 175 | 45.9 | 168 |
        | 128 | 39.4 | 10.1 | 7.08 | 119 | 15.6 | 8.87 | 41.5 | 12.4 | 9.49 | 120 | 24.3 | 13.5 | 127 | 15.7 | 8.36 | 168 | 59.9 | 178 | 48.1 | 171 |
        | 200 | 63.1 | 15.4 | 10.2 | 186 | 26.3 | 15.2 | 64.9 | 19.9 | 17.6 | 186 | 31.2 | 50.7 | 190 | 27.1 | 15.7 | 261 | 59.5 | 178 | 48.2 | 171 |
        | 512 | 164 | 36.8 | 22 | 474 | 63.3 | 33.7 | 164 | 44.7 | 31.6 | 476 | 97.2 | 79.3 | 485 | 62.6 | 32.4 | 670 | 62.6 | 182 | 47 | 171 |
        | 1,024 | 318 | 75 | 44 | 957 | 123 | 66.3 | 327 | 92.7 | 62.9 | 952 | 141 | 99.3 | 969 | 123 | 64.6 | 1,362 | 62.5 | 181 | 48.6 | 170 |
        | 2,000 | 627 | 144 | 86 | 1,849 | 237 | 126 | 644 | 195 | 123 | 1,867 | 283 | 167 | 1,902 | 248 | 124 | 2,630 | 62.8 | 183 | 65.3 | 185 |
        | 4,096 | 1,320 | 286 | 200 | 3,768 | 480 | 258 | 1,315 | 345 | 260 | 3,813 | 574 | 355 | 3,890 | 495 | 252 | 5,413 | 108 | 226 | 95.7 | 212 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.3 | - | - | 1.53 | - | - | 2.85 | - | - | 2.05 | - | - | 1.67 | - | - | 2.32 | 40.8 | 256 | 42.6 | 256 |
        | 16 | 10.1 | 3.61 | 5.23 | 25.3 | 6.59 | 7.5 | 10.3 | 4.59 | 4.58 | 26.2 | 8.31 | 9.28 | 26.6 | 7.06 | 7.33 | 32.6 | 57.5 | 287 | 59.9 | 288 |
        | 64 | 43.9 | 7.37 | 5.99 | 102 | 13.3 | 7.72 | 39.2 | 9.68 | 7.75 | 103 | 16.7 | 14.1 | 106 | 13.9 | 7.22 | 129 | 94.1 | 320 | 85.6 | 305 |
        | 128 | 76.8 | 14.8 | 11.5 | 205 | 26.2 | 14.6 | 78.4 | 19.8 | 16.6 | 205 | 31.3 | 20.5 | 212 | 27.5 | 14.6 | 259 | 109 | 326 | 89.7 | 311 |
        | 200 | 119 | 23.5 | 15.6 | 317 | 44.2 | 25.5 | 123 | 28.8 | 22.8 | 316 | 71.2 | 32.4 | 335 | 47.2 | 27.1 | 403 | 110 | 327 | 90.5 | 312 |
        | 512 | 302 | 58.2 | 35.6 | 812 | 103 | 56.9 | 311 | 70.5 | 52.5 | 826 | 118 | 102 | 853 | 109 | 55.8 | 1,028 | 113 | 333 | 89.9 | 311 |
        | 1,024 | 598 | 112 | 71.2 | 1,621 | 207 | 112 | 613 | 150 | 101 | 1,633 | 238 | 144 | 1,727 | 222 | 113 | 2,059 | 115 | 341 | 89.6 | 315 |
        | 2,000 | 1,241 | 212 | 144 | 3,331 | 399 | 213 | 1,223 | 278 | 219 | 3,190 | 470 | 284 | 3,350 | 425 | 216 | 4,015 | 120 | 340 | 122 | 345 |
        | 4,096 | 2,443 | 437 | 300 | 6,705 | 819 | 436 | 2,554 | 526 | 402 | 6,547 | 1,019 | 722 | 6,824 | 868 | 440 | 8,214 | 204 | 434 | 181 | 412 |

<!-- bench:end problem-sim_contacts -->

## Domain-randomized simulation (`sim_dr`)

<!-- bench:begin problem-sim_dr -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.251 | 0.163 | 0.714 | 0.609 | 0.302 | 0.812 | 0.679 |
    | Go2 | 0.316 | 0.194 | 0.761 | 0.646 | 0.4 | 0.881 | 0.79 |
    | G1 | 0.688 | 0.425 | 1.13 | 0.854 | 0.785 | 1.32 | 1.65 |
    | Talos | 1.36 | 0.822 | 1.88 | 1.28 | 1.52 | 2.11 | 3.71 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 5.31 | 31.1 | 6.27 | 32 | 12.9 | 27.1 |
    | Go2 | 6.52 | 36.2 | 7.53 | 37 | 13.3 | 29.5 |
    | G1 | 11.9 | 75.7 | 13 | 76.3 | 18.5 | 38.6 |
    | Talos | 22.4 | 148 | 23.4 | 148 | 28.5 | 59.6 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 5.32 | 31.1 | 6.28 | 32 | 13.3 | 27.4 |
        | Go2 | 6.52 | 36.2 | 7.53 | 37.1 | 13.6 | 29.8 |
        | G1 | 11.9 | 75.7 | 13 | 76.3 | 18.9 | 38.9 |
        | Talos | 22.4 | 148 | 23.4 | 148 | 28.8 | 60.1 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 8.22 | 1.98 | 1.81 | 21.7 | 2.96 | 1.74 | 9.07 | 3.28 | 2.91 | 22.3 | 4.78 | 3.74 | 39.2 | 5.2 | 2.82 | 62.7 | 60.6 | 31.3 | 35.2 |
    | Go2 | 10.3 | 2.52 | 2.14 | 25.6 | 3.57 | 2.16 | 11 | 3.74 | 3.67 | 26.8 | 5.68 | 4.08 | 50.3 | 6.66 | 3.63 | 72.9 | 82.6 | 31.5 | 36.9 |
    | G1 | 22.4 | 6.66 | 4.14 | 53 | 7.16 | 4.44 | 23.4 | 8.04 | 7.36 | 59.1 | 10.6 | 10.2 | 100 | 13 | 6.73 | 130 | 180 | 35.4 | 44.5 |
    | Talos | 45.7 | 9.63 | 6.9 | 103 | 13.4 | 8.38 | 49.1 | 12 | 11.9 | 121 | 16.7 | 12.4 | 197 | 25.2 | 12.8 | 235 | 446 | 73.4 | 61.7 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 5.52 | 31.7 | 6.66 | 32.6 | 11.5 | 27.6 |
    | Go2 | 6.87 | 36.7 | 8.06 | 37.6 | 13.5 | 30.7 |
    | G1 | 13.4 | 78 | 14.6 | 78.5 | 20.9 | 60.6 |
    | Talos | 24.3 | 151 | 25.6 | 152 | 37.7 | 119 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 5.53 | 31.7 | 6.67 | 32.6 | 11.8 | 28 |
        | Go2 | 6.88 | 36.7 | 8.07 | 37.6 | 13.8 | 31.1 |
        | G1 | 13.4 | 78 | 14.6 | 78.5 | 21.2 | 61 |
        | Talos | 24.3 | 151 | 25.6 | 152 | 38 | 120 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 272 | 55.8 | 41.7 | 711 | 88.6 | 49.4 | 281 | 88.6 | 75.9 | 1,140 | 162 | 98.7 | 1,240 | 159 | 76.2 | 2,030 | 2,635 | 927 | 1,085 |
    | Go2 | 341 | 66.7 | 49.2 | 831 | 108 | 58.1 | 348 | 95.7 | 79.7 | 1,391 | 226 | 150 | 1,606 | 205 | 96.8 | 2,393 | 3,945 | 949 | 1,160 |
    | G1 | 723 | 184 | 114 | 1,675 | 217 | 122 | 767 | 212 | 141 | 2,442 | 424 | 321 | 3,235 | 410 | 200 | 4,360 | 9,975 | 1,510 | 1,362 |
    | Talos | 1,545 | 294 | 175 | 3,334 | 422 | 234 | 1,572 | 363 | 252 | 4,377 | 780 | 595 | 6,313 | 801 | 386 | 7,907 | - | 6,409 | 4,929 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 13.6 | 51.2 | 14.8 | 48.4 | 46.3 | 364 |
    | Go2 | 18.3 | 58.7 | 19.4 | 55.8 | 55 | 449 |
    | G1 | 57.2 | 126 | 58.8 | 121 | 126 | 1,142 |
    | Talos | 179 | 242 | 182 | 228 | 301 | 2,604 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 13.6 | 51.3 | 14.8 | 48.5 | 46.7 | 365 |
        | Go2 | 18.3 | 58.7 | 19.4 | 55.9 | 55.4 | 450 |
        | G1 | 57.3 | 126 | 58.9 | 121 | 127 | 1,148 |
        | Talos | 179 | 242 | 182 | 228 | 302 | 2,605 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.251 | - | - | 0.163 | - | - | 0.714 | - | - | 0.609 | - | - | 0.302 | - | - | 0.812 | 0.679 | - | - | 5.31 | 31.1 | 6.27 | 32 | 12.9 | 27.1 |
        | 16 | 1.03 | 0.562 | 0.987 | 2.67 | 0.694 | 0.871 | 1.55 | 1.18 | 1.23 | 3.28 | 1.52 | 1.67 | 4.83 | 1.24 | 1.14 | 8.22 | 7.37 | 4.44 | 4.79 | 5.38 | 31.4 | 6.43 | 32.3 | 9.83 | 18 |
        | 64 | 4.19 | 1.05 | 1.03 | 10.8 | 1.38 | 0.933 | 4.74 | 2.23 | 2.05 | 11.7 | 2.78 | 2.15 | 19.4 | 2.76 | 1.24 | 31.4 | 30.5 | 15.9 | 18.6 | 5.46 | 31.4 | 6.53 | 32.4 | 10.6 | 21.7 |
        | 128 | 8.22 | 1.98 | 1.81 | 21.7 | 2.96 | 1.74 | 9.07 | 3.28 | 2.91 | 22.3 | 4.78 | 3.74 | 39.2 | 5.2 | 2.82 | 62.7 | 60.6 | 31.3 | 35.2 | 5.52 | 31.7 | 6.66 | 32.6 | 11.5 | 27.6 |
        | 200 | 12.9 | 3.12 | 2.37 | 32.8 | 4.99 | 2.98 | 13.9 | 4.9 | 4.11 | 35.7 | 7.26 | 5.6 | 60.4 | 8.59 | 4.86 | 97.6 | 96.7 | 48.3 | 55.9 | 5.58 | 31.7 | 6.76 | 32.6 | 12.7 | 32.8 |
        | 512 | 33.3 | 7.38 | 5.54 | 90.2 | 11.8 | 6.72 | 35.3 | 9.18 | 9.88 | 97.3 | 15.3 | 12.1 | 155 | 20.1 | 10.2 | 250 | 250 | 111 | 129 | 5.68 | 31.9 | 6.78 | 32.7 | 16.8 | 63.1 |
        | 1,024 | 67.3 | 14.4 | 10.8 | 174 | 23 | 13.1 | 70.1 | 19.4 | 15.8 | 194 | 29.8 | 20.9 | 310 | 39.6 | 19.9 | 503 | 547 | 231 | 277 | 5.8 | 32.3 | 6.8 | 33.1 | 19.7 | 109 |
        | 2,000 | 130 | 27.2 | 19.1 | 347 | 43.5 | 24.4 | 137 | 35.8 | 29 | 405 | 86.3 | 69 | 604 | 77.9 | 37.3 | 989 | 1,197 | 441 | 539 | 9.21 | 41.2 | 10.3 | 42.1 | 30.6 | 196 |
        | 4,096 | 272 | 55.8 | 41.7 | 711 | 88.6 | 49.4 | 281 | 88.6 | 75.9 | 1,140 | 162 | 98.7 | 1,240 | 159 | 76.2 | 2,030 | 2,635 | 927 | 1,085 | 13.6 | 51.2 | 14.8 | 48.4 | 46.3 | 364 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.316 | - | - | 0.194 | - | - | 0.761 | - | - | 0.646 | - | - | 0.4 | - | - | 0.881 | 0.79 | - | - | 6.52 | 36.2 | 7.53 | 37 | 13.3 | 29.5 |
        | 16 | 1.28 | 0.622 | 1.05 | 3.11 | 0.828 | 1 | 1.81 | 1.32 | 1.3 | 3.79 | 1.63 | 1.92 | 6.29 | 1.77 | 1.55 | 9.44 | 10.6 | 4.41 | 5.37 | 6.71 | 36.3 | 7.73 | 37.2 | 11 | 20.2 |
        | 64 | 5.09 | 1.29 | 1.16 | 12.7 | 1.87 | 0.987 | 5.76 | 2.52 | 2.15 | 13.9 | 3.18 | 2.62 | 25.1 | 3.46 | 1.86 | 36.6 | 41.4 | 16.3 | 19.3 | 6.8 | 36.5 | 7.86 | 37.4 | 11.9 | 25 |
        | 128 | 10.3 | 2.52 | 2.14 | 25.6 | 3.57 | 2.16 | 11 | 3.74 | 3.67 | 26.8 | 5.68 | 4.08 | 50.3 | 6.66 | 3.63 | 72.9 | 82.6 | 31.5 | 36.9 | 6.87 | 36.7 | 8.06 | 37.6 | 13.5 | 30.7 |
        | 200 | 16 | 3.61 | 3.03 | 39.5 | 5.88 | 3.65 | 16.9 | 5.86 | 6.02 | 42.7 | 8.97 | 6.56 | 78.4 | 11.3 | 5.88 | 117 | 132 | 41.8 | 53.9 | 6.9 | 36.8 | 8.07 | 37.6 | 13.9 | 39 |
        | 512 | 41.2 | 8.76 | 6.46 | 102 | 13.4 | 7.84 | 43.7 | 12.2 | 10.7 | 118 | 18.7 | 16.5 | 202 | 25.9 | 13.1 | 294 | 353 | 114 | 148 | 7 | 37.3 | 8.06 | 38 | 18 | 73 |
        | 1,024 | 82.5 | 17.1 | 12.7 | 205 | 26.7 | 14.9 | 87.9 | 23.2 | 18.9 | 236 | 66.8 | 24.7 | 402 | 51.6 | 24.8 | 588 | 768 | 239 | 293 | 7.6 | 47.3 | 8.69 | 43.3 | 22.1 | 127 |
        | 2,000 | 162 | 32.1 | 23.4 | 403 | 53 | 28.5 | 169 | 66.8 | 35.2 | 542 | 101 | 85 | 787 | 101 | 47.9 | 1,149 | 1,689 | 465 | 573 | 12.5 | 47.5 | 13.6 | 48.4 | 34.7 | 228 |
        | 4,096 | 341 | 66.7 | 49.2 | 831 | 108 | 58.1 | 348 | 95.7 | 79.7 | 1,391 | 226 | 150 | 1,606 | 205 | 96.8 | 2,393 | 3,945 | 949 | 1,160 | 18.3 | 58.7 | 19.4 | 55.8 | 55 | 449 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.688 | - | - | 0.425 | - | - | 1.13 | - | - | 0.854 | - | - | 0.785 | - | - | 1.32 | 1.65 | - | - | 11.9 | 75.7 | 13 | 76.3 | 18.5 | 38.6 |
        | 16 | 3.07 | 1.78 | 1.91 | 6.7 | 1.93 | 2.29 | 3.42 | 2.35 | 2.35 | 7.33 | 2.89 | 3.33 | 12.8 | 3.19 | 3.24 | 16.4 | 21.3 | 4.83 | 6.07 | 12.8 | 76.6 | 13.9 | 77.1 | 16.8 | 40.6 |
        | 64 | 11.3 | 3.65 | 2.09 | 26.7 | 3.64 | 2.94 | 12 | 4.85 | 3.49 | 28.2 | 5.68 | 4.3 | 50.2 | 6.64 | 3.57 | 65 | 88.8 | 18.9 | 22.6 | 13.1 | 77.1 | 14.1 | 77.8 | 19.7 | 50.6 |
        | 128 | 22.4 | 6.66 | 4.14 | 53 | 7.16 | 4.44 | 23.4 | 8.04 | 7.36 | 59.1 | 10.6 | 10.2 | 100 | 13 | 6.73 | 130 | 180 | 35.4 | 44.5 | 13.4 | 78 | 14.6 | 78.5 | 20.9 | 60.6 |
        | 200 | 35 | 9.98 | 6.26 | 83.4 | 12 | 7.01 | 36.3 | 11.3 | 10.1 | 92.7 | 15.1 | 13.9 | 159 | 22.3 | 11.9 | 202 | 294 | 55.7 | 71.7 | 13.8 | 78.9 | 14.9 | 79.4 | 22.5 | 86.3 |
        | 512 | 88.4 | 23.8 | 14.1 | 211 | 27.8 | 15.7 | 92.3 | 26.9 | 22.4 | 241 | 35.6 | 23.6 | 406 | 51 | 25.8 | 521 | 813 | 148 | 161 | 14.9 | 98.5 | 15.9 | 91.7 | 30.3 | 167 |
        | 1,024 | 178 | 45.5 | 25.7 | 417 | 54.9 | 31.2 | 185 | 76.4 | 66.8 | 511 | 100 | 77.9 | 809 | 103 | 51.2 | 1,041 | 1,770 | 286 | 346 | 24.9 | 98.5 | 26 | 91.8 | 42.2 | 308 |
        | 2,000 | 347 | 90.4 | 68.8 | 819 | 107 | 59.9 | 365 | 102 | 86.3 | 1,150 | 177 | 114 | 1,583 | 200 | 98.8 | 2,039 | 3,755 | 587 | 674 | 35.4 | 98.8 | 36.5 | 99.3 | 68.4 | 579 |
        | 4,096 | 723 | 184 | 114 | 1,675 | 217 | 122 | 767 | 212 | 141 | 2,442 | 424 | 321 | 3,235 | 410 | 200 | 4,360 | 9,975 | 1,510 | 1,362 | 57.2 | 126 | 58.8 | 121 | 126 | 1,142 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.36 | - | - | 0.822 | - | - | 1.88 | - | - | 1.28 | - | - | 1.52 | - | - | 2.11 | 3.71 | - | - | 22.4 | 148 | 23.4 | 148 | 28.5 | 59.6 |
        | 16 | 5.66 | 2.54 | 3.06 | 13.2 | 3.45 | 4.38 | 6.3 | 3.52 | 3.61 | 13.4 | 4.85 | 5.47 | 24.4 | 6.42 | 6.15 | 28.6 | 52.8 | 12 | 8.32 | 23.3 | 149 | 24.4 | 149 | 31.5 | 74 |
        | 64 | 23.1 | 5.38 | 3.52 | 51.5 | 6.89 | 4.37 | 24.9 | 6.56 | 6.5 | 53.7 | 9.71 | 11.4 | 99.9 | 12.8 | 6.68 | 116 | 215 | 38.6 | 31.4 | 23.9 | 151 | 24.8 | 150 | 34.4 | 93.1 |
        | 128 | 45.7 | 9.63 | 6.9 | 103 | 13.4 | 8.38 | 49.1 | 12 | 11.9 | 121 | 16.7 | 12.4 | 197 | 25.2 | 12.8 | 235 | 446 | 73.4 | 61.7 | 24.3 | 151 | 25.6 | 152 | 37.7 | 119 |
        | 200 | 71.3 | 14.5 | 9.85 | 169 | 22.7 | 13.3 | 77.9 | 19 | 14.5 | 189 | 27.7 | 19.9 | 305 | 43.6 | 23.5 | 357 | 738 | 96.8 | 100 | 26.2 | 152 | 27 | 152 | 41 | 176 |
        | 512 | 184 | 36.5 | 21.5 | 419 | 53.2 | 30.5 | 199 | 43.7 | 66.6 | 470 | 94 | 77.9 | 790 | 101 | 50.2 | 947 | 2,154 | 239 | 218 | 43.8 | 185 | 44.6 | 177 | 57.3 | 342 |
        | 1,024 | 369 | 73.2 | 44 | 833 | 107 | 59.8 | 392 | 93 | 83.1 | 1,018 | 156 | 100 | 1,567 | 199 | 99.4 | 1,897 | 4,687 | 559 | 439 | 62.5 | 187 | 63.2 | 177 | 86.7 | 651 |
        | 2,000 | 728 | 142 | 101 | 1,635 | 206 | 115 | 770 | 173 | 122 | 2,069 | 356 | 251 | 3,096 | 392 | 190 | 3,795 | 10,775 | 1,976 | 1,238 | 101 | 197 | 102 | 198 | 146 | 1,204 |
        | 4,096 | 1,545 | 294 | 175 | 3,334 | 422 | 234 | 1,572 | 363 | 252 | 4,377 | 780 | 595 | 6,313 | 801 | 386 | 7,907 | - | 6,409 | 4,929 | 179 | 242 | 182 | 228 | 301 | 2,604 |

<!-- bench:end problem-sim_dr -->

## Trajectory optimization on forward dynamics (`trajopt_fd`)

<!-- bench:begin problem-trajopt_fd -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.00438 | 0.00393 | 0.00538 | 0.00501 | 0.00403 | 0.00552 | 0.0413 | 21.8 |
    | Go2 | 0.00817 | 0.00692 | 0.00958 | 0.00823 | 0.00752 | 0.00887 | 0.134 | 27.1 |
    | G1 | 0.0174 | 0.0136 | 0.0189 | 0.0159 | 0.0144 | 0.0175 | 0.425 | 42.2 |
    | Talos | 0.0442 | 0.0316 | 0.0447 | 0.0334 | 0.0343 | 0.0457 | 2.12 | 79.4 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.123 | 0.695 | 0.131 | 0.698 | 0.0451 | 0.127 | 0.0617 | 0.133 | 0.136 | 0.303 |
    | Go2 | 0.259 | 1.37 | 0.268 | 1.37 | 0.0641 | 0.203 | 0.0798 | 0.197 | 0.222 | 0.565 |
    | G1 | 0.58 | 2.96 | 0.589 | 2.94 | 0.154 | 0.439 | 0.155 | 0.4 | 0.338 | 0.65 |
    | Talos | 1.8 | 8.18 | 1.81 | 8.14 | 0.296 | 0.846 | 0.329 | 0.802 | 0.455 | 1.01 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.135 | 0.705 | 0.156 | 0.722 | 0.0624 | 0.139 | 0.0889 | 0.155 | 0.501 | 0.655 |
        | Go2 | 0.27 | 1.38 | 0.293 | 1.39 | 0.0763 | 0.22 | 0.102 | 0.225 | 0.591 | 0.836 |
        | G1 | 0.59 | 2.97 | 0.615 | 2.97 | 0.168 | 0.457 | 0.177 | 0.424 | 0.643 | 0.893 |
        | Talos | 1.81 | 8.2 | 1.84 | 8.18 | 0.314 | 0.864 | 0.353 | 0.833 | 0.749 | 1.28 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.142 | 0.0319 | 0.0259 | 0.52 | 0.0649 | 0.0321 | 0.147 | 0.0449 | 0.042 | 0.488 | 0.0801 | 0.0478 | 0.517 | 0.0686 | 0.0359 | 0.631 | 3.65 | 0.781 | 0.72 | 172 | 142 | 143 |
    | Go2 | 0.283 | 0.0511 | 0.0388 | 0.891 | 0.116 | 0.0596 | 0.295 | 0.0939 | 0.333 | 0.895 | 0.379 | 0.378 | 0.974 | 0.121 | 0.0642 | 1.05 | 36 | 6.68 | 6.56 | 581 | 361 | 358 |
    | G1 | 0.615 | 0.104 | 0.0771 | 1.88 | 0.225 | 0.115 | 0.642 | 0.439 | 0.436 | 1.79 | 0.487 | 0.479 | 1.87 | 0.238 | 0.133 | 2.14 | 148 | 39 | 43.6 | 1,473 | 902 | 911 |
    | Talos | 1.56 | 0.231 | 0.27 | 4 | 0.523 | 0.27 | 1.76 | 0.699 | 0.651 | 4.19 | 0.895 | 0.764 | 4.43 | 0.565 | 0.501 | 5.81 | 723 | 204 | 252 | 4,539 | 2,602 | 2,593 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.266 | 0.86 | 0.216 | 0.811 | 0.0471 | 0.133 | 0.0656 | 0.148 | 0.286 | 0.955 |
    | Go2 | 0.561 | 1.81 | 0.437 | 1.68 | 0.0964 | 0.383 | 0.116 | 0.382 | 0.532 | 3.05 |
    | G1 | 1.38 | 4.09 | 1.15 | 4.04 | 0.219 | 0.951 | 0.243 | 1.08 | 1.3 | 5.63 |
    | Talos | 4.23 | 11.8 | 4.13 | 12 | 0.82 | 2.73 | 0.86 | 2.52 | 3.47 | 20.2 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.283 | 0.879 | 0.257 | 0.863 | 0.0659 | 0.155 | 0.103 | 0.199 | 0.591 | 1.18 |
        | Go2 | 0.587 | 1.85 | 0.507 | 1.79 | 0.129 | 0.431 | 0.183 | 0.487 | 0.904 | 3.25 |
        | G1 | 1.43 | 4.17 | 1.29 | 4.28 | 0.28 | 1.04 | 0.366 | 1.29 | 1.63 | 6.22 |
        | Talos | 4.33 | 12 | 4.45 | 12.5 | 0.947 | 2.97 | 1.15 | 3.04 | 4.38 | 21.9 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 4.57 | 0.919 | 0.56 | 15.6 | 2 | 0.933 | 4.82 | 1.15 | 0.829 | 16.8 | 2.29 | 1.22 | 17.1 | 2.16 | 1.07 | 20.1 | 300 | 86.3 | 69.6 | 4,590 | 1,253 | 1,234 |
    | Go2 | 9.45 | 1.47 | 0.906 | 29 | 3.64 | 1.73 | 10.2 | 2.71 | 1.92 | 30.2 | 4.52 | 2.77 | 32.4 | 3.85 | 1.99 | 35.2 | 1,549 | 476 | 490 | 21,013 | 4,990 | 5,164 |
    | G1 | 19.8 | 3.04 | 2.09 | 60.3 | 7.43 | 3.64 | 27.8 | 12.5 | 12.1 | 65.5 | 14.3 | 12.2 | 62.7 | 8.22 | 4.4 | 71.5 | 5,591 | 1,680 | 1,786 | - | 12,210 | 12,380 |
    | Talos | 48.8 | 7.86 | 5.78 | 136 | 17.3 | 9.8 | 71.4 | 31.9 | 30 | 156 | 41.5 | 34.2 | 153 | 20 | 11.2 | 204 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.464 | 1.11 | 0.45 | 1.02 | 0.602 | 3.18 | 0.86 | 3.16 | 2.78 | 19.6 |
    | Go2 | 0.977 | 2.23 | 0.928 | 2.11 | 1.74 | 10.7 | 1.86 | 9.82 | 15.2 | 81.1 |
    | G1 | 3.45 | 5.32 | 3.15 | 5.06 | 4.83 | 19.8 | 5.6 | 24.6 | 43.9 | 170 |
    | Talos | 10 | 17.9 | 9.88 | 17.4 | 16.2 | 74.8 | 18 | 78 | 123 | OOM |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.594 | 1.34 | 0.795 | 1.65 | 0.735 | 3.43 | 1.18 | 3.72 | 3.34 | 21.4 |
        | Go2 | 1.41 | 3.09 | 1.99 | 4.17 | 2.19 | 11.5 | 2.89 | 11.8 | 17.4 | 89.3 |
        | G1 | 4.55 | 7.47 | 5.7 | 13.6 | 5.95 | 22 | 8.09 | OOM | 52.4 | 183 |
        | Talos | 13.2 | 24.2 | 28.2 | 52.4 | 19.4 | 81.1 | 35 | 111 | 142 | OOM |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00438 | - | - | 0.00393 | - | - | 0.00538 | - | - | 0.00501 | - | - | 0.00403 | - | - | 0.00552 | 0.0413 | - | - | 21.8 | - | - | 0.123 | 0.695 | 0.131 | 0.698 | 0.0451 | 0.127 | 0.0617 | 0.133 | 0.136 | 0.303 |
        | 16 | 0.0175 | 0.00747 | 0.0129 | 0.06 | 0.0159 | 0.0165 | 0.019 | 0.0123 | 0.0121 | 0.0649 | 0.0201 | 0.0208 | 0.0652 | 0.0173 | 0.0174 | 0.0797 | 0.39 | 0.178 | 0.175 | 32 | 31.1 | 31.9 | 0.14 | 0.741 | 0.15 | 0.743 | 0.0471 | 0.127 | 0.0646 | 0.136 | 0.153 | 0.382 |
        | 64 | 0.0711 | 0.0157 | 0.0142 | 0.243 | 0.0322 | 0.0165 | 0.0734 | 0.0252 | 0.0193 | 0.257 | 0.0436 | 0.0256 | 0.266 | 0.0342 | 0.0177 | 0.316 | 1.64 | 0.457 | 0.402 | 96.3 | 82.6 | 83.4 | 0.228 | 0.846 | 0.208 | 0.798 | 0.0471 | 0.127 | 0.0641 | 0.138 | 0.215 | 0.655 |
        | 128 | 0.142 | 0.0319 | 0.0259 | 0.52 | 0.0649 | 0.0321 | 0.147 | 0.0449 | 0.042 | 0.488 | 0.0801 | 0.0478 | 0.517 | 0.0686 | 0.0359 | 0.631 | 3.65 | 0.781 | 0.72 | 172 | 142 | 143 | 0.266 | 0.86 | 0.216 | 0.811 | 0.0471 | 0.133 | 0.0656 | 0.148 | 0.286 | 0.955 |
        | 200 | 0.221 | 0.0458 | 0.031 | 0.813 | 0.109 | 0.0538 | 0.227 | 0.0669 | 0.0598 | 0.816 | 0.134 | 0.104 | 0.81 | 0.118 | 0.0665 | 0.982 | 6.58 | 1.44 | 1.21 | 281 | 243 | 243 | 0.273 | 0.873 | 0.221 | 0.819 | 0.0512 | 0.215 | 0.0958 | 0.25 | 0.329 | 1.33 |
        | 512 | 0.576 | 0.118 | 0.0737 | 2.08 | 0.254 | 0.125 | 0.592 | 0.19 | 0.327 | 2.1 | 0.312 | 0.38 | 2.09 | 0.271 | 0.136 | 2.53 | 25.3 | 3.99 | 3.29 | 633 | 503 | 506 | 0.275 | 0.884 | 0.215 | 0.81 | 0.0964 | 0.46 | 0.14 | 0.455 | 0.449 | 2.85 |
        | 1,024 | 1.14 | 0.229 | 0.143 | 4.18 | 0.508 | 0.237 | 1.17 | 0.464 | 0.388 | 4.01 | 0.603 | 0.535 | 4.18 | 0.54 | 0.27 | 5 | 58.5 | 10.6 | 8.67 | 1,073 | 588 | 583 | 0.275 | 0.888 | 0.22 | 0.81 | 0.168 | 0.872 | 0.251 | 0.872 | 0.762 | 5.31 |
        | 2,000 | 2.25 | 0.446 | 0.273 | 8.19 | 0.982 | 0.46 | 2.32 | 0.561 | 0.466 | 8.25 | 1.13 | 0.714 | 8.16 | 1.05 | 0.53 | 9.92 | 132 | 29.6 | 23.7 | 2,103 | 807 | 808 | 0.297 | 0.889 | 0.305 | 0.893 | 0.302 | 1.56 | 0.442 | 1.56 | 1.43 | 9.89 |
        | 4,096 | 4.57 | 0.919 | 0.56 | 15.6 | 2 | 0.933 | 4.82 | 1.15 | 0.829 | 16.8 | 2.29 | 1.22 | 17.1 | 2.16 | 1.07 | 20.1 | 300 | 86.3 | 69.6 | 4,590 | 1,253 | 1,234 | 0.464 | 1.11 | 0.45 | 1.02 | 0.602 | 3.18 | 0.86 | 3.16 | 2.78 | 19.6 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00817 | - | - | 0.00692 | - | - | 0.00958 | - | - | 0.00823 | - | - | 0.00752 | - | - | 0.00887 | 0.134 | - | - | 27.1 | - | - | 0.259 | 1.37 | 0.268 | 1.37 | 0.0641 | 0.203 | 0.0798 | 0.197 | 0.222 | 0.565 |
        | 16 | 0.0356 | 0.0134 | 0.0199 | 0.109 | 0.03 | 0.029 | 0.0382 | 0.0217 | 0.0217 | 0.112 | 0.0391 | 0.0417 | 0.119 | 0.0314 | 0.0348 | 0.133 | 1.87 | 0.539 | 0.491 | 83.9 | 63.6 | 64 | 0.315 | 1.47 | 0.329 | 1.47 | 0.0657 | 0.205 | 0.082 | 0.2 | 0.328 | 0.812 |
        | 64 | 0.141 | 0.0256 | 0.0201 | 0.448 | 0.0583 | 0.0301 | 0.154 | 0.0589 | 0.0495 | 0.448 | 0.0945 | 0.062 | 0.479 | 0.06 | 0.0326 | 0.528 | 16.3 | 2.64 | 2.37 | 302 | 197 | 197 | 0.515 | 1.79 | 0.421 | 1.64 | 0.07 | 0.291 | 0.0875 | 0.289 | 0.452 | 1.62 |
        | 128 | 0.283 | 0.0511 | 0.0388 | 0.891 | 0.116 | 0.0596 | 0.295 | 0.0939 | 0.333 | 0.895 | 0.379 | 0.378 | 0.974 | 0.121 | 0.0642 | 1.05 | 36 | 6.68 | 6.56 | 581 | 361 | 358 | 0.561 | 1.81 | 0.437 | 1.68 | 0.0964 | 0.383 | 0.116 | 0.382 | 0.532 | 3.05 |
        | 200 | 0.452 | 0.0827 | 0.0548 | 1.38 | 0.198 | 0.102 | 0.466 | 0.326 | 0.33 | 1.39 | 0.4 | 0.396 | 1.51 | 0.21 | 0.122 | 1.65 | 58.4 | 11.6 | 11.2 | 933 | 636 | 631 | 0.596 | 1.86 | 0.517 | 1.76 | 0.127 | 0.675 | 0.149 | 0.656 | 0.758 | 4.65 |
        | 512 | 1.16 | 0.188 | 0.121 | 3.61 | 0.458 | 0.229 | 1.22 | 0.497 | 0.465 | 3.56 | 0.666 | 0.575 | 3.74 | 0.476 | 0.25 | 4.27 | 169 | 44.9 | 48.1 | 2,304 | 1,405 | 1,389 | 0.596 | 1.87 | 0.435 | 1.69 | 0.255 | 1.4 | 0.286 | 1.29 | 1.87 | 10.3 |
        | 1,024 | 2.29 | 0.373 | 0.228 | 7.22 | 0.912 | 0.443 | 2.52 | 0.732 | 0.626 | 7.33 | 1.2 | 0.892 | 7.51 | 0.965 | 0.502 | 8.52 | 358 | 104 | 106 | 4,537 | 1,782 | 1,779 | 0.6 | 1.88 | 0.443 | 1.7 | 0.462 | 2.78 | 0.489 | 2.56 | 3.64 | 20 |
        | 2,000 | 4.64 | 0.73 | 0.449 | 14.2 | 1.78 | 0.85 | 4.86 | 1.29 | 0.963 | 14.8 | 2.24 | 1.34 | 15.3 | 1.88 | 0.976 | 16.6 | 729 | 219 | 227 | 9,319 | 2,670 | 2,739 | 0.649 | 1.91 | 0.67 | 1.92 | 0.85 | 5.22 | 0.952 | 4.83 | 7.02 | 37.9 |
        | 4,096 | 9.45 | 1.47 | 0.906 | 29 | 3.64 | 1.73 | 10.2 | 2.71 | 1.92 | 30.2 | 4.52 | 2.77 | 32.4 | 3.85 | 1.99 | 35.2 | 1,549 | 476 | 490 | 21,013 | 4,990 | 5,164 | 0.977 | 2.23 | 0.928 | 2.11 | 1.74 | 10.7 | 1.86 | 9.82 | 15.2 | 81.1 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0174 | - | - | 0.0136 | - | - | 0.0189 | - | - | 0.0159 | - | - | 0.0144 | - | - | 0.0175 | 0.425 | - | - | 42.2 | - | - | 0.58 | 2.96 | 0.589 | 2.94 | 0.154 | 0.439 | 0.155 | 0.4 | 0.338 | 0.65 |
        | 16 | 0.0752 | 0.0254 | 0.0366 | 0.231 | 0.0578 | 0.0522 | 0.0802 | 0.0479 | 0.0483 | 0.237 | 0.0771 | 0.292 | 0.236 | 0.0609 | 0.0692 | 0.268 | 15.6 | 2.63 | 2.38 | 186 | 116 | 117 | 0.766 | 3.46 | 0.781 | 3.45 | 0.161 | 0.45 | 0.164 | 0.411 | 0.495 | 1.29 |
        | 64 | 0.306 | 0.053 | 0.0389 | 0.954 | 0.112 | 0.0575 | 0.318 | 0.37 | 0.326 | 0.896 | 0.414 | 0.38 | 0.923 | 0.118 | 0.0668 | 1.07 | 69.5 | 16.6 | 12.8 | 743 | 461 | 463 | 1.29 | 4.06 | 1.09 | 3.88 | 0.182 | 0.551 | 0.186 | 0.588 | 0.801 | 3.31 |
        | 128 | 0.615 | 0.104 | 0.0771 | 1.88 | 0.225 | 0.115 | 0.642 | 0.439 | 0.436 | 1.79 | 0.487 | 0.479 | 1.87 | 0.238 | 0.133 | 2.14 | 148 | 39 | 43.6 | 1,473 | 902 | 911 | 1.38 | 4.09 | 1.15 | 4.04 | 0.219 | 0.951 | 0.243 | 1.08 | 1.3 | 5.63 |
        | 200 | 0.949 | 0.157 | 0.112 | 2.81 | 0.383 | 0.197 | 1.03 | 0.462 | 0.475 | 3.01 | 0.595 | 0.489 | 3.15 | 0.414 | 0.238 | 3.35 | 238 | 66.1 | 77.1 | 2,390 | 1,580 | 1,608 | 1.42 | 4.25 | 1.32 | 4.07 | 0.326 | 1.38 | 0.371 | 1.64 | 1.94 | 8.49 |
        | 512 | 2.47 | 0.379 | 0.255 | 7.14 | 0.89 | 0.45 | 2.71 | 0.827 | 0.727 | 7.47 | 1.27 | 0.905 | 7.43 | 0.958 | 0.53 | 8.62 | 646 | 188 | 207 | 5,844 | 3,458 | 3,521 | 1.48 | 4.26 | 1.15 | 4.05 | 0.767 | 2.94 | 0.841 | 3.38 | 4.74 | 20.8 |
        | 1,024 | 4.89 | 0.737 | 0.589 | 14.5 | 1.78 | 0.846 | 5.39 | 1.43 | 1.13 | 15.1 | 2.35 | 1.5 | 15.2 | 1.9 | 1.01 | 17.3 | 1,357 | 396 | 426 | 11,115 | 4,302 | 4,353 | 1.48 | 4.36 | 1.17 | 4.15 | 1.37 | 5.31 | 1.55 | 6.31 | 10 | 43.1 |
        | 2,000 | 9.68 | 1.46 | 1 | 30.4 | 3.5 | 1.7 | 11 | 3.06 | 2.55 | 32.7 | 8.61 | 6.89 | 30.4 | 3.91 | 1.98 | 34.6 | 2,650 | 804 | 863 | - | 6,475 | 6,248 | 1.61 | 4.51 | 1.63 | 4.49 | 2.46 | 9.94 | 2.81 | 12.1 | 21.5 | 83.3 |
        | 4,096 | 19.8 | 3.04 | 2.09 | 60.3 | 7.43 | 3.64 | 27.8 | 12.5 | 12.1 | 65.5 | 14.3 | 12.2 | 62.7 | 8.22 | 4.4 | 71.5 | 5,591 | 1,680 | 1,786 | - | 12,210 | 12,380 | 3.45 | 5.32 | 3.15 | 5.06 | 4.83 | 19.8 | 5.6 | 24.6 | 43.9 | 170 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0442 | - | - | 0.0316 | - | - | 0.0447 | - | - | 0.0334 | - | - | 0.0343 | - | - | 0.0457 | 2.12 | - | - | 79.4 | - | - | 1.8 | 8.18 | 1.81 | 8.14 | 0.296 | 0.846 | 0.329 | 0.802 | 0.455 | 1.01 |
        | 16 | 0.202 | 0.0544 | 0.0842 | 0.491 | 0.127 | 0.121 | 0.208 | 0.101 | 0.141 | 0.518 | 0.228 | 0.302 | 0.554 | 0.207 | 0.211 | 0.721 | 81.4 | 20.9 | 16.2 | 602 | 373 | 371 | 3.02 | 10.9 | 3.06 | 10.8 | 0.32 | 0.871 | 0.356 | 0.83 | 0.841 | 3.41 |
        | 64 | 0.838 | 0.114 | 0.218 | 1.98 | 0.265 | 0.129 | 0.876 | 0.549 | 0.524 | 2.09 | 0.645 | 0.529 | 2.24 | 0.281 | 0.168 | 2.91 | 355 | 100 | 118 | 2,291 | 1,345 | 1,353 | 4.07 | 11.8 | 3.85 | 11.4 | 0.418 | 1.79 | 0.455 | 1.66 | 1.86 | 10.4 |
        | 128 | 1.56 | 0.231 | 0.27 | 4 | 0.523 | 0.27 | 1.76 | 0.699 | 0.651 | 4.19 | 0.895 | 0.764 | 4.43 | 0.565 | 0.501 | 5.81 | 723 | 204 | 252 | 4,539 | 2,602 | 2,593 | 4.23 | 11.8 | 4.13 | 12 | 0.82 | 2.73 | 0.86 | 2.52 | 3.47 | 20.2 |
        | 200 | 2.53 | 0.363 | 0.279 | 6.46 | 0.89 | 0.514 | 2.75 | 0.875 | 0.787 | 6.65 | 1.33 | 0.852 | 6.96 | 0.982 | 0.57 | 9.11 | 1,136 | 328 | 392 | 7,455 | 4,771 | 4,742 | 4.43 | 12.4 | 4.25 | 12.1 | 1.22 | 4.48 | 1.29 | 4.09 | 5.28 | 31.6 |
        | 512 | 6.34 | 0.878 | 0.597 | 16.3 | 2.06 | 1.26 | 6.96 | 1.77 | 1.83 | 17.1 | 2.99 | 1.97 | 18 | 2.53 | 1.4 | 23.4 | 3,082 | 883 | 980 | 18,238 | 10,487 | 10,413 | 4.56 | 12.7 | 4.21 | 12.3 | 2.53 | 9.82 | 2.7 | 9.73 | 13.6 | 82.5 |
        | 1,024 | 12 | 2.14 | 1.55 | 33.7 | 4.33 | 2.47 | 15.3 | 6.06 | 5.51 | 39.5 | 11.1 | 9.33 | 37 | 4.96 | 2.75 | 48.2 | 6,252 | 1,838 | 1,973 | - | - | - | 4.81 | 13 | 4.45 | 12.6 | 4.6 | 19.3 | 5.07 | 19.4 | 30 | 163 |
        | 2,000 | 23.5 | 4.09 | 2.89 | 65.9 | 8.33 | 4.55 | 35.4 | 15.9 | 16.5 | 77.7 | 20.5 | 17.2 | 75.2 | 9.83 | 5.54 | 95.4 | 15,802 | 3,646 | 3,966 | - | - | - | 6.03 | 14.1 | 6.03 | 14 | 8.13 | 37.3 | 8.86 | 38 | 60 | 317 |
        | 4,096 | 48.8 | 7.86 | 5.78 | 136 | 17.3 | 9.8 | 71.4 | 31.9 | 30 | 156 | 41.5 | 34.2 | 153 | 20 | 11.2 | 204 | - | - | - | - | - | - | 10 | 17.9 | 9.88 | 17.4 | 16.2 | 74.8 | 18 | 78 | 123 | OOM |

<!-- bench:end problem-trajopt_fd -->

## Trajectory optimization on inverse dynamics (`trajopt_id`)

<!-- bench:begin problem-trajopt_id -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.00302 | 0.00322 | 0.00479 | 0.00476 | 0.00327 | 0.00451 | 0.0345 | 14.6 |
    | Go2 | 0.0057 | 0.00524 | 0.00778 | 0.007 | 0.00528 | 0.00639 | 0.105 | 15.3 |
    | G1 | 0.0112 | 0.0101 | 0.0143 | 0.0123 | 0.0097 | 0.0102 | 0.36 | 21.3 |
    | Talos | 0.0252 | 0.0208 | 0.0309 | 0.0241 | 0.0184 | 0.0183 | 1.78 | 36.5 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0834 | 0.508 | 0.107 | 0.583 | 0.0287 | 0.0594 | 0.044 | 0.0758 | 0.111 | 0.211 | 24.2 | 23.9 |
    | Go2 | 0.131 | 0.833 | 0.162 | 0.929 | 0.0287 | 0.0779 | 0.0453 | 0.0941 | 0.195 | 0.533 | 23.8 | 23.3 |
    | G1 | 0.236 | 1.53 | 0.292 | 1.72 | 0.0758 | 0.184 | 0.0958 | 0.207 | 0.277 | 0.577 | 31.8 | 31.5 |
    | Talos | 0.453 | 2.99 | 0.57 | 3.41 | 0.139 | 0.373 | 0.164 | 0.399 | 0.492 | 1.05 | 52.2 | 51.8 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.0982 | 0.517 | 0.143 | 0.618 | 0.041 | 0.0759 | 0.0651 | 0.101 | 0.449 | 0.55 | 24.4 | 24.5 |
        | Go2 | 0.145 | 0.848 | 0.2 | 0.964 | 0.0433 | 0.0939 | 0.0673 | 0.116 | 0.526 | 0.761 | 23.5 | 23.2 |
        | G1 | 0.246 | 1.54 | 0.329 | 1.75 | 0.0916 | 0.204 | 0.118 | 0.231 | 0.622 | 0.797 | 32.1 | 31.6 |
        | Talos | 0.467 | 3.01 | 0.611 | 3.45 | 0.16 | 0.395 | 0.19 | 0.428 | 0.742 | 1.21 | 52.4 | 51.9 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0993 | 0.0234 | 0.0196 | 0.39 | 0.0512 | 0.0256 | 0.113 | 0.046 | 0.0369 | 0.428 | 0.0758 | 0.0475 | 0.423 | 0.0556 | 0.0284 | 0.504 | 2.87 | 0.629 | 0.465 | 77.5 | 66.8 | 67.8 |
    | Go2 | 0.194 | 0.0363 | 0.0278 | 0.684 | 0.0889 | 0.0436 | 0.221 | 0.0903 | 0.0919 | 0.737 | 0.157 | 0.119 | 0.687 | 0.0898 | 0.0449 | 0.73 | 29.8 | 5.75 | 5.66 | 245 | 153 | 151 |
    | G1 | 0.397 | 0.0707 | 0.0527 | 1.29 | 0.166 | 0.0829 | 0.462 | 0.16 | 0.155 | 1.42 | 0.262 | 0.194 | 1.26 | 0.162 | 0.0801 | 1.22 | 125 | 32.6 | 39.6 | 583 | 344 | 347 |
    | Talos | 0.952 | 0.139 | 0.107 | 2.67 | 0.336 | 0.17 | 1.19 | 0.917 | 0.931 | 2.94 | 1.1 | 1.05 | 2.39 | 0.306 | 0.152 | 2.3 | 631 | 177 | 225 | 1,748 | 936 | 927 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.168 | 0.6 | 0.156 | 0.654 | 0.0289 | 0.0696 | 0.0471 | 0.0866 | 0.167 | 0.789 | 24.9 | 25 |
    | Go2 | 0.276 | 0.991 | 0.251 | 1.05 | 0.0471 | 0.171 | 0.0641 | 0.189 | 0.515 | 2.04 | 46 | 44.8 |
    | G1 | 0.518 | 1.82 | 0.484 | 1.96 | 0.13 | 0.355 | 0.15 | 0.38 | 1.01 | 4.5 | 61.5 | 60.6 |
    | Talos | 1.03 | 3.57 | 1.02 | 3.94 | 0.384 | 1.2 | 0.429 | 1.24 | 2.51 | 13.7 | 182 | 178 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.186 | 0.621 | 0.208 | 0.713 | 0.0467 | 0.0932 | 0.0826 | 0.139 | 0.529 | 1.03 | 24.9 | 24.4 |
        | Go2 | 0.3 | 1.04 | 0.327 | 1.17 | 0.0792 | 0.223 | 0.135 | 0.29 | 0.794 | 2.25 | 46 | 45.5 |
        | G1 | 0.564 | 1.9 | 0.628 | 2.21 | 0.193 | 0.455 | 0.276 | 0.593 | 1.3 | 5.1 | 61.4 | 60.5 |
        | Talos | 1.14 | 3.79 | 1.34 | 4.5 | 0.517 | 1.44 | 0.719 | 1.75 | 3.23 | 15.4 | 182 | 180 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 3.23 | 0.604 | 0.418 | 13 | 1.61 | 0.733 | 3.72 | 1.32 | 1.18 | 13.8 | 2.24 | 1.6 | 13.5 | 1.73 | 0.855 | 16 | 228 | 68.5 | 51.7 | 1,920 | 552 | 573 |
    | Go2 | 6.5 | 1.13 | 0.692 | 23.2 | 2.8 | 1.25 | 7.54 | 2.95 | 2.24 | 25.5 | 4.23 | 2.66 | 22.3 | 2.81 | 1.4 | 24.4 | 1,313 | 405 | 414 | 9,070 | 2,219 | 2,521 |
    | G1 | 12.8 | 2.63 | 1.43 | 46.1 | 5.96 | 2.77 | 22.4 | 13.2 | 12.5 | 54.5 | 13.8 | 11.9 | 41.2 | 5.27 | 2.89 | 43.1 | 4,794 | 1,494 | 1,605 | 20,988 | 5,674 | 5,832 |
    | Talos | 26.8 | 5.19 | 4.62 | 96.1 | 12.7 | 6.55 | 52.7 | 30.6 | 30.9 | 123 | 39.6 | 34.2 | 79.1 | 10.6 | 6.32 | 91.2 | - | - | - | - | 18,051 | 18,125 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.316 | 0.738 | 0.366 | 0.768 | 0.352 | 1.51 | 0.407 | 1.57 | 2 | 15.6 | 208 | 205 |
    | Go2 | 0.514 | 1.25 | 0.584 | 1.28 | 0.871 | 4.41 | 0.96 | 4.57 | 9.79 | 52.1 | 404 | 408 |
    | G1 | 1.21 | 2.44 | 1.33 | 2.57 | 2.99 | 8.5 | 3.18 | 9.3 | 29.5 | 129 | 848 | 912 |
    | Talos | 4.68 | 5.02 | 3.85 | 5.59 | 8.51 | 32.4 | 9.47 | 37.1 | 87.8 | 448 | 2,198 | 2,525 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.446 | 0.972 | 0.728 | 1.4 | 0.486 | 1.76 | 0.729 | 2.14 | 2.57 | 17.3 | 212 | 207 |
        | Go2 | 0.957 | 2.11 | 1.67 | 3.35 | 1.32 | 5.29 | 1.99 | 6.56 | 12.4 | 57.2 | 407 | 410 |
        | G1 | 2.3 | 4.59 | 3.93 | 11.1 | 4.1 | 10.7 | 5.72 | OOM | 38.6 | 142 | 849 | 917 |
        | Talos | 7.86 | 11.4 | 22.2 | 40.5 | 11.7 | 38.7 | 26.6 | 70.3 | 108 | 486 | 2,218 | 2,564 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00302 | - | - | 0.00322 | - | - | 0.00479 | - | - | 0.00476 | - | - | 0.00327 | - | - | 0.00451 | 0.0345 | - | - | 14.6 | - | - | 0.0834 | 0.508 | 0.107 | 0.583 | 0.0287 | 0.0594 | 0.044 | 0.0758 | 0.111 | 0.211 | 24.2 | 23.9 |
        | 16 | 0.0123 | 0.00564 | 0.00973 | 0.0488 | 0.0128 | 0.011 | 0.0151 | 0.0121 | 0.0121 | 0.0551 | 0.0197 | 0.0188 | 0.0527 | 0.0139 | 0.0134 | 0.063 | 0.304 | 0.156 | 0.14 | 18.5 | 18.6 | 18.6 | 0.0941 | 0.532 | 0.116 | 0.606 | 0.0287 | 0.0614 | 0.046 | 0.0777 | 0.12 | 0.251 | 24.7 | 24.6 |
        | 64 | 0.0499 | 0.0108 | 0.0105 | 0.194 | 0.0254 | 0.0134 | 0.0563 | 0.027 | 0.0223 | 0.215 | 0.0405 | 0.0263 | 0.221 | 0.0277 | 0.0143 | 0.248 | 1.34 | 0.389 | 0.292 | 45.6 | 41.3 | 41.9 | 0.145 | 0.591 | 0.149 | 0.645 | 0.0287 | 0.0635 | 0.0457 | 0.0805 | 0.137 | 0.513 | 24.7 | 24.5 |
        | 128 | 0.0993 | 0.0234 | 0.0196 | 0.39 | 0.0512 | 0.0256 | 0.113 | 0.046 | 0.0369 | 0.428 | 0.0758 | 0.0475 | 0.423 | 0.0556 | 0.0284 | 0.504 | 2.87 | 0.629 | 0.465 | 77.5 | 66.8 | 67.8 | 0.168 | 0.6 | 0.156 | 0.654 | 0.0289 | 0.0696 | 0.0471 | 0.0866 | 0.167 | 0.789 | 24.9 | 25 |
        | 200 | 0.153 | 0.0323 | 0.0263 | 0.611 | 0.0886 | 0.0418 | 0.176 | 0.0637 | 0.0497 | 0.672 | 0.12 | 0.0675 | 0.66 | 0.0954 | 0.0529 | 0.772 | 4.8 | 1.05 | 0.746 | 123 | 111 | 112 | 0.172 | 0.6 | 0.158 | 0.652 | 0.0328 | 0.108 | 0.05 | 0.125 | 0.201 | 1.11 | 24.8 | 24.6 |
        | 512 | 0.397 | 0.0807 | 0.0565 | 1.56 | 0.203 | 0.0938 | 0.455 | 0.139 | 0.117 | 1.73 | 0.282 | 0.173 | 1.7 | 0.218 | 0.11 | 1.99 | 16.1 | 2.76 | 1.97 | 270 | 217 | 222 | 0.173 | 0.608 | 0.156 | 0.652 | 0.0604 | 0.235 | 0.0799 | 0.253 | 0.388 | 2.4 | 73.1 | 71.7 |
        | 1,024 | 0.799 | 0.154 | 0.111 | 3.12 | 0.406 | 0.188 | 0.897 | 0.24 | 0.2 | 3.41 | 0.516 | 0.665 | 3.51 | 0.433 | 0.217 | 4 | 43.9 | 6.62 | 4.81 | 450 | 264 | 268 | 0.177 | 0.607 | 0.164 | 0.652 | 0.102 | 0.421 | 0.126 | 0.444 | 0.582 | 4.32 | 117 | 118 |
        | 2,000 | 1.57 | 0.298 | 0.209 | 6.14 | 0.793 | 0.364 | 1.77 | 0.451 | 0.328 | 6.7 | 0.973 | 1.08 | 6.63 | 0.848 | 0.419 | 7.8 | 99.9 | 20.8 | 14.8 | 853 | 370 | 377 | 0.192 | 0.611 | 0.227 | 0.698 | 0.182 | 0.76 | 0.218 | 0.804 | 1.05 | 7.91 | 208 | 209 |
        | 4,096 | 3.23 | 0.604 | 0.418 | 13 | 1.61 | 0.733 | 3.72 | 1.32 | 1.18 | 13.8 | 2.24 | 1.6 | 13.5 | 1.73 | 0.855 | 16 | 228 | 68.5 | 51.7 | 1,920 | 552 | 573 | 0.316 | 0.738 | 0.366 | 0.768 | 0.352 | 1.51 | 0.407 | 1.57 | 2 | 15.6 | 208 | 205 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0057 | - | - | 0.00524 | - | - | 0.00778 | - | - | 0.007 | - | - | 0.00528 | - | - | 0.00639 | 0.105 | - | - | 15.3 | - | - | 0.131 | 0.833 | 0.162 | 0.929 | 0.0287 | 0.0779 | 0.0453 | 0.0941 | 0.195 | 0.533 | 23.8 | 23.3 |
        | 16 | 0.0243 | 0.00972 | 0.0146 | 0.0843 | 0.0227 | 0.0175 | 0.0278 | 0.0257 | 0.0232 | 0.0914 | 0.0379 | 0.0269 | 0.0855 | 0.0228 | 0.0238 | 0.092 | 1.52 | 0.479 | 0.342 | 33.2 | 25.1 | 25.3 | 0.158 | 0.878 | 0.186 | 0.973 | 0.0307 | 0.0792 | 0.0467 | 0.0956 | 0.221 | 0.698 | 24.2 | 23.5 |
        | 64 | 0.0969 | 0.0184 | 0.0152 | 0.343 | 0.0436 | 0.0223 | 0.111 | 0.0559 | 0.0482 | 0.369 | 0.09 | 0.0607 | 0.343 | 0.0443 | 0.0225 | 0.367 | 13.7 | 2.4 | 2 | 128 | 85.1 | 85 | 0.243 | 0.981 | 0.238 | 1.04 | 0.0328 | 0.125 | 0.0505 | 0.141 | 0.378 | 1.25 | 24 | 23.7 |
        | 128 | 0.194 | 0.0363 | 0.0278 | 0.684 | 0.0889 | 0.0436 | 0.221 | 0.0903 | 0.0919 | 0.737 | 0.157 | 0.119 | 0.687 | 0.0898 | 0.0449 | 0.73 | 29.8 | 5.75 | 5.66 | 245 | 153 | 151 | 0.276 | 0.991 | 0.251 | 1.05 | 0.0471 | 0.171 | 0.0641 | 0.189 | 0.515 | 2.04 | 46 | 44.8 |
        | 200 | 0.308 | 0.0599 | 0.0417 | 1.08 | 0.153 | 0.0687 | 0.348 | 0.118 | 0.108 | 1.14 | 0.226 | 0.159 | 1.07 | 0.157 | 0.105 | 1.14 | 48.9 | 9.98 | 9.55 | 378 | 244 | 244 | 0.284 | 0.998 | 0.258 | 1.06 | 0.0635 | 0.264 | 0.0823 | 0.284 | 0.618 | 2.86 | 46.2 | 45.6 |
        | 512 | 0.814 | 0.136 | 0.0907 | 2.92 | 0.347 | 0.157 | 0.9 | 0.268 | 0.221 | 2.98 | 0.965 | 0.746 | 2.75 | 0.351 | 0.178 | 2.96 | 137 | 38.5 | 41 | 945 | 567 | 564 | 0.284 | 1.01 | 0.255 | 1.05 | 0.127 | 0.581 | 0.148 | 0.603 | 1.32 | 6.68 | 113 | 111 |
        | 1,024 | 1.57 | 0.265 | 0.175 | 5.49 | 0.696 | 0.317 | 1.84 | 1.04 | 0.969 | 6.02 | 1.32 | 1.06 | 5.53 | 0.705 | 0.351 | 5.95 | 290 | 84.9 | 92.3 | 1,875 | 762 | 784 | 0.296 | 1.02 | 0.262 | 1.05 | 0.233 | 1.15 | 0.264 | 1.18 | 2.42 | 12.8 | 202 | 199 |
        | 2,000 | 3.17 | 0.529 | 0.333 | 10.8 | 1.36 | 0.607 | 3.58 | 1.53 | 1.35 | 11.9 | 2.14 | 1.67 | 10.8 | 1.37 | 0.683 | 11.7 | 600 | 184 | 192 | 4,089 | 1,143 | 1,156 | 0.319 | 1.03 | 0.369 | 1.14 | 0.436 | 2.16 | 0.485 | 2.21 | 4.37 | 24.6 | 405 | 397 |
        | 4,096 | 6.5 | 1.13 | 0.692 | 23.2 | 2.8 | 1.25 | 7.54 | 2.95 | 2.24 | 25.5 | 4.23 | 2.66 | 22.3 | 2.81 | 1.4 | 24.4 | 1,313 | 405 | 414 | 9,070 | 2,219 | 2,521 | 0.514 | 1.25 | 0.584 | 1.28 | 0.871 | 4.41 | 0.96 | 4.57 | 9.79 | 52.1 | 404 | 408 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0112 | - | - | 0.0101 | - | - | 0.0143 | - | - | 0.0123 | - | - | 0.0097 | - | - | 0.0102 | 0.36 | - | - | 21.3 | - | - | 0.236 | 1.53 | 0.292 | 1.72 | 0.0758 | 0.184 | 0.0958 | 0.207 | 0.277 | 0.577 | 31.8 | 31.5 |
        | 16 | 0.0495 | 0.0176 | 0.0248 | 0.16 | 0.0421 | 0.0353 | 0.0599 | 0.0374 | 0.0376 | 0.177 | 0.0711 | 0.0748 | 0.157 | 0.0421 | 0.0424 | 0.157 | 13.9 | 2.47 | 2.12 | 73.1 | 44.7 | 44.7 | 0.301 | 1.63 | 0.352 | 1.82 | 0.0818 | 0.191 | 0.103 | 0.215 | 0.317 | 1.12 | 32.4 | 31.8 |
        | 64 | 0.198 | 0.0351 | 0.0275 | 0.647 | 0.0822 | 0.042 | 0.234 | 0.0923 | 0.0926 | 0.712 | 0.151 | 0.12 | 0.629 | 0.0799 | 0.0412 | 0.614 | 58.7 | 15.3 | 11.9 | 290 | 174 | 172 | 0.462 | 1.81 | 0.457 | 1.93 | 0.0998 | 0.266 | 0.12 | 0.282 | 0.63 | 2.61 | 32.5 | 32 |
        | 128 | 0.397 | 0.0707 | 0.0527 | 1.29 | 0.166 | 0.0829 | 0.462 | 0.16 | 0.155 | 1.42 | 0.262 | 0.194 | 1.26 | 0.162 | 0.0801 | 1.22 | 125 | 32.6 | 39.6 | 583 | 344 | 347 | 0.518 | 1.82 | 0.484 | 1.96 | 0.13 | 0.355 | 0.15 | 0.38 | 1.01 | 4.5 | 61.5 | 60.6 |
        | 200 | 0.647 | 0.111 | 0.0769 | 2.06 | 0.288 | 0.128 | 0.748 | 0.245 | 0.209 | 2.21 | 0.869 | 0.807 | 1.97 | 0.281 | 0.156 | 1.95 | 202 | 54.5 | 68.3 | 918 | 584 | 575 | 0.522 | 1.85 | 0.495 | 1.97 | 0.196 | 0.594 | 0.23 | 0.649 | 1.37 | 6.57 | 90.6 | 88.3 |
        | 512 | 1.62 | 0.266 | 0.172 | 5.22 | 0.664 | 0.294 | 1.99 | 1.03 | 1.1 | 5.81 | 1.5 | 1.13 | 5.05 | 0.642 | 0.325 | 5.03 | 537 | 161 | 177 | 2,277 | 1,333 | 1,305 | 0.537 | 1.86 | 0.488 | 1.97 | 0.452 | 1.22 | 0.476 | 1.36 | 2.94 | 16.2 | 234 | 231 |
        | 1,024 | 3.21 | 0.546 | 0.334 | 10.9 | 1.31 | 0.596 | 3.97 | 1.61 | 1.51 | 11.7 | 2.26 | 1.66 | 10.2 | 1.28 | 0.66 | 10.1 | 1,145 | 341 | 373 | 4,456 | 1,666 | 1,634 | 0.564 | 1.9 | 0.515 | 2 | 0.829 | 2.34 | 0.869 | 2.54 | 6.29 | 31.5 | 440 | 430 |
        | 2,000 | 6.29 | 1.07 | 0.636 | 21.8 | 2.63 | 1.18 | 8.34 | 3.42 | 2.58 | 24.3 | 4.85 | 3.15 | 20.1 | 2.52 | 1.26 | 20.1 | 2,262 | 692 | 748 | 9,335 | 2,642 | 2,718 | 0.632 | 2 | 0.708 | 2.19 | 1.52 | 4.27 | 1.59 | 4.62 | 13.9 | 66.1 | 853 | 832 |
        | 4,096 | 12.8 | 2.63 | 1.43 | 46.1 | 5.96 | 2.77 | 22.4 | 13.2 | 12.5 | 54.5 | 13.8 | 11.9 | 41.2 | 5.27 | 2.89 | 43.1 | 4,794 | 1,494 | 1,605 | 20,988 | 5,674 | 5,832 | 1.21 | 2.44 | 1.33 | 2.57 | 2.99 | 8.5 | 3.18 | 9.3 | 29.5 | 129 | 848 | 912 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0252 | - | - | 0.0208 | - | - | 0.0309 | - | - | 0.0241 | - | - | 0.0184 | - | - | 0.0183 | 1.78 | - | - | 36.5 | - | - | 0.453 | 2.99 | 0.57 | 3.41 | 0.139 | 0.373 | 0.164 | 0.399 | 0.492 | 1.05 | 52.2 | 51.8 |
        | 16 | 0.124 | 0.0348 | 0.0456 | 0.335 | 0.0843 | 0.0643 | 0.144 | 0.0673 | 0.0661 | 0.369 | 0.126 | 0.128 | 0.295 | 0.0767 | 0.119 | 0.283 | 73.6 | 17.6 | 15.7 | 229 | 133 | 133 | 0.619 | 3.22 | 0.74 | 3.66 | 0.159 | 0.402 | 0.184 | 0.422 | 0.654 | 2.52 | 52.7 | 52.2 |
        | 64 | 0.513 | 0.0679 | 0.0536 | 1.32 | 0.167 | 0.0853 | 0.585 | 0.203 | 0.189 | 1.43 | 0.295 | 0.637 | 1.19 | 0.151 | 0.0759 | 1.14 | 311 | 83.2 | 104 | 890 | 483 | 485 | 0.942 | 3.56 | 0.96 | 3.87 | 0.242 | 0.786 | 0.263 | 0.808 | 1.43 | 7.24 | 96.3 | 94.6 |
        | 128 | 0.952 | 0.139 | 0.107 | 2.67 | 0.336 | 0.17 | 1.19 | 0.917 | 0.931 | 2.94 | 1.1 | 1.05 | 2.39 | 0.306 | 0.152 | 2.3 | 631 | 177 | 225 | 1,748 | 936 | 927 | 1.03 | 3.57 | 1.02 | 3.94 | 0.384 | 1.2 | 0.429 | 1.24 | 2.51 | 13.7 | 182 | 178 |
        | 200 | 1.45 | 0.229 | 0.346 | 4.34 | 0.586 | 0.256 | 1.83 | 1.1 | 1.07 | 4.65 | 1.4 | 1.17 | 3.77 | 0.543 | 0.341 | 3.6 | 996 | 290 | 346 | 2,805 | 1,648 | 1,640 | 1.04 | 3.61 | 1.05 | 3.95 | 0.607 | 1.95 | 0.657 | 2.01 | 3.7 | 21.2 | 227 | 224 |
        | 512 | 3.76 | 0.534 | 0.452 | 10.8 | 1.35 | 0.73 | 4.94 | 1.76 | 1.82 | 12.4 | 2.64 | 1.96 | 9.57 | 1.26 | 0.613 | 9.39 | 2,737 | 772 | 890 | 6,954 | 3,684 | 3,634 | 1.1 | 3.73 | 1.03 | 4.01 | 1.24 | 4.26 | 1.34 | 4.7 | 9.86 | 55.5 | 574 | 564 |
        | 1,024 | 7.07 | 1.35 | 0.982 | 23.4 | 3 | 1.41 | 11.6 | 5.86 | 5.38 | 30.2 | 10.3 | 8.97 | 19.8 | 2.52 | 1.41 | 19.9 | 5,597 | 1,628 | 1,800 | 13,984 | 4,757 | 5,056 | 1.2 | 3.9 | 1.14 | 4.22 | 2.3 | 8.33 | 2.49 | 9.35 | 21.9 | 113 | 1,094 | 1,073 |
        | 2,000 | 14.3 | 2.87 | 2.24 | 45.9 | 6.12 | 3 | 27.1 | 15.5 | 16.4 | 60.2 | 20.2 | 17.6 | 38.9 | 5.09 | 2.91 | 39.9 | 13,636 | 3,285 | 3,608 | - | 8,770 | 9,068 | 2.27 | 4.15 | 2.04 | 4.74 | 4.3 | 16 | 4.69 | 17.9 | 44.2 | 219 | 2,201 | 2,153 |
        | 4,096 | 26.8 | 5.19 | 4.62 | 96.1 | 12.7 | 6.55 | 52.7 | 30.6 | 30.9 | 123 | 39.6 | 34.2 | 79.1 | 10.6 | 6.32 | 91.2 | - | - | - | - | 18,051 | 18,125 | 4.68 | 5.02 | 3.85 | 5.59 | 8.51 | 32.4 | 9.47 | 37.1 | 87.8 | 448 | 2,198 | 2,525 |

<!-- bench:end problem-trajopt_id -->

## Backpropagation through time (`bptt`)

<!-- bench:begin problem-bptt -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | frax |
    |---|---:|---:|---:|---:|---:|
    | Panda | 1.8 | 1.32 | 4.86 | 4.26 | 7.18 |
    | Go2 | 2.31 | 1.56 | 5.27 | 4.55 | 8.2 |
    | G1 | 4.7 | 3.21 | 8 | 6.21 | 17.6 |
    | Talos | 10 | 6.6 | 13.1 | 9.79 | 39.6 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 43.2 | 246 | 48.3 | 204 | 25.5 | 70.7 | 100 | 114 | 135 | 163 |
    | Go2 | 52.5 | 299 | 57.9 | 252 | 21.1 | 59.2 | 101 | 108 | 135 | 161 |
    | G1 | 92.4 | 597 | 95.6 | 481 | 54.5 | 147 | 112 | 168 | 262 | 254 |
    | Talos | 169 | 1,147 | 171 | 915 | 130 | 342 | 166 | 299 | 513 | 427 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 43.2 | 246 | 48.3 | 204 | 25.5 | 70.7 | 99.9 | 114 | 135 | 163 |
        | Go2 | 52.5 | 299 | 57.9 | 252 | 21.1 | 59.2 | 100 | 108 | 135 | 161 |
        | G1 | 92.5 | 598 | 95.6 | 481 | 54.5 | 147 | 112 | 168 | 262 | 255 |
        | Talos | 169 | 1,147 | 171 | 915 | 130 | 342 | 165 | 299 | 502 | 426 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 60.1 | 17.7 | 20.8 | 166 | 21.7 | 12.9 | 64.9 | 29.1 | 33.3 | 170 | 30.8 | 26.1 | 565 | 118 | 146 |
    | Go2 | 74.6 | 19.3 | 19.9 | 205 | 26.9 | 14.9 | 80 | 33 | 31.6 | 209 | 51 | 32.6 | 734 | 139 | 150 |
    | G1 | 161 | 46.7 | 33.5 | 426 | 56.6 | 30.7 | 165 | 53 | 58.7 | 435 | 91.3 | 78.3 | 1,781 | 284 | 227 |
    | Talos | 332 | 83.5 | 64.1 | 818 | 103 | 56.9 | 329 | 96.7 | 79.9 | 819 | 160 | 156 | 4,464 | 684 | 526 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 44 | 250 | 48.9 | 209 | 29.2 | 76.7 | 103 | 122 | 91.4 | 236 |
    | Go2 | 54.1 | 302 | 59.4 | 256 | 32 | 73 | 103 | 116 | 97.4 | 273 |
    | G1 | 102 | 610 | 108 | 499 | 88.4 | 195 | 124 | 196 | 163 | 520 |
    | Talos | 181 | 1,162 | 196 | 941 | 339 | 866 | 213 | 796 | 391 | 994 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 44 | 250 | 48.9 | 209 | 29.2 | 76.7 | 103 | 122 | 91.6 | 236 |
        | Go2 | 54.1 | 302 | 59.5 | 256 | 32 | 73 | 103 | 116 | 97.8 | 274 |
        | G1 | 102 | 608 | 108 | 499 | 88.4 | 195 | 124 | 197 | 164 | 521 |
        | Talos | 181 | 1,162 | 196 | 942 | 339 | 866 | 213 | 796 | 391 | 995 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1,998 | 686 | 540 | 5,386 | 676 | 368 | 2,035 | 713 | 599 | 5,483 | 921 | 655 | 4,754 | 4,359 |
    | Go2 | 2,452 | 768 | 640 | 6,421 | 822 | 447 | 2,526 | 825 | 725 | 6,662 | 1,108 | 754 | 6,867 | 5,348 |
    | G1 | 5,256 | 1,583 | 990 | 13,610 | 1,725 | 924 | 5,490 | 1,695 | 1,257 | 14,192 | 2,656 | 1,942 | 20,183 | 17,000 |
    | Talos | 10,693 | 2,350 | 1,660 | - | 3,175 | 1,724 | 11,465 | 2,926 | 2,457 | - | 4,819 | 3,476 | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 102 | 394 | 119 | 335 | 310 | 1,609 | 462 | 1,644 | 389 | 4,509 |
    | Go2 | 157 | 481 | 164 | 420 | 265 | 1,381 | 352 | 1,494 | 495 | 5,538 |
    | G1 | 414 | 985 | 325 | 897 | 1,047 | 3,334 | 1,107 | 4,130 | 1,079 | OOM |
    | Talos | 993 | 1,909 | 846 | 1,714 | 4,188 | 16,567 | 4,554 | 20,531 | 2,612 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 103 | 395 | 119 | 336 | 311 | 1,609 | 462 | 1,646 | 390 | 4,501 |
        | Go2 | 157 | 481 | 165 | 421 | 266 | 1,382 | 353 | 1,495 | 497 | 5,542 |
        | G1 | 415 | 986 | 326 | 905 | 1,047 | 3,336 | 1,109 | 4,130 | 1,081 | OOM |
        | Talos | 994 | 1,913 | 852 | 1,724 | 4,190 | 16,567 | 4,561 | 20,543 | 2,617 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.8 | - | - | 1.32 | - | - | 4.86 | - | - | 4.26 | - | - | 7.18 | - | - | 43.2 | 246 | 48.3 | 204 | 25.5 | 70.7 | 100 | 114 | 135 | 163 |
        | 16 | 7.59 | 4.5 | 5.97 | 21.3 | 5.56 | 6.42 | 11.1 | 9.15 | 8.75 | 24.2 | 10.2 | 11.5 | 60.8 | 17.4 | 19.9 | 43.4 | 249 | 48.9 | 207 | 26.6 | 72 | 102 | 116 | 80.9 | 127 |
        | 64 | 30.4 | 9.27 | 9.28 | 83.1 | 11 | 6.66 | 34.2 | 14.2 | 13.4 | 86.6 | 17.7 | 19.4 | 271 | 59 | 75.3 | 43.6 | 248 | 49.2 | 207 | 27.2 | 72.8 | 102 | 117 | 85.4 | 175 |
        | 128 | 60.1 | 17.7 | 20.8 | 166 | 21.7 | 12.9 | 64.9 | 29.1 | 33.3 | 170 | 30.8 | 26.1 | 565 | 118 | 146 | 44 | 250 | 48.9 | 209 | 29.2 | 76.7 | 103 | 122 | 91.4 | 236 |
        | 200 | 94 | 24.6 | 19.9 | 255 | 36.6 | 21 | 99 | 39.5 | 34.1 | 263 | 48.7 | 41 | 914 | 186 | 233 | 44.1 | 250 | 49.6 | 210 | 31.5 | 118 | 114 | 169 | 102 | 297 |
        | 512 | 239 | 62.2 | 58.1 | 685 | 86.1 | 48.5 | 248 | 90.1 | 74.8 | 673 | 133 | 90.2 | 2,460 | 482 | 561 | 44.7 | 251 | 50.5 | 212 | 55.2 | 242 | 127 | 257 | 138 | 681 |
        | 1,024 | 482 | 121 | 97.3 | 1,334 | 171 | 95.4 | 499 | 137 | 112 | 1,352 | 234 | 159 | 5,188 | 954 | 1,094 | 45.1 | 291 | 52.3 | 228 | 91.7 | 448 | 168 | 467 | 168 | 1,235 |
        | 2,000 | 946 | 251 | 193 | 2,562 | 332 | 182 | 982 | 381 | 366 | 2,661 | 521 | 430 | 11,172 | 1,984 | 2,150 | 71.5 | 322 | 83.5 | 271 | 158 | 794 | 251 | 816 | 243 | 2,299 |
        | 4,096 | 1,998 | 686 | 540 | 5,386 | 676 | 368 | 2,035 | 713 | 599 | 5,483 | 921 | 655 | - | 4,754 | 4,359 | 102 | 394 | 119 | 335 | 310 | 1,609 | 462 | 1,644 | 389 | 4,509 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.31 | - | - | 1.56 | - | - | 5.27 | - | - | 4.55 | - | - | 8.2 | - | - | 52.5 | 299 | 57.9 | 252 | 21.1 | 59.2 | 101 | 108 | 135 | 161 |
        | 16 | 9.48 | 5.75 | 6.81 | 24.7 | 6.67 | 7.73 | 12.7 | 10.5 | 10.3 | 28.4 | 11.4 | 12.4 | 75.5 | 19.5 | 21 | 53.9 | 301 | 58.8 | 254 | 23.1 | 60.5 | 103 | 110 | 80.2 | 140 |
        | 64 | 38.4 | 10.6 | 9.29 | 101 | 13.5 | 7.93 | 41.4 | 15.5 | 15 | 104 | 20.2 | 15.2 | 360 | 67.5 | 77.1 | 54.2 | 300 | 59.3 | 255 | 26.7 | 65.2 | 102 | 112 | 85.5 | 183 |
        | 128 | 74.6 | 19.3 | 19.9 | 205 | 26.9 | 14.9 | 80 | 33 | 31.6 | 209 | 51 | 32.6 | 734 | 139 | 150 | 54.1 | 302 | 59.4 | 256 | 32 | 73 | 103 | 116 | 97.4 | 273 |
        | 200 | 117 | 28.7 | 25.1 | 316 | 44.9 | 26 | 122 | 48.5 | 35.7 | 320 | 68.8 | 48.8 | 1,164 | 218 | 235 | 54.2 | 302 | 60 | 258 | 34.2 | 125 | 103 | 155 | 109 | 353 |
        | 512 | 323 | 84.7 | 63.9 | 816 | 108 | 58.3 | 314 | 110 | 89.9 | 832 | 153 | 123 | 3,141 | 565 | 575 | 54.9 | 303 | 61.6 | 262 | 52.7 | 210 | 120 | 233 | 140 | 802 |
        | 1,024 | 655 | 156 | 124 | 1,676 | 210 | 116 | 624 | 163 | 133 | 1,643 | 408 | 263 | 6,841 | 1,152 | 1,162 | 55.7 | 387 | 65.3 | 306 | 84.3 | 394 | 141 | 423 | 183 | 1,467 |
        | 2,000 | 1,196 | 308 | 261 | 3,134 | 401 | 219 | 1,232 | 491 | 409 | 3,282 | 582 | 491 | 15,063 | 2,347 | 2,242 | 90 | 389 | 111 | 335 | 139 | 692 | 197 | 740 | 279 | 2,759 |
        | 4,096 | 2,452 | 768 | 640 | 6,421 | 822 | 447 | 2,526 | 825 | 725 | 6,662 | 1,108 | 754 | - | 6,867 | 5,348 | 157 | 481 | 164 | 420 | 265 | 1,381 | 352 | 1,494 | 495 | 5,538 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 4.7 | - | - | 3.21 | - | - | 8 | - | - | 6.21 | - | - | 17.6 | - | - | 92.4 | 597 | 95.6 | 481 | 54.5 | 147 | 112 | 168 | 262 | 254 |
        | 16 | 19.5 | 11.8 | 11.3 | 53.2 | 14.1 | 15.8 | 24 | 17.3 | 16.3 | 53.7 | 19.2 | 23.3 | 198 | 36.9 | 29.9 | 98.5 | 603 | 103 | 490 | 62 | 153 | 113 | 171 | 128 | 267 |
        | 64 | 81.7 | 29.8 | 22.1 | 216 | 28.9 | 15.6 | 84.3 | 36.2 | 31.6 | 215 | 49.7 | 34.1 | 875 | 146 | 112 | 99 | 605 | 104 | 494 | 73.7 | 170 | 118 | 181 | 150 | 359 |
        | 128 | 161 | 46.7 | 33.5 | 426 | 56.6 | 30.7 | 165 | 53 | 58.7 | 435 | 91.3 | 78.3 | 1,781 | 284 | 227 | 102 | 610 | 108 | 499 | 88.4 | 195 | 124 | 196 | 163 | 520 |
        | 200 | 252 | 81.8 | 55.9 | 672 | 91.5 | 52.5 | 259 | 93.8 | 84 | 674 | 127 | 151 | 2,861 | 449 | 370 | 105 | 610 | 112 | 506 | 106 | 260 | 132 | 284 | 215 | 736 |
        | 512 | 658 | 191 | 135 | 1,698 | 221 | 121 | 658 | 184 | 135 | 1,713 | 409 | 322 | 7,937 | 1,168 | 921 | 106 | 775 | 120 | 551 | 182 | 576 | 196 | 627 | 265 | 1,746 |
        | 1,024 | 1,286 | 403 | 265 | 3,486 | 436 | 238 | 1,330 | 532 | 445 | 3,453 | 593 | 488 | 18,358 | 2,564 | 1,962 | 229 | 779 | 152 | 609 | 310 | 977 | 320 | 1,125 | 362 | 3,313 |
        | 2,000 | 2,531 | 845 | 618 | 6,649 | 842 | 455 | 2,624 | 842 | 684 | 6,725 | 1,084 | 719 | - | 6,886 | 5,219 | 259 | 793 | 204 | 684 | 542 | 1,702 | 563 | 2,010 | 596 | 6,220 |
        | 4,096 | 5,256 | 1,583 | 990 | 13,610 | 1,725 | 924 | 5,490 | 1,695 | 1,257 | 14,192 | 2,656 | 1,942 | - | 20,183 | 17,000 | 414 | 985 | 325 | 897 | 1,047 | 3,334 | 1,107 | 4,130 | 1,079 | OOM |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 10 | - | - | 6.6 | - | - | 13.1 | - | - | 9.79 | - | - | 39.6 | - | - | 169 | 1,147 | 171 | 915 | 130 | 342 | 166 | 299 | 513 | 427 |
        | 16 | 40 | 17.1 | 17.4 | 104 | 25.6 | 26.3 | 44.4 | 27 | 25.5 | 107 | 31.5 | 34.2 | 528 | 92.7 | 73.2 | 175 | 1,152 | 186 | 928 | 160 | 362 | 170 | 309 | 340 | 495 |
        | 64 | 159 | 35.6 | 29.1 | 401 | 51.7 | 28.3 | 169 | 53.3 | 62 | 405 | 87.9 | 58.1 | 2,165 | 328 | 267 | 178 | 1,154 | 190 | 934 | 222 | 532 | 188 | 470 | 364 | 710 |
        | 128 | 332 | 83.5 | 64.1 | 818 | 103 | 56.9 | 329 | 96.7 | 79.9 | 819 | 160 | 156 | 4,464 | 684 | 526 | 181 | 1,162 | 196 | 941 | 339 | 866 | 213 | 796 | 391 | 994 |
        | 200 | 511 | 114 | 99 | 1,267 | 171 | 98 | 517 | 127 | 111 | 1,284 | 270 | 168 | 7,391 | 1,088 | 901 | 186 | 1,323 | 202 | 1,020 | 456 | 1,252 | 359 | 1,226 | 398 | 1,476 |
        | 512 | 1,309 | 314 | 211 | 3,377 | 411 | 226 | 1,359 | 510 | 435 | 3,291 | 566 | 484 | 23,175 | 3,247 | 2,574 | 433 | 1,470 | 274 | 1,131 | 806 | 2,448 | 660 | 2,564 | 573 | 3,578 |
        | 1,024 | 2,645 | 760 | 590 | 6,791 | 801 | 445 | 2,772 | 783 | 659 | 6,640 | 1,034 | 712 | - | 8,509 | 7,041 | 484 | 1,476 | 340 | 1,188 | 1,326 | 4,467 | 1,241 | 5,096 | 835 | 6,769 |
        | 2,000 | 5,236 | 1,239 | 872 | 12,683 | 1,563 | 848 | 5,486 | 1,422 | 1,115 | 13,359 | 2,378 | 1,788 | - | 22,333 | 18,877 | 587 | 1,560 | 510 | 1,358 | 2,244 | 8,317 | 2,275 | 9,883 | 1,345 | OOM |
        | 4,096 | 10,693 | 2,350 | 1,660 | - | 3,175 | 1,724 | 11,465 | 2,926 | 2,457 | - | 4,819 | 3,476 | - | - | - | 993 | 1,909 | 846 | 1,714 | 4,188 | 16,567 | 4,554 | 20,531 | 2,612 | - |

<!-- bench:end problem-bptt -->

## Differentiable IK (`ik`)

<!-- bench:begin problem-ik -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0354 | 0.0224 | 0.67 | 0.633 | 0.193 | 99.5 |
    | Go2 | 0.197 | 0.113 | 0.903 | 0.844 | 0.609 | 257 |
    | G1 | 0.285 | 0.15 | 0.957 | 0.863 | 0.882 | 372 |
    | Talos | 0.389 | 0.205 | 1.02 | 0.916 | 1.44 | 581 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1.53 | 4.08 | 2.31 | 4.9 | 0.831 | 2.39 | 21.8 | 22.7 | 3.06 | 3.98 | 142 | 140 |
    | Go2 | 3.37 | 10.6 | 4 | 12.1 | 7.58 | 23.5 | 63.4 | 65.3 | 6.09 | 8.51 | 364 | 377 |
    | G1 | 4.9 | 15.3 | 5.22 | 16.3 | 15.3 | 43.7 | 63.9 | 63.8 | 7.79 | 10.4 | 601 | 597 |
    | Talos | 6.26 | 19.2 | 6.04 | 18.9 | - | - | - | - | 9.94 | 12.9 | 990 | 978 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.54 | 4.1 | 2.32 | 4.92 | 0.839 | 2.4 | 21.8 | 22.7 | 3.28 | 4.25 | 208 | 212 |
        | Go2 | 3.38 | 10.6 | 4.01 | 12.1 | 7.59 | 23.5 | 63.7 | 65.4 | 6.45 | 8.88 | 576 | 565 |
        | G1 | 4.92 | 15.4 | 5.23 | 16.3 | 15.3 | 43.8 | 63.9 | 64.1 | 8.18 | 10.8 | 906 | 923 |
        | Talos | 6.27 | 19.2 | 6.05 | 18.9 | - | - | - | - | 10.3 | 13.3 | 1,560 | 1,467 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 2.47 | 0.282 | 0.169 | 2.83 | 0.426 | 0.246 | 4.15 | 4.16 | 4.47 | 5.87 | 4.49 | 4.44 | 10.2 | 4.9 | 5.19 | 128 | 123 | 129 |
    | Go2 | 17.2 | 2.85 | 1.48 | 18.2 | 1.89 | 1.34 | 20.9 | 37.1 | 44.3 | 23.5 | 37.9 | 39.4 | 39 | 8.47 | 8.83 | 323 | 319 | 314 |
    | G1 | 23.1 | 3.79 | 2.01 | 23 | 2.69 | 1.54 | 25 | 45.8 | 51.1 | 28.4 | 43.2 | 45.6 | 65.8 | 11.5 | 10.1 | 517 | 501 | 493 |
    | Talos | 34.9 | 6.26 | 3.52 | 26.1 | 4.57 | 2.51 | 31.5 | 53.1 | 57.6 | 35.8 | 53.2 | 53.9 | 132 | 19.2 | 16.1 | 786 | 746 | 759 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1.65 | 4.68 | 2.4 | 4.95 | 1.79 | 3.37 | 21.6 | 22.4 | 3.05 | 4.1 | 163 | 163 |
    | Go2 | 4.28 | 12.3 | 11.8 | 14.8 | 36.6 | 51.3 | 65 | 68.1 | 6.55 | 11.6 | 417 | 424 |
    | G1 | 6.42 | 18 | 11.8 | 19.4 | 52.3 | 82.9 | 65.5 | 66.5 | 7.73 | 14.3 | 654 | 676 |
    | Talos | 8.71 | 23.1 | 11.8 | 22.3 | - | - | - | - | 11 | 21.2 | 1,116 | 1,127 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.66 | 4.69 | 2.41 | 4.97 | 1.81 | 3.38 | 21.5 | 22.5 | 3.3 | 4.36 | 214 | 219 |
        | Go2 | 4.3 | 12.3 | 11.8 | 14.9 | 36.7 | 51.3 | 65.1 | 68 | 6.93 | 12 | 600 | 610 |
        | G1 | 6.43 | 18.1 | 11.8 | 19.4 | 52.3 | 82.9 | 65.4 | 66.6 | 8.1 | 14.7 | 953 | 993 |
        | Talos | 8.72 | 23.1 | 11.8 | 22.3 | - | - | - | - | 11.4 | 21.6 | 1,694 | 1,627 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 80.1 | 11.9 | 11 | 91.6 | 11.9 | 6.91 | 110 | 242 | 239 | 175 | 230 | 234 | 479 | 148 | 171 | 874 | 439 | 473 |
    | Go2 | 591 | 106 | 102 | 466 | 59.2 | 33.1 | 798 | 648 | 768 | 913 | 630 | 759 | 2,022 | 351 | 320 | 3,774 | 1,516 | 1,546 |
    | G1 | 804 | 152 | 146 | 614 | 77.9 | 43.8 | 1,043 | 632 | 765 | 1,154 | 624 | 766 | 3,639 | 665 | 555 | 6,390 | 2,571 | 2,533 |
    | Talos | 1,215 | 237 | 226 | 1,237 | 118 | 62.9 | 1,581 | 637 | 774 | 1,655 | 633 | 766 | 8,142 | 1,862 | 1,300 | 11,421 | 5,283 | 5,861 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 3.08 | 6.78 | 4.34 | 12.5 | 4.4 | 18.5 | 21.8 | 44.5 | 22.2 | 83.8 | 163 | 200 |
    | Go2 | 11.2 | 37.4 | 15 | 71.1 | 55.1 | 159 | 96.5 | 318 | 37.5 | 222 | 428 | 552 |
    | G1 | 15.6 | 47 | 18.2 | 80.4 | 95.1 | 261 | 141 | 435 | 43.5 | 295 | 696 | 888 |
    | Talos | 21.9 | 62.2 | 24.1 | 105 | - | - | - | - | 60.3 | 502 | 1,036 | OOM |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 3.11 | 6.81 | 4.38 | 12.6 | 4.43 | 18.6 | 21.8 | 44.5 | 22.6 | 84.3 | 222 | 246 |
        | Go2 | 11.2 | 37.5 | 15.1 | 71.2 | 55.2 | 159 | 96.6 | 318 | 38.2 | 223 | 615 | 726 |
        | G1 | 15.6 | 47.1 | 18.3 | 80.7 | 95.1 | 261 | 141 | 435 | 44.4 | 296 | 1,028 | 1,235 |
        | Talos | 22 | 62.4 | 24.3 | 105 | - | - | - | - | 61.2 | 504 | 1,877 | OOM |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0354 | - | - | 0.0224 | - | - | 0.67 | - | - | 0.633 | - | - | 0.193 | - | - | 99.5 | - | - | 1.53 | 4.08 | 2.31 | 4.9 | 0.831 | 2.39 | 21.8 | 22.7 | 3.06 | 3.98 | 142 | 140 |
        | 16 | 0.268 | 0.0642 | 0.0845 | 0.349 | 0.0911 | 0.125 | 1.16 | 1.31 | 1.27 | 1.27 | 1.35 | 1.72 | 1.33 | 0.773 | 0.941 | 99.5 | 94.4 | 98.8 | 1.53 | 4.13 | 2.31 | 4.69 | 1.24 | 2.72 | 21.4 | 22.4 | 2.88 | 3.68 | 157 | 155 |
        | 64 | 1.35 | 0.124 | 0.0893 | 1.4 | 0.188 | 0.119 | 2.49 | 2.62 | 2.94 | 3.05 | 2.55 | 2.77 | 5.17 | 2.6 | 3.03 | 116 | 110 | 115 | 1.66 | 4.45 | 2.37 | 4.78 | 1.51 | 3.04 | 21.4 | 22.4 | 2.97 | 3.97 | 169 | 160 |
        | 128 | 2.47 | 0.282 | 0.169 | 2.83 | 0.426 | 0.246 | 4.15 | 4.16 | 4.47 | 5.87 | 4.49 | 4.44 | 10.2 | 4.9 | 5.19 | 128 | 123 | 129 | 1.65 | 4.68 | 2.4 | 4.95 | 1.79 | 3.37 | 21.6 | 22.4 | 3.05 | 4.1 | 163 | 163 |
        | 200 | 3.98 | 0.563 | 0.377 | 4.44 | 0.628 | 0.483 | 5.93 | 6.19 | 6.65 | 8.7 | 6.62 | 6.39 | 16.5 | 7.4 | 9.04 | 132 | 128 | 128 | 1.7 | 4.71 | 2.45 | 5.12 | 1.92 | 3.66 | 21.8 | 22.7 | 3.08 | 4.81 | 164 | 167 |
        | 512 | 9.05 | 1.37 | 0.793 | 11.2 | 1.52 | 0.869 | 14.4 | 27.6 | 32.1 | 21.1 | 26.2 | 26.2 | 47.3 | 18.5 | 21.6 | 174 | 175 | 177 | 1.85 | 5.29 | 2.5 | 5.63 | 2.31 | 5.18 | 21.8 | 22.6 | 3.22 | 11.6 | 164 | 165 |
        | 1,024 | 18.6 | 2.94 | 1.75 | 22.8 | 2.98 | 1.73 | 27 | 47 | 48.9 | 41.6 | 45 | 44.3 | 105 | 36.1 | 42.9 | 277 | 216 | 217 | 1.87 | 5.31 | 2.6 | 6.41 | 2.63 | 7.03 | 21.7 | 23.6 | 3.45 | 19.9 | 172 | 161 |
        | 2,000 | 37.6 | 5.58 | 3.6 | 43.8 | 5.84 | 3.38 | 53.3 | 58.9 | 56 | 83 | 58.4 | 59.2 | 215 | 71.5 | 84.3 | 464 | 315 | 312 | 1.94 | 5.38 | 2.99 | 8.51 | 3.19 | 10.7 | 22 | 27.1 | 4.33 | 34.8 | 167 | 164 |
        | 4,096 | 80.1 | 11.9 | 11 | 91.6 | 11.9 | 6.91 | 110 | 242 | 239 | 175 | 230 | 234 | 479 | 148 | 171 | 874 | 439 | 473 | 3.08 | 6.78 | 4.34 | 12.5 | 4.4 | 18.5 | 21.8 | 44.5 | 22.2 | 83.8 | 163 | 200 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.197 | - | - | 0.113 | - | - | 0.903 | - | - | 0.844 | - | - | 0.609 | - | - | 257 | - | - | 3.37 | 10.6 | 4 | 12.1 | 7.58 | 23.5 | 63.4 | 65.3 | 6.09 | 8.51 | 364 | 377 |
        | 16 | 2.67 | 0.649 | 0.654 | 1.81 | 0.479 | 0.57 | 3.26 | 3.5 | 3.46 | 3.51 | 3.56 | 3.81 | 4.15 | 1.66 | 1.46 | 278 | 273 | 279 | 3.58 | 10.8 | 4.05 | 12 | 14.2 | 28.6 | 64.1 | 65.7 | 6.17 | 9.63 | 408 | 406 |
        | 64 | 8.7 | 1.38 | 0.826 | 7.85 | 0.923 | 0.834 | 10.7 | 27 | 31.2 | 11.8 | 25.5 | 29.3 | 17.2 | 4.43 | 4.59 | 275 | 280 | 275 | 3.95 | 11.6 | 11.7 | 14.4 | 27.7 | 39.3 | 64.8 | 67.6 | 6.44 | 10.6 | 411 | 418 |
        | 128 | 17.2 | 2.85 | 1.48 | 18.2 | 1.89 | 1.34 | 20.9 | 37.1 | 44.3 | 23.5 | 37.9 | 39.4 | 39 | 8.47 | 8.83 | 323 | 319 | 314 | 4.28 | 12.3 | 11.8 | 14.8 | 36.6 | 51.3 | 65 | 68.1 | 6.55 | 11.6 | 417 | 424 |
        | 200 | 27.6 | 4.42 | 3.28 | 22.7 | 3.42 | 1.91 | 32.9 | 54.9 | 60.5 | 44.2 | 53.7 | 57 | 62.6 | 12.7 | 14.3 | 358 | 346 | 359 | 4.45 | 12.5 | 11.8 | 15.8 | 37.7 | 54.2 | 65.9 | 69.4 | 6.68 | 14.7 | 417 | 429 |
        | 512 | 71.6 | 11.7 | 10.4 | 58.5 | 7.94 | 4.79 | 87.6 | 45.6 | 43.8 | 115 | 47.4 | 46.3 | 173 | 32.3 | 35.6 | 566 | 477 | 469 | 4.77 | 14.9 | 11.9 | 18.9 | 41.4 | 64 | 65.6 | 77.9 | 7.75 | 32.7 | 424 | 429 |
        | 1,024 | 142 | 22.9 | 23.3 | 148 | 15.6 | 8.63 | 185 | 134 | 136 | 223 | 130 | 134 | 389 | 67.3 | 72 | 925 | 627 | 619 | 5.36 | 17.5 | 12.3 | 26.3 | 42.9 | 84 | 65.9 | 111 | 13.9 | 63.5 | 421 | 442 |
        | 2,000 | 279 | 46 | 48.3 | 228 | 29 | 16.3 | 364 | 327 | 351 | 432 | 314 | 356 | 879 | 138 | 144 | 1,697 | 953 | 945 | 6.37 | 23 | 13.2 | 40.4 | 49.2 | 107 | 74.7 | 174 | 20.8 | 114 | 423 | 431 |
        | 4,096 | 591 | 106 | 102 | 466 | 59.2 | 33.1 | 798 | 648 | 768 | 913 | 630 | 759 | 2,022 | 351 | 320 | 3,774 | 1,516 | 1,546 | 11.2 | 37.4 | 15 | 71.1 | 55.1 | 159 | 96.5 | 318 | 37.5 | 222 | 428 | 552 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.285 | - | - | 0.15 | - | - | 0.957 | - | - | 0.863 | - | - | 0.882 | - | - | 372 | - | - | 4.9 | 15.3 | 5.22 | 16.3 | 15.3 | 43.7 | 63.9 | 63.8 | 7.79 | 10.4 | 601 | 597 |
        | 16 | 3.53 | 0.859 | 0.877 | 2.41 | 0.609 | 0.757 | 3.67 | 3.85 | 3.8 | 4.05 | 3.94 | 4.14 | 7.16 | 2.27 | 1.93 | 401 | 413 | 414 | 5.15 | 15.7 | 5.38 | 16.4 | 21.1 | 49.4 | 64.4 | 64.6 | 7.67 | 12 | 647 | 655 |
        | 64 | 10.7 | 1.86 | 1.03 | 11 | 1.41 | 0.778 | 12.6 | 27 | 32 | 14.3 | 27.5 | 32.4 | 29.9 | 6.03 | 5.75 | 456 | 465 | 466 | 5.89 | 17.2 | 11.7 | 18.8 | 35.5 | 66 | 65.5 | 66.3 | 8.21 | 13.2 | 669 | 664 |
        | 128 | 23.1 | 3.79 | 2.01 | 23 | 2.69 | 1.54 | 25 | 45.8 | 51.1 | 28.4 | 43.2 | 45.6 | 65.8 | 11.5 | 10.1 | 517 | 501 | 493 | 6.42 | 18 | 11.8 | 19.4 | 52.3 | 82.9 | 65.5 | 66.5 | 7.73 | 14.3 | 654 | 676 |
        | 200 | 36.8 | 6.72 | 3.63 | 40.5 | 4.24 | 2.59 | 40.3 | 66.5 | 68.3 | 45.5 | 58.8 | 64.4 | 106 | 17.1 | 17 | 583 | 557 | 539 | 6.68 | 18.2 | 11.8 | 20.4 | 58.9 | 91.3 | 66.3 | 70.8 | 8.51 | 18.5 | 690 | 687 |
        | 512 | 96 | 15.4 | 15 | 105 | 10 | 5.82 | 109 | 51.6 | 54.1 | 144 | 52.8 | 54.7 | 313 | 44.5 | 41.6 | 933 | 739 | 724 | 6.93 | 20.9 | 12 | 23.8 | 70.4 | 123 | 66.9 | 92.5 | 10.2 | 45.7 | 671 | 670 |
        | 1,024 | 194 | 31.6 | 33.3 | 212 | 19.7 | 11.4 | 223 | 129 | 131 | 272 | 125 | 120 | 722 | 88.4 | 87.1 | 1,508 | 967 | 949 | 7.72 | 24 | 12.4 | 31.4 | 75.3 | 142 | 77.2 | 137 | 15.6 | 84.8 | 696 | 679 |
        | 2,000 | 377 | 65 | 68 | 406 | 38.3 | 21.7 | 476 | 310 | 344 | 539 | 298 | 355 | 1,564 | 225 | 185 | 2,891 | 1,486 | 1,487 | 8.83 | 29.8 | 13.4 | 46.8 | 80.8 | 177 | 96.2 | 229 | 25.5 | 151 | 694 | 700 |
        | 4,096 | 804 | 152 | 146 | 614 | 77.9 | 43.8 | 1,043 | 632 | 765 | 1,154 | 624 | 766 | 3,639 | 665 | 555 | 6,390 | 2,571 | 2,533 | 15.6 | 47 | 18.2 | 80.4 | 95.1 | 261 | 141 | 435 | 43.5 | 295 | 696 | 888 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.389 | - | - | 0.205 | - | - | 1.02 | - | - | 0.916 | - | - | 1.44 | - | - | 581 | - | - | 6.26 | 19.2 | 6.04 | 18.9 | 9.94 | 12.9 | 990 | 978 |
        | 16 | 4.59 | 1.26 | 1.3 | 3.25 | 1.14 | 1.33 | 4.35 | 4.79 | 4.5 | 4.92 | 4.95 | 20 | 14.2 | 4.48 | 3.27 | 608 | 622 | 633 | 6.8 | 19.7 | 6.52 | 19.1 | 9.82 | 15.1 | 988 | 1,057 |
        | 64 | 16.4 | 2.55 | 1.42 | 13 | 2.32 | 1.27 | 15.1 | 33.4 | 39.3 | 17.3 | 31.9 | 34.8 | 63.5 | 11 | 8.63 | 692 | 676 | 907 | 7.95 | 22 | 11.7 | 21.6 | 10.4 | 17.4 | 1,010 | 1,106 |
        | 128 | 34.9 | 6.26 | 3.52 | 26.1 | 4.57 | 2.51 | 31.5 | 53.1 | 57.6 | 35.8 | 53.2 | 53.9 | 132 | 19.2 | 16.1 | 786 | 746 | 759 | 8.71 | 23.1 | 11.8 | 22.3 | 11 | 21.2 | 1,116 | 1,127 |
        | 200 | 52.6 | 9.48 | 7.76 | 40.8 | 7.91 | 4.76 | 50.8 | 73.8 | 77.9 | 57.2 | 71.3 | 73.6 | 222 | 30 | 25.7 | 911 | 830 | 841 | 8.98 | 23.5 | 11.9 | 23.9 | 11.9 | 27.4 | 1,139 | 1,144 |
        | 512 | 139 | 22.7 | 23.5 | 154 | 14.5 | 8.24 | 138 | 64.5 | 64.4 | 176 | 62.9 | 62.9 | 732 | 88.5 | 76.5 | 1,444 | 1,096 | 1,081 | 9.7 | 26.9 | 12.2 | 28.3 | 13.8 | 72.1 | 1,041 | 1,040 |
        | 1,024 | 285 | 47.6 | 50.2 | 305 | 36.5 | 16 | 300 | 135 | 138 | 358 | 124 | 133 | 1,576 | 226 | 204 | 2,419 | 1,445 | 1,445 | 10.6 | 31.1 | 13.1 | 38.3 | 21.5 | 135 | 1,042 | 1,038 |
        | 2,000 | 576 | 103 | 104 | 606 | 53.4 | 31.8 | 652 | 298 | 336 | 724 | 289 | 337 | 3,362 | 565 | 524 | 4,914 | 2,410 | 2,344 | 12.3 | 38.7 | 15.5 | 58.1 | 34.6 | 244 | 1,044 | 1,049 |
        | 4,096 | 1,215 | 237 | 226 | 1,237 | 118 | 62.9 | 1,581 | 637 | 774 | 1,655 | 633 | 766 | 8,142 | 1,862 | 1,300 | 11,421 | 5,283 | 5,861 | 21.9 | 62.2 | 24.1 | 105 | 60.3 | 502 | 1,036 | OOM |

<!-- bench:end problem-ik -->
