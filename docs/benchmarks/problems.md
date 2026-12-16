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

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.254 | 0.171 | 0.733 | 0.627 | 0.199 | 0.304 | 0.742 | 0.669 | 165 |
    | Go2 | 0.32 | 0.204 | 0.793 | 0.676 | 0.227 | 0.396 | 0.817 | 0.783 | 199 |
    | G1 | 0.689 | 0.415 | 1.17 | 0.874 | 0.453 | 0.779 | 1.19 | 1.55 | 318 |
    | Talos | 1.37 | 0.881 | 1.9 | 1.25 | 0.844 | 1.53 | 1.86 | 3.73 | 604 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.34 | 30.1 | 6.35 | 31.2 | 6.54 | 31.4 | 2.58 | 7.06 | 4.31 | 8.71 | 12.9 | 27.1 | 110 | 180 |
    | Go2 | 6.6 | 34.9 | 7.6 | 36 | 7.76 | 35.9 | 2.37 | 6.56 | 3.98 | 8.12 | 13.2 | 29.5 | 103 | 213 |
    | G1 | 12.1 | 73.3 | 13 | 74.3 | 13.1 | 74.5 | 5.02 | 12.8 | 7.25 | 16.7 | 18.5 | 38.6 | 165 | 333 |
    | Talos | 22.6 | 144 | 23.7 | 145 | 23.7 | 146 | 8.44 | 22.3 | 12.7 | 29.3 | 28 | 60 | 295 | 580 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.35 | 30.1 | 6.36 | 31.2 | 6.78 | 31.7 | 2.59 | 7.06 | 4.32 | 8.72 | 13.2 | 27.4 | 110 | 180 |
        | Go2 | 6.61 | 34.9 | 7.6 | 36 | 8.1 | 36.2 | 2.37 | 6.57 | 3.99 | 8.13 | 13.6 | 29.8 | 103 | 213 |
        | G1 | 12.1 | 73.3 | 13 | 74.3 | 13.4 | 74.8 | 5.03 | 12.8 | 7.26 | 16.7 | 18.9 | 38.9 | 165 | 332 |
        | Talos | 22.6 | 144 | 23.7 | 145 | 24 | 146 | 8.45 | 22.3 | 12.7 | 29.3 | 28.7 | 60 | 295 | 580 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 8.16 | 2.03 | 1.86 | 22.5 | 2.79 | 2.23 | 8.74 | 3.29 | 3.47 | 22.7 | 4.51 | 3.78 | 8.08 | 2.09 | 2.32 | 38.6 | 4.96 | 3.14 | 35.4 | 7.02 | 5.94 | 61.5 | 30.3 | 36 | 581 | 477 | 519 |
    | Go2 | 10.1 | 2.35 | 2.13 | 25.4 | 3.68 | 2.23 | 10.9 | 3.99 | 4.01 | 25.4 | 6.57 | 3.92 | 10.5 | 2.42 | 2.47 | 50.4 | 6.66 | 3.46 | 45.3 | 8.36 | 6.94 | 82.8 | 30.7 | 38 | 1,615 | 948 | 928 |
    | G1 | 22.3 | 6.08 | 4.18 | 56.3 | 7.3 | 4.8 | 23.5 | 8.07 | 7.23 | 52.6 | 10.2 | 9.73 | 21.8 | 4.45 | 4.19 | 99.8 | 13.4 | 6.9 | 91.2 | 15 | 11.1 | 178 | 36.3 | 45.2 | 1,214 | 1,353 | 1,485 |
    | Talos | 45.9 | 9.2 | 6.94 | 114 | 13.8 | 8.44 | 46.8 | 11.7 | 9.68 | 107 | 17.5 | 12.9 | 46 | 8.7 | 7.12 | 198 | 25.5 | 13.2 | 179 | 28.2 | 18.4 | 449 | 68 | 61.5 | 2,091 | 2,141 | 2,610 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.57 | 30.7 | 6.71 | 31.8 | 6.93 | 31.8 | 2.86 | 8.15 | 4.54 | 9.32 | 11.5 | 26.7 | 166 | 201 |
    | Go2 | 6.94 | 35.4 | 8.1 | 36.4 | 8.15 | 36.3 | 2.79 | 7.59 | 4.39 | 9.11 | 13.5 | 29.5 | 175 | 255 |
    | G1 | 13.5 | 75.7 | 14.8 | 76.5 | 14.7 | 76.5 | 8.15 | 17.8 | 8.26 | 19 | 20.6 | 59 | 271 | 387 |
    | Talos | 24.6 | 147 | 25.8 | 147 | 25.7 | 148 | 18.3 | 64.4 | 14.2 | 83.7 | 38.1 | 116 | 550 | 765 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.58 | 30.8 | 6.72 | 31.9 | 7.28 | 32.1 | 2.87 | 8.16 | 4.55 | 9.33 | 11.8 | 27 | 166 | 202 |
        | Go2 | 6.95 | 35.5 | 8.11 | 36.4 | 8.42 | 36.6 | 2.8 | 7.59 | 4.4 | 9.13 | 13.8 | 29.8 | 175 | 255 |
        | G1 | 13.5 | 75.7 | 14.8 | 76.5 | 15 | 77 | 8.16 | 17.8 | 8.27 | 19 | 21 | 59.3 | 271 | 387 |
        | Talos | 24.6 | 147 | 25.8 | 147 | 26 | 148 | 18.3 | 64.4 | 14.2 | 83.8 | 38.4 | 116 | 551 | 765 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 262 | 57 | 54.1 | 698 | 90.6 | 50.3 | 270 | 89.8 | 80.6 | 709 | 112 | 99.4 | 267 | 35.1 | 39.1 | 1,235 | 158 | 76 | 1,115 | 202 | 154 | 2,607 | 924 | 1,096 | 6,517 | 10,903 |
    | Go2 | 339 | 91.4 | 64.3 | 891 | 108 | 59 | 336 | 99.6 | 81.1 | 813 | 136 | 105 | 317 | 42.6 | 47.3 | 1,603 | 205 | 97.2 | 1,480 | 284 | 186 | 3,934 | 956 | 1,147 | - | - |
    | G1 | 732 | 171 | 112 | 1,798 | 221 | 124 | 726 | 216 | 141 | 1,815 | 279 | 177 | 690 | 93 | 77.7 | 3,254 | 409 | 200 | 2,992 | 601 | 423 | 9,757 | 1,445 | 1,366 | - | - |
    | Talos | 1,469 | 271 | 172 | 3,393 | 426 | 238 | 1,520 | 355 | 249 | 3,437 | 666 | 587 | 1,464 | 192 | 154 | 6,410 | 807 | 389 | 5,894 | 1,082 | 874 | - | 6,120 | 4,628 | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 11.6 | 55.9 | 12.7 | 52.3 | 12.6 | 52.4 | 24.9 | 139 | 45.7 | 159 | 47.7 | 340 | 318 | 470 |
    | Go2 | 14.8 | 63.1 | 15.9 | 60.7 | 16 | 61 | 27.6 | 150 | 34 | 152 | 56.6 | 412 | 492 | 827 |
    | G1 | 48.4 | 138 | 49.4 | 138 | 49.4 | 139 | 95.5 | 303 | 99.8 | 466 | 127 | 1,067 | 805 | 1,326 |
    | Talos | 165 | 263 | 168 | 261 | 168 | 260 | 310 | 1,656 | 335 | 2,350 | 300 | 2,407 | 1,578 | 2,442 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 11.6 | 56 | 12.7 | 52.3 | 13 | 52.9 | 25 | 139 | 45.7 | 159 | 48.1 | 340 | 318 | 471 |
        | Go2 | 14.9 | 63.2 | 16 | 60.8 | 16.4 | 61.4 | 27.6 | 150 | 34.1 | 152 | 56.9 | 412 | 492 | 830 |
        | G1 | 48.4 | 138 | 49.5 | 139 | 49.9 | 140 | 95.5 | 303 | 99.9 | 466 | 128 | 1,072 | 806 | 1,326 |
        | Talos | 165 | 263 | 168 | 261 | 168 | 260 | 310 | 1,656 | 335 | 2,350 | 301 | 2,412 | 1,578 | 2,441 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.254 | - | - | 0.171 | - | - | 0.733 | - | - | 0.627 | - | - | 0.199 | - | - | 0.304 | - | - | 0.742 | - | - | 0.669 | - | - | 165 | - | - | 5.34 | 30.1 | 6.35 | 31.2 | 6.54 | 31.4 | 2.58 | 7.06 | 4.31 | 8.71 | 12.9 | 27.1 | 110 | 180 |
        | 16 | 1.02 | 0.487 | 0.876 | 2.75 | 2.18 | 1.75 | 1.58 | 1.17 | 1.19 | 3.19 | 1.46 | 1.64 | 1.08 | 1.2 | 1.71 | 4.86 | 3.15 | 3.77 | 4.87 | 2.49 | 3.37 | 7.44 | 4.19 | 5.22 | 235 | 213 | 194 | 5.45 | 30.4 | 6.49 | 31.5 | 6.53 | 31.4 | 2.65 | 7.48 | 4.54 | 8.96 | 10.2 | 18 | 122 | 156 |
        | 64 | 4.19 | 1.12 | 1.01 | 11.7 | 1.6 | 1.07 | 4.76 | 2.17 | 2.26 | 11.1 | 3.35 | 2.17 | 4.11 | 1.41 | 2.27 | 19.3 | 2.71 | 1.71 | 18 | 4.52 | 4.54 | 30.9 | 15.5 | 18.7 | 386 | 335 | 350 | 5.52 | 30.5 | 6.58 | 31.6 | 6.53 | 31.4 | 2.7 | 7.61 | 4.6 | 9.02 | 10.6 | 21.3 | 148 | 182 |
        | 128 | 8.16 | 2.03 | 1.86 | 22.5 | 2.79 | 2.23 | 8.74 | 3.29 | 3.47 | 22.7 | 4.51 | 3.78 | 8.08 | 2.09 | 2.32 | 38.6 | 4.96 | 3.14 | 35.4 | 7.02 | 5.94 | 61.5 | 30.3 | 36 | 581 | 477 | 519 | 5.57 | 30.7 | 6.71 | 31.8 | 6.93 | 31.8 | 2.86 | 8.15 | 4.54 | 9.32 | 11.5 | 26.7 | 166 | 201 |
        | 200 | 12.5 | 2.86 | 2.29 | 35.4 | 5.01 | 3.04 | 13.5 | 4.69 | 4.3 | 34.7 | 7.54 | 5.27 | 13 | 3.26 | 3.46 | 61.2 | 8.62 | 4.62 | 54.6 | 9.94 | 7.98 | 98.3 | 46.1 | 57.3 | 995 | 548 | 597 | 5.61 | 30.7 | 6.82 | 31.8 | 6.94 | 31.7 | 3.12 | 9.66 | 6.63 | 16.1 | 12.7 | 31.6 | 171 | 210 |
        | 512 | 32.8 | 7.38 | 5.33 | 86.4 | 11.4 | 6.68 | 35 | 9.41 | 8.06 | 86.2 | 15.6 | 10.9 | 32.4 | 6.43 | 6.08 | 156 | 20.1 | 10.2 | 140 | 22.7 | 15.4 | 250 | 107 | 139 | 2,468 | 1,240 | 1,667 | 5.67 | 30.8 | 6.74 | 31.9 | 6.54 | 31.8 | 5.28 | 23.6 | 8.61 | 23.9 | 16.8 | 59.7 | 183 | 234 |
        | 1,024 | 66.7 | 14.7 | 10.3 | 170 | 22.5 | 12.7 | 67.9 | 19.5 | 16.4 | 176 | 28.6 | 20.5 | 64.2 | 12.6 | 10.5 | 312 | 39.6 | 19.7 | 280 | 43.8 | 37.3 | 533 | 232 | 271 | 5,363 | 2,115 | 3,212 | 5.67 | 30.9 | 6.7 | 31.9 | 6.93 | 31.8 | 7.81 | 39.3 | 14.2 | 45.2 | 20.1 | 102 | 201 | 268 |
        | 2,000 | 128 | 28 | 20.5 | 343 | 44.4 | 24.8 | 132 | 35 | 33.4 | 345 | 80.8 | 67.2 | 128 | 21.9 | 21.1 | 604 | 77.7 | 37.4 | 547 | 131 | 106 | 1,190 | 450 | 542 | 10,871 | 3,537 | 5,766 | 8.3 | 43.8 | 9.46 | 45.1 | 9.39 | 45.2 | 13.5 | 70.6 | 24.4 | 81 | 30.7 | 183 | 243 | 328 |
        | 4,096 | 262 | 57 | 54.1 | 698 | 90.6 | 50.3 | 270 | 89.8 | 80.6 | 709 | 112 | 99.4 | 267 | 35.1 | 39.1 | 1,235 | 158 | 76 | 1,115 | 202 | 154 | 2,607 | 924 | 1,096 | - | 6,517 | 10,903 | 11.6 | 55.9 | 12.7 | 52.3 | 12.6 | 52.4 | 24.9 | 139 | 45.7 | 159 | 47.7 | 340 | 318 | 470 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.32 | - | - | 0.204 | - | - | 0.793 | - | - | 0.676 | - | - | 0.227 | - | - | 0.396 | - | - | 0.817 | - | - | 0.783 | - | - | 199 | - | - | 6.6 | 34.9 | 7.6 | 36 | 7.76 | 35.9 | 2.37 | 6.56 | 3.98 | 8.12 | 13.2 | 29.5 | 103 | 213 |
        | 16 | 1.25 | 0.631 | 1.06 | 3.25 | 0.955 | 1.05 | 1.81 | 1.29 | 1.34 | 3.73 | 1.73 | 1.86 | 1.33 | 1.23 | 1.71 | 6.28 | 1.74 | 1.44 | 6.13 | 2.61 | 3.51 | 10.2 | 4.27 | 5.35 | 389 | 314 | 306 | 6.79 | 35.1 | 7.8 | 36.2 | 7.75 | 36.2 | 2.46 | 6.68 | 4.19 | 8.33 | 11.1 | 20.1 | 124 | 191 |
        | 64 | 5.16 | 1.25 | 1.07 | 12.6 | 1.85 | 1.15 | 5.7 | 2.5 | 2.48 | 13.4 | 3.2 | 2.36 | 5.16 | 1.49 | 2.3 | 25.2 | 3.34 | 1.75 | 22.8 | 5.16 | 4.95 | 42.3 | 14.5 | 17.4 | 928 | 602 | 578 | 6.88 | 35.2 | 7.97 | 36.3 | 8.15 | 36.3 | 2.56 | 6.98 | 4.37 | 8.81 | 11.9 | 24.2 | 152 | 217 |
        | 128 | 10.1 | 2.35 | 2.13 | 25.4 | 3.68 | 2.23 | 10.9 | 3.99 | 4.01 | 25.4 | 6.57 | 3.92 | 10.5 | 2.42 | 2.47 | 50.4 | 6.66 | 3.46 | 45.3 | 8.36 | 6.94 | 82.8 | 30.7 | 38 | 1,615 | 948 | 928 | 6.94 | 35.4 | 8.1 | 36.4 | 8.15 | 36.3 | 2.79 | 7.59 | 4.39 | 9.11 | 13.5 | 29.5 | 175 | 255 |
        | 200 | 16.3 | 3.79 | 2.78 | 40.8 | 6.01 | 3.51 | 17 | 5.71 | 5.75 | 39.7 | 8.78 | 6.23 | 16.5 | 3.48 | 3.55 | 78.7 | 11.2 | 5.85 | 71.1 | 12.1 | 9.36 | 133 | 45.4 | 60.8 | 2,406 | 1,139 | 1,104 | 6.96 | 35.5 | 8.12 | 36.4 | 8.16 | 36.3 | 3.18 | 13.8 | 4.52 | 15.7 | 13.9 | 37.3 | 182 | 264 |
        | 512 | 39.8 | 8.42 | 6.35 | 102 | 14.3 | 7.86 | 42 | 11.3 | 11.6 | 102 | 18.5 | 13.4 | 40.9 | 7.88 | 7.23 | 201 | 25.8 | 13.1 | 180 | 28.8 | 18.4 | 346 | 109 | 149 | 7,273 | 2,408 | 2,322 | 7.04 | 35.5 | 8.03 | 36.5 | 8.15 | 36.3 | 5.35 | 22 | 7.6 | 22.9 | 18.4 | 68.9 | 200 | 304 |
        | 1,024 | 81.3 | 17.7 | 12.4 | 204 | 27.8 | 14.9 | 83.8 | 22.8 | 18.4 | 212 | 35.1 | 23.4 | 81.7 | 15.1 | 13.9 | 401 | 51.4 | 24.7 | 360 | 81 | 87.6 | 758 | 241 | 293 | 15,129 | 5,720 | 5,838 | 7.05 | 50.9 | 8.07 | 47 | 8.15 | 46.9 | 8.49 | 42.1 | 11.2 | 43.1 | 22.5 | 118 | 235 | 370 |
        | 2,000 | 158 | 32.3 | 23.2 | 406 | 53.5 | 29.4 | 164 | 42.2 | 43.7 | 408 | 76.8 | 78.1 | 160 | 28.4 | 27.4 | 784 | 101 | 47.8 | 701 | 158 | 108 | 1,659 | 461 | 572 | - | 10,277 | 10,113 | 10.4 | 51.1 | 11.5 | 52.4 | 11.4 | 52.4 | 14.5 | 75.7 | 18.6 | 77.1 | 35.6 | 211 | 312 | 504 |
        | 4,096 | 339 | 91.4 | 64.3 | 891 | 108 | 59 | 336 | 99.6 | 81.1 | 813 | 136 | 105 | 317 | 42.6 | 47.3 | 1,603 | 205 | 97.2 | 1,480 | 284 | 186 | 3,934 | 956 | 1,147 | - | - | - | 14.8 | 63.1 | 15.9 | 60.7 | 16 | 61 | 27.6 | 150 | 34 | 152 | 56.6 | 412 | 492 | 827 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.689 | - | - | 0.415 | - | - | 1.17 | - | - | 0.874 | - | - | 0.453 | - | - | 0.779 | - | - | 1.19 | - | - | 1.55 | - | - | 318 | - | - | 12.1 | 73.3 | 13 | 74.3 | 13.1 | 74.5 | 5.02 | 12.8 | 7.25 | 16.7 | 18.5 | 38.6 | 165 | 333 |
        | 16 | 2.79 | 1.43 | 1.87 | 7.3 | 1.91 | 2.44 | 3.25 | 2.26 | 2.37 | 7.29 | 2.8 | 3.13 | 2.82 | 1.71 | 2.09 | 12.8 | 3.18 | 3.03 | 12.1 | 3.52 | 3.96 | 21.6 | 5.15 | 6.09 | 469 | 479 | 481 | 13 | 74.5 | 14 | 75.4 | 13.9 | 75.6 | 6.57 | 14.4 | 7.65 | 17.1 | 16.8 | 40.3 | 194 | 292 |
        | 64 | 11.1 | 3.36 | 2.15 | 28.1 | 3.63 | 2.52 | 12.2 | 4.83 | 4.18 | 27.7 | 5.37 | 4.17 | 10.9 | 2.76 | 2.67 | 50.8 | 6.63 | 4.06 | 45.6 | 8.47 | 6.83 | 90.1 | 19.1 | 22.9 | 786 | 851 | 908 | 13.2 | 74.8 | 14.2 | 75.9 | 14.3 | 76 | 7.22 | 16 | 7.73 | 17.8 | 19.7 | 49.6 | 238 | 344 |
        | 128 | 22.3 | 6.08 | 4.18 | 56.3 | 7.3 | 4.8 | 23.5 | 8.07 | 7.23 | 52.6 | 10.2 | 9.73 | 21.8 | 4.45 | 4.19 | 99.8 | 13.4 | 6.9 | 91.2 | 15 | 11.1 | 178 | 36.3 | 45.2 | 1,214 | 1,353 | 1,485 | 13.5 | 75.7 | 14.8 | 76.5 | 14.7 | 76.5 | 8.15 | 17.8 | 8.26 | 19 | 20.6 | 59 | 271 | 387 |
        | 200 | 35.3 | 9.01 | 6.15 | 88.9 | 12.1 | 7.4 | 35.6 | 11 | 8.65 | 85.9 | 15.3 | 13.4 | 34.3 | 7.49 | 7.22 | 157 | 22.4 | 11.8 | 145 | 22.7 | 15.8 | 287 | 55.6 | 72.2 | 1,702 | 1,616 | 1,768 | 13.9 | 75.8 | 14.9 | 76.5 | 15.1 | 76.8 | 9.18 | 21.4 | 8.82 | 34.5 | 22.5 | 83.2 | 283 | 403 |
        | 512 | 93.8 | 22.3 | 13.7 | 218 | 28 | 16.8 | 91.9 | 27.1 | 23.2 | 229 | 35.8 | 24 | 87.6 | 14.8 | 14.3 | 404 | 51.6 | 26.3 | 366 | 79.5 | 86.7 | 800 | 150 | 174 | 4,508 | 3,613 | 5,969 | 14 | 106 | 14.9 | 98.2 | 14.7 | 98.8 | 16 | 51.4 | 15.4 | 66.2 | 30.7 | 160 | 310 | 464 |
        | 1,024 | 175 | 43.7 | 27.8 | 466 | 55.8 | 31.6 | 189 | 53.5 | 47.1 | 465 | 82.8 | 80.9 | 175 | 26.2 | 26.9 | 811 | 102 | 51.2 | 726 | 160 | 120 | 1,753 | 282 | 344 | 10,386 | 8,285 | 9,441 | 21.5 | 107 | 22.4 | 97.8 | 22.3 | 98.7 | 27.5 | 85.5 | 28.2 | 129 | 43.1 | 291 | 368 | 589 |
        | 2,000 | 361 | 83.8 | 51.1 | 893 | 108 | 61.1 | 359 | 109 | 77.4 | 875 | 134 | 95.6 | 343 | 45 | 44.7 | 1,560 | 200 | 99 | 1,466 | 288 | 203 | 3,722 | 577 | 669 | - | 14,730 | 15,670 | 30.2 | 107 | 31.6 | 108 | 31.5 | 109 | 47 | 154 | 49 | 229 | 69.3 | 553 | 506 | 814 |
        | 4,096 | 732 | 171 | 112 | 1,798 | 221 | 124 | 726 | 216 | 141 | 1,815 | 279 | 177 | 690 | 93 | 77.7 | 3,254 | 409 | 200 | 2,992 | 601 | 423 | 9,757 | 1,445 | 1,366 | - | - | - | 48.4 | 138 | 49.4 | 138 | 49.4 | 139 | 95.5 | 303 | 99.8 | 466 | 127 | 1,067 | 805 | 1,326 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Pin 8T (Py) | Pin 16T (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.37 | - | - | 0.881 | - | - | 1.9 | - | - | 1.25 | - | - | 0.844 | - | - | 1.53 | - | - | 1.86 | - | - | 3.73 | - | - | 604 | - | - | 22.6 | 144 | 23.7 | 145 | 23.7 | 146 | 8.44 | 22.3 | 12.7 | 29.3 | 28 | 60 | 295 | 580 |
        | 16 | 5.53 | 2.26 | 3.17 | 14.4 | 3.6 | 4.44 | 6.31 | 3.32 | 3.41 | 13.5 | 4.72 | 5.27 | 5.82 | 2.8 | 2.42 | 25 | 6.52 | 6.21 | 22.7 | 5.11 | 4.94 | 52.9 | 11.7 | 8.35 | 815 | 797 | 877 | 23.7 | 146 | 24.9 | 146 | 24.9 | 147 | 9.41 | 22.8 | 13.3 | 29.9 | 31.5 | 73.3 | 349 | 514 |
        | 64 | 22.7 | 5.01 | 3.45 | 56.1 | 7.02 | 4.17 | 24 | 6.28 | 5.98 | 53.6 | 9.71 | 8.06 | 22.2 | 5.31 | 4.29 | 97.6 | 12.9 | 6.6 | 89.2 | 14.6 | 10.9 | 215 | 32.4 | 31.1 | 1,375 | 1,343 | 1,605 | 24.2 | 146 | 25.3 | 147 | 25.3 | 147 | 10.2 | 42.9 | 13.6 | 56.5 | 34.4 | 91.3 | 451 | 628 |
        | 128 | 45.9 | 9.2 | 6.94 | 114 | 13.8 | 8.44 | 46.8 | 11.7 | 9.68 | 107 | 17.5 | 12.9 | 46 | 8.7 | 7.12 | 198 | 25.5 | 13.2 | 179 | 28.2 | 18.4 | 449 | 68 | 61.5 | 2,091 | 2,141 | 2,610 | 24.6 | 147 | 25.8 | 147 | 25.7 | 148 | 18.3 | 64.4 | 14.2 | 83.7 | 38.1 | 116 | 550 | 765 |
        | 200 | 70.1 | 14 | 10 | 169 | 23.1 | 13.8 | 72.2 | 18.4 | 15 | 170 | 28.1 | 19.3 | 69.1 | 13.2 | 14.9 | 309 | 43.7 | 23.4 | 285 | 43.7 | 28.4 | 736 | 93.8 | 100 | 2,971 | 2,518 | 3,394 | 24.8 | 147 | 25.9 | 147 | 25.9 | 148 | 25.6 | 103 | 25.3 | 137 | 41.4 | 170 | 572 | 795 |
        | 512 | 180 | 34.3 | 21.8 | 432 | 54.7 | 31.7 | 182 | 68.2 | 55 | 432 | 88.8 | 78.5 | 179 | 26.4 | 26.5 | 789 | 106 | 51.6 | 730 | 158 | 114 | 2,075 | 241 | 216 | 8,643 | 5,918 | 10,094 | 40.7 | 203 | 42 | 189 | 42.2 | 190 | 48.5 | 220 | 48.2 | 301 | 58 | 327 | 619 | 919 |
        | 1,024 | 366 | 67.6 | 69.6 | 892 | 108 | 61.3 | 373 | 96.1 | 85.3 | 865 | 127 | 103 | 363 | 57.9 | 50.8 | 1,576 | 205 | 99.9 | 1,440 | 253 | 177 | 4,641 | 539 | 427 | 18,995 | 10,279 | - | 58.1 | 203 | 59.8 | 189 | 59.4 | 190 | 86.2 | 432 | 93.5 | 594 | 88 | 618 | 737 | 1,147 |
        | 2,000 | 708 | 131 | 97.2 | 1,771 | 209 | 117 | 749 | 170 | 114 | 1,620 | 255 | 239 | 717 | 90.8 | 111 | 3,088 | 397 | 193 | 2,877 | 542 | 375 | 10,569 | 1,714 | 1,109 | - | - | - | 93 | 222 | 94.6 | 223 | 93.8 | 223 | 161 | 812 | 168 | 1,147 | 148 | 1,142 | 989 | 1,557 |
        | 4,096 | 1,469 | 271 | 172 | 3,393 | 426 | 238 | 1,520 | 355 | 249 | 3,437 | 666 | 587 | 1,464 | 192 | 154 | 6,410 | 807 | 389 | 5,894 | 1,082 | 874 | - | 6,120 | 4,628 | - | - | - | 165 | 263 | 168 | 261 | 168 | 260 | 310 | 1,656 | 335 | 2,350 | 300 | 2,407 | 1,578 | 2,442 |

<!-- bench:end problem-sim -->

## Floating-base simulation with contacts (`sim_contacts`)

<!-- bench:begin problem-sim_contacts -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | Pin (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 0.724 | 0.594 | 1.3 | 1.18 | 0.795 | 0.842 | 1.56 |
    | G1 | 1.26 | 0.927 | 1.8 | 1.45 | 1.31 | 0.959 | 1.64 |
    | Talos | 2.31 | 1.57 | 2.83 | 2.07 | 2.4 | 1.67 | 2.32 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Go2 | 16 | 90 | 17.8 | 91.2 | 17.6 | 91.4 |
    | G1 | 24.3 | 143 | 26 | 143 | 25.8 | 144 |
    | Talos | 42.1 | 256 | 43.6 | 255 | 43.8 | 256 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Go2 | 16 | 89.7 | 17.8 | 91.2 | 18 | 91.7 |
        | G1 | 24.3 | 143 | 26 | 143 | 26.2 | 144 |
        | Talos | 42.1 | 256 | 43.6 | 255 | 44.2 | 256 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 23.4 | 5.9 | 4.73 | 73.2 | 10.2 | 5.58 | 24.3 | 7.4 | 6.62 | 73.5 | 13.2 | 8.39 | 23.3 | 5.33 | 5.23 | 110 | 14.3 | 8.1 | 155 |
    | G1 | 39.9 | 9.55 | 7.4 | 119 | 15.9 | 9.47 | 41.4 | 12.2 | 9.61 | 120 | 19.8 | 14.2 | 39.8 | 7.04 | 7.32 | 127 | 15.7 | 8.36 | 168 |
    | Talos | 73.8 | 14.5 | 11.8 | 222 | 26.3 | 14.7 | 77.3 | 19.4 | 18 | 227 | 31.5 | 23.3 | 73.6 | 10.7 | 11.6 | 212 | 27.5 | 14.6 | 259 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Go2 | 34.8 | 111 | 28.8 | 106 | 29.1 | 106 |
    | G1 | 60.5 | 180 | 48.5 | 170 | 47.7 | 170 |
    | Talos | 111 | 330 | 89.9 | 310 | 90.2 | 309 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Go2 | 34.8 | 111 | 28.8 | 106 | 29.4 | 106 |
        | G1 | 60.5 | 180 | 48.3 | 170 | 48.2 | 170 |
        | Talos | 111 | 330 | 89.9 | 310 | 90.7 | 310 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 760 | 164 | 112 | 2,401 | 325 | 164 | 774 | 219 | 163 | 2,374 | 358 | 217 | 813 | 99.4 | 82.7 | 3,585 | 438 | 237 | 4,989 |
    | G1 | 1,265 | 286 | 187 | 3,791 | 489 | 261 | 1,350 | 347 | 255 | 3,863 | 578 | 347 | 1,286 | 163 | 198 | 3,890 | 495 | 252 | 5,413 |
    | Talos | 2,425 | 437 | 299 | 6,782 | 829 | 440 | 2,485 | 513 | 403 | 6,614 | 1,048 | 721 | 2,469 | 323 | 241 | 6,824 | 868 | 440 | 8,214 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Go2 | 61.7 | 139 | 55.3 | 129 | 55.1 | 129 |
    | G1 | 109 | 227 | 96.1 | 211 | 95.6 | 213 |
    | Talos | 204 | 437 | 183 | 414 | 182 | 410 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Go2 | 61.8 | 139 | 55.4 | 129 | 55.8 | 130 |
        | G1 | 109 | 227 | 96.2 | 211 | 96.6 | 214 |
        | Talos | 204 | 437 | 183 | 414 | 183 | 411 |


=== "Batch sweep"

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.724 | - | - | 0.594 | - | - | 1.3 | - | - | 1.18 | - | - | 0.795 | - | - | 0.842 | - | - | 1.56 | 16 | 90 | 17.8 | 91.2 | 17.6 | 91.4 |
        | 16 | 2.9 | 1.38 | 2.4 | 9.67 | 2.67 | 2.96 | 3.64 | 2.38 | 2.33 | 10.1 | 3.53 | 3.59 | 3.05 | 1.87 | 3.41 | 13.8 | 3.54 | 3.96 | 19.9 | 17.5 | 95.5 | 19.4 | 97.5 | 19.2 | 97.1 |
        | 64 | 11.7 | 3.2 | 2.96 | 37.7 | 5.22 | 2.95 | 12.7 | 4.28 | 3.98 | 38.4 | 7.15 | 4.74 | 11.8 | 3.19 | 3.35 | 53.6 | 7.09 | 4.16 | 77.8 | 30.5 | 108 | 28 | 104 | 27.8 | 104 |
        | 128 | 23.4 | 5.9 | 4.73 | 73.2 | 10.2 | 5.58 | 24.3 | 7.4 | 6.62 | 73.5 | 13.2 | 8.39 | 23.3 | 5.33 | 5.23 | 110 | 14.3 | 8.1 | 155 | 34.8 | 111 | 28.8 | 106 | 29.1 | 106 |
        | 200 | 36.7 | 8.28 | 6.5 | 120 | 16.9 | 9.86 | 38.2 | 11.2 | 8.99 | 117 | 20.2 | 15.5 | 36.1 | 8.07 | 8.99 | 167 | 24 | 14 | 246 | 35.5 | 111 | 29.4 | 106 | 29.2 | 106 |
        | 512 | 94.7 | 21.4 | 14.8 | 310 | 41.5 | 21.4 | 97.8 | 26.1 | 20.7 | 294 | 45.7 | 29.3 | 94.5 | 16.5 | 14.5 | 435 | 56.4 | 31.4 | 613 | 36.6 | 114 | 28.9 | 106 | 28.3 | 106 |
        | 1,024 | 187 | 41.9 | 28.2 | 596 | 79 | 42.4 | 193 | 51.1 | 36.3 | 592 | 90.6 | 91.8 | 187 | 29.2 | 29.9 | 874 | 112 | 61 | 1,251 | 36.2 | 113 | 28.6 | 106 | 28.3 | 105 |
        | 2,000 | 372 | 83.4 | 57.4 | 1,176 | 158 | 80.8 | 377 | 106 | 76.3 | 1,151 | 175 | 114 | 369 | 54.8 | 65.5 | 1,774 | 215 | 117 | 2,467 | 36.6 | 113 | 38.6 | 115 | 38.2 | 115 |
        | 4,096 | 760 | 164 | 112 | 2,401 | 325 | 164 | 774 | 219 | 163 | 2,374 | 358 | 217 | 813 | 99.4 | 82.7 | 3,585 | 438 | 237 | 4,989 | 61.7 | 139 | 55.3 | 129 | 55.1 | 129 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.26 | - | - | 0.927 | - | - | 1.8 | - | - | 1.45 | - | - | 1.31 | - | - | 0.959 | - | - | 1.64 | 24.3 | 143 | 26 | 143 | 25.8 | 144 |
        | 16 | 4.96 | 2.34 | 3.34 | 14.8 | 4.05 | 4.42 | 5.81 | 3.43 | 3.48 | 15.4 | 5.22 | 5.72 | 4.98 | 2.93 | 4.43 | 15.2 | 4.14 | 4.28 | 21.4 | 29.6 | 156 | 31.3 | 157 | 31.2 | 157 |
        | 64 | 19.6 | 4.92 | 4.01 | 59.3 | 7.88 | 4.88 | 21.2 | 6.5 | 5.62 | 60 | 10.6 | 6.87 | 20 | 4.76 | 4.64 | 60.9 | 8.04 | 4.24 | 84.5 | 51.6 | 175 | 45.9 | 167 | 45.6 | 167 |
        | 128 | 39.9 | 9.55 | 7.4 | 119 | 15.9 | 9.47 | 41.4 | 12.2 | 9.61 | 120 | 19.8 | 14.2 | 39.8 | 7.04 | 7.32 | 127 | 15.7 | 8.36 | 168 | 60.5 | 180 | 48.5 | 170 | 47.7 | 170 |
        | 200 | 61.6 | 14.3 | 10.1 | 184 | 26.5 | 15.4 | 63.9 | 19 | 16.1 | 200 | 31.6 | 27.7 | 65.2 | 11.9 | 12.7 | 190 | 27.1 | 15.7 | 261 | 60.4 | 178 | 48.1 | 170 | 48.6 | 170 |
        | 512 | 161 | 35.6 | 22.1 | 476 | 64 | 34.5 | 163 | 43.8 | 32 | 482 | 94 | 58.2 | 155 | 25.7 | 21.5 | 485 | 62.6 | 32.4 | 670 | 63.7 | 183 | 48.1 | 169 | 48 | 170 |
        | 1,024 | 316 | 71.4 | 42.5 | 1,006 | 123 | 67.1 | 327 | 88.6 | 62 | 1,023 | 143 | 104 | 318 | 49.6 | 43.4 | 969 | 123 | 64.6 | 1,362 | 63.2 | 183 | 47.8 | 169 | 47.9 | 169 |
        | 2,000 | 611 | 134 | 84.2 | 1,961 | 240 | 129 | 642 | 187 | 120 | 1,838 | 281 | 166 | 611 | 99.6 | 70.8 | 1,902 | 248 | 124 | 2,630 | 63.7 | 184 | 65.9 | 186 | 65.9 | 186 |
        | 4,096 | 1,265 | 286 | 187 | 3,791 | 489 | 261 | 1,350 | 347 | 255 | 3,863 | 578 | 347 | 1,286 | 163 | 198 | 3,890 | 495 | 252 | 5,413 | 109 | 227 | 96.1 | 211 | 95.6 | 213 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.31 | - | - | 1.57 | - | - | 2.83 | - | - | 2.07 | - | - | 2.4 | - | - | 1.67 | - | - | 2.32 | 42.1 | 256 | 43.6 | 255 | 43.8 | 256 |
        | 16 | 9.39 | 3.67 | 5.11 | 25.2 | 6.76 | 7.69 | 10.2 | 4.74 | 4.86 | 28.3 | 8.15 | 8.93 | 9.32 | 4.04 | 6.66 | 26.6 | 7.06 | 7.33 | 32.6 | 58.3 | 287 | 60 | 287 | 60.3 | 287 |
        | 64 | 36.9 | 7.51 | 6.03 | 101 | 13.3 | 7.5 | 38.8 | 9.26 | 7.78 | 111 | 16.8 | 13.4 | 36.7 | 6.47 | 6.54 | 106 | 13.9 | 7.22 | 129 | 95 | 320 | 86.4 | 304 | 86.3 | 304 |
        | 128 | 73.8 | 14.5 | 11.8 | 222 | 26.3 | 14.7 | 77.3 | 19.4 | 18 | 227 | 31.5 | 23.3 | 73.6 | 10.7 | 11.6 | 212 | 27.5 | 14.6 | 259 | 111 | 330 | 89.9 | 310 | 90.2 | 309 |
        | 200 | 117 | 23.5 | 16.3 | 351 | 44.9 | 25.8 | 121 | 28.5 | 23.1 | 338 | 74.2 | 32.8 | 123 | 17.7 | 19.7 | 335 | 47.2 | 27.1 | 403 | 110 | 328 | 90.5 | 310 | 90.6 | 310 |
        | 512 | 303 | 58.1 | 35.6 | 855 | 105 | 57.7 | 305 | 68.5 | 51.8 | 824 | 119 | 103 | 294 | 41.2 | 41 | 853 | 109 | 55.8 | 1,028 | 115 | 336 | 90.8 | 310 | 89.4 | 309 |
        | 1,024 | 594 | 113 | 71.2 | 1,646 | 210 | 113 | 611 | 144 | 101 | 1,624 | 240 | 147 | 592 | 76.7 | 76.2 | 1,727 | 222 | 113 | 2,059 | 116 | 338 | 92 | 314 | 90.4 | 312 |
        | 2,000 | 1,160 | 214 | 150 | 3,208 | 407 | 214 | 1,199 | 265 | 212 | 3,199 | 469 | 283 | 1,189 | 151 | 168 | 3,350 | 425 | 216 | 4,015 | 121 | 344 | 124 | 345 | 123 | 345 |
        | 4,096 | 2,425 | 437 | 299 | 6,782 | 829 | 440 | 2,485 | 513 | 403 | 6,614 | 1,048 | 721 | 2,469 | 323 | 241 | 6,824 | 868 | 440 | 8,214 | 204 | 437 | 183 | 414 | 182 | 410 |

<!-- bench:end problem-sim_contacts -->

## Domain-randomized simulation (`sim_dr`)

<!-- bench:begin problem-sim_dr -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | Pin (C++) | Pin (Py) | frax |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.257 | 0.171 | 0.728 | 0.608 | 0.405 | 0.302 | 0.812 | 0.679 |
    | Go2 | 0.318 | 0.203 | 0.775 | 0.656 | 0.496 | 0.4 | 0.881 | 0.79 |
    | G1 | 0.695 | 0.452 | 1.16 | 0.869 | 0.961 | 0.785 | 1.32 | 1.65 |
    | Talos | 1.43 | 0.807 | 1.87 | 1.25 | 1.95 | 1.52 | 2.11 | 3.71 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.24 | 31.3 | 6.17 | 32.1 | 6.54 | 32.2 | 12.9 | 27.1 |
    | Go2 | 6.48 | 36.4 | 7.49 | 37.2 | 7.77 | 37.1 | 13.3 | 29.5 |
    | G1 | 11.8 | 75.9 | 12.7 | 76.5 | 12.7 | 76.5 | 18.5 | 38.6 |
    | Talos | 22.1 | 149 | 23 | 148 | 22.9 | 149 | 28.5 | 59.6 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.26 | 31.3 | 6.18 | 32.2 | 7.01 | 32.7 | 13.3 | 27.4 |
        | Go2 | 6.5 | 36.4 | 7.5 | 37.2 | 8.28 | 37.6 | 13.6 | 29.8 |
        | G1 | 11.8 | 76 | 12.8 | 76.5 | 13.6 | 77 | 18.9 | 38.9 |
        | Talos | 22.1 | 149 | 23 | 148 | 23.7 | 149 | 28.8 | 60.1 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 8.2 | 1.94 | 1.86 | 21.4 | 2.99 | 2.2 | 9.08 | 3.48 | 3.02 | 23.2 | 4.7 | 3.59 | 8.89 | 2.23 | 2.6 | 39.2 | 5.2 | 2.82 | 62.7 | 60.6 | 31.3 | 35.2 |
    | Go2 | 10.3 | 2.51 | 2.08 | 25.3 | 3.64 | 2.01 | 11.2 | 4.07 | 4.15 | 26.9 | 5.7 | 4.22 | 10.8 | 2.68 | 2.73 | 50.3 | 6.66 | 3.63 | 72.9 | 82.6 | 31.5 | 36.9 |
    | G1 | 22.1 | 5.88 | 4.12 | 53.5 | 7 | 4.45 | 23.1 | 7.99 | 6.48 | 56.1 | 10.5 | 9.76 | 22.5 | 5.04 | 4.59 | 100 | 13 | 6.73 | 130 | 180 | 35.4 | 44.5 |
    | Talos | 44.9 | 9.36 | 6.83 | 105 | 13.8 | 8.58 | 47.1 | 11.5 | 12.7 | 113 | 17.3 | 13.7 | 45.8 | 9.01 | 8.14 | 197 | 25.2 | 12.8 | 235 | 446 | 73.4 | 61.7 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.43 | 31.9 | 6.61 | 32.7 | 6.55 | 32.6 | 11.5 | 27.6 |
    | Go2 | 6.76 | 36.9 | 7.93 | 37.6 | 7.9 | 37.5 | 13.5 | 30.7 |
    | G1 | 13.2 | 78.3 | 14.4 | 78.7 | 14.3 | 78.6 | 20.9 | 60.6 |
    | Talos | 23.9 | 152 | 25.2 | 152 | 25 | 152 | 37.7 | 119 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.44 | 31.9 | 6.62 | 32.7 | 6.97 | 33.1 | 11.8 | 28 |
        | Go2 | 6.77 | 36.9 | 7.95 | 37.6 | 8.64 | 38.1 | 13.8 | 31.1 |
        | G1 | 13.3 | 78.3 | 14.4 | 78.7 | 14.8 | 79.1 | 21.2 | 61 |
        | Talos | 23.9 | 152 | 25.2 | 152 | 25.5 | 153 | 38 | 120 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 270 | 54.5 | 53.6 | 690 | 91.6 | 50.5 | 280 | 88.1 | 68.5 | 1,117 | 164 | 99.9 | 294 | 37.3 | 32.2 | 1,240 | 159 | 76.2 | 2,030 | 2,635 | 927 | 1,085 |
    | Go2 | 335 | 94.3 | 62.5 | 820 | 108 | 58.6 | 343 | 98.7 | 80.6 | 1,408 | 228 | 150 | 370 | 45.7 | 52.2 | 1,606 | 205 | 96.8 | 2,393 | 3,945 | 949 | 1,160 |
    | G1 | 729 | 169 | 111 | 1,767 | 221 | 123 | 745 | 214 | 144 | 2,488 | 434 | 316 | 807 | 101 | 86 | 3,235 | 410 | 200 | 4,360 | 9,975 | 1,510 | 1,362 |
    | Talos | 1,478 | 275 | 171 | 3,576 | 426 | 235 | 1,516 | 357 | 257 | 4,388 | 798 | 603 | 1,668 | 223 | 151 | 6,313 | 801 | 386 | 7,907 | - | 6,409 | 4,929 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 13.4 | 51.8 | 14.5 | 49.3 | 14.6 | 49.1 | 46.3 | 364 |
    | Go2 | 18 | 59.1 | 19 | 56.8 | 19 | 56.3 | 55 | 449 |
    | G1 | 56.7 | 128 | 58.2 | 127 | 57.9 | 127 | 126 | 1,142 |
    | Talos | 177 | 245 | 181 | 233 | 179 | 232 | 301 | 2,604 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 13.4 | 51.7 | 14.6 | 49.4 | 15.3 | 50.1 | 46.7 | 365 |
        | Go2 | 18.1 | 59.3 | 19.1 | 56.9 | 19.7 | 57.3 | 55.4 | 450 |
        | G1 | 56.8 | 128 | 58.3 | 127 | 59.2 | 129 | 127 | 1,148 |
        | Talos | 177 | 245 | 181 | 233 | 181 | 234 | 302 | 2,605 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.257 | - | - | 0.171 | - | - | 0.728 | - | - | 0.608 | - | - | 0.405 | - | - | 0.302 | - | - | 0.812 | 0.679 | - | - | 5.24 | 31.3 | 6.17 | 32.1 | 6.54 | 32.2 | 12.9 | 27.1 |
        | 16 | 1.04 | 0.542 | 0.989 | 2.75 | 0.712 | 0.885 | 1.58 | 1.21 | 1.23 | 3.33 | 1.51 | 1.68 | 1.15 | 1.28 | 2.34 | 4.83 | 1.24 | 1.14 | 8.22 | 7.37 | 4.44 | 4.79 | 5.31 | 31.5 | 6.36 | 32.4 | 6.54 | 32.2 | 9.83 | 18 |
        | 64 | 4.15 | 1.04 | 1.01 | 10.7 | 1.56 | 0.987 | 4.72 | 2.35 | 2.15 | 11.7 | 2.98 | 2.32 | 4.41 | 1.55 | 2.54 | 19.4 | 2.76 | 1.24 | 31.4 | 30.5 | 15.9 | 18.6 | 5.38 | 31.6 | 6.51 | 32.5 | 6.55 | 32.3 | 10.6 | 21.7 |
        | 128 | 8.2 | 1.94 | 1.86 | 21.4 | 2.99 | 2.2 | 9.08 | 3.48 | 3.02 | 23.2 | 4.7 | 3.59 | 8.89 | 2.23 | 2.6 | 39.2 | 5.2 | 2.82 | 62.7 | 60.6 | 31.3 | 35.2 | 5.43 | 31.9 | 6.61 | 32.7 | 6.55 | 32.6 | 11.5 | 27.6 |
        | 200 | 13 | 3.13 | 2.39 | 34.6 | 5.13 | 3.06 | 13.8 | 4.68 | 4.01 | 36.4 | 7.11 | 5.34 | 13.7 | 3.41 | 3.95 | 60.4 | 8.59 | 4.86 | 97.6 | 96.7 | 48.3 | 55.9 | 5.51 | 31.9 | 6.77 | 32.7 | 6.56 | 32.6 | 12.7 | 32.8 |
        | 512 | 33.1 | 7.26 | 5.64 | 92.3 | 11.4 | 6.74 | 35 | 9.9 | 8.53 | 98.2 | 14.9 | 10.7 | 34.6 | 6.67 | 6.17 | 155 | 20.1 | 10.2 | 250 | 250 | 111 | 129 | 5.61 | 32.1 | 6.68 | 32.9 | 6.54 | 32.7 | 16.8 | 63.1 |
        | 1,024 | 66.3 | 13.9 | 10.8 | 172 | 22.6 | 13 | 69.5 | 20 | 16.5 | 201 | 30.5 | 21.5 | 68.4 | 13.2 | 10.8 | 310 | 39.6 | 19.9 | 503 | 547 | 231 | 277 | 5.68 | 32.5 | 6.8 | 33.3 | 6.96 | 33.1 | 19.7 | 109 |
        | 2,000 | 133 | 26.1 | 19.4 | 336 | 44.8 | 24.8 | 135 | 36.8 | 29.6 | 407 | 75.3 | 62.6 | 138 | 22.3 | 21.2 | 604 | 77.9 | 37.3 | 989 | 1,197 | 441 | 539 | 9.08 | 42 | 10.2 | 42.7 | 10.2 | 42.8 | 30.6 | 196 |
        | 4,096 | 270 | 54.5 | 53.6 | 690 | 91.6 | 50.5 | 280 | 88.1 | 68.5 | 1,117 | 164 | 99.9 | 294 | 37.3 | 32.2 | 1,240 | 159 | 76.2 | 2,030 | 2,635 | 927 | 1,085 | 13.4 | 51.8 | 14.5 | 49.3 | 14.6 | 49.1 | 46.3 | 364 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.318 | - | - | 0.203 | - | - | 0.775 | - | - | 0.656 | - | - | 0.496 | - | - | 0.4 | - | - | 0.881 | 0.79 | - | - | 6.48 | 36.4 | 7.49 | 37.2 | 7.77 | 37.1 | 13.3 | 29.5 |
        | 16 | 1.29 | 0.62 | 1.04 | 3.26 | 0.849 | 0.994 | 1.81 | 1.3 | 1.42 | 3.74 | 1.69 | 1.93 | 1.4 | 1.48 | 2.52 | 6.29 | 1.77 | 1.55 | 9.44 | 10.6 | 4.41 | 5.37 | 6.62 | 36.5 | 7.63 | 37.3 | 7.77 | 37.1 | 11 | 20.2 |
        | 64 | 5.16 | 1.29 | 1.16 | 12.7 | 1.89 | 1.17 | 5.92 | 2.54 | 2.36 | 13.6 | 3.28 | 2.53 | 5.51 | 1.81 | 2.52 | 25.1 | 3.46 | 1.86 | 36.6 | 41.4 | 16.3 | 19.3 | 6.69 | 36.7 | 7.83 | 37.5 | 7.78 | 37.1 | 11.9 | 25 |
        | 128 | 10.3 | 2.51 | 2.08 | 25.3 | 3.64 | 2.01 | 11.2 | 4.07 | 4.15 | 26.9 | 5.7 | 4.22 | 10.8 | 2.68 | 2.73 | 50.3 | 6.66 | 3.63 | 72.9 | 82.6 | 31.5 | 36.9 | 6.76 | 36.9 | 7.93 | 37.6 | 7.9 | 37.5 | 13.5 | 30.7 |
        | 200 | 15.9 | 3.53 | 2.77 | 41.3 | 5.92 | 3.61 | 17.1 | 5.54 | 4.84 | 44.9 | 8.54 | 7.69 | 17.1 | 4.55 | 4.51 | 78.4 | 11.3 | 5.88 | 117 | 132 | 41.8 | 53.9 | 6.83 | 36.9 | 7.95 | 37.7 | 7.78 | 37.5 | 13.9 | 39 |
        | 512 | 40.7 | 8.78 | 6.08 | 102 | 13.7 | 7.98 | 43.3 | 12.8 | 11.4 | 118 | 18.7 | 15.2 | 42.7 | 7.94 | 7.46 | 202 | 25.9 | 13.1 | 294 | 353 | 114 | 148 | 6.93 | 37.5 | 7.91 | 38.2 | 8.17 | 38 | 18 | 73 |
        | 1,024 | 83.3 | 17.6 | 11.7 | 203 | 27.6 | 15.1 | 84.9 | 24.1 | 19 | 241 | 37 | 47.3 | 84.9 | 15.9 | 15.1 | 402 | 51.6 | 24.8 | 588 | 768 | 239 | 293 | 7.5 | 48.4 | 8.52 | 43.6 | 8.61 | 43.3 | 22.1 | 127 |
        | 2,000 | 169 | 32.4 | 23.8 | 400 | 53 | 29 | 166 | 42.5 | 54.3 | 537 | 97 | 79.2 | 180 | 31.5 | 26.6 | 787 | 101 | 47.9 | 1,149 | 1,689 | 465 | 573 | 12.3 | 48.5 | 13.4 | 49.4 | 13.4 | 49.3 | 34.7 | 228 |
        | 4,096 | 335 | 94.3 | 62.5 | 820 | 108 | 58.6 | 343 | 98.7 | 80.6 | 1,408 | 228 | 150 | 370 | 45.7 | 52.2 | 1,606 | 205 | 96.8 | 2,393 | 3,945 | 949 | 1,160 | 18 | 59.1 | 19 | 56.8 | 19 | 56.3 | 55 | 449 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.695 | - | - | 0.452 | - | - | 1.16 | - | - | 0.869 | - | - | 0.961 | - | - | 0.785 | - | - | 1.32 | 1.65 | - | - | 11.8 | 75.9 | 12.7 | 76.5 | 12.7 | 76.5 | 18.5 | 38.6 |
        | 16 | 2.78 | 1.41 | 1.86 | 6.76 | 1.88 | 2.49 | 3.3 | 2.43 | 2.23 | 7.12 | 2.77 | 3.21 | 2.98 | 2.34 | 3.32 | 12.8 | 3.19 | 3.24 | 16.4 | 21.3 | 4.83 | 6.07 | 12.7 | 76.9 | 13.7 | 77.5 | 13.9 | 77.4 | 16.8 | 40.6 |
        | 64 | 11 | 3.19 | 2.1 | 27.8 | 3.64 | 2.55 | 11.7 | 4.84 | 3.98 | 26.8 | 5.53 | 4.48 | 11.4 | 2.97 | 2.92 | 50.2 | 6.64 | 3.57 | 65 | 88.8 | 18.9 | 22.6 | 12.9 | 77.5 | 13.9 | 78 | 13.9 | 77.9 | 19.7 | 50.6 |
        | 128 | 22.1 | 5.88 | 4.12 | 53.5 | 7 | 4.45 | 23.1 | 7.99 | 6.48 | 56.1 | 10.5 | 9.76 | 22.5 | 5.04 | 4.59 | 100 | 13 | 6.73 | 130 | 180 | 35.4 | 44.5 | 13.2 | 78.3 | 14.4 | 78.7 | 14.3 | 78.6 | 20.9 | 60.6 |
        | 200 | 34.5 | 9.12 | 6.16 | 84.6 | 12 | 7.13 | 35.6 | 11.3 | 8.06 | 89.7 | 15.7 | 12.5 | 35.5 | 7.89 | 8.12 | 159 | 22.3 | 11.9 | 202 | 294 | 55.7 | 71.7 | 13.7 | 79.2 | 14.7 | 79.4 | 14.7 | 79.4 | 22.5 | 86.3 |
        | 512 | 87.1 | 22.4 | 13.5 | 223 | 28.2 | 16.3 | 91.3 | 59.7 | 23.4 | 230 | 49 | 29.3 | 92.2 | 16.2 | 15 | 406 | 51 | 25.8 | 521 | 813 | 148 | 161 | 14.8 | 102 | 15.8 | 92.4 | 15.7 | 92.6 | 30.3 | 167 |
        | 1,024 | 176 | 41.9 | 28.1 | 425 | 56.2 | 31.3 | 188 | 78.5 | 66.4 | 493 | 101 | 84.1 | 197 | 24.9 | 27.7 | 809 | 103 | 51.2 | 1,041 | 1,770 | 286 | 346 | 24.7 | 102 | 25.7 | 92.5 | 25.3 | 92.6 | 42.2 | 308 |
        | 2,000 | 349 | 81.5 | 77.1 | 822 | 108 | 60.4 | 366 | 103 | 81.8 | 1,179 | 171 | 113 | 391 | 48.8 | 48.4 | 1,583 | 200 | 98.8 | 2,039 | 3,755 | 587 | 674 | 35.1 | 102 | 36.3 | 103 | 36.3 | 102 | 68.4 | 579 |
        | 4,096 | 729 | 169 | 111 | 1,767 | 221 | 123 | 745 | 214 | 144 | 2,488 | 434 | 316 | 807 | 101 | 86 | 3,235 | 410 | 200 | 4,360 | 9,975 | 1,510 | 1,362 | 56.7 | 128 | 58.2 | 127 | 57.9 | 127 | 126 | 1,142 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.43 | - | - | 0.807 | - | - | 1.87 | - | - | 1.25 | - | - | 1.95 | - | - | 1.52 | - | - | 2.11 | 3.71 | - | - | 22.1 | 149 | 23 | 148 | 22.9 | 149 | 28.5 | 59.6 |
        | 16 | 5.6 | 2.37 | 3.11 | 12.8 | 3.64 | 4.11 | 6.23 | 3.39 | 3.41 | 13.1 | 4.69 | 5.29 | 5.94 | 3.72 | 4.66 | 24.4 | 6.42 | 6.15 | 28.6 | 52.8 | 12 | 8.32 | 22.9 | 150 | 24.3 | 150 | 24.1 | 150 | 31.5 | 74 |
        | 64 | 22.6 | 4.85 | 3.57 | 51.9 | 6.98 | 4.51 | 23.8 | 6.92 | 6.73 | 54.9 | 10.1 | 11.4 | 22.9 | 5.36 | 4.62 | 99.9 | 12.8 | 6.68 | 116 | 215 | 38.6 | 31.4 | 23.5 | 151 | 24.6 | 150 | 24.6 | 151 | 34.4 | 93.1 |
        | 128 | 44.9 | 9.36 | 6.83 | 105 | 13.8 | 8.58 | 47.1 | 11.5 | 12.7 | 113 | 17.3 | 13.7 | 45.8 | 9.01 | 8.14 | 197 | 25.2 | 12.8 | 235 | 446 | 73.4 | 61.7 | 23.9 | 152 | 25.2 | 152 | 25 | 152 | 37.7 | 119 |
        | 200 | 69.9 | 13.9 | 9.94 | 165 | 23.1 | 13.5 | 73.5 | 18.8 | 14.5 | 168 | 28.5 | 19.2 | 74 | 13.9 | 14.9 | 305 | 43.6 | 23.5 | 357 | 738 | 96.8 | 100 | 25.8 | 153 | 26.7 | 152 | 26.4 | 152 | 41 | 176 |
        | 512 | 178 | 33.8 | 22.1 | 420 | 55.1 | 31.6 | 187 | 44 | 63.2 | 472 | 85 | 78.6 | 198 | 32.3 | 23.7 | 790 | 101 | 50.2 | 947 | 2,154 | 239 | 218 | 43.1 | 190 | 43.7 | 177 | 44.1 | 178 | 57.3 | 342 |
        | 1,024 | 362 | 68 | 59.8 | 836 | 107 | 59.8 | 384 | 93.5 | 80.5 | 1,014 | 155 | 101 | 398 | 49 | 49.1 | 1,567 | 199 | 99.4 | 1,897 | 4,687 | 559 | 439 | 61.6 | 192 | 63 | 177 | 62.7 | 178 | 86.7 | 651 |
        | 2,000 | 738 | 131 | 93.9 | 1,635 | 211 | 115 | 748 | 172 | 117 | 2,090 | 351 | 255 | 783 | 98.1 | 77.7 | 3,096 | 392 | 190 | 3,795 | 10,776 | 1,976 | 1,238 | 99.1 | 202 | 101 | 203 | 101 | 202 | 146 | 1,204 |
        | 4,096 | 1,478 | 275 | 171 | 3,576 | 426 | 235 | 1,516 | 357 | 257 | 4,388 | 798 | 603 | 1,668 | 223 | 151 | 6,313 | 801 | 386 | 7,907 | - | 6,409 | 4,929 | 177 | 245 | 181 | 233 | 179 | 232 | 301 | 2,604 |

<!-- bench:end problem-sim_dr -->

## Trajectory optimization on forward dynamics (`trajopt_fd`)

<!-- bench:begin problem-trajopt_fd -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.00446 | 0.00406 | 0.0054 | 0.00494 | 0.0115 | 0.00403 | 0.00552 | 0.0413 | 21.8 |
    | Go2 | 0.00875 | 0.0075 | 0.00957 | 0.00847 | 0.0152 | 0.00752 | 0.00887 | 0.134 | 27.1 |
    | G1 | 0.0176 | 0.0144 | 0.0187 | 0.0156 | 0.0222 | 0.0144 | 0.0175 | 0.425 | 42.2 |
    | Talos | 0.0432 | 0.032 | 0.0443 | 0.0336 | 0.0411 | 0.0343 | 0.0457 | 2.12 | 79.4 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.124 | 0.699 | 0.133 | 0.701 | 0.156 | 0.903 | 0.0451 | 0.127 | 0.0617 | 0.133 | 0.136 | 0.303 |
    | Go2 | 0.262 | 1.38 | 0.27 | 1.38 | 0.392 | 1.75 | 0.0641 | 0.203 | 0.0798 | 0.197 | 0.222 | 0.565 |
    | G1 | 0.584 | 2.97 | 0.595 | 2.96 | 0.787 | 3.35 | 0.154 | 0.439 | 0.155 | 0.4 | 0.338 | 0.65 |
    | Talos | 1.81 | 8.21 | 1.82 | 8.16 | 2.19 | 8.54 | 0.296 | 0.846 | 0.329 | 0.802 | 0.455 | 1.01 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.135 | 0.713 | 0.157 | 0.726 | 0.517 | 1.09 | 0.0624 | 0.139 | 0.0889 | 0.155 | 0.501 | 0.655 |
        | Go2 | 0.271 | 1.39 | 0.296 | 1.4 | 0.669 | 1.86 | 0.0763 | 0.22 | 0.102 | 0.225 | 0.591 | 0.836 |
        | G1 | 0.594 | 2.99 | 0.621 | 2.98 | 0.995 | 3.6 | 0.168 | 0.457 | 0.177 | 0.424 | 0.643 | 0.893 |
        | Talos | 1.82 | 8.22 | 1.84 | 8.19 | 2.37 | 8.98 | 0.314 | 0.864 | 0.353 | 0.833 | 0.749 | 1.28 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.141 | 0.0311 | 0.0255 | 0.523 | 0.0668 | 0.0323 | 0.144 | 0.045 | 0.0425 | 0.513 | 0.0828 | 0.0461 | 0.149 | 0.107 | 0.12 | 0.517 | 0.0686 | 0.0359 | 0.631 | 3.65 | 0.781 | 0.72 | 172 | 142 | 143 |
    | Go2 | 0.285 | 0.0517 | 0.0387 | 0.937 | 0.117 | 0.125 | 0.303 | 0.0949 | 0.083 | 0.926 | 0.171 | 0.335 | 0.305 | 0.16 | 0.152 | 0.974 | 0.121 | 0.0642 | 1.05 | 36 | 6.68 | 6.56 | 581 | 361 | 358 |
    | G1 | 0.605 | 0.105 | 0.0774 | 1.93 | 0.226 | 0.114 | 0.636 | 0.431 | 0.41 | 1.92 | 0.467 | 0.472 | 0.615 | 0.262 | 0.229 | 1.87 | 0.238 | 0.133 | 2.14 | 148 | 39 | 43.6 | 1,473 | 902 | 911 |
    | Talos | 1.56 | 0.244 | 0.227 | 4.03 | 0.524 | 0.272 | 1.72 | 0.706 | 0.661 | 4.32 | 0.914 | 0.751 | 1.54 | 0.558 | 0.461 | 4.43 | 0.565 | 0.501 | 5.81 | 723 | 204 | 252 | 4,539 | 2,602 | 2,593 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.27 | 0.869 | 0.217 | 0.813 | 0.305 | 1.05 | 0.0471 | 0.133 | 0.0656 | 0.148 | 0.286 | 0.955 |
    | Go2 | 0.567 | 1.82 | 0.442 | 1.69 | 0.618 | 2.07 | 0.0964 | 0.383 | 0.116 | 0.382 | 0.532 | 3.05 |
    | G1 | 1.39 | 4.1 | 1.16 | 4.04 | 1.53 | 4.43 | 0.219 | 0.951 | 0.243 | 1.08 | 1.3 | 5.63 |
    | Talos | 4.25 | 11.8 | 4.14 | 12 | 4.52 | 12.4 | 0.82 | 2.73 | 0.86 | 2.52 | 3.47 | 20.2 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.285 | 0.89 | 0.257 | 0.865 | 0.62 | 1.23 | 0.0659 | 0.155 | 0.103 | 0.199 | 0.591 | 1.18 |
        | Go2 | 0.592 | 1.86 | 0.509 | 1.8 | 0.885 | 2.25 | 0.129 | 0.431 | 0.183 | 0.487 | 0.904 | 3.25 |
        | G1 | 1.43 | 4.17 | 1.29 | 4.29 | 1.72 | 5.05 | 0.28 | 1.04 | 0.366 | 1.29 | 1.63 | 6.22 |
        | Talos | 4.35 | 12.1 | 4.46 | 12.5 | 5.42 | 14.1 | 0.947 | 2.97 | 1.15 | 3.04 | 4.38 | 21.9 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 4.64 | 0.881 | 0.546 | 16.3 | 2.06 | 0.965 | 4.91 | 1.13 | 0.819 | 17.1 | 2.33 | 1.23 | 4.53 | 1.18 | 1.13 | 17.1 | 2.16 | 1.07 | 20.1 | 300 | 86.3 | 69.6 | 4,590 | 1,253 | 1,234 |
    | Go2 | 9.24 | 1.55 | 0.917 | 31.5 | 3.68 | 1.73 | 10.6 | 2.61 | 1.99 | 31 | 4.58 | 2.81 | 9.32 | 2.64 | 1.91 | 32.4 | 3.85 | 1.99 | 35.2 | 1,549 | 476 | 490 | 21,013 | 4,990 | 5,164 |
    | G1 | 19.5 | 3 | 2.12 | 62.1 | 7.41 | 3.74 | 28.4 | 12.5 | 12 | 68.3 | 15.7 | 11.9 | 19.3 | 5.47 | 3.84 | 62.7 | 8.22 | 4.4 | 71.5 | 5,591 | 1,680 | 1,786 | - | 12,210 | 12,380 |
    | Talos | 48.1 | 8.08 | 5.64 | 145 | 17.2 | 9.59 | 70.3 | 32.3 | 30.5 | 159 | 40.9 | 35 | 62.8 | 11.5 | 11.1 | 153 | 20 | 11.2 | 204 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.461 | 1.12 | 0.446 | 1.03 | 0.626 | 1.28 | 0.602 | 3.18 | 0.86 | 3.16 | 2.78 | 19.6 |
    | Go2 | 0.987 | 2.23 | 0.933 | 2.12 | 1.17 | 2.49 | 1.74 | 10.7 | 1.86 | 9.82 | 15.2 | 81.1 |
    | G1 | 3.44 | 5.31 | 3.13 | 5.08 | 3.5 | 5.47 | 4.83 | 19.8 | 5.6 | 24.6 | 43.9 | 170 |
    | Talos | 9.93 | 18 | 9.85 | 17.4 | 10.2 | 17.8 | 16.2 | 74.8 | 18 | 78 | 123 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.593 | 1.36 | 0.792 | 1.65 | 1.25 | 2.3 | 0.735 | 3.43 | 1.18 | 3.72 | 3.34 | 21.4 |
        | Go2 | 1.43 | 3.09 | 1.98 | 4.19 | 2.88 | 6.15 | 2.19 | 11.5 | 2.89 | 11.8 | 17.4 | 89.3 |
        | G1 | 4.54 | 7.48 | 8.35 | 14.7 | 11.1 | 18 | 5.95 | 22 | 8.09 | - | 52.4 | 183 |
        | Talos | 13.1 | 24.3 | 27.9 | 52.2 | 30.8 | 54.3 | 19.4 | 81.1 | 35 | 111 | 142 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00446 | - | - | 0.00406 | - | - | 0.0054 | - | - | 0.00494 | - | - | 0.0115 | - | - | 0.00403 | - | - | 0.00552 | 0.0413 | - | - | 21.8 | - | - | 0.124 | 0.699 | 0.133 | 0.701 | 0.156 | 0.903 | 0.0451 | 0.127 | 0.0617 | 0.133 | 0.136 | 0.303 |
        | 16 | 0.0189 | 0.00746 | 0.0128 | 0.0648 | 0.0164 | 0.0144 | 0.019 | 0.0126 | 0.0123 | 0.0656 | 0.0202 | 0.0196 | 0.0271 | 0.0731 | 0.0943 | 0.0652 | 0.0173 | 0.0174 | 0.0797 | 0.39 | 0.178 | 0.175 | 32 | 31.1 | 31.9 | 0.142 | 0.744 | 0.151 | 0.746 | 0.206 | 0.972 | 0.0471 | 0.127 | 0.0646 | 0.136 | 0.153 | 0.382 |
        | 64 | 0.0707 | 0.0155 | 0.0138 | 0.263 | 0.0337 | 0.0167 | 0.0732 | 0.0258 | 0.0194 | 0.262 | 0.043 | 0.0255 | 0.0796 | 0.0846 | 0.11 | 0.266 | 0.0342 | 0.0177 | 0.316 | 1.64 | 0.457 | 0.402 | 96.3 | 82.6 | 83.4 | 0.23 | 0.851 | 0.211 | 0.804 | 0.31 | 1.04 | 0.0471 | 0.127 | 0.0641 | 0.138 | 0.215 | 0.655 |
        | 128 | 0.141 | 0.0311 | 0.0255 | 0.523 | 0.0668 | 0.0323 | 0.144 | 0.045 | 0.0425 | 0.513 | 0.0828 | 0.0461 | 0.149 | 0.107 | 0.12 | 0.517 | 0.0686 | 0.0359 | 0.631 | 3.65 | 0.781 | 0.72 | 172 | 142 | 143 | 0.27 | 0.869 | 0.217 | 0.813 | 0.305 | 1.05 | 0.0471 | 0.133 | 0.0656 | 0.148 | 0.286 | 0.955 |
        | 200 | 0.232 | 0.0441 | 0.0312 | 0.818 | 0.11 | 0.0546 | 0.226 | 0.0677 | 0.0642 | 0.83 | 0.135 | 0.0819 | 0.227 | 0.142 | 0.149 | 0.81 | 0.118 | 0.0665 | 0.982 | 6.58 | 1.44 | 1.21 | 281 | 243 | 243 | 0.275 | 0.877 | 0.225 | 0.817 | 0.301 | 1.07 | 0.0512 | 0.215 | 0.0958 | 0.25 | 0.329 | 1.33 |
        | 512 | 0.563 | 0.114 | 0.0724 | 2.09 | 0.261 | 0.125 | 0.573 | 0.323 | 0.323 | 2.06 | 0.317 | 0.388 | 0.565 | 0.237 | 0.205 | 2.09 | 0.271 | 0.136 | 2.53 | 25.3 | 3.99 | 3.29 | 633 | 503 | 506 | 0.278 | 0.889 | 0.219 | 0.816 | 0.316 | 1.06 | 0.0964 | 0.46 | 0.14 | 0.455 | 0.449 | 2.85 |
        | 1,024 | 1.23 | 0.224 | 0.141 | 4.2 | 0.509 | 0.24 | 1.15 | 0.435 | 0.362 | 4.1 | 0.606 | 0.524 | 1.14 | 0.416 | 0.321 | 4.18 | 0.54 | 0.27 | 5 | 58.5 | 10.6 | 8.67 | 1,074 | 588 | 583 | 0.277 | 0.892 | 0.222 | 0.814 | 0.291 | 1.06 | 0.168 | 0.872 | 0.251 | 0.872 | 0.762 | 5.31 |
        | 2,000 | 2.24 | 0.434 | 0.27 | 8.27 | 1.01 | 0.478 | 2.29 | 0.573 | 0.448 | 8.03 | 1.12 | 0.73 | 2.22 | 0.731 | 0.574 | 8.16 | 1.05 | 0.53 | 9.92 | 132 | 29.6 | 23.7 | 2,103 | 807 | 808 | 0.298 | 0.901 | 0.306 | 0.893 | 0.444 | 1.15 | 0.302 | 1.56 | 0.442 | 1.56 | 1.43 | 9.89 |
        | 4,096 | 4.64 | 0.881 | 0.546 | 16.3 | 2.06 | 0.965 | 4.91 | 1.13 | 0.819 | 17.1 | 2.33 | 1.23 | 4.53 | 1.18 | 1.13 | 17.1 | 2.16 | 1.07 | 20.1 | 300 | 86.3 | 69.6 | 4,590 | 1,253 | 1,234 | 0.461 | 1.12 | 0.446 | 1.03 | 0.626 | 1.28 | 0.602 | 3.18 | 0.86 | 3.16 | 2.78 | 19.6 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00875 | - | - | 0.0075 | - | - | 0.00957 | - | - | 0.00847 | - | - | 0.0152 | - | - | 0.00752 | - | - | 0.00887 | 0.134 | - | - | 27.1 | - | - | 0.262 | 1.38 | 0.27 | 1.38 | 0.392 | 1.75 | 0.0641 | 0.203 | 0.0798 | 0.197 | 0.222 | 0.565 |
        | 16 | 0.0393 | 0.0132 | 0.0194 | 0.12 | 0.0298 | 0.0294 | 0.038 | 0.0217 | 0.0212 | 0.118 | 0.0399 | 0.0417 | 0.0465 | 0.086 | 0.102 | 0.119 | 0.0314 | 0.0348 | 0.133 | 1.87 | 0.539 | 0.491 | 83.9 | 63.6 | 64 | 0.317 | 1.48 | 0.328 | 1.47 | 0.466 | 1.85 | 0.0657 | 0.205 | 0.082 | 0.2 | 0.328 | 0.812 |
        | 64 | 0.143 | 0.0271 | 0.0204 | 0.484 | 0.0586 | 0.0303 | 0.155 | 0.0591 | 0.0507 | 0.464 | 0.0947 | 0.0625 | 0.153 | 0.111 | 0.124 | 0.479 | 0.06 | 0.0326 | 0.528 | 16.3 | 2.64 | 2.37 | 302 | 197 | 197 | 0.517 | 1.8 | 0.426 | 1.65 | 0.608 | 2.02 | 0.07 | 0.291 | 0.0875 | 0.289 | 0.452 | 1.62 |
        | 128 | 0.285 | 0.0517 | 0.0387 | 0.937 | 0.117 | 0.125 | 0.303 | 0.0949 | 0.083 | 0.926 | 0.171 | 0.335 | 0.305 | 0.16 | 0.152 | 0.974 | 0.121 | 0.0642 | 1.05 | 36 | 6.68 | 6.56 | 581 | 361 | 358 | 0.567 | 1.82 | 0.442 | 1.69 | 0.618 | 2.07 | 0.0964 | 0.383 | 0.116 | 0.382 | 0.532 | 3.05 |
        | 200 | 0.44 | 0.0805 | 0.0542 | 1.49 | 0.2 | 0.169 | 0.47 | 0.327 | 0.334 | 1.5 | 0.384 | 0.399 | 0.45 | 0.229 | 0.208 | 1.51 | 0.21 | 0.122 | 1.65 | 58.4 | 11.6 | 11.2 | 933 | 636 | 631 | 0.6 | 1.86 | 0.519 | 1.76 | 0.7 | 2.14 | 0.127 | 0.675 | 0.149 | 0.656 | 0.758 | 4.65 |
        | 512 | 1.15 | 0.189 | 0.123 | 3.74 | 0.455 | 0.39 | 1.29 | 0.484 | 0.45 | 3.73 | 0.661 | 0.566 | 1.15 | 0.428 | 0.319 | 3.74 | 0.476 | 0.25 | 4.27 | 169 | 44.9 | 48.1 | 2,304 | 1,405 | 1,389 | 0.598 | 1.88 | 0.441 | 1.69 | 0.62 | 2.06 | 0.255 | 1.4 | 0.286 | 1.29 | 1.87 | 10.3 |
        | 1,024 | 2.36 | 0.386 | 0.238 | 7.14 | 0.93 | 0.437 | 2.48 | 0.702 | 0.62 | 7.39 | 1.21 | 0.819 | 2.29 | 0.73 | 0.576 | 7.51 | 0.965 | 0.502 | 8.52 | 358 | 104 | 106 | 4,537 | 1,782 | 1,779 | 0.604 | 1.89 | 0.445 | 1.71 | 0.623 | 2.07 | 0.462 | 2.78 | 0.489 | 2.56 | 3.64 | 20 |
        | 2,000 | 4.5 | 0.74 | 0.457 | 14.9 | 1.8 | 0.846 | 4.88 | 1.25 | 1.01 | 14.1 | 2.24 | 1.33 | 4.79 | 1.14 | 0.995 | 15.3 | 1.88 | 0.976 | 16.6 | 729 | 219 | 227 | 9,319 | 2,670 | 2,739 | 0.653 | 1.93 | 0.664 | 1.92 | 0.868 | 2.28 | 0.85 | 5.22 | 0.952 | 4.83 | 7.02 | 37.9 |
        | 4,096 | 9.24 | 1.55 | 0.917 | 31.5 | 3.68 | 1.73 | 10.6 | 2.61 | 1.99 | 31 | 4.58 | 2.81 | 9.32 | 2.64 | 1.91 | 32.4 | 3.85 | 1.99 | 35.2 | 1,549 | 476 | 490 | 21,013 | 4,990 | 5,164 | 0.987 | 2.23 | 0.933 | 2.12 | 1.17 | 2.49 | 1.74 | 10.7 | 1.86 | 9.82 | 15.2 | 81.1 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0176 | - | - | 0.0144 | - | - | 0.0187 | - | - | 0.0156 | - | - | 0.0222 | - | - | 0.0144 | - | - | 0.0175 | 0.425 | - | - | 42.2 | - | - | 0.584 | 2.97 | 0.595 | 2.96 | 0.787 | 3.35 | 0.154 | 0.439 | 0.155 | 0.4 | 0.338 | 0.65 |
        | 16 | 0.0755 | 0.0269 | 0.0367 | 0.23 | 0.0588 | 0.053 | 0.0802 | 0.0478 | 0.047 | 0.226 | 0.078 | 0.233 | 0.0869 | 0.121 | 0.115 | 0.236 | 0.0609 | 0.0692 | 0.268 | 15.6 | 2.63 | 2.38 | 186 | 116 | 117 | 0.769 | 3.47 | 0.787 | 3.45 | 1.02 | 3.84 | 0.161 | 0.45 | 0.164 | 0.411 | 0.495 | 1.29 |
        | 64 | 0.301 | 0.0528 | 0.0398 | 0.969 | 0.114 | 0.0573 | 0.319 | 0.372 | 0.362 | 0.949 | 0.167 | 0.369 | 0.309 | 0.176 | 0.17 | 0.923 | 0.118 | 0.0668 | 1.07 | 69.5 | 16.6 | 12.8 | 743 | 461 | 463 | 1.29 | 4.06 | 1.1 | 3.88 | 1.37 | 4.28 | 0.182 | 0.551 | 0.186 | 0.588 | 0.801 | 3.31 |
        | 128 | 0.605 | 0.105 | 0.0774 | 1.93 | 0.226 | 0.114 | 0.636 | 0.431 | 0.41 | 1.92 | 0.467 | 0.472 | 0.615 | 0.262 | 0.229 | 1.87 | 0.238 | 0.133 | 2.14 | 148 | 39 | 43.6 | 1,473 | 902 | 911 | 1.39 | 4.1 | 1.16 | 4.04 | 1.53 | 4.43 | 0.219 | 0.951 | 0.243 | 1.08 | 1.3 | 5.63 |
        | 200 | 0.954 | 0.16 | 0.11 | 2.96 | 0.384 | 0.197 | 1.04 | 0.458 | 0.467 | 3.01 | 0.593 | 0.521 | 0.969 | 0.417 | 0.352 | 3.15 | 0.414 | 0.238 | 3.35 | 238 | 66.1 | 77.1 | 2,390 | 1,580 | 1,608 | 1.42 | 4.25 | 1.32 | 4.08 | 1.68 | 4.47 | 0.326 | 1.38 | 0.371 | 1.64 | 1.94 | 8.49 |
        | 512 | 2.46 | 0.385 | 0.259 | 7.62 | 0.904 | 0.525 | 2.7 | 0.835 | 0.701 | 7.57 | 1.27 | 0.921 | 2.48 | 0.753 | 0.614 | 7.43 | 0.958 | 0.53 | 8.62 | 646 | 188 | 207 | 5,844 | 3,458 | 3,521 | 1.47 | 4.27 | 1.15 | 4.06 | 1.46 | 4.45 | 0.767 | 2.94 | 0.841 | 3.38 | 4.74 | 20.8 |
        | 1,024 | 4.95 | 0.736 | 0.544 | 15.4 | 1.8 | 0.872 | 5.38 | 1.38 | 1.08 | 15.4 | 2.37 | 1.45 | 4.91 | 1.25 | 1.07 | 15.2 | 1.9 | 1.01 | 17.3 | 1,357 | 396 | 426 | 11,115 | 4,302 | 4,353 | 1.49 | 4.38 | 1.18 | 4.17 | 1.48 | 4.55 | 1.37 | 5.31 | 1.55 | 6.31 | 10 | 43.1 |
        | 2,000 | 9.8 | 1.45 | 1.02 | 30.3 | 3.48 | 1.68 | 11.2 | 3 | 2.73 | 33.1 | 8.49 | 7.03 | 9.65 | 2.93 | 1.95 | 30.4 | 3.91 | 1.98 | 34.6 | 2,650 | 804 | 863 | - | 6,475 | 6,248 | 1.61 | 4.53 | 1.64 | 4.51 | 2.01 | 4.9 | 2.46 | 9.94 | 2.81 | 12.1 | 21.5 | 83.3 |
        | 4,096 | 19.5 | 3 | 2.12 | 62.1 | 7.41 | 3.74 | 28.4 | 12.5 | 12 | 68.3 | 15.7 | 11.9 | 19.3 | 5.47 | 3.84 | 62.7 | 8.22 | 4.4 | 71.5 | 5,591 | 1,680 | 1,786 | - | 12,210 | 12,380 | 3.44 | 5.31 | 3.13 | 5.08 | 3.5 | 5.47 | 4.83 | 19.8 | 5.6 | 24.6 | 43.9 | 170 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0432 | - | - | 0.032 | - | - | 0.0443 | - | - | 0.0336 | - | - | 0.0411 | - | - | 0.0343 | - | - | 0.0457 | 2.12 | - | - | 79.4 | - | - | 1.81 | 8.21 | 1.82 | 8.16 | 2.19 | 8.54 | 0.296 | 0.846 | 0.329 | 0.802 | 0.455 | 1.01 |
        | 16 | 0.191 | 0.054 | 0.084 | 0.527 | 0.128 | 0.148 | 0.205 | 0.107 | 0.107 | 0.521 | 0.344 | 0.376 | 0.199 | 0.207 | 0.162 | 0.554 | 0.207 | 0.211 | 0.721 | 81.4 | 20.9 | 16.2 | 602 | 373 | 371 | 3.03 | 10.9 | 3.06 | 10.8 | 3.42 | 11.2 | 0.32 | 0.871 | 0.356 | 0.83 | 0.841 | 3.41 |
        | 64 | 0.776 | 0.121 | 0.226 | 2.05 | 0.264 | 0.134 | 0.864 | 0.557 | 0.49 | 2.26 | 0.631 | 0.524 | 0.783 | 0.328 | 0.291 | 2.24 | 0.281 | 0.168 | 2.91 | 355 | 100 | 118 | 2,291 | 1,345 | 1,353 | 4.08 | 11.8 | 3.85 | 11.4 | 4.24 | 11.8 | 0.418 | 1.79 | 0.455 | 1.66 | 1.86 | 10.4 |
        | 128 | 1.56 | 0.244 | 0.227 | 4.03 | 0.524 | 0.272 | 1.72 | 0.706 | 0.661 | 4.32 | 0.914 | 0.751 | 1.54 | 0.558 | 0.461 | 4.43 | 0.565 | 0.501 | 5.81 | 723 | 204 | 252 | 4,539 | 2,602 | 2,593 | 4.25 | 11.8 | 4.14 | 12 | 4.52 | 12.4 | 0.82 | 2.73 | 0.86 | 2.52 | 3.47 | 20.2 |
        | 200 | 2.4 | 0.36 | 0.269 | 6.32 | 0.89 | 0.488 | 2.67 | 0.886 | 0.784 | 6.72 | 1.32 | 0.883 | 2.41 | 0.813 | 0.744 | 6.96 | 0.982 | 0.57 | 9.11 | 1,136 | 328 | 392 | 7,455 | 4,771 | 4,742 | 4.43 | 12.5 | 4.26 | 12.1 | 4.66 | 12.4 | 1.22 | 4.48 | 1.29 | 4.09 | 5.28 | 31.6 |
        | 512 | 6.28 | 0.89 | 0.602 | 16.4 | 2.15 | 1.15 | 6.96 | 1.84 | 1.61 | 17.5 | 2.9 | 1.98 | 6.1 | 1.58 | 1.3 | 18 | 2.53 | 1.4 | 23.4 | 3,082 | 883 | 980 | 18,238 | 10,488 | 10,413 | 4.57 | 12.7 | 4.21 | 12.3 | 4.59 | 12.6 | 2.53 | 9.82 | 2.7 | 9.73 | 13.6 | 82.5 |
        | 1,024 | 11.8 | 2.06 | 1.54 | 32.9 | 4.37 | 2.29 | 15 | 6.18 | 5.6 | 39.5 | 11.1 | 9.96 | 11.7 | 3.5 | 2.68 | 37 | 4.96 | 2.75 | 48.2 | 6,252 | 1,838 | 1,973 | - | - | - | 4.84 | 13 | 4.44 | 12.6 | 4.83 | 12.9 | 4.6 | 19.3 | 5.07 | 19.4 | 30 | 163 |
        | 2,000 | 23.5 | 3.87 | 2.88 | 68 | 8.62 | 4.56 | 34.6 | 16.6 | 16 | 78.3 | 21.5 | 17.3 | 28.3 | 6.02 | 5.35 | 75.2 | 9.83 | 5.54 | 95.4 | 15,802 | 3,646 | 3,966 | - | - | - | 5.94 | 14.1 | 5.96 | 14 | 6.33 | 14.4 | 8.13 | 37.3 | 8.86 | 38 | 60 | 317 |
        | 4,096 | 48.1 | 8.08 | 5.64 | 145 | 17.2 | 9.59 | 70.3 | 32.3 | 30.5 | 159 | 40.9 | 35 | 62.8 | 11.5 | 11.1 | 153 | 20 | 11.2 | 204 | - | - | - | - | - | - | 9.93 | 18 | 9.85 | 17.4 | 10.2 | 17.8 | 16.2 | 74.8 | 18 | 78 | 123 | - |

<!-- bench:end problem-trajopt_fd -->

## Trajectory optimization on inverse dynamics (`trajopt_id`)

<!-- bench:begin problem-trajopt_id -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | Pin (C++) | Pin (Py) | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0031 | 0.003 | 0.00488 | 0.00475 | 0.0109 | 0.00327 | 0.00451 | 0.0345 | 14.6 |
    | Go2 | 0.00553 | 0.00518 | 0.00772 | 0.00717 | 0.0132 | 0.00528 | 0.00639 | 0.105 | 15.3 |
    | G1 | 0.011 | 0.00998 | 0.0143 | 0.0127 | 0.018 | 0.0097 | 0.0102 | 0.36 | 21.3 |
    | Talos | 0.0243 | 0.0201 | 0.0304 | 0.0238 | 0.0291 | 0.0184 | 0.0183 | 1.78 | 36.5 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0839 | 0.506 | 0.109 | 0.584 | 0.114 | 0.682 | 0.0287 | 0.0594 | 0.044 | 0.0758 | 0.111 | 0.211 | 24.2 | 23.9 |
    | Go2 | 0.133 | 0.832 | 0.167 | 0.935 | 0.177 | 1.07 | 0.0287 | 0.0779 | 0.0453 | 0.0941 | 0.195 | 0.533 | 23.8 | 23.3 |
    | G1 | 0.237 | 1.53 | 0.299 | 1.73 | 0.356 | 1.9 | 0.0758 | 0.184 | 0.0958 | 0.207 | 0.277 | 0.577 | 31.8 | 31.5 |
    | Talos | 0.457 | 2.99 | 0.584 | 3.43 | 0.645 | 3.37 | 0.139 | 0.373 | 0.164 | 0.399 | 0.492 | 1.05 | 52.2 | 51.8 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.0983 | 0.516 | 0.145 | 0.619 | 0.479 | 0.901 | 0.041 | 0.0759 | 0.0651 | 0.101 | 0.449 | 0.55 | 24.4 | 24.5 |
        | Go2 | 0.147 | 0.848 | 0.204 | 0.972 | 0.529 | 1.23 | 0.0433 | 0.0939 | 0.0673 | 0.116 | 0.526 | 0.761 | 23.5 | 23.2 |
        | G1 | 0.247 | 1.54 | 0.337 | 1.77 | 0.646 | 2.02 | 0.0916 | 0.204 | 0.118 | 0.231 | 0.622 | 0.797 | 32.1 | 31.6 |
        | Talos | 0.469 | 3 | 0.625 | 3.47 | 0.872 | 3.62 | 0.16 | 0.395 | 0.19 | 0.428 | 0.742 | 1.21 | 52.4 | 51.9 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0995 | 0.0234 | 0.0187 | 0.391 | 0.0515 | 0.0256 | 0.112 | 0.0453 | 0.0376 | 0.434 | 0.0758 | 0.0471 | 0.11 | 0.089 | 0.113 | 0.423 | 0.0556 | 0.0284 | 0.504 | 2.87 | 0.629 | 0.465 | 77.5 | 66.8 | 67.8 |
    | Go2 | 0.199 | 0.0374 | 0.028 | 0.677 | 0.0886 | 0.0438 | 0.231 | 0.089 | 0.0909 | 0.744 | 0.157 | 0.118 | 0.211 | 0.127 | 0.124 | 0.687 | 0.0898 | 0.0449 | 0.73 | 29.8 | 5.75 | 5.66 | 245 | 153 | 151 |
    | G1 | 0.388 | 0.0711 | 0.0523 | 1.32 | 0.166 | 0.0827 | 0.466 | 0.159 | 0.158 | 1.4 | 0.263 | 0.195 | 0.414 | 0.199 | 0.171 | 1.26 | 0.162 | 0.0801 | 1.22 | 125 | 32.6 | 39.6 | 583 | 344 | 347 |
    | Talos | 0.931 | 0.136 | 0.102 | 2.67 | 0.336 | 0.17 | 1.19 | 0.972 | 0.924 | 2.95 | 1.08 | 0.953 | 0.956 | 0.367 | 0.283 | 2.39 | 0.306 | 0.152 | 2.3 | 631 | 177 | 225 | 1,748 | 936 | 927 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.169 | 0.598 | 0.157 | 0.652 | 0.181 | 0.752 | 0.0289 | 0.0696 | 0.0471 | 0.0866 | 0.167 | 0.789 | 24.9 | 25 |
    | Go2 | 0.276 | 0.99 | 0.256 | 1.06 | 0.311 | 1.19 | 0.0471 | 0.171 | 0.0641 | 0.189 | 0.515 | 2.04 | 46 | 44.8 |
    | G1 | 0.519 | 1.82 | 0.487 | 1.97 | 0.614 | 2.13 | 0.13 | 0.355 | 0.15 | 0.38 | 1.01 | 4.5 | 61.5 | 60.6 |
    | Talos | 1.03 | 3.57 | 1.02 | 3.96 | 1.15 | 3.85 | 0.384 | 1.2 | 0.429 | 1.24 | 2.51 | 13.7 | 182 | 178 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.187 | 0.621 | 0.208 | 0.717 | 0.539 | 0.988 | 0.0467 | 0.0932 | 0.0826 | 0.139 | 0.529 | 1.03 | 24.9 | 24.4 |
        | Go2 | 0.303 | 1.03 | 0.331 | 1.18 | 0.66 | 1.47 | 0.0792 | 0.223 | 0.135 | 0.29 | 0.794 | 2.25 | 46 | 45.5 |
        | G1 | 0.565 | 1.9 | 0.632 | 2.22 | 0.951 | 2.48 | 0.193 | 0.455 | 0.276 | 0.593 | 1.3 | 5.1 | 61.4 | 60.5 |
        | Talos | 1.14 | 3.77 | 1.35 | 4.52 | 1.68 | 5.17 | 0.517 | 1.44 | 0.719 | 1.75 | 3.23 | 15.4 | 182 | 180 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 3.25 | 0.604 | 0.431 | 12.6 | 1.62 | 0.734 | 3.71 | 1.21 | 1.15 | 13.8 | 2.24 | 1.52 | 3.15 | 0.932 | 0.68 | 13.5 | 1.73 | 0.855 | 16 | 228 | 68.5 | 51.7 | 1,920 | 552 | 573 |
    | Go2 | 6.26 | 1.17 | 0.708 | 23.2 | 2.8 | 1.25 | 7.93 | 2.68 | 2.36 | 25.8 | 4.19 | 2.68 | 6.22 | 1.68 | 1.27 | 22.3 | 2.81 | 1.4 | 24.4 | 1,313 | 405 | 414 | 9,070 | 2,219 | 2,521 |
    | G1 | 13 | 2.4 | 1.49 | 45.8 | 5.97 | 2.75 | 23.4 | 12.4 | 12.6 | 54.6 | 15.2 | 12.1 | 13.5 | 4.03 | 3.11 | 41.2 | 5.27 | 2.89 | 43.1 | 4,794 | 1,494 | 1,605 | 20,988 | 5,674 | 5,832 |
    | Talos | 27 | 5.16 | 4.36 | 96.5 | 12.9 | 6.48 | 53.2 | 31.5 | 30.4 | 122 | 38.4 | 33.9 | 42.6 | 11.3 | 10.3 | 79.1 | 10.6 | 6.32 | 91.2 | - | - | - | - | 18,051 | 18,125 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.316 | 0.743 | 0.367 | 0.778 | 0.44 | 0.869 | 0.352 | 1.51 | 0.407 | 1.57 | 2 | 15.6 | 208 | 205 |
    | Go2 | 0.525 | 1.26 | 0.585 | 1.3 | 0.692 | 1.43 | 0.871 | 4.41 | 0.96 | 4.57 | 9.79 | 52.1 | 404 | 408 |
    | G1 | 1.22 | 2.44 | 1.35 | 2.59 | 1.5 | 2.68 | 2.99 | 8.5 | 3.18 | 9.3 | 29.5 | 129 | 848 | 912 |
    | Talos | 5.68 | 5.05 | 4.01 | 5.63 | 5.87 | 5.21 | 8.51 | 32.4 | 9.47 | 37.1 | 87.8 | 448 | 2,198 | 2,525 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.446 | 0.984 | 0.73 | 1.4 | 1.11 | 1.91 | 0.486 | 1.76 | 0.729 | 2.14 | 2.57 | 17.3 | 212 | 207 |
        | Go2 | 0.969 | 2.13 | 1.67 | 3.37 | 2.44 | 5.03 | 1.32 | 5.29 | 1.99 | 6.56 | 12.4 | 57.2 | 407 | 410 |
        | G1 | 2.31 | 4.6 | 7.76 | 12.2 | 9.08 | 15 | 4.1 | 10.7 | 5.72 | - | 38.6 | 142 | 849 | 917 |
        | Talos | 8.81 | 11.4 | 21.8 | 40.5 | 26.3 | 42.4 | 11.7 | 38.7 | 26.6 | 70.3 | 108 | 486 | 2,218 | 2,564 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0031 | - | - | 0.003 | - | - | 0.00488 | - | - | 0.00475 | - | - | 0.0109 | - | - | 0.00327 | - | - | 0.00451 | 0.0345 | - | - | 14.6 | - | - | 0.0839 | 0.506 | 0.109 | 0.584 | 0.114 | 0.682 | 0.0287 | 0.0594 | 0.044 | 0.0758 | 0.111 | 0.211 | 24.2 | 23.9 |
        | 16 | 0.0123 | 0.0057 | 0.00993 | 0.0484 | 0.0129 | 0.0129 | 0.0152 | 0.0119 | 0.0119 | 0.0558 | 0.0193 | 0.0181 | 0.0207 | 0.0679 | 0.0946 | 0.0527 | 0.0139 | 0.0134 | 0.063 | 0.304 | 0.156 | 0.14 | 18.5 | 18.6 | 18.6 | 0.0942 | 0.53 | 0.115 | 0.607 | 0.128 | 0.704 | 0.0287 | 0.0614 | 0.046 | 0.0777 | 0.12 | 0.251 | 24.7 | 24.6 |
        | 64 | 0.0492 | 0.0113 | 0.0106 | 0.194 | 0.0256 | 0.0133 | 0.0562 | 0.0264 | 0.0229 | 0.215 | 0.041 | 0.0271 | 0.0578 | 0.0734 | 0.108 | 0.221 | 0.0277 | 0.0143 | 0.248 | 1.34 | 0.389 | 0.292 | 45.6 | 41.3 | 41.9 | 0.145 | 0.59 | 0.15 | 0.644 | 0.186 | 0.746 | 0.0287 | 0.0635 | 0.0457 | 0.0805 | 0.137 | 0.513 | 24.7 | 24.5 |
        | 128 | 0.0995 | 0.0234 | 0.0187 | 0.391 | 0.0515 | 0.0256 | 0.112 | 0.0453 | 0.0376 | 0.434 | 0.0758 | 0.0471 | 0.11 | 0.089 | 0.113 | 0.423 | 0.0556 | 0.0284 | 0.504 | 2.87 | 0.629 | 0.465 | 77.5 | 66.8 | 67.8 | 0.169 | 0.598 | 0.157 | 0.652 | 0.181 | 0.752 | 0.0289 | 0.0696 | 0.0471 | 0.0866 | 0.167 | 0.789 | 24.9 | 25 |
        | 200 | 0.154 | 0.0316 | 0.0239 | 0.612 | 0.089 | 0.0416 | 0.174 | 0.0638 | 0.0493 | 0.675 | 0.122 | 0.0668 | 0.172 | 0.116 | 0.123 | 0.66 | 0.0954 | 0.0529 | 0.772 | 4.8 | 1.05 | 0.746 | 123 | 111 | 112 | 0.171 | 0.6 | 0.161 | 0.653 | 0.184 | 0.749 | 0.0328 | 0.108 | 0.05 | 0.125 | 0.201 | 1.11 | 24.8 | 24.6 |
        | 512 | 0.39 | 0.0809 | 0.0563 | 1.65 | 0.208 | 0.097 | 0.451 | 0.141 | 0.118 | 1.73 | 0.283 | 0.169 | 0.398 | 0.19 | 0.16 | 1.7 | 0.218 | 0.11 | 1.99 | 16.1 | 2.76 | 1.97 | 270 | 217 | 222 | 0.173 | 0.608 | 0.159 | 0.652 | 0.177 | 0.754 | 0.0604 | 0.235 | 0.0799 | 0.253 | 0.388 | 2.4 | 73.1 | 71.7 |
        | 1,024 | 0.783 | 0.156 | 0.108 | 3.13 | 0.412 | 0.189 | 0.902 | 0.238 | 0.197 | 3.41 | 0.523 | 0.417 | 0.882 | 0.307 | 0.223 | 3.51 | 0.433 | 0.217 | 4 | 43.9 | 6.62 | 4.81 | 450 | 264 | 268 | 0.178 | 0.608 | 0.165 | 0.653 | 0.184 | 0.756 | 0.102 | 0.421 | 0.126 | 0.444 | 0.582 | 4.32 | 117 | 118 |
        | 2,000 | 1.55 | 0.3 | 0.209 | 6.15 | 0.795 | 0.364 | 1.76 | 0.677 | 0.4 | 6.67 | 0.977 | 1.05 | 1.55 | 0.549 | 0.37 | 6.63 | 0.848 | 0.419 | 7.8 | 99.9 | 20.8 | 14.8 | 853 | 370 | 377 | 0.192 | 0.611 | 0.23 | 0.705 | 0.292 | 0.788 | 0.182 | 0.76 | 0.218 | 0.804 | 1.05 | 7.91 | 208 | 209 |
        | 4,096 | 3.25 | 0.604 | 0.431 | 12.6 | 1.62 | 0.734 | 3.71 | 1.21 | 1.15 | 13.8 | 2.24 | 1.52 | 3.15 | 0.932 | 0.68 | 13.5 | 1.73 | 0.855 | 16 | 228 | 68.5 | 51.7 | 1,920 | 552 | 573 | 0.316 | 0.743 | 0.367 | 0.778 | 0.44 | 0.869 | 0.352 | 1.51 | 0.407 | 1.57 | 2 | 15.6 | 208 | 205 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.00553 | - | - | 0.00518 | - | - | 0.00772 | - | - | 0.00717 | - | - | 0.0132 | - | - | 0.00528 | - | - | 0.00639 | 0.105 | - | - | 15.3 | - | - | 0.133 | 0.832 | 0.167 | 0.935 | 0.177 | 1.07 | 0.0287 | 0.0779 | 0.0453 | 0.0941 | 0.195 | 0.533 | 23.8 | 23.3 |
        | 16 | 0.0258 | 0.00941 | 0.0143 | 0.084 | 0.0226 | 0.0176 | 0.0279 | 0.0254 | 0.0258 | 0.0908 | 0.0378 | 0.0426 | 0.0321 | 0.077 | 0.102 | 0.0855 | 0.0228 | 0.0238 | 0.092 | 1.52 | 0.479 | 0.342 | 33.2 | 25.1 | 25.3 | 0.16 | 0.876 | 0.194 | 0.979 | 0.212 | 1.12 | 0.0307 | 0.0792 | 0.0467 | 0.0956 | 0.221 | 0.698 | 24.2 | 23.5 |
        | 64 | 0.101 | 0.0196 | 0.0154 | 0.342 | 0.0434 | 0.0225 | 0.108 | 0.0548 | 0.0493 | 0.373 | 0.0906 | 0.0616 | 0.108 | 0.0947 | 0.116 | 0.343 | 0.0443 | 0.0225 | 0.367 | 13.7 | 2.4 | 2 | 128 | 85.1 | 85 | 0.245 | 0.98 | 0.242 | 1.04 | 0.307 | 1.18 | 0.0328 | 0.125 | 0.0505 | 0.141 | 0.378 | 1.25 | 24 | 23.7 |
        | 128 | 0.199 | 0.0374 | 0.028 | 0.677 | 0.0886 | 0.0438 | 0.231 | 0.089 | 0.0909 | 0.744 | 0.157 | 0.118 | 0.211 | 0.127 | 0.124 | 0.687 | 0.0898 | 0.0449 | 0.73 | 29.8 | 5.75 | 5.66 | 245 | 153 | 151 | 0.276 | 0.99 | 0.256 | 1.06 | 0.311 | 1.19 | 0.0471 | 0.171 | 0.0641 | 0.189 | 0.515 | 2.04 | 46 | 44.8 |
        | 200 | 0.309 | 0.0579 | 0.0404 | 1.06 | 0.152 | 0.0683 | 0.346 | 0.118 | 0.112 | 1.15 | 0.23 | 0.158 | 0.315 | 0.173 | 0.164 | 1.07 | 0.157 | 0.105 | 1.14 | 48.9 | 9.98 | 9.55 | 378 | 244 | 244 | 0.285 | 0.998 | 0.26 | 1.06 | 0.34 | 1.21 | 0.0635 | 0.264 | 0.0823 | 0.284 | 0.618 | 2.86 | 46.2 | 45.6 |
        | 512 | 0.786 | 0.138 | 0.0921 | 2.76 | 0.348 | 0.155 | 0.915 | 0.265 | 0.234 | 2.97 | 0.704 | 0.874 | 0.823 | 0.314 | 0.232 | 2.75 | 0.351 | 0.178 | 2.96 | 137 | 38.5 | 41 | 945 | 567 | 564 | 0.286 | 1.01 | 0.255 | 1.06 | 0.326 | 1.2 | 0.127 | 0.581 | 0.148 | 0.603 | 1.32 | 6.68 | 113 | 111 |
        | 1,024 | 1.59 | 0.281 | 0.176 | 5.7 | 0.698 | 0.323 | 1.89 | 1.01 | 1 | 6.03 | 1.39 | 1.15 | 1.59 | 0.555 | 0.375 | 5.53 | 0.705 | 0.351 | 5.95 | 290 | 84.9 | 92.3 | 1,875 | 762 | 784 | 0.295 | 1.02 | 0.262 | 1.06 | 0.342 | 1.2 | 0.233 | 1.15 | 0.264 | 1.18 | 2.42 | 12.8 | 202 | 199 |
        | 2,000 | 3.05 | 0.558 | 0.343 | 11 | 1.37 | 0.608 | 3.62 | 1.51 | 1.3 | 11.9 | 2.14 | 1.66 | 3.08 | 0.914 | 0.685 | 10.8 | 1.37 | 0.683 | 11.7 | 600 | 184 | 192 | 4,089 | 1,143 | 1,156 | 0.321 | 1.03 | 0.368 | 1.16 | 0.471 | 1.29 | 0.436 | 2.16 | 0.485 | 2.21 | 4.37 | 24.6 | 405 | 397 |
        | 4,096 | 6.26 | 1.17 | 0.708 | 23.2 | 2.8 | 1.25 | 7.93 | 2.68 | 2.36 | 25.8 | 4.19 | 2.68 | 6.22 | 1.68 | 1.27 | 22.3 | 2.81 | 1.4 | 24.4 | 1,313 | 405 | 414 | 9,070 | 2,219 | 2,521 | 0.525 | 1.26 | 0.585 | 1.3 | 0.692 | 1.43 | 0.871 | 4.41 | 0.96 | 4.57 | 9.79 | 52.1 | 404 | 408 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.011 | - | - | 0.00998 | - | - | 0.0143 | - | - | 0.0127 | - | - | 0.018 | - | - | 0.0097 | - | - | 0.0102 | 0.36 | - | - | 21.3 | - | - | 0.237 | 1.53 | 0.299 | 1.73 | 0.356 | 1.9 | 0.0758 | 0.184 | 0.0958 | 0.207 | 0.277 | 0.577 | 31.8 | 31.5 |
        | 16 | 0.0519 | 0.0174 | 0.0247 | 0.159 | 0.0432 | 0.0351 | 0.0592 | 0.0359 | 0.0367 | 0.177 | 0.0707 | 0.0756 | 0.0593 | 0.0979 | 0.107 | 0.157 | 0.0421 | 0.0424 | 0.157 | 13.9 | 2.47 | 2.12 | 73.1 | 44.7 | 44.7 | 0.303 | 1.63 | 0.362 | 1.83 | 0.452 | 2 | 0.0818 | 0.191 | 0.103 | 0.215 | 0.317 | 1.12 | 32.4 | 31.8 |
        | 64 | 0.197 | 0.0353 | 0.0269 | 0.642 | 0.0823 | 0.0419 | 0.229 | 0.0912 | 0.0923 | 0.704 | 0.154 | 0.126 | 0.208 | 0.133 | 0.137 | 0.629 | 0.0799 | 0.0412 | 0.614 | 58.7 | 15.3 | 11.9 | 290 | 174 | 172 | 0.464 | 1.8 | 0.469 | 1.95 | 0.588 | 2.08 | 0.0998 | 0.266 | 0.12 | 0.282 | 0.63 | 2.61 | 32.5 | 32 |
        | 128 | 0.388 | 0.0711 | 0.0523 | 1.32 | 0.166 | 0.0827 | 0.466 | 0.159 | 0.158 | 1.4 | 0.263 | 0.195 | 0.414 | 0.199 | 0.171 | 1.26 | 0.162 | 0.0801 | 1.22 | 125 | 32.6 | 39.6 | 583 | 344 | 347 | 0.519 | 1.82 | 0.487 | 1.97 | 0.614 | 2.13 | 0.13 | 0.355 | 0.15 | 0.38 | 1.01 | 4.5 | 61.5 | 60.6 |
        | 200 | 0.626 | 0.113 | 0.0749 | 2.1 | 0.288 | 0.128 | 0.777 | 0.24 | 0.339 | 2.21 | 0.85 | 0.791 | 0.644 | 0.289 | 0.242 | 1.97 | 0.281 | 0.156 | 1.95 | 202 | 54.5 | 68.3 | 918 | 584 | 575 | 0.523 | 1.84 | 0.503 | 1.98 | 0.633 | 2.15 | 0.196 | 0.594 | 0.23 | 0.649 | 1.37 | 6.57 | 90.6 | 88.3 |
        | 512 | 1.65 | 0.269 | 0.174 | 5.4 | 0.662 | 0.289 | 1.97 | 1.1 | 1.06 | 5.78 | 1.49 | 1.12 | 1.64 | 0.568 | 0.387 | 5.05 | 0.642 | 0.325 | 5.03 | 537 | 161 | 177 | 2,277 | 1,333 | 1,305 | 0.547 | 1.86 | 0.496 | 1.98 | 0.638 | 2.14 | 0.452 | 1.22 | 0.476 | 1.36 | 2.94 | 16.2 | 234 | 231 |
        | 1,024 | 3.3 | 0.528 | 0.334 | 10.8 | 1.32 | 0.591 | 3.92 | 1.58 | 1.42 | 11.6 | 2.24 | 1.65 | 3.24 | 0.93 | 0.695 | 10.2 | 1.28 | 0.66 | 10.1 | 1,145 | 341 | 373 | 4,456 | 1,666 | 1,634 | 0.568 | 1.91 | 0.513 | 2.04 | 0.636 | 2.18 | 0.829 | 2.34 | 0.869 | 2.54 | 6.29 | 31.5 | 440 | 430 |
        | 2,000 | 6.27 | 1.04 | 0.658 | 21.7 | 2.62 | 1.16 | 8.59 | 3.25 | 2.81 | 24 | 4.77 | 3.1 | 6.34 | 1.83 | 1.31 | 20.1 | 2.52 | 1.26 | 20.1 | 2,262 | 692 | 748 | 9,335 | 2,642 | 2,718 | 0.634 | 2 | 0.717 | 2.21 | 0.834 | 2.37 | 1.52 | 4.27 | 1.59 | 4.62 | 13.9 | 66.1 | 853 | 832 |
        | 4,096 | 13 | 2.4 | 1.49 | 45.8 | 5.97 | 2.75 | 23.4 | 12.4 | 12.6 | 54.6 | 15.2 | 12.1 | 13.5 | 4.03 | 3.11 | 41.2 | 5.27 | 2.89 | 43.1 | 4,794 | 1,494 | 1,605 | 20,988 | 5,674 | 5,832 | 1.22 | 2.44 | 1.35 | 2.59 | 1.5 | 2.68 | 2.99 | 8.5 | 3.18 | 9.3 | 29.5 | 129 | 848 | 912 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | Pin (C++) | Pin 8T (C++) | Pin 16T (C++) | Pin (Py) | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0243 | - | - | 0.0201 | - | - | 0.0304 | - | - | 0.0238 | - | - | 0.0291 | - | - | 0.0184 | - | - | 0.0183 | 1.78 | - | - | 36.5 | - | - | 0.457 | 2.99 | 0.584 | 3.43 | 0.645 | 3.37 | 0.139 | 0.373 | 0.164 | 0.399 | 0.492 | 1.05 | 52.2 | 51.8 |
        | 16 | 0.113 | 0.0348 | 0.0455 | 0.329 | 0.0847 | 0.201 | 0.141 | 0.0651 | 0.0651 | 0.355 | 0.129 | 0.129 | 0.123 | 0.147 | 0.129 | 0.295 | 0.0767 | 0.119 | 0.283 | 73.6 | 17.6 | 15.7 | 229 | 133 | 133 | 0.623 | 3.21 | 0.758 | 3.68 | 0.819 | 3.58 | 0.159 | 0.402 | 0.184 | 0.422 | 0.654 | 2.52 | 52.7 | 52.2 |
        | 64 | 0.464 | 0.0687 | 0.0526 | 1.33 | 0.167 | 0.0848 | 0.578 | 0.197 | 0.183 | 1.45 | 0.298 | 0.224 | 0.489 | 0.228 | 0.207 | 1.19 | 0.151 | 0.0759 | 1.14 | 311 | 83.2 | 104 | 890 | 483 | 485 | 0.947 | 3.55 | 0.97 | 3.89 | 1.09 | 3.78 | 0.242 | 0.786 | 0.263 | 0.808 | 1.43 | 7.24 | 96.3 | 94.6 |
        | 128 | 0.931 | 0.136 | 0.102 | 2.67 | 0.336 | 0.17 | 1.19 | 0.972 | 0.924 | 2.95 | 1.08 | 0.953 | 0.956 | 0.367 | 0.283 | 2.39 | 0.306 | 0.152 | 2.3 | 631 | 177 | 225 | 1,748 | 936 | 927 | 1.03 | 3.57 | 1.02 | 3.96 | 1.15 | 3.85 | 0.384 | 1.2 | 0.429 | 1.24 | 2.51 | 13.7 | 182 | 178 |
        | 200 | 1.58 | 0.231 | 0.32 | 4.32 | 0.585 | 0.258 | 1.84 | 1.07 | 1.04 | 4.66 | 1.41 | 1.15 | 1.5 | 0.559 | 0.436 | 3.77 | 0.543 | 0.341 | 3.6 | 996 | 290 | 346 | 2,805 | 1,648 | 1,640 | 1.06 | 3.61 | 1.06 | 3.97 | 1.18 | 3.87 | 0.607 | 1.95 | 0.657 | 2.01 | 3.7 | 21.2 | 227 | 224 |
        | 512 | 3.74 | 0.539 | 0.35 | 10.8 | 1.35 | 0.623 | 4.94 | 1.82 | 1.79 | 12.3 | 2.6 | 1.9 | 3.72 | 0.961 | 0.804 | 9.57 | 1.26 | 0.613 | 9.39 | 2,737 | 772 | 890 | 6,954 | 3,684 | 3,634 | 1.1 | 3.72 | 1.05 | 4.05 | 1.18 | 3.95 | 1.24 | 4.26 | 1.34 | 4.7 | 9.86 | 55.5 | 574 | 564 |
        | 1,024 | 7.1 | 1.35 | 1.04 | 23.4 | 3.04 | 1.32 | 11.5 | 5.77 | 5.28 | 29.4 | 10.4 | 9.59 | 7.05 | 2.52 | 1.74 | 19.8 | 2.52 | 1.41 | 19.9 | 5,597 | 1,628 | 1,800 | 13,984 | 4,757 | 5,056 | 1.21 | 3.9 | 1.15 | 4.24 | 1.32 | 4.14 | 2.3 | 8.33 | 2.49 | 9.35 | 21.9 | 113 | 1,094 | 1,073 |
        | 2,000 | 14.1 | 2.88 | 2.12 | 46.7 | 6.17 | 3.09 | 26.2 | 16.7 | 16.1 | 60.1 | 20.3 | 17.7 | 21.8 | 5.39 | 4.56 | 38.9 | 5.09 | 2.91 | 39.9 | 13,636 | 3,285 | 3,608 | - | 8,770 | 9,068 | 2.48 | 4.15 | 2.02 | 4.76 | 2.92 | 4.54 | 4.3 | 16 | 4.69 | 17.9 | 44.2 | 219 | 2,201 | 2,153 |
        | 4,096 | 27 | 5.16 | 4.36 | 96.5 | 12.9 | 6.48 | 53.2 | 31.5 | 30.4 | 122 | 38.4 | 33.9 | 42.6 | 11.3 | 10.3 | 79.1 | 10.6 | 6.32 | 91.2 | - | - | - | - | 18,051 | 18,125 | 5.68 | 5.05 | 4.01 | 5.63 | 5.87 | 5.21 | 8.51 | 32.4 | 9.47 | 37.1 | 87.8 | 448 | 2,198 | 2,525 |

<!-- bench:end problem-trajopt_id -->

## Backpropagation through time (`bptt`)

<!-- bench:begin problem-bptt -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | frax |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 1.82 | 1.3 | 4.49 | 4.36 | 1.88 | 7.18 |
    | Go2 | 2.26 | 1.59 | 4.84 | 4.66 | 2.53 | 8.2 |
    | G1 | 4.66 | 3.31 | 6.75 | 6.29 | 4.7 | 17.6 |
    | Talos | 9.49 | 6.22 | 10.3 | 9.33 | 9.01 | 39.6 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 43.8 | 247 | 48.7 | 204 | 49.9 | 206 | 25.5 | 70.7 | 100 | 114 | 135 | 163 |
    | Go2 | 53.1 | 300 | 58.5 | 253 | 58 | 253 | 21.1 | 59.2 | 101 | 108 | 135 | 161 |
    | G1 | 94.3 | 597 | 97 | 482 | 98 | 484 | 54.5 | 147 | 112 | 168 | 262 | 254 |
    | Talos | 172 | 1,149 | 173 | 917 | 174 | 919 | 130 | 342 | 166 | 299 | 513 | 427 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 43.8 | 247 | 48.7 | 204 | 50.2 | 207 | 25.5 | 70.7 | 99.9 | 114 | 135 | 163 |
        | Go2 | 53.1 | 300 | 58.5 | 253 | 58.3 | 254 | 21.1 | 59.2 | 100 | 108 | 135 | 161 |
        | G1 | 94.3 | 597 | 97 | 482 | 98.2 | 484 | 54.5 | 147 | 112 | 168 | 262 | 255 |
        | Talos | 172 | 1,149 | 174 | 918 | 174 | 919 | 130 | 342 | 165 | 299 | 502 | 426 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 60.7 | 17.1 | 15.2 | 165 | 21.7 | 12.5 | 48.6 | 28.7 | 21.7 | 174 | 30.9 | 31.6 | 51.3 | 11.4 | 12.5 | 565 | 118 | 146 |
    | Go2 | 75.5 | 19.9 | 24.2 | 215 | 27.5 | 14.9 | 61.4 | 35 | 34.9 | 210 | 41.5 | 34.5 | 65.4 | 13.8 | 13.4 | 734 | 139 | 150 |
    | G1 | 161 | 58 | 43 | 421 | 54 | 32.8 | 124 | 57.7 | 42 | 425 | 84.5 | 66.8 | 135 | 24.3 | 19.9 | 1,781 | 284 | 227 |
    | Talos | 329 | 87.8 | 65 | 788 | 103 | 57.8 | 251 | 85.7 | 93.7 | 814 | 160 | 209 | 285 | 44.2 | 36.5 | 4,464 | 684 | 526 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 44.6 | 251 | 49.9 | 209 | 47.2 | 206 | 29.2 | 76.7 | 103 | 122 | 91.4 | 236 |
    | Go2 | 55 | 303 | 60.6 | 257 | 55.9 | 252 | 32 | 73 | 103 | 116 | 97.4 | 273 |
    | G1 | 103 | 610 | 110 | 501 | 105 | 494 | 88.4 | 195 | 124 | 196 | 163 | 520 |
    | Talos | 184 | 1,167 | 199 | 945 | 193 | 938 | 339 | 866 | 213 | 796 | 391 | 994 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 44.6 | 251 | 49.9 | 209 | 47.6 | 207 | 29.2 | 76.7 | 103 | 122 | 91.6 | 236 |
        | Go2 | 55 | 303 | 60.6 | 257 | 56.2 | 252 | 32 | 73 | 103 | 116 | 97.8 | 274 |
        | G1 | 103 | 610 | 110 | 501 | 105 | 495 | 88.4 | 195 | 124 | 197 | 164 | 521 |
        | Talos | 184 | 1,167 | 199 | 945 | 193 | 938 | 339 | 866 | 213 | 796 | 391 | 995 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1,960 | 680 | 537 | 5,392 | 691 | 369 | 1,558 | 687 | 605 | 5,598 | 912 | 636 | 1,984 | 323 | 277 | 4,754 | 4,359 |
    | Go2 | 2,460 | 750 | 616 | 6,983 | 833 | 448 | 2,025 | 829 | 723 | 6,757 | 1,088 | 749 | 2,530 | 430 | 361 | 6,867 | 5,348 |
    | G1 | 5,290 | 1,447 | 949 | 13,464 | 1,715 | 923 | 4,283 | 1,540 | 1,270 | 14,320 | 2,634 | 1,920 | 5,180 | 861 | 750 | 20,183 | 17,000 |
    | Talos | 10,786 | 2,238 | 1,652 | - | 3,196 | 1,731 | 8,550 | 2,477 | 2,031 | - | 4,809 | 3,500 | 10,730 | 1,743 | 1,469 | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 105 | 400 | 120 | 335 | 113 | 299 | 310 | 1,609 | 462 | 1,644 | 389 | 4,509 |
    | Go2 | 161 | 478 | 167 | 422 | 156 | 369 | 265 | 1,381 | 352 | 1,494 | 495 | 5,538 |
    | G1 | 415 | 995 | 329 | 901 | 292 | 785 | 1,047 | 3,334 | 1,107 | 4,130 | 1,079 | - |
    | Talos | 1,029 | 1,920 | 856 | 1,715 | 771 | 1,478 | 4,188 | 16,567 | 4,554 | 20,531 | 2,612 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 105 | 400 | 120 | 337 | 114 | 301 | 311 | 1,609 | 462 | 1,646 | 390 | 4,501 |
        | Go2 | 161 | 479 | 167 | 423 | 157 | 371 | 266 | 1,382 | 353 | 1,495 | 497 | 5,542 |
        | G1 | 415 | 996 | 330 | 906 | 294 | 792 | 1,047 | 3,336 | 1,109 | 4,130 | 1,081 | - |
        | Talos | 1,030 | 1,922 | 861 | 1,725 | 777 | 1,489 | 4,190 | 16,567 | 4,561 | 20,543 | 2,617 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.82 | - | - | 1.3 | - | - | 4.49 | - | - | 4.36 | - | - | 1.88 | - | - | 7.18 | - | - | 43.8 | 247 | 48.7 | 204 | 49.9 | 206 | 25.5 | 70.7 | 100 | 114 | 135 | 163 |
        | 16 | 7.51 | 4.34 | 5.47 | 21.6 | 5.7 | 6.33 | 9.01 | 10.8 | 9.42 | 26 | 9.95 | 11.1 | 6.5 | 6.96 | 7.3 | 60.8 | 17.4 | 19.9 | 44.1 | 250 | 49.6 | 207 | 51.8 | 209 | 26.6 | 72 | 102 | 116 | 80.9 | 127 |
        | 64 | 30.3 | 9.17 | 9.32 | 82.4 | 11.1 | 6.41 | 25.8 | 14.1 | 13.9 | 88.4 | 17.6 | 15 | 25.6 | 7.45 | 11.5 | 271 | 59 | 75.3 | 44.3 | 249 | 50.3 | 207 | 47.7 | 204 | 27.2 | 72.8 | 102 | 117 | 85.4 | 175 |
        | 128 | 60.7 | 17.1 | 15.2 | 165 | 21.7 | 12.5 | 48.6 | 28.7 | 21.7 | 174 | 30.9 | 31.6 | 51.3 | 11.4 | 12.5 | 565 | 118 | 146 | 44.6 | 251 | 49.9 | 209 | 47.2 | 206 | 29.2 | 76.7 | 103 | 122 | 91.4 | 236 |
        | 200 | 92.8 | 28.5 | 19.8 | 266 | 37.4 | 21.4 | 73.4 | 37.7 | 38.3 | 271 | 62.6 | 44.5 | 78.7 | 17.1 | 13.7 | 914 | 186 | 233 | 44.6 | 251 | 50.5 | 210 | 50.8 | 209 | 31.5 | 118 | 114 | 169 | 102 | 297 |
        | 512 | 241 | 60 | 56.4 | 676 | 85.3 | 48.3 | 188 | 73.1 | 72.3 | 690 | 123 | 95.6 | 213 | 35.3 | 25.9 | 2,460 | 482 | 561 | 45.3 | 252 | 51.4 | 212 | 47.2 | 205 | 55.2 | 242 | 127 | 257 | 138 | 681 |
        | 1,024 | 491 | 129 | 103 | 1,321 | 171 | 93.7 | 380 | 121 | 109 | 1,383 | 245 | 153 | 466 | 75.3 | 51.5 | 5,188 | 954 | 1,094 | 45.6 | 290 | 53 | 228 | 47.8 | 221 | 91.7 | 448 | 168 | 467 | 168 | 1,235 |
        | 2,000 | 946 | 259 | 197 | 2,682 | 340 | 182 | 749 | 325 | 317 | 2,709 | 521 | 428 | 936 | 146 | 121 | 11,172 | 1,984 | 2,150 | 72.8 | 322 | 83.9 | 272 | 81.4 | 267 | 158 | 794 | 251 | 816 | 243 | 2,299 |
        | 4,096 | 1,960 | 680 | 537 | 5,392 | 691 | 369 | 1,558 | 687 | 605 | 5,598 | 912 | 636 | 1,984 | 323 | 277 | - | 4,754 | 4,359 | 105 | 400 | 120 | 335 | 113 | 299 | 310 | 1,609 | 462 | 1,644 | 389 | 4,509 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.26 | - | - | 1.59 | - | - | 4.84 | - | - | 4.66 | - | - | 2.53 | - | - | 8.2 | - | - | 53.1 | 300 | 58.5 | 253 | 58 | 253 | 21.1 | 59.2 | 101 | 108 | 135 | 161 |
        | 16 | 9.3 | 5.31 | 5.28 | 26.2 | 7.21 | 7.86 | 10.9 | 10.8 | 11.6 | 28.7 | 11.5 | 12.4 | 8.64 | 7.89 | 8.8 | 75.5 | 19.5 | 21 | 54.6 | 302 | 60 | 255 | 57.9 | 252 | 23.1 | 60.5 | 103 | 110 | 80.2 | 140 |
        | 64 | 36.8 | 10.3 | 9.69 | 99.9 | 13.3 | 7.67 | 33.2 | 14.9 | 16.5 | 106 | 20.1 | 15.2 | 32.9 | 8.78 | 11.6 | 360 | 67.5 | 77.1 | 54.9 | 302 | 60.5 | 255 | 56.1 | 251 | 26.7 | 65.2 | 102 | 112 | 85.5 | 183 |
        | 128 | 75.5 | 19.9 | 24.2 | 215 | 27.5 | 14.9 | 61.4 | 35 | 34.9 | 210 | 41.5 | 34.5 | 65.4 | 13.8 | 13.4 | 734 | 139 | 150 | 55 | 303 | 60.6 | 257 | 55.9 | 252 | 32 | 73 | 103 | 116 | 97.4 | 273 |
        | 200 | 116 | 30.5 | 25.1 | 321 | 45.4 | 26.5 | 93.8 | 40.1 | 41 | 326 | 69.6 | 49.8 | 105 | 20.2 | 18.9 | 1,164 | 218 | 235 | 55.2 | 303 | 61.2 | 259 | 61 | 255 | 34.2 | 125 | 103 | 155 | 109 | 353 |
        | 512 | 300 | 89.9 | 61.9 | 803 | 108 | 58.5 | 244 | 101 | 101 | 833 | 159 | 126 | 288 | 43.6 | 35.3 | 3,141 | 565 | 575 | 55.8 | 304 | 62.7 | 263 | 57.3 | 255 | 52.7 | 210 | 120 | 233 | 140 | 802 |
        | 1,024 | 592 | 151 | 126 | 1,616 | 213 | 115 | 501 | 148 | 148 | 1,676 | 391 | 238 | 602 | 100 | 73.6 | 6,841 | 1,152 | 1,162 | 56.5 | 389 | 66.3 | 307 | 60.3 | 299 | 84.3 | 394 | 141 | 423 | 183 | 1,467 |
        | 2,000 | 1,204 | 307 | 255 | 3,221 | 407 | 218 | 984 | 492 | 399 | 3,294 | 584 | 476 | 1,217 | 198 | 161 | 15,063 | 2,347 | 2,242 | 92 | 390 | 113 | 337 | 107 | 326 | 139 | 692 | 197 | 740 | 279 | 2,759 |
        | 4,096 | 2,460 | 750 | 616 | 6,983 | 833 | 448 | 2,025 | 829 | 723 | 6,757 | 1,088 | 749 | 2,530 | 430 | 361 | - | 6,867 | 5,348 | 161 | 478 | 167 | 422 | 156 | 369 | 265 | 1,381 | 352 | 1,494 | 495 | 5,538 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 4.66 | - | - | 3.31 | - | - | 6.75 | - | - | 6.29 | - | - | 4.7 | - | - | 17.6 | - | - | 94.3 | 597 | 97 | 482 | 98 | 484 | 54.5 | 147 | 112 | 168 | 262 | 254 |
        | 16 | 19.7 | 10.9 | 10.7 | 52.8 | 13.6 | 15.4 | 18.5 | 14.9 | 15.1 | 55 | 19.3 | 22.9 | 17.6 | 11.1 | 12.1 | 198 | 36.9 | 29.9 | 99.8 | 604 | 105 | 492 | 104 | 491 | 62 | 153 | 113 | 171 | 128 | 267 |
        | 64 | 79.8 | 30.1 | 22.4 | 207 | 27.5 | 16.8 | 63.8 | 37.3 | 31.6 | 212 | 53.6 | 33.8 | 65.7 | 14.9 | 13 | 875 | 146 | 112 | 100 | 606 | 105 | 495 | 102 | 490 | 73.7 | 170 | 118 | 181 | 150 | 359 |
        | 128 | 161 | 58 | 43 | 421 | 54 | 32.8 | 124 | 57.7 | 42 | 425 | 84.5 | 66.8 | 135 | 24.3 | 19.9 | 1,781 | 284 | 227 | 103 | 610 | 110 | 501 | 105 | 494 | 88.4 | 195 | 124 | 196 | 163 | 520 |
        | 200 | 249 | 73.1 | 55.3 | 658 | 91.6 | 53.4 | 194 | 84.8 | 68.2 | 661 | 164 | 147 | 224 | 40.8 | 35.7 | 2,861 | 449 | 370 | 107 | 612 | 113 | 507 | 112 | 504 | 106 | 260 | 132 | 284 | 215 | 736 |
        | 512 | 647 | 172 | 129 | 1,661 | 221 | 122 | 514 | 167 | 126 | 1,694 | 344 | 322 | 606 | 97.6 | 72.2 | 7,937 | 1,168 | 921 | 108 | 779 | 122 | 552 | 115 | 547 | 182 | 576 | 196 | 627 | 265 | 1,746 |
        | 1,024 | 1,298 | 386 | 264 | 3,446 | 431 | 238 | 1,059 | 518 | 441 | 3,422 | 593 | 490 | 1,335 | 205 | 170 | 18,358 | 2,564 | 1,962 | 231 | 785 | 155 | 612 | 152 | 605 | 310 | 977 | 320 | 1,125 | 362 | 3,313 |
        | 2,000 | 2,530 | 789 | 599 | 6,611 | 837 | 452 | 2,051 | 866 | 707 | 6,629 | 1,076 | 717 | 2,482 | 407 | 373 | - | 6,886 | 5,219 | 259 | 802 | 208 | 685 | 199 | 646 | 542 | 1,702 | 563 | 2,010 | 596 | 6,220 |
        | 4,096 | 5,290 | 1,447 | 949 | 13,464 | 1,715 | 923 | 4,283 | 1,540 | 1,270 | 14,320 | 2,634 | 1,920 | 5,180 | 861 | 750 | - | 20,183 | 17,000 | 415 | 995 | 329 | 901 | 292 | 785 | 1,047 | 3,334 | 1,107 | 4,130 | 1,079 | - |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 9.49 | - | - | 6.22 | - | - | 10.3 | - | - | 9.33 | - | - | 9.01 | - | - | 39.6 | - | - | 172 | 1,149 | 173 | 917 | 174 | 919 | 130 | 342 | 166 | 299 | 513 | 427 |
        | 16 | 40.1 | 16.7 | 17 | 100 | 25.5 | 26 | 34.9 | 21.2 | 22 | 106 | 31.9 | 44.5 | 32.9 | 16.5 | 19.1 | 528 | 92.7 | 73.2 | 178 | 1,154 | 188 | 930 | 185 | 927 | 160 | 362 | 170 | 309 | 340 | 495 |
        | 64 | 164 | 46.9 | 30.1 | 404 | 50.7 | 29 | 126 | 43.1 | 45 | 407 | 84.3 | 63 | 131 | 24.9 | 20.9 | 2,165 | 328 | 267 | 181 | 1,159 | 192 | 937 | 188 | 932 | 222 | 532 | 188 | 470 | 364 | 710 |
        | 128 | 329 | 87.8 | 65 | 788 | 103 | 57.8 | 251 | 85.7 | 93.7 | 814 | 160 | 209 | 285 | 44.2 | 36.5 | 4,464 | 684 | 526 | 184 | 1,167 | 199 | 945 | 193 | 938 | 339 | 866 | 213 | 796 | 391 | 994 |
        | 200 | 511 | 114 | 95.1 | 1,239 | 171 | 102 | 403 | 111 | 95.5 | 1,251 | 310 | 271 | 469 | 75.6 | 66.3 | 7,391 | 1,088 | 901 | 188 | 1,322 | 205 | 1,022 | 201 | 1,017 | 456 | 1,252 | 359 | 1,226 | 398 | 1,476 |
        | 512 | 1,359 | 311 | 247 | 3,195 | 403 | 226 | 1,053 | 494 | 424 | 3,306 | 560 | 484 | 1,248 | 203 | 164 | 23,175 | 3,247 | 2,574 | 435 | 1,476 | 281 | 1,133 | 272 | 1,125 | 806 | 2,448 | 660 | 2,564 | 573 | 3,578 |
        | 1,024 | 2,625 | 744 | 573 | 6,408 | 804 | 447 | 2,108 | 789 | 650 | 6,608 | 1,034 | 704 | 2,520 | 403 | 336 | - | 8,509 | 7,041 | 484 | 1,504 | 345 | 1,192 | 338 | 1,131 | 1,326 | 4,467 | 1,241 | 5,096 | 835 | 6,769 |
        | 2,000 | 5,210 | 1,173 | 875 | 12,893 | 1,559 | 849 | 4,184 | 1,330 | 1,074 | 13,165 | 2,425 | 1,792 | 4,973 | 809 | 694 | - | 22,333 | 18,877 | 591 | 1,570 | 517 | 1,358 | 478 | 1,283 | 2,244 | 8,317 | 2,275 | 9,883 | 1,345 | - |
        | 4,096 | 10,786 | 2,238 | 1,652 | - | 3,196 | 1,731 | 8,550 | 2,477 | 2,031 | - | 4,809 | 3,500 | 10,730 | 1,743 | 1,469 | - | - | - | 1,029 | 1,920 | 856 | 1,715 | 771 | 1,478 | 4,188 | 16,567 | 4,554 | 20,531 | 2,612 | - |

<!-- bench:end problem-bptt -->

## Differentiable IK (`ik`)

<!-- bench:begin problem-ik -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | CPU (C++) | SIMD (Py) | CPU (Py) | JAX | frax | Bard |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.0342 | 0.0222 | 0.669 | 0.64 | 0.112 | 0.193 | 99.5 |
    | Go2 | 0.167 | 0.113 | 0.891 | 0.844 | 0.247 | 0.609 | 257 |
    | G1 | 0.232 | 0.147 | 0.946 | 0.879 | 0.298 | 0.882 | 372 |
    | Talos | 0.402 | 0.201 | 1.01 | 0.923 | 0.346 | 1.44 | 581 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1.53 | 4.07 | 2.35 | 4.83 | 2.59 | 5.94 | 0.831 | 2.39 | 21.8 | 22.7 | 3.06 | 3.98 | 142 | 140 |
    | Go2 | 3.39 | 10.6 | 4.06 | 12 | 3.89 | 11.6 | 7.58 | 23.5 | 63.4 | 65.3 | 6.09 | 8.51 | 364 | 377 |
    | G1 | 4.93 | 15.4 | 5.24 | 16.2 | 5.16 | 15.9 | 15.3 | 43.7 | 63.9 | 63.8 | 7.79 | 10.4 | 601 | 597 |
    | Talos | 6.32 | 19.3 | 6.1 | 18.9 | 5.99 | 18.3 | - | - | - | - | 9.94 | 12.9 | 990 | 978 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.54 | 4.08 | 2.36 | 4.85 | 2.86 | 6.33 | 0.839 | 2.4 | 21.8 | 22.7 | 3.28 | 4.25 | 208 | 212 |
        | Go2 | 3.4 | 10.6 | 4.07 | 12 | 4.16 | 12 | 7.59 | 23.5 | 63.7 | 65.4 | 6.45 | 8.88 | 576 | 565 |
        | G1 | 4.94 | 15.4 | 5.25 | 16.2 | 5.57 | 16.3 | 15.3 | 43.8 | 63.9 | 64.1 | 8.18 | 10.8 | 906 | 923 |
        | Talos | 6.33 | 19.3 | 6.11 | 18.9 | 6.38 | 18.7 | - | - | - | - | 10.3 | 13.3 | 1,560 | 1,467 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 2.42 | 0.292 | 0.167 | 2.83 | 0.413 | 0.246 | 3.94 | 4.09 | 4.34 | 5.22 | 4.09 | 4.17 | 2.44 | 4.76 | 5.3 | 10.2 | 4.9 | 5.19 | 128 | 123 | 129 |
    | Go2 | 16.8 | 2.85 | 1.48 | 18.1 | 1.88 | 1.13 | 20.9 | 38.4 | 43 | 23.2 | 37.2 | 41.3 | 11.5 | 5.87 | 7.39 | 39 | 8.47 | 8.83 | 323 | 319 | 314 |
    | G1 | 22.9 | 3.78 | 2.03 | 26.9 | 2.68 | 1.56 | 24.8 | 44.9 | 49 | 28 | 42.8 | 44.9 | 14.8 | 6.19 | 7.41 | 65.8 | 11.5 | 10.1 | 517 | 501 | 493 |
    | Talos | 35 | 6.02 | 3.42 | 25.8 | 4.61 | 2.52 | 32.1 | 54.9 | 57 | 35.6 | 50.3 | 52.8 | 20.2 | 6.21 | 7.34 | 132 | 19.2 | 16.1 | 786 | 746 | 759 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 1.65 | 4.67 | 2.4 | 4.93 | 2.64 | 5.14 | 1.79 | 3.37 | 21.6 | 22.4 | 3.05 | 4.1 | 163 | 163 |
    | Go2 | 4.29 | 12.3 | 12.1 | 14.9 | 4.72 | 14.1 | 36.6 | 51.3 | 65 | 68.1 | 6.55 | 11.6 | 417 | 424 |
    | G1 | 6.45 | 18 | 12.1 | 19.4 | 6.1 | 18.8 | 52.3 | 82.9 | 65.5 | 66.5 | 7.73 | 14.3 | 654 | 676 |
    | Talos | 8.76 | 23.2 | 12 | 22.3 | 7.53 | 22.2 | - | - | - | - | 11 | 21.2 | 1,116 | 1,127 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.66 | 4.68 | 2.42 | 4.95 | 2.88 | 5.49 | 1.81 | 3.38 | 21.5 | 22.5 | 3.3 | 4.36 | 214 | 219 |
        | Go2 | 4.31 | 12.3 | 12.1 | 14.9 | 5.11 | 14.5 | 36.7 | 51.3 | 65.1 | 68 | 6.93 | 12 | 600 | 610 |
        | G1 | 6.47 | 18 | 12.1 | 19.4 | 6.51 | 19.2 | 52.3 | 82.9 | 65.4 | 66.6 | 8.1 | 14.7 | 953 | 992 |
        | Talos | 8.77 | 23.2 | 12.1 | 22.3 | 7.9 | 22.5 | - | - | - | - | 11.4 | 21.6 | 1,694 | 1,627 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 80.3 | 11.7 | 10.8 | 93 | 11.9 | 6.93 | 109 | 248 | 247 | 173 | 228 | 233 | 95 | 145 | 154 | 479 | 148 | 171 | 874 | 439 | 473 |
    | Go2 | 585 | 105 | 102 | 460 | 59 | 32.9 | 798 | 649 | 760 | 907 | 639 | 761 | 650 | 209 | 243 | 2,022 | 351 | 320 | 3,774 | 1,516 | 1,546 |
    | G1 | 801 | 151 | 145 | 610 | 78.6 | 43.8 | 1,040 | 630 | 759 | 1,151 | 639 | 765 | 823 | 251 | 259 | 3,639 | 665 | 555 | 6,390 | 2,571 | 2,533 |
    | Talos | 1,200 | 237 | 225 | 1,286 | 122 | 62.2 | 1,574 | 634 | 768 | 1,668 | 649 | 770 | 1,129 | 354 | 313 | 8,142 | 1,862 | 1,300 | 11,421 | 5,283 | 5,861 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 3.06 | 6.77 | 4.34 | 12.5 | 4.7 | 15.7 | 4.4 | 18.5 | 21.8 | 44.5 | 22.2 | 83.8 | 163 | 200 |
    | Go2 | 11.2 | 37.5 | 15.3 | 70.9 | 14.8 | 104 | 55.1 | 159 | 96.5 | 318 | 37.5 | 222 | 428 | 552 |
    | G1 | 15.7 | 47 | 18.2 | 80.4 | 19.2 | 113 | 95.1 | 261 | 141 | 435 | 43.5 | 295 | 696 | 888 |
    | Talos | 22 | 62.5 | 24.1 | 105 | 26.1 | 138 | - | - | - | - | 60.3 | 502 | 1,036 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 3.09 | 6.81 | 4.38 | 12.6 | 5.04 | 16.2 | 4.43 | 18.6 | 21.8 | 44.5 | 22.6 | 84.3 | 222 | 246 |
        | Go2 | 11.2 | 37.5 | 15.4 | 71 | 15.5 | 105 | 55.2 | 159 | 96.6 | 318 | 38.2 | 223 | 615 | 726 |
        | G1 | 15.7 | 47.1 | 18.3 | 80.6 | 19.9 | 114 | 95.1 | 261 | 141 | 435 | 44.4 | 296 | 1,028 | 1,235 |
        | Talos | 22.1 | 62.6 | 24.2 | 105 | 27 | 140 | - | - | - | - | 61.2 | 504 | 1,877 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0342 | - | - | 0.0222 | - | - | 0.669 | - | - | 0.64 | - | - | 0.112 | - | - | 0.193 | - | - | 99.5 | - | - | 1.53 | 4.07 | 2.35 | 4.83 | 2.59 | 5.94 | 0.831 | 2.39 | 21.8 | 22.7 | 3.06 | 3.98 | 142 | 140 |
        | 16 | 0.274 | 0.0624 | 0.0818 | 0.354 | 0.0993 | 0.122 | 1.13 | 1.4 | 1.41 | 1.28 | 1.35 | 1.75 | 0.401 | 0.802 | 1.22 | 1.33 | 0.773 | 0.941 | 99.5 | 94.4 | 98.8 | 1.53 | 4.14 | 2.33 | 4.64 | 2.6 | 4.94 | 1.24 | 2.72 | 21.4 | 22.4 | 2.88 | 3.68 | 157 | 155 |
        | 64 | 1.27 | 0.118 | 0.0869 | 1.41 | 0.198 | 0.122 | 2.35 | 2.58 | 2.99 | 2.97 | 2.55 | 2.86 | 1.28 | 2.49 | 2.86 | 5.17 | 2.6 | 3.03 | 116 | 110 | 115 | 1.66 | 4.45 | 2.38 | 4.76 | 2.61 | 4.98 | 1.51 | 3.04 | 21.4 | 22.4 | 2.97 | 3.97 | 169 | 160 |
        | 128 | 2.42 | 0.292 | 0.167 | 2.83 | 0.413 | 0.246 | 3.94 | 4.09 | 4.34 | 5.22 | 4.09 | 4.17 | 2.44 | 4.76 | 5.3 | 10.2 | 4.9 | 5.19 | 128 | 123 | 129 | 1.65 | 4.67 | 2.4 | 4.93 | 2.64 | 5.14 | 1.79 | 3.37 | 21.6 | 22.4 | 3.05 | 4.1 | 163 | 163 |
        | 200 | 3.87 | 0.555 | 0.361 | 4.45 | 0.657 | 0.372 | 5.76 | 5.93 | 6.08 | 7.73 | 6.06 | 6 | 3.82 | 7.28 | 8.32 | 16.5 | 7.4 | 9.04 | 132 | 128 | 128 | 1.7 | 4.71 | 2.46 | 5.09 | 2.67 | 5.18 | 1.92 | 3.66 | 21.8 | 22.7 | 3.08 | 4.81 | 164 | 167 |
        | 512 | 8.98 | 1.37 | 0.774 | 11.5 | 1.56 | 0.874 | 13.7 | 26.2 | 26.9 | 18.8 | 25.4 | 27.7 | 9.58 | 18.2 | 19.7 | 47.3 | 18.5 | 21.6 | 174 | 175 | 177 | 1.86 | 5.29 | 2.51 | 5.59 | 2.72 | 6.19 | 2.31 | 5.18 | 21.8 | 22.6 | 3.22 | 11.6 | 164 | 165 |
        | 1,024 | 18.3 | 2.93 | 1.62 | 23.1 | 3.17 | 1.74 | 26.9 | 43.5 | 45.3 | 36.8 | 42.5 | 44 | 19.4 | 36.1 | 39.1 | 105 | 36.1 | 42.9 | 277 | 216 | 217 | 1.87 | 5.3 | 2.61 | 6.37 | 2.92 | 7.34 | 2.63 | 7.03 | 21.7 | 23.6 | 3.45 | 19.9 | 172 | 161 |
        | 2,000 | 37.7 | 5.54 | 3.63 | 44 | 5.92 | 3.41 | 52.8 | 67.7 | 53.9 | 72.2 | 55.3 | 61.1 | 43.1 | 70.6 | 76.1 | 215 | 71.5 | 84.3 | 464 | 315 | 312 | 1.94 | 5.37 | 3.01 | 8.48 | 3.29 | 10 | 3.19 | 10.7 | 22 | 27.1 | 4.33 | 34.8 | 167 | 164 |
        | 4,096 | 80.3 | 11.7 | 10.8 | 93 | 11.9 | 6.93 | 109 | 248 | 247 | 173 | 228 | 233 | 95 | 145 | 154 | 479 | 148 | 171 | 874 | 439 | 473 | 3.06 | 6.77 | 4.34 | 12.5 | 4.7 | 15.7 | 4.4 | 18.5 | 21.8 | 44.5 | 22.2 | 83.8 | 163 | 200 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.167 | - | - | 0.113 | - | - | 0.891 | - | - | 0.844 | - | - | 0.247 | - | - | 0.609 | - | - | 257 | - | - | 3.39 | 10.6 | 4.06 | 12 | 3.89 | 11.6 | 7.58 | 23.5 | 63.4 | 65.3 | 6.09 | 8.51 | 364 | 377 |
        | 16 | 2.66 | 0.645 | 0.642 | 1.79 | 0.476 | 0.558 | 3.26 | 3.52 | 3.42 | 3.52 | 3.57 | 3.79 | 1.5 | 0.997 | 1.31 | 4.15 | 1.66 | 1.46 | 278 | 273 | 279 | 3.6 | 10.8 | 4.07 | 11.9 | 4.19 | 13 | 14.2 | 28.6 | 64.1 | 65.7 | 6.17 | 9.63 | 408 | 406 |
        | 64 | 8.67 | 1.38 | 0.926 | 7.9 | 0.93 | 0.571 | 10.8 | 25.2 | 31.5 | 11.8 | 25.9 | 30.6 | 5.71 | 3.26 | 3.86 | 17.2 | 4.43 | 4.59 | 275 | 280 | 275 | 3.97 | 11.6 | 12 | 14.5 | 4.4 | 13.5 | 27.7 | 39.3 | 64.8 | 67.6 | 6.44 | 10.6 | 411 | 418 |
        | 128 | 16.8 | 2.85 | 1.48 | 18.1 | 1.88 | 1.13 | 20.9 | 38.4 | 43 | 23.2 | 37.2 | 41.3 | 11.5 | 5.87 | 7.39 | 39 | 8.47 | 8.83 | 323 | 319 | 314 | 4.29 | 12.3 | 12.1 | 14.9 | 4.72 | 14.1 | 36.6 | 51.3 | 65 | 68.1 | 6.55 | 11.6 | 417 | 424 |
        | 200 | 27.9 | 4.51 | 3.26 | 22.4 | 3.29 | 2.05 | 33.1 | 54.1 | 60.5 | 36.5 | 52.1 | 52.7 | 21.6 | 9.88 | 11.8 | 62.6 | 12.7 | 14.3 | 358 | 346 | 359 | 4.46 | 12.5 | 12.1 | 15.8 | 4.69 | 16.7 | 37.7 | 54.2 | 65.9 | 69.4 | 6.68 | 14.7 | 417 | 429 |
        | 512 | 70.8 | 11.7 | 10.2 | 76.4 | 7.99 | 4.57 | 87.9 | 47.2 | 43.4 | 114 | 46.2 | 47.4 | 62 | 25.5 | 25.8 | 173 | 32.3 | 35.6 | 566 | 477 | 469 | 4.78 | 14.9 | 12.3 | 18.9 | 5.33 | 22.3 | 41.4 | 64 | 65.6 | 77.9 | 7.75 | 32.7 | 424 | 429 |
        | 1,024 | 141 | 22.8 | 23 | 115 | 15.4 | 8.59 | 180 | 139 | 134 | 221 | 134 | 128 | 130 | 52.2 | 60 | 389 | 67.3 | 72 | 925 | 627 | 619 | 5.37 | 17.5 | 12.7 | 26.3 | 6.28 | 33.8 | 42.9 | 84 | 65.9 | 111 | 13.9 | 63.5 | 421 | 442 |
        | 2,000 | 280 | 45.4 | 48 | 225 | 29 | 16.4 | 361 | 321 | 348 | 424 | 313 | 358 | 267 | 95 | 119 | 879 | 138 | 144 | 1,697 | 953 | 945 | 6.39 | 23.1 | 13.5 | 40.3 | 8.52 | 55.9 | 49.2 | 107 | 74.7 | 174 | 20.8 | 114 | 423 | 431 |
        | 4,096 | 585 | 105 | 102 | 460 | 59 | 32.9 | 798 | 649 | 760 | 907 | 639 | 761 | 650 | 209 | 243 | 2,022 | 351 | 320 | 3,774 | 1,516 | 1,546 | 11.2 | 37.5 | 15.3 | 70.9 | 14.8 | 104 | 55.1 | 159 | 96.5 | 318 | 37.5 | 222 | 428 | 552 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | GRiD C++ f32 | GRiD C++ f64 | GRiD Torch f32 | GRiD Torch f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.232 | - | - | 0.147 | - | - | 0.946 | - | - | 0.879 | - | - | 0.298 | - | - | 0.882 | - | - | 372 | - | - | 4.93 | 15.4 | 5.24 | 16.2 | 5.16 | 15.9 | 15.3 | 43.7 | 63.9 | 63.8 | 7.79 | 10.4 | 601 | 597 |
        | 16 | 3.6 | 0.864 | 0.862 | 2.71 | 0.609 | 0.952 | 3.65 | 3.86 | 3.84 | 4.09 | 3.95 | 4.16 | 1.86 | 1.05 | 1.52 | 7.16 | 2.27 | 1.93 | 401 | 413 | 414 | 5.23 | 15.7 | 5.4 | 16.4 | 5.5 | 17.2 | 21.1 | 49.4 | 64.4 | 64.6 | 7.67 | 12 | 647 | 655 |
        | 64 | 10.7 | 1.86 | 1.11 | 11.2 | 1.47 | 0.8 | 12.4 | 27.9 | 27.4 | 14.2 | 28 | 30.6 | 7.15 | 2.95 | 3.85 | 29.9 | 6.03 | 5.75 | 456 | 465 | 466 | 5.94 | 17.2 | 12 | 18.8 | 5.85 | 18.1 | 35.5 | 66 | 65.5 | 66.3 | 8.21 | 13.2 | 669 | 664 |
        | 128 | 22.9 | 3.78 | 2.03 | 26.9 | 2.68 | 1.56 | 24.8 | 44.9 | 49 | 28 | 42.8 | 44.9 | 14.8 | 6.19 | 7.41 | 65.8 | 11.5 | 10.1 | 517 | 501 | 493 | 6.45 | 18 | 12.1 | 19.4 | 6.1 | 18.8 | 52.3 | 82.9 | 65.5 | 66.5 | 7.73 | 14.3 | 654 | 676 |
        | 200 | 36.2 | 6.07 | 3.64 | 42.1 | 4.4 | 2.61 | 39.9 | 63.9 | 67.5 | 45.9 | 61.2 | 59.4 | 27.8 | 9.55 | 11.9 | 106 | 17.1 | 17 | 583 | 557 | 539 | 6.72 | 18.2 | 12.1 | 20.4 | 6.18 | 21.5 | 58.9 | 91.3 | 66.3 | 70.8 | 8.51 | 18.5 | 690 | 687 |
        | 512 | 95.3 | 15.3 | 14.9 | 105 | 10.2 | 5.82 | 108 | 53.3 | 53.7 | 144 | 52.1 | 52.5 | 78.7 | 25.2 | 30 | 313 | 44.5 | 41.6 | 933 | 739 | 724 | 6.98 | 20.8 | 12.3 | 23.7 | 6.94 | 27.4 | 70.4 | 123 | 66.9 | 92.5 | 10.2 | 45.7 | 671 | 670 |
        | 1,024 | 191 | 31.5 | 33.1 | 209 | 20 | 11.4 | 222 | 131 | 128 | 271 | 119 | 124 | 162 | 49.4 | 62.4 | 722 | 88.4 | 87.1 | 1,508 | 967 | 949 | 7.75 | 24 | 12.7 | 31.3 | 7.96 | 39.5 | 75.3 | 142 | 77.2 | 137 | 15.6 | 84.8 | 696 | 679 |
        | 2,000 | 377 | 63.8 | 68 | 414 | 38.2 | 21.8 | 475 | 315 | 347 | 539 | 299 | 354 | 342 | 103 | 113 | 1,564 | 225 | 185 | 2,891 | 1,486 | 1,487 | 8.88 | 29.8 | 13.7 | 46.6 | 10.5 | 62.7 | 80.8 | 177 | 96.2 | 229 | 25.5 | 151 | 694 | 700 |
        | 4,096 | 801 | 151 | 145 | 610 | 78.6 | 43.8 | 1,040 | 630 | 759 | 1,151 | 639 | 765 | 823 | 251 | 259 | 3,639 | 665 | 555 | 6,390 | 2,571 | 2,533 | 15.7 | 47 | 18.2 | 80.4 | 19.2 | 113 | 95.1 | 261 | 141 | 435 | 43.5 | 295 | 696 | 888 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD (C++) | SIMD 8T (C++) | SIMD 16T (C++) | CPU (C++) | CPU 8T (C++) | CPU 16T (C++) | SIMD (Py) | SIMD 8T (Py) | SIMD 16T (Py) | CPU (Py) | CPU 8T (Py) | CPU 16T (Py) | JAX | JAX 8T | JAX 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus C++ f32 | Articulus C++ f64 | Articulus Torch f32 | Articulus Torch f64 | Articulus JAX f32 | Articulus JAX f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.402 | - | - | 0.201 | - | - | 1.01 | - | - | 0.923 | - | - | 0.346 | - | - | 1.44 | - | - | 581 | - | - | 6.32 | 19.3 | 6.1 | 18.9 | 5.99 | 18.3 | 9.94 | 12.9 | 990 | 978 |
        | 16 | 3.97 | 1.26 | 1.24 | 3.27 | 1.14 | 1.36 | 4.31 | 4.56 | 4.5 | 4.86 | 4.91 | 5.06 | 2.25 | 1.08 | 1.48 | 14.2 | 4.48 | 3.27 | 608 | 622 | 633 | 6.88 | 19.7 | 6.55 | 19 | 6.57 | 19.9 | 9.82 | 15.1 | 988 | 1,057 |
        | 64 | 15.7 | 2.56 | 1.36 | 13.1 | 2.29 | 1.27 | 15.1 | 32.8 | 38.3 | 17.3 | 31.3 | 35.5 | 8.95 | 3.17 | 3.77 | 63.5 | 11 | 8.63 | 692 | 676 | 907 | 8.01 | 22 | 12 | 21.5 | 7.09 | 21.1 | 10.4 | 17.4 | 1,010 | 1,106 |
        | 128 | 35 | 6.02 | 3.42 | 25.8 | 4.61 | 2.52 | 32.1 | 54.9 | 57 | 35.6 | 50.3 | 52.8 | 20.2 | 6.21 | 7.34 | 132 | 19.2 | 16.1 | 786 | 746 | 759 | 8.76 | 23.2 | 12 | 22.3 | 7.53 | 22.2 | 11 | 21.2 | 1,116 | 1,127 |
        | 200 | 51.3 | 9.59 | 7.56 | 55.5 | 7.94 | 3.94 | 51.7 | 76.5 | 77.9 | 76.1 | 90 | 95 | 37.1 | 9.77 | 12 | 222 | 30 | 25.7 | 911 | 830 | 841 | 9.04 | 23.6 | 12.1 | 23.9 | 7.78 | 25.1 | 11.9 | 27.4 | 1,139 | 1,144 |
        | 512 | 137 | 22.9 | 23.6 | 155 | 18.1 | 8.56 | 138 | 65.7 | 67.1 | 179 | 62.9 | 62.9 | 103 | 26.3 | 31.9 | 732 | 88.5 | 76.5 | 1,444 | 1,096 | 1,081 | 9.76 | 27 | 12.5 | 28.2 | 8.81 | 32.4 | 13.8 | 72.1 | 1,041 | 1,040 |
        | 1,024 | 281 | 47.8 | 50.4 | 312 | 27.9 | 15.8 | 301 | 132 | 136 | 361 | 128 | 126 | 213 | 54.6 | 65.9 | 1,576 | 226 | 204 | 2,419 | 1,445 | 1,445 | 10.7 | 31.2 | 13.3 | 38.2 | 10.3 | 47.1 | 21.5 | 135 | 1,042 | 1,038 |
        | 2,000 | 569 | 103 | 104 | 609 | 62.1 | 31.9 | 647 | 298 | 338 | 734 | 307 | 341 | 480 | 126 | 131 | 3,362 | 565 | 524 | 4,914 | 2,410 | 2,344 | 12.4 | 38.8 | 15.7 | 57.9 | 14.3 | 75.2 | 34.6 | 244 | 1,044 | 1,049 |
        | 4,096 | 1,200 | 237 | 225 | 1,286 | 122 | 62.2 | 1,574 | 634 | 768 | 1,668 | 649 | 770 | 1,129 | 354 | 313 | 8,142 | 1,862 | 1,300 | 11,421 | 5,283 | 5,861 | 22 | 62.5 | 24.1 | 105 | 26.1 | 138 | 60.3 | 502 | 1,036 | - |

<!-- bench:end problem-ik -->
