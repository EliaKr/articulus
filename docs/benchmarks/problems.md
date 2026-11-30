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
- **GRiD & Bard CUDA graphs.** On GPU, GRiD's PyTorch `sim`, `trajopt_fd`, and `trajopt_id` capture CUDA graphs (matching its pure C++/CUDA harness), while `bptt` and `ik` run eagerly because GRiD's autograd backward triggers `cudaErrorStreamCaptureUnsupported`; Bard's fixed-base `sim` also captures a CUDA graph (while its floating-base `trajopt` and `ik` run eagerly). GRiD's PyTorch surface carves a per-model device arena from PyTorch's allocator (several gigabytes on Talos at max batch 4,096), so the harness keeps one GRiD handle per model and releases it before moving to the next robot. On this RTX 3080, GRiD's launch configs are autotuned for floating-base Go2 and G1; all other robot/base pairs use GRiD's fallback.

## Fixed-base simulation (`sim`)

<!-- bench:begin problem-sim -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | Pinocchio | frax | Bard |
    |---|---:|---:|---:|---:|---:|
    | Panda | 1.71 | 1.37 | 1.47 | 1.44 | 484 |
    | Go2 | 1.84 | 1.43 | 1.56 | 1.71 | 488 |
    | G1 | 2.5 | 1.76 | 2.14 | 3.24 | 763 |
    | Talos | 3.7 | 2.39 | 3.06 | 7.43 | 1,318 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 7.87 | 19 | 17 | 36.8 | 1,586 | 1,610 | 24 | 24.3 |
    | Go2 | 9.33 | 22.5 | 17.9 | 39.9 | 1,599 | 1,630 | 23.9 | 22.8 |
    | G1 | 15.8 | 43.8 | 25.8 | 52.4 | 2,550 | 2,589 | 24.6 | 25.9 |
    | Talos | 28.4 | 83.9 | 40.5 | 76.1 | 4,522 | 4,590 | 23.7 | 25.5 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 7.88 | 19 | 17.7 | 37.4 | 1,585 | 1,607 | 24 | 25.5 |
        | Go2 | 9.34 | 22.6 | 18.6 | 40.5 | 1,598 | 1,630 | 23.8 | 23 |
        | G1 | 15.8 | 43.9 | 26.5 | 53.1 | 2,549 | 2,600 | 24.2 | 25.3 |
        | Talos | 28.4 | 83.9 | 41.3 | 76.7 | 4,524 | 4,601 | 24 | 25.6 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Pinocchio 8T | Pinocchio 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 16.3 | 5.41 | 5.13 | 32 | 6.75 | 7.17 | 45.3 | 8.94 | 7.98 | 118 | 17.5 | 15.5 | 954 | 5,074 | - |
    | Go2 | 19.5 | 6 | 7.09 | 38.2 | 7.6 | 7.52 | 58.5 | 10.5 | 9.69 | 159 | 21.4 | 19.8 | 1,375 | 6,127 | - |
    | G1 | 38.7 | 9.42 | 11.5 | 78.9 | 13.9 | 14.6 | 118 | 19.9 | 16.9 | 348 | 54 | 44.3 | 2,128 | - | - |
    | Talos | 75.5 | 17 | 18.7 | 149 | 26.5 | 24.3 | 231 | 38.5 | 31.6 | 846 | 130 | 110 | 3,804 | - | 4,908 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 8.17 | 19.6 | 18.4 | 33 | 1,637 | 1,640 | 24.5 | 24.5 |
    | Go2 | 9.73 | 23.1 | 22.3 | 39.8 | 1,675 | 1,671 | 22.8 | 23.6 |
    | G1 | 17.3 | 45.5 | 32.3 | 74 | 2,683 | 2,658 | 24.8 | 44.7 |
    | Talos | 30 | 85.7 | 58.4 | 148 | 4,763 | 4,718 | 24.4 | 67.6 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 8.19 | 19.6 | 18.5 | 33.7 | 1,636 | 1,642 | 24.4 | 23.6 |
        | Go2 | 9.75 | 23.1 | 23 | 40.5 | 1,679 | 1,672 | 24.5 | 23.6 |
        | G1 | 17.3 | 45.5 | 33.1 | 74.6 | 2,693 | 2,657 | 24.3 | 33 |
        | Talos | 30 | 85.7 | 59.1 | 149 | 4,780 | 4,721 | 24.4 | 84.4 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Pinocchio 8T | Pinocchio 16T | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 485 | 121 | 95.3 | 1,005 | 174 | 142 | 1,414 | 233 | 194 | 4,743 | 1,155 | 946 |
    | Go2 | 577 | 133 | 117 | 1,184 | 200 | 172 | 1,842 | 295 | 245 | 7,141 | 2,456 | 2,280 |
    | G1 | 1,259 | 253 | 221 | 2,570 | 500 | 417 | 3,772 | 599 | 497 | - | 7,452 | 7,168 |
    | Talos | 2,386 | 468 | 438 | 4,902 | 946 | 778 | 7,432 | 1,176 | 968 | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 12 | 54.2 | 62.6 | 335 | 1,646 | 1,641 | 84.9 | 197 |
    | Go2 | 14.5 | 63.4 | 83.5 | 415 | 1,697 | 1,662 | 42.7 | 114 |
    | G1 | 47 | 132 | 202 | 1,148 | 2,706 | 2,677 | 168 | 651 |
    | Talos | 156 | 253 | 432 | 2,554 | 4,796 | 4,721 | 540 | 1,478 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 12.2 | 54.5 | 63.7 | 340 | 1,642 | 1,640 | 85.1 | 198 |
        | Go2 | 14.6 | 63.7 | 84.6 | 419 | 1,703 | 1,665 | 42.8 | 114 |
        | G1 | 47.3 | 133 | 204 | 1,153 | 2,708 | 2,681 | 175 | 667 |
        | Talos | 156 | 254 | 440 | 2,561 | 4,795 | 4,734 | 543 | 1,481 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Pinocchio 8T | Pinocchio 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.71 | - | - | 1.37 | - | - | 1.47 | - | - | 1.44 | - | - | 484 | - | - | 7.87 | 19 | 17 | 36.8 | 1,586 | 1,610 | 24 | 24.3 |
        | 16 | 3.23 | 2.08 | 2.11 | 5.08 | 2.5 | 3.66 | 6.74 | 2.35 | 2.8 | 14.2 | 2.96 | 3.24 | 585 | 608 | 759 | 8.02 | 19.4 | 16 | 24.3 | 1,622 | 1,631 | 24.3 | 24.7 |
        | 64 | 8.87 | 3.57 | 4.19 | 16.8 | 4.06 | 4.27 | 23.5 | 5.18 | 5.09 | 57.5 | 9.69 | 8.75 | 746 | 4,342 | 5,290 | 8.06 | 19.5 | 17.1 | 28.1 | 1,635 | 1,639 | 24.3 | 24.5 |
        | 128 | 16.3 | 5.41 | 5.13 | 32 | 6.75 | 7.17 | 45.3 | 8.94 | 7.98 | 118 | 17.5 | 15.5 | 954 | 5,074 | - | 8.17 | 19.6 | 18.4 | 33 | 1,637 | 1,640 | 24.5 | 24.5 |
        | 200 | 24.6 | 7.38 | 7.91 | 50.7 | 10.3 | 11.3 | 69.8 | 12.9 | 11.3 | 187 | 25.7 | 24.1 | 1,187 | - | - | 8.23 | 19.7 | 20.1 | 40.3 | 1,634 | 1,645 | 24.4 | 23.6 |
        | 512 | 62 | 16.6 | 16 | 124 | 23.3 | 21.9 | 178 | 30.5 | 26.2 | 488 | 77.6 | 56.5 | 2,212 | - | - | 8.14 | 19.7 | 23.7 | 60.3 | 1,637 | 1,644 | 24.2 | 30.7 |
        | 1,024 | 121 | 32.5 | 27.4 | 251 | 45.5 | 39.4 | 356 | 60.8 | 48.3 | 992 | 146 | 133 | 4,236 | - | - | 8.18 | 19.8 | 25.9 | 100 | 1,640 | 1,651 | 26.4 | 55.5 |
        | 2,000 | 234 | 58.7 | 48.2 | 489 | 80.6 | 70.4 | 693 | 114 | 91.4 | 1,966 | 271 | 230 | 8,356 | - | - | 8.27 | 38.1 | 35.5 | 174 | 1,646 | 1,659 | 44.8 | 99.1 |
        | 4,096 | 485 | 121 | 95.3 | 1,005 | 174 | 142 | 1,414 | 233 | 194 | 4,743 | 1,155 | 946 | - | - | - | 12 | 54.2 | 62.6 | 335 | 1,646 | 1,641 | 84.9 | 197 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Pinocchio 8T | Pinocchio 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.84 | - | - | 1.43 | - | - | 1.56 | - | - | 1.71 | - | - | 488 | - | - | 9.33 | 22.5 | 17.9 | 39.9 | 1,599 | 1,630 | 23.9 | 22.8 |
        | 16 | 3.72 | 2.29 | 2.36 | 5.9 | 2.79 | 3.98 | 8.35 | 2.61 | 2.99 | 18.8 | 4.38 | 3.83 | 651 | 3,895 | 5,681 | 9.47 | 22.9 | 18 | 27.4 | 1,662 | 1,660 | 24 | 23.4 |
        | 64 | 10.6 | 3.68 | 4.03 | 19.6 | 4.53 | 4.86 | 29.7 | 6.04 | 5.88 | 77.4 | 11.8 | 11.2 | 968 | 4,857 | - | 9.62 | 23 | 19.3 | 31.8 | 1,679 | 1,670 | 25.8 | 23.4 |
        | 128 | 19.5 | 6 | 7.09 | 38.2 | 7.6 | 7.52 | 58.5 | 10.5 | 9.69 | 159 | 21.4 | 19.8 | 1,375 | 6,127 | - | 9.73 | 23.1 | 22.3 | 39.8 | 1,675 | 1,671 | 22.8 | 23.6 |
        | 200 | 30.2 | 8.4 | 9.54 | 59.4 | 11.9 | 13 | 89.9 | 15.5 | 14 | 252 | 38.7 | 32.7 | 1,849 | - | - | 9.75 | 23.2 | 21.9 | 43 | 1,678 | 1,674 | 24.1 | 24.1 |
        | 512 | 73 | 19.2 | 18.7 | 149 | 27 | 24.9 | 229 | 37.8 | 32.1 | 663 | 108 | 77.8 | 4,370 | - | - | 9.71 | 23.2 | 27.4 | 72.4 | 1,680 | 1,678 | 24.1 | 23.3 |
        | 1,024 | 147 | 36.4 | 31.6 | 300 | 51.1 | 46.1 | 457 | 75 | 63.7 | 1,385 | 187 | 175 | 8,684 | - | - | 9.77 | 23.3 | 31.1 | 120 | 1,689 | 1,682 | 23.5 | 33.5 |
        | 2,000 | 284 | 66.7 | 55.4 | 584 | 97.2 | 83.7 | 893 | 144 | 117 | 2,739 | 591 | 452 | - | - | - | 9.89 | 45 | 44.2 | 212 | 1,697 | 1,681 | 25.6 | 60.7 |
        | 4,096 | 577 | 133 | 117 | 1,184 | 200 | 172 | 1,842 | 295 | 245 | 7,141 | 2,456 | 2,280 | - | - | - | 14.5 | 63.4 | 83.5 | 415 | 1,697 | 1,662 | 42.7 | 114 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Pinocchio 8T | Pinocchio 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.5 | - | - | 1.76 | - | - | 2.14 | - | - | 3.24 | - | - | 763 | - | - | 15.8 | 43.8 | 25.8 | 52.4 | 2,550 | 2,589 | 24.6 | 25.9 |
        | 16 | 6.24 | 3.12 | 3.07 | 10.8 | 4.19 | 6.59 | 16 | 3.74 | 4.03 | 40 | 8 | 6.85 | 1,012 | 4,325 | 5,658 | 16.6 | 45 | 27.3 | 54.7 | 2,662 | 2,645 | 24.2 | 25.2 |
        | 64 | 20.3 | 5.53 | 6.02 | 40.8 | 7.65 | 7.28 | 60 | 10.8 | 9.79 | 170 | 26.9 | 23.4 | 1,492 | 5,755 | - | 17.1 | 45.3 | 31.3 | 65.2 | 2,672 | 2,656 | 25.2 | 26.7 |
        | 128 | 38.7 | 9.42 | 11.5 | 78.9 | 13.9 | 14.6 | 118 | 19.9 | 16.9 | 348 | 54 | 44.3 | 2,128 | - | - | 17.3 | 45.5 | 32.3 | 74 | 2,683 | 2,658 | 24.8 | 44.7 |
        | 200 | 60.6 | 14.8 | 16.3 | 120 | 23.2 | 21.7 | 185 | 30.3 | 25 | 540 | 84.3 | 74 | 2,923 | - | - | 17.5 | 46 | 34.1 | 87.8 | 2,685 | 2,667 | 25 | 45.8 |
        | 512 | 150 | 32.9 | 32.5 | 308 | 52.6 | 45 | 471 | 76.2 | 62.9 | 1,512 | 197 | 177 | 6,845 | - | - | 17.7 | 46.3 | 43.4 | 167 | 2,682 | 2,667 | 29.3 | 147 |
        | 1,024 | 296 | 63 | 58.3 | 606 | 106 | 83.2 | 943 | 153 | 124 | 3,270 | 565 | 482 | - | - | - | 17.9 | 80.5 | 59.3 | 304 | 2,693 | 2,680 | 50.4 | 247 |
        | 2,000 | 609 | 126 | 113 | 1,212 | 200 | 166 | 1,838 | 291 | 230 | 7,087 | 2,349 | 2,199 | - | - | - | 27.5 | 93.8 | 98.5 | 568 | 2,717 | 2,688 | 89.9 | 483 |
        | 4,096 | 1,259 | 253 | 221 | 2,570 | 500 | 417 | 3,772 | 599 | 497 | - | 7,452 | 7,168 | - | - | - | 47 | 132 | 202 | 1,148 | 2,706 | 2,677 | 168 | 651 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Pinocchio 8T | Pinocchio 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.7 | - | - | 2.39 | - | - | 3.06 | - | - | 7.43 | - | - | 1,318 | - | - | 28.4 | 83.9 | 40.5 | 76.1 | 4,522 | 4,590 | 23.7 | 25.5 |
        | 16 | 11 | 4.58 | 4.6 | 20 | 7.1 | 8.99 | 30.3 | 6.16 | 6.03 | 99.8 | 19.3 | 19.7 | 1,762 | 6,004 | 4,333 | 29.3 | 84.9 | 50.1 | 98.5 | 4,723 | 4,698 | 24.3 | 25.2 |
        | 64 | 38.6 | 8.66 | 11.8 | 73.5 | 13.2 | 14.4 | 117 | 19.7 | 17.1 | 418 | 67.5 | 59.7 | 2,608 | - | 3,503 | 29.8 | 85.5 | 54.6 | 119 | 4,753 | 4,720 | 24.3 | 40.1 |
        | 128 | 75.5 | 17 | 18.7 | 149 | 26.5 | 24.3 | 231 | 38.5 | 31.6 | 846 | 130 | 110 | 3,804 | - | 4,908 | 30 | 85.7 | 58.4 | 148 | 4,763 | 4,718 | 24.4 | 67.6 |
        | 200 | 119 | 25.8 | 27.1 | 233 | 42.2 | 37.7 | 366 | 57.5 | 49.5 | 1,313 | 195 | 180 | 5,374 | - | 5,837 | 30.3 | 86.1 | 61.7 | 180 | 4,765 | 4,732 | 31.5 | 92.8 |
        | 512 | 297 | 60.7 | 58.4 | 599 | 103 | 80.4 | 924 | 146 | 118 | 3,966 | 751 | 707 | - | - | - | 30.6 | 150 | 84.6 | 367 | 4,771 | 4,736 | 71.9 | 250 |
        | 1,024 | 594 | 122 | 116 | 1,196 | 200 | 166 | 1,833 | 293 | 238 | 9,346 | 2,916 | 2,839 | - | - | - | 50.3 | 155 | 135 | 677 | 4,785 | 4,744 | 137 | 384 |
        | 2,000 | 1,181 | 229 | 210 | 2,395 | 479 | 398 | 3,637 | 562 | 456 | - | 8,276 | 7,812 | - | - | - | 72.7 | 177 | 230 | 1,276 | 4,785 | 4,776 | 256 | 1,015 |
        | 4,096 | 2,386 | 468 | 438 | 4,902 | 946 | 778 | 7,432 | 1,176 | 968 | - | - | - | - | - | - | 156 | 253 | 432 | 2,554 | 4,796 | 4,721 | 540 | 1,478 |

<!-- bench:end problem-sim -->

## Floating-base simulation with contacts (`sim_contacts`)

<!-- bench:begin problem-sim_contacts -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | Pinocchio |
    |---|---:|---:|---:|
    | Go2 | 2.81 | 2.1 | 3.97 |
    | G1 | 3.66 | 2.55 | 4.85 |
    | Talos | 5.42 | 3.47 | 6.39 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 |
    |---|---:|---:|
    | Go2 | 31.7 | 70.9 |
    | G1 | 47.9 | 109 |
    | Talos | 81.6 | 190 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 |
        |---|---:|---:|
        | Go2 | 31.7 | 70.9 |
        | G1 | 48 | 109 |
        | Talos | 81.6 | 190 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 43.3 | 12.8 | 13.3 | 95.9 | 17.2 | 16.3 | 320 |
    | G1 | 69.8 | 17.1 | 17.7 | 153 | 25.6 | 22.5 | 434 |
    | Talos | 129 | 27.2 | 27.7 | 261 | 43.4 | 37 | 623 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 |
    |---|---:|---:|
    | Go2 | 48.5 | 97.6 |
    | G1 | 78.8 | 156 |
    | Talos | 143 | 285 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 |
        |---|---:|---:|
        | Go2 | 48.5 | 97.6 |
        | G1 | 78.9 | 156 |
        | Talos | 143 | 285 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | Go2 | 1,305 | 279 | 244 | 2,996 | 477 | 373 | 11,152 |
    | G1 | 2,125 | 427 | 374 | 4,817 | 762 | 569 | 14,817 |
    | Talos | 4,001 | 761 | 709 | 8,460 | 1,482 | 1,170 | 21,276 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 |
    |---|---:|---:|
    | Go2 | 94 | 168 |
    | G1 | 159 | 274 |
    | Talos | 295 | 500 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 |
        |---|---:|---:|
        | Go2 | 94.3 | 169 |
        | G1 | 159 | 275 |
        | Talos | 296 | 501 |


=== "Batch sweep"

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Articulus f32 | Articulus f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.81 | - | - | 2.1 | - | - | 3.97 | 31.7 | 70.9 |
        | 16 | 7.03 | 3.98 | 4.03 | 13.4 | 5.58 | 7.56 | 41.5 | 36.7 | 81.4 |
        | 64 | 22.6 | 7.64 | 7.98 | 48.8 | 9.18 | 10.3 | 161 | 47.5 | 96.6 |
        | 128 | 43.3 | 12.8 | 13.3 | 95.9 | 17.2 | 16.3 | 320 | 48.5 | 97.6 |
        | 200 | 66.3 | 19.1 | 18 | 149 | 26.8 | 24.6 | 502 | 49.2 | 98.6 |
        | 512 | 171 | 42.3 | 35.8 | 380 | 60.8 | 50 | 1,289 | 50.1 | 102 |
        | 1,024 | 338 | 81.8 | 64.9 | 750 | 120 | 96.1 | 2,548 | 54.2 | 112 |
        | 2,000 | 640 | 140 | 121 | 1,477 | 232 | 184 | 5,025 | 64.5 | 123 |
        | 4,096 | 1,305 | 279 | 244 | 2,996 | 477 | 373 | 11,152 | 94 | 168 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Articulus f32 | Articulus f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.66 | - | - | 2.55 | - | - | 4.85 | 47.9 | 109 |
        | 16 | 10.3 | 4.94 | 4.77 | 20.1 | 7.56 | 9.16 | 55.2 | 58.8 | 131 |
        | 64 | 35.6 | 9.39 | 10.3 | 76.8 | 13.3 | 13.7 | 215 | 77.3 | 154 |
        | 128 | 69.8 | 17.1 | 17.7 | 153 | 25.6 | 22.5 | 434 | 78.8 | 156 |
        | 200 | 104 | 26.1 | 25.2 | 236 | 41.7 | 35.6 | 676 | 80.1 | 159 |
        | 512 | 270 | 57.3 | 52 | 595 | 97.3 | 75.1 | 1,718 | 84.4 | 171 |
        | 1,024 | 530 | 113 | 97.6 | 1,183 | 195 | 149 | 3,461 | 92.1 | 183 |
        | 2,000 | 1,024 | 210 | 185 | 2,298 | 377 | 283 | 6,761 | 110 | 201 |
        | 4,096 | 2,125 | 427 | 374 | 4,817 | 762 | 569 | 14,817 | 159 | 274 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | Articulus f32 | Articulus f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 5.42 | - | - | 3.47 | - | - | 6.39 | 81.6 | 190 |
        | 16 | 17.6 | 7.07 | 7.04 | 34.2 | 11.6 | 14 | 79.7 | 108 | 234 |
        | 64 | 64.4 | 15 | 16.5 | 131 | 22.6 | 20.7 | 313 | 142 | 274 |
        | 128 | 129 | 27.2 | 27.7 | 261 | 43.4 | 37 | 623 | 143 | 285 |
        | 200 | 201 | 41.5 | 44 | 402 | 70.2 | 62.3 | 971 | 148 | 292 |
        | 512 | 496 | 99.7 | 92.1 | 1,032 | 170 | 135 | 2,510 | 160 | 317 |
        | 1,024 | 998 | 193 | 185 | 2,049 | 334 | 260 | 4,987 | 175 | 336 |
        | 2,000 | 1,960 | 369 | 342 | 4,093 | 644 | 496 | 9,740 | 210 | 363 |
        | 4,096 | 4,001 | 761 | 709 | 8,460 | 1,482 | 1,170 | 21,276 | 295 | 500 |

<!-- bench:end problem-sim_contacts -->

## Domain-randomized simulation (`sim_dr`)

<!-- bench:begin problem-sim_dr -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | Pinocchio | frax |
    |---|---:|---:|---:|---:|
    | Panda | 1.71 | 1.37 | 1.62 | 1.44 |
    | Go2 | 1.81 | 1.39 | 1.68 | 1.65 |
    | G1 | 2.5 | 1.78 | 2.3 | 3.25 |
    | Talos | 3.74 | 2.35 | 3.43 | 7.42 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|
    | Panda | 7.84 | 19.2 | 17.4 | 37.1 |
    | Go2 | 9.33 | 22.7 | 18.1 | 40.1 |
    | G1 | 15.8 | 44.1 | 26 | 52.4 |
    | Talos | 28.2 | 84 | 40.7 | 76 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|
        | Panda | 7.86 | 19.2 | 18.1 | 37.8 |
        | Go2 | 9.34 | 22.7 | 18.8 | 40.8 |
        | G1 | 15.8 | 44.1 | 26.6 | 53.1 |
        | Talos | 28.2 | 84 | 41.5 | 76.9 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 16.8 | 5.52 | 5.59 | 33.3 | 6.77 | 7.05 | 120 | 117 | 18.9 | 18.3 |
    | Go2 | 19.6 | 6 | 7.27 | 39.8 | 8.06 | 8.66 | 131 | 158 | 23.3 | 21.6 |
    | G1 | 39.2 | 9.19 | 11.7 | 79.2 | 14.2 | 15 | 211 | 348 | 51.3 | 45.9 |
    | Talos | 76 | 16.9 | 18.7 | 151 | 26.3 | 25.5 | 356 | 845 | 129 | 112 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|
    | Panda | 8.2 | 19.6 | 17.4 | 33.7 |
    | Go2 | 9.73 | 23.2 | 22.2 | 40.9 |
    | G1 | 17.3 | 45.7 | 32.1 | 75.8 |
    | Talos | 29.8 | 86.2 | 57.9 | 152 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|
        | Panda | 8.21 | 19.7 | 18.1 | 34.4 |
        | Go2 | 9.75 | 23.2 | 22.9 | 41.5 |
        | G1 | 17.3 | 45.7 | 32.8 | 76.5 |
        | Talos | 29.8 | 86.2 | 58.6 | 152 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 496 | 117 | 97.7 | 1,383 | 326 | 300 | 4,985 | 4,804 | 1,196 | 1,040 |
    | Go2 | 621 | 135 | 120 | 1,648 | 401 | 399 | 5,793 | 7,187 | 2,504 | 2,457 |
    | G1 | 1,202 | 253 | 227 | 3,287 | 777 | 747 | 9,385 | - | 7,493 | 7,409 |
    | Talos | 2,471 | 484 | 449 | 6,151 | 1,459 | 1,415 | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
    |---|---:|---:|---:|---:|
    | Panda | 12.9 | 54.7 | 62.9 | 356 |
    | Go2 | 17.4 | 63.8 | 82.7 | 440 |
    | G1 | 59.7 | 133 | 200 | 1,195 |
    | Talos | 178 | 255 | 427 | 2,649 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|
        | Panda | 13 | 54.9 | 63.9 | 361 |
        | Go2 | 17.6 | 64.1 | 84 | 445 |
        | G1 | 59.9 | 133 | 202 | 1,200 |
        | Talos | 178 | 256 | 433 | 2,654 |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.71 | - | - | 1.37 | - | - | 1.62 | 1.44 | - | - | 7.84 | 19.2 | 17.4 | 37.1 |
        | 16 | 3.27 | 2.16 | 2.21 | 5.44 | 2.58 | 3.39 | 15.7 | 14.1 | 4.33 | 3.24 | 8.08 | 19.5 | 15.9 | 24.6 |
        | 64 | 8.97 | 3.4 | 4.27 | 17.7 | 4.04 | 4.49 | 60.4 | 56.4 | 10.6 | 10.9 | 8.11 | 19.5 | 16.9 | 28.5 |
        | 128 | 16.8 | 5.52 | 5.59 | 33.3 | 6.77 | 7.05 | 120 | 117 | 18.9 | 18.3 | 8.2 | 19.6 | 17.4 | 33.7 |
        | 200 | 25.5 | 7.39 | 7.99 | 52.5 | 10.2 | 11.7 | 187 | 185 | 31.4 | 28.6 | 8.24 | 19.7 | 19.9 | 41.3 |
        | 512 | 62.8 | 16.9 | 16.9 | 133 | 23.8 | 22.7 | 483 | 488 | 80.6 | 62.6 | 8.24 | 19.8 | 23.4 | 63 |
        | 1,024 | 123 | 32.5 | 28.6 | 276 | 45.9 | 41.5 | 1,046 | 997 | 138 | 130 | 8.32 | 20 | 25.8 | 106 |
        | 2,000 | 240 | 58.4 | 49.5 | 624 | 119 | 109 | 2,283 | 1,936 | 272 | 226 | 8.54 | 38.7 | 35.6 | 184 |
        | 4,096 | 496 | 117 | 97.7 | 1,383 | 326 | 300 | 4,985 | 4,804 | 1,196 | 1,040 | 12.9 | 54.7 | 62.9 | 356 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 1.81 | - | - | 1.39 | - | - | 1.68 | 1.65 | - | - | 9.33 | 22.7 | 18.1 | 40.1 |
        | 16 | 3.71 | 2.25 | 2.35 | 6.28 | 2.82 | 3.71 | 16.9 | 18.6 | 5.35 | 3.8 | 9.53 | 23 | 17.9 | 27.7 |
        | 64 | 10.6 | 3.88 | 4.12 | 21.1 | 4.64 | 5.14 | 65.5 | 77.4 | 13.9 | 13.3 | 9.66 | 23.2 | 19.1 | 32.4 |
        | 128 | 19.6 | 6 | 7.27 | 39.8 | 8.06 | 8.66 | 131 | 158 | 23.3 | 21.6 | 9.73 | 23.2 | 22.2 | 40.9 |
        | 200 | 30.4 | 8.22 | 10.2 | 62.3 | 11.9 | 13.5 | 205 | 251 | 39.2 | 33.9 | 9.79 | 23.3 | 21.7 | 44.5 |
        | 512 | 75.9 | 19.3 | 19.5 | 160 | 27.5 | 26.5 | 539 | 664 | 106 | 78.1 | 9.75 | 23.4 | 27.2 | 76.4 |
        | 1,024 | 149 | 34.9 | 33.3 | 338 | 57.2 | 53.8 | 1,205 | 1,388 | 194 | 178 | 9.87 | 23.9 | 31 | 127 |
        | 2,000 | 301 | 66.9 | 58.8 | 771 | 160 | 150 | 2,619 | 2,761 | 520 | 476 | 10.5 | 45.5 | 43.9 | 225 |
        | 4,096 | 621 | 135 | 120 | 1,648 | 401 | 399 | 5,793 | 7,187 | 2,504 | 2,457 | 17.4 | 63.8 | 82.7 | 440 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.5 | - | - | 1.78 | - | - | 2.3 | 3.25 | - | - | 15.8 | 44.1 | 26 | 52.4 |
        | 16 | 6.26 | 3.03 | 3.16 | 11.4 | 4.3 | 6.74 | 26.9 | 39.9 | 9.55 | 6.93 | 16.6 | 45.2 | 27.1 | 54.8 |
        | 64 | 20.3 | 5.7 | 7.05 | 41.1 | 7.78 | 7.82 | 106 | 169 | 29.8 | 24.3 | 17.1 | 45.5 | 31.1 | 66.4 |
        | 128 | 39.2 | 9.19 | 11.7 | 79.2 | 14.2 | 15 | 211 | 348 | 51.3 | 45.9 | 17.3 | 45.7 | 32.1 | 75.8 |
        | 200 | 60.3 | 14.9 | 16.7 | 127 | 22.8 | 21.7 | 330 | 539 | 82.4 | 76.2 | 17.6 | 46.2 | 33.6 | 91 |
        | 512 | 150 | 32.7 | 33.2 | 333 | 54.9 | 47.4 | 945 | 1,514 | 197 | 185 | 18 | 46.8 | 43 | 174 |
        | 1,024 | 305 | 62.9 | 58.9 | 739 | 139 | 128 | 2,085 | 3,289 | 562 | 513 | 18.9 | 80.6 | 58.7 | 318 |
        | 2,000 | 587 | 126 | 115 | 1,566 | 348 | 328 | 4,438 | 7,108 | 2,506 | 2,425 | 31.7 | 92.6 | 98.3 | 594 |
        | 4,096 | 1,202 | 253 | 227 | 3,287 | 777 | 747 | 9,385 | - | 7,493 | 7,409 | 59.7 | 133 | 200 | 1,195 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.74 | - | - | 2.35 | - | - | 3.43 | 7.42 | - | - | 28.2 | 84 | 40.7 | 76 |
        | 16 | 11.6 | 4.53 | 4.72 | 20 | 7.25 | 9.22 | 45.5 | 99.8 | 19.1 | 18.5 | 28.9 | 84.9 | 50 | 99.5 |
        | 64 | 38.8 | 8.94 | 11.6 | 77.4 | 13 | 14.6 | 177 | 416 | 67.4 | 61.4 | 29.6 | 85.6 | 54.2 | 121 |
        | 128 | 76 | 16.9 | 18.7 | 151 | 26.3 | 25.5 | 356 | 845 | 129 | 112 | 29.8 | 86.2 | 57.9 | 152 |
        | 200 | 119 | 25.7 | 27.1 | 240 | 43.7 | 38.8 | 583 | 1,311 | 194 | 182 | 30.2 | 87 | 61.2 | 185 |
        | 512 | 300 | 60.2 | 59.1 | 668 | 120 | 111 | 1,720 | 3,979 | 878 | 893 | 31.6 | 150 | 83.8 | 381 |
        | 1,024 | 602 | 122 | 119 | 1,469 | 315 | 300 | 3,747 | 9,397 | 3,210 | 3,253 | 52.3 | 155 | 134 | 704 |
        | 2,000 | 1,166 | 234 | 214 | 2,910 | 675 | 661 | 7,591 | - | 8,518 | 8,292 | 82.4 | 175 | 228 | 1,321 |
        | 4,096 | 2,471 | 484 | 449 | 6,151 | 1,459 | 1,415 | - | - | - | - | 178 | 255 | 427 | 2,649 |

<!-- bench:end problem-sim_dr -->

## Trajectory optimization on forward dynamics (`trajopt_fd`)

<!-- bench:begin problem-trajopt_fd -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | Pinocchio | frax | Bard |
    |---|---:|---:|---:|---:|---:|
    | Panda | 0.0108 | 0.00683 | 0.0253 | 0.118 | 587 |
    | Go2 | 0.0181 | 0.011 | 0.0327 | 0.277 | 1,450 |
    | G1 | 0.0348 | 0.0187 | 0.0491 | 0.779 | 3,195 |
    | Talos | 0.0836 | 0.0399 | 0.0978 | 4.7 | 8,598 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.191 | 0.476 | 0.225 | 0.552 | 1,056 | 1,072 | 0.313 | 0.306 |
    | Go2 | 0.381 | 0.929 | 0.331 | 0.765 | - | - | 0.298 | 0.299 |
    | G1 | 0.861 | 2.04 | 0.49 | 1.24 | - | - | 0.336 | 0.472 |
    | Talos | 2.72 | 5.77 | 1.06 | 2.05 | - | - | 0.421 | 0.957 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.213 | 0.499 | 0.975 | 1.28 | 1,056 | 1,073 | 0.411 | 0.396 |
        | Go2 | 0.404 | 0.952 | 1.1 | 1.57 | - | - | 0.392 | 0.399 |
        | G1 | 0.884 | 2.06 | 1.29 | 1.81 | - | - | 0.421 | 0.579 |
        | Talos | 2.74 | 5.81 | 1.75 | 3.18 | - | - | 0.525 | 1.08 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.247 | 0.0584 | 0.0563 | 0.54 | 0.0897 | 0.0757 | 1.12 | 6.72 | 1.54 | 1.48 | 760 | 1,760 | 1,039 |
    | Go2 | 0.502 | 0.116 | 0.111 | 1.02 | 0.178 | 0.161 | 1.95 | 43.3 | 22.4 | 22.6 | 2,205 | 2,306 | 3,089 |
    | G1 | 1.1 | 0.23 | 0.226 | 2.03 | 0.342 | 0.311 | 3.78 | 173 | 110 | 128 | 5,073 | 5,263 | - |
    | Talos | 2.83 | 0.66 | 1.07 | 4.75 | 0.896 | 0.805 | 9.75 | 843 | 512 | 683 | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.34 | 0.617 | 0.33 | 1.21 | 1,075 | 1,079 | 0.327 | 0.36 |
    | Go2 | 0.632 | 1.23 | 0.803 | 3.78 | - | - | 0.314 | 0.353 |
    | G1 | 1.57 | 3.07 | 2.46 | 7.2 | - | - | 0.383 | 0.749 |
    | Talos | 5.38 | 9.63 | 5.22 | 20.3 | - | - | 0.987 | 7.09 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.394 | 0.701 | 1.12 | 1.84 | 1,077 | 1,079 | 0.463 | 0.467 |
        | Go2 | 0.771 | 1.48 | 1.64 | 5.54 | - | - | 0.539 | 0.696 |
        | G1 | 1.88 | 3.69 | 2.99 | 12.7 | - | - | 0.801 | 1.45 |
        | Talos | 6.19 | 11 | 9.78 | 28.2 | - | - | 1.89 | 8.52 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 7.85 | 1.46 | 1.25 | 17.3 | 2.63 | 2.16 | 35.4 | 458 | 241 | 250 | 7,840 | 3,532 | 4,078 |
    | Go2 | 16 | 3.34 | 3.11 | 33.9 | 5.84 | 5.15 | 64.3 | 2,055 | 1,141 | 1,283 | - | - | - |
    | G1 | 34.9 | 13.6 | 7.94 | 70.4 | 14.9 | 14.3 | 129 | 6,897 | 3,989 | 4,403 | - | - | - |
    | Talos | 106 | 36 | 36.4 | 172 | 43.1 | 42.5 | 336 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.999 | 1.85 | 3.91 | 17.3 | 1,086 | 1,087 | 1.37 | 3.4 |
    | Go2 | 1.82 | 3.59 | 23 | 80.2 | - | - | 2.34 | 7.4 |
    | G1 | 4.37 | 8.24 | 62.2 | 180 | - | - | 9.24 | 19.7 |
    | Talos | 12.8 | 22.3 | 153 | OOM | - | - | 26.3 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.94 | 3.48 | 8.06 | 25.8 | 1,088 | 1,087 | 2.38 | 5.04 |
        | Go2 | 4.77 | 10.8 | 45 | 117 | - | - | 6.62 | 13.6 |
        | G1 | 12.1 | 22.6 | 98.2 | 238 | - | - | 18.2 | 35 |
        | Talos | 34.5 | 64.2 | 230 | OOM | - | - | 47.8 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0108 | - | - | 0.00683 | - | - | 0.0253 | 0.118 | - | - | 587 | - | - | 0.191 | 0.476 | 0.225 | 0.552 | 1,056 | 1,072 | 0.313 | 0.306 |
        | 16 | 0.0343 | 0.0157 | 0.0154 | 0.0702 | 0.0247 | 0.0335 | 0.157 | 0.848 | 0.336 | 0.323 | 615 | 641 | 657 | 0.253 | 0.524 | 0.273 | 0.472 | 1,064 | 1,074 | 0.318 | 0.305 |
        | 64 | 0.126 | 0.0335 | 0.0378 | 0.274 | 0.0474 | 0.0412 | 0.575 | 3.34 | 0.849 | 0.794 | 681 | 1,074 | 933 | 0.337 | 0.611 | 0.296 | 0.922 | 1,074 | 1,077 | 0.33 | 0.307 |
        | 128 | 0.247 | 0.0584 | 0.0563 | 0.54 | 0.0897 | 0.0757 | 1.12 | 6.72 | 1.54 | 1.48 | 760 | 1,760 | 1,039 | 0.34 | 0.617 | 0.33 | 1.21 | 1,075 | 1,079 | 0.327 | 0.36 |
        | 200 | 0.391 | 0.0839 | 0.0828 | 0.85 | 0.147 | 0.134 | 1.74 | 11 | 2.95 | 2.83 | 855 | 1,686 | 1,116 | 0.348 | 0.632 | 0.379 | 1.57 | 1,077 | 1,083 | 0.328 | 0.358 |
        | 512 | 0.99 | 0.2 | 0.175 | 2.17 | 0.347 | 0.289 | 4.45 | 38 | 13 | 12.4 | 1,325 | 1,109 | 1,471 | 0.354 | 0.663 | 0.628 | 3 | 1,080 | 1,084 | 0.33 | 0.639 |
        | 1,024 | 1.94 | 0.373 | 0.331 | 4.31 | 0.662 | 0.564 | 8.89 | 92.9 | 40.2 | 42.7 | 2,139 | 1,393 | 1,848 | 0.385 | 0.829 | 1.3 | 5.05 | 1,081 | 1,086 | 0.446 | 0.976 |
        | 2,000 | 3.78 | 0.714 | 0.612 | 8.46 | 1.28 | 1.07 | 17.2 | 204 | 102 | 106 | 3,812 | 2,014 | 2,589 | 0.594 | 1.11 | 2.33 | 9.06 | 1,086 | 1,091 | 0.733 | 1.7 |
        | 4,096 | 7.85 | 1.46 | 1.25 | 17.3 | 2.63 | 2.16 | 35.4 | 458 | 241 | 250 | 7,840 | 3,532 | 4,078 | 0.999 | 1.85 | 3.91 | 17.3 | 1,086 | 1,087 | 1.37 | 3.4 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0181 | - | - | 0.011 | - | - | 0.0327 | 0.277 | - | - | 1,450 | - | - | 0.381 | 0.929 | 0.331 | 0.765 | 0.298 | 0.299 |
        | 16 | 0.0664 | 0.0276 | 0.0279 | 0.131 | 0.0447 | 0.0535 | 0.26 | 4.02 | 1.4 | 1.4 | 1,590 | 1,688 | 2,191 | 0.507 | 1.01 | 0.399 | 1.12 | 0.304 | 0.301 |
        | 64 | 0.254 | 0.0663 | 0.0693 | 0.516 | 0.0946 | 0.091 | 0.985 | 19.8 | 8.92 | 9.18 | 1,846 | 1,943 | 2,554 | 0.622 | 1.24 | 0.579 | 2.03 | 0.304 | 0.302 |
        | 128 | 0.502 | 0.116 | 0.111 | 1.02 | 0.178 | 0.161 | 1.95 | 43.3 | 22.4 | 22.6 | 2,205 | 2,306 | 3,089 | 0.632 | 1.23 | 0.803 | 3.78 | 0.314 | 0.353 |
        | 200 | 0.779 | 0.169 | 0.169 | 1.59 | 0.288 | 0.276 | 3.03 | 72.9 | 39.8 | 42.8 | 2,674 | 2,514 | 3,384 | 0.7 | 1.34 | 1.36 | 4.79 | 0.333 | 0.509 |
        | 512 | 1.98 | 0.393 | 0.369 | 4.11 | 0.67 | 0.598 | 7.65 | 219 | 130 | 142 | 4,760 | 3,456 | 4,596 | 0.68 | 1.38 | 3.03 | 11.2 | 0.405 | 1.05 |
        | 1,024 | 3.95 | 0.813 | 0.75 | 8.22 | 1.33 | 1.17 | 15.5 | 483 | 268 | 303 | 8,371 | 4,735 | 6,156 | 0.79 | 1.6 | 5.99 | 21 | 0.684 | 1.99 |
        | 2,000 | 7.88 | 1.64 | 1.57 | 16.1 | 2.63 | 2.32 | 31 | 955 | 537 | 619 | - | 7,735 | - | 1.11 | 2.17 | 11.6 | 40 | 1.2 | 3.81 |
        | 4,096 | 16 | 3.34 | 3.11 | 33.9 | 5.84 | 5.15 | 64.3 | 2,055 | 1,141 | 1,283 | - | - | - | 1.82 | 3.59 | 23 | 80.2 | 2.34 | 7.4 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0348 | - | - | 0.0187 | - | - | 0.0491 | 0.779 | - | - | 3,195 | - | - | 0.861 | 2.04 | 0.49 | 1.24 | 0.336 | 0.472 |
        | 16 | 0.139 | 0.0564 | 0.0552 | 0.254 | 0.0805 | 0.0921 | 0.495 | 16.9 | 7.69 | 7.81 | 3,501 | 3,730 | 4,857 | 1.15 | 2.4 | 0.949 | 2.05 | 0.33 | 0.49 |
        | 64 | 0.546 | 0.128 | 0.128 | 1 | 0.181 | 0.166 | 1.9 | 78 | 52.7 | 45.3 | 4,136 | 4,369 | 5,724 | 1.52 | 3 | 1.44 | 4.01 | 0.332 | 0.532 |
        | 128 | 1.1 | 0.23 | 0.226 | 2.03 | 0.342 | 0.311 | 3.78 | 173 | 110 | 128 | 5,073 | 5,263 | - | 1.57 | 3.07 | 2.46 | 7.2 | 0.383 | 0.749 |
        | 200 | 1.71 | 0.363 | 0.363 | 3.12 | 0.561 | 0.547 | 5.88 | 286 | 174 | 214 | - | - | - | 1.78 | 3.3 | 3.23 | 10.4 | 0.635 | 1.35 |
        | 512 | 4.37 | 0.91 | 0.936 | 8.11 | 1.37 | 1.25 | 15.5 | 810 | 469 | 543 | - | - | - | 1.75 | 3.48 | 7.95 | 24.8 | 1.22 | 2.61 |
        | 1,024 | 9.06 | 2.06 | 2.31 | 16.5 | 2.87 | 2.65 | 31.8 | 1,673 | 957 | 1,115 | - | - | - | 2.03 | 4.37 | 16.3 | 45.3 | 2.48 | 5.09 |
        | 2,000 | 17 | 3.77 | 3.81 | 35.8 | 8.76 | 8.62 | 62.5 | 3,260 | 1,909 | 2,151 | - | - | - | 3 | 5.53 | 31.2 | 91.1 | 4.69 | 9.49 |
        | 4,096 | 34.9 | 13.6 | 7.94 | 70.4 | 14.9 | 14.3 | 129 | 6,897 | 3,989 | 4,403 | - | - | - | 4.37 | 8.24 | 62.2 | 180 | 9.24 | 19.7 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0836 | - | - | 0.0399 | - | - | 0.0978 | 4.7 | - | - | 8,598 | - | - | 2.72 | 5.77 | 1.06 | 2.05 | 0.421 | 0.957 |
        | 16 | 0.359 | 0.128 | 0.134 | 0.595 | 0.187 | 0.2 | 1.25 | 84 | 61.8 | 50.9 | - | 10,098 | 13,130 | 4.06 | 7.96 | 1.5 | 4.6 | 0.487 | 0.969 |
        | 64 | 1.44 | 0.304 | 0.357 | 2.37 | 0.418 | 0.395 | 4.87 | 400 | 263 | 313 | - | - | - | 5.19 | 9.26 | 3.15 | 11 | 0.626 | 3.57 |
        | 128 | 2.83 | 0.66 | 1.07 | 4.75 | 0.896 | 0.805 | 9.75 | 843 | 512 | 683 | - | - | - | 5.38 | 9.63 | 5.22 | 20.3 | 0.987 | 7.09 |
        | 200 | 4.46 | 1.03 | 1.86 | 7.41 | 1.41 | 1.39 | 15.8 | 1,320 | 810 | 1,009 | - | - | - | 5.88 | 10.2 | 7.62 | 30.6 | 1.54 | 17.2 |
        | 512 | 11.5 | 2.83 | 2.76 | 19.9 | 3.96 | 3.8 | 41.7 | 3,616 | 2,137 | 2,472 | - | - | - | 6.62 | 12.3 | 18.9 | 81.1 | 3.47 | 34.5 |
        | 1,024 | 22.6 | 5.63 | 5.5 | 43.9 | 12.2 | 11.8 | 83.5 | 7,780 | 4,322 | 4,843 | - | - | - | 7.56 | 14.7 | 39.6 | 158 | 6.71 | 90.3 |
        | 2,000 | 52.5 | 17.3 | 18.1 | 84.9 | 20.9 | 21.6 | 164 | - | - | - | - | - | - | 9.8 | 17.1 | 75 | 308 | 12.8 | OOM |
        | 4,096 | 106 | 36 | 36.4 | 172 | 43.1 | 42.5 | 336 | - | - | - | - | - | - | 12.8 | 22.3 | 153 | OOM | 26.3 | - |

<!-- bench:end problem-trajopt_fd -->

## Trajectory optimization on inverse dynamics (`trajopt_id`)

<!-- bench:begin problem-trajopt_id -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | Pinocchio | frax | Bard |
    |---|---:|---:|---:|---:|---:|
    | Panda | 0.0104 | 0.00729 | 0.0228 | 0.102 | 292 |
    | Go2 | 0.0165 | 0.00983 | 0.0269 | 0.232 | 670 |
    | G1 | 0.0285 | 0.0152 | 0.0363 | 0.618 | 1,317 |
    | Talos | 0.0589 | 0.027 | 0.0533 | 4.05 | 3,142 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.157 | 0.367 | 0.189 | 0.348 | 492 | 498 | 0.299 | 0.277 |
    | Go2 | 0.224 | 0.584 | 0.283 | 0.815 | - | - | 0.286 | 0.28 |
    | G1 | 0.405 | 1.07 | 0.687 | 1.01 | - | - | 0.295 | 0.3 |
    | Talos | 0.81 | 2.12 | 1.34 | 1.92 | - | - | 0.279 | 0.58 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.196 | 0.405 | 0.942 | 1.11 | 492 | 499 | 0.402 | 0.374 |
        | Go2 | 0.264 | 0.624 | 1.07 | 1.39 | - | - | 0.386 | 0.382 |
        | G1 | 0.445 | 1.12 | 1.31 | 1.59 | - | - | 0.393 | 0.403 |
        | Talos | 0.856 | 2.18 | 1.78 | 2.09 | - | - | 0.386 | 0.698 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.197 | 0.0524 | 0.051 | 0.475 | 0.0796 | 0.0721 | 0.891 | 5.1 | 1.17 | 1.11 | 355 | 374 | 493 |
    | Go2 | 0.377 | 0.0981 | 0.0877 | 0.793 | 0.147 | 0.133 | 1.31 | 32.8 | 18.1 | 18.2 | 949 | 970 | 1,306 |
    | G1 | 0.767 | 0.198 | 0.191 | 1.47 | 0.277 | 0.251 | 2.17 | 140 | 89.7 | 112 | 1,981 | 1,986 | 2,684 |
    | Talos | 1.79 | 0.482 | 0.596 | 2.93 | 0.579 | 0.543 | 4.15 | 697 | 459 | 639 | 5,167 | 4,966 | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.242 | 0.455 | 0.265 | 1.18 | 495 | 498 | 0.299 | 0.295 |
    | Go2 | 0.371 | 0.739 | 0.875 | 2.86 | - | - | 0.286 | 0.28 |
    | G1 | 0.69 | 1.42 | 1.68 | 5.45 | - | - | 0.291 | 0.485 |
    | Talos | 1.45 | 3.01 | 4.1 | 13.9 | - | - | 0.722 | 4.14 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 0.312 | 0.557 | 1.08 | 1.64 | 496 | 499 | 0.444 | 0.54 |
        | Go2 | 0.53 | 1.01 | 1.5 | 5.32 | - | - | 0.506 | 0.625 |
        | G1 | 1.03 | 2.06 | 2.59 | 10.8 | - | - | 0.69 | 1.22 |
        | Talos | 2.31 | 4.41 | 8.83 | 21.7 | - | - | 1.66 | 5.63 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 6.1 | 1.26 | 1.01 | 15.1 | 2.25 | 1.9 | 28 | 347 | 202 | 205 | 2,949 | 1,640 | 1,931 |
    | Go2 | 13.2 | 3.39 | 3.31 | 26.6 | 4.72 | 4.09 | 43.3 | 1,614 | 982 | 1,129 | - | 7,300 | 8,464 |
    | G1 | 25.1 | 12.5 | 6.27 | 53.3 | 12.9 | 12.4 | 77.1 | 5,570 | 3,491 | 4,145 | - | - | - |
    | Talos | 72.6 | 32.2 | 33.6 | 115 | 36.2 | 35.3 | 157 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 0.678 | 1.49 | 2.91 | 14 | 500 | 502 | 0.808 | 2.44 |
    | Go2 | 1.15 | 2.49 | 16.3 | 58.1 | - | - | 1.35 | 4.28 |
    | G1 | 2.24 | 4.82 | 41.6 | 137 | - | - | 4.47 | 18.7 |
    | Talos | 4.66 | 10 | 113 | 420 | - | - | 19.8 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 1.63 | 3.13 | 6.44 | 22.6 | 501 | 504 | 1.78 | 4.23 |
        | Go2 | 4.12 | 8.14 | 29.5 | 75.7 | - | - | 5.7 | 11 |
        | G1 | 10.5 | 19.9 | 83 | 197 | - | - | 12.5 | 32.1 |
        | Talos | 26.4 | 52.2 | 192 | 498 | - | - | 42.4 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0104 | - | - | 0.00729 | - | - | 0.0228 | 0.102 | - | - | 292 | - | - | 0.157 | 0.367 | 0.189 | 0.348 | 492 | 498 | 0.299 | 0.277 |
        | 16 | 0.0287 | 0.0144 | 0.0152 | 0.0624 | 0.0224 | 0.0358 | 0.128 | 0.631 | 0.28 | 0.273 | 302 | 315 | 330 | 0.199 | 0.393 | 0.215 | 0.521 | 491 | 496 | 0.301 | 0.277 |
        | 64 | 0.101 | 0.0299 | 0.0279 | 0.238 | 0.0428 | 0.0394 | 0.454 | 2.57 | 0.679 | 0.623 | 326 | 348 | 455 | 0.238 | 0.452 | 0.241 | 0.875 | 495 | 498 | 0.3 | 0.285 |
        | 128 | 0.197 | 0.0524 | 0.051 | 0.475 | 0.0796 | 0.0721 | 0.891 | 5.1 | 1.17 | 1.11 | 355 | 374 | 493 | 0.242 | 0.455 | 0.265 | 1.18 | 495 | 498 | 0.299 | 0.295 |
        | 200 | 0.306 | 0.08 | 0.0675 | 0.738 | 0.128 | 0.126 | 1.39 | 8.22 | 2.09 | 1.81 | 388 | 401 | 530 | 0.245 | 0.461 | 0.295 | 1.47 | 496 | 500 | 0.299 | 0.286 |
        | 512 | 0.789 | 0.188 | 0.142 | 1.88 | 0.296 | 0.257 | 3.53 | 26.6 | 9.6 | 8.82 | 551 | 510 | 691 | 0.244 | 0.482 | 0.669 | 2.57 | 498 | 501 | 0.299 | 0.404 |
        | 1,024 | 1.53 | 0.339 | 0.281 | 3.78 | 0.568 | 0.489 | 7.03 | 66.3 | 32 | 33.8 | 842 | 635 | 851 | 0.279 | 0.619 | 0.999 | 4.19 | 498 | 502 | 0.302 | 0.778 |
        | 2,000 | 2.99 | 0.638 | 0.5 | 7.36 | 1.09 | 0.934 | 13.6 | 148 | 80.3 | 86.5 | 1,479 | 918 | 1,174 | 0.406 | 0.864 | 1.71 | 7.4 | 499 | 503 | 0.466 | 1.26 |
        | 4,096 | 6.1 | 1.26 | 1.01 | 15.1 | 2.25 | 1.9 | 28 | 347 | 202 | 205 | 2,949 | 1,640 | 1,931 | 0.678 | 1.49 | 2.91 | 14 | 500 | 502 | 0.808 | 2.44 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0165 | - | - | 0.00983 | - | - | 0.0269 | 0.232 | - | - | 670 | - | - | 0.224 | 0.584 | 0.283 | 0.815 | 0.286 | 0.28 |
        | 16 | 0.0529 | 0.0242 | 0.0242 | 0.102 | 0.0365 | 0.0555 | 0.178 | 3.15 | 1.22 | 1.36 | 719 | 766 | 996 | 0.307 | 0.63 | 0.341 | 1.03 | 0.284 | 0.281 |
        | 64 | 0.197 | 0.0555 | 0.052 | 0.396 | 0.0758 | 0.0709 | 0.657 | 14.8 | 7.23 | 7.42 | 814 | 849 | 1,113 | 0.365 | 0.728 | 0.732 | 1.82 | 0.285 | 0.275 |
        | 128 | 0.377 | 0.0981 | 0.0877 | 0.793 | 0.147 | 0.133 | 1.31 | 32.8 | 18.1 | 18.2 | 949 | 970 | 1,306 | 0.371 | 0.739 | 0.875 | 2.86 | 0.286 | 0.28 |
        | 200 | 0.581 | 0.141 | 0.14 | 1.23 | 0.234 | 0.224 | 2.01 | 55.4 | 32.8 | 34.6 | 1,116 | 1,078 | 1,477 | 0.382 | 0.757 | 1.08 | 3.61 | 0.285 | 0.303 |
        | 512 | 1.49 | 0.329 | 0.314 | 3.15 | 0.536 | 0.473 | 5.1 | 166 | 111 | 123 | 1,891 | 1,486 | 1,990 | 0.396 | 0.835 | 2.17 | 8.39 | 0.297 | 0.63 |
        | 1,024 | 2.95 | 0.632 | 0.603 | 6.32 | 1.07 | 0.936 | 10.4 | 371 | 231 | 269 | 3,227 | 2,141 | 2,878 | 0.469 | 1.02 | 4.3 | 15.6 | 0.429 | 1.18 |
        | 2,000 | 5.94 | 1.42 | 1.33 | 12.5 | 2.16 | 1.88 | 21 | 746 | 468 | 544 | 5,996 | 3,594 | 4,440 | 0.648 | 1.48 | 8.33 | 29.5 | 0.705 | 2.17 |
        | 4,096 | 13.2 | 3.39 | 3.31 | 26.6 | 4.72 | 4.09 | 43.3 | 1,614 | 982 | 1,129 | - | 7,300 | 8,464 | 1.15 | 2.49 | 16.3 | 58.1 | 1.35 | 4.28 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0285 | - | - | 0.0152 | - | - | 0.0363 | 0.618 | - | - | 1,317 | - | - | 0.405 | 1.07 | 0.687 | 1.01 | 0.295 | 0.3 |
        | 16 | 0.102 | 0.0415 | 0.041 | 0.185 | 0.0645 | 0.0816 | 0.291 | 13.7 | 6.98 | 7.2 | 1,423 | 1,508 | 1,957 | 0.564 | 1.17 | 0.729 | 1.59 | 0.365 | 0.297 |
        | 64 | 0.387 | 0.0998 | 0.0967 | 0.73 | 0.146 | 0.134 | 1.1 | 62.6 | 40.6 | 38.3 | 1,650 | 1,714 | 2,244 | 0.683 | 1.37 | 1.2 | 3.08 | 0.292 | 0.328 |
        | 128 | 0.767 | 0.198 | 0.191 | 1.47 | 0.277 | 0.251 | 2.17 | 140 | 89.7 | 112 | 1,981 | 1,986 | 2,684 | 0.69 | 1.42 | 1.68 | 5.45 | 0.291 | 0.485 |
        | 200 | 1.19 | 0.29 | 0.302 | 2.28 | 0.443 | 0.406 | 3.38 | 229 | 150 | 191 | 2,386 | 2,210 | 3,033 | 0.724 | 1.47 | 2.19 | 7.74 | 0.401 | 0.78 |
        | 512 | 3.05 | 0.721 | 0.737 | 5.84 | 1.09 | 0.944 | 9.07 | 655 | 404 | 478 | 4,208 | 3,206 | 4,278 | 0.816 | 1.69 | 5.52 | 17.6 | 0.783 | 1.52 |
        | 1,024 | 6.28 | 1.67 | 1.82 | 12.1 | 2.34 | 2.13 | 18.9 | 1,360 | 854 | 1,007 | 7,436 | 4,742 | 6,150 | 1.01 | 2.14 | 11.5 | 35.5 | 1.44 | 4.11 |
        | 2,000 | 12.2 | 3.57 | 3.51 | 24.1 | 4.62 | 4.13 | 37.3 | 2,678 | 1,691 | 1,986 | - | 8,551 | - | 1.39 | 2.89 | 21 | 69.7 | 2.38 | 6.24 |
        | 4,096 | 25.1 | 12.5 | 6.27 | 53.3 | 12.9 | 12.4 | 77.1 | 5,570 | 3,491 | 4,145 | - | - | - | 2.24 | 4.82 | 41.6 | 137 | 4.47 | 18.7 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | Pinocchio | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 0.0589 | - | - | 0.027 | - | - | 0.0533 | 4.05 | - | - | 3,142 | - | - | 0.81 | 2.12 | 1.34 | 1.92 | 0.279 | 0.58 |
        | 16 | 0.23 | 0.0843 | 0.0942 | 0.367 | 0.126 | 0.147 | 0.54 | 68 | 52 | 45.2 | 3,419 | 3,610 | 4,679 | 1.15 | 2.4 | 1.52 | 3.33 | 0.3 | 0.603 |
        | 64 | 0.889 | 0.251 | 0.243 | 1.46 | 0.298 | 0.282 | 2.07 | 331 | 241 | 291 | 4,143 | 4,196 | 5,549 | 1.39 | 2.84 | 2.45 | 7.61 | 0.427 | 2.1 |
        | 128 | 1.79 | 0.482 | 0.596 | 2.93 | 0.579 | 0.543 | 4.15 | 697 | 459 | 639 | 5,167 | 4,966 | - | 1.45 | 3.01 | 4.1 | 13.9 | 0.722 | 4.14 |
        | 200 | 2.78 | 0.824 | 1.13 | 4.61 | 1 | 0.923 | 7.14 | 1,114 | 724 | 929 | - | 5,624 | - | 1.57 | 3.09 | 6.06 | 20.7 | 1.1 | 6.67 |
        | 512 | 8.03 | 3 | 3.32 | 12.6 | 2.91 | 2.73 | 19.4 | 3,027 | 1,935 | 2,334 | - | - | - | 1.79 | 3.47 | 14.5 | 55.2 | 2.62 | 16.4 |
        | 1,024 | 14.7 | 4.81 | 5.23 | 29.5 | 10 | 10 | 38.8 | 6,284 | 3,851 | 4,509 | - | - | - | 2.09 | 4.27 | 29.7 | 107 | 5.06 | 33 |
        | 2,000 | 36 | 15.4 | 16.5 | 56.9 | 17.6 | 18.3 | 75.2 | - | 99,158 | - | - | - | - | 2.82 | 5.93 | 56.7 | 208 | 9.72 | OOM |
        | 4,096 | 72.6 | 32.2 | 33.6 | 115 | 36.2 | 35.3 | 157 | - | - | - | - | - | - | 4.66 | 10 | 113 | 420 | 19.8 | - |

<!-- bench:end problem-trajopt_id -->

## Backpropagation through time (`bptt`)

<!-- bench:begin problem-bptt -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | frax |
    |---|---:|---:|---:|
    | Panda | 12.6 | 10.4 | 15.5 |
    | Go2 | 13.5 | 11 | 17.6 |
    | G1 | 17.9 | 13.6 | 35.2 |
    | Talos | 26.2 | 18.1 | 74.1 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 57.7 | 129 | 195 | 232 | 293 | 287 |
    | Go2 | 68.4 | 160 | 190 | 236 | 295 | 282 |
    | G1 | 111 | 293 | 369 | 362 | 295 | 457 |
    | Talos | 194 | 553 | 706 | 603 | 310 | 399 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 57.7 | 129 | 195 | 233 | 295 | 286 |
        | Go2 | 68.4 | 160 | 190 | 237 | 291 | 289 |
        | G1 | 111 | 293 | 369 | 362 | 314 | 407 |
        | Talos | 194 | 553 | 708 | 604 | 316 | 398 |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 116 | 37 | 38.1 | 239 | 49.6 | 50 | 930 | 172 | 159 |
    | Go2 | 139 | 42.5 | 48.8 | 287 | 55.2 | 60.6 | 1,209 | 226 | 213 |
    | G1 | 269 | 66.7 | 72.9 | 581 | 101 | 97.1 | 2,983 | 530 | 497 |
    | Talos | 542 | 116 | 120 | 1,093 | 181 | 167 | 7,920 | 1,799 | 1,868 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 58.9 | 134 | 136 | 256 | 301 | 295 |
    | Go2 | 70.4 | 164 | 168 | 295 | 299 | 293 |
    | G1 | 122 | 310 | 260 | 554 | 310 | 381 |
    | Talos | 218 | 591 | 743 | 1,020 | 400 | 633 |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 59 | 134 | 137 | 257 | 301 | 291 |
        | Go2 | 70.5 | 165 | 169 | 296 | 294 | 293 |
        | G1 | 122 | 310 | 261 | 555 | 324 | 374 |
        | Talos | 218 | 591 | 744 | 1,021 | 400 | 659 |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 3,428 | 820 | 706 | 7,333 | 1,245 | 1,038 |
    | Go2 | 4,336 | 993 | 842 | 9,228 | 1,530 | 1,287 |
    | G1 | 8,523 | 1,889 | 1,680 | - | 3,293 | 2,691 |
    | Talos | - | 3,800 | 3,565 | - | 6,256 | 5,178 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|
    | Panda | 126 | 349 | 656 | 2,501 | 734 | 1,767 |
    | Go2 | 191 | 437 | 851 | 3,118 | 491 | 1,328 |
    | G1 | 398 | 883 | 1,946 | OOM | 1,904 | 7,003 |
    | Talos | 914 | 1,608 | OOM | - | 7,129 | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|
        | Panda | 128 | 351 | 661 | 2,511 | 696 | 1,781 |
        | Go2 | 192 | 441 | 854 | 3,131 | 467 | 1,313 |
        | G1 | 401 | 890 | 1,955 | OOM | 1,880 | 7,241 |
        | Talos | 921 | 1,621 | OOM | - | 7,120 | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 12.6 | - | - | 10.4 | - | - | 15.5 | - | - | 57.7 | 129 | 195 | 232 | 293 | 287 |
        | 16 | 23.6 | 15.4 | 16.1 | 38.4 | 19.2 | 26.5 | 107 | 27.4 | 33.6 | 57.8 | 131 | 195 | 197 | 300 | 298 |
        | 64 | 63 | 24.9 | 27 | 124 | 29.2 | 31.4 | 461 | 86.3 | 83.6 | 58.6 | 132 | 209 | 194 | 299 | 295 |
        | 128 | 116 | 37 | 38.1 | 239 | 49.6 | 50 | 930 | 172 | 159 | 58.9 | 134 | 136 | 256 | 301 | 295 |
        | 200 | 177 | 50.1 | 56.5 | 367 | 73 | 73.3 | 1,479 | 277 | 264 | 59.7 | 136 | 243 | 269 | 301 | 293 |
        | 512 | 431 | 115 | 104 | 919 | 161 | 146 | 3,924 | 769 | 707 | 59.9 | 141 | 280 | 469 | 303 | 369 |
        | 1,024 | 860 | 219 | 188 | 1,836 | 320 | 271 | 8,172 | 1,979 | 2,009 | 65.1 | 151 | 321 | 729 | 351 | 542 |
        | 2,000 | 1,676 | 433 | 342 | 3,593 | 620 | 504 | - | 6,100 | 6,216 | 77.4 | 238 | 421 | 1,289 | 444 | 892 |
        | 4,096 | 3,428 | 820 | 706 | 7,333 | 1,245 | 1,038 | - | - | - | 126 | 349 | 656 | 2,501 | 734 | 1,767 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 13.5 | - | - | 11 | - | - | 17.6 | - | - | 68.4 | 160 | 190 | 236 | 295 | 282 |
        | 16 | 26.8 | 16.9 | 17.1 | 44.6 | 21 | 29.4 | 135 | 34.6 | 36.5 | 68.6 | 162 | 139 | 168 | 308 | 289 |
        | 64 | 75.2 | 28 | 28.9 | 150 | 32.7 | 38.1 | 585 | 111 | 108 | 70.1 | 163 | 136 | 253 | 297 | 291 |
        | 128 | 139 | 42.5 | 48.8 | 287 | 55.2 | 60.6 | 1,209 | 226 | 213 | 70.4 | 164 | 168 | 295 | 299 | 293 |
        | 200 | 214 | 60.1 | 64.5 | 448 | 85.5 | 88.5 | 1,888 | 362 | 356 | 70.9 | 166 | 160 | 347 | 285 | 294 |
        | 512 | 522 | 137 | 123 | 1,139 | 196 | 176 | 5,096 | 1,025 | 993 | 71.4 | 177 | 310 | 573 | 294 | 334 |
        | 1,024 | 1,062 | 281 | 225 | 2,254 | 384 | 330 | - | 3,098 | 3,094 | 83.4 | 218 | 359 | 887 | 300 | 417 |
        | 2,000 | 2,075 | 510 | 421 | 4,517 | 761 | 638 | - | 9,309 | 9,399 | 125 | 297 | 494 | 1,577 | 346 | 645 |
        | 4,096 | 4,336 | 993 | 842 | 9,228 | 1,530 | 1,287 | - | - | - | 191 | 437 | 851 | 3,118 | 491 | 1,328 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 17.9 | - | - | 13.6 | - | - | 35.2 | - | - | 111 | 293 | 369 | 362 | 295 | 457 |
        | 16 | 44.2 | 22.4 | 22.4 | 81.3 | 32 | 43.4 | 348 | 73 | 74.9 | 117 | 303 | 213 | 385 | 306 | 319 |
        | 64 | 140 | 39.8 | 47.1 | 292 | 56.9 | 58.1 | 1,466 | 266 | 248 | 119 | 306 | 221 | 445 | 343 | 319 |
        | 128 | 269 | 66.7 | 72.9 | 581 | 101 | 97.1 | 2,983 | 530 | 497 | 122 | 310 | 260 | 554 | 310 | 381 |
        | 200 | 417 | 98.6 | 108 | 904 | 162 | 151 | 4,722 | 874 | 863 | 125 | 321 | 442 | 649 | 382 | 439 |
        | 512 | 1,065 | 235 | 224 | 2,264 | 378 | 324 | 13,299 | 3,421 | 3,332 | 144 | 410 | 535 | 1,173 | 395 | 938 |
        | 1,024 | 2,130 | 474 | 423 | 4,631 | 784 | 634 | - | 9,889 | 10,056 | 207 | 531 | 665 | 2,109 | 555 | 1,803 |
        | 2,000 | 4,184 | 912 | 826 | 9,007 | 1,500 | 1,228 | - | - | - | 274 | 621 | 1,046 | 4,073 | 956 | 3,284 |
        | 4,096 | 8,523 | 1,889 | 1,680 | - | 3,293 | 2,691 | - | - | - | 398 | 883 | 1,946 | OOM | 1,904 | 7,003 |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 26.2 | - | - | 18.1 | - | - | 74.1 | - | - | 194 | 553 | 706 | 603 | 310 | 399 |
        | 16 | 76.5 | 32 | 34.5 | 146 | 51.2 | 61.4 | 883 | 175 | 170 | 207 | 560 | 581 | 652 | 314 | 417 |
        | 64 | 270 | 66.9 | 72.1 | 545 | 97.1 | 95.8 | 3,754 | 667 | 642 | 213 | 568 | 679 | 797 | 335 | 428 |
        | 128 | 542 | 116 | 120 | 1,093 | 181 | 167 | 7,920 | 1,799 | 1,868 | 218 | 591 | 743 | 1,020 | 400 | 633 |
        | 200 | 840 | 183 | 198 | 1,708 | 306 | 275 | - | 3,214 | 3,381 | 224 | 600 | 768 | 1,254 | 474 | 926 |
        | 512 | 2,128 | 437 | 417 | 4,401 | 742 | 614 | - | 11,517 | 11,653 | 252 | 919 | 1,033 | 2,543 | 967 | 2,352 |
        | 1,024 | 4,340 | 895 | 840 | 8,747 | 1,477 | 1,230 | - | - | - | 450 | 1,004 | 1,447 | 4,880 | 1,874 | 4,672 |
        | 2,000 | 8,594 | 1,736 | 1,626 | - | 3,090 | 2,544 | - | - | - | 585 | 1,137 | 2,411 | OOM | 3,453 | - |
        | 4,096 | - | 3,800 | 3,565 | - | 6,256 | 5,178 | - | - | - | 914 | 1,608 | OOM | - | 7,129 | - |

<!-- bench:end problem-bptt -->

## Differentiable IK (`ik`)

<!-- bench:begin problem-ik -->
=== "1 robot"

    CPU, double, ms per batch:

    | Model | SIMD | CPU | frax | Bard |
    |---|---:|---:|---:|---:|
    | Panda | 2.84 | 2.48 | 1.06 | 135 |
    | Go2 | 3.85 | 3.21 | 3.82 | 366 |
    | G1 | 4.03 | 3.34 | 12.3 | 579 |
    | Talos | 4.32 | 3.55 | 83.5 | 841 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 4.81 | 7.59 | 5.89 | 7.77 | 299 | 305 | 55.4 | 55.6 |
    | Go2 | 10.6 | 18.9 | 9.79 | 14.4 | 762 | 766 | 160 | 180 |
    | G1 | 12.4 | 22.7 | 17.2 | 25.5 | 1,168 | 1,184 | 177 | 176 |
    | Talos | 13.3 | 25 | 30.2 | 48.1 | 1,713 | 1,738 | - | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 4.83 | 7.61 | 7.19 | 7.98 | 368 | 368 | 57.3 | 55.8 |
        | Go2 | 10.6 | 19 | 11 | 16.5 | 964 | 981 | 161 | 161 |
        | G1 | 12.4 | 22.7 | 17.9 | 28.2 | 1,523 | 1,537 | 174 | 174 |
        | Talos | 13.2 | 25 | 29.1 | 47.9 | 2,320 | 2,317 | - | - |


=== "128 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 12.2 | 11.7 | 12.7 | 13 | 12.3 | 13.3 | 125 | 31.9 | 31.4 | 186 | 215 | 389 |
    | Go2 | 60.6 | 64.4 | 63.6 | 61 | 73.5 | 71.1 | 698 | 372 | 374 | 502 | 611 | 935 |
    | G1 | 72.9 | 75.8 | 76.4 | 73.5 | 84.2 | 82.9 | 2,695 | 1,714 | 1,729 | 791 | 974 | 1,454 |
    | Talos | 95.4 | 101 | 99.6 | 112 | 112 | 113 | - | 9,495 | 9,731 | 1,159 | 1,433 | 2,322 |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 5.42 | 8.11 | 6.59 | 11.6 | 325 | 326 | 57.5 | 55 |
    | Go2 | 14.1 | 24.7 | 13.7 | 34.1 | 796 | 800 | 164 | 237 |
    | G1 | 16.7 | 30 | 27.2 | 69.3 | 1,245 | 1,230 | 179 | 173 |
    | Talos | 19.2 | 35.3 | 58 | 176 | 1,858 | 1,815 | - | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 5.44 | 8.14 | 7.47 | 13.6 | 382 | 376 | 56.4 | 54.9 |
        | Go2 | 14.2 | 24.7 | 15.9 | 38.7 | 1,014 | 1,032 | 161 | 257 |
        | G1 | 16.8 | 30.1 | 29.8 | 74.2 | 1,508 | 1,562 | 183 | 174 |
        | Talos | 19.3 | 35.3 | 61.4 | 181 | 2,428 | 2,398 | - | - |


=== "4,096 robots"

    CPU, double, ms per batch:

    | Model | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 298 | 73.8 | 73.3 | 340 | 75.6 | 74.3 | 6,012 | 3,317 | 3,388 | 1,247 | 934 | 1,396 |
    | Go2 | 1,933 | 392 | 398 | 1,943 | 351 | 354 | - | - | - | 5,072 | 3,838 | 5,004 |
    | G1 | 2,404 | 528 | 530 | 2,400 | 454 | 456 | - | - | - | 8,314 | 6,661 | - |
    | Talos | 3,341 | 811 | 790 | 3,343 | 666 | 648 | - | - | - | - | - | - |

    GPU, compute (inputs and results on the device), ms per batch:

    | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | Panda | 23.3 | 50 | 41.1 | 175 | 324 | 352 | 56.2 | 79.5 |
    | Go2 | 100 | 236 | 150 | 578 | 811 | 963 | 250 | 673 |
    | G1 | 121 | 271 | OOM | - | 1,254 | 1,430 | OOM | - |
    | Talos | 158 | 363 | - | - | 1,824 | - | - | - |

    ??? note "GPU end-to-end (host inputs and outputs), ms per batch"

        | Model | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|
        | Panda | 23.4 | 50.3 | 46.6 | 181 | 389 | 400 | 56.9 | 79.3 |
        | Go2 | 101 | 237 | 157 | 586 | 1,026 | 1,180 | 254 | 700 |
        | G1 | 122 | 272 | OOM | - | 1,613 | 1,733 | OOM | - |
        | Talos | 160 | 364 | - | - | 2,432 | - | - | - |


=== "Batch sweep"

    ??? note "Panda, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 2.84 | - | - | 2.48 | - | - | 1.06 | - | - | 135 | - | - | 4.81 | 7.59 | 5.89 | 7.77 | 299 | 305 | 55.4 | 55.6 |
        | 16 | 4.25 | 4.41 | 4.45 | 4.03 | 4.27 | 5.12 | 13.2 | 4.13 | 3.09 | 151 | 154 | 160 | 4.97 | 7.09 | 5.68 | 7.07 | 312 | 314 | 56.5 | 54.8 |
        | 64 | 7.78 | 7.69 | 8.9 | 8.03 | 7.42 | 8.39 | 56.6 | 10.5 | 10.5 | 169 | 172 | 259 | 5.18 | 7.41 | 6.1 | 8.72 | 321 | 323 | 60.6 | 55.1 |
        | 128 | 12.2 | 11.7 | 12.7 | 13 | 12.3 | 13.3 | 125 | 31.9 | 31.4 | 186 | 215 | 389 | 5.42 | 8.11 | 6.59 | 11.6 | 325 | 326 | 57.5 | 55 |
        | 200 | 17.2 | 16.1 | 16.8 | 18.9 | 17.3 | 18.1 | 208 | 69.2 | 74.4 | 206 | 251 | 418 | 5.9 | 9.33 | 7.22 | 14.3 | 328 | 330 | 57.1 | 55.5 |
        | 512 | 38.8 | 35.4 | 37.1 | 43.1 | 40.6 | 39.8 | 626 | 267 | 263 | 289 | 320 | 520 | 7.26 | 12.1 | 9.93 | 27.8 | 330 | 332 | 57.4 | 55.4 |
        | 1,024 | 74.4 | 72.4 | 68.9 | 82.8 | 77.5 | 77.2 | 1,348 | 660 | 688 | 410 | 405 | 646 | 9.53 | 17.4 | 14 | 48.6 | 332 | 333 | 56.5 | 57.2 |
        | 2,000 | 143 | 79.1 | 76.7 | 159 | 88.5 | 87.7 | 2,729 | 1,431 | 1,478 | 668 | 609 | 992 | 13.8 | 27.2 | 23 | 87 | 331 | 326 | 56.9 | 60.8 |
        | 4,096 | 298 | 73.8 | 73.3 | 340 | 75.6 | 74.3 | 6,012 | 3,317 | 3,388 | 1,247 | 934 | 1,396 | 23.3 | 50 | 41.1 | 175 | 324 | 352 | 56.2 | 79.5 |

    ??? note "Go2, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 3.85 | - | - | 3.21 | - | - | 3.82 | - | - | 366 | - | - | 10.6 | 18.9 | 9.79 | 14.4 | 762 | 766 | 160 | 180 |
        | 16 | 11 | 11.4 | 11 | 10.5 | 11 | 12 | 63.5 | 20.9 | 18.1 | 394 | 406 | 550 | 11.6 | 19.4 | 10.5 | 18.5 | 775 | 782 | 164 | 168 |
        | 64 | 32 | 32.4 | 33.3 | 31.9 | 31.5 | 33.5 | 312 | 152 | 151 | 448 | 461 | 670 | 12.8 | 21.8 | 12 | 24.2 | 804 | 794 | 161 | 166 |
        | 128 | 60.6 | 64.4 | 63.6 | 61 | 73.5 | 71.1 | 698 | 372 | 374 | 502 | 611 | 935 | 14.1 | 24.7 | 13.7 | 34.1 | 796 | 800 | 164 | 237 |
        | 200 | 92.8 | 98.4 | 98.2 | 92.8 | 107 | 106 | 1,113 | 646 | 691 | 564 | 657 | 998 | 15.7 | 29 | 16.3 | 43.3 | 800 | 814 | 174 | 209 |
        | 512 | 232 | 88.7 | 88 | 256 | 89.2 | 88.9 | 2,994 | 1,873 | 1,888 | 845 | 876 | 1,324 | 22 | 43.2 | 25.6 | 86.5 | 805 | 830 | 171 | 217 |
        | 1,024 | 468 | 107 | 109 | 494 | 105 | 105 | 6,364 | 3,966 | 4,067 | 1,336 | 1,180 | 1,751 | 32.5 | 69.7 | 42.9 | 157 | 804 | 810 | 166 | 242 |
        | 2,000 | 925 | 185 | 202 | 945 | 169 | 186 | - | 8,277 | 8,421 | 2,489 | 2,169 | 3,006 | 53.5 | 121 | 75 | 293 | 812 | 819 | 182 | 340 |
        | 4,096 | 1,933 | 392 | 398 | 1,943 | 351 | 354 | - | - | - | 5,072 | 3,838 | 5,004 | 100 | 236 | 150 | 578 | 811 | 963 | 250 | 673 |

    ??? note "G1, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 | GRiD f32 | GRiD f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 4.03 | - | - | 3.34 | - | - | 12.3 | - | - | 579 | - | - | 12.4 | 22.7 | 17.2 | 25.5 | 1,168 | 1,184 | 177 | 176 |
        | 16 | 12.4 | 12.4 | 12.4 | 12.2 | 12.1 | 13.1 | 276 | 156 | 145 | 626 | 659 | 794 | 13.5 | 23.3 | 19.1 | 32.8 | 1,217 | 1,224 | 173 | 176 |
        | 64 | 38.2 | 40.1 | 40.6 | 38.5 | 38.7 | 38.4 | 1,275 | 851 | 807 | 703 | 758 | 1,053 | 15.2 | 26.4 | 22.7 | 47.6 | 1,238 | 1,259 | 178 | 178 |
        | 128 | 72.9 | 75.8 | 76.4 | 73.5 | 84.2 | 82.9 | 2,695 | 1,714 | 1,729 | 791 | 974 | 1,454 | 16.7 | 30 | 27.2 | 69.3 | 1,245 | 1,230 | 179 | 173 |
        | 200 | 112 | 132 | 118 | 128 | 128 | 129 | 4,276 | 2,765 | 2,924 | 889 | 1,058 | 1,624 | 18.6 | 34.5 | 33.3 | 92.4 | 1,226 | 1,267 | 179 | 177 |
        | 512 | 283 | 107 | 106 | 310 | 107 | 108 | 11,298 | 7,431 | 7,576 | 1,324 | 1,332 | 1,964 | 26.1 | 51.1 | 54.2 | 203 | 1,252 | 1,264 | 181 | 196 |
        | 1,024 | 592 | 138 | 137 | 601 | 125 | 125 | - | - | - | 2,176 | 1,961 | 2,718 | 38.7 | 81.1 | 90.7 | 389 | 1,253 | 1,266 | 193 | 245 |
        | 2,000 | 1,171 | 245 | 259 | 1,173 | 221 | 231 | - | - | - | 4,156 | 3,837 | 5,206 | 63.9 | 139 | 174 | OOM | 1,261 | 1,268 | 227 | OOM |
        | 4,096 | 2,404 | 528 | 530 | 2,400 | 454 | 456 | - | - | - | 8,314 | 6,661 | - | 121 | 271 | OOM | - | 1,254 | 1,430 | OOM | - |

    ??? note "Talos, ms per batch (compute)"

        | Robots | SIMD | SIMD 8T | SIMD 16T | CPU | CPU 8T | CPU 16T | frax | frax 8T | frax 16T | Bard | Bard 8T | Bard 16T | Articulus f32 | Articulus f64 | frax f32 | frax f64 | Bard f32 | Bard f64 |
        |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
        | 1 | 4.32 | - | - | 3.55 | - | - | 83.5 | - | - | 841 | - | - | 13.3 | 25 | 30.2 | 48.1 | 1,713 | 1,738 |
        | 16 | 15.1 | 14.9 | 15.1 | 15.4 | 14.9 | 16.2 | 1,506 | 961 | 991 | 912 | 987 | 1,171 | 14.8 | 25.7 | 34.5 | 66.4 | 1,759 | 1,785 |
        | 64 | 49.5 | 50.7 | 51.6 | 50.3 | 47.5 | 49.2 | 6,785 | 4,625 | 4,710 | 1,032 | 1,099 | 1,505 | 17 | 30.6 | 44.8 | 110 | 1,750 | 1,813 |
        | 128 | 95.4 | 101 | 99.6 | 112 | 112 | 113 | - | 9,495 | 9,731 | 1,159 | 1,433 | 2,322 | 19.2 | 35.3 | 58 | 176 | 1,858 | 1,815 |
        | 200 | 167 | 174 | 154 | 172 | 171 | 170 | - | - | - | 1,307 | 1,648 | 2,432 | 21.4 | 40.9 | 74 | 257 | 1,820 | 1,834 |
        | 512 | 383 | 146 | 149 | 410 | 144 | 147 | - | - | - | 2,029 | 2,151 | 3,279 | 31.5 | 64.4 | 142 | 608 | 1,861 | 1,819 |
        | 1,024 | 782 | 205 | 206 | 819 | 176 | 181 | - | - | - | 3,683 | 3,761 | 5,096 | 47.8 | 106 | 268 | OOM | 1,810 | 1,822 |
        | 2,000 | 1,570 | 373 | 375 | 1,592 | 306 | 317 | - | - | - | 6,531 | 6,326 | - | 81.1 | 187 | OOM | - | 1,818 | OOM |
        | 4,096 | 3,341 | 811 | 790 | 3,343 | 666 | 648 | - | - | - | - | - | - | 158 | 363 | - | - | 1,824 | - |

<!-- bench:end problem-ik -->
