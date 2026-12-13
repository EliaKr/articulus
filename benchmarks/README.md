# Benchmark layout

The benchmarks mirror the test layout: one executable per backend boundary, built from a small
runner (`main.cpp` / `main.cu`) and one source per *family*, with the same family names on both:

- `host/` builds `articulus_benchmarks`: the scalar CPU (one robot), SIMD (the batch on
  `--threads` workers; `SIMD-<N>T` with several) and, when configured with
  `ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`, Pinocchio rows.
- `cuda/` builds `articulus_cuda_benchmarks` (with `ARTICULUS_BUILD_CUDA=ON`): the CUDA rows, in
  double (`CUDA-f64`) and single (`CUDA-f32`) precision, plus `grid_single_op.cu` for single-op GRiD comparisons. It exits with 77 (skipped) when there
  is no device.
- `problems/` holds the whole-problem C++/CUDA harnesses (`host_problems.cpp`, `cuda_problems.cu`,
  `grid_problems.cu`) driven by `scripts/benchmarks/problem_benchmark.py`.
- `python/` holds the compiled Python overhead benchmark loop helper (`loops.cpp`).
- `support/` holds what both share: the option parser (`options.hpp`), the family runner
  (`runner.hpp`), the result rows, timing and checksums (`report.hpp`, `checksum.hpp`), the
  models and the model/pose/precision loops (`models.hpp`), the input states and JVP/VJP
  directions (`state.hpp`), the Pinocchio counterparts (`pinocchio.hpp`), and the simulation
  scenarios and contact solver (`simulation.hpp`, `contact.hpp`).

| Family | Host rows | CUDA rows |
| --- | --- | --- |
| `dynamics` | RNEA, ABA, CRBA on CPU, SIMD, Pinocchio | RNEA, ABA, CRBA |
| `derivatives` | RNEA-deriv, Minv, ABA-deriv on the same backends | the same |
| `jvp` | RNEA/ABA JVPs and the `M`/`Minv` matvecs against their dense baselines (`host/matvec.hpp`); Pinocchio dense baselines | the JVPs and matvecs |
| `vjp` | RNEA/ABA VJPs and the VJPs of the `M`/`Minv` matvecs against their dense or finite-difference baselines; Pinocchio dense baselines | the VJPs |
| `kinematics` | FK, frame poses, body/frame velocities and accelerations | the same |
| `jacobian` | Jacobian trees, body/frame Jacobians, their time derivatives, `-cached` queries | the same |
| `center_of_mass` | COM, COM state, COM Jacobian and its derivative | the same |
| `centroidal` | nonlinear effects, Coriolis matrix, centroidal momentum and map, their matrix-free products and derivatives | the same |
| `contacts` | RNEA and ABA with contact forces and their derivatives, the contact Jacobian, `Jc^T lambda`, the contact residual, and the constrained dynamics (both solvers, warm start, derivatives with either primal), impulses and their derivatives, and the Delassus matrix, at a point per quadruped foot, a wrench per humanoid sole and a point at an arm's tool | the same |
| `simulation` | semi-implicit Euler rollouts (three scenarios, URDF robots) | the same |

Run an executable directly:

```text
articulus_benchmarks --list                        # the families
articulus_benchmarks --family dynamics --model go2 # one family
articulus_benchmarks --filter Jac --model arm      # algorithms whose name contains "Jac"
articulus_benchmarks --output csv > rows.csv       # machine-readable rows
```

[Running the benchmarks](../docs/benchmarks/running.md) describes every option and row, and
the [benchmark report](../docs/benchmarks/index.md) the published results, which
`scripts/benchmarks/run_benchmarks.sh` and `scripts/benchmarks/make_tables.py` regenerate.

## Conventions

- Timing (`time_samples` in `support/report.hpp`): after `--warmup-ms` of untimed calls, a row
  takes `--samples` samples of as many calls as fill `--sample-ms` and reports the median, per
  call; `--dump-samples on` adds every sample to the CSV. `--robots` takes a list of batch sizes,
  run in turn; the single-robot CPU and Pinocchio rows run with the first only.
- A family runs every selected precision, model and pose (`for_each_precision`,
  `for_each_model_pose`) and reports rows through `report()`: `host_row` / `host_rows`
  (`compute` and `end-to-end`) on the host, `cuda_compute_row` / `cuda_rows` on the device.
  A row the `--filter` does not select is skipped untimed. `host_row_prepared` /
  `cuda_rows_prepared` run an untimed `prepare` before every call (the warm-started rows reset
  their initial guess there) and time each call alone.
- Every row's checksum is robot 0's whole output, `sum(x + x^2)`, read once after timing, and
  every robot's input depends only on its index. One algorithm therefore reports the same
  checksum on every backend, in every process and at every batch size; `make_tables.py`
  refuses to write the report when two of them disagree. A new row must keep that property
  (compare the same quantity, from the same inputs) or report `no_checksum`.
- The dense per-robot algorithms (`dynamics`, `derivatives`) use `host/rows.hpp`, which gives
  every algorithm the same CPU and SIMD rows from one scalar and one
  batched call.
- Every family is registered as a CTest smoke run (`ctest -L benchmark`, or
  `ctest -L benchmark_<family>`), one tiny model at one sample of one call, so a broken benchmark fails
  the test suite.

## Per-robot parameters

`--parameters per-robot` sends every SIMD and CUDA row through the per-robot read path with the
model's own values, so checksums do not change. `articulus_parameter_cost` and
`articulus_cuda_parameter_cost` report what uploads cost in memory and time, and
`scripts/benchmarks/parameter_overhead.py` compares a baseline build with both read paths.

`--joint-dynamics on` adds armature, damping and friction to every scalar joint, on the model, and with
`--parameters per-robot` also through the per-robot read path. The Pinocchio rows are skipped, because its
algorithms do not apply them.

## Python

`scripts/benchmarks/` also holds the Python benchmarks, which share `common.py` (asset paths,
options, timing, output checks and `RESULT` / CSV rows):

- `python_overhead.py` times the Python bindings and the PyTorch layer against the C++ rows of
  the same call.
- `cross_library.py` (with `adapters/` and `run_cross_library.sh`) times
  [frax](https://github.com/StanfordASL/frax), [Bard](https://github.com/YueWang996/bard-pytorch-dynamics)
  and [GRiD](https://github.com/A2R-Lab/GRiD), installed separately, on the published algorithm
  rows; `problem_benchmark.py` (with `problems/` and `run_problems.sh`) times whole problems on
  every library, Pinocchio included.
