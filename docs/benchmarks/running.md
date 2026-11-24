# Running the benchmarks

## The benchmark executables

Configure with `ARTICULUS_BUILD_BENCHMARKS=ON` to build two executables:
`articulus_benchmarks` (the host backends: one scalar robot, SIMD, and
Pinocchio when built with it) and, with CUDA, `articulus_cuda_benchmarks`. Both
run the same benchmark *families* and accept the same options:

```sh
cmake -S . -B build-bench \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_BENCHMARKS=ON
cmake --build build-bench
./build-bench/articulus_benchmarks --list
./build-bench/articulus_benchmarks --family dynamics --model arm --robots 1,32,4096
```

| Family | Rows |
|---|---|
| `dynamics` | RNEA, ABA, CRBA |
| `derivatives` | RNEA-deriv (dtau/dq, dtau/dv), Minv, ABA-deriv (da/dq, da/dv, da/dtau) |
| `jvp` | RNEA/ABA, `M`/`Minv` matvec, frame/COM Jacobian and integrate/difference/interpolate Jacobian-vector products, each against its dense baseline |
| `vjp` | the same as vector-Jacobian products, each against its baseline |
| `kinematics` | FK, frame poses, body/frame velocities and accelerations |
| `jacobian` | body/frame Jacobians (local `*-L`, world-aligned `*-W`), their time derivatives, the joint-column trees and the `-cached` queries |
| `center_of_mass` | COM, COM velocity/acceleration, COM Jacobian and its derivative |
| `centroidal` | nonlinear effects, gravity, Coriolis, energies, centroidal momentum/map/dynamics, their products and derivatives |
| `contacts` | the dynamics with contact forces, the contact Jacobian and residual, constrained ABA, impulse dynamics, Delassus |
| `simulation` | multi-step semi-implicit Euler rollouts (URDF robots only) |

Without `--family` every family runs; `--family dynamics,jvp` selects several,
`--filter TEXT` keeps only the algorithms whose name contains `TEXT`
(`--filter RNEA`) and `--rows NAME,...` only those with exactly these names
(`--rows RNEA,ABA`). `--backends cpu,simd,pinocchio` selects the host backends.
`--help` lists every option.

`--robots` takes one batch size or a list (`--robots 1,16,256,4096`): the
batched rows run once per batch size, the single-robot rows (CPU, Pinocchio)
once. Every cell is timed by `--samples N` samples (default 5) of about
`--sample-ms X` milliseconds each (default 2), after `--warmup-ms X` of warmup
(default 10); a sample repeats the call until it lasts `--sample-ms` (at least
one call), and the row reports the median sample. `--dump-samples on` adds
every sample to the CSV.

Unlike RNEA/ABA, CRBA's cost also depends on tree depth, not only on body
count; see the [CRBA section](algorithms.md#crba) of the benchmarks for the
measurements and what is still open.

### Rows and modes

Every row names a backend, the robots it ran, the algorithm and a mode:

* `CPU`: one robot on the scalar implementation;
* `Pinocchio`: one robot on Pinocchio, when built with
  `ARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`;
* `SIMD` (one worker thread) and `SIMD-<N>T` (`--threads N`): the batched host
  backend;
* `CPU-<N>T` and `Pinocchio-<N>T` (`--threads N`, dynamics and derivatives
  families): the scalar implementation or Pinocchio over the whole batch on `N`
  workers, one robot per call, each robot's result copied to a batch array;
* `CUDA-f64`, `CUDA-f32`: the device backend in double and single precision.

and the modes are

* `compute`: resident workspace and state, measuring algorithm execution;
* `end-to-end` (CUDA only): uploads, algorithm execution, and downloads;
* `rollout`: one simulation step, averaged over a rollout.

The host backends are timed `compute` only: their inputs and outputs already
live in host memory (SIMD runs on a non-owning `BatchView` over the benchmark
state). CUDA `compute` timings use CUDA events around already-resident kernels; `end-to-end`
timings use a host wall clock around upload, kernels and download. The values
are nanoseconds per batch and per robot, intended for relative comparisons on
one machine; report the CPU/GPU, compiler and build flags with any result.

Every row also prints a checksum of robot 0's whole output (the sum of
`x + x^2` over its entries), computed once after timing. Every robot's input
depends only on its index, so one algorithm reports the same checksum on every
backend, in every process and at every batch size, Pinocchio included;
`scripts/benchmarks/make_tables.py` checks that. Rows whose output cannot be
compared (CUDA's joint-column trees, which stay on the device) print none.

The kinematics family distinguishes `FrameVelAll`/`FrameAccAll`, which populate
every registered frame, from `FrameVelTarget`/`FrameAccTarget`, which compute
and retrieve only the selected frame. The target rows are the correct
comparison with Pinocchio's single-frame getters; all-frame rows measure full
frame-cache production. Frame-only `compute` rows assume the corresponding body
state is already in the workspace; their CUDA `end-to-end` rows include body
propagation and output retrieval. Every model gets the same fixed tool frame so
frame rows are comparable across assets.

### Models, states and precision

`--model NAME[,NAME...]|all` selects the models: `arm`, `a1`, `g1`, `g1-floating`, `go2`,
`go2-floating`, `panda`, `panda-mimic`, `talos`, `talos-floating`, `talos-mimic` (`chain` is
an alias of `arm`). The arm is a
small synthetic 7-DoF model; the others load the URDF assets in `assets/urdf/` and
need `ARTICULUS_BUILD_URDF=ON` (the default). `panda` and `talos` load the
mimic-less copies of the URDFs (written by `scripts/benchmarks/strip_mimic.py`) that
every library of the cross-library comparisons loads: the mimicked joints are
ordinary joints. The `-mimic` variants load the original URDFs with the mimic joints
enforced; Pinocchio then runs only RNEA, CRBA and the centroidal map, the algorithms
it supports mimic joints in. The `-floating` variants add an `SE(3)` root to the URDF
(seven configuration values `w,x,y,z,tx,ty,tz` and six tangent values
`angular[3],linear[3]`), and the Pinocchio rows then use a free-flyer; the
simulation family skips them, since its scenarios choose their own base.
`--pose nominal|random|all` selects the input states (see below; `nominal` is the
default, `all` runs both); `neutral`, and Go2's `standing` and `crouched`, remain
available by name. Fixed-joint components are
merged by default (`--merge-fixed on`), which matches Pinocchio's URDF loader;
`--merge-fixed off` benchmarks the original unmerged body topology.
`--parameters per-robot` runs the model's own inertias and gravity through the per-robot read path, so
the checksums stay the same (see [Per-robot parameters](parameters.md)).

`--joint-dynamics on` adds armature, damping and friction to every scalar joint, on
the model; with `--parameters per-robot` they also go through the per-robot read path.
Pinocchio's algorithms do not apply them, so its rows are skipped in that mode.

The `nominal` pose (the neutral configuration, or Go2's `standing` pose) gives every
robot that configuration and deterministic velocities, accelerations and torques;
`random` (with `--seed N`) gives every robot its own random valid configuration and
random velocities, accelerations and torques. `--precision
float|double|both` selects the scalar type; host rows of a float run carry the
same backend names, with `float` in the section header and CSV.

Host SIMD execution is serial by default for reproducible baseline timings.
`--threads N` (zero selects one per physical core) sets the SIMD batch
workers; any value other than 1 runs only the SIMD rows, named `SIMD-<N>T`:

```sh
./build-bench/articulus_benchmarks --family dynamics --model go2 --robots 256 --threads 0
./build-bench/articulus_benchmarks --family dynamics,derivatives --model go2 \
  --robots 256 --precision float --threads 16
```

CUDA launch parallelism is selected automatically by default; use
`--threads-per-block N` to set the CUDA block size explicitly
(`articulus_cuda_benchmarks` rejects `--threads`, which is the host worker
count):

```sh
cmake -S . -B build-bench-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_CUDA=ON \
  -DARTICULUS_BUILD_BENCHMARKS=ON
cmake --build build-bench-cuda
./build-bench-cuda/articulus_cuda_benchmarks --model go2 --pose standing \
  --robots 4096 --precision both
```

For the optional single-robot Pinocchio reference rows:

```sh
cmake -S . -B build-bench-go2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DARTICULUS_BUILD_BENCHMARKS=ON \
  -DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON \
  -DARTICULUS_DEPENDENCY_MODE=PREBUILT \
  -DARTICULUS_PREBUILT_PREFIX="$PWD/build-dependencies/prefix"
cmake --build build-bench-go2
./build-bench-go2/articulus_benchmarks --model all --pose all
```

Pinocchio is a single-robot reference implementation, not a SIMD or CUDA batch
backend, and it is never linked into the CUDA executable.

### Simulation rollouts

The `simulation` family runs a multi-step rollout for every supported URDF
asset on the CPU and SIMD backends (and CUDA, Pinocchio when available). Each
step performs the selected control computation, ABA and semi-implicit Euler
integration. `--simulation-steps N` sets the rollout length; rollouts are timed
with the same samples as every other row, the initial state is reset before
each rollout, and reset time is excluded. The reported time is the average cost per step.
`--simulation-scenario all` (the default) runs zero-velocity gravity
compensation for fixed bases (`fixed-gravity-comp`), conservative sinusoidal
joint-space PID tracking for fixed bases (`fixed-pid-sine`), and floating-base
gravity compensation with model-solved balanced contact forces
(`floating-gravity-comp`). The floating-base contact wrench is solved once, at
the rollout's initial configuration, and held fixed for the whole rollout (see
`benchmarks/support/simulation.hpp` for that
modeling limit and the dependency-free contact solver in
`benchmarks/support/contact.hpp` that computes it). A rollout's checksum is the
sum of the final acceleration, velocity and tau over every degree of freedom of
robot 0; the text output also prints an explicit match/mismatch line for the
CPU row against SIMD and Pinocchio.

### Machine-readable output and the published report

`--output csv` writes one row per line (`family, model, pose, precision,
scenario, backend, robots, algorithm, mode, ns_per_batch, ns_per_robot,
checksum`, plus `samples` with `--dump-samples on`). To reproduce the published
report rather than a single run, use the scripts in `scripts/benchmarks/`:
`run_benchmarks.sh` runs the published rows in fresh, pinned processes (the
single-robot rows in 10 processes, the SIMD sweeps in 5, CUDA in 2, by default),
`make_tables.py` checks the checksums across every backend and batch size and
turns the processes into the medians and tables of
the [benchmark pages](index.md), and `make_figures.py` draws their figures.
See [Reproducing the reported comparison](#reproducing-the-reported-comparison).

Each family is also a quick CTest smoke run (`ctest -L benchmark`), so a broken
benchmark fails the test suite.

## Running the benchmark executables directly

The optional benchmarks are two executables, `articulus_benchmarks` (host) and
`articulus_cuda_benchmarks`, that run the same benchmark families (`--list`
prints them; `--family` and `--filter` select; see
[`benchmarks/README.md`](https://github.com/upatras-lar/articulus/blob/master/benchmarks/README.md) for the layout). They support a
synthetic 7-DoF arm plus the A1, G1, Go2, Panda, and Talos URDFs through
`--model` (a list of model names, or `all`; `chain` remains accepted as an alias of
`arm`).
Pinocchio, when enabled with
`-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`, contributes only single-robot
scalar CPU reference rows for every selected model; it is not linked into the
CUDA executable. All URDF assets use a valid neutral configuration; Go2 also
has valid `standing` and `crouched` poses. `--pose nominal|random|all` selects the
states. Use `--merge-fixed on` for the standard
comparison against Pinocchio: both loaders collapse fixed joints into the
articulated model while retaining fixed-link frames. Use `--merge-fixed off`
only to study the unmerged Articulus topology. For floating-root benchmarks,
select the `-floating` model variants; the host Pinocchio rows then use a
free-flyer too.

`--robots 1,16,256,4096` runs the batched rows once per batch size (the single-robot rows
once); `--samples`, `--sample-ms` and `--warmup-ms` set the timing (5 samples of 2 ms after
10 ms of warmup by default) and `--backends cpu,simd,pinocchio` the host backends. Both
executables accept `--precision float|double|both`; the host one also takes `--threads N`
(`0` means automatic worker selection; any value but 1 runs only the SIMD rows, as
`SIMD-<N>T`) and the CUDA one `--threads-per-block N` for explicit launch geometry.
[The benchmark executables](#the-benchmark-executables) lists every option.

### Cross-library script

`scripts/benchmarks/cross_library.py` times frax, Bard and GRiD on the published algorithm
rows (see the capability table in [Methodology](methodology.md)), one library, device,
precision and thread count per process; `scripts/benchmarks/run_cross_library.sh` runs the
published set, each process pinned like the matching C++ set (CPU double on 1, 8 and 16
threads; CUDA in float and double):

```sh
scripts/benchmarks/run_cross_library.sh --python VENV/bin/python \
  --articulus build-prebuilt-pinocchio/python --out cross-results
```

or one process:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python taskset -c 0-7 python3 \
  scripts/benchmarks/cross_library.py --library frax --device cpu --precision double \
  --threads 8 --csv frax-cpu-8t.csv
```

Each library's code lives in `scripts/benchmarks/adapters/`. Every row's output is checked
against Articulus's before it is timed (the nominal pose; values on every model, derivatives
and products on the fixed-base ones). A mismatch stops the run in double; in float it is
logged as `status=mismatch`, the row is still timed and the job's line in `meta.txt` counts
them. The timing is the C++
rows': the first call (which compiles) untimed, then the median of `--samples` samples of
`--sample-ms`; a row slower than `--max-call-s` per call is timed once and its larger
batches skipped. The rows are written in the C++ CSV schema (backends `frax-CPU`,
`frax-CPU-8T`, `frax-CUDA-f32`, `Bard-...`, `GRiD-CUDA-...`; modes `compute` and, on the GPU,
`end-to-end`). The environment needs frax and JAX (with its CUDA plugin), Bard, and GRiD's
`grid-rbd` (registered once per model, precision and base; the first fp64 registration takes
minutes).

### Problem benchmark script

`scripts/benchmarks/problem_benchmark.py` times the whole problems (sim, sim_contacts, sim_dr,
trajopt_fd, trajopt_id, bptt, ik; `scripts/benchmarks/problems/spec.py` holds every constant)
on Panda, Go2, G1 and Talos, one library, device, precision and thread count per process.
`scripts/benchmarks/run_problems.sh` runs the published set, each process pinned like the
matching C++ set, and checks the outputs:

```sh
scripts/benchmarks/run_problems.sh --python VENV/bin/python \
  --articulus build-prebuilt-pinocchio/python --out problem-results
```

or one process at a time:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python taskset -c 0-7 python3 \
  scripts/benchmarks/problem_benchmark.py --library articulus --device cpu --threads 8 \
  --scheme loop --out problem-results
python3 scripts/benchmarks/problem_benchmark.py --check problem-results
```

`--library` is `articulus`, `pinocchio` (the `pin` wheel), `frax`, `bard` or `grid`;
`--device cpu|cuda`, `--precision float|double` (CPU runs are double), `--threads N` (CPU) and,
for Articulus on the CPU, `--scheme simd` (`articulus.batch`, backends `SIMD`, `SIMD-<N>T`) or
`--scheme loop` (the scalar algorithms looped over the robots on N threads, backends `CPU`,
`CPU-<N>T`, as the C++ loop rows). The loops come from `_articulus_loops`, a module of the
benchmarks only (`benchmarks/python/loops.cpp`, built next to the package with
`ARTICULUS_BUILD_BENCHMARKS=ON` and never installed). Pinocchio's bindings hold the GIL, and
its parallel API is forward dynamics only, so its threaded rows are the sim problem's (with
`abaInParallel`); its other problems loop over the robots on one thread, and it has no bptt or
ik (no autodiff in its Python API). CUDA cells are timed twice: `compute` (inputs resident on
the device, results left there) and `end-to-end` (host inputs to host outputs); CPU cells are
`compute`. Each cell is timed like `cross_library.py`'s rows: the first call (which compiles)
untimed, then the median of `--samples` samples of about `--sample-ms`; a call slower than
`--max-call-s` is timed once and ends that model's batch sweep, and so does a cell that runs
out of device memory (a mode `oom` row). A problem a library cannot run prints a `SKIP` line
with the reason.

Articulus's CPU problems are Python around the library's batch calls: the library computes the
dynamics, kinematics, Jacobians and their VJPs, and NumPy does the rest, batched over the
robots on one thread. For the simulations and BPTT that rest is a few vector operations per
step. For IK it is the damped least-squares linear algebra (the world-aligned Jacobians,
`J J^T`, two solves and the backward pass through them), which takes about 90% of the time
(G1, 512 robots: 350 ms, of which the Articulus calls take 30-40 ms). So the IK's
`SIMD-<N>T` and `CPU-<N>T` rows are no faster than one thread: they time NumPy. Written in C++
next to the library calls, for example one robot per thread as in the loop scheme, that
algebra would scale with the threads like the rest; that is not difficult with Articulus's
C++ API, but the published rows keep NumPy, since every other library's glue is its own
framework's too.

Every process writes `<library>-<device>-<precision>-<threads>t[-loop].csv` in the C++ CSV
schema (family `problems`, the problem as scenario and algorithm), and the outputs of the
batch sizes in `--save-robots` to `outputs/`; `--check DIR` compares every backend's outputs
with Articulus's double ones. Before importing its framework the script sets the thread count
for every library, and for frax its `XLA_FLAGS` (with several CPU threads the batch is split
over that many JAX host devices), no preallocation, a 95% memory cap and float32 matmuls on the
GPU (JAX's default there is TF32); for GRiD, `GRID_RBD_CXX_STD=c++20` and
`NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT`, without which GRiD's per-robot build fails against
a system PyTorch.

### Python overhead

`scripts/benchmarks/python_overhead.py` times every published C++ row of the six algorithms
(values, dense derivatives, JVPs, VJPs) from Python, on the C++ nominal states and at 1, 16,
128 and 1024 robots: through the scalar bindings (one robot, backend `Python-CPU`, compared
with the C++ `CPU` row), `articulus.batch` on one thread (`Python-SIMD`, against `SIMD`),
`articulus.cuda` on a `Batch` bound to resident CUDA tensors (`Python-CUDA-f32/f64`, against
the CUDA `compute` rows), and `articulus.torch` on CPU and CUDA tensors (`torch-CPU`,
`torch-CUDA-f32/f64`): the value rows under `no_grad`, the VJP rows as the forward call plus
`torch.autograd.grad` with the C++ rows' cotangents (against the C++ `-vjp` rows, which also
compute the value), and the JVP rows on forward-mode dual tensors (`torch.autograd.forward_ad`;
against the `-jvp` rows). `articulus.torch` has no dense derivatives, so those rows are the
bindings' only. Every row is timed like the C++ rows (warmup, then the median of 5 samples of
2 ms), the GPU kept busy for 0.2 s before each CUDA row. `run_benchmarks.sh --python PATH`
runs it in every repetition, after the C++ rows and alone on the machine, pinned to the first
core, writing `rep<K>/overhead.csv`; by hand:

```sh
PYTHONPATH=build/python taskset -c 1 python3 scripts/benchmarks/python_overhead.py \
  --csv overhead.csv --cpp-csv bench-results/
```

The rows are in the C++ CSV schema (family `overhead`, the C++ row name as algorithm), and
`--cpp-csv` reads the C++ rows of the same machine to print the overhead per call (Python
minus C++). On CUDA, the Python dispatch overlaps the kernels, so the bindings' overhead is
within the noise of the GPU's own time at these batch sizes.

## Reproducing the reported comparison

Build the benchmarks (`-DARTICULUS_BUILD_BENCHMARKS=ON`, plus
`-DARTICULUS_BUILD_CUDA=ON` and `-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` for the
CUDA and Pinocchio rows), then:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results \
  --python VENV/bin/python
scripts/benchmarks/run_cross_library.sh --python VENV/bin/python --articulus build/python \
  --out cross-results
scripts/benchmarks/run_problems.sh --python VENV/bin/python --articulus build/python \
  --out problem-results
scripts/benchmarks/make_tables.py --results bench-results --cross cross-results \
  --problems problem-results --doc docs/benchmarks/*.md \
  --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
scripts/benchmarks/make_figures.py --results bench-results --cross cross-results \
  --problems problem-results --out docs/benchmarks/figures
```

`run_benchmarks.sh` writes the `--output csv` rows of every process to
`bench-results/rep<K>/<name>.csv` (the six single-robot groups, `cuda.csv` and
`simd-<N>t.csv`) and a `meta.txt` with the git revision, CPU, GPU, compiler, the exact
arguments, the load average before each repetition and the wall time of every phase. Its
options set what runs (`--profile publish`, the default: the published families, rows and
models over 1, 16, 64, 128, 200, 512, 1024, 2000 and 4096 robots; `--profile all`: every
family, row and model, the regression sweep), the repetitions (`--reps`, `--single-reps`,
`--cuda-reps`), the cores
(`--cores`, `--simd-sets`), the batch sizes (`--robots`) and the timing (`--samples`,
`--sample-ms`, `--warmup-ms`); `--help` lists them. It refuses nothing about the machine's
state, so check `meta.txt`: an idle machine, a fixed frequency governor and stable GPU
clocks matter more than the number of repetitions. A full run takes about 3 hours and peaks
at about 1.3 GB of host memory (a SIMD process at 4096 robots).

`make_tables.py` first cross-checks every C++ row's checksum across backends and batch
sizes (see "Important comparison details"; `--check-only` does only that; the cross-library
and problem scripts check their outputs themselves), then rewrites only the blocks between
`<!-- bench:begin ID -->` and `<!-- bench:end ID -->` in the documents, so the prose is never
touched, and it refuses to run on fewer than five C++ repetitions (`--min-reps` overrides
that). It reads the three result directories: the C++ rows and the Python overhead rows of
`run_benchmarks.sh` (`--results`), the individual algorithms of frax, Bard and GRiD
(`--cross`) and the whole problems (`--problems`); every cell is the median over the
repetitions that measured it. `--preview DIR` writes every block into a standalone document
instead, for reviewing a run without touching the docs. `--tex` also writes the
implementation guide's generated LaTeX (`benchmark_teaser.tex`, `benchmark_figures.tex`,
`benchmark_cross_library.tex`). `make_figures.py` draws the figures of the
[benchmark pages](index.md) from the same directories; its `PICKS` list chooses the robots,
algorithms and batch sizes.

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
