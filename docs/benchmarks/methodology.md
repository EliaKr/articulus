# Methodology

## What was measured

**Robots.** Panda, Go2, G1 and Talos, from the repository's URDF assets (the Panda and TALOS
robots are described in Haddadin et al., *IEEE RAM* 29(2), 2022, and Stasse et al.,
Humanoids 2017; full references are in the bibliography of [articulus_math.pdf](../articulus_math.pdf)). Every
library loads the same file: Panda's and Talos's mimic tags are stripped into
`panda_no_mimic.urdf` and `talos_no_mimic.urdf` (`scripts/benchmarks/strip_mimic.py`), the
mimicked joints becoming ordinary joints, and `panda-mimic` is the original Panda with its
finger mimic enforced (Articulus, Pinocchio for the rows that accept mimic joints, GRiD). The
individual algorithms run Go2, G1 and Talos with a fixed and with a floating base (the
`-floating` variants) and Panda fixed, at two poses: the nominal one (Go2 standing, the
others neutral) and one seeded random configuration with random velocities, accelerations
and torques.

**Sizes and precision.** Batches of 1, 16, 64, 128, 200, 512, 1024, 2000 and 4096 robots
(200 and 2000 are not powers of two on purpose). CPU rows are double precision for every
library (frax with `jax_enable_x64`); GPU rows are single and double precision.

**Individual algorithms** (`articulus_benchmarks`, `articulus_cuda_benchmarks`,
`run_benchmarks.sh --profile publish`): RNEA, ABA, CRBA, the inverse mass matrix, constrained
ABA and the centroidal map and momentum, with their dense derivatives, JVPs and VJPs (for
CRBA and the inverse, the matrix-free products `M x` and `M^-1 x` and their VJPs). The other
libraries are timed by `scripts/benchmarks/cross_library.py` (one process per library,
device, precision and thread count, `run_cross_library.sh`), each row on the library's own
fastest path, its output checked against Articulus's before timing:

| Row | frax (JAX; CPU, GPU) | Bard (PyTorch; CPU, GPU) | GRiD (CUDA) |
|---|---|---|---|
| RNEA, ABA, CRBA | native (forward dynamics is CRBA and a Cholesky solve) | native | native |
| Minv | CRBA and frax's Cholesky inverse | - | native |
| Constrained ABA (all rows) | - | - | - |
| Centroidal map and momentum | - | - | native (`ccrba`) |
| RNEA and ABA derivatives | `jax.jacrev` | one batched `torch.func.jvp` per input column | native gradients |
| RNEA and ABA JVPs | `jax.jvp` | `torch.func.jvp` | - |
| RNEA and ABA VJPs | `jax.vjp` | - (reverse mode fails on Bard's in-place updates) | GRiD's autograd (RNEA: q, v) |
| `M x`, `M^-1 x` | the matrix times x | CRBA times x / - | the matrix times x |
| VJPs of `M x`, `M^-1 x` | `jax.vjp` | - | - |

frax and Bard have no mimic joints, so their `panda-mimic` cells are empty. frax and Bard on
the CPU also run on 8 and 16 threads: frax splits the batch over that many JAX host devices,
Bard sets PyTorch's thread count. Bard's floating-base forward-mode derivatives fail on CUDA
(its TorchScript quaternion code), so those cells are empty. GRiD's GPU compute rows call its
PyTorch surface on resident tensors, replayed as a CUDA graph where capture works, and its
end-to-end rows its NumPy handle (host in, host out).

**Whole problems** (`scripts/benchmarks/problem_benchmark.py`, `run_problems.sh`; see
[Whole problems](problems.md)): every library on its own fastest path, from Python, each
library's outputs checked against Articulus's in double precision:

| Problem | Articulus | Pinocchio | frax | Bard | GRiD |
|---|---|---|---|---|---|
| `sim` | yes | 1, 8, 16 threads (`abaInParallel`) | yes | yes | yes |
| `sim_contacts` | yes | 1 thread | - | - | - |
| `sim_dr` | yes | 1 thread (a model per robot) | yes | - | - |
| `trajopt_fd`, `trajopt_id` | yes | 1 thread | yes | forward mode (GPU: fixed base only) | yes |
| `bptt` | yes | - | yes | - | yes |
| `ik` | yes | - | yes | yes | Panda, Go2, G1 |

Pinocchio's Python bindings hold the GIL and its parallel API covers forward dynamics only,
and its Python API has no autodiff. GRiD and Bard have one inertia table per model, shared by
every robot. GRiD's pose kernels take one named fixed joint or every leaf joint, and Talos's
hand frames have finger joints below them. Articulus's CPU problems are Python around its
batch calls, on `articulus.batch` (SIMD) or on the scalar algorithms looped over the robots
(`CPU`, the benchmarks' private `_articulus_loops` module), with NumPy for the rest: for IK
that is the damped least-squares algebra, about 90% of its time on one thread, so its
threaded rows are no faster than one thread (written in C++ against Articulus's API it would
scale like the rest; the rows keep NumPy, as every other library's glue is its framework's).
On CUDA, Articulus runs `articulus.torch` with the rollouts captured as CUDA graphs, and its
trajectory optimization on the dense `*_cuda` calls.

**Python overhead** (`scripts/benchmarks/python_overhead.py`; see
[Python and PyTorch overhead](overhead.md)): every published row from the Python bindings
and from eager `articulus.torch`, in the same run as the C++ rows, at 1, 16, 128 and 1024
robots.

With a system PyTorch whose headers need C++20 and a glog that needs its export macro (as on
Arch Linux), GRiD's per-robot build needs
`GRID_RBD_CXX_STD=c++20 NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT` in the environment; the
scripts set both.

The report is produced by these scripts (see [Running the benchmarks](running.md)), run
with their own defaults:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --python VENV/bin/python
scripts/benchmarks/run_cross_library.sh --python VENV/bin/python --articulus build/python --out cross-results
scripts/benchmarks/run_problems.sh --python VENV/bin/python --articulus build/python --out problem-results
scripts/benchmarks/make_tables.py --results bench-results --cross cross-results \
    --problems problem-results --doc docs/benchmarks/*.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
scripts/benchmarks/make_figures.py --results bench-results --cross cross-results \
    --problems problem-results --out docs/benchmarks/figures
```

**Backends.** Every family runs on every backend:

- Articulus scalar CPU (`CPU`) and Pinocchio, one robot, one thread;
- the same two over a whole batch of 16 robots or more on 8 and 16 threads (`CPU 8T`,
  `CPU 16T`, `Pinocchio 8T`, `Pinocchio 16T`): one robot per call, a pool of workers that
  each own a workspace (or a `pinocchio::Data`), a pack's worth of robots per job, and every
  robot's result copied to its own slot of a batch array, as the batched backends write
  them. They cover the dynamics and derivatives families, the CPU VJPs, and the kinematics,
  Jacobian, COM, constrained-dynamics (CPU only) and centroidal-derivative rows of the
  speed-up summary, compute only. The queries on cached kinematics (frame poses, velocities
  and accelerations, the Jacobian tree) keep one workspace (one `pinocchio::Data`) per robot,
  filled before timing, as the batched backends keep every robot's cache;
- Articulus SIMD with 1, 8 and 16 worker threads (`SIMD 1T`, `SIMD 8T`, `SIMD 16T`),
  pinned to one core, the 8 physical cores, and all 16 hardware threads;
- Articulus CUDA in double and single precision (`CUDA f64`, `CUDA f32`; the model is
  built in double and cast, so both use the same inertias and geometry up to rounding),
  with automatic launch selection.

The batched backends sweep 1, 16, 64, 128, 200, 512, 1024, 2000 and 4096 robots. The
algorithm tables show 1, 128 and 4096 robots in tabs, with every batch size in their sweep
tabs; the figures and `docs/benchmarks_data.csv` have every batch size too.

**Timing.** A cell is the median of 5 samples of about 2 ms each (5 ms for the threaded
SIMD sweeps), after 10 ms of warmup: a sample repeats the call until it lasts that long (or
once, for a longer call). Noise between the
samples of one process is negligible (a robust coefficient of variation of 0.1-0.3%); what
varies is the process itself, its placement in memory and on the cores. So the suite is
repeated in **separate processes** rather than with more calls, and every table cell is
the **median over the processes**: 10 for the single-robot rows (CPU, Pinocchio), 5 for the
SIMD sweeps and 2 for CUDA (whose processes differ by about 0.1%). The minimum is not
used: it is a fine estimator for a deterministic kernel, but it hides the run-to-run
variation that a reader needs in order to judge which differences are real. For each cell
`docs/benchmarks_data.csv` records the number of processes and the minimum, 10th, 25th,
75th and 90th percentiles and maximum (linear interpolation between order statistics), and
the summary below describes how much the processes differed. A difference between two
cells that is smaller than their spread is not meaningful.

**Processes.** One repetition first runs the single-robot rows as six concurrent
processes of `articulus_benchmarks` (the families split into balanced groups), each pinned
to its own physical core with `taskset`, next to the CUDA sweep on a seventh core (in the
first two repetitions only). Then the three SIMD sweeps run one after another, alone on
the machine. All runs use `--profile publish` (its models, both poses, `--merge-fixed on`). The CPU frequency
governor was `powersave` (not fixed), which the variability summary reflects. The whole
run took 4 hours.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the repetitions (processes) that measured it (10 repetition directories; the Reps column gives how many measured each backend's cells). Every batch size counts as its own cell.

| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|---:|
| CPU | compute | 10 | 1064 | 2.0% | 4.3% | 78.8% |
| CPU | rollout | 10 | 21 | 2.0% | 3.6% | 3.9% |
| Pinocchio | compute | 10 | 368 | 2.0% | 3.9% | 12.9% |
| Pinocchio | rollout | 10 | 21 | 2.2% | 3.1% | 3.5% |
| CPU-8T | compute | 5 | 1944 | 4.5% | 59.1% | 484.6% |
| CPU-16T | compute | 5 | 1944 | 1.6% | 4.2% | 583.9% |
| Pinocchio-8T | compute | 5 | 1656 | 3.8% | 20.9% | 71.2% |
| Pinocchio-16T | compute | 5 | 1656 | 1.8% | 4.0% | 13.9% |
| SIMD | compute | 5 | 10640 | 1.8% | 4.0% | 36.0% |
| SIMD | rollout | 5 | 210 | 1.4% | 2.7% | 6.4% |
| SIMD-8T | compute | 5 | 10640 | 6.4% | 16.1% | 52.8% |
| SIMD-8T | rollout | 5 | 210 | 8.9% | 15.6% | 22.4% |
| SIMD-16T | compute | 5 | 10640 | 3.7% | 11.9% | 292.8% |
| SIMD-16T | rollout | 5 | 210 | 2.5% | 5.7% | 28.3% |
| CUDA-f64 | compute | 2 | 9730 | 0.1% | 0.6% | 10.9% |
| CUDA-f64 | end-to-end | 2 | 7570 | 0.1% | 0.8% | 11.0% |
| CUDA-f32 | compute | 2 | 9730 | 0.2% | 0.6% | 3.1% |
| CUDA-f32 | end-to-end | 2 | 7570 | 0.2% | 1.0% | 8.3% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Arm / neutral, CPU-16T x16 CRBA (compute) | 922 | 902 | 6,287 | 584% |
| Arm / neutral, CPU-8T x4096 FramePose (compute) | 12.4 | 11.1 | 71.3 | 485% |
| Arm / neutral, CPU-8T x2048 FramePose (compute) | 14.4 | 13.5 | 79.3 | 457% |
| Arm / neutral, CPU-8T x1024 FramePose (compute) | 18.1 | 17.3 | 81.9 | 357% |
| Go2 / crouched, SIMD-16T x1024 COM-JacDot (compute) | 123 | 121 | 483 | 293% |
| Arm / neutral, CPU-8T x512 FramePose (compute) | 25.0 | 24.4 | 89.9 | 262% |
| Arm / neutral, CPU-8T x4096 FK (compute) | 25.3 | 25.1 | 79.1 | 214% |
| Arm / neutral, CPU-8T x2048 FK (compute) | 27.4 | 27.1 | 84.7 | 210% |
| A1 / neutral, SIMD-16T x512 RNEA-contacts-deriv (compute) | 243 | 240 | 702 | 190% |
| Arm / neutral, CPU-8T x2048 FK+Frames (compute) | 34.3 | 32.9 | 92.5 | 174% |
<!-- bench:end variability -->

The threaded SIMD sweeps are the noisiest cells, most of all at 32-512 robots, where a call
lasts only a few microseconds and the threads' dispatch and placement dominate. Longer samples
reduce that spread up to about 5 ms and not beyond (measured on 8 threads, 6 processes:
the median range over the processes went from 8.0% to 5.1% at 4096 robots), so
`run_benchmarks.sh` times the threaded sweeps with 5 ms samples
(`--threaded-sample-ms`).

**Input states.** Every model runs two poses (`--pose all`). In `nominal` all robots
in a batch share one named pose (`neutral`, or `standing` for Go2) as $\boldsymbol{q}$, while
$\boldsymbol{v}$, $\boldsymbol{a}$ and $\boldsymbol{\tau}$ are deterministic sinusoids whose phase depends on the robot index
($v_i=0.2\cos(0.4(i+1)-s)$, $a_i=0.1\sin(0.3(i+1)+s)$, $\tau_i=0.15\cos(0.2(i+1)+s)$
with $s=(\text{robot} \bmod 1024+1)/1025$). `random` (`--seed N`) instead
gives every robot its own random configuration (valid on the manifolds and within joint
limits) and `v`, `a`, `tau` uniform in `[-1, 1]`. In both poses a robot's state depends
only on its index (and the seed), never on the batch size, so robot 0 is identical across
the single-robot CPU, Pinocchio, SIMD and CUDA rows of every process and every batch size,
and their checksums are comparable. The multi-step simulation benchmark runs the
`nominal` pose only. `run_benchmarks.sh` forwards `--seed`.

**Checksums** are taken over the whole output of each algorithm for robot 0 (RNEA torques,
ABA accelerations, CRBA/`Minv` matrices, the derivative matrices, the target body's or
frame's pose, motion or Jacobian, the joint-column trees, the products), as the sum of
$x+x^2$ over every entry, computed once after timing. A plain sum over all entries does
not depend on how the DoFs or spatial components are ordered (Talos's joints are numbered
differently in the two libraries, and Pinocchio stores motions linear-first), so Articulus
CPU, SIMD, CUDA and Pinocchio checksums agree to about 13 digits in double precision on
every model and pose, in both state modes; `make_tables.py` checks that on every run and
batch size (see "Important comparison details").

**Units.** The benchmark output reports nanoseconds per batch and nanoseconds per robot;
the tables use nanoseconds per robot. Compute-only timing keeps the state and the results
where the backend holds them: it excludes the host-to-device and device-to-host transfers
for CUDA. CUDA's end-to-end timing includes those transfers; each family's end-to-end table
gives the ratio of the two. The host backends (CPU, Pinocchio, SIMD and the threaded loops)
are timed compute only: their inputs and outputs already live in host memory, so an
end-to-end row would only time copies (for SIMD, those of the state-owning `simd::Batch`
API, which the zero-copy `BatchView` avoids).

## Important comparison details

Panda and Talos contain URDF mimic joints (gripper fingers, hands). The
`panda` and `talos` models (used for all tables below) load copies of the URDFs
without the mimic tags, so the mimicked joints are free coordinates in every
library; `panda-mimic` and `talos-mimic` enforce the mimic relation. With the mimic
joints enforced, scalar-CPU ABA costs
1202 vs 1565 ns (Panda, independent vs constrained) and 5747 vs 6858 ns
(Talos); CRBA 458/519 and 2383/2771 ns; Minv 1397/1790 and 10917/9577 ns.
Models without mimic joints are unaffected (within noise) by the mimic support.

The benchmark commands explicitly use `--merge-fixed on`. This matches the
standard Pinocchio URDF loader: fixed joints are not inserted as articulated
degrees of freedom; their link inertias are attached to the parent articulated
joint, while fixed-link/joint frames remain available. Articulus likewise
reduces each fixed-connected component to one articulated body, shifts and
combines its inertia, and retains removed link names as frames. Therefore the
reported Articulus and Pinocchio rows use the matching fixed-joint policy.

`--merge-fixed off` is still useful as a separate structural/performance test
for retaining every URDF link as a model body, but it is not the closer match
to Pinocchio's standard URDF model.

The benchmark uses the same valid configuration pose for the Articulus and
Pinocchio state where the corresponding reference row is present. Pinocchio
has no batched or GPU interface: its rows are one robot per call, on one thread or
looped over a batch on 8 or 16 threads (see "Backends").

Every row also reports a checksum of robot 0's whole output (the sum of `x + x^2`
over its entries, which does not depend on how a library orders DoFs or spatial
components), and every robot's input depends only on its index, never on the
batch size. `make_tables.py` cross-checks them before writing anything: within
one repetition, every backend's row of an algorithm (scalar CPU, SIMD, CUDA and
Pinocchio, at every batch size) must agree to a relative 1e-6 in double precision (5e-3 in
single precision; 1e-4 and 5e-2 for the rollouts, which amplify rounding over
their steps), or the script stops. Every cell of a table row therefore timed the
same computation.
