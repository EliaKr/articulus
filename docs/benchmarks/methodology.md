# Methodology

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos (the Panda and TALOS robots are described in
Haddadin et al., *IEEE RAM* 29(2), 2022, and Stasse et al., Humanoids 2017; full references are in the
bibliography of `articulus_math.pdf`). The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose. The multi-step simulation benchmark used 100 semi-implicit Euler
steps at `dt=0.001 s` per timed rollout.

An optional cross-library benchmark is provided by
[`scripts/benchmarks/bard_benchmark.py`](https://github.com/upatras-lar/articulus/blob/master/scripts/benchmarks/bard_benchmark.py).
It compares Bard with Articulus SIMD and CUDA for G1 and Go2, for Jacobians,
RNEA, ABA, and CRBA. Bard's `update_kinematics()` and all NumPy/Torch and
host/device layout conversions are performed before timing; each timed region
contains one algorithm call and does not download outputs. Bard does not support
the mimic joints present in the Panda and Talos assets, so those models are
intentionally excluded. With both backends enabled, the script also performs
untimed checksum and maximum-difference checks, including the necessary
linear/angular Jacobian row-order conversion.

[`scripts/benchmarks/frax_benchmark.py`](https://github.com/upatras-lar/articulus/blob/master/scripts/benchmarks/frax_benchmark.py) compares
the JAX library [frax](https://github.com/StanfordASL/frax) with Articulus SIMD and CUDA for
G1 and Go2, for RNEA, forward dynamics, CRBA, and the VJPs of RNEA and forward dynamics.
Every frax row is one call of a `jax.jit(jax.vmap(...))` of a frax method, compiled during
the warmup, with its inputs already on the device; the timed region ends when the result is
ready. frax computes forward dynamics as CRBA plus a dense solve rather than ABA, and its
VJPs by reverse-mode autodiff (`jax.vjp`), against Articulus's analytical `aba_vjp` and
`rnea_vjp`; both sides return the primal with the cotangents, for an all-ones cotangent.
frax has no public frame Jacobian for an arbitrary frame, so there is no Jacobian row, and,
like Bard, it does not support the mimic joints of Panda and Talos. Every row is also checked
against Articulus, untimed, after converting frax's breadth-first joint order and, with
`--floating-base`, its MuJoCo-style base (position first, `[linear; angular]` velocity, and a
classical rather than spatial base acceleration).

A second, CUDA-only cross-library benchmark is provided by
[`scripts/benchmarks/grid_benchmark.py`](https://github.com/upatras-lar/articulus/blob/master/scripts/benchmarks/grid_benchmark.py), comparing
[GRiD](https://github.com/A2R-Lab/GRiD) with Articulus CUDA for G1 and Go2, for RNEA, ABA, CRBA,
and Minv. It feeds Articulus's own Go2/G1 URDF assets into GRiD's code generator (not GRiD's
bundled copies) so both libraries load byte-identical models, with GRiD registered once per
(model, precision), before any timed region, using an explicit `algorithm_list` restricted to
the four algorithms compared (GRiD's default registration also builds every second-order-
derivative/Hessian kernel, which this benchmark does not need and which, for a floating base,
can take many minutes to compile). There is no Jacobian row: GRiD's analogue is
end-effector-specific, not an arbitrary-frame `frame_jacobian`, so it is intentionally excluded,
the same way the Bard comparison excludes Panda and Talos above. GRiD's numpy handle has no
device-resident/no-download mode, so every GRiD timing is inherently end-to-end; Articulus is
timed in both its compute-only and end-to-end modes for context, but only the end-to-end row is
the fair comparison. GRiD/Pinocchio and Articulus disagree on two floating-base layouts, which
the script converts between outside every timed region: configuration is `[qw,qx,qy,qz,
px,py,pz, joints...]` in Articulus versus `[px,py,pz, qx,qy,qz,qw, joints...]` in GRiD/Pinocchio
(quaternion xyzw, position first), and the floating base's first six tangent entries (velocity,
acceleration, generalized force, and the corresponding rows/columns of `M`/`Minv`) are
`[angular; linear]` in Articulus versus `[linear; angular]` in GRiD/Pinocchio; the joint portion
is identical in both and needs no conversion. Install GRiD separately as described by its
upstream project: https://github.com/A2R-Lab/GRiD. With a system PyTorch whose headers need C++20 and a
glog that needs its export macro (as on Arch Linux), GRiD's per-robot build needs
`GRID_RBD_CXX_STD=c++20 NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT` in the environment.

The main report tables are produced by two scripts (see "Reproducing" at the end),
run with the scripts' own defaults:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks/*.md docs/benchmarks/results/*.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
scripts/benchmarks/make_figures.py --results bench-results --out docs/figures \
    --problems PROBLEM_RESULTS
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

The batched backends sweep 1, 16, 32, 64, 128, 256, 512, 1024, 2048 and 4096 robots. The
family tables show them at the **operating point of 4096 robots**; the figures, the
batch-size sweeps below and `docs/benchmarks_data.csv` have every batch size.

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
the machine. All runs use `--model all --pose all --merge-fixed on`. The CPU frequency
governor was `powersave` (not fixed), which the variability summary reflects. The whole
run took 4 hours.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the repetitions (processes) that measured it (10 repetition directories; the Reps column gives how many measured each backend's cells). Every batch size counts as its own cell.

| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|---:|
| CPU | compute | 10 | 1064 | 2.2% | 5.4% | 15.2% |
| CPU | end-to-end | 10 | 800 | 2.1% | 4.2% | 13.9% |
| CPU | rollout | 10 | 21 | 2.0% | 2.8% | 4.2% |
| Pinocchio | compute | 10 | 368 | 2.2% | 3.8% | 9.7% |
| Pinocchio | rollout | 10 | 21 | 2.4% | 3.9% | 4.3% |
| CPU-8T | compute | 5 | 576 | 2.4% | 22.7% | 65.0% |
| CPU-16T | compute | 5 | 576 | 1.7% | 3.9% | 12.9% |
| Pinocchio-8T | compute | 5 | 576 | 1.6% | 4.1% | 18.7% |
| Pinocchio-16T | compute | 5 | 576 | 1.8% | 4.2% | 10.8% |
| SIMD | compute | 5 | 10640 | 1.5% | 3.6% | 22.1% |
| SIMD | end-to-end | 5 | 8000 | 1.6% | 3.7% | 92.2% |
| SIMD | rollout | 5 | 210 | 1.2% | 2.3% | 4.7% |
| SIMD-8T | compute | 5 | 10640 | 5.6% | 15.1% | 40.4% |
| SIMD-8T | end-to-end | 5 | 8000 | 5.5% | 15.8% | 36.3% |
| SIMD-8T | rollout | 5 | 210 | 5.3% | 16.0% | 21.8% |
| SIMD-16T | compute | 5 | 10640 | 3.6% | 11.4% | 60.0% |
| SIMD-16T | end-to-end | 5 | 8000 | 3.9% | 12.6% | 67.0% |
| SIMD-16T | rollout | 5 | 210 | 2.9% | 6.6% | 31.6% |
| CUDA-f64 | compute | 2 | 9730 | 0.1% | 0.6% | 8.0% |
| CUDA-f64 | end-to-end | 2 | 7570 | 0.1% | 0.7% | 7.8% |
| CUDA-f32 | compute | 2 | 9730 | 0.2% | 0.6% | 7.8% |
| CUDA-f32 | end-to-end | 2 | 7570 | 0.2% | 0.9% | 9.4% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Talos / neutral, SIMD x1 CRBA (end-to-end) | 10,191 | 10,003 | 19,396 | 92% |
| G1 / neutral, SIMD x1 CRBA (end-to-end) | 3,615 | 3,581 | 6,138 | 71% |
| Talos / neutral, SIMD-16T x32 AG-vjp (end-to-end) | 1,178 | 1,173 | 1,961 | 67% |
| Arm / neutral, CPU-8T x512 CRBA (compute) | 103 | 66.3 | 133 | 65% |
| Arm / neutral, CPU-8T x4096 CRBA (compute) | 92.8 | 53.7 | 112 | 62% |
| Talos / neutral, SIMD-16T x32 Constrained-ABA-deriv (compute) | 9,024 | 8,987 | 14,400 | 60% |
| Talos / neutral, SIMD-16T x32 dAG-tmv-vjp (end-to-end) | 931 | 916 | 1,452 | 58% |
| Panda / neutral, SIMD x1 CRBA (end-to-end) | 1,081 | 1,074 | 1,690 | 57% |
| Go2 / neutral, SIMD-16T x16 Coriolis-jvp (end-to-end) | 1,303 | 1,242 | 1,979 | 57% |
| Arm / neutral, CPU-8T x256 CRBA (compute) | 112 | 78.1 | 140 | 55% |
<!-- bench:end variability -->

The threaded SIMD sweeps are the noisiest cells, most of all at 32-512 robots, where a call
lasts only a few microseconds and the threads' dispatch and placement dominate. Longer samples
reduce that spread up to about 5 ms and not beyond (measured on 8 threads, 6 processes:
the median range over the processes went from 8.0% to 5.1% at 4096 robots), so
`run_benchmarks.sh` times the threaded sweeps with 5 ms samples
(`--threaded-sample-ms`).

**Input states.** By default (`--state fixed`, used for every published number) all robots
in a batch share one named pose (`neutral`, or `standing`/`crouched` for Go2) as $q$, while
$v$, $a$ and $\tau$ are deterministic sinusoids whose phase depends on the robot index
($v=0.2\cos(0.4(i+1)-s)$, $a=0.1\sin(0.3(i+1)+s)$, $\tau=0.15\cos(0.2(i+1)+s)$
with $s=(\text{robot} \bmod 1024+1)/1025$). `--state random [--seed N]` instead
gives every robot its own random configuration (valid on the manifolds and within joint
limits) and `v`, `a`, `tau` uniform in `[-1, 1]`. In both modes a robot's state depends
only on its index (and the seed), never on the batch size, so robot 0 is identical across
the single-robot CPU, Pinocchio, SIMD and CUDA rows of every process and every batch size,
and their checksums are comparable. The multi-step simulation benchmark always starts
from the fixed pose. Timings do not depend on the values in practice: on Talos, RNEA, ABA,
CRBA and the three derivatives (scalar and SIMD) in `random` and `fixed` mode agree within
run-to-run noise (a few percent). `run_benchmarks.sh` forwards `--state` and `--seed`.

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
benchmarks accept `--mimic independent|constrain`: `independent` (the default
used for all tables below) loads them as free coordinates; `constrain`
enforces the mimic relation. With `constrain` on scalar CPU, ABA costs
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
