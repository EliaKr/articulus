# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-10-30
- Articulus revision: `7e53e1f`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.92
- CUDA launch policy: automatic batch-aware block-size selection

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos (the Panda and TALOS robots are described in
Haddadin et al., *IEEE RAM* 29(2), 2022, and Stasse et al., Humanoids 2017; full references are in the
bibliography of `articulus_math.pdf`). The Go2 benchmark used the valid
`neutral`, `standing`, and `crouched` poses. The other assets use their valid
neutral pose. The multi-step simulation benchmark used 100 semi-implicit Euler
steps at `dt=0.001 s` per timed rollout.

An optional cross-library benchmark is provided by
[`scripts/benchmarks/bard_benchmark.py`](../scripts/benchmarks/bard_benchmark.py).
It compares Bard with Articulus SIMD and CUDA for G1 and Go2, for Jacobians,
RNEA, ABA, and CRBA. Bard's `update_kinematics()` and all NumPy/Torch and
host/device layout conversions are performed before timing; each timed region
contains one algorithm call and does not download outputs. Bard does not support
the mimic joints present in the Panda and Talos assets, so those models are
intentionally excluded. With both backends enabled, the script also performs
untimed checksum and maximum-difference checks, including the necessary
linear/angular Jacobian row-order conversion.

[`scripts/benchmarks/frax_benchmark.py`](../scripts/benchmarks/frax_benchmark.py) compares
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
[`scripts/benchmarks/grid_benchmark.py`](../scripts/benchmarks/grid_benchmark.py), comparing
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
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
```

That is 7 repetitions, 32 robots for the SIMD and CPU-loop rows, 4096 robots for CUDA,
2000 warmup + 10000 measured iterations per host cell and 100 + 300 per CUDA cell. The
multi-step simulation rows time a whole 100-step rollout per iteration (about 100 times
the cost of one algorithm call), so they use their own, much smaller counts: 10 warmup +
100 measured rollouts on the host and 3 + 10 on CUDA (`--sim-iterations`,
`--cuda-sim-iterations`). Each rollout already averages 100 steps, and their run-to-run
spread (see the variability summary) is as small as that of the per-call cells. One
repetition runs six host processes of `articulus_benchmarks` (the `dynamics`, `derivatives`,
`jvp` + `vjp`, `kinematics`, `jacobian` and `center_of_mass` families) and one
`articulus_cuda_benchmarks` process (every family, float and double), all with
`--model all --pose all --merge-fixed on`. Those seven processes run at the same time,
each pinned to its own core with `taskset`; the `simulation` family runs
afterwards, alone, on the first core, since a rollout is roughly an order of magnitude more
expensive per call than a single RNEA/ABA call and would otherwise only add noise to
whichever of the other processes it shared a core with. That keeps a full repetition short
(about eight minutes), and every comparison inside one process is unaffected, but
shared cache and frequency effects mean the absolute host values are not those of an
otherwise idle single-process run (`run_benchmarks.sh --sequential` measures them one at
a time). The CPU frequency governor was `powersave` (not fixed), which the variability
summary below reflects.

**Statistics.** The whole suite is repeated seven times. Every table cell is the
**median** of the repetitions, in nanoseconds per robot. The minimum is not used: it
is a fine estimator for a deterministic kernel, but it hides the run-to-run
variation that a reader needs in order to judge which differences are real. For each
cell `docs/benchmarks_data.csv` records the number of repetitions and the minimum,
10th, 25th, 75th and 90th percentiles and maximum (linear interpolation between order
statistics), and the summary below describes how much the repetitions differed. A
difference between two cells that is smaller than their spread is not meaningful.
Five repetitions is this project's documented minimum for a reliable median (see
`run_benchmarks.sh`'s own warning below that threshold); this report uses the
default seven.

<!-- bench:begin variability -->
Spread of a cell = (p90 - p10) / median over the 7 repetitions.

| Backend | Mode | Cells | Median spread | p90 of spread | Worst spread |
|---|---|---:|---:|---:|---:|
| CPU | compute | 400 | 3.2% | 13.9% | 64.9% |
| CPU | end-to-end | 232 | 2.7% | 8.6% | 65.7% |
| CPU | rollout | 21 | 4.8% | 7.1% | 9.1% |
| CPU-loop | compute | 48 | 3.4% | 10.9% | 16.8% |
| CPU-loop | rollout | 21 | 3.2% | 5.0% | 7.1% |
| SIMD | compute | 400 | 3.2% | 8.5% | 33.3% |
| SIMD | end-to-end | 232 | 3.0% | 15.5% | 35.2% |
| SIMD | rollout | 21 | 3.8% | 7.9% | 9.4% |
| Pinocchio | compute | 288 | 2.4% | 7.3% | 77.7% |
| Pinocchio | rollout | 21 | 4.5% | 6.3% | 6.6% |
| CUDA-f64 | compute | 357 | 2.4% | 9.4% | 37.8% |
| CUDA-f64 | end-to-end | 253 | 2.5% | 9.5% | 25.1% |
| CUDA-f32 | compute | 357 | 2.5% | 6.2% | 29.9% |
| CUDA-f32 | end-to-end | 253 | 2.0% | 7.7% | 30.5% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| G1 / neutral, Pinocchio CRBA+matvec (compute) | 1375.83 | 1369.79 | 2439.18 | 78% |
| Arm / neutral, CPU FrameJac-L (end-to-end) | 232.35 | 231.17 | 383.85 | 66% |
| Arm / neutral, CPU FrameJac-L (compute) | 230.85 | 228.06 | 377.97 | 65% |
| Arm / neutral, CPU FrameJac-W (compute) | 244.84 | 243.03 | 401.84 | 65% |
| Arm / neutral, CPU FrameJac-W (end-to-end) | 249.05 | 245.77 | 396.65 | 61% |
| Go2 / crouched, CUDA-f64 FK+Frames (compute) | 37.06 | 36.96 | 50.96 | 38% |
| A1 / neutral, SIMD FramePose (end-to-end) | 515.28 | 510.14 | 691.38 | 35% |
| Go2 / crouched, CPU BodyJac-L-cached (compute) | 52.65 | 52.12 | 70.13 | 34% |
| Go2 / neutral, CPU ABA-jvp (compute) | 3049.07 | 3027.54 | 4042.92 | 33% |
| A1 / neutral, SIMD RNEA-jvp (compute) | 637.55 | 634.71 | 846.78 | 33% |
<!-- bench:end variability -->

The host runs therefore use:

- Articulus scalar CPU: one robot;
- Articulus CPU loop: 32 independent scalar robots;
- Articulus SIMD: 32 robots in the native packed width, with one host worker
  thread (`--threads 1`), making this a reproducible SIMD baseline rather than
  a threaded-SIMD stress test;
- Pinocchio: one scalar robot, only where the Pinocchio benchmark target is
  available;
- Articulus CUDA: 4096 robots, with automatic CUDA launch selection, in double
  and in single precision (`CUDA-f64` and `CUDA-f32`; the model is built in double
  and cast, so both use the same inertias and geometry up to rounding).

Both executables accept `--precision float|double|both`. The host one also takes
`--threads N` (`--threads 0` selects host hardware concurrency); any value but 1
also adds `CPU-parallel` rows (the scalar implementation over the batch on a
worker pool) to the dynamics and derivatives families. The published run uses
`--threads 1`, so it has none. CUDA uses `--threads-per-block N` for launch block
size, a different quantity from host worker threads.

**Input states.** By default (`--state fixed`, used for every published number) all robots
in a batch share one named pose (`neutral`, or `standing`/`crouched` for Go2) as $q$, while
$v$, $a$ and $\tau$ are deterministic sinusoids whose phase depends on the robot index
($v=0.2\cos(0.4(i+1)-s)$, $a=0.1\sin(0.3(i+1)+s)$, $\tau=0.15\cos(0.2(i+1)+s)$
with $s=(\text{robot} \bmod 1024+1)/1025$). `--state random [--seed N]` instead
gives every robot its own random configuration (valid on the manifolds and within joint
limits) and `v`, `a`, `tau` uniform in `[-1, 1]`. In both modes a robot's state depends
only on its index (and the seed), never on the batch size, so robot 0 is identical across
the single-robot CPU, Pinocchio, SIMD and CUDA rows of every process and their checksums
are comparable. The
multi-step simulation benchmark always starts from the fixed pose. Timings do not depend on the values in
practice: on Talos, RNEA, ABA, CRBA and the three derivatives (scalar and SIMD) in `random`
and `fixed` mode agree within run-to-run noise (a few percent). `run_benchmarks.sh` forwards
`--state` and `--seed`.

**Checksums** are taken over the whole output of each algorithm for robot 0 (RNEA torques,
ABA accelerations, CRBA/`Minv` matrices, the derivative matrices, the target body's or
frame's pose, motion or Jacobian, the joint-column trees, the products), as the sum of
$x+x^2$ over every entry, computed once after the timed loop. A plain sum over all entries
does not depend on how the DoFs or spatial components are ordered (Talos's joints are
numbered differently in the two libraries, and Pinocchio stores motions linear-first), so
Articulus CPU, CPU loop, SIMD, CUDA and Pinocchio checksums agree to about 13 digits in
double precision on every model and pose, in both state modes; `make_tables.py` checks that
on every run (see "Important comparison details").

These are each backend's intended regime, not a scaling study: SIMD is meant for a
handful to a few hundred packed robots and CUDA for thousands (see "SIMD batch-size
scaling" below for where SIMD's per-robot cost starts rising), so timing SIMD at
thousands of robots or CUDA at a few dozen would measure a regime nobody would use.
Which backend is best at a given batch size is a separate question that this report
does not try to answer. Note that per-robot CUDA and SIMD costs depend on the batch
size: earlier snapshots of this report used lighter batches (16 SIMD robots, 1024 CUDA
robots), so their absolute CUDA/SIMD numbers are not directly comparable to these.

The benchmark output reports nanoseconds per batch and nanoseconds per robot.
The tables below use nanoseconds per robot. A cell written as `C / E` contains
compute-only and end-to-end time, respectively. Compute-only timing excludes
the host-to-device and device-to-host transfers for CUDA and excludes the
batch-interface copies for the host batch paths. End-to-end timing includes
those transfers/copies. Pinocchio reports compute-only scalar CPU time.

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
is deliberately included only for the single-robot scalar CPU case; it is not
a batched or CUDA competitor in this report.

Every row also reports a checksum of robot 0's whole output (the sum of `x + x^2`
over its entries, which does not depend on how a library orders DoFs or spatial
components), and every robot's input depends only on its index, never on the
batch size. `make_tables.py` cross-checks them before writing anything: within
one repetition, every backend's row of an algorithm (scalar CPU, CPU loop, SIMD,
CUDA and Pinocchio) must agree to a relative 1e-6 in double precision (5e-3 in
single precision; 1e-4 and 5e-2 for the rollouts, which amplify rounding over
their steps), or the script stops. Every cell of a table row therefore timed the
same computation.

The benchmark labels full propagation rows `FrameVelAll`/`FrameAccAll` and
target-specific rows `FrameVelTarget`/`FrameAccTarget`. The target rows now
exist for scalar CPU, SIMD, and CUDA, and are the like-for-like comparison with
Pinocchio's single-frame getters. The tables below are the complete
post-change sweep.

## RNEA

<!-- bench:begin rnea -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 384.92 / 387.71 | 385.08 | 167.04 / 171.37 | 712.21 |
| A1 / neutral | 635.03 / 641.68 | 640.07 | 278.27 / 290.50 | 1245.78 |
| G1 / neutral | 1182.30 / 1188.33 | 1182.03 | 555.96 / 570.88 | 2443.90 |
| Go2 / neutral | 642.48 / 648.28 | 644.89 | 283.60 / 299.97 | 1214.66 |
| Go2 / standing | 631.61 / 636.74 | 630.10 | 281.95 / 291.81 | 1238.62 |
| Go2 / crouched | 646.73 / 653.76 | 649.44 | 280.46 / 287.62 | 1237.80 |
| Panda / neutral | 488.59 / 494.18 | 489.84 | 204.71 / 210.52 | 922.75 |
| Talos / neutral | 2161.32 / 2186.53 | 2160.15 | 1102.42 / 1145.51 | 4764.55 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 986.06 / 983.19 | 993.99 | 532.54 / 542.17 | 1550.37 |
| A1 / neutral | 1691.42 / 1696.14 | 1705.88 | 893.72 / 923.32 | 2509.38 |
| G1 / neutral | 3187.55 / 3204.26 | 3218.14 | 1760.87 / 1793.11 | 5249.09 |
| Go2 / neutral | 1694.54 / 1698.00 | 1694.89 | 902.47 / 907.21 | 2513.55 |
| Go2 / standing | 1652.34 / 1661.98 | 1656.80 | 896.53 / 925.30 | 2507.04 |
| Go2 / crouched | 1693.99 / 1702.47 | 1702.68 | 908.52 / 925.61 | 2496.46 |
| Panda / neutral | 1251.60 / 1259.20 | 1259.02 | 667.79 / 682.99 | 2014.99 |
| Talos / neutral | 6227.61 / 6256.21 | 6224.77 | 3468.44 / 3454.28 | 10244.58 |
<!-- bench:end aba -->

## Multi-step simulation

This benchmark reports the average cost per simulation step of a
`steps`-step rollout: each step runs a control law that produces $\tau$
(RNEA-based, scenario-dependent, see below), forward dynamics with ABA,
updates velocity with $v_{\mathrm{next}}=v+dt\,a$, and integrates the configuration
with $v_{\mathrm{next}}$. The initial state is reset before each timed rollout; reset
time is excluded. Fixed links are merged (`--merge-fixed on`).

Like RNEA/ABA/CRBA/kinematics, it reports a CPU scalar, CPU-loop, and SIMD
row (`benchmarks/host/simulation.cpp`) plus CUDA-f64/CUDA-f32 rows
(`benchmarks/cuda/simulation.cu`, no Pinocchio dependency there, like its
other rows) alongside the Pinocchio reference. CUDA has no raw-pointer RNEA
entry point the way the scalar/SIMD backends do, so its zero-velocity
gravity-compensation call zeroes the batch's resident `v`/`a` for that one
call and restores the real `v` before ABA; two small elementwise kernels
(`benchmarks/cuda/simulation.cu`) apply the semi-implicit Euler velocity
update and, for `fixed-pid-sine`, the PID correction directly on the device.

The three scenarios are:

- `fixed-gravity-comp`: zero-velocity RNEA gravity compensation followed by ABA;
- `fixed-pid-sine`: a 0.5 Hz, 0.01 rad joint-space sinusoid with conservative
  PID correction ($K_p=5$, $K_d=1$, clamped to $\pm2$) and gravity feedforward. The
  amplitude is deliberately tiny: it keeps every backend inside a
  checksum-matching regime rather than exercising large velocity-dependent
  (Coriolis/centrifugal) terms much harder than `fixed-gravity-comp` already
  does. The same uniform gains are applied to every model regardless of size;
  for G1 specifically this sits close enough to a marginally-damped regime
  that independent implementations' rounding differences, amplified by the
  closed-loop feedback, can grow non-monotonically with rollout length (see
  "Checksum verification" below) -- the checksum magnitude itself stays
  bounded, this is not runaway instability;
- `floating-gravity-comp`: a *static* contact-force balance, solved once at
  the rollout's initial configuration and held fixed in the contact frame for
  the whole rollout (open-loop -- this is not a closed-loop contact/ground
  simulator). A1 and Go2 use all four foot frames; G1 and Talos use both
  ankle/leg frames; Panda uses `panda_link7`. Force-only (3-DoF) contacts are
  tried first and a full 6-DoF wrench is used when they cannot balance the
  wrench (Panda's single contact never can; G1's two-ankle geometry also
  cannot, unlike Talos's) or when the resulting linear system is singular.
  Verified stable (no measurable drift) for at least 5000 steps (5 simulated
  seconds) on Go2/A1. All four rows solve this the same dependency-free way
  (`benchmarks/support/contact.hpp`, a minimum-norm 6x6 solve using only
  Articulus's own `rnea`, no Eigen/Pinocchio); the Pinocchio row solves its
  own copy with Eigen's `completeOrthogonalDecomposition()`, the minimum-norm
  counterpart to `colPivHouseholderQr()` -- necessary because Talos's and
  G1's two-contact full-wrench fallback is a rank-deficient 12-unknown,
  6-equation system, and the two methods can each land on a different
  (individually valid, near-zero residual) point in that redundant solution
  space if left to disagree; minimum-norm gives both the same, and the
  physically sensible one (an even split between the two feet, not the
  arbitrary asymmetric one a plain rank-revealing QR happened to return for
  Talos).

The ratio column is Pinocchio time divided by Articulus's scalar CPU time, so
values above 1 mean Articulus is faster.

**Checksum verification.** The printed checksum is the sum, across every
degree of freedom of one representative robot, of the rollout's final
acceleration + velocity + tau (not accumulated across steps): a stricter test
than summing every step's checksum, since it reflects whether the whole chain
of `steps` accumulated operations landed in the same place, and a much
stronger one than an earlier version of this benchmark, which checked only
degree of freedom 0 -- numerically degenerate for `floating-gravity-comp`,
whose DOF 0 is the free-flyer's base term and stays near the contact solve's
own `1e-8` tolerance regardless of whether the rest of the model is right.
The text output prints an explicit match/mismatch verdict
(`report_checksum_match`, tolerance `1e-4` relative) for Articulus's scalar row
vs. Pinocchio and vs. its own SIMD row, and `make_tables.py` checks every
backend's rollout checksum with the same tolerance before writing the tables. Building this
diagnostic surfaced and fixed two real issues that the old DOF-0 checksum
could not have caught: the Talos contact-solver ambiguity described above,
and a singular-matrix crash in the force-only-to-full-wrench fallback for
G1's floating-gravity-comp (a genuinely rank-deficient force-only geometry
for G1's two ankles, unlike Talos's) that aborted the whole benchmark run
before the fallback could run. With both fixed, every scenario/model/pose
combination matches to at least single-precision-float accuracy across
scalar CPU, CPU-loop, SIMD, CUDA-f64, CUDA-f32, and Pinocchio, and the
majority match to double-precision machine epsilon; the one systematic
exception is G1's `fixed-pid-sine` at longer rollouts, explained above.

### Fixed-base gravity compensation

<!-- bench:begin simulation-fixed-gravity-comp -->
| Model / pose | CPU ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2425.85 | 2303.31 | 1201.98 | 131.23 / 131.86 | 84.86 / 85.14 | 3604.29 | 1.49x |
| G1 / neutral | 4362.81 | 4375.70 | 2289.99 | 241.74 / 242.98 | 162.43 / 163.01 | 7444.70 | 1.71x |
| Go2 / neutral | 2320.59 | 2292.44 | 1167.61 | 131.26 / 131.96 | 84.94 / 85.27 | 3638.52 | 1.57x |
| Go2 / standing | 2260.43 | 2264.40 | 1175.71 | 131.30 / 131.86 | 84.95 / 85.38 | 3648.12 | 1.61x |
| Go2 / crouched | 2333.78 | 2339.51 | 1198.65 | 131.32 / 131.98 | 85.13 / 85.34 | 3664.73 | 1.57x |
| Panda / neutral | 1758.25 | 1755.84 | 866.72 | 99.89 / 100.35 | 64.83 / 64.98 | 2851.20 | 1.62x |
| Talos / neutral | 8248.87 | 8269.74 | 4481.31 | 456.12 / 458.27 | 311.53 / 312.77 | 14661.28 | 1.78x |
<!-- bench:end simulation-fixed-gravity-comp -->

### Fixed-base sinusoidal PID

<!-- bench:begin simulation-fixed-pid-sine -->
| Model / pose | CPU ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2423.11 | 2445.71 | 1198.94 | 133.86 / 134.44 | 85.27 / 85.59 | 3768.63 | 1.56x |
| G1 / neutral | 4629.72 | 4701.33 | 2348.99 | 246.49 / 247.64 | 163.01 / 163.55 | 7784.00 | 1.68x |
| Go2 / neutral | 2465.20 | 2457.05 | 1194.12 | 133.80 / 134.45 | 85.12 / 85.38 | 3765.98 | 1.53x |
| Go2 / standing | 2454.05 | 2452.48 | 1202.50 | 134.09 / 135.12 | 85.00 / 85.39 | 3852.35 | 1.57x |
| Go2 / crouched | 2477.72 | 2478.69 | 1203.05 | 134.49 / 135.06 | 85.11 / 85.38 | 3831.17 | 1.55x |
| Panda / neutral | 1858.02 | 1873.19 | 884.16 | 102.51 / 102.97 | 65.10 / 65.31 | 3042.43 | 1.64x |
| Talos / neutral | 8900.92 | 8705.46 | 4589.31 | 467.96 / 469.81 | 311.55 / 312.78 | 15184.03 | 1.71x |
<!-- bench:end simulation-fixed-pid-sine -->

### Floating-base gravity compensation with balanced contacts

<!-- bench:begin simulation-floating-gravity-comp -->
| Model / pose | CPU ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 3421.37 | 3476.80 | 1617.18 | 173.15 / 174.06 | 107.00 / 107.46 | 4464.23 | 1.30x |
| G1 / neutral | 5572.77 | 5597.88 | 2810.34 | 285.89 / 287.39 | 185.74 / 186.54 | 8424.38 | 1.51x |
| Go2 / neutral | 3449.86 | 3455.07 | 1615.50 | 174.27 / 175.00 | 107.33 / 107.77 | 4500.48 | 1.30x |
| Go2 / standing | 3396.36 | 3423.59 | 1605.04 | 173.84 / 174.89 | 107.31 / 107.78 | 4521.95 | 1.33x |
| Go2 / crouched | 3443.26 | 3449.96 | 1607.46 | 175.49 / 175.02 | 107.35 / 107.71 | 4495.42 | 1.31x |
| Panda / neutral | 2849.35 | 2860.57 | 1285.45 | 141.51 / 142.29 | 85.87 / 86.15 | 3396.97 | 1.19x |
| Talos / neutral | 9325.24 | 9382.51 | 5289.33 | 502.98 / 505.40 | 334.57 / 335.92 | 15528.04 | 1.67x |
<!-- bench:end simulation-floating-gravity-comp -->

## CRBA

CRBA is position-only: it reads `q` but not `v`/`a`/`tau`, and its output is
the dense joint-space mass matrix rather than an `nv`-vector. The `CPU C / E`
and `SIMD C / E` columns keep the same compute/end-to-end split as RNEA/ABA
(end-to-end still re-copies `q` on the host side each call), and `CPU loop`
runs the scalar CRBA over the whole batch like the RNEA/ABA tables.

CRBA was initially markedly slower than Pinocchio's (unlike RNEA/ABA, which are
faster). [docs/crba_performance_investigation.md](crba_performance_investigation.md)
records the profiling and the fixes. Two things changed since the previous snapshot of
this report, and the second one matters for how to read the old numbers:

- **The Pinocchio reference is now the like-for-like one.** The benchmark used to call
  `pinocchio::crba(..., Convention::WORLD)`, which additionally computes the centroidal
  momentum matrix and a world-frame Jacobian (about 1.8x more expensive than the default
  `LOCAL` convention on a 12-DoF model, for outputs neither Articulus's `crba()` nor this
  benchmark uses). The RNEA and ABA rows never had this (`pinocchio::rnea` has no
  convention parameter and `aba` was called with its default), so only CRBA was affected.
  It now calls the default convention. Earlier "CRBA ties or beats Pinocchio" statements
  compared against the inflated baseline; against the fair one the previous
  implementation was 15-30% slower.
- **Scalar CPU CRBA is now a world-frame algorithm.** Composite inertias are summed in
  origin-referenced form (mass, first moment, inertia about the origin), which is plain
  addition, and every mass-matrix entry is one 6-term dot product
  $\langle S_{W,i}, I^c_{W,j}S_{W,j}\rangle$ ($i$ an ancestor of $j$) of world-frame quantities, so nothing
  is transformed per (body, column) pair.

Against the fair baseline the scalar CPU CRBA is now 0.91x-1.22x of Pinocchio's time
ratio (`P` column of the speed-up tables): ahead on Arm (1.04x), G1, Panda and Talos, and
6-9% behind on A1 and Go2. The **SIMD CRBA uses the same world-frame formulation**
(15-20% faster than its previous ancestor walk on Talos and Panda), but still trails the
scalar CPU column on Talos (0.76x - see the `S` column below): the scalar path has
hand-written AVX2 kernels for the 6x6 inertia transforms that packing robots across lanes
cannot beat on the deepest tree. The **CUDA CRBA keeps the local-frame ancestor walk**:
the world-frame version needs per-thread world transforms in global memory and was
measured 5-40% slower there (see `docs/crba_performance_investigation.md`).

<!-- bench:begin crba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 341.39 / 342.77 | 342.25 | 181.26 / 187.18 | 355.14 |
| A1 / neutral | 585.80 / 589.40 | 595.08 | 319.63 / 333.12 | 548.30 |
| G1 / neutral | 1113.85 / 1117.88 | 1159.36 | 844.53 / 885.94 | 1273.09 |
| Go2 / neutral | 581.03 / 582.52 | 589.12 | 354.36 / 360.81 | 545.75 |
| Go2 / standing | 579.93 / 584.07 | 587.62 | 360.14 / 363.42 | 528.82 |
| Go2 / crouched | 584.64 / 588.10 | 596.10 | 357.02 / 363.51 | 539.95 |
| Panda / neutral | 453.36 / 455.91 | 458.45 | 259.75 / 266.26 | 497.87 |
| Talos / neutral | 2355.63 / 2370.72 | 2517.22 | 3106.91 / 3110.40 | 2875.42 |
<!-- bench:end crba -->

## Analytical derivatives

`rnea_derivatives` (`d tau / d q`, `d tau / d v`), `inverse_mass_matrix` (`Minv`) and
`aba_derivatives` (`d a / d q`, `d a / d v`, `d a / d tau`; fused, so it includes its
own `Minv`) are compared with Pinocchio's `computeRNEADerivatives`, `computeMinverse`
and `computeABADerivatives`. Every backend is measured: the scalar CPU, the SIMD batch
(32 robots), CUDA in double and float (4096 robots), and Pinocchio (one robot). Every
cell is the median compute-only time in nanoseconds per robot; the CUDA and SIMD rows
leave their results in the batch (no download), like the other compute rows. The
ratios are in the "Derivatives speed-ups" table and the range table below. The
checksums of the two libraries' outputs agree in every row (see "Input states").

### RNEA derivatives

<!-- bench:begin derivatives-rnea -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2054.91 | 875.95 | 221.20 | 104.59 | 2602.77 |
| A1 / neutral | 3269.19 | 1485.07 | 308.61 | 148.10 | 4219.82 |
| G1 / neutral | 6675.49 | 3802.95 | 730.10 | 364.34 | 8675.66 |
| Go2 / neutral | 3258.94 | 1459.17 | 308.76 | 147.86 | 4132.05 |
| Go2 / standing | 3208.06 | 1477.81 | 309.01 | 148.76 | 4095.81 |
| Go2 / crouched | 3212.54 | 1470.00 | 308.19 | 147.84 | 4108.35 |
| Panda / neutral | 2720.85 | 1144.98 | 296.78 | 136.66 | 3390.06 |
| Talos / neutral | 13608.78 | 9365.37 | 1591.28 | 738.88 | 17787.79 |
<!-- bench:end derivatives-rnea -->

### Mass-matrix inverse

<!-- bench:begin derivatives-minv -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1013.39 | 603.89 | 87.34 | 53.72 | 859.56 |
| A1 / neutral | 1767.14 | 1081.67 | 132.69 | 90.43 | 1413.93 |
| G1 / neutral | 4334.06 | 2825.39 | 326.16 | 216.65 | 3325.07 |
| Go2 / neutral | 1734.61 | 1071.46 | 132.63 | 90.18 | 1383.35 |
| Go2 / standing | 1726.58 | 1066.52 | 132.72 | 90.20 | 1385.45 |
| Go2 / crouched | 1714.18 | 1067.95 | 132.68 | 90.27 | 1406.15 |
| Panda / neutral | 1380.85 | 804.91 | 121.86 | 73.03 | 1116.49 |
| Talos / neutral | 11203.98 | 7677.56 | 894.44 | 563.98 | 8278.64 |
<!-- bench:end derivatives-minv -->

### ABA derivatives

<!-- bench:begin derivatives-aba -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 3566.84 | 1653.48 | 311.25 | 163.07 | 3817.33 |
| A1 / neutral | 5800.35 | 2890.31 | 451.08 | 242.24 | 5875.92 |
| G1 / neutral | 12987.21 | 7039.31 | 1210.52 | 617.30 | 14075.02 |
| Go2 / neutral | 5710.71 | 2870.56 | 450.96 | 243.44 | 5755.78 |
| Go2 / standing | 5680.13 | 2844.98 | 450.20 | 243.36 | 5743.77 |
| Go2 / crouched | 5717.03 | 2849.18 | 450.05 | 244.35 | 5754.95 |
| Panda / neutral | 4770.18 | 2210.00 | 433.31 | 220.55 | 4968.96 |
| Talos / neutral | 31408.90 | 19317.51 | 4019.79 | 1822.05 | 35002.57 |
<!-- bench:end derivatives-aba -->

Range of the scalar-CPU ratio (Articulus time / Pinocchio time) over the eight model/pose rows:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.77x - 0.80x |
| Mass-matrix inverse | 1.18x - 1.35x |
| ABA derivatives | 0.90x - 0.99x |
<!-- bench:end derivatives-ranges -->

## Matrix-free products (JVP and VJP)

The `jvp` and `vjp` families time the matrix-free products against the dense
alternative a user would otherwise write on the same backend: assemble the
Jacobian with the analytical derivatives above, then multiply it with a
vectorized matrix-vector product (`benchmarks/host/matvec.hpp`). Directions are
uniform in $[-1, 1]$; the `M` products multiply the `da` direction and the
`Minv` products the `dtau` one, on every backend.

| Product | Computes | Dense baseline |
|---|---|---|
| `RNEA-jvp` | $\partial\tau/\partial q\,dq + \partial\tau/\partial v\,dv + M\,da$ | `RNEA-deriv+CRBA+matvec` |
| `M-matvec` | $M(q)\,x$ (`mass_matvec`) | `CRBA+matvec` |
| `ABA-jvp` | $\partial a/\partial q\,dq + \partial a/\partial v\,dv + M^{-1}d\tau$ | `ABA-deriv+matvec` |
| `Minv-matvec` | $M(q)^{-1}x$ (`inverse_mass_matvec`) | `Minv+matvec` |
| `RNEA-vjp` | $(\bar q, \bar v, \bar a)$ for a seed $\bar\tau$ | `RNEA-deriv+CRBA+matvec^T` |
| `ABA-vjp` | $(\bar\tau, \bar q, \bar v)$ for a seed $\bar a$ | `ABA-deriv+matvec^T` |
| `M-matvec-vjp` | cotangents of $y = M(q)\,x$ | `CRBA+FD(2nv)+matvec` |
| `Minv-matvec-vjp` | cotangents of $z = M(q)^{-1}x$ | `Minv+FD(2nv)+matvec` |
| `Frame-vjp` | $(\bar q, \bar v, \bar a)$ for seeds on one frame's pose, velocity and acceleration | none |
| `Frame-jvp` | tangents of one frame's pose, velocity and acceleration | none |
| `Frame-J-vjp` | $\bar q$ for a seed on one frame's Jacobian | none |
| `Frame-J-jvp` | $\partial J/\partial q\,dq$ for one frame's Jacobian | none |
| `Body-J-vjp` | $\bar q$ for a seed on one body's Jacobian | none |
| `Body-J-jvp` | $\partial J/\partial q\,dq$ for one body's Jacobian | none |
| `COM-J-vjp` | $\bar q$ for a seed on the center-of-mass Jacobian | none |
| `COM-J-jvp` | $\partial J_{\mathrm{com}}/\partial q\,dq$ | none |

Articulus has no dense $\partial M/\partial q$, so the two mass-matrix reverse-mode
baselines get $\bar q$ from central finite differences of `mass_matvec`/`inverse_mass_matvec`
over every coordinate ($2n_v$ calls); they bound what a user without the
products would pay rather than an optimized alternative. Pinocchio has no
matrix-free products: its column is the same dense baseline built from
`computeRNEADerivatives` (which also fills `M`) or `computeABADerivatives` and an
Eigen product. The CUDA columns time the product alone (the dense baselines on
the device are the derivatives tables above). Every row checks the product's
output (or $\bar q$) against every other backend, and the text output of a host
run prints each product's speed-up over its baseline and the largest difference
between their outputs. Cells are `product / dense` compute times in ns per robot.

In this snapshot every product beats its dense baseline on every model: on the scalar
CPU, RNEA-jvp/vjp by 2.6-3.4x, ABA-jvp/vjp by 1.9-3.0x, M-matvec by 1.6-2.0x and
Minv-matvec by 1.6-2.8x (SIMD: 1.6-5.7x across the four forward products), with the gap
growing with the model size (Talos at the top of each range). Against Pinocchio's dense
baseline the scalar CPU products are 1.3-3.8x faster. The two mass-matrix reverse-mode products
avoid $2n_v$ product calls, so they are 2.3-21x (CPU) and 3.2-26x (SIMD) faster than
their finite-difference baselines.

### Forward mode: RNEA and ABA

<!-- bench:begin jvp-dynamics -->
| Model / pose | RNEA-jvp CPU / dense | RNEA-jvp SIMD / dense | RNEA-jvp CUDA f64 | RNEA-jvp CUDA f32 | RNEA-jvp Pinocchio dense | ABA-jvp CPU / dense | ABA-jvp SIMD / dense | ABA-jvp CUDA f64 | ABA-jvp CUDA f32 | ABA-jvp Pinocchio dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 908.75 / 2480.83 | 383.86 / 1120.76 | 44.02 | 13.86 | 2716.18 | 1877.13 / 3593.98 | 865.74 / 1697.17 | 94.23 | 59.70 | 3912.60 |
| A1 / neutral | 1464.32 / 3935.36 | 637.55 / 2020.93 | 75.82 | 29.84 | 4334.70 | 3054.26 / 5791.94 | 1475.77 / 3056.86 | 162.43 | 107.92 | 6021.45 |
| G1 / neutral | 2717.55 / 8154.59 | 1230.66 / 5160.35 | 143.57 | 65.41 | 9145.24 | 5894.31 / 13255.49 | 2856.19 / 7582.93 | 306.61 | 223.06 | 14783.28 |
| Go2 / neutral | 1463.43 / 3993.06 | 634.90 / 2032.87 | 76.27 | 29.60 | 4325.29 | 3049.07 / 5829.71 | 1472.90 / 3083.09 | 163.14 | 108.65 | 6008.26 |
| Go2 / standing | 1449.19 / 3921.06 | 637.79 / 2014.41 | 76.22 | 29.61 | 4297.30 | 2982.82 / 5734.10 | 1469.75 / 3052.12 | 164.83 | 108.38 | 6010.45 |
| Go2 / crouched | 1450.90 / 3914.47 | 632.62 / 2012.59 | 76.24 | 29.89 | 4297.67 | 3022.00 / 5775.49 | 1463.50 / 3091.53 | 164.52 | 108.88 | 5958.10 |
| Panda / neutral | 1110.49 / 3217.39 | 472.96 / 1490.88 | 57.05 | 19.99 | 3513.26 | 2297.75 / 4757.34 | 1082.45 / 2285.50 | 122.29 | 79.23 | 5063.62 |
| Talos / neutral | 4940.17 / 17010.85 | 2356.51 / 13471.71 | 272.02 | 127.40 | 18518.76 | 10715.51 / 31852.51 | 5459.42 / 20377.03 | 590.86 | 421.24 | 35498.28 |
<!-- bench:end jvp-dynamics -->

### Forward mode: mass matrix and its inverse

<!-- bench:begin jvp-mass -->
| Model / pose | M-matvec CPU / dense | M-matvec SIMD / dense | M-matvec CUDA f64 | M-matvec CUDA f32 | M-matvec Pinocchio dense | Minv-matvec CPU / dense | Minv-matvec SIMD / dense | Minv-matvec CUDA f64 | Minv-matvec CUDA f32 | Minv-matvec Pinocchio dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 223.02 / 364.25 | 114.80 / 203.40 | 12.34 | 3.98 | 391.44 | 680.61 / 1064.29 | 386.52 / 614.57 | 50.15 | 40.19 | 905.95 |
| A1 / neutral | 386.75 / 614.37 | 195.79 / 380.87 | 20.92 | 7.89 | 602.82 | 1162.02 / 1838.68 | 669.41 / 1126.69 | 82.33 | 70.78 | 1479.81 |
| G1 / neutral | 691.51 / 1229.16 | 373.17 / 1025.78 | 40.23 | 17.45 | 1375.83 | 2251.19 / 4458.29 | 1308.05 / 2958.87 | 154.11 | 137.20 | 3543.83 |
| Go2 / neutral | 386.49 / 616.88 | 196.02 / 389.22 | 21.12 | 7.66 | 593.35 | 1143.32 / 1841.21 | 674.71 / 1131.56 | 82.87 | 70.89 | 1485.40 |
| Go2 / standing | 375.55 / 603.68 | 193.44 / 381.01 | 21.05 | 7.51 | 588.76 | 1108.50 / 1800.45 | 662.91 / 1121.66 | 82.86 | 70.99 | 1464.32 |
| Go2 / crouched | 386.01 / 611.91 | 191.83 / 377.66 | 21.63 | 7.47 | 598.20 | 1147.47 / 1822.29 | 666.69 / 1117.92 | 82.83 | 71.03 | 1466.70 |
| Panda / neutral | 269.12 / 462.19 | 138.74 / 272.60 | 15.41 | 4.90 | 524.11 | 845.05 / 1416.59 | 486.29 / 829.33 | 63.56 | 52.44 | 1162.62 |
| Talos / neutral | 1263.71 / 2544.65 | 724.90 / 3254.65 | 76.83 | 35.69 | 3085.50 | 4133.22 / 11457.72 | 2483.44 / 8070.17 | 292.00 | 261.95 | 8289.09 |
<!-- bench:end jvp-mass -->

### Reverse mode: RNEA and ABA

<!-- bench:begin vjp-dynamics -->
| Model / pose | RNEA-vjp CPU / dense | RNEA-vjp SIMD / dense | RNEA-vjp CUDA f64 | RNEA-vjp CUDA f32 | RNEA-vjp Pinocchio dense | ABA-vjp CPU / dense | ABA-vjp SIMD / dense | ABA-vjp CUDA f64 | ABA-vjp CUDA f32 | ABA-vjp Pinocchio dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 885.09 / 2469.66 | 371.02 / 1103.73 | 46.23 | 16.72 | 2629.33 | 1881.70 / 3613.12 | 882.05 / 1652.58 | 94.25 | 54.94 | 3873.17 |
| A1 / neutral | 1471.48 / 3937.47 | 634.71 / 1964.70 | 77.75 | 32.75 | 4249.98 | 3059.77 / 5664.45 | 1495.40 / 2994.59 | 161.39 | 96.14 | 5866.37 |
| G1 / neutral | 2760.54 / 8101.46 | 1226.99 / 4926.68 | 146.91 | 72.53 | 8963.66 | 6080.68 / 13137.79 | 2889.37 / 7144.97 | 305.47 | 194.17 | 14383.50 |
| Go2 / neutral | 1455.89 / 3883.13 | 630.01 / 1926.48 | 77.78 | 32.91 | 4286.69 | 3056.22 / 5729.33 | 1490.41 / 2929.43 | 161.42 | 95.92 | 5915.67 |
| Go2 / standing | 1458.98 / 3863.81 | 636.96 / 1930.32 | 77.78 | 32.76 | 4245.82 | 3076.95 / 5707.73 | 1492.99 / 2933.90 | 161.37 | 96.03 | 5903.46 |
| Go2 / crouched | 1464.36 / 3851.79 | 629.39 / 1934.79 | 77.54 | 32.83 | 4274.52 | 3044.84 / 5694.59 | 1496.46 / 2966.11 | 161.41 | 95.65 | 5860.36 |
| Panda / neutral | 1110.81 / 3187.89 | 467.46 / 1487.86 | 58.36 | 22.50 | 3545.16 | 2339.59 / 4736.06 | 1115.89 / 2269.51 | 120.71 | 70.81 | 5066.31 |
| Talos / neutral | 5248.74 / 16734.00 | 2437.24 / 13204.29 | 277.44 | 140.17 | 18423.23 | 11272.87 / 31513.28 | 5723.50 / 20025.83 | 587.26 | 381.30 | 35325.24 |
<!-- bench:end vjp-dynamics -->

### Reverse mode: mass matrix and its inverse

<!-- bench:begin vjp-mass -->
| Model / pose | M-matvec-vjp CPU / dense | M-matvec-vjp SIMD / dense | M-matvec-vjp CUDA f64 | M-matvec-vjp CUDA f32 | Minv-matvec-vjp CPU / dense | Minv-matvec-vjp SIMD / dense | Minv-matvec-vjp CUDA f64 | Minv-matvec-vjp CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1852.69 / 4338.57 | 666.75 / 2128.53 | 79.83 | 26.20 | 3258.96 / 11488.37 | 1471.93 / 6328.95 | 134.63 | 61.89 |
| A1 / neutral | 3006.13 / 12048.97 | 1150.63 / 5914.34 | 141.32 | 57.82 | 5350.76 / 30561.44 | 2518.75 / 17954.00 | 236.55 | 120.95 |
| G1 / neutral | 5618.87 / 40641.41 | 2209.71 / 22107.58 | 270.26 | 133.02 | 10369.15 / 115567.41 | 4833.82 / 66696.41 | 453.47 | 263.31 |
| Go2 / neutral | 3002.18 / 11954.73 | 1146.17 / 5951.88 | 141.29 | 57.99 | 5316.73 / 31345.14 | 2497.15 / 18023.13 | 236.03 | 120.80 |
| Go2 / standing | 3061.61 / 11860.00 | 1140.21 / 5870.63 | 141.09 | 58.00 | 5466.41 / 31214.01 | 2508.45 / 18272.27 | 236.27 | 120.87 |
| Go2 / crouched | 3123.01 / 12063.26 | 1144.13 / 5981.65 | 141.05 | 58.02 | 5416.44 / 30445.97 | 2516.87 / 18174.10 | 236.53 | 120.79 |
| Panda / neutral | 2315.48 / 6757.03 | 855.22 / 3322.89 | 105.11 | 38.65 | 4063.13 / 18029.07 | 1889.67 / 10280.33 | 175.04 | 84.58 |
| Talos / neutral | 10554.33 / 142677.90 | 4422.34 / 83771.53 | 518.36 | 263.83 | 19093.96 / 404077.75 | 9410.97 / 242682.21 | 869.70 | 517.28 |
<!-- bench:end vjp-mass -->

## Host kinematics and Jacobians

The following tables contain the full host output for the same run. All
Articulus host cells are `compute / end-to-end`; Pinocchio cells are
compute-only. `Jacobian tree` is the full tree computation. The Pinocchio
column additionally reports `full / cached` for that operation because the
benchmark measures both a full tree update and the subsequent cached-tree
path.

The body and frame Jacobian rows are target-only comparisons. Articulus walks
the selected support path. Pinocchio uses `computeJointJacobian` for the local
body row, and `computeFrameJacobian` for the world body row (through an
identity body frame) and both tool-frame rows. Articulus `ReferenceFrame::LocalWorldAligned`
keeps the target origin while expressing the columns in world axes, so the
corresponding Pinocchio reference is `LOCAL_WORLD_ALIGNED`, not Pinocchio's
world-origin `WORLD` convention (Articulus' `ReferenceFrame::World`). These rows do not call Pinocchio's full-tree
`computeJointJacobians`; that function is retained only for the explicitly
labeled tree rows.

**Jacobian row definitions (read this before comparing backends).** A target
Jacobian can be timed two ways, and the two differ by about 2-3.5x:

- `BodyJac-*` / `FrameJac-*`: computed from `q`, so the support-path forward
  kinematics is **included**. This is what Pinocchio's `computeJointJacobian(q)`
  does, and every backend's standard row now measures it (scalar and SIMD call the
  `q` overload; CUDA discards the cached poses with `Batch::invalidate_body_state()`
  before each call).
- `BodyJac-L-cached` / `FrameJac-L-cached`: the body poses are already valid, so
  only the Jacobian assembly is timed. Compare cached rows only with cached rows.

**The Jacobian tables below use the like-for-like rows.** Mixing cached-pose
SIMD/CUDA numbers with scalar/Pinocchio numbers that include the FK overstates
the SIMD and CUDA advantage by roughly the with-FK/cached ratio above (about
1.9-3.2x for SIMD): the like-for-like scalar-to-SIMD body-Jacobian speed-up is
1.2-1.8x (see the ranges table below). The `-cached` rows are in
the raw benchmark output and the CSV rather than in the main tables; for `BodyJac-L`
(ns/robot, median of the repetitions) they are:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 224.02 / 90.58 | 130.54 / 40.64 | 11.13 / 3.52 | 3.73 / 1.48 |
| A1 / neutral | 131.65 / 51.01 | 77.69 / 31.70 | 5.89 / 2.12 | 2.28 / 1.14 |
| G1 / neutral | 221.76 / 83.65 | 163.61 / 84.61 | 10.89 / 5.03 | 4.42 / 1.69 |
| Go2 / neutral | 139.17 / 54.43 | 78.33 / 31.86 | 5.91 / 2.12 | 2.28 / 1.13 |
| Go2 / standing | 130.96 / 52.35 | 79.65 / 31.79 | 5.90 / 2.12 | 2.28 / 1.13 |
| Go2 / crouched | 135.08 / 52.65 | 78.52 / 31.28 | 5.91 / 2.12 | 2.28 / 1.14 |
| Panda / neutral | 274.53 / 100.34 | 153.74 / 49.93 | 12.57 / 4.04 | 4.31 / 1.71 |
| Talos / neutral | 391.95 / 142.19 | 318.27 / 163.94 | 19.51 / 8.72 | 9.44 / 3.81 |
<!-- bench:end jacobian-cached -->

There is one important granularity distinction for the frame-motion rows.
`update_frame_velocities` and `update_frame_accelerations` update every
registered frame, while `frame_velocity` and `frame_acceleration` update only
the selected target after body kinematics are cached. The new Articulus target
rows and the Pinocchio `getFrameVelocity`/`getFrameAcceleration` rows are
like-for-like. The all-frame rows remain useful for measuring complete frame
cache production and are compared only between Articulus backends.

### Forward kinematics and frame poses

<!-- bench:begin host-fk -->
| Model / pose | CPU FK | SIMD FK | Pinocchio FK | CPU frame pose | SIMD frame pose | Pinocchio frame pose | CPU FK + frames | SIMD FK + frames | Pinocchio FK + frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 131.11 / 142.04 | 79.32 / 150.43 | 161.02 | 16.30 / 155.52 | 3.66 / 92.94 | 11.92 | 138.66 / 152.58 | 80.83 / 138.81 | 174.06 |
| A1 / neutral | 274.05 / 294.10 | 127.29 / 254.53 | 322.14 | 305.16 / 628.80 | 107.74 / 515.28 | 218.84 | 565.07 / 629.38 | 250.33 / 599.60 | 534.14 |
| G1 / neutral | 475.22 / 502.09 | 241.55 / 484.24 | 590.32 | 598.58 / 1247.89 | 253.05 / 1103.55 | 497.01 | 1069.36 / 1270.10 | 526.49 / 1255.81 | 1098.94 |
| Go2 / neutral | 273.41 / 292.02 | 128.28 / 248.97 | 325.30 | 451.69 / 814.37 | 177.43 / 727.71 | 348.36 | 717.61 / 823.09 | 322.96 / 813.65 | 675.51 |
| Go2 / standing | 270.16 / 290.48 | 128.05 / 249.25 | 302.98 | 450.99 / 813.38 | 174.84 / 733.89 | 345.26 | 716.53 / 817.78 | 324.00 / 808.05 | 652.25 |
| Go2 / crouched | 276.24 / 298.94 | 125.27 / 250.32 | 313.54 | 451.60 / 822.65 | 174.67 / 738.60 | 344.31 | 719.18 / 830.57 | 318.89 / 810.64 | 665.39 |
| Panda / neutral | 170.05 / 182.76 | 89.80 / 184.81 | 221.50 | 197.72 / 403.08 | 59.22 / 325.81 | 155.78 | 358.05 / 405.50 | 158.91 / 389.34 | 378.42 |
| Talos / neutral | 903.58 / 957.45 | 474.22 / 949.09 | 1278.98 | 961.67 / 2072.48 | 458.58 / 1875.43 | 830.24 | 1872.49 / 2127.21 | 966.00 / 2165.71 | 2217.99 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 206.53 / 215.72 | 111.04 / 165.12 | 262.90 | 13.42 / 221.48 | 2.35 / 122.57 | 14.83 / 225.39 | 2.58 / 121.82 | 12.98 | 306.82 / 314.81 | 140.63 / 179.02 | 439.04 | 13.24 / 321.62 | 2.34 / 153.43 | 14.82 / 327.27 | 2.55 / 151.28 | 12.98 |
| A1 / neutral | 390.32 / 402.00 | 182.95 / 275.53 | 431.34 | 187.76 / 597.28 | 82.78 / 539.92 | 14.35 / 414.31 | 2.47 / 203.38 | 12.98 | 522.63 / 533.49 | 231.81 / 300.54 | 702.74 | 190.16 / 745.03 | 84.46 / 593.07 | 14.35 / 534.63 | 2.48 / 251.31 | 12.98 |
| G1 / neutral | 690.50 / 710.70 | 349.71 / 530.50 | 874.15 | 367.70 / 1151.34 | 189.24 / 1093.18 | 14.77 / 717.17 | 2.49 / 384.59 | 12.98 | 932.99 / 956.59 | 443.89 / 577.51 | 1425.82 | 369.01 / 1425.33 | 189.08 / 1194.71 | 14.55 / 960.13 | 2.55 / 478.08 | 12.98 |
| Go2 / neutral | 391.89 / 405.51 | 187.04 / 277.30 | 438.56 | 283.66 / 704.12 | 137.55 / 737.40 | 15.17 / 414.11 | 2.48 / 204.18 | 13.11 | 519.31 / 530.55 | 235.33 / 303.62 | 701.50 | 281.24 / 831.95 | 140.32 / 791.32 | 15.15 / 537.46 | 2.55 / 255.25 | 12.98 |
| Go2 / standing | 392.62 / 404.23 | 187.00 / 272.49 | 416.83 | 284.41 / 720.96 | 140.88 / 740.86 | 15.88 / 413.57 | 2.52 / 201.69 | 12.98 | 515.14 / 531.63 | 236.91 / 300.61 | 700.15 | 281.50 / 845.65 | 139.94 / 784.06 | 15.13 / 537.89 | 2.53 / 249.74 | 12.99 |
| Go2 / crouched | 390.71 / 403.67 | 183.32 / 274.80 | 428.21 | 281.68 / 713.89 | 139.98 / 736.19 | 15.13 / 413.54 | 2.57 / 202.66 | 12.98 | 519.67 / 531.93 | 233.33 / 299.99 | 703.70 | 281.79 / 841.34 | 140.49 / 790.38 | 15.13 / 542.67 | 2.53 / 251.63 | 12.98 |
| Panda / neutral | 262.41 / 273.60 | 133.17 / 198.59 | 332.49 | 124.63 / 398.58 | 53.99 / 358.29 | 14.85 / 283.44 | 2.46 / 146.47 | 12.98 | 379.73 / 398.66 | 172.08 / 219.34 | 555.90 | 124.40 / 515.68 | 52.02 / 397.66 | 14.85 / 400.54 | 2.41 / 186.01 | 12.98 |
| Talos / neutral | 1299.74 / 1365.10 | 705.99 / 1036.70 | 1773.06 | 589.97 / 2089.14 | 308.96 / 1920.34 | 15.13 / 1339.21 | 2.61 / 757.36 | 12.98 | 1712.06 / 1776.57 | 907.41 / 1130.84 | 2787.25 | 589.72 / 2489.34 | 308.21 / 2083.57 | 15.14 / 1762.44 | 2.51 / 938.98 | 12.98 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 62.60 / 189.67 | 12.12 / 95.94 | 198.37 / 64.26 | 224.02 / 225.22 | 130.54 / 142.60 | 218.95 | 242.03 / 243.79 | 134.80 / 148.47 | 272.27 | 230.85 / 232.35 | 132.79 / 144.49 | 218.69 | 244.84 / 249.05 | 137.33 / 148.80 | 271.74 |
| A1 / neutral | 95.53 / 361.50 | 21.24 / 166.61 | 358.09 / 109.08 | 131.65 / 136.04 | 77.69 / 96.80 | 121.59 | 142.14 / 141.46 | 79.24 / 98.58 | 140.78 | 137.55 / 139.68 | 79.32 / 98.92 | 118.82 | 143.26 / 146.18 | 81.12 / 101.10 | 142.98 |
| G1 / neutral | 170.03 / 643.00 | 47.83 / 331.37 | 704.63 / 213.48 | 221.76 / 225.23 | 163.61 / 199.08 | 208.52 | 234.30 / 238.61 | 166.47 / 200.53 | 259.54 | 225.86 / 231.24 | 164.65 / 199.08 | 208.17 | 242.33 / 244.76 | 167.83 / 202.86 | 259.36 |
| Go2 / neutral | 96.05 / 365.09 | 21.36 / 160.93 | 373.73 / 109.17 | 139.17 / 141.00 | 78.33 / 97.05 | 119.66 | 145.57 / 147.62 | 79.82 / 98.70 | 142.16 | 144.79 / 148.56 | 80.16 / 98.42 | 118.42 | 151.01 / 155.63 | 82.08 / 100.50 | 141.56 |
| Go2 / standing | 95.55 / 356.86 | 21.48 / 160.84 | 350.65 / 109.79 | 130.96 / 133.54 | 79.65 / 97.31 | 118.91 | 137.69 / 140.86 | 81.36 / 98.60 | 136.40 | 135.88 / 142.36 | 81.50 / 98.88 | 119.93 | 141.60 / 146.14 | 83.34 / 100.88 | 136.56 |
| Go2 / crouched | 98.81 / 374.41 | 21.34 / 165.36 | 359.24 / 109.19 | 135.08 / 137.97 | 78.52 / 97.45 | 119.19 | 142.38 / 145.08 | 80.28 / 99.34 | 140.97 | 140.45 / 146.58 | 80.51 / 99.22 | 120.77 | 147.23 / 151.65 | 82.57 / 101.13 | 140.63 |
| Panda / neutral | 75.17 / 241.07 | 15.83 / 114.41 | 248.68 / 79.95 | 274.53 / 276.12 | 153.74 / 167.51 | 248.85 | 288.97 / 294.41 | 158.85 / 171.32 | 338.86 | 274.89 / 280.63 | 155.38 / 169.02 | 248.81 | 293.95 / 300.31 | 160.77 / 173.39 | 337.71 |
| Talos / neutral | 318.63 / 1250.74 | 123.31 / 691.39 | 1403.09 / 409.35 | 391.95 / 406.90 | 318.27 / 395.16 | 396.05 | 421.73 / 429.62 | 323.51 / 399.58 | 513.26 | 398.66 / 412.57 | 321.27 / 397.96 | 399.41 | 426.62 / 438.12 | 327.45 / 403.38 | 515.43 |
<!-- bench:end host-jacobians -->

## Center of mass and Jacobian time derivatives

The `center_of_mass` family and the time-derivative rows of the `jacobian` family
(`articulus_benchmarks`: scalar CPU, SIMD, Pinocchio; `articulus_cuda_benchmarks`: CUDA) time
the center of mass and the time derivatives of the Jacobians, in the same runs as the rest of
the report. All numbers are ns per robot.
The rows are:

| Row | Computes | Inputs |
|---|---|---|
| `COM` | COM position | `q` |
| `COM-state` | COM position, velocity and classical acceleration | `q, v, a` |
| `COM-Jac` | the `3 x nv` COM Jacobian | `q` |
| `COM-JacDot` | its time derivative | `q, v` |
| `BodyJacDot-L` / `-W` | derivative of the target body's Jacobian, `Local` / `LocalWorldAligned` | `q, v` |
| `FrameJacDot-L` / `-W` | the same for the target frame | `q, v` |
| `JacDotTree` | poses, velocities and the joint-column caches (`compute_jacobians_time_derivative`) for every joint | `q, v` |
| `BodyJacDot-L-cached`, `FrameJacDot-L-cached`, `COM-JacDot-cached` | the queries above with the poses, velocities and both joint caches already valid (compute-only) | none |

Like the Jacobian rows, every standard row includes the kinematics (poses, and the velocity pass for
the derivatives): scalar and SIMD call the `(q, v)` overloads, and CUDA discards the cached body state
with `Batch::invalidate_body_state()` before each call. The `-cached` rows read the caches that
`JacDotTree` builds, so compare them only with each other; the cache pays off when several targets are
queried for the same state (`Body Jdot-L` with kinematics versus cached is tabulated below).

The `centroidal` family (`articulus_benchmarks` and `articulus_cuda_benchmarks`) times the nonlinear effects, the
Coriolis matrix, the centroidal quantities and their products. It has not been added to the published tables yet:

| Row | Computes | Inputs |
|---|---|---|
| `NLE`, `NLE-jvp`, `NLE-vjp` | `rnea(q, v, 0)` and its derivatives in `(q, v)` | `q, v` |
| `Gravity`, `Gravity-jvp`, `Gravity-vjp` | `g(q)` and its derivatives in `q` | `q` |
| `PE`, `KE`, `KE-grad` | the potential and kinetic energies, and the gradients of the kinetic energy | `q` or `q, v` |
| `Coriolis` | the `nv x nv` matrix | `q, v` |
| `Coriolis-jvp`, `Coriolis-vjp` | its dense derivatives in `(q, v)`, one pass each | `q, v` |
| `Coriolis-mv`, `Coriolis-tmv` | `C x` and `C^T x` without forming `C` | `q, v, x` |
| `Coriolis-mv-jvp`, `-mv-vjp`, `-tmv-jvp`, `-tmv-vjp` | their derivatives in `(q, v, x)` | `q, v, x` |
| `CMM`, `CMM-jvp`, `CMM-vjp` | centroidal momentum and its derivatives in `(q, v)`; also `A_G x` at `v = x` | `q, v` |
| `CMM-rate`, `CMM-rate-jvp`, `CMM-rate-vjp` | its time variation and derivatives in `(q, v, a)` | `q, v, a` |
| `AG` | the `6 x nv` centroidal map | `q` |
| `AG-vjp` | its gradient in `q`, one pass | `q` |
| `AG-tmv`, `AG-tmv-jvp`, `AG-tmv-vjp` | `A_G^T f` and its derivatives in `(q, f)` | `q, f` |
| `dAG` | the map's time variation | `q, v` |
| `dAG-jvp`, `dAG-vjp` | its dense derivatives in `(q, v)`, one pass each | `q, v` |
| `dAG-mv`, `dAG-tmv` | `dA_G x` and `dA_G^T f` without forming `dA_G` | `q, v, x` or `f` |
| `dAG-mv-jvp`, `-mv-vjp`, `-tmv-jvp`, `-tmv-vjp` | their derivatives in `(q, v, x or f)` | `q, v, x` or `f` |
| `Centroidal-deriv` | the four dense derivatives of the centroidal dynamics | `q, v, a` |

Pinocchio has the `NLE`, `Gravity`, `PE`, `KE`, `Coriolis`, `CMM`, `CMM-rate`, `AG`, `dAG` and `Centroidal-deriv`
rows (`nonLinearEffects`, `computeGeneralizedGravity`, `computePotentialEnergy`, `computeKineticEnergy` (no armature;
the benchmark models have none), `computeCoriolisMatrix`, `computeCentroidalMomentum`,
`computeCentroidalMomentumTimeVariation`, `computeCentroidalMap`, `computeCentroidalMapTimeVariation`,
`computeCentroidalDynamicsDerivatives`).

The `contacts` family (`articulus_benchmarks` and `articulus_cuda_benchmarks`) times the dynamics with contact forces
and the contact functions, with contacts in world axes (`add_benchmark_contacts` in `benchmarks/support/models.hpp`), so
the rows include the rotation of world-fixed forces: a point at each foot of A1 and Go2, a flat foot (a 6D wrench) at
each sole of G1 and Talos, and a point at the tool of the 7-DoF arm and Panda. Each model has 12 contact rows except the
arms (3). The contacts are never redundant: with velocity, redundant constraints conflict and the forces grow without
bound. Every robot of a batch gets the same tangents, cotangents and forces, so the rows of every backend compute the
same quantity and report the same checksum. It
has not been added to the published tables yet, and has no Pinocchio rows: Pinocchio takes contact forces as joint
wrenches that the caller computes. Its constrained-dynamics rows use the default settings (the recursive solver
unless named) and no Baumgarte references. Pinocchio's
`constraintDynamics` has no rows yet either.

| Row | Computes | Inputs |
|---|---|---|
| `RNEA-contacts`, `-jvp`, `-vjp` | `rnea` with contacts and its derivatives, `lambda` included | `q, v, a, lambda` |
| `RNEA-contacts-deriv` | `rnea_derivatives` with contacts | `q, v, a, lambda` |
| `ABA-contacts`, `-jvp`, `-vjp` | `aba` with contacts and its derivatives | `q, v, tau, lambda` |
| `Jc` | the stacked contact Jacobian | `q` |
| `JcT`, `JcT-jvp`, `JcT-vjp` | `Jc^T lambda` without `Jc`, and its derivatives in `(q, lambda)` | `q, lambda` |
| `Contact-acc`, `-jvp`, `-vjp` | the contact residual and its derivatives in `(q, v, a)` | `q, v, a` |
| `Constrained-ABA` | `constrained_aba`, recursive solver | `q, v, tau` |
| `Constrained-ABA-direct` | `constrained_aba`, direct solver | `q, v, tau` |
| `Constrained-ABA-warm` | `constrained_aba`, recursive solver with `warm_start` from the forces of the previous call (a simulation loop's steady state) | `q, v, tau` |
| `Constrained-ABA-jvp`, `-vjp`, `-deriv` | its tangent, cotangent and dense derivatives (recursive solver) | `q, v, tau` |
| `Constrained-deriv-direct` | the dense derivatives with the direct solver, whose primal comes from the same factors | `q, v, tau` |
| `Impulse` | `impulse_dynamics` with restitution 0 | `q, v` |
| `Impulse-deriv-direct` | `impulse_dynamics_derivatives` with restitution 0, direct solver | `q, v` |
| `Delassus` | the Delassus matrix `Jc M^-1 Jc^T` | `q` |

**What the Pinocchio rows are.** Pinocchio has no single-target time-variation call: its `JacDotTree`
is `computeJointJacobiansTimeVariation` (the whole tree, which also computes the Jacobians), its
`BodyJacDot` / `FrameJacDot` rows are that plus `getJointJacobianTimeVariation` /
`getFrameJacobianTimeVariation` (so they include the tree), its `-cached` rows are the getters alone,
and its `COM-JacDot` is `computeCentroidalMapTimeVariation`, which also computes the angular rows (the
linear rows are `M` times the COM Jacobian derivative, which is how the two are checked against each
other). `COM` and `COM-state` use `centerOfMass` without the subtree COMs, and `COM-Jac` uses
`jacobianCenterOfMass` without them. The benchmark loads the models with `--merge-fixed on`, so the
total mass (mass welded to the fixed universe is excluded on both sides) and every result agree. The
checksums of the scalar CPU and Pinocchio rows are computed from the outputs after timing and match
to the printed precision; use them as a sanity check that the two sides time the same quantity. They
use a one-robot state, because in the fixed state mode `v` and `a` depend on the batch size.

`--mimic constrain` runs the scalar and SIMD rows with the mimic joints enforced (there is no
Pinocchio equivalent; its mimic joints are independent joints), and `--free-floating-base on` adds a
free-flyer base to the assets on every backend.

### Center of mass (host)

<!-- bench:begin host-com -->
| Model / pose | CPU COM | SIMD COM | Pinocchio COM | CPU COM state | SIMD COM state | Pinocchio COM state |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 174.39 / 185.81 | 85.12 / 90.65 | 203.44 | 381.42 / 393.15 | 169.11 / 172.27 | 541.90 |
| A1 / neutral | 343.85 / 356.51 | 142.97 / 153.78 | 388.20 | 641.72 / 671.37 | 277.47 / 291.42 | 898.56 |
| G1 / neutral | 628.08 / 638.57 | 290.63 / 298.25 | 739.87 | 1185.91 / 1199.64 | 560.69 / 568.74 | 1796.47 |
| Go2 / neutral | 351.60 / 363.17 | 145.66 / 153.81 | 392.96 | 646.79 / 658.91 | 280.81 / 297.04 | 892.37 |
| Go2 / standing | 343.85 / 357.48 | 144.19 / 153.18 | 376.54 | 640.10 / 649.44 | 281.87 / 293.35 | 894.05 |
| Go2 / crouched | 352.05 / 365.17 | 143.78 / 152.72 | 375.37 | 651.15 / 665.94 | 285.23 / 292.32 | 891.22 |
| Panda / neutral | 227.60 / 242.05 | 101.69 / 108.16 | 274.39 | 474.32 / 487.03 | 206.49 / 212.72 | 687.90 |
| Talos / neutral | 1223.15 / 1246.10 | 552.33 / 597.12 | 1544.94 | 2197.57 / 2245.50 | 1098.55 / 1139.88 | 3498.42 |
<!-- bench:end host-com -->

### COM Jacobian and its derivative (host)

<!-- bench:begin host-com-jacobians -->
| Model / pose | CPU COM J | SIMD COM J | Pinocchio COM J | CPU COM Jdot | SIMD COM Jdot | Pinocchio COM Jdot |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 283.54 / 292.70 | 137.86 / 143.72 | 278.89 | 490.47 / 503.28 | 209.08 / 218.46 | 1016.95 |
| A1 / neutral | 510.16 / 523.13 | 231.38 / 245.79 | 528.34 | 866.18 / 882.04 | 351.44 / 374.06 | 1750.68 |
| G1 / neutral | 938.99 / 957.28 | 485.65 / 497.62 | 1024.20 | 1589.69 / 1603.30 | 717.22 / 740.35 | 3457.34 |
| Go2 / neutral | 518.92 / 532.91 | 235.21 / 246.48 | 536.33 | 879.55 / 892.52 | 360.51 / 382.89 | 1744.67 |
| Go2 / standing | 511.75 / 528.07 | 236.10 / 245.59 | 514.30 | 862.21 / 884.22 | 357.67 / 376.72 | 1740.59 |
| Go2 / crouched | 523.17 / 536.14 | 235.71 / 246.17 | 521.52 | 872.15 / 889.34 | 358.98 / 375.53 | 1742.26 |
| Panda / neutral | 364.69 / 374.22 | 164.65 / 173.10 | 388.72 | 627.70 / 646.66 | 265.28 / 282.44 | 1312.28 |
| Talos / neutral | 1844.24 / 1893.56 | 947.33 / 990.86 | 2119.06 | 3090.22 / 3154.37 | 1420.61 / 1482.83 | 6769.46 |
<!-- bench:end host-com-jacobians -->

### Jacobian time derivatives (host)

<!-- bench:begin host-jacdot -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree | CPU body Jdot-L | SIMD body Jdot-L | Pinocchio body Jdot-L | CPU body Jdot-W | SIMD body Jdot-W | Pinocchio body Jdot-W | CPU frame Jdot-L | SIMD frame Jdot-L | Pinocchio frame Jdot-L | CPU frame Jdot-W | SIMD frame Jdot-W | Pinocchio frame Jdot-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 360.71 / 362.69 | 155.08 / 159.29 | 405.27 | 495.11 / 497.90 | 218.38 / 223.18 | 658.59 | 450.39 / 451.87 | 211.74 / 214.03 | 517.64 | 508.41 / 503.95 | 219.46 / 227.72 | 674.70 | 454.04 / 455.82 | 211.43 / 219.71 | 538.04 |
| A1 / neutral | 636.88 / 635.54 | 262.38 / 281.56 | 677.65 | 526.49 / 537.46 | 256.36 / 266.33 | 793.27 | 513.10 / 516.67 | 256.66 / 264.55 | 732.37 | 534.42 / 536.84 | 257.77 / 278.10 | 1029.03 | 518.81 / 518.52 | 252.99 / 270.04 | 961.68 |
| G1 / neutral | 1144.56 / 1153.12 | 542.92 / 566.81 | 1417.21 | 948.97 / 955.81 | 512.87 / 527.98 | 1630.17 | 909.05 / 916.26 | 504.39 / 520.63 | 1504.45 | 952.02 / 962.03 | 510.59 / 537.64 | 2175.93 | 916.92 / 918.18 | 503.63 / 531.93 | 2052.59 |
| Go2 / neutral | 646.88 / 647.33 | 260.58 / 274.07 | 707.99 | 541.88 / 546.09 | 256.23 / 265.84 | 823.35 | 518.92 / 526.15 | 252.84 / 262.48 | 763.98 | 542.53 / 551.89 | 258.65 / 273.51 | 1200.50 | 529.63 / 529.64 | 254.31 / 269.85 | 1134.09 |
| Go2 / standing | 629.05 / 637.76 | 268.14 / 272.76 | 675.61 | 525.31 / 532.49 | 261.65 / 264.53 | 790.26 | 506.27 / 511.10 | 257.61 / 260.69 | 732.09 | 534.04 / 532.97 | 263.00 / 271.68 | 1161.39 | 512.27 / 514.15 | 258.27 / 270.18 | 1096.51 |
| Go2 / crouched | 646.47 / 651.00 | 265.10 / 282.71 | 679.34 | 539.03 / 547.09 | 260.94 / 267.89 | 795.76 | 525.56 / 526.19 | 257.63 / 264.00 | 735.14 | 550.49 / 548.30 | 259.09 / 273.41 | 1171.74 | 528.51 / 532.53 | 256.19 / 268.37 | 1104.64 |
| Panda / neutral | 454.02 / 454.95 | 189.04 / 197.99 | 528.90 | 595.23 / 594.63 | 257.96 / 263.81 | 816.12 | 538.26 / 540.89 | 249.52 / 255.84 | 656.37 | 600.84 / 601.93 | 258.88 / 271.43 | 976.53 | 539.34 / 546.99 | 249.02 / 262.03 | 818.80 |
| Talos / neutral | 2174.65 / 2203.12 | 1107.21 / 1160.00 | 2796.24 | 1763.71 / 1788.92 | 1002.25 / 1046.89 | 3217.84 | 1680.31 / 1700.33 | 988.48 / 1033.33 | 2995.02 | 1771.71 / 1790.08 | 1005.20 / 1070.09 | 4155.57 | 1689.74 / 1705.93 | 988.80 / 1052.05 | 3946.63 |
<!-- bench:end host-jacdot -->

### Cached Jacobian derivatives

<!-- bench:begin host-jacdot-cached -->
| Model / pose | CPU body Jdot-L | SIMD body Jdot-L | Pinocchio body Jdot-L | CPU frame Jdot-L | SIMD frame Jdot-L | Pinocchio frame Jdot-L | CPU COM Jdot | SIMD COM Jdot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 170.32 | 73.92 | 254.26 | 176.54 | 75.10 | 254.57 | 157.91 | 58.89 |
| A1 / neutral | 95.50 | 52.03 | 115.41 | 100.26 | 52.85 | 128.45 | 249.16 | 104.85 |
| G1 / neutral | 156.69 | 115.49 | 223.72 | 162.03 | 116.29 | 227.13 | 474.64 | 250.16 |
| Go2 / neutral | 97.67 | 51.37 | 115.35 | 101.99 | 52.07 | 126.45 | 248.96 | 113.28 |
| Go2 / standing | 98.62 | 51.13 | 115.51 | 102.96 | 52.90 | 126.30 | 248.01 | 109.59 |
| Go2 / crouched | 100.14 | 51.70 | 115.24 | 102.60 | 52.60 | 126.31 | 250.17 | 109.05 |
| Panda / neutral | 191.68 | 86.87 | 287.68 | 195.16 | 87.98 | 290.21 | 199.96 | 86.74 |
| Talos / neutral | 256.97 | 215.16 | 410.42 | 262.69 | 216.07 | 404.81 | 909.91 | 516.19 |
<!-- bench:end host-jacdot-cached -->

Body Jacobian derivative (local), from `(q, v)` including the kinematics versus with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 495.11 / 170.32 | 218.38 / 73.92 | 19.39 / 5.05 | 5.90 / 1.67 |
| A1 / neutral | 526.49 / 95.50 | 256.36 / 52.03 | 23.37 / 2.86 | 8.98 / 1.23 |
| G1 / neutral | 948.97 / 156.69 | 512.87 / 115.49 | 42.54 / 6.23 | 18.02 / 1.84 |
| Go2 / neutral | 541.88 / 97.67 | 256.23 / 51.37 | 23.41 / 2.86 | 8.98 / 1.23 |
| Go2 / standing | 525.31 / 98.62 | 261.65 / 51.13 | 23.42 / 2.86 | 9.00 / 1.23 |
| Go2 / crouched | 539.03 / 100.14 | 260.94 / 51.70 | 23.48 / 2.86 | 8.98 / 1.23 |
| Panda / neutral | 595.23 / 191.68 | 257.96 / 86.87 | 23.60 / 6.07 | 7.85 / 1.92 |
| Talos / neutral | 1763.71 / 256.97 | 1002.25 / 215.16 | 81.17 / 11.87 | 35.31 / 4.34 |
<!-- bench:end jacobian-derivative-cached -->

### CUDA double precision

<!-- bench:begin cuda-f64-com -->
| Model / pose | COM | COM state | COM J | COM Jdot |
|---|---:|---:|---:|---:|
| Arm / neutral | 9.08 / 51.81 | 18.03 / 74.24 | 12.79 / 88.22 | 19.88 / 96.41 |
| A1 / neutral | 14.99 / 80.62 | 30.65 / 109.48 | 21.22 / 143.14 | 35.46 / 157.64 |
| G1 / neutral | 27.61 / 143.18 | 55.79 / 184.37 | 44.35 / 256.72 | 68.39 / 279.42 |
| Go2 / neutral | 14.96 / 80.32 | 30.66 / 109.13 | 21.26 / 142.32 | 35.48 / 156.38 |
| Go2 / standing | 14.95 / 80.18 | 30.67 / 109.28 | 21.24 / 143.04 | 35.50 / 156.30 |
| Go2 / crouched | 14.97 / 81.29 | 30.65 / 109.39 | 21.45 / 142.73 | 35.51 / 156.37 |
| Panda / neutral | 11.12 / 63.36 | 23.10 / 88.31 | 15.75 / 110.95 | 26.12 / 121.53 |
| Talos / neutral | 51.33 / 256.20 | 104.71 / 321.65 | 87.44 / 466.45 | 131.49 / 509.21 |
<!-- bench:end cuda-f64-com -->

<!-- bench:begin cuda-f64-jacdot -->
| Model / pose | Tree | Body Jdot-L | Body Jdot-W | Frame Jdot-L | Frame Jdot-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 17.04 / 53.38 | 19.39 / 122.35 | 17.44 / 121.07 | 19.63 / 122.99 | 17.68 / 121.63 |
| A1 / neutral | 29.38 / 88.72 | 23.37 / 187.34 | 22.50 / 186.45 | 23.59 / 187.95 | 22.75 / 187.08 |
| G1 / neutral | 53.80 / 164.04 | 42.54 / 337.89 | 40.95 / 335.69 | 42.79 / 338.00 | 41.21 / 335.46 |
| Go2 / neutral | 29.48 / 87.95 | 23.41 / 187.22 | 22.59 / 186.71 | 23.67 / 187.42 | 22.83 / 186.90 |
| Go2 / standing | 29.46 / 88.42 | 23.42 / 187.35 | 22.59 / 185.78 | 23.66 / 187.31 | 22.83 / 186.20 |
| Go2 / crouched | 29.48 / 88.59 | 23.48 / 186.95 | 22.59 / 186.27 | 23.64 / 188.57 | 22.84 / 187.00 |
| Panda / neutral | 22.17 / 67.34 | 23.60 / 149.75 | 21.46 / 147.69 | 23.83 / 150.02 | 21.63 / 147.74 |
| Talos / neutral | 101.15 / 299.23 | 81.17 / 623.72 | 78.54 / 619.52 | 81.45 / 623.82 | 78.72 / 619.98 |
<!-- bench:end cuda-f64-jacdot -->

<!-- bench:begin cuda-f64-jacdot-cached -->
| Model / pose | Body Jdot-L cached | Frame Jdot-L cached | COM Jdot cached |
|---|---:|---:|---:|
| Arm / neutral | 1.67 | 1.75 | 2.99 |
| A1 / neutral | 1.23 | 1.31 | 6.88 |
| G1 / neutral | 1.84 | 1.93 | 15.61 |
| Go2 / neutral | 1.23 | 1.32 | 6.83 |
| Go2 / standing | 1.23 | 1.32 | 6.83 |
| Go2 / crouched | 1.23 | 1.32 | 6.84 |
| Panda / neutral | 1.92 | 2.00 | 4.88 |
| Talos / neutral | 4.34 | 4.39 | 35.13 |
<!-- bench:end cuda-f64-jacdot-cached -->

### CUDA single precision

<!-- bench:begin cuda-f32-com -->
| Model / pose | COM | COM state | COM J | COM Jdot |
|---|---:|---:|---:|---:|
| Arm / neutral | 2.84 / 27.53 | 6.53 / 38.03 | 4.12 / 43.83 | 7.04 / 47.92 |
| A1 / neutral | 4.95 / 40.46 | 11.95 / 54.41 | 8.66 / 73.49 | 12.88 / 77.60 |
| G1 / neutral | 10.99 / 70.73 | 25.09 / 92.83 | 17.58 / 135.11 | 31.01 / 147.86 |
| Go2 / neutral | 4.93 / 40.34 | 12.05 / 54.51 | 8.69 / 74.01 | 12.90 / 77.92 |
| Go2 / standing | 4.97 / 40.18 | 11.92 / 54.93 | 8.71 / 73.45 | 12.88 / 78.48 |
| Go2 / crouched | 4.95 / 40.31 | 11.99 / 54.65 | 8.83 / 74.16 | 12.91 / 78.45 |
| Panda / neutral | 3.46 / 32.56 | 8.53 / 44.10 | 5.52 / 56.12 | 9.41 / 59.62 |
| Talos / neutral | 22.07 / 129.16 | 47.57 / 162.44 | 43.20 / 247.71 | 64.66 / 269.80 |
<!-- bench:end cuda-f32-com -->

<!-- bench:begin cuda-f32-jacdot -->
| Model / pose | Tree | Body Jdot-L | Body Jdot-W | Frame Jdot-L | Frame Jdot-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 5.93 / 26.00 | 5.90 / 65.41 | 5.82 / 65.22 | 6.00 / 65.40 | 5.92 / 65.35 |
| A1 / neutral | 11.44 / 43.04 | 8.98 / 103.26 | 8.95 / 102.44 | 8.99 / 103.03 | 8.96 / 102.81 |
| G1 / neutral | 25.05 / 81.42 | 18.02 / 176.41 | 18.04 / 176.94 | 18.06 / 177.00 | 17.98 / 176.52 |
| Go2 / neutral | 11.46 / 42.75 | 8.98 / 102.82 | 9.00 / 102.32 | 9.01 / 103.01 | 8.96 / 103.00 |
| Go2 / standing | 11.33 / 42.96 | 9.00 / 102.55 | 8.98 / 102.46 | 9.03 / 102.68 | 9.01 / 102.34 |
| Go2 / crouched | 11.33 / 42.78 | 8.98 / 102.65 | 9.04 / 102.87 | 9.01 / 103.19 | 8.97 / 102.48 |
| Panda / neutral | 7.91 / 31.94 | 7.85 / 82.50 | 7.78 / 81.42 | 7.98 / 81.84 | 7.89 / 81.69 |
| Talos / neutral | 48.05 / 151.60 | 35.31 / 320.11 | 35.20 / 320.76 | 35.38 / 320.03 | 35.29 / 321.06 |
<!-- bench:end cuda-f32-jacdot -->

<!-- bench:begin cuda-f32-jacdot-cached -->
| Model / pose | Body Jdot-L cached | Frame Jdot-L cached | COM Jdot cached |
|---|---:|---:|---:|
| Arm / neutral | 1.67 | 1.75 | 2.99 |
| A1 / neutral | 1.23 | 1.31 | 6.88 |
| G1 / neutral | 1.84 | 1.93 | 15.61 |
| Go2 / neutral | 1.23 | 1.32 | 6.83 |
| Go2 / standing | 1.23 | 1.32 | 6.83 |
| Go2 / crouched | 1.23 | 1.32 | 6.84 |
| Panda / neutral | 1.92 | 2.00 | 4.88 |
| Talos / neutral | 4.34 | 4.39 | 35.13 |
<!-- bench:end cuda-f32-jacdot-cached -->

### Speed-ups

Compute-only, in the same `P / S / C64 / C32` notation as the sections below.

<!-- bench:begin speedup-com -->
| Model / pose | COM P / S / C64 / C32 | COM state P / S / C64 / C32 | COM J P / S / C64 / C32 | COM Jdot P / S / C64 / C32 |
|---|---:|---:|---:|---:|
| Arm / neutral | 1.17x / 2.05x / 19.20x / 61.30x | 1.42x / 2.26x / 21.15x / 58.37x | 0.98x / 2.06x / 22.17x / 68.81x | 2.07x / 2.35x / 24.67x / 69.70x |
| A1 / neutral | 1.13x / 2.40x / 22.93x / 69.49x | 1.40x / 2.31x / 20.94x / 53.72x | 1.04x / 2.20x / 24.04x / 58.92x | 2.02x / 2.46x / 24.42x / 67.26x |
| G1 / neutral | 1.18x / 2.16x / 22.75x / 57.15x | 1.51x / 2.12x / 21.26x / 47.27x | 1.09x / 1.93x / 21.17x / 53.42x | 2.17x / 2.22x / 23.24x / 51.26x |
| Go2 / neutral | 1.12x / 2.41x / 23.51x / 71.31x | 1.38x / 2.30x / 21.09x / 53.67x | 1.03x / 2.21x / 24.41x / 59.72x | 1.98x / 2.44x / 24.79x / 68.17x |
| Go2 / standing | 1.10x / 2.38x / 23.00x / 69.14x | 1.40x / 2.27x / 20.87x / 53.70x | 1.00x / 2.17x / 24.10x / 58.74x | 2.02x / 2.41x / 24.28x / 66.95x |
| Go2 / crouched | 1.07x / 2.45x / 23.52x / 71.13x | 1.37x / 2.28x / 21.24x / 54.29x | 1.00x / 2.22x / 24.39x / 59.25x | 2.00x / 2.43x / 24.56x / 67.54x |
| Panda / neutral | 1.21x / 2.24x / 20.46x / 65.83x | 1.45x / 2.30x / 20.54x / 55.61x | 1.07x / 2.21x / 23.15x / 66.05x | 2.09x / 2.37x / 24.03x / 66.70x |
| Talos / neutral | 1.26x / 2.21x / 23.83x / 55.42x | 1.59x / 2.00x / 20.99x / 46.19x | 1.15x / 1.95x / 21.09x / 42.69x | 2.19x / 2.18x / 23.50x / 47.80x |
<!-- bench:end speedup-com -->

<!-- bench:begin speedup-jacdot -->
| Model / pose | Tree P / S / C64 / C32 | Body Jdot-L P / S / C64 / C32 | Body Jdot-W P / S / C64 / C32 | Frame Jdot-L P / S / C64 / C32 | Frame Jdot-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.12x / 2.33x / 21.17x / 60.85x | 1.33x / 2.27x / 25.54x / 83.86x | 1.15x / 2.13x / 25.83x / 77.34x | 1.33x / 2.32x / 25.90x / 84.72x | 1.19x / 2.15x / 25.68x / 76.70x |
| A1 / neutral | 1.06x / 2.43x / 21.68x / 55.67x | 1.51x / 2.05x / 22.53x / 58.61x | 1.43x / 2.00x / 22.80x / 57.31x | 1.93x / 2.07x / 22.65x / 59.46x | 1.85x / 2.05x / 22.80x / 57.92x |
| G1 / neutral | 1.24x / 2.11x / 21.27x / 45.70x | 1.72x / 1.85x / 22.31x / 52.66x | 1.65x / 1.80x / 22.20x / 50.40x | 2.29x / 1.86x / 22.25x / 52.70x | 2.24x / 1.82x / 22.25x / 51.00x |
| Go2 / neutral | 1.09x / 2.48x / 21.94x / 56.45x | 1.52x / 2.11x / 23.15x / 60.35x | 1.47x / 2.05x / 22.98x / 57.67x | 2.21x / 2.10x / 22.92x / 60.20x | 2.14x / 2.08x / 23.20x / 59.11x |
| Go2 / standing | 1.07x / 2.35x / 21.36x / 55.50x | 1.50x / 2.01x / 22.43x / 58.35x | 1.45x / 1.97x / 22.41x / 56.39x | 2.17x / 2.03x / 22.57x / 59.14x | 2.14x / 1.98x / 22.44x / 56.87x |
| Go2 / crouched | 1.05x / 2.44x / 21.93x / 57.03x | 1.48x / 2.07x / 22.95x / 60.01x | 1.40x / 2.04x / 23.26x / 58.13x | 2.13x / 2.12x / 23.28x / 61.07x | 2.09x / 2.06x / 23.14x / 58.89x |
| Panda / neutral | 1.16x / 2.40x / 20.48x / 57.38x | 1.37x / 2.31x / 25.23x / 75.81x | 1.22x / 2.16x / 25.08x / 69.22x | 1.63x / 2.32x / 25.22x / 75.32x | 1.52x / 2.17x / 24.94x / 68.32x |
| Talos / neutral | 1.29x / 1.96x / 21.50x / 45.25x | 1.82x / 1.76x / 21.73x / 49.96x | 1.78x / 1.70x / 21.40x / 47.74x | 2.35x / 1.76x / 21.75x / 50.07x | 2.34x / 1.71x / 21.47x / 47.88x |
<!-- bench:end speedup-jacdot -->

## CUDA results (double precision)

CUDA values use 4096 robots (see "What was measured" above).
Every CUDA cell is `compute / end-to-end` in nanoseconds per robot. End-to-end
values include batch transfers and are therefore not expected to track
compute-only values when the algorithm is small or the model has many output
quantities.

### Dynamics

<!-- bench:begin cuda-f64-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 21.07 / 71.08 | 57.06 / 117.06 | 22.42 / 130.06 |
| A1 / neutral | 32.54 / 114.61 | 91.13 / 192.13 | 33.82 / 281.45 |
| G1 / neutral | 61.03 / 213.45 | 168.69 / 357.23 | 75.10 / 843.54 |
| Go2 / neutral | 32.62 / 114.35 | 91.28 / 192.08 | 33.89 / 281.87 |
| Go2 / standing | 32.62 / 114.66 | 91.23 / 192.06 | 33.90 / 282.15 |
| Go2 / crouched | 32.62 / 114.81 | 91.28 / 192.14 | 33.93 / 282.04 |
| Panda / neutral | 24.07 / 86.80 | 69.41 / 147.59 | 30.40 / 187.42 |
| Talos / neutral | 114.67 / 380.97 | 320.55 / 657.03 | 188.90 / 2767.60 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.71 / 184.39 | 0.88 / 69.66 | 9.64 / 208.59 |
| A1 / neutral | 13.84 / 283.71 | 14.78 / 701.47 | 28.72 / 910.19 |
| G1 / neutral | 24.89 / 509.06 | 30.54 / 1368.55 | 55.33 / 1744.03 |
| Go2 / neutral | 13.82 / 283.79 | 23.32 / 1014.98 | 37.04 / 1227.57 |
| Go2 / standing | 13.80 / 284.31 | 23.26 / 1017.74 | 37.05 / 1226.22 |
| Go2 / crouched | 13.78 / 283.35 | 23.27 / 1016.05 | 37.06 / 1228.66 |
| Panda / neutral | 10.41 / 218.80 | 10.04 / 466.77 | 20.48 / 630.08 |
| Talos / neutral | 45.78 / 928.63 | 46.75 / 2217.26 | 92.38 / 2900.13 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 12.17 / 125.81 | 0.63 / 62.55 | 0.64 / 62.07 | 14.94 / 128.72 | 0.62 / 66.16 | 0.64 / 64.96 |
| A1 / neutral | 19.92 / 193.92 | 8.57 / 475.34 | 0.62 / 92.32 | 25.48 / 198.20 | 8.58 / 476.54 | 0.63 / 97.30 |
| G1 / neutral | 36.24 / 344.43 | 16.39 / 969.68 | 0.64 / 158.02 | 45.90 / 348.00 | 16.40 / 966.64 | 0.64 / 167.98 |
| Go2 / neutral | 19.86 / 193.63 | 12.29 / 707.17 | 0.63 / 91.84 | 25.32 / 197.91 | 12.28 / 709.24 | 0.63 / 97.50 |
| Go2 / standing | 19.95 / 194.27 | 12.31 / 715.79 | 0.63 / 91.64 | 25.43 / 198.01 | 12.30 / 706.43 | 0.63 / 97.35 |
| Go2 / crouched | 19.85 / 193.80 | 12.29 / 705.55 | 0.63 / 91.83 | 25.33 / 198.42 | 12.28 / 709.43 | 0.63 / 97.57 |
| Panda / neutral | 15.13 / 155.36 | 5.88 / 325.67 | 0.64 / 73.44 | 19.09 / 160.18 | 5.88 / 327.15 | 0.64 / 77.27 |
| Talos / neutral | 66.48 / 641.50 | 26.19 / 1566.80 | 0.64 / 277.32 | 85.90 / 644.62 | 26.19 / 1575.17 | 0.64 / 297.22 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.48 / 48.07 | 11.13 / 114.75 | 11.63 / 115.12 | 11.39 / 114.42 | 11.91 / 115.38 |
| A1 / neutral | 4.96 / 77.51 | 5.89 / 171.00 | 6.12 / 169.72 | 6.15 / 170.53 | 6.37 / 169.80 |
| G1 / neutral | 8.55 / 142.33 | 10.89 / 305.87 | 11.32 / 306.53 | 11.15 / 306.17 | 11.56 / 306.40 |
| Go2 / neutral | 4.98 / 77.70 | 5.91 / 169.17 | 6.12 / 168.67 | 6.17 / 169.32 | 6.38 / 169.71 |
| Go2 / standing | 4.96 / 77.61 | 5.90 / 169.77 | 6.12 / 168.91 | 6.16 / 171.05 | 6.38 / 169.75 |
| Go2 / crouched | 4.95 / 77.59 | 5.91 / 169.54 | 6.12 / 169.84 | 6.17 / 169.47 | 6.39 / 169.40 |
| Panda / neutral | 3.51 / 60.16 | 12.57 / 138.75 | 13.10 / 139.36 | 12.82 / 138.73 | 13.39 / 139.41 |
| Talos / neutral | 15.37 / 257.95 | 19.51 / 558.41 | 20.27 / 559.62 | 19.76 / 563.44 | 20.52 / 561.31 |
<!-- bench:end cuda-f64-jacobians -->

## CUDA float results

The same measurements for the device kernels in single precision (`--precision
float`): the model is built in double and cast, so both precisions use identical
inertias and geometry up to rounding, and the checksums of the two runs agree. Every
cell is `compute / end-to-end` in nanoseconds per robot, 4096 robots (see
"What was measured" above). Only the CUDA
backend has a float row here: the host rows (scalar, SIMD, Pinocchio) are double, so
a "C32" speed-up below compares single-precision CUDA with double-precision CPU.

### Dynamics

<!-- bench:begin cuda-f32-dynamics -->
| Model / pose | RNEA | ABA | CRBA |
|---|---:|---:|---:|
| Arm / neutral | 5.61 / 32.80 | 40.69 / 74.15 | 8.50 / 74.37 |
| A1 / neutral | 11.58 / 55.12 | 67.28 / 120.79 | 13.77 / 149.71 |
| G1 / neutral | 26.22 / 104.96 | 127.01 / 224.68 | 33.10 / 428.94 |
| Go2 / neutral | 11.70 / 55.22 | 67.25 / 120.73 | 13.71 / 149.61 |
| Go2 / standing | 11.61 / 55.14 | 67.23 / 120.47 | 13.73 / 149.63 |
| Go2 / crouched | 11.69 / 55.13 | 67.27 / 120.65 | 13.71 / 149.81 |
| Panda / neutral | 8.41 / 41.49 | 51.30 / 92.58 | 12.57 / 102.49 |
| Talos / neutral | 51.61 / 197.07 | 241.64 / 423.19 | 84.91 / 1397.95 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.59 / 96.43 | 0.54 / 36.07 | 3.13 / 107.53 |
| A1 / neutral | 4.53 / 145.36 | 6.17 / 352.34 | 11.58 / 459.57 |
| G1 / neutral | 9.45 / 256.84 | 11.53 / 688.87 | 21.15 / 878.62 |
| Go2 / neutral | 4.52 / 145.47 | 8.65 / 510.28 | 14.03 / 619.23 |
| Go2 / standing | 4.49 / 145.18 | 8.52 / 510.98 | 14.08 / 619.46 |
| Go2 / crouched | 4.52 / 145.74 | 8.65 / 510.81 | 13.97 / 619.99 |
| Panda / neutral | 3.18 / 120.28 | 4.38 / 242.92 | 8.26 / 334.20 |
| Talos / neutral | 18.11 / 471.43 | 18.54 / 1113.79 | 36.57 / 1459.39 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 3.83 / 71.90 | 0.49 / 32.34 | 0.50 / 32.07 | 5.77 / 73.54 | 0.49 / 34.58 | 0.51 / 33.84 |
| A1 / neutral | 7.90 / 108.44 | 3.01 / 243.64 | 0.50 / 46.76 | 10.68 / 110.70 | 2.96 / 243.69 | 0.51 / 49.73 |
| G1 / neutral | 15.78 / 182.85 | 7.72 / 475.03 | 0.51 / 79.13 | 23.16 / 188.03 | 7.74 / 479.92 | 0.51 / 86.74 |
| Go2 / neutral | 7.91 / 109.17 | 5.78 / 355.36 | 0.51 / 46.74 | 10.71 / 111.74 | 5.76 / 354.99 | 0.51 / 49.55 |
| Go2 / standing | 7.93 / 108.42 | 5.78 / 355.57 | 0.51 / 46.34 | 10.72 / 111.12 | 5.75 / 355.06 | 0.51 / 49.55 |
| Go2 / crouched | 7.98 / 109.93 | 5.81 / 355.71 | 0.51 / 46.66 | 10.76 / 111.79 | 5.78 / 355.70 | 0.51 / 49.65 |
| Panda / neutral | 5.66 / 89.68 | 1.96 / 164.87 | 0.51 / 37.30 | 7.75 / 91.24 | 1.96 / 165.95 | 0.52 / 39.66 |
| Talos / neutral | 29.61 / 325.91 | 12.26 / 783.55 | 0.51 / 140.97 | 43.62 / 333.80 | 12.18 / 785.63 | 0.51 / 155.51 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.31 / 23.90 | 3.73 / 63.03 | 3.77 / 62.59 | 3.84 / 62.55 | 3.87 / 63.06 |
| A1 / neutral | 1.88 / 39.28 | 2.28 / 95.89 | 2.30 / 96.27 | 2.36 / 96.62 | 2.38 / 97.23 |
| G1 / neutral | 5.05 / 71.16 | 4.42 / 162.64 | 4.42 / 162.84 | 4.27 / 163.22 | 4.29 / 163.30 |
| Go2 / neutral | 1.89 / 39.27 | 2.28 / 95.67 | 2.30 / 96.71 | 2.37 / 95.87 | 2.38 / 96.22 |
| Go2 / standing | 1.88 / 39.11 | 2.28 / 96.58 | 2.30 / 95.93 | 2.37 / 96.12 | 2.38 / 95.74 |
| Go2 / crouched | 1.88 / 39.17 | 2.28 / 95.63 | 2.30 / 96.20 | 2.37 / 96.10 | 2.38 / 96.00 |
| Panda / neutral | 1.54 / 30.09 | 4.31 / 79.17 | 4.34 / 79.25 | 4.37 / 79.20 | 4.40 / 79.33 |
| Talos / neutral | 9.06 / 130.54 | 9.44 / 296.01 | 9.47 / 295.27 | 9.55 / 294.80 | 9.59 / 295.33 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.22x - 3.76x | 1.93x - 2.17x |
| ABA | 1.33x - 1.40x | 1.55x - 1.59x |
| CRBA | 2.22x - 2.64x | 1.75x - 1.98x |
| Forward kinematics | 2.53x - 3.36x | 1.82x - 1.98x |
| Frame poses | 1.63x - 2.73x | 1.92x - 1.99x |
| Body velocity | 2.25x - 3.17x | 1.73x - 1.97x |
| Body acceleration | 1.97x - 2.59x | 1.75x - 1.93x |
| Target frame velocity | 1.22x - 1.27x | 1.94x - 2.00x |
| Jacobian tree | 1.69x - 2.64x | 1.97x - 2.01x |
| Body Jacobian, local (with FK) | 2.07x - 2.98x | 1.75x - 1.89x |
| Frame Jacobian, local (with FK) | 2.07x - 2.96x | 1.75x - 1.91x |
<!-- bench:end cuda-precision-gain -->

## Compute-only speed-ups

The speed-up convention is:

```text
CPU scalar speed-up = Pinocchio time / Articulus CPU time
SIMD speed-up       = Articulus CPU time / Articulus SIMD time
CUDA speed-up       = Articulus CPU time / Articulus CUDA time
```

All values below use compute-only timings. A value greater than `1.00x` means
that the numerator's reference is slower. In the compact tables, `P / S / C`
means CPU scalar versus Pinocchio, SIMD versus CPU scalar, and CUDA versus CPU
scalar, respectively. End-to-end speed-ups are intentionally not mixed into
these values because transfer and copy costs are workload- and interface-
dependent.

For the `Tree` column, `P` compares the cached Pinocchio tree update with the
cached Articulus tree update. The Articulus `compute` cell reuses the body FK
already present in the workspace, while its `end-to-end` cell includes FK; the
Pinocchio tree cell reports those corresponding `full / cached` paths. This
keeps the compact speed-up table like-for-like.

### Dynamics speed-ups

<!-- bench:begin speedup-dynamics -->
| Model / pose | RNEA P / S / C64 / C32 | ABA P / S / C64 / C32 | CRBA P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.85x / 2.30x / 18.27x / 68.65x | 1.57x / 1.85x / 17.28x / 24.23x | 1.04x / 1.88x / 15.23x / 40.18x |
| A1 / neutral | 1.96x / 2.28x / 19.52x / 54.86x | 1.48x / 1.89x / 18.56x / 25.14x | 0.94x / 1.83x / 17.32x / 42.53x |
| G1 / neutral | 2.07x / 2.13x / 19.37x / 45.09x | 1.65x / 1.81x / 18.90x / 25.10x | 1.14x / 1.32x / 14.83x / 33.66x |
| Go2 / neutral | 1.89x / 2.27x / 19.69x / 54.94x | 1.48x / 1.88x / 18.56x / 25.20x | 0.94x / 1.64x / 17.15x / 42.39x |
| Go2 / standing | 1.96x / 2.24x / 19.37x / 54.41x | 1.52x / 1.84x / 18.11x / 24.58x | 0.91x / 1.61x / 17.11x / 42.23x |
| Go2 / crouched | 1.91x / 2.31x / 19.83x / 55.33x | 1.47x / 1.86x / 18.56x / 25.18x | 0.92x / 1.64x / 17.23x / 42.65x |
| Panda / neutral | 1.89x / 2.39x / 20.30x / 58.07x | 1.61x / 1.87x / 18.03x / 24.40x | 1.10x / 1.75x / 14.92x / 36.06x |
| Talos / neutral | 2.20x / 1.96x / 18.85x / 41.88x | 1.65x / 1.80x / 19.43x / 25.77x | 1.22x / 0.76x / 12.47x / 27.74x |
<!-- bench:end speedup-dynamics -->

### Derivatives speed-ups

Same columns and conventions as the dynamics table above (`P` = Pinocchio time /
Articulus CPU time, `S` = scalar CPU / SIMD, `C64` / `C32` = scalar CPU / CUDA in double /
float; above `1.00x` means the first is faster). `P` is the reciprocal of the ratio
shown in the "Analytical derivatives" section.

<!-- bench:begin speedup-derivatives -->
| Model / pose | RNEA-deriv P / S / C64 / C32 | Minv P / S / C64 / C32 | ABA-deriv P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.27x / 2.35x / 9.29x / 19.65x | 0.85x / 1.68x / 11.60x / 18.86x | 1.07x / 2.16x / 11.46x / 21.87x |
| A1 / neutral | 1.29x / 2.20x / 10.59x / 22.07x | 0.80x / 1.63x / 13.32x / 19.54x | 1.01x / 2.01x / 12.86x / 23.94x |
| G1 / neutral | 1.30x / 1.76x / 9.14x / 18.32x | 0.77x / 1.53x / 13.29x / 20.00x | 1.08x / 1.84x / 10.73x / 21.04x |
| Go2 / neutral | 1.27x / 2.23x / 10.55x / 22.04x | 0.80x / 1.62x / 13.08x / 19.24x | 1.01x / 1.99x / 12.66x / 23.46x |
| Go2 / standing | 1.28x / 2.17x / 10.38x / 21.57x | 0.80x / 1.62x / 13.01x / 19.14x | 1.01x / 2.00x / 12.62x / 23.34x |
| Go2 / crouched | 1.28x / 2.19x / 10.42x / 21.73x | 0.82x / 1.61x / 12.92x / 18.99x | 1.01x / 2.01x / 12.70x / 23.40x |
| Panda / neutral | 1.25x / 2.38x / 9.17x / 19.91x | 0.81x / 1.72x / 11.33x / 18.91x | 1.04x / 2.16x / 11.01x / 21.63x |
| Talos / neutral | 1.31x / 1.45x / 8.55x / 18.42x | 0.74x / 1.46x / 12.53x / 19.87x | 1.11x / 1.63x / 7.81x / 17.24x |
<!-- bench:end speedup-derivatives -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.23x / 1.65x / 15.06x / 50.52x | 0.73x / 4.46x / 18.59x / 30.32x | 1.26x / 1.72x / 14.39x / 44.25x |
| A1 / neutral | 1.18x / 2.15x / 19.80x / 60.46x | 0.72x / 2.83x / 20.65x / 49.47x | 0.95x / 2.26x / 19.67x / 48.79x |
| G1 / neutral | 1.24x / 1.97x / 19.09x / 50.30x | 0.83x / 2.37x / 19.60x / 51.91x | 1.03x / 2.03x / 19.33x / 50.57x |
| Go2 / neutral | 1.19x / 2.13x / 19.79x / 60.45x | 0.77x / 2.55x / 19.37x / 52.25x | 0.94x / 2.22x / 19.38x / 51.16x |
| Go2 / standing | 1.12x / 2.11x / 19.58x / 60.19x | 0.77x / 2.58x / 19.39x / 52.91x | 0.91x / 2.21x / 19.34x / 50.90x |
| Go2 / crouched | 1.14x / 2.21x / 20.05x / 61.11x | 0.76x / 2.59x / 19.41x / 52.18x | 0.93x / 2.26x / 19.41x / 51.47x |
| Panda / neutral | 1.30x / 1.89x / 16.33x / 53.52x | 0.79x / 3.34x / 19.70x / 45.17x | 1.06x / 2.25x / 17.48x / 43.33x |
| Talos / neutral | 1.42x / 1.91x / 19.74x / 49.89x | 0.86x / 2.10x / 20.57x / 51.87x | 1.18x / 1.94x / 20.27x / 51.20x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.27x / 1.86x / 16.98x / 53.87x | 5.70x / 21.44x / 27.61x | 0.88x / 5.75x / 23.11x / 29.46x | 1.43x / 2.18x / 20.53x / 53.15x | 5.66x / 21.27x / 27.16x | 0.88x / 5.82x / 23.13x / 29.26x |
| A1 / neutral | 1.11x / 2.13x / 19.59x / 49.39x | 2.27x / 21.90x / 62.41x | 0.90x / 5.81x / 22.96x / 28.46x | 1.34x / 2.25x / 20.51x / 48.95x | 2.25x / 22.15x / 64.28x | 0.90x / 5.80x / 22.87x / 28.32x |
| G1 / neutral | 1.27x / 1.97x / 19.05x / 43.75x | 1.94x / 22.44x / 47.63x | 0.88x / 5.93x / 23.05x / 29.22x | 1.53x / 2.10x / 20.33x / 40.29x | 1.95x / 22.50x / 47.67x | 0.89x / 5.72x / 22.74x / 28.72x |
| Go2 / neutral | 1.12x / 2.10x / 19.73x / 49.55x | 2.06x / 23.08x / 49.09x | 0.86x / 6.13x / 24.22x / 29.56x | 1.35x / 2.21x / 20.51x / 48.47x | 2.00x / 22.91x / 48.84x | 0.86x / 5.95x / 24.09x / 29.67x |
| Go2 / standing | 1.06x / 2.10x / 19.68x / 49.48x | 2.02x / 23.11x / 49.25x | 0.82x / 6.31x / 25.30x / 31.00x | 1.36x / 2.17x / 20.26x / 48.05x | 2.01x / 22.89x / 48.96x | 0.86x / 5.97x / 24.02x / 29.54x |
| Go2 / crouched | 1.10x / 2.13x / 19.68x / 48.94x | 2.01x / 22.92x / 48.50x | 0.86x / 5.89x / 24.06x / 29.58x | 1.35x / 2.23x / 20.52x / 48.31x | 2.01x / 22.95x / 48.79x | 0.86x / 5.97x / 24.05x / 29.62x |
| Panda / neutral | 1.27x / 1.97x / 17.35x / 46.36x | 2.31x / 21.19x / 63.64x | 0.87x / 6.05x / 23.24x / 28.84x | 1.46x / 2.21x / 19.89x / 49.02x | 2.39x / 21.16x / 63.45x | 0.87x / 6.17x / 23.29x / 28.81x |
| Talos / neutral | 1.36x / 1.84x / 19.55x / 43.90x | 1.91x / 22.53x / 48.13x | 0.86x / 5.81x / 23.64x / 29.87x | 1.63x / 1.89x / 19.93x / 39.25x | 1.91x / 22.52x / 48.40x | 0.86x / 6.02x / 23.71x / 29.92x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.03x / 5.16x / 25.27x / 47.78x | 0.98x / 1.72x / 20.13x / 59.98x | 1.12x / 1.80x / 20.82x / 64.27x | 0.95x / 1.74x / 20.27x / 60.08x | 1.11x / 1.78x / 20.56x / 63.28x |
| A1 / neutral | 1.14x / 4.50x / 19.28x / 50.73x | 0.92x / 1.69x / 22.35x / 57.72x | 0.99x / 1.79x / 23.23x / 61.85x | 0.86x / 1.73x / 22.38x / 58.41x | 1.00x / 1.77x / 22.50x / 60.26x |
| G1 / neutral | 1.26x / 3.55x / 19.89x / 33.67x | 0.94x / 1.36x / 20.36x / 50.17x | 1.11x / 1.41x / 20.71x / 53.03x | 0.92x / 1.37x / 20.25x / 52.84x | 1.07x / 1.44x / 20.96x / 56.52x |
| Go2 / neutral | 1.14x / 4.50x / 19.30x / 50.91x | 0.86x / 1.78x / 23.56x / 61.08x | 0.98x / 1.82x / 23.79x / 63.28x | 0.82x / 1.81x / 23.46x / 60.99x | 0.94x / 1.84x / 23.66x / 63.34x |
| Go2 / standing | 1.15x / 4.45x / 19.25x / 50.83x | 0.91x / 1.64x / 22.19x / 57.45x | 0.99x / 1.69x / 22.48x / 59.85x | 0.88x / 1.67x / 22.07x / 57.22x | 0.96x / 1.70x / 22.18x / 59.40x |
| Go2 / crouched | 1.11x / 4.63x / 19.97x / 52.60x | 0.88x / 1.72x / 22.86x / 59.27x | 0.99x / 1.77x / 23.26x / 61.88x | 0.86x / 1.74x / 22.77x / 59.18x | 0.96x / 1.78x / 23.04x / 61.76x |
| Panda / neutral | 1.06x / 4.75x / 21.42x / 48.89x | 0.91x / 1.79x / 21.83x / 63.74x | 1.17x / 1.82x / 22.06x / 66.63x | 0.91x / 1.77x / 21.44x / 62.85x | 1.15x / 1.83x / 21.96x / 66.74x |
| Talos / neutral | 1.28x / 2.58x / 20.73x / 35.17x | 1.01x / 1.23x / 20.09x / 41.50x | 1.22x / 1.30x / 20.80x / 44.53x | 1.00x / 1.24x / 20.18x / 41.73x | 1.21x / 1.30x / 20.79x / 44.49x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.85x - 2.20x | 1.96x - 2.39x | 18.27x - 20.30x | 41.88x - 68.65x |
| ABA | 1.47x - 1.65x | 1.80x - 1.89x | 17.28x - 19.43x | 24.23x - 25.77x |
| CRBA | 0.91x - 1.22x | 0.76x - 1.88x | 12.47x - 17.32x | 27.74x - 42.65x |
| Forward kinematics | 1.12x - 1.42x | 1.65x - 2.21x | 15.06x - 20.05x | 49.89x - 61.11x |
| Frame poses | 0.72x - 0.86x | 2.10x - 4.46x | 18.59x - 20.65x | 30.32x - 52.91x |
| FK + frames | 0.91x - 1.26x | 1.72x - 2.26x | 14.39x - 20.27x | 43.33x - 51.47x |
| Body velocity | 1.06x - 1.36x | 1.84x - 2.13x | 16.98x - 19.73x | 43.75x - 53.87x |
| Target frame velocity | 0.82x - 0.90x | 5.75x - 6.31x | 22.96x - 25.30x | 28.46x - 31.00x |
| Body acceleration | 1.34x - 1.63x | 1.89x - 2.25x | 19.89x - 20.53x | 39.25x - 53.15x |
| Target frame acceleration | 0.86x - 0.90x | 5.72x - 6.17x | 22.74x - 24.09x | 28.32x - 29.92x |
| Jacobian tree (cached) | 1.03x - 1.28x | 2.58x - 5.16x | 19.25x - 25.27x | 33.67x - 52.60x |
| Body Jacobian, local (with FK) | 0.86x - 1.01x | 1.23x - 1.79x | 20.09x - 23.56x | 41.50x - 63.74x |
| Body Jacobian, world (with FK) | 0.98x - 1.22x | 1.30x - 1.82x | 20.71x - 23.79x | 44.53x - 66.63x |
| Frame Jacobian, local (with FK) | 0.82x - 1.00x | 1.24x - 1.81x | 20.18x - 23.46x | 41.73x - 62.85x |
| Frame Jacobian, world (with FK) | 0.94x - 1.21x | 1.30x - 1.84x | 20.56x - 23.66x | 44.49x - 66.74x |
| RNEA derivatives | 1.25x - 1.31x | 1.45x - 2.38x | 8.55x - 10.59x | 18.32x - 22.07x |
| Mass-matrix inverse | 0.74x - 0.85x | 1.46x - 1.72x | 11.33x - 13.32x | 18.86x - 20.00x |
| ABA derivatives | 1.01x - 1.11x | 1.63x - 2.16x | 7.81x - 12.86x | 17.24x - 23.94x |
<!-- bench:end speedup-ranges -->

## SIMD batch-size scaling (single core)

The main report fixes the SIMD batch at 32 robots. This section shows what
happens away from that point. It is a separate, single-threaded measurement:
Go2 in the neutral pose, one SIMD workspace with one thread pinned to one core,
SIMD compute-only time per robot, on the same machine as above (Intel Core
i7-10700K: 32 KB L1d and 256 KB L2 per core, 16 MB shared L3). The table is
produced by `scripts/benchmarks/batch_sweep.py` and is not part of the
generated blocks above, so regenerate it separately. "vs 32" is the change
relative to the 32-robot row.

| Robots | RNEA ns/robot | vs 32 | ABA ns/robot | vs 32 |
|---:|---:|---:|---:|---:|
| 8 | 285.7 | -2% | 856.3 | -4% |
| 32 | 291.0 | +0% | 895.9 | +0% |
| 128 | 304.3 | +5% | 951.5 | +6% |
| 512 | 309.5 | +6% | 968.4 | +8% |
| 1024 | 317.2 | +9% | 1010.0 | +13% |
| 2048 | 343.3 | +18% | 1138.4 | +27% |
| 4096 | 406.3 | +40% | 1219.5 | +36% |
| 16384 | 499.5 | +72% | 1261.7 | +41% |
| 65536 | 511.4 | +76% | 1284.3 | +43% |

Time per robot is flat up to a few hundred robots (within 6-8% of the 32-robot
value at 512) and then rises; by 65,536 robots RNEA and ABA are both roughly
40-75% slower per robot than at 32, with the 4,096-65,536 range not resolved
precisely by this snapshot for the reasons above. SIMD is therefore best used
with a few dozen to a few hundred robots per workspace; thousands of robots are
what CUDA is for.

What this measurement does and does not show:

- **Cause.** The scratch touched per packed group is tens of kilobytes for a 13-body
  robot, and each group has its own slice, so the total working set outgrows the
  cache as the batch grows. A throwaway single-threaded prototype (not part of the
  library) in which every group reused one small scratch slice removed most of the
  increase up to 16,384 robots (ABA about 950 ns, RNEA about 334 ns per robot, against
  about 1,296 and 440 ns for the library before the scratch resizing below). That
  points at scratch traffic rather than at the input and output arrays. Fusing the
  transform pass into the dynamics pass, on its own, changed nothing.
- **What is left.** At 65,536 robots the prototype still ended 9% (ABA) and 22%
  (RNEA) above its 32-robot time. Some of the RNEA remainder depended on the batch
  size being a power of two (354 ns at 65,636 robots against 426 ns at 65,536),
  which is consistent with the coordinate-major input arrays being a power-of-two
  stride apart; the streaming cost of those arrays was not separated from that.
- **Scratch sizing.** The per-body articulated-body scratch is sized by each
  joint's degrees of freedom. Before that change ABA measured about 1,300-1,360 ns
  per robot at 16,384-65,536 robots, roughly 9-11% higher than in the table.
- **Threads.** Only the single-threaded case was measured here.
- **Since this table.** Dynamics scratch is now held once per worker, so these rows
  overstate the rise. [Per-robot parameters](#per-robot-parameters) has newer numbers
  for up to 2,048 robots, with one core and with eight workers.

## Per-robot parameters

Each robot can have its own inertias and gravity, uploaded after the model is built. These numbers cover
the sizes each backend targets: SIMD up to 2,048 robots and CUDA up to 8,192. They compare three variants
on the same machine: the *baseline* (`c6fccfe`, before this feature existed), the current code without
uploads (*shared*), and the current code after uploading the model's own values (*per-robot*). Rounds
interleave the variants and each row keeps its fastest of three, for G1, Talos and Talos with constrained
mimics. SIMD rows use one pinned core or eight workers on eight cores. Measured on 2026-11-01.

Shared results match the baseline to rounding: `double` checksums differ by at most 7e-16 relative, except
the finite-difference row (1e-8), and `float` by at most 5e-7. These checks use 64 robots on SIMD and 1,024
on CUDA. Per-robot and shared runs agree exactly on SIMD. CUDA plain ABA uses a separate kernel for shared
parameters, which changes a few `float` checksums by at most 4e-8 relative.

### How it works

- **Compact inertias.** Each body stores 10 numbers (mass, center of mass, six inertia entries), and the
  algorithms rebuild the spatial inertia when they read it. The same storage serves shared parameters.
- **Per-worker scratch.** Dynamics scratch (forces, articulated inertias) is held once per worker and
  reused across packed groups, so it stays in that worker's cache whatever the batch size.
- **One job per group.** Transforms and dynamics run in the same job, so the thread pool wakes once per
  call and a group's kinematics are still in cache when its dynamics run.

### Time

Nanoseconds per robot in `double`, as baseline / shared / per-robot. The per-robot values come from a
separate run, so small differences from shared are within the spread between runs.

SIMD, eight workers:

| Algorithm | G1, 1,024 | Talos, 1,024 | G1, 2,048 | Talos, 2,048 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 303 / 257 / 255 | 1,426 / 463 / 470 | 748 / 247 / 246 | 2,020 / 462 / 468 |
| ABA JVP | 508 / 450 / 468 | 2,048 / 835 / 852 | 955 / 439 / 450 | 2,377 / 827 / 831 |
| ABA VJP | 620 / 559 / 531 | 2,074 / 986 / 974 | 1,018 / 543 / 508 | 2,391 / 976 / 957 |
| RNEA | 122 / 102 / 103 | 217 / 182 / 186 | 127 / 98 / 100 | 635 / 178 / 183 |
| RNEA VJP | 334 / 307 / 297 | 593 / 546 / 524 | 333 / 294 / 274 | 924 / 526 / 514 |
| ABA derivatives | 2,710 / 1,175 / 1,194 | 12,317 / 8,156 / 8,273 | 3,326 / 2,051 / 2,040 | 15,218 / 12,559 / 12,644 |

CUDA:

| Algorithm | G1, 4,096 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: |
| ABA | 168 / 168 / 182 | 318 / 318 / 345 | 284 / 296 / 334 |
| ABA JVP | 304 / 303 / 308 | 583 / 582 / 591 | 498 / 502 / 510 |
| ABA VJP | 301 / 302 / 307 | 581 / 582 / 592 | 507 / 511 / 517 |
| RNEA | 61 / 61 / 63 | 114 / 115 / 117 | 87 / 86 / 86 |
| RNEA VJP | 145 / 146 / 149 | 274 / 276 / 282 | 213 / 214 / 217 |

Median change of shared against the baseline in `double`, across G1, Talos and Talos with mimics:

| Family | SIMD, 1 core, 64 | SIMD, 1 core, 2,048 | SIMD, 8 workers, 64 | SIMD, 8 workers, 1,024-2,048 | CUDA, 4,096-8,192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamics | -3.2% | -14.6% | -29.5% | -34.9% | +0.2% |
| Derivatives | -1.8% | -4.0% | -8.9% | -20.8% | +0.3% |
| JVP | -3.2% | -14.2% | -21.0% | -51.2% | +0.3% |
| VJP | -1.4% | -12.4% | -17.6% | -31.6% | +0.4% |
| Center of mass | -0.2% | -0.5% | -5.4% | -0.4% | +0.0% |

`float` gains less on SIMD with eight workers at 1,024-2,048 robots (-9% to -16%, outside center of mass),
because its data is half the size. Its CUDA medians stay within 0.2%. The serial CPU medians stay within
about 1%, apart from the noisier runs with eight cores busy.

Median cost of per-robot parameters against shared, with the extremes in brackets:

| Family | SIMD, 8 workers, `double` | SIMD, 8 workers, `float` | CUDA, `double` | CUDA, `float` |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | +1.1% [-7, +11] | +0.6% [-16, +13] | +0.8% [-0.3, +13] | +0.8% [-8, +24] |
| Derivatives | +1.0% [-13, +8] | -0.0% [-10, +5] | +0.2% [-0.1, +0.6] | +0.6% [-1, +1] |
| JVP | +1.6% [-5, +6] | +1.5% [-0.5, +5] | +0.9% [+0.1, +2] | +4.3% [+1.6, +9] |
| VJP | -2.3% [-9, +1] | -0.3% [-4, +7] | +1.7% [+0.9, +3] | +5.3% [+1.8, +9] |
| Center of mass | +6.2% [-13, +68] | +1.5% [-16, +37] | +8.5% [+1.5, +22] | +12.5% [+6, +29] |

Negative SIMD values are measurement spread, because per-robot runs do slightly more work.

Shared rows that got slower than the baseline:

- **SIMD center of mass queries** at 1,024-2,048 robots on eight workers, by up to +34%. The cause was
  not isolated.
- **Talos `float` CRBA** at 1,024 robots on eight workers, by +25%.
- **Talos+mimic `double` CRBA** on one core, by +12% to +15%, though this row varies by up to 20% between
  runs of one binary.
- **CUDA `float` RNEA**, by +6% at 4,096 robots (2-4 ns) and +2% at 8,192. The cause was not isolated.
- **CUDA `double` plain ABA**, by +3% to +4% on G1 and Talos at 8,192 robots.

Per-robot rows that cost more than the tables suggest:

- **CUDA `double` plain ABA.** It costs +8% to +13% over shared on G1 and Talos at 4,096 and 8,192 robots.
  The cause was not isolated. Shared parameters avoid it with a separate kernel, while `float`, the mimic
  kernel and ABA VJP and JVP do not show it.
- **CUDA `float` small kernels.** RNEA costs +7% to +10% (3-4 ns per robot on Talos) and the mass-matrix
  product +13% to +24% (3-6 ns).
- **SIMD center of mass.** Talos COM at 2,048 robots and eight workers takes about twice the shared time
  (151 → 305 ns). Reading 88 B for each of 45 bodies at the 32 GB/s this machine measures would take about
  124 ns, close to the 154 ns added. Heavier algorithms do not show this.

Two more limits apply to both variants:

- **Talos CRBA with eight workers at 256 robots is bimodal.** It lands near 550 or near 1,100 ns per robot
  from run to run.
- **Full derivatives still slow with batch size.** ABA derivatives on Talos go from 3,561 ns per robot at
  64 robots to 12,545 ns at 2,048 with eight workers. ABA VJP goes from 1,231 to 982 ns over the same range.

### Armature, damping and friction

Values on a model are shared by all robots, with one number per velocity coordinate and no per-robot memory. Uploads
hold one number per coordinate and robot for each kind: armature, damping, and two for friction. ABA, RNEA and ABA VJP
in `double`, in nanoseconds per robot, for a model with none of them, armature only, all three on the model, and all
three uploaded per robot:

| Case | Algorithm | None | Armature | All, on the model | All, per robot |
| --- | --- | ---: | ---: | ---: | ---: |
| Talos, SIMD, 8 workers, 2,048 | RNEA | 175 | 182 | 184 | 210 |
| | ABA | 480 | 501 | 506 | 493 |
| | ABA VJP | 883 | 842 | 917 | 868 |
| Talos, CUDA, 8,192 | RNEA | 87 | 92 | 96 | 97 |
| | ABA | 304 | 304 | 307 | 323 |
| | ABA VJP | 477 | 481 | 487 | 512 |
| G1, CUDA, 8,192 | RNEA | 47 | 49 | 51 | 53 |
| | ABA | 159 | 159 | 160 | 168 |
| | ABA VJP | 249 | 251 | 257 | 267 |

The CUDA rows keep the fastest of eight interleaved rounds. The SIMD rows come from one run of six rounds per column, so
their differences of a few percent are near the noise. A model with none of them pays only for a pointer check.
`--joint-dynamics on`, with or without `--parameters per-robot`, runs any benchmark with these values.

### Memory

Nothing is allocated until the first upload, and `clear_parameter_overrides()` frees it again.

| Per robot | `double` | `float` |
| --- | ---: | ---: |
| Inertia data, per body | 88 B | 44 B |
| Gravity | 24 B | 12 B |

Inertia and gravity together for 4,096 robots in `double`, relative to the batch's own memory:

| Model | Bodies | Inertia + gravity | SIMD batch | SIMD | CUDA batch | CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm | 8 | 2.8 MB | 31 MB | +9.1% | 132 MB | +2.2% |
| Panda | 10 | 3.5 MB | 57 MB | +6.2% | 120 MB | +2.9% |
| A1 | 13 | 4.6 MB | 79 MB | +5.8% | 174 MB | +2.6% |
| Go2 | 13 | 4.6 MB | 95 MB | +4.8% | 182 MB | +2.5% |
| G1 | 24 | 8.3 MB | 151 MB | +5.5% | 374 MB | +2.2% |
| Talos | 45 | 15.6 MB | 268 MB | +5.8% | 938 MB | +1.7% |

### Uploads

Uploading inertias to all 4,096 robots, after the allocating first upload, in `double`:

| Model | SIMD | CUDA |
| --- | ---: | ---: |
| arm | 2.5 ms | 1.7 ms |
| Go2 | 3.4 ms | 2.3 ms |
| G1 | 7.2 ms | 5.8 ms |
| Talos | 17.9 ms | 15.6 ms |

The first upload takes 3.4-21.2 ms on SIMD and 3.2-20.3 ms on CUDA. Uploading to 256 robots takes
0.2-1.1 ms on SIMD and 1.6-1.9 ms on CUDA. The first gravity upload takes under 0.3 ms.

## Interpretation

The main conclusions from this snapshot are (every range is taken from the
generated tables above; see the variability summary for how much a single cell can
be trusted):

- Two implementation-level optimizations, independent of the CRBA work
  described below, shape several of these results.
  A static-axis specialization skips the general axis-angle rotation formula
  for one-DoF revolute and continuous-rotation joints whose axis is exactly
  `X`/`Y`/`Z`-aligned (every revolute joint in every asset in this report
  qualifies); every backend's kinematics context now dispatches through it. It
  is the main reason forward kinematics closed most of the gap to Pinocchio
  (below), and RNEA, ABA, and the from-`q` Jacobian rows got a smaller
  collateral speed-up, because they build the same per-body transform through
  the same shared kinematics pass. A second change computes the ABA
  articulated-inertia kernels exploiting their symmetry, without changing
  results; it is a few percent on CPU/SIMD and, disproportionately, up to
  about 14% on CUDA in single precision (see "What single precision buys on
  the GPU"). Neither change touches frame-pose propagation, body/frame
  velocity or acceleration assembly, or the cached-pose Jacobian rows.
- SIMD reduces compute time per robot relative to a single scalar call by
  2.0-2.4x for RNEA, 1.8-1.9x for ABA, 1.7-2.2x for forward kinematics and
  2.1-4.5x for frame poses, and by 1.2-1.8x for target Jacobians when both
  include the support-path FK. CRBA is the exception: 0.76-1.88x, because the
  scalar CPU CRBA uses hand-vectorized 6x6 kernels that are hard to beat on the
  deepest tree (see the CRBA section). Well under the four lanes
  of a double pack is expected, because these kernels are memory-heavy. Two
  rows exceed the lane count: the cached Jacobian tree (2.6-5.2x) and the
  roughly 15 ns target-frame velocity and acceleration queries (5.7-6.3x).
  They do so little work per robot that the scalar call is dominated by fixed
  per-call cost, so those ratios are not a throughput statement.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing for dynamics is 12.5-20.3x lower per robot than one
  scalar CPU robot in double precision (RNEA 18.3-20.3x, ABA 17.3-19.4x, CRBA
  12.5-17.3x) and 24-69x lower in single precision (RNEA 41.9-68.7x, ABA
  24.2-25.8x, CRBA 27.7-42.7x), at 4096 robots (this snapshot's CUDA batch size
  - see "What was measured" above). Across all measured operations (dynamics,
  kinematics, and Jacobians) the range widens to 12.5-25.3x in double
  precision and 24.2-68.7x in single precision. The gain from single precision
  over double on the same CUDA kernel is far from uniform (see "What single
  precision buys on the GPU" above): 2.5-3.4x for forward kinematics, 2.2-3.8x
  for RNEA, 2.2-2.6x for CRBA, 1.3-1.4x for ABA, and only 1.2-1.3x for the
  target-frame queries.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the scalar Pinocchio reference for RNEA (1.85-2.20x)
  and ABA (1.47-1.65x) and for the kinematics operations that do real per-body
  work: forward kinematics (1.12-1.42x), body velocity (1.06-1.36x), and body
  acceleration (1.34-1.63x) are all ahead. CRBA (0.91-1.22x) is the closest of
  the three dynamics algorithms: the scalar CPU version is 6-9% behind
  Pinocchio on A1 and Go2 and ahead on the other models; see the CRBA section for the
  reference-convention correction behind these numbers, and
  [docs/crba_performance_investigation.md](crba_performance_investigation.md)
  for what changed. Target-frame velocity/acceleration queries (0.82-0.90x)
  remain behind Pinocchio - they are the smallest, most fixed-cost-dominated
  operations in the suite - as are the local-frame target Jacobians computed
  from q (0.82-1.01x), while the world-aligned ones are level or ahead
  (0.94-1.22x). Frame poses are behind (0.72-0.86x); frame-pose cells are
  small in absolute magnitude and among the noisier comparisons in this
  report (see the variability summary above). The topology caveat above
  matters for all of these comparisons, and a fair optimization comparison should
  also run both implementations with the same fixed-joint policy and, ideally, with a
  controlled frequency governor. Pinocchio has no batched rows: it is a single-robot
  scalar reference (Eigen may still vectorize inside one robot, which is not the
  same thing as packing robots across lanes).
- The analytical derivatives (`P` in the derivatives speed-up table and the ranges
  above) are ahead of Pinocchio for RNEA derivatives (1.25-1.31x) and for the fused ABA
  derivatives (1.01-1.11x: level on the small quadrupeds, 8-11% faster on G1 and
  Talos), and behind for the standalone mass-matrix inverse (0.74-0.85x, i.e. 1.18-1.35x
  slower); see the "Analytical derivatives" section, where the same data is shown as
  Articulus / Pinocchio time. The SIMD batch backend is 1.5-2.4x faster per robot than
  the scalar CPU (Talos, the deepest tree, at the low end; the scratch per packed robot
  is several hundred KB) and, with the SIMD Minv, ahead of Pinocchio's `computeMinverse`
  on every model. CUDA is 8-13x (double) and 17-24x (float) faster than the scalar CPU
  at 4096 robots.
- The SIMD run in this report is intentionally single-threaded at 32 robots
  (the operating point the "SIMD batch-size scaling (single core)" section above
  studies); moving between 16 and 32 changes the per-robot cost only modestly (see
  that section). A threaded-SIMD study should still vary robot count,
  packed width, and worker count; it should report both throughput and the cost of
  scheduling/thread startup.

## Cross-library comparisons

These tables come from the Python scripts in `scripts/benchmarks/` (see "Running the
benchmark executables directly" below for what each one does), not from the C++ runs above,
and they are kept apart from the main tables for four reasons:

- **Timed from Python.** Every cell, Articulus included, crosses a Python binding, so an
  Articulus cell here is slower than the matching C++ cell above by the binding cost
  ("Python overhead" below).
- **Batch-size sweeps.** Bard, frax and GRiD are built for large batches, so the scripts sweep from
  1 to 4096 robots instead of the fixed 32 (SIMD) and 4096 (CUDA) of the main tables.
- **Modes differ by library.** Bard, frax and Articulus are timed compute-only (results stay
  on the device); GRiD's NumPy handle always returns host arrays, so GRiD is compared with Articulus's
  end-to-end time (the compute-only Articulus time is given for context).
- **Their own states.** Every robot at the neutral configuration with random `v`, `a`, `tau`,
  on G1 and Go2 only (Bard and frax do not support the mimic joints of Panda and Talos; GRiD's
  shipped configurations are G1 and Go2). Every run also checks the two libraries' outputs
  against each other (all checks passed), but their checksums are not comparable with the
  main tables'.

Each cell is a single run (`--warmup 50 --iterations 200` for Bard, frax and GRiD, `20 + 100`
for the backward comparison; GRiD's backward pass is timed at 1, 16, 64, 256, 1024 and
4096 robots), in nanoseconds per robot, written `other / Articulus
(other / Articulus)`: above 1x means Articulus is faster. Snapshot: 2026-10-30, the
machine of the main report, Bard 0.4.3, GRiD (`grid-rbd`) 0.6.0, PyTorch 2.14.1, single
Articulus SIMD thread (`--threads 1`) and single PyTorch CPU thread (`--torch-threads 1`).
The frax tables are from 2026-11-07, the same machine, frax 0.2.0, JAX and `jaxlib` 0.12.0.1
(`jax-cuda12-plugin`), with JAX's CPU backend on one thread (frax's recommended `XLA_FLAGS`).
frax's own paper timed its CPU results with JAX 0.4.30, and its source notes that JAX versions
before 0.4.32 were faster on the CPU, so its CPU cells may be pessimistic for frax.
Regenerate them with `make_tables.py --compare DIR --doc docs/benchmarks.md
--cross-library-tex docs/implementation/benchmark_cross_library.tex`, where `DIR` holds the
scripts' `--csv` files; the second option also updates the summary in the implementation guide.

### Bard

Bard's PyTorch implementation is compared with Articulus's SIMD batch on the CPU and with
the CUDA batch on the GPU, for a frame Jacobian (`head_link` on G1, `FL_foot` on Go2), RNEA,
ABA and CRBA.

Articulus is faster in every cell but one: at 4096 robots on the CPU, Bard's G1 Jacobian
in double precision is 0.7x. Bard pays a PyTorch dispatch cost per call that a batch
amortizes, so the CPU gap shrinks from a few hundred times at one robot to 16-82x for the
dynamics algorithms at 4096 robots (0.7-4.3x for the Jacobian). On the GPU, Articulus is
8.5-58x faster at 4096 robots and up to 121x at small batches.

#### Go2 (float)

<!-- bench:begin compare-bard-go2-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 133811 / 1057 (126.5x) | 502715 / 8449 (59.5x) | 738980 / 2355 (313.8x) | 2036958 / 30155 (67.6x) | 1789411 / 4821 (371.2x) | 6459144 / 53445 (120.9x) | 777522 / 1973 (394.0x) | 2995270 / 35892 (83.5x) |
| 16 | 9515 / 107 (88.5x) | 29287 / 541 (54.2x) | 51687 / 205 (252.2x) | 133916 / 2015 (66.5x) | 144023 / 517 (278.6x) | 413963 / 3965 (104.4x) | 67706 / 259 (261.8x) | 199641 / 2356 (84.7x) |
| 32 | 4796 / 95.2 (50.4x) | 14617 / 280 (52.3x) | 30493 / 179 (170.5x) | 67506 / 1042 (64.8x) | 83430 / 494 (169.0x) | 208881 / 3584 (58.3x) | 45878 / 253 (181.7x) | 99412 / 1223 (81.3x) |
| 64 | 2827 / 75.1 (37.6x) | 7164 / 140 (51.1x) | 21858 / 171 (127.9x) | 33700 / 524 (64.3x) | 54094 / 498 (108.6x) | 104542 / 1790 (58.4x) | 26981 / 210 (128.6x) | 49270 / 614 (80.3x) |
| 128 | 1482 / 67.7 (21.9x) | 3641 / 72.0 (50.6x) | 14564 / 156 (93.2x) | 17111 / 269 (63.7x) | 37416 / 458 (81.7x) | 52219 / 905 (57.7x) | 19724 / 221 (89.3x) | 24923 / 314 (79.3x) |
| 256 | 949 / 65.8 (14.4x) | 1817 / 36.2 (50.2x) | 12260 / 154 (79.5x) | 8521 / 135 (63.0x) | 31849 / 452 (70.4x) | 26532 / 455 (58.3x) | 16230 / 225 (72.1x) | 12376 / 160 (77.4x) |
| 1024 | 529 / 97.9 (5.4x) | 462 / 8.1 (56.9x) | 11929 / 152 (78.3x) | 2094 / 30.1 (69.5x) | 29413 / 458 (64.2x) | 6603 / 103 (64.0x) | 15395 / 249 (61.9x) | 3161 / 34.4 (92.0x) |
| 2048 | 428 / 83.7 (5.1x) | 230 / 3.9 (58.4x) | 11773 / 151 (77.9x) | 1059 / 15.2 (69.6x) | 30429 / 452 (67.4x) | 3341 / 81.4 (41.0x) | 17589 / 249 (70.8x) | 1550 / 17.5 (88.4x) |
| 4096 | 377 / 87.4 (4.3x) | 113 / 2.2 (51.6x) | 12423 / 151 (82.3x) | 531 / 11.4 (46.7x) | 30937 / 484 (63.9x) | 1621 / 66.7 (24.3x) | 18107 / 273 (66.3x) | 782 / 13.6 (57.7x) |
<!-- bench:end compare-bard-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-bard-go2-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 134124 / 997 (134.5x) | 464077 / 16325 (28.4x) | 610564 / 2343 (260.5x) | 2006585 / 79770 (25.2x) | 1766797 / 4752 (371.8x) | 6217424 / 149856 (41.5x) | 773926 / 2079 (372.2x) | 2981772 / 73641 (40.5x) |
| 16 | 9223 / 138 (66.8x) | 27255 / 1041 (26.2x) | 52030 / 348 (149.5x) | 128730 / 5237 (24.6x) | 147767 / 943 (156.8x) | 396027 / 10425 (38.0x) | 75080 / 405 (185.2x) | 189613 / 4885 (38.8x) |
| 32 | 4809 / 118 (40.8x) | 13601 / 551 (24.7x) | 30704 / 309 (99.4x) | 64842 / 2728 (23.8x) | 84096 / 916 (91.8x) | 199116 / 6741 (29.5x) | 41402 / 374 (110.6x) | 94464 / 2616 (36.1x) |
| 64 | 2644 / 111 (23.8x) | 6878 / 244 (28.2x) | 19641 / 297 (66.2x) | 32299 / 1222 (26.4x) | 54069 / 922 (58.6x) | 99664 / 2937 (33.9x) | 27152 / 369 (73.6x) | 47657 / 1145 (41.6x) |
| 128 | 1472 / 122 (12.1x) | 3593 / 122 (29.5x) | 14460 / 296 (48.9x) | 16284 / 600 (27.1x) | 38822 / 917 (42.3x) | 50228 / 1478 (34.0x) | 20577 / 405 (50.8x) | 23919 / 579 (41.3x) |
| 256 | 954 / 128 (7.5x) | 1760 / 61.4 (28.7x) | 12465 / 300 (41.5x) | 8172 / 302 (27.0x) | 33145 / 902 (36.8x) | 25643 / 742 (34.6x) | 18989 / 419 (45.3x) | 12095 / 292 (41.5x) |
| 1024 | 615 / 141 (4.4x) | 446 / 15.1 (29.6x) | 16104 / 300 (53.7x) | 2110 / 75.3 (28.0x) | 34168 / 894 (38.2x) | 6332 / 205 (30.8x) | 18890 / 607 (31.1x) | 3003 / 73.1 (41.1x) |
| 2048 | 499 / 168 (3.0x) | 234 / 7.8 (30.1x) | 14244 / 298 (47.7x) | 1018 / 45.6 (22.3x) | 36402 / 980 (37.1x) | 3209 / 126 (25.4x) | 20504 / 402 (51.1x) | 1513 / 44.6 (33.9x) |
| 4096 | 458 / 166 (2.8x) | 109 / 6.3 (17.4x) | 15199 / 340 (44.8x) | 521 / 40.5 (12.9x) | 36167 / 1085 (33.3x) | 1683 / 97.0 (17.3x) | 20276 / 702 (28.9x) | 1200 / 35.1 (34.2x) |
<!-- bench:end compare-bard-go2-double -->

#### G1 (float)

<!-- bench:begin compare-bard-g1-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56012 / 929 (60.3x) | 161953 / 6365 (25.4x) | 960447 / 3675 (261.4x) | 3042489 / 54080 (56.3x) | 2825438 / 8503 (332.3x) | 10364833 / 97622 (106.2x) | 1866995 / 3253 (573.9x) | 7253704 / 80749 (89.8x) |
| 16 | 3818 / 99.7 (38.3x) | 10496 / 398 (26.4x) | 79365 / 334 (237.9x) | 197804 / 3638 (54.4x) | 234565 / 913 (257.0x) | 680232 / 7977 (85.3x) | 154078 / 524 (293.9x) | 475270 / 5257 (90.4x) |
| 32 | 1891 / 79.9 (23.7x) | 5224 / 204 (25.7x) | 46487 / 302 (154.0x) | 100554 / 1951 (51.6x) | 134539 / 893 (150.7x) | 343330 / 6744 (50.9x) | 88286 / 511 (172.8x) | 238749 / 2774 (86.1x) |
| 64 | 987 / 74.8 (13.2x) | 2695 / 102 (26.4x) | 30168 / 293 (102.9x) | 50417 / 1012 (49.8x) | 84499 / 860 (98.2x) | 170344 / 2944 (57.9x) | 55457 / 554 (100.1x) | 119959 / 1227 (97.8x) |
| 128 | 571 / 70.4 (8.1x) | 1342 / 45.4 (29.6x) | 22006 / 290 (75.9x) | 25418 / 444 (57.3x) | 58935 / 857 (68.8x) | 85754 / 1489 (57.6x) | 37749 / 595 (63.5x) | 59984 / 621 (96.6x) |
| 256 | 372 / 78.7 (4.7x) | 657 / 22.7 (28.9x) | 18207 / 293 (62.2x) | 12627 / 226 (55.9x) | 47470 / 853 (55.7x) | 42924 / 750 (57.2x) | 29382 / 644 (45.6x) | 29996 / 313 (95.8x) |
| 1024 | 189 / 128 (1.5x) | 164 / 5.7 (28.9x) | 19622 / 288 (68.2x) | 3161 / 56.2 (56.2x) | 45338 / 857 (52.9x) | 10796 / 223 (48.5x) | 28448 / 792 (35.9x) | 7503 / 90.5 (82.9x) |
| 2048 | 164 / 136 (1.2x) | 84.9 / 2.9 (29.1x) | 18783 / 300 (62.6x) | 1581 / 39.4 (40.1x) | 45351 / 895 (50.7x) | 5369 / 154 (34.8x) | 29602 / 797 (37.1x) | 3800 / 51.4 (73.9x) |
| 4096 | 141 / 131 (1.1x) | 41.9 / 1.7 (25.0x) | 19174 / 316 (60.7x) | 835 / 26.0 (32.1x) | 44532 / 1034 (43.1x) | 2726 / 126 (21.6x) | 29630 / 932 (31.8x) | 1930 / 33.0 (58.5x) |
<!-- bench:end compare-bard-g1-float -->

#### G1 (double)

<!-- bench:begin compare-bard-g1-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 53499 / 903 (59.2x) | 172401 / 9584 (18.0x) | 955549 / 3666 (260.6x) | 3230480 / 169613 (19.0x) | 2841127 / 8173 (347.6x) | 10752820 / 293343 (36.7x) | 1932760 / 3327 (581.0x) | 7485677 / 172048 (43.5x) |
| 16 | 3691 / 137 (27.0x) | 10513 / 609 (17.3x) | 80786 / 675 (119.7x) | 198224 / 8766 (22.6x) | 241397 / 1810 (133.4x) | 680299 / 17455 (39.0x) | 161706 / 951 (170.1x) | 468907 / 9599 (48.8x) |
| 32 | 1923 / 115 (16.7x) | 5231 / 284 (18.4x) | 47791 / 596 (80.2x) | 102553 / 4538 (22.6x) | 139732 / 1850 (75.5x) | 336510 / 11125 (30.2x) | 93056 / 939 (99.0x) | 248911 / 5248 (47.4x) |
| 64 | 1060 / 114 (9.3x) | 2638 / 143 (18.5x) | 31422 / 570 (55.1x) | 50923 / 2263 (22.5x) | 90471 / 1737 (52.1x) | 175808 / 5561 (31.6x) | 57995 / 993 (58.4x) | 117570 / 2625 (44.8x) |
| 128 | 609 / 132 (4.6x) | 1296 / 72.1 (18.0x) | 22911 / 576 (39.8x) | 25002 / 1141 (21.9x) | 63206 / 1738 (36.4x) | 84331 / 2795 (30.2x) | 40105 / 1246 (32.2x) | 59209 / 1327 (44.6x) |
| 256 | 398 / 168 (2.4x) | 654 / 36.1 (18.1x) | 20156 / 565 (35.6x) | 12472 / 574 (21.7x) | 54836 / 1756 (31.2x) | 42344 / 1404 (30.2x) | 30907 / 1415 (21.8x) | 29481 / 664 (44.4x) |
| 1024 | 209 / 148 (1.4x) | 167 / 8.9 (18.7x) | 19727 / 564 (35.0x) | 3094 / 173 (17.9x) | 50236 / 2027 (24.8x) | 10708 / 393 (27.2x) | 32455 / 1117 (29.1x) | 7269 / 194 (37.5x) |
| 2048 | 174 / 152 (1.1x) | 81.8 / 4.7 (17.4x) | 22644 / 687 (33.0x) | 1575 / 95.0 (16.6x) | 51930 / 2157 (24.1x) | 5288 / 239 (22.2x) | 34705 / 1763 (19.7x) | 3702 / 105 (35.3x) |
| 4096 | 150 / 220 (0.7x) | 40.7 / 4.8 (8.5x) | 23044 / 787 (29.3x) | 817 / 60.8 (13.4x) | 55399 / 2270 (24.4x) | 2651 / 169 (15.7x) | 37884 / 2333 (16.2x) | 2023 / 75.2 (26.9x) |
<!-- bench:end compare-bard-g1-double -->


### frax

frax's JAX implementation (`jax.jit` of `jax.vmap`) is compared with Articulus's SIMD batch
on the CPU and with the CUDA batch on the GPU, for RNEA, forward dynamics (the ABA columns;
frax solves CRBA's mass matrix instead), CRBA, and the VJPs of RNEA and forward dynamics,
where frax differentiates its primal with `jax.vjp`.

Articulus is faster in every CPU cell, 3.3-7.1x for the dynamics at one robot and 5.9-14x at
4096 robots, and further ahead on the VJPs (12-50x at 4096 robots), where frax's `jax.vjp`
replays its dense, mask-based primal backwards while Articulus runs one analytical reverse
pass. On the GPU the two are close at small batches, and frax is ahead in 36 of the 180 CUDA
cells: forward dynamics and its VJP from 1 to 256 robots (0.7-0.9x), and, on G1 in double
precision, CRBA at one robot and the RNEA VJP at 1-32 robots (0.8-0.9x). frax computes forward dynamics as batched dense matrix products and a
dense Cholesky solve, one XLA program over the whole batch, which spreads each robot's work
over many GPU threads, while Articulus runs one robot per thread. From 1024 robots Articulus is
ahead in every cell, by 1.4-13x at 4096 robots. Some frax CPU cells do not follow the batch
size smoothly (Go2 float forward dynamics is 4458 ns at 256 robots and 18281 ns at 1024), which
is XLA's CPU code for that shape; each cell is a single run.

#### Go2 (float)

<!-- bench:begin compare-frax-go2-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14204 / 2429 (5.8x) | 70434 / 35958 (2.0x) | 18828 / 4921 (3.8x) | 107084 / 78668 (1.4x) | 12824 / 1811 (7.1x) | 60449 / 31594 (1.9x) | 51567 / 5389 (9.6x) | 123754 / 74164 (1.7x) | 56132 / 8869 (6.3x) | 181361 / 148979 (1.2x) |
| 16 | 3363 / 225 (15.0x) | 4325 / 2344 (1.8x) | 5649 / 497 (11.4x) | 6490 / 5790 (1.1x) | 4206 / 223 (18.9x) | 3969 / 2072 (1.9x) | 18963 / 512 (37.1x) | 8216 / 5010 (1.6x) | 23942 / 932 (25.7x) | 11866 / 10649 (1.1x) |
| 32 | 3056 / 189 (16.2x) | 2251 / 1223 (1.8x) | 5231 / 476 (11.0x) | 3377 / 4177 (0.8x) | 4070 / 197 (20.7x) | 2034 / 1047 (1.9x) | 16655 / 435 (38.3x) | 4515 / 2715 (1.7x) | 21368 / 845 (25.3x) | 6463 / 6904 (0.9x) |
| 64 | 2993 / 177 (16.9x) | 1203 / 619 (1.9x) | 5063 / 436 (11.6x) | 1775 / 2082 (0.9x) | 3731 / 179 (20.9x) | 1053 / 526 (2.0x) | 16794 / 402 (41.8x) | 2496 / 1395 (1.8x) | 21549 / 805 (26.8x) | 3310 / 3468 (1.0x) |
| 128 | 2865 / 160 (17.9x) | 634 / 316 (2.0x) | 5151 / 432 (11.9x) | 910 / 1055 (0.9x) | 3641 / 236 (15.4x) | 535 / 268 (2.0x) | 27770 / 371 (74.9x) | 1465 / 723 (2.0x) | 24815 / 773 (32.1x) | 1841 / 1770 (1.0x) |
| 256 | 2543 / 164 (15.5x) | 342 / 159 (2.2x) | 4458 / 425 (10.5x) | 488 / 530 (0.9x) | 2891 / 183 (15.8x) | 287 / 133 (2.2x) | 33491 / 376 (89.0x) | 780 / 363 (2.1x) | 47230 / 762 (62.0x) | 1042 / 888 (1.2x) |
| 1024 | 1901 / 166 (11.4x) | 114 / 40.2 (2.8x) | 18281 / 429 (42.6x) | 170 / 148 (1.1x) | 1866 / 232 (8.0x) | 99.7 / 33.6 (3.0x) | 23620 / 379 (62.3x) | 261 / 95.8 (2.7x) | 47932 / 773 (62.0x) | 359 / 247 (1.5x) |
| 2048 | 1695 / 158 (10.7x) | 76.5 / 27.3 (2.8x) | 10833 / 420 (25.8x) | 122 / 98.0 (1.2x) | 1962 / 233 (8.4x) | 67.5 / 17.3 (3.9x) | 20669 / 366 (56.4x) | 188 / 60.5 (3.1x) | 34118 / 751 (45.4x) | 279 / 153 (1.8x) |
| 4096 | 1706 / 155 (11.0x) | 65.0 / 18.5 (3.5x) | 3583 / 429 (8.3x) | 108 / 77.2 (1.4x) | 2044 / 232 (8.8x) | 58.5 / 13.6 (4.3x) | 15000 / 364 (41.2x) | 155 / 41.4 (3.7x) | 18613 / 758 (24.6x) | 242 / 113 (2.1x) |
<!-- bench:end compare-frax-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-frax-go2-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13932 / 2157 (6.5x) | 89751 / 81330 (1.1x) | 16598 / 4550 (3.6x) | 223274 / 178558 (1.3x) | 12064 / 1845 (6.5x) | 80164 / 64606 (1.2x) | 34674 / 5472 (6.3x) | 182762 / 177786 (1.0x) | 49609 / 8533 (5.8x) | 353604 / 340437 (1.0x) |
| 16 | 3715 / 360 (10.3x) | 5785 / 5370 (1.1x) | 6237 / 919 (6.8x) | 9525 / 12673 (0.8x) | 5105 / 335 (15.3x) | 5203 / 4243 (1.2x) | 12356 / 867 (14.3x) | 12259 / 11767 (1.0x) | 17224 / 1648 (10.5x) | 19073 / 23446 (0.8x) |
| 32 | 3866 / 346 (11.2x) | 3265 / 2846 (1.1x) | 6245 / 882 (7.1x) | 5101 / 7586 (0.7x) | 5360 / 341 (15.7x) | 2788 / 2265 (1.2x) | 12324 / 801 (15.4x) | 6577 / 6348 (1.0x) | 16874 / 1588 (10.6x) | 9882 / 13275 (0.7x) |
| 64 | 3416 / 312 (10.9x) | 1763 / 1422 (1.2x) | 6117 / 877 (7.0x) | 2674 / 3805 (0.7x) | 4712 / 439 (10.7x) | 1616 / 1141 (1.4x) | 11789 / 758 (15.6x) | 3826 / 3193 (1.2x) | 15999 / 1532 (10.4x) | 5570 / 6673 (0.8x) |
| 128 | 3419 / 308 (11.1x) | 1131 / 718 (1.6x) | 6046 / 854 (7.1x) | 1621 / 1917 (0.8x) | 4280 / 354 (12.1x) | 1030 / 578 (1.8x) | 11633 / 727 (16.0x) | 2403 / 1617 (1.5x) | 15020 / 1516 (9.9x) | 3514 / 3375 (1.0x) |
| 256 | 3122 / 296 (10.6x) | 699 / 360 (1.9x) | 5500 / 853 (6.4x) | 999 / 963 (1.0x) | 3760 / 416 (9.0x) | 659 / 291 (2.3x) | 10624 / 748 (14.2x) | 1798 / 810 (2.2x) | 13916 / 1505 (9.2x) | 2498 / 1698 (1.5x) |
| 1024 | 2567 / 303 (8.5x) | 439 / 98.4 (4.5x) | 4642 / 847 (5.5x) | 542 / 269 (2.0x) | 2548 / 339 (7.5x) | 386 / 72.6 (5.3x) | 10093 / 719 (14.0x) | 1090 / 233 (4.7x) | 13324 / 1486 (9.0x) | 1429 / 472 (3.0x) |
| 2048 | 2582 / 302 (8.6x) | 404 / 56.4 (7.2x) | 6213 / 872 (7.1x) | 501 / 154 (3.2x) | 2879 / 466 (6.2x) | 357 / 44.7 (8.0x) | 12008 / 727 (16.5x) | 920 / 125 (7.4x) | 16073 / 1507 (10.7x) | 1283 / 263 (4.9x) |
| 4096 | 3226 / 301 (10.7x) | 352 / 39.2 (9.0x) | 8446 / 839 (10.1x) | 483 / 112 (4.3x) | 3917 / 503 (7.8x) | 348 / 33.8 (10.3x) | 14646 / 725 (20.2x) | 913 / 85.9 (10.6x) | 18658 / 1498 (12.5x) | 1258 / 185 (6.8x) |
<!-- bench:end compare-frax-go2-double -->

#### G1 (float)

<!-- bench:begin compare-frax-g1-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16326 / 3589 (4.5x) | 107306 / 71786 (1.5x) | 25776 / 7893 (3.3x) | 143216 / 164870 (0.9x) | 14375 / 3094 (4.6x) | 104701 / 80826 (1.3x) | 73682 / 8237 (8.9x) | 204655 / 131211 (1.6x) | 96106 / 14639 (6.6x) | 268562 / 284621 (0.9x) |
| 16 | 5517 / 384 (14.4x) | 6612 / 4161 (1.6x) | 11372 / 901 (12.6x) | 9769 / 11205 (0.9x) | 8191 / 476 (17.2x) | 6290 / 4560 (1.4x) | 42800 / 874 (49.0x) | 13842 / 9259 (1.5x) | 53636 / 1670 (32.1x) | 18581 / 20560 (0.9x) |
| 32 | 5626 / 332 (17.0x) | 3582 / 2279 (1.6x) | 11546 / 843 (13.7x) | 5224 / 7773 (0.7x) | 8032 / 580 (13.9x) | 3304 / 2372 (1.4x) | 40149 / 772 (52.0x) | 7339 / 5470 (1.3x) | 113972 / 1542 (73.9x) | 9802 / 13160 (0.7x) |
| 64 | 5073 / 328 (15.5x) | 1892 / 1150 (1.6x) | 10867 / 829 (13.1x) | 2658 / 3891 (0.7x) | 7151 / 466 (15.3x) | 1681 / 1209 (1.4x) | 38926 / 751 (51.8x) | 3953 / 2769 (1.4x) | 145988 / 1508 (96.8x) | 5263 / 6658 (0.8x) |
| 128 | 4604 / 307 (15.0x) | 997 / 587 (1.7x) | 8978 / 805 (11.1x) | 1385 / 1974 (0.7x) | 5253 / 525 (10.0x) | 877 / 611 (1.4x) | 79781 / 710 (112.3x) | 2222 / 1423 (1.6x) | 112488 / 1445 (77.9x) | 2877 / 3393 (0.8x) |
| 256 | 4515 / 323 (14.0x) | 547 / 298 (1.8x) | 8533 / 830 (10.3x) | 764 / 989 (0.8x) | 4644 / 564 (8.2x) | 468 / 308 (1.5x) | 57210 / 735 (77.9x) | 1217 / 712 (1.7x) | 105739 / 1496 (70.7x) | 1625 / 1698 (1.0x) |
| 1024 | 3214 / 305 (10.6x) | 190 / 83.6 (2.3x) | 20854 / 807 (25.8x) | 316 / 289 (1.1x) | 3666 / 678 (5.4x) | 176 / 80.2 (2.2x) | 40390 / 708 (57.1x) | 461 / 228 (2.0x) | 59653 / 1459 (40.9x) | 679 / 506 (1.3x) |
| 2048 | 3191 / 313 (10.2x) | 146 / 52.3 (2.8x) | 7610 / 806 (9.4x) | 262 / 181 (1.4x) | 4048 / 676 (6.0x) | 140 / 51.2 (2.7x) | 35735 / 708 (50.5x) | 349 / 126 (2.8x) | 44430 / 1487 (29.9x) | 547 / 300 (1.8x) |
| 4096 | 3626 / 300 (12.1x) | 137 / 33.6 (4.1x) | 10992 / 800 (13.7x) | 242 / 139 (1.7x) | 4560 / 773 (5.9x) | 140 / 32.8 (4.3x) | 34898 / 699 (49.9x) | 329 / 83.7 (3.9x) | 47301 / 1443 (32.8x) | 535 / 217 (2.5x) |
<!-- bench:end compare-frax-g1-float -->

#### G1 (double)

<!-- bench:begin compare-frax-g1-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17022 / 3486 (4.9x) | 145361 / 147364 (1.0x) | 26591 / 7796 (3.4x) | 293529 / 379401 (0.8x) | 15803 / 3032 (5.2x) | 132394 / 163935 (0.8x) | 63536 / 8034 (7.9x) | 303286 / 327076 (0.9x) | 78098 / 14451 (5.4x) | 486659 / 660705 (0.7x) |
| 16 | 7365 / 647 (11.4x) | 9651 / 9870 (1.0x) | 13519 / 1680 (8.0x) | 19076 / 24051 (0.8x) | 10772 / 1160 (9.3x) | 9006 / 9465 (1.0x) | 28712 / 1540 (18.6x) | 20123 / 22344 (0.9x) | 38423 / 3085 (12.5x) | 36174 / 44204 (0.8x) |
| 32 | 6696 / 646 (10.4x) | 5172 / 5253 (1.0x) | 13142 / 1663 (7.9x) | 9869 / 14170 (0.7x) | 10126 / 958 (10.6x) | 5027 / 5202 (1.0x) | 25275 / 1470 (17.2x) | 11302 / 11956 (0.9x) | 36041 / 3011 (12.0x) | 19873 / 25108 (0.8x) |
| 64 | 6716 / 599 (11.2x) | 3030 / 2628 (1.2x) | 12452 / 1609 (7.7x) | 5462 / 7096 (0.8x) | 8071 / 1065 (7.6x) | 2809 / 2613 (1.1x) | 25486 / 1423 (17.9x) | 6541 / 5991 (1.1x) | 34096 / 2947 (11.6x) | 11257 / 12549 (0.9x) |
| 128 | 6119 / 602 (10.2x) | 1805 / 1326 (1.4x) | 11021 / 1599 (6.9x) | 3174 / 3579 (0.9x) | 6688 / 1175 (5.7x) | 1722 / 1318 (1.3x) | 23696 / 1404 (16.9x) | 4463 / 3020 (1.5x) | 31942 / 2922 (10.9x) | 7203 / 6331 (1.1x) |
| 256 | 5039 / 626 (8.0x) | 1280 / 666 (1.9x) | 9585 / 1638 (5.9x) | 2081 / 1808 (1.2x) | 5103 / 1335 (3.8x) | 1129 / 657 (1.7x) | 21695 / 1490 (14.6x) | 3318 / 1511 (2.2x) | 30406 / 3027 (10.0x) | 4872 / 3291 (1.5x) |
| 1024 | 4685 / 608 (7.7x) | 863 / 201 (4.3x) | 9934 / 1612 (6.2x) | 1526 / 503 (3.0x) | 5453 / 935 (5.8x) | 824 / 194 (4.3x) | 26213 / 1415 (18.5x) | 2088 / 458 (4.6x) | 40592 / 2925 (13.9x) | 3454 / 922 (3.7x) |
| 2048 | 5805 / 596 (9.7x) | 768 / 107 (7.2x) | 16414 / 1601 (10.3x) | 1371 / 282 (4.9x) | 7101 / 1883 (3.8x) | 786 / 104 (7.5x) | 32478 / 1402 (23.2x) | 2050 / 247 (8.3x) | 45424 / 2924 (15.5x) | 3385 / 502 (6.7x) |
| 4096 | 8554 / 602 (14.2x) | 748 / 68.8 (10.9x) | 18792 / 1596 (11.8x) | 1360 / 202 (6.7x) | 12173 / 1340 (9.1x) | 768 / 75.0 (10.2x) | 36804 / 1404 (26.2x) | 2043 / 156 (13.1x) | 51391 / 2909 (17.7x) | 3357 / 338 (9.9x) |
<!-- bench:end compare-frax-g1-double -->


### GRiD

GRiD's generated CUDA kernels (`register_robot` with `algorithm_list` restricted to the four
algorithms, floating base, Pinocchio output convention) against the Articulus CUDA batch,
for RNEA, ABA, CRBA and the mass-matrix inverse. GRiD validates single precision; its double
precision build is marked alpha upstream.

The two libraries trade places with the batch size. GRiD's generated kernels parallelize
inside each robot, so at 1-256 robots they are faster than Articulus, which runs one robot
per thread and leaves most of the GPU idle at small batches (Articulus/GRiD 0.2-0.8x for
ABA, CRBA and Minv, 0.3-1.4x for RNEA). At 4096 robots Articulus is ahead: 3.0-4.1x for
RNEA, 1.6-3.7x for ABA and 2.8-3.6x for Minv. CRBA is level (1.0-1.1x). Articulus's
compute-only column shows how much of its end-to-end time is the download.

#### Go2 (float)

<!-- bench:begin compare-grid-go2-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40704 / 42547 (1.0x) | 29960 | 59172 / 107928 (0.5x) | 96975 | 27163 / 61968 (0.4x) | 50453 | 68768 / 195124 (0.4x) | 186389 |
| 16 | 2624 / 2707 (1.0x) | 2006 | 3763 / 7531 (0.5x) | 6817 | 2048 / 4294 (0.5x) | 3240 | 4903 / 13665 (0.4x) | 12627 |
| 32 | 1405 / 1408 (1.0x) | 1095 | 1883 / 5399 (0.3x) | 5005 | 1143 / 2383 (0.5x) | 1678 | 2871 / 9323 (0.3x) | 8553 |
| 64 | 748 / 714 (1.0x) | 520 | 990 / 2640 (0.4x) | 2445 | 760 / 1372 (0.6x) | 844 | 1887 / 4962 (0.4x) | 4291 |
| 128 | 432 / 399 (1.1x) | 270 | 559 / 1482 (0.4x) | 1274 | 571 / 883 (0.6x) | 430 | 1445 / 2608 (0.6x) | 2192 |
| 256 | 271 / 199 (1.4x) | 134 | 321 / 688 (0.5x) | 629 | 489 / 618 (0.8x) | 215 | 1131 / 1540 (0.7x) | 1131 |
| 1024 | 187 / 66.5 (2.8x) | 34.0 | 222 / 215 (1.0x) | 178 | 357 / 389 (0.9x) | 53.7 | 1027 / 654 (1.6x) | 331 |
| 2048 | 169 / 46.0 (3.7x) | 19.0 | 193 / 136 (1.4x) | 109 | 311 / 310 (1.0x) | 33.1 | 1341 / 468 (2.9x) | 193 |
| 4096 | 155 / 37.7 (4.1x) | 13.7 | 175 / 109 (1.6x) | 83.9 | 300 / 284 (1.1x) | 20.7 | 1141 / 410 (2.8x) | 137 |
<!-- bench:end compare-grid-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-grid-go2-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 45202 / 99159 (0.5x) | 88229 | 118650 / 265474 (0.4x) | 253952 | 35278 / 115723 (0.3x) | 111758 | 93533 / 389625 (0.2x) | 377237 |
| 16 | 3111 / 5930 (0.5x) | 5172 | 7713 / 16414 (0.5x) | 15552 | 2613 / 8112 (0.3x) | 6598 | 7218 / 29124 (0.2x) | 27926 |
| 32 | 1679 / 3172 (0.5x) | 2782 | 3539 / 9904 (0.4x) | 9505 | 1609 / 4641 (0.3x) | 3593 | 4170 / 17268 (0.2x) | 15824 |
| 64 | 814 / 1594 (0.5x) | 1384 | 1788 / 4975 (0.4x) | 4766 | 1183 / 2736 (0.4x) | 1800 | 2881 / 8893 (0.3x) | 8049 |
| 128 | 515 / 836 (0.6x) | 704 | 1076 / 2528 (0.4x) | 2380 | 974 / 1707 (0.6x) | 908 | 2393 / 4877 (0.5x) | 4071 |
| 256 | 364 / 446 (0.8x) | 359 | 997 / 1284 (0.8x) | 1195 | 857 / 1265 (0.7x) | 457 | 2102 / 2884 (0.7x) | 2099 |
| 1024 | 282 / 144 (2.0x) | 88.5 | 740 / 387 (1.9x) | 334 | 635 / 681 (0.9x) | 129 | 2520 / 1180 (2.1x) | 618 |
| 2048 | 263 / 103 (2.5x) | 54.7 | 662 / 235 (2.8x) | 189 | 627 / 604 (1.0x) | 69.8 | 2228 / 872 (2.6x) | 346 |
| 4096 | 256 / 84.1 (3.0x) | 37.8 | 649 / 174 (3.7x) | 127 | 578 / 544 (1.1x) | 50.4 | 2266 / 722 (3.1x) | 229 |
<!-- bench:end compare-grid-go2-double -->

#### G1 (float)

<!-- bench:begin compare-grid-g1-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50447 / 73051 (0.7x) | 64312 | 94115 / 183216 (0.5x) | 164661 | 37795 / 139143 (0.3x) | 128811 | 84560 / 352531 (0.2x) | 353665 |
| 16 | 3345 / 4227 (0.8x) | 3524 | 6021 / 11343 (0.5x) | 10287 | 3147 / 8577 (0.4x) | 6583 | 7130 / 30819 (0.2x) | 26953 |
| 32 | 1622 / 2494 (0.7x) | 1889 | 2792 / 8744 (0.3x) | 7897 | 1927 / 5103 (0.4x) | 3576 | 4432 / 19047 (0.2x) | 18363 |
| 64 | 897 / 1210 (0.7x) | 1002 | 1461 / 4204 (0.3x) | 4018 | 1358 / 2977 (0.5x) | 1830 | 3330 / 9786 (0.3x) | 8932 |
| 128 | 539 / 624 (0.9x) | 495 | 865 / 2133 (0.4x) | 2005 | 1152 / 1942 (0.6x) | 900 | 2788 / 5449 (0.5x) | 4410 |
| 256 | 395 / 330 (1.2x) | 249 | 570 / 1059 (0.5x) | 973 | 1029 / 1443 (0.7x) | 445 | 2519 / 3330 (0.8x) | 2322 |
| 1024 | 294 / 111 (2.6x) | 63.6 | 411 / 343 (1.2x) | 298 | 753 / 844 (0.9x) | 132 | 2390 / 1437 (1.7x) | 721 |
| 2048 | 272 / 86.0 (3.2x) | 44.0 | 398 / 223 (1.8x) | 182 | 710 / 737 (1.0x) | 70.8 | 2528 / 1075 (2.4x) | 414 |
| 4096 | 262 / 66.6 (3.9x) | 28.7 | 394 / 182 (2.2x) | 143 | 690 / 675 (1.0x) | 44.1 | 3171 / 913 (3.5x) | 285 |
<!-- bench:end compare-grid-g1-float -->

#### G1 (double)

<!-- bench:begin compare-grid-g1-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58731 / 170019 (0.3x) | 158024 | 188866 / 371615 (0.5x) | 405277 | 43868 / 212794 (0.2x) | 213819 | 113413 / 664065 (0.2x) | 644824 |
| 16 | 3852 / 10333 (0.4x) | 9621 | 12004 / 24104 (0.5x) | 23629 | 4134 / 16459 (0.3x) | 13153 | 9986 / 53740 (0.2x) | 50811 |
| 32 | 1907 / 5295 (0.4x) | 4863 | 5542 / 14785 (0.4x) | 14348 | 2855 / 9982 (0.3x) | 7377 | 6961 / 30878 (0.2x) | 28662 |
| 64 | 1086 / 2686 (0.4x) | 2460 | 2903 / 7607 (0.4x) | 7230 | 2365 / 5593 (0.4x) | 3592 | 5673 / 16531 (0.3x) | 14259 |
| 128 | 790 / 1390 (0.6x) | 1292 | 1674 / 3790 (0.4x) | 3598 | 2009 / 3831 (0.5x) | 1791 | 5048 / 9460 (0.5x) | 7532 |
| 256 | 535 / 732 (0.7x) | 616 | 1159 / 2031 (0.6x) | 1872 | 1728 / 2449 (0.7x) | 893 | 4566 / 5791 (0.8x) | 4138 |
| 1024 | 443 / 279 (1.6x) | 199 | 1062 / 621 (1.7x) | 554 | 1470 / 1570 (0.9x) | 270 | 5377 / 2477 (2.2x) | 1163 |
| 2048 | 440 / 177 (2.5x) | 102 | 982 / 367 (2.7x) | 293 | 1389 / 1434 (1.0x) | 138 | 5317 / 1923 (2.8x) | 661 |
| 4096 | 434 / 144 (3.0x) | 64.8 | 946 / 282 (3.4x) | 211 | 1368 / 1365 (1.0x) | 99.6 | 6072 / 1691 (3.6x) | 453 |
<!-- bench:end compare-grid-g1-double -->


### GRiD backward pass

GRiD-torch's autograd backward pass (which forms the dense per-robot Jacobian and contracts
it with the cotangent) against Articulus's matrix-free `aba_vjp`/`rnea_vjp` on the CUDA batch
and the SIMD batch, with an all-ones cotangent. The GRiD time replays only the backward
kernels (the forward graph is built once, untimed).

Articulus's matrix-free products are ahead at every batch size: 1.2-6.9x for ABA and
2.1-11x for RNEA, end-to-end against GRiD-torch's backward call. The single-threaded SIMD
column is given for scale: up to a few hundred robots it beats both GPU paths.

#### Go2 (float)

<!-- bench:begin compare-grid-backward-go2-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1177352 / 188752 (6.2x) | 158839 | 11887 | 1000705 / 90664 (11.0x) | 60757 | 6775 |
| 16 | 75802 / 22307 (3.4x) | 11189 | 1209 | 63086 / 6287 (10.0x) | 4407 | 541 |
| 64 | 18660 / 8876 (2.1x) | 3787 | 1072 | 17049 / 1798 (9.5x) | 1267 | 429 |
| 256 | 4310 / 1737 (2.5x) | 967 | 1027 | 4001 / 523 (7.6x) | 326 | 408 |
| 1024 | 1219 / 674 (1.8x) | 290 | 1039 | 1035 / 202 (5.1x) | 83.7 | 446 |
| 4096 | 775 / 279 (2.8x) | 158 | 1244 | 345 / 162 (2.1x) | 39.7 | 440 |
<!-- bench:end compare-grid-backward-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-grid-backward-go2-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1051153 / 434501 (2.4x) | 406560 | 12094 | 913665 / 210742 (4.3x) | 183205 | 6937 |
| 16 | 67109 / 29547 (2.3x) | 27644 | 2146 | 59309 / 13908 (4.3x) | 12098 | 960 |
| 64 | 17261 / 8549 (2.0x) | 7931 | 1986 | 14792 / 3910 (3.8x) | 3306 | 818 |
| 256 | 4264 / 2307 (1.8x) | 2023 | 1979 | 3686 / 1114 (3.3x) | 840 | 795 |
| 1024 | 1792 / 766 (2.3x) | 574 | 2095 | 1089 / 440 (2.5x) | 244 | 812 |
| 4096 | 1499 / 380 (3.9x) | 209 | 2362 | 864 / 262 (3.3x) | 87.8 | 919 |
<!-- bench:end compare-grid-backward-go2-double -->

#### G1 (float)

<!-- bench:begin compare-grid-backward-g1-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1285943 / 262811 (4.9x) | 375071 | 18478 | 979151 / 133005 (7.4x) | 103798 | 9626 |
| 16 | 84361 / 20049 (4.2x) | 27774 | 1871 | 64984 / 9591 (6.8x) | 7688 | 853 |
| 64 | 20340 / 6975 (2.9x) | 6359 | 1795 | 17280 / 5284 (3.3x) | 3059 | 746 |
| 256 | 4844 / 2501 (1.9x) | 1624 | 1766 | 4224 / 1186 (3.6x) | 936 | 728 |
| 1024 | 2762 / 691 (4.0x) | 738 | 1921 | 1705 / 383 (4.5x) | 217 | 814 |
| 4096 | 2406 / 395 (6.1x) | 256 | 2280 | 1424 / 254 (5.6x) | 79.1 | 991 |
<!-- bench:end compare-grid-backward-g1-float -->

#### G1 (double)

<!-- bench:begin compare-grid-backward-g1-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1035597 / 668221 (1.5x) | 638305 | 18089 | 894903 / 348061 (2.6x) | 320202 | 9683 |
| 16 | 66174 / 46524 (1.4x) | 44780 | 3523 | 57420 / 23973 (2.4x) | 21976 | 1493 |
| 64 | 16626 / 13636 (1.2x) | 12889 | 3427 | 14351 / 6636 (2.2x) | 5930 | 1478 |
| 256 | 5552 / 3846 (1.4x) | 3477 | 3360 | 3871 / 1877 (2.1x) | 1497 | 1436 |
| 1024 | 4655 / 1257 (3.7x) | 961 | 3771 | 3187 / 754 (4.2x) | 466 | 1514 |
| 4096 | 4337 / 628 (6.9x) | 351 | 4320 | 3011 / 423 (7.1x) | 156 | 1845 |
<!-- bench:end compare-grid-backward-g1-double -->

#### Talos, reduced (float)

<!-- bench:begin compare-grid-backward-talos_reduced-float -->
<!-- bench:end compare-grid-backward-talos_reduced-float -->

#### Talos, reduced (double)

<!-- bench:begin compare-grid-backward-talos_reduced-double -->
<!-- bench:end compare-grid-backward-talos_reduced-double -->


### Python overhead

`python_overhead.py` against the C++ executables, for the same model, batch size and
precision: one robot through `articulus.rnea`/`articulus.aba` against the scalar `CPU` row,
the SIMD batch against the `SIMD` row, `articulus.torch` (forward only) against the `SIMD`
row, and the Python CUDA batch against the `CUDA` compute row. `articulus.torch` with the
backward pass has no C++ counterpart.

Crossing the binding costs about 0.7-1.1 µs per scalar call, 44-137 ns per robot for a SIMD
batch at 32 robots, and at most 41 ns at 4096, where it is often below the run-to-run noise.
`articulus.torch` adds about 0.9-1.1 µs per robot at 32 robots, nearly all of it a fixed cost per call
(about 2 µs per robot for forward plus backward, which an empty `torch.autograd.Function` costs by itself).
At 4096 robots it is within noise of C++ on one core (-5% to +2%), because it reads `(batch, dims)` tensors
in place through `simd::robot_major`.
The Python CUDA rows match C++ to within about 1%, because they launch the same kernels, so
the small negative values in the table are noise.

ABA followed by its VJP on 8 workers at 2,048 robots, in nanoseconds per robot, with `threads=8` from Python and
`torch.set_num_threads(1)`, so that the columns differ only in the layer they go through:

| Model, precision | C++ | Python batch | `articulus.torch` |
| --- | ---: | ---: | ---: |
| G1, `double` | 662 | 713 | 806 |
| Talos, `double` | 1,223 | 1,252 | 1,399 |
| G1, `float` | 334 | 367 | 434 |
| Talos, `float` | 633 | 648 | 726 |

Both sides run in the same 3 rounds, pinned to one core, and each keeps its fastest. The GPU is kept
busy for 0.5 s before each CUDA measurement: from idle it takes about 0.2 s to reach its full clocks,
and a measurement that starts earlier reads over 10% slow, on either side. This table used
`--warmup 20 --iterations 200 --rounds 3 --cpu 3`.

<!-- bench:begin compare-python-overhead -->
| Model | Precision | Algorithm | Python call | Robots | Python ns/robot | C++ ns/robot | Python - C++ |
|---|---|---|---|---:|---:|---:|---:|
| g1 | double | ABA | `python-batch` | 32 | 1673 | 1579 | 94.1 |
| g1 | double | ABA | `python-batch` | 4096 | 1611 | 1588 | 22.9 |
| g1 | double | RNEA | `python-batch` | 32 | 602 | 532 | 70.7 |
| g1 | double | RNEA | `python-batch` | 4096 | 565 | 552 | 13.2 |
| g1 | double | ABA | `python-cuda` | 32 | 11027 | 11025 | 1.8 |
| g1 | double | ABA | `python-cuda` | 4096 | 168 | 167 | 0.4 |
| g1 | double | RNEA | `python-cuda` | 32 | 4547 | 4543 | 3.5 |
| g1 | double | RNEA | `python-cuda` | 4096 | 61.1 | 60.9 | 0.1 |
| g1 | double | ABA | `python-scalar` | 1 | 3630 | 2808 | 822 |
| g1 | double | RNEA | `python-scalar` | 1 | 1715 | 1049 | 665 |
| g1 | double | ABA | `python-torch` | 32 | 2583 | 1579 | 1004 |
| g1 | double | ABA | `python-torch` | 4096 | 1575 | 1588 | -13.2 |
| g1 | double | RNEA | `python-torch` | 32 | 1506 | 532 | 974 |
| g1 | double | RNEA | `python-torch` | 4096 | 549 | 552 | -2.2 |
| g1 | double | ABA | `python-torch+grad` | 32 | 8472 | - | - |
| g1 | double | ABA | `python-torch+grad` | 4096 | 4332 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 32 | 5744 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 4096 | 1807 | - | - |
| go2 | double | ABA | `python-batch` | 32 | 884 | 826 | 58.6 |
| go2 | double | ABA | `python-batch` | 4096 | 843 | 827 | 16.4 |
| go2 | double | RNEA | `python-batch` | 32 | 329 | 272 | 56.7 |
| go2 | double | RNEA | `python-batch` | 4096 | 291 | 282 | 8.4 |
| go2 | double | ABA | `python-cuda` | 32 | 5808 | 5831 | -23.1 |
| go2 | double | ABA | `python-cuda` | 4096 | 90.7 | 90.2 | 0.5 |
| go2 | double | RNEA | `python-cuda` | 32 | 2370 | 2371 | -0.5 |
| go2 | double | RNEA | `python-cuda` | 4096 | 32.6 | 32.7 | -0.0 |
| go2 | double | ABA | `python-scalar` | 1 | 2186 | 1495 | 691 |
| go2 | double | RNEA | `python-scalar` | 1 | 1184 | 575 | 610 |
| go2 | double | ABA | `python-torch` | 32 | 1750 | 826 | 924 |
| go2 | double | ABA | `python-torch` | 4096 | 840 | 827 | 13.4 |
| go2 | double | RNEA | `python-torch` | 32 | 1157 | 272 | 884 |
| go2 | double | RNEA | `python-torch` | 4096 | 287 | 282 | 4.6 |
| go2 | double | ABA | `python-torch+grad` | 32 | 6146 | - | - |
| go2 | double | ABA | `python-torch+grad` | 4096 | 2280 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 32 | 4688 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 4096 | 954 | - | - |
| talos | double | ABA | `python-batch` | 32 | 3164 | 3031 | 134 |
| talos | double | ABA | `python-batch` | 4096 | 3038 | 3100 | -61.4 |
| talos | double | RNEA | `python-batch` | 32 | 1118 | 1033 | 85.0 |
| talos | double | RNEA | `python-batch` | 4096 | 1097 | 1082 | 14.9 |
| talos | double | ABA | `python-cuda` | 32 | 20765 | 20766 | -0.9 |
| talos | double | ABA | `python-cuda` | 4096 | 316 | 317 | -0.3 |
| talos | double | RNEA | `python-cuda` | 32 | 8635 | 8611 | 24.4 |
| talos | double | RNEA | `python-cuda` | 4096 | 114 | 114 | 0.0 |
| talos | double | ABA | `python-scalar` | 1 | 6222 | 5324 | 897 |
| talos | double | RNEA | `python-scalar` | 1 | 2571 | 1944 | 628 |
| talos | double | ABA | `python-torch` | 32 | 4146 | 3031 | 1116 |
| talos | double | ABA | `python-torch` | 4096 | 2992 | 3100 | -107.4 |
| talos | double | RNEA | `python-torch` | 32 | 2094 | 1033 | 1061 |
| talos | double | RNEA | `python-torch` | 4096 | 1032 | 1082 | -49.7 |
| talos | double | ABA | `python-torch+grad` | 32 | 12477 | - | - |
| talos | double | ABA | `python-torch+grad` | 4096 | 8279 | - | - |
| talos | double | RNEA | `python-torch+grad` | 32 | 7383 | - | - |
| talos | double | RNEA | `python-torch+grad` | 4096 | 3405 | - | - |
<!-- bench:end compare-python-overhead -->

### Whole problems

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
  docs/python.md, "CUDA graphs"), with the same code run eagerly beside it ("Articulus CUDA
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

Snapshot: GRiD, frax and Bard 2026-11-09, Articulus 2026-11-11 (on a loaded desktop), the machine
of the main report, PyTorch 2.14.1 (CUDA 13.4), single runs.
Regenerate with `make_tables.py --compare DIR --doc docs/benchmarks.md` on a directory of
`problem_benchmark.py --out` results.

What the tables show:

- **CPU.** Articulus's SIMD batch is the fastest of all libraries at small batches in every
  problem. For one G1 in float, `sim` takes 1.6 ms against 17 ms for frax on the GPU, a trajopt
  knot 0.04 ms, `bptt` 25 ms against frax's 61 on the CPU and 332 on the GPU, and `ik` 5.6 ms
  against 10.2 and 22.3. It stays the fastest up to 128-256 robots in `bptt`; in `ik` the GPU takes
  over from 16 robots in float and 32 in double. frax on the CPU falls behind as the batch grows: about 10 times
  slower in `sim` and 10-170 times in trajopt from 16 robots, 7-30 times in `bptt` and `ik` from
  256.
- **`articulus.torch` on the CPU** costs 7-8 times the native loop at one robot in `bptt` and
  `ik` (G1 `bptt` in float: 189 ms against 25): about 330 µs of per-op dispatch and autograd
  bookkeeping per `bptt` step, where the whole native step takes about 50 µs. The gap closes as
  the batch grows (about 1.2 times in `bptt` at 4096), and in `ik` from a few hundred robots the
  torch path is up to 1.4 times faster than the native one, whose batched NumPy linear algebra
  (the solves, and products of transposed copies) costs more than PyTorch's.
- **Trajopt on CUDA.** GRiD is fastest at a few hundred to a thousand knots, Articulus at 4096
  except on Go2 in float (G1 `trajopt_fd` float: 14.5 ms against GRiD's 16.3 and frax's 116).
  At one knot frax and Articulus are even; from a few hundred, frax's dense `jacfwd` derivatives
  are 3-10 times slower than both, and they run out of memory first.
- **Rollouts on CUDA.** frax compiles each whole cell into one XLA program and leads the CUDA
  columns in float from one to about a thousand robots in `sim` and `sim_dr`, and from 16 to 256
  in `bptt`; graphed Articulus leads `sim` and `sim_dr` from 2048 robots (from 1024 in double) and
  `bptt` at one robot and from 1024 (from 256 in double). In `ik`, graphed Articulus leads the
  CUDA columns at every batch size in both precisions (41 ms at 1024 in float against frax's
  106); frax runs out of memory from 2048. Without a graph, Articulus's rollouts are
  dispatch-bound, flat at about 33-37 ms (`sim`) or 85-90 ms (`ik`) up to a thousand robots. GRiD
  pays the same dispatch and cannot be graphed.
- **Bard** is the slowest library on the GPU at every batch size, and slower than Articulus on
  the CPU everywhere. On CUDA its time is flat from one robot to 4096, about 10-15 ms per `sim`
  step and 1.0-1.3 s per `ik` solve, so it is dispatch-bound throughout; on the CPU it costs
  3-4.5 ms per `sim` step at one robot. Its CPU `ik` is faster than frax's from 128 robots in float
  and 64 in double (5.4 s against 42 s at 4096 in float), and it runs `ik` at 2048 and 4096
  robots on the GPU, where frax runs out of memory (1.1 s at 4096; Articulus 130 ms, GRiD
  285 ms).
- **What is left at small batches** is the CUDA kernels' latency: Articulus runs one thread per
  robot, about 6.5 µs per body for ABA, so a single G1's ABA takes about 165 µs where GRiD's
  block per robot takes 94 µs ("GRiD" above).

#### Forward simulation (`sim`)

##### G1 (float)

<!-- bench:begin problems-sim-g1-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.65** | 2.03 | 439 | 22.6 | 32.7 | 85.6 | 16.7 | 1421 |
| 16 | **2.79** | 23.5 | 557 | 27.2 | 34.1 | 87.8 | 17.2 | 1471 |
| 32 | **4.49** | 49.1 | 643 | 34.9 | 36.5 | 88.2 | 18.8 | 1485 |
| 64 | **8** | 201 | 787 | 38.1 | 36.6 | 88.8 | 20.6 | 1483 |
| 128 | **14.5** | 433 | 1088 | 34 | 37.2 | 89.7 | 21 | 1488 |
| 256 | 28.6 | 1737 | 1701 | 34.1 | 37 | 95.6 | **23.3** | 1490 |
| 1024 | 111 | 2073 | 5891 | 39.4 | 44 | 119 | **37.7** | 1499 |
| 2048 | 222 | 2819 | 11913 | **49.4** | 50.4 | 152 | 65.1 | 1499 |
| 4096 | 450 | 5292 | 24711 | **69.2** | 73.3 | 217 | 117 | 1498 |
<!-- bench:end problems-sim-g1-float -->

##### G1 (double)

<!-- bench:begin problems-sim-g1-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.61** | 2.22 | 445 | 46.6 | 49.5 | 88.2 | 31.6 | 1438 |
| 16 | **4.33** | 29.4 | 571 | 52.2 | 54.4 | 88.8 | 33 | 1468 |
| 32 | **7.72** | 58.9 | 659 | 59.8 | 62.2 | 91.9 | 35.7 | 1474 |
| 64 | **14.3** | 110 | 822 | 60.2 | 62.3 | 92.9 | 37.9 | 1475 |
| 128 | **27.7** | 199 | 1157 | 61.2 | 63.3 | 92.9 | 46.2 | 1480 |
| 256 | **55.2** | 343 | 1950 | 64.7 | 67.4 | 103 | 60.9 | 1488 |
| 1024 | 217 | 1786 | 7159 | **69.3** | 71.9 | 163 | 189 | 1485 |
| 2048 | 440 | 3860 | 14504 | **76.2** | 78.5 | 244 | 354 | 1495 |
| 4096 | 877 | 8909 | 29714 | **107** | 109 | 399 | 705 | 1546 |
<!-- bench:end problems-sim-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-sim-go2-float -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.31** | 1.35 | 306 | 16.6 | 32.8 | 86.6 | 12.7 | 964 |
| 16 | **2.12** | 12 | 382 | 17 | 33.9 | 88.5 | 12.5 | 998 |
| 32 | **3.16** | 25.3 | 433 | 21.7 | 33.8 | 88.2 | 13 | 1002 |
| 64 | **5.24** | 50.6 | 534 | 21.6 | 33.9 | 89 | 14.4 | 1010 |
| 128 | **9.15** | 91.1 | 728 | 22.2 | 34.1 | 89.1 | 16 | 1004 |
| 256 | 17.4 | 175 | 1119 | 22.4 | 34.2 | 90 | **17.2** | 1006 |
| 1024 | 68.7 | 2176 | 3943 | 25.5 | 34.2 | 97.3 | **24.9** | 1016 |
| 2048 | 133 | 3093 | 8017 | **29.3** | 34.9 | 106 | 37.6 | 1009 |
| 4096 | 268 | 2449 | 16841 | **43.1** | 45.7 | 124 | 67.9 | 1011 |
<!-- bench:end problems-sim-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-sim-go2-double -->
| Robots | Articulus CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **1.27** | 1.34 | 306 | 31.2 | 33 | 86.9 | 26.2 | 1000 |
| 16 | **3.03** | 15.2 | 392 | 34.3 | 36.4 | 89.4 | 20.4 | 1010 |
| 32 | **5.01** | 28.5 | 448 | 38.6 | 41.1 | 89.7 | 21.2 | 1012 |
| 64 | **8.93** | 59.5 | 559 | 39.2 | 41.6 | 89.9 | 23.3 | 997 |
| 128 | **17** | 110 | 775 | 40 | 42.3 | 91.1 | 29.2 | 997 |
| 256 | **32.8** | 197 | 1257 | 41.8 | 44.1 | 96.7 | 37.8 | 1002 |
| 1024 | 130 | 1209 | 4758 | **45.5** | 48.2 | 125 | 103 | 1007 |
| 2048 | 259 | 1605 | 9698 | **49.9** | 52.6 | 164 | 192 | 1013 |
| 4096 | 520 | 4228 | 20491 | **68.1** | 70.8 | 239 | 366 | 1026 |
<!-- bench:end problems-sim-go2-double -->

#### Domain randomization (`sim_dr`)

##### G1 (float)

<!-- bench:begin problems-sim-dr-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.66** | 2.15 | 22.4 | 32.9 | 16.2 |
| 16 | **2.74** | 23 | 28 | 33.2 | 17.1 |
| 32 | **4.51** | 45.7 | 35.2 | 36.4 | 17.5 |
| 64 | **7.95** | 91.9 | 33.2 | 37.6 | 18.7 |
| 128 | **14.7** | 699 | 33.9 | 36.3 | 20 |
| 256 | 28.7 | 1634 | 34.5 | 37.4 | **21.4** |
| 1024 | 111 | 2295 | 39.4 | 42.3 | **35.3** |
| 2048 | 232 | 2945 | **47.5** | 51.2 | 63.7 |
| 4096 | 466 | 5350 | **70.5** | 74.4 | 114 |
<!-- bench:end problems-sim-dr-g1-float -->

##### G1 (double)

<!-- bench:begin problems-sim-dr-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.61** | 2.37 | 46.4 | 48.4 | 31.6 |
| 16 | **4.39** | 29.3 | 51.4 | 53.9 | 33.3 |
| 32 | **7.8** | 57.9 | 59.2 | 62 | 35 |
| 64 | **14.4** | 108 | 59.5 | 62.1 | 38.5 |
| 128 | **28.1** | 197 | 61.1 | 63.5 | 46.3 |
| 256 | **54.9** | 1941 | 64.2 | 67.3 | 62.1 |
| 1024 | 222 | 2501 | **68.9** | 71.8 | 196 |
| 2048 | 444 | 3856 | **76** | 78.8 | 367 |
| 4096 | 879 | 8863 | **108** | 110 | 732 |
<!-- bench:end problems-sim-dr-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-sim-dr-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.28** | 1.42 | 17.8 | 32.3 | 11.9 |
| 16 | **2.06** | 11.8 | 17.5 | 32.9 | 11.9 |
| 32 | **3.09** | 23.8 | 25.8 | 33.3 | 12.4 |
| 64 | **5.31** | 49.1 | 25.1 | 33.3 | 12.8 |
| 128 | **9.28** | 90 | 22.6 | 33.3 | 14.3 |
| 256 | 17.6 | 1060 | 23 | 33.2 | **15.4** |
| 1024 | 67.7 | 2456 | 26 | 33.4 | **22.9** |
| 2048 | 133 | 2818 | **29.9** | 33.7 | 36.4 |
| 4096 | 267 | 3368 | **45.8** | 48.1 | 65.1 |
<!-- bench:end problems-sim-dr-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-sim-dr-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.25** | 1.44 | 30.9 | 32.9 | 25.6 |
| 16 | **3.01** | 14.7 | 34.1 | 36.4 | 20.4 |
| 32 | **5.01** | 28.6 | 38.6 | 41.1 | 21.2 |
| 64 | **9.09** | 58.6 | 38.7 | 41.2 | 23.4 |
| 128 | **17** | 108 | 39.7 | 42 | 29.6 |
| 256 | **33** | 191 | 41.5 | 44.3 | 39.3 |
| 1024 | 133 | 2013 | **45.3** | 47.9 | 107 |
| 2048 | 263 | 1701 | **49.8** | 52.3 | 200 |
| 4096 | 521 | 4229 | **68.9** | 71.2 | 383 |
<!-- bench:end problems-sim-dr-go2-double -->

#### Forward-dynamics trajopt (`trajopt_fd`)

##### G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0393** | 1.88 | 1.26 | 0.376 | 1.24 |
| 16 | **0.0925** | 14.3 | 1.62 | 0.409 | 1.98 |
| 32 | **0.184** | 39.1 | 2.15 | 0.448 | 2.41 |
| 64 | **0.354** | 82.4 | 2.17 | 0.547 | 3.13 |
| 128 | **0.677** | 165 | 2.47 | 0.766 | 5.09 |
| 256 | 1.38 | 331 | 2.89 | **1.35** | 9.19 |
| 1024 | 6.35 | 1351 | 4.99 | **4.48** | 33 |
| 2048 | 12.6 | 2557 | 8.61 | **8.18** | 59.5 |
| 4096 | 29 | 5038 | **14.5** | 16.3 | 116 |
<!-- bench:end problems-trajopt-fd-g1-float -->

##### G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.039** | 1.95 | 2.33 | 0.55 | 1.8 |
| 16 | **0.163** | 31.1 | 2.87 | 0.631 | 3.67 |
| 32 | **0.333** | 66.5 | 3.47 | 0.724 | 6.39 |
| 64 | **0.642** | 135 | 3.74 | 0.914 | 14 |
| 128 | **1.32** | 273 | 4.25 | 1.43 | 20.6 |
| 256 | 2.71 | 545 | 4.87 | **2.45** | 35.8 |
| 1024 | 11.6 | 2223 | 9.67 | **8.52** | 119 |
| 2048 | 27.3 | 4444 | **15.3** | 16.9 | 232 |
| 4096 | 59.6 | 8797 | **27** | 33.1 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0211** | 1.09 | 0.705 | 0.371 | 1.05 |
| 16 | **0.0425** | 5.8 | 0.731 | 0.414 | 1.28 |
| 32 | **0.0821** | 10.6 | 0.892 | 0.399 | 1.45 |
| 64 | **0.166** | 22.8 | 0.939 | 0.413 | 1.78 |
| 128 | **0.327** | 58.2 | 1.02 | 0.479 | 2.59 |
| 256 | 0.667 | 118 | 1.29 | **0.593** | 3.95 |
| 1024 | 2.79 | 475 | 2.31 | **1.61** | 15.4 |
| 2048 | 5.57 | 952 | 3.29 | **2.69** | 26.1 |
| 4096 | 11.1 | 1867 | 5.87 | **5.15** | 46.3 |
<!-- bench:end problems-trajopt-fd-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0216** | 1.06 | 1.17 | 0.36 | 1.44 |
| 16 | **0.0772** | 6.07 | 1.33 | 0.391 | 2.26 |
| 32 | **0.154** | 14.7 | 1.56 | 0.421 | 3 |
| 64 | **0.312** | 49.1 | 1.65 | 0.495 | 5.08 |
| 128 | **0.631** | 97.1 | 1.83 | 0.678 | 7.22 |
| 256 | 1.27 | 196 | 2.19 | **1.23** | 16.6 |
| 1024 | 5.03 | 800 | 3.84 | **3.58** | 49.6 |
| 2048 | 10.3 | 1601 | **6.05** | 7.18 | 93.5 |
| 4096 | 23.3 | 3232 | **10.6** | 12.8 | 177 |
<!-- bench:end problems-trajopt-fd-go2-double -->

#### Inverse-dynamics trajopt (`trajopt_id`)

##### G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0285** | 1.21 | 0.549 | 0.357 | 1.19 |
| 16 | **0.0627** | 5.88 | 0.84 | 0.414 | 1.43 |
| 32 | **0.126** | 11.6 | 0.9 | 0.455 | 1.74 |
| 64 | **0.25** | 30.8 | 1.01 | 0.53 | 2.48 |
| 128 | **0.534** | 59 | 1.29 | 0.692 | 3.81 |
| 256 | **1.05** | 125 | 1.7 | 1.16 | 5.75 |
| 1024 | 4.89 | 556 | 3.59 | **3.38** | 21.2 |
| 2048 | 9.8 | 1080 | **6.1** | 6.1 | 39.7 |
| 4096 | 22.2 | 2238 | **11.4** | 11.9 | 69.2 |
<!-- bench:end problems-trajopt-id-g1-float -->

##### G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0273** | 1.19 | 1.23 | 0.372 | 1.42 |
| 16 | **0.113** | 7.68 | 1.41 | 0.449 | 2.8 |
| 32 | **0.237** | 26.2 | 1.71 | 0.534 | 5.96 |
| 64 | **0.498** | 49.3 | 1.91 | 0.717 | 5.74 |
| 128 | **1.03** | 101 | 2.36 | 1.16 | 9.97 |
| 256 | 2.15 | 217 | 2.9 | **1.95** | 22.1 |
| 1024 | 9.03 | 934 | 6.59 | **6.48** | 65.2 |
| 2048 | 22.5 | 1910 | **11.3** | 12.6 | 123 |
| 4096 | 52.7 | 3841 | **22.9** | 24.6 | 245 |
<!-- bench:end problems-trajopt-id-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0184** | 0.763 | 0.321 | 0.374 | 0.994 |
| 16 | **0.0323** | 3.38 | 0.41 | 0.388 | 1.09 |
| 32 | **0.0616** | 4.78 | 0.482 | 0.415 | 1.24 |
| 64 | **0.124** | 9.02 | 0.526 | 0.44 | 1.46 |
| 128 | **0.236** | 18.4 | 0.606 | 0.493 | 1.77 |
| 256 | **0.495** | 45.6 | 0.804 | 0.611 | 2.73 |
| 1024 | 2.21 | 203 | 1.81 | **1.32** | 7.67 |
| 2048 | 4.32 | 414 | 2.71 | **2.23** | 18.2 |
| 4096 | 9.09 | 830 | 4.99 | **4.28** | 31.4 |
<!-- bench:end problems-trajopt-id-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double -->
| Robots | Articulus CPU | frax CPU | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|
| 1 | **0.0161** | 0.778 | 0.681 | 0.365 | 1.16 |
| 16 | **0.0555** | 3 | 0.757 | 0.394 | 1.75 |
| 32 | **0.109** | 5.48 | 0.89 | 0.426 | 2.12 |
| 64 | **0.225** | 12.2 | 0.973 | 0.489 | 3.09 |
| 128 | **0.471** | 37.5 | 1.13 | 0.612 | 4.61 |
| 256 | 0.982 | 77.6 | 1.44 | **0.954** | 7.41 |
| 1024 | 3.95 | 345 | 3.03 | **2.75** | 30.9 |
| 2048 | 7.73 | 711 | **5.18** | 5.52 | 53.1 |
| 4096 | 18.2 | 1417 | **9.29** | 10.1 | 99.2 |
<!-- bench:end problems-trajopt-id-go2-double -->

#### Trajopt with the data on the device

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
  iteration is 2.6-4.3 times faster than from the host (G1 `trajopt_fd` float 14.5 -> 5.1 ms,
  `trajopt_id` double 22.9 -> 5.3 ms); at a few robots, where the derivative kernels dominate,
  it changes little.
- **Against GRiD**, GRiD's block of threads per robot is fastest up to a few hundred robots; at
  4096, Articulus is 1.5-2.1 times faster on G1 and on Go2 in double, and GRiD slightly faster
  on Go2 in float (2.2 against 2.3 ms for `trajopt_fd`, 1.3 against 1.5 ms for `trajopt_id`).
  frax's dense `jacfwd` derivatives are 3-40 times slower than both from 256 robots, and run out
  of memory on G1 in double at 4096.

##### `trajopt_fd`, G1 (float)

<!-- bench:begin problems-trajopt-fd-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.26 | 1.18 | **0.286** | 0.833 |
| 16 | 1.62 | 1.49 | **0.285** | 1.35 |
| 32 | 2.15 | 1.95 | **0.295** | 2.43 |
| 64 | 2.17 | 2 | **0.332** | 3.08 |
| 128 | 2.47 | 2.07 | **0.398** | 5 |
| 256 | 2.89 | 2.4 | **0.712** | 7.55 |
| 1024 | 4.99 | 2.8 | **2.49** | 24.1 |
| 2048 | 8.61 | **3.53** | 4.86 | 45.6 |
| 4096 | 14.5 | **5.13** | 8.67 | 89.1 |
<!-- bench:end problems-trajopt-fd-g1-float-resident -->

##### `trajopt_fd`, G1 (double)

<!-- bench:begin problems-trajopt-fd-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 2.33 | 2.32 | **0.504** | 2.51 |
| 16 | 2.87 | 2.77 | **0.463** | 4.04 |
| 32 | 3.47 | 3.28 | **0.48** | 5.97 |
| 64 | 3.74 | 3.35 | **0.504** | 8.37 |
| 128 | 4.25 | 3.47 | **0.712** | 15.4 |
| 256 | 4.87 | 3.62 | **1.32** | 28.5 |
| 1024 | 9.67 | **4.81** | 4.85 | 104 |
| 2048 | 15.3 | **5.82** | 9.44 | 207 |
| 4096 | 27 | **8.81** | 18.6 | OOM |
<!-- bench:end problems-trajopt-fd-g1-double-resident -->

##### `trajopt_fd`, Go2 (float)

<!-- bench:begin problems-trajopt-fd-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.705 | 0.6 | **0.269** | 0.565 |
| 16 | 0.731 | 0.769 | **0.272** | 0.839 |
| 32 | 0.892 | 0.873 | **0.275** | 0.938 |
| 64 | 0.939 | 0.874 | **0.275** | 1.28 |
| 128 | 1.02 | 0.873 | **0.276** | 1.78 |
| 256 | 1.29 | 0.926 | **0.275** | 3.47 |
| 1024 | 2.31 | 1.09 | **0.649** | 10.1 |
| 2048 | 3.29 | 1.39 | **1.17** | 18.1 |
| 4096 | 5.87 | 2.28 | **2.18** | 34.4 |
<!-- bench:end problems-trajopt-fd-go2-float-resident -->

##### `trajopt_fd`, Go2 (double)

<!-- bench:begin problems-trajopt-fd-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.17 | 1.16 | **0.266** | 0.971 |
| 16 | 1.33 | 1.29 | **0.27** | 2.47 |
| 32 | 1.56 | 1.47 | **0.269** | 2.2 |
| 64 | 1.65 | 1.49 | **0.283** | 3.58 |
| 128 | 1.83 | 1.52 | **0.34** | 6.27 |
| 256 | 2.19 | 1.61 | **0.64** | 11.6 |
| 1024 | 3.84 | **1.94** | 1.95 | 41.6 |
| 2048 | 6.05 | **2.45** | 4.13 | 81.5 |
| 4096 | 10.6 | **4.02** | 7.91 | 160 |
<!-- bench:end problems-trajopt-fd-go2-double-resident -->

##### `trajopt_id`, G1 (float)

<!-- bench:begin problems-trajopt-id-g1-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.549 | 0.526 | **0.273** | 0.727 |
| 16 | 0.84 | 0.672 | **0.275** | 1.03 |
| 32 | 0.9 | 0.792 | **0.278** | 1.8 |
| 64 | 1.01 | 0.811 | **0.273** | 2.43 |
| 128 | 1.29 | 0.83 | **0.296** | 2.4 |
| 256 | 1.7 | 0.871 | **0.476** | 4.75 |
| 1024 | 3.59 | **1.25** | 1.46 | 14.4 |
| 2048 | 6.1 | **1.84** | 2.54 | 25.8 |
| 4096 | 11.4 | **3.04** | 4.68 | 49.8 |
<!-- bench:end problems-trajopt-id-g1-float-resident -->

##### `trajopt_id`, G1 (double)

<!-- bench:begin problems-trajopt-id-g1-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 1.23 | 1.2 | **0.274** | 1.06 |
| 16 | 1.41 | 1.29 | **0.284** | 1.88 |
| 32 | 1.71 | 1.49 | **0.294** | 2.8 |
| 64 | 1.91 | 1.51 | **0.319** | 4.67 |
| 128 | 2.36 | 1.56 | **0.473** | 7.93 |
| 256 | 2.9 | 1.66 | **0.806** | 14.9 |
| 1024 | 6.59 | **2.35** | 2.79 | 52 |
| 2048 | 11.3 | **3.18** | 5.2 | 102 |
| 4096 | 22.9 | **5.28** | 10.2 | OOM |
<!-- bench:end problems-trajopt-id-g1-double-resident -->

##### `trajopt_id`, Go2 (float)

<!-- bench:begin problems-trajopt-id-go2-float-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.321 | 0.334 | **0.275** | 0.583 |
| 16 | 0.41 | 0.371 | **0.276** | 0.754 |
| 32 | 0.482 | 0.455 | **0.276** | 1.39 |
| 64 | 0.526 | 0.457 | **0.278** | 1.62 |
| 128 | 0.606 | 0.445 | **0.277** | 1.92 |
| 256 | 0.804 | 0.457 | **0.277** | 2.64 |
| 1024 | 1.81 | 0.596 | **0.409** | 6.29 |
| 2048 | 2.71 | 0.846 | **0.704** | 10.7 |
| 4096 | 4.99 | 1.53 | **1.28** | 19.4 |
<!-- bench:end problems-trajopt-id-go2-float-resident -->

##### `trajopt_id`, Go2 (double)

<!-- bench:begin problems-trajopt-id-go2-double-resident -->
| Robots | Articulus CUDA, host I/O | Articulus CUDA | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|
| 1 | 0.681 | 0.66 | **0.271** | 0.821 |
| 16 | 0.757 | 0.704 | **0.265** | 1.15 |
| 32 | 0.89 | 0.808 | **0.263** | 1.54 |
| 64 | 0.973 | 0.807 | **0.262** | 2.18 |
| 128 | 1.13 | 0.824 | **0.262** | 3.48 |
| 256 | 1.44 | 0.853 | **0.355** | 5.83 |
| 1024 | 3.03 | **1.14** | 1.17 | 22.7 |
| 2048 | 5.18 | **1.63** | 2.48 | 42 |
| 4096 | 9.29 | **2.73** | 4.8 | 82 |
<!-- bench:end problems-trajopt-id-go2-double-resident -->

#### Backpropagation through time (`bptt`)

##### G1 (float)

<!-- bench:begin problems-bptt-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **25.1** | 189 | 61 | 315 | 407 | 1919 | 332 |
| 16 | **38.8** | 218 | 532 | 371 | 418 | 1944 | 281 |
| 32 | **63.2** | 242 | 1177 | 460 | 477 | 1941 | 276 |
| 64 | **112** | 294 | 3783 | 461 | 487 | 1947 | 316 |
| 128 | **211** | 396 | 11021 | 470 | 493 | 1956 | 334 |
| 256 | 401 | 607 | 11229 | 485 | 489 | 1972 | **352** |
| 1024 | 1588 | 1893 | 31253 | **573** | 582 | 2589 | 608 |
| 2048 | 3204 | 3839 | 56207 | **682** | 683 | 3576 | 970 |
| 4096 | 6630 | 7732 | 123375 | 998 | **991** | 5457 | OOM |
<!-- bench:end problems-bptt-g1-float -->

##### G1 (double)

<!-- bench:begin problems-bptt-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **24.8** | 169 | 54.9 | 633 | 664 | 1971 | 466 |
| 16 | **60.6** | 218 | 505 | 711 | 744 | 2008 | 466 |
| 32 | **108** | 271 | 933 | 805 | 836 | 2019 | 493 |
| 64 | **200** | 375 | 1804 | 809 | 840 | 2028 | 545 |
| 128 | **389** | 578 | 3475 | 832 | 865 | 2010 | 658 |
| 256 | **771** | 1014 | 6283 | 876 | 910 | 2189 | 876 |
| 1024 | 3059 | 3757 | 28969 | **983** | 1018 | 3759 | 2576 |
| 2048 | 6185 | 7530 | 71845 | **1104** | 1133 | 5806 | OOM |
| 4096 | 12610 | 15449 | 157628 | **1544** | 1564 | 10569 | OOM |
<!-- bench:end problems-bptt-g1-double -->

##### Go2 (float)

<!-- bench:begin problems-bptt-go2-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **24.3** | 177 | 39.9 | 208 | 411 | 1918 | 245 |
| 16 | **32.4** | 193 | 281 | 237 | 408 | 1949 | 208 |
| 32 | **50.2** | 210 | 530 | 293 | 417 | 1945 | 215 |
| 64 | **77** | 242 | 1045 | 293 | 415 | 1955 | 222 |
| 128 | **134** | 306 | 3434 | 302 | 410 | 1960 | 239 |
| 256 | **252** | 429 | 4494 | 297 | 414 | 1961 | 259 |
| 1024 | 963 | 1182 | 20194 | **341** | 412 | 1997 | 388 |
| 2048 | 1862 | 2219 | 32131 | **401** | 424 | 2093 | 581 |
| 4096 | 3732 | 4481 | 61043 | **589** | 600 | 2523 | 1003 |
<!-- bench:end problems-bptt-go2-float -->

##### Go2 (double)

<!-- bench:begin problems-bptt-go2-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **20.2** | 166 | 34 | 414 | 439 | 1979 | 365 |
| 16 | **43.8** | 196 | 258 | 457 | 481 | 2016 | 300 |
| 32 | **71.8** | 228 | 484 | 510 | 537 | 2026 | 320 |
| 64 | **129** | 289 | 913 | 515 | 543 | 2032 | 346 |
| 128 | **240** | 412 | 1726 | 524 | 552 | 2039 | 424 |
| 256 | **467** | 654 | 3186 | 550 | 579 | 2066 | 569 |
| 1024 | 1827 | 2146 | 14538 | **615** | 647 | 2475 | 1422 |
| 2048 | 3704 | 4339 | 32586 | **688** | 718 | 3181 | 2658 |
| 4096 | 7400 | 8858 | 76365 | **951** | 979 | 4591 | OOM |
<!-- bench:end problems-bptt-go2-double -->

#### Differentiable IK (`ik`)

##### G1 (float)

<!-- bench:begin problems-ik-g1-float -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **5.58** | 38.3 | 10.2 | 485 | 14.7 | 83.4 | 143 | 22.3 | 1043 |
| 16 | 17.8 | 47.9 | 136 | 523 | **14.8** | 86.9 | 146 | 22.7 | 1066 |
| 32 | 29.3 | 55.9 | 266 | 551 | **14.9** | 86 | 146 | 23.6 | 1069 |
| 64 | 52.9 | 72.7 | 553 | 595 | **15.4** | 91.9 | 147 | 25.8 | 1078 |
| 128 | 100 | 104 | 1149 | 673 | **17.1** | 88 | 147 | 31.3 | 1084 |
| 256 | 201 | 168 | 2248 | 800 | **21** | 88.6 | 147 | 41.8 | 1089 |
| 1024 | 843 | 584 | 9725 | 1549 | **41.3** | 88.7 | 161 | 106 | 1090 |
| 2048 | 1696 | 1187 | 20102 | 2688 | **67.8** | 87.9 | 195 | OOM | 1092 |
| 4096 | 3520 | 2462 | 41634 | 5421 | **130** | 131 | 285 | OOM | 1094 |
<!-- bench:end problems-ik-g1-float -->

##### G1 (double)

<!-- bench:begin problems-ik-g1-double -->
| Robots | Articulus CPU | Articulus torch CPU | frax CPU | Bard CPU | Articulus CUDA | Articulus CUDA eager | GRiD | frax CUDA | Bard CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **5.37** | 38.4 | 13.4 | 472 | 24.1 | 81.7 | 146 | 38.4 | 1060 |
| 16 | **17.5** | 49.5 | 223 | 525 | 23.4 | 84.5 | 150 | 42.6 | 1095 |
| 32 | 30 | 59.8 | 461 | 558 | **24.7** | 84.4 | 152 | 40.9 | 1112 |
| 64 | 55.4 | 79.7 | 984 | 621 | **26.2** | 84.9 | 154 | 51.5 | 1102 |
| 128 | 107 | 119 | 1997 | 694 | **29.7** | 84.8 | 153 | 73.9 | 1104 |
| 256 | 224 | 203 | 4061 | 881 | **36.6** | 84.9 | 155 | 123 | 1093 |
| 1024 | 889 | 785 | 17435 | 2062 | **80.9** | 87 | 220 | 411 | 1102 |
| 2048 | 1835 | 1649 | 35789 | 4154 | **143** | 149 | 336 | OOM | 1096 |
| 4096 | 3778 | 3410 | 105497 | 8388 | **269** | 276 | 567 | OOM | 1266 |
<!-- bench:end problems-ik-g1-double -->


## Running the benchmark executables directly

The optional benchmarks are two executables, `articulus_benchmarks` (host) and
`articulus_cuda_benchmarks`, that run the same benchmark families (`--list`
prints them; `--family` and `--filter` select; see
[`benchmarks/README.md`](../benchmarks/README.md) for the layout). They support a
synthetic 7-DoF arm plus the A1, G1, Go2, Panda, and Talos URDFs through
`--model arm|a1|g1|go2|panda|talos|all` (`chain` remains accepted as an alias).
Pinocchio, when enabled with
`-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`, contributes only single-robot
scalar CPU reference rows for every selected model; it is not linked into the
CUDA executable. All URDF assets use a valid neutral configuration; Go2 also
has valid `standing` and `crouched` poses. Select one with `--pose` or run all
available poses with `--pose all`. Use `--merge-fixed on` for the standard
comparison against Pinocchio: both loaders collapse fixed joints into the
articulated model while retaining fixed-link frames. Use `--merge-fixed off`
only to study the unmerged Articulus topology. For floating-root benchmarks,
add `--free-floating-base on`; the host Pinocchio row then uses a free-flyer
too.

The `simulation` family runs three fixed/floating-base control scenarios and
reports a CPU scalar, CPU-loop, SIMD, and (when built) Pinocchio row per
scenario, the same backend set as RNEA/ABA/CRBA/kinematics;
`articulus_cuda_benchmarks` adds the matching CUDA-f64/CUDA-f32 rows (no
Pinocchio dependency, like its other rows). See "Multi-step simulation" above
for the scenario descriptions, including the floating-base contact-balance
solve's modeling limits. Both executables accept `--precision float|double|both`;
the host one also takes `--threads N` (`0` means automatic worker selection; any
value but 1 adds `CPU-parallel` rows) and the CUDA one `--threads-per-block N`
for explicit launch geometry. [docs/usage.md](usage.md#benchmarking) lists every
option.

### Bard comparison script

For an optional comparison with the PyTorch-native
[Bard](https://github.com/YueWang996/bard-pytorch-dynamics) library, install
Bard in a separate Python environment and run
`scripts/benchmarks/bard_benchmark.py`:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python \
  python3 scripts/benchmarks/bard_benchmark.py \
  --precision float --device both --backend all
```

The script reports batch and per-robot times for Jacobian, RNEA, ABA, and
CRBA. It prepares Bard's batch-first tensors and Articulus' batch-last
tensors before timing; Bard's `update_kinematics()` and all
transfers/conversions are also outside the timed regions. `--floating-base`
enables the same floating-base model in both libraries, `--threads` controls
Articulus SIMD workers, and `--torch-threads` controls Bard's CPU PyTorch
thread count. CUDA rows use automatic Articulus launch selection and keep
results on the device. With `--backend all`, each row also performs an
untimed checksum/max-difference check against Bard; the Jacobian's
spatial-row ordering is normalized before comparison. As noted above, the
comparison is restricted to G1 and Go2, whose URDFs have no mimic joints.

The Bard, frax and GRiD scripts share `scripts/benchmarks/common.py` and accept
`--csv PATH` to also write their rows in the C++ executables' CSV schema (with
an empty checksum column: their random states differ from the C++ ones).

### frax comparison script

For an optional comparison with the JAX library [frax](https://github.com/StanfordASL/frax),
install frax and a JAX with the backends you want (`jax[cuda12]` for the GPU rows) in a
separate Python environment and run `scripts/benchmarks/frax_benchmark.py`:

```sh
PYTHONPATH=build-prebuilt-pinocchio/python \
  python3 scripts/benchmarks/frax_benchmark.py \
  --precision both --device both --backend all
```

The script reports batch and per-robot times for RNEA, forward dynamics (`ABA`), CRBA and
the two VJPs (`RNEA-VJP`, `ABA-VJP`). Before importing JAX it applies frax's recommended
single-threaded CPU settings (`XLA_FLAGS`, `OPENBLAS_NUM_THREADS`) and turns off JAX's GPU
memory preallocation, which would otherwise starve the Articulus CUDA rows of the same
process; values already set in the environment are kept. Double precision turns on
`jax_enable_x64` and single precision turns it off, so that frax's internal constants
follow the run's precision. `--floating-base` builds both models with a floating base
(frax's quaternion base), and `--threads` controls the Articulus SIMD workers. With
`--backend all`, every row is also checked against frax, untimed, in Articulus's
coordinates, with a tolerance scaled by the output's largest entry: G1's accelerations reach
`1e4`, and its mass matrix is poorly conditioned.

### Problem benchmark script

`scripts/benchmarks/problem_benchmark.py` times the whole problems of "Whole problems" above,
one library per process (each needs its own environment: frax and JAX, GRiD's `grid-rbd`,
Bard):

```sh
for library in articulus grid frax; do
  for precision in float double; do
    PYTHONPATH=build-prebuilt-pinocchio/python python3 scripts/benchmarks/problem_benchmark.py \
      --library $library --precision $precision --device both --out problem-results
  done
done
for precision in float double; do    # the "Articulus torch CPU" rows
  PYTHONPATH=build-prebuilt-pinocchio/python python3 scripts/benchmarks/problem_benchmark.py \
    --library articulus --articulus-cpu torch --device cpu --problems bptt ik \
    --precision $precision --out problem-results
done
python3 scripts/benchmarks/problem_benchmark.py --check problem-results
scripts/benchmarks/make_tables.py --compare problem-results --doc docs/benchmarks.md
```

Every cell appends a row to `<library>-<precision>.csv` and saves its outputs next to it;
`--check` compares every library's outputs with Articulus's. `--problems`, `--models` and
`--robots` restrict a run, `--trajopt-io device` times the trajopt problems on CUDA with their
inputs and outputs on the device (mode `device-resident`), `--cuda-graphs off` times the torch
libraries' CUDA cells eagerly (the CSV's `mode` column says which, and the tables show both), and
`--articulus-cpu torch` runs Articulus's CPU `bptt` and `ik` on `articulus.torch` instead of the
native loops (the backend `Articulus torch-CPU`). A cell that runs out of device
memory ends that model and device's batch sweep with a mode `oom` row. Before importing its
framework the script sets one CPU thread for every library, and for frax its single-threaded
`XLA_FLAGS`, no preallocation, a 95% memory cap and float32 matmuls on the GPU (JAX's default
there is TF32); for GRiD it sets `GRID_RBD_CXX_STD=c++20` and
`NVCC_APPEND_FLAGS=-DGLOG_USE_GLOG_EXPORT`, without which GRiD's per-robot build fails against
a system PyTorch. Every cell loads its own model; `articulus.torch` releases the cached
workspaces of a model once nothing else holds it, so a library's whole run fits in one process.

### Python overhead

`scripts/benchmarks/python_overhead.py` times RNEA and ABA through the Python
bindings (one robot, and a SIMD batch), through `articulus.torch` (forward, and
forward plus the analytic backward pass) and through the Python CUDA batch, and,
given `--build-dir`, runs the C++ executables for the same model, batch size and
precision to print the matching C++ compute time and the difference:

```sh
PYTHONPATH=build/python python3 scripts/benchmarks/python_overhead.py \
  --build-dir build --models go2 g1 --robots 32 --precision both --cpu 3
```

## Reproducing the reported comparison

Build the benchmarks (`-DARTICULUS_BUILD_BENCHMARKS=ON`, plus
`-DARTICULUS_BUILD_CUDA=ON` and `-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` for the
CUDA and Pinocchio rows), then:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
```

`run_benchmarks.sh` writes the `--output csv` rows of every process to
`bench-results/rep<K>/{dynamics,derivatives,products,kinematics,jacobian,com,cuda}.csv`, plus
`simulation.csv` (the `simulation` family, run afterwards on its own - see "What was
measured" above) and a `meta.txt` with the git revision, CPU, GPU, compiler, the exact
arguments and the load average before each repetition. It pins each of the seven
concurrent processes with `taskset` (choose the cores with `--cores 'A B C D E F G'`, one
per process) and refuses nothing about the machine's state, so check `meta.txt`: an idle
machine, a fixed frequency governor and stable GPU clocks matter far more than the number
of repetitions. `make_tables.py` first cross-checks every row's checksum (see "Important
comparison details"; `--check-only` does only that, on any number of repetitions), then
rewrites only the blocks between `<!-- bench:begin ID -->` and `<!-- bench:end ID -->` in
this document, so the prose is never touched, and it refuses to run on fewer than five
repetitions (`--min-reps` overrides that).

The simulation tables can be repeated independently when CUDA is not available:

```sh
for rep in $(seq 1 7); do
  mkdir -p bench-results/rep$rep
  ./build/articulus_benchmarks --family simulation --model all --pose all \
    --merge-fixed on --simulation-steps 100 --simulation-warmup 10 \
    --simulation-iterations 100 --output csv > bench-results/rep$rep/simulation.csv
done
scripts/benchmarks/make_tables.py --results bench-results \
  --doc docs/benchmarks.md --simulation-only \
  --csv docs/benchmarks_simulation_data.csv
```

The whole-problem tables come from `problem_benchmark.py` (see "Problem benchmark script"
above), one run per library, and `make_tables.py --compare` on its output directory.

The batch-size table is produced separately, single-threaded and pinned to one core:

```sh
scripts/benchmarks/batch_sweep.py --build-dir build --core 2 --reps 5 --csv sweep.csv
```

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
