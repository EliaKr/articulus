# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-11-13
- Articulus revision: `beb5780` (CUDA rows from `c08cf9d`; the two differ only in host code)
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
| CPU | compute | 464 | 4.4% | 13.3% | 75.4% |
| CPU | end-to-end | 296 | 3.9% | 19.2% | 77.1% |
| CPU | rollout | 21 | 5.6% | 7.6% | 8.5% |
| CPU-loop | compute | 48 | 4.9% | 7.8% | 21.0% |
| CPU-loop | rollout | 21 | 5.7% | 8.6% | 15.0% |
| SIMD | compute | 464 | 4.0% | 9.7% | 43.0% |
| SIMD | end-to-end | 296 | 4.0% | 12.7% | 42.7% |
| SIMD | rollout | 21 | 6.2% | 9.6% | 11.7% |
| Pinocchio | compute | 288 | 3.1% | 9.9% | 30.2% |
| Pinocchio | rollout | 21 | 5.1% | 6.4% | 13.1% |
| CUDA-f64 | compute | 925 | 0.3% | 0.7% | 11.1% |
| CUDA-f64 | end-to-end | 757 | 0.6% | 1.4% | 3.2% |
| CUDA-f32 | compute | 925 | 0.5% | 1.0% | 2.4% |
| CUDA-f32 | end-to-end | 757 | 0.7% | 1.8% | 5.3% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Arm / neutral, CPU FrameJac-L (end-to-end) | 244.45 | 237.42 | 425.94 | 77% |
| Arm / neutral, CPU BodyJac-W (end-to-end) | 252.96 | 248.93 | 441.24 | 76% |
| Arm / neutral, CPU FrameJac-W (compute) | 252.63 | 250.16 | 440.72 | 75% |
| Arm / neutral, CPU FrameJac-L (compute) | 241.21 | 236.28 | 415.52 | 74% |
| Arm / neutral, CPU BodyJac-W (compute) | 249.43 | 247.22 | 432.50 | 74% |
| Arm / neutral, CPU BodyJacDot-L (compute) | 507.15 | 501.70 | 825.63 | 64% |
| Arm / neutral, CPU FK (end-to-end) | 159.41 | 151.31 | 245.47 | 59% |
| Arm / neutral, CPU FK (compute) | 138.59 | 134.51 | 195.17 | 44% |
| Panda / neutral, SIMD Frame-J-vjp (compute) | 168.64 | 166.27 | 238.75 | 43% |
| Panda / neutral, SIMD Frame-vjp (end-to-end) | 336.46 | 332.53 | 476.16 | 43% |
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
| Arm / neutral | 378.24 / 382.65 | 390.13 | 176.93 / 182.03 | 715.57 |
| A1 / neutral | 623.59 / 630.91 | 626.99 | 298.05 / 306.29 | 1235.97 |
| G1 / neutral | 1152.51 / 1159.38 | 1153.33 | 595.32 / 596.67 | 2476.97 |
| Go2 / neutral | 622.66 / 630.62 | 625.65 | 306.92 / 313.73 | 1217.34 |
| Go2 / standing | 612.63 / 621.52 | 619.36 | 304.75 / 309.19 | 1232.49 |
| Go2 / crouched | 621.95 / 628.86 | 626.24 | 301.30 / 310.33 | 1247.04 |
| Panda / neutral | 475.76 / 483.61 | 478.17 | 216.85 / 226.75 | 917.59 |
| Talos / neutral | 2114.61 / 2143.76 | 2136.00 | 1171.45 / 1170.83 | 4668.53 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 966.12 / 970.82 | 968.11 | 497.23 / 502.09 | 1553.83 |
| A1 / neutral | 1576.93 / 1586.80 | 1578.67 | 851.63 / 849.38 | 2495.95 |
| G1 / neutral | 3130.17 / 3158.45 | 3142.22 | 1605.62 / 1600.07 | 5272.04 |
| Go2 / neutral | 1585.44 / 1596.24 | 1593.84 | 845.53 / 850.68 | 2501.89 |
| Go2 / standing | 1608.21 / 1626.54 | 1620.41 | 843.11 / 852.34 | 2493.79 |
| Go2 / crouched | 1638.55 / 1641.38 | 1640.12 | 837.36 / 850.15 | 2484.21 |
| Panda / neutral | 1226.83 / 1233.13 | 1231.37 | 635.53 / 637.84 | 2013.83 |
| Talos / neutral | 5771.88 / 5812.60 | 5794.03 | 3100.35 / 3189.31 | 10331.71 |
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
| A1 / neutral | 2432.28 | 2307.92 | 1145.15 | 129.47 / 129.99 | 84.01 / 84.32 | 3691.50 | 1.52x |
| G1 / neutral | 4337.33 | 4301.23 | 2198.93 | 238.09 / 239.18 | 160.56 / 161.10 | 7522.87 | 1.73x |
| Go2 / neutral | 2274.18 | 2310.11 | 1154.21 | 129.30 / 129.82 | 83.77 / 84.07 | 3697.26 | 1.63x |
| Go2 / standing | 2244.09 | 2295.38 | 1136.91 | 129.29 / 129.85 | 83.76 / 84.08 | 3704.48 | 1.65x |
| Go2 / crouched | 2260.09 | 2256.74 | 1158.74 | 129.25 / 129.85 | 83.77 / 84.03 | 3711.38 | 1.64x |
| Panda / neutral | 1753.14 | 1737.44 | 853.67 | 98.16 / 98.60 | 63.78 / 64.04 | 2853.32 | 1.63x |
| Talos / neutral | 8053.43 | 8107.06 | 4295.47 | 450.43 / 452.33 | 306.32 / 307.28 | 14940.92 | 1.86x |
<!-- bench:end simulation-fixed-gravity-comp -->

### Fixed-base sinusoidal PID

<!-- bench:begin simulation-fixed-pid-sine -->
| Model / pose | CPU ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2497.09 | 2442.88 | 1155.47 | 132.03 / 132.57 | 84.31 / 84.61 | 3778.55 | 1.51x |
| G1 / neutral | 4571.55 | 4681.12 | 2201.00 | 243.00 / 243.97 | 160.68 / 161.26 | 7823.44 | 1.71x |
| Go2 / neutral | 2427.43 | 2416.12 | 1152.05 | 131.81 / 132.37 | 84.14 / 84.46 | 3805.82 | 1.57x |
| Go2 / standing | 2381.51 | 2434.61 | 1149.77 | 131.84 / 132.37 | 84.19 / 84.48 | 3857.57 | 1.62x |
| Go2 / crouched | 2451.15 | 2423.82 | 1143.07 | 131.83 / 132.37 | 84.16 / 84.47 | 3829.02 | 1.56x |
| Panda / neutral | 1833.94 | 1873.26 | 871.73 | 100.25 / 100.67 | 64.06 / 64.34 | 3003.77 | 1.64x |
| Talos / neutral | 8598.75 | 8665.89 | 4346.02 | 459.43 / 461.23 | 307.17 / 308.20 | 15292.69 | 1.78x |
<!-- bench:end simulation-fixed-pid-sine -->

### Floating-base gravity compensation with balanced contacts

<!-- bench:begin simulation-floating-gravity-comp -->
| Model / pose | CPU ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 3153.46 | 3220.57 | 1500.52 | 151.95 / 152.76 | 96.07 / 96.51 | 4572.56 | 1.45x |
| G1 / neutral | 5251.79 | 5344.44 | 2644.41 | 260.71 / 262.06 | 174.65 / 175.36 | 8345.89 | 1.59x |
| Go2 / neutral | 3139.91 | 3252.26 | 1513.27 | 151.97 / 152.88 | 96.11 / 96.57 | 4599.05 | 1.46x |
| Go2 / standing | 3199.53 | 3181.86 | 1489.52 | 152.00 / 152.81 | 96.16 / 96.56 | 4495.59 | 1.41x |
| Go2 / crouched | 3154.72 | 3183.67 | 1493.56 | 152.00 / 152.86 | 96.11 / 96.54 | 4531.71 | 1.44x |
| Panda / neutral | 2639.83 | 2619.77 | 1174.13 | 121.36 / 122.12 | 75.08 / 75.45 | 3465.60 | 1.31x |
| Talos / neutral | 8837.48 | 9046.51 | 4958.76 | 473.34 / 475.59 | 322.21 / 323.41 | 15799.84 | 1.79x |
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

Against the fair baseline the scalar CPU CRBA is now 0.96x-1.20x of Pinocchio's time
ratio (`P` column of the speed-up tables): ahead on Arm (1.07x), G1, Panda and Talos, and
2-4% behind on A1 and Go2. The **SIMD CRBA uses the same world-frame formulation**
(15-20% faster than its previous ancestor walk on Talos and Panda), but is only level with
the scalar CPU column on Talos (0.98x - see the `S` column below): the scalar path has
hand-written AVX2 kernels for the 6x6 inertia transforms that packing robots across lanes
cannot beat on the deepest tree. The **CUDA CRBA keeps the local-frame ancestor walk**:
the world-frame version needs per-thread world transforms in global memory and was
measured 5-40% slower there (see `docs/crba_performance_investigation.md`).

<!-- bench:begin crba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 331.47 / 332.35 | 335.33 | 163.72 / 168.61 | 355.27 |
| A1 / neutral | 565.90 / 567.77 | 569.55 | 282.12 / 291.49 | 540.55 |
| G1 / neutral | 1091.63 / 1095.38 | 1116.50 | 747.11 / 753.27 | 1272.37 |
| Go2 / neutral | 562.16 / 565.22 | 569.34 | 322.21 / 330.98 | 544.41 |
| Go2 / standing | 549.81 / 552.09 | 560.11 | 314.81 / 326.81 | 532.01 |
| Go2 / crouched | 555.49 / 559.15 | 564.77 | 321.91 / 327.20 | 543.04 |
| Panda / neutral | 435.29 / 436.81 | 441.14 | 233.84 / 241.79 | 488.69 |
| Talos / neutral | 2377.35 / 2364.19 | 2437.33 | 2427.57 / 2481.27 | 2852.66 |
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
| Arm / neutral | 2125.38 | 868.58 | 223.33 | 103.63 | 2576.09 |
| A1 / neutral | 3406.50 | 1468.56 | 311.92 | 146.97 | 4199.65 |
| G1 / neutral | 6871.45 | 3726.19 | 733.37 | 358.86 | 8648.12 |
| Go2 / neutral | 3340.91 | 1431.71 | 311.29 | 147.59 | 4180.66 |
| Go2 / standing | 3316.14 | 1443.51 | 311.49 | 147.56 | 4122.32 |
| Go2 / crouched | 3333.10 | 1442.83 | 311.45 | 147.59 | 4194.66 |
| Panda / neutral | 2681.64 | 1146.00 | 300.06 | 138.29 | 3364.07 |
| Talos / neutral | 13952.83 | 9290.99 | 1590.94 | 733.73 | 17816.51 |
<!-- bench:end derivatives-rnea -->

### Mass-matrix inverse

<!-- bench:begin derivatives-minv -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 883.57 | 520.54 | 84.54 | 51.57 | 855.00 |
| A1 / neutral | 1577.78 | 925.06 | 129.03 | 85.66 | 1416.32 |
| G1 / neutral | 3873.77 | 2496.27 | 318.61 | 206.55 | 3348.19 |
| Go2 / neutral | 1584.09 | 915.05 | 129.14 | 85.71 | 1426.69 |
| Go2 / standing | 1533.91 | 907.03 | 129.14 | 85.76 | 1377.99 |
| Go2 / crouched | 1565.20 | 901.61 | 129.13 | 85.73 | 1400.71 |
| Panda / neutral | 1231.04 | 697.37 | 118.13 | 69.38 | 1106.97 |
| Talos / neutral | 10026.73 | 7114.90 | 874.31 | 542.46 | 8120.90 |
<!-- bench:end derivatives-minv -->

### ABA derivatives

<!-- bench:begin derivatives-aba -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 3458.74 | 1495.54 | 332.24 | 183.24 | 3780.64 |
| A1 / neutral | 5660.84 | 2709.95 | 482.53 | 268.29 | 5806.33 |
| G1 / neutral | 12514.93 | 6606.43 | 1215.34 | 689.52 | 13902.64 |
| Go2 / neutral | 5566.34 | 2631.16 | 481.53 | 269.22 | 5751.91 |
| Go2 / standing | 5601.43 | 2656.13 | 481.67 | 269.34 | 5715.04 |
| Go2 / crouched | 5476.91 | 2629.01 | 481.57 | 269.26 | 5694.76 |
| Panda / neutral | 4537.71 | 2034.20 | 460.56 | 249.58 | 4861.38 |
| Talos / neutral | 30280.15 | 18188.94 | 3561.24 | 1957.60 | 34958.47 |
<!-- bench:end derivatives-aba -->

Range of the scalar-CPU ratio (Articulus time / Pinocchio time) over the eight model/pose rows:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.78x - 0.83x |
| Mass-matrix inverse | 1.03x - 1.23x |
| ABA derivatives | 0.87x - 0.98x |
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
CPU, RNEA-jvp/vjp by 2.6-3.4x, ABA-jvp/vjp by 1.8-2.8x, M-matvec by 1.4-1.8x and
Minv-matvec by 1.3-2.5x (SIMD: 1.4-5.5x across the four forward products), with the gap
growing with the model size (Talos at the top of each range). Against Pinocchio's dense
baseline the scalar CPU products are 1.2-3.7x faster. The two mass-matrix reverse-mode products
avoid $2n_v$ product calls, so they are 2.5-22x (CPU) and 3.0-26x (SIMD) faster than
their finite-difference baselines.

### Forward mode: RNEA and ABA

<!-- bench:begin jvp-dynamics -->
| Model / pose | RNEA-jvp CPU / dense | RNEA-jvp SIMD / dense | RNEA-jvp CUDA f64 | RNEA-jvp CUDA f32 | RNEA-jvp Pinocchio dense | ABA-jvp CPU / dense | ABA-jvp SIMD / dense | ABA-jvp CUDA f64 | ABA-jvp CUDA f32 | ABA-jvp Pinocchio dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 947.56 / 2532.63 | 410.45 / 1083.11 | 44.38 | 14.07 | 2691.10 | 1938.72 / 3533.57 | 882.24 / 1560.69 | 103.07 | 52.04 | 3904.77 |
| A1 / neutral | 1526.87 / 4044.07 | 671.52 / 1906.57 | 76.34 | 29.87 | 4321.79 | 3128.13 / 5706.19 | 1439.90 / 2772.94 | 172.95 | 91.35 | 5932.28 |
| G1 / neutral | 2839.99 / 8278.80 | 1280.95 / 5002.96 | 142.95 | 66.59 | 9239.06 | 6083.50 / 12950.80 | 2793.29 / 7065.05 | 317.27 | 183.56 | 14665.64 |
| Go2 / neutral | 1530.73 / 4032.25 | 666.00 / 1913.00 | 76.76 | 29.89 | 4370.67 | 3123.32 / 5669.60 | 1421.52 / 2783.61 | 174.07 | 91.57 | 5888.65 |
| Go2 / standing | 1503.18 / 4027.59 | 664.82 / 1883.30 | 76.78 | 29.87 | 4357.80 | 3066.59 / 5649.13 | 1425.92 / 2786.58 | 174.19 | 91.59 | 5913.33 |
| Go2 / crouched | 1505.06 / 4055.95 | 654.14 / 1900.52 | 76.80 | 29.88 | 4282.40 | 3118.76 / 5631.32 | 1400.40 / 2800.81 | 174.17 | 91.56 | 5872.86 |
| Panda / neutral | 1140.07 / 3255.35 | 499.15 / 1460.89 | 57.48 | 20.08 | 3516.69 | 2343.84 / 4621.87 | 1058.19 / 2115.85 | 132.08 | 67.78 | 5075.93 |
| Talos / neutral | 5067.91 / 17070.16 | 2449.01 / 13387.98 | 272.80 | 130.18 | 18547.42 | 11039.43 / 30836.92 | 5336.19 / 19743.18 | 611.16 | 353.80 | 35181.68 |
<!-- bench:end jvp-dynamics -->

### Forward mode: mass matrix and its inverse

<!-- bench:begin jvp-mass -->
| Model / pose | M-matvec CPU / dense | M-matvec SIMD / dense | M-matvec CUDA f64 | M-matvec CUDA f32 | M-matvec Pinocchio dense | Minv-matvec CPU / dense | Minv-matvec SIMD / dense | Minv-matvec CUDA f64 | Minv-matvec CUDA f32 | Minv-matvec Pinocchio dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 236.09 / 353.84 | 117.24 / 184.87 | 12.30 | 4.01 | 396.52 | 712.86 / 929.18 | 405.84 / 547.34 | 50.19 | 38.31 | 899.31 |
| A1 / neutral | 422.09 / 592.02 | 198.74 / 343.22 | 20.97 | 7.94 | 592.13 | 1191.12 / 1637.29 | 679.20 / 953.31 | 83.29 | 65.40 | 1481.22 |
| G1 / neutral | 753.24 / 1168.18 | 394.70 / 954.42 | 39.90 | 17.43 | 1365.54 | 2384.16 / 4038.46 | 1304.82 / 2659.24 | 155.95 | 124.50 | 3575.30 |
| Go2 / neutral | 426.82 / 593.68 | 195.82 / 354.39 | 21.20 | 7.89 | 608.02 | 1214.10 / 1643.25 | 672.76 / 959.77 | 83.74 | 65.26 | 1478.44 |
| Go2 / standing | 416.18 / 592.11 | 199.66 / 350.98 | 21.20 | 7.91 | 584.51 | 1155.47 / 1578.23 | 678.06 / 947.61 | 83.81 | 65.27 | 1445.95 |
| Go2 / crouched | 428.91 / 584.65 | 192.99 / 339.18 | 21.19 | 7.91 | 592.09 | 1185.45 / 1636.21 | 662.93 / 943.96 | 83.81 | 65.27 | 1465.81 |
| Panda / neutral | 295.33 / 448.06 | 140.37 / 251.63 | 15.53 | 5.06 | 516.02 | 898.71 / 1233.71 | 505.42 / 715.33 | 63.34 | 48.73 | 1159.71 |
| Talos / neutral | 1351.15 / 2485.62 | 750.28 / 3213.51 | 76.49 | 35.34 | 3100.67 | 4280.30 / 10496.24 | 2474.22 / 7551.05 | 296.15 | 239.25 | 8278.50 |
<!-- bench:end jvp-mass -->

### Reverse mode: RNEA and ABA

<!-- bench:begin vjp-dynamics -->
| Model / pose | RNEA-vjp CPU / dense | RNEA-vjp SIMD / dense | RNEA-vjp CUDA f64 | RNEA-vjp CUDA f32 | RNEA-vjp Pinocchio dense | ABA-vjp CPU / dense | ABA-vjp SIMD / dense | ABA-vjp CUDA f64 | ABA-vjp CUDA f32 | ABA-vjp Pinocchio dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 870.74 / 2615.49 | 389.08 / 1061.83 | 44.92 | 16.65 | 2657.05 | 1896.31 / 3626.64 | 863.14 / 1527.09 | 106.70 | 54.39 | 3808.34 |
| A1 / neutral | 1465.32 / 3939.05 | 654.64 / 1854.81 | 77.71 | 31.84 | 4298.98 | 3116.56 / 5601.20 | 1442.31 / 2737.30 | 179.05 | 95.06 | 5833.83 |
| G1 / neutral | 2738.70 / 8165.95 | 1257.77 / 4845.96 | 145.37 | 71.02 | 8891.52 | 6016.73 / 12726.46 | 2814.83 / 6742.27 | 328.11 | 192.64 | 14196.25 |
| Go2 / neutral | 1462.51 / 3945.00 | 657.41 / 1827.63 | 77.70 | 31.95 | 4264.80 | 3069.74 / 5491.16 | 1419.29 / 2683.45 | 179.03 | 95.03 | 5771.57 |
| Go2 / standing | 1470.36 / 3920.91 | 635.90 / 1785.93 | 77.67 | 31.94 | 4227.03 | 3127.41 / 5576.81 | 1401.13 / 2676.41 | 179.08 | 95.02 | 5709.99 |
| Go2 / crouched | 1432.03 / 3904.53 | 645.05 / 1810.38 | 77.69 | 31.95 | 4265.55 | 3033.20 / 5465.99 | 1426.28 / 2715.66 | 178.93 | 95.02 | 5759.86 |
| Panda / neutral | 1093.13 / 3192.68 | 486.59 / 1423.64 | 58.27 | 22.64 | 3484.35 | 2383.16 / 4611.41 | 1073.83 / 2076.67 | 135.67 | 70.50 | 4966.19 |
| Talos / neutral | 5042.40 / 16838.64 | 2540.18 / 12937.02 | 275.93 | 137.75 | 18360.43 | 10978.52 / 30608.78 | 5344.91 / 18768.40 | 627.25 | 373.33 | 35099.20 |
<!-- bench:end vjp-dynamics -->

### Reverse mode: mass matrix and its inverse

<!-- bench:begin vjp-mass -->
| Model / pose | M-matvec-vjp CPU / dense | M-matvec-vjp SIMD / dense | M-matvec-vjp CUDA f64 | M-matvec-vjp CUDA f32 | Minv-matvec-vjp CPU / dense | Minv-matvec-vjp SIMD / dense | Minv-matvec-vjp CUDA f64 | Minv-matvec-vjp CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1766.79 / 4374.76 | 707.52 / 2151.03 | 80.72 | 26.85 | 3139.74 / 11520.44 | 1505.00 / 6469.16 | 144.84 | 63.94 |
| A1 / neutral | 2955.89 / 12319.91 | 1209.81 / 6157.30 | 142.50 | 58.59 | 5365.15 / 32606.32 | 2527.08 / 18336.58 | 246.02 | 126.78 |
| G1 / neutral | 5513.02 / 40701.92 | 2353.18 / 23102.62 | 272.76 | 134.70 | 10062.55 / 116608.50 | 4809.72 / 63832.38 | 460.05 | 277.64 |
| Go2 / neutral | 2911.49 / 11915.53 | 1205.26 / 6110.97 | 142.45 | 58.12 | 5167.84 / 30710.96 | 2494.63 / 17772.55 | 245.90 | 126.62 |
| Go2 / standing | 2916.04 / 12121.32 | 1163.80 / 6043.35 | 142.38 | 58.13 | 5291.23 / 31908.42 | 2508.66 / 18102.30 | 246.03 | 126.60 |
| Go2 / crouched | 2927.05 / 12096.71 | 1180.00 / 6186.77 | 142.46 | 58.13 | 5307.35 / 31417.26 | 2488.89 / 17801.86 | 245.98 | 126.66 |
| Panda / neutral | 2201.46 / 6835.60 | 879.14 / 3382.03 | 106.19 | 38.77 | 3988.86 / 18821.06 | 1872.08 / 10298.32 | 185.22 | 88.93 |
| Talos / neutral | 10110.16 / 141288.23 | 4442.55 / 84289.42 | 521.57 | 265.50 | 18468.60 / 406452.92 | 9305.08 / 237441.66 | 875.04 | 542.22 |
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
1.9-3.3x for SIMD): the like-for-like scalar-to-SIMD body-Jacobian speed-up is
1.2-1.8x (see the ranges table below). The `-cached` rows are in
the raw benchmark output and the CSV rather than in the main tables; for `BodyJac-L`
(ns/robot, median of the repetitions) they are:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 231.75 / 98.35 | 134.29 / 41.22 | 11.74 / 3.51 | 3.75 / 1.50 |
| A1 / neutral | 141.33 / 56.69 | 78.24 / 31.97 | 6.37 / 2.12 | 2.30 / 1.15 |
| G1 / neutral | 228.10 / 90.27 | 163.82 / 84.66 | 11.80 / 4.97 | 4.13 / 1.71 |
| Go2 / neutral | 140.30 / 56.29 | 78.99 / 31.60 | 6.16 / 2.12 | 2.30 / 1.16 |
| Go2 / standing | 135.91 / 57.01 | 77.86 / 31.96 | 6.16 / 2.12 | 2.30 / 1.15 |
| Go2 / crouched | 140.85 / 56.81 | 80.60 / 32.27 | 6.16 / 2.12 | 2.30 / 1.15 |
| Panda / neutral | 278.11 / 103.47 | 152.64 / 50.51 | 13.43 / 4.04 | 4.39 / 1.72 |
| Talos / neutral | 400.26 / 143.36 | 326.76 / 164.89 | 20.62 / 8.66 | 9.50 / 3.86 |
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
| Arm / neutral | 138.59 / 159.41 | 77.57 / 155.49 | 161.34 | 22.85 / 164.02 | 3.74 / 90.99 | 17.04 | 143.89 / 158.23 | 80.70 / 136.53 | 179.74 |
| A1 / neutral | 274.98 / 290.49 | 127.07 / 250.63 | 318.67 | 303.71 / 635.04 | 107.51 / 500.37 | 213.51 | 564.89 / 630.39 | 246.69 / 578.82 | 533.54 |
| G1 / neutral | 479.48 / 505.73 | 245.35 / 486.95 | 593.26 | 600.97 / 1242.75 | 255.19 / 1064.48 | 483.45 | 1072.68 / 1258.99 | 523.51 / 1206.98 | 1098.01 |
| Go2 / neutral | 278.56 / 297.61 | 128.95 / 248.97 | 325.54 | 455.88 / 814.61 | 174.86 / 713.81 | 344.89 | 723.10 / 817.50 | 318.21 / 785.36 | 675.49 |
| Go2 / standing | 269.40 / 285.98 | 128.78 / 251.90 | 302.05 | 455.80 / 819.25 | 176.04 / 712.66 | 346.39 | 715.62 / 822.45 | 318.80 / 791.53 | 648.57 |
| Go2 / crouched | 282.36 / 298.80 | 127.74 / 248.15 | 314.55 | 456.79 / 839.64 | 178.61 / 710.29 | 345.39 | 727.19 / 834.85 | 316.92 / 789.49 | 666.56 |
| Panda / neutral | 173.68 / 188.75 | 89.66 / 182.14 | 212.97 | 202.43 / 414.71 | 59.84 / 318.71 | 155.93 | 364.89 / 410.48 | 156.14 / 377.00 | 370.30 |
| Talos / neutral | 909.63 / 982.96 | 491.41 / 944.31 | 1280.25 | 960.76 / 2200.48 | 453.61 / 1824.88 | 806.03 | 1881.93 / 2246.82 | 967.29 / 2084.45 | 2146.87 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 213.17 / 220.57 | 115.88 / 167.36 | 262.59 | 18.07 / 228.00 | 2.74 / 125.47 | 5.12 / 224.06 | 2.44 / 126.30 | 13.41 | 311.71 / 322.44 | 145.71 / 194.66 | 438.65 | 18.79 / 331.45 | 2.58 / 153.79 | 5.12 / 324.35 | 2.68 / 158.76 | 13.19 |
| A1 / neutral | 396.69 / 410.46 | 189.01 / 277.78 | 428.92 | 192.20 / 617.92 | 83.92 / 539.85 | 5.00 / 412.11 | 2.49 / 204.47 | 13.38 | 520.95 / 536.16 | 237.44 / 322.50 | 708.32 | 191.81 / 741.60 | 85.19 / 469.52 | 5.00 / 536.27 | 2.75 / 252.28 | 13.19 |
| G1 / neutral | 691.10 / 719.33 | 361.04 / 534.10 | 872.12 | 374.59 / 1177.03 | 187.34 / 1108.14 | 5.01 / 713.98 | 2.53 / 396.92 | 13.41 | 938.99 / 967.67 | 454.05 / 630.53 | 1433.01 | 372.72 / 1425.39 | 190.43 / 957.85 | 5.00 / 957.29 | 2.71 / 489.50 | 13.19 |
| Go2 / neutral | 397.14 / 408.41 | 189.88 / 279.03 | 437.12 | 286.47 / 728.16 | 139.04 / 746.82 | 5.14 / 409.61 | 2.43 / 209.84 | 13.41 | 523.58 / 539.80 | 237.10 / 328.24 | 700.06 | 286.44 / 856.65 | 139.46 / 608.89 | 5.13 / 536.66 | 2.67 / 258.15 | 13.19 |
| Go2 / standing | 388.24 / 402.97 | 190.96 / 280.56 | 411.81 | 286.01 / 718.70 | 140.17 / 742.88 | 5.03 / 403.29 | 2.55 / 212.47 | 13.41 | 520.38 / 532.84 | 237.36 / 327.57 | 701.02 | 287.86 / 851.81 | 140.33 / 611.45 | 5.03 / 532.33 | 2.62 / 262.03 | 13.19 |
| Go2 / crouched | 400.96 / 412.56 | 190.15 / 283.45 | 423.69 | 288.36 / 732.62 | 140.58 / 745.20 | 5.04 / 413.77 | 2.45 / 211.08 | 13.41 | 530.67 / 541.71 | 237.23 / 326.79 | 704.80 | 287.94 / 864.42 | 141.40 / 603.73 | 5.00 / 540.59 | 2.76 / 260.86 | 13.19 |
| Panda / neutral | 268.78 / 280.83 | 136.19 / 205.22 | 324.12 | 129.02 / 410.64 | 54.41 / 365.61 | 5.01 / 282.91 | 2.51 / 153.00 | 13.41 | 385.33 / 399.18 | 172.63 / 241.04 | 546.46 | 128.68 / 535.29 | 53.22 / 325.05 | 5.15 / 400.44 | 2.71 / 189.93 | 13.19 |
| Talos / neutral | 1311.61 / 1362.92 | 738.64 / 1062.20 | 1778.31 | 595.07 / 2069.41 | 312.29 / 1922.25 | 5.03 / 1337.82 | 2.48 / 777.57 | 13.35 | 1712.45 / 1776.12 | 924.11 / 1229.61 | 2774.49 | 595.85 / 2496.44 | 309.88 / 1715.73 | 5.00 / 1746.61 | 2.69 / 961.45 | 13.19 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 65.96 / 192.21 | 12.61 / 96.59 | 196.73 / 64.39 | 231.75 / 237.58 | 134.29 / 142.63 | 218.93 | 249.43 / 252.96 | 138.61 / 147.02 | 273.36 | 241.21 / 244.45 | 136.61 / 144.94 | 218.33 | 252.63 / 260.03 | 140.90 / 149.56 | 277.52 |
| A1 / neutral | 98.80 / 367.69 | 22.15 / 160.00 | 361.57 / 109.44 | 141.33 / 141.75 | 78.24 / 96.06 | 123.43 | 144.95 / 149.26 | 80.13 / 98.06 | 140.44 | 141.40 / 146.47 | 80.45 / 98.01 | 117.69 | 152.03 / 153.66 | 82.33 / 100.24 | 139.42 |
| G1 / neutral | 176.85 / 659.05 | 47.64 / 337.34 | 704.58 / 210.93 | 228.10 / 232.44 | 163.82 / 201.80 | 210.26 | 240.21 / 249.29 | 166.17 / 205.28 | 260.56 | 237.20 / 240.01 | 164.93 / 204.14 | 211.11 | 246.92 / 253.11 | 168.31 / 207.73 | 262.56 |
| Go2 / neutral | 99.56 / 369.80 | 22.25 / 165.04 | 370.22 / 109.30 | 140.30 / 145.71 | 78.99 / 98.62 | 121.91 | 147.44 / 151.15 | 80.77 / 100.08 | 142.99 | 144.66 / 151.48 | 80.45 / 99.74 | 119.09 | 153.59 / 155.68 | 83.18 / 103.41 | 140.86 |
| Go2 / standing | 101.58 / 360.05 | 22.14 / 164.40 | 353.17 / 109.52 | 135.91 / 139.02 | 77.86 / 97.50 | 120.05 | 143.70 / 147.36 | 79.86 / 99.54 | 138.61 | 141.35 / 145.39 | 80.19 / 99.08 | 121.34 | 147.52 / 155.99 | 81.91 / 100.84 | 142.44 |
| Go2 / crouched | 102.10 / 378.81 | 22.59 / 166.37 | 361.37 / 109.22 | 140.85 / 144.60 | 80.60 / 99.20 | 121.93 | 147.53 / 151.50 | 82.17 / 101.13 | 141.38 | 146.48 / 149.99 | 82.30 / 100.28 | 122.95 | 154.53 / 158.72 | 83.90 / 102.29 | 143.41 |
| Panda / neutral | 79.40 / 245.32 | 16.75 / 116.38 | 255.75 / 79.97 | 278.11 / 282.78 | 152.64 / 168.11 | 251.91 | 293.52 / 297.51 | 157.06 / 173.18 | 339.12 | 281.22 / 285.36 | 154.38 / 171.34 | 248.00 | 299.21 / 303.33 | 160.60 / 176.47 | 338.85 |
| Talos / neutral | 327.24 / 1252.47 | 124.42 / 676.56 | 1434.91 / 406.37 | 400.26 / 415.79 | 326.76 / 400.38 | 396.12 | 425.82 / 440.18 | 329.52 / 406.08 | 513.67 | 412.83 / 424.32 | 330.88 / 402.67 | 395.80 | 432.17 / 450.14 | 335.97 / 408.31 | 508.30 |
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
| Arm / neutral | 180.93 / 190.63 | 87.47 / 91.48 | 205.04 | 394.39 / 404.58 | 175.51 / 176.81 | 543.35 |
| A1 / neutral | 352.71 / 365.30 | 146.77 / 155.97 | 379.51 | 658.84 / 674.40 | 288.03 / 296.26 | 891.01 |
| G1 / neutral | 629.49 / 647.27 | 287.31 / 301.04 | 729.81 | 1200.02 / 1232.91 | 561.07 / 576.81 | 1811.78 |
| Go2 / neutral | 357.33 / 370.77 | 150.56 / 157.37 | 385.61 | 667.41 / 678.97 | 290.58 / 297.77 | 893.21 |
| Go2 / standing | 348.73 / 359.43 | 147.97 / 155.89 | 364.35 | 656.38 / 668.66 | 290.56 / 292.96 | 891.02 |
| Go2 / crouched | 358.69 / 369.39 | 148.49 / 154.45 | 376.54 | 663.34 / 677.48 | 290.27 / 299.03 | 894.60 |
| Panda / neutral | 230.20 / 242.49 | 103.65 / 110.92 | 272.78 | 485.56 / 499.63 | 210.49 / 217.82 | 685.24 |
| Talos / neutral | 1186.79 / 1219.88 | 571.12 / 600.86 | 1549.28 | 2205.03 / 2242.56 | 1127.00 / 1153.93 | 3533.30 |
<!-- bench:end host-com -->

### COM Jacobian and its derivative (host)

<!-- bench:begin host-com-jacobians -->
| Model / pose | CPU COM J | SIMD COM J | Pinocchio COM J | CPU COM Jdot | SIMD COM Jdot | Pinocchio COM Jdot |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 288.11 / 302.14 | 139.39 / 143.14 | 281.07 | 490.67 / 519.22 | 211.86 / 217.08 | 1016.04 |
| A1 / neutral | 524.89 / 535.17 | 232.70 / 242.24 | 525.15 | 867.48 / 894.16 | 361.90 / 371.83 | 1725.10 |
| G1 / neutral | 965.00 / 984.31 | 470.09 / 489.40 | 1031.69 | 1622.33 / 1640.28 | 720.93 / 737.13 | 3456.09 |
| Go2 / neutral | 534.55 / 545.20 | 237.49 / 244.60 | 530.19 | 881.00 / 898.62 | 367.09 / 376.33 | 1732.79 |
| Go2 / standing | 523.96 / 546.23 | 239.03 / 243.05 | 510.87 | 859.47 / 877.04 | 365.35 / 371.38 | 1722.55 |
| Go2 / crouched | 527.40 / 548.60 | 234.69 / 243.01 | 525.25 | 887.53 / 904.14 | 363.94 / 374.58 | 1744.02 |
| Panda / neutral | 362.11 / 375.47 | 169.95 / 176.07 | 387.13 | 625.08 / 639.80 | 268.78 / 273.80 | 1310.96 |
| Talos / neutral | 1825.62 / 1866.80 | 951.51 / 1001.82 | 2126.62 | 3078.22 / 3111.88 | 1438.96 / 1475.57 | 6817.67 |
<!-- bench:end host-com-jacobians -->

### Jacobian time derivatives (host)

<!-- bench:begin host-jacdot -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree | CPU body Jdot-L | SIMD body Jdot-L | Pinocchio body Jdot-L | CPU body Jdot-W | SIMD body Jdot-W | Pinocchio body Jdot-W | CPU frame Jdot-L | SIMD frame Jdot-L | Pinocchio frame Jdot-L | CPU frame Jdot-W | SIMD frame Jdot-W | Pinocchio frame Jdot-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 363.67 / 368.30 | 163.01 / 163.37 | 405.98 | 507.15 / 509.34 | 224.64 / 226.81 | 660.12 | 461.91 / 463.78 | 217.50 / 220.95 | 518.07 | 509.61 / 512.91 | 225.31 / 226.31 | 688.01 | 460.93 / 467.51 | 217.32 / 221.77 | 548.79 |
| A1 / neutral | 641.61 / 649.85 | 273.28 / 275.94 | 685.03 | 545.56 / 550.00 | 263.20 / 268.51 | 803.46 | 524.98 / 528.67 | 259.42 / 265.21 | 738.20 | 549.68 / 553.47 | 264.38 / 270.47 | 1035.10 | 528.62 / 533.85 | 261.23 / 266.86 | 973.12 |
| G1 / neutral | 1167.56 / 1175.80 | 553.13 / 578.51 | 1443.25 | 964.08 / 966.02 | 517.39 / 539.91 | 1651.84 | 917.43 / 928.09 | 517.80 / 531.97 | 1524.93 | 964.81 / 973.41 | 526.78 / 541.93 | 2202.85 | 925.06 / 930.75 | 519.42 / 536.32 | 2062.15 |
| Go2 / neutral | 647.13 / 652.09 | 274.04 / 285.93 | 699.22 | 544.02 / 550.24 | 262.14 / 272.60 | 813.48 | 525.11 / 530.03 | 259.43 / 269.51 | 757.61 | 551.02 / 553.49 | 265.43 / 273.84 | 1187.88 | 530.17 / 534.00 | 261.10 / 270.33 | 1119.94 |
| Go2 / standing | 641.88 / 648.27 | 280.61 / 285.44 | 676.83 | 540.14 / 543.65 | 264.11 / 270.52 | 803.38 | 522.41 / 519.34 | 261.21 / 270.09 | 737.34 | 543.80 / 547.93 | 267.03 / 274.62 | 1164.86 | 524.32 / 529.79 | 262.33 / 267.36 | 1097.52 |
| Go2 / crouched | 658.03 / 660.48 | 278.74 / 289.20 | 684.42 | 559.27 / 553.90 | 268.41 / 275.65 | 808.09 | 535.15 / 540.34 | 264.79 / 270.62 | 739.99 | 555.12 / 566.98 | 271.11 / 275.97 | 1167.42 | 538.25 / 547.29 | 263.63 / 271.23 | 1109.38 |
| Panda / neutral | 457.32 / 461.92 | 196.16 / 203.86 | 534.55 | 596.43 / 607.38 | 263.40 / 268.47 | 821.85 | 541.09 / 548.70 | 254.70 / 259.42 | 659.44 | 606.33 / 603.70 | 263.65 / 267.99 | 989.26 | 551.28 / 554.34 | 255.48 / 259.96 | 824.73 |
| Talos / neutral | 2219.30 / 2253.28 | 1132.24 / 1146.34 | 2778.98 | 1797.85 / 1817.57 | 1022.98 / 1042.86 | 3218.87 | 1716.40 / 1734.29 | 1007.58 / 1031.72 | 2994.83 | 1802.45 / 1820.35 | 1028.69 / 1050.75 | 4131.39 | 1719.38 / 1735.11 | 1020.82 / 1037.26 | 3927.22 |
<!-- bench:end host-jacdot -->

### Cached Jacobian derivatives

<!-- bench:begin host-jacdot-cached -->
| Model / pose | CPU body Jdot-L | SIMD body Jdot-L | Pinocchio body Jdot-L | CPU frame Jdot-L | SIMD frame Jdot-L | Pinocchio frame Jdot-L | CPU COM Jdot | SIMD COM Jdot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 177.25 | 74.96 | 251.99 | 178.29 | 76.34 | 261.48 | 160.71 | 59.31 |
| A1 / neutral | 100.61 | 53.33 | 115.30 | 107.63 | 54.30 | 126.34 | 254.34 | 106.64 |
| G1 / neutral | 160.64 | 116.22 | 222.65 | 168.77 | 116.89 | 227.26 | 478.63 | 251.02 |
| Go2 / neutral | 100.20 | 52.73 | 115.26 | 105.87 | 53.37 | 126.38 | 255.33 | 107.53 |
| Go2 / standing | 101.58 | 52.11 | 115.26 | 108.95 | 53.23 | 126.79 | 252.44 | 107.99 |
| Go2 / crouched | 101.46 | 52.82 | 115.20 | 107.83 | 53.86 | 126.43 | 256.51 | 108.82 |
| Panda / neutral | 196.45 | 86.43 | 291.84 | 200.32 | 87.71 | 291.79 | 202.60 | 80.47 |
| Talos / neutral | 262.48 | 219.37 | 412.32 | 273.84 | 221.48 | 403.19 | 916.94 | 515.52 |
<!-- bench:end host-jacdot-cached -->

Body Jacobian derivative (local), from `(q, v)` including the kinematics versus with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 507.15 / 177.25 | 224.64 / 74.96 | 19.44 / 4.90 | 6.21 / 1.71 |
| A1 / neutral | 545.56 / 100.61 | 263.20 / 53.33 | 23.22 / 2.86 | 9.01 / 1.23 |
| G1 / neutral | 964.08 / 160.64 | 517.39 / 116.22 | 42.61 / 6.31 | 18.07 / 1.83 |
| Go2 / neutral | 544.02 / 100.20 | 262.14 / 52.73 | 23.22 / 2.86 | 9.03 / 1.23 |
| Go2 / standing | 540.14 / 101.58 | 264.11 / 52.11 | 23.21 / 2.86 | 9.04 / 1.23 |
| Go2 / crouched | 559.27 / 101.46 | 268.41 / 52.82 | 23.20 / 2.86 | 9.03 / 1.23 |
| Panda / neutral | 596.43 / 196.45 | 263.40 / 86.43 | 23.61 / 5.96 | 7.95 / 1.95 |
| Talos / neutral | 1797.85 / 262.48 | 1022.98 / 219.37 | 81.72 / 13.40 | 35.33 / 4.33 |
<!-- bench:end jacobian-derivative-cached -->

### CUDA double precision

<!-- bench:begin cuda-f64-com -->
| Model / pose | COM | COM state | COM J | COM Jdot |
|---|---:|---:|---:|---:|
| Arm / neutral | 9.12 / 52.47 | 17.99 / 73.65 | 12.65 / 88.37 | 19.83 / 95.87 |
| A1 / neutral | 14.65 / 80.31 | 30.49 / 108.57 | 20.76 / 140.94 | 35.22 / 156.19 |
| G1 / neutral | 27.69 / 141.60 | 55.84 / 183.01 | 44.24 / 254.35 | 68.28 / 278.28 |
| Go2 / neutral | 14.68 / 79.98 | 30.49 / 107.24 | 20.76 / 139.02 | 35.25 / 154.06 |
| Go2 / standing | 14.68 / 79.27 | 30.49 / 107.32 | 20.75 / 140.11 | 35.25 / 155.11 |
| Go2 / crouched | 14.67 / 79.22 | 30.49 / 107.06 | 20.77 / 138.94 | 35.24 / 153.93 |
| Panda / neutral | 11.19 / 62.64 | 23.03 / 87.56 | 15.70 / 110.20 | 25.97 / 120.54 |
| Talos / neutral | 51.23 / 253.06 | 104.77 / 319.77 | 86.69 / 461.92 | 131.10 / 506.97 |
<!-- bench:end cuda-f64-com -->

<!-- bench:begin cuda-f64-jacdot -->
| Model / pose | Tree | Body Jdot-L | Body Jdot-W | Frame Jdot-L | Frame Jdot-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 16.98 / 53.50 | 19.44 / 122.07 | 17.53 / 120.92 | 19.67 / 122.31 | 17.74 / 121.07 |
| A1 / neutral | 29.22 / 87.62 | 23.22 / 187.60 | 22.40 / 186.32 | 23.49 / 187.87 | 22.66 / 187.00 |
| G1 / neutral | 53.67 / 162.76 | 42.61 / 338.26 | 41.06 / 336.50 | 42.82 / 337.63 | 41.26 / 336.44 |
| Go2 / neutral | 29.24 / 87.53 | 23.22 / 187.94 | 22.38 / 186.57 | 23.45 / 187.98 | 22.63 / 186.85 |
| Go2 / standing | 29.24 / 87.62 | 23.21 / 188.12 | 22.38 / 186.36 | 23.46 / 188.22 | 22.63 / 186.81 |
| Go2 / crouched | 29.23 / 87.37 | 23.20 / 187.22 | 22.39 / 186.04 | 23.46 / 187.82 | 22.64 / 187.12 |
| Panda / neutral | 22.02 / 67.86 | 23.61 / 150.00 | 21.46 / 148.03 | 23.85 / 150.46 | 21.69 / 147.91 |
| Talos / neutral | 100.62 / 298.27 | 81.72 / 622.52 | 78.81 / 621.38 | 82.06 / 623.67 | 79.11 / 620.39 |
<!-- bench:end cuda-f64-jacdot -->

<!-- bench:begin cuda-f64-jacdot-cached -->
| Model / pose | Body Jdot-L cached | Frame Jdot-L cached | COM Jdot cached |
|---|---:|---:|---:|
| Arm / neutral | 1.71 | 1.78 | 2.90 |
| A1 / neutral | 1.23 | 1.31 | 6.91 |
| G1 / neutral | 1.83 | 1.92 | 15.59 |
| Go2 / neutral | 1.23 | 1.31 | 6.93 |
| Go2 / standing | 1.23 | 1.31 | 6.93 |
| Go2 / crouched | 1.23 | 1.31 | 6.93 |
| Panda / neutral | 1.95 | 2.04 | 4.96 |
| Talos / neutral | 4.33 | 4.41 | 35.12 |
<!-- bench:end cuda-f64-jacdot-cached -->

### CUDA single precision

<!-- bench:begin cuda-f32-com -->
| Model / pose | COM | COM state | COM J | COM Jdot |
|---|---:|---:|---:|---:|
| Arm / neutral | 2.82 / 26.89 | 6.71 / 38.36 | 4.08 / 43.35 | 7.20 / 47.50 |
| A1 / neutral | 4.75 / 39.98 | 11.90 / 53.61 | 8.47 / 71.87 | 12.74 / 77.31 |
| G1 / neutral | 10.89 / 70.28 | 25.20 / 91.57 | 17.65 / 133.19 | 31.07 / 146.88 |
| Go2 / neutral | 4.75 / 40.01 | 11.89 / 53.78 | 8.43 / 71.85 | 12.73 / 77.18 |
| Go2 / standing | 4.75 / 40.01 | 11.89 / 53.60 | 8.43 / 71.86 | 12.74 / 77.43 |
| Go2 / crouched | 4.75 / 40.05 | 11.89 / 53.69 | 8.43 / 72.19 | 12.73 / 77.26 |
| Panda / neutral | 3.45 / 32.22 | 8.62 / 43.71 | 5.34 / 55.64 | 9.11 / 58.65 |
| Talos / neutral | 22.20 / 129.82 | 47.64 / 162.55 | 43.04 / 245.90 | 64.43 / 267.49 |
<!-- bench:end cuda-f32-com -->

<!-- bench:begin cuda-f32-jacdot -->
| Model / pose | Tree | Body Jdot-L | Body Jdot-W | Frame Jdot-L | Frame Jdot-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 5.88 / 26.36 | 6.21 / 66.71 | 6.13 / 66.56 | 6.27 / 66.77 | 6.18 / 66.76 |
| A1 / neutral | 11.41 / 42.68 | 9.01 / 102.98 | 9.00 / 103.04 | 9.03 / 103.19 | 9.00 / 102.89 |
| G1 / neutral | 25.05 / 81.28 | 18.07 / 176.75 | 18.02 / 176.88 | 18.10 / 177.21 | 18.05 / 177.37 |
| Go2 / neutral | 11.39 / 42.54 | 9.03 / 102.99 | 8.99 / 103.02 | 9.04 / 102.68 | 9.00 / 103.32 |
| Go2 / standing | 11.38 / 42.50 | 9.04 / 103.10 | 9.01 / 103.10 | 9.04 / 103.28 | 9.00 / 102.87 |
| Go2 / crouched | 11.39 / 42.56 | 9.03 / 102.70 | 8.99 / 103.13 | 9.04 / 102.80 | 9.01 / 102.90 |
| Panda / neutral | 7.91 / 31.84 | 7.95 / 82.00 | 7.85 / 82.45 | 8.08 / 82.27 | 7.98 / 82.03 |
| Talos / neutral | 47.92 / 152.77 | 35.33 / 322.17 | 35.24 / 322.03 | 35.45 / 321.06 | 35.33 / 321.84 |
<!-- bench:end cuda-f32-jacdot -->

<!-- bench:begin cuda-f32-jacdot-cached -->
| Model / pose | Body Jdot-L cached | Frame Jdot-L cached | COM Jdot cached |
|---|---:|---:|---:|
| Arm / neutral | 1.71 | 1.78 | 2.90 |
| A1 / neutral | 1.23 | 1.31 | 6.91 |
| G1 / neutral | 1.83 | 1.92 | 15.59 |
| Go2 / neutral | 1.23 | 1.31 | 6.93 |
| Go2 / standing | 1.23 | 1.31 | 6.93 |
| Go2 / crouched | 1.23 | 1.31 | 6.93 |
| Panda / neutral | 1.95 | 2.04 | 4.96 |
| Talos / neutral | 4.33 | 4.41 | 35.12 |
<!-- bench:end cuda-f32-jacdot-cached -->

### Speed-ups

Compute-only, in the same `P / S / C64 / C32` notation as the sections below.

<!-- bench:begin speedup-com -->
| Model / pose | COM P / S / C64 / C32 | COM state P / S / C64 / C32 | COM J P / S / C64 / C32 | COM Jdot P / S / C64 / C32 |
|---|---:|---:|---:|---:|
| Arm / neutral | 1.13x / 2.07x / 19.83x / 64.12x | 1.38x / 2.25x / 21.92x / 58.82x | 0.98x / 2.07x / 22.78x / 70.62x | 2.07x / 2.32x / 24.75x / 68.13x |
| A1 / neutral | 1.08x / 2.40x / 24.08x / 74.24x | 1.35x / 2.29x / 21.61x / 55.36x | 1.00x / 2.26x / 25.28x / 61.98x | 1.99x / 2.40x / 24.63x / 68.08x |
| G1 / neutral | 1.16x / 2.19x / 22.74x / 57.79x | 1.51x / 2.14x / 21.49x / 47.62x | 1.07x / 2.05x / 21.81x / 54.66x | 2.13x / 2.25x / 23.76x / 52.21x |
| Go2 / neutral | 1.08x / 2.37x / 24.35x / 75.20x | 1.34x / 2.30x / 21.89x / 56.14x | 0.99x / 2.25x / 25.75x / 63.42x | 1.97x / 2.40x / 24.99x / 69.19x |
| Go2 / standing | 1.04x / 2.36x / 23.76x / 73.35x | 1.36x / 2.26x / 21.53x / 55.19x | 0.98x / 2.19x / 25.25x / 62.15x | 2.00x / 2.35x / 24.38x / 67.48x |
| Go2 / crouched | 1.05x / 2.42x / 24.45x / 75.47x | 1.35x / 2.29x / 21.75x / 55.79x | 1.00x / 2.25x / 25.39x / 62.55x | 1.97x / 2.44x / 25.19x / 69.72x |
| Panda / neutral | 1.18x / 2.22x / 20.57x / 66.74x | 1.41x / 2.31x / 21.08x / 56.36x | 1.07x / 2.13x / 23.07x / 67.80x | 2.10x / 2.33x / 24.06x / 68.58x |
| Talos / neutral | 1.31x / 2.08x / 23.16x / 53.46x | 1.60x / 1.96x / 21.05x / 46.28x | 1.16x / 1.92x / 21.06x / 42.42x | 2.21x / 2.14x / 23.48x / 47.78x |
<!-- bench:end speedup-com -->

<!-- bench:begin speedup-jacdot -->
| Model / pose | Tree P / S / C64 / C32 | Body Jdot-L P / S / C64 / C32 | Body Jdot-W P / S / C64 / C32 | Frame Jdot-L P / S / C64 / C32 | Frame Jdot-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.12x / 2.23x / 21.42x / 61.87x | 1.30x / 2.26x / 26.09x / 81.72x | 1.12x / 2.12x / 26.35x / 75.39x | 1.35x / 2.26x / 25.91x / 81.31x | 1.19x / 2.12x / 25.98x / 74.56x |
| A1 / neutral | 1.07x / 2.35x / 21.96x / 56.25x | 1.47x / 2.07x / 23.49x / 60.57x | 1.41x / 2.02x / 23.44x / 58.35x | 1.88x / 2.08x / 23.40x / 60.89x | 1.84x / 2.02x / 23.33x / 58.76x |
| G1 / neutral | 1.24x / 2.11x / 21.75x / 46.61x | 1.71x / 1.86x / 22.62x / 53.35x | 1.66x / 1.77x / 22.35x / 50.92x | 2.28x / 1.83x / 22.53x / 53.32x | 2.23x / 1.78x / 22.42x / 51.25x |
| Go2 / neutral | 1.08x / 2.36x / 22.13x / 56.82x | 1.50x / 2.08x / 23.43x / 60.26x | 1.44x / 2.02x / 23.46x / 58.39x | 2.16x / 2.08x / 23.49x / 60.95x | 2.11x / 2.03x / 23.43x / 58.89x |
| Go2 / standing | 1.05x / 2.29x / 21.96x / 56.43x | 1.49x / 2.05x / 23.27x / 59.78x | 1.41x / 2.00x / 23.34x / 57.98x | 2.14x / 2.04x / 23.18x / 60.18x | 2.09x / 2.00x / 23.17x / 58.26x |
| Go2 / crouched | 1.04x / 2.36x / 22.51x / 57.79x | 1.44x / 2.08x / 24.11x / 61.92x | 1.38x / 2.02x / 23.90x / 59.51x | 2.10x / 2.05x / 23.66x / 61.43x | 2.06x / 2.04x / 23.77x / 59.76x |
| Panda / neutral | 1.17x / 2.33x / 20.77x / 57.82x | 1.38x / 2.26x / 25.27x / 75.06x | 1.22x / 2.12x / 25.21x / 68.94x | 1.63x / 2.30x / 25.43x / 75.07x | 1.50x / 2.16x / 25.42x / 69.06x |
| Talos / neutral | 1.25x / 1.96x / 22.06x / 46.31x | 1.79x / 1.76x / 22.00x / 50.88x | 1.74x / 1.70x / 21.78x / 48.71x | 2.29x / 1.75x / 21.96x / 50.84x | 2.28x / 1.68x / 21.74x / 48.67x |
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
| Arm / neutral | 21.06 / 71.47 | 58.12 / 113.90 | 21.56 / 129.02 |
| A1 / neutral | 32.58 / 112.67 | 88.45 / 188.16 | 32.62 / 278.87 |
| G1 / neutral | 61.09 / 211.75 | 163.96 / 351.43 | 71.36 / 838.60 |
| Go2 / neutral | 32.79 / 113.34 | 88.75 / 188.47 | 32.63 / 279.41 |
| Go2 / standing | 32.81 / 113.28 | 88.69 / 188.50 | 32.62 / 279.13 |
| Go2 / crouched | 32.79 / 113.32 | 88.72 / 188.34 | 32.60 / 279.08 |
| Panda / neutral | 24.31 / 86.74 | 67.32 / 144.76 | 29.09 / 185.15 |
| Talos / neutral | 114.86 / 378.38 | 311.43 / 640.97 | 176.16 / 2751.24 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.70 / 184.41 | 0.88 / 69.84 | 9.66 / 208.57 |
| A1 / neutral | 13.85 / 284.61 | 15.24 / 704.00 | 29.20 / 912.20 |
| G1 / neutral | 24.64 / 510.51 | 30.49 / 1374.35 | 55.10 / 1750.73 |
| Go2 / neutral | 13.74 / 283.58 | 23.90 / 1020.15 | 37.74 / 1229.40 |
| Go2 / standing | 13.75 / 284.02 | 23.88 / 1021.22 | 37.70 / 1231.26 |
| Go2 / crouched | 13.74 / 283.21 | 23.89 / 1021.30 | 37.67 / 1230.12 |
| Panda / neutral | 10.39 / 218.52 | 10.15 / 466.61 | 20.53 / 632.43 |
| Talos / neutral | 45.60 / 931.48 | 46.71 / 2220.58 | 92.35 / 2907.88 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 12.20 / 120.10 | 0.63 / 61.97 | 0.65 / 62.09 | 14.95 / 122.47 | 0.63 / 64.83 | 0.65 / 64.85 |
| A1 / neutral | 19.77 / 189.96 | 8.61 / 396.88 | 0.64 / 91.31 | 25.14 / 193.75 | 8.62 / 403.14 | 0.64 / 97.38 |
| G1 / neutral | 35.63 / 336.41 | 16.28 / 776.70 | 0.64 / 157.52 | 45.71 / 345.20 | 16.27 / 786.15 | 0.64 / 166.78 |
| Go2 / neutral | 19.67 / 189.76 | 12.32 / 559.10 | 0.64 / 91.53 | 24.99 / 193.99 | 12.33 / 560.90 | 0.64 / 97.20 |
| Go2 / standing | 19.65 / 188.29 | 12.33 / 557.56 | 0.64 / 91.41 | 24.99 / 194.26 | 12.33 / 562.07 | 0.64 / 97.14 |
| Go2 / crouched | 19.67 / 187.42 | 12.32 / 557.69 | 0.64 / 91.25 | 24.99 / 193.29 | 12.33 / 562.48 | 0.64 / 96.85 |
| Panda / neutral | 15.16 / 152.54 | 5.88 / 276.06 | 0.64 / 73.53 | 19.04 / 155.96 | 5.93 / 280.66 | 0.64 / 77.45 |
| Talos / neutral | 66.30 / 613.17 | 26.24 / 1264.33 | 0.64 / 277.60 | 85.59 / 631.47 | 26.23 / 1287.44 | 0.64 / 296.38 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.48 / 47.94 | 11.74 / 115.01 | 12.26 / 115.05 | 11.92 / 115.11 | 12.45 / 115.12 |
| A1 / neutral | 4.92 / 77.27 | 6.37 / 170.01 | 6.58 / 170.35 | 6.72 / 170.07 | 6.92 / 171.30 |
| G1 / neutral | 8.52 / 141.71 | 11.80 / 307.44 | 12.23 / 307.57 | 12.16 / 307.61 | 12.55 / 307.60 |
| Go2 / neutral | 4.92 / 77.35 | 6.16 / 170.31 | 6.38 / 169.98 | 6.60 / 170.12 | 6.81 / 171.02 |
| Go2 / standing | 4.92 / 77.20 | 6.16 / 169.93 | 6.38 / 170.36 | 6.58 / 169.64 | 6.81 / 170.37 |
| Go2 / crouched | 4.92 / 77.23 | 6.16 / 170.06 | 6.38 / 170.28 | 6.59 / 170.14 | 6.81 / 170.83 |
| Panda / neutral | 3.54 / 60.34 | 13.43 / 139.99 | 14.01 / 140.86 | 13.63 / 140.20 | 14.22 / 140.36 |
| Talos / neutral | 15.31 / 258.17 | 20.62 / 561.75 | 21.38 / 562.81 | 20.86 / 561.78 | 21.62 / 563.66 |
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
| Arm / neutral | 5.71 / 34.38 | 39.91 / 73.77 | 6.63 / 73.03 |
| A1 / neutral | 11.82 / 54.78 | 65.62 / 118.82 | 12.51 / 146.95 |
| G1 / neutral | 26.50 / 104.27 | 124.52 / 220.78 | 29.40 / 424.65 |
| Go2 / neutral | 11.77 / 55.10 | 65.58 / 120.37 | 12.57 / 148.54 |
| Go2 / standing | 11.78 / 55.37 | 65.61 / 120.03 | 12.57 / 149.63 |
| Go2 / crouched | 11.78 / 54.82 | 65.60 / 119.68 | 12.56 / 148.00 |
| Panda / neutral | 8.66 / 42.20 | 50.28 / 91.19 | 11.01 / 99.86 |
| Talos / neutral | 52.06 / 196.40 | 235.79 / 414.81 | 74.33 / 1379.26 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.58 / 94.74 | 0.53 / 35.84 | 3.11 / 107.66 |
| A1 / neutral | 4.37 / 145.06 | 6.11 / 351.54 | 11.32 / 459.16 |
| G1 / neutral | 9.57 / 255.80 | 11.37 / 690.89 | 21.19 / 882.03 |
| Go2 / neutral | 4.37 / 145.44 | 8.57 / 511.03 | 13.78 / 620.12 |
| Go2 / standing | 4.36 / 144.45 | 8.57 / 512.28 | 13.91 / 621.48 |
| Go2 / crouched | 4.36 / 144.68 | 8.55 / 510.11 | 13.78 / 621.08 |
| Panda / neutral | 3.15 / 120.89 | 4.25 / 242.80 | 7.98 / 335.23 |
| Talos / neutral | 18.23 / 469.14 | 18.49 / 1117.23 | 36.76 / 1463.94 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 3.62 / 69.84 | 0.49 / 32.55 | 0.51 / 32.22 | 6.11 / 71.60 | 0.50 / 33.92 | 0.51 / 33.94 |
| A1 / neutral | 7.78 / 104.01 | 2.92 / 207.37 | 0.51 / 46.14 | 10.61 / 106.30 | 2.79 / 209.41 | 0.51 / 49.41 |
| G1 / neutral | 15.92 / 177.37 | 7.68 / 390.79 | 0.51 / 80.36 | 23.10 / 185.04 | 7.63 / 395.68 | 0.51 / 86.56 |
| Go2 / neutral | 7.76 / 103.70 | 5.82 / 286.05 | 0.52 / 46.02 | 10.53 / 106.02 | 5.84 / 288.01 | 0.52 / 49.31 |
| Go2 / standing | 7.75 / 103.60 | 5.82 / 286.99 | 0.52 / 46.06 | 10.52 / 105.75 | 5.84 / 289.17 | 0.52 / 49.26 |
| Go2 / crouched | 7.75 / 103.73 | 5.81 / 286.40 | 0.52 / 46.04 | 10.52 / 105.88 | 5.83 / 288.59 | 0.52 / 49.58 |
| Panda / neutral | 5.85 / 84.16 | 1.93 / 141.99 | 0.53 / 37.32 | 7.86 / 86.92 | 1.94 / 144.30 | 0.52 / 39.17 |
| Talos / neutral | 29.72 / 319.20 | 12.20 / 645.29 | 0.51 / 142.27 | 43.67 / 332.38 | 12.23 / 659.03 | 0.51 / 155.97 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.30 / 23.94 | 3.75 / 62.89 | 3.78 / 62.87 | 3.83 / 62.84 | 3.86 / 62.85 |
| A1 / neutral | 1.88 / 38.67 | 2.30 / 96.62 | 2.31 / 96.65 | 2.37 / 96.56 | 2.38 / 96.44 |
| G1 / neutral | 5.01 / 70.51 | 4.13 / 162.63 | 4.15 / 162.87 | 4.22 / 162.98 | 4.23 / 162.10 |
| Go2 / neutral | 1.88 / 38.24 | 2.30 / 96.86 | 2.31 / 96.67 | 2.36 / 96.75 | 2.38 / 96.66 |
| Go2 / standing | 1.88 / 38.38 | 2.30 / 96.40 | 2.31 / 96.44 | 2.36 / 96.53 | 2.38 / 96.66 |
| Go2 / crouched | 1.88 / 38.30 | 2.30 / 96.51 | 2.31 / 96.47 | 2.36 / 96.52 | 2.38 / 96.42 |
| Panda / neutral | 1.54 / 30.32 | 4.39 / 79.68 | 4.41 / 79.97 | 4.46 / 79.86 | 4.49 / 79.61 |
| Talos / neutral | 9.03 / 132.32 | 9.50 / 296.14 | 9.52 / 295.32 | 9.58 / 296.78 | 9.63 / 296.54 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.21x - 3.69x | 1.93x - 2.08x |
| ABA | 1.32x - 1.46x | 1.54x - 1.59x |
| CRBA | 2.37x - 3.25x | 1.77x - 1.99x |
| Forward kinematics | 2.50x - 3.38x | 1.81x - 2.00x |
| Frame poses | 1.66x - 2.79x | 1.92x - 2.00x |
| Body velocity | 2.23x - 3.37x | 1.72x - 1.92x |
| Body acceleration | 1.96x - 2.45x | 1.71x - 1.90x |
| Target frame velocity | 1.22x - 1.26x | 1.93x - 1.99x |
| Jacobian tree | 1.70x - 2.61x | 1.95x - 2.02x |
| Body Jacobian, local (with FK) | 2.17x - 3.13x | 1.76x - 1.90x |
| Frame Jacobian, local (with FK) | 2.18x - 3.11x | 1.76x - 1.89x |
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
| Arm / neutral | 1.89x / 2.14x / 17.96x / 66.21x | 1.61x / 1.94x / 16.62x / 24.21x | 1.07x / 2.02x / 15.38x / 49.96x |
| A1 / neutral | 1.98x / 2.09x / 19.14x / 52.76x | 1.58x / 1.85x / 17.83x / 24.03x | 0.96x / 2.01x / 17.35x / 45.23x |
| G1 / neutral | 2.15x / 1.94x / 18.87x / 43.49x | 1.68x / 1.95x / 19.09x / 25.14x | 1.17x / 1.46x / 15.30x / 37.13x |
| Go2 / neutral | 1.96x / 2.03x / 18.99x / 52.89x | 1.58x / 1.88x / 17.86x / 24.18x | 0.97x / 1.74x / 17.23x / 44.72x |
| Go2 / standing | 2.01x / 2.01x / 18.67x / 51.98x | 1.55x / 1.91x / 18.13x / 24.51x | 0.97x / 1.75x / 16.86x / 43.73x |
| Go2 / crouched | 2.01x / 2.06x / 18.97x / 52.80x | 1.52x / 1.96x / 18.47x / 24.98x | 0.98x / 1.73x / 17.04x / 44.22x |
| Panda / neutral | 1.93x / 2.19x / 19.57x / 54.95x | 1.64x / 1.93x / 18.22x / 24.40x | 1.12x / 1.86x / 14.96x / 39.55x |
| Talos / neutral | 2.21x / 1.81x / 18.41x / 40.62x | 1.79x / 1.86x / 18.53x / 24.48x | 1.20x / 0.98x / 13.50x / 31.98x |
<!-- bench:end speedup-dynamics -->

### Derivatives speed-ups

Same columns and conventions as the dynamics table above (`P` = Pinocchio time /
Articulus CPU time, `S` = scalar CPU / SIMD, `C64` / `C32` = scalar CPU / CUDA in double /
float; above `1.00x` means the first is faster). `P` is the reciprocal of the ratio
shown in the "Analytical derivatives" section.

<!-- bench:begin speedup-derivatives -->
| Model / pose | RNEA-deriv P / S / C64 / C32 | Minv P / S / C64 / C32 | ABA-deriv P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.21x / 2.45x / 9.52x / 20.51x | 0.97x / 1.70x / 10.45x / 17.13x | 1.09x / 2.31x / 10.41x / 18.88x |
| A1 / neutral | 1.23x / 2.32x / 10.92x / 23.18x | 0.90x / 1.71x / 12.23x / 18.42x | 1.03x / 2.09x / 11.73x / 21.10x |
| G1 / neutral | 1.26x / 1.84x / 9.37x / 19.15x | 0.86x / 1.55x / 12.16x / 18.75x | 1.11x / 1.89x / 10.30x / 18.15x |
| Go2 / neutral | 1.25x / 2.33x / 10.73x / 22.64x | 0.90x / 1.73x / 12.27x / 18.48x | 1.03x / 2.12x / 11.56x / 20.68x |
| Go2 / standing | 1.24x / 2.30x / 10.65x / 22.47x | 0.90x / 1.69x / 11.88x / 17.89x | 1.02x / 2.11x / 11.63x / 20.80x |
| Go2 / crouched | 1.26x / 2.31x / 10.70x / 22.58x | 0.89x / 1.74x / 12.12x / 18.26x | 1.04x / 2.08x / 11.37x / 20.34x |
| Panda / neutral | 1.25x / 2.34x / 8.94x / 19.39x | 0.90x / 1.77x / 10.42x / 17.74x | 1.07x / 2.23x / 9.85x / 18.18x |
| Talos / neutral | 1.28x / 1.50x / 8.77x / 19.02x | 0.81x / 1.41x / 11.47x / 18.48x | 1.15x / 1.66x / 8.50x / 15.47x |
<!-- bench:end speedup-derivatives -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.16x / 1.79x / 15.92x / 53.77x | 0.75x / 6.11x / 25.91x / 42.98x | 1.25x / 1.78x / 14.90x / 46.24x |
| A1 / neutral | 1.16x / 2.16x / 19.85x / 62.90x | 0.70x / 2.82x / 19.93x / 49.70x | 0.94x / 2.29x / 19.35x / 49.90x |
| G1 / neutral | 1.24x / 1.95x / 19.46x / 50.09x | 0.80x / 2.36x / 19.71x / 52.87x | 1.02x / 2.05x / 19.47x / 50.62x |
| Go2 / neutral | 1.17x / 2.16x / 20.27x / 63.74x | 0.76x / 2.61x / 19.08x / 53.21x | 0.93x / 2.27x / 19.16x / 52.49x |
| Go2 / standing | 1.12x / 2.09x / 19.60x / 61.74x | 0.76x / 2.59x / 19.09x / 53.21x | 0.91x / 2.24x / 18.98x / 51.44x |
| Go2 / crouched | 1.11x / 2.21x / 20.55x / 64.72x | 0.76x / 2.56x / 19.12x / 53.43x | 0.92x / 2.29x / 19.30x / 52.77x |
| Panda / neutral | 1.23x / 1.94x / 16.71x / 55.22x | 0.77x / 3.38x / 19.95x / 47.68x | 1.01x / 2.34x / 17.77x / 45.71x |
| Talos / neutral | 1.41x / 1.85x / 19.95x / 49.91x | 0.84x / 2.12x / 20.57x / 51.97x | 1.14x / 1.95x / 20.38x / 51.19x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.23x / 1.84x / 17.47x / 58.89x | 6.59x / 28.61x / 36.88x | 2.62x / 2.10x / 7.93x / 10.00x | 1.41x / 2.14x / 20.84x / 51.00x | 7.28x / 29.73x / 37.78x | 2.58x / 1.91x / 7.93x / 10.00x |
| A1 / neutral | 1.08x / 2.10x / 20.06x / 50.97x | 2.29x / 22.32x / 65.89x | 2.67x / 2.01x / 7.85x / 9.78x | 1.36x / 2.19x / 20.72x / 49.12x | 2.25x / 22.26x / 68.76x | 2.64x / 1.82x / 7.85x / 9.77x |
| G1 / neutral | 1.26x / 1.91x / 19.40x / 43.40x | 2.00x / 23.01x / 48.78x | 2.68x / 1.98x / 7.82x / 9.80x | 1.53x / 2.07x / 20.54x / 40.64x | 1.96x / 22.90x / 48.85x | 2.64x / 1.85x / 7.81x / 9.81x |
| Go2 / neutral | 1.10x / 2.09x / 20.19x / 51.15x | 2.06x / 23.25x / 49.18x | 2.61x / 2.12x / 8.06x / 9.90x | 1.34x / 2.21x / 20.95x / 49.71x | 2.05x / 23.24x / 49.08x | 2.57x / 1.92x / 8.01x / 9.86x |
| Go2 / standing | 1.06x / 2.03x / 19.75x / 50.08x | 2.04x / 23.20x / 49.18x | 2.66x / 1.97x / 7.87x / 9.66x | 1.35x / 2.19x / 20.82x / 49.44x | 2.05x / 23.35x / 49.28x | 2.62x / 1.92x / 7.87x / 9.72x |
| Go2 / crouched | 1.06x / 2.11x / 20.39x / 51.71x | 2.05x / 23.40x / 49.64x | 2.66x / 2.06x / 7.88x / 9.69x | 1.33x / 2.24x / 21.24x / 50.45x | 2.04x / 23.35x / 49.41x | 2.64x / 1.81x / 7.84x / 9.64x |
| Panda / neutral | 1.21x / 1.97x / 17.73x / 45.95x | 2.37x / 21.94x / 66.86x | 2.68x / 1.99x / 7.79x / 9.51x | 1.42x / 2.23x / 20.24x / 49.01x | 2.42x / 21.72x / 66.25x | 2.56x / 1.90x / 8.04x / 9.86x |
| Talos / neutral | 1.36x / 1.78x / 19.78x / 44.14x | 1.91x / 22.68x / 48.78x | 2.65x / 2.03x / 7.87x / 9.89x | 1.62x / 1.85x / 20.01x / 39.21x | 1.92x / 22.72x / 48.72x | 2.64x / 1.86x / 7.81x / 9.80x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 0.98x / 5.23x / 26.55x / 50.54x | 0.94x / 1.73x / 19.73x / 61.78x | 1.10x / 1.80x / 20.35x / 66.04x | 0.91x / 1.77x / 20.24x / 62.98x | 1.10x / 1.79x / 20.30x / 65.46x |
| A1 / neutral | 1.11x / 4.46x / 20.10x / 52.44x | 0.87x / 1.81x / 22.17x / 61.36x | 0.97x / 1.81x / 22.04x / 62.71x | 0.83x / 1.76x / 21.05x / 59.60x | 0.92x / 1.85x / 21.96x / 63.81x |
| G1 / neutral | 1.19x / 3.71x / 20.76x / 35.32x | 0.92x / 1.39x / 19.34x / 55.26x | 1.08x / 1.45x / 19.65x / 57.94x | 0.89x / 1.44x / 19.51x / 56.25x | 1.06x / 1.47x / 19.67x / 58.34x |
| Go2 / neutral | 1.10x / 4.47x / 20.26x / 52.82x | 0.87x / 1.78x / 22.76x / 61.00x | 0.97x / 1.83x / 23.11x / 63.83x | 0.82x / 1.80x / 21.93x / 61.17x | 0.92x / 1.85x / 22.57x / 64.64x |
| Go2 / standing | 1.08x / 4.59x / 20.63x / 53.91x | 0.88x / 1.75x / 22.06x / 59.14x | 0.96x / 1.80x / 22.52x / 62.17x | 0.86x / 1.76x / 21.47x / 59.77x | 0.97x / 1.80x / 21.65x / 62.10x |
| Go2 / crouched | 1.07x / 4.52x / 20.76x / 54.19x | 0.87x / 1.75x / 22.85x / 61.28x | 0.96x / 1.80x / 23.13x / 63.82x | 0.84x / 1.78x / 22.22x / 61.94x | 0.93x / 1.84x / 22.70x / 65.05x |
| Panda / neutral | 1.01x / 4.74x / 22.45x / 51.64x | 0.91x / 1.82x / 20.71x / 63.41x | 1.16x / 1.87x / 20.95x / 66.50x | 0.88x / 1.82x / 20.63x / 63.05x | 1.13x / 1.86x / 21.04x / 66.71x |
| Talos / neutral | 1.24x / 2.63x / 21.37x / 36.25x | 0.99x / 1.22x / 19.41x / 42.15x | 1.21x / 1.29x / 19.92x / 44.71x | 0.96x / 1.25x / 19.79x / 43.08x | 1.18x / 1.29x / 19.99x / 44.88x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.89x - 2.21x | 1.81x - 2.19x | 17.96x - 19.57x | 40.62x - 66.21x |
| ABA | 1.52x - 1.79x | 1.85x - 1.96x | 16.62x - 19.09x | 24.03x - 25.14x |
| CRBA | 0.96x - 1.20x | 0.98x - 2.02x | 13.50x - 17.35x | 31.98x - 49.96x |
| Forward kinematics | 1.11x - 1.41x | 1.79x - 2.21x | 15.92x - 20.55x | 49.91x - 64.72x |
| Frame poses | 0.70x - 0.84x | 2.12x - 6.11x | 19.08x - 25.91x | 42.98x - 53.43x |
| FK + frames | 0.91x - 1.25x | 1.78x - 2.34x | 14.90x - 20.38x | 45.71x - 52.77x |
| Body velocity | 1.06x - 1.36x | 1.78x - 2.11x | 17.47x - 20.39x | 43.40x - 58.89x |
| Target frame velocity | 2.61x - 2.68x | 1.97x - 2.12x | 7.79x - 8.06x | 9.51x - 10.00x |
| Body acceleration | 1.33x - 1.62x | 1.85x - 2.24x | 20.01x - 21.24x | 39.21x - 51.00x |
| Target frame acceleration | 2.56x - 2.64x | 1.81x - 1.92x | 7.81x - 8.04x | 9.64x - 10.00x |
| Jacobian tree (cached) | 0.98x - 1.24x | 2.63x - 5.23x | 20.10x - 26.55x | 35.32x - 54.19x |
| Body Jacobian, local (with FK) | 0.87x - 0.99x | 1.22x - 1.82x | 19.34x - 22.85x | 42.15x - 63.41x |
| Body Jacobian, world (with FK) | 0.96x - 1.21x | 1.29x - 1.87x | 19.65x - 23.13x | 44.71x - 66.50x |
| Frame Jacobian, local (with FK) | 0.82x - 0.96x | 1.25x - 1.82x | 19.51x - 22.22x | 43.08x - 63.05x |
| Frame Jacobian, world (with FK) | 0.92x - 1.18x | 1.29x - 1.86x | 19.67x - 22.70x | 44.88x - 66.71x |
| RNEA derivatives | 1.21x - 1.28x | 1.50x - 2.45x | 8.77x - 10.92x | 19.02x - 23.18x |
| Mass-matrix inverse | 0.81x - 0.97x | 1.41x - 1.77x | 10.42x - 12.27x | 17.13x - 18.75x |
| ABA derivatives | 1.02x - 1.15x | 1.66x - 2.31x | 8.50x - 11.73x | 15.47x - 21.10x |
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
  1.8-2.2x for RNEA, 1.9-2.0x for ABA, 1.8-2.2x for forward kinematics and
  2.1-6.1x for frame poses, and by 1.2-1.9x for target Jacobians when both
  include the support-path FK. CRBA is the exception: 0.98-2.02x, level on Talos,
  because the scalar CPU CRBA uses hand-vectorized 6x6 kernels that are hard to
  beat on the deepest tree (see the CRBA section). Well under the four lanes
  of a double pack is expected, because these kernels are memory-heavy. Two
  rows exceed the lane count: the cached Jacobian tree (2.6-5.2x) and frame
  poses on the 7-DoF arm (6.1x). They do so little work per robot that the
  scalar call is dominated by fixed per-call cost, so those ratios are not a
  throughput statement. The target-frame velocity and acceleration queries,
  about 5 ns per scalar call, gain 1.8-2.1x.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing for dynamics is 13.5-19.6x lower per robot than one
  scalar CPU robot in double precision (RNEA 18.0-19.6x, ABA 16.6-19.1x, CRBA
  13.5-17.4x) and 24-66x lower in single precision (RNEA 40.6-66.2x, ABA
  24.0-25.1x, CRBA 32.0-50.0x), at 4096 robots (this snapshot's CUDA batch size
  - see "What was measured" above). Across all measured operations (dynamics,
  kinematics, and Jacobians) the range widens to 13.5-26.6x in double
  precision and 24.0-66.7x in single precision, apart from the target-frame
  velocity and acceleration queries (7.8-8.1x and 9.5-10.0x), whose scalar call
  takes only about 5 ns. The gain from single precision
  over double on the same CUDA kernel is far from uniform (see "What single
  precision buys on the GPU" above): 2.5-3.4x for forward kinematics, 2.2-3.7x
  for RNEA, 2.4-3.3x for CRBA, 1.3-1.5x for ABA, and only 1.2-1.3x for the
  target-frame queries.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the scalar Pinocchio reference for RNEA (1.89-2.21x)
  and ABA (1.52-1.79x) and for the kinematics operations that do real per-body
  work: forward kinematics (1.11-1.41x), body velocity (1.06-1.36x), and body
  acceleration (1.33-1.62x) are all ahead. CRBA (0.96-1.20x) is the closest of
  the three dynamics algorithms: the scalar CPU version is 2-4% behind
  Pinocchio on A1 and Go2 and ahead on the other models; see the CRBA section for the
  reference-convention correction behind these numbers, and
  [docs/crba_performance_investigation.md](crba_performance_investigation.md)
  for what changed. Target-frame velocity/acceleration queries are ahead
  (2.56-2.68x). The local-frame target Jacobians computed from q are behind
  Pinocchio (0.82-0.99x), while the world-aligned ones are level or ahead
  (0.92-1.21x). Frame poses are behind (0.70-0.84x); frame-pose cells are
  small in absolute magnitude and among the noisier comparisons in this
  report (see the variability summary above). The topology caveat above
  matters for all of these comparisons, and a fair optimization comparison should
  also run both implementations with the same fixed-joint policy and, ideally, with a
  controlled frequency governor. Pinocchio has no batched rows: it is a single-robot
  scalar reference (Eigen may still vectorize inside one robot, which is not the
  same thing as packing robots across lanes).
- The analytical derivatives (`P` in the derivatives speed-up table and the ranges
  above) are ahead of Pinocchio for RNEA derivatives (1.21-1.28x) and for the fused ABA
  derivatives (1.02-1.15x: 2-4% on the small quadrupeds, 11-15% faster on G1 and
  Talos), and behind for the standalone mass-matrix inverse (0.81-0.97x, i.e. 1.03-1.23x
  slower); see the "Analytical derivatives" section, where the same data is shown as
  Articulus / Pinocchio time. The SIMD batch backend is 1.4-2.5x faster per robot than
  the scalar CPU (Talos, the deepest tree, at the low end; the scratch per packed robot
  is several hundred KB) and, with the SIMD Minv, ahead of Pinocchio's `computeMinverse`
  on every model. CUDA is 8.5-12x (double) and 15-23x (float) faster than the scalar CPU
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
(other / Articulus)`: above 1x means Articulus is faster. Snapshot: 2026-11-13, the
machine of the main report, Bard 0.4.3, GRiD (`grid-rbd`) 0.7.0, PyTorch 2.14.1, single
Articulus SIMD thread (`--threads 1`) and single PyTorch CPU thread (`--torch-threads 1`).
frax is 0.2.0 with JAX and `jaxlib` 0.12.0.1 (`jax-cuda12-plugin`), with JAX's CPU backend on
one thread (frax's recommended `XLA_FLAGS`).
frax's own paper timed its CPU results with JAX 0.4.30, and its source notes that JAX versions
before 0.4.32 were faster on the CPU, so its CPU cells may be pessimistic for frax.
Regenerate them with `make_tables.py --compare DIR --doc docs/benchmarks.md
--cross-library-tex docs/implementation/benchmark_cross_library.tex`, where `DIR` holds the
scripts' `--csv` files; the second option also updates the summary in the implementation guide.

### Bard

Bard's PyTorch implementation is compared with Articulus's SIMD batch on the CPU and with
the CUDA batch on the GPU, for a frame Jacobian (`head_link` on G1, `FL_foot` on Go2), RNEA,
ABA and CRBA.

Articulus is faster in every cell but three: from 1024 robots on the CPU, Bard's G1 Jacobian
in double precision is 0.7-0.9x. Bard pays a PyTorch dispatch cost per call that a batch
amortizes, so the CPU gap shrinks from a few hundred times at one robot to 18-78x for the
dynamics algorithms at 4096 robots (0.7-3.8x for the Jacobian). On the GPU, Articulus is
8.8-62x faster at 4096 robots and up to 165x at small batches.

#### Go2 (float)

<!-- bench:begin compare-bard-go2-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 130449 / 1066 (122.4x) | 433921 / 7400 (58.6x) | 605356 / 2302 (263.0x) | 1926064 / 26801 (71.9x) | 1746416 / 4415 (395.6x) | 6073987 / 37026 (164.0x) | 771902 / 1901 (406.1x) | 2895894 / 28477 (101.7x) |
| 16 | 9350 / 103 (90.7x) | 27803 / 479 (58.1x) | 50722 / 215 (235.9x) | 127396 / 1823 (69.9x) | 140427 / 493 (285.1x) | 398060 / 2412 (165.0x) | 66393 / 225 (295.4x) | 189253 / 1867 (101.4x) |
| 32 | 4719 / 80.3 (58.8x) | 13890 / 248 (56.1x) | 30288 / 181 (167.6x) | 64521 / 947 (68.1x) | 82251 / 454 (181.4x) | 199846 / 1286 (155.4x) | 39437 / 206 (191.2x) | 95515 / 1084 (88.1x) |
| 64 | 2516 / 66.0 (38.1x) | 6923 / 141 (49.3x) | 19546 / 164 (119.2x) | 32120 / 543 (59.2x) | 51544 / 430 (119.9x) | 99695 / 698 (142.8x) | 25782 / 200 (128.9x) | 47772 / 544 (87.8x) |
| 128 | 1528 / 64.1 (23.8x) | 3489 / 72.7 (48.0x) | 14124 / 161 (87.9x) | 16218 / 280 (57.9x) | 36002 / 413 (87.2x) | 50383 / 350 (144.1x) | 18744 / 190 (98.5x) | 23808 / 277 (86.0x) |
| 256 | 930 / 64.0 (14.5x) | 1749 / 36.3 (48.1x) | 11332 / 148 (76.8x) | 8099 / 141 (57.6x) | 28272 / 416 (68.0x) | 25117 / 177 (142.3x) | 15125 / 186 (81.2x) | 11921 / 140 (85.1x) |
| 1024 | 489 / 93.8 (5.2x) | 438 / 9.0 (49.0x) | 10662 / 148 (72.2x) | 2024 / 35.6 (56.8x) | 26614 / 403 (66.0x) | 6311 / 115 (55.0x) | 13318 / 237 (56.1x) | 2995 / 35.1 (85.2x) |
| 2048 | 410 / 97.9 (4.2x) | 220 / 4.6 (48.2x) | 11133 / 145 (76.6x) | 1004 / 17.6 (56.9x) | 27466 / 409 (67.2x) | 3163 / 84.5 (37.4x) | 15887 / 241 (65.9x) | 1497 / 15.8 (95.0x) |
| 4096 | 366 / 95.9 (3.8x) | 110 / 2.3 (48.6x) | 11402 / 146 (78.0x) | 512 / 11.9 (43.1x) | 28511 / 411 (69.3x) | 1556 / 65.3 (23.9x) | 16690 / 241 (69.2x) | 748 / 12.4 (60.1x) |
<!-- bench:end compare-bard-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-bard-go2-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 140456 / 944 (148.7x) | 467781 / 16378 (28.6x) | 640375 / 2227 (287.6x) | 2022641 / 77984 (25.9x) | 1811087 / 4578 (395.6x) | 6391628 / 144164 (44.3x) | 780789 / 1892 (412.7x) | 3049316 / 69494 (43.9x) |
| 16 | 9806 / 127 (77.0x) | 29001 / 1044 (27.8x) | 53695 / 359 (149.7x) | 130891 / 4984 (26.3x) | 152908 / 940 (162.6x) | 410519 / 8931 (46.0x) | 69861 / 357 (195.7x) | 193091 / 4343 (44.5x) |
| 32 | 5086 / 113 (45.2x) | 14397 / 535 (26.9x) | 31614 / 317 (99.7x) | 65902 / 2616 (25.2x) | 88741 / 833 (106.5x) | 205543 / 4467 (46.0x) | 42098 / 344 (122.4x) | 96803 / 2324 (41.6x) |
| 64 | 2780 / 107 (25.9x) | 7291 / 272 (26.8x) | 20520 / 310 (66.3x) | 32996 / 1315 (25.1x) | 56368 / 845 (66.7x) | 103315 / 2159 (47.9x) | 27878 / 349 (79.9x) | 48277 / 1053 (45.8x) |
| 128 | 1580 / 117 (13.6x) | 3648 / 122 (29.9x) | 14768 / 299 (49.5x) | 16451 / 591 (27.8x) | 39438 / 807 (48.9x) | 51964 / 1002 (51.8x) | 20448 / 356 (57.5x) | 24255 / 532 (45.5x) |
| 256 | 980 / 124 (7.9x) | 1826 / 61.3 (29.8x) | 12065 / 296 (40.8x) | 8271 / 298 (27.7x) | 31679 / 804 (39.4x) | 25961 / 503 (51.6x) | 16641 / 447 (37.3x) | 12139 / 267 (45.4x) |
| 1024 | 520 / 166 (3.1x) | 461 / 15.1 (30.5x) | 12866 / 294 (43.8x) | 2063 / 74.0 (27.9x) | 31712 / 815 (38.9x) | 6527 / 208 (31.4x) | 18198 / 352 (51.8x) | 3039 / 66.4 (45.8x) |
| 2048 | 429 / 164 (2.6x) | 228 / 7.8 (29.2x) | 13238 / 294 (45.0x) | 1037 / 45.3 (22.9x) | 32328 / 797 (40.6x) | 3249 / 125 (26.1x) | 18807 / 530 (35.5x) | 1512 / 41.8 (36.1x) |
| 4096 | 382 / 170 (2.2x) | 114 / 6.4 (17.7x) | 13753 / 296 (46.5x) | 523 / 32.6 (16.0x) | 33571 / 799 (42.0x) | 1639 / 88.3 (18.6x) | 19476 / 519 (37.5x) | 1160 / 32.5 (35.7x) |
<!-- bench:end compare-bard-go2-double -->

#### G1 (float)

<!-- bench:begin compare-bard-g1-float -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51580 / 918 (56.2x) | 159307 / 6404 (24.9x) | 919069 / 3419 (268.8x) | 2927740 / 54649 (53.6x) | 2766925 / 7606 (363.8x) | 9965624 / 77170 (129.1x) | 1832338 / 3141 (583.4x) | 7029285 / 70877 (99.2x) |
| 16 | 3636 / 102 (35.5x) | 11179 / 401 (27.8x) | 76719 / 352 (218.3x) | 190773 / 3796 (50.3x) | 225730 / 867 (260.4x) | 650492 / 5095 (127.7x) | 149821 / 490 (306.0x) | 458340 / 4581 (100.1x) |
| 32 | 1827 / 79.9 (22.9x) | 5093 / 206 (24.7x) | 46193 / 311 (148.7x) | 95953 / 2061 (46.6x) | 129796 / 799 (162.4x) | 327973 / 2583 (127.0x) | 85960 / 484 (177.7x) | 230127 / 2358 (97.6x) |
| 64 | 969 / 73.8 (13.1x) | 2595 / 103 (25.1x) | 29613 / 294 (100.6x) | 48033 / 1040 (46.2x) | 81458 / 792 (102.8x) | 163350 / 1271 (128.5x) | 53873 / 479 (112.4x) | 115364 / 1047 (110.1x) |
| 128 | 560 / 74.2 (7.5x) | 1276 / 46.2 (27.6x) | 21523 / 301 (71.6x) | 24183 / 458 (52.8x) | 56906 / 795 (71.6x) | 82317 / 556 (147.9x) | 36843 / 537 (68.6x) | 57666 / 531 (108.7x) |
| 256 | 349 / 76.4 (4.6x) | 637 / 23.3 (27.3x) | 19603 / 283 (69.3x) | 12182 / 235 (51.8x) | 44121 / 778 (56.7x) | 41180 / 277 (148.8x) | 28001 / 582 (48.1x) | 28851 / 266 (108.3x) |
| 1024 | 184 / 128 (1.4x) | 160 / 5.7 (28.0x) | 17614 / 280 (62.9x) | 3047 / 58.8 (51.8x) | 41479 / 765 (54.2x) | 10335 / 226 (45.8x) | 25580 / 723 (35.4x) | 7266 / 72.0 (100.9x) |
| 2048 | 153 / 126 (1.2x) | 80.3 / 2.9 (27.3x) | 17709 / 281 (62.9x) | 1541 / 39.8 (38.8x) | 41621 / 774 (53.8x) | 5145 / 152 (33.8x) | 27049 / 715 (37.8x) | 3623 / 45.2 (80.1x) |
| 4096 | 139 / 124 (1.1x) | 39.9 / 1.8 (22.7x) | 17464 / 285 (61.2x) | 772 / 26.3 (29.3x) | 44055 / 777 (56.7x) | 2538 / 124 (20.5x) | 29631 / 793 (37.3x) | 1809 / 29.3 (61.7x) |
<!-- bench:end compare-bard-g1-float -->

#### G1 (double)

<!-- bench:begin compare-bard-g1-double -->
| Robots | Jacobian Bard / Articulus CPU | Jacobian Bard / Articulus CUDA | RNEA Bard / Articulus CPU | RNEA Bard / Articulus CUDA | ABA Bard / Articulus CPU | ABA Bard / Articulus CUDA | CRBA Bard / Articulus CPU | CRBA Bard / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56616 / 855 (66.2x) | 170597 / 9643 (17.7x) | 976860 / 3380 (289.0x) | 3071384 / 143065 (21.5x) | 2969484 / 7794 (381.0x) | 10526471 / 268831 (39.2x) | 1906661 / 3141 (606.9x) | 7371054 / 154007 (47.9x) |
| 16 | 3825 / 126 (30.4x) | 10929 / 607 (18.0x) | 81423 / 635 (128.2x) | 195541 / 8206 (23.8x) | 245022 / 1674 (146.4x) | 669919 / 14943 (44.8x) | 156828 / 887 (176.7x) | 467044 / 8665 (53.9x) |
| 32 | 1988 / 128 (15.5x) | 5366 / 280 (19.1x) | 48142 / 584 (82.4x) | 98431 / 4439 (22.2x) | 142217 / 1586 (89.7x) | 336410 / 7493 (44.9x) | 90740 / 995 (91.2x) | 233772 / 4731 (49.4x) |
| 64 | 1080 / 126 (8.5x) | 2630 / 140 (18.8x) | 31247 / 565 (55.3x) | 49313 / 2215 (22.3x) | 90110 / 1563 (57.6x) | 168248 / 3740 (45.0x) | 57106 / 1076 (53.1x) | 117023 / 2377 (49.2x) |
| 128 | 613 / 146 (4.2x) | 1321 / 71.8 (18.4x) | 27123 / 558 (48.6x) | 24706 / 1117 (22.1x) | 62035 / 1539 (40.3x) | 84453 / 1840 (45.9x) | 39316 / 1143 (34.4x) | 58262 / 1195 (48.7x) |
| 256 | 389 / 200 (2.0x) | 659 / 36.4 (18.1x) | 23107 / 545 (42.4x) | 12431 / 559 (22.2x) | 52035 / 1554 (33.5x) | 42286 / 1409 (30.0x) | 30627 / 1372 (22.3x) | 29317 / 599 (49.0x) |
| 1024 | 203 / 219 (0.9x) | 167 / 8.8 (19.0x) | 19690 / 558 (35.3x) | 3088 / 171 (18.0x) | 48466 / 1606 (30.2x) | 10629 / 390 (27.2x) | 30848 / 1507 (20.5x) | 7327 / 178 (41.1x) |
| 2048 | 167 / 218 (0.8x) | 82.9 / 4.7 (17.7x) | 20806 / 559 (37.2x) | 1562 / 91.8 (17.0x) | 49646 / 1562 (31.8x) | 5332 / 234 (22.8x) | 32550 / 1809 (18.0x) | 3657 / 95.6 (38.3x) |
| 4096 | 150 / 222 (0.7x) | 41.3 / 4.7 (8.8x) | 21123 / 563 (37.5x) | 786 / 60.5 (13.0x) | 52460 / 1567 (33.5x) | 2601 / 163 (15.9x) | 33584 / 1891 (17.8x) | 1970 / 71.3 (27.6x) |
<!-- bench:end compare-bard-g1-double -->


### frax

frax's JAX implementation (`jax.jit` of `jax.vmap`) is compared with Articulus's SIMD batch
on the CPU and with the CUDA batch on the GPU, for RNEA, forward dynamics (the ABA columns;
frax solves CRBA's mass matrix instead), CRBA, and the VJPs of RNEA and forward dynamics,
where frax differentiates its primal with `jax.vjp`.

Articulus is faster in every CPU cell, 3.1-9.6x for the dynamics at one robot and 5.8-15x at
4096 robots, and further ahead on the VJPs (14-54x at 4096 robots), where frax's `jax.vjp`
replays its dense, mask-based primal backwards while Articulus runs one analytical reverse
pass. On the GPU, frax is ahead in only 2 of the 180 CUDA cells, both on G1 in double precision
at one robot (CRBA and the forward-dynamics VJP, 0.9x). frax computes forward dynamics as
batched dense matrix products and a dense Cholesky solve, one XLA program over the whole batch,
which spreads each robot's work over many GPU threads, while Articulus runs one robot per
thread, so the two stay close at small batches (0.9-2.9x up to 64 robots). From 128 robots
Articulus is ahead in every cell, by 1.7-14x at 4096 robots. Some frax CPU cells do not follow
the batch size smoothly (Go2 float forward dynamics is 3731 ns at 1024 robots and 12885 ns at
2048), which is XLA's CPU code for that shape; each cell is a single run.

#### Go2 (float)

<!-- bench:begin compare-frax-go2-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17649 / 2296 (7.7x) | 66709 / 26857 (2.5x) | 16879 / 4597 (3.7x) | 100231 / 36806 (2.7x) | 11734 / 1922 (6.1x) | 59776 / 28407 (2.1x) | 51249 / 5302 (9.7x) | 123476 / 55457 (2.2x) | 62873 / 8712 (7.2x) | 182449 / 73940 (2.5x) |
| 16 | 3358 / 222 (15.2x) | 4335 / 1828 (2.4x) | 5680 / 484 (11.7x) | 6534 / 2415 (2.7x) | 4182 / 223 (18.7x) | 4162 / 1863 (2.2x) | 18578 / 493 (37.7x) | 8222 / 3810 (2.2x) | 23583 / 896 (26.3x) | 11957 / 4961 (2.4x) |
| 32 | 3065 / 178 (17.2x) | 2252 / 945 (2.4x) | 5189 / 443 (11.7x) | 3378 / 1214 (2.8x) | 4114 / 206 (20.0x) | 2049 / 945 (2.2x) | 17731 / 410 (43.2x) | 4578 / 2012 (2.3x) | 22371 / 810 (27.6x) | 6481 / 2492 (2.6x) |
| 64 | 2902 / 171 (17.0x) | 1193 / 475 (2.5x) | 5082 / 424 (12.0x) | 1780 / 610 (2.9x) | 3762 / 182 (20.7x) | 1052 / 475 (2.2x) | 17343 / 363 (47.7x) | 2477 / 1044 (2.4x) | 26793 / 751 (35.7x) | 3326 / 1237 (2.7x) |
| 128 | 2705 / 152 (17.8x) | 629 / 242 (2.6x) | 5092 / 413 (12.3x) | 908 / 303 (3.0x) | 3947 / 180 (21.9x) | 562 / 241 (2.3x) | 19817 / 339 (58.5x) | 1463 / 550 (2.7x) | 30978 / 725 (42.7x) | 1844 / 625 (3.0x) |
| 256 | 2684 / 157 (17.1x) | 342 / 122 (2.8x) | 4652 / 408 (11.4x) | 490 / 153 (3.2x) | 2977 / 201 (14.8x) | 288 / 121 (2.4x) | 32384 / 332 (97.6x) | 773 / 282 (2.7x) | 48853 / 708 (69.0x) | 1040 / 314 (3.3x) |
| 1024 | 1900 / 155 (12.3x) | 114 / 30.9 (3.7x) | 3731 / 402 (9.3x) | 169 / 101 (1.7x) | 1856 / 211 (8.8x) | 99.4 / 30.3 (3.3x) | 22966 / 345 (66.5x) | 262 / 70.7 (3.7x) | 42583 / 729 (58.4x) | 361 / 187 (1.9x) |
| 2048 | 1709 / 154 (11.1x) | 76.2 / 15.5 (4.9x) | 12885 / 402 (32.0x) | 122 / 81.6 (1.5x) | 1967 / 213 (9.2x) | 66.9 / 15.5 (4.3x) | 21660 / 321 (67.5x) | 188 / 45.9 (4.1x) | 33958 / 702 (48.4x) | 277 / 120 (2.3x) |
| 4096 | 1759 / 143 (12.3x) | 65.4 / 11.8 (5.5x) | 3636 / 403 (9.0x) | 108 / 65.1 (1.7x) | 2103 / 208 (10.1x) | 58.3 / 12.7 (4.6x) | 15174 / 326 (46.5x) | 156 / 31.5 (5.0x) | 18102 / 703 (25.8x) | 250 / 94.1 (2.7x) |
<!-- bench:end compare-frax-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-frax-go2-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20140 / 2107 (9.6x) | 90021 / 68674 (1.3x) | 16616 / 4313 (3.9x) | 223343 / 126759 (1.8x) | 16244 / 1755 (9.3x) | 79712 / 61123 (1.3x) | 39330 / 4817 (8.2x) | 164733 / 157840 (1.0x) | 51663 / 8145 (6.3x) | 353918 / 290455 (1.2x) |
| 16 | 3779 / 342 (11.0x) | 5743 / 4473 (1.3x) | 6171 / 862 (7.2x) | 9572 / 8061 (1.2x) | 5169 / 342 (15.1x) | 5203 / 3912 (1.3x) | 11802 / 783 (15.1x) | 12266 / 10174 (1.2x) | 17488 / 1549 (11.3x) | 19127 / 18500 (1.0x) |
| 32 | 3712 / 312 (11.9x) | 3263 / 2363 (1.4x) | 6162 / 824 (7.5x) | 5106 / 4029 (1.3x) | 5942 / 333 (17.8x) | 2790 / 2093 (1.3x) | 12439 / 691 (18.0x) | 6561 / 5545 (1.2x) | 18517 / 1436 (12.9x) | 9921 / 9292 (1.1x) |
| 64 | 3746 / 295 (12.7x) | 1776 / 1182 (1.5x) | 5918 / 816 (7.3x) | 2696 / 2016 (1.3x) | 4706 / 316 (14.9x) | 1633 / 1050 (1.6x) | 11487 / 656 (17.5x) | 3883 / 2792 (1.4x) | 15414 / 1410 (10.9x) | 5626 / 4708 (1.2x) |
| 128 | 3484 / 294 (11.9x) | 1116 / 599 (1.9x) | 5940 / 787 (7.5x) | 1608 / 1005 (1.6x) | 4233 / 337 (12.6x) | 1020 / 537 (1.9x) | 11494 / 640 (18.0x) | 2396 / 1414 (1.7x) | 15720 / 1373 (11.4x) | 3550 / 2353 (1.5x) |
| 256 | 3166 / 284 (11.1x) | 703 / 301 (2.3x) | 5556 / 797 (7.0x) | 1002 / 506 (2.0x) | 3738 / 421 (8.9x) | 659 / 270 (2.4x) | 10777 / 630 (17.1x) | 1840 / 707 (2.6x) | 14044 / 1377 (10.2x) | 2500 / 1176 (2.1x) |
| 1024 | 2569 / 288 (8.9x) | 439 / 74.7 (5.9x) | 4693 / 787 (6.0x) | 537 / 209 (2.6x) | 2613 / 483 (5.4x) | 386 / 67.8 (5.7x) | 10280 / 626 (16.4x) | 1141 / 201 (5.7x) | 13577 / 1363 (10.0x) | 1388 / 447 (3.1x) |
| 2048 | 2679 / 284 (9.4x) | 393 / 46.0 (8.5x) | 5048 / 802 (6.3x) | 499 / 125 (4.0x) | 2967 / 481 (6.2x) | 356 / 41.7 (8.5x) | 13004 / 634 (20.5x) | 956 / 110 (8.7x) | 16000 / 1398 (11.4x) | 1298 / 250 (5.2x) |
| 4096 | 3335 / 290 (11.5x) | 352 / 32.7 (10.8x) | 8364 / 787 (10.6x) | 482 / 88.8 (5.4x) | 4014 / 339 (11.9x) | 347 / 32.7 (10.6x) | 14638 / 630 (23.2x) | 914 / 76.8 (11.9x) | 18820 / 1363 (13.8x) | 1257 / 177 (7.1x) |
<!-- bench:end compare-frax-go2-double -->

#### G1 (float)

<!-- bench:begin compare-frax-g1-float -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15214 / 3461 (4.4x) | 106777 / 54739 (2.0x) | 24138 / 7801 (3.1x) | 143229 / 77023 (1.9x) | 17211 / 3215 (5.4x) | 99440 / 70614 (1.4x) | 70890 / 7585 (9.3x) | 204874 / 112648 (1.8x) | 85351 / 13673 (6.2x) | 269474 / 148928 (1.8x) |
| 16 | 5418 / 335 (16.2x) | 6634 / 3703 (1.8x) | 11476 / 837 (13.7x) | 9763 / 4486 (2.2x) | 7776 / 469 (16.6x) | 6259 / 4025 (1.6x) | 39506 / 790 (50.0x) | 13820 / 6989 (2.0x) | 52732 / 1493 (35.3x) | 18523 / 9014 (2.1x) |
| 32 | 5599 / 308 (18.2x) | 3593 / 1809 (2.0x) | 11573 / 791 (14.6x) | 5223 / 2218 (2.4x) | 7688 / 559 (13.8x) | 3314 / 2061 (1.6x) | 38888 / 691 (56.3x) | 7369 / 4297 (1.7x) | 230935 / 1449 (159.4x) | 9813 / 4543 (2.2x) |
| 64 | 5163 / 291 (17.7x) | 1898 / 907 (2.1x) | 10990 / 764 (14.4x) | 2672 / 1113 (2.4x) | 7231 / 444 (16.3x) | 1686 / 1048 (1.6x) | 36112 / 657 (55.0x) | 3946 / 2190 (1.8x) | 90762 / 1385 (65.5x) | 5287 / 2274 (2.3x) |
| 128 | 5142 / 284 (18.1x) | 987 / 466 (2.1x) | 9006 / 779 (11.6x) | 1383 / 564 (2.5x) | 5338 / 481 (11.1x) | 871 / 530 (1.6x) | 65007 / 649 (100.2x) | 2205 / 1131 (1.9x) | 106099 / 1399 (75.8x) | 2897 / 1151 (2.5x) |
| 256 | 4497 / 284 (15.8x) | 549 / 237 (2.3x) | 8419 / 795 (10.6x) | 767 / 278 (2.8x) | 4587 / 565 (8.1x) | 472 / 269 (1.8x) | 63657 / 671 (94.9x) | 1222 / 564 (2.2x) | 143018 / 1394 (102.6x) | 1639 / 578 (2.8x) |
| 1024 | 3167 / 279 (11.4x) | 189 / 59.5 (3.2x) | 20179 / 754 (26.8x) | 314 / 227 (1.4x) | 3757 / 676 (5.6x) | 175 / 71.9 (2.4x) | 43684 / 632 (69.1x) | 459 / 181 (2.5x) | 55861 / 1347 (41.5x) | 669 / 399 (1.7x) |
| 2048 | 3168 / 271 (11.7x) | 147 / 40.4 (3.6x) | 7843 / 746 (10.5x) | 266 / 154 (1.7x) | 4041 / 683 (5.9x) | 147 / 46.5 (3.2x) | 34801 / 629 (55.3x) | 356 / 107 (3.3x) | 42531 / 1325 (32.1x) | 557 / 250 (2.2x) |
| 4096 | 3623 / 273 (13.3x) | 137 / 26.4 (5.2x) | 10982 / 762 (14.4x) | 250 / 125 (2.0x) | 4531 / 774 (5.8x) | 139 / 29.3 (4.7x) | 33192 / 620 (53.5x) | 330 / 70.3 (4.7x) | 44858 / 1349 (33.3x) | 538 / 191 (2.8x) |
<!-- bench:end compare-frax-g1-float -->

#### G1 (double)

<!-- bench:begin compare-frax-g1-double -->
| Robots | RNEA frax / Articulus CPU | RNEA frax / Articulus CUDA | ABA frax / Articulus CPU | ABA frax / Articulus CUDA | CRBA frax / Articulus CPU | CRBA frax / Articulus CUDA | RNEA-VJP frax / Articulus CPU | RNEA-VJP frax / Articulus CUDA | ABA-VJP frax / Articulus CPU | ABA-VJP frax / Articulus CUDA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17505 / 3346 (5.2x) | 145039 / 142926 (1.0x) | 25133 / 7487 (3.4x) | 293374 / 269008 (1.1x) | 14726 / 3040 (4.8x) | 132548 / 153864 (0.9x) | 56743 / 7615 (7.5x) | 303242 / 291575 (1.0x) | 72088 / 13938 (5.2x) | 476863 / 536939 (0.9x) |
| 16 | 7252 / 617 (11.8x) | 9648 / 8251 (1.2x) | 13722 / 1598 (8.6x) | 19053 / 15056 (1.3x) | 10452 / 1038 (10.1x) | 8535 / 8725 (1.0x) | 26928 / 1406 (19.2x) | 20100 / 19584 (1.0x) | 37943 / 2915 (13.0x) | 37675 / 34504 (1.1x) |
| 32 | 7585 / 586 (12.9x) | 5155 / 4471 (1.2x) | 13188 / 1579 (8.4x) | 9836 / 7531 (1.3x) | 10242 / 797 (12.9x) | 4804 / 4763 (1.0x) | 25383 / 1306 (19.4x) | 11299 / 10627 (1.1x) | 36273 / 2870 (12.6x) | 19467 / 17353 (1.1x) |
| 64 | 6713 / 592 (11.3x) | 3027 / 2227 (1.4x) | 12192 / 1578 (7.7x) | 5469 / 3768 (1.5x) | 8158 / 923 (8.8x) | 2564 / 2389 (1.1x) | 25379 / 1268 (20.0x) | 6615 / 5331 (1.2x) | 34194 / 2786 (12.3x) | 11430 / 8711 (1.3x) |
| 128 | 6181 / 571 (10.8x) | 1809 / 1129 (1.6x) | 11018 / 1563 (7.1x) | 3169 / 1854 (1.7x) | 6674 / 1183 (5.6x) | 1727 / 1204 (1.4x) | 24237 / 1266 (19.1x) | 4281 / 2691 (1.6x) | 31775 / 2778 (11.4x) | 6688 / 4360 (1.5x) |
| 256 | 5050 / 557 (9.1x) | 1280 / 564 (2.3x) | 9556 / 1622 (5.9x) | 2131 / 1424 (1.5x) | 5186 / 1394 (3.7x) | 1111 / 605 (1.8x) | 21399 / 1345 (15.9x) | 3327 / 1346 (2.5x) | 30326 / 2890 (10.5x) | 4561 / 3126 (1.5x) |
| 1024 | 4588 / 582 (7.9x) | 895 / 172 (5.2x) | 9997 / 1558 (6.4x) | 1438 / 394 (3.7x) | 5477 / 1534 (3.6x) | 820 / 180 (4.6x) | 27411 / 1247 (22.0x) | 2069 / 418 (4.9x) | 40621 / 2754 (14.7x) | 3423 / 875 (3.9x) |
| 2048 | 5771 / 567 (10.2x) | 793 / 92.3 (8.6x) | 16930 / 1566 (10.8x) | 1406 / 235 (6.0x) | 7070 / 1733 (4.1x) | 792 / 96.2 (8.2x) | 32267 / 1255 (25.7x) | 2063 / 223 (9.3x) | 45590 / 2763 (16.5x) | 3404 / 478 (7.1x) |
| 4096 | 8633 / 565 (15.3x) | 751 / 61.0 (12.3x) | 18869 / 1564 (12.1x) | 1367 / 164 (8.3x) | 11995 / 1822 (6.6x) | 771 / 71.8 (10.7x) | 36579 / 1253 (29.2x) | 2050 / 145 (14.2x) | 51395 / 2754 (18.7x) | 3374 / 326 (10.4x) |
<!-- bench:end compare-frax-g1-double -->


### GRiD

GRiD's generated CUDA kernels (`register_robot` with `algorithm_list` restricted to the four
algorithms, floating base, Pinocchio output convention) against the Articulus CUDA batch,
for RNEA, ABA, CRBA and the mass-matrix inverse. GRiD validates single precision; its double
precision build is marked alpha upstream.

The two libraries trade places with the batch size. GRiD's generated kernels parallelize
inside each robot, so at small batches they are faster than Articulus, which runs one robot
per thread and leaves most of the GPU idle: up to 128 robots the cells are 0.2-0.7x for CRBA
and Minv, and 0.3-0.7x for RNEA and ABA in double precision. In single precision RNEA and ABA
are close from one robot (0.7-1.1x up to 128 robots) and Articulus is ahead from 256
(1.1-1.4x). From 1024 robots Articulus is ahead on RNEA, ABA and Minv (1.4-2.8x), and at 4096
by 3.1-4.2x for RNEA, 2.1-4.2x for ABA and 2.8-3.4x for Minv. CRBA is level from 1024
(0.9-1.1x). Articulus's
compute-only column shows how much of its end-to-end time is the download.

#### Go2 (float)

<!-- bench:begin compare-grid-go2-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37944 / 40516 (0.9x) | 30152 | 55170 / 58880 (0.9x) | 48462 | 24360 / 52997 (0.5x) | 42163 | 61470 / 121855 (0.5x) | 111001 |
| 16 | 2475 / 2724 (0.9x) | 2068 | 3528 / 3833 (0.9x) | 3148 | 1860 / 3826 (0.5x) | 2738 | 4717 / 8953 (0.5x) | 7930 |
| 32 | 1275 / 1404 (0.9x) | 1068 | 1789 / 1913 (0.9x) | 1573 | 1092 / 2082 (0.5x) | 1395 | 2774 / 6979 (0.4x) | 6271 |
| 64 | 681 / 716 (1.0x) | 535 | 940 / 957 (1.0x) | 772 | 713 / 1222 (0.6x) | 699 | 1778 / 3632 (0.5x) | 3105 |
| 128 | 410 / 379 (1.1x) | 277 | 537 / 492 (1.1x) | 388 | 599 / 799 (0.7x) | 355 | 1289 / 2040 (0.6x) | 1583 |
| 256 | 255 / 200 (1.3x) | 137 | 311 / 260 (1.2x) | 196 | 468 / 583 (0.8x) | 177 | 1089 / 1210 (0.9x) | 794 |
| 1024 | 190 / 67.6 (2.8x) | 35.6 | 238 / 169 (1.4x) | 137 | 351 / 374 (0.9x) | 44.5 | 886 / 572 (1.5x) | 244 |
| 2048 | 174 / 45.2 (3.9x) | 19.0 | 222 / 120 (1.8x) | 93.0 | 303 / 302 (1.0x) | 28.4 | 1220 / 426 (2.9x) | 151 |
| 4096 | 165 / 39.0 (4.2x) | 14.0 | 209 / 97.5 (2.1x) | 73.0 | 295 / 281 (1.1x) | 18.3 | 1063 / 380 (2.8x) | 116 |
<!-- bench:end compare-grid-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-grid-go2-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42979 / 92225 (0.5x) | 81448 | 114707 / 176245 (0.7x) | 172807 | 29148 / 101121 (0.3x) | 89919 | 85982 / 263666 (0.3x) | 252420 |
| 16 | 2852 / 5761 (0.5x) | 5037 | 7329 / 11021 (0.7x) | 10331 | 2435 / 7168 (0.3x) | 5785 | 6842 / 20076 (0.3x) | 18665 |
| 32 | 1495 / 3038 (0.5x) | 2681 | 3410 / 5531 (0.6x) | 5166 | 1468 / 4169 (0.4x) | 3079 | 3928 / 12413 (0.3x) | 11361 |
| 64 | 790 / 1545 (0.5x) | 1341 | 1759 / 2809 (0.6x) | 2596 | 1206 / 2437 (0.5x) | 1546 | 2718 / 6575 (0.4x) | 5659 |
| 128 | 494 / 800 (0.6x) | 675 | 1005 / 1426 (0.7x) | 1298 | 948 / 1577 (0.6x) | 779 | 2203 / 3698 (0.6x) | 2870 |
| 256 | 361 / 424 (0.9x) | 339 | 927 / 738 (1.3x) | 652 | 827 / 1149 (0.7x) | 390 | 2050 / 2248 (0.9x) | 1466 |
| 1024 | 284 / 140 (2.0x) | 86.0 | 712 / 311 (2.3x) | 258 | 621 / 677 (0.9x) | 111 | 2173 / 997 (2.2x) | 446 |
| 2048 | 270 / 101 (2.7x) | 52.6 | 664 / 199 (3.3x) | 150 | 605 / 585 (1.0x) | 61.0 | 2201 / 789 (2.8x) | 267 |
| 4096 | 261 / 82.4 (3.2x) | 37.0 | 638 / 150 (4.2x) | 104 | 580 / 535 (1.1x) | 45.1 | 2154 / 674 (3.2x) | 188 |
<!-- bench:end compare-grid-go2-double -->

#### G1 (float)

<!-- bench:begin compare-grid-g1-float -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 50300 / 69710 (0.7x) | 59182 | 88346 / 93203 (0.9x) | 91541 | 34475 / 95599 (0.4x) | 84172 | 77243 / 249740 (0.3x) | 238112 |
| 16 | 3163 / 4288 (0.7x) | 3611 | 5679 / 5939 (1.0x) | 5246 | 2938 / 7039 (0.4x) | 5433 | 6874 / 22143 (0.3x) | 20513 |
| 32 | 1631 / 2305 (0.7x) | 1947 | 2882 / 2986 (1.0x) | 2591 | 1873 / 4079 (0.5x) | 2806 | 4627 / 15762 (0.3x) | 14486 |
| 64 | 899 / 1190 (0.8x) | 992 | 1512 / 1502 (1.0x) | 1300 | 1366 / 2518 (0.5x) | 1423 | 3266 / 8355 (0.4x) | 7252 |
| 128 | 527 / 630 (0.8x) | 511 | 809 / 776 (1.0x) | 656 | 1163 / 1788 (0.7x) | 722 | 2950 / 4744 (0.6x) | 3694 |
| 256 | 382 / 333 (1.1x) | 256 | 549 / 397 (1.4x) | 320 | 1021 / 1334 (0.8x) | 364 | 2682 / 2910 (0.9x) | 1947 |
| 1024 | 298 / 109 (2.7x) | 64.0 | 454 / 300 (1.5x) | 254 | 756 / 816 (0.9x) | 112 | 2177 / 1337 (1.6x) | 619 |
| 2048 | 280 / 84.2 (3.3x) | 44.3 | 419 / 206 (2.0x) | 166 | 700 / 710 (1.0x) | 60.0 | 2353 / 1017 (2.3x) | 362 |
| 4096 | 266 / 66.3 (4.0x) | 29.0 | 402 / 169 (2.4x) | 132 | 683 / 665 (1.0x) | 39.2 | 2975 / 877 (3.4x) | 251 |
<!-- bench:end compare-grid-g1-float -->

#### G1 (double)

<!-- bench:begin compare-grid-g1-double -->
| Robots | RNEA GRiD / Articulus CUDA E | RNEA Articulus CUDA C | ABA GRiD / Articulus CUDA E | ABA Articulus CUDA C | CRBA GRiD / Articulus CUDA E | CRBA Articulus CUDA C | Minv GRiD / Articulus CUDA E | Minv Articulus CUDA C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55490 / 160822 (0.3x) | 154256 | 188815 / 318318 (0.6x) | 305798 | 39812 / 192925 (0.2x) | 180351 | 110090 / 530497 (0.2x) | 517680 |
| 16 | 3716 / 9644 (0.4x) | 8929 | 12192 / 18142 (0.7x) | 17398 | 3972 / 14220 (0.3x) | 11668 | 9902 / 44150 (0.2x) | 41568 |
| 32 | 1867 / 5245 (0.4x) | 4845 | 5539 / 9119 (0.6x) | 8709 | 2705 / 8482 (0.3x) | 6256 | 6849 / 26060 (0.3x) | 23830 |
| 64 | 1059 / 2651 (0.4x) | 2417 | 2908 / 4622 (0.6x) | 4378 | 2320 / 5169 (0.4x) | 3146 | 5407 / 13962 (0.4x) | 11927 |
| 128 | 703 / 1373 (0.5x) | 1218 | 1690 / 2306 (0.7x) | 2149 | 2015 / 3519 (0.6x) | 1579 | 4683 / 8152 (0.6x) | 6221 |
| 256 | 521 / 723 (0.7x) | 611 | 1162 / 1742 (0.7x) | 1629 | 1613 / 2328 (0.7x) | 797 | 4190 / 4964 (0.8x) | 3387 |
| 1024 | 443 / 266 (1.7x) | 186 | 1078 / 524 (2.1x) | 444 | 1396 / 1543 (0.9x) | 233 | 4463 / 2299 (1.9x) | 1002 |
| 2048 | 431 / 174 (2.5x) | 100.0 | 994 / 336 (3.0x) | 261 | 1366 / 1376 (1.0x) | 125 | 4757 / 1829 (2.6x) | 581 |
| 4096 | 424 / 137 (3.1x) | 65.3 | 951 / 253 (3.8x) | 180 | 1335 / 1321 (1.0x) | 92.5 | 5350 / 1631 (3.3x) | 403 |
<!-- bench:end compare-grid-g1-double -->


### GRiD backward pass

GRiD-torch's autograd backward pass (which forms the dense per-robot Jacobian and contracts
it with the cotangent) against Articulus's matrix-free `aba_vjp`/`rnea_vjp` on the CUDA batch
and the SIMD batch, with an all-ones cotangent. The GRiD time replays only the backward
kernels (the forward graph is built once, untimed).

Articulus's matrix-free products are ahead at every batch size: 1.2-10x for ABA and
1.8-9.7x for RNEA, end-to-end against GRiD-torch's backward call (the narrowest gaps are on
Talos in double precision up to 256 robots). The single-threaded SIMD column is given for
scale: it beats both GPU paths up to 64 robots, and for RNEA (and in double precision on G1
and Talos, for ABA too) up to 256.

#### Go2 (float)

<!-- bench:begin compare-grid-backward-go2-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1025875 / 130588 (7.9x) | 103113 | 10351 | 892395 / 92464 (9.7x) | 65285 | 5794 |
| 16 | 65710 / 8723 (7.5x) | 6958 | 1138 | 57275 / 6303 (9.1x) | 4587 | 569 |
| 64 | 16426 / 2258 (7.3x) | 1743 | 961 | 14435 / 1817 (7.9x) | 1296 | 435 |
| 256 | 4152 / 625 (6.6x) | 436 | 919 | 3667 / 523 (7.0x) | 335 | 385 |
| 1024 | 1049 / 362 (2.9x) | 253 | 915 | 920 / 192 (4.8x) | 83.8 | 395 |
| 4096 | 549 / 202 (2.7x) | 114 | 899 | 301 / 127 (2.4x) | 38.6 | 392 |
<!-- bench:end compare-grid-backward-go2-float -->

#### Go2 (double)

<!-- bench:begin compare-grid-backward-go2-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 997801 / 404654 (2.5x) | 377829 | 10457 | 871003 / 207527 (4.2x) | 180811 | 5797 |
| 16 | 63882 / 25832 (2.5x) | 24039 | 2011 | 56442 / 13633 (4.1x) | 11887 | 936 |
| 64 | 16107 / 6735 (2.4x) | 6140 | 1842 | 14123 / 3805 (3.7x) | 3226 | 804 |
| 256 | 4084 / 1812 (2.3x) | 1540 | 1869 | 3548 / 1086 (3.3x) | 818 | 792 |
| 1024 | 1792 / 754 (2.4x) | 563 | 1852 | 1238 / 427 (2.9x) | 237 | 814 |
| 4096 | 1485 / 384 (3.9x) | 214 | 1875 | 1014 / 258 (3.9x) | 88.3 | 820 |
<!-- bench:end compare-grid-backward-go2-double -->

#### G1 (float)

<!-- bench:begin compare-grid-backward-g1-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1054044 / 192323 (5.5x) | 164966 | 16129 | 940169 / 137607 (6.8x) | 110734 | 8348 |
| 16 | 67151 / 13246 (5.1x) | 11373 | 1814 | 59605 / 9634 (6.2x) | 7889 | 885 |
| 64 | 16961 / 3383 (5.0x) | 2841 | 1682 | 15252 / 3008 (5.1x) | 2460 | 766 |
| 256 | 4320 / 953 (4.5x) | 712 | 1684 | 3732 / 879 (4.2x) | 640 | 724 |
| 1024 | 2179 / 631 (3.5x) | 472 | 1610 | 1332 / 371 (3.6x) | 211 | 723 |
| 4096 | 1963 / 349 (5.6x) | 211 | 1597 | 959 / 221 (4.3x) | 78.4 | 711 |
<!-- bench:end compare-grid-backward-g1-float -->

#### G1 (double)

<!-- bench:begin compare-grid-backward-g1-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1015518 / 660568 (1.5x) | 632565 | 15752 | 891582 / 344114 (2.6x) | 317348 | 8094 |
| 16 | 65462 / 42527 (1.5x) | 40621 | 3382 | 58256 / 23390 (2.5x) | 21527 | 1574 |
| 64 | 16589 / 10997 (1.5x) | 10295 | 3167 | 14414 / 6517 (2.2x) | 5830 | 1386 |
| 256 | 5479 / 3958 (1.4x) | 3581 | 3178 | 3708 / 1843 (2.0x) | 1470 | 1384 |
| 1024 | 4288 / 1299 (3.3x) | 1005 | 3200 | 2629 / 753 (3.5x) | 461 | 1449 |
| 4096 | 3972 / 637 (6.2x) | 365 | 3192 | 2312 / 427 (5.4x) | 157 | 1419 |
<!-- bench:end compare-grid-backward-g1-double -->

#### Talos, reduced (float)

<!-- bench:begin compare-grid-backward-talos_reduced-float -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1069661 / 229318 (4.7x) | 202033 | 19526 | 944258 / 165437 (5.7x) | 138263 | 10349 |
| 16 | 68421 / 15746 (4.3x) | 13942 | 2256 | 60197 / 12201 (4.9x) | 10434 | 1080 |
| 64 | 17241 / 4102 (4.2x) | 3510 | 2119 | 15201 / 3841 (4.0x) | 3255 | 953 |
| 256 | 5316 / 1175 (4.5x) | 889 | 2073 | 3899 / 1106 (3.5x) | 834 | 931 |
| 1024 | 4100 / 802 (5.1x) | 612 | 2045 | 2453 / 482 (5.1x) | 288 | 930 |
| 4096 | 3756 / 446 (8.4x) | 271 | 2074 | 2207 / 272 (8.1x) | 101 | 925 |
<!-- bench:end compare-grid-backward-talos_reduced-float -->

#### Talos, reduced (double)

<!-- bench:begin compare-grid-backward-talos_reduced-double -->
| Robots | ABA GRiD-torch / Articulus CUDA E | ABA Articulus CUDA C | ABA Articulus SIMD | RNEA GRiD-torch / Articulus CUDA E | RNEA Articulus CUDA C | RNEA Articulus SIMD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1044119 / 820321 (1.3x) | 791888 | 18959 | 912144 / 430042 (2.1x) | 403107 | 9622 |
| 16 | 66719 / 53025 (1.3x) | 50966 | 4345 | 58776 / 29764 (2.0x) | 27746 | 1950 |
| 64 | 16681 / 13671 (1.2x) | 12901 | 4069 | 14862 / 8175 (1.8x) | 7424 | 1795 |
| 256 | 8801 / 5031 (1.7x) | 4592 | 4125 | 5123 / 2311 (2.2x) | 1876 | 1854 |
| 1024 | 7990 / 1637 (4.9x) | 1284 | 4053 | 3986 / 953 (4.2x) | 597 | 1807 |
| 4096 | 7783 / 779 (10.0x) | 461 | 4021 | 3676 / 512 (7.2x) | 199 | 1804 |
<!-- bench:end compare-grid-backward-talos_reduced-double -->


### Python overhead

`python_overhead.py` against the C++ executables, for the same model, batch size and
precision: one robot through `articulus.rnea`/`articulus.aba` against the scalar `CPU` row,
the SIMD batch against the `SIMD` row, `articulus.torch` (forward only) against the `SIMD`
row, and the Python CUDA batch against the `CUDA` compute row. `articulus.torch` with the
backward pass has no C++ counterpart.

Crossing the binding costs about 0.8-1.0 µs per scalar call, 34-174 ns per robot for a SIMD
batch at 32 robots, and at most about 100 ns at 4096, where it is often below the run-to-run noise.
`articulus.torch` adds about 0.7-0.8 µs per robot at 32 robots, nearly all of it a fixed cost per call
(about 2 µs per robot for forward plus backward, which an empty `torch.autograd.Function` costs by itself).
At 4096 robots it is within noise of C++ on one core (-5% to +5%), because it reads `(batch, dims)` tensors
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
| g1 | double | ABA | `python-batch` | 32 | 1576 | 1481 | 95.8 |
| g1 | double | ABA | `python-batch` | 4096 | 1546 | 1498 | 47.9 |
| g1 | double | RNEA | `python-batch` | 32 | 582 | 544 | 37.5 |
| g1 | double | RNEA | `python-batch` | 4096 | 554 | 567 | -12.6 |
| g1 | double | ABA | `python-cuda` | 32 | 7465 | 7466 | -1.4 |
| g1 | double | ABA | `python-cuda` | 4096 | 163 | 163 | 0.3 |
| g1 | double | RNEA | `python-cuda` | 32 | 4438 | 4439 | -1.1 |
| g1 | double | RNEA | `python-cuda` | 4096 | 60.3 | 60.1 | 0.2 |
| g1 | double | ABA | `python-scalar` | 1 | 3708 | 2895 | 813 |
| g1 | double | RNEA | `python-scalar` | 1 | 1886 | 1081 | 804 |
| g1 | double | ABA | `python-torch` | 32 | 2233 | 1481 | 752 |
| g1 | double | ABA | `python-torch` | 4096 | 1522 | 1498 | 23.5 |
| g1 | double | RNEA | `python-torch` | 32 | 1238 | 544 | 694 |
| g1 | double | RNEA | `python-torch` | 4096 | 561 | 567 | -5.9 |
| g1 | double | ABA | `python-torch+grad` | 32 | 7839 | - | - |
| g1 | double | ABA | `python-torch+grad` | 4096 | 4261 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 32 | 5276 | - | - |
| g1 | double | RNEA | `python-torch+grad` | 4096 | 1806 | - | - |
| go2 | double | ABA | `python-batch` | 32 | 946 | 782 | 164 |
| go2 | double | ABA | `python-batch` | 4096 | 805 | 783 | 21.4 |
| go2 | double | RNEA | `python-batch` | 32 | 314 | 279 | 34.6 |
| go2 | double | RNEA | `python-batch` | 4096 | 301 | 289 | 11.2 |
| go2 | double | ABA | `python-cuda` | 32 | 4029 | 4028 | 0.7 |
| go2 | double | ABA | `python-cuda` | 4096 | 88.2 | 88.0 | 0.3 |
| go2 | double | RNEA | `python-cuda` | 32 | 2356 | 2357 | -1.6 |
| go2 | double | RNEA | `python-cuda` | 4096 | 32.3 | 32.4 | -0.1 |
| go2 | double | ABA | `python-scalar` | 1 | 2272 | 1492 | 780 |
| go2 | double | RNEA | `python-scalar` | 1 | 1352 | 584 | 768 |
| go2 | double | ABA | `python-torch` | 32 | 1468 | 782 | 687 |
| go2 | double | ABA | `python-torch` | 4096 | 825 | 783 | 42.2 |
| go2 | double | RNEA | `python-torch` | 32 | 953 | 279 | 674 |
| go2 | double | RNEA | `python-torch` | 4096 | 304 | 289 | 14.8 |
| go2 | double | ABA | `python-torch+grad` | 32 | 5728 | - | - |
| go2 | double | ABA | `python-torch+grad` | 4096 | 2304 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 32 | 4363 | - | - |
| go2 | double | RNEA | `python-torch+grad` | 4096 | 988 | - | - |
| talos | double | ABA | `python-batch` | 32 | 3031 | 2857 | 174 |
| talos | double | ABA | `python-batch` | 4096 | 2987 | 2883 | 104 |
| talos | double | RNEA | `python-batch` | 32 | 1094 | 1060 | 33.8 |
| talos | double | RNEA | `python-batch` | 4096 | 1076 | 1115 | -39.3 |
| talos | double | ABA | `python-cuda` | 32 | 13950 | 13935 | 14.9 |
| talos | double | ABA | `python-cuda` | 4096 | 310 | 307 | 2.5 |
| talos | double | RNEA | `python-cuda` | 32 | 8481 | 8485 | -4.4 |
| talos | double | RNEA | `python-cuda` | 4096 | 113 | 113 | 0.3 |
| talos | double | ABA | `python-scalar` | 1 | 6560 | 5561 | 999 |
| talos | double | RNEA | `python-scalar` | 1 | 2754 | 1971 | 784 |
| talos | double | ABA | `python-torch` | 32 | 3661 | 2857 | 804 |
| talos | double | ABA | `python-torch` | 4096 | 2927 | 2883 | 44.3 |
| talos | double | RNEA | `python-torch` | 32 | 1746 | 1060 | 686 |
| talos | double | RNEA | `python-torch` | 4096 | 1060 | 1115 | -54.9 |
| talos | double | ABA | `python-torch+grad` | 32 | 11701 | - | - |
| talos | double | ABA | `python-torch+grad` | 4096 | 8271 | - | - |
| talos | double | RNEA | `python-torch+grad` | 32 | 6801 | - | - |
| talos | double | RNEA | `python-torch+grad` | 4096 | 3483 | - | - |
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

Snapshot: GRiD, frax and Bard 2026-11-09, Articulus 2026-11-13, the machine of the main report,
PyTorch 2.14.1 (CUDA 13.4), single runs.
Regenerate with `make_tables.py --compare DIR --doc docs/benchmarks.md` on a directory of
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

#### Forward simulation (`sim`)

##### G1 (float)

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

##### G1 (double)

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

##### Go2 (float)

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

##### Go2 (double)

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

#### Domain randomization (`sim_dr`)

##### G1 (float)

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

##### G1 (double)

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

##### Go2 (float)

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

##### Go2 (double)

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

#### Forward-dynamics trajopt (`trajopt_fd`)

##### G1 (float)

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

##### G1 (double)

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

##### Go2 (float)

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

##### Go2 (double)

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

#### Inverse-dynamics trajopt (`trajopt_id`)

##### G1 (float)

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

##### G1 (double)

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

##### Go2 (float)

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

##### Go2 (double)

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
  iteration is 2.7-4.6 times faster than from the host (G1 `trajopt_fd` float 13.8 -> 4.7 ms,
  `trajopt_id` double 22.8 -> 4.9 ms); at a few robots, where the derivative kernels dominate,
  it changes little.
- **Against GRiD**, GRiD's block of threads per robot is fastest up to a few hundred robots;
  from 1024, Articulus is ahead on G1 and on Go2 in double (1.9-2.2 times at 4096). On Go2 in
  float GRiD stays ahead up to 2048 and the two are level at 4096 (2.0 against 2.2 ms for
  `trajopt_fd`, 1.25 against 1.28 ms for `trajopt_id`). frax's dense `jacfwd` derivatives are
  4-43 times slower than both from 256 robots, and run out of memory on G1 in double at 4096.

##### `trajopt_fd`, G1 (float)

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

##### `trajopt_fd`, G1 (double)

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

##### `trajopt_fd`, Go2 (float)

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

##### `trajopt_fd`, Go2 (double)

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

##### `trajopt_id`, G1 (float)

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

##### `trajopt_id`, G1 (double)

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

##### `trajopt_id`, Go2 (float)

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

##### `trajopt_id`, Go2 (double)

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

#### Backpropagation through time (`bptt`)

##### G1 (float)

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

##### G1 (double)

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

##### Go2 (float)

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

##### Go2 (double)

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

#### Differentiable IK (`ik`)

##### G1 (float)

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

##### G1 (double)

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
