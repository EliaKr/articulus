# Benchmark report

This document records a reproducible benchmark snapshot for the current
Articulus implementation. It is intentionally kept separate from the usage
guide because benchmark numbers are machine-, compiler-, and build-dependent.

## Snapshot

- Date: 2026-09-24
- Articulus revision: `085c4d7`
- Build type: `Release`
- Runtime validation: disabled (`ARTICULUS_ENABLE_RUNTIME_VALIDATION=OFF`)
- Compiler: GCC 16.2.1 (`-O3 -march=native`)
- Host: Intel Core i7-10700K, 8 cores / 16 hardware threads
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6
- CUDA toolkit: 13.4.59
- CUDA launch policy: automatic batch-aware block-size selection

## What was measured

The benchmark suite was run over the synthetic 7-DoF arm and the repository
URDF assets A1, G1, Go2, Panda, and Talos (the Panda and TALOS robots are described in
Haddadin et al., *IEEE RAM* 29(2), 2022, and Stasse et al., Humanoids 2017; full references are in the
Articulus Guide bibliography). The Go2 benchmark used the valid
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
upstream project: https://github.com/A2R-Lab/GRiD.

The main report tables are produced by two scripts (see "Reproducing" at the end),
run with the scripts' own defaults:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

That is 7 repetitions, 32 robots for the SIMD and CPU-loop rows, 4096 robots for CUDA,
2000 warmup + 10000 measured iterations per host cell and 100 + 300 per CUDA cell. The
multi-step simulation rows time a whole 100-step rollout per iteration (about 100 times
the cost of one algorithm call), so they use their own, much smaller counts: 10 warmup +
100 measured rollouts on the host and 3 + 10 on CUDA (`--sim-iterations`,
`--cuda-sim-iterations`). Each rollout already averages 100 steps, and their run-to-run
spread (see the variability summary) is as small as that of the per-call cells. One
repetition runs the RNEA, ABA, CRBA, analytical-derivatives and kinematics host benchmarks
and the CUDA benchmark (float and double; it times CRBA too, alongside RNEA and ABA), all
with `--model all --pose all --merge-fixed on`. Those six processes run at the same time,
each pinned to its own core with `taskset`; the multi-step simulation host benchmark runs
afterwards, alone, on the first core, since a rollout is roughly an order of magnitude more
expensive per call than a single RNEA/ABA call and would otherwise only add noise to
whichever of the other processes it shared a core with. That keeps a full repetition short
(about four and a half minutes), and every comparison inside one process is unaffected, but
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
| CPU | compute | 176 | 3.1% | 12.1% | 44.6% |
| CPU | end-to-end | 136 | 3.2% | 7.3% | 26.6% |
| CPU-loop | compute | 16 | 2.7% | 6.5% | 7.4% |
| CPU-loop | rollout | 21 | 1.1% | 1.5% | 1.9% |
| SIMD | compute | 176 | 3.2% | 11.2% | 39.0% |
| SIMD | end-to-end | 136 | 5.9% | 20.4% | 99.9% |
| SIMD | rollout | 21 | 1.9% | 2.4% | 3.1% |
| Pinocchio | compute | 152 | 2.5% | 13.2% | 31.1% |
| Pinocchio | rollout | 21 | 3.7% | 4.7% | 5.5% |
| Articulus | rollout | 21 | 3.9% | 6.0% | 10.1% |
| CUDA-f64 | compute | 197 | 0.8% | 9.5% | 25.6% |
| CUDA-f64 | end-to-end | 157 | 0.8% | 10.8% | 15.8% |
| CUDA-f32 | compute | 197 | 1.1% | 5.2% | 23.8% |
| CUDA-f32 | end-to-end | 157 | 1.3% | 10.7% | 25.3% |

Noisiest cells:

| Cell | Median (ns/robot) | p10 | p90 | Spread |
|---|---:|---:|---:|---:|
| Arm / neutral, SIMD BodyVel (end-to-end) | 149.37 | 136.19 | 285.41 | 100% |
| Arm / neutral, SIMD BodyAcc (end-to-end) | 177.90 | 165.77 | 312.32 | 82% |
| Arm / neutral, CPU FrameVelAll (compute) | 11.54 | 11.43 | 16.57 | 45% |
| Panda / neutral, CPU FrameVelTarget (compute) | 11.30 | 11.16 | 15.94 | 42% |
| Panda / neutral, CPU FrameAccTarget (compute) | 11.37 | 11.29 | 15.97 | 41% |
| Talos / neutral, CPU FrameVelTarget (compute) | 11.49 | 11.44 | 16.09 | 40% |
| G1 / neutral, CPU FrameAccTarget (compute) | 13.09 | 11.39 | 16.60 | 40% |
| Go2 / neutral, CPU FrameAccTarget (compute) | 11.81 | 11.39 | 16.08 | 40% |
| A1 / neutral, SIMD FrameVelAll (compute) | 86.78 | 85.04 | 118.91 | 39% |
| G1 / neutral, Pinocchio FrameVelTarget (compute) | 10.67 | 10.65 | 13.97 | 31% |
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

All host benchmark executables accept `--precision float|double` and
`--threads N`; `--threads 0` selects host hardware concurrency. For RNEA, ABA,
and their derivative benchmarks, the selected worker count also drives the
explicit scalar-parallel rows. CUDA uses `--threads-per-block N` for launch
block size (`--threads N` remains a compatibility alias), which is a different
quantity from host worker threads.

**Input states.** By default (`--state fixed`, used for every published number) all robots
in a batch share one named pose (`neutral`, or `standing`/`crouched` for Go2) as $q$, while
$v$, $a$ and $\tau$ are deterministic sinusoids whose phase depends on the robot index
($v=0.2\cos(0.4(i+1)-s)$, $a=0.1\sin(0.3(i+1)+s)$, $\tau=0.15\cos(0.2(i+1)+s)$
with $s=(\text{robot}+1)/(\text{batch}+1)$); the single-robot CPU and Pinocchio runs use a batch of
1, so their `s` differs from robot 0 of a batched run. `--state random [--seed N]` instead
gives every robot its own random configuration (valid on the manifolds and within joint
limits) and `v`, `a`, `tau` uniform in `[-1, 1]`. A robot's random state depends only on
the seed and its index, never on the batch size, so robot 0 is identical across the
single-robot CPU, Pinocchio, SIMD and CUDA runs and their checksums are comparable. The
multi-step simulation benchmark always starts from the fixed pose. Timings do not depend on the values in
practice: on Talos, RNEA, ABA, CRBA and the three derivatives (scalar and SIMD) in `random`
and `fixed` mode agree within run-to-run noise (a few percent). `run_benchmarks.sh` forwards
`--state` and `--seed`.

**Checksums** are taken over the whole output of each algorithm (RNEA torques, ABA
accelerations, CRBA/`Minv` matrices, the derivative matrices), as the sum of $x+x^2$ over
every entry, computed once after the timed loop. A plain sum over all entries does not depend
on how the DoFs are ordered (Talos's joints are numbered differently in the two libraries), so
Articulus CPU, SIMD and Pinocchio checksums agree to about 13 digits on every model in
`--state random` mode (in the default fixed mode Pinocchio's single-robot batch has a
different `v`/`a`/`tau` phase than robot 0 of a batch, so compare checksums in random mode).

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

The benchmark labels full propagation rows `FrameVelAll`/`FrameAccAll` and
target-specific rows `FrameVelTarget`/`FrameAccTarget`. The target rows now
exist for scalar CPU, SIMD, and CUDA, and are the like-for-like comparison with
Pinocchio's single-frame getters. The tables below are the complete
post-change sweep.

## RNEA

<!-- bench:begin rnea -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 375.53 / 383.31 | 376.33 | 164.48 / 172.34 | 714.81 |
| A1 / neutral | 624.03 / 632.01 | 628.53 | 280.01 / 289.98 | 1240.15 |
| G1 / neutral | 1180.95 / 1187.24 | 1178.78 | 543.31 / 569.63 | 2432.02 |
| Go2 / neutral | 630.54 / 637.04 | 641.05 | 286.05 / 293.04 | 1212.94 |
| Go2 / standing | 619.94 / 629.25 | 624.14 | 280.28 / 296.00 | 1236.30 |
| Go2 / crouched | 631.71 / 640.62 | 634.02 | 281.24 / 291.38 | 1239.09 |
| Panda / neutral | 474.33 / 485.16 | 474.56 | 205.33 / 210.48 | 921.73 |
| Talos / neutral | 2124.36 / 2150.05 | 2137.27 | 1107.83 / 1139.23 | 4760.17 |
<!-- bench:end rnea -->

## ABA

<!-- bench:begin aba -->
| Model / pose | CPU C / E | CPU loop (32) | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|---:|
| Arm / neutral | 945.82 / 947.48 | 924.46 | 519.80 / 520.81 | 1532.42 |
| A1 / neutral | 1565.45 / 1575.63 | 1543.91 | 881.38 / 891.76 | 2485.58 |
| G1 / neutral | 3047.81 / 3064.07 | 2994.90 | 1715.95 / 1730.76 | 5199.16 |
| Go2 / neutral | 1541.66 / 1543.07 | 1547.23 | 882.44 / 889.85 | 2481.92 |
| Go2 / standing | 1549.33 / 1572.36 | 1520.51 | 873.53 / 883.75 | 2487.57 |
| Go2 / crouched | 1528.73 / 1538.64 | 1530.16 | 859.21 / 874.62 | 2449.21 |
| Panda / neutral | 1155.71 / 1159.12 | 1190.80 | 649.67 / 643.49 | 2000.96 |
| Talos / neutral | 5817.38 / 5826.04 | 5786.39 | 3351.43 / 3354.69 | 10142.93 |
<!-- bench:end aba -->

## Multi-step simulation

This benchmark reports the average cost per simulation step of a
`steps`-step rollout: each step runs a control law that produces $\tau$
(RNEA-based, scenario-dependent, see below), forward dynamics with ABA,
updates velocity with $v_{\mathrm{next}}=v+dt\,a$, and integrates the configuration
with $v_{\mathrm{next}}$. The initial state is reset before each timed rollout; reset
time is excluded. Fixed links are merged (`--merge-fixed on`).

Like RNEA/ABA/CRBA/kinematics, it reports a CPU scalar, CPU-loop, and SIMD
row (`benchmarks/simulation_benchmark.cpp`) plus CUDA-f64/CUDA-f32 rows
(`benchmarks/cuda_benchmark.cu`, no Pinocchio dependency there, like its
other rows) alongside the Pinocchio reference. CUDA has no raw-pointer RNEA
entry point the way the scalar/SIMD backends do, so its zero-velocity
gravity-compensation call zeroes the batch's resident `v`/`a` for that one
call and restores the real `v` before ABA; two small elementwise kernels
(`benchmarks/cuda_benchmark.cu`) apply the semi-implicit Euler velocity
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
  (`benchmarks/benchmark_contact.hpp`, a minimum-norm 6x6 solve using only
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

The ratio column is Pinocchio time divided by Articulus time, so values above 1
mean Articulus is faster.

**Checksum verification.** The printed checksum is the sum, across every
degree of freedom of one representative robot, of the rollout's final
acceleration + velocity + tau (not accumulated across steps): a stricter test
than summing every step's checksum, since it reflects whether the whole chain
of `steps` accumulated operations landed in the same place, and a much
stronger one than an earlier version of this benchmark, which checked only
degree of freedom 0 -- numerically degenerate for `floating-gravity-comp`,
whose DOF 0 is the free-flyer's base term and stays near the contact solve's
own `1e-8` tolerance regardless of whether the rest of the model is right.
`simulation_benchmark.cpp` now prints an explicit match/mismatch verdict
(`report_checksum_match`, tolerance `1e-4` relative) for Articulus vs.
Pinocchio and for Articulus's scalar row vs. its own SIMD row, instead of
leaving two printed numbers for a reader to compare by eye. Building this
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
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2275.14 | 2181.00 | 1166.34 | 132.27 / 133.37 | 85.55 / 85.86 | 3598.16 | 1.58x |
| G1 / neutral | 4192.40 | 4196.16 | 2240.54 | 244.44 / 245.66 | 166.91 / 167.52 | 7517.58 | 1.79x |
| Go2 / neutral | 2223.31 | 2203.93 | 1163.51 | 132.73 / 133.37 | 85.86 / 86.15 | 3579.19 | 1.61x |
| Go2 / standing | 2140.33 | 2162.39 | 1153.68 | 132.76 / 133.33 | 85.85 / 86.16 | 3592.52 | 1.68x |
| Go2 / crouched | 2172.16 | 2201.48 | 1160.11 | 132.75 / 133.33 | 85.86 / 86.14 | 3609.91 | 1.66x |
| Panda / neutral | 1628.45 | 1655.37 | 857.46 | 101.65 / 102.09 | 64.82 / 65.03 | 2856.53 | 1.75x |
| Talos / neutral | 7921.55 | 7859.18 | 4438.59 | 460.06 / 463.79 | 319.39 / 320.50 | 14494.62 | 1.83x |
<!-- bench:end simulation-fixed-gravity-comp -->

### Fixed-base sinusoidal PID

<!-- bench:begin simulation-fixed-pid-sine -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 2404.75 | 2373.51 | 1170.35 | 135.25 / 135.90 | 86.04 / 86.38 | 3793.92 | 1.58x |
| G1 / neutral | 4443.71 | 4470.29 | 2286.52 | 249.13 / 250.92 | 167.39 / 167.96 | 7774.23 | 1.75x |
| Go2 / neutral | 2326.87 | 2320.61 | 1175.60 | 135.35 / 136.07 | 86.58 / 86.92 | 3721.63 | 1.60x |
| Go2 / standing | 2315.89 | 2306.24 | 1186.08 | 136.12 / 136.66 | 86.61 / 86.88 | 3843.91 | 1.66x |
| Go2 / crouched | 2352.96 | 2360.90 | 1175.60 | 136.06 / 136.70 | 86.59 / 86.91 | 3774.83 | 1.60x |
| Panda / neutral | 1817.68 | 1831.53 | 869.15 | 103.74 / 104.24 | 65.25 / 65.60 | 3034.61 | 1.67x |
| Talos / neutral | 8572.20 | 8471.46 | 4534.91 | 471.21 / 473.43 | 320.26 / 321.46 | 15300.68 | 1.78x |
<!-- bench:end simulation-fixed-pid-sine -->

### Floating-base gravity compensation with balanced contacts

<!-- bench:begin simulation-floating-gravity-comp -->
| Model / pose | Articulus ns/step | CPU loop ns/step | SIMD ns/step | CUDA-f64 C / E | CUDA-f32 C / E | Pinocchio ns/step | Pinocchio / Articulus |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 / neutral | 3298.57 | 3321.98 | 1635.09 | 174.05 / 174.96 | 108.15 / 108.60 | 4484.34 | 1.36x |
| G1 / neutral | 5448.96 | 5407.95 | 2819.95 | 288.97 / 290.43 | 190.85 / 191.81 | 8320.63 | 1.53x |
| Go2 / neutral | 3312.39 | 3327.32 | 1642.15 | 175.93 / 176.87 | 108.80 / 109.26 | 4496.52 | 1.36x |
| Go2 / standing | 3344.80 | 3321.96 | 1656.33 | 175.79 / 176.71 | 108.86 / 109.30 | 4470.84 | 1.34x |
| Go2 / crouched | 3311.75 | 3320.42 | 1643.43 | 175.50 / 176.42 | 108.84 / 109.26 | 4521.82 | 1.37x |
| Panda / neutral | 2797.20 | 2803.01 | 1321.08 | 142.94 / 143.68 | 86.46 / 86.84 | 3413.37 | 1.22x |
| Talos / neutral | 9016.01 | 9016.05 | 5173.27 | 506.10 / 508.56 | 344.11 / 345.48 | 15845.68 | 1.76x |
<!-- bench:end simulation-floating-gravity-comp -->

## CRBA

CRBA is position-only: it reads `q` but not `v`/`a`/`tau`, and its output is
the dense joint-space mass matrix rather than an `nv`-vector. The `CPU C / E`
and `SIMD C / E` columns keep the same compute/end-to-end split as RNEA/ABA
(end-to-end still re-copies `q` on the host side each call), and `Pinocchio C`
compares the same DOF's diagonal mass-matrix entry rather than assuming the
two models number their joints identically (see "Important comparison
details").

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

Against the fair baseline the scalar CPU CRBA is now 0.97x-1.22x of Pinocchio's time
ratio (`P` column of the speed-up tables): ahead on Arm, G1, Panda and Talos and level
(within 3%) on A1 and Go2. The **SIMD CRBA uses the same world-frame formulation**
(15-20% faster than its previous ancestor walk on Talos and Panda), but still trails the
scalar CPU column on Talos (0.80x - see the `S` column below): the scalar path has
hand-written AVX2 kernels for the 6x6 inertia transforms that packing robots across lanes
cannot beat on the deepest tree. The **CUDA CRBA keeps the local-frame ancestor walk**:
the world-frame version needs per-thread world transforms in global memory and was
measured 5-40% slower there (see `docs/crba_performance_investigation.md`).

<!-- bench:begin crba -->
| Model / pose | CPU C / E | SIMD C / E | Pinocchio C |
|---|---:|---:|---:|
| Arm / neutral | 317.58 / 319.77 | 188.30 / 192.14 | 355.78 |
| A1 / neutral | 540.71 / 543.85 | 347.86 / 356.54 | 539.52 |
| G1 / neutral | 1048.48 / 1051.96 | 922.41 / 943.66 | 1261.86 |
| Go2 / neutral | 542.13 / 545.44 | 345.80 / 356.08 | 534.07 |
| Go2 / standing | 539.86 / 543.00 | 346.24 / 355.20 | 524.89 |
| Go2 / crouched | 547.20 / 549.78 | 346.70 / 361.16 | 537.69 |
| Panda / neutral | 424.86 / 427.98 | 254.57 / 260.73 | 492.03 |
| Talos / neutral | 2347.26 / 2356.34 | 2939.87 / 3013.34 | 2867.84 |
<!-- bench:end crba -->

## Analytical derivatives

`rnea_derivatives` (`d tau / d q`, `d tau / d v`), `crba_derivatives` (`Minv`) and
`aba_derivatives` (`d a / d q`, `d a / d v`, `d a / d tau`; fused, so it includes its
own `Minv`) are compared with Pinocchio's `computeRNEADerivatives`, `computeMinverse`
and `computeABADerivatives`. Every backend is measured: the scalar CPU, the SIMD batch
(32 robots), CUDA in double and float (4096 robots), and Pinocchio (one robot). Every
cell is the median compute-only time in nanoseconds per robot; the CUDA and SIMD rows
leave their results in the batch (no download), like the other compute rows. The
ratios are in the "Derivatives speed-ups" table and the range table below. The
checksums of the two libraries' outputs agree in every row of the raw benchmark output (see "Input states").

### RNEA derivatives

<!-- bench:begin derivatives-rnea -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2045.58 | 885.86 | 220.64 | 103.40 | 2595.66 |
| A1 / neutral | 3267.14 | 1501.38 | 306.95 | 146.49 | 4191.45 |
| G1 / neutral | 6642.35 | 3808.56 | 728.17 | 365.18 | 8677.99 |
| Go2 / neutral | 3226.37 | 1483.14 | 308.52 | 147.40 | 4131.96 |
| Go2 / standing | 3227.62 | 1505.27 | 307.98 | 147.34 | 4132.59 |
| Go2 / crouched | 3234.05 | 1496.27 | 307.85 | 147.32 | 4102.82 |
| Panda / neutral | 2644.21 | 1171.83 | 298.31 | 137.05 | 3389.27 |
| Talos / neutral | 13549.64 | 9420.01 | 1585.06 | 737.43 | 17627.73 |
<!-- bench:end derivatives-rnea -->

### Mass-matrix inverse

<!-- bench:begin derivatives-minv -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1021.22 | 602.64 | 86.12 | 55.17 | 874.01 |
| A1 / neutral | 1761.47 | 1089.79 | 131.19 | 94.32 | 1442.93 |
| G1 / neutral | 4222.63 | 2816.37 | 323.93 | 228.94 | 3454.11 |
| Go2 / neutral | 1727.26 | 1084.04 | 132.31 | 94.97 | 1439.57 |
| Go2 / standing | 1735.18 | 1098.82 | 131.80 | 94.64 | 1418.06 |
| Go2 / crouched | 1729.61 | 1068.82 | 131.72 | 94.74 | 1412.64 |
| Panda / neutral | 1342.83 | 801.78 | 121.03 | 76.24 | 1159.05 |
| Talos / neutral | 11119.87 | 7667.85 | 894.40 | 585.01 | 8223.21 |
<!-- bench:end derivatives-minv -->

### ABA derivatives

<!-- bench:begin derivatives-aba -->
| Model / pose | CPU | SIMD | CUDA f64 | CUDA f32 | Pinocchio |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 3544.69 | 1652.63 | 310.25 | 184.36 | 3798.59 |
| A1 / neutral | 5691.64 | 2921.46 | 446.83 | 270.69 | 5789.28 |
| G1 / neutral | 12829.93 | 7036.03 | 1201.02 | 698.76 | 14045.72 |
| Go2 / neutral | 5712.51 | 2857.18 | 449.53 | 272.10 | 5755.55 |
| Go2 / standing | 5646.39 | 2901.84 | 448.28 | 272.04 | 5724.10 |
| Go2 / crouched | 5716.91 | 2844.73 | 448.15 | 272.13 | 5711.23 |
| Panda / neutral | 4598.83 | 2194.14 | 439.53 | 251.51 | 4921.54 |
| Talos / neutral | 30864.33 | 18849.36 | 3844.53 | 1978.72 | 34407.45 |
<!-- bench:end derivatives-aba -->

Range of the scalar-CPU ratio (Articulus time / Pinocchio time) over the eight model/pose rows:

<!-- bench:begin derivatives-ranges -->
| Algorithm | Articulus time / Pinocchio time |
|---|---:|
| RNEA derivatives | 0.77x - 0.79x |
| Mass-matrix inverse | 1.16x - 1.35x |
| ABA derivatives | 0.90x - 1.00x |
<!-- bench:end derivatives-ranges -->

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
2.4-2.7x): the like-for-like scalar-to-SIMD body-Jacobian speed-up is
1.7-2.3x (see the ranges table below). The `-cached` rows are in
the raw benchmark output and the CSV rather than in the main tables; for `BodyJac-L`
(ns/robot, median of the repetitions) they are:

<!-- bench:begin jacobian-cached -->
| Model / pose | CPU with FK / cached | SIMD with FK / cached | CUDA f64 with FK / cached | CUDA f32 with FK / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 283.53 / 112.63 | 128.03 / 40.60 | 11.03 / 3.39 | 3.82 / 1.58 |
| A1 / neutral | 157.42 / 61.82 | 79.60 / 32.98 | 5.86 / 2.07 | 2.30 / 1.15 |
| G1 / neutral | 275.75 / 110.93 | 144.31 / 69.67 | 10.83 / 4.98 | 4.36 / 1.81 |
| Go2 / neutral | 150.36 / 61.54 | 78.67 / 31.79 | 5.91 / 2.09 | 2.32 / 1.17 |
| Go2 / standing | 146.63 / 61.69 | 79.19 / 31.76 | 5.89 / 2.09 | 2.32 / 1.17 |
| Go2 / crouched | 149.61 / 59.29 | 78.45 / 31.95 | 5.89 / 2.08 | 2.31 / 1.16 |
| Panda / neutral | 335.31 / 123.81 | 153.31 / 49.31 | 12.48 / 3.98 | 4.48 / 1.86 |
| Talos / neutral | 495.96 / 187.99 | 283.20 / 129.07 | 19.55 / 8.63 | 9.69 / 4.05 |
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
| Arm / neutral | 118.35 / 122.07 | 76.30 / 129.90 | 151.63 | 12.72 / 139.30 | 3.70 / 91.65 | 12.98 | 129.56 / 135.90 | 80.97 / 140.76 | 165.32 |
| A1 / neutral | 259.06 / 265.16 | 128.88 / 219.11 | 319.93 | 296.87 / 600.61 | 110.07 / 616.82 | 222.33 | 551.79 / 598.96 | 248.41 / 741.37 | 543.53 |
| G1 / neutral | 452.14 / 475.97 | 246.80 / 484.45 | 600.24 | 591.03 / 1154.60 | 256.91 / 1308.33 | 498.45 | 1038.75 / 1181.29 | 525.53 / 1388.63 | 1131.92 |
| Go2 / neutral | 264.08 / 274.76 | 125.87 / 233.17 | 329.70 | 447.20 / 775.96 | 174.96 / 874.93 | 353.59 | 706.05 / 771.40 | 318.28 / 913.31 | 683.88 |
| Go2 / standing | 247.95 / 257.43 | 127.33 / 217.20 | 313.06 | 443.16 / 755.28 | 175.85 / 882.49 | 354.38 | 689.30 / 766.61 | 318.76 / 822.37 | 660.28 |
| Go2 / crouched | 265.49 / 271.92 | 128.44 / 222.97 | 319.73 | 448.90 / 797.33 | 183.41 / 884.18 | 349.21 | 715.12 / 791.30 | 324.34 / 822.65 | 664.51 |
| Panda / neutral | 159.17 / 166.03 | 90.14 / 163.12 | 211.15 | 191.94 / 373.50 | 58.86 / 386.62 | 158.94 | 347.72 / 372.97 | 157.47 / 395.15 | 368.77 |
| Talos / neutral | 867.18 / 923.44 | 476.86 / 823.60 | 1262.94 | 932.91 / 1978.13 | 445.92 / 2182.35 | 832.62 | 1810.97 / 2022.06 | 962.25 / 2155.51 | 2175.64 |
<!-- bench:end host-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin host-motions -->
| Model / pose | CPU body vel | SIMD body vel | Pinocchio body vel | CPU frame vel all | SIMD frame vel all | CPU frame vel target | SIMD frame vel target | Pinocchio frame vel target | CPU body acc | SIMD body acc | Pinocchio body acc | CPU frame acc all | SIMD frame acc all | CPU frame acc target | SIMD frame acc target | Pinocchio frame acc target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 195.38 / 203.14 | 110.05 / 149.37 | 258.11 | 11.54 / 220.32 | 2.35 / 121.20 | 12.18 / 207.17 | 2.35 / 122.28 | 10.87 | 290.78 / 307.32 | 139.32 / 177.90 | 435.33 | 11.43 / 322.63 | 2.31 / 149.57 | 12.28 / 311.20 | 2.36 / 150.99 | 10.88 |
| A1 / neutral | 371.16 / 384.02 | 185.13 / 248.22 | 432.56 | 189.16 / 665.21 | 86.78 / 475.72 | 11.79 / 386.19 | 2.36 / 203.75 | 10.87 | 499.63 / 521.52 | 234.06 / 294.92 | 711.84 | 186.76 / 817.24 | 83.75 / 524.94 | 11.70 / 515.58 | 2.39 / 252.48 | 10.89 |
| G1 / neutral | 659.38 / 684.48 | 354.10 / 484.19 | 885.07 | 365.89 / 1257.29 | 188.50 / 961.01 | 11.52 / 674.60 | 2.29 / 379.82 | 10.67 | 909.96 / 937.71 | 446.33 / 574.13 | 1446.45 | 367.47 / 1526.66 | 186.34 / 1047.14 | 13.09 / 925.29 | 2.31 / 475.04 | 10.76 |
| Go2 / neutral | 375.14 / 391.49 | 179.81 / 249.48 | 431.38 | 279.73 / 809.17 | 140.92 / 629.41 | 11.83 / 397.12 | 2.34 / 200.74 | 10.67 | 511.91 / 526.35 | 227.36 / 295.73 | 710.25 | 282.44 / 959.19 | 138.46 / 678.06 | 11.81 / 526.43 | 2.37 / 249.58 | 10.67 |
| Go2 / standing | 366.37 / 379.90 | 184.06 / 250.53 | 415.08 | 278.82 / 781.91 | 141.26 / 629.77 | 11.46 / 376.91 | 2.33 / 201.87 | 10.66 | 488.92 / 511.44 | 232.70 / 296.97 | 707.80 | 281.32 / 929.97 | 138.36 / 676.39 | 11.55 / 500.69 | 2.28 / 250.67 | 10.66 |
| Go2 / crouched | 380.80 / 393.51 | 184.60 / 253.65 | 423.25 | 281.70 / 805.07 | 141.70 / 630.74 | 12.00 / 392.89 | 2.30 / 200.34 | 10.65 | 511.17 / 530.32 | 229.47 / 297.64 | 692.68 | 280.20 / 954.33 | 137.55 / 675.36 | 11.53 / 516.11 | 2.35 / 248.93 | 10.66 |
| Panda / neutral | 251.14 / 259.27 | 133.80 / 180.46 | 320.59 | 122.32 / 434.81 | 52.73 / 312.31 | 11.30 / 262.77 | 2.29 / 143.36 | 10.66 | 362.59 / 385.80 | 168.40 / 213.72 | 542.86 | 121.29 / 557.54 | 51.62 / 344.56 | 11.37 / 379.55 | 2.28 / 179.91 | 10.66 |
| Talos / neutral | 1252.35 / 1304.94 | 711.84 / 939.46 | 1744.55 | 578.22 / 2197.61 | 307.65 / 1663.07 | 11.49 / 1267.30 | 2.38 / 741.09 | 10.66 | 1657.44 / 1727.37 | 889.70 / 1118.76 | 2755.29 | 577.62 / 2651.55 | 303.24 / 1836.51 | 11.43 / 1679.10 | 2.37 / 926.27 | 10.66 |
<!-- bench:end host-motions -->

### Jacobians

<!-- bench:begin host-jacobians -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree full / cached | CPU body J-L | SIMD body J-L | Pinocchio body J-L | CPU body J-W | SIMD body J-W | Pinocchio body J-W | CPU frame J-L | SIMD frame J-L | Pinocchio frame J-L | CPU frame J-W | SIMD frame J-W | Pinocchio frame J-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 58.63 / 175.83 | 12.60 / 95.56 | 195.43 / 64.59 | 283.53 / 286.46 | 128.03 / 146.19 | 220.10 | 313.55 / 315.06 | 133.01 / 150.69 | 273.46 | 290.01 / 292.44 | 130.34 / 147.71 | 218.64 | 319.60 / 323.13 | 135.33 / 153.01 | 269.60 |
| A1 / neutral | 97.68 / 350.74 | 21.14 / 163.22 | 358.84 / 109.71 | 157.42 / 161.21 | 79.60 / 97.50 | 121.04 | 169.08 / 171.11 | 81.53 / 99.62 | 143.30 | 164.50 / 166.58 | 81.91 / 99.82 | 120.58 | 176.51 / 177.13 | 83.61 / 101.64 | 145.34 |
| G1 / neutral | 168.17 / 622.46 | 45.27 / 331.97 | 721.51 / 210.05 | 275.75 / 280.10 | 144.31 / 199.28 | 206.60 | 300.10 / 306.43 | 149.20 / 201.57 | 260.61 | 282.75 / 286.42 | 147.62 / 200.45 | 204.79 | 306.95 / 307.90 | 152.07 / 204.64 | 258.08 |
| Go2 / neutral | 100.00 / 358.72 | 22.01 / 166.38 | 371.10 / 107.32 | 150.36 / 156.34 | 78.67 / 97.52 | 120.17 | 162.35 / 167.79 | 80.80 / 99.95 | 141.01 | 159.36 / 160.31 | 80.75 / 100.06 | 118.46 | 172.65 / 173.15 | 83.29 / 102.85 | 140.55 |
| Go2 / standing | 96.35 / 342.99 | 21.94 / 161.93 | 354.99 / 109.69 | 146.63 / 149.88 | 79.19 / 97.54 | 117.35 | 159.74 / 161.95 | 81.82 / 99.77 | 137.21 | 155.00 / 156.90 | 82.19 / 99.58 | 116.71 | 164.67 / 168.31 | 83.54 / 101.54 | 134.91 |
| Go2 / crouched | 98.19 / 358.87 | 22.00 / 160.95 | 355.18 / 107.29 | 149.61 / 153.40 | 78.45 / 96.89 | 118.15 | 162.66 / 169.51 | 80.40 / 97.59 | 140.78 | 157.12 / 159.42 | 80.82 / 98.07 | 118.68 | 168.91 / 169.40 | 82.71 / 99.63 | 141.16 |
| Panda / neutral | 70.80 / 230.82 | 16.42 / 114.71 | 242.64 / 78.51 | 335.31 / 340.86 | 153.31 / 165.98 | 243.67 | 376.18 / 378.62 | 158.68 / 171.86 | 332.01 | 340.64 / 342.16 | 154.96 / 168.16 | 246.20 | 377.82 / 378.96 | 160.60 / 174.38 | 334.69 |
| Talos / neutral | 319.07 / 1196.24 | 123.51 / 663.48 | 1379.93 / 399.43 | 495.96 / 500.09 | 283.20 / 398.78 | 388.67 | 546.82 / 552.88 | 284.83 / 405.06 | 502.20 | 504.82 / 505.56 | 284.95 / 398.30 | 390.30 | 551.02 / 554.08 | 288.16 / 408.94 | 501.42 |
<!-- bench:end host-jacobians -->

## Center of mass and Jacobian time derivatives

`articulus_com_benchmark` (scalar CPU, SIMD, Pinocchio) and the matching rows of
`articulus_cuda_benchmark` time the center of mass and the time derivatives of the Jacobians. They
were added after the snapshot above and measured separately: 2026-09-26, revision `5f2baab` plus the
uncommitted joint-rate cache, the same build and the same defaults as above (Release, `-O3
-march=native`, validation off, 32 robots for SIMD, 4096 for CUDA, 2000 + 10000 host and 100 + 300 CUDA
iterations), **5 repetitions** (medians), with only these two benchmarks running, concurrently, each pinned to its
own core, on an idle machine with the `powersave` governor. Their run-to-run spread is 3-4% (median) for the host
cells and below 1% for CUDA compute, so differences of a few percent between cells are not meaningful.
All numbers are ns per robot. The tables are regenerated by `make_tables.py` from a full run like the rest of the report.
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
| Arm / neutral | 182.61 / 187.59 | 85.52 / 88.42 | 201.92 | 396.22 / 396.34 | 166.85 / 169.93 | 539.15 |
| A1 / neutral | 336.61 / 343.40 | 140.90 / 146.88 | 366.14 | 622.52 / 633.98 | 270.36 / 281.11 | 875.51 |
| G1 / neutral | 597.67 / 621.63 | 270.00 / 288.33 | 716.64 | 1137.69 / 1181.90 | 528.77 / 545.59 | 1761.93 |
| Go2 / neutral | 340.55 / 354.07 | 141.95 / 145.88 | 375.00 | 627.46 / 643.69 | 277.28 / 283.58 | 879.24 |
| Go2 / standing | 331.98 / 354.36 | 142.20 / 146.49 | 353.60 | 620.18 / 638.34 | 283.04 / 286.19 | 872.08 |
| Go2 / crouched | 339.60 / 348.67 | 142.54 / 147.42 | 371.23 | 636.55 / 635.52 | 276.54 / 279.53 | 875.02 |
| Panda / neutral | 220.90 / 223.91 | 100.23 / 104.68 | 279.62 | 456.89 / 469.80 | 200.69 / 204.91 | 686.98 |
| Talos / neutral | 1226.09 / 1217.14 | 545.51 / 574.97 | 1500.46 | 2171.96 / 2205.82 | 1075.61 / 1114.10 | 3463.63 |
<!-- bench:end host-com -->

### COM Jacobian and its derivative (host)

<!-- bench:begin host-com-jacobians -->
| Model / pose | CPU COM J | SIMD COM J | Pinocchio COM J | CPU COM Jdot | SIMD COM Jdot | Pinocchio COM Jdot |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 293.91 / 288.07 | 134.64 / 143.51 | 281.99 | 491.81 / 508.23 | 207.95 / 213.94 | 1011.22 |
| A1 / neutral | 495.27 / 504.40 | 233.58 / 236.86 | 512.92 | 831.58 / 842.75 | 348.63 / 361.83 | 1695.37 |
| G1 / neutral | 928.30 / 941.17 | 466.26 / 479.77 | 999.81 | 1594.36 / 1579.93 | 683.65 / 720.56 | 3373.05 |
| Go2 / neutral | 508.18 / 514.72 | 231.45 / 239.74 | 523.64 | 869.86 / 878.31 | 350.06 / 367.00 | 1711.48 |
| Go2 / standing | 501.43 / 517.66 | 232.78 / 241.26 | 506.11 | 853.95 / 872.23 | 356.52 / 368.76 | 1682.12 |
| Go2 / crouched | 508.40 / 512.86 | 227.53 / 238.38 | 518.71 | 864.80 / 871.19 | 353.17 / 362.97 | 1693.45 |
| Panda / neutral | 370.57 / 372.99 | 168.66 / 173.29 | 388.21 | 614.75 / 629.01 | 259.89 / 273.07 | 1292.66 |
| Talos / neutral | 1787.45 / 1819.27 | 923.58 / 961.71 | 2053.39 | 3023.88 / 3064.06 | 1379.80 / 1431.99 | 6678.92 |
<!-- bench:end host-com-jacobians -->

### Jacobian time derivatives (host)

<!-- bench:begin host-jacdot -->
| Model / pose | CPU tree | SIMD tree | Pinocchio tree | CPU body Jdot-L | SIMD body Jdot-L | Pinocchio body Jdot-L | CPU body Jdot-W | SIMD body Jdot-W | Pinocchio body Jdot-W | CPU frame Jdot-L | SIMD frame Jdot-L | Pinocchio frame Jdot-L | CPU frame Jdot-W | SIMD frame Jdot-W | Pinocchio frame Jdot-W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 340.06 / 357.18 | 154.36 / 163.49 | 404.17 | 484.53 / 485.56 | 213.40 / 219.61 | 641.57 | 431.13 / 439.36 | 204.13 / 211.64 | 501.24 | 483.20 / 495.85 | 213.07 / 222.99 | 644.35 | 435.54 / 438.88 | 205.43 / 214.48 | 516.95 |
| A1 / neutral | 609.60 / 618.22 | 255.46 / 275.75 | 666.01 | 522.00 / 531.43 | 250.93 / 263.53 | 776.62 | 503.97 / 512.14 | 247.32 / 258.60 | 719.10 | 523.61 / 531.73 | 250.07 / 266.16 | 1012.24 | 510.07 / 518.85 | 248.44 / 264.18 | 947.42 |
| G1 / neutral | 1106.80 / 1127.49 | 530.84 / 563.73 | 1391.36 | 927.13 / 945.73 | 504.15 / 523.16 | 1572.67 | 883.61 / 900.05 | 489.06 / 514.91 | 1462.09 | 930.13 / 951.89 | 505.79 / 521.86 | 2153.02 | 893.25 / 913.07 | 495.35 / 514.27 | 2020.06 |
| Go2 / neutral | 624.15 / 631.69 | 266.37 / 274.20 | 676.84 | 535.13 / 535.51 | 253.88 / 264.40 | 800.83 | 512.81 / 519.12 | 250.29 / 261.02 | 732.14 | 534.63 / 538.89 | 254.06 / 266.84 | 1168.71 | 513.47 / 522.69 | 251.58 / 261.39 | 1101.96 |
| Go2 / standing | 614.47 / 633.83 | 262.95 / 270.66 | 645.02 | 517.35 / 536.15 | 254.75 / 262.05 | 769.66 | 504.17 / 516.88 | 250.56 / 260.43 | 709.74 | 521.50 / 538.99 | 255.43 / 264.85 | 1121.00 | 504.18 / 521.75 | 250.74 / 258.30 | 1068.64 |
| Go2 / crouched | 616.31 / 627.08 | 263.85 / 270.88 | 665.49 | 542.24 / 537.34 | 252.91 / 260.00 | 775.84 | 515.72 / 527.07 | 250.20 / 258.04 | 706.23 | 537.70 / 544.71 | 254.72 / 262.67 | 1134.27 | 514.27 / 528.70 | 251.03 / 257.81 | 1091.47 |
| Panda / neutral | 428.50 / 444.45 | 188.44 / 202.09 | 515.23 | 561.74 / 581.94 | 254.89 / 264.30 | 796.80 | 514.69 / 519.07 | 244.30 / 251.30 | 635.56 | 572.00 / 582.00 | 253.75 / 261.74 | 967.12 | 521.90 / 531.80 | 246.67 / 252.87 | 805.61 |
| Talos / neutral | 2131.46 / 2195.76 | 1094.37 / 1144.69 | 2742.06 | 1737.54 / 1781.34 | 993.98 / 1030.16 | 3150.57 | 1673.27 / 1705.93 | 966.16 / 1027.53 | 2934.45 | 1771.74 / 1783.28 | 986.49 / 1032.99 | 4082.61 | 1690.46 / 1702.68 | 979.72 / 1014.86 | 3836.60 |
<!-- bench:end host-jacdot -->

### Cached Jacobian derivatives

<!-- bench:begin host-jacdot-cached -->
| Model / pose | CPU body Jdot-L | SIMD body Jdot-L | Pinocchio body Jdot-L | CPU frame Jdot-L | SIMD frame Jdot-L | Pinocchio frame Jdot-L | CPU COM Jdot | SIMD COM Jdot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 169.97 | 73.22 | 246.70 | 171.35 | 75.05 | 249.20 | 168.00 | 59.75 |
| A1 / neutral | 94.01 | 50.42 | 113.04 | 99.24 | 51.73 | 124.86 | 246.16 | 103.12 |
| G1 / neutral | 153.64 | 112.98 | 225.44 | 162.34 | 112.63 | 227.81 | 465.92 | 239.30 |
| Go2 / neutral | 96.98 | 51.54 | 116.95 | 104.53 | 52.21 | 128.78 | 247.10 | 106.70 |
| Go2 / standing | 95.27 | 51.76 | 112.97 | 101.84 | 52.40 | 121.02 | 242.62 | 106.45 |
| Go2 / crouched | 94.95 | 51.06 | 112.83 | 105.27 | 52.12 | 123.96 | 247.15 | 106.26 |
| Panda / neutral | 183.74 | 85.37 | 281.57 | 188.86 | 86.67 | 281.77 | 209.66 | 79.25 |
| Talos / neutral | 256.22 | 211.27 | 397.96 | 272.17 | 209.67 | 394.89 | 895.51 | 485.23 |
<!-- bench:end host-jacdot-cached -->

Body Jacobian derivative (local), from `(q, v)` including the kinematics versus with everything cached:

<!-- bench:begin jacobian-derivative-cached -->
| Model / pose | CPU with kinematics / cached | SIMD with kinematics / cached | CUDA f64 with kinematics / cached | CUDA f32 with kinematics / cached |
|---|---:|---:|---:|---:|
| Arm / neutral | 484.53 / 169.97 | 213.40 / 73.22 | 19.72 / 5.12 | 5.92 / 1.69 |
| A1 / neutral | 522.00 / 94.01 | 250.93 / 50.42 | 23.21 / 2.87 | 9.33 / 1.25 |
| G1 / neutral | 927.13 / 153.64 | 504.15 / 112.98 | 43.01 / 6.20 | 18.64 / 1.84 |
| Go2 / neutral | 535.13 / 96.98 | 253.88 / 51.54 | 23.23 / 2.85 | 9.46 / 1.25 |
| Go2 / standing | 517.35 / 95.27 | 254.75 / 51.76 | 23.21 / 2.85 | 9.46 / 1.26 |
| Go2 / crouched | 542.24 / 94.95 | 252.91 / 51.06 | 23.21 / 2.86 | 9.46 / 1.26 |
| Panda / neutral | 561.74 / 183.74 | 254.89 / 85.37 | 23.66 / 5.99 | 8.05 / 1.94 |
| Talos / neutral | 1737.54 / 256.22 | 993.98 / 211.27 | 81.16 / 11.71 | 36.75 / 4.36 |
<!-- bench:end jacobian-derivative-cached -->

### CUDA double precision

<!-- bench:begin cuda-f64-com -->
| Model / pose | COM | COM state | COM J | COM Jdot |
|---|---:|---:|---:|---:|
| Arm / neutral | 9.19 / 52.45 | 18.18 / 73.76 | 12.58 / 88.15 | 19.91 / 95.73 |
| A1 / neutral | 14.89 / 80.70 | 30.62 / 109.32 | 21.20 / 143.38 | 35.84 / 158.04 |
| G1 / neutral | 27.83 / 142.50 | 55.97 / 183.97 | 44.39 / 255.42 | 69.77 / 281.91 |
| Go2 / neutral | 14.90 / 79.62 | 30.62 / 108.74 | 21.19 / 141.37 | 35.79 / 157.01 |
| Go2 / standing | 14.88 / 79.96 | 30.60 / 108.87 | 21.18 / 142.87 | 35.78 / 156.13 |
| Go2 / crouched | 14.89 / 79.56 | 30.58 / 108.67 | 21.18 / 142.24 | 35.78 / 156.32 |
| Panda / neutral | 11.20 / 63.47 | 22.92 / 86.56 | 15.76 / 111.13 | 26.28 / 120.70 |
| Talos / neutral | 51.56 / 255.78 | 105.21 / 322.29 | 87.50 / 466.50 | 134.56 / 513.31 |
<!-- bench:end cuda-f64-com -->

<!-- bench:begin cuda-f64-jacdot -->
| Model / pose | Tree | Body Jdot-L | Body Jdot-W | Frame Jdot-L | Frame Jdot-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 17.40 / 125.73 | 19.72 / 122.90 | 17.83 / 120.86 | 19.95 / 122.81 | 18.08 / 121.13 |
| A1 / neutral | 29.55 / 198.32 | 23.21 / 187.96 | 22.41 / 187.33 | 23.47 / 188.89 | 22.66 / 187.32 |
| G1 / neutral | 54.68 / 356.34 | 43.01 / 337.56 | 41.44 / 336.67 | 43.24 / 337.99 | 41.65 / 334.71 |
| Go2 / neutral | 29.58 / 197.99 | 23.23 / 186.61 | 22.43 / 186.20 | 23.46 / 187.85 | 22.66 / 186.54 |
| Go2 / standing | 29.57 / 196.98 | 23.21 / 187.22 | 22.42 / 186.84 | 23.45 / 186.94 | 22.63 / 186.53 |
| Go2 / crouched | 29.57 / 197.37 | 23.21 / 187.24 | 22.40 / 186.41 | 23.44 / 187.44 | 22.64 / 186.09 |
| Panda / neutral | 22.06 / 155.84 | 23.66 / 151.10 | 21.53 / 148.19 | 23.91 / 150.56 | 21.78 / 148.35 |
| Talos / neutral | 102.57 / 654.48 | 81.16 / 621.20 | 78.51 / 619.22 | 81.45 / 622.69 | 78.84 / 619.38 |
<!-- bench:end cuda-f64-jacdot -->

<!-- bench:begin cuda-f64-jacdot-cached -->
| Model / pose | Body Jdot-L cached | Frame Jdot-L cached | COM Jdot cached |
|---|---:|---:|---:|
| Arm / neutral | 1.69 | 1.77 | 2.88 |
| A1 / neutral | 1.25 | 1.32 | 7.01 |
| G1 / neutral | 1.84 | 1.92 | 15.79 |
| Go2 / neutral | 1.25 | 1.33 | 6.97 |
| Go2 / standing | 1.26 | 1.33 | 6.97 |
| Go2 / crouched | 1.26 | 1.33 | 6.98 |
| Panda / neutral | 1.94 | 2.02 | 4.99 |
| Talos / neutral | 4.36 | 4.59 | 35.51 |
<!-- bench:end cuda-f64-jacdot-cached -->

### CUDA single precision

<!-- bench:begin cuda-f32-com -->
| Model / pose | COM | COM state | COM J | COM Jdot |
|---|---:|---:|---:|---:|
| Arm / neutral | 2.81 / 27.00 | 6.61 / 38.37 | 4.07 / 43.47 | 7.01 / 47.69 |
| A1 / neutral | 4.90 / 40.23 | 12.09 / 54.75 | 8.66 / 72.78 | 12.82 / 78.21 |
| G1 / neutral | 10.86 / 70.65 | 25.14 / 91.80 | 17.56 / 133.88 | 30.55 / 147.66 |
| Go2 / neutral | 4.89 / 39.92 | 12.10 / 54.44 | 8.65 / 72.57 | 12.82 / 77.24 |
| Go2 / standing | 4.89 / 39.77 | 12.10 / 54.98 | 8.64 / 72.80 | 12.82 / 77.87 |
| Go2 / crouched | 4.89 / 39.43 | 12.08 / 54.44 | 8.65 / 72.90 | 12.82 / 77.59 |
| Panda / neutral | 3.45 / 32.43 | 9.02 / 44.55 | 5.44 / 56.29 | 9.31 / 58.26 |
| Talos / neutral | 21.88 / 129.00 | 47.67 / 162.01 | 42.95 / 247.06 | 63.97 / 269.06 |
<!-- bench:end cuda-f32-com -->

<!-- bench:begin cuda-f32-jacdot -->
| Model / pose | Tree | Body Jdot-L | Body Jdot-W | Frame Jdot-L | Frame Jdot-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 6.41 / 68.23 | 5.92 / 65.37 | 5.86 / 64.44 | 5.97 / 64.60 | 5.90 / 65.02 |
| A1 / neutral | 12.10 / 106.85 | 9.33 / 103.15 | 9.29 / 104.58 | 9.32 / 103.18 | 9.31 / 102.89 |
| G1 / neutral | 26.30 / 187.34 | 18.64 / 176.90 | 18.58 / 177.18 | 18.64 / 176.48 | 18.59 / 177.44 |
| Go2 / neutral | 12.21 / 107.88 | 9.46 / 102.97 | 9.44 / 102.95 | 9.49 / 103.07 | 9.45 / 102.88 |
| Go2 / standing | 12.20 / 108.22 | 9.46 / 103.53 | 9.44 / 102.88 | 9.49 / 102.98 | 9.45 / 103.10 |
| Go2 / crouched | 12.19 / 107.59 | 9.46 / 103.59 | 9.43 / 103.07 | 9.49 / 103.24 | 9.46 / 103.13 |
| Panda / neutral | 8.68 / 85.82 | 8.05 / 82.55 | 8.00 / 83.42 | 8.20 / 82.87 | 8.13 / 82.01 |
| Talos / neutral | 51.13 / 340.87 | 36.75 / 321.12 | 36.67 / 322.36 | 36.86 / 322.91 | 36.78 / 323.24 |
<!-- bench:end cuda-f32-jacdot -->

<!-- bench:begin cuda-f32-jacdot-cached -->
| Model / pose | Body Jdot-L cached | Frame Jdot-L cached | COM Jdot cached |
|---|---:|---:|---:|
| Arm / neutral | 1.69 | 1.77 | 2.88 |
| A1 / neutral | 1.25 | 1.32 | 7.01 |
| G1 / neutral | 1.84 | 1.92 | 15.79 |
| Go2 / neutral | 1.25 | 1.33 | 6.97 |
| Go2 / standing | 1.26 | 1.33 | 6.97 |
| Go2 / crouched | 1.26 | 1.33 | 6.98 |
| Panda / neutral | 1.94 | 2.02 | 4.99 |
| Talos / neutral | 4.36 | 4.59 | 35.51 |
<!-- bench:end cuda-f32-jacdot-cached -->

### Speed-ups

Compute-only, in the same `P / S / C64 / C32` notation as the sections below.

<!-- bench:begin speedup-com -->
| Model / pose | COM P / S / C64 / C32 | COM state P / S / C64 / C32 | COM J P / S / C64 / C32 | COM Jdot P / S / C64 / C32 |
|---|---:|---:|---:|---:|
| Arm / neutral | 1.11x / 2.14x / 19.87x / 64.99x | 1.36x / 2.37x / 21.79x / 59.94x | 0.96x / 2.18x / 23.36x / 72.21x | 2.06x / 2.37x / 24.70x / 70.16x |
| A1 / neutral | 1.09x / 2.39x / 22.61x / 68.70x | 1.41x / 2.30x / 20.33x / 51.49x | 1.04x / 2.12x / 23.36x / 57.19x | 2.04x / 2.39x / 23.20x / 64.87x |
| G1 / neutral | 1.20x / 2.21x / 21.48x / 55.03x | 1.55x / 2.15x / 20.33x / 45.25x | 1.08x / 1.99x / 20.91x / 52.86x | 2.12x / 2.33x / 22.85x / 52.19x |
| Go2 / neutral | 1.10x / 2.40x / 22.86x / 69.64x | 1.40x / 2.26x / 20.49x / 51.86x | 1.03x / 2.20x / 23.98x / 58.75x | 1.97x / 2.48x / 24.30x / 67.85x |
| Go2 / standing | 1.07x / 2.33x / 22.31x / 67.89x | 1.41x / 2.19x / 20.27x / 51.25x | 1.01x / 2.15x / 23.67x / 58.04x | 1.97x / 2.40x / 23.87x / 66.61x |
| Go2 / crouched | 1.09x / 2.38x / 22.81x / 69.45x | 1.37x / 2.30x / 20.82x / 52.69x | 1.02x / 2.23x / 24.00x / 58.77x | 1.96x / 2.45x / 24.17x / 67.46x |
| Panda / neutral | 1.27x / 2.20x / 19.72x / 64.03x | 1.50x / 2.28x / 19.93x / 50.65x | 1.05x / 2.20x / 23.51x / 68.12x | 2.10x / 2.37x / 23.39x / 66.03x |
| Talos / neutral | 1.22x / 2.25x / 23.78x / 56.04x | 1.59x / 2.02x / 20.64x / 45.56x | 1.15x / 1.94x / 20.43x / 41.62x | 2.21x / 2.19x / 22.47x / 47.27x |
<!-- bench:end speedup-com -->

<!-- bench:begin speedup-jacdot -->
| Model / pose | Tree P / S / C64 / C32 | Body Jdot-L P / S / C64 / C32 | Body Jdot-W P / S / C64 / C32 | Frame Jdot-L P / S / C64 / C32 | Frame Jdot-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.19x / 2.20x / 19.54x / 53.05x | 1.32x / 2.27x / 24.57x / 81.85x | 1.16x / 2.11x / 24.18x / 73.57x | 1.33x / 2.27x / 24.22x / 80.94x | 1.19x / 2.12x / 24.09x / 73.82x |
| A1 / neutral | 1.09x / 2.39x / 20.63x / 50.38x | 1.49x / 2.08x / 22.49x / 55.95x | 1.43x / 2.04x / 22.49x / 54.25x | 1.93x / 2.09x / 22.31x / 56.18x | 1.86x / 2.05x / 22.51x / 54.79x |
| G1 / neutral | 1.26x / 2.08x / 20.24x / 42.08x | 1.70x / 1.84x / 21.56x / 49.74x | 1.65x / 1.81x / 21.32x / 47.56x | 2.31x / 1.84x / 21.51x / 49.90x | 2.26x / 1.80x / 21.45x / 48.05x |
| Go2 / neutral | 1.08x / 2.34x / 21.10x / 51.12x | 1.50x / 2.11x / 23.04x / 56.57x | 1.43x / 2.05x / 22.86x / 54.32x | 2.19x / 2.10x / 22.79x / 56.34x | 2.15x / 2.04x / 22.66x / 54.34x |
| Go2 / standing | 1.05x / 2.34x / 20.78x / 50.37x | 1.49x / 2.03x / 22.29x / 54.69x | 1.41x / 2.01x / 22.49x / 53.41x | 2.15x / 2.04x / 22.24x / 54.95x | 2.12x / 2.01x / 22.28x / 53.35x |
| Go2 / crouched | 1.08x / 2.34x / 20.84x / 50.56x | 1.43x / 2.14x / 23.36x / 57.32x | 1.37x / 2.06x / 23.02x / 54.69x | 2.11x / 2.11x / 22.94x / 56.66x | 2.12x / 2.05x / 22.72x / 54.36x |
| Panda / neutral | 1.20x / 2.27x / 19.42x / 49.37x | 1.42x / 2.20x / 23.74x / 69.78x | 1.23x / 2.11x / 23.91x / 64.34x | 1.69x / 2.25x / 23.92x / 69.76x | 1.54x / 2.12x / 23.96x / 64.19x |
| Talos / neutral | 1.29x / 1.95x / 20.78x / 41.69x | 1.81x / 1.75x / 21.41x / 47.28x | 1.75x / 1.73x / 21.31x / 45.63x | 2.30x / 1.80x / 21.75x / 48.07x | 2.27x / 1.73x / 21.44x / 45.96x |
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
| Arm / neutral | 21.07 / 70.98 | 60.55 / 116.46 | 22.61 / 129.69 |
| A1 / neutral | 32.66 / 115.15 | 92.80 / 192.72 | 33.96 / 282.04 |
| G1 / neutral | 61.46 / 212.88 | 172.58 / 360.92 | 76.14 / 849.61 |
| Go2 / neutral | 33.00 / 113.43 | 93.92 / 193.30 | 34.39 / 282.36 |
| Go2 / standing | 32.85 / 113.64 | 93.37 / 193.11 | 34.22 / 282.53 |
| Go2 / crouched | 32.84 / 113.36 | 93.34 / 192.96 | 34.21 / 282.06 |
| Panda / neutral | 24.41 / 87.50 | 71.39 / 148.69 | 31.26 / 187.84 |
| Talos / neutral | 116.14 / 381.24 | 327.88 / 659.69 | 190.67 / 2788.06 |
<!-- bench:end cuda-f64-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f64-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 8.49 / 181.56 | 0.87 / 68.98 | 9.41 / 206.08 |
| A1 / neutral | 13.81 / 283.09 | 14.75 / 698.16 | 28.57 / 907.66 |
| G1 / neutral | 24.85 / 509.01 | 30.30 / 1367.12 | 55.12 / 1739.12 |
| Go2 / neutral | 13.97 / 283.58 | 23.49 / 1016.13 | 37.48 / 1225.62 |
| Go2 / standing | 13.89 / 282.79 | 23.43 / 1014.57 | 37.52 / 1224.89 |
| Go2 / crouched | 13.90 / 282.91 | 23.42 / 1015.51 | 37.40 / 1225.02 |
| Panda / neutral | 10.25 / 218.15 | 10.13 / 465.53 | 20.48 / 627.65 |
| Talos / neutral | 45.82 / 926.15 | 46.92 / 2209.03 | 92.79 / 2891.86 |
<!-- bench:end cuda-f64-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f64-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 11.95 / 123.62 | 0.61 / 61.91 | 0.63 / 60.91 | 14.71 / 125.63 | 0.61 / 64.39 | 0.63 / 63.98 |
| A1 / neutral | 19.53 / 192.25 | 8.45 / 476.61 | 0.62 / 91.86 | 25.00 / 197.07 | 8.49 / 473.90 | 0.62 / 96.40 |
| G1 / neutral | 35.58 / 340.31 | 16.28 / 951.07 | 0.63 / 156.65 | 45.72 / 346.87 | 16.30 / 950.56 | 0.63 / 166.33 |
| Go2 / neutral | 19.73 / 191.42 | 12.37 / 700.26 | 0.63 / 90.86 | 25.22 / 195.71 | 12.36 / 700.78 | 0.63 / 96.37 |
| Go2 / standing | 19.64 / 190.74 | 12.29 / 698.32 | 0.63 / 90.69 | 25.14 / 196.29 | 12.29 / 699.06 | 0.63 / 96.50 |
| Go2 / crouched | 19.68 / 191.17 | 12.31 / 699.19 | 0.63 / 90.58 | 25.12 / 196.01 | 12.29 / 701.24 | 0.63 / 96.67 |
| Panda / neutral | 14.86 / 154.08 | 5.92 / 318.55 | 0.63 / 72.48 | 18.86 / 157.76 | 5.91 / 318.82 | 0.63 / 76.59 |
| Talos / neutral | 66.77 / 632.68 | 26.34 / 1562.01 | 0.63 / 275.45 | 86.31 / 634.30 | 26.35 / 1560.63 | 0.63 / 296.27 |
<!-- bench:end cuda-f64-motions -->

### Jacobians

<!-- bench:begin cuda-f64-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 2.47 / 116.16 | 11.03 / 113.42 | 11.54 / 114.68 | 11.30 / 114.28 | 11.81 / 114.71 |
| A1 / neutral | 4.82 / 183.08 | 5.86 / 168.03 | 6.09 / 167.81 | 6.09 / 169.05 | 6.31 / 168.35 |
| G1 / neutral | 8.43 / 330.45 | 10.83 / 303.67 | 11.29 / 304.86 | 11.11 / 303.79 | 11.54 / 304.84 |
| Go2 / neutral | 4.88 / 183.50 | 5.91 / 168.62 | 6.14 / 169.01 | 6.16 / 168.61 | 6.38 / 168.45 |
| Go2 / standing | 4.87 / 183.14 | 5.89 / 169.07 | 6.11 / 169.06 | 6.13 / 169.08 | 6.36 / 168.92 |
| Go2 / crouched | 4.86 / 183.10 | 5.89 / 168.74 | 6.12 / 168.73 | 6.13 / 169.18 | 6.37 / 168.63 |
| Panda / neutral | 3.53 / 142.25 | 12.48 / 137.33 | 13.09 / 138.57 | 12.75 / 138.02 | 13.35 / 138.68 |
| Talos / neutral | 15.35 / 606.83 | 19.55 / 558.68 | 20.35 / 557.45 | 19.80 / 559.54 | 20.58 / 558.19 |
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
| Arm / neutral | 5.46 / 32.91 | 40.32 / 73.99 | 8.48 / 74.44 |
| A1 / neutral | 12.10 / 54.75 | 67.93 / 121.15 | 13.73 / 148.21 |
| G1 / neutral | 28.14 / 105.88 | 131.04 / 227.44 | 33.23 / 430.38 |
| Go2 / neutral | 12.16 / 54.95 | 68.43 / 121.76 | 13.78 / 149.26 |
| Go2 / standing | 12.15 / 54.84 | 68.39 / 121.72 | 13.75 / 149.29 |
| Go2 / crouched | 12.13 / 54.96 | 68.37 / 121.69 | 13.74 / 149.42 |
| Panda / neutral | 8.91 / 42.51 | 52.01 / 92.83 | 12.15 / 100.76 |
| Talos / neutral | 55.19 / 199.13 | 247.92 / 426.41 | 84.18 / 1397.54 |
<!-- bench:end cuda-f32-dynamics -->

### Forward kinematics and frame poses

<!-- bench:begin cuda-f32-fk -->
| Model / pose | FK | Frame pose | FK + frames |
|---|---:|---:|---:|
| Arm / neutral | 2.54 / 93.57 | 0.53 / 36.04 | 3.07 / 106.83 |
| A1 / neutral | 4.50 / 143.62 | 6.08 / 348.63 | 11.55 / 456.68 |
| G1 / neutral | 9.52 / 254.56 | 11.48 / 687.78 | 21.29 / 875.78 |
| Go2 / neutral | 4.54 / 143.51 | 8.64 / 509.17 | 14.15 / 617.19 |
| Go2 / standing | 4.52 / 143.89 | 8.61 / 508.95 | 14.14 / 617.43 |
| Go2 / crouched | 4.53 / 143.48 | 8.61 / 509.25 | 14.15 / 617.70 |
| Panda / neutral | 3.19 / 118.85 | 4.35 / 241.48 | 8.16 / 332.59 |
| Talos / neutral | 18.04 / 468.36 | 18.72 / 1111.70 | 36.78 / 1456.54 |
<!-- bench:end cuda-f32-fk -->

### Body/frame velocities and accelerations

<!-- bench:begin cuda-f32-motions -->
| Model / pose | Body velocity | Frame velocity all | Frame velocity target | Body acceleration | Frame acceleration all | Frame acceleration target |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 3.67 / 72.06 | 0.49 / 32.74 | 0.50 / 31.81 | 5.77 / 73.31 | 0.49 / 34.56 | 0.50 / 34.01 |
| A1 / neutral | 7.94 / 107.29 | 2.96 / 242.12 | 0.50 / 46.17 | 10.81 / 109.45 | 2.90 / 244.14 | 0.50 / 49.58 |
| G1 / neutral | 15.94 / 180.32 | 7.69 / 473.44 | 0.50 / 78.71 | 23.19 / 186.90 | 7.68 / 472.44 | 0.50 / 86.45 |
| Go2 / neutral | 7.94 / 106.72 | 5.77 / 352.85 | 0.51 / 45.80 | 10.85 / 109.54 | 5.83 / 354.60 | 0.51 / 49.12 |
| Go2 / standing | 7.96 / 106.54 | 5.78 / 354.42 | 0.51 / 45.95 | 10.85 / 109.24 | 5.83 / 355.19 | 0.51 / 49.45 |
| Go2 / crouched | 7.96 / 107.59 | 5.77 / 352.06 | 0.51 / 45.83 | 10.84 / 109.90 | 5.82 / 354.21 | 0.51 / 49.13 |
| Panda / neutral | 5.81 / 88.36 | 1.95 / 164.89 | 0.52 / 37.05 | 7.96 / 91.01 | 1.95 / 164.72 | 0.51 / 38.71 |
| Talos / neutral | 29.83 / 324.76 | 12.34 / 781.34 | 0.51 / 140.62 | 43.86 / 332.00 | 12.41 / 781.30 | 0.51 / 153.78 |
<!-- bench:end cuda-f32-motions -->

### Jacobians

<!-- bench:begin cuda-f32-jacobians -->
| Model / pose | Tree | Body J-L | Body J-W | Frame J-L | Frame J-W |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.30 / 65.19 | 3.82 / 64.05 | 3.83 / 63.41 | 3.91 / 63.98 | 3.92 / 62.92 |
| A1 / neutral | 1.88 / 101.48 | 2.30 / 95.16 | 2.30 / 95.38 | 2.38 / 95.23 | 2.38 / 95.46 |
| G1 / neutral | 5.02 / 174.45 | 4.36 / 161.93 | 4.35 / 162.11 | 4.42 / 162.64 | 4.44 / 162.59 |
| Go2 / neutral | 1.90 / 100.79 | 2.32 / 95.00 | 2.33 / 95.21 | 2.41 / 95.23 | 2.42 / 95.14 |
| Go2 / standing | 1.90 / 101.33 | 2.32 / 95.06 | 2.32 / 95.16 | 2.40 / 95.22 | 2.41 / 95.39 |
| Go2 / crouched | 1.90 / 100.87 | 2.31 / 95.34 | 2.32 / 94.81 | 2.40 / 95.00 | 2.41 / 95.03 |
| Panda / neutral | 1.56 / 80.52 | 4.48 / 78.80 | 4.49 / 78.75 | 4.55 / 78.54 | 4.57 / 79.25 |
| Talos / neutral | 9.11 / 314.14 | 9.69 / 293.40 | 9.71 / 293.67 | 9.82 / 293.37 | 9.81 / 294.10 |
<!-- bench:end cuda-f32-jacobians -->

### What single precision buys on the GPU

How many times faster the float kernels are than the double kernels (same model,
same inputs; the range is over the eight model/pose rows):

<!-- bench:begin cuda-precision-gain -->
| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |
|---|---:|---:|
| RNEA | 2.10x - 3.86x | 1.91x - 2.16x |
| ABA | 1.32x - 1.50x | 1.55x - 1.60x |
| CRBA | 2.27x - 2.67x | 1.74x - 1.99x |
| Forward kinematics | 2.54x - 3.34x | 1.84x - 2.00x |
| Frame poses | 1.64x - 2.72x | 1.91x - 2.00x |
| Body velocity | 2.23x - 3.26x | 1.72x - 1.95x |
| Body acceleration | 1.97x - 2.55x | 1.71x - 1.91x |
| Target frame velocity | 1.21x - 1.26x | 1.91x - 1.99x |
| Jacobian tree | 1.68x - 2.57x | 1.77x - 1.93x |
| Body Jacobian, local (with FK) | 2.02x - 2.89x | 1.74x - 1.90x |
| Frame Jacobian, local (with FK) | 2.02x - 2.89x | 1.76x - 1.91x |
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
| Arm / neutral | 1.90x / 2.28x / 17.82x / 68.78x | 1.62x / 1.82x / 15.62x / 23.46x | 1.12x / 1.69x / 14.05x / 37.45x |
| A1 / neutral | 1.99x / 2.23x / 19.11x / 51.57x | 1.59x / 1.78x / 16.87x / 23.05x | 1.00x / 1.55x / 15.92x / 39.38x |
| G1 / neutral | 2.06x / 2.17x / 19.21x / 41.97x | 1.71x / 1.78x / 17.66x / 23.26x | 1.20x / 1.14x / 13.77x / 31.55x |
| Go2 / neutral | 1.92x / 2.20x / 19.11x / 51.85x | 1.61x / 1.75x / 16.41x / 22.53x | 0.99x / 1.57x / 15.76x / 39.34x |
| Go2 / standing | 1.99x / 2.21x / 18.87x / 51.02x | 1.61x / 1.77x / 16.59x / 22.65x | 0.97x / 1.56x / 15.78x / 39.26x |
| Go2 / crouched | 1.96x / 2.25x / 19.24x / 52.08x | 1.60x / 1.78x / 16.38x / 22.36x | 0.98x / 1.58x / 16.00x / 39.83x |
| Panda / neutral | 1.94x / 2.31x / 19.43x / 53.24x | 1.73x / 1.78x / 16.19x / 22.22x | 1.16x / 1.67x / 13.59x / 34.97x |
| Talos / neutral | 2.24x / 1.92x / 18.29x / 38.49x | 1.74x / 1.74x / 17.74x / 23.46x | 1.22x / 0.80x / 12.31x / 27.88x |
<!-- bench:end speedup-dynamics -->

### Derivatives speed-ups

Same columns and conventions as the dynamics table above (`P` = Pinocchio time /
Articulus CPU time, `S` = scalar CPU / SIMD, `C64` / `C32` = scalar CPU / CUDA in double /
float; above `1.00x` means the first is faster). `P` is the reciprocal of the ratio
shown in the "Analytical derivatives" section.

<!-- bench:begin speedup-derivatives -->
| Model / pose | RNEA-deriv P / S / C64 / C32 | Minv P / S / C64 / C32 | ABA-deriv P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.27x / 2.31x / 9.27x / 19.78x | 0.86x / 1.69x / 11.86x / 18.51x | 1.07x / 2.14x / 11.43x / 19.23x |
| A1 / neutral | 1.28x / 2.18x / 10.64x / 22.30x | 0.82x / 1.62x / 13.43x / 18.68x | 1.02x / 1.95x / 12.74x / 21.03x |
| G1 / neutral | 1.31x / 1.74x / 9.12x / 18.19x | 0.82x / 1.50x / 13.04x / 18.44x | 1.09x / 1.82x / 10.68x / 18.36x |
| Go2 / neutral | 1.28x / 2.18x / 10.46x / 21.89x | 0.83x / 1.59x / 13.05x / 18.19x | 1.01x / 2.00x / 12.71x / 20.99x |
| Go2 / standing | 1.28x / 2.14x / 10.48x / 21.91x | 0.82x / 1.58x / 13.17x / 18.33x | 1.01x / 1.95x / 12.60x / 20.76x |
| Go2 / crouched | 1.27x / 2.16x / 10.51x / 21.95x | 0.82x / 1.62x / 13.13x / 18.26x | 1.00x / 2.01x / 12.76x / 21.01x |
| Panda / neutral | 1.28x / 2.26x / 8.86x / 19.29x | 0.86x / 1.67x / 11.10x / 17.61x | 1.07x / 2.10x / 10.46x / 18.28x |
| Talos / neutral | 1.30x / 1.44x / 8.55x / 18.37x | 0.74x / 1.45x / 12.43x / 19.01x | 1.11x / 1.64x / 8.03x / 15.60x |
<!-- bench:end speedup-derivatives -->

### Kinematics speed-ups: pose propagation

<!-- bench:begin speedup-pose -->
| Model / pose | FK P / S / C64 / C32 | Frame pose P / S / C64 / C32 | FK + frames P / S / C64 / C32 |
|---|---:|---:|---:|
| Arm / neutral | 1.28x / 1.55x / 13.94x / 46.59x | 1.02x / 3.44x / 14.62x / 24.00x | 1.28x / 1.60x / 13.77x / 42.20x |
| A1 / neutral | 1.23x / 2.01x / 18.76x / 57.57x | 0.75x / 2.70x / 20.13x / 48.83x | 0.99x / 2.22x / 19.31x / 47.77x |
| G1 / neutral | 1.33x / 1.83x / 18.19x / 47.49x | 0.84x / 2.30x / 19.51x / 51.48x | 1.09x / 1.98x / 18.85x / 48.79x |
| Go2 / neutral | 1.25x / 2.10x / 18.90x / 58.17x | 0.79x / 2.56x / 19.04x / 51.76x | 0.97x / 2.22x / 18.84x / 49.90x |
| Go2 / standing | 1.26x / 1.95x / 17.85x / 54.86x | 0.80x / 2.52x / 18.91x / 51.47x | 0.96x / 2.16x / 18.37x / 48.75x |
| Go2 / crouched | 1.20x / 2.07x / 19.10x / 58.61x | 0.78x / 2.45x / 19.17x / 52.14x | 0.93x / 2.20x / 19.12x / 50.54x |
| Panda / neutral | 1.33x / 1.77x / 15.53x / 49.90x | 0.83x / 3.26x / 18.95x / 44.12x | 1.06x / 2.21x / 16.98x / 42.61x |
| Talos / neutral | 1.46x / 1.82x / 18.93x / 48.07x | 0.89x / 2.09x / 19.88x / 49.83x | 1.20x / 1.88x / 19.52x / 49.24x |
<!-- bench:end speedup-pose -->

### Kinematics speed-ups: motion propagation

<!-- bench:begin speedup-motions -->
| Model / pose | Body velocity P / S / C64 / C32 | Frame velocity all S / C64 / C32 | Frame velocity target P / S / C64 / C32 | Body acceleration P / S / C64 / C32 | Frame acceleration all S / C64 / C32 | Frame acceleration target P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|---:|
| Arm / neutral | 1.32x / 1.78x / 16.35x / 53.24x | 4.91x / 18.92x / 23.55x | 0.89x / 5.18x / 19.33x / 24.36x | 1.50x / 2.09x / 19.77x / 50.40x | 4.95x / 18.74x / 23.33x | 0.89x / 5.20x / 19.49x / 24.56x |
| A1 / neutral | 1.17x / 2.00x / 19.00x / 46.75x | 2.18x / 22.39x / 63.91x | 0.92x / 5.00x / 19.02x / 23.58x | 1.42x / 2.13x / 19.99x / 46.22x | 2.23x / 22.00x / 64.40x | 0.93x / 4.90x / 18.87x / 23.40x |
| G1 / neutral | 1.34x / 1.86x / 18.53x / 41.37x | 1.94x / 22.47x / 47.58x | 0.93x / 5.03x / 18.29x / 23.04x | 1.59x / 2.04x / 19.90x / 39.24x | 1.97x / 22.54x / 47.85x | 0.82x / 5.67x / 20.78x / 26.18x |
| Go2 / neutral | 1.15x / 2.09x / 19.01x / 47.25x | 1.99x / 22.61x / 48.48x | 0.90x / 5.06x / 18.78x / 23.20x | 1.39x / 2.25x / 20.30x / 47.18x | 2.04x / 22.85x / 48.45x | 0.90x / 4.98x / 18.75x / 23.16x |
| Go2 / standing | 1.13x / 1.99x / 18.65x / 46.03x | 1.97x / 22.69x / 48.24x | 0.93x / 4.92x / 18.19x / 22.47x | 1.45x / 2.10x / 19.45x / 45.06x | 2.03x / 22.89x / 48.25x | 0.92x / 5.07x / 18.33x / 22.65x |
| Go2 / crouched | 1.11x / 2.06x / 19.35x / 47.84x | 1.99x / 22.88x / 48.82x | 0.89x / 5.22x / 19.05x / 23.53x | 1.36x / 2.23x / 20.35x / 47.16x | 2.04x / 22.80x / 48.14x | 0.92x / 4.91x / 18.30x / 22.61x |
| Panda / neutral | 1.28x / 1.88x / 16.90x / 43.23x | 2.32x / 20.66x / 62.73x | 0.94x / 4.93x / 17.94x / 21.73x | 1.50x / 2.15x / 19.23x / 45.55x | 2.35x / 20.52x / 62.20x | 0.94x / 4.99x / 18.05x / 22.29x |
| Talos / neutral | 1.39x / 1.76x / 18.76x / 41.98x | 1.88x / 21.95x / 46.86x | 0.93x / 4.83x / 18.24x / 22.53x | 1.66x / 1.86x / 19.20x / 37.79x | 1.90x / 21.92x / 46.54x | 0.93x / 4.82x / 18.14x / 22.41x |
<!-- bench:end speedup-motions -->

### Kinematics speed-ups: Jacobians

<!-- bench:begin speedup-jacobians -->
| Model / pose | Tree P / S / C64 / C32 | Body J-L P / S / C64 / C32 | Body J-W P / S / C64 / C32 | Frame J-L P / S / C64 / C32 | Frame J-W P / S / C64 / C32 |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 1.10x / 4.65x / 23.74x / 45.10x | 0.78x / 2.21x / 25.71x / 74.22x | 0.87x / 2.36x / 27.17x / 81.87x | 0.75x / 2.23x / 25.66x / 74.17x | 0.84x / 2.36x / 27.06x / 81.53x |
| A1 / neutral | 1.12x / 4.62x / 20.27x / 51.96x | 0.77x / 1.98x / 26.86x / 68.44x | 0.85x / 2.07x / 27.76x / 73.51x | 0.73x / 2.01x / 27.01x / 69.12x | 0.82x / 2.11x / 27.97x / 74.16x |
| G1 / neutral | 1.25x / 3.71x / 19.95x / 33.50x | 0.75x / 1.91x / 25.46x / 63.25x | 0.87x / 2.01x / 26.58x / 68.99x | 0.72x / 1.92x / 25.45x / 63.97x | 0.84x / 2.02x / 26.60x / 69.13x |
| Go2 / neutral | 1.07x / 4.54x / 20.49x / 52.63x | 0.80x / 1.91x / 25.44x / 64.81x | 0.87x / 2.01x / 26.44x / 69.68x | 0.74x / 1.97x / 25.87x / 66.12x | 0.81x / 2.07x / 27.06x / 71.34x |
| Go2 / standing | 1.14x / 4.39x / 19.78x / 50.71x | 0.80x / 1.85x / 24.89x / 63.20x | 0.86x / 1.95x / 26.14x / 68.85x | 0.75x / 1.89x / 25.29x / 64.58x | 0.82x / 1.97x / 25.89x / 68.33x |
| Go2 / crouched | 1.09x / 4.46x / 20.20x / 51.68x | 0.79x / 1.91x / 25.40x / 64.77x | 0.87x / 2.02x / 26.58x / 70.11x | 0.76x / 1.94x / 25.63x / 65.47x | 0.84x / 2.04x / 26.52x / 70.09x |
| Panda / neutral | 1.11x / 4.31x / 20.06x / 45.38x | 0.73x / 2.19x / 26.87x / 74.85x | 0.88x / 2.37x / 28.74x / 83.78x | 0.72x / 2.20x / 26.72x / 74.87x | 0.89x / 2.35x / 28.30x / 82.67x |
| Talos / neutral | 1.25x / 2.58x / 20.79x / 35.02x | 0.78x / 1.75x / 25.37x / 51.18x | 0.92x / 1.92x / 26.87x / 56.32x | 0.77x / 1.77x / 25.50x / 51.41x | 0.91x / 1.91x / 26.77x / 56.17x |
<!-- bench:end speedup-jacobians -->

### Speed-up ranges across models

The minimum and maximum of each speed-up over the eight model/pose rows above (same
convention as the tables: `P` above 1 means Articulus is faster than Pinocchio; the
Jacobian rows are the from-`q` rows that include the support-path FK).

<!-- bench:begin speedup-ranges -->
| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |
|---|---:|---:|---:|---:|
| RNEA | 1.90x - 2.24x | 1.92x - 2.31x | 17.82x - 19.43x | 38.49x - 68.78x |
| ABA | 1.59x - 1.74x | 1.74x - 1.82x | 15.62x - 17.74x | 22.22x - 23.46x |
| CRBA | 0.97x - 1.22x | 0.80x - 1.69x | 12.31x - 16.00x | 27.88x - 39.83x |
| Forward kinematics | 1.20x - 1.46x | 1.55x - 2.10x | 13.94x - 19.10x | 46.59x - 58.61x |
| Frame poses | 0.75x - 1.02x | 2.09x - 3.44x | 14.62x - 20.13x | 24.00x - 52.14x |
| FK + frames | 0.93x - 1.28x | 1.60x - 2.22x | 13.77x - 19.52x | 42.20x - 50.54x |
| Body velocity | 1.11x - 1.39x | 1.76x - 2.09x | 16.35x - 19.35x | 41.37x - 53.24x |
| Target frame velocity | 0.89x - 0.94x | 4.83x - 5.22x | 17.94x - 19.33x | 21.73x - 24.36x |
| Body acceleration | 1.36x - 1.66x | 1.86x - 2.25x | 19.20x - 20.35x | 37.79x - 50.40x |
| Target frame acceleration | 0.82x - 0.94x | 4.82x - 5.67x | 18.05x - 20.78x | 22.29x - 26.18x |
| Jacobian tree (cached) | 1.07x - 1.25x | 2.58x - 4.65x | 19.78x - 23.74x | 33.50x - 52.63x |
| Body Jacobian, local (with FK) | 0.73x - 0.80x | 1.75x - 2.21x | 24.89x - 26.87x | 51.18x - 74.85x |
| Body Jacobian, world (with FK) | 0.85x - 0.92x | 1.92x - 2.37x | 26.14x - 28.74x | 56.32x - 83.78x |
| Frame Jacobian, local (with FK) | 0.72x - 0.77x | 1.77x - 2.23x | 25.29x - 27.01x | 51.41x - 74.87x |
| Frame Jacobian, world (with FK) | 0.81x - 0.91x | 1.91x - 2.36x | 25.89x - 28.30x | 56.17x - 82.67x |
| RNEA derivatives | 1.27x - 1.31x | 1.44x - 2.31x | 8.55x - 10.64x | 18.19x - 22.30x |
| Mass-matrix inverse | 0.74x - 0.86x | 1.45x - 1.69x | 11.10x - 13.43x | 17.61x - 19.01x |
| ABA derivatives | 1.00x - 1.11x | 1.64x - 2.14x | 8.03x - 12.76x | 15.60x - 21.03x |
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
- **Threads.** Only the single-threaded case was measured; threaded scaling with
  batch size was not.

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
  1.9-2.3x for RNEA, 1.7-1.8x for ABA, 1.5-2.1x for forward kinematics and
  2.1-3.4x for frame poses, and by 1.8-2.4x for target Jacobians when both
  include the support-path FK. CRBA is the exception: 0.80-1.69x, because the
  scalar CPU CRBA uses hand-vectorized 6x6 kernels that are hard to beat on the
  deepest tree (see the CRBA section). Well under the four lanes
  of a double pack is expected, because these kernels are memory-heavy. Two
  rows exceed the lane count: the cached Jacobian tree (2.6-4.7x) and the
  roughly 10 ns target-frame velocity and acceleration queries (4.6-4.9x).
  They do so little work per robot that the scalar call is dominated by fixed
  per-call cost, so those ratios are not a throughput statement.
- The CPU loop is close to the scalar baseline per robot. This confirms that
  the scalar algorithm itself is not paying a large batch-management cost.
- CUDA compute-only timing for dynamics is 12.3-19.2x lower per robot than one
  scalar CPU robot in double precision (RNEA 17.8-19.2x, ABA 16.1-17.5x, CRBA
  12.3-16.0x) and 22-63x lower in single precision (RNEA 38.5-62.5x, ABA
  22.1-23.1x, CRBA 27.6-40.1x), at 4096 robots (this snapshot's CUDA batch size
  - see "What was measured" above). Across all measured operations (dynamics,
  kinematics, and Jacobians) the range widens to 12.3-27.7x in double
  precision and 20.9-81.4x in single precision. The gain from single precision
  over double on the same CUDA kernel is far from uniform (see "What single
  precision buys on the GPU" above): 2.5-3.3x for forward kinematics, 2.1-3.5x
  for RNEA, 2.3-2.7x for CRBA, 1.3-1.4x for ABA, and only 1.2-1.3x for the
  target-frame queries.
- The end-to-end values show the expected transfer floor: for small algorithms,
  moving the state and outputs can dominate the actual device computation.
  Frame-only and frame-Jacobian end-to-end timings are especially sensitive to
  transfer volume. Applications should keep data resident on the device when
  chaining several CUDA algorithms.
- Articulus is faster than the scalar Pinocchio reference across every
  dynamics algorithm (RNEA 1.92-2.25x, ABA 1.55-1.80x, CRBA 0.99-1.25x) and
  for the kinematics operations that do real per-body work: forward
  kinematics (1.18-1.48x), body velocity (1.12-1.43x), and body acceleration
  (1.38-1.71x) are all ahead. CRBA is the closest of the three dynamics
  algorithms: the scalar CPU version is level with Pinocchio on A1 and Go2
  (0.99x) and ahead on the other models; see the CRBA section for the
  reference-convention correction behind these numbers, and
  [docs/crba_performance_investigation.md](crba_performance_investigation.md)
  for what changed. Target-frame velocity/acceleration queries (0.94-0.98x)
  and target Jacobians computed from q (0.72-0.93x) remain slightly behind
  Pinocchio - these are the smallest, most fixed-cost-dominated operations
  in the suite. Frame poses are mixed (0.74-1.13x); frame-pose cells are
  small in absolute magnitude and among the noisier comparisons in this
  report (see the variability summary above), so treat that range as
  approximate rather than a settled result. The topology caveat above
  matters for all of these comparisons, and a fair optimization comparison should
  also run both implementations with the same fixed-joint policy and, ideally, with a
  controlled frequency governor. Pinocchio has no batched rows: it is a single-robot
  scalar reference (Eigen may still vectorize inside one robot, which is not the
  same thing as packing robots across lanes).
- The analytical derivatives (`P` in the derivatives speed-up table and the ranges
  above) are ahead of Pinocchio for RNEA derivatives (1.27-1.31x) and for the fused ABA
  derivatives (1.00-1.11x: level on the small quadrupeds, 9-11% faster on G1 and
  Talos), and behind for the standalone mass-matrix inverse (0.74-0.86x, i.e. 1.16-1.35x
  slower); see the "Analytical derivatives" section, where the same data is shown as
  Articulus / Pinocchio time. The SIMD batch backend is 1.4-2.3x faster per robot than
  the scalar CPU (Talos, the deepest tree, at the low end; the scratch per packed robot
  is several hundred KB) and, with the SIMD Minv, ahead of Pinocchio's `computeMinverse`
  on every model. CUDA is 8-13x (double) and 16-22x (float) faster than the scalar CPU
  at 4096 robots.
- The SIMD run in this report is intentionally single-threaded at 32 robots
  (the operating point the "SIMD batch-size scaling (single core)" section above
  studies); moving between 16 and 32 changes the per-robot cost only modestly (see
  that section). A threaded-SIMD study should still vary robot count,
  packed width, and worker count; it should report both throughput and the cost of
  scheduling/thread startup.

## Running the benchmark executables directly

The optional benchmarks support a synthetic 7-DoF arm plus the A1, G1, Go2,
Panda, and Talos URDFs through `--model arm|a1|g1|go2|panda|talos|all`
(`chain` remains accepted as an alias). RNEA and ABA are separate host
executables. Pinocchio, when enabled with
`-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON`, contributes only single-robot
scalar CPU reference rows for every selected model; it is not linked into the
CUDA benchmark. All URDF assets use a valid neutral configuration; Go2 also
has valid `standing` and `crouched` poses. Select one with `--pose` or run all
available poses with `--pose all`. Use `--merge-fixed on` for the standard
comparison against Pinocchio: both loaders collapse fixed joints into the
articulated model while retaining fixed-link frames. Use `--merge-fixed off`
only to study the unmerged Articulus topology. For floating-root benchmarks,
add `--free-floating-base on`; the host Pinocchio row then uses a free-flyer
too.

The multi-step simulation benchmark (`articulus_simulation_benchmark`, built
when Pinocchio comparison benchmarks are enabled) runs three fixed/floating-
base control scenarios and reports a CPU scalar, CPU-loop, SIMD, and
Pinocchio row per scenario, the same backend set as RNEA/ABA/CRBA/kinematics;
`articulus_cuda_benchmark` adds the matching CUDA-f64/CUDA-f32 rows (no
Pinocchio dependency, like its other rows). See "Multi-step simulation" above
for the scenario descriptions, including the floating-base contact-balance
solve's modeling limits. Host benchmark executables accept
`--precision float|double` and `--threads N` (`0` means automatic worker
selection); CUDA accepts the same precision choices plus
`--threads-per-block N` for explicit launch geometry.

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

## Reproducing the reported comparison

Build the benchmarks (`-DARTICULUS_BUILD_BENCHMARKS=ON`, plus
`-DARTICULUS_BUILD_CUDA=ON` and `-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` for the
CUDA and Pinocchio rows), then:

```sh
scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results --reps 7
scripts/benchmarks/make_tables.py --results bench-results --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

`run_benchmarks.sh` writes `bench-results/rep<K>/{rnea,aba,crba,derivatives,kin,com,cuda}.txt`, plus
`simulation.txt` (the multi-step simulation benchmark, run afterwards on its own -
see "What was measured" above) and a `meta.txt` with the git revision, CPU, GPU,
compiler, the exact arguments and the load average before each repetition. It pins
each of the seven concurrent processes with `taskset` (choose the cores with
`--cores 'A B C D E F G'`, one per process) and refuses nothing about the machine's
state, so check `meta.txt`: an idle machine, a fixed frequency governor and stable
GPU clocks matter far more than the number of repetitions.
`make_tables.py` rewrites only the blocks between `<!-- bench:begin ID -->` and
`<!-- bench:end ID -->` in this document, so the prose is never touched, and it
refuses to run on fewer than five repetitions (`--min-reps` overrides that).

The simulation-only benchmark can be repeated independently when CUDA is not
available:

```sh
for rep in $(seq 1 7); do
  mkdir -p bench-results/rep$rep
  ./build-simulation/articulus_simulation_benchmark --model all --pose all \
    --merge-fixed on --simulation-scenario all --steps 100 --warmup 10 --iterations 100 \
    > bench-results/rep$rep/simulation.txt
done
scripts/benchmarks/make_tables.py --results bench-results \
  --doc docs/benchmarks.md --simulation-only \
  --csv docs/benchmarks_simulation_data.csv
```

The batch-size table is produced separately, single-threaded and pinned to one core:

```sh
scripts/benchmarks/batch_sweep.py --build-dir build --core 2 --reps 5 --csv sweep.csv
```

To measure the cost and behavior of retaining the original URDF body graph, run the
executables directly with `--merge-fixed off`; those results should be labeled as an
unmerged Articulus topology study rather than as the primary Pinocchio match.
