---
hide:
  - toc
---

# Multi-step simulation

This family reports the average cost per simulation step of a 100-step rollout: each step
runs a control law that produces $\boldsymbol{\tau}$ (RNEA-based, scenario-dependent, see below),
forward dynamics with ABA, updates velocity with $\boldsymbol{v}_{\mathrm{next}}=\boldsymbol{v}+dt\,\boldsymbol{a}$, and
integrates the configuration with $\boldsymbol{v}_{\mathrm{next}}$, at `dt=0.001 s`. The initial state
is reset before each timed rollout; reset time is excluded. The rollout stands in for the
compute mode in the tables. CUDA has no raw-pointer RNEA entry point the way the
scalar/SIMD backends do, so its zero-velocity gravity-compensation call zeroes the batch's
resident `v`/`a` for that one call and restores the real `v` before ABA; two small
elementwise kernels (`benchmarks/cuda/simulation.cu`) apply the semi-implicit Euler
velocity update and, for `fixed-pid-sine`, the PID correction directly on the device.

The three scenarios are:

- `fixed-gravity-comp`: zero-velocity RNEA gravity compensation followed by ABA;
- `fixed-pid-sine`: a 0.5 Hz, 0.01 rad joint-space sinusoid with conservative PID
  correction ($\boldsymbol{K}_p=5$, $\boldsymbol{K}_d=1$, clamped to $\pm2$) and gravity feedforward. The amplitude
  is deliberately tiny: it keeps every backend inside a checksum-matching regime. The same
  uniform gains are applied to every model regardless of size; for G1 this sits close
  enough to a marginally-damped regime that independent implementations' rounding
  differences, amplified by the closed-loop feedback, can grow with rollout length (the
  checksum magnitude itself stays bounded, this is not runaway instability);
- `floating-gravity-comp`: a *static* contact-force balance, solved once at the rollout's
  initial configuration and held fixed in the contact frame for the whole rollout
  (open-loop: this is not a closed-loop contact simulator). A1 and Go2 use all four foot
  frames; G1 and Talos use both ankle/leg frames; Panda uses `panda_link7`. Force-only
  (3-DoF) contacts are tried first and a full 6-DoF wrench is used when they cannot balance
  the wrench or when the resulting linear system is singular. Every Articulus row solves
  this the same dependency-free way (`benchmarks/support/contact.hpp`, a minimum-norm 6x6
  solve using only Articulus's own `rnea`); the Pinocchio row solves its own copy with
  Eigen's `completeOrthogonalDecomposition()`, so that the redundant two-contact systems of
  Talos and G1 land on the same (minimum-norm) solution on both sides.

**Checksums.** A rollout's checksum is the sum, across every degree of freedom of robot 0,
of the final acceleration + velocity + tau, so it reflects whether the whole chain of
accumulated operations landed in the same place. `make_tables.py` checks every backend's
rollout checksum (relative tolerance `1e-4`, `5e-2` in single precision) before writing the
tables.

<!-- bench:begin family-simulation -->
ns per robot per step, compute only; CPU and Pinocchio run one robot, the batched backends 4096 robots. Fastest in bold; - = not available.

<details markdown="1" open><summary>A1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,359 | 3,762 | 1,108 | 244 | 161 | 128 | **81.5** |
| SE-Euler-fixed-pid-sine | 2,400 | 3,919 | 1,170 | 288 | 207 | 131 | **82.1** |
| SE-Euler-floating-gravity-comp | 3,258 | 4,651 | 1,595 | 299 | 213 | 153 | **95.8** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 4,333 | 7,698 | 2,134 | 365 | 292 | 240 | **160** |
| SE-Euler-fixed-pid-sine | 4,441 | 8,057 | 2,202 | 473 | 395 | 244 | **160** |
| SE-Euler-floating-gravity-comp | 5,365 | 8,651 | 2,768 | 456 | 364 | 263 | **175** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,367 | 3,717 | 1,122 | 241 | 161 | 128 | **81.4** |
| SE-Euler-fixed-pid-sine | 2,356 | 3,932 | 1,163 | 285 | 207 | 131 | **81.9** |
| SE-Euler-floating-gravity-comp | 3,283 | 4,593 | 1,612 | 294 | 215 | 153 | **95.7** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,340 | 3,744 | 1,122 | 246 | 161 | 128 | **81.3** |
| SE-Euler-fixed-pid-sine | 2,361 | 3,945 | 1,165 | 289 | 208 | 131 | **81.9** |
| SE-Euler-floating-gravity-comp | 3,252 | 4,636 | 1,605 | 295 | 215 | 153 | **95.8** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,359 | 3,749 | 1,127 | 253 | 162 | 128 | **81.3** |
| SE-Euler-fixed-pid-sine | 2,373 | 3,951 | 1,164 | 288 | 207 | 131 | **81.9** |
| SE-Euler-floating-gravity-comp | 3,267 | 4,651 | 1,608 | 295 | 216 | 153 | **95.7** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 1,796 | 2,972 | 846 | 213 | 130 | 97.6 | **62.6** |
| SE-Euler-fixed-pid-sine | 1,819 | 3,095 | 871 | 242 | 164 | 99.8 | **63.2** |
| SE-Euler-floating-gravity-comp | 2,683 | 3,529 | 1,263 | 262 | 175 | 122 | **74.2** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 8,163 | 14,973 | 4,145 | 653 | 559 | 446 | **300** |
| SE-Euler-fixed-pid-sine | 8,312 | 15,666 | 4,323 | 854 | 769 | 455 | **300** |
| SE-Euler-floating-gravity-comp | 9,244 | 16,105 | 5,188 | 836 | 682 | 480 | **324** |

</details>
<!-- bench:end family-simulation -->

<!-- bench:begin family-simulation-end-to-end -->
CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median over the robots (min-max). The host backends are compute only.

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| SE-Euler-fixed-gravity-comp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) |
| SE-Euler-fixed-pid-sine | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) |
| SE-Euler-floating-gravity-comp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) |
<!-- bench:end family-simulation-end-to-end -->
