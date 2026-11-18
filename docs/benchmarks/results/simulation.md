---
hide:
  - toc
---

# Multi-step simulation

This family reports the average cost per simulation step of a 100-step rollout: each step
runs a control law that produces $\tau$ (RNEA-based, scenario-dependent, see below),
forward dynamics with ABA, updates velocity with $v_{\mathrm{next}}=v+dt\,a$, and
integrates the configuration with $v_{\mathrm{next}}$, at `dt=0.001 s`. The initial state
is reset before each timed rollout; reset time is excluded. The rollout stands in for the
compute mode in the tables. CUDA has no raw-pointer RNEA entry point the way the
scalar/SIMD backends do, so its zero-velocity gravity-compensation call zeroes the batch's
resident `v`/`a` for that one call and restores the real `v` before ABA; two small
elementwise kernels (`benchmarks/cuda/simulation.cu`) apply the semi-implicit Euler
velocity update and, for `fixed-pid-sine`, the PID correction directly on the device.

The three scenarios are:

- `fixed-gravity-comp`: zero-velocity RNEA gravity compensation followed by ABA;
- `fixed-pid-sine`: a 0.5 Hz, 0.01 rad joint-space sinusoid with conservative PID
  correction ($K_p=5$, $K_d=1$, clamped to $\pm2$) and gravity feedforward. The amplitude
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
| SE-Euler-fixed-gravity-comp | 2,360 | 3,765 | 1,119 | 238 | 167 | 128 | **81.6** |
| SE-Euler-fixed-pid-sine | 2,439 | 3,959 | 1,163 | 290 | 210 | 131 | **82.3** |
| SE-Euler-floating-gravity-comp | 3,293 | 4,659 | 1,599 | 294 | 216 | 154 | **95.6** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 4,518 | 7,718 | 2,137 | 370 | 290 | 240 | **160** |
| SE-Euler-fixed-pid-sine | 4,596 | 8,059 | 2,204 | 483 | 390 | 245 | **160** |
| SE-Euler-floating-gravity-comp | 5,459 | 8,598 | 2,774 | 465 | 357 | 263 | **175** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,391 | 3,721 | 1,121 | 237 | 168 | 128 | **81.8** |
| SE-Euler-fixed-pid-sine | 2,446 | 3,922 | 1,160 | 281 | 211 | 131 | **82.3** |
| SE-Euler-floating-gravity-comp | 3,320 | 4,626 | 1,590 | 297 | 214 | 154 | **95.8** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,382 | 3,742 | 1,119 | 237 | 166 | 128 | **81.7** |
| SE-Euler-fixed-pid-sine | 2,407 | 3,963 | 1,165 | 282 | 209 | 131 | **82.4** |
| SE-Euler-floating-gravity-comp | 3,283 | 4,655 | 1,591 | 297 | 214 | 154 | **95.8** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,402 | 3,758 | 1,119 | 237 | 167 | 128 | **81.8** |
| SE-Euler-fixed-pid-sine | 2,418 | 3,979 | 1,160 | 281 | 210 | 131 | **82.3** |
| SE-Euler-floating-gravity-comp | 3,318 | 4,671 | 1,591 | 298 | 216 | 154 | **95.8** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 1,795 | 2,951 | 835 | 209 | 136 | 97.9 | **62.3** |
| SE-Euler-fixed-pid-sine | 1,873 | 3,108 | 872 | 232 | 166 | 100 | **63.0** |
| SE-Euler-floating-gravity-comp | 2,742 | 3,551 | 1,268 | 262 | 181 | 122 | **74.0** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 8,374 | 15,062 | 4,169 | 653 | 550 | 447 | **300** |
| SE-Euler-fixed-pid-sine | 8,727 | 15,703 | 4,342 | 854 | 739 | 456 | **301** |
| SE-Euler-floating-gravity-comp | 9,384 | 16,201 | 5,211 | 835 | 675 | 481 | **325** |

</details>
<!-- bench:end family-simulation -->

<!-- bench:begin family-simulation-end-to-end -->
End-to-end time (inputs copied in or uploaded, outputs downloaded) / compute time: median over the robots (min-max).

| Algorithm | CUDA f64 | CUDA f32 |
|---|---:|---:|
| SE-Euler-fixed-gravity-comp | 1.00x (1.00-1.01) | 1.00x (1.00-1.00) |
| SE-Euler-fixed-pid-sine | 1.00x (1.00-1.00) | 1.00x (1.00-1.00) |
| SE-Euler-floating-gravity-comp | 1.01x (1.00-1.01) | 1.00x (1.00-1.01) |
<!-- bench:end family-simulation-end-to-end -->
