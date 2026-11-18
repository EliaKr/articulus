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
| SE-Euler-fixed-gravity-comp | 2,384 | 3,741 | 1,122 | 224 | 161 | 128 | **83.9** |
| SE-Euler-fixed-pid-sine | 2,477 | 3,921 | 1,141 | 239 | 176 | 132 | **84.2** |
| SE-Euler-floating-gravity-comp | 3,308 | 4,638 | 1,543 | 273 | 210 | 152 | **96.4** |

</details>

<details markdown="1"><summary>G1 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 4,501 | 7,669 | 2,169 | 360 | 293 | 237 | **161** |
| SE-Euler-fixed-pid-sine | 4,572 | 8,030 | 2,208 | 392 | 322 | 243 | **161** |
| SE-Euler-floating-gravity-comp | 5,465 | 8,582 | 2,671 | 442 | 370 | 261 | **175** |

</details>

<details markdown="1"><summary>Go2 / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,381 | 3,720 | 1,121 | 225 | 162 | 129 | **83.8** |
| SE-Euler-fixed-pid-sine | 2,448 | 3,903 | 1,137 | 237 | 176 | 132 | **84.1** |
| SE-Euler-floating-gravity-comp | 3,358 | 4,616 | 1,529 | 274 | 210 | 152 | **96.6** |

</details>

<details markdown="1"><summary>Go2 / standing</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,348 | 3,738 | 1,124 | 228 | 162 | 129 | **83.8** |
| SE-Euler-fixed-pid-sine | 2,439 | 3,922 | 1,135 | 239 | 177 | 132 | **84.1** |
| SE-Euler-floating-gravity-comp | 3,315 | 4,632 | 1,521 | 277 | 211 | 152 | **96.6** |

</details>

<details markdown="1"><summary>Go2 / crouched</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 2,368 | 3,746 | 1,119 | 228 | 161 | 129 | **83.7** |
| SE-Euler-fixed-pid-sine | 2,456 | 3,924 | 1,135 | 243 | 177 | 132 | **84.1** |
| SE-Euler-floating-gravity-comp | 3,374 | 4,630 | 1,529 | 279 | 211 | 152 | **96.6** |

</details>

<details markdown="1"><summary>Panda / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 1,815 | 2,931 | 836 | 188 | 128 | 98.5 | **64.2** |
| SE-Euler-fixed-pid-sine | 1,902 | 3,093 | 839 | 203 | 139 | 100 | **64.5** |
| SE-Euler-floating-gravity-comp | 2,746 | 3,530 | 1,209 | 231 | 171 | 121 | **75.3** |

</details>

<details markdown="1"><summary>Talos / neutral</summary>

| Algorithm | CPU | Pinocchio | SIMD 1T | SIMD 8T | SIMD 16T | CUDA f64 | CUDA f32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SE-Euler-fixed-gravity-comp | 8,422 | 14,988 | 4,225 | 675 | 575 | 450 | **306** |
| SE-Euler-fixed-pid-sine | 8,682 | 15,591 | 4,351 | 734 | 655 | 459 | **307** |
| SE-Euler-floating-gravity-comp | 9,421 | 16,159 | 5,507 | 991 | 842 | 473 | **322** |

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
