---
hide:
  - toc
---

# Per-robot parameters

Each robot can have its own inertias, body placements, gravity, armature, damping and friction, uploaded after the
model is built. These numbers cover the batch sizes each backend targets: SIMD at 1,024–2,048 robots
(eight workers pinned to cores 0–7) and CUDA at 4,096–8,192 robots. They compare the *shared* path
(no uploads) against the *per-robot* path after uploading the model's own values, interleaving three
rounds per model and keeping each row's fastest round across Panda, Go2, G1, Talos and Talos with
constrained mimics. Measured on 2026-12-15 at commit `491d465` (in performance mode on Intel Core
Ultra 9 285K + NVIDIA GeForce RTX 5070) via `scripts/benchmarks/parameter_overhead.py` (run
automatically at the end of `scripts/benchmarks/run_benchmarks.sh`).

Per-robot and shared runs agree across all 1,600 C++ and 60 JAX checked rows (0 checksum mismatches):
exact on SIMD, CUDA `double`, and JAX `double`, and within rounding (~4e-8 relative) on CUDA `float`
plain ABA, which uses a separate kernel with precomputed shared spatial inertias when no per-robot
inertias are uploaded.

## How it works

- **Compact inertias.** Each body stores 10 numbers (mass, center of mass, six inertia entries), and
  the algorithms rebuild the spatial inertia when they read it. The same storage serves shared
  parameters (except plain CUDA ABA, which reads precomputed shared 6×6 inertias when shared).
- **Per-worker scratch.** Dynamics scratch (forces, articulated inertias) is held once per worker
  and reused across packed groups, so it stays in that worker's cache whatever the batch size.
- **One job per group.** Transforms and dynamics run in the same job, so the thread pool wakes once
  per call and a group's kinematics are still in cache when its dynamics run.

## Time

Nanoseconds per robot in `double`, as shared / per-robot (compute only, nominal pose).

SIMD, eight workers:

| Algorithm | G1, 1,024 | Talos, 1,024 | G1, 2,048 | Talos, 2,048 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 176 / 180 | 303 / 307 | 177 / 177 | 293 / 294 |
| ABA JVP | 295 / 297 | 497 / 483 | 294 / 295 | 486 / 478 |
| ABA VJP | 318 / 315 | 506 / 503 | 314 / 313 | 507 / 501 |
| RNEA | 67 / 66 | 98 / 99 | 64 / 65 | 95 / 96 |
| RNEA VJP | 163 / 165 | 248 / 244 | 165 / 160 | 251 / 247 |
| ABA derivatives | 548 / 546 | 1,301 / 1,329 | 547 / 538 | 1,415 / 1,390 |

CUDA:

| Algorithm | G1, 4,096 | G1, 8,192 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 160 / 146 | 101 / 104 | 302 / 268 | 200 / 207 |
| ABA JVP | 266 / 278 | 186 / 194 | 517 / 531 | 363 / 378 |
| ABA VJP | 279 / 291 | 194 / 202 | 549 / 562 | 385 / 403 |
| RNEA | 60 / 59 | 42 / 42 | 122 / 125 | 82 / 83 |
| RNEA VJP | 165 / 168 | 110 / 113 | 321 / 328 | 216 / 218 |
| ABA derivatives | 717 / 731 | 511 / 517 | 2,464 / 2,478 | 1,714 / 1,727 |

JAX (`articulus.jax`, `jax.jit`, passing pre-packed `ModelParameters` via `params=...` zero-copy to XLA FFI):

<!-- bench:begin params-jax -->
JAX CPU, eight workers (`double`, ns/robot as shared / per-robot):

| Algorithm | G1, 1,024 | Talos, 1,024 | G1, 2,048 | Talos, 2,048 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 191 / 426 | 301 / 505 | 184 / 310 | 297 / 507 |
| ABA JVP | 483 / 802 | 785 / 1,238 | 475 / 697 | 775 / 1,171 |
| ABA VJP | 505 / 878 | 810 / 1,280 | 503 / 735 | 800 / 1,222 |
| RNEA | 69 / 253 | 102 / 384 | 66 / 209 | 98 / 314 |
| RNEA VJP | 232 / 612 | 355 / 1,004 | 232 / 568 | 344 / 779 |

JAX CUDA (`double`, ns/robot as shared / per-robot):

| Algorithm | G1, 4,096 | G1, 8,192 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 177 / 161 | 111 / 116 | 333 / 298 | 246 / 253 |
| ABA JVP | 495 / 510 | 331 / 349 | 923 / 899 | 613 / 636 |
| ABA VJP | 518 / 541 | 344 / 352 | 937 / 926 | 635 / 659 |
| RNEA | 62 / 65 | 43 / 44 | 132 / 130 | 89 / 94 |
| RNEA VJP | 247 / 262 | 167 / 171 | 532 / 549 | 329 / 344 |

JAX CUDA (`float`, ns/robot as shared / per-robot):

| Algorithm | G1, 4,096 | G1, 8,192 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 56.6 / 70.6 | 51.1 / 63.6 | 216.3 / 225.2 | 232.3 / 245.5 |
| ABA JVP | 234.5 / 271.3 | 227.6 / 273.9 | 499.7 / 537.1 | 443.8 / 481.2 |
| ABA VJP | 184.1 / 201.5 | 208.7 / 227.0 | 549.1 / 582.7 | 509.9 / 556.8 |
| RNEA | 22.7 / 23.9 | 12.3 / 13.3 | 41.8 / 42.7 | 26.7 / 35.7 |
| RNEA VJP | 69.3 / 71.7 | 45.7 / 52.5 | 135.2 / 154.5 | 108.8 / 130.3 |

On JAX CUDA, per-robot parameters match C++ CUDA overhead closely: `-10.4%` to `+6.0%` in `double`
(median `+3.2%`) and `+2.2%` to `+33.8%` in `float` (median `+9.3%`, with the largest relative deltas
on sub-60 ns `float` kernels where streaming compact per-robot inertias is a noticeable fraction of
kernel time). On JAX CPU, passing per-robot `ModelParameters` adds a fixed per-call packing/marshaling
cost in the CPU FFI handler (`+46%` to `+275%` on single-op calls at 1,024–2,048 robots).
<!-- bench:end params-jax -->

Median cost of per-robot parameters against shared across Panda, Go2, G1, Talos and Talos with
mimics, with the extremes in brackets:

| Family | SIMD, 8 workers, `double` | SIMD, 8 workers, `float` | CUDA, `double` | CUDA, `float` |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | +1.0% [-3.7, +31] | +1.1% [-6.0, +17] | +1.3% [-11, +7.9] | +4.9% [-12, +29] |
| Derivatives | +0.5% [-42, +5.0] | +0.5% [-29, +11] | +0.8% [-0.9, +3.0] | +1.5% [-0.3, +6.5] |
| JVP | +0.3% [-79, +301] | +0.0% [-80, +168] | +0.4% [-14, +18] | +0.6% [-12, +30] |
| VJP | +0.1% [-27, +68] | -0.2% [-69, +48] | +0.4% [-5.2, +15] | +1.3% [-11, +35] |
| Center of mass | +0.8% [-3.7, +20] | +0.4% [-3.3, +7.2] | +3.4% [-0.0, +32] | +4.9% [-0.7, +53] |

Negative SIMD values (and the wide JVP/VJP extremes on tiny 2 ms samples) reflect run-to-run
variance across three interleaved rounds on eight workers; medians stay within ±1.1% across every
SIMD family. On CUDA, per-robot dynamics/derivatives/JVPs/VJPs stay within +0.4%–+1.3% median in
`double` and +0.6%–+4.9% median in `float` (larger extremes on tiny `COM`, `M-matvec`, and plain
`float` ABA kernels where streaming 44 B/body of compact inertias adds a noticeable fraction of the
13–50 ns kernel time).

## Armature, damping and friction

Values on a model are shared by all robots, with one number per velocity coordinate and no per-robot
memory. Uploads hold one number per coordinate and robot for each kind: armature, damping, and two
for friction. RNEA, ABA and ABA VJP in `double`, in nanoseconds per robot (fastest of three
interleaved rounds), for a model with none of them, all three on the model, and all three uploaded
per robot:

| Case | Algorithm | None | All, on the model | All, per robot | Per robot vs model |
| --- | --- | ---: | ---: | ---: | ---: |
| G1, SIMD, 8 workers, 2,048 | RNEA | 68 | 67 | 66 | -1.4% |
| | ABA | 174 | 185 | 184 | -0.8% |
| | ABA VJP | 319 | 323 | 328 | +1.6% |
| Talos, SIMD, 8 workers, 2,048 | RNEA | 100 | 98 | 100 | +2.4% |
| | ABA | 305 | 294 | 301 | +2.3% |
| | ABA VJP | 504 | 513 | 509 | -0.8% |
| G1, CUDA, 4,096 | RNEA | 60 | 65 | 66 | +1.1% |
| | ABA | 160 | 164 | 152 | -7.4% |
| | ABA VJP | 280 | 295 | 310 | +5.1% |
| G1, CUDA, 8,192 | RNEA | 41 | 44 | 45 | +1.9% |
| | ABA | 100 | 105 | 107 | +2.6% |
| | ABA VJP | 193 | 199 | 211 | +5.6% |
| Talos, CUDA, 4,096 | RNEA | 122 | 130 | 136 | +4.6% |
| | ABA | 302 | 318 | 284 | -10.7% |
| | ABA VJP | 548 | 573 | 591 | +3.1% |
| Talos, CUDA, 8,192 | RNEA | 82 | 87 | 90 | +2.6% |
| | ABA | 200 | 206 | 212 | +3.3% |
| | ABA VJP | 385 | 398 | 418 | +5.1% |

A model with none of them pays only for a pointer check. `--joint-dynamics on`, with or without
`--parameters per-robot`, runs any benchmark with these values.

## Memory

Nothing is allocated until the first upload, and `clear_parameter_overrides()` frees it again.

| Per robot | `double` | `float` |
| --- | ---: | ---: |
| Inertia data, per body | 88 B | 44 B |
| Gravity | 24 B | 12 B |

Inertia and gravity together for 4,096 robots in `double`, relative to the batch's own memory
(`articulus_parameter_cost` and `articulus_cuda_parameter_cost`):

| Model | Bodies | Inertia + gravity | SIMD batch | SIMD | CUDA batch | CUDA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arm | 8 | 2.8 MB | 33.4 MB | +8.5% | 86.0 MB | +3.3% |
| Panda | 10 | 3.5 MB | 59.8 MB | +5.9% | 110.0 MB | +3.2% |
| A1 | 13 | 4.6 MB | 81.8 MB | +5.6% | 158.0 MB | +2.9% |
| Go2 | 13 | 4.6 MB | 97.5 MB | +4.7% | 166.0 MB | +2.7% |
| G1 | 24 | 8.3 MB | 154.0 MB | +5.4% | 302.0 MB | +2.8% |
| Talos | 45 | 15.6 MB | 271.7 MB | +5.7% | 662.0 MB | +2.4% |

## Uploads

Uploading inertias to all 4,096 robots, after the allocating first upload, in `double`:

| Model | SIMD (8T) | CUDA |
| --- | ---: | ---: |
| arm | 0.80 ms | 0.80 ms |
| Panda | 1.08 ms | 1.13 ms |
| Go2 | 0.93 ms | 1.00 ms |
| G1 | 2.27 ms | 2.37 ms |
| Talos | 6.37 ms | 6.79 ms |

The allocating first inertia upload takes 2.02–10.13 ms on SIMD and 1.41–8.76 ms on CUDA. Partial
uploads of 256 robots take 0.14–0.89 ms on SIMD and 0.09–0.55 ms on CUDA. The first gravity upload
takes under 0.05 ms.
