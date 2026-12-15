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
constrained mimics. Measured on 2026-12-03 at commit `2dcae36` (in performance mode on Intel Core
Ultra 9 285K + NVIDIA GeForce RTX 5070) via `scripts/benchmarks/parameter_overhead.py` (run
automatically at the end of `scripts/benchmarks/run_benchmarks.sh`).

Per-robot and shared runs agree across all 1,600 checked rows (0 checksum mismatches): exact on SIMD
and CUDA `double`, and within rounding (~4e-8 relative) on CUDA `float` plain ABA, which uses a
separate kernel with precomputed shared spatial inertias when no per-robot inertias are uploaded.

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
| ABA | 187 / 188 | 315 / 312 | 192 / 195 | 296 / 296 |
| ABA JVP | 312 / 313 | 506 / 511 | 313 / 309 | 507 / 500 |
| ABA VJP | 327 / 320 | 517 / 502 | 320 / 322 | 506 / 498 |
| RNEA | 65 / 64 | 105 / 103 | 65 / 64 | 97 / 100 |
| RNEA VJP | 165 / 155 | 249 / 241 | 163 / 155 | 248 / 239 |
| ABA derivatives | 538 / 546 | 1,306 / 1,300 | 536 / 538 | 1,392 / 1,470 |

CUDA:

| Algorithm | G1, 4,096 | G1, 8,192 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 159 / 140 | 103 / 103 | 300 / 264 | 207 / 204 |
| ABA JVP | 266 / 276 | 186 / 193 | 516 / 530 | 362 / 376 |
| ABA VJP | 281 / 288 | 192 / 201 | 549 / 563 | 382 / 401 |
| RNEA | 60 / 60 | 41 / 42 | 122 / 126 | 82 / 83 |
| RNEA VJP | 159 / 164 | 110 / 112 | 318 / 328 | 214 / 217 |
| ABA derivatives | 713 / 727 | 510 / 516 | 2,468 / 2,482 | 1,718 / 1,730 |

JAX (`articulus.jax`, `jax.jit`, passing pre-packed `ModelParameters` via `params=...` zero-copy to XLA FFI):

<!-- bench:begin params-jax -->
_Pending full benchmark run (measured by `scripts/benchmarks/parameter_overhead.py` on JAX CPU 8T at 1,024 / 2,048 robots and JAX CUDA at 4,096 / 8,192 robots in `double` and `float`)._
<!-- bench:end params-jax -->

Median cost of per-robot parameters against shared across Panda, Go2, G1, Talos and Talos with
mimics, with the extremes in brackets:

| Family | SIMD, 8 workers, `double` | SIMD, 8 workers, `float` | CUDA, `double` | CUDA, `float` |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | +1.5% [-7.6, +20] | +0.6% [-4.4, +15] | +1.1% [-12, +7.8] | +4.8% [-13, +27] |
| Derivatives | +0.3% [-15, +5.6] | +0.8% [-44, +77] | +0.9% [-1.1, +4.0] | +1.1% [-0.8, +4.9] |
| JVP | -0.0% [-71, +324] | +0.2% [-75, +333] | +0.5% [-5.4, +18] | +1.7% [-5.4, +29] |
| VJP | -0.1% [-33, +59] | -0.2% [-39, +259] | +0.4% [-4.2, +15] | +2.2% [-8.9, +34] |
| Center of mass | +0.8% [-3.0, +21] | +0.5% [-2.5, +11] | +3.7% [+0.3, +29] | +5.6% [+0.2, +52] |

Negative SIMD values (and the wide JVP/VJP extremes on tiny 2 ms samples) reflect run-to-run
variance across three interleaved rounds on eight workers; medians stay within ±1.5% across every
SIMD family. On CUDA, per-robot dynamics/derivatives/JVPs/VJPs stay within +0.4%–+1.1% median in
`double` and +1.1%–+4.8% median in `float` (larger extremes on tiny `COM`, `M-matvec`, and plain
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
| G1, SIMD, 8 workers, 2,048 | RNEA | 65 | 69 | 70 | +1.3% |
| | ABA | 205 | 199 | 189 | -5.0% |
| | ABA VJP | 322 | 326 | 327 | +0.4% |
| Talos, SIMD, 8 workers, 2,048 | RNEA | 105 | 103 | 103 | +0.1% |
| | ABA | 309 | 305 | 305 | -0.0% |
| | ABA VJP | 508 | 517 | 509 | -1.5% |
| G1, CUDA, 4,096 | RNEA | 60 | 65 | 66 | +1.3% |
| | ABA | 159 | 164 | 145 | -11.4% |
| | ABA VJP | 279 | 292 | 304 | +4.1% |
| G1, CUDA, 8,192 | RNEA | 41 | 44 | 45 | +2.7% |
| | ABA | 103 | 106 | 106 | +0.0% |
| | ABA VJP | 192 | 198 | 209 | +5.7% |
| Talos, CUDA, 4,096 | RNEA | 122 | 130 | 136 | +4.4% |
| | ABA | 300 | 319 | 279 | -12.7% |
| | ABA VJP | 548 | 571 | 586 | +2.7% |
| Talos, CUDA, 8,192 | RNEA | 81 | 87 | 89 | +3.2% |
| | ABA | 208 | 211 | 209 | -0.9% |
| | ABA VJP | 383 | 394 | 415 | +5.5% |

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
| arm | 0.80 ms | 0.81 ms |
| Panda | 1.09 ms | 1.13 ms |
| Go2 | 0.93 ms | 1.11 ms |
| G1 | 2.24 ms | 2.35 ms |
| Talos | 6.42 ms | 7.27 ms |

The allocating first inertia upload takes 1.96–9.63 ms on SIMD and 1.43–10.08 ms on CUDA. Partial
uploads of 256 robots take 0.14–0.89 ms on SIMD and 0.09–0.56 ms on CUDA. The first gravity upload
takes under 0.05 ms.
