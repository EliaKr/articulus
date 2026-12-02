---
hide:
  - toc
---

# Per-robot parameters

Each robot can have its own inertias, gravity, armature, damping and friction, uploaded after the
model is built. These numbers cover the batch sizes each backend targets: SIMD at 1,024–2,048 robots
(eight workers pinned to cores 0–7) and CUDA at 4,096–8,192 robots. They compare the *shared* path
(no uploads) against the *per-robot* path after uploading the model's own values, interleaving three
rounds per model and keeping each row's fastest round across Panda, Go2, G1, Talos and Talos with
constrained mimics. Measured on 2026-12-01 at commit `f97c8ea` (in performance mode) via
`scripts/benchmarks/parameter_overhead.py` (run automatically at the end of
`scripts/benchmarks/run_benchmarks.sh`).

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
| ABA | 206 / 207 | 386 / 393 | 205 / 205 | 385 / 387 |
| ABA JVP | 364 / 370 | 691 / 688 | 361 / 364 | 689 / 677 |
| ABA VJP | 369 / 362 | 688 / 695 | 369 / 363 | 689 / 678 |
| RNEA | 81 / 82 | 146 / 145 | 73 / 76 | 140 / 140 |
| RNEA VJP | 180 / 174 | 334 / 321 | 181 / 176 | 330 / 319 |
| ABA derivatives | 825 / 848 | 2,779 / 2,789 | 846 / 834 | 2,481 / 2,731 |

CUDA:

| Algorithm | G1, 4,096 | G1, 8,192 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 147 / 149 | 125 / 127 | 284 / 282 | 242 / 247 |
| ABA JVP | 269 / 272 | 217 / 219 | 511 / 513 | 416 / 422 |
| ABA VJP | 281 / 286 | 231 / 235 | 540 / 540 | 448 / 454 |
| RNEA | 62 / 63 | 45 / 46 | 112 / 114 | 82 / 83 |
| RNEA VJP | 149 / 152 | 119 / 120 | 271 / 274 | 226 / 228 |
| ABA derivatives | 1,206 / 1,214 | 933 / 938 | 3,609 / 3,612 | 2,615 / 2,622 |

Median cost of per-robot parameters against shared across Panda, Go2, G1, Talos and Talos with
mimics, with the extremes in brackets:

| Family | SIMD, 8 workers, `double` | SIMD, 8 workers, `float` | CUDA, `double` | CUDA, `float` |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | +1.6% [-26, +34] | +1.2% [-6.5, +55] | +1.0% [-1.5, +2.6] | +10.1% [-8.3, +39] |
| Derivatives | +2.6% [-1.7, +45] | +0.7% [-22, +44] | +0.2% [-1.8, +2.0] | +0.4% [-0.8, +2.2] |
| JVP | +0.1% [-9.3, +16] | +0.1% [-12, +15] | +0.7% [-9.8, +13] | +1.5% [-7.3, +43] |
| VJP | +0.1% [-10, +13] | +0.0% [-8.0, +14] | +0.7% [-8.5, +10] | +2.0% [-5.6, +26] |
| Center of mass | +7.9% [-5.8, +156] | +3.5% [-6.3, +97] | +9.5% [+1.7, +19] | +13.3% [+6.5, +41] |

Negative SIMD values (and the ±10% swing on Talos `ABA derivatives`) are run-to-run variance across
three interleaved rounds on eight workers, since per-robot runs do slightly more memory traffic.

Rows where per-robot parameters cost noticeably more than the medians:

- **CUDA `float` fast kernels (`ABA`, `M-matvec`, `COM`).** Plain `float` ABA on Go2 and G1 runs in
  shared-memory `BlockScratch` at 13–50 ns/robot, so streaming 44 B/body of per-robot compact
  inertias and reconstructing the 6×6 inertia adds ~15–20 ns (+17% to +39% on Go2/G1; up to +41%–+43%
  on tiny `COM` and `M-matvec` kernels). In `double`, compute dominates and CUDA dynamics stay within
  -1.5% to +2.6%.
- **SIMD center of mass.** Talos COM at 2,048 robots on eight workers takes more than twice the shared
  time (131 → 302 ns in `double`): streaming 88 B for each of 45 bodies per robot is bandwidth-bound
  on a query that does very little arithmetic. Heavier dynamics and derivative kernels hide that read.
- **SIMD `float` Talos CRBA** at 2,048 robots (+55%, 143 → 222 ns), for the same bandwidth reason.

## Armature, damping and friction

Values on a model are shared by all robots, with one number per velocity coordinate and no per-robot
memory. Uploads hold one number per coordinate and robot for each kind: armature, damping, and two
for friction. RNEA, ABA and ABA VJP in `double`, in nanoseconds per robot (fastest of three
interleaved rounds), for a model with none of them, all three on the model, and all three uploaded
per robot:

| Case | Algorithm | None | All, on the model | All, per robot | Per robot vs model |
| --- | --- | ---: | ---: | ---: | ---: |
| G1, SIMD, 8 workers, 2,048 | RNEA | 81 | 86 | 86 | +1.0% |
| | ABA | 205 | 208 | 211 | +1.7% |
| | ABA VJP | 373 | 377 | 373 | -0.9% |
| Talos, SIMD, 8 workers, 2,048 | RNEA | 142 | 151 | 156 | +3.3% |
| | ABA | 386 | 397 | 398 | +0.4% |
| | ABA VJP | 686 | 721 | 718 | -0.3% |
| G1, CUDA, 4,096 | RNEA | 62 | 70 | 74 | +6.3% |
| | ABA | 147 | 150 | 154 | +2.9% |
| | ABA VJP | 279 | 293 | 303 | +3.6% |
| G1, CUDA, 8,192 | RNEA | 45 | 50 | 54 | +8.6% |
| | ABA | 124 | 127 | 132 | +3.8% |
| | ABA VJP | 231 | 238 | 250 | +5.0% |
| Talos, CUDA, 4,096 | RNEA | 112 | 123 | 129 | +4.4% |
| | ABA | 284 | 288 | 297 | +3.2% |
| | ABA VJP | 533 | 551 | 571 | +3.7% |
| Talos, CUDA, 8,192 | RNEA | 82 | 89 | 99 | +11.5% |
| | ABA | 240 | 244 | 256 | +4.8% |
| | ABA VJP | 446 | 458 | 479 | +4.6% |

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
| arm | 8 | 2.8 MB | 33.4 MB | +8.5% | 84.0 MB | +3.4% |
| Panda | 10 | 3.5 MB | 59.8 MB | +5.9% | 110.0 MB | +3.2% |
| A1 | 13 | 4.6 MB | 81.8 MB | +5.6% | 158.0 MB | +2.9% |
| Go2 | 13 | 4.6 MB | 97.5 MB | +4.7% | 166.0 MB | +2.7% |
| G1 | 24 | 8.3 MB | 154.0 MB | +5.4% | 302.0 MB | +2.8% |
| Talos | 45 | 15.6 MB | 271.7 MB | +5.7% | 662.0 MB | +2.4% |

## Uploads

Uploading inertias to all 4,096 robots, after the allocating first upload, in `double`:

| Model | SIMD (8T) | CUDA |
| --- | ---: | ---: |
| arm | 1.2 ms | 1.7 ms |
| Panda | 1.7 ms | 2.3 ms |
| Go2 | 1.4 ms | 2.2 ms |
| G1 | 3.6 ms | 5.3 ms |
| Talos | 9.9 ms | 13.6 ms |

The allocating first inertia upload takes 2.0–12.6 ms on SIMD and 3.2–18.8 ms on CUDA. Partial
uploads of 256 robots take 0.15–0.98 ms on SIMD and 0.17–1.03 ms on CUDA. The first gravity upload
takes under 0.25 ms.
