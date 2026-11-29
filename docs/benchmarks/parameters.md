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
constrained mimics. Measured on 2026-11-29 at commit `9db71ae` via
`scripts/benchmarks/parameter_overhead.py` (now also run automatically at the end of
`scripts/benchmarks/run_benchmarks.sh`).

Per-robot and shared runs agree across all 818 checked rows (0 checksum mismatches): exact on SIMD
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
| ABA | 206 / 206 | 388 / 386 | 206 / 204 | 384 / 392 |
| ABA JVP | 363 / 366 | 670 / 675 | 362 / 361 | 662 / 676 |
| ABA VJP | 364 / 360 | 697 / 680 | 363 / 358 | 676 / 686 |
| RNEA | 80 / 82 | 144 / 145 | 75 / 75 | 138 / 139 |
| RNEA VJP | 181 / 176 | 321 / 319 | 179 / 175 | 317 / 315 |
| ABA derivatives | 803 / 819 | 2,986 / 2,603 | 839 / 845 | 2,442 / 2,736 |

CUDA:

| Algorithm | G1, 4,096 | G1, 8,192 | Talos, 4,096 | Talos, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| ABA | 148 / 149 | 125 / 128 | 286 / 287 | 242 / 250 |
| ABA JVP | 272 / 274 | 218 / 220 | 511 / 515 | 417 / 426 |
| ABA VJP | 282 / 287 | 232 / 236 | 532 / 540 | 452 / 458 |
| RNEA | 62 / 63 | 45 / 46 | 113 / 115 | 82 / 83 |
| RNEA VJP | 150 / 152 | 119 / 121 | 273 / 277 | 226 / 229 |
| ABA derivatives | 1,198 / 1,209 | 934 / 941 | 3,610 / 3,634 | 2,619 / 2,628 |

Median cost of per-robot parameters against shared across Panda, Go2, G1, Talos and Talos with
mimics, with the extremes in brackets:

| Family | SIMD, 8 workers, `double` | SIMD, 8 workers, `float` | CUDA, `double` | CUDA, `float` |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | +1.0% [-8.5, +47] | +0.8% [-2.7, +59] | +0.7% [-1.9, +3.4] | +9.9% [-8.7, +39] |
| Derivatives | +2.0% [-13, +33] | +0.0% [-26, +25] | +0.2% [-1.6, +2.0] | +0.4% [-0.6, +2.5] |
| JVP | +0.2% [-6.6, +18] | +0.1% [-6.3, +16] | +0.6% [-6.2, +12] | +1.1% [-13, +44] |
| VJP | +0.5% [-9.9, +13] | +0.1% [-11, +16] | +0.8% [-6.9, +9.7] | +1.9% [-7.4, +28] |
| Center of mass | +8.3% [-8.2, +122] | +4.2% [-4.5, +115] | +8.8% [+1.7, +19] | +13.1% [+5.7, +40] |

Negative SIMD values (and the ±12% swing on Talos `ABA derivatives`) are run-to-run variance across
three interleaved rounds on eight workers, since per-robot runs do slightly more memory traffic.

Rows where per-robot parameters cost noticeably more than the medians:

- **CUDA `float` fast kernels (`ABA`, `M-matvec`, `COM`).** Plain `float` ABA on Go2 and G1 runs in
  shared-memory `BlockScratch` at 13–50 ns/robot, so streaming 44 B/body of per-robot compact
  inertias and reconstructing the 6×6 inertia adds ~15–20 ns (+32% to +39% on G1/Go2; +27% to +44%
  on tiny `M-matvec` and `COM` kernels that otherwise take 3–8 ns/robot). In `double`, compute
  dominates and CUDA dynamics stay within +0.4% to +3.4%.
- **SIMD center of mass.** Talos COM at 2,048 robots on eight workers takes roughly twice the shared
  time (141 → 309 ns in `double`): streaming 88 B for each of 45 bodies per robot is bandwidth-bound
  on a query that does very little arithmetic. Heavier dynamics and derivative kernels hide that read.
- **SIMD `float` Talos CRBA** at 2,048 robots (+59%, 145 → 231 ns), for the same bandwidth reason.

## Armature, damping and friction

Values on a model are shared by all robots, with one number per velocity coordinate and no per-robot
memory. Uploads hold one number per coordinate and robot for each kind: armature, damping, and two
for friction. RNEA, ABA and ABA VJP in `double`, in nanoseconds per robot (fastest of three
interleaved rounds), for a model with none of them, all three on the model, and all three uploaded
per robot:

| Case | Algorithm | None | All, on the model | All, per robot | Per robot vs model |
| --- | --- | ---: | ---: | ---: | ---: |
| G1, SIMD, 8 workers, 2,048 | RNEA | 79 | 85 | 85 | -0.2% |
| | ABA | 205 | 209 | 210 | +0.5% |
| | ABA VJP | 369 | 369 | 372 | +0.8% |
| Talos, SIMD, 8 workers, 2,048 | RNEA | 141 | 150 | 157 | +5.1% |
| | ABA | 388 | 397 | 398 | +0.1% |
| | ABA VJP | 677 | 699 | 712 | +1.9% |
| G1, CUDA, 4,096 | RNEA | 62 | 70 | 74 | +5.8% |
| | ABA | 147 | 150 | 155 | +3.4% |
| | ABA VJP | 279 | 291 | 304 | +4.6% |
| G1, CUDA, 8,192 | RNEA | 45 | 50 | 54 | +8.6% |
| | ABA | 124 | 126 | 131 | +4.1% |
| | ABA VJP | 231 | 237 | 250 | +5.2% |
| Talos, CUDA, 4,096 | RNEA | 112 | 124 | 128 | +3.5% |
| | ABA | 283 | 288 | 299 | +3.6% |
| | ABA VJP | 534 | 546 | 572 | +4.7% |
| Talos, CUDA, 8,192 | RNEA | 82 | 89 | 97 | +8.9% |
| | ABA | 240 | 245 | 256 | +4.6% |
| | ABA VJP | 446 | 459 | 481 | +4.8% |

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
| Go2 | 1.5 ms | 2.2 ms |
| G1 | 3.8 ms | 5.4 ms |
| Talos | 10.4 ms | 13.8 ms |

The allocating first inertia upload takes 2.1–12.5 ms on SIMD and 3.3–19.2 ms on CUDA. Partial
uploads of 256 robots take 0.15–0.98 ms on SIMD and 0.17–1.03 ms on CUDA. The first gravity upload
takes under 0.25 ms.
