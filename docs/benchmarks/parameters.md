---
hide:
  - toc
---

# Per-robot parameters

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

## How it works

- **Compact inertias.** Each body stores 10 numbers (mass, center of mass, six inertia entries), and the
  algorithms rebuild the spatial inertia when they read it. The same storage serves shared parameters.
- **Per-worker scratch.** Dynamics scratch (forces, articulated inertias) is held once per worker and
  reused across packed groups, so it stays in that worker's cache whatever the batch size.
- **One job per group.** Transforms and dynamics run in the same job, so the thread pool wakes once per
  call and a group's kinematics are still in cache when its dynamics run.

## Time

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

## Armature, damping and friction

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

## Memory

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

## Uploads

Uploading inertias to all 4,096 robots, after the allocating first upload, in `double`:

| Model | SIMD | CUDA |
| --- | ---: | ---: |
| arm | 2.5 ms | 1.7 ms |
| Go2 | 3.4 ms | 2.3 ms |
| G1 | 7.2 ms | 5.8 ms |
| Talos | 17.9 ms | 15.6 ms |

The first upload takes 3.4-21.2 ms on SIMD and 3.2-20.3 ms on CUDA. Uploading to 256 robots takes
0.2-1.1 ms on SIMD and 1.6-1.9 ms on CUDA. The first gravity upload takes under 0.3 ms.
