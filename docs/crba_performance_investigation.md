# CRBA performance investigation

CRBA started out significantly slower than Pinocchio's, unlike RNEA and ABA,
which both beat Pinocchio. This note records the current state: why CRBA is a
harder target than RNEA/ABA, what was tried and rejected along the way, and
what remains open. **Read "Update (2026-09-24)" first**: it corrects the
Pinocchio baseline used by the original investigation and describes the
world-frame scalar algorithm that replaced the subtree-force one described in
the older sections (which are kept as history and marked as such). Measurements
are from an Intel Core i7-10700K / RTX 3080, GCC 16.2.1, `-O3 -march=native`.

**Methodology note.** The "Current results" table below is sourced from the
project's own repetition-median pipeline (`scripts/benchmarks/run_benchmarks.sh`,
7 repetitions at the script's default batch sizes: 32 SIMD robots, 4096 CUDA
robots), the same run as the CRBA and speed-up tables in
[benchmarks.md](benchmarks.md). The micro-benchmarks and the comparison tables in
the older sections ("How CRBA gets there", "Explored but not adopted") are ad hoc
runs or single back-to-back measurements in one process of code paths that the
standard suite does not measure (many since reverted or replaced); treat those
multipliers as good estimates of direction and rough size, not as reproducible
numbers. The figures quoted in the "Update" section are likewise single ad hoc
runs unless they cite the pipeline table.

## Update (2026-09-24): fair baseline, and a world-frame algorithm

**The original baseline was inflated.** The CRBA benchmark (then
`benchmarks/crba_benchmark.cpp`, now the `dynamics` family) called
`pinocchio::crba(model, data, q, Convention::WORLD)`. The WORLD convention also
computes the centroidal momentum matrix and a world-frame Jacobian (documented in
Pinocchio's `crba.hpp`), which measured **1.79x** more expensive than the default
`LOCAL` convention for Pinocchio alone on a 12-DoF model - outputs neither
Articulus's `crba()` nor this benchmark's checksum needs. The RNEA/ABA rows are
unaffected (`pinocchio::rnea` has no convention parameter; `aba` is called with its
default), so CRBA was the only algorithm whose baseline was inflated. The benchmark
now uses the default convention. Against that fair baseline the subtree-force
implementation described in the older sections was 15-30% *slower* than Pinocchio
(not "beats 5 of 6 models"); every "Pinocchio/Articulus" figure in the older
sections should be read with that in mind.

**Eigen SIMD is not why Pinocchio was ahead on CRBA.** Rebuilding Eigen and
Pinocchio with `EIGEN_DONT_VECTORIZE` left Pinocchio's CRBA unchanged (G1 about
1286 ns vs 1273 ns, Talos about 2785 ns vs 2865 ns per call, within noise); its
per-column force transforms just cost the same as ours, per column. (Only its ABA
derivatives, whose final step is an Eigen GEMM, slowed down substantially without
vectorization.)

**Where the time went, and what did not help.** Skipping the per-column force
propagation entirely (results wrong, timing only) put an upper bound on the gain
at 25-27% of CRBA time (Talos about 3441 -> 2499 ns). Two ways of making that step
cheaper without changing the algorithm did nothing: turning the propagation into a
straight block accumulate (children's subtree blocks land contiguously inside the
parent's list, so no per-column index lookups), and storing the subtree forces
struct-of-arrays with a vectorized column transform (Talos 3441 -> 3592 ns; the
blocks are only a few columns long, so there is no real vector work). The
contiguity of subtree columns turned out not to matter: Go2, A1 and G1 already
have perfectly contiguous subtree ranges and were still slower than Pinocchio.
A fused composite-inertia merge (rotate the child inertia once and combine with the
parallel-axis theorem directly in COM form, `SpatialInertia::add_transformed_child`)
gained about 5% and is still what the SIMD/CUDA path uses.

**What worked: doing it in the world frame.** `crba_world`
(`algorithm/detail/core/crba.hpp`) never transforms a force per (body, column)
pair:

- world-frame motion transforms ${}^{i}\!X_W$ and subspace columns ${}^{W}\!S_i$
  are computed once
  (`compute_world_frame`, `algorithm/detail/core/world_frame.hpp`);
- the composite inertia is accumulated in origin-referenced form (mass, first
  moment $h=mc$, inertia about the origin), which is purely additive - summing a
  child into its parent is 13 adds, no division;
- the mass matrix is
  $M_{ij}=\langle S_{W,i},I^c_{W,j}S_{W,j}\rangle$ for $i$ an ancestor of
  $j$ (the descendant's composite inertia, not the ancestor's), one 6-term dot
  product per pair, with $I^c_{W,j}S_{W,j}$ (force $=m v-h\times\omega$,
  torque $=I_O\omega+h\times v$)
  formed once per own column.

Single ad hoc runs before/after, ns per call: Panda 600 -> 428, G1 1369 -> 1056,
Talos 3441 -> 2452. The pipeline numbers are in the table below.

**Current results.** 7-repetition median, compute-only (2026-10-30 snapshot):

| Model / pose | CPU (ns/robot) | SIMD, 32 robots (ns/robot) | CUDA f64, 4096 robots (ns/robot) | Pinocchio CPU (ns/robot) | Pinocchio/Articulus CPU |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 341.39 | 181.26 | 22.42 | 355.14 | 1.04x |
| A1 / neutral | 585.80 | 319.63 | 33.82 | 548.30 | 0.94x |
| G1 / neutral | 1113.85 | 844.53 | 75.10 | 1273.09 | 1.14x |
| Go2 / neutral | 581.03 | 354.36 | 33.89 | 545.75 | 0.94x |
| Go2 / standing | 579.93 | 360.14 | 33.90 | 528.82 | 0.91x |
| Go2 / crouched | 584.64 | 357.02 | 33.93 | 539.95 | 0.92x |
| Panda / neutral | 453.36 | 259.75 | 30.39 | 497.87 | 1.10x |
| Talos / neutral | 2355.63 | 3106.91 | 188.90 | 2875.42 | 1.22x |

Scalar CPU CRBA is ahead of Pinocchio on Arm, G1, Panda and Talos (up to 1.22x on
Talos) and 6-9% behind on A1 and Go2. SIMD now uses the same world-frame CRBA (`crba_world`, with the ancestor column lists
now stored in `Model`): about 15-20% faster than the old ancestor walk on Talos and
Panda (Talos 115k to 92k ns per batch of 32, noisy machine, best-of-5). CUDA was tried
and kept on the ancestor walk (`crba_rigid`): the per-thread world transforms and
subspaces live in global memory and made it 5-40% slower (Talos f32 355k to 446k ns,
G1 f32 140k to 195k ns per 4096 robots). (The larger CUDA
speed-up versus older snapshots is mostly the larger 4096-robot batch.)

*The sections below are the original investigation. They describe the previous
scalar algorithm (`crba_subtree`, subtree force propagation, removed in favor of
`crba_world`) and use the inflated WORLD-convention baseline.*

## Why CRBA is a harder target than RNEA/ABA

RNEA and ABA are **O(n)**: one forward sweep and one backward sweep, each body
visited exactly once, independent of tree shape. CRBA is **O(n·depth)**: for
every body, filling its row/column of the mass matrix requires walking all the
way up to the root, transforming its accumulated force through every
ancestor's joint transform on the way. For a chain of depth *d* this is
roughly *n·d/2* transform-and-accumulate steps instead of *n*. This is
inherent to Featherstone's CRBA recursion and holds for both libraries
equally - it isn't an implementation gap by itself, but it means CRBA
amplifies any *per-step* difference between the two libraries far more than
RNEA/ABA do, since the same per-step cost is paid many more times. This is why
CRBA started out losing to Pinocchio (as low as 0.54x on Talos, the deepest
model) while RNEA/ABA, on the same models, were already 1.4x-2.3x *faster*
(see [benchmarks.md](benchmarks.md)): the per-step cost difference was real
in both algorithms, CRBA just paid it *n·depth* times instead of *n*.

## Historical results (previous algorithm, inflated baseline)

5-repetition median at 16 SIMD robots / 1024 CUDA robots, against Pinocchio's
`Convention::WORLD` CRBA (see the Update above for why that baseline was inflated):

| Model / pose | CPU (ns/robot) | SIMD, 16 robots (ns/robot) | CUDA f64, 1024 robots (ns/robot) | Pinocchio WORLD (ns/robot) | Pinocchio/Articulus CPU |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 435.54 | 243.13 | 73.33 | 474.01 | 1.09x |
| A1 / neutral | 677.62 | 374.15 | 84.00 | 872.60 | 1.29x |
| G1 / neutral | 1521.14 | 998.49 | 215.80 | 1739.44 | 1.14x |
| Go2 / neutral | 675.65 | 370.28 | 85.13 | 872.32 | 1.29x |
| Panda / neutral | 617.70 | 335.86 | 82.73 | 635.47 | 1.03x |
| Talos / neutral | 3677.99 | 3073.01 | 527.53 | 3493.83 | 0.95x |

The old headline ("Articulus CPU beats Pinocchio on 5 of 6 models, up from losing on
every model") was a statement about the *previous* algorithm against the WORLD
baseline. The test suite passed then and passes now, including the CRBA-specific
tests added for that work (a branching model and a 20-deep chain), a CUDA test
against the CPU scalar backend on a revolute+SO(3)+SE(3) chain, and a new
fixed-joint-mid-chain check.

## What was ruled out

- **Cache misses / branch mispredictions**: `perf stat` showed <0.1% miss
  rates for both Articulus and Pinocchio. Not the cause.
- **`apply_force_to_parent`'s implementation**: a hand-fused rewrite
  (computing $E^Tv$ directly instead of materializing `E.transpose()`
  first) measured identically to the original, confirming GCC already
  generates near-optimal code for it. `Xup` is generically dense for real
  URDF joints regardless of axis alignment (the fixed parent-to-joint offset
  from the URDF is essentially never axis-aligned), so there is no structural
  sparsity to exploit here.
- **A symmetry-exploiting composite-inertia accumulate** (21 unique entries +
  mirror, instead of a dense 36-element add): measured **slower** (457ns vs
  316ns on Panda). Confirms a design choice the project had already made
  elsewhere (see the `subtract_rank_one` comment in `spatial/matrix6.hpp`:
  dense beats sparse here because the dense loop auto-vectorizes and the
  sparse one does not).

## How CRBA gets there

Four techniques, all in the shared `detail::algorithm_core::crba_*`/
`fill_mass_matrix_*` core (`detail/core/crba.hpp`), so scalar, SIMD, and CUDA
share the same math through one `Context` interface rather than three
separate ports.

**Ancestor-walk bookkeeping.** The ancestor walk re-derived the parent's
`v_index` and joint dimension from `parent(child)` at every step - two extra,
*dependent* lookups (you need `parent(child)`'s result before you can index
into `velocity_index`/`joint_dimension` with it). `parent_v_index`/
`parent_dimension` arrays, precomputed once per body at `Model` build time and
indexed directly by the *child* (known from the previous loop iteration, not
dependent on the current one), remove that dependency chain. Small but real:
618ns -> 597ns median on Panda, measured back-to-back in the same process.

**`SubspaceKind`: exploit that every joint subspace is half-zero.** Every
joint type in this library except `ScrewJoint` has each `motion_subspace()`
column purely angular *or* purely linear, never both - true regardless of
axis direction (not just X/Y/Z-aligned axes, unlike the existing
`AxisKind`). Classified once per `(body, column)` at model-build time
  (`SubspaceKind` in `spatial/motion.hpp`) and used to skip the always-zero half
  of both the $F=I_cS$ multiply and the dot products in CRBA's diagonal
block and ancestor walk (`inertia_mul_typed`/`rigid_inertia_mul_typed`/
`motion_force_dot_typed`).

**A compact composite inertia instead of a dense 6x6.** CRBA's composite
inertia is always a physical rigid-body inertia (a composite of real links
has a mass, a center of mass, and an inertia about that center, same as any
single link) - it never needs the general 6x6 operator ABA's articulated-body
inertia does. Keeping it in `SpatialInertia`'s compact mass/center/inertia_com
form (~13 elements) instead of the general `SpatialMatrix6` (36 elements,
reusing ABA's own storage and transform) is both smaller and, combined with
`SubspaceKind`, cheaper to project through `rigid_inertia_mul_typed`.

**Two fill strategies, chosen per backend.** With the composite inertia
compact, two ways to fill the mass matrix from it are both available:

- `crba_rigid` / `fill_mass_matrix_rigid`: the ancestor walk, with the
  compact inertia. Every descendant still walks all the way to the root
  independently. Used by **SIMD and CUDA**.
- `crba_subtree` / `fill_mass_matrix_subtree`: a Pinocchio-style Fcrb
  accumulation. Every body's force columns for its *entire* subtree are
  accumulated into it once (from its children, each already merged one level
  up) and filled in one contiguous pass, instead of every descendant
  separately walking past it. The column bookkeeping (which global velocity
  columns fall in which body's subtree) is model-level and precomputed once,
  in `Workspace`'s constructor (`crba_subtree_column_offset`/`_columns`/
  `_local_column`), not per call. Used by **CPU scalar**.

SIMD and CUDA both already parallelize across whole independent robots, so
the throughput problem `crba_subtree` solves for a single robot is already
solved for them a different way - confirmed, not just assumed, by the SIMD
experiment below. The CUDA port (this session, uncommitted) wired
`crba_composite_inertia` storage into `BatchWorkspaceView`/`Batch`
(`SpatialInertia<T>`, one per body per robot) and pointed `crba_kernel` at
`crba_rigid`; `src/cuda/crba.cu` previously called the original ancestor walk
over the general `SpatialMatrix6`, so the CUDA numbers above are entirely new
- CUDA had not picked up any of the CPU/SIMD work before this session.

## Explored but not adopted

Two further ideas, both implemented and correctness-tested (full 9-target
suite passes for each), neither kept.

### SIMD: `crba_subtree` instead of `crba_rigid`

Hypothesis: since `crba_subtree` helped CPU scalar substantially, and SIMD's
own numbers above are proportionally weaker on the deepest trees (G1, Talos)
than on the shallower ones - exactly where `crba_subtree`'s "fill each body's
whole subtree row in one contiguous pass" should matter most - porting it to
SIMD (packing the subtree-force scratch across robots the same way every
other per-body quantity there already is) should help similarly. Result was a
genuine, repeatable trade-off, not a win (confirmed across two runs):

| Model / pose | `crba_rigid` (kept) | `crba_subtree` (tried) | Change |
|---|---:|---:|---:|
| Arm / neutral | 254.81 | 219.56 | -13.8% |
| A1 / neutral | 378.14 | 368.65 | -2.5% |
| G1 / neutral | 1098.64 | 1062.12 | -3.3% |
| Go2 / neutral | 401.83 | 364.67 | -9.2% |
| Panda / neutral | 339.73 | 308.63 | -9.1% |
| Talos / neutral | 3409.29 | 3521.51 | **+3.3% (worse)** |

A modest win on 5 of 6 models, but a small, repeatable *regression* on
Talos - the deepest tree and otherwise the hardest case in this note. Likely
explanation (not confirmed with `perf`): SIMD keeps `Width` robots' worth of
subtree-force scratch resident per body, not one robot's worth the way CPU
scalar does; for Talos's near-root bodies (largest subtree column counts, by
construction) that packed working set is the largest in the whole benchmark
set, plausibly large enough to erode the redundant-work savings the way CPU
scalar's smaller per-robot version does not. Reverted in full, including the
now-unused subtree storage it would have needed in `simd::Workspace`, rather
than leave unused plumbing in place.

This result is also why a CUDA port of `crba_subtree` was not attempted:
CUDA is more bandwidth-bound than SIMD, and would multiply the same per-body
subtree-force buffer by a batch size roughly 128x larger (4096 vs 32), so the
mechanism that made SIMD's version a net loss on the hardest case would very
likely cost more on CUDA, not less. This is a prediction, not a measurement -
flagged explicitly as exactly that, since the reasoning below turned out to
predict the wrong fix once actually tested.

### A denser composite-inertia accumulator (`SpatialMatrix6`)

Hypothesis: `SpatialInertia`'s `operator+=` (needed because two composite
inertias with different centers of mass cannot be added directly - both must
be shifted to a common reference point, combined, and shifted back to the new
combined center) does real work - roughly 40-50 multiplies - on every tree
edge, while the physically-equivalent `SpatialMatrix6` representation is
directly additive with zero multiplies because both operands are already
expressed about the same origin. Tried keeping the tree walk in
`SpatialMatrix6` (using ABA's already-proven `transform_symmetric_to_parent`)
and extracting the compact (mass, center, inertia_com) form back out only
once per body - not once per edge - right before `rigid_inertia_mul_typed`
needs it (added `SpatialMatrix6::to_rigid_inertia()`, the exact inverse of the
existing `from_inertia()`). Measured:

| Model / pose | `SpatialInertia` accumulator (kept) | `SpatialMatrix6` accumulator (tried) | Change |
|---|---:|---:|---:|
| Arm / neutral | 443.14 | 579.74 | +30.8% |
| A1 / neutral | 681.21 | 894.44 | +31.3% |
| G1 / neutral | 1440.35 | 1879.98 | +30.5% |
| Go2 / neutral | 670.59 | 882.51 | +31.6% |
| Panda / neutral | 614.90 | 765.42 | +24.5% |
| Talos / neutral | 3541.59 | 4625.30 | +30.6% |

A consistent ~25-32% *regression*, not an improvement, across every model.
The arithmetic-operation count analysis behind the hypothesis was not wrong,
but incomplete: `SpatialMatrix6` is 36 elements (288 bytes for `double`)
against `SpatialInertia`'s 13 (104 bytes), and moving 2.75x more data through
the tree walk on every edge cost more than the multiplies saved on the add.
Reverted in full (the accumulator type, `to_rigid_inertia()`, and the
`SpatialInertia::operator+=`/`transform_to_parent` it would have made dead
code) rather than kept as an option nobody should reach for.

Both explored-and-rejected ideas here, and the ruled-out symmetric-accumulate
idea above, point at the same thing: on this codebase, whole-approach costs
(how much data moves, how much redundant work happens) have dominated
per-operation costs (instruction count, multiply count) every time either has
actually been isolated and measured, not just estimated.

## What remains open

- **World-frame CRBA on CUDA.** Done for SIMD; on CUDA the world-frame version lost
  to the ancestor walk because of global-memory traffic for per-thread world
  transforms. A shared-memory or register-resident variant is untried.
- **The older per-depth-step instruction gap.** A star-vs-chain `perf`
  experiment measured 8.56x more instructions per depth-step for Articulus's
  local-frame ancestor walk than for Pinocchio's (160 vs 19; IPC 3.3 vs 2.9). That
  is the cost of transforming every column at every ancestor; the world-frame
  algorithm removes that step altogether rather than making it denser, and the
  `EIGEN_DONT_VECTORIZE` experiment above shows Pinocchio's edge on CRBA was never
  Eigen SIMD.

## Reproducing

```sh
# Correctness (mirrors the existing test targets)
cmake --build <build-dir> --target articulus_core_tests articulus_simd_tests articulus_cuda_tests
ctest --test-dir <build-dir>

# Performance, single ad hoc run (a quick spot check, not what the tables above use)
./articulus_benchmarks --family dynamics --filter CRBA --model all --pose neutral --robots 32 \
    --warmup 3000 --iterations 30000
./articulus_cuda_benchmarks --family dynamics --filter CRBA --model all --pose neutral \
    --robots 4096 --precision double

# Performance, repetition median (the table in the "Update" section used 7 reps at
# the script's defaults: 32 SIMD robots, 4096 CUDA robots)
scripts/benchmarks/run_benchmarks.sh --build-dir <build-dir> --out <results-dir> --reps 7
scripts/benchmarks/make_tables.py --results <results-dir> --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex
```

Both benchmark builds need `-DARTICULUS_BUILD_BENCHMARKS=ON
-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` (and `-DARTICULUS_BUILD_CUDA=ON` for
the CUDA rows). A single ad hoc run is fine for a quick sanity check but is
not reliable enough to draw a conclusion from directly, especially for
differences smaller than the ~20% median run-to-run spread
[benchmarks.md](benchmarks.md) documents for these cells.

The star-vs-chain depth-isolation experiment and the `perf`-based instruction
counting were done with standalone scratch programs, not part of the
repository.

To reproduce the "Explored but not adopted" comparisons: at the time of that experiment, SIMD's choice
between `crba_rigid` and `crba_subtree` was the one call in
`include/articulus/algorithm/simd/crba.hpp`'s `crba_impl`. Since the world-frame algorithm landed (see the
"Update" section above), that call site unconditionally calls `crba_world` instead, so reproducing the
`crba_rigid`-vs-`crba_subtree` table now needs both the subtree-storage plumbing in
`batch/simd/workspace.hpp` and `algorithm/simd/detail/dynamics_context.hpp` (re-added first - it was reverted
along with the algorithm choice) and a `crba_rigid` call site re-added alongside `crba_world`. The
`SpatialMatrix6`-accumulator attempt is not reproducible from a
single call site the same way; it touched
`accumulate_composite_rigid_body_inertia` and `fill_mass_matrix_subtree`/
`fill_mass_matrix_rigid` in `detail/core/crba.hpp`, the `crba_composite_inertia`
storage type in `algorithm/workspace.hpp`/`algorithm/detail/dynamics_context.hpp`,
and added `SpatialMatrix6::to_rigid_inertia()` - all reverted in full.
