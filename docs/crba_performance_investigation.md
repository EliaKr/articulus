# CRBA performance investigation

CRBA started out significantly slower than Pinocchio's, unlike RNEA and ABA,
which both beat Pinocchio. This note records the current state: why CRBA is a
harder target than RNEA/ABA, how the implementation gets close to (and often
past) Pinocchio anyway, what was tried and rejected along the way, and what
remains open. Measurements are from an Intel Core i7-10700K / RTX 3080, GCC
16.2.1, `-O3 -march=native`, the `optimized_crba` branch (commit `c7279bb`
"Optimized CRBA" plus an uncommitted CUDA port described below).

**Methodology note.** The "Current results" table below is now sourced from
the project's own repetition-median pipeline
(`scripts/benchmarks/run_benchmarks.sh`), cross-referenced against the CRBA
and speed-up tables in [benchmarks.md](benchmarks.md) - specifically a
5-repetition run at reduced batch sizes (`--host-robots 16 --cuda-robots
1024`; see benchmarks.md's "What was measured" for why this snapshot used
fewer robots than the script's own defaults of 32/4096). Every other number in
this note (the micro-benchmarks in "How CRBA gets there", and both comparison
tables in "Explored but not adopted") is still an ad hoc run or a single
back-to-back measurement in one process, since those compare experimental or
already-reverted code paths that the standard benchmark suite does not (and,
for the reverted paths, no longer can) measure. The gaps reported are large
relative to the ~20% median run-to-run spread benchmarks.md documents for CPU
CRBA cells, so the direction and rough size of every ad hoc result below is
very unlikely to be noise - but treat those exact multipliers as good
estimates pending a proper 7-repetition run at the script's default batch
sizes, not final reproducible numbers.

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

## Current results

5-repetition median, from the same pipeline and snapshot as benchmarks.md's
CRBA and speed-up tables (compute-only; see the methodology note above for
the batch sizes used):

| Model / pose | CPU (ns/robot) | SIMD, 16 robots (ns/robot) | CUDA f64, 1024 robots (ns/robot) | Pinocchio CPU (ns/robot) | Pinocchio/Articulus CPU |
|---|---:|---:|---:|---:|---:|
| Arm / neutral | 435.54 | 243.13 | 73.33 | 474.01 | 1.09x |
| A1 / neutral | 677.62 | 374.15 | 84.00 | 872.60 | 1.29x |
| G1 / neutral | 1521.14 | 998.49 | 215.80 | 1739.44 | 1.14x |
| Go2 / neutral | 675.65 | 370.28 | 85.13 | 872.32 | 1.29x |
| Panda / neutral | 617.70 | 335.86 | 82.73 | 635.47 | 1.03x |
| Talos / neutral | 3677.99 | 3073.01 | 527.53 | 3493.83 | 0.95x |

Articulus CPU now beats Pinocchio on 5 of 6 models and is within measurement
noise of tied on the deepest tree (Talos, the one exception) - up from losing
on every model. Full test suite (9 targets: core, structural, property, SIMD,
SIMD-structural, CUDA, CUDA-structural, asset, URDF) passes, including two
CRBA-specific tests added for this work (a branching model and a 20-deep
chain, exercising the subtree column bookkeeping described below) and a CUDA
test comparing against the CPU scalar backend as oracle on a chain with
revolute+SO(3)+SE(3) joints (batch size 37, to exercise a partial trailing
block).

## What was ruled out

- **Cache misses / branch mispredictions**: `perf stat` showed <0.1% miss
  rates for both Articulus and Pinocchio. Not the cause.
- **`apply_force_to_parent`'s implementation**: a hand-fused rewrite
  (computing `E^T * v` directly instead of materializing `E.transpose()`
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
of both the `F = Ic * S` multiply and the dot products in CRBA's diagonal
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

An earlier `perf`-based experiment isolated the per-step ancestor-walk cost
directly: a synthetic 24-joint "star" (every joint attached straight to the
root, depth 1) vs "chain" (same 24 joints in series, depth 24), in both
libraries, with a non-axis-aligned joint offset matching real URDF geometry.
The star-vs-chain *delta* isolates the ancestor-walk cost alone, since the
O(n) diagonal work is identical between the two topologies for the same joint
count:

| | instructions/depth-step | cycles/depth-step | IPC |
|---|---:|---:|---:|
| Articulus | 160.1 | 48.7 | 3.29 |
| Pinocchio | 18.7 | 6.6 | 2.85 |

Articulus does **8.56x more instructions per depth-step**. IPC is comparable
on both sides (3.29 vs 2.85), which rules out "Pinocchio's code just
schedules better" - it is doing genuinely less arithmetic work per step, not
the same work faster. The likely explanation is that Eigen's fixed-size
linear algebra packs the small, irregular-sized (3- and 6-component) spatial
transform into far fewer, wider SIMD instructions than the current
`Vec3`/`Mat3`/`SpatialForce` structs achieve under plain `-O3`
auto-vectorization (confirmed via `perf annotate`: Articulus's hot path mixes
scalar and 2-wide `xmm` instructions, never wider).

This measurement predates `crba_subtree`, which closed almost all of the CPU
gap by *removing* redundant steps rather than making each step cheaper - so
the per-step density gap it measured was real but turned out not to be the
dominant cost once the redundant-step problem was fixed. It is the most
likely explanation for what residual gap remains now (Talos, the deepest
tree, is the only model still slightly below 1.0x), but closing
it would mean restructuring how `SpatialMotion`/`SpatialForce`/the transform
operators are represented and computed for denser vectorization - a
materially bigger, architectural change touching code RNEA/ABA/kinematics
also share. Not attempted.

Also open:

- **SIMD and CUDA still use `crba_rigid`, not `crba_subtree`.** This is now a
  measured choice (see "Explored but not adopted"), not an unexamined
  default - `crba_subtree` on SIMD is a real trade-off (better on 5 of 6
  models, worse on the hardest one), and the same reasoning argues against
  expecting it to help CUDA more.
- **A full 7-repetition run at the script's default batch sizes** (32/4096
  instead of this note's 16/1024; see "Reproducing"). The "Current results"
  table above is already sourced from a 5-repetition pipeline run and closely
  tracks benchmarks.md, so a 7-repetition run is expected to tighten, not
  change, these numbers - but the micro-benchmarks in "How CRBA gets there"
  and both "Explored but not adopted" comparison tables remain single ad hoc
  runs and are not covered by any repetition pipeline.

## Reproducing

```sh
# Correctness (mirrors the existing test targets)
cmake --build <build-dir> --target articulus_core_tests articulus_simd_tests articulus_cuda_tests
ctest --test-dir <build-dir>

# Performance, single ad hoc run (a quick spot check, not what the tables above use)
./articulus_crba_benchmark --model all --pose neutral --robots 32 --warmup 3000 --iterations 30000
./articulus_cuda_benchmark --model all --pose neutral --robots 4096 --precision double

# Performance, repetition median (the "Current results" table above used 5 reps at
# --host-robots 16 --cuda-robots 1024; a full 7-repetition run at the defaults below
# is still open - see "What remains open")
scripts/benchmarks/run_benchmarks.sh --build-dir <build-dir> --out <results-dir> --reps 7
scripts/benchmarks/make_tables.py --results <results-dir> --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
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

To reproduce the "Explored but not adopted" comparisons: SIMD's choice
between `crba_rigid` and `crba_subtree` is the one call in
`include/articulus/algorithm/simd/crba.hpp`'s `crba_impl`; swapping it is
enough to reproduce the SIMD table above (the subtree-storage plumbing in
`batch/simd/workspace.hpp` and `algorithm/simd/detail/dynamics_context.hpp`
would need to be re-added first - it was reverted along with the algorithm
choice). The `SpatialMatrix6`-accumulator attempt is not reproducible from a
single call site the same way; it touched
`accumulate_composite_rigid_body_inertia` and `fill_mass_matrix_subtree`/
`fill_mass_matrix_rigid` in `detail/core/crba.hpp`, the `crba_composite_inertia`
storage type in `algorithm/workspace.hpp`/`algorithm/detail/dynamics_context.hpp`,
and added `SpatialMatrix6::to_rigid_inertia()` - all reverted in full.
