# CRBA performance investigation

CRBA was found to be significantly slower than Pinocchio's, unlike RNEA and ABA,
which both beat Pinocchio. This note records what was actually measured, what
was fixed, and what remains open. All measurements are from the same machine as
[benchmarks.md](benchmarks.md) (Intel Core i7-10700K, RTX 3080, GCC 16.2.1,
`-O3 -march=native`), git revision `e52c7b5` plus the uncommitted changes this
note describes.

## Starting point

| Model / pose | Pinocchio / Articulus CPU (compute) |
|---|---:|
| Arm / neutral | 0.64x |
| A1 / neutral | 0.84x |
| G1 / neutral | 0.69x |
| Go2 / neutral | 0.85x |
| Panda / neutral | 0.60x |
| Talos / neutral | 0.54x |

Below 1.0x means Pinocchio was faster. For comparison, RNEA and ABA are
1.4x-2.1x *faster* than Pinocchio across the same models (see
[benchmarks.md](benchmarks.md)).

These "before" figures are single-run measurements taken during profiling,
kept here only to motivate the investigation; they are not repeated
measurements and small differences between them should not be read as
significant. Every number from "Net effect" onward is the 7-repetition
median from the project's standard benchmark pipeline instead.

## Why RNEA/ABA and CRBA behave differently: complexity, not just implementation

RNEA and ABA are **O(n)**: one forward sweep and one backward sweep, each body
visited exactly once, independent of tree shape. CRBA is **O(n·depth)**: for
every body, filling its row/column of the mass matrix requires walking all the
way up to the root, transforming its accumulated force through every ancestor's
joint transform on the way. For a chain of depth *d* this is roughly *n·d/2*
transform-and-accumulate steps instead of *n*. This is inherent to Featherstone's
CRBA recursion and holds for both libraries equally - it isn't an implementation
gap by itself, but it means CRBA amplifies any *per-step* difference between the
two libraries far more than RNEA/ABA do, since the same per-step cost is paid
many more times.

This predicts the gap should track tree depth, not DOF count - confirmed
against the starting numbers above:

| Model | max depth | Pinocchio/Articulus |
|---|---:|---:|
| Go2 | 3 | 0.85x |
| A1 | 3 | 0.84x |
| G1 | 6 | 0.69x |
| Arm | 7 | 0.64x |
| Panda | 8 | 0.60x |
| Talos | 11 | 0.54x |

Nearly monotonic in depth. Panda has fewer DOF than G1 but is deeper, and loses
more - consistent with an O(n·depth) effect, not something correlated with
model size.

## What was ruled out

- **Cache misses / branch mispredictions**: `perf stat` showed <0.1% miss rates
  for both Articulus and Pinocchio. Not the cause.
- **`apply_force_to_parent`'s implementation**: a hand-fused rewrite (computing
  `E^T * v` directly instead of materializing `E.transpose()` first) measured
  identically to the original, confirming GCC already generates near-optimal
  code for it. `Xup` is generically dense for real URDF joints regardless of
  axis alignment (the fixed parent-to-joint offset from the URDF is essentially
  never axis-aligned), so there is no structural sparsity to exploit here.
- **`accumulate_composite_inertia`**: isolated `perf` profiling showed no single
  hot line (spread evenly, max 2.84% of samples). It is the project's existing
  symmetry-optimized formulation, shared verbatim with ABA's backward pass -
  and ABA already beats Pinocchio, so this code is not inherently uncompetitive.
  A plausible-looking alternative (a symmetry-exploiting accumulate: 21 unique
  entries + mirror, instead of the current dense 36-element add) was
  implemented and measured head-to-head: **slower** (457ns vs 316ns on Panda).
  This empirically confirms a design choice the project had already made
  elsewhere (see the `subtract_rank_one` comment in `spatial/matrix6.hpp`:
  dense beats sparse here because the dense loop auto-vectorizes and the
  sparse one does not) - now confirmed for this function too, not just assumed.

## What was fixed

### 1. Ancestor-walk bookkeeping (small, real win)

`fill_mass_matrix`'s ancestor walk re-derived the parent's `v_index` and
joint dimension from `parent(child)` at every step - two extra, *dependent*
lookups (you need `parent(child)`'s result before you can index into
`velocity_index`/`joint_dimension` with it). Added `parent_v_index`/
`parent_dimension` arrays, precomputed once per body at `Model` build time and
indexed directly by the *child* (known from the previous loop iteration, not
dependent on the current one). Measured back-to-back, interleaved, same
process (Panda): 618ns -> 597ns median, ~3%.

### 2. `SubspaceKind`: exploit that every joint subspace is half-zero

Every joint type in this library except `ScrewJoint` has each
`motion_subspace()` column purely angular *or* purely linear, never both -
true regardless of axis direction (not just X/Y/Z-aligned axes, unlike the
existing `AxisKind`). Classified this once per `(body, column)` at model-build
time (`SubspaceKind` in `spatial/motion.hpp`) and used it to skip the
always-zero half of both the `F = Ic * S` multiply and the dot products in
CRBA's diagonal block and ancestor walk (`inertia_mul_typed`/
`motion_force_dot_typed` in `detail/core/crba.hpp`).

Measured via `perf stat` on an isolated tight loop (Panda, 8M iterations):

| | instructions/call | cycles/call | ratio to Pinocchio (instr / cycles) |
|---|---:|---:|---|
| Before fix 1 | 15027 | 4771 | 2.30x / 1.65x |
| After fixes 1+2 | 13763 | 4324 | 2.11x / 1.49x |
| Pinocchio | 6536 | 2898 | - |

### Net effect

The "before" column is a single-run measurement taken during profiling (kept
here only for rough context - see the caveat below). The "after" column, and
every other number from this point on in this note, is the **median of the
project's standard 7-repetition benchmark pipeline**
(`scripts/benchmarks/run_benchmarks.sh --reps 7` +
`scripts/benchmarks/make_tables.py`, the same run that produced
[benchmarks.md](benchmarks.md)'s CRBA table), not a single-shot run. An
earlier version of this table claimed Articulus won on Go2 (1.04x) based on
comparing two separate single-run measurements taken minutes apart under
normal desktop load; a 7-repetition re-measurement showed that was noise, not
a real result - Pinocchio is still faster on Go2, as it is everywhere else.
That is why every number below now comes from one consistent, repeated
measurement rather than mixing single-run figures.

| Model / pose | Pinocchio/Articulus, before (single run) | after (7-rep median) |
|---|---:|---:|
| Arm / neutral | 0.64x | 0.73x |
| A1 / neutral | 0.84x | 0.92x |
| G1 / neutral | 0.69x | 0.78x |
| Go2 / neutral | 0.85x | 0.93x |
| Panda / neutral | 0.60x | 0.68x |
| Talos / neutral | 0.54x | 0.60x |

Pinocchio remains faster on every model; the fixes narrowed the gap (most on
the shallower trees, least on Talos, the deepest one) but did not close it.
Both fixes live in the shared `detail::algorithm_core::crba`/`fill_mass_matrix`
core, so scalar, SIMD, and CUDA all pick them up through the same `Context`
interface - not a separate per-backend port. Current numbers, same revision,
7-repetition medians:

| Model / pose | CPU (ns/robot) | SIMD, 32 robots (ns/robot) | CUDA f64, 4096 robots (ns/robot) | Pinocchio (ns/robot) |
|---|---:|---:|---:|---:|
| Arm / neutral | 666.29 | 405.69 | 43.64 | 485.53 |
| A1 / neutral | 945.34 | 641.45 | 66.46 | 871.19 |
| G1 / neutral | 2183.63 | 1616.45 | 141.20 | 1705.17 |
| Go2 / neutral | 935.85 | 648.73 | 66.41 | 870.34 |
| Panda / neutral | 928.56 | 559.52 | 56.14 | 627.32 |
| Talos / neutral | 5702.71 | 4639.93 | 300.16 | 3435.80 |

All test suites (core, structural, property, SIMD, SIMD-structural, CUDA) pass.
Both changes were mutation-tested (a deliberately reintroduced bug in each was
confirmed to fail the test suite, then reverted) and cross-checked against an
explicit unmerged-fixed-joint-mid-walk edge case that the bookkeeping change
could plausibly have broken (an early draft did; the test caught it before it
shipped).

## What is not fixed: the remaining gap

Isolated the depth-dependent cost directly: built a synthetic 24-joint "star"
(every joint attached straight to the root, depth 1) and "chain" (same 24
joints in series, depth 24) in both libraries, with a non-axis-aligned joint
offset matching real URDF geometry. The star vs chain *delta* isolates the
ancestor-walk cost alone, since the O(n) diagonal work is identical between the
two topologies for the same joint count.

| | instructions/depth-step | cycles/depth-step | IPC |
|---|---:|---:|---:|
| Articulus | 160.1 | 48.7 | 3.29 |
| Pinocchio | 18.7 | 6.6 | 2.85 |

Articulus does **8.56x more instructions per depth-step**. IPC is comparable on
both sides (3.29 vs 2.85), which rules out "Pinocchio's code just schedules
better" - it is doing genuinely less arithmetic work per step, not the same
work faster. 18.7 instructions is too little for even one hand-written 3x3
matrix-vector product plus loads; the most likely explanation is that Eigen's
fixed-size linear algebra packs the small, irregular-sized (3- and 6-component)
spatial transform into far fewer, wider SIMD instructions than the current
`Vec3`/`Mat3`/`SpatialForce` structs achieve under plain `-O3` auto-vectorization
(confirmed via `perf annotate`: Articulus's hot path mixes scalar and 2-wide
`xmm` instructions, never wider).

This is a different class of fix than either change above: not algorithmic
(both already implement the same O(n·depth) recursion) and not exploitable
structural sparsity (ruled out for `accumulate_composite_inertia` specifically,
and `Xup` has none). It would mean restructuring how `SpatialMotion`/
`SpatialForce`/the transform operators are represented and computed for
denser vectorization - a materially bigger, more architectural change, touching
code RNEA/ABA/kinematics also share. Not attempted this round.

## Reproducing

```sh
# Correctness (mirrors the existing test targets)
cmake --build <build-dir> --target articulus_core_tests articulus_simd_tests articulus_cuda_tests
ctest --test-dir <build-dir>

# Performance, single ad hoc run (a quick spot check, not what the tables above use)
./articulus_crba_benchmark --model all --pose neutral --robots 32 --warmup 3000 --iterations 30000
./articulus_cuda_benchmark --model all --pose neutral --robots 4096 --precision double

# Performance, 7-repetition median (what every table from "Net effect" onward uses)
scripts/benchmarks/run_benchmarks.sh --build-dir <build-dir> --out <results-dir> --reps 7
scripts/benchmarks/make_tables.py --results <results-dir> --doc docs/benchmarks.md \
    --csv docs/benchmarks_data.csv --tex docs/algorithms_math/benchmark_teaser.tex
```

Both benchmark builds need `-DARTICULUS_BUILD_BENCHMARKS=ON
-DARTICULUS_BUILD_PINOCCHIO_BENCHMARKS=ON` (and `-DARTICULUS_BUILD_CUDA=ON` for
the CUDA rows). A single ad hoc run is fine for a quick sanity check, but is
not reliable enough to draw a conclusion from directly - see the "before"
caveat above, which documents exactly that mistake and how it was caught.

The star-vs-chain depth-isolation experiment and the `perf`-based instruction
counting were done with standalone scratch programs, not part of the
repository (see the methodology above to reproduce equivalent ones).
