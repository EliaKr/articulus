# 08 — simd_batch

N robots at once, packed into SIMD lanes: `simd::rnea`/`simd::aba`/`simd::crba` run the same
algorithms as the scalar API, but on `Width` independent robots per register. Correctness is checked
against the scalar algorithms; speed is checked against a scalar loop.

## What it demonstrates

The batch state layout (coordinate-major: `q[coordinate * N + robot]`), the `Batch` façade's
upload/download pattern, and that packing robots into SIMD lanes is both correct and fast.

## Walkthrough

1. **State layout.** `random_states` (both languages) builds a `BatchState`/dict of `(coordinate, N)`
   arrays — the *last* axis is the batch, so one SIMD register loads contiguous values across robots
   for one coordinate.
2. **Upload once, run several algorithms.** `batch.upload_state(state)` is a host-to-host copy into
   the batch's packed storage; `simd::rnea`, `simd::crba`, `simd::frame_jacobian` then each read it
   without any further copying.
3. **Correctness against the scalar path.** Three sample robots (first, middle, last — chosen to
   catch an off-by-one at a SIMD-group boundary) are extracted from the batch and compared against
   `rnea`/`crba`/`frame_jacobian` called on that one robot's own state.
4. **A round trip.** `simd::aba` reads the batch's resident `q`, `v`, and the `tau` that `simd::rnea`
   just wrote, and must reproduce the original `a` for every robot — the same ABA/RNEA identity as
   example 01, now checked batch-wide.
5. **Speed.** A scalar loop over up to 256 robots (capped, so the baseline measurement itself doesn't
   dominate the run) is timed against `simd::rnea`/`simd::aba` on the full batch, per-robot.

## Output

Robot/SIMD-width/thread-count header, then per-robot timings and the speedup ratio.

## Checks

The three sampled robots' RNEA/CRBA/Jacobian match the scalar algorithms to `1e-9`, and the ABA/RNEA
round trip matches to `1e-7` for every robot in the batch (not just the three samples).

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--threads N` (`0` = hardware concurrency),
`--frame NAME`, `--repetitions N`.

## Try it

```sh
./articulus_example_08_simd_batch --robot panda --threads 2 --robots 100
```

`100` robots on a wider-than-100 thread split, or a batch size that is not a multiple of the SIMD
width, exercises the tail-lane handling (`docs/usage.md`'s "Allocation, memory, and batch size")
without needing a dedicated test binary.
