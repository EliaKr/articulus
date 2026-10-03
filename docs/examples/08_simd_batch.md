# 08 — simd_batch

N robots at once, packed into SIMD lanes: `simd::rnea`/`simd::aba`/`simd::crba` run the same
algorithms as the scalar API on `Width` independent robots per register. Snippets below are C++; the
Python port is a line-for-line translation.

## Walkthrough

`random_states` builds a `BatchState` in coordinate-major layout — the batch is the *last* axis, so
one SIMD register loads contiguous values across robots for one coordinate:

```cpp
const BatchState<double> state = random_states(model, robots, 1);
simd::Batch<double> batch(model, robots, threads);
batch.upload_state(state);
```

`upload_state` is the only host-to-host copy into the batch's packed storage; everything after this
reads the batch directly, without further copying:

```cpp
simd::rnea(model, batch);                      // tau = RNEA(q, v, a) for every robot
batch.download_tau(result);
simd::crba(model, batch, M.data());             // mass matrices, row-major, robot fastest
simd::frame_jacobian(model, batch, frame);      // Jacobians (in the local frame) of one frame
batch.download_jacobian(J);
```

Three sample robots (first, middle, last — chosen to catch an off-by-one at a SIMD-group boundary)
are extracted from the batch and compared against the scalar algorithms called on that one robot's
own state:

```cpp
for (const int sample : { 0, robots / 2, robots - 1 }) {
    const Reference reference = scalar_reference(model, workspace, state, sample, frame);
    worst = std::max(worst, worst_error(reference, result.tau, M, J, robots, sample));
}
```

`simd::aba` reads the batch's resident `q`, `v`, and the `tau` that `simd::rnea` just wrote — the
same `ABA(RNEA(a)) = a` round trip as example 01, now exercised batch-wide:

```cpp
simd::aba(model, batch);
batch.download_accelerations(result);
```

Speed is measured against a scalar loop over up to 256 robots (capped, so the baseline measurement
itself doesn't dominate the timed run):

```cpp
const auto scalar_loop = [&] {
    for (int robot_index = 0; robot_index < scalar_robots; ++robot_index) {
        ...
        rnea(model, workspace, q.data(), v.data(), a.data(), tau.data());
    }
};
const double scalar_us = microseconds(repetitions, scalar_loop) / scalar_robots;
const double batch_us = microseconds(repetitions, [&] { simd::rnea(model, batch); }) / robots;
```

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--threads N` (`0` = hardware concurrency),
`--frame NAME`, `--repetitions N`.

## Try it

```sh
./articulus_example_08_simd_batch --robot panda --threads 2 --robots 100
```

A batch size that is not a multiple of the SIMD width exercises the tail-lane handling
(`docs/usage.md`'s "Allocation, memory, and batch size") without a dedicated test binary.
