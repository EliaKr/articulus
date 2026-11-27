# 8. SIMD batch

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/08_simd_batch.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/08_simd_batch.py){ .md-button }

## The big picture

The point is to run the same algorithms on many robots at once by packing them into SIMD lanes,
and to prove two things about doing so: the packed result is identical to running the scalar API in
a loop, and it's actually faster. The file is structured around that proof — upload a batch of
random states once, run the batched algorithms, pull three sample robots back out and compare them
against the scalar functions, then time the batch against an equivalent scalar loop.

## Walkthrough

`random_states` builds a `BatchState` in the batch layout: robot-major, the batch is the *first*
axis, and each robot's block is exactly what the scalar functions read. The SIMD workspace packs
several robots into each register internally:

```cpp
const BatchState<double> state = random_states(model, robots, 1);
simd::Batch<double> batch(model, robots, threads);
batch.upload_state(state);
```

> **`simd::Batch<T>(model, robots, threads)`** — owns the packed state and workspace for `robots`
> independent robots; `threads` controls how many worker threads split the packed groups (`1` =
> serial, `0` = one per physical core). **`Batch::upload_state(state)`** — a host-to-host copy of
> the plain `BatchState` into the batch's own state (same layout); after this call the batch, not
> `state`, is what the algorithms below read.

Three algorithms are run back to back on the already-uploaded batch, each writing into the batch's
own storage or a caller-provided buffer:

```cpp
simd::rnea(model, batch);                      // tau = RNEA(q, v, a) for every robot
batch.download_tau(result);
simd::crba(model, batch, M.data());             // mass matrices, row-major, one per robot
simd::frame_jacobian(model, batch, frame);      // Jacobians (in the local frame) of one frame
batch.download_jacobian(J);
```

> **`simd::rnea(model, batch)`** / **`simd::crba(model, batch, M)`** / **`simd::frame_jacobian(model,
> batch, frame)`** — the batched counterparts of the scalar `rnea`/`crba`/`frame_jacobian`, each
> processing every robot in the batch with packed SIMD arithmetic. `Batch::download_tau`/
> `download_jacobian` copy the requested result back into a plain host array/`BatchState`.

Correctness is checked by extracting three sample robots (first, middle, last — chosen to catch an
off-by-one at a SIMD-group boundary) and comparing them to the scalar algorithms called on that one
robot's own state:

```cpp
for (const int sample : { 0, robots / 2, robots - 1 }) {
    const Reference reference = scalar_reference(model, workspace, state, sample, frame);
    worst = std::max(worst, worst_error(reference, result.tau, M, J, sample));
}
```

Then the same $\mathrm{ABA}(\boldsymbol{q},\boldsymbol{v},\mathrm{RNEA}(\boldsymbol{q},\boldsymbol{v},\boldsymbol{a})) = \boldsymbol{a}$ identity from example 01 — both sides of
$\dot{\boldsymbol{v}} = \boldsymbol{M}(\boldsymbol{q})^{-1}(\boldsymbol{\tau}-\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v}))$ and $\boldsymbol{\tau} = \boldsymbol{M}(\boldsymbol{q})\boldsymbol{a}+\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$ composing back to `a` — is run
batch-wide: `simd::aba` reads the batch's resident `q`, `v`, and the `tau` that `simd::rnea` just
wrote there, and must reproduce the original `a` for *every* robot, not just the three samples. The
identity itself has nothing to do with SIMD; what's actually being tested here is that packing
several robots' states into one register and running the recursion lane-wise doesn't perturb the
per-lane arithmetic at all.

```cpp
simd::aba(model, batch);
batch.download_accelerations(result);
```

Finally, speed is measured against a scalar loop over up to 256 robots (capped, so the baseline
measurement itself doesn't dominate the timed run) — the comparison that actually justifies using
the batched API in the first place:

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

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--threads N` (`0` = one per physical core),
`--frame NAME`, `--repetitions N`.

## Try it

```sh
./articulus_example_08_simd_batch --robot panda --threads 2 --robots 100
```

A batch size that is not a multiple of the SIMD width exercises the tail-lane handling
([SIMD batches: allocation, memory, and batch size](../guides/simd.md#allocation-memory-and-batch-size)) without a dedicated test binary.
