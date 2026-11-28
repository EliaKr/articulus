# 20. Zero-copy SIMD batches

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/20_zero_copy_simd.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/20_zero_copy_simd.py){ .md-button }

## The big picture

A control loop on many robots: every step, the application computes the torques (a damping controller,
$\boldsymbol{\tau} = -k_d \boldsymbol{v}$), the library computes the accelerations with ABA, and the state advances by one
semi-implicit Euler step. The example runs that loop several ways, from copying the state into and out of
a batch at every step to copying nothing, checks that every way gives the same trajectory, and times them.

| Way | C++ | Python | Copies per step |
|---|---|---|---|
| 1 | `simd::Batch` with `upload_*` and `download_*` | column slices of one `(N, nq + nv)` array | the state, 4 times / every input, at every call |
| 2 | the `simd::Batch`'s own arrays (`q_data()`, `tau_data()`, ...) | separate C-contiguous arrays | none |
| 3 | a `simd::BatchView` over the application's `BatchState` | the same, with `batch.step` | none |
| 4 | the `Workspace` overloads, with the fused `simd::step` | | none, one pass |

## Walkthrough

**C++, way 1:** the application keeps its own state and copies it around every library call. On the CPU,
`upload_*` and `download_*` are plain memory copies, into storage sized when the batch was built:

```cpp
batch.upload_state(app); // q, v, a: copy in
batch.upload_tau(app); // tau: copy in
simd::aba(model, batch);
batch.download_accelerations(app); // a: copy out
```

**C++, ways 2 and 3:** the same algorithms on memory that is never copied. Either the batch's own arrays are
the application's state, or a `BatchView` borrows the application's:

```cpp
damping_controller(resident.v_data(), resident.tau_data(), nv_all, kd);
simd::aba(model, resident); // reads q, v, tau and writes a, all in the batch

simd::BatchView<double> view(model, workspace, app_view); // borrows app_view.q, .v, .a, .tau
simd::aba(model, view);
```

**C++, way 4:** `simd::step` fuses ABA and the Euler step, and writes `q` and `v` in place:

```cpp
simd::step(model, workspace, q, v, tau, dt, q, v);
```

**Python:** the batch functions read an input in place when it is a C-contiguous array of the model's
dtype. A column slice of a larger array is not, so every call copies it first:

```python
x = np.concatenate([q0, v0], axis=1)
q, v = x[:, :nq], x[:, nq:]                  # strided views: copied at every call
a = batch.aba(ws, q, v, tau)
```

## What to keep in mind

- **The copies matter most with threads.** On one thread ABA dominates and the copies cost a few percent;
  with one thread per core the algorithm runs several times faster but the copies do not, and they cost
  about a quarter of the step (Go2, 1,024 robots, 8 cores).
- **The four ways give identical trajectories** (the fused step to rounding), so choosing between them is
  only about memory ownership and copies.
- **`simd::Batch`'s `upload_*`/`download_*`** exist so that the same code can drive a CUDA batch. On
  the CPU, prefer the batch's arrays, a `BatchView`, or the `Workspace` overloads.
- **Python outputs are always new arrays:** the batch functions take no `out=`. What you control is the
  inputs.

See [SIMD batches: copies](../guides/simd.md#copies-and-how-to-avoid-them).

## Options

`--robot go2|a1|g1|talos|panda`, `--robots N`, `--threads N` (`0`, the default, is one per physical
core), `--steps N`, `--repetitions N`.

## Try it

```sh
./articulus_example_20_zero_copy_simd --threads 1
./articulus_example_20_zero_copy_simd --threads 0 --robot g1 --robots 4096
python 20_zero_copy_simd.py --threads 0
```
