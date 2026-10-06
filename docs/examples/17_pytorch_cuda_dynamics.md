# 17 — pytorch_cuda_dynamics {#ex17}

Python only: there is no C++ port, since PyTorch is a Python library. Doubly optional: it prints
a message and exits 0 if PyTorch is not installed (like example 15), and again if there is no
CUDA build or device for either articulus or PyTorch (like example 09).

## The big picture

Examples 15 and 16 exercised `articulus.torch`'s CPU path, which round-trips every call through
numpy into `articulus.batch`'s CPU `BatchWorkspace`. `at.aba`/`at.rnea`/`at.mass_matvec`/
`at.inverse_mass_matvec` also have a CUDA path: pass CUDA tensors instead of CPU ones, with the
exact same call signature, and the call stays entirely on the device -- uploaded, computed and
downloaded without ever touching host memory -- enqueued on PyTorch's own current CUDA stream.
This example checks that path for correctness, for gradient correctness, and for speed.

## Walkthrough

**Correctness: CUDA matches CPU.** A large batch of random states is built once as CPU tensors,
then copied to the GPU; `at.aba`/`at.rnea` are called with both, and the results compared:

```python
a_cpu = at.aba(model, q_cpu, v_cpu, tau_cpu, threads=args.cpu_threads)
a_cuda = at.aba(model, q_cuda, v_cuda, tau_cuda, threads_per_block=args.threads_per_block)
```

> **`threads=`** -- CPU worker threads (the CPU path's own knob, unrelated to CUDA).
>
> **`threads_per_block=`** -- CUDA threads per block (`0` = occupancy-based); the CUDA path's own
> knob, ignored by the CPU path and vice versa.

Dispatch is automatic and based on the tensors' device alone -- there is no separate "CUDA
function" to call.

**The gradient is correct.** The same `torch.autograd.gradcheck` methodology as examples 14-16,
now on CUDA tensors, at a small batch (gradcheck's finite-difference cost grows with the number
of elements, so this uses 4 robots, not the large batch above):

```python
ok = torch.autograd.gradcheck(lambda q, v, tau: at.aba(model, q, v, tau), (qg, vg, taug),
                              eps=1e-6, atol=1e-4)
```

**Speed.** The same `at.aba` call, timed on the CPU and CUDA tensors built earlier, at the large
batch size (`seconds_per_call`, the timing helper examples 08/09 already use):

```python
cpu_us = 1e6 * seconds_per_call(args.repetitions, cpu_work) / args.robots
cuda_us = 1e6 * seconds_per_call(args.repetitions, cuda_work) / args.robots
```

`cuda_work()` calls `torch.cuda.synchronize()` after `at.aba` -- without it the timer would stop
before the (asynchronous) GPU work actually finished, undercounting the real cost.

## What is out of scope

The CUDA path does not support `at.Configuration` or any `se3`/`so3`/`se2` joint -- the
`SE3`/`SO3`/`SE2` manifold math has no CUDA implementation, so a CUDA `q` for a model that needs
one raises `NotImplementedError` rather than silently paying a hidden host round trip. This
example therefore uses `panda` (a fixed-base arm, no manifold joint), the same way examples 06
and 16 do.

## Options

`--robots` (batch size for the correctness/timing check, default 16384), `--repetitions`,
`--cpu-threads`, `--threads-per-block`.

## Try it

```sh
python 17_pytorch_cuda_dynamics.py --robots 65536
```

Compare the printed per-robot timings against example 09's raw `articulus.cuda` numbers (no
PyTorch, no autograd carrier) to see what the PyTorch layer costs on top of the bare CUDA kernels
-- mostly the device-to-device transpose between PyTorch's `(batch, dims)` layout and `Batch`'s
own coordinate-major one (`cuda::batch_major_to_coordinate_major`/`coordinate_major_to_batch_major`
in `include/articulus/batch/cuda/layout.hpp`), plus the fresh output allocation each call.
