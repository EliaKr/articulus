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
This example checks that path for correctness, for gradient correctness, and for speed, for a
plain-tensor `q` and then for `at.Configuration` (floating-base/manifold-joint models).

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

**`at.Configuration` on CUDA: the mixed case.** A small floating-base model (an `SE3` base plus
two revolute legs) is built with a CPU-built manifold block (`at.SE3.exp(xi)`, `xi` a CPU leaf)
but CUDA `v`/`tau`. Dispatch is decided from `v`/`tau` here, not `q`, since `Configuration`'s own
device can't be inspected before `assemble()` runs:

```python
config[1] = at.SE3.exp(xi)                                    # xi is a CPU leaf
a = at.aba(floating, config, v_float.cuda(), tau_float.cuda())
```

This is the one place the CUDA path still pays a bounded, `q`-sized host round trip: the
assembled `q` is uploaded once per call and `q_bar` downloaded once per `backward()`, so it can
flow into the CPU-side manifold backward. The same correctness check against the CPU path and
the same `gradcheck` methodology apply.

**`at.Configuration` on CUDA: the all-CUDA case.** When every block is instead built from CUDA
tensors (`at.SE3.exp(xi.cuda())`), `assemble()` itself produces genuinely CUDA-resident
`(value, carrier)` -- `torch.cat` of CUDA tensors stays CUDA -- and the dynamics call gets the
same zero-copy treatment as a plain CUDA tensor `q`, no host round trip at all:

```python
config_cuda = build_floating_config_cuda(xi_cuda, a0_cuda, a1_cuda)
value_cuda, carrier_cuda = config_cuda.assemble()
assert value_cuda.is_cuda and carrier_cuda.is_cuda
a = at.aba(floating, config_cuda, v_float.cuda(), tau_float.cuda())
```

This works because `SE3`/`SO3`/`SE2`'s own `.exp()`/`.from_gram_schmidt()` have a CUDA
implementation (see docs/python.md's "Differentiable SE(3) poses" section) -- `xi_cuda` never
leaves the GPU, from the manifold exponential map through the dynamics call and back through
`backward()`.

## What is out of scope

Only `at.Configuration`'s `.exp()`/`.from_gram_schmidt()` entry points have a CUDA
implementation -- `SE3`/`SO3`/`SE2`'s other operations (`compose`/`inverse`/`act`/`log`/
`adjoint`) remain CPU-only, so a script that needs those on a manifold value built on CUDA must
still round-trip it through `.cpu()` itself.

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
