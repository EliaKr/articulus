# 22. PyTorch: zero-copy dynamics

[:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/22_pytorch_zero_copy.py){ .md-button }

Python only: PyTorch is a Python library. The example prints a message and exits successfully without it.

## The big picture

`articulus.torch` reads its input tensors where they are, when they are contiguous and of the model's
dtype, and writes into your tensor when given `out=`. This example checks both claims directly, with
PyTorch's own memory allocator as the witness: a damped Panda arm stepped with `at.aba`, its state kept
the way a simulator might keep it, in one `(N, 2 nv)` tensor.

| Inputs | Outputs | Copied | Allocated per call (CUDA) |
|---|---|---|---|
| column slices of the state tensor | new tensors | the slices, first | the copies and the result |
| contiguous tensors | new tensors | nothing | the result |
| contiguous tensors | `out=` | nothing | **nothing** |

## Walkthrough

The same loop, with slices or with contiguous tensors, and with or without `out=`:

```python
q, v = state[:, :nv], state[:, nv:]          # strided views: copied by every call
q, v = state[:, :nv].contiguous(), state[:, nv:].contiguous()   # copied once, read in place after
with torch.no_grad():
    at.aba(model, q, v, tau, out=a)          # written into a
```

The allocator counts what one call allocates on the GPU, after a warm-up call has created the cached
batch:

```python
torch.cuda.reset_peak_memory_stats()
base = torch.cuda.memory_allocated()
at.aba(model, q, v, tau, out=a)
assert torch.cuda.max_memory_allocated() - base == 0
```

On the CPU, `float32` tensors with a `float64` model are converted and computed in double precision; on
CUDA, tensors must have the model's dtype.

## What to keep in mind

- **`out=` is for loops that are not differentiated:** with grad mode on, an op given `out=` refuses
  arguments that require grad. For a differentiated loop on the GPU, use `at.cuda_graph`
  ([example 19](19_pytorch_cuda_graphs.md)).
- **On the CPU, `out=` saves an allocation but not a copy:** the result is computed and copied into
  `out`. On CUDA, `aba`, `rnea` and the mass products write straight into it.
- **Make inputs contiguous once,** outside the loop, rather than letting every call copy a slice.
- **Contacts and external forces** go through a cached batch on CUDA, with a device copy of the state; see
  [PyTorch: copies](../guides/pytorch.md#copies).

## Options

`--robots N`, `--steps N`, `--repetitions N`.

## Try it

```sh
python 22_pytorch_zero_copy.py
python 22_pytorch_zero_copy.py --robots 64
```
