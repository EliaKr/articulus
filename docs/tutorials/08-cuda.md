# 8. Go Fast on GPU (CUDA)

Moving your batch to a GPU unlocks both low-latency small-batch execution (via cooperative warp and block
kernels in shared memory) and massive large-batch throughput (one GPU thread per robot), using the exact
same algorithms and batch layout as the CPU SIMD backend.

Full runnable programs (run from the repository root):
[`08_cuda.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/08_cuda.py) ·
[`08_cuda.cu`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/08_cuda.cu).

## A model and a batch on the device

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:setup"
    ```

The `DeviceModel` is a copy of the model in GPU memory; the `Batch` holds the robots' state, scratch and
results there. Create both once, outside your loop.

## Upload, run, download

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:run"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:run"
    ```

In C++, launches are asynchronous: they return immediately, and you synchronize before reading results.
Python downloads the result of each call unless you ask it not to.

## Derivatives on the GPU

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:vjp"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:vjp"
    ```

## Copies, and how to avoid them

![Throughput impact of zero-copy bind and out= versus host-device copies across batch sizes](../assets/examples/04_zero_copy_bench-light.svg#only-light)
![Throughput impact of zero-copy bind and out= versus host-device copies across batch sizes](../assets/examples/04_zero_copy_bench-dark.svg#only-dark)

*From [Example 04 — Zero-copy batched rollouts](../examples/04_zero_copy_batched_rollouts.md): throughput with `bind`/`out=` versus copying buffers every step.*

Copying between host and device usually costs more than the algorithms themselves. The batch has three
ways to get data in and out, from the most copies to none:

| Way | Data in | Data out | Use it for |
|---|---|---|---|
| **upload / download** | `upload` copies host arrays to the device | each call downloads its result, unless `download=False` | NumPy code, and getting started |
| **`*_cuda` with `out=`** | `upload_cuda` copies CUDA tensors into the batch (device to device); given a `DeviceModel`, a call reads its input tensors in place | a new CUDA tensor, or written into `out=` | PyTorch code |
| **`bind`** | the batch reads your arrays in place | written into your arrays | loops on the same arrays, and C++ |

- **`download=False`** keeps a result on the device, for the next call or for a `download_*` method.
- **Per-call `*_cuda(device_model, q, v, ...)`** take every input as an argument and keep no state between
  calls. They read the tensors where they are and write into `out=` (or new tensors). They work with
  shared parameters only, not per-robot ones.
- **`batch.bind(q=q, ...)`** makes the batch use your tensors (Python) or device pointers (C++) as its own
  arrays: no copy in, no copy out. `unbind()` (Python) or `unbind_all()` (C++, or `unbind(array)` for one
  array) restores the batch's own arrays. In C++, call
  `invalidate_body_state()` after writing new values into a bound input; Python does it for you.
- **`out=`** works on every `*_cuda` call, bound or not: the call writes into your tensor instead of
  allocating one. With `out=` everywhere, a loop allocates nothing and can be captured in a CUDA graph.

**Keep results on the device (Python).** Chain calls and download only what you need (in C++, every launch
leaves its results on the device by default):

```python
--8<-- "docs/tutorials/code/08_cuda.py:resident"
```

**Tensors in, tensors out (Python + PyTorch).** The `*_cuda` form of every function takes and returns CUDA
tensors and never touches the host (requires PyTorch with CUDA):

```python
--8<-- "docs/tutorials/code/08_cuda.py:tensors"
```

**No copy at all.** Given the `DeviceModel`, a call reads its inputs in place and writes into `out=`; a
bound batch does the same with its arrays:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/08_cuda.py:per_call"

    --8<-- "docs/tutorials/code/08_cuda.py:bind"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/08_cuda.cu:bind"
    ```

[Tutorial 9](09-pytorch.md) does all of this for you inside PyTorch.

## Next

- [Example 04](../examples/04_zero_copy_batched_rollouts.md): a control loop with and without copies, timed.
- [Tutorial 9](09-pytorch.md): PyTorch.
- [CUDA batches](../guides/cuda.md): streams, CUDA graphs, launch configuration, and every function.
- [FAQ: CPU, SIMD or CUDA?](../faq.md#which-backend-should-i-use)
