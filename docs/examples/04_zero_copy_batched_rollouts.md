# 04. Zero-copy batched rollouts

[:fontawesome-brands-github: C++ SIMD](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts.cpp){ .md-button } [:fontawesome-brands-github: C++ CUDA](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts_cuda.cu){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/04_zero_copy_batched_rollouts.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/04_zero_copy_batched_rollouts.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/04_zero_copy_batched_rollouts.py){ .md-button }

**Robot:** Unitree Go2 (`go2`, floating base; also supports `a1`, `g1`, `talos`, `panda`) in C++ / Python — Franka Emika Panda (`panda`, fixed base) in PyTorch / JAX

Benchmark and verify **zero-copy, zero-allocation** batched dynamics loops across every Articulus backend — CPU SIMD (`simd::BatchView` and fused `simd::step`), raw CUDA (`cuda::Batch::bind` and `cuda::step`), pure Python (`articulus.batch`), PyTorch (`articulus.torch` with contiguous tensors and `out=`), and JAX (`articulus.jax` with XLA-compiled `jax.lax.scan` and fused `aj.step`).

![Per-step latency comparison across copying, zero-copy, and fused batched loops](../assets/examples/04_zero_copy_bench-light.svg#only-light)
![Per-step latency comparison across copying, zero-copy, and fused batched loops](../assets/examples/04_zero_copy_bench-dark.svg#only-dark)

## Why memory layout matters

At $B = 1024\text{–}4096$ robots, the arithmetic of ABA ($O(n)$ per robot) is fast enough that redundant memory copies or per-step heap allocations dominate wall-clock time:

- **Strided views** (e.g., `x[:, :nq]` sliced out of a packed `(B, nq + nv)` state matrix) are *not* C-contiguous, forcing bindings to allocate and copy contiguous temporary buffers on every call.
- **Host–device round trips** (`upload_state` / `download_state`) stall the GPU pipeline and pay PCIe latency on every timestep.
- **Unfused steps** (`aba` followed by a separate `integrate`) read and write $(\boldsymbol{q}, \boldsymbol{v})$ twice instead of once, doubling memory traffic.

Each implementation in this example runs the exact same $T$-step damped rollout ($\boldsymbol{\tau} = -k_d \boldsymbol{v}$, semi-implicit Euler), proves all variants agree to $< 10^{-10}$, and reports per-step wall-clock latency in microseconds.

## Library walkthrough

### Key types and functions

| Backend | Zero-copy mechanism |
|---|---|
| **C++ SIMD** | `simd::Workspace<T>(model, B, threads)` owns thread-local SIMD scratch; `simd::BatchView<T>(model, ws, app_state)` borrows the caller's robot-major arrays without copying; `simd::step(model, ws, q, v, tau, dt, q_out, v_out)` fuses ABA + Euler in one pass (and allows `q_out == q`, `v_out == v` in place). |
| **C++ CUDA** | `cuda::DeviceModel<T>(model)` uploads topology/inertias once; `cuda::Batch<T>::bind(cuda::BatchArray::q, q_dev)` binds caller-owned device pointers directly into the batch; call `bound.invalidate_body_state()` whenever an external CUDA kernel modifies `q` or `v` before `cuda::step`. |
| **Python (`articulus.batch`)** | `batch.BatchWorkspace(model, B, threads=0)` reuses the SIMD thread pool. Any C-contiguous `float64` (or `float32` for float32 models) NumPy array is read **in place**; `batch.step(ws, q, v, tau, dt)` fuses ABA + manifold integration into one call. |
| **PyTorch (`articulus.torch`)** | Contiguous tensors matching the model dtype are passed directly by raw `data_ptr()`. Outside autograd (`torch.no_grad()`), passing `out=a` writes into a pre-allocated tensor with **0 bytes** allocated by PyTorch's caching allocator. |
| **JAX (`articulus.jax`)** | XLA FFI custom calls (`aj.aba`, `aj.step`) fuse the entire $T$-step rollout into a single `jax.jit` + `jax.lax.scan` executable on CPU SIMD or CUDA with zero Python overhead and automatic `float32`/`float64` dispatch. |

### Zero-copy rollout patterns

=== "Python"

    ```python
    --8<-- "examples/python/04_zero_copy_batched_rollouts.py:zero_copy"
    ```

=== "C++ (SIMD)"

    ```cpp
    --8<-- "examples/cpp/04_zero_copy_batched_rollouts.cpp:zero_copy"
    ```

=== "C++ (CUDA)"

    ```cpp
    --8<-- "examples/cpp/04_zero_copy_batched_rollouts_cuda.cu:zero_copy"
    ```

=== "PyTorch"

    ```python
    --8<-- "examples/pytorch/04_zero_copy_batched_rollouts.py:zero_copy"
    ```

=== "JAX"

    ```python
    --8<-- "examples/jax/04_zero_copy_batched_rollouts.py:zero_copy"
    ```

## Checks

- **C++ SIMD / CUDA / Python:** every zero-copy and fused variant matches the copying baseline to $< 10^{-10}$ across all $B$ robots and $T$ steps.
- **PyTorch:** verifies `returned.data_ptr() == a.data_ptr()` on CPU and proves via `torch.cuda.max_memory_allocated()` that contiguous inputs + `out=` allocate **exactly 0 bytes** on CUDA, while sliced inputs allocate temporary copies.
- **JAX:** verifies that XLA-compiled `jax.lax.scan` rollouts with `aj.aba` and fused `aj.step` agree to $< 10^{-12}$ on CPU SIMD, that automatic `float32` dispatch matches `float64` to $< 10^{-4}$, and that CPU and CUDA results agree to $< 10^{-10}$, then times both variants per step across $B = 4{,}096$ robots.

## Options

- `--robot go2|a1|g1|talos|panda` — robot model (default `go2` for C++ / Python; PyTorch / JAX accept `panda` only because their unfused loops use Euclidean $\boldsymbol{q} + \Delta t\,\boldsymbol{v}$ integration)
- `--robots N` — batch size (default `1024` CPU SIMD / Python, `4096` CUDA / PyTorch / JAX)
- `--threads T` — CPU worker threads (`0` = one per physical core; C++ SIMD / Python only)
- `--steps S`, `--repetitions R` — rollout horizon (default `50`) and timing repetitions (default `5`)

## Try it

=== "Python"

    ```sh
    python examples/python/04_zero_copy_batched_rollouts.py --robot go2 --robots 1024
    ```

=== "C++ (SIMD)"

    ```sh
    ./build/articulus_example_04_zero_copy_batched_rollouts --robot go2 --robots 1024
    ```

=== "C++ (CUDA)"

    ```sh
    ./build/articulus_example_04_zero_copy_batched_rollouts_cuda --robot go2 --robots 4096
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/04_zero_copy_batched_rollouts.py --robots 4096
    ```

=== "JAX"

    ```sh
    python examples/jax/04_zero_copy_batched_rollouts.py --robots 4096
    ```
