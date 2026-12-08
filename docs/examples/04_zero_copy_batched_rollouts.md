# 04. Zero-copy batched rollouts (SIMD & CUDA)

[:fontawesome-brands-github: C++ SIMD](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts.cpp){ .md-button } [:fontawesome-brands-github: C++ CUDA](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/04_zero_copy_batched_rollouts_cuda.cu){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/04_zero_copy_batched_rollouts.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/04_zero_copy_batched_rollouts.py){ .md-button }

## The big picture

At large batch sizes ($B = 128 \dots 4096$), memory copies and per-step allocations can cost more than the
articulated-body dynamics themselves. Articulus provides zero-copy paths across every backend:

- **C++ SIMD:** `simd::BatchView` binds directly onto caller-owned arrays and runs fused `simd::step` in place.
- **C++ CUDA:** `cuda::Batch::bind` points directly at caller-owned device buffers (swapping ping-pong buffers each step for zero copies).
- **Python (`articulus.batch`):** C-contiguous NumPy arrays with `out=` avoid pack/unpack and output allocations.
- **PyTorch (`articulus.torch`):** contiguous CUDA tensors with `out=` allocate zero bytes on PyTorch's caching allocator.

Each language version runs the same batched rollout through progressively lower-copy paths, verifies that every
path produces identical trajectories, and prints the wall-clock timings.

## Walkthrough

=== "C++ (SIMD)"

    ```cpp
    // Zero-copy view over caller-owned (q, v, tau) arrays + fused in-place step:
    simd::BatchView<double> view(robots, q.data(), v.data(), tau.data());
    simd::step(model, workspace, view, dt, q.data(), v.data());
    ```

=== "C++ (CUDA)"

    ```cpp
    // Bind caller-owned device pointers directly (ping-pong swap for zero copies):
    batch.bind_q(q_cur);
    batch.bind_v(v_cur);
    batch.bind_tau(tau_dev);
    cuda::step(device_model, batch, dt, q_next, v_next);
    ```

=== "Python"

    ```python
    # Contiguous NumPy arrays + out= avoid per-step copies and allocations:
    arti.batch.step(ws, q, v, tau, dt, out=(q_next, v_next))
    ```

=== "PyTorch"

    ```python
    # Contiguous CUDA tensors + out= allocate zero bytes inside the loop:
    at.aba(model, q, v, tau, out=a, workspace=ws)
    ```

## Options

- `--robot` (default `go2` / `panda`), `--robots` (batch size), `--steps`, `--repetitions`, `--threads` (CPU SIMD).

## Try it

=== "C++"

    ```sh
    ./articulus_example_04_zero_copy_batched_rollouts --robots 1024 --steps 50
    ./articulus_example_04_zero_copy_batched_rollouts_cuda --robots 4096 --steps 50
    ```

=== "Python"

    ```sh
    python examples/python/04_zero_copy_batched_rollouts.py --robots 1024 --steps 50
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/04_zero_copy_batched_rollouts.py --robots 1024 --steps 50
    ```
