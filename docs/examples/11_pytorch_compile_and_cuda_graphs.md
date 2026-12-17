# 11. Compiled rollouts (`torch.compile` / `at.cuda_graph` / `jax.jit`)

[:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/11_pytorch_compile_and_cuda_graphs.py){ .md-button } [:fontawesome-brands-github: JAX](https://github.com/upatras-lar/articulus/blob/master/examples/jax/11_jax_jit_and_scan.py){ .md-button }

**Robot:** Unitree Go2 (`go2`, floating base, `float32`, $n_q = 19$, $n_v = 18$)

Eliminate Python interpreter and CUDA kernel-launch overhead for multi-step GPU rollouts and backpropagation through time on a floating-base Unitree Go2 (`float32`), using **`at.cuda_graph`** and **`torch.compile(..., fullgraph=True)`** in PyTorch, or **`jax.jit` + `jax.lax.scan`** (with XLA CUDA command buffers) in JAX.

![GPU rollout latency and speedup of at.cuda_graph vs eager PyTorch CUDA](../assets/examples/11_cuda_graph_speedup-light.svg#only-light)
![GPU rollout latency and speedup of at.cuda_graph vs eager PyTorch CUDA](../assets/examples/11_cuda_graph_speedup-dark.svg#only-dark)

![GPU rollout latency and speedup of jax.jit + lax.scan vs eager JAX CUDA](../assets/examples/11_jax_jit_speedup-light.svg#only-light)
![GPU rollout latency and speedup of jax.jit + lax.scan vs eager JAX CUDA](../assets/examples/11_jax_jit_speedup-dark.svg#only-dark)

## Why host-side overhead dominates small-batch GPU rollouts

For $B = 16\text{–}256$ robots running $T = 100$ timesteps on a GPU, each Articulus CUDA kernel finishes in a few microseconds — often *less* than the 10–30 µs Python + framework dispatcher + CUDA launch latency per step.

- **`at.cuda_graph(fn, *example_args)` (PyTorch):** warms up and captures the entire sequence of GPU kernels (including `at.aba`, `at.rnea`, `at.frame_jacobian`, `at.SE3.exp`, and even `torch.autograd.grad` for a full forward + backward BPTT step!) into a single `torch.cuda.CUDAGraph`. Subsequent calls copy new inputs into the graph's static buffers and replay the entire multi-step rollout with **one** GPU submission.
- **`torch.compile(fn, fullgraph=True)` (PyTorch):** traces Articulus's registered `torch.library` custom ops (`at.step`, `at.Configuration.from_blocks`, `at.SE3.from_value`) into a single FX graph with **zero graph breaks**, fusing surrounding PyTorch elementwise ops (torque clipping, losses, activations) with Inductor.
- **`jax.jit` + `jax.lax.scan` (JAX):** compiles the entire rollout and its analytical VJP BPTT pass into one XLA executable calling Articulus's XLA FFI custom calls (`aj.aba`, `aj.step`, `aj.SE3.integrate`) directly on XLA's CUDA stream (with command-buffer compatibility), removing all Python per-step dispatch.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `model.to_float32()` | Converts a `float64` URDF model to `float32` in PyTorch (in JAX, `articulus.jax` auto-dispatches to `float32` whenever the input JAX arrays are `float32`). |
| `at.cuda_graph(fn, *args)` | *(PyTorch)* Captures `fn(*args)` on a dedicated CUDA stream and returns a callable wrapper. Replays accept *new* tensors of the same shape/dtype/device; outputs are static graph buffers (`.clone()` if keeping across replays). |
| `torch.autograd.grad(loss, u)` inside `at.cuda_graph` | *(PyTorch)* Captures both the forward rollout and the entire analytical VJP backward pass inside one CUDA graph — zero Python between forward and backward! |
| `SE3.from_value(t)` & `Configuration.from_blocks(model, base, joints)` | Pure-array constructors with no Python-side loops or dynamic control flow, making them 100% compatible with `torch.compile(..., fullgraph=True)` and `jax.jit` / `jax.lax.scan`. |
| `jax.jit(jax.value_and_grad(...))` + `jax.lax.scan` | *(JAX)* Compiles both the forward rollout and its reverse-mode BPTT pass into a single XLA executable backed by Articulus's XLA FFI kernels on CPU SIMD or CUDA. |

### Capturing / compiling a full BPTT step

=== "PyTorch (`at.cuda_graph`)"

    ```python
    --8<-- "examples/pytorch/11_pytorch_compile_and_cuda_graphs.py:cuda_graph"
    ```

=== "JAX (`jax.jit` + `jax.lax.scan`)"

    ```python
    --8<-- "examples/jax/11_jax_jit_and_scan.py:scan_bptt"
    ```

### Compiling with `torch.compile` / `jax.jit`

=== "PyTorch (`torch.compile`)"

    ```python
    --8<-- "examples/pytorch/11_pytorch_compile_and_cuda_graphs.py:compile"
    ```

=== "JAX (`jax.jit` + `jax.lax.scan`)"

    ```python
    --8<-- "examples/jax/11_jax_jit_and_scan.py:scan_rollout"
    ```

## Checks

- **PyTorch:** 100-step floating-base `at.cuda_graph` rollout (including replay with new targets), full 20-step BPTT gradient (`torch.autograd.grad` inside `at.cuda_graph`), and combined `at.rnea` + `at.frame_jacobian` forward/backward all match eager execution to $< 10^{-12}$; `torch.compile(fn, fullgraph=True)` BPTT gradient matches eager to $< 10^{-5}$.
- **JAX:** 100-step `jax.jit` + `jax.lax.scan` rollout (including new targets), 20-step compiled `lax.scan` BPTT gradient (`jax.value_and_grad`), and `aj.rnea` + `aj.frame_jacobian` forward/backward under `jax.jit` all match eager execution to $< 10^{-5}$.
- Both scripts print eager vs compiled / captured wall-clock timing and speedup factor.

## Options

- `--robots B` — batch size (default `16`)
- `--steps T` — rollout length for timing (default `100`)
- `--repetitions R` — timing repetitions (default `10`)
- `--device auto|cpu|gpu` — execution device (JAX; PyTorch runs on CUDA)

## Try it

=== "PyTorch"

    ```sh
    python examples/pytorch/11_pytorch_compile_and_cuda_graphs.py --robots 16 --steps 100
    python examples/pytorch/11_pytorch_compile_and_cuda_graphs.py --robots 64 --steps 100
    ```

=== "JAX"

    ```sh
    python examples/jax/11_jax_jit_and_scan.py --robots 16 --steps 100
    python examples/jax/11_jax_jit_and_scan.py --robots 64 --steps 100
    ```
