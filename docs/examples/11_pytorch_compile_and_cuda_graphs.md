# 11. PyTorch: `torch.compile` & `at.cuda_graph`

[:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/11_pytorch_compile_and_cuda_graphs.py){ .md-button }

**Robot:** Unitree Go2 (`go2`, floating base, `float32`, $n_q = 19$, $n_v = 18$)

Eliminate Python interpreter and CUDA kernel-launch overhead for multi-step GPU rollouts and backpropagation through time on a floating-base Unitree Go2 (`float32`), using **`at.cuda_graph`** and **`torch.compile(..., fullgraph=True)`**.

![GPU rollout latency and speedup of at.cuda_graph vs eager PyTorch CUDA](../assets/examples/11_cuda_graph_speedup-light.svg#only-light)
![GPU rollout latency and speedup of at.cuda_graph vs eager PyTorch CUDA](../assets/examples/11_cuda_graph_speedup-dark.svg#only-dark)

## Why host-side overhead dominates small-batch GPU rollouts

For $B = 16\text{–}256$ robots running $T = 100$ timesteps on a GPU, each Articulus CUDA kernel finishes in a few microseconds — often *less* than the 10–30 µs Python + PyTorch dispatcher + CUDA launch latency per step.

- **`at.cuda_graph(fn, *example_args)`** warms up and captures the entire sequence of GPU kernels (including `at.aba`, `at.rnea`, `at.frame_jacobian`, `at.SE3.exp`, and even `torch.autograd.grad` for a full forward + backward BPTT step!) into a single `torch.cuda.CUDAGraph`. Subsequent calls copy new inputs into the graph's static buffers and replay the entire multi-step rollout with **one** GPU submission.
- **`torch.compile(fn, fullgraph=True)`** traces Articulus's registered `torch.library` custom ops (`at.step`, `at.Configuration.from_blocks`, `at.SE3.from_value`) into a single FX graph with **zero graph breaks**, fusing surrounding PyTorch elementwise ops (torque clipping, losses, activations) with Inductor.

## Library walkthrough

### Key types and functions

| API | Role and signature |
|---|---|
| `model.to_float32()` | Converts a `float64` URDF model to `float32` so all GPU kernels run in single precision (matching standard RL/BPTT training pipelines). |
| `at.cuda_graph(fn, *args)` | Captures `fn(*args)` on a dedicated CUDA stream and returns a callable wrapper. Replays accept *new* tensors of the same shape/dtype/device; outputs are static graph buffers (`.clone()` if keeping across replays). |
| `torch.autograd.grad(loss, u)` inside `at.cuda_graph` | Captures both the forward rollout and the entire analytical VJP backward pass inside one CUDA graph — zero Python between forward and backward! |
| `at.SE3.from_value(t)` & `at.Configuration.from_blocks(model, base, joints)` | Pure-tensor constructors with no Python-side loops or dynamic control flow, making them 100% compatible with `torch.compile(..., fullgraph=True)`. |

### Capturing a full BPTT step with `at.cuda_graph`

```python
--8<-- "examples/pytorch/11_pytorch_compile_and_cuda_graphs.py:cuda_graph"
```

### Compiling a floating-base rollout with `torch.compile(..., fullgraph=True)`

```python
--8<-- "examples/pytorch/11_pytorch_compile_and_cuda_graphs.py:compile"
```

## Checks

- 100-step floating-base `at.cuda_graph` rollout matches eager execution to $< 10^{-12}$, including when replayed with new target arguments.
- Full 20-step BPTT gradient (`torch.autograd.grad` inside `at.cuda_graph`) matches eager execution to $< 10^{-12}$.
- Combined `at.rnea` + `at.frame_jacobian` forward and backward pass inside `at.cuda_graph` matches eager execution to $< 10^{-12}$.
- `torch.compile(fn, fullgraph=True)` BPTT gradient matches eager execution to $< 10^{-5}$ (gracefully skipped on Python/PyTorch builds without Dynamo support).
- Prints eager vs CUDA-graph wall-clock timing and speedup factor.

## Options

- `--robots B` — batch size (default `16`)
- `--steps T` — rollout length for timing (default `100`)
- `--repetitions R` — timing repetitions (default `10`)

## Try it

```sh
python examples/pytorch/11_pytorch_compile_and_cuda_graphs.py --robots 16 --steps 100
python examples/pytorch/11_pytorch_compile_and_cuda_graphs.py --robots 64 --steps 100
```
