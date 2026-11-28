---
hide:
  - toc
---

# Python and PyTorch overhead

What calling Articulus from Python adds to the C++ call: every published row of the six algorithms, timed from the Python bindings and from `articulus.torch` (eager), on the C++ benchmarks' states and in the same run as the C++ rows (`scripts/benchmarks/python_overhead.py`). Each cell is the Python time per call and, in parentheses, its excess over the matching C++ row, in microseconds; tabs select the model.

- `Python-CPU`: the scalar bindings on one robot, against the C++ `CPU` row.
- `Python-SIMD`: `articulus.batch` on one thread, against `SIMD`.
- `torch-CPU`: `articulus.torch` on CPU tensors, one thread, against `SIMD`. Value rows under `no_grad`; the VJP rows are the forward call and `torch.autograd.grad`, against the C++ `-vjp` row (which also computes the value); the JVP rows run on forward-mode dual tensors. Autograd splits an op into its forward and its backward (or JVP) call, and the native VJPs and JVPs recompute the forward pass they need, so these rows pay the value twice: their excess over the C++ `-vjp` and `-jvp` rows grows with the batch by about the C++ value row (constrained ABA less: its backward warm-starts the contact solve from the forward's forces).
- `Python-CUDA`, `torch-CUDA`: the same on resident CUDA tensors, against the CUDA compute rows; there the excess is also given relative to the call, since the GPU's own time varies by a few percent between runs.

## Python bindings, CPU

<!-- bench:begin overhead-bindings-cpu -->
<!-- bench:end overhead-bindings-cpu -->

## PyTorch, CPU

<!-- bench:begin overhead-torch-cpu -->
<!-- bench:end overhead-torch-cpu -->

## Python bindings, CUDA

<!-- bench:begin overhead-bindings-cuda -->
<!-- bench:end overhead-bindings-cuda -->

## PyTorch, CUDA

<!-- bench:begin overhead-torch-cuda -->
<!-- bench:end overhead-torch-cuda -->
