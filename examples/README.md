# Articulus Examples

Eleven self-contained robotics applications in four language directories:

- [`cpp/`](cpp) — C++ (scalar, SIMD, CUDA)
- [`python/`](python) — pure Python (`articulus`, `articulus.batch`, NumPy — no ML framework required)
- [`pytorch/`](pytorch) — PyTorch (`articulus.torch` on CPU and CUDA)
- [`jax/`](jax) — JAX (`articulus.jax` XLA FFI on CPU SIMD and CUDA)

Every example runs headless by default and verifies its own results (exiting non-zero if a check
fails). Interactive examples accept `--viewer` to stream to a browser in real time.

See [docs/examples/index.md](../docs/examples/index.md) for the full table and walkthroughs.
