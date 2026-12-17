---
hide:
  - toc
---

# Backends, ML & Tools

One shared C++17 core compiled across scalar CPU, packed SIMD, and CUDA — exposed natively to Python, PyTorch, and JAX, plus an embedded browser viewer and runtime validation.

<div class="grid cards" markdown>

-   :material-layers-triple-outline: **Backends & precision**

    ---

    How the single C++ core targets scalar CPU, SIMD, and CUDA, and when to choose `float32` vs. `float64`.

    [:octicons-arrow-right-24: Read guide](../guides/backends.md)

-   :material-cpu-64-bit: **One robot on the CPU**

    ---

    The single-robot scalar API for kinematics, Jacobians, dynamics, and configurations.

    [:octicons-arrow-right-24: Read guide](../guides/cpu.md)

-   :material-view-parallel-outline: **SIMD batches**

    ---

    Packed AVX2/AVX-512/NEON batches, thread pools, memory footprint, and zero-copy `BatchView`.

    [:octicons-arrow-right-24: Read guide](../guides/simd.md)

-   :material-expansion-card: **CUDA batches**

    ---

    Device models, resident GPU batches, multi-regime kernels (from $B=1$ to $4096+$), zero-copy `bind`, and async streams.

    [:octicons-arrow-right-24: Read guide](../guides/cuda.md)

-   :material-language-python: **Python bindings**

    ---

    `articulus`, `articulus.batch`, and `articulus.cuda` conventions, `out=` zero-copy buffers, and per-call overhead.

    [:octicons-arrow-right-24: Read guide](../guides/python.md)

-   :material-fire: **PyTorch**

    ---

    `articulus.torch`: differentiable dynamics on CPU & CUDA, manifold `Configuration`, CUDA graphs, and `torch.compile`.

    [:octicons-arrow-right-24: Read guide](../guides/pytorch.md)

-   :material-lightning-bolt: **JAX**

    ---

    `articulus.jax`: XLA FFI custom calls on CPU SIMD and CUDA, `jit`/`vmap`/`grad`/`lax.scan`, contacts, and domain randomization.

    [:octicons-arrow-right-24: Read guide](../guides/jax.md)

-   :material-eye-outline: **Viewer**

    ---

    Embedded browser viewer for single-robot inspection, multi-robot scenes, collision meshes, and remote SSH forwarding.

    [:octicons-arrow-right-24: Read guide](../guides/viewer.md)

-   :material-shield-check-outline: **Errors & validation**

    ---

    Compile-time vs. runtime checks, exception types, buffer aliasing rules, and workspace lifecycles.

    [:octicons-arrow-right-24: Read guide](../guides/errors.md)

</div>
