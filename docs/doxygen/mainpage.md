# Articulus C++ API reference

This is the reference of the public C++ headers, generated from their comments. Every algorithm's page
gives its mathematical definition, frames and conventions, memory layout, complexity and failure
behaviour, and cites the section of the mathematics guide that derives it.

The guides, tutorials and examples are on the <a href="../../index.html">documentation site</a>.

| Namespace | Contents |
|---|---|
| `articulus` | models, workspaces and the scalar algorithms (`articulus/articulus.hpp`), with their derivatives (`articulus/algorithm/*_derivatives.hpp`, `*_jvp.hpp`, `*_vjp.hpp`) |
| `articulus::simd` | SIMD batches (`articulus/simd.hpp`) |
| `articulus::cuda` | CUDA batches (`articulus/cuda.hpp`) |
| `articulus::urdf` | the URDF loader (`articulus/io/urdf.hpp`) |
| `articulus::viz` | the browser viewer (`articulus/viz/viewer.hpp`) |
