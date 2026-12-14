# Guides

Each guide is the reference for one topic: its functions, options and conventions, with Python and C++
side by side. If you are new to Articulus, the [tutorials](../tutorials/index.md) are a faster start.

## Basics

| Guide | |
|---|---|
| [Models, URDF, and MJCF](models.md) | loading URDF and MJCF files, floating bases, the bundled robots, building models in code |
| [One robot on the CPU](cpu.md) | the scalar API: kinematics, Jacobians and their time derivatives, the center of mass, dynamics |
| [SIMD batches](simd.md) | many robots on the CPU: batches, threads, memory, zero-copy views |
| [CUDA batches](cuda.md) | many robots on a GPU: device models, uploads and downloads, launch configuration |

## Dynamics

| Guide | |
|---|---|
| [Nonlinear effects, Coriolis and centroidal dynamics](centroidal.md) | $\boldsymbol{h}(\boldsymbol{q},\boldsymbol{v})$, $\boldsymbol{g}(\boldsymbol{q})$, the Coriolis matrix, energies, centroidal momentum and maps |
| [Contacts](contacts.md) | contact sets, contact forces in RNEA and ABA, the contact Jacobian and acceleration |
| [Constrained dynamics](constrained-dynamics.md) | forward dynamics under contacts, impulses, the Delassus matrix, the solvers |
| [Simulation steps](simulation.md) | semi-implicit Euler steps and their derivatives (scalar and batched) |
| [Armature, damping and friction](joint-dynamics.md) | joint effects on the model or per robot |
| [Per-robot parameters](parameters.md) | domain randomization & parameter differentiation: inertias, body placements, gravity, joint effects, Log-Cholesky |

## Python

| Guide | |
|---|---|
| [Python bindings](python.md) | the modules, array conventions, copies and `out=`, threads, cached state, cost per call |
| [PyTorch](pytorch.md) | `articulus.torch`: differentiable dynamics on CPU and CUDA tensors, copies, CUDA graphs |
| [Compiling with `torch.compile`](torch-compile.md) | what traces, backends, recompilation, debugging, timings |
| [JAX](jax.md) | `articulus.jax`: XLA FFI on CPU SIMD and CUDA, `jit`/`vmap`/`grad`/`lax.scan`, contacts, domain randomization |

## Tools

| Guide | |
|---|---|
| [Viewer](viewer.md) | the browser viewer, for one robot or a scene |
| [Errors and invalid input](errors.md) | what is checked, what throws, and runtime validation |

Derivatives have their own section: [Differentiation](../differentiation/index.md).
