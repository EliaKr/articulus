# Tutorials

A hands-on series of short tutorials taking you from loading a URDF model to differentiating batched
dynamics on the GPU with contacts, per-robot parameters, PyTorch, and JAX.

Every tutorial is a complete, self-checking program built around the Unitree Go2 model in `assets/urdf/`
(run the programs from the repository root). All non-ML tutorials are shown in both Python and C++ —
pick a language tab and your choice persists across pages.

| | Tutorial | You will learn |
|---|---|---|
| 1 | [Models, URDF, and MJCF](01-models.md) | load robots from URDF and MJCF, read bodies, frames and coordinates, build a model by hand |
| 2 | [Configurations and velocities](02-configurations.md) | why `q` and `v` have different sizes, and how to move on a robot's configuration space |
| 3 | [Kinematics, frames and Jacobians](03-kinematics.md) | poses, velocities, accelerations, Jacobians, the center of mass, and reusing a workspace |
| 4 | [Dynamics](04-dynamics.md) | RNEA, ABA, the mass matrix, external forces, and a first simulation loop |
| 5 | [Derivatives](05-derivatives.md) | the analytical derivatives of the dynamics and of external forces, and a linearization for MPC |
| 6 | [JVPs and VJPs](06-jvp-vjp.md) | derivatives along one direction, and gradients of a loss, without any matrix |
| 7 | [Many robots: SIMD](07-simd.md) | evaluate thousands of robots on the CPU, with and without copies |
| 8 | [Many robots: CUDA](08-cuda.md) | the same on a GPU: uploads, `bind` and `out=` |
| 9 | [PyTorch](09-pytorch.md) | dynamics as differentiable PyTorch operations, and training through a rollout |
| 10 | [JAX](10-jax.md) | dynamics as XLA FFI custom calls, `lax.scan` rollouts, `vmap` domain randomization, and `jacfwd` |
| 11 | [The viewer](11-viewer.md) | look at one robot, or a whole scene, in your browser |
| 12 | [Contacts and constrained dynamics](12-contacts.md) | given contact forces, solving for them, on one robot, SIMD and CUDA |
| 13 | [Different parameters for every robot](13-parameters.md) | masses, gravity and friction per robot, for domain randomization |
| 14 | [Compiling with `torch.compile`](14-compile.md) | compile a training loop around the dynamics, forward and backward |

Before you start, [install Articulus](../getting-started/installation.md). Every tutorial links to its
complete program in
[`docs/tutorials/code/`](https://github.com/upatras-lar/articulus/tree/master/docs/tutorials/code). The code
blocks on each page also form a continuous program: copy them in order from top to bottom to run the whole
tutorial (in C++, close `main()` with `}` at the end, or download the linked `.cpp`/`.cu` file).

!!! tip "Compiling the C++ programs"

    Every C++ tutorial is one file that includes `<articulus/articulus.hpp>` and links `articulus::io` (URDF and MJCF loaders).
    The programs also include
    [`tutorial.hpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/tutorial.hpp),
    from the same folder: a few helpers to print and check results (`tutorial::allclose`,
    `tutorial::times`, ...), like NumPy does in the Python programs. They are not part of Articulus.
    In a CMake project that found an installed Articulus (see
    [Installation](../getting-started/installation.md)):

    ```cmake
    add_executable(tutorial 01_models.cpp)
    target_link_libraries(tutorial PRIVATE articulus::articulus articulus::io)
    ```

    - Tutorials 7, 12 and 13 run fastest built with `-march=native`. The SIMD backend comes with
      `articulus::articulus`.
    - Tutorials 8, 12 and 13 have `.cu` programs that link `articulus::cuda`.
    - Tutorial 11 links `articulus::viewer`.
