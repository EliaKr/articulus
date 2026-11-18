# Tutorials

Ten short lessons that take you from loading a robot to differentiating its dynamics on a GPU. Each one
is a complete program in Python and in C++ (switch with the tabs; the choice sticks across pages), uses
the Unitree Go2 shipped in `assets/urdf/`, and checks its own results, so what you read is what runs.
Run them from the repository root.

| | Lesson | You will learn |
|---|---|---|
| 1 | [Models and URDF](01-models.md) | load a robot, read its bodies, frames and coordinates, build a model by hand |
| 2 | [Configurations and velocities](02-configurations.md) | why `q` and `v` have different sizes, and how to move on a robot's configuration space |
| 3 | [Kinematics, frames and Jacobians](03-kinematics.md) | poses, velocities, Jacobians, the center of mass, and reusing a workspace |
| 4 | [Dynamics](04-dynamics.md) | RNEA, ABA, the mass matrix, external forces, and a first simulation loop |
| 5 | [Derivatives](05-derivatives.md) | the analytical derivatives of the dynamics, and a linearization for MPC |
| 6 | [JVPs and VJPs](06-jvp-vjp.md) | derivatives along one direction, and gradients of a loss, without any matrix |
| 7 | [Many robots: SIMD](07-simd.md) | evaluate thousands of robots on the CPU |
| 8 | [Many robots: CUDA](08-cuda.md) | the same on a GPU, and keeping data on the device |
| 9 | [PyTorch](09-pytorch.md) | dynamics as differentiable PyTorch operations, and training through a rollout |
| 10 | [The viewer](10-viewer.md) | look at a robot in your browser |

Before you start, [install Articulus](../getting-started/installation.md). The programs are in
[`docs/tutorials/code/`](https://github.com/upatras-lar/articulus/tree/master/docs/tutorials/code).

!!! tip "Compiling the C++ programs"

    Every C++ lesson is one file that includes `<articulus/articulus.hpp>` and links the URDF loader.
    In a CMake project that found an installed Articulus (see
    [Installation](../getting-started/installation.md)):

    ```cmake
    add_executable(lesson 01_models.cpp)
    target_link_libraries(lesson PRIVATE articulus::articulus articulus::urdf)
    ```

    Lesson 7 runs fastest built with `-march=native` (the SIMD backend comes with `articulus::articulus`),
    lesson 8 is a `.cu` file that links `articulus::cuda`, and lesson 10 links `articulus::viewer`.
