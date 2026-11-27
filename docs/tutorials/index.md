# Tutorials

Thirteen short lessons that take you from loading a robot to differentiating its dynamics on a GPU. Each one
is a complete program in Python and (except the two PyTorch lessons) in C++ (switch with the tabs; the choice sticks across pages), uses
the Unitree Go2 shipped in `assets/urdf/`, and checks its own results, so what you read is what runs.
Run them from the repository root.

| | Lesson | You will learn |
|---|---|---|
| 1 | [Models and URDF](01-models.md) | load a robot, read its bodies, frames and coordinates, build a model by hand |
| 2 | [Configurations and velocities](02-configurations.md) | why `q` and `v` have different sizes, and how to move on a robot's configuration space |
| 3 | [Kinematics, frames and Jacobians](03-kinematics.md) | poses, velocities, Jacobians, the center of mass, and reusing a workspace |
| 4 | [Dynamics](04-dynamics.md) | RNEA, ABA, the mass matrix, external forces, and a first simulation loop |
| 5 | [Derivatives](05-derivatives.md) | the analytical derivatives of the dynamics and of external forces, and a linearization for MPC |
| 6 | [JVPs and VJPs](06-jvp-vjp.md) | derivatives along one direction, and gradients of a loss, without any matrix |
| 7 | [Many robots: SIMD](07-simd.md) | evaluate thousands of robots on the CPU, with and without copies |
| 8 | [Many robots: CUDA](08-cuda.md) | the same on a GPU: uploads, `bind` and `out=` |
| 9 | [PyTorch](09-pytorch.md) | dynamics as differentiable PyTorch operations, and training through a rollout |
| 10 | [The viewer](10-viewer.md) | look at one robot, or a whole scene, in your browser |
| 11 | [Contacts and constrained dynamics](11-contacts.md) | given contact forces, solving for them, on one robot, SIMD and CUDA |
| 12 | [Different parameters for every robot](12-parameters.md) | masses, gravity and friction per robot, for domain randomization |
| 13 | [Compiling with `torch.compile`](13-compile.md) | compile a training loop around the dynamics, forward and backward |

Before you start, [install Articulus](../getting-started/installation.md). Every lesson links to its
complete program in
[`docs/tutorials/code/`](https://github.com/upatras-lar/articulus/tree/master/docs/tutorials/code). The code
blocks on each page also form a continuous program: copy them in order from top to bottom to run the whole
lesson (in C++, close `main()` with `}` at the end, or download the linked `.cpp`/`.cu` file).

!!! tip "Compiling the C++ programs"

    Every C++ lesson is one file that includes `<articulus/articulus.hpp>` and links the URDF loader.
    The programs also include
    [`tutorial.hpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/tutorial.hpp),
    from the same folder: a few helpers to print and check results (`tutorial::allclose`,
    `tutorial::times`, ...), like NumPy does in the Python programs. They are not part of Articulus.
    In a CMake project that found an installed Articulus (see
    [Installation](../getting-started/installation.md)):

    ```cmake
    add_executable(lesson 01_models.cpp)
    target_link_libraries(lesson PRIVATE articulus::articulus articulus::urdf)
    ```

    - Lessons 7, 11 and 12 run fastest built with `-march=native`. The SIMD backend comes with
      `articulus::articulus`.
    - Lessons 8, 11 and 12 have `.cu` programs that link `articulus::cuda`.
    - Lesson 10 links `articulus::viewer`.
