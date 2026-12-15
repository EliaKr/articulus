# 12. Different parameters for every robot

Domain randomization, system identification and robust control evaluate the same robot with different
physical parameters. A batch can give **each robot its own** values, without building a model per robot.

| Parameter | Shape per robot | Upload |
|---|---|---|
| inertias: mass, center of mass, rotational inertia | one per body | `upload_inertias` |
| body placements (`child_to_parent_at_zero`) | one `SE3` or 3D offset per body | `upload_placements`, `upload_translations` |
| gravity | a 3-vector | `upload_gravity` |
| armature (rotor inertia) | `nv` values | `upload_armature` |
| viscous damping | `nv` values | `upload_damping` |
| Coulomb friction, and its velocity scale | `nv` values each | `upload_friction` |

Joint axes and the tree topology are the same for every robot.

Full runnable programs (run from the repository root):
[`13_parameters.py`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/13_parameters.py) ·
[`13_parameters.cpp`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/13_parameters.cpp) ·
[`13_parameters_cuda.cu`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/13_parameters_cuda.cu).

## Setup

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:setup"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:setup"
    ```

## The same values for every robot

When every robot shares the values, change the model instead. Each `with_*` method returns a new model:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:shared"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:shared"
    ```

## Values per robot

<video autoplay loop muted playsinline controls style="width:100%; max-width:720px; border-radius:8px; display:block; margin:1rem auto;">
  <source src="../assets/examples/10_dr_go2.mp4" type="video/mp4">
</video>

*From [Example 10 — Domain-randomized learning](../examples/10_pytorch_domain_randomized_learning.md): batched Go2 rollouts with per-robot randomized masses and inertias.*

Upload the values to the batch's workspace. Every array has the robot first:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:upload"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:upload"
    ```

Every algorithm of the batch then uses each robot's own values: the dynamics, the center of mass, the
derivatives, the JVPs and the VJPs. Each robot's row is what the single-robot function gives for a model
with that robot's values:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:check"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:check"
    ```

## Resets

Episodes end at different times. `robots=` uploads new values for some robots only, and the others keep
theirs. `clear_parameter_overrides` returns every robot to the model's values and frees the memory:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:reset"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:reset"
    ```

- **Cost.** An upload computes derived values on the host, so it belongs in a reset, not in every step.
  [The benchmarks](../benchmarks/parameters.md) have the costs.
- **Checks.** Host uploads check their values: masses not negative, inertias symmetric, everything finite.

## Derivatives

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:derivatives"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:derivatives"
    ```

## Differentiating with respect to parameters

![System identification parameter recovery using analytical parameter derivatives and Log-Cholesky SPD inertias](../assets/examples/08_sysid-light.svg#only-light)
![System identification parameter recovery using analytical parameter derivatives and Log-Cholesky SPD inertias](../assets/examples/08_sysid-dark.svg#only-dark)

*From [Example 08 — System identification](../examples/08_system_identification.md): recovering inertial parameters, damping, and friction with analytical parameter derivatives and Log-Cholesky SPD inertias.*

Beyond evaluating state derivatives at per-robot parameters, all six dynamics operators (`rnea`, `aba`,
`constrained_aba`, `impulse_dynamics`, `step`, `constrained_step`) compute **analytical JVPs and VJPs
with respect to the parameters themselves** — physical inertias (`mass`, `com`, `inertia_com`) or
standard barycentric `inertial_params` (`10` per body), body placements (`placements` as 6D
right-trivialized twists or `translations` as 3D link offsets), `gravity`, `armature`, `damping`, and
`friction` — with zero overhead when omitted. For linear-in-parameters system identification,
`joint_torque_regressor`, `rnea_gravity_jacobian`, and `rnea_joint_dynamics_jacobian` assemble the dense
RNEA parameter Jacobians directly:

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:param_diff"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters.cpp:param_diff"
    ```

- **Multi-tangent JVP:** `param_tangents=` also works with `tangent_group=k` (sharing one primal pass
  and factorization across $k$ state-and-parameter perturbation directions).
- **Physically consistent inertias:** when optimizing full 10-DoF link inertias `inertial_params`,
  parameterize them through `log_cholesky_to_inertial_params` (and `inertial_params_to_log_cholesky`,
  available in C++, Python, and `articulus.torch`) so every unconstrained update stays strictly SPD.
  See [Physically consistent inertias (Log-Cholesky)](../guides/parameters.md#physically-consistent-inertias-log-cholesky) and
  [Example 08 — System identification](../examples/08_system_identification.md).
- **CUDA:** the exact same `param_tangents=` / `param_grads=` kwargs and `*_cuda` zero-copy regressor
  bindings are available on `articulus.cuda`.

## Avoiding copies

A parameter upload is not just a copy: from the host, it checks the values and computes derived ones before
they reach the batch, then transfers them. That is fine at a reset, too slow for every step on the GPU. From
device memory, one small kernel copies them into the batch instead, converting the inertias on the way:

| | From the host | From device memory |
|---|---|---|
| **Python** | `upload_gravity(array)` and the others: NumPy, checked | `upload_gravity_cuda(tensor)` and the others: CUDA tensors |
| **C++** | `upload_gravity(values)` and the others, `std::vector` | `upload_gravity_device(pointer, robots, count, stream)` and the others |
| **Work** | checks and derived values on the host, then a host-to-device transfer | a device-to-device copy (a conversion for the inertias); no host transfer, no synchronization |
| **Checks** | masses, symmetry, finiteness, robot indices | none: a robot outside the batch is skipped |

- **Ordered on a stream,** the device uploads can be captured in a CUDA graph, so domain randomization can
  redraw the parameters on the GPU at every reset, or at every step.
- **Resets:** `robots` is a CUDA `int32` tensor (Python) or a device array (C++) of the robots to change.
- **Device shapes are flat per robot:** `mass` `(robots, nb)`, `com` `(robots, nb * 3)`, `inertia_com`
  `(robots, nb * 9)`.
- **SIMD** has only host uploads: they write into the workspace's storage, and belong in resets.
- **Not zero-copy yet:** unlike the state, the parameters cannot be bound to your own arrays; every change
  goes through an upload.

Full CUDA C++ program:
[`13_parameters_cuda.cu`](https://github.com/upatras-lar/articulus/blob/master/docs/tutorials/code/13_parameters_cuda.cu).

=== "Python"

    ```python
    --8<-- "docs/tutorials/code/13_parameters.py:cuda"
    ```

=== "C++"

    ```cpp
    --8<-- "docs/tutorials/code/13_parameters_cuda.cu:cuda"
    ```

**In PyTorch,** make a workspace with `at.make_workspace`, upload to it with `at.upload_gravity` and the
others, and pass it with `workspace=`. CUDA tensors take the device path, with no host round trip:

```python
--8<-- "docs/tutorials/code/13_parameters.py:torch"
```

To **differentiate through the parameters in PyTorch**, pass them directly as keyword arguments (`mass`,
`com`, `inertia_com` or `inertial_params`, `placements` as `at.SE3` or 3D link offsets, `gravity`,
`armature`, `damping`, `friction`) to `at.aba`, `at.rnea`, `at.constrained_aba`, `at.impulse_dynamics`,
`at.step`, or `at.constrained_step`. Unbatched tensors (e.g. `(nb,)` or `(3,)`) are broadcast across the
batch and their gradients are automatically summed across all robots in `backward()`:

```python
--8<-- "docs/tutorials/code/13_parameters.py:torch_diff"
```

## Next

- [Tutorial 13](13-viewer.md): the browser viewer.
- [Per-robot parameters & system ID](../guides/parameters.md) in the guides (including Log-Cholesky SPD
  inertias and joint dynamics).
