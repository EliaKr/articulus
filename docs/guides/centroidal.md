# Nonlinear effects, Coriolis and centroidal dynamics

The terms of the equation of motion, the energies, and the centroidal momentum, each as a vector, a dense
matrix or a matrix-free product.

## Nonlinear effects and the Coriolis matrix

=== "Python"

    ```python
    h = arti.nonlinear_effects(model, q, v)          # C(q, v) v + g(q), = rnea(q, v, 0)
    g = arti.generalized_gravity(model, q)           # g(q), = rnea(q, 0, 0)
    C = arti.coriolis_matrix(model, q, v)            # (nv, nv)
    y = arti.coriolis_matvec(model, q, v, x)         # C x, without forming C
    y = arti.coriolis_transpose_matvec(model, q, v, x)   # C^T x
    ```

=== "C++"

    ```cpp
    articulus::nonlinear_effects(model, workspace, q, v, h);           // nv values
    articulus::generalized_gravity(model, workspace, q, g);
    articulus::DerivativeWorkspace<double> derivatives(model);
    articulus::coriolis_matrix(model, workspace, derivatives, q, v, C); // C[row * nv + column]
    articulus::coriolis_matvec(model, workspace, q, v, x, y);           // C x, without forming C
    articulus::coriolis_transpose_matvec(model, workspace, q, v, x, y); // C^T x
    ```

| Quantity | Equals | Includes |
|---|---|---|
| `nonlinear_effects` | `rnea(q, v, 0)` | Coriolis, gravity, damping, friction, external forces |
| `generalized_gravity` | `rnea(q, 0, 0)` without external forces | gravity only; the gradient of the potential energy |
| `coriolis_matrix` | $\boldsymbol{C}$ with $\dot{\boldsymbol{M}} - 2\boldsymbol{C}$ skew-symmetric | velocity products only: $\boldsymbol{C} \boldsymbol{v} + \boldsymbol{g}$ is `nonlinear_effects` without damping or friction |

## Energies

=== "Python"

    ```python
    V = arti.potential_energy(model, q)                    # -m g . c(q)
    T = arti.kinetic_energy(model, q, v)                   # 1/2 v^T M v, armature included
    V, q_bar = arti.potential_energy_vjp(model, q)         # q_bar = g(q)
    T, q_bar, v_bar = arti.kinetic_energy_vjp(model, q, v) # v_bar = M v
    ```

=== "C++"

    ```cpp
    const double V = articulus::potential_energy(model, workspace, q, q_bar);        // q_bar (optional) = g(q)
    const double T = articulus::kinetic_energy(model, workspace, q, v, q_bar, v_bar); // v_bar = M v
    ```

- **One pass each,** and one more for the gradient.
- **The kinetic energy's gradient in `q`** holds the joint velocities fixed. For a floating base, that
  means the base's body-frame velocity, in which the energy does not depend on the pose.

## Centroidal dynamics

=== "Python"

    ```python
    h = arti.centroidal_momentum(model, q, v)                       # 6 values, angular first
    h, dh = arti.centroidal_momentum_time_variation(model, q, v, a)
    A = arti.centroidal_map(model, q)                               # (6, nv)
    A, inertia, h = arti.centroidal_map(model, q, v)                # + the (6, 6) composite inertia
    dA = arti.centroidal_map_time_variation(model, q, v)            # dh = A a + dA v
    y = arti.centroidal_map_transpose_matvec(model, q, f)           # A^T f, without forming A
    dh_dq, dhdot_dq, dhdot_dv, dhdot_da = arti.centroidal_dynamics_derivatives(model, q, v, a)
    ```

=== "C++"

    ```cpp
    articulus::centroidal_momentum(model, workspace, q, v, h);       // h[0..3] angular, h[3..6] linear
    articulus::centroidal_momentum_time_variation(model, workspace, q, v, a, h, dh);
    articulus::centroidal_map(model, workspace, q, A);               // A[column * 6 + entry]
    articulus::centroidal_map(model, workspace, q, v, A, inertia, h);
    articulus::centroidal_map_time_variation(model, workspace, q, v, dA);
    articulus::centroidal_map_transpose_matvec(model, workspace, q, f, y);
    articulus::centroidal_dynamics_derivatives(model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
    ```

- **At the center of mass, in world axes, angular first.** (Pinocchio stores the linear part first.)
- **The time variation has no gravity:** its linear part is $m_{\mathrm{tot}}\,\boldsymbol{a}_{\mathrm{com}}$, and the linear force at a free root is
  $m_{\mathrm{tot}}(\boldsymbol{a}_{\mathrm{com}} - \boldsymbol{g})$.
- **Products:** `centroidal_map_matvec` is $\boldsymbol{\mathcal{A}}_G \boldsymbol{x}$, `centroidal_map_time_variation_matvec` and
  `_transpose_matvec` are $\dot{\boldsymbol{\mathcal{A}}}_G \boldsymbol{x}$ and $\dot{\boldsymbol{\mathcal{A}}}_G^{\mathsf T} \boldsymbol{f}$.
- **The tangent of $\boldsymbol{\mathcal{A}}_G$ along `dq`** is `centroidal_map_time_variation(q, dq)` (or `centroidal_map_jvp`, which also computes the tangent of the composite inertia).

## Derivatives

Every product above has a closed-form `_jvp` and `_vjp`, one or two passes over the tree, with no
second-order tensor:

=== "Python"

    ```python
    y, q_bar, v_bar, x_bar = arti.coriolis_matvec_vjp(model, q, v, x, y_bar)
    q_bar, v_bar, h = arti.centroidal_momentum_vjp(model, q, v, h_bar)
    g, dg = arti.generalized_gravity_jvp(model, q, dq)
    ```

=== "C++"

    ```cpp
    // Includes: <articulus/algorithm/{coriolis,centroidal,nonlinear_effects}_{jvp,vjp}.hpp>
    articulus::coriolis_matvec_jvp(model, workspace, jvp, q, v, x, dq, dv, dx, y, dy);
    articulus::coriolis_matvec_vjp(model, workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
    articulus::centroidal_momentum_vjp(model, workspace, vjp, q, v, h_bar, q_bar, v_bar, h);
    articulus::generalized_gravity_jvp(model, workspace, q, dq, g, dg);
    ```

The dense $\boldsymbol{C}$, $\boldsymbol{\mathcal{A}}_G$ and $\dot{\boldsymbol{\mathcal{A}}}_G$ have their own derivatives, one forward and one backward pass each. Their
tangents and cotangents have the matrix's layout:

```cpp
// Includes: <articulus/algorithm/{coriolis,centroidal}_{jvp,vjp}.hpp>
articulus::coriolis_matrix_jvp(model, workspace, derivatives, q, v, dq, dv, C, dC); // C may be null
articulus::coriolis_matrix_vjp(model, workspace, derivatives, q, v, C_bar, q_bar, v_bar);
articulus::centroidal_map_vjp(model, workspace, derivatives, q, A_bar, q_bar);
articulus::centroidal_map_time_variation_jvp(model, workspace, derivatives, q, v, dq, dv, dA, ddA);
articulus::centroidal_map_time_variation_vjp(model, workspace, derivatives, q, v, dA_bar, q_bar, v_bar);
```

## Batches

- **SIMD** (`articulus::simd`, `articulus.batch`): robot-major arrays, an energy per robot. Per-robot
  parameters apply.
- **CUDA** (`*_cuda` in Python): the state comes from the batch, with `x` in its `a`, `dx` in `da` and
  `y_bar` in `tau_bar` (`upload_cuda`, `upload_tangents_cuda`, `upload_cotangents_cuda`). Coordinate
  results land in the batch's `tau`, `rnea_jvp_dtau` and `rnea_vjp_*_bar` arrays.
  In C++, `cuda::centroidal_map_columns` gives $\boldsymbol{\mathcal{A}}_G$, $\dot{\boldsymbol{\mathcal{A}}}_G$ and the inertia together (in Python, use `centroidal_map_cuda(batch, velocity=True)`).

**C++ API reference:** [`articulus` dynamics & centroidal](../reference/cpp/articulus/dynamics.md), [`articulus` dynamics derivatives](../reference/cpp/articulus/dynamics-derivatives.md).
