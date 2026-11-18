# Nonlinear effects, Coriolis and centroidal dynamics

`nonlinear_effects(q, v)` is `rnea(q, v, 0)`: `C(q, v) v + g(q)`, plus damping, friction and any external forces, as
RNEA has them. `coriolis_matrix` is Pinocchio's factorization, in which `dM/dt - 2C` is skew-symmetric. It collects
velocity products only, so `C v + g` equals `nonlinear_effects` on a model with no damping or friction.
`nonlinear_effects_jvp` and `nonlinear_effects_vjp` are in `algorithm/nonlinear_effects_jvp.hpp` and
`algorithm/nonlinear_effects_vjp.hpp`.

```cpp
articulus::nonlinear_effects(model, workspace, q, v, h);                 // nv values
articulus::DerivativeWorkspace<double> derivatives(model);
articulus::coriolis_matrix(model, workspace, derivatives, q, v, C);      // C[row * nv + column]
articulus::coriolis_matvec(model, workspace, q, v, x, y);                // C x, without forming C
articulus::coriolis_transpose_matvec(model, workspace, q, v, x, y);      // C^T x
```

`generalized_gravity` is `g(q)` alone, `rnea(q, 0, 0)` without external forces, and the gradient of the potential
energy. The kinetic energy is `1/2 v^T M v` for the `M` that `crba` reports, armature included, and its gradient in `q`
holds the joint velocities fixed (for a floating base, the body velocities, in which it does not depend on the pose).
Each costs one pass, and one more for a gradient:

```cpp
articulus::generalized_gravity(model, workspace, q, g);                  // nv values
articulus::generalized_gravity_jvp(model, workspace, q, dq, g, dg);
articulus::generalized_gravity_vjp(model, workspace, q, g_bar, g, q_bar);
double V = articulus::potential_energy(model, workspace, q, q_bar);      // q_bar (optional) = g(q)
double T = articulus::kinetic_energy(model, workspace, q, v, q_bar, v_bar);  // v_bar = M v
```

The centroidal functions use Pinocchio's convention, at the center of mass in world axes, in Articulus's order:
**angular first**, where Pinocchio stores the linear part first. The time variation is the plain derivative with no
gravity, so its linear part is `m a_com`, and the wrench at a free root is `m (a_com - g)`.

```cpp
articulus::centroidal_momentum(model, workspace, q, v, h);               // h[0..3] angular, h[3..6] linear
articulus::centroidal_momentum_time_variation(model, workspace, q, v, a, h, dh);
articulus::centroidal_map(model, workspace, q, A);                       // A_G, A[column * 6 + entry]
articulus::centroidal_map(model, workspace, q, v, A, inertia, h);        // with the composite inertia, 6 x 6
articulus::centroidal_map_time_variation(model, workspace, q, v, dA);    // dh = A_G a + dA_G v
articulus::centroidal_map_transpose_matvec(model, workspace, q, f, y);   // A_G^T f, without forming A_G
articulus::centroidal_dynamics_derivatives(model, workspace, q, v, a, dh_dq, dhdot_dq, dhdot_dv, dhdot_da);
```

`centroidal_map_matvec` is `A_G x`, the momentum of `x`; `centroidal_map_time_variation_matvec` and
`centroidal_map_time_variation_transpose_matvec` are `dA_G x` and `dA_G^T f`. Every product has a closed-form `_jvp`
and `_vjp`, with no second-order tensor and one or two passes over the tree, including those second order in `q`:

```cpp
articulus::coriolis_matvec_jvp(model, workspace, jvp, q, v, x, dq, dv, dx, y, dy);
articulus::coriolis_matvec_vjp(model, workspace, vjp, q, v, x, y_bar, y, q_bar, v_bar, x_bar);
articulus::centroidal_momentum_vjp(model, workspace, vjp, q, v, h_bar, q_bar, v_bar, h);
articulus::centroidal_map_time_variation_matvec_vjp(model, workspace, vjp, q, v, x, h_bar, q_bar, v_bar, x_bar, h);
```

The dense `C`, `A_G` and `dA_G` have their own derivatives, one forward and one backward pass each instead of one
matrix-free product per column. Cotangents and tangents have the layout of the matrix they belong to:

```cpp
articulus::coriolis_matrix_jvp(model, workspace, derivatives, q, v, dq, dv, C, dC);          // C may be null
articulus::coriolis_matrix_vjp(model, workspace, derivatives, q, v, C_bar, q_bar, v_bar);
articulus::centroidal_map_vjp(model, workspace, derivatives, q, A_bar, q_bar);
articulus::centroidal_map_time_variation_jvp(model, workspace, derivatives, q, v, dq, dv, dA, ddA);
articulus::centroidal_map_time_variation_vjp(model, workspace, derivatives, q, v, dA_bar, q_bar, v_bar);
```

The tangent of `A_G` along `dq` needs no function of its own: it is `centroidal_map_time_variation(q, dq)`.

`simd::` takes robot-major arrays (an energy is `energy[robot]`), and honors per-robot
parameters. `cuda::` reads the
state from the batch, with `x` in its `a`, `dx` in its `da` and `y_bar` in its `tau_bar`, writes coordinate results to
`tau_data`, `rnea_jvp_dtau_device` and `rnea_vjp_*_bar_device`, and takes 6-vectors and maps as device arrays
(`cuda::centroidal_map_columns` for `A_G`, `dA_G` and the inertia together). The dense derivatives read `dq` and `dv`
from the batch as well, take their matrices and cotangents as device arrays and leave `q_bar` and `v_bar` in
`rnea_vjp_*_bar_device`.
