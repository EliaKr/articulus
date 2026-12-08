# 01. Inverse kinematics

[:fontawesome-brands-github: C++](https://github.com/upatras-lar/articulus/blob/master/examples/cpp/01_inverse_kinematics.cpp){ .md-button } [:fontawesome-brands-github: Python](https://github.com/upatras-lar/articulus/blob/master/examples/python/01_inverse_kinematics.py){ .md-button } [:fontawesome-brands-github: PyTorch](https://github.com/upatras-lar/articulus/blob/master/examples/pytorch/01_inverse_kinematics.py){ .md-button }

## The big picture

Inverse kinematics is an optimization problem on a manifold: find `q` such that a frame reaches a
target pose. The example solves it with the standard recipe — linearize the forward map with a
Jacobian, solve a damped least-squares step in the tangent space, apply the step with `integrate`,
repeat until the error is small — and the whole file is really just that loop, called once per
target, with the targets themselves generated so that every one is guaranteed reachable (interpolated
from a random nearby configuration, not placed adversarially).

## Walkthrough

The error is a proper tangent-space quantity, not a quaternion or matrix difference: position is a
plain subtraction, orientation is the rotation vector that takes the current orientation to the
target one:

```cpp
const Vec3<double> e_position = target.translation - pose.translation;
const Vec3<double> e_rotation = (target.rotation * pose.rotation.inverse()).log();
Vec e = position_only ? Vec { e_position.x, e_position.y, e_position.z }
                      : Vec { e_rotation.x, e_rotation.y, e_rotation.z, e_position.x,
                            e_position.y, e_position.z };
```

> **`SO3::log()`** — the `SO(3)` logarithm: the rotation vector (axis times angle) that, exponentiated,
> gives that rotation back. `target.rotation * pose.rotation.inverse()` is "the rotation that takes the
> current orientation to the target one," and its logarithm is therefore a genuine 3-vector orientation error,
> safe to feed into a least-squares solve the way a quaternion or matrix difference would not be.

`frame_jacobian` in `LocalWorldAligned` coordinates matches that `[rotation; position]` layout (rows
0-2 angular, 3-5 linear); the poses are already in the workspace from the kinematics call just
before this, so the call only builds the support path, not a fresh forward pass:

```cpp
frame_jacobian(model, workspace, frame, J.data(), ReferenceFrame::LocalWorldAligned);
const int first_row = position_only ? 3 : 0;
const auto entry = [&](int row, int column) { return J[6 * column + first_row + row]; };
```

> **`frame_jacobian(model, workspace, frame, J, reference_frame)`** (the overload without `q`) —
> reads the body poses already cached in `workspace` from the `forward_frame_kinematics` call this
> iteration already made, rather than recomputing them; the overload that does take `q` would redo
> that work.

Linearizing the pose error around the current `q`, a step $\delta \boldsymbol{q}$ changes it by
$\boldsymbol{e}(\boldsymbol{q}+\delta \boldsymbol{q})\approx \boldsymbol{e}(\boldsymbol{q}) - \boldsymbol{J}(\boldsymbol{q})\,\delta \boldsymbol{q}$ — so driving the error to zero in one Newton step means
solving $\boldsymbol{J}\,\delta \boldsymbol{q} = \boldsymbol{e}$ for $\delta \boldsymbol{q}$. With more joints than error rows (`nv > rows` on most
robots), this is underdetermined; among all solutions, the minimum-norm one is
$\delta \boldsymbol{q} = \boldsymbol{J}^{\mathsf T}(\boldsymbol{J}\boldsymbol{J}^{\mathsf T})^{-1}\boldsymbol{e}$ (the Moore-Penrose pseudoinverse for a wide $\boldsymbol{J}$), and
adding $\lambda^2 \boldsymbol{I}$ before inverting is the Levenberg-Marquardt damping that keeps the solve
well-posed as $\boldsymbol{J}$ loses rank near a singularity, at the cost of no longer hitting the target in
exactly one step. The code solves the `rows × rows` system $(\boldsymbol{J}\boldsymbol{J}^{\mathsf T}+\lambda^2\boldsymbol{I})\boldsymbol{y}=\boldsymbol{e}$ for $\boldsymbol{y}$
first, then recovers $\delta \boldsymbol{q} = \boldsymbol{J}^{\mathsf T}\boldsymbol{y}$ — cheaper than forming or inverting anything
`nv × nv`, and well-posed near a singularity by the same damping argument:

```cpp
std::vector<double> A(rows * rows, 0.0);
for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < rows; ++c) {
        for (int k = 0; k < nv; ++k) {
            A[r * rows + c] += entry(r, k) * entry(c, k);
        }
    }
    A[r * rows + r] += damping * damping;
}
const Vec y = solve_spd(A, e);
for (int k = 0; k < nv; ++k) {
    dq[k] = 0;
    for (int r = 0; r < rows; ++r) {
        dq[k] += entry(r, k) * y[r];
    }
}
```

> **`solve_spd(A, b)`** (example helper, `common.hpp`, not part of the library) — a Cholesky solve of
> a symmetric positive-definite system; `A = J Jᵀ + λ²I` is SPD by construction (any `J Jᵀ` is
> positive semi-definite, and `λ²I` with `λ > 0` makes it strictly positive-definite), which is what
> makes this cheap solve valid in place of a general linear solve the library doesn't provide.

The step is bounded (a far target would otherwise overshoot the linearization this is all based on),
then applied with `integrate` — never `q += dq` — and joint limits are clamped coordinate-wise:

```cpp
double largest = 0;
for (const double x : dq) {
    largest = std::max(largest, std::abs(x));
}
const double scale = largest > 0.5 ? 0.5 / largest : 1.0;
for (double& x : dq) {
    x *= scale;
}
integrate(model, q.data(), dq.data(), 1.0, q.data());
for (int i = 0; i < model.nq(); ++i) {
    q[i] = std::clamp(q[i], model.lower_q_limits()[i], model.upper_q_limits()[i]);
}
```

> **`integrate(model, q, v, dt, q_out)`** with `dt = 1.0` — applies the full computed step `dq` in
> one call; the manifold-correct way to move `q`, as opposed to `q += dq`, which would be wrong for
> any joint whose `nq != nv` (none on the panda used here, but the right habit regardless, since
> `integrate` always applies, even where it happens to coincide with plain addition).

Each target is the pose of the same frame at a nearby random configuration (interpolated 70% of the
way from neutral), so solving from the neutral pose is a fair, always-reachable test rather than an
adversarial one:

```cpp
random_configuration(model, rng, q_random.data());
interpolate(model, q_start.data(), q_random.data(), 0.7, q_goal.data());
forward_frame_kinematics(model, scratch, q_goal.data(), no_bodies, frames.data());
const SE3<double> goal = frames[frame];
```

> **`interpolate(model, q1, q2, alpha, q_out)`** — the manifold-correct blend between two
> configurations at fraction `alpha` (e.g. spherical interpolation for a quaternion, not a linear
> blend of its four numbers); `alpha = 0.7` biases the target most of the way toward the random pose
> while staying closer to it than a full step would.

## Options

`--robot panda`, `--frame NAME` (default `panda_ee`), `--targets N`, `--position-only`, `--seed N`,
`--viewer` (watches each target's iterations).

## Try it

=== "C++"

    ```sh
    ./articulus_example_01_inverse_kinematics --position-only --targets 3
    ./articulus_example_01_inverse_kinematics --viewer
    ```

=== "Python"

    ```sh
    python examples/python/01_inverse_kinematics.py --position-only --targets 3
    python examples/python/01_inverse_kinematics.py --viewer
    ```

=== "PyTorch"

    ```sh
    python examples/pytorch/01_inverse_kinematics.py --batch 64
    ```

`--position-only` drops to a 3-row Jacobian and usually converges in fewer iterations; with
`--viewer`, each displayed frame is one Newton iteration, paced to 20/s.
