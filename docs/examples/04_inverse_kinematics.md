# 04 — inverse_kinematics

Newton-Raphson on `SE(3)` targets: measure a pose error, solve a damped least-squares step with the
frame Jacobian, apply it on the manifold. Snippets below are C++; the Python port is a line-for-line
translation.

## Walkthrough

The error is a proper tangent-space quantity, not a quaternion or matrix difference: position is a
plain subtraction, orientation is the rotation vector that takes the current orientation to the
target one (the SO(3) logarithm):

```cpp
const Vec3<double> e_position = target.translation - pose.translation;
const Vec3<double> e_rotation = (target.rotation * pose.rotation.inverse()).log();
Vec e = position_only ? Vec { e_position.x, e_position.y, e_position.z }
                      : Vec { e_rotation.x, e_rotation.y, e_rotation.z, e_position.x,
                            e_position.y, e_position.z };
```

`frame_jacobian` in `LocalWorldAligned` coordinates matches that layout (rows 0-2 angular, 3-5
linear); the poses are already in the workspace from the kinematics call above, so this only builds
the support path, not a fresh forward pass:

```cpp
frame_jacobian(model, workspace, frame, J.data(), ReferenceFrame::LocalWorldAligned);
const int first_row = position_only ? 3 : 0;
const auto entry = [&](int row, int column) { return J[6 * column + first_row + row]; };
```

The damped least-squares (Levenberg-Marquardt) step solves a `rows × rows` system — `rows` is 3 or 6,
not `nv` — because on most robots there are more joints than error dimensions:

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

`dq = Jᵀ y` is `Jᵀ (J Jᵀ + λ² I)⁻¹ e`: the minimum-norm solution of the underdetermined `J dq = e`.
The step is bounded (a far target would otherwise overshoot the linearization), then applied with
`integrate` — never `q += dq` — and joint limits are clamped coordinate-wise:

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

Each target is the pose of the same frame at a nearby random configuration (interpolated 70% of the
way from neutral), so solving from the neutral pose is a fair, always-reachable test rather than an
adversarial one:

```cpp
random_configuration(model, rng, q_random.data());
interpolate(model, q_start.data(), q_random.data(), 0.7, q_goal.data());
forward_frame_kinematics(model, scratch, q_goal.data(), no_bodies, frames.data());
const SE3<double> goal = frames[frame];
```

## Options

`--robot panda`, `--frame NAME` (default `panda_ee`), `--targets N`, `--position-only`, `--seed N`,
`--viewer` (watches each target's iterations).

## Try it

```sh
./articulus_example_04_inverse_kinematics --position-only --targets 3
./articulus_example_04_inverse_kinematics --viewer
```

`--position-only` drops to a 3-row Jacobian and usually converges in fewer iterations; with
`--viewer`, each displayed frame is one Newton iteration, paced to 20/s.
