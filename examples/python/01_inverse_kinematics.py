"""Inverse kinematics by Newton-Raphson. To reach a target pose, repeat: measure the pose error e of a
frame, solve  J dq = e  with the frame Jacobian in a damped least-squares sense, and move the
configuration along dq on the manifold (integrate). The Jacobian comes straight from Articulus; the
error uses the SO(3) logarithm, so orientation errors are proper rotation vectors."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, default_frame, load_robot, parse_args, rotation_log

LWA = arti.ReferenceFrame.LOCAL_WORLD_ALIGNED


def solve_ik(model, workspace, frame, target, position_only, q, tolerance, max_iterations, on_iteration):
    """Moves q so that `frame` reaches the 4x4 pose `target`. Returns (q, iterations, error norm, converged).
    on_iteration(q, error) is called after every update (printing, the viewer)."""
    damping = 1e-3          # Levenberg-Marquardt: keeps the step bounded near singularities
    lower, upper = model.lower_q_limits, model.upper_q_limits
    # --8<-- [start:ik_step]
    for iteration in range(max_iterations):
        pose = arti.forward_frame_kinematics(model, q, workspace=workspace)[1][frame]

        # Error in the world frame: position difference and the rotation that takes the current
        # orientation to the target one (as a rotation vector).
        e_position = target[:3, 3] - pose[:3, 3]
        e_rotation = rotation_log(target[:3, :3] @ pose[:3, :3].T)
        e = e_position if position_only else np.concatenate([e_rotation, e_position])
        error = float(np.linalg.norm(e))
        on_iteration(q, error)
        if error < tolerance:
            return q, iteration, error, True

        # World-axes Jacobian of the frame origin (rows: angular 0-2, linear 3-5). The poses are already
        # in the workspace, so this only builds the support path.
        J = arti.frame_jacobian(model, frame, LWA, workspace=workspace)
        J = J[3:] if position_only else J
        # dq = J^T (J J^T + damping^2 I)^-1 e
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(J.shape[0]), e)
        largest = np.abs(dq).max()
        if largest > 0.5:   # bound the step (a far target would otherwise overshoot the linearization)
            dq *= 0.5 / largest
        q = np.clip(arti.integrate(model, q, dq, 1.0), lower, upper)   # clamp the coordinates with finite limits
    # --8<-- [end:ik_step]
    return q, max_iterations, error, False


args = parse_args("Newton-Raphson inverse kinematics.", robots=("panda",),
                  options=[("frame", str, None, "frame to move (default: end effector / foot)"),
                           ("targets", int, 5, "number of random targets"),
                           ("position-only", "flag", False, "reach the position only"),
                           ("seed", int, 3, "random seed")])
robot = load_robot(args.robot, False)
display = Display(robot, args)
model = robot.model
frame_name = args.frame or default_frame(args.robot)
frame = model.frame_index(frame_name)
workspace, scratch = arti.Workspace(model), arti.Workspace(model)
q_start = arti.neutral(model)

report = Report()
converged = total_iterations = 0
clock = [0.0]
print(f"{args.robot}, frame '{frame_name}', {'position' if args.position_only else 'pose'} target, "
      f"damped least squares (lambda = 1e-3)")
for target in range(args.targets):
    # A reachable target: the pose of the frame at a random configuration (kept near the neutral one so
    # that plain Newton-Raphson from the neutral configuration is a fair test).
    q_goal = arti.interpolate(model, q_start, arti.random_configuration(model, seed=args.seed * 1000 + target), 0.7)
    goal = arti.forward_frame_kinematics(model, q_goal, workspace=scratch)[1][frame]
    print(f"target {target}: ({goal[0, 3]:.3f}, {goal[1, 3]:.3f}, {goal[2, 3]:.3f})")

    def on_iteration(q, error):
        if target == 0:
            print(f"    error {error:.3e}")
        display.show(clock[0], q)
        clock[0] += 1.0 / 20.0   # 20 iterations per second when watching

    q, iterations, error, ok = solve_ik(model, workspace, frame, goal, args.position_only, q_start.copy(), 1e-9, 100, on_iteration)
    converged += ok
    total_iterations += iterations
    print(f"  -> {'converged' if ok else 'did NOT converge'} after {iterations} iterations, error {error:.2e}")
report.check(converged == args.targets, f"{converged}/{args.targets} targets reached (tolerance 1e-9)")
report.check(total_iterations / max(1, args.targets) < 30, "quadratic convergence: fewer than 30 iterations per target on average")
sys.exit(report.finish())
