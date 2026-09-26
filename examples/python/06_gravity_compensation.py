"""Gravity compensation of a fixed-base arm. RNEA with zero velocity and acceleration returns exactly the
joint torques that hold the arm still against gravity, g(q) = RNEA(q, 0, 0). Three phases:
  1. hold: tau = g(q) alone keeps the arm where it is (it floats: no stiffness, no drift);
  2. push: a velocity kick moves the floating arm, joint damping lets it coast to a stop;
  3. regulate: PD toward a target on top of the gravity term (tau = g(q) + Kp e - Kd v)."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, load_robot, parse_args, step_dynamics

args = parse_args("Gravity compensation of a fixed-base arm.", robots=("panda",), seconds=10.0, dt=1e-3,
                  options=[("kp", float, 150.0, "regulation position gain"),
                           ("damping", float, 8.0, "joint damping during the push phase")])
robot = load_robot(args.robot, False)
display = Display(robot, args)
model, dt = robot.model, args.dt
nv = model.nv
kp = args.kp
kd = 0.12 * kp   # damping ratio ~0.5 on the heavy joints, overdamped (and stable) on the light ones

q = arti.neutral(model)
q[1] = -0.5   # start away from the neutral pose so the gravity torques are not trivial
q[3] = -2.0
q_hold = q.copy()
q_target = q.copy()
q_target[0] += 0.8
q_target[2] -= 0.6
q_target[5] += 0.5
v = np.zeros(nv)

workspace, plant = arti.Workspace(model), arti.Workspace(model)
zero = np.zeros(nv)
gravity_torque = lambda q: arti.rnea(model, q, zero, zero, workspace=workspace)   # g(q) = RNEA(q, 0, 0)
print(f"{args.robot}: gravity torques at the start (N m): " + " ".join(f"{x:.2f}" for x in gravity_torque(q)[:7]))

hold_end, push_end, total = 2.0, 5.0, args.seconds
drift = speed_after_push = speed_before_regulation = error_end = 0.0
pushed = False
steps = int(total / dt)
for step in range(steps + 1):
    t = step * dt
    display.show(t, q)
    g = gravity_torque(q)
    phase = "hold" if t < hold_end else ("push" if t < push_end else "regulate")
    if t < hold_end:
        tau = g
        drift = max(drift, float(np.linalg.norm(arti.difference(model, q_hold, q))))
    elif t < push_end:
        if not pushed:   # one velocity kick on the first three joints
            v[:3] = [0.6, -0.4, 0.5]
            pushed = True
            speed_after_push = float(np.linalg.norm(v))
        tau = g - args.damping * v
        speed_before_regulation = float(np.linalg.norm(v))
    else:
        e = arti.difference(model, q, q_target)
        tau = g + kp * e - kd * v
        error_end = float(np.linalg.norm(e))
    if step % (steps // 9) == 0:
        print(f"t={t:4.1f} s  {phase:<8} |v| = {np.linalg.norm(v):.4f} rad/s, "
              f"|q - q_target| = {np.linalg.norm(arti.difference(model, q, q_target)):.4f}")
    q, v = step_dynamics(model, plant, q, v, tau, dt)

report = Report()
report.small(drift, 1e-9, "hold: drift of the floating arm under tau = g(q) [rad]")
report.check(speed_before_regulation < 0.05 * speed_after_push, "push: damping brought the arm to rest (|v| below 5% of the kick)")
report.small(error_end, 2e-3, "regulate: distance to the target [rad]")
sys.exit(report.finish())
