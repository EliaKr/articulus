"""Looking at a robot: animate every joint with a smooth velocity profile and show it in the browser (--viewer).
Use it to check that a URDF loads as intended: the kinematic tree, joint axes and limits, and (with --collision)
the collision geometry instead of the visual meshes. Headless it runs the same animation and checks that the
configuration stays valid and inside the joint limits.

The animation integrates velocities with `integrate` instead of writing sines into q: several joint types (SO(3),
SE(3), ...) store q in a form that is not a plain angle (a unit quaternion), and `integrate` keeps such a
configuration on its manifold. `integrate` does not clamp, so the joint limits are applied here."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, load_robot, parse_args

args = parse_args("Animate a robot's joints.", robots=("go2", "a1", "g1", "panda", "talos"), seconds=10.0,
                  options=[("floating", "flag", False, "add a free-floating base")])
robot = load_robot(args.robot, args.floating)
display = Display(robot, args)
model = robot.model
nq, nv = model.nq, model.nv
print(f"{args.robot}: {model.num_bodies} bodies, {model.num_frames} frames, nq={nq}, nv={nv}")

q = arti.neutral(model)
dt = 1.0 / 60.0
lower, upper = model.lower_q_limits, model.upper_q_limits
worst_violation = 0.0
steps = int(args.seconds / dt)
for step in range(steps + 1):
    t = step * dt
    v = 0.5 * np.cos(t * 0.6 + 0.7 * np.arange(nv))
    q = arti.integrate(model, q, v, dt)
    clamped = np.clip(q, lower, upper)   # pin the coordinates that have finite limits back inside them
    worst_violation = max(worst_violation, float(np.abs(q - clamped).max()))
    q = clamped
    display.show(t, q)

report = Report()
report.check(bool(arti.is_configuration_valid(model, q, tolerance=1e-9)), "the animated configuration is valid")
report.check(bool(np.all(np.isfinite(q))), "the state stayed finite")
print(f"largest limit correction in one step: {worst_violation:.3g}")
sys.exit(report.finish())
