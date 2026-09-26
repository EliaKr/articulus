"""Whole-body inverse-dynamics control of a floating-base robot whose six base degrees of freedom are
actuated (a free-flyer, like a hovering platform or a robot whose base is driven by a virtual
actuator). One RNEA call over all nv coordinates gives the torques for the legs and the six base
"torques" (a wrench on the base) that realize the commanded accelerations:
    a_cmd = a_ref + Kp e + Kd (v_ref - v),   e = difference(q, q_ref)  (a tangent vector),   tau = RNEA(q, v, a_cmd).
The base follows a 6D trajectory (a circle with a sway in roll and yaw) while the legs swing; a
sideways push, unknown to the controller, hits the base for one second."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, coordinate_of, load_robot, parse_args, quaternion_from_rpy, step_dynamics

args = parse_args("Whole-body inverse-dynamics control with an actuated floating base.", robots=("go2", "a1"), seconds=6.0, dt=1e-3,
                  options=[("kp", float, 900.0, "position gain"),
                           ("push", float, 30.0, "sideways push on the base during t in [2, 3) [N]")])
robot = load_robot(args.robot, True)
display = Display(robot, args)
model, dt, kp = robot.model, args.dt, args.kp
kd = 2.0 * np.sqrt(kp)
nv = model.nv
base = 1   # the free-floating base: the first body after the universe ("base" on go2, "trunk" on a1)
legs = ["FL", "FR", "RL", "RR"]

# Reference configuration at time t: a standing leg pose that swings, and a moving base.
q_stand = arti.neutral(model)
for leg in legs:
    q_stand[coordinate_of(model, leg + "_hip")] = 0.0
    q_stand[coordinate_of(model, leg + "_thigh")] = 0.8
    q_stand[coordinate_of(model, leg + "_calf")] = -1.6
thighs = [coordinate_of(model, leg + "_thigh") for leg in legs]
calves = [coordinate_of(model, leg + "_calf") for leg in legs]


def q_ref(t):
    q = q_stand.copy()
    # A smooth (twice differentiable) ramp from 0 to 1 over the first second: the reference must be
    # smooth enough for its acceleration to exist.
    u = min(max(t, 0.0), 1.0)
    ramp = u ** 3 * (10 - 15 * u + 6 * u * u)
    angle = 2 * np.pi * 0.5 * t
    q[4] = 0.15 * ramp * np.cos(angle)   # position: a circle at height 0.5 m
    q[5] = 0.15 * ramp * np.sin(angle)
    q[6] = 0.5 + 0.05 * ramp * np.sin(2 * angle)
    q[:4] = quaternion_from_rpy(0.12 * ramp * np.sin(2 * np.pi * 0.7 * t), 0.0, 0.4 * ramp * np.sin(2 * np.pi * 0.3 * t))
    for i in range(4):
        phase = 2 * np.pi * t + (0.0 if i in (0, 3) else np.pi)   # diagonal pairs in opposition
        q[thighs[i]] += 0.3 * ramp * np.sin(phase)
        q[calves[i]] -= 0.3 * ramp * (1 - np.cos(phase))
    return q


# Reference velocity and acceleration by central differences on the manifold: `difference` returns the
# tangent vector (in the same layout as v) between two configurations.
h = 1e-5
v_ref = lambda t: arti.difference(model, q_ref(t - h), q_ref(t + h)) / (2 * h)
a_ref = lambda t: (v_ref(t + h) - v_ref(t - h)) / (2 * h)

q = q_ref(0.0)
q[:4] = quaternion_from_rpy(0.1, -0.1, 0.2)   # start below the reference and tilted, so there is something to correct
q[6] -= 0.15
v = np.zeros(nv)
controller, plant = arti.Workspace(model), arti.Workspace(model)

sums = dict(position=0.0, orientation=0.0, legs=0.0)
samples = 0
worst_during_push = 0.0
print(f"{args.robot}: base actuated through the first 6 coordinates, ID control over nv={nv}, push {args.push:.0f} N")
print(f"{'t [s]':>6} {'|base pos err|':>14} {'|base rot err|':>14} {'base force [N]':>16}")
steps = int(args.seconds / dt)
for step in range(steps + 1):
    t = step * dt
    display.show(t, q)
    e = arti.difference(model, q, q_ref(t))    # [rotation error; position error; legs], in the base frame
    a_cmd = a_ref(t) + kp * e + kd * (v_ref(t) - v)
    tau = arti.rnea(model, q, v, a_cmd, workspace=controller)
    # tau[:6] is the wrench the base actuator must deliver; tau[6:] are the leg joint torques.

    # Plant: the same dynamics plus the push (unknown to the controller).
    external = np.zeros((model.num_bodies, 6))
    if 2.0 <= t < 3.0:
        R = arti.forward_kinematics(model, q, workspace=plant)[base][:3, :3]
        external[base, 3:] = R.T @ np.array([0.0, args.push, 0.0])
    position_error, orientation_error = np.linalg.norm(e[3:6]), np.linalg.norm(e[:3])
    q, v = step_dynamics(model, plant, q, v, tau, dt, external)

    if t > 1.0:
        sums["position"] += position_error ** 2
        sums["orientation"] += orientation_error ** 2
        sums["legs"] += np.linalg.norm(e[6:]) ** 2
        samples += 1
    if 2.0 <= t < 3.5:
        worst_during_push = max(worst_during_push, position_error)
    if step % max(1, steps // 6) == 0:
        print(f"{t:6.2f} {position_error:14.2e} {orientation_error:14.2e} {np.linalg.norm(tau[3:6]):16.1f}")

rms = {key: np.sqrt(value / samples) for key, value in sums.items()}
e_end = arti.difference(model, q, q_ref((steps + 1) * dt))   # the state after the last step
print(f"RMS error after 1 s: base position {rms['position']:.2e} m, base orientation {rms['orientation']:.2e} rad, legs {rms['legs']:.2e} rad")
print(f"largest position error during the push: {worst_during_push:.2e} m")
report = Report()
report.small(rms["position"], 2e-2, "base position RMS error [m] (includes the push)")
report.small(rms["orientation"], 2e-2, "base orientation RMS error [rad]")
report.small(rms["legs"], 2e-2, "leg joints RMS error [rad]")
report.small(np.linalg.norm(e_end), 5e-3, "final tracking error, all coordinates")
sys.exit(report.finish())
