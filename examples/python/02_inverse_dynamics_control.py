"""Computed-torque (inverse dynamics) control of a fixed-base arm. Every control step asks RNEA for the
torques that produce the commanded acceleration,
    a_cmd = a_ref + Kp (q_ref - q) + Kd (v_ref - v),      tau = RNEA(q, v, a_cmd),
which cancels gravity, Coriolis and the inertia coupling, so each joint behaves like the same
well-damped second-order system. The plant carries an unmodelled payload; a plain joint PD
controller without a model is run beside it for comparison."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, load_robot, parse_args, step_dynamics

args = parse_args("Inverse-dynamics control of a fixed-base arm.", robots=("panda",), seconds=6.0, dt=1e-3,
                  options=[("payload", float, 1.0, "payload mass [kg] unknown to the controller"),
                           ("kp", float, 400.0, "position gain")])
robot = load_robot(args.robot, False)
display = Display(robot, args)
model, dt, kp = robot.model, args.dt, args.kp
kd = 2.0 * np.sqrt(kp)   # critical damping
nq, nv = model.nq, model.nv
carrier = model.num_bodies - (3 if args.robot == "panda" else 1)   # panda_link7: holds the payload
effort = np.asarray(model.effort_limits)

# Reference: every joint follows a sinusoid around the neutral configuration (all of the panda's
# joints are scalar, so q and v are the same size and q_ref = q0 + offset).
q0 = arti.neutral(model)
omega = 2.0
amplitude = np.where(np.arange(nv) < 7, 0.35, 0.0)
phase = 0.5 * np.arange(nv)
q_ref = lambda t: q0 + amplitude * np.sin(omega * t + phase)
v_ref = lambda t: amplitude * omega * np.cos(omega * t + phase)
a_ref = lambda t: -amplitude * omega ** 2 * np.sin(omega * t + phase)

start = q0.copy()
start[0] += 0.1   # start away from the reference
start[3] -= 0.1
runs = [dict(q=start.copy(), v=np.zeros(nv), squared=0.0, samples=0, ratio=0.0) for _ in range(2)]  # 0: ID, 1: PD
controller, plant, poses_ws = arti.Workspace(model), arti.Workspace(model), arti.Workspace(model)

print(f"{args.robot}: tracking sinusoids (amplitude 0.35 rad, {omega:.1f} rad/s), payload {args.payload:.1f} kg not modelled")
print(f"{'t [s]':>6} {'|e| inverse dyn.':>18} {'|e| plain PD':>18}")
steps = int(args.seconds / dt)
for step in range(steps + 1):
    t = step * dt
    display.show(t, runs[0]["q"])
    errors = [0.0, 0.0]
    for r, run in enumerate(runs):
        # --8<-- [start:control_step]
        e, ed = q_ref(t) - run["q"], v_ref(t) - run["v"]
        if r == 0:
            tau = arti.rnea(model, run["q"], run["v"], a_ref(t) + kp * e + kd * ed, workspace=controller)
        else:
            tau = kp * e + kd * ed
        if t > 1.0:   # (the start-up transient may saturate)
            run["ratio"] = max(run["ratio"], float(np.max(np.abs(tau) / effort)))
        tau = np.clip(tau, -effort, effort)   # actuators saturate at the joint effort limits
        # The payload's weight acts on the carrier link: a force in the world frame, given to the dynamics
        # as a wrench (moment, force) in that body's frame.
        pose = arti.forward_kinematics(model, run["q"], workspace=poses_ws)[carrier]
        load = np.zeros((model.num_bodies, 6))
        load[carrier, 3:] = pose[:3, :3].T @ (model.gravity * args.payload)
        run["q"], run["v"] = step_dynamics(model, plant, run["q"], run["v"], tau, dt, load)
        # --8<-- [end:control_step]
        errors[r] = float(np.linalg.norm(e))
        if t > 1.0:   # after the initial transient
            run["squared"] += errors[r] ** 2
            run["samples"] += 1
    if step % max(1, steps // 6) == 0:
        print(f"{t:6.2f} {errors[0]:18.2e} {errors[1]:18.2e}")

rms_id, rms_pd = (np.sqrt(run["squared"] / run["samples"]) for run in runs)
print(f"RMS tracking error after 1 s: inverse dynamics {rms_id:.2e} rad, plain PD {rms_pd:.2e} rad")
print(f"largest torque / effort limit after 1 s: {runs[0]['ratio']:.2f} (inverse dynamics)")
report = Report()
report.small(rms_id, 2e-2, "inverse-dynamics RMS tracking error [rad]")
report.check(rms_pd > 5.0 * rms_id, "plain PD is at least 5x worse than inverse dynamics")
report.check(runs[0]["ratio"] < 1.0, "the commanded torques stay within the effort limits")
sys.exit(report.finish())
