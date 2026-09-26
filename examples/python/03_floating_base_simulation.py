"""Simulating a floating-base robot (a quadruped) with forward dynamics. The free base has 6 unactuated
degrees of freedom, so something must hold the robot up. Two ways, chosen with --support:

  gantry  an external wrench on the base body (a virtual crane: gravity support at the center of mass
          plus a soft spring-damper to a hover pose) while the legs swing freely under joint PD control;
  ground  spring-damper contacts at the four feet on the plane z = 0 (applied through the foot
          Jacobians as generalized forces) while the legs crouch and stand under joint PD control.

Either way the joints are driven by PD + gravity feed-forward, and ABA integrates the whole system."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, coordinate_of, load_robot, parse_args, rotation_log, step_dynamics

args = parse_args("Floating-base simulation with ABA.", robots=("go2", "a1"), seconds=6.0, dt=1e-3,
                  options=[("support", str, "gantry", "gantry (external wrench) or ground (penalty contacts)")])
if args.support not in ("gantry", "ground"):
    sys.exit("--support must be gantry or ground")
ground = args.support == "ground"
robot = load_robot(args.robot, True)
display = Display(robot, args)
model, dt = robot.model, args.dt
nv = model.nv
base = 1   # the free-floating base: the first body after the universe ("base" on go2, "trunk" on a1)
weight = arti.total_mass(model) * -model.gravity[2]
legs = ["FL", "FR", "RL", "RR"]
LWA = arti.ReferenceFrame.LOCAL_WORLD_ALIGNED

# A standing pose (hips straight, thighs and calves flexed like a dog's); the feet are put on the ground
# (z = 0) for the ground mode, or the robot is lifted to hover for the gantry.
q_stand = arti.neutral(model)
for leg in legs:
    q_stand[coordinate_of(model, leg + "_hip")] = 0.0
    q_stand[coordinate_of(model, leg + "_thigh")] = 0.8
    q_stand[coordinate_of(model, leg + "_calf")] = -1.6
feet = [model.frame_index(leg + "_foot") for leg in legs]
stand_height = -arti.forward_frame_kinematics(model, q_stand)[1][feet[0]][2, 3]
q_stand[6] = stand_height if ground else 0.6
hold = q_stand[4:7].copy()
thighs = [coordinate_of(model, leg + "_thigh") for leg in legs]
calves = [coordinate_of(model, leg + "_calf") for leg in legs]


def reference(t):
    """Gantry: the legs swing (diagonal pairs in opposition). Ground: all legs flex together, bobbing the body."""
    q_ref = q_stand.copy()
    for i in range(4):
        if ground:
            crouch = 0.5 * (1 - np.cos(2 * np.pi * 0.5 * t))
            q_ref[thighs[i]] += 0.2 * crouch
            q_ref[calves[i]] -= 0.4 * crouch
        else:
            swing = np.sin(2 * np.pi * t + (0.0 if i in (0, 3) else np.pi))
            q_ref[thighs[i]] += 0.3 * swing
            q_ref[calves[i]] -= 0.6 * max(0.0, swing)   # flex the knee while the leg moves forward
    return q_ref


workspace, scratch = arti.Workspace(model), arti.Workspace(model)
tau_gravity = arti.rnea(model, q_stand, np.zeros(nv), np.zeros(nv), workspace=scratch)

kp, kd = 200.0, 5.0                                     # leg joint PD
contact_k, contact_d, contact_friction = 8000.0, 500.0, 0.8
contact_stiction, contact_sticking_damping = 8000.0, 80.0
# Friction is a spring anchored where each foot last stuck to the ground (bristle model): it holds the foot
# still, and when the spring force exceeds the friction cone the anchor slides with the foot.
anchor = np.zeros((4, 2))
touching = [False] * 4
airborne = [0] * 4      # a foot must stay off the ground for 20 ms to lose its anchor

q, v = q_stand.copy(), np.zeros(nv)
mean_force = mean_samples = 0.0
min_height, min_upright, max_drift = 1e9, 1.0, 0.0
print(f"{args.robot}, support: {args.support}, {weight / -model.gravity[2]:.1f} kg (weight {weight:.1f} N)")
print(f"{'t [s]':>6} {'base position [m]':>22} {'upright':>10} {'contact fz [N]':>14}")
steps = int(args.seconds / dt)
for step in range(steps + 1):
    t = step * dt
    display.show(t, q)
    bodies, frames = arti.forward_frame_kinematics(model, q, workspace=workspace)
    R, p_base = bodies[base][:3, :3], bodies[base][:3, 3]
    q_error = arti.difference(model, q, reference(t))
    tau = np.zeros(nv)
    tau[6:] = kp * q_error[6:] - kd * v[6:] + tau_gravity[6:]   # legs: PD + gravity feed-forward; base unactuated
    external = np.zeros((model.num_bodies, 6))

    contact_fz = 0.0
    if not ground:
        # Support force at the center of mass + spring-damper of the base to the hover pose, expressed as
        # one wrench on the base body (moment, force in the body frame).
        com = arti.center_of_mass(model, q, workspace=workspace)
        force = np.array([0, 0, weight]) + (hold - p_base) * 1000.0 - (R @ v[3:6]) * 100.0
        tilt = rotation_log(R.T)                          # body -> upright, in the body frame
        external[base, :3] = R.T @ np.cross(com - p_base, force) + tilt * 40.0 - v[:3] * 4.0
        external[base, 3:] = R.T @ force
    else:
        # Ground contacts: normal spring-damper (never pulling), stiction spring + Coulomb cone.
        for i in range(4):
            p = frames[feet[i]][:3, 3]
            J = arti.frame_jacobian(model, feet[i], LWA, workspace=workspace)
            velocity = J[3:] @ v
            if p[2] >= 0:
                airborne[i] += 1
                touching[i] = touching[i] and airborne[i] < 20
                continue
            airborne[i] = 0
            if not touching[i]:
                touching[i] = True
                anchor[i] = p[:2]
            normal = max(0.0, contact_k * -p[2] - contact_d * velocity[2])
            tangential = -contact_stiction * (p[:2] - anchor[i]) - contact_sticking_damping * velocity[:2]
            limit, magnitude = contact_friction * normal, np.hypot(*tangential)
            if magnitude > limit and magnitude > 0:     # slipping: clamp and drag the anchor along
                tangential *= limit / magnitude
                anchor[i] = p[:2] + tangential / contact_stiction
            tau += J[3:].T @ np.array([tangential[0], tangential[1], normal])
            contact_fz += normal

    upright = R[2, 2]
    if step % max(1, steps // 6) == 0:
        print(f"{t:6.2f}  ({p_base[0]:6.3f} {p_base[1]:6.3f} {p_base[2]:6.3f}) {upright:10.3f} {contact_fz:14.1f}")
    min_height, min_upright = min(min_height, p_base[2]), min(min_upright, upright)
    max_drift = max(max_drift, float(np.linalg.norm(p_base - hold)))
    if t >= args.seconds - 2.0:                          # one full crouch period
        mean_force += contact_fz
        mean_samples += 1
    q, v = step_dynamics(model, workspace, q, v, tau, dt, external)

report = Report()
report.check(bool(np.all(np.isfinite(q))), "the state stayed finite")
report.check(min_upright > 0.9, "the robot stayed upright (body z axis within 25 degrees of vertical)")
if not ground:
    report.small(max_drift, 0.08, "base stayed within reach of the hover point [m]")
else:
    report.check(min_height > 0.12, "the body never collapsed onto the ground")
    report.small((mean_force / mean_samples - weight) / weight, 0.1, "mean contact force = weight over the last 2 s (relative)")
sys.exit(report.finish())
