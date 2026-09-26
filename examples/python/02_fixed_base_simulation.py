"""Simulating a fixed-base robot: forward dynamics with the articulated-body algorithm (ABA) and
semi-implicit Euler integration. The arm is released from a raised pose and swings under gravity with
viscous joint damping; the mechanical energy balance (kinetic + potential + dissipated) is checked."""
import sys

import numpy as np

import articulus as arti
from common import Display, Report, load_robot, parse_args, step_dynamics

args = parse_args("Fixed-base simulation with ABA.", robots=("panda",), seconds=6.0, dt=1e-3,
                  options=[("damping", float, 0.3, "viscous damping on every joint [N m s / rad]")])
robot = load_robot(args.robot, False)
display = Display(robot, args)
model, dt, damping = robot.model, args.dt, args.damping
nv = model.nv

# Start from the neutral configuration, with the first joints raised so the arm swings.
q = arti.neutral(model)
q[0] += 0.8
q[1] += 0.6
q[3] += 0.4
v = np.zeros(nv)

workspace, energy_workspace = arti.Workspace(model), arti.Workspace(model)
mass = arti.total_mass(model)


def energy(q, v):
    kinetic = 0.5 * v @ arti.crba(model, q, workspace=energy_workspace) @ v
    com = arti.center_of_mass(model, q, workspace=energy_workspace)
    return kinetic - mass * model.gravity @ com   # + potential energy m g h


initial_energy = energy(q, v)
dissipated = 0.0
peak_speed = 0.0
print(f"{args.robot} ({nv} DoF, {mass:.2f} kg), dt={dt:g} s, damping {damping:g}")
print(f"{'t [s]':>6} {'energy [J]':>12} {'|v|max [rad/s]':>12}")
steps = int(args.seconds / dt)
for step in range(steps + 1):
    t = step * dt
    display.show(t, q)
    if step % max(1, steps // 6) == 0:
        print(f"{t:6.2f} {energy(q, v):12.4f} {v.max():12.3f}")
    tau = -damping * v
    dissipated += damping * float(v @ v) * dt
    peak_speed = max(peak_speed, float(np.abs(v).max()))
    q, v = step_dynamics(model, workspace, q, v, tau, dt)

report = Report()
final_energy = energy(q, v)
print(f"energy: initial {initial_energy:.4f} J, final {final_energy:.4f} J, dissipated by damping {dissipated:.4f} J")
report.small((final_energy + dissipated - initial_energy) / max(1.0, abs(initial_energy)), 2e-2,
             "energy balance  E(T) + dissipated - E(0)  (relative)")
report.check(peak_speed > 0.1, "the arm actually moved")
report.check(bool(np.all(np.isfinite(q))), "the state stayed finite (joint limits are not enforced by the dynamics)")
sys.exit(report.finish())
