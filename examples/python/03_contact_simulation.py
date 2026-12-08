"""03. Floating-base quadruped simulation with rigid point contacts (`constrained_step`).

Simulates a floating-base Go2/A1 standing and crouching on four rigid point contacts
(LOCAL_WORLD_ALIGNED) using Articulus's constrained dynamics solver (`DIRECT` or `RECURSIVE`)
with Baumgarte stabilization, under a lateral base push. Add `--viewer` to watch in a browser.
"""
from __future__ import annotations

import sys

import numpy as np

import articulus as arti
import common


def main():
    args = common.parse_args(
        __doc__,
        robots=("go2", "a1"),
        seconds=2.0,
        dt=0.002,
        options=[("solver", str, "direct", "constraint solver: direct or recursive")],
    )
    robot = common.load_robot(args.robot, free_floating_base=True)
    display = common.Display(robot, args)
    model = robot.model
    nv, nj = model.nv, model.nv - 6
    weight = float(arti.total_mass(model) * (-model.gravity[2]))

    q = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        q[common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q[common.coordinate_of(model, f"{leg}_calf")] = -1.50

    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    foot_ids = [model.frame_index(f) for f in feet]
    _, frames = arti.forward_frame_kinematics(model, q)
    q[6] = -float(frames[foot_ids[0]][2, 3])
    _, frames = arti.forward_frame_kinematics(model, q)
    foot_init = [frames[fid][:3, 3].copy() for fid in foot_ids]
    q_stand = q.copy()

    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    solver = (
        arti.ConstraintSolver.RECURSIVE
        if args.solver == "recursive"
        else arti.ConstraintSolver.DIRECT
    )
    settings = arti.ConstraintSettings(solver=solver, Kp=100.0, Kd=20.0)

    v = np.zeros(nv, dtype=np.float64)
    base_body = model.body_index("base" if args.robot == "go2" else "trunk")
    steps = int(round(args.seconds / args.dt))
    max_foot_drift = 0.0
    quiet_fz = []
    min_z = float(q[6])

    print(f"03. Contact simulation (Python, {args.robot}, solver={args.solver}, T={steps}, weight={weight:.1f} N)")
    for step in range(steps):
        t = step * args.dt
        q_ref = q_stand.copy()
        if t > 0.5:
            c = 0.12 * (1.0 - np.cos(2.0 * np.pi * 0.5 * (t - 0.5)))
            for leg in ("FL", "FR", "RL", "RR"):
                q_ref[common.coordinate_of(model, f"{leg}_thigh")] += c
                q_ref[common.coordinate_of(model, f"{leg}_calf")] -= 2.0 * c
        tau = np.zeros(nv, dtype=np.float64)
        tau[6:] = 60.0 * (q_ref[7:] - q[7:]) - 3.0 * v[6:]

        f_ext = None
        if 0.9 <= t <= 1.1:
            f_ext = np.zeros((model.num_bodies, 6), dtype=np.float64)
            f_ext[base_body, 3] = 15.0
            f_ext[base_body, 4] = -10.0

        q, v, lam, _ = arti.constrained_step(
            model, contacts, q, v, tau, args.dt, settings=settings, external_forces=f_ext
        )
        min_z = min(min_z, float(q[6]))

        if step % 5 == 0:
            _, frames = arti.forward_frame_kinematics(model, q)
            for fid, p0 in zip(foot_ids, foot_init):
                max_foot_drift = max(max_foot_drift, float(np.linalg.norm(frames[fid][:3, 3] - p0)))
        if 0.2 <= t <= 0.45:
            quiet_fz.append(float(lam.reshape(-1, 3)[:, 2].sum()))
        display.show(t, q)

    avg_fz = float(np.mean(quiet_fz)) if quiet_fz else 0.0
    weight_rel_err = abs(avg_fz - weight) / weight
    print(f"  max foot drift = {max_foot_drift * 1e3:.4f} mm, quiet sum(lambda_z) = {avg_fz:.2f} N "
          f"(weight {weight:.2f} N), min base z = {min_z:.3f} m")

    report = common.Report()
    report.small(max_foot_drift, 5e-3, "feet stay pinned to ground [m]")
    report.small(weight_rel_err, 0.05, "quiet-standing vertical contact force matches weight")
    report.check(min_z > 0.15, "base remains above ground after lateral push")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
