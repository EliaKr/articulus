"""03. Batched floating-base contact simulation with PyTorch (`at.constrained_step`).

Simulates a batch of floating-base Go2 quadrupeds standing and crouching on four rigid point
contacts under a smooth lateral torso push using `at.constrained_step` on CPU or CUDA.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import articulus as arti
import common

try:
    import torch
    import articulus.torch as at
except ImportError:
    print("PyTorch is not installed; skipping example 03.")
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--solver", choices=("direct", "recursive"), default="direct")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64

    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    nv = model.nv
    weight = float(arti.total_mass(model) * (-model.gravity[2]))

    q_stand = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        q_stand[common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q_stand[common.coordinate_of(model, f"{leg}_calf")] = -1.50
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    foot_ids = [model.frame_index(f) for f in feet]
    _, frames0 = arti.forward_frame_kinematics(model, q_stand)
    q_stand[6] = -float(frames0[foot_ids[0]][2, 3])
    z0 = np.zeros(nv, dtype=np.float64)
    g0 = np.asarray(arti.rnea(model, q_stand, z0, z0), dtype=np.float64)
    Jc = np.vstack([
        np.asarray(arti.frame_jacobian(model, q_stand, fid, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED))[3:6, :]
        for fid in foot_ids
    ])
    lam0, *_ = np.linalg.lstsq(Jc[:, :6].T, g0[:6], rcond=None)
    tau_eq_t = torch.tensor((g0[6:] - Jc[:, 6:].T @ lam0)[None, :], device=device, dtype=dtype)

    # --8<-- [start:setup]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    solver = arti.ConstraintSolver.RECURSIVE if args.solver == "recursive" else arti.ConstraintSolver.DIRECT
    settings = arti.ConstraintSettings(solver=solver, Kp=100.0, Kd=20.0)
    ws = at.make_workspace(model, args.batch, device=device)
    # --8<-- [end:setup]

    q0 = torch.tensor(np.repeat(q_stand[None], args.batch, axis=0), device=device, dtype=dtype)
    q_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
    v = torch.zeros(args.batch, nv, device=device, dtype=dtype)
    zeros_base = torch.zeros(args.batch, 6, device=device, dtype=dtype)
    base_body = model.body_index("base")
    f_push = torch.zeros(args.batch, model.num_bodies, 6, device=device, dtype=dtype)
    f_push[:, base_body, 3] = 28.0
    f_push[:, base_body, 4] = -18.0

    thigh_idx = [common.coordinate_of(model, f"{leg}_thigh") - 7 for leg in ("FL", "FR", "RL", "RR")]
    calf_idx = [common.coordinate_of(model, f"{leg}_calf") - 7 for leg in ("FL", "FR", "RL", "RR")]

    with torch.no_grad():
        foot_init = [at.frame_pose(model, q_cfg, fid, workspace=ws).value[:, 4:7].clone() for fid in foot_ids]

    steps = int(round(args.seconds / args.dt))
    max_drift = 0.0
    quiet_fz = []
    min_z = float(q_stand[6])

    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(steps):
            t = step * args.dt
            q_ref_j = q0[:, 7:].clone()
            if t > 0.5:
                c = 0.08 * (1.0 - np.cos(2.0 * np.pi * 0.4 * (t - 0.5)))
                q_ref_j[:, thigh_idx] += c
                q_ref_j[:, calf_idx] -= 2.0 * c
            # --8<-- [start:step]
            base_pose, q_j = q_cfg.blocks()
            tau_j = tau_eq_t + 24.0 * (q_ref_j - q_j) - 2.2 * v[:, 6:]
            tau = torch.cat([zeros_base, tau_j], dim=1)
            f_ext = f_push * float(np.sin(np.pi * (t - 0.9) / 0.3)) if (0.9 <= t <= 1.2) else None
            q_cfg, v, lam = at.constrained_step(
                model, contacts, q_cfg, v, tau, args.dt, settings=settings, external_forces=f_ext, workspace=ws
            )
            # --8<-- [end:step]
            min_z = min(min_z, float(q_cfg.blocks()[0].value[:, 6].min().item()))
            if step % 5 == 0:
                for fid, p0 in zip(foot_ids, foot_init):
                    p = at.frame_pose(model, q_cfg, fid, workspace=ws).value[:, 4:7]
                    max_drift = max(max_drift, float((p - p0).norm(dim=1).max().item()))
            if 0.2 <= t <= 0.45:
                quiet_fz.append(float(lam.view(args.batch, 4, 3)[..., 2].sum(dim=1).mean().item()))
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    avg_fz = float(np.mean(quiet_fz)) if quiet_fz else 0.0
    weight_rel_err = abs(avg_fz - weight) / weight
    print(f"03. Contact simulation (PyTorch {device}, B={args.batch}, solver={args.solver}, T={steps}, {elapsed_ms:.1f} ms)")
    print(f"  max foot drift = {max_drift * 1e3:.4f} mm, quiet sum(lambda_z) = {avg_fz:.2f} N "
          f"(weight {weight:.2f} N), min base z = {min_z:.3f} m")

    report = common.Report()
    report.small(max_drift, 5e-3, "feet stay pinned to ground [m]")
    report.small(weight_rel_err, 0.05, "quiet-standing vertical contact force matches weight")
    report.check(min_z > 0.15, "base remains above ground after lateral push")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
