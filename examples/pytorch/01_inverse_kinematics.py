"""01. Batched SE(3) inverse kinematics with PyTorch (`articulus.torch`).

Solves a batch of SE(3) end-effector reaching targets on Panda in parallel on CPU or CUDA using
`at.frame_pose`, `at.frame_jacobian`, and `at.log6` with damped Gauss-Newton updates.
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
    print("PyTorch is not installed; skipping example 01.")
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64
    rng = np.random.default_rng(args.seed)

    robot = common.load_robot("panda", free_floating_base=False)
    model = robot.model
    nv = model.nv
    ee = model.frame_index("panda_ee")
    q_low = torch.tensor(model.lower_q_limits, device=device, dtype=dtype)
    q_high = torch.tensor(model.upper_q_limits, device=device, dtype=dtype)

    # Generate reachable SE(3) targets via interpolate(neutral, random, 0.7), starting from neutral (matches C++/Python)
    q_neutral = np.asarray(arti.neutral(model), dtype=np.float64)
    q_star = np.stack([
        np.asarray(arti.interpolate(model, q_neutral, arti.random_configuration(model, seed=args.seed * 1000 + i), 0.7), dtype=np.float64)
        for i in range(args.batch)
    ])
    q_star_t = torch.tensor(q_star, device=device, dtype=dtype)
    q_init = np.stack([
        np.asarray(arti.interpolate(model, q_neutral, q_star[i], 0.5), dtype=np.float64)
        for i in range(args.batch)
    ])
    q = torch.tensor(q_init, device=device, dtype=dtype).clamp(q_low, q_high)

    ws = at.make_workspace(model, args.batch, device=device)
    with torch.no_grad():
        target_pose = at.frame_pose(model, q_star_t, ee, workspace=ws)

    t0 = time.perf_counter()
    # --8<-- [start:ik_step]
    eye6 = torch.eye(6, device=device, dtype=dtype).unsqueeze(0)
    iters_used = args.iters
    with torch.no_grad():
        for it in range(1, args.iters + 1):
            pose = at.frame_pose(model, q, ee, workspace=ws)
            err = at.log6(target_pose, pose)  # (B, 6): body-frame twist from pose to target
            if float(err.norm(dim=1).max().item()) < 1e-9:
                iters_used = it - 1
                break
            J = at.frame_jacobian(model, q, ee, reference=arti.ReferenceFrame.LOCAL, workspace=ws)
            # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 err  (lambda = 1e-3 -> lambda^2 = 1e-6)
            A = torch.bmm(J, J.transpose(1, 2)) + 1e-6 * eye6
            dq = torch.bmm(J.transpose(1, 2), torch.linalg.solve(A, err.unsqueeze(-1))).squeeze(-1)
            step_max = dq.abs().amax(dim=1, keepdim=True)
            dq = torch.where(step_max > 0.5, dq * (0.5 / step_max.clamp_min(1e-12)), dq)
            q = (q + dq).clamp(q_low, q_high)
        final_err = at.log6(target_pose, at.frame_pose(model, q, ee, workspace=ws))
    # --8<-- [end:ik_step]
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    max_rot = float(final_err[:, :3].norm(dim=1).max().item())
    max_pos = float(final_err[:, 3:].norm(dim=1).max().item())
    print(f"01. Batched SE(3) IK (PyTorch {device}, B={args.batch}, {args.iters} iters, {elapsed_ms:.2f} ms)")
    print(f"  max position error = {max_pos:.3e} m, max rotation error = {max_rot:.3e} rad")

    report = common.Report()
    report.small(max_pos, 1e-3, "max end-effector position error [m]")
    report.small(max_rot, 1e-3, "max end-effector rotation error [rad]")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
