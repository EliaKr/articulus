"""05. Direct shooting trajectory optimization with PyTorch (`at.step` + `at.frame_pose`).

Optimizes a T-step torque sequence on a fixed-base Panda arm to reach a target end-effector
position with near-zero terminal velocity, using Articulus's matrix-free `at.step` VJP through
ordinary `loss.backward()` on CPU or CUDA.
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
    print("PyTorch is not installed; skipping example 05.")
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64

    robot = common.load_robot("panda", free_floating_base=False)
    model = robot.model
    nv = model.nv
    ee = model.frame_index("panda_ee")
    ws = at.make_workspace(model, args.batch, device=device)

    q_init = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    q_init[1], q_init[3], q_init[5] = -0.3, -1.8, 1.5
    q0 = torch.tensor(np.repeat(q_init[None], args.batch, axis=0), device=device, dtype=dtype)
    v0 = torch.zeros(args.batch, nv, device=device, dtype=dtype)

    with torch.no_grad():
        p0 = at.frame_pose(model, q0, ee, workspace=ws).value[:, 4:7]
        p_target = p0 + torch.tensor([[0.10, 0.12, -0.05]], device=device, dtype=dtype)
        g0 = at.rnea(model, q0, v0, v0, workspace=ws)

    U = g0.unsqueeze(0).repeat(args.steps, 1, 1).clone().requires_grad_(True)
    w_u, w_v, w_p = 1e-4, 0.2, 200.0

    def rollout_cost(U_in):
        q, v = q0, v0
        for t in range(args.steps):
            q, v = at.step(model, q, v, U_in[t], args.dt, workspace=ws)
        _, p_ee = at.frame_placement(model, q, ee, workspace=ws)
        pos_err = p_ee - p_target
        u_cost = 0.5 * w_u * (U_in * U_in).sum() / args.batch
        p_cost = 0.5 * w_p * (pos_err * pos_err).sum() / args.batch
        v_cost = 0.5 * w_v * (v * v).sum() / args.batch
        return u_cost + p_cost + v_cost, pos_err.norm(dim=1).mean(), v.norm(dim=1).mean()

    print(f"05. Trajectory optimization (PyTorch {device}, panda, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Verify gradient against finite differences
    c0, ee0, v0_n = rollout_cost(U)
    c0.backward()
    g_ana = U.grad.clone()
    eps = 1e-6
    with torch.no_grad():
        Up = U.detach().clone()
        Up[0, 0, 1] += eps
        Um = U.detach().clone()
        Um[0, 0, 1] -= eps
        fd = float((rollout_cost(Up)[0] - rollout_cost(Um)[0]).item()) / (2.0 * eps)
    rel_err = abs(float(g_ana[0, 0, 1].item()) - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT shooting gradient matches FD (rel err = {rel_err:.2e})")

    # 2. Optimize with Adam
    opt = torch.optim.Adam([U], lr=1.5)
    init_cost = float(c0.item())
    print(f"iter  0: cost = {init_cost:.5f}, ee_err = {float(ee0.item()) * 100:.2f} cm, ||v_T|| = {float(v0_n.item()):.3f}")
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in range(1, args.iters + 1):
        opt.zero_grad()
        cost, ee_err, v_norm = rollout_cost(U)
        cost.backward()
        opt.step()
        if it in (args.iters // 2, args.iters):
            print(f"iter {it:2d}: cost = {float(cost.item()):.5f}, ee_err = {float(ee_err.item()) * 100:.2f} cm, ||v_T|| = {float(v_norm.item()):.3f}")
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    report.small(float(ee_err.item()), 1e-2, "terminal end-effector position error [m]")
    report.check(float(cost.item()) < 0.25 * init_cost,
                 f"reduced trajectory cost {init_cost:.5f} -> {float(cost.item()):.5f} in {elapsed_ms:.1f} ms")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
