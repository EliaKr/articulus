"""25. Reverse-mode BPTT policy learning through contacts with Coulomb friction-cone penalties.

Trains a neural torque policy on a floating-base Go2 standing on four point contacts with per-robot
domain randomization (`upload_inertias`, `upload_gravity`). Because `at.constrained_step` provides
exact gradients with respect to the contact forces lambda_t, adding a Coulomb friction-cone penalty
directly to the loss cuts slip violations dramatically while preserving CoM tracking.
On CUDA, the full BPTT forward+backward pass is captured once via `at.cuda_graph`.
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
    import torch.nn.functional as F
    import articulus.torch as at
except ImportError:
    print("PyTorch is not installed; skipping example 25.")
    sys.exit(0)


def standing_go2(model):
    q = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    q[6] = 0.32
    for leg in ("FL", "FR", "RL", "RR"):
        q[common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q[common.coordinate_of(model, f"{leg}_calf")] = -1.50
    return q


def init_policy_weights(nv: int, hidden: int, device, dtype):
    nj = nv - 6
    in_dim = nj + nv + 3
    lim = 1.0 / np.sqrt(in_dim)
    w1 = torch.empty(hidden, in_dim, device=device, dtype=dtype).uniform_(-lim, lim)
    b1 = torch.empty(hidden, device=device, dtype=dtype).uniform_(-lim, lim)
    w2 = torch.zeros(nj, hidden, device=device, dtype=dtype)
    b2 = torch.zeros(nj, device=device, dtype=dtype)
    return [w1, b1, w2, b2]


def policy_forward(w1, b1, w2, b2, q_joints, v, com_err):
    h = torch.tanh(F.linear(torch.cat([q_joints, v, com_err], dim=1), w1, b1))
    return 25.0 * torch.tanh(F.linear(h, w2, b2) / 25.0)


def randomize_workspace(ws, model, B, rng, device, dtype):
    nb = model.num_bodies
    base_mass = np.array([model.inertia(i).mass for i in range(nb)])
    base_com = np.array([model.inertia(i).com for i in range(nb)])
    base_I = np.array([model.inertia(i).inertia_com for i in range(nb)])
    scale = rng.uniform(0.9, 1.1, size=(B, nb))
    mass = torch.tensor(scale * base_mass[None, :], device=device, dtype=dtype)
    com = torch.tensor(np.repeat(base_com[None], B, axis=0), device=device, dtype=dtype)
    inertia = torch.tensor(scale[:, :, None, None] * base_I[None], device=device, dtype=dtype)
    gravity = torch.tensor(
        np.repeat(np.array([[0.0, 0.0, -9.81]]), B, axis=0)
        + rng.uniform(-0.2, 0.2, size=(B, 3)),
        device=device,
        dtype=dtype,
    )
    at.upload_inertias(ws, mass, com, inertia)
    at.upload_gravity(ws, gravity)


def make_bptt_fn(model, contacts, settings, ws, q0, v0, q_stand_t, target_com, dt, mu, w_slip):
    B = q0.shape[0]
    steps = target_com.shape[0]
    device, dtype = q0.device, q0.dtype
    zeros_base = torch.zeros(B, 6, device=device, dtype=dtype)

    def rollout_loss(w1, b1, w2, b2):
        q_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
        v = v0
        com_loss = torch.zeros((), device=device, dtype=dtype)
        slip_loss = torch.zeros((), device=device, dtype=dtype)
        slip_rate = torch.zeros((), device=device, dtype=dtype)

        for t in range(steps):
            com = at.center_of_mass(model, q_cfg, workspace=ws)
            com_err = target_com[t] - com
            _, q_joints = q_cfg.blocks()
            tau_pd = 35.0 * (q_stand_t[:, 7:] - q_joints) - 2.0 * v[:, 6:]
            tau_j = tau_pd + policy_forward(w1, b1, w2, b2, q_joints - q_stand_t[:, 7:], v, com_err)
            tau = torch.cat([zeros_base, tau_j], dim=1)
            q_cfg, v, lam = at.constrained_step(
                model, contacts, q_cfg, v, tau, dt, settings=settings, workspace=ws
            )
            com_next = at.center_of_mass(model, q_cfg, workspace=ws)
            com_loss = com_loss + (com_next - target_com[t]).pow(2).mean()
            lam3 = lam.view(B, -1, 3)
            tang = torch.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
            norm = lam3[..., 2].clamp(min=0.0)
            excess = torch.relu(tang - mu * norm)
            slip_loss = slip_loss + excess.pow(2).mean()
            slip_rate = slip_rate + (tang > mu * norm).to(dtype).mean() / steps

        total = com_loss / steps + w_slip * (slip_loss / steps)
        return total, torch.sqrt(com_loss / steps), slip_rate

    def bptt_step(w1, b1, w2, b2):
        w1 = w1.detach().requires_grad_(True)
        b1 = b1.detach().requires_grad_(True)
        w2 = w2.detach().requires_grad_(True)
        b2 = b2.detach().requires_grad_(True)
        total, com_rmse, slip_rate = rollout_loss(w1, b1, w2, b2)
        gw1, gb1, gw2, gb2 = torch.autograd.grad(total, (w1, b1, w2, b2))
        return total.detach(), com_rmse.detach(), slip_rate.detach(), gw1, gb1, gw2, gb2

    return rollout_loss, bptt_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--mu", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-cuda-graph", action="store_true", help="disable at.cuda_graph on CUDA")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
    use_graph = use_cuda and not args.no_cuda_graph
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    ws = at.make_workspace(model, args.batch, device=device)
    randomize_workspace(ws, model, args.batch, rng, device, dtype)

    q_stand = standing_go2(model)
    q0 = torch.tensor(np.repeat(q_stand[None], args.batch, axis=0), device=device, dtype=dtype)
    v0 = torch.zeros(args.batch, model.nv, device=device, dtype=dtype)
    q0_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
    com0 = at.center_of_mass(model, q0_cfg, workspace=ws).detach()
    t_grid = torch.linspace(0.0, 1.0, args.steps, device=device, dtype=dtype)
    target_com = com0.unsqueeze(0).repeat(args.steps, 1, 1)
    target_com[:, :, 1] += 0.06 * torch.sin(np.pi * t_grid)[:, None]
    target_com[:, :, 2] -= 0.03 * torch.sin(np.pi * t_grid)[:, None]

    mode = "cuda + cuda_graph" if use_graph else str(device)
    print(f"25. VJP contact policy + friction cone ({mode}, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Verify BPTT gradient (including dL/dlambda!) via directional finite difference
    fd_loss_fn, fd_bptt_fn = make_bptt_fn(
        model, contacts, settings, ws, q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2
    )
    fd_weights = [w.uniform_(-0.1, 0.1) for w in init_policy_weights(model.nv, 32, device, dtype)]
    _, _, _, *grads = fd_bptt_fn(*fd_weights)
    dirs = [torch.randn_like(p) for p in fd_weights]
    dir_norm = torch.sqrt(sum((d * d).sum() for d in dirs))
    dirs = [d / dir_norm for d in dirs]
    analytic = float(sum((g * d).sum() for g, d in zip(grads, dirs)).item())
    eps = 1e-7
    with torch.no_grad():
        lp, _, _ = fd_loss_fn(*[p + eps * d for p, d in zip(fd_weights, dirs)])
        lm, _, _ = fd_loss_fn(*[p - eps * d for p, d in zip(fd_weights, dirs)])
    fd = float((lp - lm).item()) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT gradient w/ contact-force penalty matches FD (rel err = {rel_err:.2e})")

    # 2. Capture CUDA graph (when on CUDA) and train policy with Adam
    torch.manual_seed(args.seed)
    weights = [p.requires_grad_(True) for p in init_policy_weights(model.nv, 32, device, dtype)]
    opt = torch.optim.Adam(weights, lr=3e-2)
    loss_fn, bptt_fn = make_bptt_fn(
        model, contacts, settings, ws, q0, v0, q0, target_com, args.dt, args.mu, 1e-3
    )
    bptt_run = at.cuda_graph(bptt_fn, *weights) if use_graph else bptt_fn

    with torch.no_grad():
        init_loss_t, init_com_t, init_slip_t = loss_fn(*weights)
    init_loss = float(init_loss_t.item())
    print(
        f"epoch  0: loss = {init_loss:.5f}, com_rmse = {float(init_com_t.item()) * 100:.2f} cm, "
        f"slip = {float(init_slip_t.item()) * 100:.1f}%"
    )

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    final_loss = init_loss
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        loss_t, com_t, slip_t, *grads = bptt_run(*weights)
        for p, g in zip(weights, grads):
            p.grad = g
        opt.step()
        final_loss = float(loss_t.item())
        if ep in (1, args.epochs // 2, args.epochs):
            print(
                f"epoch {ep:2d}: loss = {final_loss:.5f}, com_rmse = {float(com_t.item()) * 100:.2f} cm, "
                f"slip = {float(slip_t.item()) * 100:.1f}%"
            )
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    report.check(
        final_loss < 0.7 * init_loss,
        f"BPTT reduced loss {init_loss:.5f} -> {final_loss:.5f} in {elapsed:.2f}s",
    )

    sys.exit(report.finish())


if __name__ == "__main__":
    main()
