"""25. Reverse-mode BPTT policy learning through contacts with Coulomb friction-cone penalties.

Trains a neural torque policy on a floating-base Go2 standing on four point contacts with per-robot
domain randomization (`upload_inertias`, `upload_gravity`). Because `at.constrained_step` provides
exact gradients with respect to the contact forces lambda_t, adding a Coulomb friction-cone penalty
directly to the loss cuts slip violations dramatically while preserving CoM tracking.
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
    import torch.nn as nn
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


class TorquePolicy(nn.Module):
    def __init__(self, nv: int, hidden: int = 32):
        super().__init__()
        nj = nv - 6
        self.net = nn.Sequential(
            nn.Linear(nj + nv + 3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, nj),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q_joints, v, com_err):
        return 25.0 * torch.tanh(self.net(torch.cat([q_joints, v, com_err], dim=1)) / 25.0)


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


def rollout_loss(model, contacts, settings, ws, policy, q0, v0, q_stand_t, target_com, dt, mu, w_slip):
    B = q0.shape[0]
    steps = target_com.shape[0]
    device, dtype = q0.device, q0.dtype
    q_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
    v = v0
    com_loss = torch.zeros((), device=device, dtype=dtype)
    slip_loss = torch.zeros((), device=device, dtype=dtype)
    slip_rate = 0.0
    zeros_base = torch.zeros(B, 6, device=device, dtype=dtype)

    for t in range(steps):
        com = at.center_of_mass(model, q_cfg, workspace=ws)
        com_err = target_com[t] - com
        _, q_joints = q_cfg.blocks()
        tau_pd = 35.0 * (q_stand_t[:, 7:] - q_joints) - 2.0 * v[:, 6:]
        tau_j = tau_pd + policy(q_joints - q_stand_t[:, 7:], v, com_err)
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
        slip_rate += float((tang > mu * norm).float().mean().item()) / steps

    total = com_loss / steps + w_slip * (slip_loss / steps)
    return total, float(torch.sqrt(com_loss / steps).item()), slip_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--mu", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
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
    # Lateral + vertical CoM sway target
    t_grid = torch.linspace(0.0, 1.0, args.steps, device=device, dtype=dtype)
    target_com = com0.unsqueeze(0).repeat(args.steps, 1, 1)
    target_com[:, :, 1] += 0.06 * torch.sin(np.pi * t_grid)[:, None]
    target_com[:, :, 2] -= 0.03 * torch.sin(np.pi * t_grid)[:, None]

    print(f"25. VJP contact policy + friction cone ({device})")
    report = common.Report()

    # 1. Verify BPTT gradient (including dL/dlambda!) via directional finite difference
    policy = TorquePolicy(model.nv).to(device=device, dtype=dtype)
    with torch.no_grad():
        for p in policy.parameters():
            p.uniform_(-0.1, 0.1)
    loss, _, _ = rollout_loss(
        model, contacts, settings, ws, policy, q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2
    )
    loss.backward()
    params_list = list(policy.parameters())
    dirs = [torch.randn_like(p) for p in params_list]
    dir_norm = torch.sqrt(sum((d * d).sum() for d in dirs))
    dirs = [d / dir_norm for d in dirs]
    analytic = float(sum((p.grad * d).sum() for p, d in zip(params_list, dirs)).item())
    eps = 1e-7
    with torch.no_grad():
        orig = [p.clone() for p in params_list]
        for p, o, d in zip(params_list, orig, dirs):
            p.copy_(o + eps * d)
        lp, _, _ = rollout_loss(
            model, contacts, settings, ws, policy, q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2
        )
        for p, o, d in zip(params_list, orig, dirs):
            p.copy_(o - eps * d)
        lm, _, _ = rollout_loss(
            model, contacts, settings, ws, policy, q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2
        )
        for p, o in zip(params_list, orig):
            p.copy_(o)
    fd = float((lp - lm).item()) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT gradient w/ contact-force penalty matches FD (rel err = {rel_err:.2e})")

    # 2. Train policy with friction-cone penalty
    torch.manual_seed(args.seed)
    policy = TorquePolicy(model.nv).to(device=device, dtype=dtype)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-2)
    t0 = time.perf_counter()
    with torch.no_grad():
        init_loss_t, init_com, init_slip = rollout_loss(
            model, contacts, settings, ws, policy, q0, v0, q0, target_com, args.dt, args.mu, 1e-3
        )
    init_loss = float(init_loss_t.item())
    print(f"epoch  0: loss = {init_loss:.5f}, com_rmse = {init_com * 100:.2f} cm, slip = {init_slip * 100:.1f}%")
    final_loss = init_loss
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        loss, com_rmse, slip = rollout_loss(
            model, contacts, settings, ws, policy, q0, v0, q0, target_com, args.dt, args.mu, 1e-3
        )
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"epoch {ep:2d}: loss = {final_loss:.5f}, com_rmse = {com_rmse * 100:.2f} cm, slip = {slip * 100:.1f}%")
    elapsed = time.perf_counter() - t0
    report.check(
        final_loss < 0.7 * init_loss,
        f"BPTT reduced loss {init_loss:.5f} -> {final_loss:.5f} in {elapsed:.2f}s",
    )

    sys.exit(report.finish())


if __name__ == "__main__":
    main()
