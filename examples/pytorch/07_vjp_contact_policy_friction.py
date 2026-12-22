"""07. Reverse-mode BPTT policy learning on Unitree G1 balancing on one leg (PyTorch + CUDA graphs).

Trains a closed-loop MLP torque policy on a domain-randomized batch of floating-base Unitree G1
humanoids (29 DoF, 23 actuated joints) balancing on their left foot (6-D WRENCH contact at
`left_sole`) with per-robot `upload_gravity`. Differentiates simultaneously
through `at.Configuration`, `at.constrained_step` (including exact 6-D contact-wrench gradients
dL/dlambda for Coulomb friction-cone + foot-moment penalties), and `at.center_of_mass`.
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
    print("PyTorch is not installed; skipping example 07.")
    sys.exit(0)


def g1_single_leg_stance(model, sole_frame):
    q = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    jmap = {model.joint_name(b): int(model.q_index[b]) for b in range(2, model.num_bodies)}
    q[6] = 0.75
    q[jmap["left_hip_pitch_joint"]] = -0.32
    q[jmap["left_knee_joint"]] = 0.64
    q[jmap["left_ankle_pitch_joint"]] = -0.32
    q[jmap["left_hip_roll_joint"]] = -0.19
    q[jmap["left_ankle_roll_joint"]] = 0.19
    q[jmap["right_hip_pitch_joint"]] = -1.05
    q[jmap["right_knee_joint"]] = 1.75
    q[jmap["right_ankle_pitch_joint"]] = -0.45
    q[jmap["right_hip_roll_joint"]] = -0.10
    q[jmap["left_shoulder_pitch_joint"]] = 0.15
    q[jmap["right_shoulder_pitch_joint"]] = 0.15
    q[jmap["left_shoulder_roll_joint"]] = 0.48
    q[jmap["right_shoulder_roll_joint"]] = -0.48
    q[jmap["left_elbow_joint"]] = 0.55
    q[jmap["right_elbow_joint"]] = 0.55
    _, frames = arti.forward_frame_kinematics(model, q)
    q[6] -= float(frames[sole_frame][2, 3])
    return q


def static_equilibrium_and_gains(model, q, sole_frame):
    z = np.zeros(model.nv, dtype=np.float64)
    g = np.asarray(arti.rnea(model, q, z, z), dtype=np.float64)
    M = np.asarray(arti.crba(model, q), dtype=np.float64)
    J = np.asarray(arti.frame_jacobian(model, q, sole_frame, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED), dtype=np.float64)
    lam0 = np.linalg.solve(J[:, :6].T, g[:6])
    tau_eq = g[6:] - J[:, 6:].T @ lam0

    M_inv = np.linalg.inv(M)
    M_inv_c = M_inv - M_inv @ J.T @ np.linalg.pinv(J @ M_inv @ J.T) @ J @ M_inv
    I_c = np.minimum(1.0 / np.maximum(np.diag(M_inv_c)[6:], 1e-6), 1.5)
    kp = 100.0 * I_c
    kd = 20.0 * I_c
    for b in range(2, model.num_bodies):
        j = b - 2
        name = model.joint_name(b)
        if name in ("left_ankle_pitch_joint", "left_ankle_roll_joint"):
            kp[j], kd[j] = 280.0, 26.0
        elif name in ("left_hip_pitch_joint", "left_hip_roll_joint"):
            kp[j], kd[j] = 160.0, 14.0
        elif name == "left_knee_joint":
            kp[j], kd[j] = 140.0, 11.0
    return tau_eq, kp, kd


def init_policy_weights(nv: int, hidden: int, rng, device, dtype):
    nj = nv - 6
    in_dim = nj + nv + 3
    lim = 1.0 / np.sqrt(in_dim)
    w1 = torch.tensor(rng.uniform(-lim, lim, size=(hidden, in_dim)), device=device, dtype=dtype)
    b1 = torch.tensor(rng.uniform(-lim, lim, size=(hidden,)), device=device, dtype=dtype)
    w2 = torch.zeros(nj, hidden, device=device, dtype=dtype)
    b2 = torch.zeros(nj, device=device, dtype=dtype)
    return [w1, b1, w2, b2]


def policy_forward(w1, b1, w2, b2, q_joints, v, com_err):
    h = torch.tanh(F.linear(torch.cat([q_joints, 0.25 * v, 8.0 * com_err], dim=1), w1, b1))
    return 0.35 * torch.tanh(F.linear(h, w2, b2))


def randomize_workspace(ws, model, B, rng, device, dtype):
    gravity = torch.tensor(
        np.repeat(np.array([[0.0, 0.0, -9.81]]), B, axis=0) + rng.uniform(-0.2, 0.2, size=(B, 3)),
        device=device,
        dtype=dtype,
    )
    at.upload_gravity(ws, gravity)


def make_bptt_fn(model, contacts, settings, ws, q0, v0, q_stand_t, tau_eq_t, kp_t, kd_t, target_com, dt, mu, f_scale, w_slip):
    B = q0.shape[0]
    steps = target_com.shape[0]
    device, dtype = q0.device, q0.dtype
    zeros_base = torch.zeros(B, 6, device=device, dtype=dtype)

    def rollout_loss(w1, b1, w2, b2):
        q_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
        v = v0
        com_loss = torch.zeros((), device=device, dtype=dtype)
        cone_loss = torch.zeros((), device=device, dtype=dtype)
        slip_rate = torch.zeros((), device=device, dtype=dtype)

        for t in range(steps):
            com = at.center_of_mass(model, q_cfg, workspace=ws)
            com_err = com - target_com[t]
            _, q_joints = q_cfg.blocks()
            q_target = q_stand_t[:, 7:] + policy_forward(w1, b1, w2, b2, q_joints - q_stand_t[:, 7:], v, com_err)
            tau_j = tau_eq_t + kp_t * (q_target - q_joints) - kd_t * v[:, 6:]
            tau = torch.cat([zeros_base, tau_j], dim=1)
            # --8<-- [start:vjp]
            q_cfg, v, lam = at.constrained_step(
                model, contacts, q_cfg, v, tau, dt, settings=settings, workspace=ws
            )
            # --8<-- [end:vjp]
            com_next = at.center_of_mass(model, q_cfg, workspace=ws)
            com_loss = com_loss + (com_next - target_com[t]).pow(2).mean()
            # --8<-- [start:friction]
            # 6-D foot wrench lambda = [mx, my, mz, fx, fy, fz] in LOCAL_WORLD_ALIGNED
            m = lam[:, :3] / (0.15 * f_scale)
            f = lam[:, 3:] / f_scale
            f_tan = torch.sqrt(f[:, 0] ** 2 + f[:, 1] ** 2 + 1e-6)
            f_n = F.relu(f[:, 2])
            slip_ex = F.relu(f_tan - 0.72 * mu * f_n)
            tens_ex = F.relu(-f[:, 2])
            cone_loss = cone_loss + (slip_ex.pow(2) + 2.0 * tens_ex.pow(2) + 0.05 * m.pow(2).sum(dim=1)).mean()
            # --8<-- [end:friction]
            slip_rate = slip_rate + ((f_tan > mu * f_n) | (f[:, 2] < 0.0)).to(dtype).mean() / steps

        total = 500.0 * (com_loss / steps) + w_slip * (cone_loss / steps)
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
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--epochs", type=int, default=35)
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

    # --8<-- [start:setup]
    robot = common.load_robot("g1", free_floating_base=True)
    model = robot.model
    sole_pose = np.eye(4, dtype=np.float64)
    sole_pose[:3, 3] = [0.035, 0.0, -0.03]
    sole_frame = model.add_frame("left_sole", model.body_index("left_ankle_roll_link"), sole_pose)
    contacts = arti.ContactSet(
        model, [("left_sole", arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=0.0, Kd=20.0)
    ws = at.make_workspace(model, args.batch, device=device)
    randomize_workspace(ws, model, args.batch, rng, device, dtype)
    # --8<-- [end:setup]

    q_stand = g1_single_leg_stance(model, sole_frame)
    tau_eq, kp, kd = static_equilibrium_and_gains(model, q_stand, sole_frame)
    f_scale = float(arti.total_mass(model) * (-model.gravity[2]))
    q0 = torch.tensor(np.repeat(q_stand[None], args.batch, axis=0), device=device, dtype=dtype)
    v0 = torch.zeros(args.batch, model.nv, device=device, dtype=dtype)
    tau_eq_t = torch.tensor(tau_eq[None, :], device=device, dtype=dtype)
    kp_t = torch.tensor(kp[None, :], device=device, dtype=dtype)
    kd_t = torch.tensor(kd[None, :], device=device, dtype=dtype)
    q0_cfg = at.Configuration.from_blocks(model, at.SE3.from_value(q0[:, :7]), q0[:, 7:])
    com0 = at.center_of_mass(model, q0_cfg, workspace=ws).detach()
    t_grid = torch.linspace(0.0, 1.0, args.steps, device=device, dtype=dtype)
    target_com = com0.unsqueeze(0).repeat(args.steps, 1, 1)
    target_com[:, :, 1] += 0.03 * torch.sin(np.pi * t_grid)[:, None]
    target_com[:, :, 2] -= 0.015 * torch.sin(np.pi * t_grid)[:, None]

    mode = "cuda + cuda_graph" if use_graph else str(device)
    print(f"07. VJP G1 single-leg balancing + friction cone ({mode}, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Verify BPTT gradient (including 6-D wrench dL/dlambda!) via directional FD
    fd_loss_fn, fd_bptt_fn = make_bptt_fn(
        model, contacts, settings, ws, q0, v0, q0, tau_eq_t, kp_t, kd_t, target_com[:6], args.dt, args.mu, f_scale, 1.0
    )
    fd_weights = [
        torch.tensor(rng.uniform(-0.05, 0.05, size=tuple(w.shape)), device=device, dtype=dtype)
        for w in init_policy_weights(model.nv, 24, rng, device, dtype)
    ]
    _, _, _, *grads = fd_bptt_fn(*fd_weights)
    dirs = [torch.tensor(rng.standard_normal(tuple(p.shape)), device=device, dtype=dtype) for p in fd_weights]
    dir_norm = torch.sqrt(sum((d * d).sum() for d in dirs))
    dirs = [d / dir_norm for d in dirs]
    analytic = float(sum((g * d).sum() for g, d in zip(grads, dirs)).item())
    eps = 1e-7
    with torch.no_grad():
        lp, _, _ = fd_loss_fn(*[p + eps * d for p, d in zip(fd_weights, dirs)])
        lm, _, _ = fd_loss_fn(*[p - eps * d for p, d in zip(fd_weights, dirs)])
    fd = float((lp - lm).item()) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT gradient w/ 6-D wrench friction-cone penalty matches FD (rel err = {rel_err:.2e})")

    # 2. Capture CUDA graph (when on CUDA) and train G1 balancing policy with Adam
    weights = [p.requires_grad_(True) for p in init_policy_weights(model.nv, 24, np.random.default_rng(args.seed), device, dtype)]
    opt = torch.optim.Adam(weights, lr=2e-2)
    loss_fn, bptt_fn = make_bptt_fn(
        model, contacts, settings, ws, q0, v0, q0, tau_eq_t, kp_t, kd_t, target_com, args.dt, args.mu, f_scale, 40.0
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
    final_slip = float(init_slip_t.item())
    for ep in range(1, args.epochs + 1):
        opt.zero_grad()
        loss_t, com_t, slip_t, *grads = bptt_run(*weights)
        for p, g in zip(weights, grads):
            p.grad = g
        opt.step()
        final_loss = float(loss_t.item())
        final_slip = float(slip_t.item())
        if ep in (1, args.epochs // 2, args.epochs):
            print(
                f"epoch {ep:2d}: loss = {final_loss:.5f}, com_rmse = {float(com_t.item()) * 100:.2f} cm, "
                f"slip = {final_slip * 100:.1f}%"
            )
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    report.check(
        final_loss < 0.7 * init_loss,
        f"BPTT reduced G1 balance loss {init_loss:.5f} -> {final_loss:.5f} in {elapsed:.2f}s",
    )
    report.check(
        final_slip < 0.02,
        f"friction-cone penalty kept foot slip near zero ({final_slip * 100:.1f}%)",
    )

    sys.exit(report.finish())


if __name__ == "__main__":
    main()
