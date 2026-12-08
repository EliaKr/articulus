"""07. Reverse-mode BPTT policy learning through contacts (pure Python / SIMD batch).

Trains a small MLP torque policy on a domain-randomized batch of floating-base Go2 quadrupeds
using `articulus.batch.constrained_step_vjp` (with exact contact-force cotangents `lambda_bar`)
and `articulus.batch.center_of_mass_vjp` — zero PyTorch, SIMD-batched across robots.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import articulus as arti
import common


def standing_go2(model):
    q = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    q[6] = 0.32
    for leg in ("FL", "FR", "RL", "RR"):
        q[common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q[common.coordinate_of(model, f"{leg}_calf")] = -1.50
    return q


def init_policy(in_dim, hid_dim, out_dim, rng):
    lim = 1.0 / np.sqrt(in_dim)
    return [
        rng.uniform(-lim, lim, size=(hid_dim, in_dim)),
        rng.uniform(-lim, lim, size=(hid_dim,)),
        np.zeros((out_dim, hid_dim), dtype=np.float64),
        np.zeros((out_dim,), dtype=np.float64),
    ]


def rollout_bptt(ws, contacts, settings, weights, q0, v0, q_stand, target_com, dt, mu, w_slip, compute_grad):
    w1, b1, w2, b2 = weights
    B, nv = v0.shape
    nj = nv - 6
    steps = target_com.shape[0]
    nfeet = contacts.force_dimension // 3

    q, v = q0.copy(), v0.copy()
    tape = []
    com_loss = 0.0
    slip_loss = 0.0
    slip_rate = 0.0

    for t in range(steps):
        com = arti.batch.center_of_mass(ws, q)
        x = np.concatenate([q[:, 7:] - q_stand[:, 7:], v, target_com[t] - com], axis=1)
        h = np.tanh(x @ w1.T + b1)
        y = 25.0 * np.tanh((h @ w2.T + b2) / 25.0)
        tau = np.zeros((B, nv), dtype=np.float64)
        tau[:, 6:] = 35.0 * (q_stand[:, 7:] - q[:, 7:]) - 2.0 * v[:, 6:] + y

        q_next, v_next, lam, _ = arti.batch.constrained_step(ws, contacts, q, v, tau, dt, settings=settings)
        com_next = arti.batch.center_of_mass(ws, q_next)
        dc = com_next - target_com[t]
        com_loss += float(np.mean(dc * dc))

        lam3 = lam.reshape(B, nfeet, 3)
        tang = np.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
        norm = np.maximum(lam3[..., 2], 0.0)
        excess = np.maximum(0.0, tang - mu * norm)
        slip_loss += float(np.mean(excess * excess))
        slip_rate += float((tang > mu * norm).mean()) / steps

        if compute_grad:
            tape.append((q, v, tau, q_next, v_next, lam, x, h, y, dc))
        q, v = q_next, v_next

    loss = com_loss / steps + w_slip * (slip_loss / steps)
    com_rmse = float(np.sqrt(com_loss / steps))
    if not compute_grad:
        return loss, com_rmse, slip_rate, None

    dw1, db1 = np.zeros_like(w1), np.zeros_like(b1)
    dw2, db2 = np.zeros_like(w2), np.zeros_like(b2)
    q_bar_next = np.zeros((B, nv), dtype=np.float64)
    v_bar_next = np.zeros((B, nv), dtype=np.float64)

    for t in range(steps - 1, -1, -1):
        qt, vt, taut, qn, vn, lam, x, h, y, dc = tape[t]
        com_bar_next = np.ascontiguousarray((2.0 / (3.0 * B * steps)) * dc)
        q_bar_next = q_bar_next + arti.batch.center_of_mass_vjp(ws, qn, com_bar_next)

        lam3 = lam.reshape(B, nfeet, 3)
        tang = np.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
        norm = np.maximum(lam3[..., 2], 0.0)
        ex = np.maximum(0.0, tang - mu * norm)
        lam_bar3 = np.zeros_like(lam3)
        scale = 2.0 * w_slip / (B * nfeet * steps)
        active = ex > 0.0
        g = np.where(active, scale * ex, 0.0)
        lam_bar3[..., 0] = g * (lam3[..., 0] / tang)
        lam_bar3[..., 1] = g * (lam3[..., 1] / tang)
        lam_bar3[..., 2] = np.where(active & (lam3[..., 2] > 0.0), -g * mu, 0.0)
        lam_bar = np.ascontiguousarray(lam_bar3.reshape(B, -1))

        _, q_bar, v_bar, tau_bar, _ = arti.batch.constrained_step_vjp(
            ws, contacts, qt, vt, taut, dt, vn,
            q_next_bar=np.ascontiguousarray(q_bar_next),
            v_next_bar=np.ascontiguousarray(v_bar_next),
            lambda_bar=lam_bar,
            settings=settings,
        )

        # Backprop tau_bar[:, 6:] through MLP + PD controller
        s_bar = tau_bar[:, 6:] * (1.0 - (y / 25.0) ** 2)
        dw2 += s_bar.T @ h
        db2 += s_bar.sum(axis=0)
        h_bar = s_bar @ w2
        z_bar = h_bar * (1.0 - h * h)
        dw1 += z_bar.T @ x
        db1 += z_bar.sum(axis=0)
        x_bar = z_bar @ w1

        q_bar[:, 6:] += -35.0 * tau_bar[:, 6:] + x_bar[:, :nj]
        v_bar[:, 6:] += -2.0 * tau_bar[:, 6:]
        v_bar += x_bar[:, nj:nj + nv]
        com_bar_cur = np.ascontiguousarray(-x_bar[:, nj + nv:])
        q_bar += arti.batch.center_of_mass_vjp(ws, qt, com_bar_cur)

        q_bar_next, v_bar_next = q_bar, v_bar

    return loss, com_rmse, slip_rate, [dw1, db1, dw2, db2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--mu", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    ws = arti.batch.BatchWorkspace(model, args.batch, threads=args.threads)

    rng = np.random.default_rng(args.seed)
    gravity = np.repeat(np.array([[0.0, 0.0, -9.81]]), args.batch, axis=0) + rng.uniform(-0.2, 0.2, size=(args.batch, 3))
    ws.upload_gravity(gravity)

    q_stand = standing_go2(model)
    q0 = np.ascontiguousarray(np.repeat(q_stand[None], args.batch, axis=0))
    v0 = np.zeros((args.batch, model.nv), dtype=np.float64)
    com0 = arti.batch.center_of_mass(ws, q0)
    t_grid = np.linspace(0.0, 1.0, args.steps)
    target_com = np.repeat(com0[None], args.steps, axis=0)
    target_com[:, :, 1] += 0.06 * np.sin(np.pi * t_grid)[:, None]
    target_com[:, :, 2] -= 0.03 * np.sin(np.pi * t_grid)[:, None]

    nj = model.nv - 6
    print(f"07. VJP contact policy + friction cone (Python SIMD, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Directional FD gradient check (including dL/dlambda!)
    fd_weights = [rng.uniform(-0.1, 0.1, size=w.shape) for w in init_policy(nj + model.nv + 3, 16, nj, rng)]
    _, _, _, grads = rollout_bptt(ws, contacts, settings, fd_weights, q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2, True)
    dirs = [rng.normal(size=w.shape) for w in fd_weights]
    norm = np.sqrt(sum(float(np.sum(d * d)) for d in dirs))
    dirs = [d / norm for d in dirs]
    analytic = sum(float(np.sum(g * d)) for g, d in zip(grads, dirs))
    eps = 1e-7
    lp, *_ = rollout_bptt(ws, contacts, settings, [w + eps * d for w, d in zip(fd_weights, dirs)], q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2, False)
    lm, *_ = rollout_bptt(ws, contacts, settings, [w - eps * d for w, d in zip(fd_weights, dirs)], q0, v0, q0, target_com[:6], args.dt, args.mu, 1e-2, False)
    fd = (lp - lm) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT gradient w/ contact-force penalty matches FD (rel err = {rel_err:.2e})")

    # 2. Train with Adam
    weights = init_policy(nj + model.nv + 3, 16, nj, np.random.default_rng(args.seed))
    m_adam = [np.zeros_like(w) for w in weights]
    v_adam = [np.zeros_like(w) for w in weights]
    lr, beta1, beta2, eps_a = 3e-2, 0.9, 0.999, 1e-8

    t0 = time.perf_counter()
    init_loss, init_com, init_slip, _ = rollout_bptt(ws, contacts, settings, weights, q0, v0, q0, target_com, args.dt, args.mu, 1e-3, False)
    print(f"epoch  0: loss = {init_loss:.5f}, com_rmse = {init_com * 100:.2f} cm, slip = {init_slip * 100:.1f}%")
    final_loss = init_loss
    for ep in range(1, args.epochs + 1):
        loss, com_rmse, slip, grads = rollout_bptt(ws, contacts, settings, weights, q0, v0, q0, target_com, args.dt, args.mu, 1e-3, True)
        final_loss = loss
        for i in range(len(weights)):
            m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * grads[i]
            v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * (grads[i] ** 2)
            weights[i] -= lr * (m_adam[i] / (1.0 - beta1 ** ep)) / (np.sqrt(v_adam[i] / (1.0 - beta2 ** ep)) + eps_a)
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"epoch {ep:2d}: loss = {loss:.5f}, com_rmse = {com_rmse * 100:.2f} cm, slip = {slip * 100:.1f}%")
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    report.check(final_loss < 0.7 * init_loss, f"BPTT reduced loss {init_loss:.5f} -> {final_loss:.5f} in {elapsed_ms:.1f} ms")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
