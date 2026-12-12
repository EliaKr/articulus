"""07. Reverse-mode BPTT policy learning on Unitree G1 balancing on one leg (pure Python / SIMD).

Trains a closed-loop MLP torque policy on a domain-randomized batch of floating-base Unitree G1
humanoids (29 DoF, 23 actuated joints) balancing on their left foot (6-D WRENCH contact at
`left_sole`) using `articulus.batch.constrained_step_vjp` (with exact contact-wrench cotangents
`lambda_bar`) and `articulus.batch.center_of_mass_vjp`.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import articulus as arti
import common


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

    # Constrained effective joint inertias I_c = 1 / diag(M_inv_c)[6:] for critically-damped PD gains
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


def init_policy(in_dim, hid_dim, out_dim, rng):
    lim = 1.0 / np.sqrt(in_dim)
    return [
        rng.uniform(-lim, lim, size=(hid_dim, in_dim)),
        rng.uniform(-lim, lim, size=(hid_dim,)),
        np.zeros((out_dim, hid_dim), dtype=np.float64),
        np.zeros((out_dim,), dtype=np.float64),
    ]


def rollout_bptt(ws, contacts, settings, weights, q0, v0, q_stand, tau_eq, kp, kd, target_com, dt, mu,
                 f_scale, w_slip, compute_grad):
    w1, b1, w2, b2 = weights
    B, nv = v0.shape
    nj = nv - 6
    steps = target_com.shape[0]
    act_scale = 0.35

    q, v = q0.copy(), v0.copy()
    tape = []
    com_loss = 0.0
    cone_loss = 0.0
    slip_rate = 0.0

    for t in range(steps):
        com = arti.batch.center_of_mass(ws, q)
        x = np.concatenate([q[:, 7:] - q_stand[:, 7:], 0.25 * v, 8.0 * (com - target_com[t])], axis=1)
        h = np.tanh(x @ w1.T + b1)
        act = np.tanh(h @ w2.T + b2)
        q_target = q_stand[:, 7:] + act_scale * act
        tau = np.zeros((B, nv), dtype=np.float64)
        tau[:, 6:] = tau_eq[None, :] + kp[None, :] * (q_target - q[:, 7:]) - kd[None, :] * v[:, 6:]

        q_next, v_next, lam, _ = arti.batch.constrained_step(ws, contacts, q, v, tau, dt, settings=settings)
        com_next = arti.batch.center_of_mass(ws, q_next)
        dc = com_next - target_com[t]
        com_loss += float(np.mean(dc * dc))

        m = lam[:, :3] / (0.15 * f_scale)
        f = lam[:, 3:] / f_scale
        f_tan = np.sqrt(f[:, 0] ** 2 + f[:, 1] ** 2 + 1e-6)
        f_n = np.maximum(f[:, 2], 0.0)
        slip_ex = np.maximum(0.0, f_tan - 0.72 * mu * f_n)
        tens_ex = np.maximum(0.0, -f[:, 2])
        cone_loss += float(np.mean(slip_ex ** 2 + 2.0 * tens_ex ** 2 + 0.05 * np.sum(m * m, axis=1)))
        slip_rate += float(((f_tan > mu * f_n) | (f[:, 2] < 0.0)).mean()) / steps

        if compute_grad:
            tape.append((q, v, tau, q_next, v_next, lam, x, h, act, dc))
        q, v = q_next, v_next

    loss = 500.0 * (com_loss / steps) + w_slip * (cone_loss / steps)
    com_rmse = float(np.sqrt(com_loss / steps))
    if not compute_grad:
        return loss, com_rmse, slip_rate, None

    dw1, db1 = np.zeros_like(w1), np.zeros_like(b1)
    dw2, db2 = np.zeros_like(w2), np.zeros_like(b2)
    q_bar_next = np.zeros((B, nv), dtype=np.float64)
    v_bar_next = np.zeros((B, nv), dtype=np.float64)

    for t in range(steps - 1, -1, -1):
        qt, vt, taut, qn, vn, lam, x, h, act, dc = tape[t]
        com_bar_next = np.ascontiguousarray((500.0 * 2.0 / (3.0 * B * steps)) * dc)
        q_bar_next = q_bar_next + arti.batch.center_of_mass_vjp(ws, qn, com_bar_next)

        # --8<-- [start:friction]
        # Exact 6-D foot-wrench cotangent lambda_bar = dL / d(mx, my, mz, fx, fy, fz)
        s_cone = w_slip / (B * steps)
        m_inv, f_inv = 1.0 / (0.15 * f_scale), 1.0 / f_scale
        lam_bar = np.zeros_like(lam)
        lam_bar[:, :3] = s_cone * 0.10 * (lam[:, :3] * m_inv) * m_inv
        f = lam[:, 3:] * f_inv
        f_tan = np.sqrt(f[:, 0] ** 2 + f[:, 1] ** 2 + 1e-6)
        f_n = np.maximum(f[:, 2], 0.0)
        slip_ex = f_tan - 0.72 * mu * f_n
        active = slip_ex > 0.0
        g = np.where(active, s_cone * 2.0 * slip_ex * f_inv, 0.0)
        lam_bar[:, 3] += g * (f[:, 0] / f_tan)
        lam_bar[:, 4] += g * (f[:, 1] / f_tan)
        lam_bar[:, 5] += np.where(active & (f[:, 2] > 0.0), -g * (0.72 * mu), 0.0)
        lam_bar[:, 5] += np.where(f[:, 2] < 0.0, s_cone * 4.0 * f[:, 2] * f_inv, 0.0)
        # --8<-- [end:friction]

        # --8<-- [start:vjp]
        _, q_bar, v_bar, tau_bar, _ = arti.batch.constrained_step_vjp(
            ws, contacts, qt, vt, taut, dt, vn,
            q_next_bar=np.ascontiguousarray(q_bar_next),
            v_next_bar=np.ascontiguousarray(v_bar_next),
            lambda_bar=np.ascontiguousarray(lam_bar),
            settings=settings,
        )
        # --8<-- [end:vjp]

        s_bar = (tau_bar[:, 6:] * (kp[None, :] * act_scale)) * (1.0 - act * act)
        dw2 += s_bar.T @ h
        db2 += s_bar.sum(axis=0)
        h_bar = s_bar @ w2
        z_bar = h_bar * (1.0 - h * h)
        dw1 += z_bar.T @ x
        db1 += z_bar.sum(axis=0)
        x_bar = z_bar @ w1

        q_bar[:, 6:] += -kp[None, :] * tau_bar[:, 6:] + x_bar[:, :nj]
        v_bar[:, 6:] += -kd[None, :] * tau_bar[:, 6:]
        v_bar += 0.25 * x_bar[:, nj:nj + nv]
        com_bar_cur = np.ascontiguousarray(8.0 * x_bar[:, nj + nv:])
        q_bar += arti.batch.center_of_mass_vjp(ws, qt, com_bar_cur)

        q_bar_next, v_bar_next = q_bar, v_bar

    return loss, com_rmse, slip_rate, [dw1, db1, dw2, db2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--mu", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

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
    ws = arti.batch.BatchWorkspace(model, args.batch, threads=args.threads)
    # --8<-- [end:setup]

    rng = np.random.default_rng(args.seed)
    gravity = np.repeat(np.array([[0.0, 0.0, -9.81]]), args.batch, axis=0) + rng.uniform(-0.2, 0.2, size=(args.batch, 3))
    ws.upload_gravity(gravity)

    q_stand = g1_single_leg_stance(model, sole_frame)
    tau_eq, kp, kd = static_equilibrium_and_gains(model, q_stand, sole_frame)
    f_scale = float(arti.total_mass(model) * (-model.gravity[2]))
    q0 = np.ascontiguousarray(np.repeat(q_stand[None], args.batch, axis=0))
    v0 = np.zeros((args.batch, model.nv), dtype=np.float64)
    com0 = arti.batch.center_of_mass(ws, q0)
    t_grid = np.linspace(0.0, 1.0, args.steps)
    target_com = np.repeat(com0[None], args.steps, axis=0)
    target_com[:, :, 1] += 0.03 * np.sin(np.pi * t_grid)[:, None]
    target_com[:, :, 2] -= 0.015 * np.sin(np.pi * t_grid)[:, None]

    nj = model.nv - 6
    print(f"07. VJP G1 single-leg balancing + friction cone (Python SIMD, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Directional FD gradient check (including 6-D wrench dL/dlambda!)
    fd_weights = [rng.uniform(-0.05, 0.05, size=w.shape) for w in init_policy(nj + model.nv + 3, 24, nj, rng)]
    _, _, _, grads = rollout_bptt(
        ws, contacts, settings, fd_weights, q0, v0, q0, tau_eq, kp, kd, target_com[:6], args.dt, args.mu, f_scale, 1.0, True
    )
    dirs = [rng.normal(size=w.shape) for w in fd_weights]
    norm = np.sqrt(sum(float(np.sum(d * d)) for d in dirs))
    dirs = [d / norm for d in dirs]
    analytic = sum(float(np.sum(g * d)) for g, d in zip(grads, dirs))
    eps = 1e-7
    lp, *_ = rollout_bptt(
        ws, contacts, settings, [w + eps * d for w, d in zip(fd_weights, dirs)],
        q0, v0, q0, tau_eq, kp, kd, target_com[:6], args.dt, args.mu, f_scale, 1.0, False,
    )
    lm, *_ = rollout_bptt(
        ws, contacts, settings, [w - eps * d for w, d in zip(fd_weights, dirs)],
        q0, v0, q0, tau_eq, kp, kd, target_com[:6], args.dt, args.mu, f_scale, 1.0, False,
    )
    fd = (lp - lm) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT gradient w/ 6-D wrench friction-cone penalty matches FD (rel err = {rel_err:.2e})")

    # 2. Train with Adam
    weights = init_policy(nj + model.nv + 3, 24, nj, np.random.default_rng(args.seed))
    m_adam = [np.zeros_like(w) for w in weights]
    v_adam = [np.zeros_like(w) for w in weights]
    lr, beta1, beta2, eps_a = 2e-2, 0.9, 0.999, 1e-8

    t0 = time.perf_counter()
    init_loss, init_com, init_slip, _ = rollout_bptt(
        ws, contacts, settings, weights, q0, v0, q0, tau_eq, kp, kd, target_com, args.dt, args.mu, f_scale, 40.0, False
    )
    print(f"epoch  0: loss = {init_loss:.5f}, com_rmse = {init_com * 100:.2f} cm, slip = {init_slip * 100:.1f}%")
    final_loss = init_loss
    final_slip = init_slip
    for ep in range(1, args.epochs + 1):
        loss, com_rmse, slip, grads = rollout_bptt(
            ws, contacts, settings, weights, q0, v0, q0, tau_eq, kp, kd, target_com, args.dt, args.mu, f_scale, 40.0, True
        )
        final_loss = loss
        final_slip = slip
        for i in range(len(weights)):
            m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * grads[i]
            v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * (grads[i] ** 2)
            weights[i] -= lr * (m_adam[i] / (1.0 - beta1 ** ep)) / (np.sqrt(v_adam[i] / (1.0 - beta2 ** ep)) + eps_a)
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"epoch {ep:2d}: loss = {loss:.5f}, com_rmse = {com_rmse * 100:.2f} cm, slip = {slip * 100:.1f}%")
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    report.check(final_loss < 0.7 * init_loss, f"BPTT reduced G1 balance loss {init_loss:.5f} -> {final_loss:.5f} in {elapsed_ms:.1f} ms")
    report.check(final_slip < 0.02, f"friction-cone penalty kept foot slip near zero ({final_slip * 100:.1f}%)")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
