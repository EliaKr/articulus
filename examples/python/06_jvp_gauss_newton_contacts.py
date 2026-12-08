"""06. Forward-mode Gauss-Newton / Levenberg-Marquardt through contacts (pure Python / SIMD batch).

Tunes a standing balance controller on a floating-base Go2 with four point contacts under lateral
external pushes using `articulus.batch.constrained_step_jvp(..., tangent_group=k)` and
`articulus.manifold.se3_log6_jvp` — zero PyTorch, zero trajectory tape, SIMD-batched across robots.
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
    _, frames = arti.forward_frame_kinematics(model, q)
    q[6] -= float(frames[model.frame_index("FL_foot")][2, 3])
    return q


def static_equilibrium_torques(model, q, feet):
    z = np.zeros(model.nv, dtype=np.float64)
    g = np.asarray(arti.rnea(model, q, z, z), dtype=np.float64)
    J = np.vstack([
        np.asarray(arti.frame_jacobian(model, q, model.frame_index(f), arti.ReferenceFrame.LOCAL_WORLD_ALIGNED))[3:6, :]
        for f in feet
    ])
    lam0, *_ = np.linalg.lstsq(J[:, :6].T, g[:6], rcond=None)
    return g[6:] - J[:, 6:].T @ lam0


def rollout_gn(model, ws, contacts, settings, q0, v0, q_ref, tau_eq, base_ref, f_ext, params, dt, mu, with_jvp):
    B = q0.shape[0]
    steps = f_ext.shape[0]
    nv = v0.shape[1]
    nj = nv - 6
    k = params.size
    nc = contacts.force_dimension
    nfeet = nc // 3
    m = 6 + 6 + nj + nfeet
    scale = 1.0 / (B * steps)

    raw_kp = np.exp(params[:nj])
    kp = np.clip(raw_kp, 1.0, 250.0)
    dkp = np.where((raw_kp > 1.0) & (raw_kp < 250.0), raw_kp, 0.0)
    raw_kd = np.exp(params[nj:2 * nj])
    kd = np.clip(raw_kd, 0.1, 30.0)
    dkd = np.where((raw_kd > 0.1) & (raw_kd < 30.0), raw_kd, 0.0)
    k_base = params[2 * nj:2 * nj + 6]

    q, v = q0.copy(), v0.copy()
    dq = np.zeros((B * k, nv), dtype=np.float64)
    dv = np.zeros((B * k, nv), dtype=np.float64)
    base_ref_g = np.repeat(base_ref, k, axis=0)
    zeros6_g = np.zeros((B * k, 6), dtype=np.float64)

    total_cost = 0.0
    peak_slip = 0.0
    JTJ = np.zeros((k, k), dtype=np.float64) if with_jvp else None
    JTr = np.zeros(k, dtype=np.float64) if with_jvp else None

    thigh_j = [common.coordinate_of(model, f"{l}_thigh") - 7 for l in ("FL", "FR", "RL", "RR")]
    calf_j = [common.coordinate_of(model, f"{l}_calf") - 7 for l in ("FL", "FR", "RL", "RR")]

    for t in range(steps):
        q_ref_t = q_ref.copy()
        sq = 0.16 * (np.sin(np.pi * t / steps) ** 2)
        q_ref_t[:, [7 + j for j in thigh_j]] += sq
        q_ref_t[:, [7 + j for j in calf_j]] -= 2.0 * sq
        base_err = arti.manifold.se3_log6(base_ref, q[:, :7])  # (B, 6)
        u = (
            tau_eq[None, :]
            + kp * (q_ref_t[:, 7:] - q[:, 7:])
            - kd * v[:, 6:]
            + base_err[:, 0:1] * k_base[0]
            + base_err[:, 1:2] * k_base[1]
            + base_err[:, 3:4] * k_base[3]
            + base_err[:, 4:5] * k_base[4]
        )
        th = np.tanh(u / 35.0)
        sech2 = 1.0 - th * th
        tau = np.zeros((B, nv), dtype=np.float64)
        tau[:, 6:] = 35.0 * th

        if not with_jvp:
            q_next, v_next, lam, _ = arti.batch.constrained_step(
                ws, contacts, q, v, tau, dt, settings=settings, external_forces=f_ext[t]
            )
        else:
            q_base_g = np.repeat(q[:, :7], k, axis=0)
            dbe = arti.manifold.se3_log6_jvp(base_ref_g, q_base_g, zeros6_g, dq[:, :6])
            dbe3 = dbe.reshape(B, k, 6)
            dq3 = dq.reshape(B, k, nv)
            dv3 = dv.reshape(B, k, nv)
            du = (
                -kp[None, None, :] * dq3[:, :, 6:]
                - kd[None, None, :] * dv3[:, :, 6:]
                + dbe3[:, :, 0:1] * k_base[0]
                + dbe3[:, :, 1:2] * k_base[1]
                + dbe3[:, :, 3:4] * k_base[3]
                + dbe3[:, :, 4:5] * k_base[4]
            )
            # Direct parameter derivatives along unit tangent j
            idx = np.arange(nj)
            du[:, idx, idx] += dkp[None, :] * (q_ref_t[:, 7:] - q[:, 7:])
            du[:, nj + idx, idx] -= dkd[None, :] * v[:, 6:]
            du[:, 2 * nj + 0, :] += base_err[:, 0:1]
            du[:, 2 * nj + 1, :] += base_err[:, 1:2]
            du[:, 2 * nj + 3, :] += base_err[:, 3:4]
            du[:, 2 * nj + 4, :] += base_err[:, 4:5]

            dtau = np.zeros((B, k, nv), dtype=np.float64)
            dtau[:, :, 6:] = sech2[:, None, :] * du
            dtau_flat = np.ascontiguousarray(dtau.reshape(B * k, nv))

            # --8<-- [start:jvp_step]
            q_next, v_next, lam, dq_next, dv_next, dlam, _ = arti.batch.constrained_step_jvp(
                ws, contacts, q, v, tau, dq, dv, dtau_flat, dt,
                settings=settings, external_forces=f_ext[t], tangent_group=k,
            )
            # --8<-- [end:jvp_step]

        next_err = arti.manifold.se3_log6(base_ref, q_next[:, :7])
        lam3 = lam.reshape(B, nfeet, 3)
        tang = np.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
        norm = np.maximum(lam3[..., 2], 0.0)
        slip_excess = np.maximum(0.0, tang - mu * norm)
        peak_slip = max(peak_slip, float((tang > mu * norm).mean()))

        r = np.concatenate([5.0 * next_err, 0.5 * v_next[:, :6], 0.02 * (tau[:, 6:] - tau_eq[None, :]), 0.35 * slip_excess], axis=1)
        total_cost += 0.5 * float(np.sum(r * r)) * scale

        if with_jvp:
            q_next_base_g = np.repeat(q_next[:, :7], k, axis=0)
            dne = arti.manifold.se3_log6_jvp(base_ref_g, q_next_base_g, zeros6_g, dq_next[:, :6])
            dr = np.zeros((B, k, m), dtype=np.float64)
            dr[:, :, :6] = 5.0 * dne.reshape(B, k, 6)
            dr[:, :, 6:12] = 0.5 * dv_next.reshape(B, k, nv)[:, :, :6]
            dr[:, :, 12:12 + nj] = 0.02 * dtau[:, :, 6:]
            dlam4 = dlam.reshape(B, k, nfeet, 3)
            active = (tang > mu * norm)[:, None, :]
            dtang = (lam3[:, None, :, 0] * dlam4[..., 0] + lam3[:, None, :, 1] * dlam4[..., 1]) / tang[:, None, :]
            dnorm = np.where((lam3[..., 2] > 0.0)[:, None, :], dlam4[..., 2], 0.0)
            dr[:, :, 12 + nj:] = np.where(active, 0.35 * (dtang - mu * dnorm), 0.0)

            JTJ += np.einsum("bkm,bjm->kj", dr, dr) * scale
            JTr += np.einsum("bkm,bm->k", dr, r) * scale
            dq, dv = dq_next, dv_next

        q, v = q_next, v_next

    return total_cost, peak_slip, JTJ, JTr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--dt", type=float, default=0.005)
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

    q_stand = standing_go2(model)
    tau_eq = static_equilibrium_torques(model, q_stand, feet)
    q0 = np.ascontiguousarray(np.repeat(q_stand[None], args.batch, axis=0))
    v0 = np.zeros((args.batch, model.nv), dtype=np.float64)
    base_ref = np.ascontiguousarray(q0[:, :7].copy())

    rng = np.random.default_rng(args.seed)
    f_ext = np.zeros((args.steps, args.batch, model.num_bodies, 6), dtype=np.float64)
    t0, t1 = max(2, args.steps // 4), max(5, args.steps // 2)
    base_body = model.body_index("base")
    f_ext[t0:t1, :, base_body, 3] = rng.uniform(-45.0, 45.0, size=(args.batch,))
    f_ext[t0:t1, :, base_body, 4] = rng.uniform(-45.0, 45.0, size=(args.batch,))

    nj = model.nv - 6
    params = np.concatenate([np.full(nj, np.log(8.0)), np.full(nj, np.log(0.5)), np.zeros(6)])
    mu = 0.6

    print(f"06. JVP Gauss-Newton through contacts (Python SIMD, B={args.batch}, T={args.steps})")
    report = common.Report()

    _, _, _, JTr0 = rollout_gn(model, ws, contacts, settings, q0, v0, q0, tau_eq, base_ref, f_ext[:10], params, args.dt, mu, True)
    eps = 1e-6
    fd = np.zeros_like(params)
    for j in range(params.size):
        dp = np.zeros_like(params)
        dp[j] = eps
        cp, *_ = rollout_gn(model, ws, contacts, settings, q0, v0, q0, tau_eq, base_ref, f_ext[:10], params + dp, args.dt, mu, False)
        cm, *_ = rollout_gn(model, ws, contacts, settings, q0, v0, q0, tau_eq, base_ref, f_ext[:10], params - dp, args.dt, mu, False)
        fd[j] = (cp - cm) / (2.0 * eps)
    rel_err = float(np.linalg.norm(JTr0 - fd) / max(float(np.linalg.norm(fd)), 1e-12))
    report.check(rel_err < 1e-4, f"JVP gradient matches finite difference (rel err = {rel_err:.2e})")

    t_start = time.perf_counter()
    damping = 1e-2
    init_cost, init_slip, _, _ = rollout_gn(model, ws, contacts, settings, q0, v0, q0, tau_eq, base_ref, f_ext, params, args.dt, mu, False)
    cost = init_cost
    print(f"iter 0: cost = {cost:.4f}, peak_slip = {init_slip * 100:.1f}%")
    # --8<-- [start:lm_step]
    eye = np.eye(params.size)
    for it in range(1, args.iters + 1):
        _, _, JTJ, JTr = rollout_gn(model, ws, contacts, settings, q0, v0, q0, tau_eq, base_ref, f_ext, params, args.dt, mu, True)
        step = np.linalg.solve(JTJ + damping * (np.diag(np.diag(JTJ)) + eye), -JTr)
        cand = params + step
        cand_cost, cand_slip, _, _ = rollout_gn(model, ws, contacts, settings, q0, v0, q0, tau_eq, base_ref, f_ext, cand, args.dt, mu, False)
        if cand_cost < cost:
            params, cost = cand, cand_cost
            damping = max(damping * 0.3, 1e-6)
            print(f"iter {it}: cost = {cost:.4f}, peak_slip = {cand_slip * 100:.1f}% (accepted)")
        else:
            damping = min(damping * 5.0, 1e4)
            print(f"iter {it}: cost = {cost:.4f} (rejected, damping -> {damping:.1e})")
    # --8<-- [end:lm_step]
    elapsed_ms = (time.perf_counter() - t_start) * 1e3
    reduction = (init_cost - cost) / max(init_cost, 1e-12)
    report.check(reduction > 0.25, f"LM reduced objective by {reduction * 100:.1f}% in {elapsed_ms:.1f} ms")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
