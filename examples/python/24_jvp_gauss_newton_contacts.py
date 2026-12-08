"""24. Forward-mode Gauss-Newton / Levenberg-Marquardt through contacts (constant memory).

Tunes a standing balance controller on a floating-base Go2 with four point contacts under periodic
external pushes using `torch.autograd.forward_ad` and `articulus.torch.tangent_group(k)`. All k
parameter tangents share one contact factorization per robot per step, and J^T J / J^T r are
accumulated on the fly with zero autograd tape (constant memory regardless of horizon length).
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
    import torch.autograd.forward_ad as fwad
    import articulus.torch as at
except ImportError:
    print("PyTorch is not installed; skipping example 24.")
    sys.exit(0)


def standing_go2(model):
    q = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    q[6] = 0.32
    for leg in ("FL", "FR", "RL", "RR"):
        q[common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q[common.coordinate_of(model, f"{leg}_calf")] = -1.50
    return q


def build_push_schedule(B, steps, num_bodies, base_body, device, dtype, rng):
    """Per-step external body wrenches: lateral pushes on the base."""
    f_ext = torch.zeros(steps, B, num_bodies, 6, device=device, dtype=dtype)
    # Apply a smooth push pulse in the middle of the rollout, different per robot
    t0, t1 = max(2, steps // 4), max(5, steps // 2)
    fx = torch.tensor(rng.uniform(-25.0, 25.0, size=(B,)), device=device, dtype=dtype)
    fy = torch.tensor(rng.uniform(-25.0, 25.0, size=(B,)), device=device, dtype=dtype)
    f_ext[t0:t1, :, base_body, 3] = fx
    f_ext[t0:t1, :, base_body, 4] = fy
    return f_ext


def rollout_gn(model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext, params, dt, mu,
               with_jvp=True):
    """Run T-step constrained rollout; when with_jvp=True, accumulate (cost, J^T J, J^T r) in
    forward mode with zero autograd tape using `at.tangent_group(k)`."""
    B = q0.shape[0]
    k = params.numel()
    steps = f_ext.shape[0]
    nv = model.nv
    nj = nv - 6
    device, dtype = params.device, params.dtype

    def controller(q_cfg, v, p):
        # p = [log_kp (nj), log_kd (nj), K_base (6)]
        kp = torch.exp(p[:nj]).clamp(1.0, 250.0)
        kd = torch.exp(p[nj:2 * nj]).clamp(0.1, 30.0)
        k_base = p[2 * nj:2 * nj + 6]
        base_pose, q_joints = q_cfg.blocks()
        v_joints = v[:, 6:]
        base_err = at.log6(base_ref, base_pose)  # (N, 6)
        # Distribute base posture correction across thigh/hip joints + joint PD
        tau_j = kp * (q_ref[:, 7:] - q_joints) - kd * v_joints
        tau_j = tau_j + base_err[:, 0:1] * k_base[0] + base_err[:, 1:2] * k_base[1]
        tau_j = tau_j + base_err[:, 3:4] * k_base[3] + base_err[:, 4:5] * k_base[4]
        tau_j = torch.tanh(tau_j / 35.0) * 35.0
        zeros_base = torch.zeros(v.shape[0], 6, device=device, dtype=dtype)
        return torch.cat([zeros_base, tau_j], dim=1)

    def step_residual(q_cfg, v, tau, lam, ref_base):
        base_pose, _ = q_cfg.blocks()
        base_err = at.log6(ref_base, base_pose) * 5.0
        vel_err = v[:, :6] * 0.5
        eff = tau[:, 6:] * 0.02
        lam3 = lam.view(lam.shape[0], -1, 3)
        tang = torch.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
        norm = lam3[..., 2].clamp(min=0.0)
        slip = torch.relu(tang - mu * norm) * 0.15
        return torch.cat([base_err, vel_err, eff, slip], dim=1)

    if not with_jvp:
        with torch.no_grad():
            q_cfg = at.Configuration.from_blocks(
                model, at.SE3.from_value(q0[:, :7].clone()), q0[:, 7:].clone()
            )
            v = v0.clone()
            total_cost = 0.0
            max_slip = 0.0
            for t in range(steps):
                tau = controller(q_cfg, v, params)
                q_cfg, v, lam = at.constrained_step(
                    model, contacts, q_cfg, v, tau, dt, settings=settings,
                    external_forces=f_ext[t], workspace=ws)
                r = step_residual(q_cfg, v, tau, lam, base_ref)
                total_cost += 0.5 * float((r * r).sum().item()) / (B * steps)
                lam3 = lam.view(B, -1, 3)
                tang = torch.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
                norm = lam3[..., 2].clamp(min=0.0)
                slip_frac = float((tang > mu * norm).float().mean().item())
                max_slip = max(max_slip, slip_frac)
        return total_cost, max_slip

    JTJ = torch.zeros(k, k, device=device, dtype=dtype)
    JTr = torch.zeros(k, device=device, dtype=dtype)
    total_cost = 0.0
    scale = 1.0 / (B * steps)

    # Repeat primal tensors k times for tangent_group(k): robot b's k tangents sit at b*k..b*k+k-1
    q0_g = q0.repeat_interleave(k, dim=0)
    v0_g = v0.repeat_interleave(k, dim=0)
    q_ref_g = q_ref.repeat_interleave(k, dim=0)
    base_ref_g = at.SE3.from_value(base_ref.value.repeat_interleave(k, dim=0))
    eye = torch.eye(k, device=device, dtype=dtype)
    # Parameter tangent for row (b*k + j) is unit vector e_j
    p_primal = params.unsqueeze(0).repeat(B * k, 1)
    p_tangent = eye.repeat(B, 1)

    with torch.no_grad(), fwad.dual_level(), at.tangent_group(k):
        q_d = at.Configuration.from_blocks(
            model,
            at.SE3.from_value(q0_g[:, :7]),
            fwad.make_dual(q0_g[:, 7:], torch.zeros(B * k, nj, device=device, dtype=dtype)),
        )
        v_d = fwad.make_dual(v0_g, torch.zeros(B * k, nv, device=device, dtype=dtype))
        p_d = fwad.make_dual(p_primal, p_tangent)

        for t in range(steps):
            kp = torch.exp(p_d[:, :nj]).clamp(1.0, 250.0)
            kd = torch.exp(p_d[:, nj:2 * nj]).clamp(0.1, 30.0)
            k_base = p_d[:, 2 * nj:2 * nj + 6]
            base_pose, q_joints = q_d.blocks()
            v_joints = v_d[:, 6:]
            base_err = at.log6(base_ref_g, base_pose)
            tau_j = kp * (q_ref_g[:, 7:] - q_joints) - kd * v_joints
            tau_j = tau_j + base_err[:, 0:1] * k_base[:, 0:1] + base_err[:, 1:2] * k_base[:, 1:2]
            tau_j = tau_j + base_err[:, 3:4] * k_base[:, 3:4] + base_err[:, 4:5] * k_base[:, 4:5]
            tau_j = torch.tanh(tau_j / 35.0) * 35.0
            zeros_base = torch.zeros(B * k, 6, device=device, dtype=dtype)
            tau_d = torch.cat([zeros_base, tau_j], dim=1)

            f_t = f_ext[t].repeat_interleave(k, dim=0)
            q_d, v_d, lam_d = at.constrained_step(
                model, contacts, q_d, v_d, tau_d, dt, settings=settings,
                external_forces=f_t, workspace=ws)

            r_d = step_residual(q_d, v_d, tau_d, lam_d, base_ref_g)
            r_all, dr_all = fwad.unpack_dual(r_d)
            m = r_all.shape[1]
            r = r_all.view(B, k, m)[:, 0, :]       # (B, m)
            dr = dr_all.view(B, k, m)              # (B, k, m)
            total_cost += 0.5 * float((r * r).sum().item()) * scale
            JTJ += torch.einsum("bkm,bjm->kj", dr, dr) * scale
            JTr += torch.einsum("bkm,bm->k", dr, r) * scale

    return total_cost, JTJ, JTr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64
    rng = np.random.default_rng(args.seed)

    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    ws = at.make_workspace(model, args.batch, device=device)

    q_stand = standing_go2(model)
    q0 = torch.tensor(np.repeat(q_stand[None], args.batch, axis=0), device=device, dtype=dtype)
    v0 = torch.zeros(args.batch, model.nv, device=device, dtype=dtype)
    q_ref = q0.clone()
    base_ref = at.SE3.from_value(q0[:, :7].clone())
    base_body = model.body_index("base")
    f_ext = build_push_schedule(args.batch, args.steps, model.num_bodies, base_body, device, dtype, rng)

    nj = model.nv - 6
    params = torch.cat([
        torch.full((nj,), np.log(20.0), device=device, dtype=dtype),
        torch.full((nj,), np.log(1.5), device=device, dtype=dtype),
        torch.zeros(6, device=device, dtype=dtype),
    ])
    mu = 0.4

    print(f"24. JVP Gauss-Newton through contacts ({device})")
    report = common.Report()

    # 1. Verify J^T r against finite differences on a short rollout
    cost0, JTJ0, JTr0 = rollout_gn(
        model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext[:10], params, args.dt, mu, True
    )
    eps = 1e-6
    fd_grad = torch.zeros_like(params)
    for j in range(params.numel()):
        dp = torch.zeros_like(params)
        dp[j] = eps
        cp, _ = rollout_gn(
            model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext[:10], params + dp, args.dt, mu, False
        )
        cm, _ = rollout_gn(
            model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext[:10], params - dp, args.dt, mu, False
        )
        fd_grad[j] = (cp - cm) / (2.0 * eps)
    rel_err = float((JTr0 - fd_grad).norm().item() / max(float(fd_grad.norm().item()), 1e-12))
    report.check(rel_err < 1e-4, f"JVP gradient matches finite difference (rel err = {rel_err:.2e})")

    # 2. Run Levenberg-Marquardt
    t_start = time.perf_counter()
    damping = 1e-2
    init_cost, init_slip = rollout_gn(
        model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext, params, args.dt, mu, False
    )
    cost = init_cost
    print(f"iter 0: cost = {cost:.4f}, peak_slip = {init_slip * 100:.1f}%")
    eye = torch.eye(params.numel(), device=device, dtype=dtype)
    for it in range(1, args.iters + 1):
        c, JTJ, JTr = rollout_gn(
            model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext, params, args.dt, mu, True
        )
        step = torch.linalg.solve(JTJ + damping * (torch.diag(torch.diag(JTJ)) + eye), -JTr)
        cand = params + step
        cand_cost, cand_slip = rollout_gn(
            model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext, cand, args.dt, mu, False
        )
        if cand_cost < cost:
            params, cost = cand, cand_cost
            damping = max(damping * 0.3, 1e-6)
            print(f"iter {it}: cost = {cost:.4f}, peak_slip = {cand_slip * 100:.1f}% (accepted)")
        else:
            damping = min(damping * 5.0, 1e4)
            print(f"iter {it}: cost = {cost:.4f} (rejected, damping -> {damping:.1e})")
    elapsed = time.perf_counter() - t_start
    reduction = (init_cost - cost) / max(init_cost, 1e-12)
    report.check(reduction > 0.25, f"LM reduced objective by {reduction * 100:.1f}% in {elapsed:.2f}s")

    # 3. Constant-memory horizon check on CUDA (no autograd tape!)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        rollout_gn(model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_ext, params, args.dt, mu, True)
        mem_short = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        f_long = torch.cat([f_ext, f_ext, f_ext, f_ext], dim=0)
        torch.cuda.reset_peak_memory_stats(device)
        rollout_gn(model, contacts, settings, ws, q0, v0, q_ref, base_ref, f_long, params, args.dt, mu, True)
        mem_long = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        ratio = mem_long / max(mem_short, 1e-6)
        report.check(
            ratio < 1.25,
            f"constant VRAM across 4x horizon ({mem_short:.1f} MB vs {mem_long:.1f} MB, ratio {ratio:.2f}x)",
        )

    sys.exit(report.finish())


if __name__ == "__main__":
    main()
