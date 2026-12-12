"""06. Forward-mode Gauss-Newton / Levenberg-Marquardt through contacts (constant memory).

Tunes a standing balance controller on a floating-base Go2 with four point contacts under periodic
external pushes using `torch.autograd.forward_ad` and `articulus.torch.tangent_group(k)`. All k
parameter tangents share one contact factorization per robot per step, and J^T J / J^T r are
accumulated on the fly with zero autograd tape (constant memory regardless of horizon length).
On CUDA, the entire T-step JVP rollout is captured once via `at.cuda_graph` to eliminate Python
and kernel-launch overhead.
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
    print("PyTorch is not installed; skipping example 06.")
    sys.exit(0)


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


def build_push_schedule(B, steps, num_bodies, base_body, device, dtype, rng):
    """Per-step external body wrenches: lateral pushes on the base."""
    f_ext = torch.zeros(steps, B, num_bodies, 6, device=device, dtype=dtype)
    t0, t1 = max(2, steps // 4), max(5, steps // 2)
    fx = torch.tensor(rng.uniform(-45.0, 45.0, size=(B,)), device=device, dtype=dtype)
    fy = torch.tensor(rng.uniform(-45.0, 45.0, size=(B,)), device=device, dtype=dtype)
    f_ext[t0:t1, :, base_body, 3] = fx
    f_ext[t0:t1, :, base_body, 4] = fy
    return f_ext


def make_rollout_fns(model, contacts, settings, ws, q0, v0, q_ref, tau_eq_t, base_ref, f_ext, k, dt, mu):
    """Build pure-tensor primal and JVP rollout functions suitable for `at.cuda_graph` capture."""
    B = q0.shape[0]
    steps = f_ext.shape[0]
    nv = model.nv
    nj = nv - 6
    device, dtype = q0.device, q0.dtype
    scale = 1.0 / (B * steps)

    # Pre-expanded constant tensors for tangent_group(k)
    q0_g = q0.repeat_interleave(k, dim=0)
    v0_g = v0.repeat_interleave(k, dim=0)
    thigh_j = [common.coordinate_of(model, f"{l}_thigh") - 7 for l in ("FL", "FR", "RL", "RR")]
    calf_j = [common.coordinate_of(model, f"{l}_calf") - 7 for l in ("FL", "FR", "RL", "RR")]
    q_ref_seq = q_ref.unsqueeze(0).repeat(steps, 1, 1)
    for t in range(steps):
        sq = 0.16 * (np.sin(np.pi * t / steps) ** 2)
        for j in thigh_j:
            q_ref_seq[t, :, 7 + j] += sq
        for j in calf_j:
            q_ref_seq[t, :, 7 + j] -= 2.0 * sq
    q_ref_g_seq = q_ref_seq.repeat_interleave(k, dim=1)
    base_ref_g = at.SE3.from_value(base_ref.value.repeat_interleave(k, dim=0))
    p_tangent = torch.eye(k, device=device, dtype=dtype).repeat(B, 1)
    zeros_base_primal = torch.zeros(B, 6, device=device, dtype=dtype)
    zeros_base_jvp = torch.zeros(B * k, 6, device=device, dtype=dtype)
    zero_dq_j = torch.zeros(B * k, nj, device=device, dtype=dtype)
    zero_dv = torch.zeros(B * k, nv, device=device, dtype=dtype)

    def step_residual(q_cfg, v, tau, lam, ref_base):
        base_pose, _ = q_cfg.blocks()
        base_err = at.log6(ref_base, base_pose) * 5.0
        vel_err = v[:, :6] * 0.5
        eff = (tau[:, 6:] - tau_eq_t) * 0.02
        lam3 = lam.view(lam.shape[0], -1, 3)
        tang = torch.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
        norm = lam3[..., 2].clamp(min=0.0)
        slip = torch.relu(tang - mu * norm) * 0.35
        return torch.cat([base_err, vel_err, eff, slip], dim=1)

    def primal_rollout(params):
        with torch.no_grad():
            kp = torch.exp(params[:nj]).clamp(1.0, 250.0)
            kd = torch.exp(params[nj:2 * nj]).clamp(0.1, 30.0)
            k_base = params[2 * nj:2 * nj + 6]
            q_cfg = at.Configuration.from_blocks(
                model, at.SE3.from_value(q0[:, :7]), q0[:, 7:]
            )
            v = v0
            total_cost = torch.zeros((), device=device, dtype=dtype)
            max_slip = torch.zeros((), device=device, dtype=dtype)
            for t in range(steps):
                base_pose, q_joints = q_cfg.blocks()
                base_err = at.log6(base_ref, base_pose)
                tau_j = tau_eq_t + kp * (q_ref_seq[t, :, 7:] - q_joints) - kd * v[:, 6:]
                tau_j = tau_j + base_err[:, 0:1] * k_base[0] + base_err[:, 1:2] * k_base[1]
                tau_j = tau_j + base_err[:, 3:4] * k_base[3] + base_err[:, 4:5] * k_base[4]
                tau_j = torch.tanh(tau_j / 35.0) * 35.0
                tau = torch.cat([zeros_base_primal, tau_j], dim=1)
                q_cfg, v, lam = at.constrained_step(
                    model, contacts, q_cfg, v, tau, dt, settings=settings,
                    external_forces=f_ext[t], workspace=ws,
                )
                r = step_residual(q_cfg, v, tau, lam, base_ref)
                total_cost = total_cost + 0.5 * (r * r).sum() * scale
                lam3 = lam.view(B, -1, 3)
                tang = torch.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
                norm = lam3[..., 2].clamp(min=0.0)
                slip_frac = (tang > mu * norm).to(dtype).mean()
                max_slip = torch.maximum(max_slip, slip_frac)
        return total_cost, max_slip

    def jvp_rollout(params):
        JTJ = torch.zeros(k, k, device=device, dtype=dtype)
        JTr = torch.zeros(k, device=device, dtype=dtype)
        total_cost = torch.zeros((), device=device, dtype=dtype)
        p_primal = params.unsqueeze(0).repeat(B * k, 1)

        # --8<-- [start:jvp_step]
        with torch.no_grad(), fwad.dual_level(), at.tangent_group(k):
            q_d = at.Configuration.from_blocks(
                model,
                at.SE3.from_value(q0_g[:, :7]),
                fwad.make_dual(q0_g[:, 7:], zero_dq_j),
            )
            v_d = fwad.make_dual(v0_g, zero_dv)
            p_d = fwad.make_dual(p_primal, p_tangent)

            for t in range(steps):
                kp = torch.exp(p_d[:, :nj]).clamp(1.0, 250.0)
                kd = torch.exp(p_d[:, nj:2 * nj]).clamp(0.1, 30.0)
                k_base = p_d[:, 2 * nj:2 * nj + 6]
                base_pose, q_joints = q_d.blocks()
                base_err = at.log6(base_ref_g, base_pose)
                tau_j = tau_eq_t + kp * (q_ref_g_seq[t, :, 7:] - q_joints) - kd * v_d[:, 6:]
                tau_j = tau_j + base_err[:, 0:1] * k_base[:, 0:1] + base_err[:, 1:2] * k_base[:, 1:2]
                tau_j = tau_j + base_err[:, 3:4] * k_base[:, 3:4] + base_err[:, 4:5] * k_base[:, 4:5]
                tau_j = torch.tanh(tau_j / 35.0) * 35.0
                tau_d = torch.cat([zeros_base_jvp, tau_j], dim=1)

                q_d, v_d, lam_d = at.constrained_step(
                    model, contacts, q_d, v_d, tau_d, dt, settings=settings,
                    external_forces=f_ext[t].repeat_interleave(k, dim=0), workspace=ws,
                )

                r_d = step_residual(q_d, v_d, tau_d, lam_d, base_ref_g)
                r_all, dr_all = fwad.unpack_dual(r_d)
                m = r_all.shape[1]
                r = r_all.view(B, k, m)[:, 0, :]       # (B, m)
                dr = dr_all.view(B, k, m)              # (B, k, m)
                total_cost = total_cost + 0.5 * (r * r).sum() * scale
                JTJ = JTJ + torch.einsum("bkm,bjm->kj", dr, dr) * scale
                JTr = JTr + torch.einsum("bkm,bm->k", dr, r) * scale
        # --8<-- [end:jvp_step]

        return total_cost, JTJ, JTr

    return primal_rollout, jvp_rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--dt", type=float, default=0.005)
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

    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    ws = at.make_workspace(model, args.batch, device=device)

    q_stand = standing_go2(model)
    tau_eq_t = torch.tensor(static_equilibrium_torques(model, q_stand, feet)[None, :], device=device, dtype=dtype)
    q0 = torch.tensor(np.repeat(q_stand[None], args.batch, axis=0), device=device, dtype=dtype)
    v0 = torch.zeros(args.batch, model.nv, device=device, dtype=dtype)
    q_ref = q0.clone()
    base_ref = at.SE3.from_value(q0[:, :7].clone())
    base_body = model.body_index("base")
    f_ext = build_push_schedule(args.batch, args.steps, model.num_bodies, base_body, device, dtype, rng)

    nj = model.nv - 6
    params = torch.cat([
        torch.full((nj,), np.log(8.0), device=device, dtype=dtype),
        torch.full((nj,), np.log(0.5), device=device, dtype=dtype),
        torch.zeros(6, device=device, dtype=dtype),
    ])
    k = params.numel()
    mu = 0.6

    mode = "cuda + cuda_graph" if use_graph else str(device)
    print(f"06. JVP Gauss-Newton through contacts ({mode}, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Verify J^T r against finite differences on a short rollout
    fd_primal, fd_jvp = make_rollout_fns(
        model, contacts, settings, ws, q0, v0, q_ref, tau_eq_t, base_ref, f_ext[:10], k, args.dt, mu
    )
    _, _, JTr0 = fd_jvp(params)
    eps = 1e-6
    fd_grad = torch.zeros_like(params)
    for j in range(k):
        dp = torch.zeros_like(params)
        dp[j] = eps
        cp, _ = fd_primal(params + dp)
        cm, _ = fd_primal(params - dp)
        fd_grad[j] = (cp - cm) / (2.0 * eps)
    rel_err = float((JTr0 - fd_grad).norm().item() / max(float(fd_grad.norm().item()), 1e-12))
    report.check(rel_err < 1e-4, f"JVP gradient matches finite difference (rel err = {rel_err:.2e})")

    # 2. Capture CUDA graphs (when on CUDA) and run Levenberg-Marquardt
    primal_fn, jvp_fn = make_rollout_fns(
        model, contacts, settings, ws, q0, v0, q_ref, tau_eq_t, base_ref, f_ext, k, args.dt, mu
    )
    if use_graph:
        primal_run = at.cuda_graph(primal_fn, params)
        jvp_run = at.cuda_graph(jvp_fn, params)
    else:
        primal_run, jvp_run = primal_fn, jvp_fn

    if use_cuda:
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    damping = 1e-2
    init_cost_t, init_slip_t = primal_run(params)
    init_cost, init_slip = float(init_cost_t.item()), float(init_slip_t.item())
    cost = init_cost
    print(f"iter 0: cost = {cost:.4f}, peak_slip = {init_slip * 100:.1f}%")
    # --8<-- [start:lm_step]
    eye = torch.eye(k, device=device, dtype=dtype)
    for it in range(1, args.iters + 1):
        _, JTJ, JTr = jvp_run(params)
        step = torch.linalg.solve(JTJ + damping * (torch.diag(torch.diag(JTJ)) + eye), -JTr)
        cand = params + step
        cand_cost_t, cand_slip_t = primal_run(cand)
        cand_cost, cand_slip = float(cand_cost_t.item()), float(cand_slip_t.item())
        if cand_cost < cost:
            params, cost = cand, cand_cost
            damping = max(damping * 0.3, 1e-6)
            print(f"iter {it}: cost = {cost:.4f}, peak_slip = {cand_slip * 100:.1f}% (accepted)")
        else:
            damping = min(damping * 5.0, 1e4)
            print(f"iter {it}: cost = {cost:.4f} (rejected, damping -> {damping:.1e})")
    # --8<-- [end:lm_step]
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_start
    reduction = (init_cost - cost) / max(init_cost, 1e-12)
    report.check(reduction > 0.25, f"LM reduced objective by {reduction * 100:.1f}% in {elapsed:.2f}s")

    # 3. Constant-memory horizon check on CUDA (no autograd tape!)
    if use_cuda:
        base_short = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        jvp_fn(params)
        mem_short = (torch.cuda.max_memory_allocated(device) - base_short) / (1024 * 1024)
        f_long = torch.cat([f_ext, f_ext, f_ext, f_ext], dim=0)
        _, jvp_long = make_rollout_fns(
            model, contacts, settings, ws, q0, v0, q_ref, tau_eq_t, base_ref, f_long, k, args.dt, mu
        )
        base_long = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        jvp_long(params)
        mem_long = (torch.cuda.max_memory_allocated(device) - base_long) / (1024 * 1024)
        ratio = mem_long / max(mem_short, 1e-6)
        report.check(
            ratio < 1.25,
            f"constant VRAM across 4x horizon ({mem_short:.1f} MB vs {mem_long:.1f} MB, ratio {ratio:.2f}x)",
        )

    sys.exit(report.finish())


if __name__ == "__main__":
    main()
