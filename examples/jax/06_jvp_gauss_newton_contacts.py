"""06. Forward-mode Gauss-Newton / Levenberg-Marquardt through contacts in JAX (`vmap(jvp)` + `lax.scan`).

Tunes a standing balance controller on a floating-base Go2 with four point contacts under periodic
external pushes using per-step `jax.vmap(jax.jvp(...))` through `aj.constrained_step` inside
`jax.lax.scan`. Because primals are unbatched (`bdim=None`) while all k parameter tangents are
batched (`bdim=0`), `articulus.jax` automatically lowers each step to Articulus's multi-tangent
`TangentGroup(k)` FFI kernel (one contact factorization per robot per step), accumulating J^T J
and J^T r on the fly in the scan carry with O(1) memory in horizon length T.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

import articulus as arti
import common

try:
    import jax
    import jax.numpy as jnp
    import articulus.jax as aj
except ImportError:
    print("JAX is not installed; skipping example 06.")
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


def build_push_schedule(B, steps, num_bodies, base_body, rng):
    f_ext = np.zeros((steps, B, num_bodies, 6), dtype=np.float64)
    t0, t1 = max(2, steps // 4), max(5, steps // 2)
    fx = rng.uniform(-45.0, 45.0, size=(B,))
    fy = rng.uniform(-45.0, 45.0, size=(B,))
    f_ext[t0:t1, :, base_body, 3] = fx
    f_ext[t0:t1, :, base_body, 4] = fy
    return f_ext


def make_rollout_fns(model, contacts, settings, q0, v0, q_ref_seq, tau_eq, base_ref, f_ext, k, dt, mu, threads=1):
    B = q0.shape[0]
    steps = f_ext.shape[0]
    nj = model.nv - 6
    scale = 1.0 / (B * steps)
    zeros_base = jnp.zeros((B, 6), dtype=jnp.float64)

    def step_residual(q_cfg, v, tau, lam):
        base_pose, _ = q_cfg.blocks()
        base_err = aj.log6(base_ref, base_pose) * 5.0
        vel_err = v[:, :6] * 0.5
        eff = (tau[:, 6:] - tau_eq) * 0.02
        lam3 = lam.reshape(B, -1, 3)
        tang = jnp.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
        norm = jnp.maximum(lam3[..., 2], 0.0)
        slip = jnp.maximum(tang - mu * norm, 0.0) * 0.35
        return jnp.concatenate([base_err, vel_err, eff, slip], axis=1)

    def one_step(q_cfg, v, params, q_ref_t, f_t):
        kp = jnp.clip(jnp.exp(params[:nj]), 1.0, 250.0)
        kd = jnp.clip(jnp.exp(params[nj:2 * nj]), 0.1, 30.0)
        k_base = params[2 * nj:2 * nj + 6]
        base_pose, q_joints = q_cfg.blocks()
        base_err = aj.log6(base_ref, base_pose)
        tau_j = tau_eq + kp * (q_ref_t[:, 7:] - q_joints) - kd * v[:, 6:]
        tau_j = tau_j + base_err[:, 0:1] * k_base[0] + base_err[:, 1:2] * k_base[1]
        tau_j = tau_j + base_err[:, 3:4] * k_base[3] + base_err[:, 4:5] * k_base[4]
        tau_j = jnp.tanh(tau_j / 35.0) * 35.0
        tau = jnp.concatenate([zeros_base, tau_j], axis=1)
        q_next, v_next, lam = aj.constrained_step(
            model, contacts, q_cfg, v, tau, dt, settings=settings, external_forces=f_t, threads=threads
        )
        r = step_residual(q_next, v_next, tau, lam)
        return q_next, v_next, r, lam

    @jax.jit
    def primal_fn(params):
        q_init = aj.Configuration.from_blocks(model, aj.SE3.from_value(q0[:, :7]), q0[:, 7:])

        def body(carry, inputs):
            q_cfg, v, total_cost, max_slip = carry
            q_ref_t, f_t = inputs
            q_next, v_next, r, lam = one_step(q_cfg, v, params, q_ref_t, f_t)
            lam3 = lam.reshape(B, -1, 3)
            tang = jnp.sqrt(lam3[..., 0] ** 2 + lam3[..., 1] ** 2 + 1e-8)
            norm = jnp.maximum(lam3[..., 2], 0.0)
            slip_frac = jnp.mean((tang > mu * norm).astype(jnp.float64))
            return (q_next, v_next, total_cost + 0.5 * jnp.sum(r * r) * scale, jnp.maximum(max_slip, slip_frac)), None

        (_, _, total_cost, max_slip), _ = jax.lax.scan(
            body, (q_init, v0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)), (q_ref_seq, f_ext)
        )
        return total_cost, max_slip

    # --8<-- [start:jvp_step]
    eye_k = jnp.eye(k, dtype=jnp.float64)
    zero_val = jnp.zeros((B, 7), dtype=jnp.float64)

    @jax.jit
    def jvp_fn(params):
        q_init = aj.Configuration.from_blocks(model, aj.SE3.from_value(q0[:, :7]), q0[:, 7:])
        dq_base0 = jnp.zeros((k, B, 6), dtype=jnp.float64)
        dq_j0 = jnp.zeros((k, B, nj), dtype=jnp.float64)
        dv0 = jnp.zeros((k, B, model.nv), dtype=jnp.float64)
        init_carry = (
            q_init, v0, dq_base0, dq_j0, dv0,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.zeros((k, k), dtype=jnp.float64),
            jnp.zeros((k,), dtype=jnp.float64),
        )

        def body(carry, inputs):
            q_cfg, v, dq_base, dq_j, dv, total_cost, JTJ, JTr = carry
            q_ref_t, f_t = inputs

            def step_primal(q_c, vel, p):
                qn, vn, r, _ = one_step(q_c, vel, p, q_ref_t, f_t)
                return qn, vn, r

            def single_jvp(dq_b_i, dq_j_i, dv_i, dp_i):
                dq_cfg_i = aj.Configuration.from_blocks(model, aj.SE3(zero_val, dq_b_i), dq_j_i)
                return jax.jvp(step_primal, (q_cfg, v, params), (dq_cfg_i, dv_i, dp_i))

            # Unbatched primals + k-batched tangents -> lowers to multi-tangent TangentGroup(k) FFI!
            (q_next, v_next, r), (dq_next_cfg, dv_next, dr) = jax.vmap(
                single_jvp, in_axes=(0, 0, 0, 0), out_axes=(None, 0)
            )(dq_base, dq_j, dv, eye_k)

            dq_next_base, dq_next_j = dq_next_cfg.blocks()
            total_cost = total_cost + 0.5 * jnp.sum(r * r) * scale
            JTJ = JTJ + jnp.einsum("kbm,jbm->kj", dr, dr) * scale
            JTr = JTr + jnp.einsum("kbm,bm->k", dr, r) * scale
            return (q_next, v_next, dq_next_base.carrier, dq_next_j, dv_next, total_cost, JTJ, JTr), None

        (_, _, _, _, _, total_cost, JTJ, JTr), _ = jax.lax.scan(body, init_carry, (q_ref_seq, f_ext))
        return total_cost, JTJ, JTr
    # --8<-- [end:jvp_step]

    return primal_fn, jvp_fn


def main():
    jax.config.update("jax_enable_x64", True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = common.pick_jax_device(jax, args.device)
    hw = os.cpu_count() or 1
    num_threads = args.threads if args.threads > 0 else min(hw, args.batch)
    if device.platform != "cpu":
        num_threads = 1
    rng = np.random.default_rng(args.seed)

    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)

    q_stand = standing_go2(model)
    tau_eq = jax.device_put(jnp.asarray(static_equilibrium_torques(model, q_stand, feet)[None, :]), device)
    q0_np = np.repeat(q_stand[None], args.batch, axis=0)
    q0 = jax.device_put(jnp.asarray(q0_np), device)
    v0 = jax.device_put(jnp.zeros((args.batch, model.nv), dtype=jnp.float64), device)
    base_ref = aj.SE3.from_value(q0[:, :7])

    thigh_j = [common.coordinate_of(model, f"{l}_thigh") - 7 for l in ("FL", "FR", "RL", "RR")]
    calf_j = [common.coordinate_of(model, f"{l}_calf") - 7 for l in ("FL", "FR", "RL", "RR")]
    def build_q_ref_seq(num_steps: int):
        seq = np.repeat(q0_np[None], num_steps, axis=0)
        for t in range(num_steps):
            sq = 0.16 * (np.sin(np.pi * t / num_steps) ** 2)
            for j in thigh_j:
                seq[t, :, 7 + j] += sq
            for j in calf_j:
                seq[t, :, 7 + j] -= 2.0 * sq
        return jax.device_put(jnp.asarray(seq), device)

    q_ref_seq = build_q_ref_seq(args.steps)

    base_body = model.body_index("base")
    f_ext = jax.device_put(
        jnp.asarray(build_push_schedule(args.batch, args.steps, model.num_bodies, base_body, rng)),
        device,
    )

    nj = model.nv - 6
    params = jax.device_put(
        jnp.concatenate([
            jnp.full((nj,), np.log(8.0), dtype=jnp.float64),
            jnp.full((nj,), np.log(0.5), dtype=jnp.float64),
            jnp.zeros((6,), dtype=jnp.float64),
        ]),
        device,
    )
    k = int(params.size)
    mu = 0.6

    mode_str = f"cpu, {num_threads}T" if device.platform == "cpu" else device.platform
    print(f"06. JVP Gauss-Newton through contacts (JAX {mode_str}, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Verify J^T r against finite differences on a short rollout
    fd_steps = min(10, args.steps)
    fd_primal, fd_jvp = make_rollout_fns(
        model, contacts, settings, q0, v0, build_q_ref_seq(fd_steps), tau_eq, base_ref, f_ext[:fd_steps], k, args.dt, mu, threads=num_threads
    )
    _, _, JTr0 = fd_jvp(params)
    eps = 1e-6
    fd_grad = np.zeros(k, dtype=np.float64)
    for j in range(k):
        cp, _ = fd_primal(params.at[j].add(eps))
        cm, _ = fd_primal(params.at[j].add(-eps))
        fd_grad[j] = (float(cp) - float(cm)) / (2.0 * eps)
    JTr0_np = np.asarray(JTr0)
    rel_err = float(np.linalg.norm(JTr0_np - fd_grad) / max(np.linalg.norm(fd_grad), 1e-12))
    report.check(rel_err < 1e-4, f"JVP gradient matches finite difference (rel err = {rel_err:.2e})")

    # 2. Run Levenberg-Marquardt
    primal_fn, jvp_fn = make_rollout_fns(
        model, contacts, settings, q0, v0, q_ref_seq, tau_eq, base_ref, f_ext, k, args.dt, mu, threads=num_threads
    )
    # Warm up compilation
    init_cost_j, init_slip_j = primal_fn(params)
    _, _, _ = jvp_fn(params)
    jax.block_until_ready(init_cost_j)

    t_start = time.perf_counter()
    damping = 1e-2
    init_cost, init_slip = float(init_cost_j), float(init_slip_j)
    cost = init_cost
    print(f"iter 0: cost = {cost:.4f}, peak_slip = {init_slip * 100:.1f}%")
    # --8<-- [start:lm_step]
    eye = jnp.eye(k, dtype=jnp.float64)
    for it in range(1, args.iters + 1):
        _, JTJ, JTr = jvp_fn(params)
        step = jnp.linalg.solve(JTJ + damping * (jnp.diag(jnp.diag(JTJ)) + eye), -JTr)
        cand = params + step
        cand_cost_j, cand_slip_j = primal_fn(cand)
        cand_cost, cand_slip = float(cand_cost_j), float(cand_slip_j)
        if cand_cost < cost:
            params, cost = cand, cand_cost
            damping = max(damping * 0.3, 1e-6)
            print(f"iter {it}: cost = {cost:.4f}, peak_slip = {cand_slip * 100:.1f}% (accepted)")
        else:
            damping = min(damping * 5.0, 1e4)
            print(f"iter {it}: cost = {cost:.4f} (rejected, damping -> {damping:.1e})")
    # --8<-- [end:lm_step]
    elapsed = time.perf_counter() - t_start
    reduction = (init_cost - cost) / max(init_cost, 1e-12)
    report.check(reduction > 0.25, f"LM reduced objective by {reduction * 100:.1f}% in {elapsed:.2f}s")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
