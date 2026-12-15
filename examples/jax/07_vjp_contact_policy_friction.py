"""07. Reverse-mode BPTT policy learning on Unitree G1 balancing on one leg (JAX XLA FFI).

Trains a closed-loop MLP torque policy on a domain-randomized batch of floating-base Unitree G1
humanoids (29 DoF, 23 actuated joints) balancing on their left foot (6-D WRENCH contact at
`left_sole`) with per-robot functional `gravity=` overrides. Differentiates simultaneously
through `aj.Configuration`, `aj.constrained_step` (including exact 6-D contact-wrench gradients
dL/dlambda for Coulomb friction-cone + foot-moment penalties), and `aj.center_of_mass` inside
a single XLA-compiled `jax.lax.scan` rollout.
"""
from __future__ import annotations

import argparse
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
    print("JAX is not installed; skipping example 07.")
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


def init_policy_weights(nv: int, hidden: int, rng, device):
    nj = nv - 6
    in_dim = nj + nv + 3
    lim = 1.0 / np.sqrt(in_dim)
    w1 = jax.device_put(jnp.asarray(rng.uniform(-lim, lim, size=(hidden, in_dim))), device)
    b1 = jax.device_put(jnp.asarray(rng.uniform(-lim, lim, size=(hidden,))), device)
    w2 = jax.device_put(jnp.zeros((nj, hidden), dtype=jnp.float64), device)
    b2 = jax.device_put(jnp.zeros((nj,), dtype=jnp.float64), device)
    return (w1, b1, w2, b2)


def policy_forward(weights, q_joints, v, com_err):
    w1, b1, w2, b2 = weights
    x = jnp.concatenate([q_joints, 0.25 * v, 8.0 * com_err], axis=1)
    h = jnp.tanh(x @ w1.T + b1)
    return 0.35 * jnp.tanh(h @ w2.T + b2)


def make_bptt_fn(model, contacts, settings, q0, v0, grav_batch, tau_eq, kp, kd, target_com, dt, mu, f_scale, w_slip):
    B = q0.shape[0]
    steps = target_com.shape[0]
    zeros_base = jnp.zeros((B, 6), dtype=jnp.float64)

    def rollout_loss(weights):
        q_init = aj.Configuration.from_blocks(model, aj.SE3.from_value(q0[:, :7]), q0[:, 7:])

        def body(carry, target_t):
            q_cfg, v = carry
            com = aj.center_of_mass(model, q_cfg)
            com_err = com - target_t
            _, q_joints = q_cfg.blocks()
            q_target = q0[:, 7:] + policy_forward(weights, q_joints - q0[:, 7:], v, com_err)
            tau_j = tau_eq + kp * (q_target - q_joints) - kd * v[:, 6:]
            tau = jnp.concatenate([zeros_base, tau_j], axis=1)
            # --8<-- [start:vjp]
            q_next, v_next, lam = aj.constrained_step(
                model, contacts, q_cfg, v, tau, dt, settings=settings, gravity=grav_batch
            )
            # --8<-- [end:vjp]
            com_next = aj.center_of_mass(model, q_next)
            com_l = jnp.mean((com_next - target_t) ** 2)
            # --8<-- [start:friction]
            # 6-D foot wrench lambda = [mx, my, mz, fx, fy, fz] in LOCAL_WORLD_ALIGNED
            m = lam[:, :3] / (0.15 * f_scale)
            f = lam[:, 3:] / f_scale
            f_tan = jnp.sqrt(f[:, 0] ** 2 + f[:, 1] ** 2 + 1e-6)
            f_n = jnp.maximum(f[:, 2], 0.0)
            slip_ex = jnp.maximum(f_tan - 0.72 * mu * f_n, 0.0)
            tens_ex = jnp.maximum(-f[:, 2], 0.0)
            cone_l = jnp.mean(slip_ex ** 2 + 2.0 * tens_ex ** 2 + 0.05 * jnp.sum(m ** 2, axis=1))
            # --8<-- [end:friction]
            slip_r = jnp.mean(((f_tan > mu * f_n) | (f[:, 2] < 0.0)).astype(jnp.float64))
            return (q_next, v_next), (com_l, cone_l, slip_r)

        _, (com_ls, cone_ls, slip_rs) = jax.lax.scan(body, (q_init, v0), target_com)
        com_mean = jnp.mean(com_ls)
        total = 500.0 * com_mean + w_slip * jnp.mean(cone_ls)
        return total, (jnp.sqrt(com_mean), jnp.mean(slip_rs))

    return jax.jit(rollout_loss), jax.jit(jax.value_and_grad(rollout_loss, has_aux=True))


def main():
    jax.config.update("jax_enable_x64", True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--mu", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = common.pick_jax_device(jax, args.device)
    rng = np.random.default_rng(args.seed)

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
    grav_batch = jax.device_put(
        jnp.asarray(
            np.repeat(np.array([[0.0, 0.0, -9.81]]), args.batch, axis=0)
            + rng.uniform(-0.2, 0.2, size=(args.batch, 3))
        ),
        device,
    )
    # --8<-- [end:setup]

    q_stand = g1_single_leg_stance(model, sole_frame)
    tau_eq_np, kp_np, kd_np = static_equilibrium_and_gains(model, q_stand, sole_frame)
    f_scale = float(arti.total_mass(model) * (-model.gravity[2]))
    q0 = jax.device_put(jnp.asarray(np.repeat(q_stand[None], args.batch, axis=0)), device)
    v0 = jax.device_put(jnp.zeros((args.batch, model.nv), dtype=jnp.float64), device)
    tau_eq = jax.device_put(jnp.asarray(tau_eq_np[None, :]), device)
    kp = jax.device_put(jnp.asarray(kp_np[None, :]), device)
    kd = jax.device_put(jnp.asarray(kd_np[None, :]), device)

    q0_cfg = aj.Configuration.from_blocks(model, aj.SE3.from_value(q0[:, :7]), q0[:, 7:])
    com0 = jax.jit(lambda q_: aj.center_of_mass(model, q_))(q0_cfg)
    t_grid = jnp.linspace(0.0, 1.0, args.steps, dtype=jnp.float64)
    target_com = jnp.broadcast_to(com0[None, :, :], (args.steps, args.batch, 3))
    target_com = target_com.at[:, :, 1].add(0.03 * jnp.sin(np.pi * t_grid)[:, None])
    target_com = target_com.at[:, :, 2].add(-0.015 * jnp.sin(np.pi * t_grid)[:, None])

    print(f"07. VJP G1 single-leg balancing + friction cone (JAX {device.platform}, B={args.batch}, T={args.steps})")
    report = common.Report()

    # 1. Verify BPTT gradient (including 6-D wrench dL/dlambda) via directional FD
    fd_loss_fn, fd_val_grad = make_bptt_fn(
        model, contacts, settings, q0, v0, grav_batch, tau_eq, kp, kd, target_com[:6], args.dt, args.mu, f_scale, 1.0
    )
    fd_weights = tuple(
        jax.device_put(jnp.asarray(rng.uniform(-0.05, 0.05, size=w.shape)), device)
        for w in init_policy_weights(model.nv, 24, rng, device)
    )
    _, grads = fd_val_grad(fd_weights)
    dirs = tuple(jax.device_put(jnp.asarray(rng.standard_normal(w.shape)), device) for w in fd_weights)
    dir_norm = float(np.sqrt(sum(float(jnp.sum(d * d)) for d in dirs)))
    dirs = tuple(d / dir_norm for d in dirs)
    analytic = sum(float(jnp.sum(g * d)) for g, d in zip(grads, dirs))
    eps = 1e-7
    lp, _ = fd_loss_fn(tuple(p + eps * d for p, d in zip(fd_weights, dirs)))
    lm, _ = fd_loss_fn(tuple(p - eps * d for p, d in zip(fd_weights, dirs)))
    fd = (float(lp) - float(lm)) / (2.0 * eps)
    rel_err = abs(analytic - fd) / max(abs(fd), 1e-12)
    report.check(rel_err < 1e-4, f"BPTT gradient w/ 6-D wrench friction-cone penalty matches FD (rel err = {rel_err:.2e})")

    # 2. Train G1 balancing policy with Adam inside compiled BPTT loop
    weights = init_policy_weights(model.nv, 24, np.random.default_rng(args.seed), device)
    loss_fn, bptt_val_grad = make_bptt_fn(
        model, contacts, settings, q0, v0, grav_batch, tau_eq, kp, kd, target_com, args.dt, args.mu, f_scale, 40.0
    )
    init_loss_j, (init_com_j, init_slip_j) = loss_fn(weights)
    init_loss = float(init_loss_j)
    print(
        f"epoch  0: loss = {init_loss:.5f}, com_rmse = {float(init_com_j) * 100:.2f} cm, "
        f"slip = {float(init_slip_j) * 100:.1f}%"
    )

    # Warm up compilation
    _ = bptt_val_grad(weights)
    jax.block_until_ready(weights)

    m_opt = tuple(jnp.zeros_like(w) for w in weights)
    v_opt = tuple(jnp.zeros_like(w) for w in weights)
    lr, b1, b2, eps_a = 2e-2, 0.9, 0.999, 1e-8

    t0 = time.perf_counter()
    final_loss, final_slip = init_loss, float(init_slip_j)
    for ep in range(1, args.epochs + 1):
        (loss_j, (com_j, slip_j)), grads = bptt_val_grad(weights)
        m_opt = tuple(b1 * m + (1.0 - b1) * g for m, g in zip(m_opt, grads))
        v_opt = tuple(b2 * v + (1.0 - b2) * (g * g) for v, g in zip(v_opt, grads))
        weights = tuple(
            w - lr * (m / (1.0 - b1 ** ep)) / (jnp.sqrt(v / (1.0 - b2 ** ep)) + eps_a)
            for w, m, v in zip(weights, m_opt, v_opt)
        )
        final_loss, final_slip = float(loss_j), float(slip_j)
        if ep in (1, args.epochs // 2, args.epochs):
            print(
                f"epoch {ep:2d}: loss = {final_loss:.5f}, com_rmse = {float(com_j) * 100:.2f} cm, "
                f"slip = {final_slip * 100:.1f}%"
            )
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
