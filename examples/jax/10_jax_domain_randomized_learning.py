"""10. Backpropagation through time with domain randomization in JAX (`articulus.jax`).

A batch of Pandas — each with its own masses, inertias, gravity, armature, damping, and friction
passed as pure functional keyword arguments — learns open-loop torques to track a smooth 3-D
sinusoidal end-effector trajectory while closing the gripper, fused inside `jax.lax.scan`.

Also demonstrates:
  - shared model parameters (`model.with_armature/damping/friction`)
  - forward-mode `jax.jvp` agreement with reverse-mode `jax.grad`
  - floating-base Go2 differentiation through `aj.Configuration`, `aj.SE3`, `aj.log6`, and `aj.center_of_mass`
  - domain-randomized floating-base Go2 batch rollout through `aj.constrained_step`
  - differentiating through `aj.frame_jacobian`
"""
from __future__ import annotations

import gc
import sys

import numpy as np

from common import Report, default_frame, load_robot, parse_args, pick_jax_device

try:
    import jax
    import jax.numpy as jnp
    import articulus as arti
    import articulus.jax as aj
except ImportError:
    print("JAX is not installed: skipping this example.")
    sys.exit(0)


def nominal_inertias(model):
    bodies = range(model.num_bodies)
    return (
        np.array([model.inertia(body).mass for body in bodies], dtype=np.float64),
        np.array([model.inertia(body).com for body in bodies], dtype=np.float64),
        np.array([model.inertia(body).inertia_com for body in bodies], dtype=np.float64),
    )


# --8<-- [start:randomize]
def sample_params(model, count, rng, device):
    """Sample per-robot domain-randomization parameters as pure JAX arrays (batch first)."""
    mass, com, inertia_com = nominal_inertias(model)
    scale = rng.uniform(0.8, 1.2, (count, model.num_bodies))
    return dict(
        mass=jax.device_put(jnp.asarray(scale * mass), device),
        com=jax.device_put(jnp.asarray(np.broadcast_to(com, (count, *com.shape)).copy()), device),
        inertia_com=jax.device_put(jnp.asarray(scale[..., None, None] * inertia_com), device),
        gravity=jax.device_put(
            jnp.asarray(
                np.column_stack([
                    rng.uniform(-0.3, 0.3, count),
                    rng.uniform(-0.3, 0.3, count),
                    rng.uniform(-10.2, -9.4, count),
                ])
            ),
            device,
        ),
        armature=jax.device_put(jnp.asarray(rng.uniform(0.01, 0.1, (count, model.nv))), device),
        damping=jax.device_put(jnp.asarray(rng.uniform(0.5, 2.0, (count, model.nv))), device),
        friction=jax.device_put(jnp.asarray(rng.uniform(0.05, 0.2, (count, model.nv))), device),
        friction_velocity=jax.device_put(jnp.full((count, model.nv), 0.2, dtype=jnp.float64), device),
    )
# --8<-- [end:randomize]


def main():
    jax.config.update("jax_enable_x64", True)

    args = parse_args(
        "Backpropagate through time on a batch of randomized robots (JAX).",
        robots=("panda",),
        options=[
            ("seed", int, 3, "random seed"),
            ("batch", int, 64, "robots, each with its own parameters"),
            ("rollout-steps", int, 48, "dynamics steps per rollout"),
            ("dt", float, 0.025, "integration time step [s]"),
            ("epochs", int, 120, "Adam epochs"),
            ("lr", float, 0.7, "Adam learning rate on the torques [N m]"),
            ("device", str, "auto", "cpu, gpu, or auto"),
        ],
    )
    report = Report()
    rng = np.random.default_rng(args.seed)
    device = pick_jax_device(jax, args.device)

    model = load_robot(args.robot, False).model
    nv, count = model.nv, args.batch
    frame = model.frame_index(default_frame(args.robot))
    print(f"{args.robot} (JAX {device.platform}): nv={nv}, {count} robots, {args.rollout_steps} steps")

    dr_params = sample_params(model, count, rng, device)

    q0_np = np.repeat((0.5 * (model.lower_q_limits + model.upper_q_limits))[None, :], count, axis=0)
    q0_np[:, :7] += rng.uniform(-0.1, 0.1, (count, 7))
    q0_np[:, 7:] = 0.04
    q0 = jax.device_put(jnp.asarray(q0_np), device)

    _, start = jax.jit(lambda q_: aj.frame_placement(model, q_, frame))(q0)
    t_grid = jnp.linspace(0.0, 1.0, args.rollout_steps, dtype=jnp.float64)
    env = jnp.sin(jnp.pi * t_grid)
    target_traj = jnp.broadcast_to(start[None, :, :], (args.rollout_steps, count, 3))
    target_traj = target_traj.at[:, :, 1].add(0.16 * (jnp.sin(2.0 * jnp.pi * t_grid) * env)[:, None])
    target_traj = target_traj.at[:, :, 2].add(0.10 * (env ** 2)[:, None])
    grip_traj = 0.04 - 0.035 * t_grid

    tau_scale = jax.device_put(jnp.where(jnp.arange(nv) < 7, 1.0, 0.02)[None, :], device)
    zero_v = jax.device_put(jnp.zeros((count, nv), dtype=jnp.float64), device)
    dt = args.dt

    # --8<-- [start:rollout]
    def rollout_loss(torques, params):
        def body(carry, inputs):
            q, v = carry
            u_t, p_ref, g_ref = inputs
            gravity_tau = aj.rnea(model, q, zero_v, zero_v, **params)
            qn, vn = aj.step(model, q, v, gravity_tau + u_t * tau_scale, dt, **params)
            _, position = aj.frame_placement(model, qn, frame)
            d2 = jnp.sum((position - p_ref) ** 2, axis=-1)
            step_l = jnp.mean(d2) + 0.4 * jnp.mean((qn[:, 7:] - g_ref) ** 2)
            return (qn, vn), (step_l, d2)

        (qf, vf), (step_ls, d2s) = jax.lax.scan(body, (q0, zero_v), (torques, target_traj, grip_traj))
        twist = aj.frame_velocity(model, qf, vf, frame, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        total = jnp.mean(step_ls) + 1e-3 * jnp.mean(jnp.sum(twist ** 2, axis=-1)) + 1e-6 * jnp.mean(torques ** 2)
        return total, jnp.mean(d2s, axis=0)

    eval_loss = jax.jit(rollout_loss)
    eval_val_grad = jax.jit(jax.value_and_grad(rollout_loss, argnums=0, has_aux=True))
    # --8<-- [end:rollout]

    # ---- analytical gradient of the whole rollout vs finite difference --------------------------
    torques_fd = jax.device_put(jnp.asarray(rng.uniform(-2, 2, (args.rollout_steps, count, nv))), device)
    _, grad_fd = eval_val_grad(torques_fd, dr_params)
    direction = jax.device_put(jnp.asarray(rng.uniform(-1, 1, torques_fd.shape)), device)
    eps = 1e-6
    plus, _ = eval_loss(torques_fd + eps * direction, dr_params)
    minus, _ = eval_loss(torques_fd - eps * direction, dr_params)
    fd_val = (float(plus) - float(minus)) / (2 * eps)
    analytic_val = float(jnp.sum(grad_fd * direction))
    report.check(abs(fd_val) > 1e-6, f"the rollout's directional derivative is not trivial: {fd_val:.4g}")
    report.small(abs(analytic_val - fd_val) / abs(fd_val), 1e-5,
                 "the rollout's gradient matches a finite difference, relatively")

    # ---- backpropagation through time -----------------------------------------------------------
    torques = jax.device_put(jnp.zeros((args.rollout_steps, count, nv), dtype=jnp.float64), device)
    m_opt = jnp.zeros_like(torques)
    v_opt = jnp.zeros_like(torques)
    b1, b2, eps_a = 0.9, 0.999, 1e-8
    losses = []
    last_dist = None
    for ep in range(1, args.epochs + 1):
        (loss_j, dist_j), g = eval_val_grad(torques, dr_params)
        g_norm = jnp.linalg.norm(g)
        g = jnp.where(g_norm > 50.0, g * (50.0 / jnp.maximum(g_norm, 1e-12)), g)
        m_opt = b1 * m_opt + (1.0 - b1) * g
        v_opt = b2 * v_opt + (1.0 - b2) * (g * g)
        lr = 0.1 + 0.5 * (args.lr - 0.1) * (1.0 + np.cos(np.pi * (ep - 1) / args.epochs))
        torques = torques - lr * (m_opt / (1.0 - b1 ** ep)) / (jnp.sqrt(v_opt / (1.0 - b2 ** ep)) + eps_a)
        losses.append(float(loss_j))
        last_dist = dist_j

    final = float(jnp.max(jnp.sqrt(last_dist)))
    print(f"loss {losses[0]:.5g} -> {losses[-1]:.5g}; worst robot mean error {100 * final:.2f} cm")
    report.check(losses[-1] < 0.1 * losses[0], "training reduces the loss by over 10 times")

    # ---- shared values belong on the model ------------------------------------------------------
    shared = model.with_armature(np.full(nv, 0.05)).with_damping(np.full(nv, 1.0)).with_friction(np.full(nv, 0.1), 0.2)
    tau_ones = jax.device_put(jnp.ones((count, nv), dtype=jnp.float64), device)
    acc_shared = jax.jit(lambda q_: aj.aba(shared, q_, zero_v, tau_ones))(q0)
    inv_shared = jax.jit(lambda q_, a_: aj.rnea(shared, q_, zero_v, a_))(q0, acc_shared)
    report.small(float(jnp.max(jnp.abs(inv_shared - tau_ones))), 1e-9, "RNEA inverts ABA with the model's values")

    # ---- forward mode vs reverse mode agreement -------------------------------------------------
    dq = jax.device_put(jnp.asarray(rng.uniform(-1, 1, (count, nv))), device)
    weight = jax.device_put(jnp.asarray(rng.uniform(-1, 1, (count, nv))), device)
    _, tangent = jax.jit(lambda q_, dq_: jax.jvp(lambda x: aj.aba(shared, x, zero_v, tau_ones), (q_,), (dq_,)))(q0, dq)
    q_grad = jax.jit(jax.grad(lambda x: jnp.sum(aj.aba(shared, x, zero_v, tau_ones) * weight)))(q0)
    report.small(abs(float(jnp.sum(q_grad * dq) - jnp.sum(tangent * weight))), 1e-8, "the JVP and the VJP of ABA agree")

    # ---- floating base: foot pose and CoM through aj.Configuration ------------------------------
    go2 = load_robot("go2", True).model
    foot = go2.frame_index(default_frame("go2"))
    xi = jax.device_put(jnp.asarray(rng.uniform(-0.2, 0.2, (count, 6))), device)
    joints = jax.device_put(jnp.asarray(rng.uniform(-0.3, 0.3, (count, go2.nv - 6))), device)
    target_pose = aj.SE3.exp(jax.device_put(jnp.zeros((count, 6), dtype=jnp.float64), device))

    # --8<-- [start:manifold]
    def manifold_objective(xi_in, joints_in):
        cfg = aj.Configuration.from_blocks(go2, aj.SE3.exp(xi_in), joints_in)
        pose = aj.frame_pose(go2, cfg, foot)
        residual = aj.log6(pose, target_pose)
        com = aj.center_of_mass(go2, cfg)
        return jnp.sum(residual ** 2) + jnp.sum(com[:, 2] ** 2)

    g_xi, g_joints = jax.jit(jax.grad(manifold_objective, argnums=(0, 1)))(xi, joints)
    # --8<-- [end:manifold]
    report.check(
        float(jnp.max(jnp.abs(g_xi))) > 0 and float(jnp.max(jnp.abs(g_joints))) > 0,
        "a foot's pose and the center of mass differentiate through aj.Configuration",
    )

    # ---- domain-randomized floating-base Go2 batch rollout through aj.constrained_step ----------
    go2_params = sample_params(go2, count, rng, device)
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    go2_contacts = arti.ContactSet(
        go2, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    go2_settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=100.0, Kd=20.0)
    q_go2_st = np.asarray(arti.neutral(go2), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        q_go2_st[go2.q_index[go2.body_index(f"{leg}_thigh")]] = 0.75
        q_go2_st[go2.q_index[go2.body_index(f"{leg}_calf")]] = -1.50
    _, fr_g0 = arti.forward_frame_kinematics(go2, q_go2_st)
    q_go2_st[6] = -float(fr_g0[go2.frame_index(feet[0])][2, 3])
    q_go2_0 = jax.device_put(jnp.asarray(np.repeat(q_go2_st[None], count, axis=0)), device)

    @jax.jit
    def go2_dr_rollout():
        qc_init = aj.Configuration.from_blocks(go2, aj.SE3.from_value(q_go2_0[:, :7]), q_go2_0[:, 7:])
        vc_init = jnp.zeros((count, go2.nv), dtype=jnp.float64)
        z_g6 = jnp.zeros((count, 6), dtype=jnp.float64)

        def body(carry, _):
            qc, vc = carry
            _, qj = qc.blocks()
            tau_g = jnp.concatenate([z_g6, jnp.clip(38.0 * (q_go2_0[:, 7:] - qj) - 3.2 * vc[:, 6:], -35.0, 35.0)], axis=1)
            qn, vn, _ = aj.constrained_step(
                go2, go2_contacts, qc, vc, tau_g, 0.005, settings=go2_settings, **go2_params
            )
            return (qn, vn), None

        (_, vf), _ = jax.lax.scan(body, (qc_init, vc_init), None, length=10)
        return vf

    vc_g = go2_dr_rollout()
    report.check(
        bool(jnp.all(jnp.isfinite(vc_g))),
        "domain-randomized floating-base Go2 batch steps cleanly through aj.constrained_step",
    )

    # ---- forward and reverse mode agree through aj.Configuration, plus differentiable Jacobian --
    dxi = jax.device_put(jnp.asarray(rng.uniform(-1, 1, (count, 6))), device)
    w_com = jax.device_put(jnp.asarray(rng.uniform(-1, 1, (count, 3))), device)

    def com_from_xi(xi_in):
        cfg = aj.Configuration.from_blocks(go2, aj.SE3.exp(xi_in), joints)
        com = aj.center_of_mass(go2, cfg)
        return com

    _, com_tangent = jax.jit(lambda x, dx: jax.jvp(com_from_xi, (x,), (dx,)))(xi, dxi)
    xi_grad = jax.jit(jax.grad(lambda x: jnp.sum(com_from_xi(x) * w_com)))(xi)
    report.small(
        abs(float(jnp.sum(xi_grad * dxi) - jnp.sum(com_tangent * w_com))),
        1e-8,
        "forward and reverse mode agree through aj.Configuration",
    )

    jac_grad = jax.jit(jax.grad(lambda q_: jnp.sum(aj.frame_jacobian(model, q_, frame) ** 2)))(q0)
    report.check(float(jnp.max(jnp.abs(jac_grad))) > 0, "the end effector's Jacobian is differentiable")
    return report.finish()


if __name__ == "__main__":
    status = main()
    gc.collect()
    sys.exit(status)
