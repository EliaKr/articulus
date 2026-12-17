"""11. `jax.jit` + `jax.lax.scan` (and XLA CUDA command buffers): compiling floating-base rollouts
and BPTT training steps in `articulus.jax`.

On a floating-base Go2 (float32, matching learning pipelines), verifies that:
  1. A 100-step PD-controlled rollout fused inside `jax.jit` + `jax.lax.scan` matches an eager
     Python loop over `aj.aba` + `base.integrate`.
  2. A 20-step BPTT gradient (`jax.value_and_grad` through `jax.lax.scan` + `aj.step`) matches
     an eager Python loop.
  3. RNEA + `frame_jacobian` + reverse-mode gradient inside `jax.jit` matches eager execution.
  4. Times eager vs `jax.jit` + `jax.lax.scan` on CPU SIMD or CUDA.
"""
from __future__ import annotations

import sys

import numpy as np

from common import Report, default_frame, load_robot, parse_args, pick_jax_device, seconds_per_call

try:
    import jax
    import jax.numpy as jnp
    import articulus as arti
    import articulus.jax as aj
except ImportError:
    print("JAX is not installed: skipping this example.")
    sys.exit(0)

DT = 1e-3


def main() -> int:
    args = parse_args(
        "jax.jit + jax.lax.scan: compiled floating-base rollouts and BPTT in articulus.jax.",
        robots=("go2",),
        options=[
            ("robots", int, 16, "batch size"),
            ("steps", int, 100, "rollout length"),
            ("repetitions", int, 10, "timing repetitions"),
            ("device", str, "auto", "cpu, gpu, or auto"),
        ],
    )
    device = pick_jax_device(jax, args.device)
    model = load_robot(args.robot, True).model
    nj = model.nv - 6
    report = Report()

    rng = np.random.default_rng(1)
    xi0 = jax.device_put(jnp.asarray(0.1 * rng.standard_normal((args.robots, 6)), dtype=jnp.float32), device)
    base0 = aj.SE3.exp(xi0)
    joints0 = jax.device_put(jnp.asarray(0.2 * rng.standard_normal((args.robots, nj)), dtype=jnp.float32), device)
    v0 = jax.device_put(jnp.asarray(0.1 * rng.standard_normal((args.robots, model.nv)), dtype=jnp.float32), device)
    target0 = jax.device_put(jnp.zeros((args.robots, nj), dtype=jnp.float32), device)
    zeros6 = jax.device_put(jnp.zeros((args.robots, 6), dtype=jnp.float32), device)

    # ---- 1. PD-controlled rollout: eager loop vs jax.jit + jax.lax.scan -------------------------
    def rollout_eager(base, joints, v, target):
        for _ in range(args.steps):
            tau = jnp.concatenate([zeros6, 20.0 * (target - joints) - 1.0 * v[:, 6:]], axis=1)
            cfg = aj.Configuration.from_blocks(model, base, joints)
            v = v + DT * aj.aba(model, cfg, v, tau)
            base = base.integrate(DT * v[:, :6])
            joints = joints + DT * v[:, 6:]
        return base, joints, v

    # --8<-- [start:scan_rollout]
    @jax.jit
    def rollout_scan(base, joints, v, target):
        def body(carry, _):
            b, j, vel = carry
            tau = jnp.concatenate([zeros6, 20.0 * (target - j) - 1.0 * vel[:, 6:]], axis=1)
            cfg = aj.Configuration.from_blocks(model, b, j)
            vel = vel + DT * aj.aba(model, cfg, vel, tau)
            b = b.integrate(DT * vel[:, :6])
            j = j + DT * vel[:, 6:]
            return (b, j, vel), None

        (b_f, j_f, v_f), _ = jax.lax.scan(body, (base, joints, v), None, length=args.steps)
        return b_f, j_f, v_f
    # --8<-- [end:scan_rollout]

    eager_base, eager_joints, eager_v = rollout_eager(base0, joints0, v0, target0)
    scan_base, scan_joints, scan_v = rollout_scan(base0, joints0, v0, target0)
    rollout_err = float(
        max(
            jnp.max(jnp.abs(scan_base.value - eager_base.value)),
            jnp.max(jnp.abs(scan_joints - eager_joints)),
            jnp.max(jnp.abs(scan_v - eager_v)),
        )
    )
    report.small(rollout_err, 1e-5, f"a {args.steps}-step lax.scan rollout matches eager")

    shifted = rollout_scan(base0, joints0, v0, target0 + 0.1)[1]
    shifted_eager = rollout_eager(base0, joints0, v0, target0 + 0.1)[1]
    report.small(float(jnp.max(jnp.abs(shifted - shifted_eager))), 1e-5,
                 "calling the compiled rollout with new targets matches eager")

    # ---- 2. Whole BPTT step: jax.value_and_grad through jax.lax.scan + aj.step ------------------
    # --8<-- [start:scan_bptt]
    def bptt_loss_scan(base, joints, v, u_seq):
        q0_cfg = aj.Configuration.from_blocks(model, base, joints)

        def body(carry, u_t):
            q_cfg, vel = carry
            tau = jnp.concatenate([zeros6, u_t], axis=1)
            qn_cfg, vn = aj.step(model, q_cfg, vel, tau, DT)
            _, qj = qn_cfg.blocks()
            return (qn_cfg, vn), jnp.sum(qj ** 2)

        _, losses = jax.lax.scan(body, (q0_cfg, v), u_seq)
        return jnp.sum(losses)

    bptt_step_jit = jax.jit(jax.value_and_grad(bptt_loss_scan, argnums=3))
    # --8<-- [end:scan_bptt]

    def bptt_loss_eager(base, joints, v, u_seq):
        q_cfg = aj.Configuration.from_blocks(model, base, joints)
        total = jnp.asarray(0.0, dtype=jnp.float32)
        for k in range(u_seq.shape[0]):
            tau = jnp.concatenate([zeros6, u_seq[k]], axis=1)
            q_cfg, v = aj.step(model, q_cfg, v, tau, DT)
            _, qj = q_cfg.blocks()
            total = total + jnp.sum(qj ** 2)
        return total

    u_seq = jax.device_put(jnp.asarray(rng.standard_normal((20, args.robots, nj)), dtype=jnp.float32), device)
    _, eager_grad = jax.value_and_grad(bptt_loss_eager, argnums=3)(base0, joints0, v0, u_seq)
    _, scan_grad = bptt_step_jit(base0, joints0, v0, u_seq)
    report.small(
        float(jnp.max(jnp.abs(scan_grad - eager_grad)) / jnp.max(jnp.abs(eager_grad))),
        1e-5,
        "a compiled lax.scan BPTT gradient matches eager",
    )

    # ---- 3. RNEA and a frame Jacobian, forward and backward -------------------------------------
    frame = model.frame_index(default_frame(args.robot))

    def inverse_dynamics_fn(base, joints, v, a):
        cfg = aj.Configuration.from_blocks(model, base, joints)
        tau = aj.rnea(model, cfg, v, a)
        jac = aj.frame_jacobian(model, cfg, frame)
        return jnp.sum(tau ** 2) + jnp.sum(jac ** 2), (tau, jac)

    id_eager = jax.value_and_grad(inverse_dynamics_fn, argnums=1, has_aux=True)
    id_jit = jax.jit(id_eager)
    a0 = jax.device_put(jnp.asarray(rng.standard_normal((args.robots, model.nv)), dtype=jnp.float32), device)
    (_, (tau_e, jac_e)), g_e = id_eager(base0, joints0, v0, a0)
    (_, (tau_j, jac_j)), g_j = id_jit(base0, joints0, v0, a0)
    rel_id = float(
        max(
            jnp.max(jnp.abs(tau_j - tau_e)) / jnp.max(jnp.abs(tau_e)),
            jnp.max(jnp.abs(jac_j - jac_e)) / jnp.max(jnp.abs(jac_e)),
            jnp.max(jnp.abs(g_j - g_e)) / jnp.max(jnp.abs(g_e)),
        )
    )
    report.small(rel_id, 1e-5, "RNEA, a frame Jacobian, and their gradient match eager under jax.jit")

    # ---- 4. Timing: eager vs jax.jit + jax.lax.scan --------------------------------------------
    def eager_work():
        _, _, v_out = rollout_eager(base0, joints0, v0, target0)
        jax.block_until_ready(v_out)

    def scan_work():
        _, _, v_out = rollout_scan(base0, joints0, v0, target0)
        jax.block_until_ready(v_out)

    eager_ms = 1e3 * seconds_per_call(args.repetitions, eager_work)
    scan_ms = 1e3 * seconds_per_call(args.repetitions, scan_work)
    print(
        f"  JAX {device.platform}, {args.robots} robots, {args.steps} steps: "
        f"eager {eager_ms:.2f} ms, jit+scan {scan_ms:.2f} ms ({eager_ms / scan_ms:.1f}x)"
    )
    return report.finish()


if __name__ == "__main__":
    sys.exit(main())
