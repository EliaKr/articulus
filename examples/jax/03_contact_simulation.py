"""03. Batched floating-base contact simulation with JAX (`aj.constrained_step`).

Simulates a batch of floating-base Go2 quadrupeds standing and crouching on four rigid point
contacts under a smooth lateral torso push using `aj.constrained_step` fused inside `jax.lax.scan`.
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
    print("JAX is not installed; skipping example 03.")
    sys.exit(0)


def main():
    jax.config.update("jax_enable_x64", True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--solver", choices=("direct", "recursive"), default="direct")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = common.pick_jax_device(jax, args.device)
    robot = common.load_robot("go2", free_floating_base=True)
    model = robot.model
    nv = model.nv
    weight = float(arti.total_mass(model) * (-model.gravity[2]))

    q_stand = np.asarray(arti.neutral(model), dtype=np.float64).copy()
    for leg in ("FL", "FR", "RL", "RR"):
        q_stand[common.coordinate_of(model, f"{leg}_thigh")] = 0.75
        q_stand[common.coordinate_of(model, f"{leg}_calf")] = -1.50
    feet = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]
    foot_ids = [model.frame_index(f) for f in feet]
    _, frames0 = arti.forward_frame_kinematics(model, q_stand)
    q_stand[6] = -float(frames0[foot_ids[0]][2, 3])
    z0 = np.zeros(nv, dtype=np.float64)
    g0 = np.asarray(arti.rnea(model, q_stand, z0, z0), dtype=np.float64)
    Jc = np.vstack([
        np.asarray(arti.frame_jacobian(model, q_stand, fid, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED))[3:6, :]
        for fid in foot_ids
    ])
    lam0, *_ = np.linalg.lstsq(Jc[:, :6].T, g0[:6], rcond=None)
    tau_eq = jax.device_put(jnp.asarray((g0[6:] - Jc[:, 6:].T @ lam0)[None, :]), device)

    # --8<-- [start:setup]
    contacts = arti.ContactSet(
        model, [(f, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in feet]
    )
    solver = arti.ConstraintSolver.RECURSIVE if args.solver == "recursive" else arti.ConstraintSolver.DIRECT
    settings = arti.ConstraintSettings(solver=solver, Kp=100.0, Kd=20.0)
    # --8<-- [end:setup]

    q0_np = np.repeat(q_stand[None], args.batch, axis=0)
    q0 = jax.device_put(jnp.asarray(q0_np), device)
    q_cfg0 = aj.Configuration.from_blocks(model, aj.SE3.from_value(q0[:, :7]), q0[:, 7:])
    v0 = jax.device_put(jnp.zeros((args.batch, nv), dtype=jnp.float64), device)
    zeros_base = jax.device_put(jnp.zeros((args.batch, 6), dtype=jnp.float64), device)

    base_body = model.body_index("base")
    f_push_np = np.zeros((args.batch, model.num_bodies, 6), dtype=np.float64)
    f_push_np[:, base_body, 3] = 28.0
    f_push_np[:, base_body, 4] = -18.0
    f_push = jax.device_put(jnp.asarray(f_push_np), device)

    crouch_mask = np.zeros((1, nv - 6), dtype=np.float64)
    for leg in ("FL", "FR", "RL", "RR"):
        crouch_mask[0, common.coordinate_of(model, f"{leg}_thigh") - 7] = 1.0
        crouch_mask[0, common.coordinate_of(model, f"{leg}_calf") - 7] = -2.0
    crouch_mask_j = jax.device_put(jnp.asarray(crouch_mask), device)

    _, foot_init = jax.jit(lambda q_: aj.frame_placement(model, q_, foot_ids))(q_cfg0)  # (B, 4, 3)

    steps = int(round(args.seconds / args.dt))
    ts = jax.device_put(jnp.arange(steps, dtype=jnp.float64) * args.dt, device)

    # --8<-- [start:step]
    @jax.jit
    def run_sim(q_init_cfg, v_init):
        def body(carry, t):
            q_cfg, v = carry
            c = jnp.where(t > 0.5, 0.08 * (1.0 - jnp.cos(2.0 * jnp.pi * 0.4 * (t - 0.5))), 0.0)
            q_ref_j = q0[:, 7:] + c * crouch_mask_j
            _, q_j = q_cfg.blocks()
            tau_j = tau_eq + 24.0 * (q_ref_j - q_j) - 2.2 * v[:, 6:]
            tau = jnp.concatenate([zeros_base, tau_j], axis=1)
            push_scale = jnp.where((t >= 0.9) & (t <= 1.2), jnp.sin(jnp.pi * (t - 0.9) / 0.3), 0.0)
            f_ext = f_push * push_scale
            q_next, v_next, lam = aj.constrained_step(
                model, contacts, q_cfg, v, tau, args.dt, settings=settings, external_forces=f_ext
            )
            _, foot_pos = aj.frame_placement(model, q_next, foot_ids)
            drift = jnp.max(jnp.linalg.norm(foot_pos - foot_init, axis=-1))
            base_z = jnp.min(q_next.blocks()[0].value[:, 6])
            mean_fz = jnp.mean(jnp.sum(lam.reshape(args.batch, 4, 3)[..., 2], axis=1))
            return (q_next, v_next), (drift, base_z, mean_fz)

        _, (drifts, base_zs, fzs) = jax.lax.scan(body, (q_init_cfg, v_init), ts)
        return drifts, base_zs, fzs
    # --8<-- [end:step]

    drifts, base_zs, fzs = run_sim(q_cfg0, v0)
    jax.block_until_ready(fzs)
    t0 = time.perf_counter()
    drifts, base_zs, fzs = run_sim(q_cfg0, v0)
    jax.block_until_ready(fzs)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    ts_np = np.asarray(ts)
    max_drift = float(np.max(np.asarray(drifts)))
    min_z = float(np.min(np.asarray(base_zs)))
    quiet = (ts_np >= 0.2) & (ts_np <= 0.45)
    avg_fz = float(np.mean(np.asarray(fzs)[quiet]))
    weight_rel_err = abs(avg_fz - weight) / weight

    print(
        f"03. Contact simulation (JAX {device.platform}, B={args.batch}, solver={args.solver}, "
        f"T={steps}, {elapsed_ms:.1f} ms)"
    )
    print(
        f"  max foot drift = {max_drift * 1e3:.4f} mm, quiet sum(lambda_z) = {avg_fz:.2f} N "
        f"(weight {weight:.2f} N), min base z = {min_z:.3f} m"
    )

    report = common.Report()
    report.small(max_drift, 5e-3, "feet stay pinned to ground [m]")
    report.small(weight_rel_err, 0.05, "quiet-standing vertical contact force matches weight")
    report.check(min_z > 0.15, "base remains above ground after lateral push")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
