"""01. Batched SE(3) inverse kinematics with JAX (`articulus.jax`).

Solves a batch of SE(3) end-effector reaching targets on Panda in parallel on CPU SIMD or CUDA
using `aj.frame_pose`, `aj.frame_jacobian`, and `aj.log6` fused inside `jax.jit` + `jax.lax.scan`.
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
    print("JAX is not installed; skipping example 01.")
    sys.exit(0)


def main():
    jax.config.update("jax_enable_x64", True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = common.pick_jax_device(jax, args.device)
    robot = common.load_robot("panda", free_floating_base=False)
    model = robot.model
    ee = model.frame_index("panda_ee")
    q_low = jax.device_put(jnp.asarray(model.lower_q_limits, dtype=jnp.float64), device)
    q_high = jax.device_put(jnp.asarray(model.upper_q_limits, dtype=jnp.float64), device)

    q_neutral = np.asarray(arti.neutral(model), dtype=np.float64)
    q_star = np.stack([
        np.asarray(
            arti.interpolate(model, q_neutral, arti.random_configuration(model, seed=args.seed * 1000 + i), 0.7),
            dtype=np.float64,
        )
        for i in range(args.batch)
    ])
    q_init = np.stack([
        np.asarray(arti.interpolate(model, q_neutral, q_star[i], 0.5), dtype=np.float64)
        for i in range(args.batch)
    ])

    q_star_j = jax.device_put(jnp.asarray(q_star), device)
    q0 = jnp.clip(jax.device_put(jnp.asarray(q_init), device), q_low, q_high)
    target_pose = jax.jit(lambda q_: aj.frame_pose(model, q_, ee))(q_star_j)

    # --8<-- [start:ik_step]
    eye6 = jnp.eye(6, dtype=jnp.float64)[None, :, :]

    @jax.jit
    def solve_ik(q_init_b, target_b):
        def body(q, _):
            pose = aj.frame_pose(model, q, ee)
            err = aj.log6(target_b, pose)  # (B, 6): body-frame twist from pose to target
            J = aj.frame_jacobian(model, q, ee, reference=arti.ReferenceFrame.LOCAL)
            A = jnp.matmul(J, jnp.swapaxes(J, 1, 2)) + 1e-4 * eye6
            dq = jnp.matmul(jnp.swapaxes(J, 1, 2), jnp.linalg.solve(A, err[..., None]))[..., 0]
            step_max = jnp.max(jnp.abs(dq), axis=1, keepdims=True)
            dq = jnp.where(step_max > 0.25, dq * (0.25 / jnp.maximum(step_max, 1e-12)), dq)
            return jnp.clip(q + dq, q_low, q_high), None

        q_final, _ = jax.lax.scan(body, q_init_b, None, length=args.iters)
        final_err = aj.log6(target_b, aj.frame_pose(model, q_final, ee))
        return q_final, final_err
    # --8<-- [end:ik_step]

    # Warm up compilation, then time the compiled solve
    _, _ = solve_ik(q0, target_pose)
    jax.block_until_ready(_)
    t0 = time.perf_counter()
    q_sol, final_err = solve_ik(q0, target_pose)
    jax.block_until_ready(final_err)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    max_rot = float(jnp.max(jnp.linalg.norm(final_err[:, :3], axis=1)))
    max_pos = float(jnp.max(jnp.linalg.norm(final_err[:, 3:], axis=1)))
    print(f"01. Batched SE(3) IK (JAX {device.platform}, B={args.batch}, {args.iters} iters, {elapsed_ms:.2f} ms)")
    print(f"  max position error = {max_pos:.3e} m, max rotation error = {max_rot:.3e} rad")

    report = common.Report()
    report.small(max_pos, 1e-3, "max end-effector position error [m]")
    report.small(max_rot, 1e-3, "max end-effector rotation error [rad]")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
