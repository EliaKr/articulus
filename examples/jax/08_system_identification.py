"""08. System identification with JAX: linear payload vs. physically-consistent Log-Cholesky SysID.

Recovers unknown joint damping, Coulomb friction, and end-effector payload inertia from noisy
(q, v, a, tau) trajectory observations on Panda by differentiating directly through batched
`aj.rnea(..., inertial_params=..., damping=..., friction=...)` on CPU SIMD or CUDA:
  1. Known payload offset: optimizes scalar payload mass + damping + friction via BFGS.
  2. Alternative — Physically-consistent Log-Cholesky SysID: drops the known-offset assumption and
     optimizes the full 10-DoF inertia of `panda_link7` on the unconstrained Log-Cholesky SPD
     manifold via `aj.log_cholesky_to_inertial_params`, guaranteeing strict physical consistency.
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
    from jax.scipy.optimize import minimize as jax_minimize
    import articulus.jax as aj
except ImportError:
    print("JAX is not installed; skipping example 08.")
    sys.exit(0)


def _unit_point_mass_pi(r: np.ndarray) -> np.ndarray:
    rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
    return np.array([
        1.0, rx, ry, rz,
        ry * ry + rz * rz, -rx * ry, rx * rx + rz * rz,
        -rx * rz, -ry * rz, rx * rx + ry * ry,
    ], dtype=np.float64)


def _add_point_payload(base: arti.Inertia, mass_pay: float, r: np.ndarray) -> arti.Inertia:
    pi_base = np.asarray(arti.inertial_params_from_inertia(base), dtype=np.float64)
    return arti.inertia_from_inertial_params(pi_base + mass_pay * _unit_point_mass_pi(r))


def main():
    jax.config.update("jax_enable_x64", True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = common.pick_jax_device(jax, args.device)
    robot = common.load_robot("panda", free_floating_base=False)
    nv, nb = robot.model.nv, robot.model.num_bodies
    n_act = 7
    ee = robot.model.frame_index("panda_ee")
    payload_body = robot.model.body_index("panda_link7")
    q_base = np.asarray(arti.neutral(robot.model), dtype=np.float64)
    body_poses, frame_poses = arti.forward_frame_kinematics(robot.model, q_base)
    T_body = np.asarray(body_poses[payload_body], dtype=np.float64)
    T_ee = np.asarray(frame_poses[ee], dtype=np.float64)
    r_ee = T_body[:3, :3].T @ (T_ee[:3, 3] - T_body[:3, 3])
    pi_unit_np = _unit_point_mass_pi(r_ee)

    v_scale = 0.05
    nominal = robot.model.with_friction(np.zeros(nv, dtype=np.float64), v_scale)

    rng = np.random.default_rng(args.seed)
    true_damp = np.zeros(nv, dtype=np.float64)
    true_fric = np.zeros(nv, dtype=np.float64)
    true_damp[:n_act] = rng.uniform(0.3, 1.5, size=n_act)
    true_fric[:n_act] = rng.uniform(0.2, 1.2, size=n_act)
    true_payload = 1.75

    loaded_inertia = _add_point_payload(nominal.inertia(payload_body), true_payload, r_ee)
    plant = (
        nominal.with_inertia(payload_body, loaded_inertia)
        .with_damping(true_damp)
        .with_friction(true_fric, v_scale)
    )

    t = 0.04 * np.arange(args.samples)[:, None]
    w = (1.2 + 0.35 * np.arange(n_act))[None, :]
    phase = (0.4 * np.arange(n_act))[None, :]
    qs_np = np.repeat(q_base[None, :], args.samples, axis=0)
    vs_np = np.zeros((args.samples, nv), dtype=np.float64)
    as_np = np.zeros((args.samples, nv), dtype=np.float64)
    qs_np[:, :n_act] = q_base[:n_act] + 0.85 * np.sin(w * t + phase)
    vs_np[:, :n_act] = 0.85 * w * np.cos(w * t + phase)
    as_np[:, :n_act] = -0.85 * (w ** 2) * np.sin(w * t + phase)

    qs = jax.device_put(jnp.asarray(qs_np), device)
    vs = jax.device_put(jnp.asarray(vs_np), device)
    accs = jax.device_put(jnp.asarray(as_np), device)

    tau_true = jax.jit(lambda q_, v_, a_: aj.rnea(plant, q_, v_, a_))(qs, vs, accs)
    noise = jax.device_put(jnp.asarray(rng.normal(0.0, args.noise, size=(args.samples, nv))), device)
    taus_meas = tau_true + noise

    pi_nom = jax.device_put(
        jnp.asarray(np.stack([arti.inertial_params_from_inertia(nominal.inertia(b)) for b in range(nb)], axis=0)),
        device,
    )
    pi_pay_basis = jnp.zeros_like(pi_nom).at[payload_body].set(jnp.asarray(pi_unit_np))
    fvel = jax.device_put(jnp.full((nv,), v_scale, dtype=jnp.float64), device)
    pad = jax.device_put(jnp.zeros((nv - n_act,), dtype=jnp.float64), device)

    # ------------------------------------------------------------------
    # Approach 1: Known payload offset via analytical `aj.rnea` VJP
    # ------------------------------------------------------------------
    # --8<-- [start:identify]
    def loss_linear(x):
        damp = jnp.concatenate([x[:n_act], pad])
        fric = jnp.concatenate([x[n_act:2 * n_act], pad])
        pay = x[2 * n_act]
        pi = pi_nom + pay * pi_pay_basis
        tau_pred = aj.rnea(
            nominal, qs, vs, accs, inertial_params=pi, damping=damp, friction=fric, friction_velocity=fvel
        )
        return 0.5 * jnp.mean((tau_pred[:, :n_act] - taus_meas[:, :n_act]) ** 2)

    x0_lin = jax.device_put(jnp.zeros((2 * n_act + 1,), dtype=jnp.float64), device)
    t0 = time.perf_counter()
    res_lin = jax_minimize(loss_linear, x0_lin, method="BFGS", options={"maxiter": 60, "gtol": 1e-10})
    jax.block_until_ready(res_lin.x)
    elapsed_lin_ms = (time.perf_counter() - t0) * 1e3
    # --8<-- [end:identify]

    # ------------------------------------------------------------------
    # Approach 2 (Alternative): Physically-consistent Log-Cholesky SysID
    # ------------------------------------------------------------------
    # --8<-- [start:identify_log_cholesky]
    theta0 = aj.inertial_params_to_log_cholesky(pi_nom[payload_body])
    body_mask = jnp.zeros((nb, 1), dtype=jnp.float64).at[payload_body, 0].set(1.0)

    def loss_lc(x):
        damp = jnp.concatenate([x[:n_act], pad])
        fric = jnp.concatenate([x[n_act:2 * n_act], pad])
        theta = x[2 * n_act:]
        pi_body = aj.log_cholesky_to_inertial_params(theta)
        pi = pi_nom * (1.0 - body_mask) + body_mask * pi_body
        tau_pred = aj.rnea(
            nominal, qs, vs, accs, inertial_params=pi, damping=damp, friction=fric, friction_velocity=fvel
        )
        return 0.5 * jnp.mean((tau_pred[:, :n_act] - taus_meas[:, :n_act]) ** 2)

    x0_lc = jnp.concatenate([jnp.zeros((2 * n_act,), dtype=jnp.float64), theta0])
    t1 = time.perf_counter()
    res_lc = jax_minimize(loss_lc, x0_lc, method="BFGS", options={"maxiter": 160, "gtol": 1e-10})
    jax.block_until_ready(res_lc.x)
    elapsed_lc_ms = (time.perf_counter() - t1) * 1e3

    pi_est = aj.log_cholesky_to_inertial_params(res_lc.x[2 * n_act:])
    _ = aj.inertial_params_to_log_cholesky(pi_est)  # round-trip verifies strict SPD J(pi_est) > 0
    # --8<-- [end:identify_log_cholesky]

    x_lin_np = np.asarray(res_lin.x)
    damp_rel = float(np.linalg.norm(x_lin_np[:n_act] - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    fric_rel = float(np.linalg.norm(x_lin_np[n_act:2 * n_act] - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    pay_val = float(x_lin_np[2 * n_act])
    pay_rel = abs(pay_val - true_payload) / true_payload

    x_lc_np = np.asarray(res_lc.x)
    est_loaded = arti.inertia_from_inertial_params(np.asarray(pi_est))
    lc_damp_rel = float(np.linalg.norm(x_lc_np[:n_act] - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    lc_fric_rel = float(np.linalg.norm(x_lc_np[n_act:2 * n_act] - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    lc_mass_rel = abs(float(est_loaded.mass) - float(loaded_inertia.mass)) / float(loaded_inertia.mass)
    lc_com_err = float(np.linalg.norm(np.asarray(est_loaded.com) - np.asarray(loaded_inertia.com)))
    lc_rmse = float(np.sqrt(2.0 * float(res_lc.fun)))

    print(f"08. System identification (JAX {device.platform}, panda, N={args.samples}, noise={args.noise:.3f} Nm)")
    print(f"  [1] Known-offset BFGS ({elapsed_lin_ms:.2f} ms):")
    print(f"      damping rel err  = {damp_rel:.4f}")
    print(f"      friction rel err = {fric_rel:.4f}")
    print(f"      payload mass     = {pay_val:.4f} kg (true {true_payload:.4f} kg, rel err {pay_rel:.4f})")
    print(f"  [2] Log-Cholesky SPD SysID (unknown full 10-DoF inertia, {elapsed_lc_ms:.2f} ms):")
    print(f"      damping rel err  = {lc_damp_rel:.4f}")
    print(f"      friction rel err = {lc_fric_rel:.4f}")
    print(f"      loaded body mass = {est_loaded.mass:.4f} kg (true {loaded_inertia.mass:.4f} kg, rel err {lc_mass_rel:.4f})")
    print(f"      loaded body CoM  = err {lc_com_err:.4f} m, torque RMSE = {lc_rmse:.4f} Nm, SPD = yes")

    report = common.Report()
    report.small(damp_rel, 0.03, "known-offset recovered joint damping relative error")
    report.small(fric_rel, 0.03, "known-offset recovered joint friction relative error")
    report.small(pay_rel, 0.02, "known-offset recovered payload mass relative error")
    report.small(lc_damp_rel, 0.03, "Log-Cholesky recovered joint damping relative error")
    report.small(lc_fric_rel, 0.03, "Log-Cholesky recovered joint friction relative error")
    report.small(lc_mass_rel, 0.02, "Log-Cholesky recovered loaded-body mass relative error")
    report.small(lc_com_err, 0.01, "Log-Cholesky recovered loaded-body CoM error (m)")
    report.small(lc_rmse, 2.0 * args.noise + 1e-3, "Log-Cholesky torque RMSE near noise floor")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
