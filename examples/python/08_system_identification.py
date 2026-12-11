"""08. System identification: linear regressor vs. physically-consistent Log-Cholesky SysID.

Generates noisy (q, v, a, tau) observations on a Panda arm with unknown true joint damping,
dry friction, and an unknown rigid-body payload attached at `panda_ee`, then solves the
identification problem in two ways:
  1. Linear Gauss-Newton (known payload offset): recovers damping (7), friction (7), and scalar
     payload mass (1) in one batched pass via `articulus.batch.joint_torque_regressor`.
  2. Alternative — Physically-consistent Log-Cholesky SysID (unknown full 10-DoF body inertia):
     drops the known-offset assumption and recovers damping (7), friction (7), and the full
     10-parameter inertia of the loaded `panda_link7` body on the unconstrained Log-Cholesky SPD
     manifold (`articulus.log_cholesky_to_inertial_params` + `_jvp`), guaranteeing strict physical
     consistency (positive mass, SPD rotational inertia, triangle inequalities) at every step.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import articulus as arti
import common


def _unit_point_mass_pi(r: np.ndarray) -> np.ndarray:
    """Standard barycentric vector [m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz] of a 1 kg point
    mass at offset `r` in a body's local frame."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    robot = common.load_robot("panda", free_floating_base=False)
    nq, nv, nb = robot.model.nq, robot.model.nv, robot.model.num_bodies
    n_act = 7
    ee = robot.model.frame_index("panda_ee")
    payload_body = robot.model.body_index("panda_link7")
    q_base = np.asarray(arti.neutral(robot.model), dtype=np.float64)
    body_poses, frame_poses = arti.forward_frame_kinematics(robot.model, q_base)
    T_body = np.asarray(body_poses[payload_body], dtype=np.float64)
    T_ee = np.asarray(frame_poses[ee], dtype=np.float64)
    r_ee = T_body[:3, :3].T @ (T_ee[:3, 3] - T_body[:3, 3])
    pi_unit = _unit_point_mass_pi(r_ee)

    v_scale = 0.05
    nominal = robot.model.with_friction(np.zeros(nv, dtype=np.float64), v_scale)

    rng = np.random.default_rng(args.seed)
    true_damp = np.zeros(nv, dtype=np.float64)
    true_fric = np.zeros(nv, dtype=np.float64)
    true_damp[:n_act] = rng.uniform(0.3, 1.5, size=n_act)
    true_fric[:n_act] = rng.uniform(0.2, 1.2, size=n_act)
    true_payload = 1.75

    loaded_inertia = _add_point_payload(nominal.inertia(payload_body), true_payload, r_ee)
    plant = (nominal.with_inertia(payload_body, loaded_inertia)
             .with_damping(true_damp)
             .with_friction(true_fric, v_scale))

    q_base = np.asarray(arti.neutral(nominal), dtype=np.float64)
    t = 0.04 * np.arange(args.samples)[:, None]
    w = (1.2 + 0.35 * np.arange(n_act))[None, :]
    phase = (0.4 * np.arange(n_act))[None, :]
    qs = np.repeat(q_base[None, :], args.samples, axis=0)
    vs = np.zeros((args.samples, nv), dtype=np.float64)
    accs = np.zeros((args.samples, nv), dtype=np.float64)
    qs[:, :n_act] = q_base[:n_act] + 0.85 * np.sin(w * t + phase)
    vs[:, :n_act] = 0.85 * w * np.cos(w * t + phase)
    accs[:, :n_act] = -0.85 * (w ** 2) * np.sin(w * t + phase)

    ws_plant = arti.batch.BatchWorkspace(plant, args.samples)
    taus_meas = arti.batch.rnea(ws_plant, qs, vs, accs) + rng.normal(0.0, args.noise, size=(args.samples, nv))

    # ------------------------------------------------------------------
    # Approach 1: Linear Gauss-Newton (known payload offset r_ee)
    # ------------------------------------------------------------------
    ws_nom = arti.batch.BatchWorkspace(nominal, args.samples)
    k = 2 * n_act + 1
    t0 = time.perf_counter()
    # --8<-- [start:identify]
    tau_nom = arti.batch.rnea(ws_nom, qs, vs, accs)
    reg = arti.batch.joint_torque_regressor(ws_nom, qs, vs, accs, damping=True, friction=True)
    Y_body = reg["inertial_params"][:, :n_act, 10 * payload_body:10 * (payload_body + 1)]

    Phi = np.zeros((args.samples, n_act, k), dtype=np.float64)
    idx = np.arange(n_act)
    Phi[:, idx, idx] = reg["damping"][:, :n_act]
    Phi[:, idx, n_act + idx] = reg["friction"][:, :n_act]
    Phi[:, :, 2 * n_act] = Y_body @ pi_unit

    r0 = tau_nom[:, :n_act] - taus_meas[:, :n_act]
    JTJ = np.einsum("sji,sjl->il", Phi, Phi) + 1e-9 * np.eye(k)
    JTr = np.einsum("sji,sj->i", Phi, r0)
    theta = np.linalg.solve(JTJ, -JTr)
    # --8<-- [end:identify]
    elapsed_lin_ms = (time.perf_counter() - t0) * 1e3

    # ------------------------------------------------------------------
    # Approach 2 (Alternative): Physically-consistent Log-Cholesky SysID
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    # --8<-- [start:identify_log_cholesky]
    k_full = 2 * n_act + 10
    Phi_full = np.zeros((args.samples, n_act, k_full), dtype=np.float64)
    Phi_full[:, idx, idx] = reg["damping"][:, :n_act]
    Phi_full[:, idx, n_act + idx] = reg["friction"][:, :n_act]
    Phi_full[:, :, 2 * n_act:] = Y_body

    H_lin = np.einsum("sji,sjl->il", Phi_full, Phi_full)
    g_lin = np.einsum("sji,sj->i", Phi_full, r0)
    r0_sq = float(np.sum(r0 * r0))

    pi_nom_body = np.asarray(arti.inertial_params_from_inertia(nominal.inertia(payload_body)), dtype=np.float64)
    xi = np.zeros(k_full, dtype=np.float64)
    xi[2 * n_act:] = arti.inertial_params_to_log_cholesky(pi_nom_body)
    eye10 = np.eye(10, dtype=np.float64)

    def _cost(x: np.ndarray) -> float:
        z = np.concatenate([x[:2 * n_act], arti.log_cholesky_to_inertial_params(x[2 * n_act:]) - pi_nom_body])
        return 0.5 * (r0_sq + 2.0 * float(g_lin @ z) + float(z @ H_lin @ z))

    lam = 1e-3
    cost = _cost(xi)
    for _ in range(40):
        theta_batch = np.repeat(xi[2 * n_act:][None, :], 10, axis=0)
        pi_batch, d_pi_batch = arti.log_cholesky_to_inertial_params_jvp(theta_batch, eye10)
        pi_cur = pi_batch[0]
        J_pi = d_pi_batch.T  # (10, 10): d(pi) / d(theta_lc)

        z = np.concatenate([xi[:2 * n_act], pi_cur - pi_nom_body])
        g_z = H_lin @ z + g_lin
        J = np.eye(k_full, dtype=np.float64)
        J[2 * n_act:, 2 * n_act:] = J_pi

        grad = J.T @ g_z
        H_gn = J.T @ H_lin @ J + lam * np.eye(k_full)
        step = np.linalg.solve(H_gn, -grad)
        xi_try = xi + step
        cost_try = _cost(xi_try)
        if cost_try < cost:
            xi, cost, lam = xi_try, cost_try, max(1e-9, lam * 0.3)
            if float(np.linalg.norm(step)) < 1e-8:
                break
        else:
            lam *= 10.0

    pi_est = np.asarray(arti.log_cholesky_to_inertial_params(xi[2 * n_act:]), dtype=np.float64)
    est_loaded = arti.inertia_from_inertial_params(pi_est)
    # Round-trip verifies strict physical consistency (J(pi_est) > 0)
    _ = arti.inertial_params_to_log_cholesky(pi_est)
    # --8<-- [end:identify_log_cholesky]
    elapsed_lc_ms = (time.perf_counter() - t1) * 1e3

    damp_rel = float(np.linalg.norm(theta[:n_act] - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    fric_rel = float(np.linalg.norm(theta[n_act:2 * n_act] - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    pay_rel = abs(float(theta[2 * n_act]) - true_payload) / true_payload

    lc_damp_rel = float(np.linalg.norm(xi[:n_act] - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    lc_fric_rel = float(np.linalg.norm(xi[n_act:2 * n_act] - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    lc_mass_rel = abs(float(est_loaded.mass) - float(loaded_inertia.mass)) / float(loaded_inertia.mass)
    lc_com_err = float(np.linalg.norm(np.asarray(est_loaded.com) - np.asarray(loaded_inertia.com)))
    lc_rmse = float(np.sqrt(2.0 * cost / (args.samples * n_act)))

    print(f"08. System identification (Python, panda, N={args.samples}, noise={args.noise:.3f} Nm)")
    print(f"  [1] Linear Gauss-Newton (known r_ee, {elapsed_lin_ms:.2f} ms):")
    print(f"      damping rel err  = {damp_rel:.4f}")
    print(f"      friction rel err = {fric_rel:.4f}")
    print(f"      payload mass     = {theta[2 * n_act]:.4f} kg (true {true_payload:.4f} kg, rel err {pay_rel:.4f})")
    print(f"  [2] Log-Cholesky SPD SysID (unknown full 10-DoF inertia, {elapsed_lc_ms:.2f} ms):")
    print(f"      damping rel err  = {lc_damp_rel:.4f}")
    print(f"      friction rel err = {lc_fric_rel:.4f}")
    print(f"      loaded body mass = {est_loaded.mass:.4f} kg (true {loaded_inertia.mass:.4f} kg, rel err {lc_mass_rel:.4f})")
    print(f"      loaded body CoM  = err {lc_com_err:.4f} m, torque RMSE = {lc_rmse:.4f} Nm, SPD = yes")

    report = common.Report()
    report.small(damp_rel, 0.03, "linear recovered joint damping relative error")
    report.small(fric_rel, 0.03, "linear recovered joint friction relative error")
    report.small(pay_rel, 0.02, "linear recovered payload mass relative error")
    report.small(lc_damp_rel, 0.03, "Log-Cholesky recovered joint damping relative error")
    report.small(lc_fric_rel, 0.03, "Log-Cholesky recovered joint friction relative error")
    report.small(lc_mass_rel, 0.02, "Log-Cholesky recovered loaded-body mass relative error")
    report.small(lc_com_err, 0.01, "Log-Cholesky recovered loaded-body CoM error (m)")
    report.small(lc_rmse, 2.0 * args.noise + 1e-3, "Log-Cholesky torque RMSE near noise floor")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
