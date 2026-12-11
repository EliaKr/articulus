"""08. System identification: recovering joint damping, Coulomb friction, and end-effector payload.

Generates noisy (q, v, a, tau) observations on a Panda arm with unknown true joint damping,
dry friction, and an unknown rigid-body payload attached at `panda_ee`, then recovers all 15
parameters in one batched pass via Articulus's analytical dense RNEA torque regressor
(`articulus.batch.joint_torque_regressor`).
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
    m_tot = float(base.mass) + mass_pay
    c_base = np.asarray(base.com, dtype=np.float64)
    c_tot = (float(base.mass) * c_base + mass_pay * r) / m_tot

    def parallel_axis(m: float, d: np.ndarray) -> np.ndarray:
        return m * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))

    Ic_tot = (np.asarray(base.inertia_com, dtype=np.float64)
              + parallel_axis(float(base.mass), c_base - c_tot)
              + parallel_axis(mass_pay, r - c_tot))
    return arti.Inertia(m_tot, c_tot, Ic_tot)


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

    # Solve linear least-squares normal equations for theta = [damping (7), friction (7), payload (1)]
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
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    damp_rel = float(np.linalg.norm(theta[:n_act] - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    fric_rel = float(np.linalg.norm(theta[n_act:2 * n_act] - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    pay_rel = abs(float(theta[2 * n_act]) - true_payload) / true_payload

    print(f"08. System identification (Python, panda, N={args.samples}, noise={args.noise:.3f} Nm, {elapsed_ms:.2f} ms)")
    print(f"  damping rel err  = {damp_rel:.4f}")
    print(f"  friction rel err = {fric_rel:.4f}")
    print(f"  payload mass     = {theta[2 * n_act]:.4f} kg (true {true_payload:.4f} kg, rel err {pay_rel:.4f})")

    report = common.Report()
    report.small(damp_rel, 0.03, "recovered joint damping relative error")
    report.small(fric_rel, 0.03, "recovered joint friction relative error")
    report.small(pay_rel, 0.02, "recovered payload mass relative error")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
