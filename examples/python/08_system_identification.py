"""08. System identification: recovering joint damping, Coulomb friction, and end-effector payload.

Generates noisy (q, v, a, tau) observations on a Panda arm with unknown true joint damping,
dry friction, and an end-effector payload mass, then recovers all parameters via Gauss-Newton on
the inverse-dynamics residual using `articulus.rnea` and `articulus.frame_jacobian`.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import articulus as arti
import common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    robot = common.load_robot("panda", free_floating_base=False)
    nominal = robot.model
    nq, nv = nominal.nq, nominal.nv
    n_act = 7
    ee = nominal.frame_index("panda_ee")

    rng = np.random.default_rng(args.seed)
    true_damp = np.zeros(nv, dtype=np.float64)
    true_fric = np.zeros(nv, dtype=np.float64)
    true_damp[:n_act] = rng.uniform(0.3, 1.5, size=n_act)
    true_fric[:n_act] = rng.uniform(0.2, 1.2, size=n_act)
    v_scale = 0.05
    true_payload = 1.75

    plant = nominal.with_damping(true_damp).with_friction(true_fric, v_scale)
    q_base = np.asarray(arti.neutral(nominal), dtype=np.float64)
    g_mag = float(-nominal.gravity[2])

    qs = np.zeros((args.samples, nq), dtype=np.float64)
    vs = np.zeros((args.samples, nv), dtype=np.float64)
    accs = np.zeros((args.samples, nv), dtype=np.float64)
    taus_meas = np.zeros((args.samples, nv), dtype=np.float64)

    for s in range(args.samples):
        t = 0.04 * s
        w = 1.2 + 0.35 * np.arange(n_act)
        phase = 0.4 * np.arange(n_act)
        qs[s, :n_act] = q_base[:n_act] + 0.85 * np.sin(w * t + phase)
        vs[s, :n_act] = 0.85 * w * np.cos(w * t + phase)
        accs[s, :n_act] = -0.85 * (w ** 2) * np.sin(w * t + phase)
        tau_true = arti.rnea(plant, qs[s], vs[s], accs[s])
        J_ee = arti.frame_jacobian(nominal, qs[s], ee, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        taus_meas[s] = tau_true + J_ee[5, :] * (true_payload * g_mag) + rng.normal(0.0, args.noise, size=nv)

    # Solve linear least-squares normal equations for theta = [damping (7), friction (7), payload (1)]
    k = 2 * n_act + 1
    t0 = time.perf_counter()
    # --8<-- [start:identify]
    JTJ = np.zeros((k, k), dtype=np.float64)
    JTr = np.zeros(k, dtype=np.float64)
    for s in range(args.samples):
        tau_nom = arti.rnea(nominal, qs[s], vs[s], accs[s])
        J_ee = arti.frame_jacobian(nominal, qs[s], ee, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        r0 = tau_nom[:n_act] - taus_meas[s, :n_act]
        Phi = np.zeros((n_act, k), dtype=np.float64)
        Phi[np.arange(n_act), np.arange(n_act)] = vs[s, :n_act]
        Phi[np.arange(n_act), n_act + np.arange(n_act)] = np.tanh(vs[s, :n_act] / v_scale)
        Phi[:, 2 * n_act] = J_ee[5, :n_act] * g_mag
        JTJ += Phi.T @ Phi
        JTr += Phi.T @ r0

    theta = np.linalg.solve(JTJ + 1e-9 * np.eye(k), -JTr)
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
