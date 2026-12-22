"""08. System identification with PyTorch: linear payload vs. physically-consistent Log-Cholesky SysID.

Recovers unknown joint damping, Coulomb friction, and end-effector payload inertia from noisy
(q, v, a, tau) trajectory observations on Panda by differentiating directly through batched
`at.rnea(..., inertial_params=..., damping=..., friction=...)` on CPU or CUDA:
  1. Known payload offset: optimizes scalar payload mass + damping + friction via L-BFGS.
  2. Alternative — Physically-consistent Log-Cholesky SysID: drops the known-offset assumption and
     optimizes the full 10-DoF inertia of `panda_link7` on the unconstrained Log-Cholesky SPD
     manifold via `at.log_cholesky_to_inertial_params`, guaranteeing strict physical consistency.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import articulus as arti
import common

try:
    import torch
    import articulus.torch as at
except ImportError:
    print("PyTorch is not installed; skipping example 08.")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available() and arti.cuda is not None
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64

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
    plant = (nominal.with_inertia(payload_body, loaded_inertia)
             .with_damping(true_damp)
             .with_friction(true_fric, v_scale))
    q_base = np.asarray(arti.neutral(nominal), dtype=np.float64)

    t = 0.04 * np.arange(args.samples)[:, None]
    w = (1.2 + 0.35 * np.arange(n_act))[None, :]
    phase = (0.4 * np.arange(n_act))[None, :]
    qs_np = np.repeat(q_base[None, :], args.samples, axis=0)
    vs_np = np.zeros((args.samples, nv), dtype=np.float64)
    as_np = np.zeros((args.samples, nv), dtype=np.float64)
    qs_np[:, :n_act] = q_base[:n_act] + 0.85 * np.sin(w * t + phase)
    vs_np[:, :n_act] = 0.85 * w * np.cos(w * t + phase)
    as_np[:, :n_act] = -0.85 * (w ** 2) * np.sin(w * t + phase)

    qs = torch.tensor(qs_np, device=device, dtype=dtype)
    vs = torch.tensor(vs_np, device=device, dtype=dtype)
    accs = torch.tensor(as_np, device=device, dtype=dtype)

    with torch.no_grad():
        tau_true = at.rnea(plant, qs, vs, accs)
        noise = torch.tensor(rng.normal(0.0, args.noise, size=(args.samples, nv)), device=device, dtype=dtype)
        taus_meas = tau_true + noise

    pi_nom = torch.tensor(
        np.stack([arti.inertial_params_from_inertia(nominal.inertia(b)) for b in range(nb)], axis=0),
        device=device, dtype=dtype)
    pi_pay_basis = torch.zeros_like(pi_nom)
    pi_pay_basis[payload_body] = torch.tensor(pi_unit_np, device=device, dtype=dtype)
    fvel = torch.full((nv,), v_scale, device=device, dtype=dtype)
    pad = torch.zeros(nv - n_act, device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Approach 1: Known payload offset via analytical `at.rnea` VJP
    # ------------------------------------------------------------------
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    # --8<-- [start:identify]
    # Optimize shared-across-batch parameters directly through analytical `at.rnea` parameter VJP
    damp_est = torch.zeros(n_act, device=device, dtype=dtype, requires_grad=True)
    fric_est = torch.zeros(n_act, device=device, dtype=dtype, requires_grad=True)
    pay_est = torch.zeros((), device=device, dtype=dtype, requires_grad=True)

    opt = torch.optim.LBFGS([damp_est, fric_est, pay_est], lr=1.0, max_iter=60,
                            tolerance_grad=1e-12, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        pi = pi_nom + pay_est * pi_pay_basis
        damp = torch.cat([damp_est, pad])
        fric = torch.cat([fric_est, pad])
        tau_pred = at.rnea(nominal, qs, vs, accs,
                           inertial_params=pi, damping=damp, friction=fric,
                           friction_velocity=fvel)
        loss = 0.5 * (tau_pred[:, :n_act] - taus_meas[:, :n_act]).square().mean()
        loss.backward()
        return loss

    opt.step(closure)
    # --8<-- [end:identify]
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_lin_ms = (time.perf_counter() - t0) * 1e3

    # ------------------------------------------------------------------
    # Approach 2 (Alternative): Physically-consistent Log-Cholesky SysID
    # ------------------------------------------------------------------
    if use_cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    # --8<-- [start:identify_log_cholesky]
    # Drop the known-offset assumption: optimize the full 10-DoF inertia of `panda_link7`
    # on the unconstrained Log-Cholesky SPD manifold via `at.log_cholesky_to_inertial_params`.
    lc_damp = torch.zeros(n_act, device=device, dtype=dtype, requires_grad=True)
    lc_fric = torch.zeros(n_act, device=device, dtype=dtype, requires_grad=True)
    theta_lc = at.inertial_params_to_log_cholesky(pi_nom[payload_body]).detach().clone().requires_grad_(True)
    body_mask = torch.zeros((nb, 1), device=device, dtype=dtype)
    body_mask[payload_body] = 1.0

    opt_lc = torch.optim.LBFGS([lc_damp, lc_fric, theta_lc], lr=1.0, max_iter=300,
                               history_size=50, tolerance_grad=1e-12, tolerance_change=1e-15,
                               line_search_fn="strong_wolfe")

    def closure_lc():
        opt_lc.zero_grad()
        pi_body = at.log_cholesky_to_inertial_params(theta_lc)
        pi = pi_nom * (1.0 - body_mask) + body_mask * pi_body
        tau_pred = at.rnea(nominal, qs, vs, accs,
                           inertial_params=pi,
                           damping=torch.cat([lc_damp, pad]),
                           friction=torch.cat([lc_fric, pad]),
                           friction_velocity=fvel)
        loss = 0.5 * (tau_pred[:, :n_act] - taus_meas[:, :n_act]).square().mean()
        loss.backward()
        return loss

    opt_lc.step(closure_lc)
    pi_est = at.log_cholesky_to_inertial_params(theta_lc.detach())
    # Round-trip verifies strict physical consistency (J(pi_est) > 0)
    _ = at.inertial_params_to_log_cholesky(pi_est)
    # --8<-- [end:identify_log_cholesky]
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_lc_ms = (time.perf_counter() - t1) * 1e3

    damp_np = damp_est.detach().cpu().numpy()
    fric_np = fric_est.detach().cpu().numpy()
    pay_val = float(pay_est.detach().cpu().item())
    damp_rel = float(np.linalg.norm(damp_np - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    fric_rel = float(np.linalg.norm(fric_np - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    pay_rel = abs(pay_val - true_payload) / true_payload

    est_loaded = arti.inertia_from_inertial_params(pi_est.cpu().numpy())
    lc_damp_rel = float(np.linalg.norm(lc_damp.detach().cpu().numpy() - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    lc_fric_rel = float(np.linalg.norm(lc_fric.detach().cpu().numpy() - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    lc_mass_rel = abs(float(est_loaded.mass) - float(loaded_inertia.mass)) / float(loaded_inertia.mass)
    lc_com_err = float(np.linalg.norm(np.asarray(est_loaded.com) - np.asarray(loaded_inertia.com)))
    with torch.no_grad():
        pi_final = pi_nom * (1.0 - body_mask) + body_mask * pi_est
        tau_lc = at.rnea(nominal, qs, vs, accs, inertial_params=pi_final,
                         damping=torch.cat([lc_damp, pad]),
                         friction=torch.cat([lc_fric, pad]),
                         friction_velocity=fvel)
        lc_rmse = float((tau_lc[:, :n_act] - taus_meas[:, :n_act]).square().mean().sqrt().item())

    print(f"08. System identification (PyTorch {device}, panda, N={args.samples}, noise={args.noise:.3f} Nm)")
    print(f"  [1] Known-offset L-BFGS ({elapsed_lin_ms:.2f} ms):")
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
