"""08. System identification with PyTorch (`at.rnea` analytical parameter differentiation).

Recovers unknown joint damping, Coulomb friction, and an end-effector rigid-body payload mass from
noisy (q, v, a, tau) trajectory observations on Panda by differentiating directly through batched
`at.rnea(..., inertial_params=..., damping=..., friction=...)` on CPU or CUDA.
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


def _spatial_to_pi(inertia: arti.Inertia) -> np.ndarray:
    m = float(inertia.mass)
    c = np.asarray(inertia.com, dtype=np.float64)
    Ic = np.asarray(inertia.inertia_com, dtype=np.float64)
    Io = Ic + m * (float(np.dot(c, c)) * np.eye(3) - np.outer(c, c))
    return np.array([
        m, m * c[0], m * c[1], m * c[2],
        Io[0, 0], Io[0, 1], Io[1, 1], Io[0, 2], Io[1, 2], Io[2, 2],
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
        np.stack([_spatial_to_pi(nominal.inertia(b)) for b in range(nb)], axis=0),
        device=device, dtype=dtype)
    pi_pay_basis = torch.zeros_like(pi_nom)
    pi_pay_basis[payload_body] = torch.tensor(pi_unit_np, device=device, dtype=dtype)
    fvel = torch.full((nv,), v_scale, device=device, dtype=dtype)

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    # --8<-- [start:identify]
    # Optimize shared-across-batch parameters directly through analytical `at.rnea` parameter VJP
    damp_est = torch.zeros(n_act, device=device, dtype=dtype, requires_grad=True)
    fric_est = torch.zeros(n_act, device=device, dtype=dtype, requires_grad=True)
    pay_est = torch.zeros((), device=device, dtype=dtype, requires_grad=True)
    pad = torch.zeros(nv - n_act, device=device, dtype=dtype)

    opt = torch.optim.LBFGS([damp_est, fric_est, pay_est], lr=1.0, max_iter=20,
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
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    damp_np = damp_est.detach().cpu().numpy()
    fric_np = fric_est.detach().cpu().numpy()
    pay_val = float(pay_est.detach().cpu().item())

    damp_rel = float(np.linalg.norm(damp_np - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    fric_rel = float(np.linalg.norm(fric_np - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    pay_rel = abs(pay_val - true_payload) / true_payload

    print(f"08. System identification (PyTorch {device}, panda, N={args.samples}, {elapsed_ms:.2f} ms)")
    print(f"  damping rel err  = {damp_rel:.4f}")
    print(f"  friction rel err = {fric_rel:.4f}")
    print(f"  payload mass     = {pay_val:.4f} kg (true {true_payload:.4f} kg, rel err {pay_rel:.4f})")

    report = common.Report()
    report.small(damp_rel, 0.03, "recovered joint damping relative error")
    report.small(fric_rel, 0.03, "recovered joint friction relative error")
    report.small(pay_rel, 0.02, "recovered payload mass relative error")
    sys.exit(report.finish())


if __name__ == "__main__":
    main()
