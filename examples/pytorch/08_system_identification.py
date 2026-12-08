"""08. System identification with PyTorch (`at.rnea` + `at.frame_jacobian`).

Recovers unknown joint damping, Coulomb friction, and an end-effector payload mass from noisy
(q, v, a, tau) trajectory observations on Panda via batched inverse dynamics on CPU or CUDA.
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
    g_mag = float(-nominal.gravity[2])

    plant = nominal.with_damping(true_damp).with_friction(true_fric, v_scale)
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
    ws_plant = at.make_workspace(plant, args.samples, device=device)
    ws_nom = at.make_workspace(nominal, args.samples, device=device)

    with torch.no_grad():
        tau_true = at.rnea(plant, qs, vs, accs, workspace=ws_plant)
        J_ee = at.frame_jacobian(nominal, qs, ee, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, workspace=ws_nom)
        noise = torch.tensor(rng.normal(0.0, args.noise, size=(args.samples, nv)), device=device, dtype=dtype)
        taus_meas = tau_true + J_ee[:, 5, :] * (true_payload * g_mag) + noise

    # Batched Gauss-Newton identification on GPU/CPU
    k = 2 * n_act + 1
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    # --8<-- [start:identify]
    with torch.no_grad():
        tau_nom = at.rnea(nominal, qs, vs, accs, workspace=ws_nom)
        J_ee = at.frame_jacobian(nominal, qs, ee, reference=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, workspace=ws_nom)
        r0 = tau_nom[:, :n_act] - taus_meas[:, :n_act]  # (N, 7)
        Phi = torch.zeros(args.samples, n_act, k, device=device, dtype=dtype)
        idx = torch.arange(n_act, device=device)
        Phi[:, idx, idx] = vs[:, :n_act]
        Phi[:, idx, n_act + idx] = torch.tanh(vs[:, :n_act] / v_scale)
        Phi[:, :, 2 * n_act] = J_ee[:, 5, :n_act] * g_mag
        JTJ = torch.einsum("sji,sjl->il", Phi, Phi) + 1e-9 * torch.eye(k, device=device, dtype=dtype)
        JTr = torch.einsum("sji,sj->i", Phi, r0)
        theta = torch.linalg.solve(JTJ, -JTr).cpu().numpy()
    # --8<-- [end:identify]
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    damp_rel = float(np.linalg.norm(theta[:n_act] - true_damp[:n_act]) / np.linalg.norm(true_damp[:n_act]))
    fric_rel = float(np.linalg.norm(theta[n_act:2 * n_act] - true_fric[:n_act]) / np.linalg.norm(true_fric[:n_act]))
    pay_rel = abs(float(theta[2 * n_act]) - true_payload) / true_payload

    print(f"08. System identification (PyTorch {device}, panda, N={args.samples}, {elapsed_ms:.2f} ms)")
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
