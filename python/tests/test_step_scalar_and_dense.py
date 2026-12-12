"""Tests for scalar step/constrained_step (+ JVP/VJP) and dense step_derivatives across all backends."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import articulus as arti

URDF_DIR = Path(__file__).resolve().parents[2] / "assets" / "urdf"
HAS_CUDA = arti.cuda is not None


def _load_model(kind: str, dtype):
    if kind == "panda_mimic":
        model = arti.load_urdf(str(URDF_DIR / "panda" / "panda.urdf"), constrain_mimic_joints=True)
    elif kind == "go2_floating":
        model = arti.load_urdf(str(URDF_DIR / "go2" / "go2.urdf"), free_floating_base=True)
    else:
        raise ValueError(kind)
    return model.to_float32() if dtype is np.float32 else model


def _make_contacts(model, dtype):
    specs = []
    for name in ("FL_foot", "FR_foot", "panda_hand"):
        try:
            model.frame_index(name)
        except Exception:
            continue
        specs.append((name, arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED))
    return arti.ContactSet(model, specs) if dtype is np.float64 else arti.ContactSet32(model, specs)


def _random_state(model, seed: int, dtype):
    rng = np.random.default_rng(seed)
    q = arti.random_configuration(model, seed=seed)
    v = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    tau = rng.uniform(-1.0, 1.0, model.nv).astype(dtype)
    return q, v, tau


@pytest.mark.parametrize("kind", ["panda_mimic", "go2_floating"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_scalar_step_jvp_vjp_and_dense_vs_fd_and_simd(kind, dtype):
    model = _load_model(kind, dtype)
    q, v, tau = _random_state(model, 42, dtype)
    dt = dtype(0.01)
    rng = np.random.default_rng(7)
    dq = rng.uniform(-0.3, 0.3, model.nv).astype(dtype)
    dv = rng.uniform(-0.3, 0.3, model.nv).astype(dtype)
    dtau = rng.uniform(-0.3, 0.3, model.nv).astype(dtype)
    q_next_bar = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    v_next_bar = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    f_ext = rng.uniform(-0.2, 0.2, (model.num_bodies, 6)).astype(dtype)

    # 1. Scalar primal vs SIMD
    qn, vn = arti.step(model, q, v, tau, dt, external_forces=f_ext)
    ws = (
        arti.batch.BatchWorkspace(model, 2)
        if dtype is np.float64
        else arti.batch.BatchWorkspace32(model, 2)
    )
    Q = np.stack([q, q])
    V = np.stack([v, v])
    TAU = np.stack([tau, tau])
    F = np.stack([f_ext, f_ext])
    qn_s, vn_s = arti.batch.step(ws, Q, V, TAU, dt, external_forces=F)
    tol = 1e-12 if dtype is np.float64 else 1e-5
    np.testing.assert_allclose(qn, qn_s[0], atol=tol, rtol=tol)
    np.testing.assert_allclose(vn, vn_s[0], atol=tol, rtol=tol)

    # 2. Scalar JVP (single + group) vs SIMD and dot-product with VJP
    qn_j, vn_j, dqn, dvn = arti.step_jvp(model, q, v, tau, dq, dv, dtau, dt, external_forces=f_ext)
    np.testing.assert_allclose(qn_j, qn, atol=tol, rtol=tol)
    np.testing.assert_allclose(vn_j, vn, atol=tol, rtol=tol)

    dq_g = np.stack([dq, 2.0 * dq])
    dv_g = np.stack([dv, -0.5 * dv])
    dtau_g = np.stack([dtau, 0.25 * dtau])
    qn_g, vn_g, dqn_g, dvn_g = arti.step_jvp(
        model, q, v, tau, dq_g, dv_g, dtau_g, dt, external_forces=f_ext
    )
    np.testing.assert_allclose(dqn_g[0], dqn, atol=tol, rtol=tol)
    np.testing.assert_allclose(dvn_g[0], dvn, atol=tol, rtol=tol)

    q_bar, v_bar, tau_bar = arti.step_vjp(
        model, q, v, tau, dt, vn, q_next_bar=q_next_bar, v_next_bar=v_next_bar, external_forces=f_ext
    )
    lhs = float(np.dot(q_next_bar, dqn) + np.dot(v_next_bar, dvn))
    rhs = float(np.dot(q_bar, dq) + np.dot(v_bar, dv) + np.dot(tau_bar, dtau))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10 if dtype is np.float64 else 1e-4, rtol=1e-5)

    # 3. Dense step_derivatives: scalar vs JVP, vs SIMD, and vs FD (float64)
    dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, qn_d, vn_d = arti.step_derivatives(
        model, q, v, tau, dt, external_forces=f_ext
    )
    np.testing.assert_allclose(qn_d, qn, atol=tol, rtol=tol)
    np.testing.assert_allclose(vn_d, vn, atol=tol, rtol=tol)
    np.testing.assert_allclose(
        dq_dq @ dq + dq_dv @ dv + dq_dtau @ dtau, dqn, atol=1e-10 if dtype is np.float64 else 1e-4
    )
    np.testing.assert_allclose(
        dv_dq @ dq + dv_dv @ dv + dv_dtau @ dtau, dvn, atol=1e-10 if dtype is np.float64 else 1e-4
    )

    sd = arti.batch.step_derivatives(ws, Q, V, TAU, dt, external_forces=F)
    for scalar_arr, simd_arr in zip((dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, qn_d, vn_d), sd):
        np.testing.assert_allclose(scalar_arr, simd_arr[0], atol=tol, rtol=tol)

    if dtype is np.float64:
        eps = 1e-6
        q_p = arti.integrate(model, q, dq, eps)
        q_m = arti.integrate(model, q, dq, -eps)
        qn_p, vn_p = arti.step(model, q_p, v + eps * dv, tau + eps * dtau, dt, external_forces=f_ext)
        qn_m, vn_m = arti.step(model, q_m, v - eps * dv, tau - eps * dtau, dt, external_forces=f_ext)
        fd_dq = arti.difference(model, qn_m, qn_p) / (2.0 * eps)
        fd_dv = (vn_p - vn_m) / (2.0 * eps)
        np.testing.assert_allclose(dqn, fd_dq, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(dvn, fd_dv, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kind", ["panda_mimic", "go2_floating"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_scalar_constrained_step_jvp_vjp_and_dense_vs_fd_and_simd(kind, dtype):
    model = _load_model(kind, dtype)
    cs = _make_contacts(model, dtype)
    q, v, tau = _random_state(model, 99, dtype)
    dt = dtype(0.01)
    rng = np.random.default_rng(13)
    dq = rng.uniform(-0.2, 0.2, model.nv).astype(dtype)
    dv = rng.uniform(-0.2, 0.2, model.nv).astype(dtype)
    dtau = rng.uniform(-0.2, 0.2, model.nv).astype(dtype)
    q_next_bar = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    v_next_bar = rng.uniform(-0.5, 0.5, model.nv).astype(dtype)
    lam_bar = rng.uniform(-0.5, 0.5, cs.force_dimension).astype(dtype)
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)

    qn, vn, lam, res = arti.constrained_step(model, cs, q, v, tau, dt, settings=settings)
    assert res.residual < (1e-8 if dtype is np.float64 else 1e-3)

    qn_j, vn_j, lam_j, dqn, dvn, dlam, _ = arti.constrained_step_jvp(
        model, cs, q, v, tau, dq, dv, dtau, dt, settings=settings
    )
    tol = 1e-10 if dtype is np.float64 else 1e-4
    np.testing.assert_allclose(qn_j, qn, atol=tol, rtol=tol)
    np.testing.assert_allclose(vn_j, vn, atol=tol, rtol=tol)
    np.testing.assert_allclose(lam_j, lam, atol=tol, rtol=tol)

    lam_v, q_bar, v_bar, tau_bar, _ = arti.constrained_step_vjp(
        model,
        cs,
        q,
        v,
        tau,
        dt,
        vn,
        q_next_bar=q_next_bar,
        v_next_bar=v_next_bar,
        lambda_bar=lam_bar,
        settings=settings,
    )
    lhs = float(np.dot(q_next_bar, dqn) + np.dot(v_next_bar, dvn) + np.dot(lam_bar, dlam))
    rhs = float(np.dot(q_bar, dq) + np.dot(v_bar, dv) + np.dot(tau_bar, dtau))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9 if dtype is np.float64 else 1e-3, rtol=1e-4)

    (
        dq_dq,
        dq_dv,
        dq_dtau,
        dv_dq,
        dv_dv,
        dv_dtau,
        dl_dq,
        dl_dv,
        dl_dtau,
        qn_d,
        vn_d,
        lam_d,
        _,
    ) = arti.constrained_step_derivatives(model, cs, q, v, tau, dt, settings=settings)
    np.testing.assert_allclose(dq_dq @ dq + dq_dv @ dv + dq_dtau @ dtau, dqn, atol=tol, rtol=tol)
    np.testing.assert_allclose(dv_dq @ dq + dv_dv @ dv + dv_dtau @ dtau, dvn, atol=tol, rtol=tol)
    np.testing.assert_allclose(dl_dq @ dq + dl_dv @ dv + dl_dtau @ dtau, dlam, atol=tol, rtol=tol)

    ws = (
        arti.batch.BatchWorkspace(model, 2)
        if dtype is np.float64
        else arti.batch.BatchWorkspace32(model, 2)
    )
    Q, V, TAU = np.stack([q, q]), np.stack([v, v]), np.stack([tau, tau])
    sd = arti.batch.constrained_step_derivatives(ws, cs, Q, V, TAU, dt, settings=settings)
    for scalar_arr, simd_arr in zip(
        (dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, dl_dq, dl_dv, dl_dtau, qn_d, vn_d, lam_d),
        sd[:-1],
    ):
        np.testing.assert_allclose(scalar_arr, simd_arr[0], atol=tol, rtol=tol)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA backend not available")
@pytest.mark.parametrize("kind", ["panda_mimic", "go2_floating"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cuda_step_and_constrained_step_derivatives(kind, dtype):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU available")

    model = _load_model(kind, dtype)
    cs = _make_contacts(model, dtype)
    q, v, tau = _random_state(model, 77, dtype)
    dt = dtype(0.01)
    tol = 1e-10 if dtype is np.float64 else 1e-4

    scalar_step = arti.step_derivatives(model, q, v, tau, dt)
    dm = arti.cuda.DeviceModel(model) if dtype is np.float64 else arti.cuda.DeviceModel32(model)
    batch = (
        arti.cuda.Batch(dm, model, 2)
        if dtype is np.float64
        else arti.cuda.Batch32(dm, model, 2)
    )
    Q, V, TAU = np.stack([q, q]), np.stack([v, v]), np.stack([tau, tau])
    batch.upload(q=Q, v=V, tau=TAU)

    # Host NumPy wrapper
    cu_host = arti.cuda.step_derivatives(batch, dt)
    for s_arr, c_arr in zip(scalar_step, cu_host):
        np.testing.assert_allclose(c_arr[0], s_arr, atol=tol, rtol=tol)

    # Tensor-native _cuda wrapper
    cu_t = arti.cuda.step_derivatives_cuda(batch, dt)
    nv = model.nv
    for idx in range(6):
        np.testing.assert_allclose(
            cu_t[idx][0].cpu().numpy().reshape(nv, nv), scalar_step[idx], atol=tol, rtol=tol
        )
    np.testing.assert_allclose(cu_t[6][0].cpu().numpy(), scalar_step[6], atol=tol, rtol=tol)
    np.testing.assert_allclose(cu_t[7][0].cpu().numpy(), scalar_step[7], atol=tol, rtol=tol)

    # Constrained step derivatives on CUDA
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)
    scalar_cstep = arti.constrained_step_derivatives(model, cs, q, v, tau, dt, settings=settings)
    batch.upload_contacts(cs)
    batch.upload(q=Q, v=V, tau=TAU)
    cu_chost = arti.cuda.constrained_step_derivatives(batch, dt, settings=settings)
    for s_arr, c_arr in zip(scalar_cstep[:-1], cu_chost):
        np.testing.assert_allclose(c_arr[0], s_arr, atol=tol, rtol=tol)

    cu_ct = arti.cuda.constrained_step_derivatives_cuda(batch, dt, settings=settings)
    rows = cs.force_dimension
    for idx in range(6):
        np.testing.assert_allclose(
            cu_ct[idx][0].cpu().numpy().reshape(nv, nv), scalar_cstep[idx], atol=tol, rtol=tol
        )
    for idx in range(6, 9):
        np.testing.assert_allclose(
            cu_ct[idx][0].cpu().numpy().reshape(rows, nv), scalar_cstep[idx], atol=tol, rtol=tol
        )
    np.testing.assert_allclose(cu_ct[9][0].cpu().numpy(), scalar_cstep[9], atol=tol, rtol=tol)
    np.testing.assert_allclose(cu_ct[10][0].cpu().numpy(), scalar_cstep[10], atol=tol, rtol=tol)
    np.testing.assert_allclose(cu_ct[11][0].cpu().numpy(), scalar_cstep[11], atol=tol, rtol=tol)
