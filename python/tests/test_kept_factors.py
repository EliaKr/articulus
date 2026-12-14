"""Tests for public opaque AbaFactors handles on articulus.batch (aba & step)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import articulus
from articulus import batch

URDF = Path(__file__).resolve().parents[2] / "assets" / "urdf" / "go2" / "go2.urdf"


@pytest.mark.parametrize("precision", ["double", "float"])
def test_aba_and_step_kept_factors_match_recompute(precision):
    dtype = np.float64 if precision == "double" else np.float32
    model = articulus.load_urdf(str(URDF))
    if precision == "float":
        model = model.to_float32()
    ws_type = batch.BatchWorkspace if precision == "double" else batch.BatchWorkspace32
    factors_type = batch.AbaFactors if precision == "double" else batch.AbaFactors32

    robots = 12
    ws = ws_type(model, robots, threads=2)
    rng = np.random.default_rng(7)
    q = np.ascontiguousarray(rng.uniform(-0.3, 0.3, (robots, model.nq)), dtype=dtype)
    v = np.ascontiguousarray(rng.uniform(-0.5, 0.5, (robots, model.nv)), dtype=dtype)
    tau = np.ascontiguousarray(rng.uniform(-2.0, 2.0, (robots, model.nv)), dtype=dtype)
    a_bar = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=dtype)
    q_bar_in = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=dtype)
    v_bar_in = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=dtype)

    tol = 1e-12 if precision == "double" else 1e-5

    # ABA forward + VJP with kept factors
    a_ref = np.asarray(batch.aba(ws, q, v, tau))
    a_kept, aba_factors = batch.aba(ws, q, v, tau, keep_factors=True)
    assert isinstance(aba_factors, factors_type)
    assert aba_factors.robots == robots
    assert aba_factors.nv == model.nv
    np.testing.assert_allclose(np.asarray(a_kept), a_ref, rtol=tol, atol=tol)

    vjp_ref = [np.asarray(x) for x in batch.aba_vjp(ws, q, v, tau, a_bar)]
    vjp_kept = [np.asarray(x) for x in batch.aba_vjp(ws, q, v, tau, a_bar, factors=aba_factors)]
    for got, exp in zip(vjp_kept, vjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    # Step forward + VJP with kept factors
    dt = dtype(0.002)
    qn_ref, vn_ref = (np.asarray(x) for x in batch.step(ws, q, v, tau, dt))
    qn_kept, vn_kept, step_factors = batch.step(ws, q, v, tau, dt, keep_factors=True)
    assert isinstance(step_factors, factors_type)
    np.testing.assert_allclose(np.asarray(qn_kept), qn_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(vn_kept), vn_ref, rtol=tol, atol=tol)

    svjp_ref = [
        np.asarray(x)
        for x in batch.step_vjp(ws, q, v, tau, dt, vn_ref, q_next_bar=q_bar_in, v_next_bar=v_bar_in)
    ]
    svjp_kept = [
        np.asarray(x)
        for x in batch.step_vjp(
            ws, q, v, tau, dt, vn_kept, q_next_bar=q_bar_in, v_next_bar=v_bar_in,
            factors=step_factors
        )
    ]
    for got, exp in zip(svjp_kept, svjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    # Parameter version guard: mutating workspace parameters must reject stale factors
    ws.upload_gravity(np.ascontiguousarray(np.tile([0.0, 0.0, -9.8], (robots, 1)), dtype=dtype))
    with pytest.raises(RuntimeError, match="parameters changed"):
        batch.step_vjp(
            ws, q, v, tau, dt, vn_kept, q_next_bar=q_bar_in, v_next_bar=v_bar_in,
            factors=step_factors
        )
    with pytest.raises(RuntimeError, match="parameters changed"):
        batch.aba_vjp(ws, q, v, tau, a_bar, factors=aba_factors)


@pytest.mark.parametrize("precision", ["double", "float"])
def test_cuda_aba_and_step_kept_factors_match_recompute(precision):
    torch = pytest.importorskip("torch")
    if articulus.cuda is None or not articulus.cuda.is_available() or not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    C = articulus.cuda
    dtype = np.float64 if precision == "double" else np.float32
    tdtype = torch.float64 if precision == "double" else torch.float32
    model = articulus.load_urdf(str(URDF))
    if precision == "float":
        model = model.to_float32()
    dm_type = C.DeviceModel if precision == "double" else C.DeviceModel32
    batch_type = C.Batch if precision == "double" else C.Batch32
    factors_type = C.AbaFactors if precision == "double" else C.AbaFactors32

    robots = 16
    dm = dm_type(model)
    b = batch_type(dm, model, robots)
    rng = np.random.default_rng(11)
    q = torch.tensor(rng.uniform(-0.3, 0.3, (robots, model.nq)), dtype=tdtype, device="cuda")
    v = torch.tensor(rng.uniform(-0.5, 0.5, (robots, model.nv)), dtype=tdtype, device="cuda")
    tau = torch.tensor(rng.uniform(-2.0, 2.0, (robots, model.nv)), dtype=tdtype, device="cuda")
    a_bar = torch.tensor(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=tdtype, device="cuda")
    q_bar_in = torch.tensor(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=tdtype, device="cuda")
    v_bar_in = torch.tensor(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=tdtype, device="cuda")

    tol = 1e-12 if precision == "double" else 1e-5
    to_np = lambda x: torch.from_dlpack(x).detach().cpu().numpy()

    # 1. Stateless DeviceModel aba_cuda / aba_vjp_cuda with kept factors
    a_ref = to_np(C.aba_cuda(dm, q, v, tau))
    a_kept, dm_factors = C.aba_cuda(dm, q, v, tau, keep_factors=True)
    assert isinstance(dm_factors, factors_type)
    assert dm_factors.robots == robots
    assert dm_factors.nv == model.nv
    np.testing.assert_allclose(to_np(a_kept), a_ref, rtol=tol, atol=tol)

    vjp_ref = [to_np(x) for x in C.aba_vjp_cuda(dm, q, v, tau, a_bar)]
    vjp_kept = [to_np(x) for x in C.aba_vjp_cuda(dm, q, v, tau, a_bar, factors=dm_factors)]
    for got, exp in zip(vjp_kept, vjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    # 2. Batch aba_cuda / aba_vjp_cuda with kept factors
    b.bind(q=q, v=v, tau=tau, a_bar=a_bar)
    a_b_kept, b_factors = C.aba_cuda(b, keep_factors=True)
    assert isinstance(b_factors, factors_type)
    np.testing.assert_allclose(to_np(a_b_kept), a_ref, rtol=tol, atol=tol)
    b_vjp_kept = [to_np(x) for x in C.aba_vjp_cuda(b, factors=b_factors)]
    for got, exp in zip(b_vjp_kept, vjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    # 3. Batch step_cuda / step_vjp_cuda with kept factors
    dt = dtype(0.002)
    qn_ref, vn_ref = C.step_cuda(b, dt)
    qn_kept, vn_kept, step_factors = C.step_cuda(b, dt, keep_factors=True)
    assert isinstance(step_factors, factors_type)
    np.testing.assert_allclose(to_np(qn_kept), to_np(qn_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(to_np(vn_kept), to_np(vn_ref), rtol=tol, atol=tol)

    svjp_ref = [
        to_np(x)
        for x in C.step_vjp_cuda(b, dt, vn_ref, q_next_bar=q_bar_in, v_next_bar=v_bar_in)
    ]
    svjp_kept = [
        to_np(x)
        for x in C.step_vjp_cuda(
            b, dt, vn_kept, q_next_bar=q_bar_in, v_next_bar=v_bar_in, factors=step_factors
        )
    ]
    for got, exp in zip(svjp_kept, svjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

