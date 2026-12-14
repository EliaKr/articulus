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
