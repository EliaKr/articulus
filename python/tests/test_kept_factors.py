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

    # inverse_mass_matvec forward + VJP with kept factors
    z_ref = np.asarray(batch.inverse_mass_matvec(ws, q, tau))
    z_kept, minv_factors = batch.inverse_mass_matvec(ws, q, tau, keep_factors=True)
    assert isinstance(minv_factors, factors_type)
    np.testing.assert_allclose(np.asarray(z_kept), z_ref, rtol=tol, atol=tol)
    mvjp_ref = [np.asarray(x) for x in batch.inverse_mass_matvec_vjp(ws, q, tau, a_bar)]
    mvjp_kept = [
        np.asarray(x)
        for x in batch.inverse_mass_matvec_vjp(ws, q, tau, a_bar, factors=minv_factors)
    ]
    for got, exp in zip(mvjp_kept, mvjp_ref):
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

    # 4. inverse_mass_matvec_cuda / inverse_mass_matvec_vjp_cuda (DeviceModel + Batch)
    z_ref = to_np(C.inverse_mass_matvec_cuda(dm, q, tau))
    z_kept, minv_f = C.inverse_mass_matvec_cuda(dm, q, tau, keep_factors=True)
    assert isinstance(minv_f, factors_type)
    np.testing.assert_allclose(to_np(z_kept), z_ref, rtol=tol, atol=tol)
    mvjp_ref = [to_np(x) for x in C.inverse_mass_matvec_vjp_cuda(dm, q, tau, a_bar)]
    mvjp_kept = [
        to_np(x) for x in C.inverse_mass_matvec_vjp_cuda(dm, q, tau, a_bar, factors=minv_f)
    ]
    for got, exp in zip(mvjp_kept, mvjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    b.unbind()
    b.bind(q=q, dtau=tau, y_bar=a_bar)
    zb_kept, b_minv_f = C.inverse_mass_matvec_cuda(b, keep_factors=True)
    np.testing.assert_allclose(to_np(zb_kept), z_ref, rtol=tol, atol=tol)
    bmvjp_kept = [to_np(x) for x in C.inverse_mass_matvec_vjp_cuda(b, factors=b_minv_f)]
    for got, exp in zip(bmvjp_kept, mvjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)


def _go2_contacts(model, precision):
    names = list(model.frame_names)
    frames = []
    for leg in ("FL", "FR", "RL", "RR"):
        link = f"{leg}_foot"
        fid = names.index(link) if link in names else model.add_frame(
            f"test_{link}", model.body_index(link)
        )
        frames.append((fid, articulus.ContactKind.POINT))
    cls = articulus.ContactSet if precision == "double" else articulus.ContactSet32
    return cls(model, frames)


@pytest.mark.parametrize("precision", ["double", "float"])
@pytest.mark.parametrize("solver", [articulus.ConstraintSolver.RECURSIVE, articulus.ConstraintSolver.DIRECT])
def test_constrained_aba_and_step_kept_factors_match_recompute(precision, solver):
    dtype = np.float64 if precision == "double" else np.float32
    model = articulus.load_urdf(str(URDF), free_floating_base=True)
    if precision == "float":
        model = model.to_float32()
    contacts = _go2_contacts(model, precision)
    ws_type = batch.BatchWorkspace if precision == "double" else batch.BatchWorkspace32
    factors_type = (
        batch.ConstrainedAbaFactors if precision == "double" else batch.ConstrainedAbaFactors32
    )
    settings = articulus.ConstraintSettings(solver=solver, Kd=10.0)
    other_solver = (
        articulus.ConstraintSolver.DIRECT
        if solver == articulus.ConstraintSolver.RECURSIVE
        else articulus.ConstraintSolver.RECURSIVE
    )
    other_settings = articulus.ConstraintSettings(solver=other_solver, Kd=10.0)

    robots = 8
    ws = ws_type(model, robots, threads=2)
    rng = np.random.default_rng(19)
    q = np.tile(np.asarray(articulus.neutral(model), dtype=dtype), (robots, 1))
    q[:, 7:] += rng.uniform(-0.15, 0.15, (robots, model.nq - 7)).astype(dtype)
    q = np.ascontiguousarray(q, dtype=dtype)
    v = np.ascontiguousarray(rng.uniform(-0.3, 0.3, (robots, model.nv)), dtype=dtype)
    tau = np.ascontiguousarray(rng.uniform(-1.5, 1.5, (robots, model.nv)), dtype=dtype)
    a_bar = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=dtype)
    lam_bar = np.ascontiguousarray(
        rng.uniform(-1.0, 1.0, (robots, contacts.force_dimension)), dtype=dtype
    )
    q_bar_in = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=dtype)
    v_bar_in = np.ascontiguousarray(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=dtype)

    # In float32, recursive proximal conditioning (1/mu ~ 1e3) amplifies reduction-order
    # rounding between cooperative (Warp/Block) primal and ThreadPerItem recompute VJPs.
    tol = (
        1e-10
        if precision == "double"
        else (5e-3 if solver == articulus.ConstraintSolver.RECURSIVE else 1e-4)
    )

    # 1. constrained_aba + constrained_aba_vjp
    a_ref, lam_ref, _ = batch.constrained_aba(ws, contacts, q, v, tau, settings=settings)
    a_k, lam_k, _, aba_f = batch.constrained_aba(
        ws, contacts, q, v, tau, settings=settings, keep_factors=True
    )
    assert isinstance(aba_f, factors_type)
    assert aba_f.robots == robots
    assert aba_f.nv == model.nv
    assert aba_f.force_dimension == contacts.force_dimension
    np.testing.assert_allclose(np.asarray(a_k), np.asarray(a_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(lam_k), np.asarray(lam_ref), rtol=tol, atol=tol)

    vjp_ref = batch.constrained_aba_vjp(
        ws, contacts, q, v, tau, a_bar, lambda_bar=lam_bar, settings=settings
    )
    vjp_k = batch.constrained_aba_vjp(
        ws, contacts, q, v, tau, a_bar, lambda_bar=lam_bar, settings=settings, factors=aba_f
    )
    for got, exp in zip(vjp_k[:5], vjp_ref[:5]):
        np.testing.assert_allclose(np.asarray(got), np.asarray(exp), rtol=tol, atol=tol)

    # Solver mismatch guard
    with pytest.raises(ValueError, match="solver"):
        batch.constrained_aba_vjp(
            ws, contacts, q, v, tau, a_bar, lambda_bar=lam_bar, settings=other_settings,
            factors=aba_f,
        )

    # 2. constrained_step + constrained_step_vjp
    dt = dtype(0.001)
    qn_ref, vn_ref, ls_ref, _ = batch.constrained_step(
        ws, contacts, q, v, tau, dt, settings=settings
    )
    qn_k, vn_k, ls_k, _, step_f = batch.constrained_step(
        ws, contacts, q, v, tau, dt, settings=settings, keep_factors=True
    )
    assert isinstance(step_f, factors_type)
    np.testing.assert_allclose(np.asarray(qn_k), np.asarray(qn_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(vn_k), np.asarray(vn_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(ls_k), np.asarray(ls_ref), rtol=tol, atol=tol)

    svjp_ref = batch.constrained_step_vjp(
        ws, contacts, q, v, tau, dt, vn_ref, q_next_bar=q_bar_in, v_next_bar=v_bar_in,
        lambda_bar=lam_bar, settings=settings,
    )
    svjp_k = batch.constrained_step_vjp(
        ws, contacts, q, v, tau, dt, vn_k, q_next_bar=q_bar_in, v_next_bar=v_bar_in,
        lambda_bar=lam_bar, settings=settings, factors=step_f,
    )
    for got, exp in zip(svjp_k[:4], svjp_ref[:4]):
        np.testing.assert_allclose(np.asarray(got), np.asarray(exp), rtol=tol, atol=tol)

    # 3. impulse_dynamics + impulse_dynamics_vjp
    rest = dtype(0.25)
    vp_ref, imp_ref, _ = batch.impulse_dynamics(
        ws, contacts, q, v, restitution=rest, settings=settings
    )
    vp_k, imp_k, _, imp_f = batch.impulse_dynamics(
        ws, contacts, q, v, restitution=rest, settings=settings, keep_factors=True
    )
    assert isinstance(imp_f, factors_type)
    np.testing.assert_allclose(np.asarray(vp_k), np.asarray(vp_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(imp_k), np.asarray(imp_ref), rtol=tol, atol=tol)
    ivjp_ref = batch.impulse_dynamics_vjp(
        ws, contacts, q, v, v_bar_in, impulse_bar=lam_bar, restitution=rest, settings=settings
    )
    ivjp_k = batch.impulse_dynamics_vjp(
        ws, contacts, q, v, v_bar_in, impulse_bar=lam_bar, restitution=rest, settings=settings,
        factors=imp_f,
    )
    for got, exp in zip(ivjp_k[:4], ivjp_ref[:4]):
        np.testing.assert_allclose(np.asarray(got), np.asarray(exp), rtol=tol, atol=tol)

    # Parameter version guard
    ws.upload_gravity(np.ascontiguousarray(np.tile([0.0, 0.0, -9.8], (robots, 1)), dtype=dtype))
    with pytest.raises(RuntimeError, match="parameters changed"):
        batch.constrained_step_vjp(
            ws, contacts, q, v, tau, dt, vn_k, q_next_bar=q_bar_in, v_next_bar=v_bar_in,
            lambda_bar=lam_bar, settings=settings, factors=step_f,
        )


@pytest.mark.parametrize("precision", ["double", "float"])
@pytest.mark.parametrize("solver", [articulus.ConstraintSolver.RECURSIVE, articulus.ConstraintSolver.DIRECT])
def test_cuda_constrained_aba_and_step_kept_factors_match_recompute(precision, solver):
    torch = pytest.importorskip("torch")
    if articulus.cuda is None or not articulus.cuda.is_available() or not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    C = articulus.cuda
    dtype = np.float64 if precision == "double" else np.float32
    tdtype = torch.float64 if precision == "double" else torch.float32
    model = articulus.load_urdf(str(URDF), free_floating_base=True)
    if precision == "float":
        model = model.to_float32()
    contacts = _go2_contacts(model, precision)
    dm_type = C.DeviceModel if precision == "double" else C.DeviceModel32
    batch_type = C.Batch if precision == "double" else C.Batch32
    factors_type = (
        C.ConstrainedAbaFactors if precision == "double" else C.ConstrainedAbaFactors32
    )
    settings = articulus.ConstraintSettings(solver=solver, Kd=10.0)
    other_solver = (
        articulus.ConstraintSolver.DIRECT
        if solver == articulus.ConstraintSolver.RECURSIVE
        else articulus.ConstraintSolver.RECURSIVE
    )
    other_settings = articulus.ConstraintSettings(solver=other_solver, Kd=10.0)

    robots = 8
    dm = dm_type(model)
    b = batch_type(dm, model, robots)
    b.upload_contacts(contacts)
    rng = np.random.default_rng(23)
    q_np = np.tile(np.asarray(articulus.neutral(model), dtype=dtype), (robots, 1))
    q_np[:, 7:] += rng.uniform(-0.15, 0.15, (robots, model.nq - 7)).astype(dtype)
    q = torch.tensor(q_np, dtype=tdtype, device="cuda")
    v = torch.tensor(rng.uniform(-0.3, 0.3, (robots, model.nv)), dtype=tdtype, device="cuda")
    tau = torch.tensor(rng.uniform(-1.5, 1.5, (robots, model.nv)), dtype=tdtype, device="cuda")
    a_bar = torch.tensor(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=tdtype, device="cuda")
    lam_bar = torch.tensor(
        rng.uniform(-1.0, 1.0, (robots, contacts.force_dimension)), dtype=tdtype, device="cuda"
    )
    q_bar_in = torch.tensor(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=tdtype, device="cuda")
    v_bar_in = torch.tensor(rng.uniform(-1.0, 1.0, (robots, model.nv)), dtype=tdtype, device="cuda")
    b.bind(q=q, v=v, tau=tau)

    # In float32, recursive proximal conditioning (1/mu ~ 1e3) amplifies reduction-order
    # rounding between cooperative (Warp/Block) primal and ThreadPerItem recompute VJPs.
    tol = (
        1e-10
        if precision == "double"
        else (5e-3 if solver == articulus.ConstraintSolver.RECURSIVE else 1e-4)
    )
    to_np = lambda x: torch.from_dlpack(x).detach().cpu().numpy()

    # 1. constrained_aba_cuda + constrained_aba_vjp_cuda
    a_ref, lam_ref = C.constrained_aba_cuda(b, settings=settings)
    a_k, lam_k, aba_f = C.constrained_aba_cuda(b, settings=settings, keep_factors=True)
    assert isinstance(aba_f, factors_type)
    assert aba_f.force_dimension == contacts.force_dimension
    np.testing.assert_allclose(to_np(a_k), to_np(a_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(to_np(lam_k), to_np(lam_ref), rtol=tol, atol=tol)

    vjp_ref = [
        to_np(x)
        for x in C.constrained_aba_vjp_cuda(b, a_bar, lambda_bar=lam_bar, settings=settings)
    ]
    vjp_k = [
        to_np(x)
        for x in C.constrained_aba_vjp_cuda(
            b, a_bar, lambda_bar=lam_bar, settings=settings, factors=aba_f
        )
    ]
    for got, exp in zip(vjp_k, vjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    with pytest.raises(ValueError, match="solver"):
        C.constrained_aba_vjp_cuda(
            b, a_bar, lambda_bar=lam_bar, settings=other_settings, factors=aba_f
        )

    # 2. constrained_step_cuda + constrained_step_vjp_cuda
    dt = dtype(0.001)
    qn_ref, vn_ref, ls_ref = C.constrained_step_cuda(b, dt, settings=settings)
    qn_k, vn_k, ls_k, step_f = C.constrained_step_cuda(
        b, dt, settings=settings, keep_factors=True
    )
    assert isinstance(step_f, factors_type)
    np.testing.assert_allclose(to_np(qn_k), to_np(qn_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(to_np(vn_k), to_np(vn_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(to_np(ls_k), to_np(ls_ref), rtol=tol, atol=tol)

    svjp_ref = [
        to_np(x)
        for x in C.constrained_step_vjp_cuda(
            b, dt, vn_ref, q_next_bar=q_bar_in, v_next_bar=v_bar_in, lambda_bar=lam_bar,
            settings=settings,
        )
    ]
    svjp_k = [
        to_np(x)
        for x in C.constrained_step_vjp_cuda(
            b, dt, vn_k, q_next_bar=q_bar_in, v_next_bar=v_bar_in, lambda_bar=lam_bar,
            settings=settings, factors=step_f,
        )
    ]
    for got, exp in zip(svjp_k, svjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)

    # 3. impulse_dynamics_cuda + impulse_dynamics_vjp_cuda
    rest = dtype(0.25)
    vp_ref, imp_ref = C.impulse_dynamics_cuda(b, restitution=rest, settings=settings)
    vp_k, imp_k, imp_f = C.impulse_dynamics_cuda(
        b, restitution=rest, settings=settings, keep_factors=True
    )
    assert isinstance(imp_f, factors_type)
    np.testing.assert_allclose(to_np(vp_k), to_np(vp_ref), rtol=tol, atol=tol)
    np.testing.assert_allclose(to_np(imp_k), to_np(imp_ref), rtol=tol, atol=tol)
    ivjp_ref = [
        to_np(x)
        for x in C.impulse_dynamics_vjp_cuda(
            b, v_bar_in, impulse_bar=lam_bar, restitution=rest, settings=settings
        )
    ]
    ivjp_k = [
        to_np(x)
        for x in C.impulse_dynamics_vjp_cuda(
            b, v_bar_in, impulse_bar=lam_bar, restitution=rest, settings=settings, factors=imp_f
        )
    ]
    for got, exp in zip(ivjp_k, ivjp_ref):
        np.testing.assert_allclose(got, exp, rtol=tol, atol=tol)


