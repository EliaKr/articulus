"""Tests for multi-tangent (batched) JVPs across scalar, SIMD batch, CUDA, and articulus.torch."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.autograd import forward_ad

import articulus
import articulus.batch as ab
import articulus.torch as at
from conftest import sample_q
from torch_helpers import AVAILABLE_DEVICES as DEVICES

_REFS = (
    articulus.ReferenceFrame.LOCAL,
    articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED,
    articulus.ReferenceFrame.WORLD,
)
_SOLVERS = (articulus.ConstraintSolver.RECURSIVE, articulus.ConstraintSolver.DIRECT)
_MANIFOLD_SPECS = [
    (at.SE3, at.log6, 6, 9, 3),
    (at.SO3, at.log3, 3, 6, 3),
    (at.SE2, at.se2_log, 3, 4, 2),
]


def _make_model_and_contacts(floating: bool = False, dtype=np.float64):
    """Small branching tree (optionally with a floating SE3 root) + contact set."""
    m = articulus.Model()
    if floating:
        root = m.add_free_floating_base(
            "base", articulus.Inertia(1.4, np.array([0.02, -0.01, 0.03]), np.diag([0.04, 0.05, 0.03])))
    else:
        root = m.add_root()
    parent = root
    for i in range(4):
        T = np.eye(4)
        T[:3, 3] = [0.15, 0.05 * (i % 2), 0.1]
        axis = np.zeros(3)
        axis[i % 3] = 1.0
        inertia = articulus.Inertia(
            0.8 + 0.1 * i, np.array([0.05, -0.02, 0.01]), np.diag([0.02, 0.03, 0.015]))
        parent = m.add_body(f"link_{i}", parent, articulus.Joint.revolute(axis), T, inertia)
    tip = np.eye(4)
    tip[:3, 3] = [0.05, 0.0, -0.02]
    m.add_frame("ee", parent, tip)
    contacts = articulus.ContactSet(
        m, [("ee", articulus.ContactKind.POINT, articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED)])
    if dtype == np.float32:
        m32 = m.to_float32()
        return m32, articulus.ContactSet32(m32, contacts.contacts)
    return m, contacts


def _sample_per_robot_params(model, B: int, rng, dtype):
    """Sample all 5 per-robot parameter families (inertias, gravity, armature, damping, friction)."""
    nb, nv = model.num_bodies, model.nv
    mass = rng.uniform(0.5, 2.0, size=(B, nb)).astype(dtype)
    com = rng.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=dtype)
    for b in range(B):
        for body in range(nb):
            s = rng.uniform(0.01, 0.04, size=3)
            inertia[b, body] = np.diag([s[1] + s[2], s[2] + s[0], s[0] + s[1]]).astype(dtype)
    gravity = rng.uniform(-10.0, -8.0, size=(B, 3)).astype(dtype)
    gravity[:, :2] *= 0.05
    arm = rng.uniform(0.02, 0.15, size=(B, nv)).astype(dtype)
    damp = rng.uniform(0.05, 0.25, size=(B, nv)).astype(dtype)
    fric = rng.uniform(0.02, 0.12, size=(B, nv)).astype(dtype)
    fvel = rng.uniform(0.1, 0.4, size=(B, nv)).astype(dtype)
    return mass, com, inertia, gravity, arm, damp, fric, fvel


def _upload_params(ws, params, dtype, device="cpu", repeat: int = 1):
    """Upload all 5 per-robot parameter families to a SIMD or torch workspace."""
    if repeat > 1:
        params = tuple(np.repeat(arr, repeat, axis=0) for arr in params)
    mass, com, inertia, gravity, arm, damp, fric, fvel = params
    if isinstance(ws, (ab.BatchWorkspace, ab.BatchWorkspace32)):
        ws.upload_inertias(mass, com, inertia)
        ws.upload_gravity(gravity)
        ws.upload_armature(arm)
        ws.upload_damping(damp)
        ws.upload_friction(fric, fvel)
    else:
        tdtype = torch.float32 if dtype == np.float32 else torch.float64
        t = lambda arr: torch.as_tensor(arr, dtype=tdtype, device=device)  # noqa: E731
        at.upload_inertias(ws, t(mass), t(com), t(inertia))
        at.upload_gravity(ws, t(gravity))
        at.upload_armature(ws, t(arm))
        at.upload_damping(ws, t(damp))
        at.upload_friction(ws, t(fric), t(fvel))


def _make_paired_workspaces(model, B: int, k: int, seed: int, np_dtype, device: str, with_params: bool = True):
    """Create `(ws_group[B], ws_full[B*k])` with matching per-robot parameters repeated `k` times."""
    ws_group = at.make_workspace(model, B, device=device)
    ws_full = at.make_workspace(model, B * k, device=device)
    if with_params:
        params = _sample_per_robot_params(model, B, np.random.default_rng(seed), np_dtype)
        _upload_params(ws_group, params, np_dtype, device=device, repeat=1)
        _upload_params(ws_full, params, np_dtype, device=device, repeat=k)
    return ws_group, ws_full


def _random_q(model, B: int, dtype, device: str, seed_base: int = 100):
    return torch.as_tensor(sample_q(model, B, seed=seed_base), dtype=dtype, device=device)


def _make_exp_config_q(model, q_p, dq, xi_p, dxi, ang_p, dang, floating: bool, with_tangent: bool = True):
    if floating:
        cfg = at.Configuration(model)
        xi = forward_ad.make_dual(xi_p, dxi) if with_tangent else xi_p
        cfg[1] = at.SE3.exp(xi)
        for i in range(4):
            a_i = (forward_ad.make_dual(ang_p[:, i:i + 1], dang[:, i:i + 1])
                   if with_tangent else ang_p[:, i:i + 1])
            cfg[2 + i] = a_i
        return cfg
    return forward_ad.make_dual(q_p, dq) if with_tangent else q_p


def _make_dual_q(model, q_p, dq):
    if model.nq == model.nv:
        return q_p if dq is None else forward_ad.make_dual(q_p, dq)
    cfg = at.Configuration(model)
    pose_val = q_p[:, :7]
    if dq is None:
        cfg[1] = at.SE3.from_value(pose_val)
        for i in range(model.nv - 6):
            cfg[2 + i] = q_p[:, 7 + i:8 + i]
    else:
        carrier = forward_ad.make_dual(torch.zeros_like(dq[:, :6]), dq[:, :6])
        cfg[1] = at.SE3(pose_val, carrier)
        for i in range(model.nv - 6):
            cfg[2 + i] = forward_ad.make_dual(q_p[:, 7 + i:8 + i], dq[:, 6 + i:7 + i])
    return cfg


def _assert_dual_close(got, ref, tol: float, model=None):
    """Recursively verify primal and forward-AD tangent parity across tensors, poses, configs, and tuples."""
    if isinstance(got, (tuple, list)):
        assert type(got) is type(ref) and len(got) == len(ref)
        for g, r in zip(got, ref):
            _assert_dual_close(g, r, tol, model=model)
        return
    if isinstance(got, at.Configuration):
        assert model is not None
        torch.testing.assert_close(got.assemble(), ref.assemble(), atol=tol, rtol=tol)
        _assert_dual_close(at._resolve_q(model, got)[1], at._resolve_q(model, ref)[1], tol)
        return
    if isinstance(got, (at.SE3, at.SO3, at.SE2)):
        torch.testing.assert_close(got.value, ref.value, atol=tol, rtol=tol)
        gt = forward_ad.unpack_dual(got.carrier).tangent
        rt = forward_ad.unpack_dual(ref.carrier).tangent
        if rt is None:
            assert gt is None
        else:
            torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)
        return
    gp, gt = forward_ad.unpack_dual(got)
    rp, rt = forward_ad.unpack_dual(ref)
    torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
    if rt is None:
        assert gt is None
    else:
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)


def _check_group_specs(specs, ws_group, ws_full, k: int, tol: float, model=None):
    for fn in specs:
        got = fn(workspace=ws_group, tangent_group=k)
        ref = fn(workspace=ws_full)
        _assert_dual_close(got, ref, tol, model=model)


def _make_torch_bundle(model, contacts, B: int, k: int, dtype, device: str, seed_base: int, floating: bool):
    """Build repeated primals and `(B*k)` tangents for all common torch op inputs."""
    nb, nv, nc = model.num_bodies, model.nv, contacts.force_dimension
    rep = lambda shape: torch.randn(*shape, dtype=dtype, device=device).repeat_interleave(k, dim=0)  # noqa: E731
    tan = lambda shape: torch.randn(*shape, dtype=dtype, device=device)  # noqa: E731

    q_p = _random_q(model, B, dtype, device, seed_base=seed_base).repeat_interleave(k, dim=0)
    q1_p = _random_q(model, B, dtype, device, seed_base=seed_base + 20).repeat_interleave(k, dim=0)
    v_p, a_p, tau_p, x_p = rep((B, nv)), rep((B, nv)), rep((B, nv)), rep((B, nv))
    f_p = rep((B, 6))
    ext_p = rep((B, nb, 6))
    cf_p = rep((B, nc))
    xi_p, xi1_p = rep((B, 6)) * 0.2, rep((B, 6)) * 0.2
    ang_p, ang1_p = rep((B, 4)), rep((B, 4))

    dq, dq1 = tan((B * k, nv)), tan((B * k, nv))
    dv, da, dtau, dx = tan((B * k, nv)), tan((B * k, nv)), tan((B * k, nv)), tan((B * k, nv))
    df, dext, dcf = tan((B * k, 6)), tan((B * k, nb, 6)), tan((B * k, nc))
    dxi, dxi1, dang, dang1 = tan((B * k, 6)), tan((B * k, 6)), tan((B * k, 4)), tan((B * k, 4))

    return dict(
        q_p=q_p, q1_p=q1_p, v_p=v_p, a_p=a_p, tau_p=tau_p, x_p=x_p, f_p=f_p, ext_p=ext_p, cf_p=cf_p,
        dq=dq, dq1=dq1, dv=dv, da=da, dtau=dtau, dx=dx, df=df, dext=dext, dcf=dcf,
        xi_p=xi_p, xi1_p=xi1_p, ang_p=ang_p, ang1_p=ang1_p, dxi=dxi, dxi1=dxi1, dang=dang, dang1=dang1,
        make_q=lambda with_tangent=True: _make_exp_config_q(
            model, q_p, dq, xi_p, dxi, ang_p, dang, floating, with_tangent),
        make_q1=lambda with_tangent=True: _make_exp_config_q(
            model, q1_p, dq1, xi1_p, dxi1, ang1_p, dang1, floating, with_tangent),
    )


# ---- Scalar multi-tangent JVPs ------------------------------------------------------------------


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("count", [1, 4])
@pytest.mark.parametrize("op", ["rnea", "aba", "nonlinear_effects", "generalized_gravity"])
def test_scalar_tangent_group_dynamics(floating, count, op):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    rng = np.random.default_rng(42 + int(floating) * 10 + count)
    q = articulus.random_configuration(model, seed=7)
    nv, nb, nc = model.nv, model.num_bodies, contacts.force_dimension
    v, a, tau = rng.standard_normal(nv), rng.standard_normal(nv), rng.standard_normal(nv)
    dq, dv = rng.standard_normal((count, nv)), rng.standard_normal((count, nv))
    da, dtau = rng.standard_normal((count, nv)), rng.standard_normal((count, nv))
    ext, dext = rng.standard_normal((nb, 6)), rng.standard_normal((count, nb, 6))
    cf, dcf = rng.standard_normal(nc), rng.standard_normal((count, nc))

    def call(idx=None):
        sel = (lambda arr: arr) if idx is None else (lambda arr: arr[idx])
        if op == "rnea":
            return articulus.rnea_jvp(
                model, q, v, a, sel(dq), sel(dv), sel(da),
                external_forces=ext, external_force_tangents=sel(dext),
                contacts=contacts, contact_forces=cf, contact_force_tangents=sel(dcf))
        if op == "aba":
            return articulus.aba_jvp(
                model, q, v, tau, sel(dq), sel(dv), sel(dtau),
                external_forces=ext, external_force_tangents=sel(dext),
                contacts=contacts, contact_forces=cf, contact_force_tangents=sel(dcf))
        if op == "nonlinear_effects":
            return articulus.nonlinear_effects_jvp(
                model, q, v, sel(dq), sel(dv),
                external_forces=ext, contacts=contacts, contact_forces=cf,
                contact_force_tangents=sel(dcf))
        return articulus.generalized_gravity_jvp(model, q, sel(dq))

    p, t = call()
    for j in range(count):
        pj, tj = call(j)
        np.testing.assert_allclose(p, pj, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(t[j], tj, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("solver", _SOLVERS)
@pytest.mark.parametrize("op", ["constrained_aba", "impulse_dynamics"])
def test_scalar_tangent_group_constrained_and_impulses(floating, solver, op):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    rng = np.random.default_rng(300 + int(floating))
    q = articulus.random_configuration(model, seed=19)
    nv, nb = model.nv, model.num_bodies
    count = 3
    v, tau = rng.standard_normal(nv), rng.standard_normal(nv)
    dq, dv, dtau = (rng.standard_normal((count, nv)) for _ in range(3))
    ext, dext = rng.standard_normal((nb, 6)), rng.standard_normal((count, nb, 6))
    settings = articulus.ConstraintSettings(solver=solver)

    def call(idx=None):
        sel = (lambda arr: arr) if idx is None else (lambda arr: arr[idx])
        if op == "constrained_aba":
            return articulus.constrained_aba_jvp(
                model, contacts, q, v, tau, sel(dq), sel(dv), sel(dtau), settings=settings,
                external_forces=ext, external_force_tangents=sel(dext))[:4]
        return articulus.impulse_dynamics_jvp(
            model, contacts, q, v, sel(dq), sel(dv), restitution=0.3, settings=settings)[:4]

    p0, p1, t0, t1 = call()
    for j in range(count):
        p0j, p1j, t0j, t1j = call(j)
        np.testing.assert_allclose(p0, p0j, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(p1, p1j, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(t0[j], t0j, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(t1[j], t1j, atol=1e-10, rtol=1e-10)


# ---- SIMD batch multi-tangent JVPs --------------------------------------------------------------


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("count", [1, 3, 5])
@pytest.mark.parametrize("op", ["rnea", "aba", "step", "nonlinear_effects", "generalized_gravity"])
def test_simd_batch_tangent_group_per_robot_params(floating, count, op):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    B = 6
    rng = np.random.default_rng(100 + int(floating) * 10 + count)
    ws = ab.BatchWorkspace(model, B)
    _upload_params(ws, _sample_per_robot_params(model, B, rng, np.float64), np.float64)

    q = sample_q(model, B, seed=10)
    nv, nb, nc = model.nv, model.num_bodies, contacts.force_dimension
    v, a, tau = (rng.standard_normal((B, nv)) for _ in range(3))
    dq, dv, da, dtau = (rng.standard_normal((B * count, nv)) for _ in range(4))
    ext, dext = rng.standard_normal((B, nb, 6)), rng.standard_normal((B * count, nb, 6))
    cf, dcf = rng.standard_normal((B, nc)), rng.standard_normal((B * count, nc))

    def call(sl=None, tg=None):
        sel = (lambda arr: arr) if sl is None else (lambda arr: arr[sl])
        kw = {} if tg is None else {"tangent_group": tg}
        if op == "rnea":
            p, t = ab.rnea_jvp(
                ws, q, v, a, sel(dq), sel(dv), sel(da),
                external_forces=ext, external_force_tangents=sel(dext),
                contacts=contacts, contact_forces=cf, contact_force_tangents=sel(dcf), **kw)
            return (p,), (t,)
        if op == "aba":
            p, t = ab.aba_jvp(
                ws, q, v, tau, sel(dq), sel(dv), sel(dtau),
                external_forces=ext, external_force_tangents=sel(dext),
                contacts=contacts, contact_forces=cf, contact_force_tangents=sel(dcf), **kw)
            return (p,), (t,)
        if op == "step":
            qn, vn, dqn, dvn = ab.step_jvp(
                ws, q, v, tau, sel(dq), sel(dv), sel(dtau), 0.01,
                external_forces=ext, external_force_tangents=sel(dext),
                contacts=contacts, contact_forces=cf, contact_force_tangents=sel(dcf), **kw)
            return (qn, vn), (dqn, dvn)
        if op == "nonlinear_effects":
            p, t = ab.nonlinear_effects_jvp(
                ws, q, v, sel(dq), sel(dv),
                external_forces=ext, contacts=contacts, contact_forces=cf,
                contact_force_tangents=sel(dcf), **kw)
            return (p,), (t,)
        p, t = ab.generalized_gravity_jvp(ws, q, sel(dq), **kw)
        return (p,), (t,)

    primals, tangents = call(tg=count)
    for j in range(count):
        sl = slice(j, B * count, count)
        pj, tj = call(sl=sl)
        for p, p_ref in zip(primals, pj):
            np.testing.assert_allclose(p, p_ref, atol=1e-11, rtol=1e-11)
        for t, t_ref in zip(tangents, tj):
            np.testing.assert_allclose(t[sl], t_ref, atol=1e-11, rtol=1e-11)


# ---- PyTorch forward-mode multi-tangent JVPs ----------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("floating", [False, True])
def test_torch_phase1_tangent_group(device, dtype, floating):
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 4, 3
    tol = 2e-4 if dtype == torch.float32 else 1e-10
    ws_group, ws_full = _make_paired_workspaces(model, B, k, 200 + int(floating), np_dtype, device)
    b = _make_torch_bundle(model, contacts, B, k, dtype, device, seed_base=30, floating=floating)

    with torch.no_grad(), forward_ad.dual_level():
        q_d = b["make_q"](True)
        v_d = forward_ad.make_dual(b["v_p"], b["dv"])
        a_d = forward_ad.make_dual(b["a_p"], b["da"])
        tau_d = forward_ad.make_dual(b["tau_p"], b["dtau"])
        x_d = forward_ad.make_dual(b["x_p"], b["dx"])
        ext_d = forward_ad.make_dual(b["ext_p"], b["dext"])
        cf_d = forward_ad.make_dual(b["cf_p"], b["dcf"])
        forces = dict(external_forces=ext_d, contacts=contacts, contact_forces=cf_d)

        specs = [
            lambda **kw: at.aba(model, q_d, v_d, tau_d, **kw),
            lambda **kw: at.aba(model, q_d, v_d, tau_d, **forces, **kw),
            lambda **kw: at.rnea(model, q_d, v_d, a_d, **kw),
            lambda **kw: at.rnea(model, q_d, v_d, a_d, **forces, **kw),
            lambda **kw: at.step(model, q_d, v_d, tau_d, 0.01, **forces, **kw),
            lambda **kw: at.nonlinear_effects(model, q_d, v_d, **kw),
            lambda **kw: at.nonlinear_effects(model, q_d, v_d, **forces, **kw),
            lambda **kw: at.generalized_gravity(model, q_d, **kw),
            lambda **kw: at.mass_matvec(model, q_d, x_d, **kw),
            lambda **kw: at.inverse_mass_matvec(model, q_d, x_d, **kw),
        ]
        _check_group_specs(specs, ws_group, ws_full, k, tol, model=model)

        # All-None tangents inside dual_level() returns primal expanded to B*k
        q_plain = b["make_q"](False)
        y_none = at.aba(model, q_plain, b["v_p"], b["tau_p"], workspace=ws_group, tangent_group=k)
        y_ref = at.aba(model, q_plain, b["v_p"], b["tau_p"], workspace=ws_full)
        torch.testing.assert_close(y_none, y_ref, atol=tol, rtol=tol)


def test_torch_tangent_group_validation_errors():
    model, _ = _make_model_and_contacts(floating=False, dtype=np.float64)
    B, k, nv = 2, 3, model.nv
    q = torch.randn(B * k, nv, dtype=torch.float64)
    v = torch.randn(B * k, nv, dtype=torch.float64)
    tau = torch.randn(B * k, nv, dtype=torch.float64)

    with pytest.raises(ValueError, match=">= 1"):
        at.aba(model, q, v, tau, tangent_group=0)

    with pytest.raises(ValueError, match="forward mode only"):
        at.aba(model, q, v, tau, tangent_group=k)

    with torch.no_grad(), forward_ad.dual_level():
        q_bad = forward_ad.make_dual(q[:5], torch.randn_like(q[:5]))
        with pytest.raises(ValueError, match="multiple"):
            at.aba(model, q_bad, v[:5], tau[:5], tangent_group=k)

    with forward_ad.dual_level():
        q_rg = forward_ad.make_dual(q.clone().requires_grad_(True), torch.randn_like(q))
        with pytest.raises(ValueError, match="requires_grad"):
            at.aba(model, q_rg, v, tau, tangent_group=k)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("solver", _SOLVERS)
def test_torch_phase2_constrained_tangent_group(device, dtype, floating, solver):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    B, k, tol = 3, 3, 1e-6
    settings = articulus.ConstraintSettings(solver=solver)
    ws_group, ws_full = _make_paired_workspaces(model, B, k, 400 + int(floating), np.float64, device)
    b = _make_torch_bundle(model, contacts, B, k, dtype, device, seed_base=50, floating=floating)

    with torch.no_grad(), forward_ad.dual_level():
        q_d = b["make_q"](True)
        v_d = forward_ad.make_dual(b["v_p"], b["dv"])
        tau_d = forward_ad.make_dual(b["tau_p"], b["dtau"])
        ext_d = forward_ad.make_dual(b["ext_p"], b["dext"])
        app_d = forward_ad.make_dual(b["cf_p"], b["dcf"])

        specs = [
            lambda **kw: at.constrained_aba(
                model, contacts, q_d, v_d, tau_d, settings=settings, external_forces=ext_d, **kw),
            lambda **kw: at.constrained_step(
                model, contacts, q_d, v_d, tau_d, 0.01, settings=settings, external_forces=ext_d,
                applied=contacts, applied_forces=app_d, **kw),
            lambda **kw: at.impulse_dynamics(
                model, contacts, q_d, v_d, restitution=0.25, settings=settings, **kw),
        ]
        _check_group_specs(specs, ws_group, ws_full, k, tol, model=model)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize(
    "phase",
    [
        "coriolis_centroidal_energy",
        "kinematics_com_contacts",
        "jacobians_and_dense",
        "configuration",
    ],
)
def test_torch_algorithm_families_tangent_group(device, dtype, floating, phase):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    B = 3
    k = 4 if phase == "configuration" else 3
    tol = 1e-6
    seed_map = {
        "coriolis_centroidal_energy": (500, 70),
        "kinematics_com_contacts": (600, 90),
        "jacobians_and_dense": (700, 110),
        "configuration": (800, 130),
    }
    param_seed, q_seed = seed_map[phase]
    ws_group, ws_full = _make_paired_workspaces(
        model, B, k, param_seed + int(floating), np.float64, device,
        with_params=(phase != "configuration"),
    )
    b = _make_torch_bundle(model, contacts, B, k, dtype, device, seed_base=q_seed, floating=floating)
    frames = [0, model.num_frames - 1] if model.num_frames > 1 else [0]
    bodies = [1, model.num_bodies - 1]

    with torch.no_grad(), forward_ad.dual_level():
        q_d = b["make_q"](True)
        v_d = forward_ad.make_dual(b["v_p"], b["dv"])
        a_d = forward_ad.make_dual(b["a_p"], b["da"])
        x_d = forward_ad.make_dual(b["x_p"], b["dx"])
        f_d = forward_ad.make_dual(b["f_p"], b["df"])
        cf_d = forward_ad.make_dual(b["cf_p"], b["dcf"])

        if phase == "coriolis_centroidal_energy":
            specs = [
                lambda **kw: at.potential_energy(model, q_d, **kw),
                lambda **kw: at.kinetic_energy(model, q_d, v_d, **kw),
                lambda **kw: at.coriolis_matvec(model, q_d, v_d, x_d, **kw),
                lambda **kw: at.coriolis_transpose_matvec(model, q_d, v_d, x_d, **kw),
                lambda **kw: at.centroidal_momentum(model, q_d, v_d, **kw),
                lambda **kw: at.centroidal_map_matvec(model, q_d, x_d, **kw),
                lambda **kw: at.centroidal_map_transpose_matvec(model, q_d, f_d, **kw),
                lambda **kw: at.centroidal_momentum_time_variation(model, q_d, v_d, x_d, **kw),
                lambda **kw: at.centroidal_map_time_variation_matvec(model, q_d, v_d, x_d, **kw),
                lambda **kw: at.centroidal_map_time_variation_transpose_matvec(model, q_d, v_d, f_d, **kw),
            ]
        elif phase == "kinematics_com_contacts":
            specs = [
                lambda **kw: at.frame_pose(model, q_d, frames[-1], **kw),
                lambda **kw: at.frame_placement(model, q_d, frames, **kw),
                *[
                    (lambda ref=ref, **kw: at.frame_kinematics(model, q_d, v_d, a_d, frames, reference=ref, **kw))
                    for ref in _REFS
                ],
                lambda **kw: at.frame_velocity(model, q_d, v_d, frames[-1], **kw),
                lambda **kw: at.frame_acceleration(model, q_d, v_d, a_d, frames[-1], **kw),
                lambda **kw: at.center_of_mass(model, q_d, **kw),
                lambda **kw: at.center_of_mass(model, q_d, v_d, **kw),
                lambda **kw: at.center_of_mass(model, q_d, v_d, a_d, **kw),
                lambda **kw: at.contact_acceleration(model, contacts, q_d, v_d, a_d, **kw),
                lambda **kw: at.contact_jacobian_transpose_matvec(model, contacts, q_d, cf_d, **kw),
            ]
        elif phase == "jacobians_and_dense":
            specs = [
                *[
                    op
                    for ref in _REFS
                    for op in (
                        lambda ref=ref, **kw: at.frame_jacobian(model, q_d, frames[-1], reference=ref, **kw),
                        lambda ref=ref, **kw: at.frame_jacobian(model, q_d, frames, reference=ref, **kw),
                        lambda ref=ref, **kw: at.body_jacobian(model, q_d, bodies[-1], reference=ref, **kw),
                        lambda ref=ref, **kw: at.body_jacobian(model, q_d, bodies, reference=ref, **kw),
                    )
                ],
                lambda **kw: at.center_of_mass_jacobian(model, q_d, **kw),
                lambda **kw: at.coriolis_matrix(model, q_d, v_d, **kw),
                lambda **kw: at.centroidal_map(model, q_d, **kw),
                lambda **kw: at.centroidal_map(model, q_d, v_d, **kw),
                lambda **kw: at.centroidal_map_time_variation(model, q_d, v_d, **kw),
            ]
        else:
            q1_d = b["make_q1"](True)
            alpha_d = forward_ad.make_dual(
                torch.tensor(0.35, dtype=dtype, device=device),
                torch.tensor(0.2, dtype=dtype, device=device),
            )
            specs = [
                lambda **kw: at.integrate(model, q_d, v_d, 0.05, **kw),
                lambda **kw: at.difference(model, q_d, q1_d, **kw),
                lambda **kw: at.interpolate(model, q_d, q1_d, alpha_d, **kw),
            ]

        _check_group_specs(specs, ws_group, ws_full, k, tol, model=model)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("cls_spec", _MANIFOLD_SPECS, ids=["se3", "so3", "se2"])
def test_torch_manifold_tangent_group(device, dtype, cls_spec):
    """Multi-tangent JVP for SE3, SO3, and SE2 ops matches flat forward-mode AD."""
    Cls, log_fn, D, Z, P = cls_spec
    B, k = 5, 4
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.manual_seed(77)

    xi_a_p = (0.5 * torch.randn(B, D, dtype=dtype, device=device)).repeat_interleave(k, dim=0)
    xi_b_p = (0.5 * torch.randn(B, D, dtype=dtype, device=device)).repeat_interleave(k, dim=0)
    z_p = (torch.randn(B, Z, dtype=dtype, device=device) + 0.5).repeat_interleave(k, dim=0)
    pt_p = torch.randn(B, P, dtype=dtype, device=device).repeat_interleave(k, dim=0)

    dxi_a = torch.randn(B * k, D, dtype=dtype, device=device)
    dxi_b = torch.randn(B * k, D, dtype=dtype, device=device)
    dz = torch.randn(B * k, Z, dtype=dtype, device=device)
    dpt = torch.randn(B * k, P, dtype=dtype, device=device)

    with torch.no_grad(), forward_ad.dual_level():
        xi_a = forward_ad.make_dual(xi_a_p, dxi_a)
        xi_b = forward_ad.make_dual(xi_b_p, dxi_b)
        z = forward_ad.make_dual(z_p, dz)
        pt = forward_ad.make_dual(pt_p, dpt)

        a_grp, a_ref = Cls.exp(xi_a, tangent_group=k), Cls.exp(xi_a)
        b_grp, b_ref = Cls.exp(xi_b, tangent_group=k), Cls.exp(xi_b)
        _assert_dual_close(a_grp, a_ref, tol)
        _assert_dual_close(b_grp, b_ref, tol)
        _assert_dual_close(Cls.from_gram_schmidt(z, tangent_group=k), Cls.from_gram_schmidt(z), tol)

        # compose, inverse, integrate, act, log (binary & unary)
        _assert_dual_close(a_grp.compose(b_grp, tangent_group=k), a_ref.compose(b_ref), tol)
        _assert_dual_close(a_grp.inverse(tangent_group=k), a_ref.inverse(), tol)
        _assert_dual_close(a_grp.integrate(xi_b, tangent_group=k), a_ref.integrate(xi_b), tol)
        _assert_dual_close(a_grp.act(pt, tangent_group=k), a_ref.act(pt), tol)
        _assert_dual_close(log_fn(a_grp, b_grp, tangent_group=k), log_fn(a_ref, b_ref), tol)
        _assert_dual_close(log_fn(a_grp, tangent_group=k), log_fn(a_ref), tol)

        # partial None tangents (constant second operand)
        b_const = Cls.from_value(b_ref.value)
        _assert_dual_close(a_grp.compose(b_const, tangent_group=k), a_ref.compose(b_const), tol)
        _assert_dual_close(log_fn(a_grp, b_const, tangent_group=k), log_fn(a_ref, b_const), tol)
        _assert_dual_close(a_grp.act(pt_p, tangent_group=k), a_ref.act(pt_p), tol)

        # multi-dimensional leading batch shape (B, k, D)
        xi_3d = forward_ad.make_dual(xi_a_p.reshape(B, k, D), dxi_a.reshape(B, k, D))
        _assert_dual_close(Cls.exp(xi_3d, tangent_group=k), Cls.exp(xi_3d), tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("floating", [False, True])
def test_torch_tangent_group_context_manager(device, floating):
    """`with articulus.torch.tangent_group(k):` applies to all ops including SE3 `@`."""
    model, _ = _make_model_and_contacts(floating=floating, dtype=np.float64)
    B, k = 3, 4
    dtype = torch.float64
    tol = 1e-11
    torch.manual_seed(123)
    nv = model.nv

    ws_group = at.make_workspace(model, B, device=device)
    ws_full = at.make_workspace(model, B * k, device=device)

    q_p = _random_q(model, B, dtype, device).repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    a_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    tau_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq, dv, da, dtau = (torch.randn(B * k, nv, dtype=dtype, device=device) for _ in range(4))
    xi_p = (0.3 * torch.randn(B, 6, dtype=dtype, device=device)).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)

    with torch.no_grad(), forward_ad.dual_level():
        q_d = _make_dual_q(model, q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        a_d = forward_ad.make_dual(a_p, da)
        tau_d = forward_ad.make_dual(tau_p, dtau)
        xi_d = forward_ad.make_dual(xi_p, dxi)

        ref_aba = at.aba(model, q_d, v_d, tau_d, workspace=ws_full)
        ref_rnea = at.rnea(model, q_d, v_d, a_d, workspace=ws_full)
        ref_com = at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_full)
        ref_pose = at.frame_pose(model, q_d, 0, workspace=ws_full)
        ref_log = at.log6(ref_pose @ at.SE3.exp(xi_d), ref_pose)

        with at.tangent_group(k):
            got_aba = at.aba(model, q_d, v_d, tau_d, workspace=ws_group)
            got_rnea = at.rnea(model, q_d, v_d, a_d, workspace=ws_group)
            got_com = at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_group)
            got_pose = at.frame_pose(model, q_d, 0, workspace=ws_group)
            got_log = at.log6(got_pose @ at.SE3.exp(xi_d), got_pose)
            got_override = at.aba(model, q_d, v_d, tau_d, workspace=ws_full, tangent_group=1)
            with at.tangent_group(1):
                got_nested = at.rnea(model, q_d, v_d, a_d, workspace=ws_full)
            got_after_nested = at.aba(model, q_d, v_d, tau_d, workspace=ws_group)

        for got, ref in (
            (got_aba, ref_aba),
            (got_rnea, ref_rnea),
            (got_com, ref_com),
            (got_log, ref_log),
            (got_override, ref_aba),
            (got_nested, ref_rnea),
            (got_after_nested, ref_aba),
        ):
            _assert_dual_close(got, ref, tol)

        with pytest.raises(RuntimeError):
            with at.tangent_group(k):
                raise RuntimeError("boom")
        _assert_dual_close(at.aba(model, q_d, v_d, tau_d, workspace=ws_full), ref_aba, tol)

    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            with at.tangent_group(bad):
                pass


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_torch_tangent_group_edge_cases(device, dtype):
    """Edge cases: B=1, k=5, all-None tangents, partial-None tangents, zero tangents, NaN GS."""
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    model, _ = _make_model_and_contacts(floating=True, dtype=np_dtype)
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.manual_seed(999)
    nv = model.nv

    # 1. B=1, k=5 (sub-width SIMD pack & single-robot CUDA)
    B, k = 1, 5
    ws1 = at.make_workspace(model, B, device=device)
    ws_full = at.make_workspace(model, B * k, device=device)
    q_p = _random_q(model, B, dtype, device).repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    a_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    tau_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq, dv, da, dtau = (torch.randn(B * k, nv, dtype=dtype, device=device) for _ in range(4))

    with torch.no_grad(), forward_ad.dual_level():
        q_d = _make_dual_q(model, q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        a_d = forward_ad.make_dual(a_p, da)
        tau_d = forward_ad.make_dual(tau_p, dtau)
        q_const = _make_dual_q(model, q_p, None)

        with at.tangent_group(k):
            for fn in (
                lambda **kw: at.aba(model, q_d, v_d, tau_d, **kw),
                lambda **kw: at.rnea(model, q_d, v_d, a_d, **kw),
                lambda **kw: at.center_of_mass(model, q_d, v_d, a_d, **kw),
                lambda **kw: at.coriolis_matrix(model, q_d, v_d, **kw),
                lambda **kw: at.centroidal_map(model, q_d, **kw),
                # 2. All-None tangents inside `with at.tangent_group(k):` (must NOT recurse infinitely)
                lambda **kw: at.aba(model, q_const, v_p, tau_p, **kw),
                lambda **kw: at.rnea(model, q_const, v_p, a_p, **kw),
                lambda **kw: at.center_of_mass(model, q_const, v_p, a_p, **kw),
                lambda **kw: at.frame_jacobian(model, q_const, 0, **kw),
                lambda **kw: at.coriolis_matrix(model, q_const, v_p, **kw),
                # 3. Partial-None tangents (only tau has a tangent)
                lambda **kw: at.aba(model, q_const, v_p, tau_d, **kw),
            ):
                _assert_dual_close(fn(workspace=ws1), fn(workspace=ws_full, tangent_group=1), tol)

            xi_const = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
            p_const = at.SE3.exp(xi_const)
            p_ref = at.SE3.exp(xi_const, tangent_group=1)
            torch.testing.assert_close(p_const.value, p_ref.value, atol=tol, rtol=tol)

            # 4. Zero tangents
            z_zero = torch.zeros_like(dq)
            out_zero = at.aba(
                model,
                _make_dual_q(model, q_p, z_zero),
                forward_ad.make_dual(v_p, z_zero),
                forward_ad.make_dual(tau_p, z_zero),
                workspace=ws1,
            )
            _, t_zero = forward_ad.unpack_dual(out_zero)
            torch.testing.assert_close(t_zero, torch.zeros_like(t_zero), atol=tol, rtol=tol)

            # 5. Degenerate Gram-Schmidt -> NaN parity on SE3, SO3, SE2
            for Cls, _, _, Z, _ in _MANIFOLD_SPECS:
                z_deg = torch.zeros(B * k, Z, dtype=dtype, device=device)
                dz_deg = torch.randn(B * k, Z, dtype=dtype, device=device)
                zd = forward_ad.make_dual(z_deg, dz_deg)
                got_gs = Cls.from_gram_schmidt(zd)
                ref_gs = Cls.from_gram_schmidt(zd, tangent_group=1)
                torch.testing.assert_close(got_gs.value, ref_gs.value, equal_nan=True)
                assert torch.isnan(forward_ad.unpack_dual(got_gs.carrier).tangent).all()
                assert torch.isnan(forward_ad.unpack_dual(ref_gs.carrier).tangent).all()

    # 6. Manifold error checks
    xi_bad = torch.randn(5, 6, dtype=dtype, device=device)
    with pytest.raises(RuntimeError):
        at.SE3.exp(xi_bad, tangent_group=2)  # outside dual_level
    with torch.no_grad(), forward_ad.dual_level():
        with pytest.raises(ValueError):
            at.SE3.exp(xi_bad, tangent_group=2)  # 5 % 2 != 0
    xi_req = torch.randn(4, 6, dtype=dtype, device=device, requires_grad=True)
    with forward_ad.dual_level():
        with pytest.raises(RuntimeError):
            at.SE3.exp(xi_req, tangent_group=2)  # requires_grad=True


def test_python_batch_and_manifold_parity_with_scalar():
    """Direct Python `articulus.batch` and `articulus.manifold` parity vs scalar `articulus`."""
    model, _ = _make_model_and_contacts(floating=True, dtype=np.float64)
    B, k = 3, 4
    nv = model.nv
    rng = np.random.default_rng(2026)

    q = sample_q(model, B, seed=100)
    v, a, tau = (rng.standard_normal((B, nv)) for _ in range(3))
    dq, dv, da, dtau = (rng.standard_normal((B * k, nv)) for _ in range(4))

    ws_b = articulus.batch.BatchWorkspace(model, B)
    ws_s = articulus.Workspace(model)

    pairs = [
        (
            articulus.batch.rnea_jvp(ws_b, q, v, a, dq, dv, da, tangent_group=k),
            lambda b, row: articulus.rnea_jvp(
                model, q[b], v[b], a[b], dq[row], dv[row], da[row], workspace=ws_s),
        ),
        (
            articulus.batch.aba_jvp(ws_b, q, v, tau, dq, dv, dtau, tangent_group=k),
            lambda b, row: articulus.aba_jvp(
                model, q[b], v[b], tau[b], dq[row], dv[row], dtau[row], workspace=ws_s),
        ),
        (
            articulus.batch.generalized_gravity_jvp(ws_b, q, dq, tangent_group=k),
            lambda b, row: articulus.generalized_gravity_jvp(model, q[b], dq[row], workspace=ws_s),
        ),
        (
            articulus.batch.nonlinear_effects_jvp(ws_b, q, v, dq, dv, tangent_group=k),
            lambda b, row: articulus.nonlinear_effects_jvp(
                model, q[b], v[b], dq[row], dv[row], workspace=ws_s),
        ),
    ]
    for (p_b, t_b), scalar_fn in pairs:
        for b in range(B):
            for j in range(k):
                row = b * k + j
                ps, ts = scalar_fn(b, row)
                np.testing.assert_allclose(p_b[b], ps, atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(t_b[row], ts, atol=1e-11, rtol=1e-11)

    # Fused CoM parity (levels 0, 1, 2): batch(tangent_group=k) vs batch(tangent_group=1)
    ws_flat = articulus.batch.BatchWorkspace(model, B * k)
    q_rep, v_rep, a_rep = (np.repeat(arr, k, axis=0) for arr in (q, v, a))
    prim_g, tan_g = articulus.batch.center_of_mass_jvp(
        ws_b, q, dq, v=v, a=a, dv=dv, da=da, tangent_group=k)
    prim_f, tan_f = articulus.batch.center_of_mass_jvp(
        ws_flat, q_rep, dq, v=v_rep, a=a_rep, dv=dv, da=da, tangent_group=1)
    for pg, pf in zip(prim_g, prim_f):
        np.testing.assert_allclose(np.repeat(pg, k, axis=0), pf, atol=1e-12)
    for tg, tf in zip(tan_g, tan_f):
        np.testing.assert_allclose(tg, tf, atol=1e-12)

    # Manifold `_jvp_group` parity vs single-tangent `articulus.manifold.*`
    xi = 0.4 * rng.standard_normal((B, 6))
    dxi = rng.standard_normal((B * k, 6))
    p_g, dp_g = articulus.manifold._jvp_group(0, 0, xi, None, dxi, None, k)
    p_ref = articulus.manifold.se3_exp(xi)
    dp_ref = articulus.manifold.se3_exp_jvp(np.repeat(xi, k, axis=0), dxi)
    np.testing.assert_allclose(p_g, p_ref, atol=1e-12)
    np.testing.assert_allclose(dp_g, dp_ref, atol=1e-12)
