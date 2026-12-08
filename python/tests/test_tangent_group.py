"""Tests for multi-tangent (batched) JVPs across scalar, SIMD batch, CUDA, and articulus.torch."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.autograd import forward_ad

import articulus
import articulus.batch as ab
import articulus.torch as at

HAS_CUDA = torch.cuda.is_available() and hasattr(articulus, "cuda")
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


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
        parent = m.add_body(f"link_{i}", parent,
                            articulus.Joint.revolute(axis), T, inertia)
    tip = np.eye(4)
    tip[:3, 3] = [0.05, 0.0, -0.02]
    m.add_frame("ee", parent, tip)
    contacts = articulus.ContactSet(
        m, [("ee", articulus.ContactKind.POINT, articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED)])
    if dtype == np.float32:
        m32 = m.to_float32()
        return m32, articulus.ContactSet32(m32, contacts.contacts)
    return m, contacts


def _upload_per_robot_params(ws, model, B, rng, dtype, device="cpu"):
    """Upload all 5 per-robot parameter families (inertias, gravity, armature, damping, friction)."""
    nb = model.num_bodies
    nv = model.nv
    mass = rng.uniform(0.5, 2.0, size=(B, nb)).astype(dtype)
    com = rng.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=dtype)
    for b in range(B):
        for body in range(nb):
            inertia[b, body] = np.diag(rng.uniform(0.01, 0.08, size=3)).astype(dtype)
    gravity = rng.uniform(-10.0, -8.0, size=(B, 3)).astype(dtype)
    gravity[:, :2] *= 0.05
    arm = rng.uniform(0.02, 0.15, size=(B, nv)).astype(dtype)
    damp = rng.uniform(0.05, 0.25, size=(B, nv)).astype(dtype)
    fric = rng.uniform(0.02, 0.12, size=(B, nv)).astype(dtype)
    fvel = rng.uniform(0.1, 0.4, size=(B, nv)).astype(dtype)
    if isinstance(ws, (ab.BatchWorkspace, ab.BatchWorkspace32)):
        ws.upload_inertias(mass, com, inertia)
        ws.upload_gravity(gravity)
        ws.upload_armature(arm)
        ws.upload_damping(damp)
        ws.upload_friction(fric, fvel)
    else:
        tdtype = torch.float32 if dtype == np.float32 else torch.float64
        at.upload_inertias(
            ws,
            torch.as_tensor(mass, dtype=tdtype, device=device),
            torch.as_tensor(com, dtype=tdtype, device=device),
            torch.as_tensor(inertia, dtype=tdtype, device=device))
        at.upload_gravity(ws, torch.as_tensor(gravity, dtype=tdtype, device=device))
        at.upload_armature(ws, torch.as_tensor(arm, dtype=tdtype, device=device))
        at.upload_damping(ws, torch.as_tensor(damp, dtype=tdtype, device=device))
        at.upload_friction(
            ws,
            torch.as_tensor(fric, dtype=tdtype, device=device),
            torch.as_tensor(fvel, dtype=tdtype, device=device))


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("count", [1, 4])
def test_scalar_tangent_group_dynamics(floating, count):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    rng = np.random.default_rng(42 + int(floating) * 10 + count)
    q = articulus.random_configuration(model, seed=7)
    nv = model.nv
    nb = model.num_bodies
    nc = contacts.force_dimension
    v = rng.standard_normal(nv)
    a = rng.standard_normal(nv)
    tau = rng.standard_normal(nv)
    dq = rng.standard_normal((count, nv))
    dv = rng.standard_normal((count, nv))
    da = rng.standard_normal((count, nv))
    dtau = rng.standard_normal((count, nv))
    ext = rng.standard_normal((nb, 6))
    dext = rng.standard_normal((count, nb, 6))
    cf = rng.standard_normal(nc)
    dcf = rng.standard_normal((count, nc))

    # rnea_jvp
    p, t = articulus.rnea_jvp(
        model, q, v, a, dq, dv, da,
        external_forces=ext, external_force_tangents=dext,
        contacts=contacts, contact_forces=cf, contact_force_tangents=dcf)
    for j in range(count):
        pj, tj = articulus.rnea_jvp(
            model, q, v, a, dq[j], dv[j], da[j],
            external_forces=ext, external_force_tangents=dext[j],
            contacts=contacts, contact_forces=cf, contact_force_tangents=dcf[j])
        np.testing.assert_allclose(p, pj, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(t[j], tj, atol=1e-12, rtol=1e-12)

    # aba_jvp
    p, t = articulus.aba_jvp(
        model, q, v, tau, dq, dv, dtau,
        external_forces=ext, external_force_tangents=dext,
        contacts=contacts, contact_forces=cf, contact_force_tangents=dcf)
    for j in range(count):
        pj, tj = articulus.aba_jvp(
            model, q, v, tau, dq[j], dv[j], dtau[j],
            external_forces=ext, external_force_tangents=dext[j],
            contacts=contacts, contact_forces=cf, contact_force_tangents=dcf[j])
        np.testing.assert_allclose(p, pj, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(t[j], tj, atol=1e-12, rtol=1e-12)

    # nonlinear_effects_jvp
    p, t = articulus.nonlinear_effects_jvp(
        model, q, v, dq, dv,
        external_forces=ext, contacts=contacts, contact_forces=cf, contact_force_tangents=dcf)
    for j in range(count):
        pj, tj = articulus.nonlinear_effects_jvp(
            model, q, v, dq[j], dv[j],
            external_forces=ext, contacts=contacts, contact_forces=cf,
            contact_force_tangents=dcf[j])
        np.testing.assert_allclose(p, pj, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(t[j], tj, atol=1e-12, rtol=1e-12)

    # generalized_gravity_jvp
    p, t = articulus.generalized_gravity_jvp(model, q, dq)
    for j in range(count):
        pj, tj = articulus.generalized_gravity_jvp(model, q, dq[j])
        np.testing.assert_allclose(p, pj, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(t[j], tj, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("count", [1, 3, 5])
def test_simd_batch_tangent_group_per_robot_params(floating, count):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    B = 6
    rng = np.random.default_rng(100 + int(floating) * 10 + count)
    ws = ab.BatchWorkspace(model, B)
    _upload_per_robot_params(ws, model, B, rng, np.float64)

    q = np.stack([articulus.random_configuration(model, seed=10 + b) for b in range(B)])
    nv, nb, nc = model.nv, model.num_bodies, contacts.force_dimension
    v = rng.standard_normal((B, nv))
    a = rng.standard_normal((B, nv))
    tau = rng.standard_normal((B, nv))
    dq = rng.standard_normal((B * count, nv))
    dv = rng.standard_normal((B * count, nv))
    da = rng.standard_normal((B * count, nv))
    dtau = rng.standard_normal((B * count, nv))
    ext = rng.standard_normal((B, nb, 6))
    dext = rng.standard_normal((B * count, nb, 6))
    cf = rng.standard_normal((B, nc))
    dcf = rng.standard_normal((B * count, nc))

    # Compare grouped against single-tangent calls for each j in 0..count-1
    p_r, t_r = ab.rnea_jvp(
        ws, q, v, a, dq, dv, da,
        external_forces=ext, external_force_tangents=dext,
        contacts=contacts, contact_forces=cf, contact_force_tangents=dcf,
        tangent_group=count)
    p_a, t_a = ab.aba_jvp(
        ws, q, v, tau, dq, dv, dtau,
        external_forces=ext, external_force_tangents=dext,
        contacts=contacts, contact_forces=cf, contact_force_tangents=dcf,
        tangent_group=count)
    qn, vn, dqn, dvn = ab.step_jvp(
        ws, q, v, tau, dq, dv, dtau, 0.01,
        external_forces=ext, external_force_tangents=dext,
        contacts=contacts, contact_forces=cf, contact_force_tangents=dcf,
        tangent_group=count)
    p_n, t_n = ab.nonlinear_effects_jvp(
        ws, q, v, dq, dv,
        external_forces=ext, contacts=contacts, contact_forces=cf, contact_force_tangents=dcf,
        tangent_group=count)
    p_g, t_g = ab.generalized_gravity_jvp(ws, q, dq, tangent_group=count)

    for j in range(count):
        sl = slice(j, B * count, count)
        pr_j, tr_j = ab.rnea_jvp(
            ws, q, v, a, dq[sl], dv[sl], da[sl],
            external_forces=ext, external_force_tangents=dext[sl],
            contacts=contacts, contact_forces=cf, contact_force_tangents=dcf[sl])
        np.testing.assert_allclose(p_r, pr_j, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(t_r[sl], tr_j, atol=1e-11, rtol=1e-11)

        pa_j, ta_j = ab.aba_jvp(
            ws, q, v, tau, dq[sl], dv[sl], dtau[sl],
            external_forces=ext, external_force_tangents=dext[sl],
            contacts=contacts, contact_forces=cf, contact_force_tangents=dcf[sl])
        np.testing.assert_allclose(p_a, pa_j, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(t_a[sl], ta_j, atol=1e-11, rtol=1e-11)

        qnj, vnj, dqnj, dvnj = ab.step_jvp(
            ws, q, v, tau, dq[sl], dv[sl], dtau[sl], 0.01,
            external_forces=ext, external_force_tangents=dext[sl],
            contacts=contacts, contact_forces=cf, contact_force_tangents=dcf[sl])
        np.testing.assert_allclose(qn, qnj, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(vn, vnj, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(dqn[sl], dqnj, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(dvn[sl], dvnj, atol=1e-11, rtol=1e-11)

        pn_j, tn_j = ab.nonlinear_effects_jvp(
            ws, q, v, dq[sl], dv[sl],
            external_forces=ext, contacts=contacts, contact_forces=cf,
            contact_force_tangents=dcf[sl])
        np.testing.assert_allclose(p_n, pn_j, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(t_n[sl], tn_j, atol=1e-11, rtol=1e-11)

        pg_j, tg_j = ab.generalized_gravity_jvp(ws, q, dq[sl])
        np.testing.assert_allclose(p_g, pg_j, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(t_g[sl], tg_j, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("floating", [False, True])
def test_torch_phase1_tangent_group(device, dtype, floating):
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 4, 3
    rng = np.random.default_rng(200 + int(floating))
    tol = 2e-4 if dtype == torch.float32 else 1e-10

    ws_group = at.make_workspace(model, B, device=device)
    _upload_per_robot_params(ws_group, model, B, rng, np_dtype, device=device)

    # Also build a B*k workspace with each robot's parameters repeated k times as the k=1 oracle!
    ws_full = at.make_workspace(model, B * k, device=device)
    # Re-generate with same seed and repeat_interleave(k) for exact parity
    rng_ref = np.random.default_rng(200 + int(floating))
    nb, nv, nc = model.num_bodies, model.nv, contacts.force_dimension
    mass = rng_ref.uniform(0.5, 2.0, size=(B, nb)).astype(np_dtype)
    com = rng_ref.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(np_dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=np_dtype)
    for b in range(B):
        for body in range(nb):
            inertia[b, body] = np.diag(rng_ref.uniform(0.01, 0.08, size=3)).astype(np_dtype)
    gravity = rng_ref.uniform(-10.0, -8.0, size=(B, 3)).astype(np_dtype)
    gravity[:, :2] *= 0.05
    arm = rng_ref.uniform(0.02, 0.15, size=(B, nv)).astype(np_dtype)
    damp = rng_ref.uniform(0.05, 0.25, size=(B, nv)).astype(np_dtype)
    fric = rng_ref.uniform(0.02, 0.12, size=(B, nv)).astype(np_dtype)
    fvel = rng_ref.uniform(0.1, 0.4, size=(B, nv)).astype(np_dtype)
    at.upload_inertias(
        ws_full,
        torch.as_tensor(np.repeat(mass, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(com, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(inertia, k, axis=0), dtype=dtype, device=device))
    at.upload_gravity(ws_full, torch.as_tensor(np.repeat(gravity, k, axis=0), dtype=dtype, device=device))
    at.upload_armature(ws_full, torch.as_tensor(np.repeat(arm, k, axis=0), dtype=dtype, device=device))
    at.upload_damping(ws_full, torch.as_tensor(np.repeat(damp, k, axis=0), dtype=dtype, device=device))
    at.upload_friction(
        ws_full,
        torch.as_tensor(np.repeat(fric, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(fvel, k, axis=0), dtype=dtype, device=device))

    q_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=30 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q_p = q_b.repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    a_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    tau_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    x_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ext_p = torch.randn(B, nb, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    cf_p = torch.randn(B, nc, dtype=dtype, device=device).repeat_interleave(k, dim=0)

    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    da = torch.randn(B * k, nv, dtype=dtype, device=device)
    dtau = torch.randn(B * k, nv, dtype=dtype, device=device)
    dx = torch.randn(B * k, nv, dtype=dtype, device=device)
    dext = torch.randn(B * k, nb, 6, dtype=dtype, device=device)
    dcf = torch.randn(B * k, nc, dtype=dtype, device=device)

    xi_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ang_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)
    dang = torch.randn(B * k, 4, dtype=dtype, device=device)

    def make_q(with_tangent=True):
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

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    with torch.no_grad(), forward_ad.dual_level():
        q_d = make_q(with_tangent=True)
        v_d = forward_ad.make_dual(v_p, dv)
        a_d = forward_ad.make_dual(a_p, da)
        tau_d = forward_ad.make_dual(tau_p, dtau)
        x_d = forward_ad.make_dual(x_p, dx)
        ext_d = forward_ad.make_dual(ext_p, dext)
        cf_d = forward_ad.make_dual(cf_p, dcf)

        # 1. aba (plain and with external + contact forces)
        assert_dual_close(
            at.aba(model, q_d, v_d, tau_d, workspace=ws_group, tangent_group=k),
            at.aba(model, q_d, v_d, tau_d, workspace=ws_full))
        assert_dual_close(
            at.aba(model, q_d, v_d, tau_d, external_forces=ext_d, contacts=contacts,
                   contact_forces=cf_d, workspace=ws_group, tangent_group=k),
            at.aba(model, q_d, v_d, tau_d, external_forces=ext_d, contacts=contacts,
                   contact_forces=cf_d, workspace=ws_full))

        # 2. rnea (plain and with external + contact forces)
        assert_dual_close(
            at.rnea(model, q_d, v_d, a_d, workspace=ws_group, tangent_group=k),
            at.rnea(model, q_d, v_d, a_d, workspace=ws_full))
        assert_dual_close(
            at.rnea(model, q_d, v_d, a_d, external_forces=ext_d, contacts=contacts,
                    contact_forces=cf_d, workspace=ws_group, tangent_group=k),
            at.rnea(model, q_d, v_d, a_d, external_forces=ext_d, contacts=contacts,
                    contact_forces=cf_d, workspace=ws_full))

        # 3. step (plain and with external + contact forces)
        qn_g, vn_g = at.step(
            model, q_d, v_d, tau_d, 0.01, external_forces=ext_d, contacts=contacts,
            contact_forces=cf_d, workspace=ws_group, tangent_group=k)
        qn_r, vn_r = at.step(
            model, q_d, v_d, tau_d, 0.01, external_forces=ext_d, contacts=contacts,
            contact_forces=cf_d, workspace=ws_full)
        assert_dual_close(vn_g, vn_r)
        if floating:
            torch.testing.assert_close(qn_g.assemble(), qn_r.assemble(), atol=tol, rtol=tol)
            assert_dual_close(at._resolve_q(model, qn_g)[1], at._resolve_q(model, qn_r)[1])
        else:
            assert_dual_close(qn_g, qn_r)

        # 4. nonlinear_effects (plain and with forces)
        assert_dual_close(
            at.nonlinear_effects(model, q_d, v_d, workspace=ws_group, tangent_group=k),
            at.nonlinear_effects(model, q_d, v_d, workspace=ws_full))
        assert_dual_close(
            at.nonlinear_effects(model, q_d, v_d, external_forces=ext_d, contacts=contacts,
                                 contact_forces=cf_d, workspace=ws_group, tangent_group=k),
            at.nonlinear_effects(model, q_d, v_d, external_forces=ext_d, contacts=contacts,
                                 contact_forces=cf_d, workspace=ws_full))

        # 5. generalized_gravity
        assert_dual_close(
            at.generalized_gravity(model, q_d, workspace=ws_group, tangent_group=k),
            at.generalized_gravity(model, q_d, workspace=ws_full))

        # 6. mass_matvec & inverse_mass_matvec
        assert_dual_close(
            at.mass_matvec(model, q_d, x_d, workspace=ws_group, tangent_group=k),
            at.mass_matvec(model, q_d, x_d, workspace=ws_full))
        assert_dual_close(
            at.inverse_mass_matvec(model, q_d, x_d, workspace=ws_group, tangent_group=k),
            at.inverse_mass_matvec(model, q_d, x_d, workspace=ws_full))

        # 7. All-None tangents inside dual_level() returns primal expanded to B*k
        q_plain = make_q(with_tangent=False)
        y_none = at.aba(model, q_plain, v_p, tau_p, workspace=ws_group, tangent_group=k)
        y_ref = at.aba(model, q_plain, v_p, tau_p, workspace=ws_full)
        torch.testing.assert_close(y_none, y_ref, atol=tol, rtol=tol)


def test_torch_tangent_group_validation_errors():
    model, _ = _make_model_and_contacts(floating=False, dtype=np.float64)
    B, k, nv = 2, 3, model.nv
    q = torch.randn(B * k, nv, dtype=torch.float64)
    v = torch.randn(B * k, nv, dtype=torch.float64)
    tau = torch.randn(B * k, nv, dtype=torch.float64)

    with pytest.raises(ValueError, match=">= 1"):
        at.aba(model, q, v, tau, tangent_group=0)

    # Outside dual_level()
    with pytest.raises(ValueError, match="forward mode only"):
        at.aba(model, q, v, tau, tangent_group=k)

    # Batch size not divisible by tangent_group
    with torch.no_grad(), forward_ad.dual_level():
        q_bad = forward_ad.make_dual(q[:5], torch.randn_like(q[:5]))
        with pytest.raises(ValueError, match="multiple"):
            at.aba(model, q_bad, v[:5], tau[:5], tangent_group=k)

    # requires_grad=True under grad enabled
    with forward_ad.dual_level():
        q_rg = forward_ad.make_dual(q.clone().requires_grad_(True), torch.randn_like(q))
        with pytest.raises(ValueError, match="requires_grad"):
            at.aba(model, q_rg, v, tau, tangent_group=k)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("solver", [articulus.ConstraintSolver.RECURSIVE,
                                    articulus.ConstraintSolver.DIRECT])
def test_scalar_tangent_group_constrained_and_impulses(floating, solver):
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np.float64)
    rng = np.random.default_rng(300 + int(floating))
    q = articulus.random_configuration(model, seed=19)
    nv, nb = model.nv, model.num_bodies
    count = 3
    v = rng.standard_normal(nv)
    tau = rng.standard_normal(nv)
    dq = rng.standard_normal((count, nv))
    dv = rng.standard_normal((count, nv))
    dtau = rng.standard_normal((count, nv))
    ext = rng.standard_normal((nb, 6))
    dext = rng.standard_normal((count, nb, 6))
    settings = articulus.ConstraintSettings(solver=solver)

    a, lam, da, dlam, _ = articulus.constrained_aba_jvp(
        model, contacts, q, v, tau, dq, dv, dtau, settings=settings,
        external_forces=ext, external_force_tangents=dext)
    for j in range(count):
        aj, lamj, daj, dlamj, _ = articulus.constrained_aba_jvp(
            model, contacts, q, v, tau, dq[j], dv[j], dtau[j], settings=settings,
            external_forces=ext, external_force_tangents=dext[j])
        np.testing.assert_allclose(a, aj, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(lam, lamj, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(da[j], daj, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(dlam[j], dlamj, atol=1e-10, rtol=1e-10)

    vp, imp, dvp, dimp, _ = articulus.impulse_dynamics_jvp(
        model, contacts, q, v, dq, dv, restitution=0.3, settings=settings)
    for j in range(count):
        vpj, impj, dvpj, dimpj, _ = articulus.impulse_dynamics_jvp(
            model, contacts, q, v, dq[j], dv[j], restitution=0.3, settings=settings)
        np.testing.assert_allclose(vp, vpj, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(imp, impj, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(dvp[j], dvpj, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(dimp[j], dimpj, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("solver", [articulus.ConstraintSolver.RECURSIVE,
                                    articulus.ConstraintSolver.DIRECT])
def test_torch_phase2_constrained_tangent_group(device, dtype, floating, solver):
    np_dtype = np.float64
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 3, 3
    rng = np.random.default_rng(400 + int(floating))
    tol = 1e-6
    settings = articulus.ConstraintSettings(solver=solver)

    ws_group = at.make_workspace(model, B, device=device)
    _upload_per_robot_params(ws_group, model, B, rng, np_dtype, device=device)

    ws_full = at.make_workspace(model, B * k, device=device)
    rng_ref = np.random.default_rng(400 + int(floating))
    nb, nv, nc = model.num_bodies, model.nv, contacts.force_dimension
    mass = rng_ref.uniform(0.5, 2.0, size=(B, nb)).astype(np_dtype)
    com = rng_ref.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(np_dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=np_dtype)
    for b in range(B):
        for body in range(nb):
            inertia[b, body] = np.diag(rng_ref.uniform(0.01, 0.08, size=3)).astype(np_dtype)
    gravity = rng_ref.uniform(-10.0, -8.0, size=(B, 3)).astype(np_dtype)
    gravity[:, :2] *= 0.05
    arm = rng_ref.uniform(0.02, 0.15, size=(B, nv)).astype(np_dtype)
    damp = rng_ref.uniform(0.05, 0.25, size=(B, nv)).astype(np_dtype)
    fric = rng_ref.uniform(0.02, 0.12, size=(B, nv)).astype(np_dtype)
    fvel = rng_ref.uniform(0.1, 0.4, size=(B, nv)).astype(np_dtype)
    at.upload_inertias(
        ws_full,
        torch.as_tensor(np.repeat(mass, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(com, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(inertia, k, axis=0), dtype=dtype, device=device))
    at.upload_gravity(ws_full, torch.as_tensor(np.repeat(gravity, k, axis=0), dtype=dtype, device=device))
    at.upload_armature(ws_full, torch.as_tensor(np.repeat(arm, k, axis=0), dtype=dtype, device=device))
    at.upload_damping(ws_full, torch.as_tensor(np.repeat(damp, k, axis=0), dtype=dtype, device=device))
    at.upload_friction(
        ws_full,
        torch.as_tensor(np.repeat(fric, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(fvel, k, axis=0), dtype=dtype, device=device))

    q_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=50 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q_p = q_b.repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    tau_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ext_p = torch.randn(B, nb, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    app_p = torch.randn(B, nc, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    dtau = torch.randn(B * k, nv, dtype=dtype, device=device)
    dext = torch.randn(B * k, nb, 6, dtype=dtype, device=device)
    dapp = torch.randn(B * k, nc, dtype=dtype, device=device)

    xi_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ang_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)
    dang = torch.randn(B * k, 4, dtype=dtype, device=device)

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    with torch.no_grad(), forward_ad.dual_level():
        if floating:
            q_d = at.Configuration(model)
            q_d[1] = at.SE3.exp(forward_ad.make_dual(xi_p, dxi))
            for i in range(4):
                q_d[2 + i] = forward_ad.make_dual(ang_p[:, i:i + 1], dang[:, i:i + 1])
        else:
            q_d = forward_ad.make_dual(q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        tau_d = forward_ad.make_dual(tau_p, dtau)
        ext_d = forward_ad.make_dual(ext_p, dext)
        app_d = forward_ad.make_dual(app_p, dapp)

        # 1. constrained_aba (with external forces + force tangents)
        a_g, lam_g = at.constrained_aba(
            model, contacts, q_d, v_d, tau_d, settings=settings, external_forces=ext_d,
            workspace=ws_group, tangent_group=k)
        a_r, lam_r = at.constrained_aba(
            model, contacts, q_d, v_d, tau_d, settings=settings, external_forces=ext_d,
            workspace=ws_full)
        assert_dual_close(a_g, a_r)
        assert_dual_close(lam_g, lam_r)

        # 2. constrained_step (with external forces + applied forces)
        qn_g, vn_g, l_g = at.constrained_step(
            model, contacts, q_d, v_d, tau_d, 0.01, settings=settings, external_forces=ext_d,
            applied=contacts, applied_forces=app_d, workspace=ws_group, tangent_group=k)
        qn_r, vn_r, l_r = at.constrained_step(
            model, contacts, q_d, v_d, tau_d, 0.01, settings=settings, external_forces=ext_d,
            applied=contacts, applied_forces=app_d, workspace=ws_full)
        assert_dual_close(vn_g, vn_r)
        assert_dual_close(l_g, l_r)
        if floating:
            torch.testing.assert_close(qn_g.assemble(), qn_r.assemble(), atol=tol, rtol=tol)
            assert_dual_close(at._resolve_q(model, qn_g)[1], at._resolve_q(model, qn_r)[1])
        else:
            assert_dual_close(qn_g, qn_r)

        # 3. impulse_dynamics
        vp_g, imp_g = at.impulse_dynamics(
            model, contacts, q_d, v_d, restitution=0.25, settings=settings,
            workspace=ws_group, tangent_group=k)
        vp_r, imp_r = at.impulse_dynamics(
            model, contacts, q_d, v_d, restitution=0.25, settings=settings, workspace=ws_full)
        assert_dual_close(vp_g, vp_r)
        assert_dual_close(imp_g, imp_r)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
def test_torch_phase3_coriolis_centroidal_energy_tangent_group(device, dtype, floating):
    np_dtype = np.float64
    model, _ = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 3, 3
    rng = np.random.default_rng(500 + int(floating))
    tol = 1e-6

    ws_group = at.make_workspace(model, B, device=device)
    _upload_per_robot_params(ws_group, model, B, rng, np_dtype, device=device)

    ws_full = at.make_workspace(model, B * k, device=device)
    rng_ref = np.random.default_rng(500 + int(floating))
    nb, nv = model.num_bodies, model.nv
    mass = rng_ref.uniform(0.5, 2.0, size=(B, nb)).astype(np_dtype)
    com = rng_ref.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(np_dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=np_dtype)
    for b in range(B):
        for body in range(nb):
            inertia[b, body] = np.diag(rng_ref.uniform(0.01, 0.08, size=3)).astype(np_dtype)
    gravity = rng_ref.uniform(-10.0, -8.0, size=(B, 3)).astype(np_dtype)
    gravity[:, :2] *= 0.05
    arm = rng_ref.uniform(0.02, 0.15, size=(B, nv)).astype(np_dtype)
    damp = rng_ref.uniform(0.05, 0.25, size=(B, nv)).astype(np_dtype)
    fric = rng_ref.uniform(0.02, 0.12, size=(B, nv)).astype(np_dtype)
    fvel = rng_ref.uniform(0.1, 0.4, size=(B, nv)).astype(np_dtype)
    at.upload_inertias(
        ws_full,
        torch.as_tensor(np.repeat(mass, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(com, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(inertia, k, axis=0), dtype=dtype, device=device))
    at.upload_gravity(ws_full, torch.as_tensor(np.repeat(gravity, k, axis=0), dtype=dtype, device=device))
    at.upload_armature(ws_full, torch.as_tensor(np.repeat(arm, k, axis=0), dtype=dtype, device=device))
    at.upload_damping(ws_full, torch.as_tensor(np.repeat(damp, k, axis=0), dtype=dtype, device=device))
    at.upload_friction(
        ws_full,
        torch.as_tensor(np.repeat(fric, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(fvel, k, axis=0), dtype=dtype, device=device))

    q_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=70 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q_p = q_b.repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    x_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    f_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    dx = torch.randn(B * k, nv, dtype=dtype, device=device)
    df = torch.randn(B * k, 6, dtype=dtype, device=device)

    xi_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ang_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)
    dang = torch.randn(B * k, 4, dtype=dtype, device=device)

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    with torch.no_grad(), forward_ad.dual_level():
        if floating:
            q_d = at.Configuration(model)
            q_d[1] = at.SE3.exp(forward_ad.make_dual(xi_p, dxi))
            for i in range(4):
                q_d[2 + i] = forward_ad.make_dual(ang_p[:, i:i + 1], dang[:, i:i + 1])
        else:
            q_d = forward_ad.make_dual(q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        x_d = forward_ad.make_dual(x_p, dx)
        f_d = forward_ad.make_dual(f_p, df)

        # Energies
        assert_dual_close(
            at.potential_energy(model, q_d, workspace=ws_group, tangent_group=k),
            at.potential_energy(model, q_d, workspace=ws_full))
        assert_dual_close(
            at.kinetic_energy(model, q_d, v_d, workspace=ws_group, tangent_group=k),
            at.kinetic_energy(model, q_d, v_d, workspace=ws_full))

        # Coriolis matvecs
        assert_dual_close(
            at.coriolis_matvec(model, q_d, v_d, x_d, workspace=ws_group, tangent_group=k),
            at.coriolis_matvec(model, q_d, v_d, x_d, workspace=ws_full))
        assert_dual_close(
            at.coriolis_transpose_matvec(model, q_d, v_d, x_d, workspace=ws_group, tangent_group=k),
            at.coriolis_transpose_matvec(model, q_d, v_d, x_d, workspace=ws_full))

        # Centroidal matvecs
        assert_dual_close(
            at.centroidal_momentum(model, q_d, v_d, workspace=ws_group, tangent_group=k),
            at.centroidal_momentum(model, q_d, v_d, workspace=ws_full))
        assert_dual_close(
            at.centroidal_map_matvec(model, q_d, x_d, workspace=ws_group, tangent_group=k),
            at.centroidal_map_matvec(model, q_d, x_d, workspace=ws_full))
        assert_dual_close(
            at.centroidal_map_transpose_matvec(model, q_d, f_d, workspace=ws_group, tangent_group=k),
            at.centroidal_map_transpose_matvec(model, q_d, f_d, workspace=ws_full))
        assert_dual_close(
            at.centroidal_momentum_time_variation(model, q_d, v_d, x_d, workspace=ws_group, tangent_group=k),
            at.centroidal_momentum_time_variation(model, q_d, v_d, x_d, workspace=ws_full))
        assert_dual_close(
            at.centroidal_map_time_variation_matvec(model, q_d, v_d, x_d, workspace=ws_group, tangent_group=k),
            at.centroidal_map_time_variation_matvec(model, q_d, v_d, x_d, workspace=ws_full))
        assert_dual_close(
            at.centroidal_map_time_variation_transpose_matvec(model, q_d, v_d, f_d, workspace=ws_group, tangent_group=k),
            at.centroidal_map_time_variation_transpose_matvec(model, q_d, v_d, f_d, workspace=ws_full))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
def test_torch_phase4_kinematics_com_contacts_tangent_group(device, dtype, floating):
    np_dtype = np.float64
    model, contacts = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 3, 3
    rng = np.random.default_rng(600 + int(floating))
    tol = 1e-6

    ws_group = at.make_workspace(model, B, device=device)
    _upload_per_robot_params(ws_group, model, B, rng, np_dtype, device=device)

    ws_full = at.make_workspace(model, B * k, device=device)
    rng_ref = np.random.default_rng(600 + int(floating))
    nb, nv, nc = model.num_bodies, model.nv, contacts.force_dimension
    mass = rng_ref.uniform(0.5, 2.0, size=(B, nb)).astype(np_dtype)
    com = rng_ref.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(np_dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=np_dtype)
    for b in range(B):
        for body in range(nb):
            inertia[b, body] = np.diag(rng_ref.uniform(0.01, 0.08, size=3)).astype(np_dtype)
    gravity = rng_ref.uniform(-10.0, -8.0, size=(B, 3)).astype(np_dtype)
    gravity[:, :2] *= 0.05
    arm = rng_ref.uniform(0.02, 0.15, size=(B, nv)).astype(np_dtype)
    damp = rng_ref.uniform(0.05, 0.25, size=(B, nv)).astype(np_dtype)
    fric = rng_ref.uniform(0.02, 0.12, size=(B, nv)).astype(np_dtype)
    fvel = rng_ref.uniform(0.1, 0.4, size=(B, nv)).astype(np_dtype)
    at.upload_inertias(
        ws_full,
        torch.as_tensor(np.repeat(mass, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(com, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(inertia, k, axis=0), dtype=dtype, device=device))
    at.upload_gravity(ws_full, torch.as_tensor(np.repeat(gravity, k, axis=0), dtype=dtype, device=device))
    at.upload_armature(ws_full, torch.as_tensor(np.repeat(arm, k, axis=0), dtype=dtype, device=device))
    at.upload_damping(ws_full, torch.as_tensor(np.repeat(damp, k, axis=0), dtype=dtype, device=device))
    at.upload_friction(
        ws_full,
        torch.as_tensor(np.repeat(fric, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(fvel, k, axis=0), dtype=dtype, device=device))

    q_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=90 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q_p = q_b.repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    a_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    cf_p = torch.randn(B, nc, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    da = torch.randn(B * k, nv, dtype=dtype, device=device)
    dcf = torch.randn(B * k, nc, dtype=dtype, device=device)

    xi_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ang_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)
    dang = torch.randn(B * k, 4, dtype=dtype, device=device)

    frames = [0, model.num_frames - 1] if model.num_frames > 1 else [0]

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    with torch.no_grad(), forward_ad.dual_level():
        if floating:
            q_d = at.Configuration(model)
            q_d[1] = at.SE3.exp(forward_ad.make_dual(xi_p, dxi))
            for i in range(4):
                q_d[2 + i] = forward_ad.make_dual(ang_p[:, i:i + 1], dang[:, i:i + 1])
        else:
            q_d = forward_ad.make_dual(q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        a_d = forward_ad.make_dual(a_p, da)
        cf_d = forward_ad.make_dual(cf_p, dcf)

        # Frame pose & placement (single & multi-frame)
        p_g = at.frame_pose(model, q_d, frames[-1], workspace=ws_group, tangent_group=k)
        p_r = at.frame_pose(model, q_d, frames[-1], workspace=ws_full)
        torch.testing.assert_close(p_g.value, p_r.value, atol=tol, rtol=tol)
        torch.testing.assert_close(
            forward_ad.unpack_dual(p_g.carrier).tangent,
            forward_ad.unpack_dual(p_r.carrier).tangent, atol=tol, rtol=tol)

        R_g, t_g = at.frame_placement(model, q_d, frames, workspace=ws_group, tangent_group=k)
        R_r, t_r = at.frame_placement(model, q_d, frames, workspace=ws_full)
        assert_dual_close(R_g, R_r)
        assert_dual_close(t_g, t_r)

        # Frame kinematics across all ReferenceFrame modes
        for ref in (articulus.ReferenceFrame.LOCAL,
                    articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                    articulus.ReferenceFrame.WORLD):
            pose_g, vel_g, acc_g = at.frame_kinematics(
                model, q_d, v_d, a_d, frames, reference=ref, workspace=ws_group, tangent_group=k)
            pose_r, vel_r, acc_r = at.frame_kinematics(
                model, q_d, v_d, a_d, frames, reference=ref, workspace=ws_full)
            torch.testing.assert_close(pose_g.value, pose_r.value, atol=tol, rtol=tol)
            torch.testing.assert_close(
                forward_ad.unpack_dual(pose_g.carrier).tangent,
                forward_ad.unpack_dual(pose_r.carrier).tangent, atol=tol, rtol=tol)
            assert_dual_close(vel_g, vel_r)
            assert_dual_close(acc_g, acc_r)

        assert_dual_close(
            at.frame_velocity(model, q_d, v_d, frames[-1], workspace=ws_group, tangent_group=k),
            at.frame_velocity(model, q_d, v_d, frames[-1], workspace=ws_full))
        assert_dual_close(
            at.frame_acceleration(model, q_d, v_d, a_d, frames[-1], workspace=ws_group, tangent_group=k),
            at.frame_acceleration(model, q_d, v_d, a_d, frames[-1], workspace=ws_full))

        # Center of mass (pos, vel, acc)
        assert_dual_close(
            at.center_of_mass(model, q_d, workspace=ws_group, tangent_group=k),
            at.center_of_mass(model, q_d, workspace=ws_full))
        c_g, cv_g = at.center_of_mass(model, q_d, v_d, workspace=ws_group, tangent_group=k)
        c_r, cv_r = at.center_of_mass(model, q_d, v_d, workspace=ws_full)
        assert_dual_close(c_g, c_r)
        assert_dual_close(cv_g, cv_r)
        c_g, cv_g, ca_g = at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_group, tangent_group=k)
        c_r, cv_r, ca_r = at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_full)
        assert_dual_close(c_g, c_r)
        assert_dual_close(cv_g, cv_r)
        assert_dual_close(ca_g, ca_r)

        # Contacts
        assert_dual_close(
            at.contact_acceleration(model, contacts, q_d, v_d, a_d, workspace=ws_group, tangent_group=k),
            at.contact_acceleration(model, contacts, q_d, v_d, a_d, workspace=ws_full))
        assert_dual_close(
            at.contact_jacobian_transpose_matvec(model, contacts, q_d, cf_d, workspace=ws_group, tangent_group=k),
            at.contact_jacobian_transpose_matvec(model, contacts, q_d, cf_d, workspace=ws_full))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
def test_torch_phase5_jacobians_and_dense_tangent_group(device, dtype, floating):
    np_dtype = np.float64
    model, _ = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 3, 3
    rng = np.random.default_rng(700 + int(floating))
    tol = 1e-6

    ws_group = at.make_workspace(model, B, device=device)
    _upload_per_robot_params(ws_group, model, B, rng, np_dtype, device=device)

    ws_full = at.make_workspace(model, B * k, device=device)
    rng_ref = np.random.default_rng(700 + int(floating))
    nb, nv = model.num_bodies, model.nv
    mass = rng_ref.uniform(0.5, 2.0, size=(B, nb)).astype(np_dtype)
    com = rng_ref.uniform(-0.05, 0.05, size=(B, nb, 3)).astype(np_dtype)
    inertia = np.zeros((B, nb, 3, 3), dtype=np_dtype)
    for b in range(B):
        for body in range(nb):
            inertia[b, body] = np.diag(rng_ref.uniform(0.01, 0.08, size=3)).astype(np_dtype)
    gravity = rng_ref.uniform(-10.0, -8.0, size=(B, 3)).astype(np_dtype)
    gravity[:, :2] *= 0.05
    arm = rng_ref.uniform(0.02, 0.15, size=(B, nv)).astype(np_dtype)
    damp = rng_ref.uniform(0.05, 0.25, size=(B, nv)).astype(np_dtype)
    fric = rng_ref.uniform(0.02, 0.12, size=(B, nv)).astype(np_dtype)
    fvel = rng_ref.uniform(0.1, 0.4, size=(B, nv)).astype(np_dtype)
    at.upload_inertias(
        ws_full,
        torch.as_tensor(np.repeat(mass, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(com, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(inertia, k, axis=0), dtype=dtype, device=device))
    at.upload_gravity(ws_full, torch.as_tensor(np.repeat(gravity, k, axis=0), dtype=dtype, device=device))
    at.upload_armature(ws_full, torch.as_tensor(np.repeat(arm, k, axis=0), dtype=dtype, device=device))
    at.upload_damping(ws_full, torch.as_tensor(np.repeat(damp, k, axis=0), dtype=dtype, device=device))
    at.upload_friction(
        ws_full,
        torch.as_tensor(np.repeat(fric, k, axis=0), dtype=dtype, device=device),
        torch.as_tensor(np.repeat(fvel, k, axis=0), dtype=dtype, device=device))

    q_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=110 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q_p = q_b.repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    xi_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ang_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)
    dang = torch.randn(B * k, 4, dtype=dtype, device=device)

    frames = [0, model.num_frames - 1] if model.num_frames > 1 else [0]
    bodies = [1, nb - 1]

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    with torch.no_grad(), forward_ad.dual_level():
        if floating:
            q_d = at.Configuration(model)
            q_d[1] = at.SE3.exp(forward_ad.make_dual(xi_p, dxi))
            for i in range(4):
                q_d[2 + i] = forward_ad.make_dual(ang_p[:, i:i + 1], dang[:, i:i + 1])
        else:
            q_d = forward_ad.make_dual(q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)

        for ref in (articulus.ReferenceFrame.LOCAL,
                    articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                    articulus.ReferenceFrame.WORLD):
            assert_dual_close(
                at.frame_jacobian(model, q_d, frames[-1], reference=ref, workspace=ws_group, tangent_group=k),
                at.frame_jacobian(model, q_d, frames[-1], reference=ref, workspace=ws_full))
            assert_dual_close(
                at.frame_jacobian(model, q_d, frames, reference=ref, workspace=ws_group, tangent_group=k),
                at.frame_jacobian(model, q_d, frames, reference=ref, workspace=ws_full))
            assert_dual_close(
                at.body_jacobian(model, q_d, bodies[-1], reference=ref, workspace=ws_group, tangent_group=k),
                at.body_jacobian(model, q_d, bodies[-1], reference=ref, workspace=ws_full))
            assert_dual_close(
                at.body_jacobian(model, q_d, bodies, reference=ref, workspace=ws_group, tangent_group=k),
                at.body_jacobian(model, q_d, bodies, reference=ref, workspace=ws_full))

        assert_dual_close(
            at.center_of_mass_jacobian(model, q_d, workspace=ws_group, tangent_group=k),
            at.center_of_mass_jacobian(model, q_d, workspace=ws_full))
        assert_dual_close(
            at.coriolis_matrix(model, q_d, v_d, workspace=ws_group, tangent_group=k),
            at.coriolis_matrix(model, q_d, v_d, workspace=ws_full))
        assert_dual_close(
            at.centroidal_map(model, q_d, workspace=ws_group, tangent_group=k),
            at.centroidal_map(model, q_d, workspace=ws_full))
        Ag, Ig, hg = at.centroidal_map(model, q_d, v_d, workspace=ws_group, tangent_group=k)
        Ar, Ir, hr = at.centroidal_map(model, q_d, v_d, workspace=ws_full)
        assert_dual_close(Ag, Ar)
        assert_dual_close(Ig, Ir)
        assert_dual_close(hg, hr)
        assert_dual_close(
            at.centroidal_map_time_variation(model, q_d, v_d, workspace=ws_group, tangent_group=k),
            at.centroidal_map_time_variation(model, q_d, v_d, workspace=ws_full))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("floating", [False, True])
def test_torch_phase6_configuration_tangent_group(device, dtype, floating):
    np_dtype = np.float64
    model, _ = _make_model_and_contacts(floating=floating, dtype=np_dtype)
    B, k = 3, 4
    nv = model.nv
    tol = 1e-6

    ws_group = at.make_workspace(model, B, device=device)
    ws_full = at.make_workspace(model, B * k, device=device)

    q0_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=130 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q1_b = torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=150 + b) for b in range(B)]),
        dtype=dtype, device=device)
    q0_p = q0_b.repeat_interleave(k, dim=0)
    q1_p = q1_b.repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq0 = torch.randn(B * k, nv, dtype=dtype, device=device)
    dq1 = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)

    xi0_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0) * 0.2
    xi1_p = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0) * 0.2
    ang0_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    ang1_p = torch.randn(B, 4, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dxi0 = torch.randn(B * k, 6, dtype=dtype, device=device)
    dxi1 = torch.randn(B * k, 6, dtype=dtype, device=device)
    dang0 = torch.randn(B * k, 4, dtype=dtype, device=device)
    dang1 = torch.randn(B * k, 4, dtype=dtype, device=device)

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    def assert_cfg_close(got, ref):
        if floating:
            torch.testing.assert_close(got.assemble(), ref.assemble(), atol=tol, rtol=tol)
            assert_dual_close(at._resolve_q(model, got)[1], at._resolve_q(model, ref)[1])
        else:
            assert_dual_close(got, ref)

    with torch.no_grad(), forward_ad.dual_level():
        if floating:
            q0_d = at.Configuration(model)
            q0_d[1] = at.SE3.exp(forward_ad.make_dual(xi0_p, dxi0))
            q1_d = at.Configuration(model)
            q1_d[1] = at.SE3.exp(forward_ad.make_dual(xi1_p, dxi1))
            for i in range(4):
                q0_d[2 + i] = forward_ad.make_dual(ang0_p[:, i:i + 1], dang0[:, i:i + 1])
                q1_d[2 + i] = forward_ad.make_dual(ang1_p[:, i:i + 1], dang1[:, i:i + 1])
        else:
            q0_d = forward_ad.make_dual(q0_p, dq0)
            q1_d = forward_ad.make_dual(q1_p, dq1)
        v_d = forward_ad.make_dual(v_p, dv)
        alpha_d = forward_ad.make_dual(
            torch.tensor(0.35, dtype=dtype, device=device),
            torch.tensor(0.2, dtype=dtype, device=device))

        assert_cfg_close(
            at.integrate(model, q0_d, v_d, 0.05, workspace=ws_group, tangent_group=k),
            at.integrate(model, q0_d, v_d, 0.05, workspace=ws_full))
        assert_dual_close(
            at.difference(model, q0_d, q1_d, workspace=ws_group, tangent_group=k),
            at.difference(model, q0_d, q1_d, workspace=ws_full))
        assert_cfg_close(
            at.interpolate(model, q0_d, q1_d, alpha_d, workspace=ws_group, tangent_group=k),
            at.interpolate(model, q0_d, q1_d, alpha_d, workspace=ws_full))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_torch_manifold_tangent_group(device, dtype):
    """Multi-tangent JVP for SE3, SO3, and SE2 ops matches flat forward-mode AD."""
    B, k = 5, 4
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.manual_seed(77)

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    def assert_pose_close(got, ref):
        torch.testing.assert_close(got.value, ref.value, atol=tol, rtol=tol)
        gt = forward_ad.unpack_dual(got.carrier).tangent
        rt = forward_ad.unpack_dual(ref.carrier).tangent
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    specs = [
        (at.SE3, at.log6, 6, 9, 3),
        (at.SO3, at.log3, 3, 6, 3),
        (at.SE2, at.se2_log, 3, 4, 2),
    ]

    for Cls, log_fn, D, Z, P in specs:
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

            # exp & gram_schmidt
            a_grp = Cls.exp(xi_a, tangent_group=k)
            a_ref = Cls.exp(xi_a)
            assert_pose_close(a_grp, a_ref)

            b_grp = Cls.exp(xi_b, tangent_group=k)
            b_ref = Cls.exp(xi_b)
            assert_pose_close(b_grp, b_ref)

            gs_grp = Cls.from_gram_schmidt(z, tangent_group=k)
            gs_ref = Cls.from_gram_schmidt(z)
            assert_pose_close(gs_grp, gs_ref)

            # compose, inverse, integrate, act, log (binary & unary)
            assert_pose_close(a_grp.compose(b_grp, tangent_group=k), a_ref.compose(b_ref))
            assert_pose_close(a_grp.inverse(tangent_group=k), a_ref.inverse())
            assert_pose_close(a_grp.integrate(xi_b, tangent_group=k), a_ref.integrate(xi_b))
            assert_dual_close(a_grp.act(pt, tangent_group=k), a_ref.act(pt))
            assert_dual_close(log_fn(a_grp, b_grp, tangent_group=k), log_fn(a_ref, b_ref))
            assert_dual_close(log_fn(a_grp, tangent_group=k), log_fn(a_ref))

            # partial None tangents (constant second operand)
            b_const = Cls.from_value(b_ref.value)
            assert_pose_close(a_grp.compose(b_const, tangent_group=k), a_ref.compose(b_const))
            assert_dual_close(log_fn(a_grp, b_const, tangent_group=k), log_fn(a_ref, b_const))
            assert_dual_close(a_grp.act(pt_p, tangent_group=k), a_ref.act(pt_p))

            # multi-dimensional leading batch shape (B, k, D)
            xi_3d = forward_ad.make_dual(xi_a_p.reshape(B, k, D), dxi_a.reshape(B, k, D))
            assert_pose_close(Cls.exp(xi_3d, tangent_group=k), Cls.exp(xi_3d))


def _random_q(model, B, dtype, device, seed_base=100):
    return torch.as_tensor(
        np.stack([articulus.random_configuration(model, seed=seed_base + b) for b in range(B)]),
        dtype=dtype, device=device)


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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("floating", [False, True])
def test_torch_tangent_group_context_manager(device, floating):
    """`with articulus.torch.tangent_group(k):` applies to all ops including SE3 `@`."""
    model, _ = _make_model_and_contacts(floating=floating, dtype=np.float64)
    B, k = 3, 4
    dtype = torch.float64
    tol = 1e-11
    torch.manual_seed(123)
    nq, nv = model.nq, model.nv

    ws_group = at.make_workspace(model, B, device=device)
    ws_full = at.make_workspace(model, B * k, device=device)

    q_p = _random_q(model, B, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    a_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    tau_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    da = torch.randn(B * k, nv, dtype=dtype, device=device)
    dtau = torch.randn(B * k, nv, dtype=dtype, device=device)
    xi_p = (0.3 * torch.randn(B, 6, dtype=dtype, device=device)).repeat_interleave(k, dim=0)
    dxi = torch.randn(B * k, 6, dtype=dtype, device=device)

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    with torch.no_grad(), forward_ad.dual_level():
        q_d = _make_dual_q(model, q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        a_d = forward_ad.make_dual(a_p, da)
        tau_d = forward_ad.make_dual(tau_p, dtau)
        xi_d = forward_ad.make_dual(xi_p, dxi)

        # Flat reference (outside context manager)
        ref_aba = at.aba(model, q_d, v_d, tau_d, workspace=ws_full)
        ref_rnea = at.rnea(model, q_d, v_d, a_d, workspace=ws_full)
        ref_com = at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_full)
        ref_pose = at.frame_pose(model, q_d, 0, workspace=ws_full)
        ref_delta = at.SE3.exp(xi_d)
        ref_comp = ref_pose @ ref_delta
        ref_log = at.log6(ref_comp, ref_pose)

        # Inside `with at.tangent_group(k):` — no explicit `tangent_group=` needed, including `@`
        with at.tangent_group(k):
            got_aba = at.aba(model, q_d, v_d, tau_d, workspace=ws_group)
            got_rnea = at.rnea(model, q_d, v_d, a_d, workspace=ws_group)
            got_com = at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_group)
            got_pose = at.frame_pose(model, q_d, 0, workspace=ws_group)
            got_delta = at.SE3.exp(xi_d)
            got_comp = got_pose @ got_delta
            got_log = at.log6(got_comp, got_pose)

            # Explicit override `tangent_group=1` inside the context block
            got_override = at.aba(model, q_d, v_d, tau_d, workspace=ws_full, tangent_group=1)

            # Nested context manager
            with at.tangent_group(1):
                got_nested = at.rnea(model, q_d, v_d, a_d, workspace=ws_full)

            # Outer context restored after nested block
            got_after_nested = at.aba(model, q_d, v_d, tau_d, workspace=ws_group)

        assert_dual_close(got_aba, ref_aba)
        assert_dual_close(got_rnea, ref_rnea)
        for g, r in zip(got_com, ref_com):
            assert_dual_close(g, r)
        assert_dual_close(got_log, ref_log)
        assert_dual_close(got_override, ref_aba)
        assert_dual_close(got_nested, ref_rnea)
        assert_dual_close(got_after_nested, ref_aba)

        # Exception safety: context resets to 1 if an exception is raised inside the block
        with pytest.raises(RuntimeError):
            with at.tangent_group(k):
                raise RuntimeError("boom")
        assert_dual_close(at.aba(model, q_d, v_d, tau_d, workspace=ws_full), ref_aba)

    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            with at.tangent_group(bad):
                pass


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_torch_tangent_group_edge_cases(device, dtype):
    """Edge cases: B=1, k=1, all-None tangents, partial-None tangents, zero tangents, NaN GS."""
    np_dtype = np.float32 if dtype == torch.float32 else np.float64
    model, _ = _make_model_and_contacts(floating=True, dtype=np_dtype)
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.manual_seed(999)
    nv = model.nv

    def assert_dual_close(got, ref):
        gp, gt = forward_ad.unpack_dual(got)
        rp, rt = forward_ad.unpack_dual(ref)
        torch.testing.assert_close(gp, rp, atol=tol, rtol=tol)
        if rt is None:
            assert gt is None
        else:
            torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

    # 1. B=1, k=5 (sub-width SIMD pack & single-robot CUDA)
    B, k = 1, 5
    ws1 = at.make_workspace(model, B, device=device)
    ws_full = at.make_workspace(model, B * k, device=device)
    q_p = _random_q(model, B, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    v_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    a_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    tau_p = torch.randn(B, nv, dtype=dtype, device=device).repeat_interleave(k, dim=0)
    dq = torch.randn(B * k, nv, dtype=dtype, device=device)
    dv = torch.randn(B * k, nv, dtype=dtype, device=device)
    da = torch.randn(B * k, nv, dtype=dtype, device=device)
    dtau = torch.randn(B * k, nv, dtype=dtype, device=device)

    with torch.no_grad(), forward_ad.dual_level():
        q_d = _make_dual_q(model, q_p, dq)
        v_d = forward_ad.make_dual(v_p, dv)
        a_d = forward_ad.make_dual(a_p, da)
        tau_d = forward_ad.make_dual(tau_p, dtau)

        with at.tangent_group(k):
            assert_dual_close(
                at.aba(model, q_d, v_d, tau_d, workspace=ws1),
                at.aba(model, q_d, v_d, tau_d, workspace=ws_full, tangent_group=1))
            assert_dual_close(
                at.rnea(model, q_d, v_d, a_d, workspace=ws1),
                at.rnea(model, q_d, v_d, a_d, workspace=ws_full, tangent_group=1))
            for g, r in zip(
                at.center_of_mass(model, q_d, v_d, a_d, workspace=ws1),
                at.center_of_mass(model, q_d, v_d, a_d, workspace=ws_full, tangent_group=1),
            ):
                assert_dual_close(g, r)
            assert_dual_close(
                at.coriolis_matrix(model, q_d, v_d, workspace=ws1),
                at.coriolis_matrix(model, q_d, v_d, workspace=ws_full, tangent_group=1))
            assert_dual_close(
                at.centroidal_map(model, q_d, workspace=ws1),
                at.centroidal_map(model, q_d, workspace=ws_full, tangent_group=1))

            # 2. All-None tangents inside `with at.tangent_group(k):` (must NOT recurse infinitely)
            q_const = _make_dual_q(model, q_p, None)
            assert_dual_close(
                at.aba(model, q_const, v_p, tau_p, workspace=ws1),
                at.aba(model, q_const, v_p, tau_p, workspace=ws_full, tangent_group=1))
            assert_dual_close(
                at.rnea(model, q_const, v_p, a_p, workspace=ws1),
                at.rnea(model, q_const, v_p, a_p, workspace=ws_full, tangent_group=1))
            for g, r in zip(
                at.center_of_mass(model, q_const, v_p, a_p, workspace=ws1),
                at.center_of_mass(model, q_const, v_p, a_p, workspace=ws_full, tangent_group=1),
            ):
                assert_dual_close(g, r)
            assert_dual_close(
                at.frame_jacobian(model, q_const, 0, workspace=ws1),
                at.frame_jacobian(model, q_const, 0, workspace=ws_full, tangent_group=1))
            assert_dual_close(
                at.coriolis_matrix(model, q_const, v_p, workspace=ws1),
                at.coriolis_matrix(model, q_const, v_p, workspace=ws_full, tangent_group=1))
            xi_const = torch.randn(B, 6, dtype=dtype, device=device).repeat_interleave(k, dim=0)
            p_const = at.SE3.exp(xi_const)
            p_ref = at.SE3.exp(xi_const, tangent_group=1)
            torch.testing.assert_close(p_const.value, p_ref.value, atol=tol, rtol=tol)

            # 3. Partial-None tangents (only tau has a tangent)
            assert_dual_close(
                at.aba(model, q_const, v_p, tau_d, workspace=ws1),
                at.aba(model, q_const, v_p, tau_d, workspace=ws_full, tangent_group=1))

            # 4. Zero tangents
            z_zero = torch.zeros_like(dq)
            q_zero = _make_dual_q(model, q_p, z_zero)
            v_zero = forward_ad.make_dual(v_p, z_zero)
            tau_zero = forward_ad.make_dual(tau_p, z_zero)
            out_zero = at.aba(model, q_zero, v_zero, tau_zero, workspace=ws1)
            _, t_zero = forward_ad.unpack_dual(out_zero)
            torch.testing.assert_close(t_zero, torch.zeros_like(t_zero), atol=tol, rtol=tol)

            # 5. Degenerate Gram-Schmidt -> NaN parity on SE3, SO3, SE2
            for Cls, Z in ((at.SE3, 9), (at.SO3, 6), (at.SE2, 4)):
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
    nq, nv = model.nq, model.nv
    rng = np.random.default_rng(2026)

    q = np.zeros((B, nq), dtype=np.float64)
    for b in range(B):
        q[b] = _random_q(model, 1, dtype=torch.float64, device="cpu").numpy()[0]
    v = rng.standard_normal((B, nv))
    a = rng.standard_normal((B, nv))
    tau = rng.standard_normal((B, nv))
    dq = rng.standard_normal((B * k, nv))
    dv = rng.standard_normal((B * k, nv))
    da = rng.standard_normal((B * k, nv))
    dtau = rng.standard_normal((B * k, nv))

    ws_b = articulus.batch.BatchWorkspace(model, B)
    ws_s = articulus.Workspace(model)

    # Dynamics parity: batch(tangent_group=k) vs scalar per-robot per-tangent
    tau_b, dtau_b = articulus.batch.rnea_jvp(ws_b, q, v, a, dq, dv, da, tangent_group=k)
    a_b, da_b = articulus.batch.aba_jvp(ws_b, q, v, tau, dq, dv, dtau, tangent_group=k)
    g_b, dg_b = articulus.batch.generalized_gravity_jvp(ws_b, q, dq, tangent_group=k)
    nle_b, dnle_b = articulus.batch.nonlinear_effects_jvp(ws_b, q, v, dq, dv, tangent_group=k)

    for b in range(B):
        for j in range(k):
            row = b * k + j
            ts, dts = articulus.rnea_jvp(
                model, q[b], v[b], a[b], dq[row], dv[row], da[row], workspace=ws_s)
            as_, das = articulus.aba_jvp(
                model, q[b], v[b], tau[b], dq[row], dv[row], dtau[row], workspace=ws_s)
            gs, dgs = articulus.generalized_gravity_jvp(model, q[b], dq[row], workspace=ws_s)
            ns, dns = articulus.nonlinear_effects_jvp(
                model, q[b], v[b], dq[row], dv[row], workspace=ws_s)
            np.testing.assert_allclose(tau_b[b], ts, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(dtau_b[row], dts, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(a_b[b], as_, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(da_b[row], das, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(g_b[b], gs, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(dg_b[row], dgs, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(nle_b[b], ns, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(dnle_b[row], dns, atol=1e-11, rtol=1e-11)

    # Fused CoM parity (levels 0, 1, 2): batch(tangent_group=k) vs batch(tangent_group=1)
    ws_flat = articulus.batch.BatchWorkspace(model, B * k)
    q_rep = np.repeat(q, k, axis=0)
    v_rep = np.repeat(v, k, axis=0)
    a_rep = np.repeat(a, k, axis=0)
    (com_g, vel_g, acc_g), (dcom_g, dvel_g, dacc_g) = articulus.batch.center_of_mass_jvp(
        ws_b, q, dq, v=v, a=a, dv=dv, da=da, tangent_group=k)
    (com_f, vel_f, acc_f), (dcom_f, dvel_f, dacc_f) = articulus.batch.center_of_mass_jvp(
        ws_flat, q_rep, dq, v=v_rep, a=a_rep, dv=dv, da=da, tangent_group=1)
    np.testing.assert_allclose(np.repeat(com_g, k, axis=0), com_f, atol=1e-12)
    np.testing.assert_allclose(np.repeat(vel_g, k, axis=0), vel_f, atol=1e-12)
    np.testing.assert_allclose(np.repeat(acc_g, k, axis=0), acc_f, atol=1e-12)
    np.testing.assert_allclose(dcom_g, dcom_f, atol=1e-12)
    np.testing.assert_allclose(dvel_g, dvel_f, atol=1e-12)
    np.testing.assert_allclose(dacc_g, dacc_f, atol=1e-12)

    # Manifold `_jvp_group` parity vs single-tangent `articulus.manifold.*`
    xi = 0.4 * rng.standard_normal((B, 6))
    dxi = rng.standard_normal((B * k, 6))
    p_g, dp_g = articulus.manifold._jvp_group(0, 0, xi, None, dxi, None, k)
    p_ref = articulus.manifold.se3_exp(xi)
    dp_ref = articulus.manifold.se3_exp_jvp(np.repeat(xi, k, axis=0), dxi)
    np.testing.assert_allclose(p_g, p_ref, atol=1e-12)
    np.testing.assert_allclose(dp_g, dp_ref, atol=1e-12)
