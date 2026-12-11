"""Tests for analytical parameter differentiation and dense RNEA regressors across
scalar (`articulus`), packed SIMD (`articulus.batch`), and CUDA (`articulus.cuda`) bindings."""
import numpy as np
import pytest

import articulus as arti

cu = arti.cuda
try:
    import torch
    HAS_TORCH = True
    HAS_CUDA_TORCH = cu is not None and cu.is_available() and torch.cuda.is_available()
except ImportError:
    torch = None
    HAS_TORCH = False
    HAS_CUDA_TORCH = False

needs_cuda = pytest.mark.skipif(cu is None or not cu.is_available(), reason="needs CUDA")
needs_cuda_torch = pytest.mark.skipif(not HAS_CUDA_TORCH, reason="needs CUDA + PyTorch")


def _quat_from_rot(R: np.ndarray) -> np.ndarray:
    """Scalar-first unit quaternion [w, x, y, z] from a 3x3 rotation matrix."""
    tr = np.trace(R)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        return np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s,
                         (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s], dtype=np.float64)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                         (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s], dtype=np.float64)
    if R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                         0.25 * s, (R[1, 2] + R[2, 1]) / s], dtype=np.float64)
    s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                     (R[1, 2] + R[2, 1]) / s, 0.25 * s], dtype=np.float64)


def _se3_from_4x4(T: np.ndarray) -> np.ndarray:
    q = _quat_from_rot(T[:3, :3])
    q /= np.linalg.norm(q)
    return np.concatenate([q, T[:3, 3]])


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]], dtype=np.float64)


def _se3_exp(xi: np.ndarray) -> np.ndarray:
    """4x4 SE(3) exponential for angular-first 6D twist [w, v]."""
    w = xi[:3]
    v = xi[3:]
    theta = np.linalg.norm(w)
    W = _skew(w)
    if theta < 1e-12:
        R = np.eye(3) + W + 0.5 * (W @ W)
        V = np.eye(3) + 0.5 * W + (1.0 / 6.0) * (W @ W)
    else:
        A = np.sin(theta) / theta
        B = (1.0 - np.cos(theta)) / (theta * theta)
        C = (1.0 - A) / (theta * theta)
        R = np.eye(3) + A * W + B * (W @ W)
        V = np.eye(3) + B * W + C * (W @ W)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def _build_model(floating: bool = False, mimic: bool = False):
    model = arti.Model()
    rng = np.random.default_rng(123 if not floating else 456)

    def rand_inertia():
        m = float(rng.uniform(0.6, 2.5))
        c = rng.uniform(-0.15, 0.15, size=3)
        A = rng.uniform(-0.2, 0.2, size=(3, 3))
        Ic = A @ A.T + np.diag(rng.uniform(0.05, 0.25, size=3))
        return arti.Inertia(m, c, Ic)

    def rand_pose():
        T = _se3_exp(rng.uniform(-0.4, 0.4, size=6))
        return T

    if floating:
        root = model.add_free_floating_base("base", rand_inertia())
        model = model.with_placement(root, rand_pose())
    else:
        world = model.add_root()
        root = model.add_body(
            "link0", world, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), rand_pose(), rand_inertia())
    b1 = model.add_body(
        "link1", root, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), rand_pose(), rand_inertia())
    b2 = model.add_body(
        "link2", b1, arti.Joint.revolute(np.array([1.0, 0.0, 0.0])), rand_pose(), rand_inertia())
    if mimic:
        b3 = model.add_mimic_body(
            "link3", b2, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), rand_pose(),
            b1, 0.7, -0.05, rand_inertia())
    else:
        b3 = model.add_body(
            "link3", b2, arti.Joint.revolute(np.array([0.0, 1.0, 0.0])), rand_pose(), rand_inertia())
    model.add_frame("tip", b3, rand_pose())
    model.add_frame("mid", b1, rand_pose())

    nv = model.nv
    model = model.with_gravity(np.array([0.2, -0.3, -9.81]))
    model = model.with_armature(rng.uniform(0.05, 0.25, size=nv))
    model = model.with_damping(rng.uniform(0.1, 0.4, size=nv))
    model = model.with_friction(rng.uniform(0.05, 0.2, size=nv), rng.uniform(0.02, 0.1, size=nv))

    contact_spec = [("tip", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)]
    if floating:
        contact_spec.append(("mid", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL))
    contacts = arti.ContactSet(model, contact_spec)
    return model, contacts


def _random_param_tangents(rng, nb, nv, rows=None, use_standard=False, zero_body0=True):
    prefix = () if rows is None else (rows,)
    d = {}
    if use_standard:
        d["inertial_params"] = rng.uniform(-0.5, 0.5, size=prefix + (nb, 10))
    else:
        d["mass"] = rng.uniform(-0.5, 0.5, size=prefix + (nb,))
        d["com"] = rng.uniform(-0.5, 0.5, size=prefix + (nb, 3))
        d["inertia_com"] = rng.uniform(-0.5, 0.5, size=prefix + (nb, 6))
    d["placements"] = rng.uniform(-0.4, 0.4, size=prefix + (nb, 6))
    d["gravity"] = rng.uniform(-0.5, 0.5, size=prefix + (3,))
    d["armature"] = rng.uniform(-0.3, 0.3, size=prefix + (nv,))
    d["damping"] = rng.uniform(-0.3, 0.3, size=prefix + (nv,))
    d["friction"] = rng.uniform(-0.3, 0.3, size=prefix + (nv,))
    if zero_body0:
        for k in ("mass", "com", "inertia_com", "inertial_params", "placements"):
            if k in d:
                d[k][..., 0] if d[k].ndim == len(prefix) + 1 else d[k][..., 0, :].__setitem__(slice(None), 0.0)
        if "mass" in d:
            d["mass"][..., 0] = 0.0
    return d


def _perturb_model(model, pt, eps):
    """Apply small perturbation eps * pt to a scalar Model for finite differences."""
    nb = model.num_bodies
    m2 = model
    for i in range(nb):
        I = model.inertia(i)
        if I.mass <= 0.0:
            continue
        m = I.mass
        c = np.array(I.com, dtype=np.float64)
        Ic = np.array(I.inertia_com, dtype=np.float64)
        if "mass" in pt:
            m = m + eps * float(pt["mass"][i])
        if "com" in pt:
            c = c + eps * pt["com"][i]
        if "inertia_com" in pt:
            dI = pt["inertia_com"][i]
            dM = np.array([[dI[0], dI[1], dI[2]],
                           [dI[1], dI[3], dI[4]],
                           [dI[2], dI[4], dI[5]]], dtype=np.float64)
            Ic = Ic + eps * dM
        m2 = m2.with_inertia(i, arti.Inertia(m, c, Ic))
    if "placements" in pt:
        new_p = []
        for i in range(nb):
            T = np.array(m2.placement(i), dtype=np.float64)
            T = T @ _se3_exp(eps * pt["placements"][i])
            new_p.append(T)
        m2 = m2.with_placements(np.asarray(new_p))
    if "translations" in pt:
        new_p = []
        for i in range(nb):
            T = np.array(m2.placement(i), dtype=np.float64)
            T[:3, 3] += eps * pt["translations"][i]
            new_p.append(T)
        m2 = m2.with_placements(np.asarray(new_p))
    if "gravity" in pt:
        m2 = m2.with_gravity(np.array(m2.gravity) + eps * pt["gravity"])
    if "armature" in pt:
        m2 = m2.with_armature(np.array(m2.armature) + eps * pt["armature"])
    if "damping" in pt:
        m2 = m2.with_damping(np.array(m2.damping) + eps * pt["damping"])
    if "friction" in pt:
        m2 = m2.with_friction(np.array(m2.friction) + eps * pt["friction"],
                              np.array(m2.friction_velocity))
    return m2


@pytest.mark.parametrize("floating,mimic", [(False, False), (True, False), (False, True), (True, True)])
def test_scalar_parameter_jvp_vjp_and_regressors(floating, mimic):
    model, contacts = _build_model(floating=floating, mimic=mimic)
    rng = np.random.default_rng(7)
    nb, nv = model.num_bodies, model.nv
    q = arti.random_configuration(model, seed=11)
    v = rng.uniform(-1.0, 1.0, size=nv)
    a = rng.uniform(-1.0, 1.0, size=nv)
    tau = rng.uniform(-1.0, 1.0, size=nv)
    dq = rng.uniform(-0.5, 0.5, size=nv)
    dv = rng.uniform(-0.5, 0.5, size=nv)
    da = rng.uniform(-0.5, 0.5, size=nv)
    dtau = rng.uniform(-0.5, 0.5, size=nv)
    ext = rng.uniform(-0.4, 0.4, size=(nb, 6))
    dext = rng.uniform(-0.4, 0.4, size=(nb, 6))
    pt = _random_param_tangents(rng, nb, nv, use_standard=False)
    grad_keys = list(pt.keys())

    # 1. Dense regressors vs rnea_jvp columns
    reg = arti.joint_torque_regressor(
        model, q, v, a, placements=True, gravity=True, joint_dynamics=True, external_forces=ext)
    Y_only = arti.joint_torque_regressor(model, q, v, a, external_forces=ext)
    np.testing.assert_allclose(reg["inertial_params"], Y_only, atol=1e-13)

    Jg = arti.rnea_gravity_jacobian(model, q)
    np.testing.assert_allclose(Jg, reg["gravity"], atol=1e-13)

    d_arm, d_damp, d_fric = arti.rnea_joint_dynamics_jacobian(model, v, a)
    np.testing.assert_allclose(d_arm, reg["armature"], atol=1e-13)
    np.testing.assert_allclose(d_damp, reg["damping"], atol=1e-13)
    np.testing.assert_allclose(d_fric, reg["friction"], atol=1e-13)

    # Check regressor * pi + joint_dynamics matches rnea_jvp for parameter-only tangents
    pt_std = _random_param_tangents(rng, nb, nv, use_standard=True)
    _, dtau_param = arti.rnea_jvp(
        model, q, v, a, np.zeros(nv), np.zeros(nv), np.zeros(nv),
        external_forces=ext, param_tangents=pt_std)
    dtau_reg = (
        reg["inertial_params"] @ pt_std["inertial_params"].reshape(-1)
        + reg["placements"] @ pt_std["placements"].reshape(-1)
        + reg["gravity"] @ pt_std["gravity"]
        + reg["armature"] * pt_std["armature"]
        + reg["damping"] * pt_std["damping"]
        + reg["friction"] * pt_std["friction"]
    )
    np.testing.assert_allclose(dtau_param, dtau_reg, atol=1e-12, rtol=1e-12)

    # 2. Finite difference + JVP/VJP adjoint pairing for RNEA, ABA, constrained_aba,
    #    impulse_dynamics, step, constrained_step
    eps = 1e-6
    q_p = arti.integrate(model, q, dq, eps)
    q_m = arti.integrate(model, q, dq, -eps)
    m_p = _perturb_model(model, pt, eps)
    m_m = _perturb_model(model, pt, -eps)

    # RNEA
    tau_out, dtau_out = arti.rnea_jvp(
        model, q, v, a, dq, dv, da,
        external_forces=ext, external_force_tangents=dext, param_tangents=pt)
    fd_tau = (arti.rnea(m_p, q_p, v + eps * dv, a + eps * da, external_forces=ext + eps * dext)
              - arti.rnea(m_m, q_m, v - eps * dv, a - eps * da, external_forces=ext - eps * dext)) / (2 * eps)
    np.testing.assert_allclose(dtau_out, fd_tau, atol=1e-6, rtol=1e-5)

    w = rng.uniform(-1.0, 1.0, size=nv)
    tau_v, qb, vb, ab, pg = arti.rnea_vjp(
        model, q, v, a, w, external_forces=ext, param_grads=grad_keys)
    np.testing.assert_allclose(tau_v, tau_out, atol=1e-13)
    # Without external_force_tangents for clean adjoint check
    _, dtau_no_ext = arti.rnea_jvp(
        model, q, v, a, dq, dv, da, external_forces=ext, param_tangents=pt)
    lhs = float(np.dot(w, dtau_no_ext))
    rhs = (float(np.dot(qb, dq) + np.dot(vb, dv) + np.dot(ab, da))
           + sum(float(np.sum(pg[k] * pt[k])) for k in grad_keys))
    np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

    # ABA
    a_out, da_out = arti.aba_jvp(
        model, q, v, tau, dq, dv, dtau,
        external_forces=ext, param_tangents=pt)
    fd_a = (arti.aba(m_p, q_p, v + eps * dv, tau + eps * dtau, external_forces=ext)
            - arti.aba(m_m, q_m, v - eps * dv, tau - eps * dtau, external_forces=ext)) / (2 * eps)
    np.testing.assert_allclose(da_out, fd_a, atol=1e-6, rtol=1e-5)

    a_v, tb, qb, vb, pg = arti.aba_vjp(
        model, q, v, tau, w, external_forces=ext, param_grads=grad_keys)
    np.testing.assert_allclose(a_v, a_out, atol=1e-12)
    lhs = float(np.dot(w, da_out))
    rhs = (float(np.dot(qb, dq) + np.dot(vb, dv) + np.dot(tb, dtau))
           + sum(float(np.sum(pg[k] * pt[k])) for k in grad_keys))
    np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

    # Constrained ABA (Direct + Recursive)
    m_c = contacts.force_dimension
    w_lam = rng.uniform(-1.0, 1.0, size=m_c)
    for solver in (arti.ConstraintSolver.DIRECT, arti.ConstraintSolver.RECURSIVE):
        s = arti.ConstraintSettings(solver=solver)
        ac, lam, dac, dlam, _ = arti.constrained_aba_jvp(
            model, contacts, q, v, tau, dq, dv, dtau, settings=s, param_tangents=pt)
        ac_v, lam_v, qb, vb, tb, _, pg = arti.constrained_aba_vjp(
            model, contacts, q, v, tau, w, lambda_bar=w_lam, settings=s, param_grads=grad_keys)
        np.testing.assert_allclose(ac_v, ac, atol=1e-10)
        np.testing.assert_allclose(lam_v, lam, atol=1e-10)
        lhs = float(np.dot(w, dac) + np.dot(w_lam, dlam))
        rhs = (float(np.dot(qb, dq) + np.dot(vb, dv) + np.dot(tb, dtau))
               + sum(float(np.sum(pg[k] * pt[k])) for k in grad_keys))
        np.testing.assert_allclose(lhs, rhs, atol=1e-9, rtol=1e-9)

    # Impulse dynamics (gravity/damping/friction don't enter impulses, inertias/placements/armature do)
    vp, imp, dvp, dimp, _ = arti.impulse_dynamics_jvp(
        model, contacts, q, v, dq, dv, restitution=0.3, param_tangents=pt)
    vp_v, imp_v, qb, vb, _, pg = arti.impulse_dynamics_vjp(
        model, contacts, q, v, w, impulse_bar=w_lam, restitution=0.3, param_grads=grad_keys)
    np.testing.assert_allclose(vp_v, vp, atol=1e-10)
    lhs = float(np.dot(w, dvp) + np.dot(w_lam, dimp))
    rhs = (float(np.dot(qb, dq) + np.dot(vb, dv))
           + sum(float(np.sum(pg[k] * pt[k])) for k in grad_keys))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9, rtol=1e-9)

    # Step & Constrained Step
    dt = 0.015
    wq = rng.uniform(-1.0, 1.0, size=nv)
    wv = rng.uniform(-1.0, 1.0, size=nv)
    qn, vn, dqn, dvn = arti.step_jvp(model, q, v, tau, dq, dv, dtau, dt, param_tangents=pt)
    qb, vb, tb, pg = arti.step_vjp(
        model, q, v, tau, dt, vn, q_next_bar=wq, v_next_bar=wv, param_grads=grad_keys)
    lhs = float(np.dot(wq, dqn) + np.dot(wv, dvn))
    rhs = (float(np.dot(qb, dq) + np.dot(vb, dv) + np.dot(tb, dtau))
           + sum(float(np.sum(pg[k] * pt[k])) for k in grad_keys))
    np.testing.assert_allclose(lhs, rhs, atol=1e-10, rtol=1e-10)

    qnc, vnc, lamc, dqnc, dvnc, dlamc, _ = arti.constrained_step_jvp(
        model, contacts, q, v, tau, dq, dv, dtau, dt, param_tangents=pt)
    qb, vb, tb, lamc_v, _, pg = arti.constrained_step_vjp(
        model, contacts, q, v, tau, dt, vnc,
        q_next_bar=wq, v_next_bar=wv, lambda_bar=w_lam, param_grads=grad_keys)
    np.testing.assert_allclose(lamc_v, lamc, atol=1e-10)
    lhs = float(np.dot(wq, dqnc) + np.dot(wv, dvnc) + np.dot(w_lam, dlamc))
    rhs = (float(np.dot(qb, dq) + np.dot(vb, dv) + np.dot(tb, dtau))
           + sum(float(np.sum(pg[k] * pt[k])) for k in grad_keys))
    np.testing.assert_allclose(lhs, rhs, atol=1e-9, rtol=1e-9)

    # Multi-tangent scalar parity (K = 3)
    K = 3
    dq_g = rng.uniform(-0.5, 0.5, size=(K, nv))
    dv_g = rng.uniform(-0.5, 0.5, size=(K, nv))
    dtau_g = rng.uniform(-0.5, 0.5, size=(K, nv))
    pt_g = _random_param_tangents(rng, nb, nv, rows=K, use_standard=False)
    _, _, _, dqn_g, dvn_g, dlam_g, _ = arti.constrained_step_jvp(
        model, contacts, q, v, tau, dq_g, dv_g, dtau_g, dt, param_tangents=pt_g)
    for k in range(K):
        pt_k = {key: val[k] for key, val in pt_g.items()}
        _, _, _, dqn_k, dvn_k, dlam_k, _ = arti.constrained_step_jvp(
            model, contacts, q, v, tau, dq_g[k], dv_g[k], dtau_g[k], dt, param_tangents=pt_k)
        np.testing.assert_allclose(dqn_g[k], dqn_k, atol=1e-12)
        np.testing.assert_allclose(dvn_g[k], dvn_k, atol=1e-12)
        np.testing.assert_allclose(dlam_g[k], dlam_k, atol=1e-12)


@pytest.mark.parametrize("floating,mimic", [(False, False), (True, True)])
def test_simd_and_cuda_parity_with_scalar(floating, mimic):
    model, contacts = _build_model(floating=floating, mimic=mimic)
    rng = np.random.default_rng(42)
    B = 5
    K = 3
    nb, nv = model.num_bodies, model.nv
    m_c = contacts.force_dimension

    # Build B distinct robot models with per-robot placements, inertias, gravity, joint dynamics
    models = []
    masses = np.zeros((B, nb))
    coms = np.zeros((B, nb, 3))
    ics = np.zeros((B, nb, 3, 3))
    poses7 = np.zeros((B, nb, 7))
    gravs = np.zeros((B, 3))
    arms = np.zeros((B, nv))
    damps = np.zeros((B, nv))
    frics = np.zeros((B, nv))
    fvels = np.zeros((B, nv))
    for b in range(B):
        pt_b = _random_param_tangents(rng, nb, nv, use_standard=False)
        mb = _perturb_model(model, pt_b, 0.05)
        models.append(mb)
        for i in range(nb):
            I = mb.inertia(i)
            masses[b, i] = I.mass
            coms[b, i] = I.com
            ics[b, i] = I.inertia_com
            poses7[b, i] = _se3_from_4x4(np.array(mb.placement(i)))
        gravs[b] = mb.gravity
        arms[b] = mb.armature
        damps[b] = mb.damping
        frics[b] = mb.friction
        fvels[b] = mb.friction_velocity

    q = np.stack([arti.random_configuration(model, seed=100 + b) for b in range(B)])
    v = rng.uniform(-1.0, 1.0, size=(B, nv))
    a = rng.uniform(-1.0, 1.0, size=(B, nv))
    tau = rng.uniform(-1.0, 1.0, size=(B, nv))
    dq = rng.uniform(-0.5, 0.5, size=(B, nv))
    dv = rng.uniform(-0.5, 0.5, size=(B, nv))
    da = rng.uniform(-0.5, 0.5, size=(B, nv))
    dtau = rng.uniform(-0.5, 0.5, size=(B, nv))
    w = rng.uniform(-1.0, 1.0, size=(B, nv))
    wq = rng.uniform(-1.0, 1.0, size=(B, nv))
    wv = rng.uniform(-1.0, 1.0, size=(B, nv))
    w_lam = rng.uniform(-1.0, 1.0, size=(B, m_c))
    pt = _random_param_tangents(rng, nb, nv, rows=B, use_standard=False)
    grad_keys = list(pt.keys())

    # SIMD workspace with per-robot overrides
    ws = arti.batch.BatchWorkspace(model, B)
    ws.upload_inertias(masses, coms, ics)
    ws.upload_placements(poses7)
    ws.upload_gravity(gravs)
    ws.upload_armature(arms)
    ws.upload_damping(damps)
    ws.upload_friction(frics, fvels)

    # 1. SIMD regressors vs scalar
    reg_s = arti.batch.joint_torque_regressor(
        ws, q, v, a, placements=True, gravity=True, joint_dynamics=True)
    Jg_s = arti.batch.rnea_gravity_jacobian(ws, q)
    jd_s = arti.batch.rnea_joint_dynamics_jacobian(ws, v, a)
    for b in range(B):
        reg_ref = arti.joint_torque_regressor(
            models[b], q[b], v[b], a[b], placements=True, gravity=True, joint_dynamics=True)
        for key in reg_ref:
            np.testing.assert_allclose(reg_s[key][b], reg_ref[key], atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(Jg_s[b], reg_ref["gravity"], atol=1e-11)
        np.testing.assert_allclose(jd_s[0][b], reg_ref["armature"], atol=1e-12)
        np.testing.assert_allclose(jd_s[1][b], reg_ref["damping"], atol=1e-12)
        np.testing.assert_allclose(jd_s[2][b], reg_ref["friction"], atol=1e-12)

    # 2. SIMD JVP & VJP vs scalar across all 6 operators
    dt = 0.01
    _, dtau_s = arti.batch.rnea_jvp(ws, q, v, a, dq, dv, da, param_tangents=pt)
    _, qb_r, vb_r, ab_r, pg_r = arti.batch.rnea_vjp(ws, q, v, a, w, param_grads=grad_keys)
    _, da_s = arti.batch.aba_jvp(ws, q, v, tau, dq, dv, dtau, param_tangents=pt)
    _, tb_a, qb_a, vb_a, pg_a = arti.batch.aba_vjp(ws, q, v, tau, w, param_grads=grad_keys)
    _, _, dac_s, dlam_s, _ = arti.batch.constrained_aba_jvp(
        ws, contacts, q, v, tau, dq, dv, dtau, param_tangents=pt)
    _, _, qb_c, vb_c, tb_c, _, pg_c = arti.batch.constrained_aba_vjp(
        ws, contacts, q, v, tau, w, lambda_bar=w_lam, param_grads=grad_keys)
    _, _, dvp_s, dimp_s, _ = arti.batch.impulse_dynamics_jvp(
        ws, contacts, q, v, dq, dv, restitution=0.2, param_tangents=pt)
    _, _, qb_i, vb_i, _, pg_i = arti.batch.impulse_dynamics_vjp(
        ws, contacts, q, v, w, impulse_bar=w_lam, restitution=0.2, param_grads=grad_keys)
    _, vn_s, dqn_s, dvn_s = arti.batch.step_jvp(ws, q, v, tau, dq, dv, dtau, dt, param_tangents=pt)
    qb_st, vb_st, tb_st, pg_st = arti.batch.step_vjp(
        ws, q, v, tau, dt, vn_s, q_next_bar=wq, v_next_bar=wv, param_grads=grad_keys)
    _, vnc_s, _, dqnc_s, dvnc_s, dlamc_s, _ = arti.batch.constrained_step_jvp(
        ws, contacts, q, v, tau, dq, dv, dtau, dt, param_tangents=pt)
    _, qb_cs, vb_cs, tb_cs, _, pg_cs = arti.batch.constrained_step_vjp(
        ws, contacts, q, v, tau, dt, vnc_s,
        q_next_bar=wq, v_next_bar=wv, lambda_bar=w_lam, param_grads=grad_keys)

    for b in range(B):
        pt_b = {k: val[b] for k, val in pt.items()}
        _, dtau_ref = arti.rnea_jvp(models[b], q[b], v[b], a[b], dq[b], dv[b], da[b], param_tangents=pt_b)
        np.testing.assert_allclose(dtau_s[b], dtau_ref, atol=1e-11)
        _, _, _, _, pg_ref = arti.rnea_vjp(models[b], q[b], v[b], a[b], w[b], param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_r[k][b], pg_ref[k], atol=1e-11)
        _, da_ref = arti.aba_jvp(models[b], q[b], v[b], tau[b], dq[b], dv[b], dtau[b], param_tangents=pt_b)
        np.testing.assert_allclose(da_s[b], da_ref, atol=1e-10)
        _, _, _, _, pg_ref = arti.aba_vjp(models[b], q[b], v[b], tau[b], w[b], param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_a[k][b], pg_ref[k], atol=1e-10)
        _, _, dac_ref, dlam_ref, _ = arti.constrained_aba_jvp(
            models[b], contacts, q[b], v[b], tau[b], dq[b], dv[b], dtau[b], param_tangents=pt_b)
        np.testing.assert_allclose(dac_s[b], dac_ref, atol=1e-9)
        np.testing.assert_allclose(dlam_s[b], dlam_ref, atol=1e-9)
        _, _, _, _, _, _, pg_ref = arti.constrained_aba_vjp(
            models[b], contacts, q[b], v[b], tau[b], w[b], lambda_bar=w_lam[b], param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_c[k][b], pg_ref[k], atol=1e-9)
        _, _, dvp_ref, dimp_ref, _ = arti.impulse_dynamics_jvp(
            models[b], contacts, q[b], v[b], dq[b], dv[b], restitution=0.2, param_tangents=pt_b)
        np.testing.assert_allclose(dvp_s[b], dvp_ref, atol=1e-9)
        np.testing.assert_allclose(dimp_s[b], dimp_ref, atol=1e-9)
        _, _, _, _, _, pg_ref = arti.impulse_dynamics_vjp(
            models[b], contacts, q[b], v[b], w[b], impulse_bar=w_lam[b], restitution=0.2, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_i[k][b], pg_ref[k], atol=1e-9)
        _, _, dqn_ref, dvn_ref = arti.step_jvp(
            models[b], q[b], v[b], tau[b], dq[b], dv[b], dtau[b], dt, param_tangents=pt_b)
        np.testing.assert_allclose(dqn_s[b], dqn_ref, atol=1e-10)
        np.testing.assert_allclose(dvn_s[b], dvn_ref, atol=1e-10)
        _, _, _, pg_ref = arti.step_vjp(
            models[b], q[b], v[b], tau[b], dt, vn_s[b], q_next_bar=wq[b], v_next_bar=wv[b], param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_st[k][b], pg_ref[k], atol=1e-10)
        _, _, _, dqnc_ref, dvnc_ref, dlamc_ref, _ = arti.constrained_step_jvp(
            models[b], contacts, q[b], v[b], tau[b], dq[b], dv[b], dtau[b], dt, param_tangents=pt_b)
        np.testing.assert_allclose(dqnc_s[b], dqnc_ref, atol=1e-9)
        np.testing.assert_allclose(dvnc_s[b], dvnc_ref, atol=1e-9)
        np.testing.assert_allclose(dlamc_s[b], dlamc_ref, atol=1e-9)
        _, _, _, _, _, pg_ref = arti.constrained_step_vjp(
            models[b], contacts, q[b], v[b], tau[b], dt, vnc_s[b],
            q_next_bar=wq[b], v_next_bar=wv[b], lambda_bar=w_lam[b], param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_cs[k][b], pg_ref[k], atol=1e-9)

    # 3. CUDA host NumPy + zero-copy CUDA tensor parity (if CUDA is available)
    if cu is not None and cu.is_available():
        dm = cu.DeviceModel(model)
        batch = cu.Batch(dm, model, B)
        batch.upload_inertias(masses, coms, ics)
        batch.upload_placements(poses7)
        batch.upload_gravity(gravs)
        batch.upload_armature(arms)
        batch.upload_damping(damps)
        batch.upload_friction(frics, fvels)
        batch.upload_contacts(contacts)
        batch.upload(q=q, v=v, a=a, tau=tau)
        batch.upload_tangents(dq=dq, dv=dv, da=da, dtau=dtau)
        batch.upload_cotangents(tau_bar=w, a_bar=w)

        # Host NumPy CUDA regressors
        reg_cu = cu.joint_torque_regressor(
            batch, placements=True, gravity=True, joint_dynamics=True)
        for key in reg_s:
            np.testing.assert_allclose(reg_cu[key], reg_s[key], atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(cu.rnea_gravity_jacobian(batch), Jg_s, atol=1e-11)
        jd_cu = cu.rnea_joint_dynamics_jacobian(batch)
        for idx in range(3):
            np.testing.assert_allclose(jd_cu[idx], jd_s[idx], atol=1e-12)

        # Host NumPy CUDA JVP & VJP (note: rnea overwrites batch.tau; aba overwrites batch.a)
        _, dtau_cu = cu.rnea_jvp(batch, param_tangents=pt)
        np.testing.assert_allclose(dtau_cu, dtau_s, atol=1e-11)
        _, _, _, _, pg_r_cu = cu.rnea_vjp(batch, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_r_cu[k], pg_r[k], atol=1e-11)

        batch.upload(tau=tau)
        _, da_cu = cu.aba_jvp(batch, param_tangents=pt)
        np.testing.assert_allclose(da_cu, da_s, atol=1e-10)
        _, _, _, _, pg_a_cu = cu.aba_vjp(batch, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_a_cu[k], pg_a[k], atol=1e-10)

        _, _, dac_cu, dlam_cu = cu.constrained_aba_jvp(batch, param_tangents=pt)
        np.testing.assert_allclose(dac_cu, dac_s, atol=1e-9)
        np.testing.assert_allclose(dlam_cu, dlam_s, atol=1e-9)
        _, _, _, _, _, pg_c_cu = cu.constrained_aba_vjp(
            batch, w, lambda_bar=w_lam, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_c_cu[k], pg_c[k], atol=1e-9)

        _, _, dvp_cu, dimp_cu = cu.impulse_dynamics_jvp(
            batch, restitution=0.2, param_tangents=pt)
        np.testing.assert_allclose(dvp_cu, dvp_s, atol=1e-9)
        np.testing.assert_allclose(dimp_cu, dimp_s, atol=1e-9)
        _, _, _, _, pg_i_cu = cu.impulse_dynamics_vjp(
            batch, w, impulse_bar=w_lam, restitution=0.2, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_i_cu[k], pg_i[k], atol=1e-9)

        _, _, dqn_cu, dvn_cu = cu.step_jvp(batch, dt, param_tangents=pt)
        np.testing.assert_allclose(dqn_cu, dqn_s, atol=1e-10)
        np.testing.assert_allclose(dvn_cu, dvn_s, atol=1e-10)
        _, _, _, pg_st_cu = cu.step_vjp(
            batch, dt, vn_s, q_next_bar=wq, v_next_bar=wv, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_st_cu[k], pg_st[k], atol=1e-10)

        _, _, _, dqnc_cu, dvnc_cu, dlamc_cu = cu.constrained_step_jvp(
            batch, dt, param_tangents=pt)
        np.testing.assert_allclose(dqnc_cu, dqnc_s, atol=1e-9)
        np.testing.assert_allclose(dvnc_cu, dvnc_s, atol=1e-9)
        np.testing.assert_allclose(dlamc_cu, dlamc_s, atol=1e-9)
        _, _, _, _, pg_cs_cu = cu.constrained_step_vjp(
            batch, dt, vnc_s, q_next_bar=wq, v_next_bar=wv, lambda_bar=w_lam, param_grads=grad_keys)
        for k in grad_keys:
            np.testing.assert_allclose(pg_cs_cu[k], pg_cs[k], atol=1e-9)

        # Zero-copy CUDA tensor API (if torch is available)
        if HAS_CUDA_TORCH:
            batch.upload(q=q, v=v, a=a, tau=tau)
            pt_t = {k: torch.tensor(val, dtype=torch.float64, device="cuda") for k, val in pt.items()}
            reg_t = cu.joint_torque_regressor_cuda(
                batch, placements=True, gravity=True, joint_dynamics=True)
            for key in reg_s:
                np.testing.assert_allclose(reg_t[key].cpu().numpy(), reg_s[key], atol=1e-11)
            np.testing.assert_allclose(
                cu.rnea_gravity_jacobian_cuda(batch).cpu().numpy(), Jg_s, atol=1e-11)
            dtau_t = cu.rnea_jvp_cuda(batch, param_tangents=pt_t)
            np.testing.assert_allclose(dtau_t.cpu().numpy(), dtau_s, atol=1e-11)
            _, _, _, _, pg_t = cu.rnea_vjp_cuda(batch, param_grads=grad_keys)
            for k in grad_keys:
                np.testing.assert_allclose(pg_t[k].cpu().numpy(), pg_r[k], atol=1e-11)

            # Multi-tangent group CUDA vs SIMD
            dq_g = rng.uniform(-0.5, 0.5, size=(B * K, nv))
            dv_g = rng.uniform(-0.5, 0.5, size=(B * K, nv))
            da_g = rng.uniform(-0.5, 0.5, size=(B * K, nv))
            dtau_g = rng.uniform(-0.5, 0.5, size=(B * K, nv))
            pt_g = _random_param_tangents(rng, nb, nv, rows=B * K, use_standard=False)
            _, dtau_g_s = arti.batch.rnea_jvp(
                ws, q, v, a, dq_g, dv_g, da_g, tangent_group=K, param_tangents=pt_g)
            _, da_g_s = arti.batch.aba_jvp(
                ws, q, v, tau, dq_g, dv_g, dtau_g, tangent_group=K, param_tangents=pt_g)
            pt_g_t = {k: torch.tensor(val, dtype=torch.float64, device="cuda")
                      for k, val in pt_g.items()}
            dq_gt = torch.tensor(dq_g, dtype=torch.float64, device="cuda")
            dv_gt = torch.tensor(dv_g, dtype=torch.float64, device="cuda")
            da_gt = torch.tensor(da_g, dtype=torch.float64, device="cuda")
            dtau_gt = torch.tensor(dtau_g, dtype=torch.float64, device="cuda")
            dtau_out_t = torch.empty((B * K, nv), dtype=torch.float64, device="cuda")
            da_out_t = torch.empty((B * K, nv), dtype=torch.float64, device="cuda")
            batch.upload(q=q, v=v, a=a, tau=tau)
            cu.rnea_jvp_group_cuda(batch, K, dq_gt, dv_gt, da_gt, dtau_out_t, param_tangents=pt_g_t)
            batch.upload(tau=tau)
            cu.aba_jvp_group_cuda(batch, K, dq_gt, dv_gt, dtau_gt, da_out_t, param_tangents=pt_g_t)
            np.testing.assert_allclose(dtau_out_t.cpu().numpy(), dtau_g_s, atol=1e-11)
            np.testing.assert_allclose(da_out_t.cpu().numpy(), da_g_s, atol=1e-10)
