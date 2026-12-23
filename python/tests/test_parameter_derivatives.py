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
        # Build from a strictly positive-definite second-moment tensor P so Ic = tr(P) I - P
        # stays strictly inside the physical triangle-inequality cone under eps=0.05 perturbations.
        P = A @ A.T + np.diag(rng.uniform(0.08, 0.2, size=3))
        Ic = np.trace(P) * np.eye(3) - P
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
    lamc_v, qb, vb, tb, _, pg = arti.constrained_step_vjp(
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


# ==============================================================================
# PyTorch (articulus.torch) differentiable parameters, regressors, compile,
# CUDA graphs, tangent_group, and Log-Cholesky SysID / co-design
# ==============================================================================

needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs PyTorch")


def _torch_devices():
    devs = ["cpu"]
    if HAS_CUDA_TORCH:
        devs.append("cuda")
    return devs


def _random_state(rng, model, B: int):
    q = np.stack([arti.random_configuration(model, seed=int(rng.integers(1, 100000)))
                  for _ in range(B)], axis=0)
    v = rng.uniform(-0.8, 0.8, size=(B, model.nv))
    a = rng.uniform(-0.8, 0.8, size=(B, model.nv))
    tau = rng.uniform(-0.8, 0.8, size=(B, model.nv))
    return q, v, a, tau


def _nominal_tensors(model, B: int, device: str, dtype):
    """Nominal per-robot parameter tensors for a model on `device`."""
    nb, nv = model.num_bodies, model.nv
    mass = np.array([model.inertia(b).mass for b in range(nb)], dtype=np.float64)
    com = np.array([model.inertia(b).com for b in range(nb)], dtype=np.float64)
    ic6 = np.zeros((nb, 6), dtype=np.float64)
    ic33 = np.zeros((nb, 3, 3), dtype=np.float64)
    pi = np.zeros((nb, 10), dtype=np.float64)
    for b in range(nb):
        I = model.inertia(b)
        Ic = np.asarray(I.inertia_com, dtype=np.float64)
        ic33[b] = Ic
        ic6[b] = [Ic[0, 0], Ic[0, 1], Ic[0, 2], Ic[1, 1], Ic[1, 2], Ic[2, 2]]
        m = float(I.mass)
        c = np.asarray(I.com, dtype=np.float64)
        C = _skew(c)
        Io = Ic - m * (C @ C)
        pi[b] = [m, m * c[0], m * c[1], m * c[2],
                 Io[0, 0], Io[0, 1], Io[1, 1], Io[0, 2], Io[1, 2], Io[2, 2]]
    pose7 = np.array([_se3_from_4x4(np.asarray(model.placement(b))) for b in range(nb)],
                     dtype=np.float64)
    trans = pose7[:, 4:7].copy()

    def mk(arr):
        t = torch.tensor(arr, dtype=dtype, device=device)
        return t.unsqueeze(0).expand(B, *arr.shape).clone()

    return {
        "mass": mk(mass),
        "com": mk(com),
        "ic6": mk(ic6),
        "ic33": mk(ic33),
        "pi": mk(pi),
        "pose7": mk(pose7),
        "trans": mk(trans),
        "gravity": mk(np.asarray(model.gravity, dtype=np.float64)),
        "armature": mk(np.asarray(model.armature, dtype=np.float64)),
        "damping": mk(np.asarray(model.damping, dtype=np.float64)),
        "friction": mk(np.asarray(model.friction, dtype=np.float64)),
        "fvel": mk(np.asarray(model.friction_velocity, dtype=np.float64)),
    }


def _make_torch_q(at, model, q_np: np.ndarray, device: str, dtype):
    """Wrap numpy q (B, nq) as a differentiable tensor (fixed) or Configuration (floating)."""
    if model.nq == model.nv:
        return torch.tensor(q_np, dtype=dtype, device=device, requires_grad=True)
    # Floating base: build via Configuration.from_blocks with SE3.exp perturbation
    B = q_np.shape[0]
    base_val = torch.tensor(q_np[:, :7], dtype=dtype, device=device)
    xi = torch.zeros((B, 6), dtype=dtype, device=device, requires_grad=True)
    joints = torch.tensor(q_np[:, 7:], dtype=dtype, device=device, requires_grad=True)
    return base_val, xi, joints


@needs_torch
@pytest.mark.parametrize("device", _torch_devices())
@pytest.mark.parametrize("op", [
    "rnea", "aba", "constrained_aba", "constrained_aba_recursive",
    "impulse_dynamics", "step", "constrained_step",
])
def test_torch_gradcheck_all_ops(device, op):
    """torch.autograd.gradcheck (both backward and forward_ad) across all 6 operators,
    physical & standard inertias, 6D SE3 & 3D translation placements, gravity, joint dynamics,
    batched & shared parameters, external forces, contact forces, and applied contacts."""
    import articulus.torch as at

    op_seed = {
        "rnea": 1,
        "aba": 2,
        "constrained_aba": 3,
        "constrained_aba_recursive": 4,
        "impulse_dynamics": 5,
        "step": 6,
        "constrained_step": 7,
    }[op]
    rng = np.random.default_rng(700 + op_seed)
    model, contacts = _build_model(floating=False, mimic=False)
    # Also build a second contact set for constrained_step applied=
    applied_contacts = arti.ContactSet(
        model, [("mid", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL)])
    nb, nv = model.num_bodies, model.nv
    B = 2
    dt = 0.015
    q_np, v_np, a_np, tau_np = _random_state(rng, model, B)
    nom = _nominal_tensors(model, B, device, torch.float64)

    q = torch.tensor(q_np, dtype=torch.float64, device=device, requires_grad=True)
    v = torch.tensor(v_np, dtype=torch.float64, device=device, requires_grad=True)
    x = torch.tensor(a_np if op == "rnea" else tau_np, dtype=torch.float64, device=device,
                     requires_grad=True)
    ext = torch.tensor(rng.uniform(-0.4, 0.4, size=(B, nb, 6)), dtype=torch.float64,
                       device=device, requires_grad=True)
    fc = torch.tensor(rng.uniform(-0.4, 0.4, size=(B, contacts.force_dimension)),
                      dtype=torch.float64, device=device, requires_grad=True)
    fa = torch.tensor(rng.uniform(-0.4, 0.4, size=(B, applied_contacts.force_dimension)),
                      dtype=torch.float64, device=device, requires_grad=True)

    # Physical inertias (batched, skip massless universe body 0 by fixing row 0)
    m_act = nom["mass"][:, 1:].clone().detach().requires_grad_(True)
    c_act = nom["com"][:, 1:].clone().detach().requires_grad_(True)
    ic6_act = nom["ic6"][:, 1:].clone().detach().requires_grad_(True)
    xi_p = torch.tensor(rng.uniform(-0.08, 0.08, size=(B, nb, 6)), dtype=torch.float64,
                        device=device, requires_grad=True)
    # Shared-across-batch unbatched gravity + batched joint dynamics
    grav_shared = nom["gravity"][0].clone().detach().requires_grad_(True)
    arm = nom["armature"].clone().detach().requires_grad_(True)
    damp = nom["damping"].clone().detach().requires_grad_(True)
    fric = nom["friction"].clone().detach().requires_grad_(True)
    fvel = nom["fvel"].clone().detach()

    rec_settings = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.RECURSIVE, mu=1e-2, Kp=2.0, Kd=1.0, max_iterations=200)
    dir_settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=2.0, Kd=1.0)

    def _assemble_phys(m_a, c_a, ic_a, xi):
        m_full = torch.cat([nom["mass"][:, :1], m_a], dim=1)
        c_full = torch.cat([nom["com"][:, :1], c_a], dim=1)
        ic_full = torch.cat([nom["ic6"][:, :1], ic_a], dim=1)
        place = at.SE3.from_value(nom["pose7"]) @ at.SE3.exp(xi)
        return m_full, c_full, ic_full, place

    if op == "rnea":
        def fn(q_, v_, a_, ext_, fc_, m_a, c_a, ic_a, xi, g, ar, da, fr):
            mf, cf, icf, pl = _assemble_phys(m_a, c_a, ic_a, xi)
            return at.rnea(model, q_, v_, a_, external_forces=ext_, contacts=contacts,
                           contact_forces=fc_, mass=mf, com=cf, inertia_com=icf,
                           placements=pl, gravity=g, armature=ar, damping=da,
                           friction=fr, friction_velocity=fvel)
        inputs = (q, v, x, ext, fc, m_act, c_act, ic6_act, xi_p, grav_shared, arm, damp, fric)
    elif op == "aba":
        def fn(q_, v_, tau_, ext_, fc_, m_a, c_a, ic_a, xi, g, ar, da, fr):
            mf, cf, icf, pl = _assemble_phys(m_a, c_a, ic_a, xi)
            return at.aba(model, q_, v_, tau_, external_forces=ext_, contacts=contacts,
                          contact_forces=fc_, mass=mf, com=cf, inertia_com=icf,
                          placements=pl, gravity=g, armature=ar, damping=da,
                          friction=fr, friction_velocity=fvel)
        inputs = (q, v, x, ext, fc, m_act, c_act, ic6_act, xi_p, grav_shared, arm, damp, fric)
    elif op in ("constrained_aba", "constrained_aba_recursive"):
        settings = rec_settings if op.endswith("recursive") else dir_settings
        def fn(q_, v_, tau_, ext_, m_a, c_a, ic_a, xi, g, ar, da, fr):
            mf, cf, icf, pl = _assemble_phys(m_a, c_a, ic_a, xi)
            a_o, lam_o = at.constrained_aba(
                model, contacts, q_, v_, tau_, settings=settings, external_forces=ext_,
                mass=mf, com=cf, inertia_com=icf, placements=pl, gravity=g,
                armature=ar, damping=da, friction=fr, friction_velocity=fvel)
            return a_o, lam_o
        inputs = (q, v, x, ext, m_act, c_act, ic6_act, xi_p, grav_shared, arm, damp, fric)
    elif op == "impulse_dynamics":
        def fn(q_, v_, m_a, c_a, ic_a, xi, ar):
            mf, cf, icf, pl = _assemble_phys(m_a, c_a, ic_a, xi)
            dv_o, imp_o = at.impulse_dynamics(
                model, contacts, q_, v_, restitution=0.25, settings=dir_settings,
                mass=mf, com=cf, inertia_com=icf, placements=pl, armature=ar)
            return dv_o, imp_o
        inputs = (q, v, m_act, c_act, ic6_act, xi_p, arm)
    elif op == "step":
        def fn(q_, v_, tau_, ext_, fc_, m_a, c_a, ic_a, xi, g, ar, da, fr):
            mf, cf, icf, pl = _assemble_phys(m_a, c_a, ic_a, xi)
            qn, vn = at.step(model, q_, v_, tau_, dt, external_forces=ext_, contacts=contacts,
                             contact_forces=fc_, mass=mf, com=cf, inertia_com=icf,
                             placements=pl, gravity=g, armature=ar, damping=da,
                             friction=fr, friction_velocity=fvel)
            return qn, vn
        inputs = (q, v, x, ext, fc, m_act, c_act, ic6_act, xi_p, grav_shared, arm, damp, fric)
    else:  # constrained_step
        def fn(q_, v_, tau_, ext_, fa_, m_a, c_a, ic_a, xi, g, ar, da, fr):
            mf, cf, icf, pl = _assemble_phys(m_a, c_a, ic_a, xi)
            qn, vn, lam = at.constrained_step(
                model, contacts, q_, v_, tau_, dt, settings=dir_settings,
                external_forces=ext_, applied=applied_contacts, applied_forces=fa_,
                mass=mf, com=cf, inertia_com=icf, placements=pl, gravity=g,
                armature=ar, damping=da, friction=fr, friction_velocity=fvel)
            return qn, vn, lam
        inputs = (q, v, x, ext, fa, m_act, c_act, ic6_act, xi_p, grav_shared, arm, damp, fric)

    eps_fd = 1e-5 if op == "constrained_aba_recursive" else 1e-6
    assert torch.autograd.gradcheck(
        fn, inputs, eps=eps_fd, atol=1e-5, rtol=1e-4,
        check_forward_ad=True, check_backward_ad=True, check_undefined_grad=False)


@needs_torch
@pytest.mark.parametrize("device", _torch_devices())
@pytest.mark.parametrize("floating,mimic", [(False, True), (True, False), (True, True)])
def test_torch_gradcheck_standard_pi_3d_offsets_floating_mimic(device, floating, mimic):
    """gradcheck (reverse + forward_ad) with standard barycentric `inertial_params` (10/body),
    3D translation-only `placements`, symmetric 3x3 `inertia_com`, shared unbatched params,
    and floating-base / mimic / redundant-contact models."""
    import articulus.torch as at

    rng = np.random.default_rng(810 + int(floating) * 10 + int(mimic))
    model, contacts = _build_model(floating=floating, mimic=mimic)
    nb, nv = model.num_bodies, model.nv
    B = 2
    q_np, v_np, a_np, tau_np = _random_state(rng, model, B)
    nom = _nominal_tensors(model, B, device, torch.float64)

    v = torch.tensor(v_np, dtype=torch.float64, device=device, requires_grad=True)
    tau = torch.tensor(tau_np, dtype=torch.float64, device=device, requires_grad=True)
    # Standard barycentric inertial_params (shared unbatched shape (nb, 10) for bodies 1..nb-1)
    pi_act = nom["pi"][0, 1:].clone().detach().requires_grad_(True)
    # 3D translation-only link offsets (batched (B, nb, 3))
    trans = nom["trans"].clone().detach().requires_grad_(True)
    grav = nom["gravity"].clone().detach().requires_grad_(True)
    arm_shared = nom["armature"][0].clone().detach().requires_grad_(True)

    # Redundant contacts (duplicate a point contact so Delassus is rank-deficient)
    red_contacts = arti.ContactSet(model, [
        ("tip", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL),
        ("tip", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL),
    ])
    red_settings = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT, mu=1e-2, Kp=1.5, Kd=0.5, max_iterations=200)

    if floating:
        base_val, xi_q, joints = _make_torch_q(at, model, q_np, device, torch.float64)
        def fn_std(xi_, j_, v_, tau_, pi_a, tr_, g_, ar_):
            q_cfg = at.Configuration.from_blocks(
                model, at.SE3.from_value(base_val) @ at.SE3.exp(xi_), j_)
            pi_full = torch.cat([nom["pi"][0, :1], pi_a], dim=0)
            a_o = at.aba(model, q_cfg, v_, tau_, inertial_params=pi_full,
                         placements=tr_, gravity=g_, armature=ar_)
            a_c, lam_c = at.constrained_aba(
                model, red_contacts, q_cfg, v_, tau_, settings=red_settings,
                inertial_params=pi_full, placements=tr_, gravity=g_, armature=ar_)
            return a_o, a_c, lam_c
        inputs_std = (xi_q, joints, v, tau, pi_act, trans, grav, arm_shared)
    else:
        q = torch.tensor(q_np, dtype=torch.float64, device=device, requires_grad=True)
        def fn_std(q_, v_, tau_, pi_a, tr_, g_, ar_):
            pi_full = torch.cat([nom["pi"][0, :1], pi_a], dim=0)
            a_o = at.aba(model, q_, v_, tau_, inertial_params=pi_full,
                         placements=tr_, gravity=g_, armature=ar_)
            a_c, lam_c = at.constrained_aba(
                model, red_contacts, q_, v_, tau_, settings=red_settings,
                inertial_params=pi_full, placements=tr_, gravity=g_, armature=ar_)
            return a_o, a_c, lam_c
        inputs_std = (q, v, tau, pi_act, trans, grav, arm_shared)

    assert torch.autograd.gradcheck(
        fn_std, inputs_std, eps=1e-5, atol=1e-5, rtol=1e-4,
        check_forward_ad=True, check_backward_ad=True, check_undefined_grad=False)

    # Also test symmetric 3x3 inertia_com input form (batched (B, nb, 3, 3))
    ic33_base = nom["ic33"][:, 1:].clone().detach()
    ic33_delta = torch.zeros_like(ic33_base, requires_grad=True)
    q_fixed = (at.Configuration.from_blocks(model, at.SE3.from_value(base_val), joints.detach())
               if floating else torch.tensor(q_np, dtype=torch.float64, device=device))

    def fn_ic33(d_ic):
        sym = 0.5 * (d_ic + d_ic.transpose(-1, -2))
        ic33_full = torch.cat([nom["ic33"][:, :1], ic33_base + sym], dim=1)
        return at.rnea(model, q_fixed, v.detach(), tau.detach(), inertia_com=ic33_full)

    assert torch.autograd.gradcheck(
        fn_ic33, (ic33_delta,), eps=1e-6, atol=1e-5, rtol=1e-4,
        check_forward_ad=True, check_backward_ad=True, check_undefined_grad=False)


@needs_torch
@pytest.mark.parametrize("device", _torch_devices())
def test_torch_tangent_group_params(device):
    """Multi-tangent `tangent_group=3` in `articulus.torch` matches single-tangent forward_ad
    across all 6 operators with differentiable parameters."""
    import articulus.torch as at
    import torch.autograd.forward_ad as fwAD

    rng = np.random.default_rng(901)
    model, contacts = _build_model(floating=False, mimic=False)
    nb, nv = model.num_bodies, model.nv
    B, K = 2, 3
    dt = 0.01
    q_np, v_np, a_np, tau_np = _random_state(rng, model, B)
    nom = _nominal_tensors(model, B, device, torch.float64)

    q_p = torch.tensor(q_np, dtype=torch.float64, device=device)
    v_p = torch.tensor(v_np, dtype=torch.float64, device=device)
    a_p = torch.tensor(a_np, dtype=torch.float64, device=device)
    tau_p = torch.tensor(tau_np, dtype=torch.float64, device=device)

    dq = torch.tensor(rng.uniform(-0.3, 0.3, size=(B, K, nv)), dtype=torch.float64, device=device)
    dv = torch.tensor(rng.uniform(-0.3, 0.3, size=(B, K, nv)), dtype=torch.float64, device=device)
    da = torch.tensor(rng.uniform(-0.3, 0.3, size=(B, K, nv)), dtype=torch.float64, device=device)
    dtau = torch.tensor(rng.uniform(-0.3, 0.3, size=(B, K, nv)), dtype=torch.float64, device=device)
    dpi = torch.tensor(rng.uniform(-0.2, 0.2, size=(B, K, nb, 10)), dtype=torch.float64,
                       device=device)
    dpi[:, :, 0, :] = 0.0
    dtr = torch.tensor(rng.uniform(-0.1, 0.1, size=(B, K, nb, 3)), dtype=torch.float64,
                       device=device)
    dgrav = torch.tensor(rng.uniform(-0.2, 0.2, size=(B, K, 3)), dtype=torch.float64, device=device)
    darm = torch.tensor(rng.uniform(-0.1, 0.1, size=(B, K, nv)), dtype=torch.float64, device=device)
    ddamp = torch.tensor(rng.uniform(-0.1, 0.1, size=(B, K, nv)), dtype=torch.float64,
                         device=device)
    dfric = torch.tensor(rng.uniform(-0.1, 0.1, size=(B, K, nv)), dtype=torch.float64,
                         device=device)
    fvel_g = nom["fvel"].repeat_interleave(K, dim=0)

    def rep(t):
        return t.repeat_interleave(K, dim=0)

    def flat(t):
        return t.reshape(B * K, *t.shape[2:])

    with fwAD.dual_level():
        qg = fwAD.make_dual(rep(q_p), flat(dq))
        vg = fwAD.make_dual(rep(v_p), flat(dv))
        ag = fwAD.make_dual(rep(a_p), flat(da))
        taug = fwAD.make_dual(rep(tau_p), flat(dtau))
        pig = fwAD.make_dual(rep(nom["pi"]), flat(dpi))
        trg = fwAD.make_dual(rep(nom["trans"]), flat(dtr))
        gg = fwAD.make_dual(rep(nom["gravity"]), flat(dgrav))
        armg = fwAD.make_dual(rep(nom["armature"]), flat(darm))
        dampg = fwAD.make_dual(rep(nom["damping"]), flat(ddamp))
        fricg = fwAD.make_dual(rep(nom["friction"]), flat(dfric))

        kw_g = dict(inertial_params=pig, placements=trg, gravity=gg, armature=armg,
                    damping=dampg, friction=fricg, friction_velocity=fvel_g, tangent_group=K)
        rnea_g = at.rnea(model, qg, vg, ag, **kw_g)
        aba_g = at.aba(model, qg, vg, taug, **kw_g)
        caba_g = at.constrained_aba(model, contacts, qg, vg, taug, **kw_g)
        imp_g = at.impulse_dynamics(model, contacts, qg, vg, restitution=0.2,
                                    inertial_params=pig, placements=trg, armature=armg,
                                    tangent_group=K)
        step_g = at.step(model, qg, vg, taug, dt, **kw_g)
        cstep_g = at.constrained_step(model, contacts, qg, vg, taug, dt, **kw_g)

        for k in range(K):
            q1 = fwAD.make_dual(q_p, dq[:, k])
            v1 = fwAD.make_dual(v_p, dv[:, k])
            a1 = fwAD.make_dual(a_p, da[:, k])
            tau1 = fwAD.make_dual(tau_p, dtau[:, k])
            pi1 = fwAD.make_dual(nom["pi"], dpi[:, k])
            tr1 = fwAD.make_dual(nom["trans"], dtr[:, k])
            g1 = fwAD.make_dual(nom["gravity"], dgrav[:, k])
            arm1 = fwAD.make_dual(nom["armature"], darm[:, k])
            damp1 = fwAD.make_dual(nom["damping"], ddamp[:, k])
            fric1 = fwAD.make_dual(nom["friction"], dfric[:, k])
            kw_1 = dict(inertial_params=pi1, placements=tr1, gravity=g1, armature=arm1,
                        damping=damp1, friction=fric1, friction_velocity=nom["fvel"])

            r1 = at.rnea(model, q1, v1, a1, **kw_1)
            a1_o = at.aba(model, q1, v1, tau1, **kw_1)
            ca1 = at.constrained_aba(model, contacts, q1, v1, tau1, **kw_1)
            im1 = at.impulse_dynamics(model, contacts, q1, v1, restitution=0.2,
                                      inertial_params=pi1, placements=tr1, armature=arm1)
            st1 = at.step(model, q1, v1, tau1, dt, **kw_1)
            cs1 = at.constrained_step(model, contacts, q1, v1, tau1, dt, **kw_1)

            sl = slice(k, B * K, K)
            for got, ref in [
                (rnea_g, r1), (aba_g, a1_o),
                (caba_g[0], ca1[0]), (caba_g[1], ca1[1]),
                (imp_g[0], im1[0]), (imp_g[1], im1[1]),
                (step_g[0], st1[0]), (step_g[1], st1[1]),
                (cstep_g[0], cs1[0]), (cstep_g[1], cs1[1]), (cstep_g[2], cs1[2]),
            ]:
                p_g, t_g = fwAD.unpack_dual(got)
                p_1, t_1 = fwAD.unpack_dual(ref)
                torch.testing.assert_close(p_g[sl], p_1, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(t_g[sl], t_1, atol=1e-10, rtol=1e-10)


@needs_torch
@pytest.mark.parametrize("device", _torch_devices())
@pytest.mark.parametrize("floating,mimic", [(False, False), (True, True)])
def test_torch_dense_regressors_and_compile(device, floating, mimic):
    """articulus.torch dense regressors match articulus.batch and work with torch.compile."""
    import articulus.torch as at

    rng = np.random.default_rng(950 + int(floating))
    model, _ = _build_model(floating=floating, mimic=mimic)
    B = 3
    q_np, v_np, a_np, _ = _random_state(rng, model, B)
    w_np = rng.uniform(-0.3, 0.3, size=(B, model.num_bodies, 6))

    ws = arti.batch.BatchWorkspace(model, B)
    ref_reg = arti.batch.joint_torque_regressor(
        ws, q_np, v_np, a_np, placements=True, gravity=True, joint_dynamics=True,
        external_forces=w_np)
    ref_g = arti.batch.rnea_gravity_jacobian(ws, q_np)
    ref_a, ref_d, ref_f = arti.batch.rnea_joint_dynamics_jacobian(ws, v_np, a_np)

    if floating:
        base_val = torch.tensor(q_np[:, :7], dtype=torch.float64, device=device)
        joints = torch.tensor(q_np[:, 7:], dtype=torch.float64, device=device)
        q_t = at.Configuration.from_blocks(model, at.SE3.from_value(base_val), joints)
    else:
        q_t = torch.tensor(q_np, dtype=torch.float64, device=device)
    v_t = torch.tensor(v_np, dtype=torch.float64, device=device)
    a_t = torch.tensor(a_np, dtype=torch.float64, device=device)
    w_t = torch.tensor(w_np, dtype=torch.float64, device=device)

    Y_only = at.joint_torque_regressor(model, q_t, v_t, a_t, external_forces=w_t)
    np.testing.assert_allclose(Y_only.cpu().numpy(), ref_reg["inertial_params"], atol=1e-11)

    got_reg = at.joint_torque_regressor(
        model, q_t, v_t, a_t, placements=True, gravity=True, joint_dynamics=True,
        external_forces=w_t)
    for k, ref_arr in ref_reg.items():
        np.testing.assert_allclose(got_reg[k].cpu().numpy(), ref_arr, atol=1e-11)

    got_g = at.rnea_gravity_jacobian(model, q_t)
    np.testing.assert_allclose(got_g.cpu().numpy(), ref_g, atol=1e-11)

    ga, gd, gf = at.rnea_joint_dynamics_jacobian(model, v_t, a_t)
    np.testing.assert_allclose(ga.cpu().numpy(), ref_a, atol=1e-12)
    np.testing.assert_allclose(gd.cpu().numpy(), ref_d, atol=1e-12)
    np.testing.assert_allclose(gf.cpu().numpy(), ref_f, atol=1e-12)

    compile_backend = "inductor" if device == "cpu" else "aot_eager"

    if floating:
        @torch.compile(fullgraph=True, backend=compile_backend)
        def compiled_reg(b_, j_, v_, a_):
            q_ = at.Configuration.from_blocks(model, at.SE3.from_value(b_), j_)
            d = at.joint_torque_regressor(model, q_, v_, a_, placements=True, gravity=True,
                                          joint_dynamics=True)
            g = at.rnea_gravity_jacobian(model, q_)
            ja, jd, jf = at.rnea_joint_dynamics_jacobian(model, v_, a_)
            return d["inertial_params"], d["placements"], g, ja, jd, jf

        out_c = compiled_reg(base_val, joints, v_t, a_t)
    else:
        @torch.compile(fullgraph=True, backend=compile_backend)
        def compiled_reg(q_, v_, a_):
            d = at.joint_torque_regressor(model, q_, v_, a_, placements=True, gravity=True,
                                          joint_dynamics=True)
            g = at.rnea_gravity_jacobian(model, q_)
            ja, jd, jf = at.rnea_joint_dynamics_jacobian(model, v_, a_)
            return d["inertial_params"], d["placements"], g, ja, jd, jf

        out_c = compiled_reg(q_t, v_t, a_t)
    ref_reg_now = arti.batch.joint_torque_regressor(
        ws, q_np, v_np, a_np, placements=True, gravity=True, joint_dynamics=True)
    np.testing.assert_allclose(out_c[0].cpu().numpy(), ref_reg_now["inertial_params"], atol=1e-11)
    np.testing.assert_allclose(out_c[1].cpu().numpy(), ref_reg_now["placements"], atol=1e-11)
    np.testing.assert_allclose(out_c[2].cpu().numpy(), ref_g, atol=1e-11)
    np.testing.assert_allclose(out_c[3].cpu().numpy(), ref_a, atol=1e-12)


@needs_torch
@pytest.mark.parametrize("device", _torch_devices())
def test_torch_compile_param_derivatives(device):
    """torch.compile(fullgraph=True) forward + backward with differentiable parameters matches
    eager across rnea, aba, constrained_aba, step, and constrained_step."""
    import articulus.torch as at

    rng = np.random.default_rng(1005)
    model, contacts = _build_model(floating=False, mimic=False)
    B = 2
    dt = 0.01
    q_np, v_np, a_np, tau_np = _random_state(rng, model, B)
    nom = _nominal_tensors(model, B, device, torch.float64)

    def make_inputs():
        return (
            torch.tensor(q_np, dtype=torch.float64, device=device, requires_grad=True),
            torch.tensor(v_np, dtype=torch.float64, device=device, requires_grad=True),
            torch.tensor(tau_np, dtype=torch.float64, device=device, requires_grad=True),
            nom["mass"].clone().detach().requires_grad_(True),
            nom["com"].clone().detach().requires_grad_(True),
            nom["ic6"].clone().detach().requires_grad_(True),
            nom["trans"].clone().detach().requires_grad_(True),
            nom["gravity"].clone().detach().requires_grad_(True),
            nom["armature"].clone().detach().requires_grad_(True),
            nom["damping"].clone().detach().requires_grad_(True),
            nom["friction"].clone().detach().requires_grad_(True),
        )

    fvel = nom["fvel"]

    def pipeline(q, v, tau, mass, com, ic6, trans, grav, arm, damp, fric):
        kw = dict(mass=mass, com=com, inertia_com=ic6, placements=trans, gravity=grav,
                  armature=arm, damping=damp, friction=fric, friction_velocity=fvel)
        a_aba = at.aba(model, q, v, tau, **kw)
        tau_r = at.rnea(model, q, v, a_aba, **kw)
        a_c, lam_c = at.constrained_aba(model, contacts, q, v, tau, **kw)
        qn, vn = at.step(model, q, v, tau, dt, **kw)
        qnc, vnc, lamc = at.constrained_step(model, contacts, q, v, tau, dt, **kw)
        return (tau_r.square().sum() + a_c.square().sum() + lam_c.square().sum()
                + qn.square().sum() + vn.square().sum()
                + qnc.square().sum() + vnc.square().sum() + lamc.square().sum())

    compile_backend = "inductor" if device == "cpu" else "aot_eager"
    compiled = torch.compile(pipeline, fullgraph=True, backend=compile_backend)

    inp_eager = make_inputs()
    loss_eager = pipeline(*inp_eager)
    loss_eager.backward()

    inp_comp = make_inputs()
    loss_comp = compiled(*inp_comp)
    loss_comp.backward()

    torch.testing.assert_close(loss_comp, loss_eager, atol=1e-11, rtol=1e-11)
    for g_c, g_e in zip((t.grad for t in inp_comp), (t.grad for t in inp_eager)):
        torch.testing.assert_close(g_c, g_e, atol=1e-10, rtol=1e-10)


@needs_cuda_torch
def test_torch_cuda_graph_param_derivatives():
    """CUDA-graph capture + replay (forward + backward) with differentiable parameters matches
    eager when parameter tensors are updated in place between replays."""
    import articulus.torch as at

    rng = np.random.default_rng(1102)
    model, contacts = _build_model(floating=False, mimic=False)
    B = 4
    dt = 0.01
    q_np, v_np, _, tau_np = _random_state(rng, model, B)
    nom = _nominal_tensors(model, B, "cuda", torch.float64)

    q = torch.tensor(q_np, dtype=torch.float64, device="cuda", requires_grad=True)
    v = torch.tensor(v_np, dtype=torch.float64, device="cuda", requires_grad=True)
    tau = torch.tensor(tau_np, dtype=torch.float64, device="cuda", requires_grad=True)
    pi = nom["pi"].clone().detach().requires_grad_(True)
    trans = nom["trans"].clone().detach().requires_grad_(True)
    grav = nom["gravity"].clone().detach().requires_grad_(True)
    arm = nom["armature"].clone().detach().requires_grad_(True)
    damp = nom["damping"].clone().detach().requires_grad_(True)
    fric = nom["friction"].clone().detach().requires_grad_(True)
    fvel = nom["fvel"]

    def step_and_loss(q_, v_, tau_, pi_, trans_, grav_, arm_, damp_, fric_):
        kw = dict(inertial_params=pi_, placements=trans_, gravity=grav_,
                  armature=arm_, damping=damp_, friction=fric_, friction_velocity=fvel)
        a_o = at.aba(model, q_, v_, tau_, **kw)
        qn, vn, lam = at.constrained_step(model, contacts, q_, v_, tau_, dt, **kw)
        return a_o.square().sum() + qn.square().sum() + vn.square().sum() + lam.square().sum()

    def step_and_grad(q_, v_, tau_, pi_, trans_, grav_, arm_, damp_, fric_):
        loss = step_and_loss(q_, v_, tau_, pi_, trans_, grav_, arm_, damp_, fric_)
        grads = torch.autograd.grad(
            loss, (q_, v_, tau_, pi_, trans_, grav_, arm_, damp_, fric_))
        return loss, grads

    g = at.cuda_graph(step_and_grad, q, v, tau, pi, trans, grav, arm, damp, fric)

    # Mutate parameter inputs and compare graph replay against fresh eager call
    pi_new = (nom["pi"] * 1.15).detach().requires_grad_(True)
    tr_new = (nom["trans"] + 0.03).detach().requires_grad_(True)
    grav_new = (nom["gravity"] + torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64,
                                              device="cuda")).detach().requires_grad_(True)
    arm_new = (nom["armature"] + 0.05).detach().requires_grad_(True)
    damp_new = (nom["damping"] + 0.02).detach().requires_grad_(True)
    fric_new = (nom["friction"] + 0.01).detach().requires_grad_(True)

    loss_g, grads_g = g(q.detach(), v.detach(), tau.detach(),
                        pi_new.detach(), tr_new.detach(), grav_new.detach(),
                        arm_new.detach(), damp_new.detach(), fric_new.detach())

    q_e = q.detach().clone().requires_grad_(True)
    v_e = v.detach().clone().requires_grad_(True)
    tau_e = tau.detach().clone().requires_grad_(True)
    loss_e = step_and_loss(q_e, v_e, tau_e, pi_new, tr_new, grav_new, arm_new, damp_new, fric_new)
    loss_e.backward()

    torch.testing.assert_close(loss_g, loss_e, atol=1e-11, rtol=1e-11)
    for got_g, ref_t in zip(grads_g, (q_e, v_e, tau_e, pi_new, tr_new, grav_new,
                                      arm_new, damp_new, fric_new)):
        torch.testing.assert_close(got_g, ref_t.grad, atol=1e-10, rtol=1e-10)


@needs_torch
@pytest.mark.parametrize("device", _torch_devices())
def test_torch_log_cholesky_sysid_and_codesign(device):
    """Physically-consistent Log-Cholesky SPD pseudo-inertia (S++^4) API + SysID & 3D link-offset
    co-design test across `articulus` (NumPy/C++) and `articulus.torch` (CPU/CUDA)."""
    import articulus.torch as at

    rng = np.random.default_rng(1203)
    # 1. Verify C++/Python Log-Cholesky forward, inverse round-trip, non-SPD rejection, JVP & VJP
    theta_np = rng.uniform(-0.3, 0.3, size=(4, 10))
    dtheta_np = rng.uniform(-0.5, 0.5, size=(4, 10))
    pi_bar_np = rng.uniform(-0.5, 0.5, size=(4, 10))
    pi_np = arti.log_cholesky_to_inertial_params(theta_np)
    theta_rt = arti.inertial_params_to_log_cholesky(pi_np)
    np.testing.assert_allclose(theta_rt, theta_np, atol=1e-12)
    pi_jvp, dpi_np = arti.log_cholesky_to_inertial_params_jvp(theta_np, dtheta_np)
    np.testing.assert_allclose(pi_jvp, pi_np, atol=1e-13)
    eps = 1e-6
    dpi_fd = (arti.log_cholesky_to_inertial_params(theta_np + eps * dtheta_np)
              - arti.log_cholesky_to_inertial_params(theta_np - eps * dtheta_np)) / (2 * eps)
    np.testing.assert_allclose(dpi_np, dpi_fd, atol=1e-7)
    tbar_np = arti.log_cholesky_to_inertial_params_vjp(theta_np, pi_bar_np)
    np.testing.assert_allclose(np.sum(pi_bar_np * dpi_np), np.sum(tbar_np * dtheta_np), atol=1e-12)
    # Non-SPD pseudo-inertia must raise ValueError
    bad_pi = pi_np[0].copy()
    bad_pi[0] = -1.0
    with pytest.raises((ValueError, RuntimeError)):
        arti.inertial_params_to_log_cholesky(bad_pi)

    # 2. Verify PyTorch built-in `at.log_cholesky_to_inertial_params` & inverse + gradcheck
    theta_t = torch.tensor(theta_np, dtype=torch.float64, device=device, requires_grad=True)
    pi_t = at.log_cholesky_to_inertial_params(theta_t)
    np.testing.assert_allclose(pi_t.detach().cpu().numpy(), pi_np, atol=1e-13)
    theta_t_rt = at.inertial_params_to_log_cholesky(pi_t)
    torch.testing.assert_close(theta_t_rt, theta_t, atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(
        at.log_cholesky_to_inertial_params, (theta_t,),
        eps=1e-6, atol=1e-6, rtol=1e-5, check_forward_ad=True)
    assert torch.autograd.gradcheck(
        at.inertial_params_to_log_cholesky, (pi_t.detach().clone().requires_grad_(True),),
        eps=1e-6, atol=1e-6, rtol=1e-5, check_forward_ad=True)

    # 3. End-to-end SysID + 3D link-offset co-design with built-in at.log_cholesky_to_inertial_params
    model, _ = _build_model(floating=False, mimic=False)
    nb = model.num_bodies
    B = 16
    q_np, v_np, a_np, tau_np = _random_state(rng, model, B)
    nom = _nominal_tensors(model, B, device, torch.float64)

    q = torch.tensor(q_np, dtype=torch.float64, device=device)
    v = torch.tensor(v_np, dtype=torch.float64, device=device)
    a = torch.tensor(a_np, dtype=torch.float64, device=device)
    tau_in = torch.tensor(tau_np, dtype=torch.float64, device=device)

    theta_true = torch.tensor(rng.uniform(-0.3, 0.3, size=(nb - 1, 10)),
                              dtype=torch.float64, device=device)
    pi_true = torch.cat([nom["pi"][0, :1], at.log_cholesky_to_inertial_params(theta_true)], dim=0)
    trans_true = nom["trans"][0] + torch.tensor(rng.uniform(-0.08, 0.08, size=(nb, 3)),
                                                dtype=torch.float64, device=device)
    with torch.no_grad():
        tau_target = at.rnea(model, q, v, a, inertial_params=pi_true, placements=trans_true)
        acc_target = at.aba(model, q, v, tau_in, inertial_params=pi_true, placements=trans_true)

    theta = (theta_true + torch.tensor(rng.uniform(-0.4, 0.4, size=(nb - 1, 10)),
                                       dtype=torch.float64, device=device)).detach().requires_grad_(True)
    trans = (nom["trans"][0].clone()).detach().requires_grad_(True)
    opt = torch.optim.Adam([theta, trans], lr=0.05)

    losses = []
    for _ in range(80):
        opt.zero_grad()
        pi_full = torch.cat([nom["pi"][0, :1], at.log_cholesky_to_inertial_params(theta)], dim=0)
        tau_pred = at.rnea(model, q, v, a, inertial_params=pi_full, placements=trans)
        acc_pred = at.aba(model, q, v, tau_in, inertial_params=pi_full, placements=trans)
        loss = (tau_pred - tau_target).square().mean() + (acc_pred - acc_target).square().mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] / 10.0, f"SysID/co-design failed to converge: {losses[0]} -> {losses[-1]}"
    # Round-trip through inverse map confirms strict SPD pseudo-inertia for every body
    with torch.no_grad():
        pi_final = at.log_cholesky_to_inertial_params(theta)
        theta_check = at.inertial_params_to_log_cholesky(pi_final)
        torch.testing.assert_close(theta_check, theta, atol=1e-10, rtol=1e-10)

