"""Parity and edge-case tests for:
1. Fused center_of_mass_vjp(q, v) and center_of_mass_vjp(q, v, a) across scalar, SIMD, CUDA (NumPy + tensor), and PyTorch.
2. All 27 host-NumPy VJP wrappers in articulus.cuda against articulus.batch (SIMD).
"""

import numpy as np
import pytest

import articulus
import articulus.batch as abatch

try:
    import articulus.cuda as acuda
    HAS_CUDA = acuda.is_available()
except Exception:
    acuda = None
    HAS_CUDA = False

try:
    import torch
    import articulus.torch as atorch
    HAS_TORCH = True
except Exception:
    torch = None
    atorch = None
    HAS_TORCH = False


def _make_model(dtype=np.float64, mimic=False):
    m = articulus.Model()
    root = m.add_root()
    T1 = np.eye(4)
    T1[:3, 3] = [0.0, 0.0, 0.2]
    b1 = m.add_body(
        "link1",
        root,
        articulus.Joint.revolute(np.array([0.0, 0.0, 1.0])),
        T1,
        articulus.Inertia(1.5, np.array([0.1, -0.05, 0.08]), np.diag([0.04, 0.05, 0.03])),
    )
    T2 = np.eye(4)
    T2[:3, 3] = [0.25, 0.0, 0.0]
    b2 = m.add_body(
        "link2",
        b1,
        articulus.Joint.revolute(np.array([0.0, 1.0, 0.0])),
        T2,
        articulus.Inertia(1.2, np.array([0.08, 0.03, -0.04]), np.diag([0.03, 0.02, 0.04])),
    )
    T3 = np.eye(4)
    T3[:3, 3] = [0.2, 0.05, -0.05]
    b3 = m.add_body(
        "link3",
        b2,
        articulus.Joint.revolute(np.array([1.0, 0.0, 0.0])),
        T3,
        articulus.Inertia(0.9, np.array([0.05, -0.02, 0.06]), np.diag([0.02, 0.03, 0.025])),
    )
    if mimic:
        T4 = np.eye(4)
        T4[:3, 3] = [0.15, 0.0, 0.0]
        m.add_mimic_body(
            "link4_mimic",
            b3,
            articulus.Joint.revolute(np.array([0.0, 0.0, 1.0])),
            T4,
            b1,
            0.5,
            0.1,
            articulus.Inertia(0.7, np.array([0.04, 0.01, -0.02]), np.diag([0.015, 0.02, 0.01])),
        )
    Tf1 = np.eye(4)
    Tf1[:3, 3] = [0.12, -0.03, 0.04]
    f1 = m.add_frame("ee1", b3, Tf1)
    Tf2 = np.eye(4)
    Tf2[:3, 3] = [0.05, 0.07, -0.02]
    f2 = m.add_frame("ee2", b2, Tf2)
    if dtype == np.float32:
        m = m.to_float32()
    return m, [f1, f2], b3


def _random_state(model, batch, seed=42, dtype=np.float64):
    rng = np.random.default_rng(seed)
    q = np.stack([articulus.random_configuration(model, seed=seed + i) for i in range(batch)]).astype(dtype)
    v = rng.standard_normal((batch, model.nv)).astype(dtype) * 0.5
    a = rng.standard_normal((batch, model.nv)).astype(dtype) * 0.5
    tau = rng.standard_normal((batch, model.nv)).astype(dtype) * 0.5
    return q, v, a, tau


# ---------------------------------------------------------------------------
# 1. center_of_mass_vjp(q, v) and center_of_mass_vjp(q, v, a)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mimic", [False, True])
def test_com_motion_vjp_scalar_vs_fd_and_simd(mimic):
    model, _, _ = _make_model(np.float64, mimic=mimic)
    B = 5
    q, v, a, _ = _random_state(model, B, seed=101 + int(mimic))
    rng = np.random.default_rng(202)
    com_bar = rng.standard_normal((B, 3))
    vel_bar = rng.standard_normal((B, 3))
    acc_bar = rng.standard_normal((B, 3))

    # Scalar vs finite differences on robot 0
    eps = 1e-6

    def loss_qv(q0, v0):
        c, vc = articulus.center_of_mass(model, q0, v0)
        return float(np.dot(com_bar[0], c) + np.dot(vel_bar[0], vc))

    def loss_qva(q0, v0, a0):
        c, vc, ac = articulus.center_of_mass(model, q0, v0, a0)
        return float(np.dot(com_bar[0], c) + np.dot(vel_bar[0], vc) + np.dot(acc_bar[0], ac))

    qb_qv, vb_qv = articulus.center_of_mass_vjp(model, q[0], v[0], com_bar[0], vel_bar[0])
    qb_qva, vb_qva, ab_qva = articulus.center_of_mass_vjp(
        model, q[0], v[0], a[0], com_bar[0], vel_bar[0], acc_bar[0]
    )

    fd_q_qv = np.zeros(model.nv)
    fd_v_qv = np.zeros(model.nv)
    fd_q_qva = np.zeros(model.nv)
    fd_v_qva = np.zeros(model.nv)
    fd_a_qva = np.zeros(model.nv)
    for j in range(model.nv):
        dq = np.zeros(model.nv)
        dq[j] = eps
        qp = articulus.integrate(model, q[0], dq, 1.0)
        qm = articulus.integrate(model, q[0], -dq, 1.0)
        fd_q_qv[j] = (loss_qv(qp, v[0]) - loss_qv(qm, v[0])) / (2 * eps)
        fd_q_qva[j] = (loss_qva(qp, v[0], a[0]) - loss_qva(qm, v[0], a[0])) / (2 * eps)
        vp, vm = v[0].copy(), v[0].copy()
        vp[j] += eps
        vm[j] -= eps
        fd_v_qv[j] = (loss_qv(q[0], vp) - loss_qv(q[0], vm)) / (2 * eps)
        fd_v_qva[j] = (loss_qva(q[0], vp, a[0]) - loss_qva(q[0], vm, a[0])) / (2 * eps)
        ap, am = a[0].copy(), a[0].copy()
        ap[j] += eps
        am[j] -= eps
        fd_a_qva[j] = (loss_qva(q[0], v[0], ap) - loss_qva(q[0], v[0], am)) / (2 * eps)

    np.testing.assert_allclose(qb_qv, fd_q_qv, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(vb_qv, fd_v_qv, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(qb_qva, fd_q_qva, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(vb_qva, fd_v_qva, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(ab_qva, fd_a_qva, atol=1e-6, rtol=1e-6)

    # Nullable cotangents on scalar
    qb_only, vb_only = articulus.center_of_mass_vjp(model, q[0], v[0], None, vel_bar[0])
    qb_c = articulus.center_of_mass_vjp(model, q[0], com_bar[0])
    np.testing.assert_allclose(qb_only + qb_c, qb_qv, atol=1e-12)
    np.testing.assert_allclose(vb_only, vb_qv, atol=1e-12)

    qb_a_only, vb_a_only, ab_a_only = articulus.center_of_mass_vjp(
        model, q[0], v[0], a[0], None, None, acc_bar[0]
    )
    np.testing.assert_allclose(qb_a_only + qb_qv, qb_qva, atol=1e-12)
    np.testing.assert_allclose(vb_a_only + vb_qv, vb_qva, atol=1e-12)
    np.testing.assert_allclose(ab_a_only, ab_qva, atol=1e-12)

    # SIMD parity with scalar for all B robots
    ws = abatch.BatchWorkspace(model, B)
    simd_qb_qv, simd_vb_qv = abatch.center_of_mass_vjp(ws, q, v, com_bar, vel_bar)
    simd_qb_qva, simd_vb_qva, simd_ab_qva = abatch.center_of_mass_vjp(
        ws, q, v, a, com_bar, vel_bar, acc_bar
    )
    for i in range(B):
        s_qb, s_vb = articulus.center_of_mass_vjp(model, q[i], v[i], com_bar[i], vel_bar[i])
        np.testing.assert_allclose(simd_qb_qv[i], s_qb, atol=1e-12)
        np.testing.assert_allclose(simd_vb_qv[i], s_vb, atol=1e-12)
        s_qb3, s_vb3, s_ab3 = articulus.center_of_mass_vjp(
            model, q[i], v[i], a[i], com_bar[i], vel_bar[i], acc_bar[i]
        )
        np.testing.assert_allclose(simd_qb_qva[i], s_qb3, atol=1e-12)
        np.testing.assert_allclose(simd_vb_qva[i], s_vb3, atol=1e-12)
        np.testing.assert_allclose(simd_ab_qva[i], s_ab3, atol=1e-12)

    # CUDA NumPy & PyTorch parity
    if HAS_CUDA:
        dm = acuda.DeviceModel(model)
        cb = acuda.Batch(dm, model, B)
        cb.upload(q=q, v=v, a=a)
        cu_qb_qv, cu_vb_qv = acuda.center_of_mass_vjp(cb, com_bar, vel_bar)
        cu_qb_qva, cu_vb_qva, cu_ab_qva = acuda.center_of_mass_vjp(cb, com_bar, vel_bar, acc_bar)
        np.testing.assert_allclose(cu_qb_qv, simd_qb_qv, atol=1e-11)
        np.testing.assert_allclose(cu_vb_qv, simd_vb_qv, atol=1e-11)
        np.testing.assert_allclose(cu_qb_qva, simd_qb_qva, atol=1e-11)
        np.testing.assert_allclose(cu_vb_qva, simd_vb_qva, atol=1e-11)
        np.testing.assert_allclose(cu_ab_qva, simd_ab_qva, atol=1e-11)

        # Nullable cotangents on CUDA NumPy
        cu_qb_n, cu_vb_n, cu_ab_n = acuda.center_of_mass_vjp(cb, None, None, acc_bar)
        np.testing.assert_allclose(cu_qb_n + cu_qb_qv, cu_qb_qva, atol=1e-11)
        np.testing.assert_allclose(cu_vb_n + cu_vb_qv, cu_vb_qva, atol=1e-11)
        np.testing.assert_allclose(cu_ab_n, cu_ab_qva, atol=1e-11)

    if HAS_TORCH:
        devices = ["cpu"] + (["cuda"] if HAS_CUDA and torch.cuda.is_available() else [])
        for dev in devices:
            qt = torch.tensor(q, device=dev, dtype=torch.float64, requires_grad=True)
            vt = torch.tensor(v, device=dev, dtype=torch.float64, requires_grad=True)
            at = torch.tensor(a, device=dev, dtype=torch.float64, requires_grad=True)
            c, vc, ac = atorch.center_of_mass(model, qt, vt, at)
            loss = (
                (c * torch.tensor(com_bar, device=dev)).sum()
                + (vc * torch.tensor(vel_bar, device=dev)).sum()
                + (ac * torch.tensor(acc_bar, device=dev)).sum()
            )
            loss.backward()
            np.testing.assert_allclose(qt.grad.cpu().numpy(), simd_qb_qva, atol=1e-11)
            np.testing.assert_allclose(vt.grad.cpu().numpy(), simd_vb_qva, atol=1e-11)
            np.testing.assert_allclose(at.grad.cpu().numpy(), simd_ab_qva, atol=1e-11)

            qt2 = torch.tensor(q, device=dev, dtype=torch.float64, requires_grad=True)
            vt2 = torch.tensor(v, device=dev, dtype=torch.float64, requires_grad=True)
            c2, vc2 = atorch.center_of_mass(model, qt2, vt2)
            loss2 = (
                (c2 * torch.tensor(com_bar, device=dev)).sum()
                + (vc2 * torch.tensor(vel_bar, device=dev)).sum()
            )
            loss2.backward()
            np.testing.assert_allclose(qt2.grad.cpu().numpy(), simd_qb_qv, atol=1e-11)
            np.testing.assert_allclose(vt2.grad.cpu().numpy(), simd_vb_qv, atol=1e-11)


# ---------------------------------------------------------------------------
# 2. All 27 newly added host-NumPy VJP wrappers in articulus.cuda vs SIMD
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_numpy_vjp_wrappers_parity_with_simd(dtype):
    atol = 1e-4 if dtype == np.float32 else 1e-10
    rtol = 1e-4 if dtype == np.float32 else 1e-10

    model, frames, body_idx = _make_model(dtype=dtype, mimic=False)
    B = 6
    nv = model.nv
    q, v, a, tau = _random_state(model, B, seed=77, dtype=dtype)
    rng = np.random.default_rng(88)
    x = (rng.standard_normal((B, nv)) * 0.4).astype(dtype)
    y_bar = rng.standard_normal((B, nv)).astype(dtype)
    f6 = rng.standard_normal((B, 6)).astype(dtype)
    com_bar = rng.standard_normal((B, 3)).astype(dtype)
    vel_bar = rng.standard_normal((B, 3)).astype(dtype)
    acc_bar = rng.standard_normal((B, 3)).astype(dtype)
    jac6_bar = rng.standard_normal((B, 6, nv)).astype(dtype)
    jac3_bar = rng.standard_normal((B, 3, nv)).astype(dtype)
    c_bar = rng.standard_normal((B, nv, nv)).astype(dtype)
    pose_bar = rng.standard_normal((B, len(frames), 6)).astype(dtype)
    fvel_bar = rng.standard_normal((B, len(frames), 6)).astype(dtype)
    facc_bar = rng.standard_normal((B, len(frames), 6)).astype(dtype)
    e_bar = rng.standard_normal((B, 1)).astype(dtype)

    ws = abatch.BatchWorkspace(model, B) if dtype == np.float64 else abatch.BatchWorkspace32(model, B)
    dm = acuda.DeviceModel(model) if dtype == np.float64 else acuda.DeviceModel32(model)
    cb = acuda.Batch(dm, model, B) if dtype == np.float64 else acuda.Batch32(dm, model, B)
    cb.upload(q=q, v=v, a=a, tau=tau)

    # 1-5: Kinematics & COM
    np.testing.assert_allclose(
        acuda.center_of_mass_vjp(cb, com_bar), abatch.center_of_mass_vjp(ws, q, com_bar), atol=atol, rtol=rtol
    )
    for cu_out, sm_out in zip(
        acuda.center_of_mass_vjp(cb, com_bar, vel_bar),
        abatch.center_of_mass_vjp(ws, q, v, com_bar, vel_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.center_of_mass_vjp(cb, com_bar, vel_bar, acc_bar),
        abatch.center_of_mass_vjp(ws, q, v, a, com_bar, vel_bar, acc_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    np.testing.assert_allclose(
        acuda.center_of_mass_jacobian_vjp(cb, jac3_bar),
        abatch.center_of_mass_jacobian_vjp(ws, q, jac3_bar),
        atol=atol,
        rtol=rtol,
    )
    for cu_out, sm_out in zip(
        acuda.frame_kinematics_vjp(cb, frames, pose_bar, fvel_bar, facc_bar),
        abatch.frame_kinematics_vjp(ws, q, frames, pose_bar, fvel_bar, facc_bar, v=v, a=a),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    np.testing.assert_allclose(
        acuda.frame_jacobian_vjp(cb, frames[0], jac6_bar),
        abatch.frame_jacobian_vjp(ws, q, frames[0], jac6_bar),
        atol=atol,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        acuda.body_jacobian_vjp(cb, body_idx, jac6_bar),
        abatch.body_jacobian_vjp(ws, q, body_idx, jac6_bar),
        atol=atol,
        rtol=rtol,
    )

    # 6-12: Dynamics, energy, Coriolis
    for cu_out, sm_out in zip(
        acuda.nonlinear_effects_vjp(cb, y_bar),
        abatch.nonlinear_effects_vjp(ws, q, v, y_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.generalized_gravity_vjp(cb, y_bar),
        abatch.generalized_gravity_vjp(ws, q, y_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    cu_pe, cu_pe_qb = acuda.potential_energy_vjp(cb, e_bar)
    sm_pe, sm_pe_qb = abatch.potential_energy_vjp(ws, q, e_bar.ravel())
    np.testing.assert_allclose(cu_pe.ravel(), sm_pe, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cu_pe_qb, sm_pe_qb, atol=atol, rtol=rtol)

    cu_ke, cu_ke_qb, cu_ke_vb = acuda.kinetic_energy_vjp(cb, e_bar)
    sm_ke, sm_ke_qb, sm_ke_vb = abatch.kinetic_energy_vjp(ws, q, v, e_bar.ravel())
    np.testing.assert_allclose(cu_ke.ravel(), sm_ke, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cu_ke_qb, sm_ke_qb, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cu_ke_vb, sm_ke_vb, atol=atol, rtol=rtol)

    for cu_out, sm_out in zip(
        acuda.coriolis_matrix_vjp(cb, c_bar),
        abatch.coriolis_matrix_vjp(ws, q, v, c_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, v=v, a=x)
    for cu_out, sm_out in zip(
        acuda.coriolis_matvec_vjp(cb, y_bar),
        abatch.coriolis_matvec_vjp(ws, q, v, x, y_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.coriolis_transpose_matvec_vjp(cb, y_bar),
        abatch.coriolis_transpose_matvec_vjp(ws, q, v, x, y_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    # 13-20: All 8 centroidal VJPs
    cb.upload(q=q, v=v, a=a)
    for cu_out, sm_out in zip(
        acuda.centroidal_momentum_vjp(cb, f6),
        abatch.centroidal_momentum_vjp(ws, q, v, f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_momentum_time_variation_vjp(cb, f6),
        abatch.centroidal_momentum_time_variation_vjp(ws, q, v, a, f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, v=v, a=x)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_matvec_vjp(cb, f6),
        abatch.centroidal_map_matvec_vjp(ws, q, x, f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload_cotangents(tau_bar=y_bar)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_transpose_matvec_vjp(cb, f6),
        abatch.centroidal_map_transpose_matvec_vjp(ws, q, y_bar, f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    for cu_out, sm_out in zip(
        acuda.centroidal_map_time_variation_matvec_vjp(cb, f6),
        abatch.centroidal_map_time_variation_matvec_vjp(ws, q, v, x, f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload_cotangents(tau_bar=y_bar)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_time_variation_transpose_matvec_vjp(cb, f6),
        abatch.centroidal_map_time_variation_transpose_matvec_vjp(ws, q, v, y_bar, f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    inertia_bar = rng.standard_normal((B, 6, 6)).astype(dtype)
    np.testing.assert_allclose(
        acuda.centroidal_map_vjp(cb, jac6_bar, inertia_bar=inertia_bar),
        abatch.centroidal_map_vjp(ws, q, jac6_bar, inertia_bar=inertia_bar),
        atol=atol,
        rtol=rtol,
    )
    for cu_out, sm_out in zip(
        acuda.centroidal_map_vjp(cb, jac6_bar, inertia_bar=inertia_bar, momentum_bar=f6),
        abatch.centroidal_map_vjp(ws, q, jac6_bar, v=v, inertia_bar=inertia_bar, momentum_bar=f6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_time_variation_vjp(cb, jac6_bar),
        abatch.centroidal_map_time_variation_vjp(ws, q, v, jac6_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    # 21-24: step, constrained_aba, impulse_dynamics, constrained_step
    dt = dtype(0.01)
    cb.upload(q=q, v=v, tau=tau)
    _, v_next = abatch.step(ws, q, v, tau, dt)
    qn_bar = rng.standard_normal((B, nv)).astype(dtype)
    vn_bar = rng.standard_normal((B, nv)).astype(dtype)
    for cu_out, sm_out in zip(
        acuda.step_vjp(cb, dt, v_next, q_next_bar=qn_bar, v_next_bar=vn_bar),
        abatch.step_vjp(ws, q, v, tau, dt, v_next, q_next_bar=qn_bar, v_next_bar=vn_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    ContactSet = articulus.ContactSet if dtype == np.float64 else articulus.ContactSet32
    contacts = ContactSet(
        model, [("ee1", articulus.ContactKind.POINT, articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED)]
    )
    cb.upload_contacts(contacts)
    l_bar = rng.standard_normal((B, 3)).astype(dtype)
    c_settings = articulus.ConstraintSettings(solver=articulus.ConstraintSolver.DIRECT, mu=1e-2)
    c_atol = 5e-3 if dtype == np.float32 else 1e-7
    c_rtol = 5e-3 if dtype == np.float32 else 1e-7
    for cu_out, sm_out in zip(
        acuda.constrained_aba_vjp(cb, y_bar, lambda_bar=l_bar, settings=c_settings),
        abatch.constrained_aba_vjp(ws, contacts, q, v, tau, y_bar, lambda_bar=l_bar, settings=c_settings),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=c_atol, rtol=c_rtol)
    for cu_out, sm_out in zip(
        acuda.impulse_dynamics_vjp(cb, y_bar, impulse_bar=l_bar, restitution=dtype(0.2), settings=c_settings),
        abatch.impulse_dynamics_vjp(ws, contacts, q, v, y_bar, impulse_bar=l_bar, restitution=dtype(0.2), settings=c_settings),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=c_atol, rtol=c_rtol)
    _, cv_next, _, _ = abatch.constrained_step(ws, contacts, q, v, tau, dt, settings=c_settings)
    for cu_out, sm_out in zip(
        acuda.constrained_step_vjp(cb, dt, cv_next, q_next_bar=qn_bar, v_next_bar=vn_bar, lambda_bar=l_bar, settings=c_settings),
        abatch.constrained_step_vjp(ws, contacts, q, v, tau, dt, cv_next, q_next_bar=qn_bar, v_next_bar=vn_bar, lambda_bar=l_bar, settings=c_settings),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=c_atol, rtol=c_rtol)

    # 25-27: configuration integrate, difference, interpolate
    q1, _, _, _ = _random_state(model, B, seed=99, dtype=dtype)
    for cu_out, sm_out in zip(
        acuda.integrate_vjp(cb, q, v, dt, qn_bar),
        abatch.integrate_vjp(ws, q, v, dt, qn_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.difference_vjp(cb, q, q1, y_bar),
        abatch.difference_vjp(ws, q, q1, y_bar),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    cu_q0b, cu_q1b, cu_ab = acuda.interpolate_vjp(cb, q, q1, dtype(0.35), qn_bar)
    sm_q0b, sm_q1b, sm_ab = abatch.interpolate_vjp(ws, q, q1, dtype(0.35), qn_bar)
    np.testing.assert_allclose(cu_q0b, sm_q0b, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cu_q1b, sm_q1b, atol=atol, rtol=rtol)
    assert cu_ab.shape == sm_ab.shape
    np.testing.assert_allclose(cu_ab, sm_ab, atol=atol, rtol=rtol)
