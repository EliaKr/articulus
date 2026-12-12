"""Parity and finite-difference tests for:
1. Scalar center_of_mass_jvp(q, v[, a]), mass_matvec_jvp, inverse_mass_matvec_jvp,
   potential_energy_jvp, kinetic_energy_jvp (with and without mimic joints) vs FD & SIMD.
2. Public SIMD mass_matvec_jvp, inverse_mass_matvec_jvp, potential_energy_jvp, kinetic_energy_jvp
   (including tangent_group > 1).
3. All 29 newly added host-NumPy JVP wrappers in articulus.cuda against articulus.batch (SIMD)
   in both float32 and float64.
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
    v = (rng.standard_normal((batch, model.nv)) * 0.5).astype(dtype)
    a = (rng.standard_normal((batch, model.nv)) * 0.5).astype(dtype)
    tau = (rng.standard_normal((batch, model.nv)) * 0.5).astype(dtype)
    return q, v, a, tau


# ---------------------------------------------------------------------------
# 1. Scalar & SIMD COM motion JVP, mass/inv-mass matvec JVP, energy JVP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mimic", [False, True])
def test_scalar_and_simd_new_jvps(mimic):
    model, _, _ = _make_model(np.float64, mimic=mimic)
    B = 5
    nv = model.nv
    q, v, a, _ = _random_state(model, B, seed=303 + int(mimic))
    rng = np.random.default_rng(404)
    dq = rng.standard_normal((B, nv)) * 0.3
    dv = rng.standard_normal((B, nv)) * 0.3
    da = rng.standard_normal((B, nv)) * 0.3
    x = rng.standard_normal((B, nv)) * 0.4
    dx = rng.standard_normal((B, nv)) * 0.3

    eps = 1e-6
    qp = articulus.integrate(model, q[0], dq[0], eps)
    qm = articulus.integrate(model, q[0], dq[0], -eps)

    # Scalar COM(q, v) and COM(q, v, a) JVP vs finite differences
    (c, vc), (dc, dvc) = articulus.center_of_mass_jvp(model, q[0], v[0], dq[0], dv[0])
    cp, vcp = articulus.center_of_mass(model, qp, v[0] + eps * dv[0])
    cm, vcm = articulus.center_of_mass(model, qm, v[0] - eps * dv[0])
    np.testing.assert_allclose(dc, (cp - cm) / (2 * eps), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(dvc, (vcp - vcm) / (2 * eps), atol=1e-6, rtol=1e-6)

    (c3, vc3, ac3), (dc3, dvc3, dac3) = articulus.center_of_mass_jvp(
        model, q[0], v[0], a[0], dq[0], dv[0], da[0]
    )
    cp3, vcp3, acp3 = articulus.center_of_mass(model, qp, v[0] + eps * dv[0], a[0] + eps * da[0])
    cm3, vcm3, acm3 = articulus.center_of_mass(model, qm, v[0] - eps * dv[0], a[0] - eps * da[0])
    np.testing.assert_allclose(dc3, (cp3 - cm3) / (2 * eps), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(dvc3, (vcp3 - vcm3) / (2 * eps), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(dac3, (acp3 - acm3) / (2 * eps), atol=1e-6, rtol=1e-6)

    # Scalar mass_matvec_jvp and inverse_mass_matvec_jvp vs finite differences
    y, dy = articulus.mass_matvec_jvp(model, q[0], x[0], dq[0], dx[0])
    yp = articulus.mass_matvec(model, qp, x[0] + eps * dx[0])
    ym = articulus.mass_matvec(model, qm, x[0] - eps * dx[0])
    np.testing.assert_allclose(dy, (yp - ym) / (2 * eps), atol=1e-6, rtol=1e-6)

    z, dz = articulus.inverse_mass_matvec_jvp(model, q[0], x[0], dq[0], dx[0])
    zp = articulus.inverse_mass_matvec(model, qp, x[0] + eps * dx[0])
    zm = articulus.inverse_mass_matvec(model, qm, x[0] - eps * dx[0])
    np.testing.assert_allclose(dz, (zp - zm) / (2 * eps), atol=1e-6, rtol=1e-6)

    # Scalar potential_energy_jvp and kinetic_energy_jvp vs finite differences
    V, dV = articulus.potential_energy_jvp(model, q[0], dq[0])
    Vp = articulus.potential_energy(model, qp)
    Vm = articulus.potential_energy(model, qm)
    np.testing.assert_allclose(dV, (Vp - Vm) / (2 * eps), atol=1e-6, rtol=1e-6)

    T, dT = articulus.kinetic_energy_jvp(model, q[0], v[0], dq[0], dv[0])
    Tp = articulus.kinetic_energy(model, qp, v[0] + eps * dv[0])
    Tm = articulus.kinetic_energy(model, qm, v[0] - eps * dv[0])
    np.testing.assert_allclose(dT, (Tp - Tm) / (2 * eps), atol=1e-6, rtol=1e-6)

    # Public SIMD parity with scalar (single-tangent and tangent_group=3)
    ws = abatch.BatchWorkspace(model, B)
    sm_y, sm_dy = abatch.mass_matvec_jvp(ws, q, x, dq, dx)
    sm_z, sm_dz = abatch.inverse_mass_matvec_jvp(ws, q, x, dq, dx)
    sm_V, sm_dV = abatch.potential_energy_jvp(ws, q, dq)
    sm_T, sm_dT = abatch.kinetic_energy_jvp(ws, q, v, dq, dv)
    np.testing.assert_allclose(sm_y[0], y, atol=1e-12)
    np.testing.assert_allclose(sm_dy[0], dy, atol=1e-12)
    np.testing.assert_allclose(sm_z[0], z, atol=1e-12)
    np.testing.assert_allclose(sm_dz[0], dz, atol=1e-12)
    np.testing.assert_allclose(sm_V[0], V, atol=1e-12)
    np.testing.assert_allclose(sm_dV[0], dV, atol=1e-12)
    np.testing.assert_allclose(sm_T[0], T, atol=1e-12)
    np.testing.assert_allclose(sm_dT[0], dT, atol=1e-12)

    k = 3
    dq_g = rng.standard_normal((B * k, nv)) * 0.3
    dv_g = rng.standard_normal((B * k, nv)) * 0.3
    dx_g = rng.standard_normal((B * k, nv)) * 0.3
    gy, gdy = abatch.mass_matvec_jvp(ws, q, x, dq_g, dx_g, tangent_group=k)
    gz, gdz = abatch.inverse_mass_matvec_jvp(ws, q, x, dq_g, dx_g, tangent_group=k)
    gV, gdV = abatch.potential_energy_jvp(ws, q, dq_g, tangent_group=k)
    gT, gdT = abatch.kinetic_energy_jvp(ws, q, v, dq_g, dv_g, tangent_group=k)
    for r in range(B):
        for j in range(k):
            idx = r * k + j
            _, s_dy = articulus.mass_matvec_jvp(model, q[r], x[r], dq_g[idx], dx_g[idx])
            _, s_dz = articulus.inverse_mass_matvec_jvp(model, q[r], x[r], dq_g[idx], dx_g[idx])
            _, s_dV = articulus.potential_energy_jvp(model, q[r], dq_g[idx])
            _, s_dT = articulus.kinetic_energy_jvp(model, q[r], v[r], dq_g[idx], dv_g[idx])
            np.testing.assert_allclose(gdy[idx], s_dy, atol=1e-12)
            np.testing.assert_allclose(gdz[idx], s_dz, atol=1e-12)
            np.testing.assert_allclose(gdV[idx], s_dV, atol=1e-12)
            np.testing.assert_allclose(gdT[idx], s_dT, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. All 29 newly added host-NumPy JVP wrappers in articulus.cuda vs SIMD
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_numpy_jvp_wrappers_parity_with_simd(dtype):
    atol = 1e-4 if dtype == np.float32 else 1e-10
    rtol = 1e-4 if dtype == np.float32 else 1e-10

    model, frames, body_idx = _make_model(dtype=dtype, mimic=False)
    B = 6
    nv = model.nv
    q, v, a, tau = _random_state(model, B, seed=77, dtype=dtype)
    rng = np.random.default_rng(88)
    dq = (rng.standard_normal((B, nv)) * 0.3).astype(dtype)
    dv = (rng.standard_normal((B, nv)) * 0.3).astype(dtype)
    da = (rng.standard_normal((B, nv)) * 0.3).astype(dtype)
    dtau = (rng.standard_normal((B, nv)) * 0.3).astype(dtype)
    x = (rng.standard_normal((B, nv)) * 0.4).astype(dtype)
    dx = (rng.standard_normal((B, nv)) * 0.3).astype(dtype)
    f6 = rng.standard_normal((B, 6)).astype(dtype)
    df6 = rng.standard_normal((B, 6)).astype(dtype)

    ws = abatch.BatchWorkspace(model, B) if dtype == np.float64 else abatch.BatchWorkspace32(model, B)
    dm = acuda.DeviceModel(model) if dtype == np.float64 else acuda.DeviceModel32(model)
    cb = acuda.Batch(dm, model, B) if dtype == np.float64 else acuda.Batch32(dm, model, B)
    cb.upload(q=q, v=v, a=a, tau=tau)
    cb.upload_tangents(dq=dq, dv=dv, da=da, dtau=dtau)

    # 1-5: Kinematics & COM
    for cu_out, sm_out in zip(
        acuda.center_of_mass_jvp(cb), abatch.center_of_mass_jvp(ws, q, dq)
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    cu_p2, cu_d2 = acuda.center_of_mass_jvp(cb, velocity=True)
    sm_p2, sm_d2 = abatch.center_of_mass_jvp(ws, q, dq, v=v, dv=dv)
    for cu_out, sm_out in zip(cu_p2 + cu_d2, sm_p2 + sm_d2):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    cu_p3, cu_d3 = acuda.center_of_mass_jvp(cb, velocity=True, acceleration=True)
    sm_p3, sm_d3 = abatch.center_of_mass_jvp(ws, q, dq, v=v, a=a, dv=dv, da=da)
    for cu_out, sm_out in zip(cu_p3 + cu_d3, sm_p3 + sm_d3):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    for cu_out, sm_out in zip(
        acuda.center_of_mass_jacobian_jvp(cb),
        abatch.center_of_mass_jacobian_jvp(ws, q, dq),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    for cu_out, sm_out in zip(
        acuda.frame_kinematics_jvp(cb, frames, velocity=True, acceleration=True),
        abatch.frame_kinematics_jvp(ws, q, frames, dq, v=v, a=a, dv=dv, da=da),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.frame_jacobian_jvp(cb, frames[0]),
        abatch.frame_jacobian_jvp(ws, q, dq, frames[0]),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.body_jacobian_jvp(cb, body_idx),
        abatch.body_jacobian_jvp(ws, q, dq, body_idx),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    # 6-14: Dynamics, mass/inv-mass, energy, Coriolis
    for cu_out, sm_out in zip(
        acuda.nonlinear_effects_jvp(cb),
        abatch.nonlinear_effects_jvp(ws, q, v, dq, dv),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.generalized_gravity_jvp(cb),
        abatch.generalized_gravity_jvp(ws, q, dq),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, a=x)
    cb.upload_tangents(dq=dq, da=dx)
    for cu_out, sm_out in zip(
        acuda.mass_matvec_jvp(cb), abatch.mass_matvec_jvp(ws, q, x, dq, dx)
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, tau=x)
    cb.upload_tangents(dq=dq, dtau=dx)
    for cu_out, sm_out in zip(
        acuda.inverse_mass_matvec_jvp(cb), abatch.inverse_mass_matvec_jvp(ws, q, x, dq, dx)
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, v=v, a=a, tau=tau)
    cb.upload_tangents(dq=dq, dv=dv, da=da, dtau=dtau)
    cu_V, cu_dV = acuda.potential_energy_jvp(cb, dq)
    sm_V, sm_dV = abatch.potential_energy_jvp(ws, q, dq)
    np.testing.assert_allclose(cu_V.ravel(), sm_V, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cu_dV.ravel(), sm_dV, atol=atol, rtol=rtol)

    cu_T, cu_dT = acuda.kinetic_energy_jvp(cb, dq, dv)
    sm_T, sm_dT = abatch.kinetic_energy_jvp(ws, q, v, dq, dv)
    np.testing.assert_allclose(cu_T.ravel(), sm_T, atol=atol, rtol=rtol)
    np.testing.assert_allclose(cu_dT.ravel(), sm_dT, atol=atol, rtol=rtol)

    for cu_out, sm_out in zip(
        acuda.coriolis_matrix_jvp(cb),
        abatch.coriolis_matrix_jvp(ws, q, v, dq, dv),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, v=v, a=x)
    cb.upload_tangents(dq=dq, dv=dv, da=dx)
    for cu_out, sm_out in zip(
        acuda.coriolis_matvec_jvp(cb),
        abatch.coriolis_matvec_jvp(ws, q, v, x, dq, dv, dx),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.coriolis_transpose_matvec_jvp(cb),
        abatch.coriolis_transpose_matvec_jvp(ws, q, v, x, dq, dv, dx),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    # 15-22: All 8 centroidal JVPs
    cb.upload(q=q, v=v, a=a)
    cb.upload_tangents(dq=dq, dv=dv, da=da)
    for cu_out, sm_out in zip(
        acuda.centroidal_momentum_jvp(cb),
        abatch.centroidal_momentum_jvp(ws, q, v, dq, dv),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_momentum_time_variation_jvp(cb),
        abatch.centroidal_momentum_time_variation_jvp(ws, q, v, a, dq, dv, da),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_jvp(cb),
        abatch.centroidal_map_jvp(ws, q, dq),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    cu_mp, cu_md = acuda.centroidal_map_jvp(cb, velocity=True)
    sm_mp, sm_md = abatch.centroidal_map_jvp(ws, q, dq, v=v, dv=dv)
    for cu_out, sm_out in zip(cu_mp + cu_md, sm_mp + sm_md):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_time_variation_jvp(cb),
        abatch.centroidal_map_time_variation_jvp(ws, q, v, dq, dv),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    cb.upload(q=q, v=v, a=x)
    cb.upload_tangents(dq=dq, dv=dv, da=dx)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_matvec_jvp(cb),
        abatch.centroidal_map_matvec_jvp(ws, q, x, dq, dx),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_transpose_matvec_jvp(cb, f6, df6),
        abatch.centroidal_map_transpose_matvec_jvp(ws, q, dq, f6, df6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_time_variation_matvec_jvp(cb),
        abatch.centroidal_map_time_variation_matvec_jvp(ws, q, v, x, dq, dv, dx),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.centroidal_map_time_variation_transpose_matvec_jvp(cb, f6, df6),
        abatch.centroidal_map_time_variation_transpose_matvec_jvp(ws, q, v, dq, dv, f6, df6),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    # 23-26: step, constrained_aba, impulse_dynamics, constrained_step
    dt = dtype(0.01)
    cb.upload(q=q, v=v, tau=tau)
    cb.upload_tangents(dq=dq, dv=dv, dtau=dtau)
    for cu_out, sm_out in zip(
        acuda.step_jvp(cb, dt),
        abatch.step_jvp(ws, q, v, tau, dq, dv, dtau, dt),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)

    ContactSet = articulus.ContactSet if dtype == np.float64 else articulus.ContactSet32
    contacts = ContactSet(
        model, [("ee1", articulus.ContactKind.POINT, articulus.ReferenceFrame.LOCAL_WORLD_ALIGNED)]
    )
    cb.upload_contacts(contacts)
    c_settings = articulus.ConstraintSettings(solver=articulus.ConstraintSolver.DIRECT, mu=1e-2)
    c_atol = 5e-3 if dtype == np.float32 else 1e-7
    c_rtol = 5e-3 if dtype == np.float32 else 1e-7
    for cu_out, sm_out in zip(
        acuda.constrained_aba_jvp(cb, settings=c_settings),
        abatch.constrained_aba_jvp(ws, contacts, q, v, tau, dq, dv, dtau, settings=c_settings),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=c_atol, rtol=c_rtol)
    for cu_out, sm_out in zip(
        acuda.impulse_dynamics_jvp(cb, restitution=dtype(0.2), settings=c_settings),
        abatch.impulse_dynamics_jvp(ws, contacts, q, v, dq, dv, restitution=dtype(0.2), settings=c_settings),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=c_atol, rtol=c_rtol)
    for cu_out, sm_out in zip(
        acuda.constrained_step_jvp(cb, dt, settings=c_settings),
        abatch.constrained_step_jvp(ws, contacts, q, v, tau, dq, dv, dtau, dt, settings=c_settings),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=c_atol, rtol=c_rtol)

    # 27-29: configuration integrate, difference, interpolate
    q1, _, _, _ = _random_state(model, B, seed=99, dtype=dtype)
    for cu_out, sm_out in zip(
        acuda.integrate_jvp(cb, q, v, dt, dq, dv),
        abatch.integrate_jvp(ws, q, v, dt, dq, dv),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.difference_jvp(cb, q, q1, dq, dv),
        abatch.difference_jvp(ws, q, q1, dq, dv),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
    for cu_out, sm_out in zip(
        acuda.interpolate_jvp(cb, q, q1, dtype(0.35), dq, dv, dtype(0.1)),
        abatch.interpolate_jvp(ws, q, q1, dtype(0.35), dq, dv, dtype(0.1)),
    ):
        np.testing.assert_allclose(cu_out, sm_out, atol=atol, rtol=rtol)
