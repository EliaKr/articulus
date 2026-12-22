import numpy as np
import pytest

import articulus as arti
from conftest import TREES, make_tree, random_state, needs_validation


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_dynamics_identities(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    q, v, a = random_state(model, seed)
    tau = arti.rnea(model, q, v, a)
    np.testing.assert_allclose(arti.aba(model, q, v, tau), a, atol=1e-8)
    mass = arti.crba(model, q)
    np.testing.assert_allclose(mass, mass.T, atol=1e-10)
    np.testing.assert_allclose(arti.inverse_mass_matrix(model, q) @ mass, np.eye(model.nv), atol=1e-8)
    # tau = M a + h(q, v): linear in a.
    bias = arti.rnea(model, q, v, np.zeros(model.nv))
    np.testing.assert_allclose(tau, mass @ a + bias, atol=1e-8)
    forces = np.random.default_rng(seed).uniform(-1, 1, (model.num_bodies, 6))
    tau_ext = arti.rnea(model, q, v, a, external_forces=forces)
    np.testing.assert_allclose(arti.aba(model, q, v, tau_ext, external_forces=forces), a, atol=1e-8)


@pytest.mark.parametrize("seed,floating,mimic", TREES[:6])
def test_derivatives_match_finite_differences(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    q, v, a = random_state(model, seed)
    h = 1e-6
    dq, dv = arti.rnea_derivatives(model, q, v, a)
    fd_dq = np.empty_like(dq)
    fd_dv = np.empty_like(dv)
    for k in range(model.nv):
        e = np.zeros(model.nv)
        e[k] = 1.0
        fd_dq[:, k] = (arti.rnea(model, arti.integrate(model, q, e, h), v, a)
                       - arti.rnea(model, arti.integrate(model, q, e, -h), v, a)) / (2 * h)
        fd_dv[:, k] = (arti.rnea(model, q, v + h * e, a) - arti.rnea(model, q, v - h * e, a)) / (2 * h)
    np.testing.assert_allclose(dq, fd_dq, atol=1e-5)
    np.testing.assert_allclose(dv, fd_dv, atol=1e-5)
    tau = arti.rnea(model, q, v, a)
    ddq, ddv, ddtau, acc = arti.aba_derivatives(model, q, v, tau)
    np.testing.assert_allclose(acc, a, atol=1e-8)
    np.testing.assert_allclose(ddtau, arti.inverse_mass_matrix(model, q), atol=1e-8)
    fd = np.empty_like(ddq)
    for k in range(model.nv):
        e = np.zeros(model.nv)
        e[k] = 1.0
        fd[:, k] = (arti.aba(model, arti.integrate(model, q, e, h), v, tau)
                    - arti.aba(model, arti.integrate(model, q, e, -h), v, tau)) / (2 * h)
    np.testing.assert_allclose(ddq, fd, atol=1e-5)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_jvp_vjp_match_primals_and_adjoint_identity(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    q, v, a = random_state(model, seed)
    tau = arti.rnea(model, q, v, a)
    rng = np.random.default_rng(seed + 1000)
    dq, dv, da, dtau = [rng.uniform(-1, 1, model.nv) for _ in range(4)]

    # rnea_jvp/aba_jvp: primal output matches the plain algorithm.
    tau_jvp, dtau_jvp = arti.rnea_jvp(model, q, v, a, dq, dv, da)
    np.testing.assert_allclose(tau_jvp, tau, atol=1e-10)
    a_jvp, da_jvp = arti.aba_jvp(model, q, v, tau, dq, dv, dtau)
    np.testing.assert_allclose(a_jvp, arti.aba(model, q, v, tau), atol=1e-8)

    # mass_matvec/inverse_mass_matvec: M(q) @ x and M(q)^-1 @ x without assembling the matrix.
    mass = arti.crba(model, q)
    minv = arti.inverse_mass_matrix(model, q)
    np.testing.assert_allclose(arti.mass_matvec(model, q, da), mass @ da, atol=1e-8)
    np.testing.assert_allclose(arti.inverse_mass_matvec(model, q, dtau), minv @ dtau, atol=1e-8)

    # rnea_vjp/aba_vjp: primal matches, and the adjoint identity holds exactly against
    # the JVPs above (bar . d(output) == sum of bar . d(input) for every tangent direction).
    tau_bar = rng.uniform(-1, 1, model.nv)
    tau_vjp, q_bar, v_bar, a_bar = arti.rnea_vjp(model, q, v, a, tau_bar)
    np.testing.assert_allclose(tau_vjp, tau, atol=1e-10)
    lhs = tau_bar @ dtau_jvp
    rhs = q_bar @ dq + v_bar @ dv + a_bar @ da
    assert lhs == pytest.approx(rhs, abs=1e-8)

    a_bar_in = rng.uniform(-1, 1, model.nv)
    a_vjp, tau_bar2, q_bar2, v_bar2 = arti.aba_vjp(model, q, v, tau, a_bar_in)
    np.testing.assert_allclose(a_vjp, arti.aba(model, q, v, tau), atol=1e-8)
    lhs2 = a_bar_in @ da_jvp
    rhs2 = q_bar2 @ dq + v_bar2 @ dv + tau_bar2 @ dtau
    assert lhs2 == pytest.approx(rhs2, abs=1e-8)

    # mass_matvec_vjp/inverse_mass_matvec_vjp: primal matches mass_matvec/inverse_mass_matvec, and (since there is no dense
    # dM(q)/dq oracle to contract against) the adjoint identity is checked against a finite
    # difference of mass_matvec/inverse_mass_matvec themselves.
    y_bar = rng.uniform(-1, 1, model.nv)
    y, qb, xb = arti.mass_matvec_vjp(model, q, da, y_bar)
    np.testing.assert_allclose(y, arti.mass_matvec(model, q, da), atol=1e-10)
    h = 1e-6
    dmx = (arti.mass_matvec(model, arti.integrate(model, q, dq, h), da + h * dtau)
           - arti.mass_matvec(model, arti.integrate(model, q, dq, -h), da - h * dtau)) / (2 * h)
    assert y_bar @ dmx == pytest.approx(qb @ dq + xb @ dtau, abs=1e-4)

    z, qbz, xbz = arti.inverse_mass_matvec_vjp(model, q, da, y_bar)
    np.testing.assert_allclose(z, arti.inverse_mass_matvec(model, q, da), atol=1e-10)
    dz = (arti.inverse_mass_matvec(model, arti.integrate(model, q, dq, h), da + h * dtau)
          - arti.inverse_mass_matvec(model, arti.integrate(model, q, dq, -h), da - h * dtau)) / (2 * h)
    assert y_bar @ dz == pytest.approx(qbz @ dq + xbz @ dtau, abs=1e-4)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_kinematics_jacobians_and_com(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    q, v, a = random_state(model, seed)
    last = model.num_bodies - 1
    poses = arti.forward_kinematics(model, q)
    assert poses.shape == (model.num_bodies, 4, 4)
    np.testing.assert_allclose(poses[:, 3], [[0, 0, 0, 1]] * model.num_bodies)
    poses_out = np.empty_like(poses)
    assert arti.forward_kinematics(model, q, out=poses_out) is poses_out
    np.testing.assert_allclose(poses_out, poses)
    body_poses, frame_poses = arti.forward_frame_kinematics(model, q)
    np.testing.assert_allclose(body_poses, poses)
    assert frame_poses.shape == (1, 4, 4)
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD):
        velocity_out = np.empty((model.num_bodies, 6))
        assert arti.forward_velocities(model, q, v, reference, out=velocity_out) is velocity_out
        velocity = velocity_out[last]
        np.testing.assert_allclose(velocity_out, arti.forward_velocities(model, q, v, reference))
        jacobian = arti.body_jacobian(model, q, last, reference)
        np.testing.assert_allclose(jacobian @ v, velocity, atol=1e-9)
        frame_velocity = arti.forward_frame_velocities(model, q, v, reference)[1][0]
        np.testing.assert_allclose(arti.frame_jacobian(model, q, 0, reference) @ v, frame_velocity, atol=1e-9)
        # J a + dJ v is the derivative of the velocity (checked against a finite difference of J).
        h = 1e-6
        dj = arti.body_jacobian_time_derivative(model, q, v, last, reference)
        fd = (arti.body_jacobian(model, arti.integrate(model, q, v, h), last, reference)
              - arti.body_jacobian(model, arti.integrate(model, q, v, -h), last, reference)) / (2 * h)
        np.testing.assert_allclose(dj, fd, atol=1e-5)
        fdj = arti.frame_jacobian_time_derivative(model, q, v, 0, reference)
        fdf = (arti.frame_jacobian(model, arti.integrate(model, q, v, h), 0, reference)
               - arti.frame_jacobian(model, arti.integrate(model, q, v, -h), 0, reference)) / (2 * h)
        np.testing.assert_allclose(fdj, fdf, atol=1e-5)
        b_dv_dq, b_dv_dv = arti.body_velocity_derivatives(model, q, v, last, reference)
        f_dv_dq, f_dv_dv = arti.frame_velocity_derivatives(model, q, v, 0, reference)
        np.testing.assert_allclose(b_dv_dv, jacobian, atol=1e-12)
        np.testing.assert_allclose(f_dv_dv, arti.frame_jacobian(model, q, 0, reference), atol=1e-12)
        np.testing.assert_allclose(b_dv_dq @ v, dj @ v, atol=1e-10)
        np.testing.assert_allclose(f_dv_dq @ v, fdj @ v, atol=1e-10)
    acceleration_out = np.empty((model.num_bodies, 6))
    assert arti.forward_accelerations(model, q, v, a, out=acceleration_out) is acceleration_out
    acceleration = acceleration_out[last]
    np.testing.assert_allclose(acceleration_out, arti.forward_accelerations(model, q, v, a))
    np.testing.assert_allclose(arti.body_jacobian(model, q, last) @ a
                               + arti.body_jacobian_time_derivative(model, q, v, last) @ v, acceleration, atol=1e-8)

    com, vcom, acom = arti.center_of_mass(model, q, v, a)
    j = arti.center_of_mass_jacobian(model, q)
    dj = arti.center_of_mass_jacobian_time_derivative(model, q, v)
    assert j.shape == (3, model.nv)
    np.testing.assert_allclose(j @ v, vcom, atol=1e-9)
    np.testing.assert_allclose(j @ a + dj @ v, acom, atol=1e-8)
    np.testing.assert_allclose(arti.center_of_mass(model, q), com)
    assert len(arti.center_of_mass(model, q, v)) == 2
    masses = sum(model.inertia(i).mass for i in range(1, model.num_bodies))
    assert arti.total_mass(model) == pytest.approx(masses)
    h = 1e-6
    np.testing.assert_allclose(
        (arti.center_of_mass(model, arti.integrate(model, q, v, h)) - arti.center_of_mass(model, arti.integrate(model, q, v, -h))) / (2 * h),
        vcom, atol=1e-6)


def test_configuration_operations():
    model = make_tree(4, floating=True, mimic=False)
    q0 = arti.random_configuration(model, seed=1)
    q1 = arti.random_configuration(model, seed=2)
    assert arti.is_configuration_valid(model, q0)
    assert not arti.is_configuration_valid(model, q0 * 3.0 + 1.0)
    d = arti.difference(model, q0, q1)
    np.testing.assert_allclose(arti.integrate(model, q0, d, 1.0), q1, atol=1e-9)
    assert arti.distance(model, q0, q1) == pytest.approx(np.linalg.norm(d), rel=1e-9)
    mid = arti.interpolate(model, q0, q1, 0.5)
    assert arti.is_configuration_valid(model, mid)
    np.testing.assert_allclose(arti.interpolate(model, q0, q1, 0.0), q0, atol=1e-12)
    assert arti.neutral(model).shape == (model.nq,) and not arti.zero(model).any() is False
    np.testing.assert_array_equal(arti.random_configuration(model, seed=5), arti.random_configuration(model, seed=5))


def test_out_argument_and_workspace():
    model = make_tree(1, mimic=False)
    q, v, a = random_state(model)
    out = np.empty(model.nv)
    assert arti.rnea(model, q, v, a, out=out) is out
    np.testing.assert_allclose(out, arti.rnea(model, q, v, a))
    jac = np.empty((6, model.nv), order="F")
    assert arti.body_jacobian(model, q, 1, out=jac) is jac
    with pytest.raises(ValueError):
        arti.body_jacobian(model, q, 1, out=np.empty((6, model.nv)))  # C order: wrong layout
    with pytest.raises(ValueError):
        arti.rnea(model, q, v, a, out=np.empty(model.nv, dtype=np.float32))
    workspace = arti.Workspace(model)
    np.testing.assert_allclose(arti.crba(model, q, workspace=workspace), arti.crba(model, q))
    assert jac.flags["F_CONTIGUOUS"] and arti.body_jacobian(model, q, 1).flags["F_CONTIGUOUS"]


def test_argument_conversion_errors():
    """Core numerical bindings follow C++ size rules; this test covers argument conversion."""
    model = make_tree(1, mimic=False)
    q, v, a = random_state(model)
    with pytest.raises(ValueError):
        arti.center_of_mass(model, q, a=a)  # a without v: no such overload
    with pytest.raises(TypeError):
        arti.rnea(model, [0.0] * model.nq, v, a)  # lists are not arrays
    with pytest.raises(ValueError):
        arti.rnea(model, q, v, a, out=np.empty(model.nv, dtype=np.float32))  # wrong dtype for a float64 model


@needs_validation
def test_aba_reports_a_non_positive_inertia():
    model = arti.Model()
    model.add_root()
    model.add_body("massless", 0, arti.Joint.revolute(np.array([0, 0, 1.0])), np.eye(4))
    with pytest.raises(ValueError):
        arti.aba(model, np.zeros(1), np.zeros(1), np.zeros(1))


@pytest.mark.parametrize("seed,floating,mimic", TREES[:4])
def test_float32_agrees_with_float64(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    single = model.to_float32()
    q, v, a = random_state(model, seed)
    q32, v32, a32 = q.astype(np.float32), v.astype(np.float32), a.astype(np.float32)
    tau = arti.rnea(model, q, v, a)
    tau32 = arti.rnea(single, q32, v32, a32)
    assert tau32.dtype == np.float32
    np.testing.assert_allclose(tau32, tau, rtol=2e-3, atol=2e-3)
    assert arti.crba(single, q32).dtype == np.float32
    assert arti.body_jacobian(single, q32, 1).dtype == np.float32
    # float64 arrays into a float32 model are converted.
    np.testing.assert_allclose(arti.rnea(single, q, v, a), tau32, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("seed,floating,mimic", TREES[:6])
def test_cached_jacobians_and_derivatives(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    q, v, a = random_state(model, seed)
    last = model.num_bodies - 1
    ws = arti.Workspace(model)
    assert not (ws.has_body_poses or ws.has_jacobians or ws.has_jacobian_rates)

    if arti.has_runtime_validation:  # a query without its state fails (a library check)
        with pytest.raises(RuntimeError):
            arti.body_jacobian(model, last, workspace=ws)
        with pytest.raises(RuntimeError):
            arti.compute_jacobians(model, workspace=ws)

    arti.forward_kinematics(model, q, workspace=ws)
    assert ws.has_body_poses and not ws.has_jacobians
    arti.compute_jacobians(model, workspace=ws)          # cache from the poses already there
    assert ws.has_jacobians
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD):
        np.testing.assert_allclose(arti.body_jacobian(model, last, reference, workspace=ws),
                                   arti.body_jacobian(model, q, last, reference), atol=1e-12)
        np.testing.assert_allclose(arti.frame_jacobian(model, 0, reference, workspace=ws),
                                   arti.frame_jacobian(model, q, 0, reference), atol=1e-12)
    np.testing.assert_allclose(arti.center_of_mass_jacobian(model, workspace=ws), arti.center_of_mass_jacobian(model, q), atol=1e-12)
    out = np.empty((6, model.nv), order="F")
    assert arti.body_jacobian(model, last, workspace=ws, out=out) is out
    arti.compute_jacobians(model, q, workspace=ws)         # the q overload

    # Time derivatives: the poses alone are not enough.
    if arti.has_runtime_validation:  # a library check, compiled out otherwise
        with pytest.raises(RuntimeError):
            arti.body_jacobian_time_derivative(model, last, workspace=ws)
        with pytest.raises(RuntimeError):
            arti.compute_jacobians_time_derivative(model, workspace=ws)
    arti.forward_velocities(model, q, v, workspace=ws)
    assert ws.has_body_velocities and not ws.has_jacobian_rates
    arti.compute_jacobians_time_derivative(model, workspace=ws)
    assert ws.has_jacobians and ws.has_jacobian_rates
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD):
        np.testing.assert_allclose(arti.body_jacobian_time_derivative(model, last, reference, workspace=ws),
                                   arti.body_jacobian_time_derivative(model, q, v, last, reference), atol=1e-11)
        np.testing.assert_allclose(arti.frame_jacobian_time_derivative(model, 0, reference, workspace=ws),
                                   arti.frame_jacobian_time_derivative(model, q, v, 0, reference), atol=1e-11)
    np.testing.assert_allclose(arti.center_of_mass_jacobian_time_derivative(model, workspace=ws),
                               arti.center_of_mass_jacobian_time_derivative(model, q, v), atol=1e-11)

    # New velocities invalidate both caches; the next query uses them, not the stale rates.
    v2 = -0.5 * v
    arti.forward_velocities(model, q, v2, workspace=ws)
    assert not ws.has_jacobian_rates and not ws.has_jacobians
    np.testing.assert_allclose(arti.body_jacobian_time_derivative(model, last, workspace=ws),
                               arti.body_jacobian_time_derivative(model, q, v2, last), atol=1e-11)
    arti.compute_jacobians_time_derivative(model, q, v2, workspace=ws)     # the (q, v) overload
    assert ws.has_jacobian_rates
    np.testing.assert_allclose(arti.frame_jacobian_time_derivative(model, 0, workspace=ws),
                               arti.frame_jacobian_time_derivative(model, q, v2, 0), atol=1e-11)


def test_cached_functions_use_the_default_workspace():
    model = make_tree(2, mimic=False)
    q, v, _ = random_state(model)
    last = model.num_bodies - 1
    arti.forward_velocities(model, q, v)                    # fills the model's default workspace
    arti.compute_jacobians_time_derivative(model)
    np.testing.assert_allclose(arti.body_jacobian_time_derivative(model, last),
                               arti.body_jacobian_time_derivative(model, q, v, last), atol=1e-11)
    single = model.to_float32()
    q32, v32 = q.astype(np.float32), v.astype(np.float32)
    arti.forward_velocities(single, q32, v32)
    arti.compute_jacobians_time_derivative(single)
    assert arti.body_jacobian_time_derivative(single, last).dtype == np.float32


def test_inputs_are_read_in_place_or_converted():
    """C-contiguous arrays of the model's dtype are read in place (the fast path); other dtypes, strided views and
    read-only arrays give the same answer; lists are rejected."""
    model = make_tree(1, mimic=False)
    q, v, a = random_state(model)
    reference = arti.rnea(model, q, v, a)
    np.testing.assert_allclose(arti.rnea(model, q.astype(np.float32), v, a), reference, rtol=1e-4, atol=1e-4)   # converted
    padded = np.zeros(2 * model.nq)
    padded[::2] = q
    np.testing.assert_allclose(arti.rnea(model, padded[::2], v, a), reference)             # strided view: copied
    frozen = q.copy()
    frozen.flags.writeable = False
    np.testing.assert_allclose(arti.rnea(model, frozen, v, a), reference)                  # read-only is fine
    np.testing.assert_allclose(arti.rnea(model, memoryview(q), v, a), reference)            # any buffer of doubles
    with pytest.raises(TypeError):
        arti.rnea(model, q.tolist(), v, a)
    out = np.empty(model.nv)
    assert arti.rnea(model, q, v, a, out=out) is out
    np.testing.assert_allclose(out, reference)
    strided_out = np.empty(2 * model.nv)[::2]
    with pytest.raises(ValueError):
        arti.rnea(model, q, v, a, out=strided_out)   # an output must be contiguous: it is written in place
