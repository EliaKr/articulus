import numpy as np
import pytest

import articulus as arti

K, R = arti.ContactKind, arti.ReferenceFrame
S = arti.ConstraintSolver


def chain(count=6):
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(count):
        axis = [np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])][i % 3]
        model.add_body(f"link{i}", model.num_bodies - 1, arti.Joint.revolute(axis), placement, inertia)
    tip = np.eye(4)
    tip[:3, 3] = [0.1, -0.05, 0.08]
    model.add_frame("tip", model.num_bodies - 1, tip)
    return model, arti.ContactSet(model, [("tip", K.POINT, R.LOCAL)])


def legged():
    """A floating base with two three-joint legs, a point contact on each foot."""
    model = arti.Model()
    base = model.add_free_floating_base("base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    inertia = arti.Inertia(0.4, np.array([0.0, 0, -0.05]), np.eye(3) * 0.01)
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 1.0, 0])]
    for side in (1.0, -1.0):
        parent = base
        for j, axis in enumerate(axes):
            placement = np.eye(4)
            placement[:3, 3] = [0.1, 0.08 * side, 0.0] if j == 0 else [0.0, 0.0, -0.15]
            parent = model.add_body(f"leg{side:+.0f}_{j}", parent, arti.Joint.revolute(axis), placement, inertia)
        foot = np.eye(4)
        foot[:3, 3] = [0.0, 0.0, -0.15]
        model.add_frame(f"foot{side:+.0f}", parent, foot)
    contacts = arti.ContactSet(model, [("foot+1", K.POINT, R.LOCAL_WORLD_ALIGNED), ("foot-1", K.POINT, R.WORLD)])
    return model, contacts


MODELS = [chain, legged]


def state(model, seed):
    rng = np.random.default_rng(seed)
    q = arti.random_configuration(model, seed=seed)
    return q, rng.uniform(-1, 1, model.nv), rng.uniform(-1, 1, model.nv)


def references(model, contacts, q, seed):
    """Each contact's placement at q, moved a little: a quaternion (w, x, y, z) and a position, as a
    free-flyer configuration."""
    rng = np.random.default_rng(seed)
    values = []
    frames = [frame for frame, _, _ in contacts.contacts]
    for pose in arti.frame_kinematics(model, q, frames)[0]:
        rotation = pose[:9].reshape(3, 3)
        values.append(np.concatenate([quaternion(rotation), pose[9:] + rng.uniform(-0.01, 0.01, 3)]))
    return np.concatenate(values)


def quaternion(rotation):
    w = np.sqrt(max(0.0, 1.0 + np.trace(rotation))) / 2.0
    x = (rotation[2, 1] - rotation[1, 2]) / (4.0 * w)
    y = (rotation[0, 2] - rotation[2, 0]) / (4.0 * w)
    z = (rotation[1, 0] - rotation[0, 1]) / (4.0 * w)
    return np.array([w, x, y, z])


def settings_of(solver, baumgarte=False):
    return arti.ConstraintSettings(solver=solver, Kp=4.0 if baumgarte else 0.0, Kd=2.0 if baumgarte else 0.0)


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_solution_satisfies_the_equations(make, solver):
    model, contacts = make()
    q, v, tau = state(model, 3)
    a, lam, result = arti.constrained_aba(model, contacts, q, v, tau, settings=settings_of(solver))
    assert result.residual < 1e-9 and result.iterations <= 50
    np.testing.assert_allclose(arti.rnea(model, q, v, a, contacts=contacts, contact_forces=lam), tau, atol=1e-8)
    np.testing.assert_allclose(arti.contact_acceleration(model, contacts, q, v, a), 0.0, atol=1e-8)
    # The Baumgarte terms against references: each point contact's acceleration is
    # -(Kd Jc v + Kp e), e its position error in its coordinates.
    refs = references(model, contacts, q, 4)
    s = settings_of(solver, True)
    a, lam, _ = arti.constrained_aba(model, contacts, q, v, tau, settings=s, references=refs)
    np.testing.assert_allclose(arti.rnea(model, q, v, a, contacts=contacts, contact_forces=lam), tau, atol=1e-8)
    frames = [frame for frame, _, _ in contacts.contacts]
    poses = arti.frame_kinematics(model, q, frames)[0]
    error = []
    for (_, _, reference), pose, c in zip(contacts.contacts, poses, range(len(frames))):
        d = pose[9:] - refs[7 * c + 4:7 * c + 7]
        error.append(pose[:9].reshape(3, 3).T @ d if reference == R.LOCAL else d)
    gamma = s.Kd * (arti.contact_jacobian(model, contacts, q) @ v) + s.Kp * np.concatenate(error)
    np.testing.assert_allclose(arti.contact_acceleration(model, contacts, q, v, a), -gamma, atol=1e-8)
    # The impulses stop the contacts.
    v_plus, impulse, _ = arti.impulse_dynamics(model, contacts, q, v, settings=settings_of(solver))
    Jc = arti.contact_jacobian(model, contacts, q)
    np.testing.assert_allclose(Jc @ v_plus, 0.0, atol=1e-8)
    M = arti.crba(model, q)
    np.testing.assert_allclose(M @ (v_plus - v), Jc.T @ impulse, atol=1e-8)
    # Delassus.
    G = arti.delassus(model, contacts, q, damping=0.1)
    np.testing.assert_allclose(G, Jc @ np.linalg.solve(M, Jc.T) + 0.1 * np.eye(len(G)), atol=1e-10)


@pytest.mark.parametrize("make", MODELS)
def test_solvers_agree(make):
    model, contacts = make()
    q, v, tau = state(model, 5)
    recursive = arti.constrained_aba(model, contacts, q, v, tau)
    direct = arti.constrained_aba(model, contacts, q, v, tau, settings=arti.ConstraintSettings(solver=S.DIRECT, mu=0.0))
    for x, y in zip(recursive[:2], direct[:2]):
        np.testing.assert_allclose(x, y, atol=1e-8)


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-6 * max(1.0, np.abs(y).max()))


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("solver", [S.RECURSIVE, S.DIRECT])
def test_derivatives(make, solver):
    model, contacts = make()
    q, v, tau = state(model, 7)
    rng = np.random.default_rng(8)
    dq, dv, dtau, a_bar = (rng.uniform(-1, 1, model.nv) for _ in range(4))
    lam_bar = rng.uniform(-1, 1, contacts.force_dimension)
    s, refs = settings_of(solver, True), references(model, contacts, q, 9)
    kw = dict(settings=s, references=refs)

    def solve(t):
        return arti.constrained_aba(model, contacts, arti.integrate(model, q, dq, t), v + t * dv, tau + t * dtau, **kw)

    # Central differences of the solve: its tolerance over h and h^2 bound their error.
    h = 1e-4
    a, lam, da, dlam, _ = arti.constrained_aba_jvp(model, contacts, q, v, tau, dq, dv, dtau, **kw)
    plus, minus = solve(h), solve(-h)
    close(da, (plus[0] - minus[0]) / (2 * h))
    close(dlam, (plus[1] - minus[1]) / (2 * h))
    _, _, q_bar, v_bar, tau_bar, _ = arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar, lambda_bar=lam_bar, **kw)
    np.testing.assert_allclose(a_bar @ da + lam_bar @ dlam, q_bar @ dq + v_bar @ dv + tau_bar @ dtau, rtol=1e-9)
    dense = arti.constrained_aba_derivatives(model, contacts, q, v, tau, **kw)
    np.testing.assert_allclose(dense[0] @ dq + dense[1] @ dv + dense[2] @ dtau, da, atol=1e-8)
    np.testing.assert_allclose(dense[3] @ dq + dense[4] @ dv + dense[5] @ dtau, dlam, atol=1e-8)
    np.testing.assert_allclose(dense[6], a, atol=1e-12)

    # The impulses.
    kw = dict(settings=s, restitution=0.4)
    v_plus, impulse, dv_plus, dimpulse, _ = arti.impulse_dynamics_jvp(model, contacts, q, v, dq, dv, **kw)
    plus = arti.impulse_dynamics(model, contacts, arti.integrate(model, q, dq, h), v + h * dv, **kw)
    minus = arti.impulse_dynamics(model, contacts, arti.integrate(model, q, dq, -h), v - h * dv, **kw)
    close(dv_plus, (plus[0] - minus[0]) / (2 * h))
    close(dimpulse, (plus[1] - minus[1]) / (2 * h))
    _, _, q_bar, v_bar, _ = arti.impulse_dynamics_vjp(model, contacts, q, v, a_bar, impulse_bar=lam_bar, **kw)
    np.testing.assert_allclose(a_bar @ dv_plus + lam_bar @ dimpulse, q_bar @ dq + v_bar @ dv, rtol=1e-9)
    dense = arti.impulse_dynamics_derivatives(model, contacts, q, v, **kw)
    np.testing.assert_allclose(dense[0] @ dq + dense[1] @ dv, dv_plus, atol=1e-8)
    np.testing.assert_allclose(dense[2] @ dq + dense[3] @ dv, dimpulse, atol=1e-8)


def per_robot(function, *arrays):
    return np.stack([function(*(x[:, i] for x in arrays)) for i in range(arrays[0].shape[1])], axis=-1)


@pytest.mark.parametrize("make", MODELS)
def test_batch_matches_scalar(make):
    model, contacts = make()
    count = 7
    rng = np.random.default_rng(11)
    q = np.stack([arti.random_configuration(model, seed=20 + i) for i in range(count)], axis=1)
    v, tau, dq, dv, dtau, a_bar = (rng.uniform(-1, 1, (model.nv, count)) for _ in range(6))
    lam_bar = rng.uniform(-1, 1, (contacts.force_dimension, count))
    refs = np.stack([references(model, contacts, q[:, i], 30 + i) for i in range(count)], axis=1)
    s = settings_of(S.RECURSIVE, True)
    ws = arti.batch.BatchWorkspace(model, count)

    def scalar(index, function, *arrays):
        return per_robot(lambda *x: function(*x)[index], *arrays)

    got = arti.batch.constrained_aba(ws, contacts, q, v, tau, settings=s, references=refs)
    assert got[2].residual < 1e-9
    for k in range(2):
        np.testing.assert_allclose(got[k], scalar(k, lambda q, v, t, r: arti.constrained_aba(
            model, contacts, q, v, t, settings=s, references=r), q, v, tau, refs), atol=1e-9)
    got = arti.batch.constrained_aba_jvp(ws, contacts, q, v, tau, dq, dv, dtau, settings=s, references=refs)
    for k in range(4):
        np.testing.assert_allclose(got[k], scalar(k, lambda *x: arti.constrained_aba_jvp(
            model, contacts, *x[:6], settings=s, references=x[6]), q, v, tau, dq, dv, dtau, refs), atol=1e-8)
    got = arti.batch.constrained_aba_vjp(ws, contacts, q, v, tau, a_bar, lambda_bar=lam_bar, settings=s, references=refs)
    for k in range(5):
        np.testing.assert_allclose(got[k], scalar(k, lambda *x: arti.constrained_aba_vjp(
            model, contacts, *x[:4], lambda_bar=x[4], settings=s, references=x[5]), q, v, tau, a_bar, lam_bar, refs),
            atol=1e-8)
    got = arti.batch.constrained_aba_derivatives(ws, contacts, q, v, tau, settings=s, references=refs)
    for k in range(6):
        for i in range(count):
            expected = arti.constrained_aba_derivatives(model, contacts, q[:, i], v[:, i], tau[:, i], settings=s,
                                                        references=refs[:, i])[k]
            np.testing.assert_allclose(got[k][:, :, i], expected, atol=1e-8)
    got = arti.batch.impulse_dynamics(ws, contacts, q, v, restitution=0.3, settings=s)
    for k in range(2):
        np.testing.assert_allclose(got[k], scalar(k, lambda q, v: arti.impulse_dynamics(
            model, contacts, q, v, restitution=0.3, settings=s), q, v), atol=1e-9)
    got = arti.batch.impulse_dynamics_vjp(ws, contacts, q, v, a_bar, impulse_bar=lam_bar, restitution=0.3, settings=s)
    for k in range(4):
        np.testing.assert_allclose(got[k], scalar(k, lambda *x: arti.impulse_dynamics_vjp(
            model, contacts, *x[:3], impulse_bar=x[3], restitution=0.3, settings=s), q, v, a_bar, lam_bar), atol=1e-8)
    G = arti.batch.delassus(ws, contacts, q, damping=0.1)
    for i in range(count):
        np.testing.assert_allclose(G[:, :, i], arti.delassus(model, contacts, q[:, i], damping=0.1), atol=1e-10)


def test_float32():
    model, contacts = legged()
    model32 = model.to_float32()
    contacts32 = arti.ContactSet32(model32, contacts.contacts)
    q, v, tau = state(model, 13)
    a, lam, result = arti.constrained_aba(model, contacts, q, v, tau)
    a32, lam32, result32 = arti.constrained_aba(model32, contacts32, q.astype(np.float32), v.astype(np.float32),
                                                tau.astype(np.float32))
    assert a32.dtype == np.float32 and result32.residual < 1e-4
    np.testing.assert_allclose(a32, a, atol=2e-3 * np.abs(a).max())
    np.testing.assert_allclose(lam32, lam, atol=2e-3 * np.abs(lam).max())


def test_settings_and_errors():
    model, contacts = chain()
    q, v, tau = state(model, 1)
    s = arti.ConstraintSettings()
    assert s.mu is None and s.solver == S.RECURSIVE and s.max_iterations == 50
    s.mu, s.Kd = 1e-6, 1.0
    _, _, result = arti.constrained_aba(model, contacts, q, v, tau, settings=s)
    assert result.residual < 1e-9 and "ConstraintResult" in repr(result)
    with pytest.raises(ValueError, match="mu"):
        arti.constrained_aba(model, contacts, q, v, tau, settings=arti.ConstraintSettings(mu=-1.0))
    with pytest.raises(ValueError, match="references"):
        arti.constrained_aba(model, contacts, q, v, tau, references=np.zeros(3))
    with pytest.raises(ValueError, match="lambda_bar"):
        arti.constrained_aba_vjp(model, contacts, q, v, tau, v, lambda_bar=np.zeros(1))
    # Without lambda_bar, the cotangent of the accelerations alone.
    with_zero = arti.constrained_aba_vjp(model, contacts, q, v, tau, v, lambda_bar=np.zeros(contacts.force_dimension))
    without = arti.constrained_aba_vjp(model, contacts, q, v, tau, v)
    for x, y in zip(with_zero[:5], without[:5]):
        np.testing.assert_allclose(x, y, atol=1e-12)


@pytest.mark.parametrize("make", MODELS)
def test_warm_start(make):
    """lambda_guess / impulse_guess: from the solution nothing is refined, from a perturbed guess
    the solution is the cold one; the same on the batch in both layouts and for the JVP/VJP."""
    model, contacts = make()
    q, v, tau = state(model, 17)
    rng = np.random.default_rng(18)
    a, lam, cold = arti.constrained_aba(model, contacts, q, v, tau)
    a_warm, lam_warm, warm = arti.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam)
    assert warm.iterations == 0 and warm.residual < 1e-9
    close(a_warm, a)
    close(lam_warm, lam)
    a_warm, lam_warm, warm = arti.constrained_aba(model, contacts, q, v, tau,
                                                  lambda_guess=lam + rng.uniform(-5, 5, lam.shape))
    assert warm.residual < 1e-9
    close(a_warm, a)
    close(lam_warm, lam)
    v_plus, impulse, _ = arti.impulse_dynamics(model, contacts, q, v, restitution=0.2)
    v_warm, impulse_warm, warm = arti.impulse_dynamics(model, contacts, q, v, restitution=0.2, impulse_guess=impulse)
    assert warm.iterations == 0
    close(v_warm, v_plus)
    close(impulse_warm, impulse)
    with pytest.raises(ValueError, match="lambda_guess"):
        arti.constrained_aba(model, contacts, q, v, tau, lambda_guess=lam[:-1])
    rng_tangents = np.random.default_rng(19)
    dq, dv, dtau, a_bar = (rng_tangents.uniform(-1, 1, model.nv) for _ in range(4))
    for x, y in zip(arti.constrained_aba_jvp(model, contacts, q, v, tau, dq, dv, dtau, lambda_guess=lam)[:4],
                    arti.constrained_aba_jvp(model, contacts, q, v, tau, dq, dv, dtau)[:4]):
        close(x, y)
    for x, y in zip(arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar, lambda_guess=lam)[:5],
                    arti.constrained_aba_vjp(model, contacts, q, v, tau, a_bar)[:5]):
        close(x, y)
    for x, y in zip(arti.impulse_dynamics_jvp(model, contacts, q, v, dq, dv, impulse_guess=impulse)[:4],
                    arti.impulse_dynamics_jvp(model, contacts, q, v, dq, dv)[:4]):
        close(x, y)
    for x, y in zip(arti.impulse_dynamics_vjp(model, contacts, q, v, a_bar, impulse_guess=impulse)[:4],
                    arti.impulse_dynamics_vjp(model, contacts, q, v, a_bar)[:4]):
        close(x, y)

    count = 5
    qs = np.stack([arti.random_configuration(model, seed=40 + i) for i in range(count)], axis=1)
    vs, taus, dq, dv, dtau, a_bar = (rng.uniform(-1, 1, (model.nv, count)) for _ in range(6))
    ws = arti.batch.BatchWorkspace(model, count)
    a, lam, _ = arti.batch.constrained_aba(ws, contacts, qs, vs, taus)
    a_warm, lam_warm, warm = arti.batch.constrained_aba(ws, contacts, qs, vs, taus, lambda_guess=lam)
    assert warm.iterations == 0
    close(a_warm, a)
    close(lam_warm, lam)
    got = arti.batch._constrained_aba_robot_major(ws, contacts, qs.T.copy(), vs.T.copy(), taus.T.copy(),
                                                  lambda_guess=lam.T.copy())
    assert got[2].iterations == 0
    close(got[0], a.T)
    with pytest.raises(ValueError, match="lambda_guess"):
        arti.batch.constrained_aba(ws, contacts, qs, vs, taus, lambda_guess=lam.T.copy())
    cold = arti.batch.constrained_aba_jvp(ws, contacts, qs, vs, taus, dq, dv, dtau)
    warm = arti.batch.constrained_aba_jvp(ws, contacts, qs, vs, taus, dq, dv, dtau, lambda_guess=lam)
    for x, y in zip(warm[:4], cold[:4]):
        close(x, y)
    cold = arti.batch.constrained_aba_vjp(ws, contacts, qs, vs, taus, a_bar)
    warm = arti.batch.constrained_aba_vjp(ws, contacts, qs, vs, taus, a_bar, lambda_guess=lam)
    for x, y in zip(warm[:5], cold[:5]):
        close(x, y)
    v_plus, impulse, _ = arti.batch.impulse_dynamics(ws, contacts, qs, vs)
    for function, extra in ((arti.batch.impulse_dynamics, ()), (arti.batch.impulse_dynamics_jvp, (dq, dv)),
                            (arti.batch.impulse_dynamics_vjp, (a_bar,))):
        cold = function(ws, contacts, qs, vs, *extra)
        warm = function(ws, contacts, qs, vs, *extra, impulse_guess=impulse)
        assert warm[-1].iterations == 0
        for x, y in zip(warm[:-1], cold[:-1]):
            close(x, y)
