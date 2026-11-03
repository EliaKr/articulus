import numpy as np
import pytest

import articulus as arti
from conftest import TREES, make_tree, random_state

K, R = arti.ContactKind, arti.ReferenceFrame


def with_contacts(seed, floating, mimic):
    """A random tree with a frame in the middle, and a point and a wrench contact in each coordinates."""
    model = make_tree(seed, floating, mimic)
    middle = np.eye(4)
    middle[:3, 3] = [0.05, -0.02, 0.08]
    model.add_frame("middle", min(2, model.num_bodies - 1), middle)
    contacts = arti.ContactSet(model, [
        ("tool", K.POINT), ("tool", K.WRENCH, R.WORLD), ("middle", K.POINT, R.LOCAL),
        ("middle", K.WRENCH, R.LOCAL_WORLD_ALIGNED), ("tool", K.WRENCH, R.LOCAL), ("middle", K.POINT, R.WORLD),
    ])
    return model, contacts


def dot(*pairs):
    return sum(float(np.dot(x, y)) for x, y in pairs)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_scalar_identities_and_adjoints(seed, floating, mimic):
    model, contacts = with_contacts(seed, floating, mimic)
    rng = np.random.default_rng(seed)
    q, v, a = random_state(model, seed)
    n, m = model.nv, contacts.force_dimension
    lam, dlam, bar = rng.uniform(-1, 1, m), rng.uniform(-1, 1, m), rng.uniform(-1, 1, n)
    dq, dv, da = (rng.uniform(-1, 1, n) for _ in range(3))
    kw = dict(contacts=contacts, contact_forces=lam)
    Jc = arti.contact_jacobian(model, contacts, q)
    assert Jc.shape == (m, n)

    tau = arti.rnea(model, q, v, a, **kw)
    np.testing.assert_allclose(tau, arti.rnea(model, q, v, a) - Jc.T @ lam, atol=1e-10)
    np.testing.assert_allclose(arti.contact_jacobian_transpose_matvec(model, contacts, q, lam), Jc.T @ lam, atol=1e-12)
    np.testing.assert_allclose(arti.aba(model, q, v, tau, **kw), a, atol=1e-8)
    np.testing.assert_allclose(arti.nonlinear_effects(model, q, v, **kw), arti.rnea(model, q, v, np.zeros(n), **kw),
                               atol=1e-10)

    # The VJPs are the adjoints of the JVPs, lambda included.
    y, dy = arti.rnea_jvp(model, q, v, a, dq, dv, da, contact_force_tangents=dlam, **kw)
    np.testing.assert_allclose(y, tau, atol=1e-12)
    _, q_bar, v_bar, a_bar, lam_bar = arti.rnea_vjp(model, q, v, a, bar, **kw)
    np.testing.assert_allclose(lam_bar, -Jc @ bar, atol=1e-10)
    assert dot((q_bar, dq), (v_bar, dv), (a_bar, da), (lam_bar, dlam)) == pytest.approx(dot((bar, dy)), abs=1e-8)

    acc, dacc = arti.aba_jvp(model, q, v, tau, dq, dv, da, contact_force_tangents=dlam, **kw)
    _, tau_bar, q_bar, v_bar, lam_bar = arti.aba_vjp(model, q, v, tau, bar, **kw)
    assert dot((q_bar, dq), (v_bar, dv), (tau_bar, da), (lam_bar, dlam)) == pytest.approx(dot((bar, dacc)), abs=1e-7)

    h, dh = arti.nonlinear_effects_jvp(model, q, v, dq, dv, contact_force_tangents=dlam, **kw)
    _, q_bar, v_bar, lam_bar = arti.nonlinear_effects_vjp(model, q, v, bar, **kw)
    assert dot((q_bar, dq), (v_bar, dv), (lam_bar, dlam)) == pytest.approx(dot((bar, dh)), abs=1e-8)

    y, dy = arti.contact_jacobian_transpose_matvec_jvp(model, contacts, q, dq, lam, contact_force_tangents=dlam)
    _, q_bar, lam_bar = arti.contact_jacobian_transpose_matvec_vjp(model, contacts, q, bar, lam)
    assert dot((q_bar, dq), (lam_bar, dlam)) == pytest.approx(dot((bar, dy)), abs=1e-8)

    r_bar = rng.uniform(-1, 1, m)
    r = arti.contact_acceleration(model, contacts, q, v, a)
    r_jvp, dr = arti.contact_acceleration_jvp(model, contacts, q, v, a, dq, dv, da)
    r_vjp, q_bar, v_bar, a_bar = arti.contact_acceleration_vjp(model, contacts, q, v, a, r_bar)
    np.testing.assert_allclose(r_jvp, r, atol=1e-12)
    np.testing.assert_allclose(r_vjp, r, atol=1e-12)
    assert dot((q_bar, dq), (v_bar, dv), (a_bar, da)) == pytest.approx(dot((r_bar, dr)), abs=1e-8)

    # The dense derivatives agree with the JVP.
    Dq, Dv = arti.rnea_derivatives(model, q, v, a, **kw)
    _, along_q = arti.rnea_jvp(model, q, v, a, dq, np.zeros(n), np.zeros(n), **kw)
    np.testing.assert_allclose(Dq @ dq, along_q, atol=1e-8)
    Aq, Av, Atau, acc = arti.aba_derivatives(model, q, v, tau, **kw)
    _, along_q = arti.aba_jvp(model, q, v, tau, dq, np.zeros(n), np.zeros(n), **kw)
    np.testing.assert_allclose(Aq @ dq, along_q, atol=1e-7)
    np.testing.assert_allclose(acc, a, atol=1e-8)


def per_robot(function, *arrays):
    """Stacks function(robot's columns) over the last axis of each (dims, batch) array."""
    count = arrays[0].shape[-1]
    return np.stack([function(*(x[..., i] for x in arrays)) for i in range(count)], axis=-1)


@pytest.mark.parametrize("seed,floating,mimic", TREES[:4])
def test_batch_matches_scalar(seed, floating, mimic):
    model, contacts = with_contacts(seed, floating, mimic)
    count = 7
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 100 + i) for i in range(count)], axis=1)
    v, a, bar = (rng.uniform(-1, 1, (model.nv, count)) for _ in range(3))
    lam = rng.uniform(-1, 1, (contacts.force_dimension, count))
    ws = arti.batch.BatchWorkspace(model, count)
    kw = dict(contacts=contacts, contact_forces=lam)

    np.testing.assert_allclose(arti.batch.rnea(ws, q, v, a, **kw),
                               per_robot(lambda *x: arti.rnea(model, *x[:3], contacts=contacts, contact_forces=x[3]), q, v, a, lam),
                               atol=1e-9)
    expected = per_robot(lambda *x: np.concatenate(arti.rnea_vjp(model, *x[:4], contacts=contacts, contact_forces=x[4])),
                         q, v, a, bar, lam)
    got = np.concatenate(arti.batch.rnea_vjp(ws, q, v, a, bar, **kw), axis=0)
    np.testing.assert_allclose(got, expected, atol=1e-9)
    np.testing.assert_allclose(arti.batch.contact_jacobian(ws, contacts, q),
                               per_robot(lambda x: arti.contact_jacobian(model, contacts, x), q), atol=1e-12)
    np.testing.assert_allclose(arti.batch.contact_acceleration(ws, contacts, q, v, a),
                               per_robot(lambda *x: arti.contact_acceleration(model, contacts, *x), q, v, a), atol=1e-10)
    got = np.concatenate(arti.batch.contact_jacobian_transpose_matvec_vjp(ws, contacts, q, bar, lam), axis=0)
    expected = per_robot(lambda *x: np.concatenate(arti.contact_jacobian_transpose_matvec_vjp(model, contacts, *x)),
                         q, bar, lam)
    np.testing.assert_allclose(got, expected, atol=1e-10)


def test_errors():
    model, contacts = with_contacts(1, False, False)
    q, v, a = random_state(model, 1)
    with pytest.raises(ValueError, match="need contacts"):
        arti.rnea(model, q, v, a, contact_forces=np.zeros(contacts.force_dimension))
    with pytest.raises(ValueError, match="force_dimension"):
        arti.rnea(model, q, v, a, contacts=contacts, contact_forces=np.zeros(contacts.force_dimension + 1))
    with pytest.raises(IndexError):
        arti.ContactSet(model, [(model.num_frames, K.POINT)])
    with pytest.raises(IndexError):
        arti.ContactSet(model, [("missing", K.POINT)])
    assert len(arti.rnea_vjp(model, q, v, a, v)) == 4
    np.testing.assert_allclose(arti.rnea(model, q, v, a, contacts=contacts), arti.rnea(model, q, v, a), atol=1e-12)
    assert contacts.offsets == [0, 3, 9, 12, 18, 24] and len(contacts) == 6


cu = arti.cuda


@pytest.mark.skipif(cu is None, reason="built without CUDA")
@pytest.mark.parametrize("seed,floating,mimic", TREES[:4])
def test_cuda_matches_scalar(seed, floating, mimic):
    model, contacts = with_contacts(seed, floating, mimic)
    count = 9
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 100 + i) for i in range(count)], axis=1)
    v, a, bar = (rng.uniform(-1, 1, (model.nv, count)) for _ in range(3))
    m = contacts.force_dimension
    lam, r_bar = rng.uniform(-1, 1, (m, count)), rng.uniform(-1, 1, (m, count))
    device = cu.DeviceModel(model)
    b = cu.Batch(device, model, count)
    b.upload(q=q, v=v, a=a)
    b.upload_contacts(contacts)
    assert b.has_contacts and b.contact_force_dimension == m
    b.upload_contact_forces(lam)
    b.upload_cotangents(tau_bar=bar)

    def scalar(function):
        return per_robot(lambda *x: function(*x), q, v, a, lam)

    np.testing.assert_allclose(cu.rnea(b), scalar(lambda q, v, a, l: arti.rnea(model, q, v, a, contacts=contacts, contact_forces=l)),
                               atol=1e-9)
    cu.rnea_vjp(b)
    np.testing.assert_allclose(b.download_contact_force_bar(),
                               per_robot(lambda *x: arti.rnea_vjp(model, *x[:4], contacts=contacts, contact_forces=x[4])[4],
                                         q, v, a, bar, lam), atol=1e-9)
    np.testing.assert_allclose(cu.contact_jacobian(b), per_robot(lambda x: arti.contact_jacobian(model, contacts, x), q), atol=1e-12)
    np.testing.assert_allclose(cu.contact_jacobian_transpose_matvec(b),
                               per_robot(lambda *x: arti.contact_jacobian_transpose_matvec(model, contacts, *x), q, lam), atol=1e-10)
    np.testing.assert_allclose(cu.contact_acceleration(b),
                               per_robot(lambda *x: arti.contact_acceleration(model, contacts, *x), q, v, a), atol=1e-10)
    got = np.concatenate(cu.contact_acceleration_vjp(b, r_bar), axis=0)
    expected = per_robot(lambda *x: np.concatenate(arti.contact_acceleration_vjp(model, contacts, *x)), q, v, a, r_bar)
    np.testing.assert_allclose(got, expected, atol=1e-9)
    b.clear_contacts()
    assert not b.has_contacts
    np.testing.assert_allclose(cu.rnea(b), per_robot(lambda *x: arti.rnea(model, *x), q, v, a), atol=1e-9)
