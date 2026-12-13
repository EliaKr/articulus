import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import TREES, make_tree, needs_validation


def states(model, count, seed=0):
    """q (count, nq), v and a (count, nv): the batch is the first axis."""
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 1000 + i) for i in range(count)])
    return q, rng.uniform(-1, 1, (count, model.nv)), rng.uniform(-1, 1, (count, model.nv))


def per_robot(function, *arrays):
    """Apply a scalar function to every robot (first axis) and stack the results on a first axis."""
    return np.stack([function(*(a[i] for a in arrays)) for i in range(arrays[0].shape[0])])


# Every tree at one batch size (a partial trailing pack), and one tree at the pack-boundary sizes.
CASES = [(seed, floating, mimic, 5) for seed, floating, mimic in TREES] + [
    (2, True, True, count) for count in (1, 4, 8, 13)]


@pytest.mark.parametrize("seed,floating,mimic,count", CASES)
def test_batch_matches_scalar(seed, floating, mimic, count):
    model = make_tree(seed, floating, mimic)
    ws = batch.BatchWorkspace(model, count)
    q, v, a = states(model, count, seed)
    last = model.num_bodies - 1
    tol = dict(rtol=1e-9, atol=1e-9)

    np.testing.assert_allclose(batch.forward_kinematics(ws, q), per_robot(lambda x: arti.forward_kinematics(model, x), q), **tol)
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.WORLD):
        np.testing.assert_allclose(batch.forward_velocities(ws, q, v, reference),
                                   per_robot(lambda x, y: arti.forward_velocities(model, x, y, reference), q, v), **tol)
        np.testing.assert_allclose(batch.forward_accelerations(ws, q, v, a, reference),
                                   per_robot(lambda x, y, z: arti.forward_accelerations(model, x, y, z, reference), q, v, a), **tol)
        np.testing.assert_allclose(batch.body_jacobian(ws, q, last, reference),
                                   per_robot(lambda x: arti.body_jacobian(model, x, last, reference), q), **tol)
        np.testing.assert_allclose(batch.frame_jacobian(ws, q, 0, reference),
                                   per_robot(lambda x: arti.frame_jacobian(model, x, 0, reference), q), **tol)
        np.testing.assert_allclose(batch.body_jacobian_time_derivative(ws, q, v, last, reference),
                                   per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last, reference), q, v), **tol)
        np.testing.assert_allclose(batch.frame_jacobian_time_derivative(ws, q, v, 0, reference),
                                   per_robot(lambda x, y: arti.frame_jacobian_time_derivative(model, x, y, 0, reference), q, v), **tol)
        b_dq, b_dv = batch.body_velocity_derivatives(ws, q, v, last, reference)
        s_b = [arti.body_velocity_derivatives(model, q[i], v[i], last, reference) for i in range(count)]
        np.testing.assert_allclose(b_dq, np.stack([s[0] for s in s_b]), **tol)
        np.testing.assert_allclose(b_dv, np.stack([s[1] for s in s_b]), **tol)
        f_dq, f_dv = batch.frame_velocity_derivatives(ws, q, v, 0, reference)
        s_f = [arti.frame_velocity_derivatives(model, q[i], v[i], 0, reference) for i in range(count)]
        np.testing.assert_allclose(f_dq, np.stack([s[0] for s in s_f]), **tol)
        np.testing.assert_allclose(f_dv, np.stack([s[1] for s in s_f]), **tol)

    np.testing.assert_allclose(batch.center_of_mass(ws, q), per_robot(lambda x: arti.center_of_mass(model, x), q), **tol)
    c, vc, ac = batch.center_of_mass(ws, q, v, a)
    scalar = [arti.center_of_mass(model, q[i], v[i], a[i]) for i in range(count)]
    for k, value in enumerate((c, vc, ac)):
        np.testing.assert_allclose(value, np.stack([s[k] for s in scalar]), **tol)
    assert len(batch.center_of_mass(ws, q, v)) == 2
    np.testing.assert_allclose(batch.center_of_mass_jacobian(ws, q), per_robot(lambda x: arti.center_of_mass_jacobian(model, x), q), **tol)
    np.testing.assert_allclose(batch.center_of_mass_jacobian_time_derivative(ws, q, v),
                               per_robot(lambda x, y: arti.center_of_mass_jacobian_time_derivative(model, x, y), q, v), **tol)

    tau = batch.rnea(ws, q, v, a)
    np.testing.assert_allclose(tau, per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a), **tol)
    np.testing.assert_allclose(batch.aba(ws, q, v, tau), a, atol=1e-8)
    np.testing.assert_allclose(batch.crba(ws, q), per_robot(lambda x: arti.crba(model, x), q), **tol)
    np.testing.assert_allclose(batch.inverse_mass_matrix(ws, q), per_robot(lambda x: arti.inverse_mass_matrix(model, x), q), **tol)
    dq, dv = batch.rnea_derivatives(ws, q, v, a)
    sdq = [arti.rnea_derivatives(model, q[i], v[i], a[i]) for i in range(count)]
    np.testing.assert_allclose(dq, np.stack([s[0] for s in sdq]), **tol)
    np.testing.assert_allclose(dv, np.stack([s[1] for s in sdq]), **tol)
    ddq, ddv, ddtau, acc = batch.aba_derivatives(ws, q, v, tau)
    sd = [arti.aba_derivatives(model, q[i], v[i], tau[i]) for i in range(count)]
    for got, k in ((ddq, 0), (ddv, 1), (ddtau, 2), (acc, 3)):
        np.testing.assert_allclose(got, np.stack([s[k] for s in sd]), **tol)

    # External forces are robot-major: (batch, num_bodies, 6).
    forces = np.random.default_rng(seed).uniform(-1, 1, (count, model.num_bodies, 6))
    tau_ext = batch.rnea(ws, q, v, a, external_forces=forces)
    np.testing.assert_allclose(
        tau_ext,
        per_robot(lambda x, y, z, f: arti.rnea(model, x, y, z, external_forces=f),
            q, v, a, forces),
        **tol)
    np.testing.assert_allclose(batch.aba(ws, q, v, tau_ext, external_forces=forces), a, atol=1e-8)

    # The direct native view must observe caller mutations.
    forces *= -0.5
    tau_updated = batch.rnea(ws, q, v, a, external_forces=forces)
    np.testing.assert_allclose(
        tau_updated,
        per_robot(lambda x, y, z, f: arti.rnea(model, x, y, z, external_forces=f),
            q, v, a, forces),
        **tol)


@pytest.mark.parametrize("seed,floating,mimic,count", CASES)
def test_batch_jvp_vjp_matches_scalar(seed, floating, mimic, count):
    model = make_tree(seed, floating, mimic)
    ws = batch.BatchWorkspace(model, count)
    q, v, a = states(model, count, seed)
    tau = batch.rnea(ws, q, v, a)
    rng = np.random.default_rng(seed + 2000)
    dq, dv, da, dtau = [rng.uniform(-1, 1, (count, model.nv)) for _ in range(4)]
    tol = dict(rtol=1e-8, atol=1e-8)

    tau_jvp, dtau_jvp = batch.rnea_jvp(ws, q, v, a, dq, dv, da)
    np.testing.assert_allclose(tau_jvp, tau, **tol)
    np.testing.assert_allclose(dtau_jvp,
        per_robot(lambda *x: arti.rnea_jvp(model, *x)[1], q, v, a, dq, dv, da), **tol)

    np.testing.assert_allclose(batch.mass_matvec(ws, q, da),
        per_robot(lambda x, y: arti.mass_matvec(model, x, y), q, da), **tol)
    np.testing.assert_allclose(batch.inverse_mass_matvec(ws, q, dtau),
        per_robot(lambda x, y: arti.inverse_mass_matvec(model, x, y), q, dtau), **tol)

    a_jvp, da_jvp = batch.aba_jvp(ws, q, v, tau, dq, dv, dtau)
    np.testing.assert_allclose(a_jvp, batch.aba(ws, q, v, tau), **tol)
    np.testing.assert_allclose(da_jvp,
        per_robot(lambda *x: arti.aba_jvp(model, *x)[1], q, v, tau, dq, dv, dtau), **tol)

    tau_bar = rng.uniform(-1, 1, (count, model.nv))
    tau_vjp, q_bar, v_bar, a_bar = batch.rnea_vjp(ws, q, v, a, tau_bar)
    np.testing.assert_allclose(tau_vjp, tau, **tol)
    for got, k in ((q_bar, 1), (v_bar, 2), (a_bar, 3)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.rnea_vjp(model, *x)[k], q, v, a, tau_bar), **tol)

    a_bar_in = rng.uniform(-1, 1, (count, model.nv))
    a_vjp, tau_bar2, q_bar2, v_bar2 = batch.aba_vjp(ws, q, v, tau, a_bar_in)
    np.testing.assert_allclose(a_vjp, batch.aba(ws, q, v, tau), **tol)
    for got, k in ((tau_bar2, 1), (q_bar2, 2), (v_bar2, 3)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.aba_vjp(model, *x)[k], q, v, tau, a_bar_in), **tol)

    y_bar = rng.uniform(-1, 1, (count, model.nv))
    y, qb, xb = batch.mass_matvec_vjp(ws, q, da, y_bar)
    for got, k in ((y, 0), (qb, 1), (xb, 2)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.mass_matvec_vjp(model, *x)[k], q, da, y_bar), **tol)

    z, qbz, xbz = batch.inverse_mass_matvec_vjp(ws, q, da, y_bar)
    for got, k in ((z, 0), (qbz, 1), (xbz, 2)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.inverse_mass_matvec_vjp(model, *x)[k], q, da, y_bar), **tol)


def test_native_layout_is_used_in_place():
    model = make_tree(3, floating=True)
    ws = batch.BatchWorkspace(model, 6)
    q, v, a = states(model, 6)
    assert q.flags["C_CONTIGUOUS"] and q.shape == (6, model.nq)
    reference = batch.rnea(ws, q, v, a)
    # A transposed, non-contiguous view is converted, not misread.
    np.testing.assert_allclose(batch.rnea(ws, np.ascontiguousarray(q.T).T, v, a), reference)
    np.testing.assert_allclose(batch.rnea(ws, q, np.asfortranarray(v), a), reference)
    # Outputs are views of the library's buffers: the matrices are (batch, n, n), the Jacobians (batch, rows, cols).
    assert batch.crba(ws, q).shape == (6, model.nv, model.nv)
    assert batch.body_jacobian(ws, q, 1).shape == (6, 6, model.nv)
    assert batch.forward_velocities(ws, q, v).shape == (6, model.num_bodies, 6)
    assert batch.center_of_mass(ws, q).shape == (6, 3)
    assert batch.forward_kinematics(ws, q).shape == (6, model.num_bodies, 4, 4)


def test_batch_cached_jacobians_and_derivatives():
    model = make_tree(2, floating=True, mimic=True)
    count = 7
    ws = batch.BatchWorkspace(model, count)
    q, v, a = states(model, count, 2)
    last = model.num_bodies - 1
    tol = dict(rtol=1e-9, atol=1e-9)

    if arti.has_runtime_validation:  # cached-state queries need their state (a library check)
        with pytest.raises(RuntimeError):
            batch.body_jacobian(ws, last)
        with pytest.raises(RuntimeError):
            batch.compute_jacobians(ws)
    assert not ws.has_body_poses and not ws.has_jacobians and not ws.has_jacobian_rates

    batch.forward_kinematics(ws, q)
    assert ws.has_body_poses and not ws.has_jacobians
    direct = batch.body_jacobian(ws, last)                      # from the cached poses, no joint cache
    batch.compute_jacobians(ws)
    assert ws.has_jacobians
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.WORLD, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED):
        expected = per_robot(lambda x: arti.body_jacobian(model, x, last, reference), q)
        np.testing.assert_allclose(batch.body_jacobian(ws, last, reference), expected, **tol)
        np.testing.assert_allclose(batch.frame_jacobian(ws, 0, reference),
                                   per_robot(lambda x: arti.frame_jacobian(model, x, 0, reference), q), **tol)
    np.testing.assert_allclose(direct, batch.body_jacobian(ws, last), **tol)
    np.testing.assert_allclose(batch.center_of_mass_jacobian(ws), per_robot(lambda x: arti.center_of_mass_jacobian(model, x), q), **tol)
    batch.compute_jacobians(ws, q)                              # the q overload computes the poses too
    assert ws.has_jacobians

    # Time derivatives: poses alone are not enough.
    if arti.has_runtime_validation:  # a library check, compiled out otherwise
        with pytest.raises(RuntimeError):
            batch.body_jacobian_time_derivative(ws, last)
    batch.forward_velocities(ws, q, v)
    assert ws.has_body_velocities and not ws.has_jacobian_rates
    uncached = batch.body_jacobian_time_derivative(ws, last)    # from poses and velocities
    batch.compute_jacobians_time_derivative(ws)
    assert ws.has_jacobians and ws.has_jacobian_rates
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.WORLD, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED):
        np.testing.assert_allclose(batch.body_jacobian_time_derivative(ws, last, reference),
                                   per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last, reference), q, v), **tol)
        np.testing.assert_allclose(batch.frame_jacobian_time_derivative(ws, 0, reference),
                                   per_robot(lambda x, y: arti.frame_jacobian_time_derivative(model, x, y, 0, reference), q, v), **tol)
    np.testing.assert_allclose(uncached, batch.body_jacobian_time_derivative(ws, last), **tol)
    np.testing.assert_allclose(batch.center_of_mass_jacobian_time_derivative(ws),
                               per_robot(lambda x, y: arti.center_of_mass_jacobian_time_derivative(model, x, y), q, v), **tol)

    # New velocities invalidate the caches: the next query uses them, not the stale rates.
    v2 = -0.5 * v
    batch.forward_velocities(ws, q, v2)
    assert not ws.has_jacobian_rates
    np.testing.assert_allclose(batch.body_jacobian_time_derivative(ws, last),
                               per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last), q, v2), **tol)
    batch.compute_jacobians_time_derivative(ws, q, v2)          # the (q, v) overload
    assert ws.has_jacobian_rates
    np.testing.assert_allclose(batch.frame_jacobian_time_derivative(ws, 0),
                               per_robot(lambda x, y: arti.frame_jacobian_time_derivative(model, x, y, 0), q, v2), **tol)


def test_batch_configuration_operations():
    model = make_tree(3, floating=True, mimic=False)
    count = 6
    ws = batch.BatchWorkspace(model, count)
    q, v, _ = states(model, count)
    q1 = np.stack([arti.random_configuration(model, seed=100 + i) for i in range(count)])
    np.testing.assert_allclose(batch.integrate(ws, q, v, 0.01), per_robot(lambda x, y: arti.integrate(model, x, y, 0.01), q, v), atol=1e-12)
    np.testing.assert_allclose(batch.interpolate(ws, q, q1, 0.3), per_robot(lambda x, y: arti.interpolate(model, x, y, 0.3), q, q1), atol=1e-12)
    np.testing.assert_allclose(batch.distance(ws, q, q1), [arti.distance(model, q[i], q1[i]) for i in range(count)], atol=1e-12)
    random = batch.random_configuration(ws, seed=4)
    assert random.shape == (count, model.nq) and batch.is_configuration_valid(ws, random).all()
    bad = q.copy()
    bad[2] *= 3.0
    valid = batch.is_configuration_valid(ws, bad)
    assert valid.dtype == bool and not valid[2] and valid[0]
    np.testing.assert_array_equal(batch.random_configuration(ws, seed=4), random)
    np.testing.assert_array_equal(batch.neutral(ws), np.tile(arti.neutral(model), (count, 1)))
    np.testing.assert_array_equal(batch.zero(ws), np.tile(arti.zero(model), (count, 1)))


def test_batch_float32_and_threads():
    model = make_tree(2, floating=True, mimic=True).to_float32()
    ws = batch.BatchWorkspace32(model, 10, threads=2)
    assert ws.batch_size == 10 and ws.simd_width >= 1
    q = np.stack([arti.random_configuration(model, seed=i) for i in range(10)])
    v = np.random.default_rng(1).uniform(-1, 1, (10, model.nv)).astype(np.float32)
    a = np.zeros_like(v)
    tau = batch.rnea(ws, q, v, a)
    assert tau.dtype == np.float32 and tau.shape == (10, model.nv)
    reference = per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a)
    np.testing.assert_allclose(tau, reference, rtol=1e-4, atol=1e-4)
    # float64 arrays are converted for a float32 batch.
    np.testing.assert_allclose(batch.rnea(ws, q.astype(np.float64), v.astype(np.float64), a.astype(np.float64)), tau, rtol=1e-5, atol=1e-5)


def test_batch_argument_conversion_errors():
    """No checking of sizes or shapes (as in C++); what remains is conversion and the C++ constructors' checks."""
    model = make_tree(1, mimic=False)
    ws = batch.BatchWorkspace(model, 4)
    q, v, a = states(model, 4)
    with pytest.raises(ValueError):
        batch.center_of_mass(ws, q, a=a)   # a without v: no such overload
    with pytest.raises(ValueError):
        batch.BatchWorkspace(model, -1)    # the C++ batch constructor rejects it



def test_batch_keeps_the_model_alive():
    ws = batch.BatchWorkspace(make_tree(1), 3)  # the temporary model must survive inside the workspace
    import gc
    gc.collect()
    q = np.stack([arti.neutral(make_tree(1)) for _ in range(3)])
    assert batch.forward_kinematics(ws, q).shape[0] == 3


def test_batch_on_a_real_robot(go2_path):
    model = arti.load_urdf(go2_path, free_floating_base=True)
    ws = batch.BatchWorkspace(model, 32)
    q, v, a = states(model, 32)
    tau = batch.rnea(ws, q, v, a)
    np.testing.assert_allclose(batch.aba(ws, q, v, tau), a, atol=1e-7)


def test_unaligned_kept_factors_are_accepted():
    """Copying kept factors into less-aligned NumPy storage (e.g. an 8-byte shifted slice) still
    works in the _*_from_factors backward bindings."""
    model = make_tree(1, mimic=False)
    ws = batch.BatchWorkspace(model, 8)
    q, v, a = states(model, 8)
    tau = batch.rnea(ws, q, v, a)
    a_bar = np.ones_like(a)

    _, kept = batch._aba_keep_factors(ws, q, v, tau)
    ref = batch._aba_vjp_from_factors(ws, q, v, tau, kept, a_bar)

    padded = np.empty(kept.size + 1, dtype=kept.dtype)
    padded[1:] = kept
    unaligned = padded[1:]
    assert unaligned.ctypes.data % 32 != 0 or kept.dtype.itemsize == 32
    got = batch._aba_vjp_from_factors(ws, q, v, tau, unaligned, a_bar)
    for g, r in zip(got, ref):
        np.testing.assert_array_equal(g, r)
