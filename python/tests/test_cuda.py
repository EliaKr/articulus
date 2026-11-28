import numpy as np
import pytest

import articulus as arti
from conftest import TREES, make_tree, needs_validation

cu = arti.cuda
pytestmark = pytest.mark.skipif(cu is None or not cu.is_available(), reason="no CUDA build or device")


def per_robot(function, *arrays):
    return np.stack([function(*(a[i] for a in arrays)) for i in range(arrays[0].shape[0])])


def make_batch(model, count, seed=0):
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 1000 + i) for i in range(count)])
    v = rng.uniform(-1, 1, (count, model.nv))
    a = rng.uniform(-1, 1, (count, model.nv))
    if isinstance(model, arti.Model32):
        q, v, a = (x.astype(np.float32) for x in (q, v, a))
    device = cu.DeviceModel32(model) if isinstance(model, arti.Model32) else cu.DeviceModel(model)
    batch = (cu.Batch32 if isinstance(model, arti.Model32) else cu.Batch)(device, model, count)
    batch.upload(q=q, v=v, a=a)
    return device, batch, q, v, a


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_cuda_matches_scalar(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    count = 37  # not a multiple of any block size
    device, b, q, v, a = make_batch(model, count, seed)
    last = model.num_bodies - 1
    tol = dict(rtol=1e-8, atol=1e-8)

    np.testing.assert_allclose(cu.forward_kinematics(b), per_robot(lambda x: arti.forward_kinematics(model, x), q), **tol)
    for reference in (arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.WORLD):
        np.testing.assert_allclose(cu.forward_velocities(b, reference), per_robot(lambda x, y: arti.forward_velocities(model, x, y, reference), q, v), **tol)
        np.testing.assert_allclose(cu.forward_accelerations(b, reference), per_robot(lambda x, y, z: arti.forward_accelerations(model, x, y, z, reference), q, v, a), **tol)
        np.testing.assert_allclose(cu.body_jacobian(b, last, reference), per_robot(lambda x: arti.body_jacobian(model, x, last, reference), q), **tol)
        np.testing.assert_allclose(cu.frame_jacobian(b, 0, reference), per_robot(lambda x: arti.frame_jacobian(model, x, 0, reference), q), **tol)
        np.testing.assert_allclose(cu.body_jacobian_time_derivative(b, last, reference),
                                   per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last, reference), q, v), **tol)
        np.testing.assert_allclose(cu.frame_jacobian_time_derivative(b, 0, reference),
                                   per_robot(lambda x, y: arti.frame_jacobian_time_derivative(model, x, y, 0, reference), q, v), **tol)

    np.testing.assert_allclose(cu.center_of_mass(b), per_robot(lambda x: arti.center_of_mass(model, x), q), **tol)
    c, vc, ac = cu.center_of_mass(b, velocity=True, acceleration=True)
    scalar = [arti.center_of_mass(model, q[i], v[i], a[i]) for i in range(count)]
    for k, value in enumerate((c, vc, ac)):
        np.testing.assert_allclose(value, np.stack([s[k] for s in scalar]), **tol)
    assert len(cu.center_of_mass(b, velocity=True)) == 2
    np.testing.assert_allclose(cu.center_of_mass_jacobian(b), per_robot(lambda x: arti.center_of_mass_jacobian(model, x), q), **tol)
    np.testing.assert_allclose(cu.center_of_mass_jacobian_time_derivative(b),
                               per_robot(lambda x, y: arti.center_of_mass_jacobian_time_derivative(model, x, y), q, v), **tol)

    tau = cu.rnea(b)
    np.testing.assert_allclose(tau, per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a), **tol)
    b.upload(tau=tau)
    np.testing.assert_allclose(cu.aba(b), a, atol=1e-7)
    np.testing.assert_allclose(cu.crba(b), per_robot(lambda x: arti.crba(model, x), q), **tol)
    np.testing.assert_allclose(cu.inverse_mass_matrix(b), per_robot(lambda x: arti.inverse_mass_matrix(model, x), q), **tol)
    dq, dv = cu.rnea_derivatives(b)
    sdq = [arti.rnea_derivatives(model, q[i], v[i], a[i]) for i in range(count)]
    np.testing.assert_allclose(dq, np.stack([s[0] for s in sdq]), **tol)
    np.testing.assert_allclose(dv, np.stack([s[1] for s in sdq]), **tol)
    b.upload(a=a)
    ddq, ddv, ddtau, acc = cu.aba_derivatives(b)
    sd = [arti.aba_derivatives(model, q[i], v[i], tau[i]) for i in range(count)]
    for got, k in ((ddq, 0), (ddv, 1), (ddtau, 2), (acc, 3)):
        np.testing.assert_allclose(got, np.stack([s[k] for s in sd]), rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_cuda_jvp_vjp_matches_scalar(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    count = 37  # not a multiple of any block size
    device, b, q, v, a = make_batch(model, count, seed)
    tol = dict(rtol=1e-6, atol=1e-6)

    tau = cu.rnea(b)
    b.upload(tau=tau)
    rng = np.random.default_rng(seed + 3000)
    dq, dv, da, dtau = [rng.uniform(-1, 1, (count, model.nv)) for _ in range(4)]

    b.upload_tangents(dq=dq, dv=dv, da=da)
    tau_jvp, dtau_jvp = cu.rnea_jvp(b)
    np.testing.assert_allclose(tau_jvp, tau, **tol)
    np.testing.assert_allclose(dtau_jvp,
        per_robot(lambda *x: arti.rnea_jvp(model, *x)[1], q, v, a, dq, dv, da), **tol)

    b.upload(q=q, v=v, a=a, tau=tau)
    np.testing.assert_allclose(cu.mass_matvec(b),
        per_robot(lambda x, y: arti.mass_matvec(model, x, y), q, da), **tol)

    b.upload_tangents(dtau=dtau)
    np.testing.assert_allclose(cu.inverse_mass_matvec(b),
        per_robot(lambda x, y: arti.inverse_mass_matvec(model, x, y), q, dtau), **tol)

    b.upload_tangents(dq=dq, dv=dv, dtau=dtau)
    a_jvp, da_jvp = cu.aba_jvp(b)
    b.upload(a=a_jvp)
    np.testing.assert_allclose(a_jvp, cu.aba(b), **tol)
    np.testing.assert_allclose(da_jvp,
        per_robot(lambda *x: arti.aba_jvp(model, *x)[1], q, v, tau, dq, dv, dtau), **tol)

    b.upload(q=q, v=v, a=a, tau=tau)
    tau_bar = rng.uniform(-1, 1, (count, model.nv))
    b.upload_cotangents(tau_bar=tau_bar)
    tau_vjp, q_bar, v_bar, a_bar = cu.rnea_vjp(b)
    np.testing.assert_allclose(tau_vjp, tau, **tol)
    for got, k in ((q_bar, 1), (v_bar, 2), (a_bar, 3)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.rnea_vjp(model, *x)[k], q, v, a, tau_bar), **tol)

    b.upload(q=q, v=v, a=a, tau=tau)
    a_bar_in = rng.uniform(-1, 1, (count, model.nv))
    b.upload_cotangents(a_bar=a_bar_in)
    a_vjp, tau_bar2, q_bar2, v_bar2 = cu.aba_vjp(b)
    b.upload(a=a_vjp)
    np.testing.assert_allclose(a_vjp, cu.aba(b), **tol)
    for got, k in ((tau_bar2, 1), (q_bar2, 2), (v_bar2, 3)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.aba_vjp(model, *x)[k], q, v, tau, a_bar_in), **tol)

    b.upload(q=q, v=v, a=a, tau=tau)
    b.upload_tangents(da=da)
    y_bar = rng.uniform(-1, 1, (count, model.nv))
    b.upload_cotangents(y_bar=y_bar)
    y, qb, xb = cu.mass_matvec_vjp(b)
    for got, k in ((y, 0), (qb, 1), (xb, 2)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.mass_matvec_vjp(model, *x)[k], q, da, y_bar), **tol)

    b.upload_tangents(dtau=da)
    z, qbz, xbz = cu.inverse_mass_matvec_vjp(b)
    for got, k in ((z, 0), (qbz, 1), (xbz, 2)):
        np.testing.assert_allclose(got,
            per_robot(lambda *x, k=k: arti.inverse_mass_matvec_vjp(model, *x)[k], q, da, y_bar), **tol)


def test_cuda_external_forces_and_state_persistence():
    model = make_tree(2, floating=True, mimic=True)
    count = 9
    device, b, q, v, a = make_batch(model, count, 2)
    forces = np.random.default_rng(3).uniform(-1, 1, (count, model.num_bodies, 6))
    b.upload_external_forces(forces)
    tau = cu.rnea(b)
    expected = per_robot(lambda x, y, z, f: arti.rnea(model, x, y, z, external_forces=f), q, v, a, forces)
    np.testing.assert_allclose(tau, expected, atol=1e-8)
    b.upload(tau=tau)
    np.testing.assert_allclose(cu.aba(b), a, atol=1e-7)
    b.clear_external_forces()
    np.testing.assert_allclose(cu.rnea(b), per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a), atol=1e-8)
    # Uploading only q keeps the last v and a.
    q2 = np.stack([arti.random_configuration(model, seed=90 + i) for i in range(count)])
    b.upload(q=q2)
    np.testing.assert_allclose(cu.rnea(b), per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q2, v, a), atol=1e-8)


def test_cuda_deferred_downloads_and_caches():
    model = make_tree(3, floating=True, mimic=False)
    count = 11
    device, b, q, v, a = make_batch(model, count, 3)
    last = model.num_bodies - 1
    if arti.has_runtime_validation:  # nothing has been computed yet (a library check)
        with pytest.raises(RuntimeError):
            b.download_mass_matrix()
        with pytest.raises(RuntimeError):
            b.download_center_of_mass_jacobian()
    assert cu.rnea(b, download=False) is None       # results stay on the device
    tau = b.download_tau()
    np.testing.assert_allclose(tau, per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a), atol=1e-8)
    assert cu.crba(b, download=False) is None
    np.testing.assert_allclose(b.download_mass_matrix(), per_robot(lambda x: arti.crba(model, x), q), atol=1e-8)
    cu.forward_kinematics(b, download=False)
    assert b.download_body_poses().shape == (count, model.num_bodies, 4, 4)
    cu.center_of_mass(b, velocity=True, download=False)
    if arti.has_runtime_validation:  # a library check, compiled out otherwise
        with pytest.raises(RuntimeError):
            b.download_center_of_mass_acceleration()     # only the requested level exists
    np.testing.assert_allclose(b.download_center_of_mass_velocity(),
                               per_robot(lambda x, y: arti.center_of_mass(model, x, y)[1], q, v), atol=1e-8)

    # The joint caches give the same results, and a new state invalidates them.
    cu.compute_jacobians(b)
    cu.compute_jacobians_time_derivative(b)
    np.testing.assert_allclose(cu.body_jacobian_time_derivative(b, last),
                               per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last), q, v), atol=1e-8)
    np.testing.assert_allclose(cu.center_of_mass_jacobian_time_derivative(b),
                               per_robot(lambda x, y: arti.center_of_mass_jacobian_time_derivative(model, x, y), q, v), atol=1e-8)
    v2 = -0.5 * v
    b.upload(v=v2)
    if arti.has_runtime_validation:  # a library check, compiled out otherwise
        with pytest.raises(RuntimeError):
            b.download_center_of_mass_jacobian_time_derivative()   # invalidated by the new state
    np.testing.assert_allclose(cu.body_jacobian_time_derivative(b, last),
                               per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last), q, v2), atol=1e-8)


def test_cuda_float32():
    model = make_tree(2, floating=True, mimic=True).to_float32()
    device, b, q, v, a = make_batch(model, 20, 2)
    tau = cu.rnea(b)
    assert tau.dtype == np.float32 and tau.shape == (20, model.nv)
    reference = per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a)
    np.testing.assert_allclose(tau, reference, rtol=2e-3, atol=2e-3)
    assert cu.crba(b).dtype == np.float32 and cu.body_jacobian(b, 1).dtype == np.float32


def test_cuda_argument_conversion_errors():
    """No checking of sizes, shapes or indices (as in C++); what remains is the overload choice."""
    model = make_tree(1, mimic=False)
    device, b, q, v, a = make_batch(model, 5, 1)
    with pytest.raises(ValueError):
        cu.center_of_mass(b, acceleration=True)      # the acceleration needs the velocity
    with pytest.raises(ValueError):
        cu.Batch(device, model, -1)                  # the C++ batch constructor rejects it



def test_cuda_on_a_real_robot(go2_path):
    model = arti.load_urdf(go2_path, free_floating_base=True)
    device, b, q, v, a = make_batch(model, 512, 5)
    tau = cu.rnea(b)
    b.upload(tau=tau)
    np.testing.assert_allclose(cu.aba(b), a, atol=1e-6)
    cu.synchronize()


@pytest.mark.parametrize("release_gil", [True, False])
def test_cuda_threads_and_release_gil(release_gil):
    import threading

    model = make_tree(1, True, True)
    results = {}

    def work(i):
        _, b, q, v, a = make_batch(model, 33, 7)
        results[i] = (cu.rnea(b, release_gil=release_gil), cu.crba(b, release_gil=release_gil))
        b.upload(q=q, release_gil=release_gil)
        cu.crba(b, download=False, release_gil=release_gil)
        cu.synchronize(release_gil=release_gil)
        results[i] += (b.download_mass_matrix(release_gil=release_gil),)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for i in range(1, 3):
        for x, y in zip(results[0], results[i]):
            np.testing.assert_allclose(x, y)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_cuda_tensor_jacobians_and_center_of_mass_match_host(seed, floating, mimic):
    """The *_cuda tensor calls, kept on the device, in every reference frame and with the center of
    mass's velocity and acceleration, against the host-download calls."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch has no CUDA")
    model = make_tree(seed, floating, mimic)
    count = 37
    _, b, q, v, a = make_batch(model, count, seed)
    tensor = lambda x: torch.tensor(x, device="cuda")  # noqa: E731
    as_host = lambda J: J.reshape(count, model.nv, 6).transpose(1, 2).cpu().numpy()  # noqa: E731
    tol = dict(rtol=1e-10, atol=1e-10)
    last = model.num_bodies - 1
    R = arti.ReferenceFrame
    for reference in (R.LOCAL, R.LOCAL_WORLD_ALIGNED, R.WORLD):
        b.upload_cuda(q=tensor(q), v=tensor(v), a=tensor(a))
        J = cu.frame_jacobian_cuda(b, 0, reference=reference)
        assert J.is_cuda
        np.testing.assert_allclose(as_host(J), cu.frame_jacobian(b, 0, reference), **tol)
        J = cu.body_jacobian_cuda(b, last, reference=reference)
        np.testing.assert_allclose(as_host(J), cu.body_jacobian(b, last, reference), **tol)
        fdq, fdv = cu.frame_velocity_derivatives_cuda(b, 0, reference)
        assert fdq.is_cuda and fdv.is_cuda
        sf = [arti.frame_velocity_derivatives(model, q[i], v[i], 0, reference) for i in range(count)]
        np.testing.assert_allclose(as_host(fdq), np.stack([s[0] for s in sf]), **tol)
        np.testing.assert_allclose(as_host(fdv), np.stack([s[1] for s in sf]), **tol)
        bdq, bdv = cu.body_velocity_derivatives_cuda(b, last, reference)
        assert bdq.is_cuda and bdv.is_cuda
        sb = [arti.body_velocity_derivatives(model, q[i], v[i], last, reference) for i in range(count)]
        np.testing.assert_allclose(as_host(bdq), np.stack([s[0] for s in sb]), **tol)
        np.testing.assert_allclose(as_host(bdv), np.stack([s[1] for s in sb]), **tol)

    b.upload_cuda(q=tensor(q), v=tensor(v), a=tensor(a))
    c, vc, ac = cu.center_of_mass_cuda(b, velocity=True, acceleration=True)
    for got, expected in zip((c, vc, ac), cu.center_of_mass(b, velocity=True, acceleration=True)):
        assert got.is_cuda
        np.testing.assert_allclose(got.cpu().numpy(), expected, **tol)
    assert len(cu.center_of_mass_cuda(b, velocity=True)) == 2
    np.testing.assert_allclose(cu.center_of_mass_cuda(b).cpu().numpy(), cu.center_of_mass(b), **tol)
    with pytest.raises(Exception, match="needs the velocity"):
        cu.center_of_mass_cuda(b, acceleration=True)
