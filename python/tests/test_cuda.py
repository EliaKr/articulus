import numpy as np
import pytest

import articulus as arti
from conftest import TREES, make_tree

cu = arti.cuda
pytestmark = pytest.mark.skipif(cu is None or not cu.is_available(), reason="no CUDA build or device")


def per_robot(function, *arrays):
    return np.stack([function(*(a[..., i] for a in arrays)) for i in range(arrays[0].shape[-1])], axis=-1)


def make_batch(model, count, seed=0):
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 1000 + i) for i in range(count)], axis=1)
    v = rng.uniform(-1, 1, (model.nv, count))
    a = rng.uniform(-1, 1, (model.nv, count))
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
    scalar = [arti.center_of_mass(model, q[:, i], v[:, i], a[:, i]) for i in range(count)]
    for k, value in enumerate((c, vc, ac)):
        np.testing.assert_allclose(value, np.stack([s[k] for s in scalar], axis=-1), **tol)
    assert len(cu.center_of_mass(b, velocity=True)) == 2
    np.testing.assert_allclose(cu.center_of_mass_jacobian(b), per_robot(lambda x: arti.center_of_mass_jacobian(model, x), q), **tol)
    np.testing.assert_allclose(cu.center_of_mass_jacobian_time_derivative(b),
                               per_robot(lambda x, y: arti.center_of_mass_jacobian_time_derivative(model, x, y), q, v), **tol)

    tau = cu.rnea(b)
    np.testing.assert_allclose(tau, per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a), **tol)
    b.upload(tau=tau)
    np.testing.assert_allclose(cu.aba(b), a, atol=1e-7)
    np.testing.assert_allclose(cu.crba(b), per_robot(lambda x: arti.crba(model, x), q), **tol)
    np.testing.assert_allclose(cu.mass_matrix_inverse(b), per_robot(lambda x: arti.mass_matrix_inverse(model, x), q), **tol)
    dq, dv = cu.rnea_derivatives(b)
    sdq = [arti.rnea_derivatives(model, q[:, i], v[:, i], a[:, i]) for i in range(count)]
    np.testing.assert_allclose(dq, np.stack([s[0] for s in sdq], axis=-1), **tol)
    np.testing.assert_allclose(dv, np.stack([s[1] for s in sdq], axis=-1), **tol)
    b.upload(a=a)
    ddq, ddv, ddtau, acc = cu.aba_derivatives(b)
    sd = [arti.aba_derivatives(model, q[:, i], v[:, i], tau[:, i]) for i in range(count)]
    for got, k in ((ddq, 0), (ddv, 1), (ddtau, 2), (acc, 3)):
        np.testing.assert_allclose(got, np.stack([s[k] for s in sd], axis=-1), rtol=1e-7, atol=1e-7)


def test_cuda_external_forces_and_state_persistence():
    model = make_tree(2, floating=True, mimic=True)
    count = 9
    device, b, q, v, a = make_batch(model, count, 2)
    forces = np.random.default_rng(3).uniform(-1, 1, (model.num_bodies, 6, count))
    b.upload_external_forces(forces)
    tau = cu.rnea(b)
    expected = per_robot(lambda x, y, z, f: arti.rnea(model, x, y, z, external_forces=f), q, v, a, forces)
    np.testing.assert_allclose(tau, expected, atol=1e-8)
    b.upload(tau=tau)
    np.testing.assert_allclose(cu.aba(b), a, atol=1e-7)
    b.clear_external_forces()
    np.testing.assert_allclose(cu.rnea(b), per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a), atol=1e-8)
    # Uploading only q keeps the last v and a.
    q2 = np.stack([arti.random_configuration(model, seed=90 + i) for i in range(count)], axis=1)
    b.upload(q=q2)
    np.testing.assert_allclose(cu.rnea(b), per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q2, v, a), atol=1e-8)


def test_cuda_deferred_downloads_and_caches():
    model = make_tree(3, floating=True, mimic=False)
    count = 11
    device, b, q, v, a = make_batch(model, count, 3)
    last = model.num_bodies - 1
    # Nothing has been computed yet.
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
    assert b.download_body_poses().shape == (model.num_bodies, 4, 4, count)
    cu.center_of_mass(b, velocity=True, download=False)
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
    with pytest.raises(RuntimeError):
        b.download_center_of_mass_jacobian_time_derivative()   # invalidated by the new state
    np.testing.assert_allclose(cu.body_jacobian_time_derivative(b, last),
                               per_robot(lambda x, y: arti.body_jacobian_time_derivative(model, x, y, last), q, v2), atol=1e-8)


def test_cuda_float32():
    model = make_tree(2, floating=True, mimic=True).to_float32()
    device, b, q, v, a = make_batch(model, 20, 2)
    tau = cu.rnea(b)
    assert tau.dtype == np.float32 and tau.shape == (model.nv, 20)
    reference = per_robot(lambda x, y, z: arti.rnea(model, x, y, z), q, v, a)
    np.testing.assert_allclose(tau, reference, rtol=2e-3, atol=2e-3)
    assert cu.crba(b).dtype == np.float32 and cu.body_jacobian(b, 1).dtype == np.float32


def test_cuda_validation():
    model = make_tree(1, mimic=False)
    device, b, q, v, a = make_batch(model, 5, 1)
    with pytest.raises(ValueError, match="batch is the last axis"):
        b.upload(q=q.T.copy())
    with pytest.raises(ValueError, match="v must have shape"):
        b.upload(v=v[:-1])
    with pytest.raises(ValueError):
        b.upload_external_forces(np.zeros((model.num_bodies, 5, 5)))
    with pytest.raises(IndexError):
        cu.body_jacobian(b, 99)
    with pytest.raises(IndexError):
        cu.frame_jacobian(b, 5)
    with pytest.raises(ValueError):
        cu.center_of_mass(b, acceleration=True)      # the acceleration needs the velocity
    with pytest.raises(ValueError):
        cu.Batch(device, model, -1)
    empty = cu.Batch(device, model, 0)
    assert cu.rnea(empty).shape == (model.nv, 0)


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
