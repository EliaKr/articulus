import numpy as np
import pytest

import articulus as arti
from articulus import batch

COUNT = 5


def model_of():
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, -0.01, 0.02]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(3):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        model.add_body(f"link{i}", i, arti.Joint.revolute(axis), placement, inertia)
    return model


def state(model, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, model.nv), rng.uniform(-1, 1, model.nv), rng.uniform(-1, 1, model.nv)


def test_nonlinear_effects_and_coriolis():
    model = model_of()
    q, v, x = state(model)
    h = arti.nonlinear_effects(model, q, v)
    np.testing.assert_allclose(h, arti.rnea(model, q, v, np.zeros(model.nv)), atol=1e-12)
    C = arti.coriolis_matrix(model, q, v)
    gravity = arti.nonlinear_effects(model, q, np.zeros(model.nv))
    np.testing.assert_allclose(C @ v + gravity, h, atol=1e-12)
    np.testing.assert_allclose(arti.coriolis_matvec(model, q, v, x), C @ x, atol=1e-12)
    np.testing.assert_allclose(arti.coriolis_transpose_matvec(model, q, v, x), C.T @ x, atol=1e-12)


def test_centroidal_identities():
    model = model_of()
    q, v, a = state(model)
    A = arti.centroidal_map(model, q)
    dA = arti.centroidal_map_time_variation(model, q, v)
    h, rate = arti.centroidal_momentum_time_variation(model, q, v, a)
    np.testing.assert_allclose(A @ v, h, atol=1e-12)
    np.testing.assert_allclose(arti.centroidal_momentum(model, q, v), h, atol=1e-12)
    np.testing.assert_allclose(A @ a + dA @ v, rate, atol=1e-12)
    map_again, inertia, momentum = arti.centroidal_map(model, q, v)
    np.testing.assert_allclose(map_again, A, atol=1e-12)
    np.testing.assert_allclose(momentum, h, atol=1e-12)
    np.testing.assert_allclose(inertia[3:, 3:], np.eye(3) * arti.total_mass(model), atol=1e-12)
    _, dhdot_dq, dhdot_dv, dhdot_da = arti.centroidal_dynamics_derivatives(model, q, v, a)
    np.testing.assert_allclose(dhdot_da, A, atol=1e-12)
    assert dhdot_dq.shape == (6, model.nv) and dhdot_dv.shape == (6, model.nv)


def test_gravity_and_energies():
    model = model_of().with_armature(np.full(3, 0.2))
    q, v, _ = state(model)
    dq, _, _ = state(model, 2)
    zero = np.zeros(model.nv)
    g = arti.generalized_gravity(model, q)
    np.testing.assert_allclose(g, arti.rnea(model, q, zero, zero), atol=1e-12)
    step = 1e-6
    g_again, dg = arti.generalized_gravity_jvp(model, q, dq)
    np.testing.assert_allclose(g_again, g, atol=1e-12)
    np.testing.assert_allclose(
        dg, (arti.generalized_gravity(model, q + step * dq) - arti.generalized_gravity(model, q - step * dq))
        / (2 * step), atol=1e-7)
    _, q_bar = arti.generalized_gravity_vjp(model, q, v)
    np.testing.assert_allclose(q_bar @ dq, v @ dg, atol=1e-12)
    V, V_q = arti.potential_energy(model, q, gradient=True)
    np.testing.assert_allclose(V, arti.potential_energy(model, q), atol=1e-12)
    np.testing.assert_allclose(V_q, g, atol=1e-12)
    T, T_q, T_v = arti.kinetic_energy(model, q, v, gradient=True)
    M = arti.crba(model, q)
    np.testing.assert_allclose(T, 0.5 * v @ M @ v, atol=1e-12)
    np.testing.assert_allclose(T_v, M @ v, atol=1e-12)
    np.testing.assert_allclose(
        T_q @ dq, (arti.kinetic_energy(model, q + step * dq, v) - arti.kinetic_energy(model, q - step * dq, v))
        / (2 * step), atol=1e-7)


def test_dense_derivatives():
    model = model_of()
    q, v, _ = state(model)
    dq, dv, _ = state(model, 2)
    rng = np.random.default_rng(3)
    C_bar = rng.uniform(-1, 1, (model.nv, model.nv))
    map_bar = rng.uniform(-1, 1, (model.nv, 6))
    rate_bar = rng.uniform(-1, 1, (model.nv, 6))
    step = 1e-6

    def central(function):
        return (function(q + step * dq, v + step * dv) - function(q - step * dq, v - step * dv)) / (2 * step)

    C, dC = arti.coriolis_matrix_jvp(model, q, v, dq, dv)
    np.testing.assert_allclose(C, arti.coriolis_matrix(model, q, v), atol=1e-12)
    np.testing.assert_allclose(dC, central(lambda at, rate: arti.coriolis_matrix(model, at, rate)), atol=1e-7)
    q_bar, v_bar = arti.coriolis_matrix_vjp(model, q, v, C_bar)
    np.testing.assert_allclose(q_bar @ dq + v_bar @ dv, np.sum(C_bar * dC), atol=1e-12)

    rate, drate = arti.centroidal_map_time_variation_jvp(model, q, v, dq, dv)
    np.testing.assert_allclose(rate, arti.centroidal_map_time_variation(model, q, v), atol=1e-12)
    np.testing.assert_allclose(
        drate, central(lambda at, velocity: arti.centroidal_map_time_variation(model, at, velocity)), atol=1e-7)
    q_bar, v_bar = arti.centroidal_map_time_variation_vjp(model, q, v, rate_bar)
    np.testing.assert_allclose(q_bar @ dq + v_bar @ dv, np.sum(rate_bar.T * drate), atol=1e-12)

    dA = central(lambda at, _: arti.centroidal_map(model, at))
    q_bar = arti.centroidal_map_vjp(model, q, map_bar)
    np.testing.assert_allclose(q_bar @ dq, np.sum(map_bar.T * dA), atol=1e-7)


def test_batch_matches_scalar_in_the_public_layout():
    model = model_of()
    workspace = batch.BatchWorkspace(model, COUNT)
    rng = np.random.default_rng(3)
    q, v, a = (rng.uniform(-1, 1, (model.nv, COUNT)) for _ in range(3))
    h = batch.nonlinear_effects(workspace, q, v)
    C = batch.coriolis_matrix(workspace, q, v)
    momentum = batch.centroidal_momentum(workspace, q, v)
    A = batch.centroidal_map(workspace, q)
    dA = batch.centroidal_map_time_variation(workspace, q, v)
    y = batch.coriolis_matvec(workspace, q, v, a)
    for robot in range(COUNT):
        q_r, v_r, a_r = q[:, robot], v[:, robot], a[:, robot]
        np.testing.assert_allclose(h[:, robot], arti.nonlinear_effects(model, q_r, v_r), atol=1e-12)
        np.testing.assert_allclose(C[:, :, robot], arti.coriolis_matrix(model, q_r, v_r), atol=1e-12)
        np.testing.assert_allclose(momentum[:, robot], arti.centroidal_momentum(model, q_r, v_r), atol=1e-12)
        np.testing.assert_allclose(A[:, :, robot], arti.centroidal_map(model, q_r), atol=1e-12)
        np.testing.assert_allclose(dA[:, :, robot], arti.centroidal_map_time_variation(model, q_r, v_r), atol=1e-12)
        np.testing.assert_allclose(y[:, robot], arti.coriolis_matvec(model, q_r, v_r, a_r), atol=1e-12)


def test_cuda_matches_scalar():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from articulus import cuda
    model = model_of()
    device_model = cuda.DeviceModel(model)
    device_batch = cuda.Batch(device_model, model, COUNT, 0)
    rng = np.random.default_rng(4)
    q = torch.tensor(rng.uniform(-1, 1, (COUNT, model.nv)), device="cuda")
    v = torch.tensor(rng.uniform(-1, 1, (COUNT, model.nv)), device="cuda")
    device_batch.upload_cuda(q=q, v=v)
    h = cuda.nonlinear_effects_cuda(device_batch).cpu().numpy()
    momentum = cuda.centroidal_momentum_cuda(device_batch).cpu().numpy()
    C = cuda.coriolis_matrix_cuda(device_batch).cpu().numpy().reshape(COUNT, model.nv, model.nv)
    A = cuda.centroidal_map_cuda(device_batch).cpu().numpy().reshape(COUNT, model.nv, 6).transpose(0, 2, 1)
    for robot in range(COUNT):
        q_r, v_r = q[robot].cpu().numpy(), v[robot].cpu().numpy()
        np.testing.assert_allclose(h[robot], arti.nonlinear_effects(model, q_r, v_r), atol=1e-10)
        np.testing.assert_allclose(momentum[robot], arti.centroidal_momentum(model, q_r, v_r), atol=1e-10)
        np.testing.assert_allclose(C[robot], arti.coriolis_matrix(model, q_r, v_r), atol=1e-10)
        np.testing.assert_allclose(A[robot], arti.centroidal_map(model, q_r), atol=1e-10)
