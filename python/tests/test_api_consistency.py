"""The functions every surface (arti, articulus.batch, arti.cuda, articulus.torch) offers alike: the
batch and CUDA versions against the single-robot ones, and the derivatives against differences."""

import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import TREES, make_tree

TOL = dict(rtol=1e-9, atol=1e-9)


def states(model, count, seed):
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 1000 + i) for i in range(count)], axis=1)
    return q, *(rng.uniform(-1, 1, (model.nv, count)) for _ in range(3))


def stacked(results):
    """Per-robot results (tuples or arrays) stacked on a last axis."""
    if isinstance(results[0], tuple):
        return tuple(stacked([r[k] for r in results]) for k in range(len(results[0])))
    return np.stack([np.asarray(r) for r in results], axis=-1)


def assert_close(got, expected):
    if isinstance(expected, tuple):
        assert isinstance(got, tuple) and len(got) == len(expected)
        for g, e in zip(got, expected):
            assert_close(g, e)
    else:
        np.testing.assert_allclose(got, expected, **TOL)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_centroidal_map_derivatives(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    rng = np.random.default_rng(seed)
    q = arti.random_configuration(model, seed=seed)
    v, dq, dv = (rng.uniform(-1, 1, model.nv) for _ in range(3))
    A, inertia, momentum = arti.centroidal_map(model, q, v)
    (A1, I1, h1), (dA, dI, dh) = arti.centroidal_map_jvp(model, q, dq, v, dv)
    assert_close((A1, I1, h1), (A, inertia, momentum))
    A2, dA2 = arti.centroidal_map_jvp(model, q, dq)
    assert_close((A2, dA2), (A, dA))
    np.testing.assert_allclose(dA, arti.centroidal_map_time_variation(model, q, dq), **TOL)

    step = 1e-6
    moved = [arti.centroidal_map(model, arti.integrate(model, q, s * dq, 1.0), v + s * dv) for s in (step, -step)]
    for k, tangent in enumerate((dA, dI, dh)):
        np.testing.assert_allclose(tangent, (moved[0][k] - moved[1][k]) / (2 * step), atol=1e-6)
    np.testing.assert_allclose(dI[3:], 0, atol=1e-12)
    np.testing.assert_allclose(dI[:, 3:], 0, atol=1e-12)

    A_bar, I_bar, h_bar = rng.uniform(-1, 1, (6, model.nv)), rng.uniform(-1, 1, (6, 6)), rng.uniform(-1, 1, 6)
    q_bar, v_bar = arti.centroidal_map_vjp(model, q, A_bar.T.copy(), v, inertia_bar=I_bar, momentum_bar=h_bar)
    pairing = np.sum(A_bar * dA) + np.sum(I_bar * dI) + h_bar @ dh
    np.testing.assert_allclose(q_bar @ dq + v_bar @ dv, pairing, rtol=1e-9, atol=1e-9)
    inertia_only = arti.centroidal_map_vjp(model, q, None, inertia_bar=I_bar)
    np.testing.assert_allclose(inertia_only @ dq, np.sum(I_bar * dI), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_batch_matches_scalar(seed, floating, mimic):
    model = make_tree(seed, floating, mimic)
    count = 5
    ws = batch.BatchWorkspace(model, count)
    q, v, dq, dv = states(model, count, seed)
    q1 = states(model, count, seed + 1)[0]
    rng = np.random.default_rng(seed)
    last = model.num_bodies - 1
    robot = lambda function, *arrays: stacked([function(*(a[..., i] for a in arrays)) for i in range(count)])  # noqa: E731

    assert_close(batch.difference(ws, q, q1), robot(lambda x, y: arti.difference(model, x, y), q, q1))
    assert_close(batch.interpolate(ws, q, q1, 0.3), robot(lambda x, y: arti.interpolate(model, x, y, alpha=0.3), q, q1))
    assert list(batch.is_configuration_valid(ws, q, tolerance=1e-3)) == [True] * count

    assert_close(batch.frame_jacobian_jvp(ws, q, dq, 0), robot(lambda x, y: arti.frame_jacobian_jvp(model, x, y, 0), q, dq))
    assert_close(batch.body_jacobian_jvp(ws, q, dq, last), robot(lambda x, y: arti.body_jacobian_jvp(model, x, y, last), q, dq))
    assert_close(batch.center_of_mass_jvp(ws, q, dq), robot(lambda x, y: arti.center_of_mass_jvp(model, x, y), q, dq))
    assert_close(batch.center_of_mass_jacobian_jvp(ws, q, dq),
                 robot(lambda x, y: arti.center_of_mass_jacobian_jvp(model, x, y), q, dq))
    J_bar = rng.uniform(-1, 1, (3, model.nv, count))
    assert_close(batch.center_of_mass_jacobian_vjp(ws, q, J_bar),
                 robot(lambda x, y: arti.center_of_mass_jacobian_vjp(model, x, y.T.copy()), q, J_bar))

    assert_close(batch.coriolis_matrix_jvp(ws, q, v, dq, dv),
                 robot(lambda *x: arti.coriolis_matrix_jvp(model, *x), q, v, dq, dv))
    C_bar = rng.uniform(-1, 1, (model.nv, model.nv, count))
    assert_close(batch.coriolis_matrix_vjp(ws, q, v, C_bar),
                 robot(lambda x, y, z: arti.coriolis_matrix_vjp(model, x, y, z.copy()), q, v, C_bar))
    assert_close(batch.generalized_gravity_jvp(ws, q, dq), robot(lambda *x: arti.generalized_gravity_jvp(model, *x), q, dq))
    assert_close(batch.generalized_gravity_vjp(ws, q, v), robot(lambda *x: arti.generalized_gravity_vjp(model, *x), q, v))
    energy_bar = rng.uniform(-1, 1, count)
    assert_close(batch.potential_energy_vjp(ws, q, energy_bar),
                 robot(lambda x, e: arti.potential_energy_vjp(model, x, float(e)), q, energy_bar))
    assert_close(batch.kinetic_energy_vjp(ws, q, v),
                 robot(lambda *x: arti.kinetic_energy_vjp(model, *x), q, v))

    assert_close(batch.centroidal_map(ws, q, v), robot(lambda *x: arti.centroidal_map(model, *x), q, v))
    assert_close(batch.centroidal_map_jvp(ws, q, dq, v, dv),
                 robot(lambda *x: arti.centroidal_map_jvp(model, *x), q, dq, v, dv))
    assert_close(batch.centroidal_map_jvp(ws, q, dq), robot(lambda *x: arti.centroidal_map_jvp(model, *x), q, dq))
    assert_close(batch.centroidal_map_time_variation_jvp(ws, q, v, dq, dv),
                 robot(lambda *x: arti.centroidal_map_time_variation_jvp(model, *x), q, v, dq, dv))
    map_bar, I_bar, h_bar = (rng.uniform(-1, 1, shape) for shape in ((6, model.nv, count), (6, 6, count), (6, count)))
    assert_close(batch.centroidal_map_vjp(ws, q, map_bar, v, inertia_bar=I_bar, momentum_bar=h_bar),
                 robot(lambda x, m, y, i, h: arti.centroidal_map_vjp(model, x, m.T.copy(), y, inertia_bar=i.copy(),
                                                                     momentum_bar=h), q, map_bar, v, I_bar, h_bar))
    assert_close(batch.centroidal_map_vjp(ws, q, map_bar),
                 robot(lambda x, m: arti.centroidal_map_vjp(model, x, m.T.copy()), q, map_bar))
    assert_close(batch.centroidal_map_time_variation_vjp(ws, q, v, map_bar),
                 robot(lambda x, y, m: arti.centroidal_map_time_variation_vjp(model, x, y, m.T.copy()), q, v, map_bar))


@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_cuda_matches_batch(seed, floating, mimic):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not arti.cuda.is_available():
        pytest.skip("no CUDA")
    cu = arti.cuda
    model = make_tree(seed, floating, mimic)
    count = 7
    ws = batch.BatchWorkspace(model, count)
    b = cu.Batch(cu.DeviceModel(model), model, count)
    q, v, dq, dv = states(model, count, seed)
    rng = np.random.default_rng(seed)
    device = lambda x: torch.tensor(np.ascontiguousarray(x.T), device="cuda")  # noqa: E731
    b.upload_cuda(q=device(q), v=device(v))
    b.upload_tangents_cuda(dq=device(dq), dv=device(dv))
    host = lambda x, *shape: x.cpu().numpy().reshape(count, *shape)  # noqa: E731
    columns = lambda x, rows: np.moveaxis(host(x, model.nv, rows), 0, -1).transpose(1, 0, 2)  # noqa: E731
    last = model.num_bodies - 1

    for (got, expected) in zip(cu.frame_jacobian_jvp_cuda(b, 0), batch.frame_jacobian_jvp(ws, q, dq, 0)):
        np.testing.assert_allclose(columns(got, 6), expected, **TOL)
    for (got, expected) in zip(cu.body_jacobian_jvp_cuda(b, last), batch.body_jacobian_jvp(ws, q, dq, last)):
        np.testing.assert_allclose(columns(got, 6), expected, **TOL)
    for (got, expected) in zip(cu.center_of_mass_jacobian_jvp_cuda(b), batch.center_of_mass_jacobian_jvp(ws, q, dq)):
        np.testing.assert_allclose(columns(got, 3), expected, **TOL)
    np.testing.assert_allclose(columns(cu.center_of_mass_jacobian_cuda(b), 3), batch.center_of_mass_jacobian(ws, q), **TOL)
    for (got, expected) in zip(cu.center_of_mass_jvp_cuda(b), batch.center_of_mass_jvp(ws, q, dq)):
        np.testing.assert_allclose(host(got, 3).T, expected, **TOL)

    b.upload_cuda(q=device(q), v=device(v))
    b.upload_tangents_cuda(dq=device(dq), dv=device(dv))
    A, inertia, momentum = cu.centroidal_map_cuda(b, velocity=True)
    expected = batch.centroidal_map(ws, q, v)
    np.testing.assert_allclose(columns(A, 6), expected[0], **TOL)
    np.testing.assert_allclose(np.moveaxis(host(inertia, 6, 6), 0, -1), expected[1], **TOL)
    np.testing.assert_allclose(host(momentum, 6).T, expected[2], **TOL)
    np.testing.assert_allclose(columns(cu.centroidal_map_time_variation_cuda(b), 6),
                               batch.centroidal_map_time_variation(ws, q, v), **TOL)
    primal, tangent = cu.centroidal_map_jvp_cuda(b, velocity=True)
    expected = batch.centroidal_map_jvp(ws, q, dq, v, dv)
    for got, want in zip(primal + tangent, expected[0] + expected[1]):
        shape = want.shape[:-1]
        if want.ndim == 3 and shape[1] == model.nv:
            np.testing.assert_allclose(columns(got, 6), want, **TOL)
        else:
            np.testing.assert_allclose(np.moveaxis(host(got, *shape), 0, -1), want, **TOL)
    for got, want in zip(cu.coriolis_matrix_jvp_cuda(b), batch.coriolis_matrix_jvp(ws, q, v, dq, dv)):
        np.testing.assert_allclose(np.moveaxis(host(got, model.nv, model.nv), 0, -1), want, **TOL)

    map_bar, I_bar, h_bar = (rng.uniform(-1, 1, shape) for shape in ((6, model.nv, count), (6, 6, count), (6, count)))
    flat_map = torch.tensor(np.ascontiguousarray(map_bar.transpose(2, 1, 0).reshape(count, -1)), device="cuda")
    flat_inertia = torch.tensor(np.ascontiguousarray(I_bar.transpose(2, 0, 1).reshape(count, 36)), device="cuda")
    q_bar, v_bar = cu.centroidal_map_vjp_cuda(b, flat_map, inertia_bar=flat_inertia, momentum_bar=device(h_bar))
    expected = batch.centroidal_map_vjp(ws, q, map_bar, v, inertia_bar=I_bar, momentum_bar=h_bar)
    np.testing.assert_allclose(host(q_bar, model.nv).T, expected[0], **TOL)
    np.testing.assert_allclose(host(v_bar, model.nv).T, expected[1], **TOL)
    q_bar, v_bar = cu.centroidal_map_time_variation_vjp_cuda(b, flat_map)
    expected = batch.centroidal_map_time_variation_vjp(ws, q, v, map_bar)
    np.testing.assert_allclose(host(q_bar, model.nv).T, expected[0], **TOL)
    np.testing.assert_allclose(host(v_bar, model.nv).T, expected[1], **TOL)

    energy_bar = rng.uniform(-1, 1, count)
    V, q_bar = cu.potential_energy_vjp_cuda(b, torch.tensor(energy_bar[:, None], device="cuda"))
    expected = batch.potential_energy_vjp(ws, q, energy_bar)
    np.testing.assert_allclose(V.cpu().numpy()[:, 0], expected[0], **TOL)
    np.testing.assert_allclose(host(q_bar, model.nv).T, expected[1], **TOL)
    T, q_bar, v_bar = cu.kinetic_energy_vjp_cuda(b)
    expected = batch.kinetic_energy_vjp(ws, q, v)
    np.testing.assert_allclose(T.cpu().numpy()[:, 0], expected[0], **TOL)
    np.testing.assert_allclose(cu.kinetic_energy_cuda(b).cpu().numpy()[:, 0], expected[0], **TOL)
    np.testing.assert_allclose(host(q_bar, model.nv).T, expected[1], **TOL)
    np.testing.assert_allclose(host(v_bar, model.nv).T, expected[2], **TOL)


def _needs_cuda():
    torch = pytest.importorskip("torch")
    return pytest.mark.skipif(arti.cuda is None or not arti.cuda.is_available() or not torch.cuda.is_available(),
                              reason="no CUDA build or device available")


DEVICES = ["cpu", pytest.param("cuda:0", marks=_needs_cuda())]


def revolute_model(floating):
    model = arti.Model()
    inertia = arti.Inertia(0.7, np.array([0.05, 0.01, 0]), np.diag([0.02, 0.03, 0.025]))
    if floating:
        parent = model.add_free_floating_base("base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    else:
        model.add_root()
        parent = 0
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(3):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        parent = model.add_body(f"link{i}", parent, arti.Joint.revolute(axis), placement, inertia)
    return model


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("floating", [False, True])
def test_torch_centroidal_map_and_center_of_mass_with_motion(device, floating):
    torch = pytest.importorskip("torch")
    import articulus.torch as at
    model = revolute_model(floating)
    count = 3
    _, v, a, joints = states(model, count, 4)
    v, a = (torch.tensor(x.T.copy(), dtype=torch.float64, device=device, requires_grad=True) for x in (v, a))
    joints = torch.tensor(joints[-3:].T.copy(), dtype=torch.float64, device=device, requires_grad=True)
    xi = torch.tensor(np.random.default_rng(5).uniform(-0.5, 0.5, (count, 6)), dtype=torch.float64,
                      device=device, requires_grad=True)
    if floating:
        configuration = lambda x, j: at.Configuration.from_blocks(model, at.SE3.exp(x), j)  # noqa: E731
        inputs = (xi, joints)
    else:
        configuration = lambda j: j  # noqa: E731
        inputs = (joints,)
    q = configuration(*inputs)
    q_host = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints).assemble()[0] if floating else joints
    A, inertia, momentum = at.centroidal_map(model, q, v)
    com, velocity, acceleration = at.center_of_mass(model, q, v, a)
    assert len(at.center_of_mass(model, q, v)) == 2
    for i in range(count):
        state = [x[i].detach().cpu().numpy() for x in (q_host, v, a)]
        for got, want in zip((A, inertia, momentum), arti.centroidal_map(model, *state[:2])):
            np.testing.assert_allclose(got[i].detach().cpu().numpy(), want, **TOL)
        for got, want in zip((com, velocity, acceleration), arti.center_of_mass(model, *state)):
            np.testing.assert_allclose(got[i].detach().cpu().numpy(), want, **TOL)

    check = dict(check_forward_ad=True, atol=1e-6, rtol=1e-5)
    n = len(inputs)
    assert torch.autograd.gradcheck(lambda *x: at.centroidal_map(model, configuration(*x[:n]), x[n]),
                                    (*inputs, v), **check)
    assert torch.autograd.gradcheck(lambda *x: at.center_of_mass(model, configuration(*x[:n]), *x[n:]),
                                    (*inputs, v, a), **check)
    assert torch.autograd.gradcheck(lambda *x: at.center_of_mass(model, configuration(*x[:n]), x[n]),
                                    (*inputs, v), **check)


def test_constrained_external_forces_match_the_torque():
    """Body-local wrenches in constrained_aba are tau + J^T f, J^T f = g(q) - rnea(q, 0, 0; f); the
    batch functions agree with the single-robot ones, and the step's applied set is `applied`."""
    from test_constrained_dynamics import legged
    model, contacts = legged()
    count = 3
    ws = batch.BatchWorkspace(model, count)
    q, v, tau, _ = states(model, count, 21)
    rng = np.random.default_rng(22)
    wrenches = rng.uniform(-1, 1, (model.num_bodies, 6, count))
    settings = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT)
    zero = np.zeros(model.nv)
    for i in range(count):
        f = wrenches[..., i].copy()
        transposed = arti.rnea(model, q[:, i], zero, zero) - arti.rnea(model, q[:, i], zero, zero, external_forces=f)
        with_wrenches = arti.constrained_aba(model, contacts, q[:, i], v[:, i], tau[:, i], settings=settings,
                                             external_forces=f)
        through_tau = arti.constrained_aba(model, contacts, q[:, i], v[:, i], tau[:, i] + transposed,
                                           settings=settings)
        np.testing.assert_allclose(with_wrenches[0], through_tau[0], **TOL)
        np.testing.assert_allclose(with_wrenches[1], through_tau[1], **TOL)
    a, lam, _ = batch.constrained_aba(ws, contacts, q, v, tau, settings=settings, external_forces=wrenches)
    for i in range(count):
        expected = arti.constrained_aba(model, contacts, q[:, i], v[:, i], tau[:, i], settings=settings,
                                        external_forces=wrenches[..., i].copy())
        np.testing.assert_allclose(a[:, i], expected[0], **TOL)
        np.testing.assert_allclose(lam[:, i], expected[1], **TOL)
    q_next, v_next, _, _ = batch.constrained_step(ws, contacts, q, v, tau, 0.01, settings=settings,
                                                  external_forces=wrenches)
    np.testing.assert_allclose(v_next, v + 0.01 * a, **TOL)
    q_next, v_next = batch.step(ws, q, v, tau, 0.01, external_forces=wrenches)
    np.testing.assert_allclose(v_next, v + 0.01 * batch.aba(ws, q, v, tau, external_forces=wrenches), **TOL)
