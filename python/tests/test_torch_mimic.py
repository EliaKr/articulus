"""Mimic joints through articulus.torch and articulus.batch: every result must match the scalar
library, which is itself checked against dense oracles in the C++ tests."""
import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402
import torch.autograd.forward_ad as fwad  # noqa: E402

cu = arti.cuda
needs_cuda = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")
DEVICES = ["cpu", pytest.param("cuda:0", marks=needs_cuda)]


def mimic_model():
    """Three independent joints and two mimic joints, one on another branch than its source."""
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    z, x = arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), arti.Joint.revolute(np.array([1.0, 0.0, 0.0]))
    first = model.add_body("first", 0, z, placement, inertia)
    second = model.add_body("second", first, x, placement, inertia)
    follower = model.add_mimic_body("follower", second, z, placement, first, 0.5, 0.1, inertia)
    model.add_body("third", follower, x, placement, inertia)
    model.add_mimic_body("branch", first, x, placement, second, -0.7, 0.0, inertia)
    last = model.num_bodies - 1
    tip = np.eye(4)
    tip[:3, 3] = [0.05, 0.1, -0.1]
    model.add_frame("tip", last - 1, tip)
    model.add_frame("branch_tip", last, tip)
    return model


def with_values(model):
    nv = model.nv
    return model.with_armature(np.full(nv, 0.1)).with_damping(np.full(nv, 0.2)).with_friction(np.full(nv, 0.1), 0.3)


def leaf(shape, device, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-0.7, 0.7, shape), dtype=torch.float64, device=device, requires_grad=True)


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


@pytest.mark.parametrize("values", [False, True], ids=["plain", "joint_values"])
@pytest.mark.parametrize("device", DEVICES)
def test_dynamics_match_the_scalar_library(device, values):
    model = with_values(mimic_model()) if values else mimic_model()
    assert model.nv == 3
    count = 5
    q, v, x = (leaf((count, model.nv), device, seed) for seed in (1, 2, 3))
    a, tau = at.aba(model, q, v, x), at.rnea(model, q, v, x)
    product = at.mass_matvec(model, q, x)
    solved = at.inverse_mass_matvec(model, q, x)
    for i in range(count):
        q_i, v_i, x_i = to_numpy(q)[i], to_numpy(v)[i], to_numpy(x)[i]
        M = arti.crba(model, q_i)
        np.testing.assert_allclose(to_numpy(a)[i], arti.aba(model, q_i, v_i, x_i), atol=1e-10)
        np.testing.assert_allclose(to_numpy(tau)[i], arti.rnea(model, q_i, v_i, x_i), atol=1e-10)
        np.testing.assert_allclose(to_numpy(product)[i], M @ x_i, atol=1e-10)
        np.testing.assert_allclose(to_numpy(solved)[i], np.linalg.solve(M, x_i), atol=1e-10)


@pytest.mark.parametrize("values", [False, True], ids=["plain", "joint_values"])
@pytest.mark.parametrize("device", DEVICES)
def test_dynamics_gradcheck(device, values):
    model = with_values(mimic_model()) if values else mimic_model()
    q, v, x = (leaf((2, model.nv), device, seed) for seed in (1, 2, 3))
    check = lambda f, *args: torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5, rtol=1e-4)
    assert check(lambda q, v, x: at.aba(model, q, v, x), q, v, x)
    assert check(lambda q, v, x: at.rnea(model, q, v, x), q, v, x)
    assert check(lambda q, x: at.mass_matvec(model, q, x), q, x)
    assert check(lambda q, x: at.inverse_mass_matvec(model, q, x), q, x)


@pytest.mark.parametrize("device", DEVICES)
def test_frames_and_center_of_mass(device):
    model = mimic_model()
    frames = [model.num_frames - 2, model.num_frames - 1]
    count = 3
    q, v, a = (leaf((count, model.nv), device, seed) for seed in (1, 2, 3))
    velocity = at.frame_velocity(model, q, v, frames)
    com = at.center_of_mass(model, q)
    for i in range(count):
        q_i, v_i, a_i = to_numpy(q)[i], to_numpy(v)[i], to_numpy(a)[i]
        expected = arti.frame_kinematics(model, q_i, frames, v_i, a_i)
        np.testing.assert_allclose(to_numpy(velocity)[i], expected[1], atol=1e-10)
        scalar_com = arti.center_of_mass(model, q_i)
        np.testing.assert_allclose(to_numpy(com)[i], scalar_com[0] if isinstance(scalar_com, tuple) else scalar_com, atol=1e-10)
    check = lambda f, *args: torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5, rtol=1e-4)
    assert check(lambda q: at.frame_placement(model, q, frames), q)
    assert check(lambda q, v: at.frame_velocity(model, q, v, frames), q, v)
    assert check(lambda q, v, a: at.frame_acceleration(model, q, v, a, frames), q, v, a)
    assert check(lambda q: at.center_of_mass(model, q), q)


@pytest.mark.parametrize("device", DEVICES)
def test_forward_mode_is_the_adjoint_of_reverse(device):
    model = with_values(mimic_model())
    frame = model.num_frames - 1
    count = 3
    for function, inputs in ((lambda q, v, x: at.aba(model, q, v, x), 3),
                             (lambda q, v, x: at.rnea(model, q, v, x), 3),
                             (lambda q, x: at.inverse_mass_matvec(model, q, x), 2),
                             (lambda q, v: at.frame_velocity(model, q, v, frame), 2),
                             (lambda q: at.center_of_mass(model, q), 1),
                             (lambda q: at.center_of_mass_jacobian(model, q), 1),
                             (lambda q: at.frame_jacobian(model, q, frame), 1),
                             (lambda q: at.body_jacobian(model, q, model.num_bodies - 1), 1)):
        primals = [leaf((count, model.nv), device, seed) for seed in range(1, inputs + 1)]
        tangents = [leaf((count, model.nv), device, seed).detach() for seed in range(11, 11 + inputs)]
        with fwad.dual_level():
            out, tangent = fwad.unpack_dual(function(*[fwad.make_dual(p.detach(), t) for p, t in zip(primals, tangents)]))
        weight = leaf(out.shape, device, 21).detach()
        (function(*primals) * weight).sum().backward()
        adjoint = sum(float((p.grad * t).sum()) for p, t in zip(primals, tangents))
        assert abs(adjoint - float((tangent * weight).sum())) < 1e-8


@pytest.mark.parametrize("device", DEVICES)
def test_per_robot_parameters(device):
    model = mimic_model()
    count = 3
    workspace = at.make_workspace(model, count, device=device)
    rng = np.random.default_rng(1)
    armature, damping = rng.uniform(0.05, 0.3, (2, count, model.nv))
    friction, scale = rng.uniform(0.05, 0.2, (count, model.nv)), rng.uniform(0.2, 0.4, (count, model.nv))
    at.upload_armature(workspace, armature)
    at.upload_damping(workspace, damping)
    at.upload_friction(workspace, friction, scale)
    q, v, tau = (leaf((count, model.nv), device, seed) for seed in (1, 2, 3))
    a = at.aba(model, q, v, tau, workspace=workspace)
    a.sum().backward()
    for i in range(count):
        robot = model.with_armature(armature[i]).with_damping(damping[i]).with_friction(friction[i], scale[i])
        q_i, v_i, tau_i = to_numpy(q)[i], to_numpy(v)[i], to_numpy(tau)[i]
        np.testing.assert_allclose(to_numpy(a)[i], arti.aba(robot, q_i, v_i, tau_i), atol=1e-10)
        _, tau_bar, q_bar, v_bar = arti.aba_vjp(robot, q_i, v_i, tau_i, np.ones(model.nv))
        np.testing.assert_allclose(to_numpy(q.grad)[i], q_bar, atol=1e-9)
        np.testing.assert_allclose(to_numpy(v.grad)[i], v_bar, atol=1e-9)
        np.testing.assert_allclose(to_numpy(tau.grad)[i], tau_bar, atol=1e-9)


def test_batch_bindings_match_the_scalar_library():
    model = mimic_model()
    frames = [model.num_frames - 1]
    count = 5
    rng = np.random.default_rng(3)
    q, v, a = rng.uniform(-0.5, 0.5, (3, model.nv, count))
    workspace = batch.BatchWorkspace(model, count)
    pose, velocity, acceleration = batch.frame_kinematics(workspace, q, frames, v, a)
    pose_bar = rng.uniform(-1, 1, (1, 6, count))
    q_bar, _, _ = batch.frame_kinematics_vjp(workspace, q, frames, pose_bar)
    com_bar = rng.uniform(-1, 1, (3, count))
    com_q_bar = batch.center_of_mass_vjp(workspace, q, com_bar)
    for i in range(count):
        expected = arti.frame_kinematics(model, q[:, i], frames, v[:, i], a[:, i])
        np.testing.assert_allclose(pose[..., i], expected[0], atol=1e-10)
        np.testing.assert_allclose(velocity[..., i], expected[1], atol=1e-10)
        np.testing.assert_allclose(acceleration[..., i], expected[2], atol=1e-10)
        cotangents = arti.frame_kinematics_vjp(model, q[:, i], frames, pose_bar[..., i])
        np.testing.assert_allclose(q_bar[:, i], cotangents[0], atol=1e-10)
        np.testing.assert_allclose(com_q_bar[:, i], arti.center_of_mass_vjp(model, q[:, i], com_bar[:, i]), atol=1e-10)
        J = arti.center_of_mass_jacobian(model, q[:, i])
        np.testing.assert_allclose(com_q_bar[:, i], J.T @ com_bar[:, i], atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_frame_jacobian(device):
    model = mimic_model()
    frame = model.num_frames - 2
    count = 2
    q = leaf((count, model.nv), device, 1)
    jacobian = at.frame_jacobian(model, q, frame)
    for i in range(count):
        np.testing.assert_allclose(to_numpy(jacobian)[i], arti.frame_jacobian(model, to_numpy(q)[i], frame), atol=1e-10)
    assert torch.autograd.gradcheck(lambda q: at.frame_jacobian(model, q, frame), (q,), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_center_of_mass_jacobian(device):
    model = mimic_model()
    count = 2
    q = leaf((count, model.nv), device, 1)
    dq = leaf((count, model.nv), device, 2).detach()
    jacobian = at.center_of_mass_jacobian(model, q)
    for i in range(count):
        np.testing.assert_allclose(to_numpy(jacobian)[i], arti.center_of_mass_jacobian(model, to_numpy(q)[i]), atol=1e-10)
    assert torch.autograd.gradcheck(lambda q: at.center_of_mass_jacobian(model, q), (q,), eps=1e-6, atol=1e-5, rtol=1e-4)
    with fwad.dual_level():
        tangent = fwad.unpack_dual(at.center_of_mass_jacobian(model, fwad.make_dual(q.detach(), dq))).tangent
    for i in range(count):
        np.testing.assert_allclose(
            to_numpy(tangent)[i],
            arti.center_of_mass_jacobian_time_derivative(model, to_numpy(q)[i], to_numpy(dq)[i]), atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_center_of_mass_ignores_the_universe(device):
    # Mass welded to the universe, as a merged fixed base link leaves it, is not part of the robot.
    model = mimic_model().with_inertia(0, arti.Inertia(5.0, np.array([0.3, 0.1, 0.2]), np.eye(3) * 0.1))
    count = 2
    q = leaf((count, model.nv), device, 1)
    dq = leaf((count, model.nv), device, 2).detach()
    com_bar = leaf((count, 3), device, 3).detach()
    jacobian_bar = leaf((count, 3, model.nv), device, 4).detach()
    com = at.center_of_mass(model, q)
    jacobian = at.center_of_mass_jacobian(model, q)
    grad_com, = torch.autograd.grad((com * com_bar).sum(), q)
    grad_jacobian, = torch.autograd.grad((jacobian * jacobian_bar).sum(), q)
    with fwad.dual_level():
        tangent = fwad.unpack_dual(at.center_of_mass_jacobian(model, fwad.make_dual(q.detach(), dq))).tangent
    for i in range(count):
        q_i, dq_i = to_numpy(q)[i], to_numpy(dq)[i]
        J = arti.center_of_mass_jacobian(model, q_i)
        rate = arti.center_of_mass_jacobian_time_derivative(model, q_i, dq_i)
        np.testing.assert_allclose(to_numpy(com)[i], arti.center_of_mass(model, q_i), atol=1e-10)
        np.testing.assert_allclose(to_numpy(jacobian)[i], J, atol=1e-10)
        np.testing.assert_allclose(to_numpy(tangent)[i], rate, atol=1e-9)
        np.testing.assert_allclose(to_numpy(grad_com)[i], J.T @ to_numpy(com_bar)[i], atol=1e-9)
        np.testing.assert_allclose(float(to_numpy(grad_jacobian)[i] @ dq_i),
                                   float(np.sum(to_numpy(jacobian_bar)[i] * rate)), atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_center_of_mass_jacobian_per_robot_masses(device):
    model = mimic_model()
    count, bodies = 3, model.num_bodies
    rng = np.random.default_rng(3)
    base = [model.inertia(body) for body in range(bodies)]
    scale = rng.uniform(0.5, 2.0, (count, bodies))
    masses = np.array([[base[b].mass * scale[i, b] for b in range(bodies)] for i in range(count)])
    coms = np.array([[base[b].com + rng.uniform(-0.01, 0.01, 3) for b in range(bodies)] for i in range(count)])
    inertias = np.array([[base[b].inertia_com * scale[i, b] for b in range(bodies)] for i in range(count)])
    workspace = at.make_workspace(model, count, device=device)
    at.upload_inertias(workspace, masses, coms, inertias)
    q = leaf((count, model.nv), device, 1)
    dq = leaf((count, model.nv), device, 2).detach()
    weight = leaf((count, 3, model.nv), device, 3).detach()
    jacobian = at.center_of_mass_jacobian(model, q, workspace=workspace)
    (jacobian * weight).sum().backward()
    with fwad.dual_level():
        tangent = fwad.unpack_dual(
            at.center_of_mass_jacobian(model, fwad.make_dual(q.detach(), dq), workspace=workspace)).tangent
    for i in range(count):
        robot = model.with_inertias([arti.Inertia(masses[i, b], coms[i, b], inertias[i, b]) for b in range(bodies)])
        q_i, dq_i = to_numpy(q)[i], to_numpy(dq)[i]
        expected, expected_tangent = arti.center_of_mass_jacobian_jvp(robot, q_i, dq_i)
        np.testing.assert_allclose(to_numpy(jacobian)[i], expected, atol=1e-10)
        np.testing.assert_allclose(to_numpy(tangent)[i], expected_tangent, atol=1e-9)
        np.testing.assert_allclose(to_numpy(q.grad)[i],
                                   arti.center_of_mass_jacobian_vjp(robot, q_i, to_numpy(weight)[i].T), atol=1e-9)
    assert not np.allclose(to_numpy(jacobian)[0], to_numpy(jacobian)[1])


@pytest.mark.parametrize("device", DEVICES)
def test_body_jacobian(device):
    model = mimic_model()
    count = 2
    q = leaf((count, model.nv), device, 1)
    dq = leaf((count, model.nv), device, 2).detach()
    for body in (model.num_bodies - 1, model.num_bodies - 2):
        jacobian = at.body_jacobian(model, q, body)
        with fwad.dual_level():
            tangent = fwad.unpack_dual(at.body_jacobian(model, fwad.make_dual(q.detach(), dq), body)).tangent
        for i in range(count):
            q_i, dq_i = to_numpy(q)[i], to_numpy(dq)[i]
            np.testing.assert_allclose(to_numpy(jacobian)[i], arti.body_jacobian(model, q_i, body), atol=1e-10)
            np.testing.assert_allclose(to_numpy(tangent)[i], arti.body_jacobian_time_derivative(model, q_i, dq_i, body),
                                       atol=1e-9)
        assert torch.autograd.gradcheck(lambda q: at.body_jacobian(model, q, body), (q,), eps=1e-6, atol=1e-5, rtol=1e-4)
    with pytest.raises(IndexError):
        at.body_jacobian(model, q, model.num_bodies)

