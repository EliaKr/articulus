"""articulus.torch frame kinematics and center of mass: values against the scalar library, and the
analytical VJPs and JVPs against differences and against each other."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402
import torch.autograd.forward_ad as fwad  # noqa: E402

cu = arti.cuda
needs_cuda = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")
DEVICES = ["cpu", pytest.param("cuda:0", marks=needs_cuda)]
CONFIG_DEVICES = [("cpu", "cpu"), pytest.param("cuda:0", "cuda:0", marks=needs_cuda)]


def add_frames(model):
    last = model.num_bodies - 1
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.05, -0.2]
    placement[:2, :2] = [[0.8, -0.6], [0.6, 0.8]]
    model.add_frame("tip", last, placement)
    placement = np.eye(4)
    placement[:3, 3] = [-0.1, 0.02, 0.3]
    model.add_frame("middle", max(last // 2, 1), placement)
    return model


def fixed_base_model(count=4):
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        parent = 0 if i == 0 else model.num_bodies - 1
        model.add_body(f"link{i}", parent, arti.Joint.revolute(axis), placement, inertia)
    return add_frames(model)


def floating_model():
    model = arti.Model()
    base = model.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(2):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        model.add_body(f"leg{i}", base, arti.Joint.revolute(axis), placement, inertia)
    return add_frames(model)


def frames_of(model):
    return [model.num_frames - 2, model.num_frames - 1]


def leaf(shape, device="cpu", seed=0):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-0.6, 0.6, shape), dtype=torch.float64, device=device,
                        requires_grad=True)


def config(model, xi, a0, a1):
    configuration = at.Configuration(model)
    configuration[1] = at.SE3.exp(xi)
    configuration[2] = a0
    configuration[3] = a1
    return configuration


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


@pytest.mark.parametrize("device", DEVICES)
def test_values_match_the_scalar_library(device):
    model = fixed_base_model()
    frames = frames_of(model)
    count = 5
    q, v, a = leaf((count, model.nv), device, 1), leaf((count, model.nv), device, 2), leaf((count, model.nv), device, 3)
    pose, velocity, acceleration = at.frame_kinematics(model, q, v, a, frames)
    rotation, translation = at.frame_placement(model, q, frames)
    assert pose.value.shape == (count, 2, 7) and pose.carrier.shape == (count, 2, 6)
    assert velocity.shape == (count, 2, 6) and rotation.shape == (count, 2, 3, 3)
    for i in range(count):
        expected_pose, expected_velocity, expected_acceleration = arti.frame_kinematics(
            model, to_numpy(q)[i], frames, to_numpy(v)[i], to_numpy(a)[i])
        np.testing.assert_allclose(to_numpy(rotation)[i].reshape(-1, 9), expected_pose[:, :9], atol=1e-10)
        np.testing.assert_allclose(to_numpy(translation)[i], expected_pose[:, 9:], atol=1e-10)
        np.testing.assert_allclose(to_numpy(velocity)[i], expected_velocity, atol=1e-10)
        np.testing.assert_allclose(to_numpy(acceleration)[i], expected_acceleration, atol=1e-10)
        for f, frame in enumerate(frames):
            np.testing.assert_allclose(arti.frame_jacobian(model, to_numpy(q)[i], frame) @ to_numpy(v)[i],
                                       to_numpy(velocity)[i, f], atol=1e-10)
    # The quaternion agrees with the rotation matrix.
    if device == "cpu":
        world = at.SE3(pose.value, pose.carrier).act(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).expand(count, 2, 3))
        expected = (rotation @ torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)) + translation
        np.testing.assert_allclose(to_numpy(world), to_numpy(expected), atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_one_frame_drops_the_frame_axis(device):
    model = fixed_base_model()
    q, v = leaf((3, model.nv), device, 1), leaf((3, model.nv), device, 2)
    frame = frames_of(model)[0]
    assert at.frame_pose(model, q, frame).value.shape == (3, 7)
    assert at.frame_velocity(model, q, v, frame).shape == (3, 6)
    rotation, translation = at.frame_placement(model, q, frame)
    assert rotation.shape == (3, 3, 3) and translation.shape == (3, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_plain_tensor(device):
    model = fixed_base_model()
    frames = frames_of(model)
    count = 2
    q, v, a = leaf((count, model.nv), device, 1), leaf((count, model.nv), device, 2), leaf((count, model.nv), device, 3)
    check = lambda f, *args: torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5, rtol=1e-4)
    assert check(lambda q: at.frame_placement(model, q, frames), q)
    assert check(lambda q, v: at.frame_velocity(model, q, v, frames), q, v)
    assert check(lambda q, v, a: at.frame_acceleration(model, q, v, a, frames), q, v, a)
    both = lambda f, *args: torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True)  # noqa: E731
    for reference in (arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD):
        assert both(lambda q, v: at.frame_velocity(model, q, v, frames, reference=reference), q, v)
        assert both(lambda q, v, a: at.frame_acceleration(model, q, v, a, frames, reference=reference), q, v, a)
        assert both(lambda q, v, a: at.frame_kinematics(model, q, v, a, frames, reference=reference)[1:], q, v, a)
    assert check(lambda q: at.center_of_mass(model, q), q)


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_gradcheck_configuration(device, xi_device, reference):
    model = floating_model()
    frames = frames_of(model)
    count = 2
    xi = leaf((count, 6), xi_device, 1)
    a0, a1 = leaf((count, 1), xi_device, 2), leaf((count, 1), xi_device, 3)
    v, a = leaf((count, model.nv), device, 4), leaf((count, model.nv), device, 5)
    check = lambda f, *args: torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5, rtol=1e-4,  # noqa: E731
                                                      check_forward_ad=xi_device == device)
    assert check(lambda xi, a0, a1, v: at.frame_velocity(model, config(model, xi, a0, a1), v, frames, reference=reference), xi, a0, a1, v)
    assert check(lambda xi, a0, a1, v, a: at.frame_acceleration(model, config(model, xi, a0, a1), v, a, frames, reference=reference),
                 xi, a0, a1, v, a)
    if reference != arti.ReferenceFrame.LOCAL:
        return
    if xi_device == device:
        assert check(lambda xi, a0, a1: at.frame_placement(model, config(model, xi, a0, a1), frames), xi, a0, a1)
        assert check(lambda xi, a0, a1: at.center_of_mass(model, config(model, xi, a0, a1)), xi, a0, a1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_reference_matches_the_scalar_library(device, reference):
    model = fixed_base_model()
    frame = frames_of(model)[0]
    count = 2
    q, v = leaf((count, model.nv), device, 1), leaf((count, model.nv), device, 2)
    velocity = at.frame_velocity(model, q, v, frame, reference=reference)
    for i in range(count):
        J = arti.frame_jacobian(model, to_numpy(q)[i], frame, reference)
        np.testing.assert_allclose(to_numpy(velocity)[i], J @ to_numpy(v)[i], atol=1e-10)
    assert torch.autograd.gradcheck(lambda q, v: at.frame_velocity(model, q, v, frame, reference=reference),
                                    (q, v), eps=1e-6, atol=1e-5, rtol=1e-4)
    # The native motions in `reference` (scalar binding) against the expressed local ones.
    a = leaf((count, model.nv), device, 3)
    frames = frames_of(model)
    for i in range(count):
        x, y, z = (to_numpy(t)[i] for t in (q, v, a))
        pose, local_v, local_a = arti.frame_kinematics(model, x, frames, y, z)
        _, ref_v, ref_a = arti.frame_kinematics(model, x, frames, y, z, reference=reference)
        for local, expressed in ((local_v, ref_v), (local_a, ref_a)):
            for k in range(len(frames)):
                R, p = pose[k, :9].reshape(3, 3), pose[k, 9:]
                angular, linear = R @ local[k, :3], R @ local[k, 3:]
                if reference == arti.ReferenceFrame.WORLD:
                    linear = linear + np.cross(p, angular)
                np.testing.assert_allclose(expressed[k], np.concatenate([angular, linear]), atol=1e-12)


def test_pose_carrier_composes_with_se3():
    model = floating_model()
    frames = frames_of(model)
    count = 2
    xi, a0, a1 = leaf((count, 6), "cpu", 1), leaf((count, 1), "cpu", 2), leaf((count, 1), "cpu", 3)
    target = at.SE3.exp(torch.tensor(np.random.default_rng(9).uniform(-0.5, 0.5, (count, 2, 6)), dtype=torch.float64))

    def residual(xi, a0, a1):
        pose = at.frame_pose(model, config(model, xi, a0, a1), frames)
        return at.log6(pose, target)
    assert torch.autograd.gradcheck(residual, (xi, a0, a1), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_analytical_jvp_is_the_adjoint_of_the_vjp(device, reference):
    model = fixed_base_model()
    frames = frames_of(model)
    count = 3
    q, v, a = leaf((count, model.nv), device, 1), leaf((count, model.nv), device, 2), leaf((count, model.nv), device, 3)
    dq, dv, da = (leaf((count, model.nv), device, seed).detach() for seed in (4, 5, 6))
    with fwad.dual_level():
        _, _, velocity, acceleration = _dual_call(model, q, v, a, dq, dv, da, frames, reference)
        velocity_primal, velocity_tangent = fwad.unpack_dual(velocity)
        acceleration_primal, acceleration_tangent = fwad.unpack_dual(acceleration)
    assert velocity_tangent is not None and acceleration_tangent is not None
    w_v, w_a = leaf(velocity_primal.shape, device, 7).detach(), leaf(acceleration_primal.shape, device, 8).detach()
    _, _, velocity, acceleration = at._frame_call(model, q, v, a, frames, ("se3", "velocity", "acceleration"), 0, 0, None,
                                                  reference)
    ((velocity * w_v).sum() + (acceleration * w_a).sum()).backward()
    adjoint = (q.grad * dq).sum() + (v.grad * dv).sum() + (a.grad * da).sum()
    tangent = (velocity_tangent * w_v).sum() + (acceleration_tangent * w_a).sum()
    assert abs(float(adjoint - tangent)) < 1e-9


def _dual_call(model, q, v, a, dq, dv, da, frames, reference=arti.ReferenceFrame.LOCAL):
    return at._frame_call(model, fwad.make_dual(q.detach(), dq), fwad.make_dual(v.detach(), dv),
                          fwad.make_dual(a.detach(), da), frames, ("se3", "velocity", "acceleration"), 0, 0, None,
                          reference)


@pytest.mark.parametrize("device", DEVICES)
def test_center_of_mass_jvp_matches_the_jacobian(device):
    model = fixed_base_model()
    count = 3
    q = leaf((count, model.nv), device, 1).detach()
    dq = leaf((count, model.nv), device, 4).detach()
    with fwad.dual_level():
        _, tangent = fwad.unpack_dual(at.center_of_mass(model, fwad.make_dual(q, dq)))
    for i in range(count):
        J = arti.center_of_mass_jacobian(model, to_numpy(q)[i])
        np.testing.assert_allclose(to_numpy(tangent)[i], J @ to_numpy(dq)[i], atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_center_of_mass_uses_each_robots_masses(device):
    count = 3
    model = fixed_base_model()
    q = leaf((count, model.nv), device, 1)
    workspace = at.make_workspace(model, count, device=device)
    masses = np.array([[model.inertia(body).mass * (1.0 + robot + body / 5.0) for body in range(model.num_bodies)] for robot in range(count)])
    coms = np.stack([[model.inertia(body).com for body in range(model.num_bodies)]] * count)
    inertias = np.stack([[model.inertia(body).inertia_com for body in range(model.num_bodies)]] * count)
    at.upload_inertias(workspace, masses, coms, inertias)
    com = at.center_of_mass(model, q, workspace=workspace)
    cotangent = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64, device=q.device)
    (com * cotangent).sum().backward()
    q_n = to_numpy(q)
    for i in range(count):
        robot = model.with_inertias([arti.Inertia(masses[i, b], coms[i, b], inertias[i, b]) for b in range(model.num_bodies)])
        np.testing.assert_allclose(to_numpy(com)[i], arti.center_of_mass(robot, q_n[i])[0] if isinstance(arti.center_of_mass(robot, q_n[i]), tuple) else arti.center_of_mass(robot, q_n[i]), atol=1e-10)
        np.testing.assert_allclose(to_numpy(q.grad)[i], arti.center_of_mass_jacobian(robot, q_n[i]).T @ to_numpy(cotangent), atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_backward_refuses_changed_parameters(device):
    count = 3
    model = fixed_base_model()
    q = leaf((count, model.nv), device, 1)
    workspace = at.make_workspace(model, count, device=device)
    com = at.center_of_mass(model, q, workspace=workspace)
    gravity = torch.tensor(np.tile([0.0, 0.0, -1.0], (count, 1)))
    at.upload_gravity(workspace, gravity)
    with pytest.raises(RuntimeError, match="parameters changed"):
        com.sum().backward()


@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_scalar_and_batch_bindings(reference):
    import articulus.batch as batch
    model = fixed_base_model()
    frames = frames_of(model)
    count = 5
    rng = np.random.default_rng(3)
    q, v, a = rng.uniform(-0.5, 0.5, (3, count, model.nv))
    workspace = batch.BatchWorkspace(model, count)
    pose, velocity, acceleration = batch.frame_kinematics(workspace, q, frames, v, a, reference=reference)
    assert pose.shape == (count, 2, 12) and velocity.shape == (count, 2, 6)
    pose_bar, velocity_bar, acceleration_bar = rng.uniform(-1, 1, (3, count, 2, 6))
    q_bar, v_bar, a_bar = batch.frame_kinematics_vjp(
        workspace, q, frames, pose_bar, velocity_bar, acceleration_bar, v, a, reference=reference)
    dq, dv, da = rng.uniform(-1, 1, (3, count, model.nv))
    pose_t, velocity_t, acceleration_t = batch.frame_kinematics_jvp(workspace, q, frames, dq, v, dv, a, da)
    for i in range(count):
        expected = arti.frame_kinematics(model, q[i], frames, v[i], a[i], reference=reference)
        np.testing.assert_allclose(pose[i], expected[0], atol=1e-10)
        np.testing.assert_allclose(velocity[i], expected[1], atol=1e-10)
        np.testing.assert_allclose(acceleration[i], expected[2], atol=1e-10)
        tangents = arti.frame_kinematics_jvp(model, q[i], frames, dq[i], v[i], dv[i], a[i], da[i], reference=reference)
        if reference == arti.ReferenceFrame.LOCAL:
            np.testing.assert_allclose(pose_t[i], tangents[0], atol=1e-10)
            np.testing.assert_allclose(velocity_t[i], tangents[1], atol=1e-10)
            np.testing.assert_allclose(acceleration_t[i], tangents[2], atol=1e-10)
        cotangents = arti.frame_kinematics_vjp(
            model, q[i], frames, pose_bar[i], velocity_bar[i], acceleration_bar[i], v[i], a[i], reference=reference)
        np.testing.assert_allclose(q_bar[i], cotangents[0], atol=1e-10)
        np.testing.assert_allclose(v_bar[i], cotangents[1], atol=1e-10)
        np.testing.assert_allclose(a_bar[i], cotangents[2], atol=1e-10)
        lhs = q_bar[i] @ dq[i] + v_bar[i] @ dv[i] + a_bar[i] @ da[i]
        rhs = (np.sum(pose_bar[i] * tangents[0]) + np.sum(velocity_bar[i] * tangents[1])
               + np.sum(acceleration_bar[i] * tangents[2]))
        assert abs(lhs - rhs) < 1e-10
    com_bar = rng.uniform(-1, 1, (count, 3))
    com_q_bar = batch.center_of_mass_vjp(workspace, q, com_bar)
    for i in range(count):
        np.testing.assert_allclose(com_q_bar[i], arti.center_of_mass_vjp(model, q[i], com_bar[i]), atol=1e-10)


@pytest.mark.parametrize("make_model", [fixed_base_model, floating_model])
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_batch_jacobian_vjps_match_the_scalar_library(make_model, reference):
    import articulus.batch as batch
    model = make_model()
    count = 5
    rng = np.random.default_rng(4)
    q = np.stack([np.asarray(arti.random_configuration(model, seed=i)) for i in range(count)])
    workspace = batch.BatchWorkspace(model, count)
    jacobian_bar = rng.uniform(-1, 1, (count, 6, model.nv))     # the shape frame_jacobian returns
    frame, body = frames_of(model)[0], model.num_bodies - 1
    frame_q_bar = batch.frame_jacobian_vjp(workspace, q, frame, jacobian_bar, reference=reference)
    body_q_bar = batch.body_jacobian_vjp(workspace, q, body, jacobian_bar, reference=reference)
    assert frame_q_bar.shape == (count, model.nv)
    for i in range(count):
        bar = np.ascontiguousarray(jacobian_bar[i].T)
        np.testing.assert_allclose(
            frame_q_bar[i], arti.frame_jacobian_vjp(model, q[i], frame, bar, reference=reference), atol=1e-10)
        np.testing.assert_allclose(
            body_q_bar[i], arti.body_jacobian_vjp(model, q[i], body, bar, reference=reference), atol=1e-10)
    with pytest.raises(ValueError, match="shape"):
        batch.frame_jacobian_vjp(workspace, q, frame, np.zeros((count, 6, model.nv + 1)), reference=reference)


@pytest.mark.parametrize("device", DEVICES)
def test_bad_frame_raises(device):
    model = fixed_base_model()
    q = leaf((2, model.nv), device, 1)
    with pytest.raises(IndexError, match="frame index"):
        at.frame_pose(model, q, model.num_frames)


# ---- the analytical JVPs of the dynamics, reached through PyTorch's forward API -----------------


DYNAMICS = {
    "aba": (lambda model, q, y, z, **call: at.aba(model, q, y, z, **call), 3),
    "rnea": (lambda model, q, y, z, **call: at.rnea(model, q, y, z, **call), 3),
    "mass_matvec": (lambda model, q, x, **call: at.mass_matvec(model, q, x, **call), 2),
    "inverse_mass_matvec": (lambda model, q, x, **call: at.inverse_mass_matvec(model, q, x, **call), 2),
}


def with_joint_values(model):
    nv = model.nv
    return model.with_armature(np.full(nv, 0.1)).with_damping(np.full(nv, 0.2)).with_friction(np.full(nv, 0.1), 0.3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", DYNAMICS)
@pytest.mark.parametrize("joint_values", [False, True], ids=["plain", "joint_values"])
def test_dynamics_jvp_is_the_adjoint_of_the_vjp(device, op, joint_values):
    model = fixed_base_model()
    model = with_joint_values(model) if joint_values else model
    count = 3
    function, inputs = DYNAMICS[op]
    primals = [leaf((count, model.nv), device, seed) for seed in range(1, inputs + 1)]
    tangents = [leaf((count, model.nv), device, seed).detach() for seed in range(11, 11 + inputs)]
    with fwad.dual_level():
        duals = [fwad.make_dual(p.detach(), t) for p, t in zip(primals, tangents)]
        output, tangent = fwad.unpack_dual(function(model, *duals))
    assert tangent is not None
    weight = leaf(output.shape, device, 21).detach()
    (function(model, *primals) * weight).sum().backward()
    adjoint = sum((p.grad * t).sum() for p, t in zip(primals, tangents))
    assert abs(float(adjoint - (tangent * weight).sum())) < 1e-8


@pytest.mark.parametrize("device", DEVICES)
def test_dynamics_jvp_with_some_tangents_and_per_robot_values(device):
    model = fixed_base_model()
    count = 3
    workspace = at.make_workspace(model, count, device=device)
    rng = np.random.default_rng(2)
    at.upload_damping(workspace, torch.as_tensor(rng.uniform(0.1, 0.5, (count, model.nv))))
    q, v, tau = (leaf((count, model.nv), device, seed) for seed in (1, 2, 3))
    dv = leaf((count, model.nv), device, 12).detach()
    with fwad.dual_level():
        _, tangent = fwad.unpack_dual(at.aba(model, q.detach(), fwad.make_dual(v.detach(), dv), tau.detach(), workspace=workspace))
    weight = leaf((count, model.nv), device, 21).detach()
    (at.aba(model, q, v, tau, workspace=workspace) * weight).sum().backward()
    assert abs(float((v.grad * dv).sum() - (tangent * weight).sum())) < 1e-8


# ---- J(q) is differentiable ----------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_frame_jacobian_values_and_gradcheck(device, reference):
    model = fixed_base_model()
    frame = frames_of(model)[0]
    count = 2
    q = leaf((count, model.nv), device, 1)
    jacobian = at.frame_jacobian(model, q, frame, reference=reference)
    assert jacobian.shape == (count, 6, model.nv)
    for i in range(count):
        np.testing.assert_allclose(to_numpy(jacobian)[i], arti.frame_jacobian(model, to_numpy(q)[i], frame, reference), atol=1e-10)
    assert torch.autograd.gradcheck(lambda q: at.frame_jacobian(model, q, frame, reference=reference), (q,), eps=1e-6, atol=1e-5, rtol=1e-4,
                                    check_forward_ad=True)


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_frame_jacobian_through_configuration(device, xi_device, reference):
    model = floating_model()
    frame = frames_of(model)[0]
    count = 2
    xi = leaf((count, 6), xi_device, 1)
    a0, a1 = leaf((count, 1), xi_device, 2), leaf((count, 1), xi_device, 3)
    if xi_device == device:
        assert torch.autograd.gradcheck(lambda xi, a0, a1: at.frame_jacobian(model, config(model, xi, a0, a1), frame, reference=reference),
                                        (xi, a0, a1), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_frame_jacobian_forward_mode_is_the_adjoint_of_reverse(device, reference):
    model = fixed_base_model()
    frame = frames_of(model)[0]
    count = 3
    q = leaf((count, model.nv), device, 1)
    dq = leaf((count, model.nv), device, 2).detach()
    with fwad.dual_level():
        out, tangent = fwad.unpack_dual(at.frame_jacobian(model, fwad.make_dual(q.detach(), dq), frame, reference=reference))
    weight = leaf(out.shape, device, 3).detach()
    (at.frame_jacobian(model, q, frame, reference=reference) * weight).sum().backward()
    assert abs(float((q.grad * dq).sum() - (tangent * weight).sum())) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_body_jacobian_values_and_gradcheck(device, reference):
    model = fixed_base_model()
    body = model.num_bodies - 1
    count = 2
    q = leaf((count, model.nv), device, 1)
    jacobian = at.body_jacobian(model, q, body, reference=reference)
    assert jacobian.shape == (count, 6, model.nv)
    for i in range(count):
        np.testing.assert_allclose(to_numpy(jacobian)[i], arti.body_jacobian(model, to_numpy(q)[i], body, reference), atol=1e-10)
    assert torch.autograd.gradcheck(lambda q: at.body_jacobian(model, q, body, reference=reference), (q,), eps=1e-6, atol=1e-5, rtol=1e-4,
                                    check_forward_ad=True)


@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_frame_jacobian_scalar_bindings_against_differences(reference):
    model = floating_model()
    frame = frames_of(model)[0]
    body = model.num_bodies - 1
    rng = np.random.default_rng(4)
    q = arti.random_configuration(model, seed=4)
    dq = rng.uniform(-1, 1, model.nv)
    jacobian, tangent = arti.frame_jacobian_jvp(model, q, dq, frame, reference=reference)
    np.testing.assert_allclose(jacobian, arti.frame_jacobian(model, q, frame, reference), atol=1e-12)
    step = 1e-6
    plus = arti.frame_jacobian(model, arti.integrate(model, q, dq, step), frame, reference)
    minus = arti.frame_jacobian(model, arti.integrate(model, q, dq, -step), frame, reference)
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * step), atol=1e-6)
    W = rng.uniform(-1, 1, (model.nv, 6))
    q_bar = arti.frame_jacobian_vjp(model, q, frame, W, reference=reference)
    assert abs(q_bar @ dq - np.sum(W.T * tangent)) < 1e-10
    bJ, bdJ = arti.body_jacobian_jvp(model, q, dq, body, reference=reference)
    np.testing.assert_allclose(bJ, arti.body_jacobian(model, q, body, reference), atol=1e-12)
    bq_bar = arti.body_jacobian_vjp(model, q, body, W, reference=reference)
    assert abs(bq_bar @ dq - np.sum(W.T * bdJ)) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_frame_jacobian_values_and_gradcheck(device, reference):
    model = fixed_base_model()
    frames = frames_of(model)
    assert len(frames) >= 2
    count = 2
    q = leaf((count, model.nv), device, 5)
    jacobians = at.frame_jacobian(model, q, frames, reference=reference)
    assert jacobians.shape == (count, len(frames), 6, model.nv)
    for k, frame in enumerate(frames):
        expected = at.frame_jacobian(model, q.detach(), frame, reference=reference)
        np.testing.assert_allclose(to_numpy(jacobians)[:, k], to_numpy(expected), atol=1e-11)
    assert torch.autograd.gradcheck(
        lambda q: at.frame_jacobian(model, q, frames, reference=reference),
        (q,), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True)
    empty = at.frame_jacobian(model, q.detach(), [], reference=reference)
    assert empty.shape == (count, 0, 6, model.nv)


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_frame_jacobian_through_configuration(device, xi_device, reference):
    model = floating_model()
    frames = frames_of(model)
    count = 2
    xi = leaf((count, 6), xi_device, 1)
    a0, a1 = leaf((count, 1), xi_device, 2), leaf((count, 1), xi_device, 3)
    if xi_device == device:
        assert torch.autograd.gradcheck(
            lambda xi, a0, a1: at.frame_jacobian(model, config(model, xi, a0, a1), frames, reference=reference),
            (xi, a0, a1), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True)


@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_frame_jacobian_scalar_and_batch_bindings(reference):
    import articulus.batch as batch
    model = floating_model()
    frames = frames_of(model)
    rng = np.random.default_rng(7)
    count = 4
    q = np.stack([np.asarray(arti.random_configuration(model, seed=10 + i)) for i in range(count)])
    dq = rng.uniform(-1, 1, (count, model.nv))
    bar = rng.uniform(-1, 1, (count, len(frames), 6, model.nv))
    ws = batch.BatchWorkspace(model, count)

    J_batch = batch.frame_jacobian(ws, q, frames, reference)
    J_jvp_batch, dJ_batch = batch.frame_jacobian_jvp(ws, q, dq, frames, reference=reference)
    q_bar_batch = batch.frame_jacobian_vjp(ws, q, frames, bar, reference=reference)
    assert J_batch.shape == (count, len(frames), 6, model.nv)
    assert dJ_batch.shape == (count, len(frames), 6, model.nv)
    assert q_bar_batch.shape == (count, model.nv)
    np.testing.assert_allclose(J_jvp_batch, J_batch, atol=1e-12)

    for i in range(count):
        J_s = arti.frame_jacobian(model, q[i], frames, reference)
        J_jvp_s, dJ_s = arti.frame_jacobian_jvp(model, q[i], dq[i], frames, reference=reference)
        bar_cols = np.ascontiguousarray(np.swapaxes(bar[i], 1, 2))
        q_bar_s = arti.frame_jacobian_vjp(model, q[i], frames, bar_cols, reference=reference)
        np.testing.assert_allclose(J_batch[i], J_s, atol=1e-11)
        np.testing.assert_allclose(J_jvp_s, J_s, atol=1e-12)
        np.testing.assert_allclose(dJ_batch[i], dJ_s, atol=1e-11)
        np.testing.assert_allclose(q_bar_batch[i], q_bar_s, atol=1e-11)
        assert abs(q_bar_s @ dq[i] - np.sum(bar[i] * dJ_s)) < 1e-10
        for k, f in enumerate(frames):
            np.testing.assert_allclose(J_s[k], arti.frame_jacobian(model, q[i], f, reference), atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_body_jacobian_values_and_gradcheck(device, reference):
    model = fixed_base_model()
    bodies = [model.num_bodies - 1, model.num_bodies // 2, 0]
    count = 2
    q = leaf((count, model.nv), device, 5)
    jacobians = at.body_jacobian(model, q, bodies, reference=reference)
    assert jacobians.shape == (count, len(bodies), 6, model.nv)
    for k, body in enumerate(bodies):
        expected = at.body_jacobian(model, q.detach(), body, reference=reference)
        np.testing.assert_allclose(to_numpy(jacobians)[:, k], to_numpy(expected), atol=1e-11)
    assert torch.autograd.gradcheck(
        lambda q: at.body_jacobian(model, q, bodies, reference=reference),
        (q,), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True)
    empty = at.body_jacobian(model, q, [], reference=reference)
    assert empty.shape == (count, 0, 6, model.nv)
    empty_grad, = torch.autograd.grad(empty.sum(), (q,))
    np.testing.assert_allclose(to_numpy(empty_grad), 0.0, atol=1e-12)


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_body_jacobian_through_configuration(device, xi_device, reference):
    model = floating_model()
    bodies = [model.num_bodies - 1, 1]
    count = 2
    xi = leaf((count, 6), xi_device, 1)
    a0, a1 = leaf((count, 1), xi_device, 2), leaf((count, 1), xi_device, 3)
    if xi_device == device:
        assert torch.autograd.gradcheck(
            lambda xi, a0, a1: at.body_jacobian(model, config(model, xi, a0, a1), bodies, reference=reference),
            (xi, a0, a1), eps=1e-6, atol=1e-5, rtol=1e-4, check_forward_ad=True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_body_jacobian_torch_compile(device, reference):
    model = fixed_base_model()
    bodies = [model.num_bodies - 1, 1]
    q = leaf((3, model.nv), device, 9)

    def fn(q_in):
        return at.body_jacobian(model, q_in, bodies, reference=reference)

    backend = "inductor"
    if str(device).startswith("cuda"):
        try:
            import triton  # noqa: F401
        except ImportError:
            backend = "aot_eager"
    import gc
    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, fullgraph=True, backend=backend)
        expected = fn(q)
        expected_grad, = torch.autograd.grad((expected * 1.3).sum(), (q,))
        actual = compiled(q)
        actual_grad, = torch.autograd.grad((actual * 1.3).sum(), (q,))
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-10, rtol=1e-9)
    finally:
        torch._dynamo.reset()
        gc.collect()


@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_body_jacobian_scalar_batch_and_cuda_bindings(reference):
    import articulus.batch as batch
    model = floating_model()
    bodies = [model.num_bodies - 1, model.num_bodies // 2, 0]
    rng = np.random.default_rng(11)
    count = 4
    q = np.stack([np.asarray(arti.random_configuration(model, seed=20 + i)) for i in range(count)])
    dq = rng.uniform(-1, 1, (count, model.nv))
    bar = rng.uniform(-1, 1, (count, len(bodies), 6, model.nv))
    ws = batch.BatchWorkspace(model, count)

    J_batch = batch.body_jacobian(ws, q, bodies, reference)
    J_jvp_batch, dJ_batch = batch.body_jacobian_jvp(ws, q, dq, bodies, reference=reference)
    q_bar_batch = batch.body_jacobian_vjp(ws, q, bodies, bar, reference=reference)
    assert J_batch.shape == (count, len(bodies), 6, model.nv)
    assert dJ_batch.shape == (count, len(bodies), 6, model.nv)
    assert q_bar_batch.shape == (count, model.nv)
    np.testing.assert_allclose(J_jvp_batch, J_batch, atol=1e-12)

    assert batch.body_jacobian(ws, q, [], reference).shape == (count, 0, 6, model.nv)
    assert arti.body_jacobian(model, q[0], [], reference).shape == (0, 6, model.nv)

    for i in range(count):
        J_s = arti.body_jacobian(model, q[i], bodies, reference)
        J_jvp_s, dJ_s = arti.body_jacobian_jvp(model, q[i], dq[i], bodies, reference=reference)
        bar_cols = np.ascontiguousarray(np.swapaxes(bar[i], 1, 2))
        q_bar_s = arti.body_jacobian_vjp(model, q[i], bodies, bar_cols, reference=reference)
        np.testing.assert_allclose(J_batch[i], J_s, atol=1e-11)
        np.testing.assert_allclose(J_jvp_s, J_s, atol=1e-12)
        np.testing.assert_allclose(dJ_batch[i], dJ_s, atol=1e-11)
        np.testing.assert_allclose(q_bar_batch[i], q_bar_s, atol=1e-11)
        assert abs(q_bar_s @ dq[i] - np.sum(bar[i] * dJ_s)) < 1e-10
        for k, b in enumerate(bodies):
            np.testing.assert_allclose(J_s[k], arti.body_jacobian(model, q[i], b, reference), atol=1e-12)

    if arti.cuda is not None and arti.cuda.is_available() and torch.cuda.is_available():
        cu = arti.cuda
        dm = cu.DeviceModel(model)
        cu_batch = cu.Batch(dm, model, count)
        q_t = torch.tensor(q, device="cuda")
        dq_t = torch.tensor(dq, device="cuda")
        bar_t = torch.tensor(np.ascontiguousarray(bar.transpose(0, 1, 3, 2).reshape(count, -1)), device="cuda")
        cu_batch.upload_cuda(q=q_t)
        cu_batch.upload_tangents_cuda(dq=dq_t)
        for J_cu in (cu.body_jacobian_cuda(cu_batch, bodies, reference=reference),
                     cu.body_jacobian_cuda(dm, q_t, bodies, reference=reference)):
            got = J_cu.cpu().numpy().reshape(count, len(bodies), model.nv, 6).transpose(0, 1, 3, 2)
            np.testing.assert_allclose(got, J_batch, atol=1e-11)
        for J_cu, dJ_cu in (cu.body_jacobian_jvp_cuda(cu_batch, bodies, reference=reference),
                            cu.body_jacobian_jvp_cuda(dm, q_t, dq_t, bodies, reference=reference)):
            got_J = J_cu.cpu().numpy().reshape(count, len(bodies), model.nv, 6).transpose(0, 1, 3, 2)
            got_dJ = dJ_cu.cpu().numpy().reshape(count, len(bodies), model.nv, 6).transpose(0, 1, 3, 2)
            np.testing.assert_allclose(got_J, J_batch, atol=1e-11)
            np.testing.assert_allclose(got_dJ, dJ_batch, atol=1e-11)
        for qb_cu in (cu.body_jacobian_vjp_cuda(cu_batch, bodies, bar_t, reference=reference),
                      cu.body_jacobian_vjp_cuda(dm, q_t, bodies, bar_t, reference=reference)):
            np.testing.assert_allclose(qb_cu.cpu().numpy(), q_bar_batch, atol=1e-11)
        assert cu.body_jacobian_cuda(cu_batch, [], reference=reference).shape == (count, 0)


@pytest.mark.parametrize("reference", [arti.ReferenceFrame.LOCAL, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED, arti.ReferenceFrame.WORLD])
def test_multi_target_jacobian_time_derivative_bindings(reference):
    import articulus.batch as batch
    model = floating_model()
    bodies = [model.num_bodies - 1, model.num_bodies // 2, 0]
    frames = frames_of(model)
    rng = np.random.default_rng(17)
    count = 4
    q = np.stack([np.asarray(arti.random_configuration(model, seed=30 + i)) for i in range(count)])
    v = rng.uniform(-1, 1, (count, model.nv))
    ws = batch.BatchWorkspace(model, count)

    dJb_batch = batch.body_jacobian_time_derivative(ws, q, v, bodies, reference)
    dJf_batch = batch.frame_jacobian_time_derivative(ws, q, v, frames, reference)
    assert dJb_batch.shape == (count, len(bodies), 6, model.nv)
    assert dJf_batch.shape == (count, len(frames), 6, model.nv)
    # Cached overloads match (q, v) overloads.
    batch.forward_velocities(ws, q, v)
    np.testing.assert_allclose(batch.body_jacobian_time_derivative(ws, bodies, reference), dJb_batch, atol=1e-12)
    np.testing.assert_allclose(batch.frame_jacobian_time_derivative(ws, frames, reference), dJf_batch, atol=1e-12)
    assert batch.body_jacobian_time_derivative(ws, q, v, [], reference).shape == (count, 0, 6, model.nv)
    assert batch.frame_jacobian_time_derivative(ws, q, v, [], reference).shape == (count, 0, 6, model.nv)

    for i in range(count):
        dJb_s = arti.body_jacobian_time_derivative(model, q[i], v[i], bodies, reference)
        dJf_s = arti.frame_jacobian_time_derivative(model, q[i], v[i], frames, reference)
        np.testing.assert_allclose(dJb_batch[i], dJb_s, atol=1e-11)
        np.testing.assert_allclose(dJf_batch[i], dJf_s, atol=1e-11)
        arti.forward_velocities(model, q[i], v[i])
        np.testing.assert_allclose(arti.body_jacobian_time_derivative(model, bodies, reference), dJb_s, atol=1e-12)
        np.testing.assert_allclose(arti.frame_jacobian_time_derivative(model, frames, reference), dJf_s, atol=1e-12)
        assert arti.body_jacobian_time_derivative(model, q[i], v[i], [], reference).shape == (0, 6, model.nv)
        assert arti.frame_jacobian_time_derivative(model, q[i], v[i], [], reference).shape == (0, 6, model.nv)
        for k, b in enumerate(bodies):
            np.testing.assert_allclose(dJb_s[k], arti.body_jacobian_time_derivative(model, q[i], v[i], b, reference), atol=1e-12)
        for k, f in enumerate(frames):
            np.testing.assert_allclose(dJf_s[k], arti.frame_jacobian_time_derivative(model, q[i], v[i], f, reference), atol=1e-12)

    if arti.cuda is not None and arti.cuda.is_available() and torch.cuda.is_available():
        cu = arti.cuda
        dm = cu.DeviceModel(model)
        cu_batch = cu.Batch(dm, model, count)
        q_t = torch.tensor(q, device="cuda")
        v_t = torch.tensor(v, device="cuda")
        cu_batch.upload_cuda(q=q_t, v=v_t)
        for dJ_cu in (cu.body_jacobian_time_derivative_cuda(cu_batch, bodies, reference),
                      cu.body_jacobian_time_derivative_cuda(dm, q_t, v_t, bodies, reference)):
            got = dJ_cu.cpu().numpy().reshape(count, len(bodies), model.nv, 6).transpose(0, 1, 3, 2)
            np.testing.assert_allclose(got, dJb_batch, atol=1e-11)
        for dJ_cu in (cu.frame_jacobian_time_derivative_cuda(cu_batch, frames, reference),
                      cu.frame_jacobian_time_derivative_cuda(dm, q_t, v_t, frames, reference)):
            got = dJ_cu.cpu().numpy().reshape(count, len(frames), model.nv, 6).transpose(0, 1, 3, 2)
            np.testing.assert_allclose(got, dJf_batch, atol=1e-11)
        assert cu.body_jacobian_time_derivative_cuda(cu_batch, [], reference).shape == (count, 0)
        assert cu.frame_jacobian_time_derivative_cuda(cu_batch, [], reference).shape == (count, 0)
