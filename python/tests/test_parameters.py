"""Per-robot inertias and gravity through articulus.batch, articulus.cuda and articulus.torch: every
batch result must match a scalar evaluation of a model that has that robot's values."""
import numpy as np
import pytest

import articulus as arti
import articulus.batch as batch
from conftest import TREES, make_tree

cu = arti.cuda
needs_cuda = pytest.mark.skipif(cu is None or not cu.is_available(), reason="no CUDA build or device")


def parameters(model, count, seed=0):
    """mass (count, bodies), com (count, bodies, 3), inertia_com (count, bodies, 3, 3), gravity
    (count, 3): the model's values, different for every robot."""
    rng = np.random.default_rng(seed)
    inertias = [model.inertia(body) for body in range(model.num_bodies)]
    scale = rng.uniform(0.5, 2.0, (count, model.num_bodies))
    mass = np.stack([i.mass * scale[:, body] for body, i in enumerate(inertias)], axis=1)
    com = np.stack([i.com + rng.uniform(-0.01, 0.01, (count, 3)) for i in inertias], axis=1)
    inertia_com = np.stack([i.inertia_com * scale[:, body, None, None]
                            for body, i in enumerate(inertias)], axis=1)
    gravity = np.asarray(model.gravity) + rng.uniform(-1.0, 1.0, (count, 3))
    return mass, com, inertia_com, gravity


def robot_model(model, mass, com, inertia_com, gravity, robot):
    inertia = arti.Inertia32 if isinstance(model, arti.Model32) else arti.Inertia
    inertias = [inertia(mass[robot, body], com[robot, body], inertia_com[robot, body])
                for body in range(model.num_bodies)]
    return model.with_inertias(inertias).with_gravity(gravity[robot])


def states(model, count, seed=0):
    rng = np.random.default_rng(seed)
    q = np.stack([arti.random_configuration(model, seed=seed * 1000 + i) for i in range(count)])
    return q, rng.uniform(-1, 1, (count, model.nv)), rng.uniform(-1, 1, (count, model.nv))


def expected_dynamics(models, q, v, a, tau):
    return (np.stack([arti.rnea(m, q[i], v[i], a[i]) for i, m in enumerate(models)]),
            np.stack([arti.aba(m, q[i], v[i], tau[i]) for i, m in enumerate(models)]))


def cuda_batch(model, count):
    return cu.Batch(cu.DeviceModel(model), model, count)


def simd_dynamics(ws, q, v, a, tau):
    return batch.rnea(ws, q, v, a), batch.aba(ws, q, v, tau)


def cuda_dynamics(b, q, v, a, tau):
    b.upload(q=q, v=v, a=a)
    result = np.array(cu.rnea(b))
    b.upload(tau=tau)  # rnea wrote the batch's tau
    return result, np.array(cu.aba(b))


BACKENDS = [
    pytest.param(lambda model, count: batch.BatchWorkspace(model, count), simd_dynamics, id="simd"),
    pytest.param(cuda_batch, cuda_dynamics, id="cuda", marks=needs_cuda),
]


@pytest.mark.parametrize("make,dynamics", BACKENDS)
@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_every_robot_has_its_own_parameters(make, dynamics, seed, floating, mimic):
    count = 5
    model = make_tree(seed, floating, mimic)
    workspace = make(model, count)
    q, v, a = states(model, count, seed)
    tau = np.random.default_rng(seed + 1).uniform(-1, 1, (count, model.nv))
    mass, com, inertia_com, gravity = parameters(model, count, seed)
    assert workspace.parameter_override_bytes == 0
    version = workspace.parameter_version
    workspace.upload_inertias(mass, com, inertia_com)
    workspace.upload_gravity(gravity)
    assert workspace.parameter_override_bytes > 0
    assert workspace.parameter_version != version

    models = [robot_model(model, mass, com, inertia_com, gravity, i) for i in range(count)]
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(models, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
def test_partial_upload_and_clear(make, dynamics):
    count = 9
    model = make_tree(2, True, False)
    workspace = make(model, count)
    q, v, a = states(model, count)
    tau = np.random.default_rng(1).uniform(-1, 1, (count, model.nv))
    mass, com, inertia_com, gravity = parameters(model, count)
    robots = [7, 0, 4]

    workspace.upload_inertias(mass[robots], com[robots], inertia_com[robots], robots=robots)
    workspace.upload_gravity(gravity[robots], robots=np.array(robots))
    models = [robot_model(model, mass, com, inertia_com, gravity, i) if i in robots else model
              for i in range(count)]
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(models, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)

    workspace.clear_parameter_overrides()
    assert workspace.parameter_override_bytes == 0
    nominal = [model] * count
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(nominal, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
def test_invalid_uploads(make, dynamics):
    count = 4
    model = make_tree(2, True, False)
    workspace = make(model, count)
    mass, com, inertia_com, gravity = parameters(model, count)
    with pytest.raises(ValueError, match="mass must have shape"):
        workspace.upload_inertias(mass[:2], com, inertia_com)
    with pytest.raises(ValueError, match="com must have shape"):
        workspace.upload_inertias(mass, com[:2], inertia_com)
    with pytest.raises(ValueError, match="inertia_com must have shape"):
        workspace.upload_inertias(mass, com, inertia_com[:2])
    with pytest.raises(ValueError, match="gravity must have shape"):
        workspace.upload_gravity(gravity[:, :2])
    negative = mass.copy()
    negative[1, 1] = -1.0
    with pytest.raises(ValueError, match="negative"):
        workspace.upload_inertias(negative, com, inertia_com)
    asymmetric = inertia_com.copy()
    asymmetric[1, 1, 0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        workspace.upload_inertias(mass, com, asymmetric)
    with pytest.raises(ValueError, match="out of range"):
        workspace.upload_gravity(gravity[:1], robots=[count])
    with pytest.raises(ValueError, match="repeated"):
        workspace.upload_gravity(gravity[:2], robots=[1, 1])
    assert workspace.parameter_override_bytes == 0


@needs_cuda
@pytest.mark.parametrize("seed,floating,mimic", TREES)
@pytest.mark.parametrize("partial", [False, True])
def test_device_uploads_match_host_uploads(seed, floating, mimic, partial):
    """cu.Batch.upload_*_cuda (CUDA tensors, batch first, on the device) and the host uploads give
    the same dynamics, for every robot or a subset (the others keep the model's values)."""
    import torch
    count = 5
    model = make_tree(seed, floating, mimic)
    mass, com, inertia_com, gravity = parameters(model, count, seed)
    armature, damping, friction, scale = joint_values(model, count, seed)
    robots = [3, 0, 4] if partial else list(range(count))
    host, device = cuda_batch(model, count), cuda_batch(model, count)

    def pick(array):    # (count, ...) -> (len(robots), ...), as the host uploads take them
        return np.ascontiguousarray(array[robots])

    def rows(array):    # (count, ...) -> CUDA (len(robots), -1), as the device uploads take them
        return torch.tensor(pick(array).reshape(len(robots), -1), device="cuda")

    given = dict(robots=robots) if partial else {}
    host.upload_inertias(pick(mass), pick(com), pick(inertia_com), **given)
    host.upload_gravity(pick(gravity), **given)
    host.upload_armature(pick(armature), **given)
    host.upload_damping(pick(damping), **given)
    host.upload_friction(pick(friction), pick(scale), **given)
    indices = dict(robots=torch.tensor(robots, dtype=torch.int32, device="cuda")) if partial else {}
    device.upload_inertias_cuda(rows(mass), rows(com), rows(inertia_com), **indices)
    device.upload_gravity_cuda(rows(gravity), **indices)
    device.upload_armature_cuda(rows(armature), **indices)
    device.upload_damping_cuda(rows(damping), **indices)
    device.upload_friction_cuda(rows(friction), rows(scale), **indices)
    torch.cuda.synchronize()
    q, v, a = states(model, count, seed)
    for got, want in zip(cuda_dynamics(device, q, v, a, a), cuda_dynamics(host, q, v, a, a)):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert device.parameter_version == host.parameter_version


def joint_values(model, count, seed=0):
    """armature, damping, friction, velocity_scale, each (count, nv), different for every robot."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.02, 0.3, (count, model.nv)), rng.uniform(0.05, 0.5, (count, model.nv)),
            rng.uniform(0.02, 0.2, (count, model.nv)), rng.uniform(0.1, 0.4, (count, model.nv)))


def robot_joint_model(model, armature, damping, friction, scale, robot):
    return model.with_armature(armature[robot]).with_damping(damping[robot]).with_friction(
        friction[robot], scale[robot])


def test_model_joint_dynamics_definition():
    model = make_tree(2, True, False)
    q, v, a = states(model, 1)
    q, v, a = q[0], v[0], a[0]
    values = joint_values(model, 1)
    armature, damping, friction, scale = (x[0] for x in values)
    with_values = robot_joint_model(model, *values, 0)
    assert model.armature.size == 0 and with_values.armature.size == model.nv
    np.testing.assert_allclose(with_values.friction_velocity, scale)
    expected = arti.rnea(model, q, v, a) + armature * a + damping * v \
        + friction * v / np.sqrt(v * v + scale * scale)
    tau = arti.rnea(with_values, q, v, a)
    np.testing.assert_allclose(tau, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(arti.aba(with_values, q, v, tau), a, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(arti.crba(with_values, q),
                               arti.crba(model, q) + np.diag(armature), rtol=1e-12, atol=1e-12)
    single_scale = model.with_friction(friction, 0.2)
    np.testing.assert_allclose(single_scale.friction_velocity, np.full(model.nv, 0.2))
    with pytest.raises(ValueError):
        model.with_armature(np.ones(model.nv + 1))
    with pytest.raises(ValueError):
        model.with_damping(-np.ones(model.nv))
    with pytest.raises(ValueError):
        model.with_friction(np.ones(model.nv), 0.0)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_every_robot_has_its_own_joint_dynamics(make, dynamics, seed, floating, mimic):
    count = 5
    model = make_tree(seed, floating, mimic)
    workspace = make(model, count)
    q, v, a = states(model, count, seed)
    tau = np.random.default_rng(seed + 1).uniform(-1, 1, (count, model.nv))
    values = joint_values(model, count, seed)
    version = workspace.parameter_version
    workspace.upload_armature(values[0])
    workspace.upload_damping(values[1])
    workspace.upload_friction(values[2], values[3])
    assert workspace.parameter_version != version
    models = [robot_joint_model(model, *values, i) for i in range(count)]
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(models, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
def test_shared_joint_dynamics_have_no_per_robot_cost(make, dynamics):
    count = 5
    plain = make_tree(2, True, False)
    values = joint_values(plain, 1)
    model = robot_joint_model(plain, *values, 0)
    workspace = make(model, count)
    assert workspace.parameter_override_bytes == 0
    q, v, a = states(model, count)
    tau = np.random.default_rng(1).uniform(-1, 1, (count, model.nv))
    for result, expected in zip(dynamics(workspace, q, v, a, tau),
                                expected_dynamics([model] * count, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
def test_partial_joint_dynamics_upload_and_clear(make, dynamics):
    count = 9
    plain = make_tree(2, True, False)
    model = robot_joint_model(plain, *joint_values(plain, 1, 5), 0)
    workspace = make(model, count)
    q, v, a = states(model, count)
    tau = np.random.default_rng(1).uniform(-1, 1, (count, model.nv))
    values = joint_values(plain, count)
    robots = [7, 0, 4]
    workspace.upload_armature(values[0][robots], robots=robots)
    workspace.upload_damping(values[1][robots], robots=robots)
    workspace.upload_friction(values[2][robots], values[3][robots], robots=robots)
    models = [robot_joint_model(plain, *values, i) if i in robots else model for i in range(count)]
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(models, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)
    workspace.clear_parameter_overrides()
    assert workspace.parameter_override_bytes == 0
    for result, expected in zip(dynamics(workspace, q, v, a, tau),
                                expected_dynamics([model] * count, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
def test_invalid_joint_dynamics_uploads(make, dynamics):
    count = 4
    model = make_tree(2, True, False)
    workspace = make(model, count)
    armature, damping, friction, scale = joint_values(model, count)
    with pytest.raises(ValueError, match="armature must have shape"):
        workspace.upload_armature(armature[:2])
    with pytest.raises(ValueError, match="velocity_scale must have shape"):
        workspace.upload_friction(friction, scale[:2])
    with pytest.raises(ValueError, match="invalid value"):
        workspace.upload_damping(-damping)
    with pytest.raises(ValueError, match="invalid value"):
        workspace.upload_friction(friction, scale * 0.0)
    with pytest.raises(ValueError, match="repeated"):
        workspace.upload_armature(armature[:2], robots=[1, 1])
    assert workspace.parameter_override_bytes == 0


def test_float32():
    count = 5
    model = make_tree(2, True, False)
    model32 = model.to_float32()
    workspace = batch.BatchWorkspace32(model32, count)
    mass, com, inertia_com, gravity = (x.astype(np.float32) for x in parameters(model32, count))
    workspace.upload_inertias(mass, com, inertia_com)
    workspace.upload_gravity(gravity)
    q, v, acceleration = (x.astype(np.float32) for x in states(model32, count))
    result = batch.rnea(workspace, q, v, acceleration)
    assert result.dtype == np.float32
    for i in range(count):
        np.testing.assert_allclose(
            result[i],
            arti.rnea(robot_model(model32, mass, com, inertia_com, gravity, i), q[i], v[i],
                      acceleration[i]),
            rtol=2e-3, atol=2e-3)


# ---- articulus.torch ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

needs_torch_cuda = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")
DEVICES = ["cpu", pytest.param("cuda:0", marks=needs_torch_cuda)]


def fixed_base_model(count=3):
    model = arti.Model()
    model.add_root()
    inertia = arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02)
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    for i in range(count):
        axis = np.array([0.0, 0.0, 1.0]) if i % 2 == 0 else np.array([1.0, 0.0, 0.0])
        parent = 0 if i == 0 else model.num_bodies - 1
        model.add_body(f"link{i}", parent, arti.Joint.revolute(axis), placement, inertia)
    return model


def tensors(model, count, device, seed=0):
    rng = np.random.default_rng(seed)
    return [torch.tensor(rng.uniform(-1, 1, (count, model.nv)), dtype=torch.float64, device=device,
                         requires_grad=True) for _ in range(3)]


def as_tensors(*arrays):
    return tuple(torch.as_tensor(array) for array in arrays)


def cpu_array(tensor):
    return tensor.detach().cpu().numpy()


@pytest.mark.parametrize("device", DEVICES)
def test_torch_dynamics_use_the_workspace(device):
    count = 6
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    params = parameters(model, count)
    mass, com, inertia_com, gravity = as_tensors(*params)
    at.upload_inertias(workspace, mass.to(device), com.to(device), inertia_com.to(device))
    at.upload_gravity(workspace, gravity.to(device))
    q, v, a = tensors(model, count, device)
    models = [robot_model(model, *params, i) for i in range(count)]

    tau = at.rnea(model, q, v, a, workspace=workspace)
    acceleration = at.aba(model, q, v, tau.detach(), workspace=workspace)
    expected_tau, _ = expected_dynamics(models, cpu_array(q), cpu_array(v), cpu_array(a), cpu_array(a))
    np.testing.assert_allclose(cpu_array(tau), expected_tau, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(cpu_array(acceleration), cpu_array(a), rtol=1e-7, atol=1e-7)

    product = at.mass_matvec(model, q, a, workspace=workspace)
    back = at.inverse_mass_matvec(model, q, product.detach(), workspace=workspace)
    np.testing.assert_allclose(cpu_array(back), cpu_array(a), rtol=1e-7, atol=1e-7)

    # The same call without the workspace still uses the model's own values.
    nominal = at.rnea(model, q, v, a)
    expected_nominal, _ = expected_dynamics([model] * count, cpu_array(q), cpu_array(v),
                                            cpu_array(a), cpu_array(a))
    np.testing.assert_allclose(cpu_array(nominal), expected_nominal, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_gradient_uses_each_robots_parameters(device):
    count = 3
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    params = parameters(model, count)
    mass, com, inertia_com, gravity = as_tensors(*params)
    at.upload_inertias(workspace, mass, com, inertia_com)
    at.upload_gravity(workspace, gravity)
    q, v, tau = tensors(model, count, device)
    cotangent = torch.tensor(np.random.default_rng(5).uniform(-1, 1, (count, model.nv)),
                             dtype=torch.float64, device=device)
    (at.aba(model, q, v, tau, workspace=workspace) * cotangent).sum().backward()

    # Central differences of the scalar ABA of each robot's own model.
    step = 1e-6
    for i in range(count):
        robot = robot_model(model, *params, i)
        q_i, v_i, tau_i = (t.detach().cpu().numpy()[i] for t in (q, v, tau))
        direction = np.random.default_rng(i).uniform(-1, 1, model.nv)
        difference = (arti.aba(robot, q_i + step * direction, v_i, tau_i)
                      - arti.aba(robot, q_i - step * direction, v_i, tau_i)) / (2 * step)
        np.testing.assert_allclose(q.grad[i].cpu().numpy() @ direction,
                                   difference @ cotangent[i].cpu().numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_partial_upload_takes_batch_first_values(device):
    count = 5
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    params = parameters(model, count)
    mass, com, inertia_com, gravity = as_tensors(*params)
    robots = torch.tensor([3, 1], device=device)
    mass, com, inertia_com, gravity = (x.to(device)[robots] for x in (mass, com, inertia_com, gravity))
    at.upload_inertias(workspace, mass, com, inertia_com, robots=robots)
    at.upload_gravity(workspace, gravity, robots=robots)
    q, v, a = tensors(model, count, device)
    tau = at.rnea(model, q, v, a, workspace=workspace)
    models = [robot_model(model, *params, i) if i in (3, 1) else model for i in range(count)]
    expected, _ = expected_dynamics(models, cpu_array(q), cpu_array(v), cpu_array(a), cpu_array(a))
    np.testing.assert_allclose(cpu_array(tau), expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_joint_dynamics_gradient(device):
    count = 3
    plain = fixed_base_model()
    model = plain.with_armature(np.full(plain.nv, 0.1)).with_damping(np.full(plain.nv, 0.2))
    workspace = at.make_workspace(model, count, device=device)
    values = joint_values(plain, count)
    at.upload_armature(workspace, torch.as_tensor(values[0]).to(device))
    at.upload_damping(workspace, torch.as_tensor(values[1]))
    at.upload_friction(workspace, torch.as_tensor(values[2]), torch.as_tensor(values[3]))
    q, v, tau = tensors(plain, count, device)
    cotangent = torch.tensor(np.random.default_rng(5).uniform(-1, 1, (count, plain.nv)),
                             dtype=torch.float64, device=device)
    acceleration = at.aba(model, q, v, tau, workspace=workspace)
    (acceleration * cotangent).sum().backward()
    step = 1e-6
    for i in range(count):
        robot = robot_joint_model(plain, *values, i)
        q_i, v_i, tau_i = (t.detach().cpu().numpy()[i] for t in (q, v, tau))
        np.testing.assert_allclose(acceleration[i].detach().cpu().numpy(),
                                   arti.aba(robot, q_i, v_i, tau_i), rtol=1e-9, atol=1e-9)
        c = cotangent[i].cpu().numpy()
        direction = np.random.default_rng(i).uniform(-1, 1, plain.nv)
        dq = (arti.aba(robot, q_i + step * direction, v_i, tau_i)
              - arti.aba(robot, q_i - step * direction, v_i, tau_i)) / (2 * step)
        dv = (arti.aba(robot, q_i, v_i + step * direction, tau_i)
              - arti.aba(robot, q_i, v_i - step * direction, tau_i)) / (2 * step)
        dtau = (arti.aba(robot, q_i, v_i, tau_i + step * direction)
                - arti.aba(robot, q_i, v_i, tau_i - step * direction)) / (2 * step)
        np.testing.assert_allclose(q.grad[i].cpu().numpy() @ direction, dq @ c, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(v.grad[i].cpu().numpy() @ direction, dv @ c, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(tau.grad[i].cpu().numpy() @ direction, dtau @ c, rtol=1e-6, atol=1e-6)

    # A model's own values reach a call without a workspace, at no per-robot cost.
    shared = at.aba(model, q, v, tau)
    robot = plain.with_armature(np.full(plain.nv, 0.1)).with_damping(np.full(plain.nv, 0.2))
    q_n, v_n, tau_n = (t.detach().cpu().numpy() for t in (q, v, tau))
    for i in range(count):
        np.testing.assert_allclose(shared[i].detach().cpu().numpy(),
                                   arti.aba(robot, q_n[i], v_n[i], tau_n[i]), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_backward_refuses_changed_joint_dynamics(device):
    count = 3
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    q, v, a = tensors(model, count, device)
    tau = at.rnea(model, q, v, a, workspace=workspace)
    at.upload_damping(workspace, torch.full((count, model.nv), 0.2, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="parameters changed"):
        tau.sum().backward()


@pytest.mark.parametrize("device", DEVICES)
def test_torch_backward_refuses_changed_parameters(device):
    count = 3
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    q, v, a = tensors(model, count, device)
    tau = at.rnea(model, q, v, a, workspace=workspace)
    _, _, _, gravity = as_tensors(*parameters(model, count))
    at.upload_gravity(workspace, gravity)
    with pytest.raises(RuntimeError, match="parameters changed"):
        tau.sum().backward()
    tau = at.rnea(model, q, v, a, workspace=workspace)
    tau.sum().backward()
    assert q.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_torch_centroidal_momentum_backward_refuses_changed_parameters(device):
    # The momentum's backward starts from its forward's kept center, which records the version.
    count = 3
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    q, v, _ = tensors(model, count, device)
    h = at.centroidal_momentum(model, q, v, workspace=workspace)
    _, _, _, gravity = as_tensors(*parameters(model, count))
    at.upload_gravity(workspace, gravity)
    with pytest.raises(RuntimeError, match="parameters changed"):
        h.sum().backward()
    h = at.centroidal_momentum(model, q, v, workspace=workspace)
    h.sum().backward()
    assert q.grad is not None and v.grad is not None


def test_torch_configuration_with_workspace():
    count = 2
    model = arti.Model()
    base = model.add_free_floating_base(
        "base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    placement = np.eye(4)
    placement[:3, 3] = [0.1, 0.0, 0.1]
    model.add_body("leg", base, arti.Joint.revolute(np.array([0.0, 0.0, 1.0])), placement,
                   arti.Inertia(0.7, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    workspace = at.make_workspace(model, count)
    params = parameters(model, count)
    mass, com, inertia_com, gravity = as_tensors(*params)
    at.upload_inertias(workspace, mass, com, inertia_com)
    at.upload_gravity(workspace, gravity)
    rng = np.random.default_rng(3)
    xi = torch.tensor(rng.uniform(-1, 1, (count, 6)), dtype=torch.float64, requires_grad=True)
    angle = torch.tensor(rng.uniform(-1, 1, (count, 1)), dtype=torch.float64, requires_grad=True)
    config = at.Configuration(model)
    config[1] = at.SE3.exp(xi)
    config[2] = angle
    v = torch.tensor(rng.uniform(-1, 1, (count, model.nv)), dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(rng.uniform(-1, 1, (count, model.nv)), dtype=torch.float64)
    acceleration = at.aba(model, config, v, tau, workspace=workspace)
    q = config.assemble()[0].detach().numpy()
    for i in range(count):
        np.testing.assert_allclose(
            acceleration[i].detach().numpy(),
            arti.aba(robot_model(model, *params, i), q[i], v[i].detach().numpy(), tau[i].numpy()),
            rtol=1e-9, atol=1e-9)
    acceleration.sum().backward()
    assert xi.grad is not None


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
    return model


def floating_config(model, xi, angles):
    config = at.Configuration(model)
    config[1] = at.SE3.exp(xi)
    for i, angle in enumerate(angles):
        config[2 + i] = angle
    return config


def floating_leaves(model, count, device, xi_device, seed=0):
    rng = np.random.default_rng(seed)
    make = lambda shape, where: torch.tensor(rng.uniform(-0.5, 0.5, shape), dtype=torch.float64,
                                             device=where, requires_grad=True)
    return (make((count, 6), xi_device), make((count, 1), xi_device), make((count, 1), xi_device),
            make((count, model.nv), device), make((count, model.nv), device))


# (device of v/tau/x, device of the Configuration's blocks): one device, CPU or CUDA.
CONFIG_DEVICES = [("cpu", "cpu"), pytest.param("cuda:0", "cuda:0", marks=needs_torch_cuda)]


def uploaded_workspace(model, count, device):
    """A workspace with its own armature, damping and friction, and the (count, nv) values."""
    values = joint_values(model, count, 7)
    workspace = at.make_workspace(model, count, device=device)
    at.upload_armature(workspace, torch.as_tensor(values[0]))
    at.upload_damping(workspace, torch.as_tensor(values[1]))
    at.upload_friction(workspace, torch.as_tensor(values[2]), torch.as_tensor(values[3]))
    return workspace, values


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("per_robot", [False, True], ids=["model", "per_robot"])
def test_torch_configuration_with_joint_dynamics_matches_scalar(device, xi_device, per_robot):
    count = 3
    plain = floating_model()
    if per_robot:
        model = plain
        workspace, values = uploaded_workspace(plain, count, device)
        models = [robot_joint_model(plain, *values, i) for i in range(count)]
        call = {"workspace": workspace}
    else:
        model = robot_joint_model(plain, *joint_values(plain, 1, 7), 0)
        models = [model] * count
        call = {}
    xi, a0, a1, v, x = floating_leaves(plain, count, device, xi_device)
    q = floating_config(model, xi, [a0, a1])
    results = {
        "aba": at.aba(model, q, v, x, **call),
        "rnea": at.rnea(model, floating_config(model, xi, [a0, a1]), v, x, **call),
        "mass_matvec": at.mass_matvec(model, floating_config(model, xi, [a0, a1]), x, **call),
        "inverse_mass_matvec": at.inverse_mass_matvec(
            model, floating_config(model, xi, [a0, a1]), x, **call),
    }
    q_value = floating_config(model, xi, [a0, a1]).assemble()[0].detach().cpu().numpy()
    v_n, x_n = v.detach().cpu().numpy(), x.detach().cpu().numpy()
    for i, robot in enumerate(models):
        M = arti.crba(robot, q_value[i])
        expected = {
            "aba": arti.aba(robot, q_value[i], v_n[i], x_n[i]),
            "rnea": arti.rnea(robot, q_value[i], v_n[i], x_n[i]),
            "mass_matvec": M @ x_n[i],
            "inverse_mass_matvec": np.linalg.solve(M, x_n[i]),
        }
        for name, value in results.items():
            assert value.is_cuda == device.startswith("cuda")
            np.testing.assert_allclose(value[i].detach().cpu().numpy(), expected[name],
                                       rtol=1e-8, atol=1e-8, err_msg=name)


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("per_robot", [False, True], ids=["model", "per_robot"])
@pytest.mark.parametrize("op", ["aba", "rnea", "mass_matvec", "inverse_mass_matvec"])
def test_torch_configuration_with_joint_dynamics_gradcheck(device, xi_device, per_robot, op):
    count = 2
    plain = floating_model()
    if per_robot:
        model = plain
        workspace, _ = uploaded_workspace(plain, count, device)
        call = {"workspace": workspace}
    else:
        model = robot_joint_model(plain, *joint_values(plain, 1, 7), 0)
        call = {}
    xi, a0, a1, v, x = floating_leaves(plain, count, device, xi_device, seed=3)

    if op in ("aba", "rnea"):
        function = getattr(at, op)

        def evaluate(xi, a0, a1, v, x):
            return function(model, floating_config(model, xi, [a0, a1]), v, x, **call)
        inputs = (xi, a0, a1, v, x)
    else:
        function = getattr(at, op)

        def evaluate(xi, a0, a1, x):
            return function(model, floating_config(model, xi, [a0, a1]), x, **call)
        inputs = (xi, a0, a1, x)
    assert torch.autograd.gradcheck(evaluate, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)


def test_torch_configuration_backward_refuses_changed_joint_dynamics():
    count = 2
    model = floating_model()
    workspace = at.make_workspace(model, count)
    xi, a0, a1, v, x = floating_leaves(model, count, "cpu", "cpu")
    result = at.aba(model, floating_config(model, xi, [a0, a1]), v, x, workspace=workspace)
    at.upload_damping(workspace, torch.full((count, model.nv), 0.2, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="parameters changed"):
        result.sum().backward()


@pytest.mark.parametrize("device", DEVICES)
def test_torch_workspace_must_fit_the_call(device):
    count = 3
    model = fixed_base_model()
    q, v, a = tensors(model, count, device)
    with pytest.raises(ValueError, match="robots"):
        at.rnea(model, q, v, a, workspace=at.make_workspace(model, count + 1, device=device))
    with pytest.raises(ValueError, match="another model"):
        at.rnea(model, q, v, a, workspace=at.make_workspace(fixed_base_model(), count, device=device))


@needs_torch_cuda
def test_torch_workspace_must_be_on_the_tensors_backend():
    count = 3
    model = fixed_base_model()
    q, v, a = tensors(model, count, "cpu")
    with pytest.raises(TypeError, match="CPU call"):
        at.rnea(model, q, v, a, workspace=at.make_workspace(model, count, device="cuda:0"))
    q, v, a = tensors(model, count, "cuda:0")
    with pytest.raises(TypeError, match="CUDA call"):
        at.rnea(model, q, v, a, workspace=at.make_workspace(model, count))


@needs_torch_cuda
def test_torch_uploads_keep_values_on_their_device():
    """A CPU workspace refuses CUDA values and a CUDA workspace CPU robot indices with CUDA values:
    nothing is moved between the CPU and CUDA implicitly."""
    model = fixed_base_model()
    count = 2
    gravity = torch.zeros(count, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="CPU workspace"):
        at.upload_gravity(at.make_workspace(model, count), gravity.cuda())
    workspace = at.make_workspace(model, count, device="cuda")
    with pytest.raises(ValueError, match="one device"):
        at.upload_gravity(workspace, gravity[:1], robots=torch.tensor([1], device="cuda"))
    at.upload_gravity(workspace, gravity)                      # host values: one explicit upload
    at.upload_gravity(workspace, gravity.cuda())               # CUDA values: on the device


@pytest.mark.parametrize("device", DEVICES)
def test_torch_clear_parameter_overrides(device):
    """`clear_parameter_overrides` restores default model parameters, bumps `parameter_version`,
    and triggers mid-backward mutation detection if called before `backward()`."""
    count = 4
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    q, v, tau = tensors(model, count, device, seed=11)

    baseline = at.aba(model, q, v, tau, workspace=workspace).detach().clone()

    gravity = torch.full((count, 3), 2.5, dtype=torch.float64, device=device)
    at.upload_gravity(workspace, gravity)
    overridden = at.aba(model, q, v, tau, workspace=workspace).detach().clone()
    assert not torch.allclose(overridden, baseline)

    version_before = workspace.parameter_version
    at.clear_parameter_overrides(workspace)
    assert workspace.parameter_version != version_before

    restored = at.aba(model, q, v, tau, workspace=workspace).detach().clone()
    torch.testing.assert_close(restored, baseline, rtol=1e-10, atol=1e-10)

    # Clearing overrides between forward and backward must be detected via parameter_version.
    at.upload_gravity(workspace, gravity)
    out = at.aba(model, q, v, tau, workspace=workspace)
    at.clear_parameter_overrides(workspace)
    with pytest.raises(RuntimeError, match="parameter"):
        out.sum().backward()

    with pytest.raises(TypeError, match="make_workspace"):
        at.clear_parameter_overrides(object())


def _placement_arrays(model, count, seed=0):
    """Per-robot (count, num_bodies, 7) [qw,qx,qy,qz,tx,ty,tz] placements derived from model."""
    rng = np.random.default_rng(seed)
    nb = model.num_bodies
    base = model.placements  # (nb, 4, 4)
    poses7 = np.zeros((count, nb, 7), dtype=np.float64)
    poses44 = np.zeros((count, nb, 4, 4), dtype=np.float64)
    for r in range(count):
        for b in range(nb):
            if b == 0:
                T = base[b]
            else:
                w_vec = rng.uniform(-0.08, 0.08, size=3)
                t_vec = rng.uniform(-0.08, 0.08, size=3)
                theta = np.linalg.norm(w_vec)
                K = np.array([
                    [0.0, -w_vec[2], w_vec[1]],
                    [w_vec[2], 0.0, -w_vec[0]],
                    [-w_vec[1], w_vec[0], 0.0],
                ])
                if theta > 1e-12:
                    R_d = np.eye(3) + (np.sin(theta) / theta) * K + ((1.0 - np.cos(theta)) / (theta * theta)) * (K @ K)
                else:
                    R_d = np.eye(3) + K
                D = np.eye(4)
                D[:3, :3] = R_d
                D[:3, 3] = t_vec
                T = base[b] @ D
            poses44[r, b] = T
            # Convert T to [qw,qx,qy,qz,tx,ty,tz] using arti.se3_log? Easier: extract quat from R.
            R = T[:3, :3]
            tr = R[0, 0] + R[1, 1] + R[2, 2]
            if tr > 0:
                s = 2.0 * np.sqrt(tr + 1.0)
                q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
            elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
                q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
            elif R[1, 1] > R[2, 2]:
                s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
                q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
            else:
                s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
                q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
            q /= np.linalg.norm(q)
            poses7[r, b, :4] = q
            poses7[r, b, 4:] = T[:3, 3]
    return poses7, poses44


def test_model_with_placements():
    model = make_tree(2, True, False)
    poses7, poses44 = _placement_arrays(model, 2, seed=42)
    m44 = model.with_placements(poses44[0])
    m7 = model.with_placements(poses7[0])
    np.testing.assert_allclose(m44.placements, poses44[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m7.placements, poses44[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m44.placement(1), poses44[0, 1], rtol=1e-12, atol=1e-12)
    m_one = model.with_placement(1, poses7[0, 1])
    np.testing.assert_allclose(m_one.placement(1), poses44[0, 1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_one.placement(2), model.placement(2), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="unit length"):
        model.with_placement(1, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(IndexError):
        model.placement(model.num_bodies)


@pytest.mark.parametrize("make,dynamics", BACKENDS)
@pytest.mark.parametrize("seed,floating,mimic", TREES)
def test_per_robot_placements_every_backend(make, dynamics, seed, floating, mimic):
    count = 5
    model = make_tree(seed, floating, mimic)
    workspace = make(model, count)
    q, v, a = states(model, count, seed)
    tau = np.random.default_rng(seed + 1).uniform(-1, 1, (count, model.nv))
    poses7, poses44 = _placement_arrays(model, count, seed)
    version = workspace.parameter_version
    workspace.upload_placements(poses7)
    assert workspace.parameter_override_bytes > 0
    assert workspace.parameter_version != version

    models = [model.with_placements(poses44[i]) for i in range(count)]
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(models, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)

    # Partial translation-only upload keeps custom rotations intact.
    robots = [0, count - 1]
    shifted = poses7[robots, :, 4:] + 0.04
    workspace.upload_placements(shifted, robots=robots)
    for idx, r in enumerate(robots):
        p = poses44[r].copy()
        p[:, :3, 3] = shifted[idx]
        models[r] = model.with_placements(p)
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(models, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)

    workspace.clear_parameter_overrides()
    assert workspace.parameter_override_bytes == 0
    nominal = [model] * count
    for result, expected in zip(dynamics(workspace, q, v, a, tau), expected_dynamics(nominal, q, v, a, tau)):
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)


@needs_cuda
@pytest.mark.parametrize("partial", [False, True])
def test_cuda_device_placements_match_host(partial):
    import torch
    count = 5
    model = make_tree(2, True, True)
    poses7, _ = _placement_arrays(model, count, seed=17)
    robots = [3, 0, 4] if partial else list(range(count))
    host, device = cuda_batch(model, count), cuda_batch(model, count)
    given = dict(robots=robots) if partial else {}
    indices = dict(robots=torch.tensor(robots, dtype=torch.int32, device="cuda")) if partial else {}

    host.upload_placements(np.ascontiguousarray(poses7[robots]), **given)
    dev_poses = torch.tensor(poses7[robots].reshape(len(robots), -1), device="cuda")
    device.upload_placements_cuda(dev_poses, **indices)
    shifted = np.ascontiguousarray(poses7[robots, :, 4:] + 0.03)
    host.upload_translations(shifted, **given)
    dev_trans = torch.tensor(shifted.reshape(len(robots), -1), device="cuda")
    device.upload_translations_cuda(dev_trans, **indices)
    torch.cuda.synchronize()

    q, v, a = states(model, count, 17)
    for got, want in zip(cuda_dynamics(device, q, v, a, a), cuda_dynamics(host, q, v, a, a)):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert device.parameter_version == host.parameter_version


@pytest.mark.parametrize("device", DEVICES)
def test_torch_upload_placements(device):
    count = 4
    model = fixed_base_model()
    workspace = at.make_workspace(model, count, device=device)
    q, v, tau = tensors(model, count, device, seed=19)
    poses7, poses44 = _placement_arrays(model, count, seed=19)
    poses_t = torch.tensor(poses7, dtype=torch.float64, device=device)

    # Full SE3 upload
    at.upload_placements(workspace, at.SE3.from_value(poses_t))
    out = at.aba(model, q, v, tau, workspace=workspace)
    expected = np.stack([
        arti.aba(model.with_placements(poses44[i]),
                 q[i].detach().cpu().numpy(), v[i].detach().cpu().numpy(),
                 tau[i].detach().cpu().numpy())
        for i in range(count)
    ])
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected, rtol=1e-9, atol=1e-9)

    # Translation-only upload preserves rotations and bumps parameter_version
    ver = workspace.parameter_version
    trans_t = poses_t[:, :, 4:] + 0.02
    at.upload_placements(workspace, trans_t)
    assert workspace.parameter_version != ver
    # Mutating placements between forward and backward must raise
    with pytest.raises(RuntimeError, match="parameters changed"):
        out.sum().backward()
