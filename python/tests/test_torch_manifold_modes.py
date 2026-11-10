"""articulus.torch manifold operations on every device, in both modes: reverse against differences
(gradcheck) and forward as the adjoint of reverse, including through at.Configuration."""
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

# (group, tangent dimension, point dimension, log, a value-shape element)
GROUPS = [(at.SE3, 6, 3, at.log6), (at.SO3, 3, 3, at.log3), (at.SE2, 3, 2, at.se2_log)]
IDS = ["se3", "so3", "se2"]


def leaf(shape, device, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-0.7, 0.7, shape), dtype=torch.float64, device=device,
                        requires_grad=True)


def operations(group, log):
    """Each differentiable composition, as a function of (x, y, point)."""
    return {
        "exp": lambda x, y, p: group.exp(x).act(p),
        "compose": lambda x, y, p: group.exp(x).compose(group.exp(y)).act(p),
        "integrate": lambda x, y, p: group.exp(x).integrate(y).act(p),
        "inverse": lambda x, y, p: group.exp(x).inverse().act(p),
        "act": lambda x, y, p: group.exp(x).act(p),
        "log": lambda x, y, p: log(group.exp(x), group.exp(y)),
        "log_of_one": lambda x, y, p: log(group.exp(x)),
    }


OPERATIONS = ["exp", "compose", "integrate", "inverse", "act", "log", "log_of_one"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group,dims,point_dims,log", GROUPS, ids=IDS)
def test_integrate_is_compose_with_exp(device, group, dims, point_dims, log):
    x, y = leaf((3, dims), device, 1), leaf((3, dims), device, 2)
    fused, pair = group.exp(x).integrate(y), group.exp(x) @ group.exp(y)
    torch.testing.assert_close(fused.value, pair.value, rtol=0, atol=1e-14)
    weight = leaf((3, dims), device, 3).detach()
    fused_grads = torch.autograd.grad((fused.carrier * weight).sum(), (x, y))
    pair_grads = torch.autograd.grad((pair.carrier * weight).sum(), (x, y))
    for a, b in zip(fused_grads, pair_grads):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-13)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group,dims,point_dims,log", GROUPS, ids=IDS)
@pytest.mark.parametrize("name", OPERATIONS)
def test_reverse_mode_against_differences(device, group, dims, point_dims, log, name):
    x, y = leaf((3, dims), device, 1), leaf((3, dims), device, 2)
    p = leaf((3, point_dims), device, 3)
    function = operations(group, log)[name]
    assert torch.autograd.gradcheck(function, (x, y, p), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group,dims,point_dims,log", GROUPS, ids=IDS)
@pytest.mark.parametrize("name", OPERATIONS)
def test_forward_mode_is_the_adjoint_of_reverse(device, group, dims, point_dims, log, name):
    x, y = leaf((3, dims), device, 1), leaf((3, dims), device, 2)
    p = leaf((3, point_dims), device, 3)
    dx, dy = leaf((3, dims), device, 4).detach(), leaf((3, dims), device, 5).detach()
    dp = leaf((3, point_dims), device, 6).detach()
    function = operations(group, log)[name]
    with fwad.dual_level():
        out, tangent = fwad.unpack_dual(function(fwad.make_dual(x.detach(), dx),
                                                 fwad.make_dual(y.detach(), dy),
                                                 fwad.make_dual(p.detach(), dp)))
    assert tangent is not None
    weight = leaf(out.shape, device, 7).detach()
    (function(x, y, p) * weight).sum().backward()
    adjoint = sum((a.grad * b).sum() for a, b in ((x, dx), (y, dy), (p, dp)) if a.grad is not None)
    assert abs(float(adjoint - (tangent * weight).sum())) < 1e-9


@pytest.mark.parametrize("group,dims,point_dims,log", GROUPS, ids=IDS)
@pytest.mark.parametrize("name", OPERATIONS)
@needs_cuda
def test_cuda_matches_cpu(group, dims, point_dims, log, name):
    x, y = leaf((4, dims), "cpu", 1), leaf((4, dims), "cpu", 2)
    p = leaf((4, point_dims), "cpu", 3)
    function = operations(group, log)[name]
    cpu = function(x, y, p)
    cuda = function(x.cuda(), y.cuda(), p.cuda())
    assert cuda.is_cuda
    np.testing.assert_allclose(cuda.detach().cpu().numpy(), cpu.detach().numpy(), atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group,dims,point_dims,log", GROUPS, ids=IDS)
def test_extra_batch_dimensions_and_constants(device, group, dims, point_dims, log):
    x = leaf((2, 3, dims), device, 1)
    pose = group.exp(x)
    other = group.from_value(group.exp(leaf((2, 3, dims), device, 2)).value.detach())
    residual = log(pose.compose(other), other)
    assert residual.shape == (2, 3, dims) and residual.device == x.device
    residual.sum().backward()
    assert x.grad is not None


@needs_cuda
@pytest.mark.parametrize("group,dims,point_dims,log,value_dims", [
    (g[0], g[1], g[2], g[3], v) for g, v in zip(GROUPS, (7, 4, 3))], ids=IDS)
def test_raw_cuda_adjoint(group, dims, point_dims, log, value_dims):
    name = {7: "se3", 4: "so3", 3: "se2"}[value_dims]
    manifold = arti.manifold
    value = group.exp(leaf((3, dims), "cpu", 1)).value.detach()
    twist = leaf((3, dims), "cpu", 2).detach()
    for op in ("adjoint", "adjoint_transpose"):
        cpu = getattr(manifold, f"{name}_{op}")(value.numpy(), twist.numpy())
        device = getattr(cu, f"{name}_{op}_cuda")(value.cuda(), twist.cuda())
        np.testing.assert_allclose(device.cpu().numpy(), cpu, atol=1e-12)


# ---- forward mode through at.Configuration ------------------------------------------------------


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
    model.add_frame("tip", model.num_bodies - 1, placement)
    return model


def config(model, xi, a0, a1, build="per_body"):
    if build == "from_blocks":
        return at.Configuration.from_blocks(model, at.SE3.exp(xi), torch.cat([a0, a1], dim=-1))
    configuration = at.Configuration(model)
    configuration[1] = at.SE3.exp(xi)
    configuration[2] = a0
    configuration[3] = a1
    return configuration


BUILDS = ["per_body", "from_blocks"]


CONFIG_DEVICES = [("cpu", "cpu"), pytest.param("cuda:0", "cpu", marks=needs_cuda),
                  pytest.param("cuda:0", "cuda:0", marks=needs_cuda)]


def configuration_operations(model):
    frame = model.num_frames - 1
    return {
        "aba": lambda q, v, x: at.aba(model, q, v, x),
        "rnea": lambda q, v, x: at.rnea(model, q, v, x),
        "mass_matvec": lambda q, v, x: at.mass_matvec(model, q, x),
        "inverse_mass_matvec": lambda q, v, x: at.inverse_mass_matvec(model, q, x),
        "frame_velocity": lambda q, v, x: at.frame_velocity(model, q, v, frame),
        "frame_acceleration": lambda q, v, x: at.frame_acceleration(model, q, v, x, frame),
    }


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("name", ["aba", "rnea", "mass_matvec", "inverse_mass_matvec", "frame_velocity", "frame_acceleration"])
@pytest.mark.parametrize("build", BUILDS)
def test_forward_mode_through_configuration(device, xi_device, name, build):
    model = floating_model()
    count = 3
    xi, a0, a1 = leaf((count, 6), xi_device, 1), leaf((count, 1), xi_device, 2), leaf((count, 1), xi_device, 3)
    v, x = leaf((count, model.nv), device, 4), leaf((count, model.nv), device, 5)
    dxi, da0, da1 = leaf((count, 6), xi_device, 6).detach(), leaf((count, 1), xi_device, 7).detach(), leaf((count, 1), xi_device, 8).detach()
    dv, dx = leaf((count, model.nv), device, 9).detach(), leaf((count, model.nv), device, 10).detach()
    function = configuration_operations(model)[name]
    with fwad.dual_level():
        q = config(model, fwad.make_dual(xi.detach(), dxi), fwad.make_dual(a0.detach(), da0),
                   fwad.make_dual(a1.detach(), da1), build)
        out, tangent = fwad.unpack_dual(function(q, fwad.make_dual(v.detach(), dv), fwad.make_dual(x.detach(), dx)))
    assert tangent is not None
    weight = leaf(out.shape, device, 11).detach()
    (function(config(model, xi, a0, a1, build), v, x) * weight).sum().backward()
    pairs = ((xi, dxi), (a0, da0), (a1, da1), (v, dv), (x, dx))
    adjoint = sum(float((a.grad.to(b.device) * b).sum()) for a, b in pairs if a.grad is not None)
    assert abs(adjoint - float((tangent * weight).sum())) < 1e-8


@pytest.mark.parametrize("device,xi_device", CONFIG_DEVICES)
@pytest.mark.parametrize("name", ["aba", "rnea", "frame_velocity"])
def test_from_blocks_matches_per_body(device, xi_device, name):
    model = floating_model()
    count = 3
    v, x = leaf((count, model.nv), device, 4), leaf((count, model.nv), device, 5)
    function = configuration_operations(model)[name]
    results = []
    for build in BUILDS:
        xi, a0, a1 = (leaf((count, 6), xi_device, 1), leaf((count, 1), xi_device, 2),
                      leaf((count, 1), xi_device, 3))
        out = function(config(model, xi, a0, a1, build), v, x)
        weight = leaf(out.shape, device, 11).detach()
        results.append((out, torch.autograd.grad((out * weight).sum(), (xi, a0, a1, v))))
    (out_a, grads_a), (out_b, grads_b) = results
    torch.testing.assert_close(out_a, out_b, rtol=0, atol=1e-12)
    for a, b in zip(grads_a, grads_b):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_from_blocks_checks_its_blocks():
    model = floating_model()
    xi, joints = leaf((2, 6), "cpu", 1), leaf((2, 2), "cpu", 2)
    with pytest.raises(ValueError, match="2 blocks"):
        at.Configuration.from_blocks(model, at.SE3.exp(xi))
    with pytest.raises(TypeError, match="SE3"):
        at.Configuration.from_blocks(model, xi, joints)
    with pytest.raises(ValueError, match="last dimension 2"):
        at.Configuration.from_blocks(model, at.SE3.exp(xi), joints[:, :1])


@pytest.mark.parametrize("device", DEVICES)
def test_frame_pose_forward_mode_through_configuration(device):
    model = floating_model()
    count = 3
    frame = model.num_frames - 1
    xi, a0, a1 = leaf((count, 6), device, 1), leaf((count, 1), device, 2), leaf((count, 1), device, 3)
    dxi, da0, da1 = leaf((count, 6), device, 6).detach(), leaf((count, 1), device, 7).detach(), leaf((count, 1), device, 8).detach()
    target = at.SE3.exp(leaf((count, 6), device, 9).detach())

    def residual(q):
        return at.log6(at.frame_pose(model, q, frame), target)
    with fwad.dual_level():
        q = config(model, fwad.make_dual(xi.detach(), dxi), fwad.make_dual(a0.detach(), da0), fwad.make_dual(a1.detach(), da1))
        out, tangent = fwad.unpack_dual(residual(q))
    weight = leaf(out.shape, device, 11).detach()
    (residual(config(model, xi, a0, a1)) * weight).sum().backward()
    adjoint = float((xi.grad * dxi).sum() + (a0.grad * da0).sum() + (a1.grad * da1).sum())
    assert abs(adjoint - float((tangent * weight).sum())) < 1e-8
    assert torch.autograd.gradcheck(lambda xi, a0, a1: residual(config(model, xi, a0, a1)),
                                    (xi, a0, a1), eps=1e-6, atol=1e-5, rtol=1e-4)
