"""articulus.torch.integrate, difference and interpolate: one autograd node each, against the
composition of the manifold ops (values and gradients), the scalar functions, gradcheck in both
modes on every manifold joint kind, mimic models, and torch.compile."""
import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

from test_constrained_dynamics import chain, legged  # noqa: E402
from test_torch_dynamics import leaf  # noqa: E402

cuda = pytest.mark.skipif(arti.cuda is None or not torch.cuda.is_available(), reason="needs CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]
CHECK = dict(eps=1e-6, atol=1e-6, rtol=1e-5, check_forward_ad=True)


@pytest.fixture(autouse=True, scope="module")
def release_compiled_code():
    """Compiled code keeps the models it was compiled for alive: drop it after this module."""
    yield
    import gc
    torch._dynamo.reset()
    gc.collect()


def manifold_model():
    """A floating base, then a revolute, a ball (so3), a planar (se2), a continuous and a mimic joint:
    the blocks SE3, (batch, 1), SO3, SE2, (batch, 1)."""
    model = arti.Model()
    base = model.add_free_floating_base("base", arti.Inertia(2.0, np.array([0.05, 0, 0]), np.eye(3) * 0.02))
    place = np.eye(4)
    place[:3, 3] = [0.1, 0.0, -0.1]
    hinge = model.add_body("hinge", base, arti.Joint.revolute(np.array([1, 0, 0], dtype=float)), place)
    ball = model.add_body("ball", hinge, arti.Joint.so3(), place)
    planar = model.add_body("planar", ball, arti.Joint.se2(), place)
    wheel = model.add_body("wheel", planar, arti.Joint.continuous(np.array([0, 0, 1], dtype=float)), place)
    model.add_mimic_body("follower", wheel, arti.Joint.revolute(np.array([0, 1, 0], dtype=float)), place, hinge, 0.5, 0.1)
    return model


def manifold_leaves(batch, device, seed):
    """(base, hinge, ball, planar, wheel) tangents: the blocks are SE3.exp, SO3.exp, SE2.exp of them."""
    sizes = (6, 1, 3, 3, 1)
    return [(0.4 * leaf((batch, size), seed + k)).to(device).detach().requires_grad_()
            for k, size in enumerate(sizes)]


def manifold_configuration(model, base, hinge, ball, planar, wheel):
    return at.Configuration.from_blocks(model, at.SE3.exp(base), hinge, at.SO3.exp(ball),
                                        at.SE2.exp(planar), wheel)


def readout(q):
    """Tensors that depend on every block of a configuration (the poses through their logarithms,
    since a carrier's numbers are not its value)."""
    if not isinstance(q, at.Configuration):
        return (q,)
    logs = {at.SE3: at.log6, at.SO3: at.log3, at.SE2: at.se2_log}
    return tuple(logs[type(block)](block) if type(block) in logs else block for block in q.blocks())


def floating(model, batch, device, seed):
    xi = (0.3 * leaf((batch, 6), seed)).to(device).detach().requires_grad_()
    joints = (0.4 * leaf((batch, model.nq - 7), seed + 1)).to(device).detach().requires_grad_()
    return xi, joints


def assert_same(fused, composed, leaves, seed):
    """Equal values and equal gradients of a random weighting of the outputs."""
    results = []
    weights = None
    for function in (fused, composed):
        outputs = function(*leaves)
        if weights is None:
            weights = [leaf(tuple(out.shape), seed + k).to(out.device).detach() for k, out in enumerate(outputs)]
        loss = sum((out * weight).sum() for out, weight in zip(outputs, weights))
        results.append((outputs, torch.autograd.grad(loss, leaves, allow_unused=True)))
    (out_a, grad_a), (out_b, grad_b) = results
    for a, b in zip(out_a, out_b):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
    for a, b in zip(grad_a, grad_b):
        if a is None or b is None:
            assert a is None and b is None
        else:
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("device", DEVICES)
def test_integrate_and_difference_match_the_composition(device):
    """On a floating base with revolute joints: integrate is SE3.integrate and an addition, and
    difference the relative log6 and a subtraction."""
    model, _ = legged()
    xi0, joints0 = floating(model, 3, device, 1)
    xi1, joints1 = floating(model, 3, device, 3)
    v = leaf((3, model.nv), 5).to(device).detach().requires_grad_()
    dt = 0.05

    def fused_integrate(xi, joints, v):
        q = at.Configuration.from_blocks(model, at.SE3.exp(xi), joints)
        return readout(at.integrate(model, q, v, dt))

    def composed_integrate(xi, joints, v):
        base = at.SE3.exp(xi).integrate(dt * v[:, :6])
        return readout(at.Configuration.from_blocks(model, base, joints + dt * v[:, 6:]))

    assert_same(fused_integrate, composed_integrate, [xi0, joints0, v], 10)

    def fused_difference(xi0, joints0, xi1, joints1):
        q0 = at.Configuration.from_blocks(model, at.SE3.exp(xi0), joints0)
        q1 = at.Configuration.from_blocks(model, at.SE3.exp(xi1), joints1)
        return (at.difference(model, q0, q1),)

    def composed_difference(xi0, joints0, xi1, joints1):
        return (torch.cat([at.log6(at.SE3.exp(xi1), at.SE3.exp(xi0)), joints1 - joints0], dim=1),)

    assert_same(fused_difference, composed_difference, [xi0, joints0, xi1, joints1], 20)


@pytest.mark.parametrize("device", DEVICES)
def test_interpolate_is_integrate_of_the_scaled_difference(device):
    """interpolate(q0, q1, alpha) = integrate(q0, alpha difference(q0, q1)), alpha's gradient
    included, on every manifold joint kind."""
    model = manifold_model()
    first = manifold_leaves(2, device, 30)
    second = manifold_leaves(2, device, 40)
    alpha = torch.tensor(0.35, dtype=torch.float64, device=device, requires_grad=True)

    def fused(alpha, *leaves):
        q0, q1 = manifold_configuration(model, *leaves[:5]), manifold_configuration(model, *leaves[5:])
        return readout(at.interpolate(model, q0, q1, alpha))

    def composed(alpha, *leaves):
        q0, q1 = manifold_configuration(model, *leaves[:5]), manifold_configuration(model, *leaves[5:])
        return readout(at.integrate(model, q0, alpha * at.difference(model, q0, q1), 1.0))

    assert_same(fused, composed, [alpha, *first, *second], 50)


@pytest.mark.parametrize("device", DEVICES)
def test_values_match_the_scalar_functions(device):
    model = manifold_model()
    leaves = manifold_leaves(3, device, 60)
    other = manifold_leaves(3, device, 70)
    v = leaf((3, model.nv), 80).to(device).detach()
    with torch.no_grad():
        q0, q1 = manifold_configuration(model, *leaves), manifold_configuration(model, *other)
        value0, value1 = q0.assemble()[0].cpu().numpy(), q1.assemble()[0].cpu().numpy()
        nxt = at.integrate(model, q0, v, 0.2).assemble()[0].cpu().numpy()
        d = at.difference(model, q0, q1).cpu().numpy()
        mid = at.interpolate(model, q0, q1, 0.3).assemble()[0].cpu().numpy()
    vs = v.cpu().numpy()
    for k in range(3):
        np.testing.assert_allclose(nxt[k], arti.integrate(model, value0[k], vs[k], 0.2), atol=1e-12)
        np.testing.assert_allclose(d[k], arti.difference(model, value0[k], value1[k]), atol=1e-12)
        np.testing.assert_allclose(mid[k], arti.interpolate(model, value0[k], value1[k], 0.3), atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_every_manifold_joint(device):
    model = manifold_model()
    first = manifold_leaves(2, device, 90)
    second = manifold_leaves(2, device, 100)
    v = leaf((2, model.nv), 110).to(device).detach().requires_grad_()
    alpha = torch.tensor(0.6, dtype=torch.float64, device=device, requires_grad=True)

    def integrate(v, *leaves):
        return readout(at.integrate(model, manifold_configuration(model, *leaves), v, 0.1))

    def difference(*leaves):
        q0, q1 = manifold_configuration(model, *leaves[:5]), manifold_configuration(model, *leaves[5:])
        return at.difference(model, q0, q1)

    def interpolate(alpha, *leaves):
        q0, q1 = manifold_configuration(model, *leaves[:5]), manifold_configuration(model, *leaves[5:])
        return readout(at.interpolate(model, q0, q1, alpha))

    assert torch.autograd.gradcheck(integrate, (v, *first), **CHECK)
    assert torch.autograd.gradcheck(difference, (*first, *second), **CHECK)
    assert torch.autograd.gradcheck(interpolate, (alpha, *first, *second), **CHECK)


def mimic_chain():
    """Revolute, continuous and prismatic joints with two mimic joints: q is a plain tensor."""
    model, _ = chain(3)
    place = np.eye(4)
    place[:3, 3] = [0.0, 0.1, 0.0]
    model.add_mimic_body("m0", 2, arti.Joint.revolute(np.array([0, 0, 1], dtype=float)), place, 1, -0.7, 0.1)
    wheel = model.add_body("wheel", model.num_bodies - 1, arti.Joint.continuous(np.array([1, 0, 0], dtype=float)), place)
    model.add_mimic_body("m1", wheel, arti.Joint.prismatic(np.array([0, 1, 0], dtype=float)), place, wheel, 0.3, 0.0)
    model.add_body("slider", model.num_bodies - 1, arti.Joint.prismatic(np.array([1, 0, 0], dtype=float)), place)
    return model


@pytest.mark.parametrize("device", DEVICES)
def test_plain_tensors_and_mimic_joints(device):
    model = mimic_chain()
    q0 = (0.5 * leaf((3, model.nq), 120)).to(device).detach().requires_grad_()
    q1 = (0.5 * leaf((3, model.nq), 121)).to(device).detach().requires_grad_()
    v = leaf((3, model.nv), 122).to(device).detach().requires_grad_()
    alpha = torch.tensor(0.25, dtype=torch.float64, device=device, requires_grad=True)
    out = at.integrate(model, q0, v, 0.1)
    assert isinstance(out, torch.Tensor) and out.shape == (3, model.nq)
    assert torch.autograd.gradcheck(lambda q, v: at.integrate(model, q, v, 0.1), (q0, v), **CHECK)
    assert torch.autograd.gradcheck(lambda a, b: at.difference(model, a, b), (q0, q1), **CHECK)
    assert torch.autograd.gradcheck(lambda a, b, s: at.interpolate(model, a, b, s), (q0, q1, alpha), **CHECK)


def test_float32_and_errors():
    model, _ = legged()
    xi, joints = floating(model, 2, "cpu", 130)
    q = at.Configuration.from_blocks(model, at.SE3.exp(xi.float()), joints.float())
    v = leaf((2, model.nv), 131).float()
    nxt = at.integrate(model, q, v, 0.1)
    assert all(block.value.dtype == torch.float32 if isinstance(block, at.SE3) else block.dtype == torch.float32
               for block in nxt.blocks())
    assert at.difference(model, q, nxt).dtype == torch.float32
    with pytest.raises(TypeError):
        at.integrate(model, torch.zeros(2, model.nv, dtype=torch.float64), v.double(), 0.1)
    with pytest.raises(ValueError):
        at.interpolate(model, q, nxt, torch.ones(2))
    with pytest.raises(ValueError):
        at.integrate(model, q, v, float("nan"))


@pytest.mark.parametrize("device", DEVICES)
def test_torch_compile(device):
    model = manifold_model()
    first = [x.detach() for x in manifold_leaves(2, device, 140)]
    second = [x.detach() for x in manifold_leaves(2, device, 150)]
    v = leaf((2, model.nv), 160).to(device).detach()

    def function(v, *leaves):
        q0, q1 = manifold_configuration(model, *leaves[:5]), manifold_configuration(model, *leaves[5:])
        return (*readout(at.integrate(model, q0, v, 0.1)), at.difference(model, q0, q1),
                *readout(at.interpolate(model, q0, q1, 0.4)))

    torch._dynamo.reset()
    compiled = torch.compile(function, fullgraph=True, backend="eager")
    leaves = [x.requires_grad_() for x in (v, *first, *second)]
    eager, traced = function(*leaves), compiled(*leaves)
    for a, b in zip(eager, traced):
        torch.testing.assert_close(a, b)
    grads = [torch.autograd.grad(sum(out.square().sum() for out in outputs), leaves)
             for outputs in (eager, traced)]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)
