import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

mf = arti.manifold


def leaf(shape, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, requires_grad=True)


# ---- SO(3) -------------------------------------------------------------------------------------


def test_so3_exp_matches_manifold_module():
    xi = leaf((4, 3), 1)
    rotation = at.SO3.exp(xi)
    expected = mf.so3_exp(xi.detach().numpy())
    np.testing.assert_allclose(rotation.value.detach().numpy(), expected, atol=1e-9)
    assert not rotation.value.requires_grad


def so3_gram_schmidt_z(shape, seed):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, shape)
    z[..., 0] += 2.0   # a, b kept away from the collinear degeneracy
    z[..., 3] += 2.0
    return torch.tensor(z, dtype=torch.float64, requires_grad=True)


def test_so3_from_gram_schmidt_matches_manifold_module():
    z = so3_gram_schmidt_z((4, 6), 5)
    rotation = at.SO3.from_gram_schmidt(z)
    expected = mf.so3_gram_schmidt(z.detach().numpy())
    np.testing.assert_allclose(rotation.value.detach().numpy(), expected, atol=1e-9)
    assert not rotation.value.requires_grad


def test_so3_gradcheck_gram_schmidt():
    identity_value = torch.zeros(3, 4, dtype=torch.float64)
    identity_value[:, 0] = 1.0
    identity = at.SO3.from_value(identity_value)

    def f(z):
        return at.log3(at.SO3.from_gram_schmidt(z), identity)

    assert torch.autograd.gradcheck(f, (so3_gram_schmidt_z((3, 6), 6),), eps=1e-6, atol=1e-4)


def test_so3_compose_act_log3_match_manifold_module():
    xi_a, xi_b = leaf((4, 3), 2), leaf((4, 3), 3)
    point = leaf((4, 3), 4)
    a, b = at.SO3.exp(xi_a), at.SO3.exp(xi_b)

    c = a.compose(b)
    np.testing.assert_allclose(
        c.value.detach().numpy(),
        mf.so3_compose(a.value.detach().numpy(), b.value.detach().numpy()),
        atol=1e-9)

    y = a.act(point)
    np.testing.assert_allclose(
        y.detach().numpy(), mf.so3_act(a.value.detach().numpy(), point.detach().numpy()), atol=1e-9)

    r = at.log3(a, b)
    np.testing.assert_allclose(
        r.detach().numpy(), mf.so3_log3(a.value.detach().numpy(), b.value.detach().numpy()), atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_so3_gradcheck_exp_compose_log3(seed):
    def f(xi1, xi2, xi3):
        a, b, c = at.SO3.exp(xi1), at.SO3.exp(xi2), at.SO3.exp(xi3)
        return at.log3(a @ b, c)

    args = (leaf((2, 3), seed), leaf((2, 3), seed + 100), leaf((2, 3), seed + 200))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_so3_gradcheck_act():
    def f(xi, point):
        return at.SO3.exp(xi).act(point)

    assert torch.autograd.gradcheck(f, (leaf((3, 3), 20), leaf((3, 3), 21)), eps=1e-6, atol=1e-4)


def test_so3_gradcheck_inverse():
    identity_value = torch.zeros(3, 4, dtype=torch.float64)
    identity_value[:, 0] = 1.0
    identity = at.SO3.from_value(identity_value)

    def f(xi):
        return at.log3(at.SO3.exp(xi).inverse(), identity)

    assert torch.autograd.gradcheck(f, (leaf((3, 3), 22),), eps=1e-6, atol=1e-4)


def test_so3_from_value_constant_gets_no_gradient():
    value = torch.zeros(3, 4, dtype=torch.float64)
    value[:, 0] = 1.0
    constant = at.SO3.from_value(value)
    moving = at.SO3.exp(leaf((3, 3), 23))

    r = at.log3(moving, constant)
    r.square().sum().backward()
    assert constant.carrier.grad is None


# ---- SE(2) --------------------------------------------------------------------------------------


def test_se2_exp_matches_manifold_module():
    xi = leaf((4, 3), 30)
    pose = at.SE2.exp(xi)
    expected = mf.se2_exp(xi.detach().numpy())
    np.testing.assert_allclose(pose.value.detach().numpy(), expected, atol=1e-9)
    assert not pose.value.requires_grad


def se2_gram_schmidt_z(shape, seed):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, shape)
    z[..., 0] += 2.0   # a kept away from the zero-norm degeneracy
    return torch.tensor(z, dtype=torch.float64, requires_grad=True)


def test_se2_from_gram_schmidt_matches_manifold_module():
    z = se2_gram_schmidt_z((4, 4), 34)
    pose = at.SE2.from_gram_schmidt(z)
    expected = mf.se2_gram_schmidt(z.detach().numpy())
    np.testing.assert_allclose(pose.value.detach().numpy(), expected, atol=1e-9)
    assert not pose.value.requires_grad


def test_se2_gradcheck_gram_schmidt():
    identity = at.SE2.from_value(torch.zeros(3, 3, dtype=torch.float64))

    def f(z):
        return at.se2_log(at.SE2.from_gram_schmidt(z), identity)

    assert torch.autograd.gradcheck(f, (se2_gram_schmidt_z((3, 4), 35),), eps=1e-6, atol=1e-4)


def test_se2_compose_act_log_match_manifold_module():
    xi_a, xi_b = leaf((4, 3), 31), leaf((4, 3), 32)
    point = leaf((4, 2), 33)
    a, b = at.SE2.exp(xi_a), at.SE2.exp(xi_b)

    c = a.compose(b)
    np.testing.assert_allclose(
        c.value.detach().numpy(),
        mf.se2_compose(a.value.detach().numpy(), b.value.detach().numpy()),
        atol=1e-9)

    y = a.act(point)
    np.testing.assert_allclose(
        y.detach().numpy(), mf.se2_act(a.value.detach().numpy(), point.detach().numpy()), atol=1e-9)

    r = at.se2_log(a, b)
    np.testing.assert_allclose(
        r.detach().numpy(), mf.se2_log(a.value.detach().numpy(), b.value.detach().numpy()), atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_se2_gradcheck_exp_compose_log(seed):
    def f(xi1, xi2, xi3):
        a, b, c = at.SE2.exp(xi1), at.SE2.exp(xi2), at.SE2.exp(xi3)
        return at.se2_log(a @ b, c)

    args = (leaf((2, 3), seed), leaf((2, 3), seed + 100), leaf((2, 3), seed + 200))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_se2_gradcheck_act():
    def f(xi, point):
        return at.SE2.exp(xi).act(point)

    assert torch.autograd.gradcheck(f, (leaf((3, 3), 40), leaf((3, 2), 41)), eps=1e-6, atol=1e-4)


def test_se2_gradcheck_inverse():
    identity = at.SE2.from_value(torch.zeros(3, 3, dtype=torch.float64))

    def f(xi):
        return at.se2_log(at.SE2.exp(xi).inverse(), identity)

    assert torch.autograd.gradcheck(f, (leaf((3, 3), 42),), eps=1e-6, atol=1e-4)


def test_se2_from_value_constant_gets_no_gradient():
    constant = at.SE2.from_value(torch.zeros(3, 3, dtype=torch.float64))
    moving = at.SE2.exp(leaf((3, 3), 43))

    r = at.se2_log(moving, constant)
    r.square().sum().backward()
    assert constant.carrier.grad is None
