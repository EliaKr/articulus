import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

mf = arti.manifold


def leaf(shape, seed):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, requires_grad=True)


def test_log6_without_other_matches_identity():
    pose = at.SE3.exp(leaf((4, 6), 9))
    identity_value = torch.zeros(4, 7, dtype=torch.float64)
    identity_value[:, 0] = 1.0
    identity = at.SE3.from_value(identity_value)

    np.testing.assert_allclose(
        at.log6(pose).detach().numpy(), at.log6(pose, identity).detach().numpy(), atol=1e-12)


def test_exp_matches_manifold_module():
    xi = leaf((4, 6), 1)
    pose = at.SE3.exp(xi)
    expected = mf.se3_exp(xi.detach().numpy())
    np.testing.assert_allclose(pose.value.detach().numpy(), expected, atol=1e-9)
    # The value never requires grad: PyTorch computes no gradient for the quaternion storage.
    assert not pose.value.requires_grad


def gram_schmidt_z(shape, seed):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, shape)
    z[..., 0] += 2.0   # a, b kept away from the collinear degeneracy
    z[..., 4] += 2.0
    return torch.tensor(z, dtype=torch.float64, requires_grad=True)


def test_from_gram_schmidt_matches_manifold_module():
    z = gram_schmidt_z((4, 9), 5)
    pose = at.SE3.from_gram_schmidt(z)
    expected = mf.se3_gram_schmidt(z.detach().numpy())
    np.testing.assert_allclose(pose.value.detach().numpy(), expected, atol=1e-9)
    assert not pose.value.requires_grad


def test_gradcheck_gram_schmidt():
    identity_value = torch.zeros(3, 7, dtype=torch.float64)
    identity_value[:, 0] = 1.0
    identity = at.SE3.from_value(identity_value)

    def f(z):
        return at.log6(at.SE3.from_gram_schmidt(z), identity)

    assert torch.autograd.gradcheck(f, (gram_schmidt_z((3, 9), 6),), eps=1e-6, atol=1e-4)


def test_compose_act_log6_match_manifold_module():
    xi_a, xi_b = leaf((4, 6), 2), leaf((4, 6), 3)
    point = leaf((4, 3), 4)
    a, b = at.SE3.exp(xi_a), at.SE3.exp(xi_b)

    c = a.compose(b)
    np.testing.assert_allclose(
        c.value.detach().numpy(),
        mf.se3_compose(a.value.detach().numpy(), b.value.detach().numpy()),
        atol=1e-9,
    )

    y = a.act(point)
    np.testing.assert_allclose(
        y.detach().numpy(),
        mf.se3_act(a.value.detach().numpy(), point.detach().numpy()),
        atol=1e-9,
    )

    r = at.log6(a, b)
    np.testing.assert_allclose(
        r.detach().numpy(),
        mf.se3_log6(a.value.detach().numpy(), b.value.detach().numpy()),
        atol=1e-9,
    )


def test_end_to_end_example_from_the_guide():
    """a = f1(x1); b = f2(x2); c = f3(x3); r = log6(a @ b, c); r.square().sum().backward()."""
    xi1, xi2, xi3 = leaf((5, 6), 10), leaf((5, 6), 11), leaf((5, 6), 12)
    a, b, c = at.SE3.exp(xi1), at.SE3.exp(xi2), at.SE3.exp(xi3)

    r = at.log6(a @ b, c)
    loss = r.square().sum()
    loss.backward()

    assert xi1.grad is not None and torch.isfinite(xi1.grad).all()
    assert xi2.grad is not None and torch.isfinite(xi2.grad).all()
    assert xi3.grad is not None and torch.isfinite(xi3.grad).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gradcheck_exp_compose_log6(seed):
    def f(xi1, xi2, xi3):
        a, b, c = at.SE3.exp(xi1), at.SE3.exp(xi2), at.SE3.exp(xi3)
        return at.log6(a @ b, c)

    args = (leaf((2, 6), seed), leaf((2, 6), seed + 100), leaf((2, 6), seed + 200))
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-4)


def test_gradcheck_act():
    def f(xi, point):
        return at.SE3.exp(xi).act(point)

    assert torch.autograd.gradcheck(f, (leaf((3, 6), 20), leaf((3, 3), 21)), eps=1e-6, atol=1e-4)


def test_gradcheck_inverse():
    identity_value = torch.zeros(3, 7, dtype=torch.float64)
    identity_value[:, 0] = 1.0
    identity = at.SE3.from_value(identity_value)

    def f(xi):
        return at.log6(at.SE3.exp(xi).inverse(), identity)

    assert torch.autograd.gradcheck(f, (leaf((3, 6), 22),), eps=1e-6, atol=1e-4)


def test_from_value_constant_gets_no_gradient():
    value = torch.zeros(3, 7, dtype=torch.float64)
    value[:, 0] = 1.0
    constant = at.SE3.from_value(value)
    moving = at.SE3.exp(leaf((3, 6), 23))

    r = at.log6(moving, constant)
    r.square().sum().backward()
    assert constant.carrier.grad is None  # not a leaf requiring grad: nothing to accumulate into


def test_float32_dtype_preserved():
    xi = torch.tensor(np.random.default_rng(5).uniform(-1, 1, (3, 6)), dtype=torch.float32,
                       requires_grad=True)
    pose = at.SE3.exp(xi)
    assert pose.value.dtype == torch.float32
    assert pose.carrier.dtype == torch.float32


def test_rejects_wrong_shape_and_type():
    with pytest.raises(ValueError):
        at.SE3.exp(leaf((4, 5), 6))
    with pytest.raises(TypeError):
        at.SE3.exp(leaf((4, 6), 6).detach().numpy())
