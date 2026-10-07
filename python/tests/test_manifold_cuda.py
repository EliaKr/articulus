import numpy as np
import pytest

import articulus as arti

torch = pytest.importorskip("torch")
import articulus.torch as at  # noqa: E402

cu = arti.cuda
pytestmark = pytest.mark.skipif(
    cu is None or not cu.is_available() or not torch.cuda.is_available(),
    reason="no CUDA build or device available (for articulus, or for PyTorch)")

# Gradient-correctness note: `torch.autograd.gradcheck` cannot be used directly on `SE3.exp`'s
# own carrier -- its forward numerical content is deliberately meaningless garbage (see the
# module docstring in python/articulus/torch.py), so a finite difference of `carrier` itself
# would just compare garbage to garbage. Every CPU test of `_ExpImpl` already works around this
# by gradchecking through a downstream consumer (`log6`, `.act()`, ...) that gives `carrier` a
# real forward/backward combination. Those consumers are CPU-only in this stage (see the plan:
# only `.exp()`/`.from_gram_schmidt()` get CUDA kernels for now), so here we instead inject an
# explicit cotangent directly via `carrier.backward(cotangent)` and compare the resulting
# `xi.grad` against the same call on the CPU path -- a direct, meaningful correctness check of
# the CUDA VJP (already independently verified against the CPU nanobind `se3_exp_vjp` at the
# binding level too).


def leaf(shape, seed, device="cpu"):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(-1, 1, shape), dtype=torch.float64, device=device,
                        requires_grad=True)


def test_se3_exp_cuda_matches_cpu():
    n = 6
    xi_cpu = leaf((n, 6), 1)
    xi_cuda = xi_cpu.detach().clone().cuda().requires_grad_(True)

    pose_cpu = at.SE3.exp(xi_cpu)
    pose_cuda = at.SE3.exp(xi_cuda)
    assert pose_cuda.value.is_cuda
    np.testing.assert_allclose(
        pose_cuda.value.detach().cpu().numpy(), pose_cpu.value.detach().numpy(), atol=1e-9)


def test_se3_exp_cuda_backward_matches_cpu():
    n = 5
    xi_cpu = leaf((n, 6), 2)
    xi_cuda = xi_cpu.detach().clone().cuda().requires_grad_(True)
    cotangent_cpu = leaf((n, 6), 3).detach()
    cotangent_cuda = cotangent_cpu.cuda()

    at.SE3.exp(xi_cpu).carrier.backward(cotangent_cpu)
    at.SE3.exp(xi_cuda).carrier.backward(cotangent_cuda)

    np.testing.assert_allclose(
        xi_cuda.grad.cpu().numpy(), xi_cpu.grad.numpy(), atol=1e-9)


def test_se3_exp_cuda_preserves_leading_batch_dims():
    xi = leaf((2, 3, 6), 4, device="cuda")
    pose = at.SE3.exp(xi)
    assert pose.value.shape == (2, 3, 7)
    assert pose.carrier.shape == (2, 3, 6)


def test_se3_exp_cuda_float32():
    n = 4
    xi64 = leaf((n, 6), 5)
    xi32_cuda = xi64.detach().to(torch.float32).cuda()
    pose32 = at.SE3.exp(xi32_cuda)
    assert pose32.value.dtype == torch.float32
    np.testing.assert_allclose(
        pose32.value.cpu().numpy(), at.SE3.exp(xi64).value.detach().numpy(), atol=2e-6)


def test_se3_exp_cuda_rejects_wrong_last_dimension():
    xi = torch.zeros(3, 5, dtype=torch.float64, device="cuda")   # should be (batch, 6)
    with pytest.raises(ValueError, match="last dimension"):
        at.SE3.exp(xi)


def test_se3_exp_dispatches_on_device():
    """A plain Python float/list/CPU tensor still takes the CPU path (unchanged); only an
    actual CUDA tensor dispatches to the new kernel."""
    xi_cpu = leaf((3, 6), 6)
    pose = at.SE3.exp(xi_cpu)
    assert not pose.value.is_cuda


def gram_schmidt_leaf(shape, seed, device="cpu"):
    # a, b kept away from the collinear degeneracy documented on SE3::from_gram_schmidt.
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, shape)
    z[..., 0] += 2.0
    z[..., 4] += 2.0
    return torch.tensor(z, dtype=torch.float64, device=device, requires_grad=True)


def test_se3_gram_schmidt_cuda_matches_cpu():
    n = 6
    z_cpu = gram_schmidt_leaf((n, 9), 7)
    z_cuda = z_cpu.detach().clone().cuda().requires_grad_(True)

    pose_cpu = at.SE3.from_gram_schmidt(z_cpu)
    pose_cuda = at.SE3.from_gram_schmidt(z_cuda)
    assert pose_cuda.value.is_cuda
    np.testing.assert_allclose(
        pose_cuda.value.detach().cpu().numpy(), pose_cpu.value.detach().numpy(), atol=1e-9)


def test_se3_gram_schmidt_cuda_backward_matches_cpu():
    n = 5
    z_cpu = gram_schmidt_leaf((n, 9), 8)
    z_cuda = z_cpu.detach().clone().cuda().requires_grad_(True)
    cotangent_cpu = leaf((n, 6), 9).detach()
    cotangent_cuda = cotangent_cpu.cuda()

    at.SE3.from_gram_schmidt(z_cpu).carrier.backward(cotangent_cpu)
    at.SE3.from_gram_schmidt(z_cuda).carrier.backward(cotangent_cuda)

    np.testing.assert_allclose(z_cuda.grad.cpu().numpy(), z_cpu.grad.numpy(), atol=1e-9)


def test_se3_gram_schmidt_cuda_preserves_leading_batch_dims():
    z = gram_schmidt_leaf((2, 3, 9), 10, device="cuda")
    pose = at.SE3.from_gram_schmidt(z)
    assert pose.value.shape == (2, 3, 7)
    assert pose.carrier.shape == (2, 3, 6)


def test_se3_gram_schmidt_dispatches_on_device():
    z_cpu = gram_schmidt_leaf((3, 9), 11)
    pose = at.SE3.from_gram_schmidt(z_cpu)
    assert not pose.value.is_cuda
