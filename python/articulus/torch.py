"""articulus.torch -- differentiable SE(3) poses for PyTorch.

CPU-only, built on `articulus.manifold`'s batched primal operations and their analytic,
matrix-free JVPs/VJPs (see `include/articulus/manifold/se3.hpp` and the guide's "Derivation of
the SE(3) exponential and its Jacobians" / "Differentiating composition, inversion, point
action, and pose residuals" sections).

The central design question for a pose-valued PyTorch layer is: a pose's persistent storage
`(quaternion, translation) in R^7` and its intrinsic local perturbation `R^6` have different
dimensions, so giving the storage tensor an ordinary PyTorch gradient is the wrong object (a
seven-dimensional "gradient" of a redundant quaternion). The fix used throughout this module is
the *autograd carrier*: an `SE3` is a pair

    value:   (..., 7) plain data (quaternion, translation); PyTorch never computes a gradient
             for it (every op marks it `ctx.mark_non_differentiable`).
    carrier: (..., 6) tensor whose only purpose is to give PyTorch a same-shaped, correctly
             wired autograd edge. Its own forward numerical contents are never read by any
             operation here; during `loss.backward()`, the gradient PyTorch computes *for* a
             carrier is exactly the pose's intrinsic body-tangent cotangent.

This means ordinary code

    a = f1(x1)          # SE3, from SE3.exp(xi) on some NN output xi
    b = f2(x2)          # SE3
    r = articulus.torch.log6(a @ b, c)
    r.square().sum().backward()

propagates six-dimensional Lie-group cotangents end to end, through PyTorch's native
`loss.backward()`, without ever differentiating the quaternion storage or needing a "pullback".

`SE3.exp` (the exponential-coordinate decoder) and `SE3.from_gram_schmidt` (the 6D-rotation
decoder) each produce an `SE3` from an unconstrained NN output; `.compose`/`@`, `.inverse()`,
`.act()` and `log6()` operate on `SE3`s. `log6(p)` is the plain SE(3) logarithm; `log6(p, other)`
is the relative logarithm `log(other^-1 p)` (`log6(p) == log6(p, identity)`). `SE3.from_value`
wraps a plain, non-differentiable pose (a constant, or a value computed outside this module) for
use as an operand.

Like the rest of Articulus's PyTorch support, `torch` is imported lazily: the rest of the
package does not need it installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from . import manifold as _manifold

if TYPE_CHECKING:
    import torch as _torch_module

__all__ = ["SE3", "log6"]


def _require_torch() -> "_torch_module":
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "articulus.torch requires PyTorch, which isn't installed. Install it separately "
            "(pip install torch); the rest of Articulus does not need it."
        ) from error
    return torch


def _native_dtype(torch, dtype):
    if dtype == torch.float64:
        return np.float64
    if dtype == torch.float32:
        return np.float32
    raise TypeError(f"expected a float32 or float64 tensor; got {dtype}")


def _check_tensor(torch, tensor: Any, name: str, last_dim: int) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if tensor.device.type != "cpu":
        raise ValueError(f"{name} must be a CPU tensor (articulus.torch is CPU-only)")
    _native_dtype(torch, tensor.dtype)
    if tensor.ndim == 0 or tensor.shape[-1] != last_dim:
        raise ValueError(f"{name} must have last dimension {last_dim}; got shape {tuple(tensor.shape)}")


def _flatten(tensor) -> tuple[np.ndarray, tuple[int, ...]]:
    """(*batch, dims) torch tensor -> (contiguous (-1, dims) numpy array, batch shape)."""
    last_dim = tensor.shape[-1]
    batch_shape = tuple(tensor.shape[:-1])
    flat = tensor.detach().reshape(-1, last_dim).numpy()
    return np.ascontiguousarray(flat), batch_shape


def _unflatten(torch, array: np.ndarray, batch_shape: tuple[int, ...], dtype) -> "_torch_module.Tensor":
    last_dim = array.shape[-1]
    return torch.from_numpy(np.ascontiguousarray(array)).to(dtype=dtype).reshape(*batch_shape, last_dim)


class _ExpImpl:
    """exp_ad(xi) -> (value, carrier): the only differentiable input is xi."""

    @staticmethod
    def forward(ctx, xi):
        torch = _require_torch()
        _check_tensor(torch, xi, "xi", 6)
        xi_native, batch_shape = _flatten(xi)
        ctx.xi_native = xi_native
        ctx.batch_shape = batch_shape
        ctx.dtype = xi.dtype
        value_native = _manifold.se3_exp(xi_native)
        value = _unflatten(torch, value_native, batch_shape, xi.dtype)
        carrier = torch.empty_like(xi)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_xi_native = _manifold.se3_exp_vjp(ctx.xi_native, grad_carrier_native)
        return _unflatten(torch, grad_xi_native, ctx.batch_shape, ctx.dtype)


class _GramSchmidtImpl:
    """gram_schmidt_ad(z) -> (value, carrier): the only differentiable input is z (the nine raw
    coordinates (a, b, t), concatenated the way a single nn.Linear(in, 9) head would emit them)."""

    @staticmethod
    def forward(ctx, z):
        torch = _require_torch()
        _check_tensor(torch, z, "z", 9)
        z_native, batch_shape = _flatten(z)
        ctx.z_native = z_native
        ctx.batch_shape = batch_shape
        ctx.dtype = z.dtype
        value_native = _manifold.se3_gram_schmidt(z_native)
        value = _unflatten(torch, value_native, batch_shape, z.dtype)
        carrier = torch.empty(*batch_shape, 6, dtype=z.dtype)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_z_native = _manifold.se3_gram_schmidt_vjp(ctx.z_native, grad_carrier_native)
        return _unflatten(torch, grad_z_native, ctx.batch_shape, ctx.dtype)


class _ComposeImpl:
    """compose_ad(av, ac, bv, bc) -> (cv, cc): depends only on av, bv; ac, bc only carry the
    autograd edge back to whatever produced a and b."""

    @staticmethod
    def forward(ctx, av, ac, bv, bc):
        torch = _require_torch()
        _check_tensor(torch, av, "a.value", 7)
        _check_tensor(torch, bv, "b.value", 7)
        av_native, batch_shape = _flatten(av)
        bv_native, _ = _flatten(bv)
        ctx.bv_native = bv_native
        ctx.batch_shape = batch_shape
        ctx.dtype = av.dtype
        cv_native = _manifold.se3_compose(av_native, bv_native)
        cv = _unflatten(torch, cv_native, batch_shape, av.dtype)
        cc = torch.empty_like(ac)
        ctx.mark_non_differentiable(cv)
        return cv, cc

    @staticmethod
    def backward(ctx, grad_cv, grad_cc):
        torch = _require_torch()
        grad_cc_native, _ = _flatten(grad_cc)
        da_native, db_native = _manifold.se3_compose_vjp(ctx.bv_native, grad_cc_native)
        da = _unflatten(torch, da_native, ctx.batch_shape, ctx.dtype)
        db = _unflatten(torch, db_native, ctx.batch_shape, ctx.dtype)
        return None, da, None, db


class _InverseImpl:
    @staticmethod
    def forward(ctx, value, carrier):
        torch = _require_torch()
        _check_tensor(torch, value, "value", 7)
        value_native, batch_shape = _flatten(value)
        ctx.value_native = value_native
        ctx.batch_shape = batch_shape
        ctx.dtype = value.dtype
        out_native = _manifold.se3_inverse(value_native)
        out_value = _unflatten(torch, out_native, batch_shape, value.dtype)
        out_carrier = torch.empty_like(carrier)
        ctx.mark_non_differentiable(out_value)
        return out_value, out_carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_tau_native = _manifold.se3_inverse_vjp(ctx.value_native, grad_carrier_native)
        return None, _unflatten(torch, grad_tau_native, ctx.batch_shape, ctx.dtype)


class _ActImpl:
    """act_ad(value, carrier, point) -> point: the output is already an ordinary point, so it
    needs no carrier of its own."""

    @staticmethod
    def forward(ctx, value, carrier, point):
        torch = _require_torch()
        _check_tensor(torch, value, "pose.value", 7)
        _check_tensor(torch, point, "point", 3)
        value_native, batch_shape = _flatten(value)
        point_native, _ = _flatten(point)
        ctx.value_native = value_native
        ctx.point_native = point_native
        ctx.batch_shape = batch_shape
        ctx.dtype = value.dtype
        out_native = _manifold.se3_act(value_native, point_native)
        return _unflatten(torch, out_native, batch_shape, value.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        torch = _require_torch()
        grad_out_native, _ = _flatten(grad_out)
        tau_bar_native, point_bar_native = _manifold.se3_act_vjp(
            ctx.value_native, ctx.point_native, grad_out_native)
        tau_bar = _unflatten(torch, tau_bar_native, ctx.batch_shape, ctx.dtype)
        point_bar = _unflatten(torch, point_bar_native, ctx.batch_shape, ctx.dtype)
        return None, tau_bar, point_bar


class _Log6Impl:
    """log6_ad(pv, pc, qv, qc) -> r: the residual is already an ordinary R^6 vector, so it needs
    no carrier of its own."""

    @staticmethod
    def forward(ctx, pv, pc, qv, qc):
        torch = _require_torch()
        _check_tensor(torch, pv, "p.value", 7)
        _check_tensor(torch, qv, "q.value", 7)
        pv_native, batch_shape = _flatten(pv)
        qv_native, _ = _flatten(qv)
        ctx.pv_native = pv_native
        ctx.qv_native = qv_native
        ctx.batch_shape = batch_shape
        ctx.dtype = pv.dtype
        r_native = _manifold.se3_log6(pv_native, qv_native)
        return _unflatten(torch, r_native, batch_shape, pv.dtype)

    @staticmethod
    def backward(ctx, grad_r):
        torch = _require_torch()
        grad_r_native, _ = _flatten(grad_r)
        dp_native, dq_native = _manifold.se3_log6_vjp(ctx.pv_native, ctx.qv_native, grad_r_native)
        dp = _unflatten(torch, dp_native, ctx.batch_shape, ctx.dtype)
        dq = _unflatten(torch, dq_native, ctx.batch_shape, ctx.dtype)
        return None, dp, None, dq


_FUNCTION_CACHE: dict[str, Any] = {}


def _get_function(torch, impl):
    name = impl.__name__
    cached = _FUNCTION_CACHE.get(name)
    if cached is not None:
        return cached
    cls = type(name.lstrip("_"), (torch.autograd.Function,), {
        "forward": staticmethod(impl.forward),
        "backward": staticmethod(impl.backward),
    })
    _FUNCTION_CACHE[name] = cls
    return cls


@dataclass(frozen=True, slots=True)
class SE3:
    """A differentiable SE(3) pose: a `(..., 7)` quaternion-translation value plus a `(..., 6)`
    autograd carrier. See the module docstring; application code should use `.compose`/`@`,
    `.inverse()` and `.act()` rather than touching `value`/`carrier` directly."""

    value: Any
    carrier: Any

    @staticmethod
    def exp(xi) -> "SE3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _ExpImpl).apply(xi)
        return SE3(value, carrier)

    @staticmethod
    def from_gram_schmidt(z) -> "SE3":
        """The 6D-rotation-plus-translation decoder: `z` is `(..., 9)`, the concatenated raw
        coordinates `(a, b, t)` a single `nn.Linear(in, 9)` head would emit. Degenerate when `a`
        is near zero, or `a` and `b` are nearly collinear (see `SE3::from_gram_schmidt`)."""
        torch = _require_torch()
        value, carrier = _get_function(torch, _GramSchmidtImpl).apply(z)
        return SE3(value, carrier)

    @staticmethod
    def from_value(value) -> "SE3":
        """A constant pose: no gradient flows through it (its carrier is an all-zero, non-leaf
        tensor, not connected to anything upstream)."""
        torch = _require_torch()
        _check_tensor(torch, value, "value", 7)
        return SE3(value, torch.zeros(*value.shape[:-1], 6, dtype=value.dtype))

    def compose(self, other: "SE3") -> "SE3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _ComposeImpl).apply(
            self.value, self.carrier, other.value, other.carrier)
        return SE3(value, carrier)

    __matmul__ = compose

    def inverse(self) -> "SE3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _InverseImpl).apply(self.value, self.carrier)
        return SE3(value, carrier)

    def act(self, point):
        torch = _require_torch()
        return _get_function(torch, _ActImpl).apply(self.value, self.carrier, point)


def log6(p: SE3, other: "SE3 | None" = None):
    """The SE(3) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (log6(p) == log6(p, identity)), the six-dimensional residual between two poses."""
    torch = _require_torch()
    if other is None:
        identity_value = torch.zeros_like(p.value)
        identity_value[..., 0] = 1.0
        other = SE3.from_value(identity_value)
    return _get_function(torch, _Log6Impl).apply(p.value, p.carrier, other.value, other.carrier)
