from __future__ import annotations

import atexit
import contextlib
import contextvars
import ctypes
import functools
import inspect
import itertools
import math
import sys
import threading
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import ConstraintSolver, ReferenceFrame, has_runtime_validation
from .. import batch as _batch
from .. import cuda as _cuda
from .. import manifold as _manifold

if TYPE_CHECKING:
    import torch as _torch_module
from . import _caches
from ._caches import (
    _LAYOUT_CACHE,
    _PENDING_OUT,
    _check_configuration_block,
    _check_manifold_value,
    _check_same_batch,
    _check_state,
    _compiling,
    _flatten,
    _forward_ad,
    _from_host,
    _get_function,
    _host,
    _host_array,
    _native,
    _require_torch,
    _resolve_tangent_group,
    _stream,
    _unflatten,
    tangent_group,
)

# ---- SE3, SO3, SE2 -------------------------------------------------------------------------------
# group -> (value, tangent and point dimensions, the logarithm's native name); the 6D/9D decoders'
# raw dimensions.
_MANIFOLD_DIMS = {"se3": (7, 6, 3, "log6"), "so3": (4, 3, 3, "log3"), "se2": (3, 3, 2, "log")}


_GRAM_SCHMIDT_DIMS = {"se3": 9, "so3": 6, "se2": 4}


def _manifold_native(name: str, arguments: int, outputs: tuple) -> None:
    """The native `name` of `articulus.manifold` and its `_cuda` binding, for `arguments`
    `(..., dims)` tensors of one batch shape; `outputs` are the results' last dimensions."""
    cpu, cuda, single = getattr(_manifold, name), f"{name}_cuda", len(outputs) == 1

    def run(*tensors):
        first = tensors[0]
        if first.is_cuda:
            batch_shape = tuple(first.shape[:-1])
            results = getattr(_cuda, cuda)(
                *[tensor.contiguous().reshape(-1, tensor.shape[-1]) for tensor in tensors],
                stream=_stream(first))
            if single:
                return results.reshape(*batch_shape, results.shape[-1])
            return tuple(result.reshape(*batch_shape, result.shape[-1]) for result in results)
        if first.dim() == 2:   # the common (batch, dims) case: no reshapes
            results = cpu(*[_host(tensor) for tensor in tensors])
            if single:
                return _from_host(results, first)
            return tuple(_from_host(result, first) for result in results)
        torch = _require_torch()
        batch_shape = tuple(first.shape[:-1])
        results = cpu(*[_flatten(tensor)[0] for tensor in tensors])
        if single:
            return _unflatten(torch, results, batch_shape, first.dtype)
        return tuple(_unflatten(torch, result, batch_shape, first.dtype) for result in results)

    def shape(*tensors):
        first = tensors[0]
        results = tuple(first.new_empty(*first.shape[:-1], dims) for dims in outputs)
        return results[0] if len(outputs) == 1 else results

    parameters = ", ".join(f"Tensor x{index}" for index in range(arguments))
    returns = "Tensor" if len(outputs) == 1 else "(" + ", ".join(["Tensor"] * len(outputs)) + ")"
    _native(f"{name}({parameters}) -> {returns}", shape)(run)


for _group, (_V, _D, _P, _log) in _MANIFOLD_DIMS.items():
    _Z = _GRAM_SCHMIDT_DIMS[_group]
    for _operation, _arguments, _primal, _vjp, _jvp in (
            ("exp", 1, (_V,), (_D,), (_D,)),
            ("gram_schmidt", 1, (_V,), (_Z,), (_D,)),
            ("compose", 2, (_V,), (_D, _D), (_D,)),
            ("inverse", 1, (_V,), (_D,), (_D,)),
            ("act", 2, (_P,), (_D, _P), (_P,)),
            (_log, 2, (_D,), (_D, _D), (_D,))):
        _name = f"{_group}_{_operation}"
        _manifold_native(_name, _arguments, _primal)
        # The VJPs take the primal's inputs (compose: only b) and the cotangent; the JVPs take
        # them and a tangent per input.
        _manifold_native(f"{_name}_vjp", 2 if _operation in ("compose",) else _arguments + 1, _vjp)
        _manifold_native(f"{_name}_jvp", 3 if _operation == "compose" else 2 * _arguments, _jvp)


del _group, _V, _D, _P, _log, _Z, _operation, _arguments, _primal, _vjp, _jvp, _name


def _make_manifold_impl(group: str, operation: str):
    """The autograd Function of one manifold operation, on either device: `exp`/`gram_schmidt`
    (decoders: z -> (value, carrier)), `compose` (av, ac, bv, bc) -> (value, carrier), `inverse`
    (value, carrier) -> (value, carrier), `act` (value, carrier, point) -> point, `log`
    (pv, pc, qv, qc) -> r, and `integrate` (av, ac, xi) -> (value, carrier), `p @ exp(xi)` in one
    node. Carriers' contents are never read: the outputs' carriers are uninitialized, and only
    the gradient that reaches them matters (see the module docstring). The inputs the derivatives
    need are saved (`save`), so an in-place change to one before the backward is an error."""
    V, D, P, log_name = _MANIFOLD_DIMS[group]
    name = f"{group}_{log_name if operation == 'log' else operation}"

    def save(ctx, *tensors):
        ctx.save_for_backward(*tensors)
        ctx.save_for_forward(*tensors)

    def zeros_or(tangent, like, dims):
        return like.new_zeros(*like.shape[:-1], dims) if tangent is None else tangent

    if operation in ("exp", "gram_schmidt"):
        dims, argument = (D, "xi") if operation == "exp" else (_GRAM_SCHMIDT_DIMS[group], "z")

        def forward(ctx, z):
            torch = _require_torch()
            _check_manifold_value(torch, z, argument, dims)
            save(ctx, z)
            value = _caches._call(name, z)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(z) if dims == D else z.new_zeros(*z.shape[:-1], D)

        def backward(ctx, _grad_value, grad_carrier):
            return _caches._call(f"{name}_vjp", ctx.saved_tensors[0], grad_carrier)

        def jvp(ctx, dz):
            if dz is None:
                return None, None
            return None, _caches._call(f"{name}_jvp", ctx.saved_tensors[0], dz)
    elif operation == "compose":
        def forward(ctx, av, ac, bv, bc):
            torch = _require_torch()
            _check_manifold_value(torch, av, "a.value", V)
            _check_manifold_value(torch, bv, "b.value", V)
            _check_same_batch(av, bv, "a and b")
            save(ctx, bv)
            value = _caches._call(name, av, bv)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(ac)

        def backward(ctx, _grad_value, grad_carrier):
            da, db = _caches._call(f"{name}_vjp", ctx.saved_tensors[0], grad_carrier)
            return None, da, None, db

        def jvp(ctx, _av, dac, _bv, dbc):
            bv, = ctx.saved_tensors
            return None, _caches._call(f"{name}_jvp", bv, zeros_or(dac, bv, D), zeros_or(dbc, bv, D))
    elif operation == "inverse":
        def forward(ctx, value_in, carrier):
            torch = _require_torch()
            _check_manifold_value(torch, value_in, "value", V)
            save(ctx, value_in)
            value = _caches._call(name, value_in)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(carrier)

        def backward(ctx, _grad_value, grad_carrier):
            return None, _caches._call(f"{name}_vjp", ctx.saved_tensors[0], grad_carrier)

        def jvp(ctx, _value, dc):
            value_in, = ctx.saved_tensors
            return None, _caches._call(f"{name}_jvp", value_in, zeros_or(dc, value_in, D))
    elif operation == "act":
        def forward(ctx, value_in, carrier, point):
            torch = _require_torch()
            _check_manifold_value(torch, value_in, "pose.value", V)
            _check_manifold_value(torch, point, "point", P)
            _check_same_batch(value_in, point, "pose and point")
            save(ctx, value_in, point)
            return _caches._call(name, value_in, point)

        def backward(ctx, grad_out):
            tau_bar, point_bar = _caches._call(f"{name}_vjp", *ctx.saved_tensors, grad_out)
            return None, tau_bar, point_bar

        def jvp(ctx, _value, dc, dp):
            value_in, point = ctx.saved_tensors
            return _caches._call(f"{name}_jvp", value_in, point, zeros_or(dc, value_in, D),
                         zeros_or(dp, value_in, P))
    elif operation == "log":
        def forward(ctx, pv, pc, qv, qc):
            torch = _require_torch()
            _check_manifold_value(torch, pv, "p.value", V)
            _check_manifold_value(torch, qv, "q.value", V)
            _check_same_batch(pv, qv, "p and q")
            save(ctx, pv, qv)
            return _caches._call(name, pv, qv)

        def backward(ctx, grad_r):
            dp, dq = _caches._call(f"{name}_vjp", *ctx.saved_tensors, grad_r)
            return None, dp, None, dq

        def jvp(ctx, _pv, dpc, _qv, dqc):
            pv, qv = ctx.saved_tensors
            return _caches._call(f"{name}_jvp", pv, qv, zeros_or(dpc, pv, D), zeros_or(dqc, pv, D))
    else:
        exp, compose = f"{group}_exp", f"{group}_compose"

        def forward(ctx, av, ac, xi):
            torch = _require_torch()
            _check_manifold_value(torch, av, "p.value", V)
            _check_manifold_value(torch, xi, "xi", D)
            if tuple(av.shape[:-1]) != tuple(xi.shape[:-1]):
                raise ValueError(f"p and xi must have the same batch shape; got "
                                 f"{tuple(av.shape[:-1])} and {tuple(xi.shape[:-1])}")
            _check_same_batch(av, xi, "p and xi")
            step = _caches._call(exp, xi)
            save(ctx, xi, step)
            value = _caches._call(compose, av, step)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(ac)

        def backward(ctx, _grad_value, grad_carrier):
            xi, step = ctx.saved_tensors
            da, db = _caches._call(f"{compose}_vjp", step, grad_carrier)
            return None, da, _caches._call(f"{exp}_vjp", xi, db)

        def jvp(ctx, _av, dac, dxi):
            xi, step = ctx.saved_tensors
            db = zeros_or(None, xi, D) if dxi is None else _caches._call(f"{exp}_jvp", xi, dxi)
            return None, _caches._call(f"{compose}_jvp", step, zeros_or(dac, xi, D), db)

    class Impl:
        pass

    Impl.forward, Impl.backward, Impl.jvp = staticmethod(forward), staticmethod(backward), staticmethod(jvp)
    Impl.__name__ = f"_{group}_{operation}_Impl"
    return Impl


_MANIFOLD_IMPLS = {(group, operation): _make_manifold_impl(group, operation)
                   for group in _MANIFOLD_DIMS
                   for operation in ("exp", "gram_schmidt", "compose", "inverse", "act", "log",
                                     "integrate")}


_MANIFOLD_GROUP_IDS = {"se3": 0, "so3": 1, "se2": 2}


_MANIFOLD_OP_IDS = {
    "exp": 0, "gram_schmidt": 1, "compose": 2, "inverse": 3, "act": 4, "log": 5, "integrate": 6,
}


def _manifold_jvp_group(group: str, operation: str, count: int, *args: Any) -> Any:
    torch = _require_torch()
    if count < 1:
        raise ValueError(f"tangent_group must be >= 1; got {count}")
    if _forward_ad._current_level < 0:
        raise RuntimeError(
            f"tangent_group > 1 is forward mode only: call {group}.{operation} inside "
            "`with torch.autograd.forward_ad.dual_level():`")
    for tensor in args:
        if tensor.requires_grad:
            raise RuntimeError(
                "tangent_group > 1 is forward mode only and does not support requires_grad=True")
    V, D, P, _ = _MANIFOLD_DIMS[group]
    ref = args[0]
    batch_shape = tuple(ref.shape[:-1])
    total = 1
    for dim in batch_shape:
        total *= dim
    if total % count != 0:
        raise ValueError(
            f"tangent_group={count} needs a batch that is a multiple of it; got {total}")

    def flat(tensor, cols):
        return tensor.reshape(total, cols)

    def lead(tensor, cols):
        return flat(tensor, cols)[::count].contiguous()

    def unpack_flat(tensor, cols):
        primal, tangent = _forward_ad.unpack_dual(tensor)
        return flat(primal, cols), (None if tangent is None else flat(tangent, cols).contiguous())

    in1 = None
    d1 = None
    if operation in ("exp", "gram_schmidt"):
        dims = D if operation == "exp" else _GRAM_SCHMIDT_DIMS[group]
        _check_manifold_value(torch, args[0], "xi" if operation == "exp" else "z", dims)
        p0, d0 = unpack_flat(args[0], dims)
        in0 = p0[::count].contiguous()
    elif operation == "compose":
        av, ac, bv, bc = args
        _check_manifold_value(torch, av, "a.value", V)
        _check_manifold_value(torch, bv, "b.value", V)
        _check_same_batch(av, bv, "a and b")
        in0 = lead(_forward_ad.unpack_dual(av).primal, V)
        in1 = lead(_forward_ad.unpack_dual(bv).primal, V)
        _, d0 = unpack_flat(ac, D)
        _, d1 = unpack_flat(bc, D)
    elif operation == "inverse":
        pv, pc = args
        _check_manifold_value(torch, pv, "value", V)
        in0 = lead(_forward_ad.unpack_dual(pv).primal, V)
        _, d0 = unpack_flat(pc, D)
    elif operation == "act":
        pv, pc, pt = args
        _check_manifold_value(torch, pv, "pose.value", V)
        _check_manifold_value(torch, pt, "point", P)
        _check_same_batch(pv, pt, "pose and point")
        in0 = lead(_forward_ad.unpack_dual(pv).primal, V)
        _, d0 = unpack_flat(pc, D)
        p1, d1 = unpack_flat(pt, P)
        in1 = p1[::count].contiguous()
    elif operation == "log":
        pv, pc, qv, qc = args
        _check_manifold_value(torch, pv, "p.value", V)
        _check_manifold_value(torch, qv, "q.value", V)
        _check_same_batch(pv, qv, "p and q")
        in0 = lead(_forward_ad.unpack_dual(pv).primal, V)
        in1 = lead(_forward_ad.unpack_dual(qv).primal, V)
        _, d0 = unpack_flat(pc, D)
        _, d1 = unpack_flat(qc, D)
    else:  # integrate
        av, ac, xi = args
        _check_manifold_value(torch, av, "p.value", V)
        _check_manifold_value(torch, xi, "xi", D)
        if tuple(av.shape[:-1]) != tuple(xi.shape[:-1]):
            raise ValueError(f"p and xi must have the same batch shape; got "
                             f"{tuple(av.shape[:-1])} and {tuple(xi.shape[:-1])}")
        _check_same_batch(av, xi, "p and xi")
        in0 = lead(_forward_ad.unpack_dual(av).primal, V)
        _, d0 = unpack_flat(ac, D)
        p1, d1 = unpack_flat(xi, D)
        in1 = p1[::count].contiguous()

    if d0 is None and d1 is None:
        lead_args = tuple(
            _forward_ad.unpack_dual(t).primal.reshape(total, t.shape[-1])[::count].contiguous()
            for t in args)
        res = _manifold_apply(group, operation, *lead_args, tangent_group=1)
        if isinstance(res, tuple):
            val, car = res
            return (val.repeat_interleave(count, dim=0).reshape(*batch_shape, -1),
                    car.repeat_interleave(count, dim=0).reshape(*batch_shape, -1))
        return res.repeat_interleave(count, dim=0).reshape(*batch_shape, -1)

    gid = _MANIFOLD_GROUP_IDS[group]
    oid = _MANIFOLD_OP_IDS[operation]
    if not in0.is_cuda:
        primal_np, tangent_np = _manifold._jvp_group(
            gid, oid, _host_array(in0),
            None if in1 is None else _host_array(in1),
            None if d0 is None else _host_array(d0),
            None if d1 is None else _host_array(d1),
            count)
        primal = _from_host(primal_np, in0)
        tangent = _from_host(tangent_np, in0)
    else:
        primal, tangent = _cuda._manifold_jvp_group_cuda(
            gid, oid, in0, in1, d0, d1, count, stream=_stream(in0))

    primal_full = primal.repeat_interleave(count, dim=0).reshape(*batch_shape, -1)
    tangent_full = tangent.reshape(*batch_shape, -1)
    if operation in ("act", "log"):
        return _forward_ad.make_dual(primal_full, tangent_full)
    carrier_primal = torch.empty(*batch_shape, D, dtype=primal_full.dtype,
                                 device=primal_full.device)
    return primal_full, _forward_ad.make_dual(carrier_primal, tangent_full)


def _manifold_apply(group: str, operation: str, *args: Any,
                    tangent_group: "int | None" = None) -> Any:
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _manifold_jvp_group(group, operation, tangent_group, *args)
    return _get_function(_require_torch(), _MANIFOLD_IMPLS[group, operation]).apply(*args)


@dataclass(frozen=True, slots=True)
class SE3:
    """A differentiable SE(3) pose: a `(..., 7)` quaternion-translation value plus a `(..., 6)`
    autograd carrier. See the module docstring; application code should use `.compose`/`@`,
    `.inverse()` and `.act()` rather than touching `value`/`carrier` directly."""

    value: Any
    carrier: Any

    @property
    def device(self):
        """The device of the pose's tensors."""
        return self.value.device

    def to(self, *args, **kwargs) -> "SE3":
        """The pose moved or cast with `Tensor.to(*args, **kwargs)` (a device, a dtype, or both):
        the way to move a pose between the CPU and CUDA, which no op does by itself. The
        gradient flows back to the original pose."""
        return SE3(self.value.to(*args, **kwargs), self.carrier.to(*args, **kwargs))

    @staticmethod
    def exp(xi, *, tangent_group: "int | None" = None) -> "SE3":
        value, carrier = _manifold_apply("se3", "exp", xi, tangent_group=tangent_group)
        return SE3(value, carrier)

    @staticmethod
    def from_gram_schmidt(z, *, tangent_group: "int | None" = None) -> "SE3":
        """The 6D-rotation-plus-translation decoder: `z` is `(..., 9)`, the concatenated raw
        coordinates `(a, b, t)` a single `nn.Linear(in, 9)` head would emit. Ill-conditioned when
        `a` is near zero, or `a` and `b` are nearly collinear; NaN (the pose and its gradients)
        where the rotation is undefined: `a` zero, or `b` parallel to it (see
        `SE3::from_gram_schmidt`)."""
        value, carrier = _manifold_apply("se3", "gram_schmidt", z, tangent_group=tangent_group)
        return SE3(value, carrier)

    @staticmethod
    def from_value(value) -> "SE3":
        """A constant pose: no gradient flows through it (its carrier is an all-zero, non-leaf
        tensor, not connected to anything upstream)."""
        torch = _require_torch()
        _check_manifold_value(torch, value, "value", 7)
        return SE3(value, torch.zeros(*value.shape[:-1], 6, dtype=value.dtype, device=value.device))

    def compose(self, other: "SE3", *, tangent_group: "int | None" = None) -> "SE3":
        value, carrier = _manifold_apply("se3", "compose", self.value, self.carrier,
                                         other.value, other.carrier, tangent_group=tangent_group)
        return SE3(value, carrier)

    __matmul__ = compose

    def integrate(self, xi, *, tangent_group: "int | None" = None) -> "SE3":
        """`self @ SE3.exp(xi)`, as one autograd node instead of two (the same values and
        gradients; `xi` has the batch shape of `self`)."""
        value, carrier = _manifold_apply("se3", "integrate", self.value, self.carrier, xi,
                                         tangent_group=tangent_group)
        return SE3(value, carrier)

    def inverse(self, *, tangent_group: "int | None" = None) -> "SE3":
        value, carrier = _manifold_apply("se3", "inverse", self.value, self.carrier,
                                         tangent_group=tangent_group)
        return SE3(value, carrier)

    def act(self, point, *, tangent_group: "int | None" = None):
        return _manifold_apply("se3", "act", self.value, self.carrier, point,
                               tangent_group=tangent_group)


def log6(p: SE3, other: "SE3 | None" = None, *, tangent_group: "int | None" = None):
    """The SE(3) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (log6(p) == log6(p, identity)), the six-dimensional residual between two poses."""
    torch = _require_torch()
    if other is None:
        # The identity quaternion first. Built from p.value, not written into it with a scalar: a
        # traced scalar write becomes a CPU tensor constant, which keeps a compiled CUDA graph
        # from being captured as a CUDA graph.
        identity_value = torch.cat(
            [torch.ones_like(p.value[..., :1]), torch.zeros_like(p.value[..., 1:])], dim=-1)
        other = SE3.from_value(identity_value)
    return _manifold_apply("se3", "log", p.value, p.carrier, other.value, other.carrier,
                           tangent_group=tangent_group)


@dataclass(frozen=True, slots=True)
class SO3:
    """A differentiable SO(3) rotation: a `(..., 4)` quaternion value plus a `(..., 3)` autograd
    carrier -- the same carrier mechanism as `SE3`, with no translation. `.exp(xi)` is the
    exponential-coordinate decoder; `.compose`/`@`, `.inverse()` and `.act()` operate on `SO3`s;
    `log3()` is the SO(3) logarithm (3 numbers -- "log3"/"log6" is Pinocchio's own convention for
    SO(3) vs. SE(3), and the only place it applies here, since SO(3) is the rotation-only case)."""

    value: Any
    carrier: Any

    @property
    def device(self):
        """The device of the pose's tensors."""
        return self.value.device

    def to(self, *args, **kwargs) -> "SO3":
        """The pose moved or cast with `Tensor.to(*args, **kwargs)` (a device, a dtype, or both):
        the way to move a pose between the CPU and CUDA, which no op does by itself. The
        gradient flows back to the original pose."""
        return SO3(self.value.to(*args, **kwargs), self.carrier.to(*args, **kwargs))

    @staticmethod
    def exp(xi, *, tangent_group: "int | None" = None) -> "SO3":
        value, carrier = _manifold_apply("so3", "exp", xi, tangent_group=tangent_group)
        return SO3(value, carrier)

    @staticmethod
    def from_gram_schmidt(z, *, tangent_group: "int | None" = None) -> "SO3":
        """The 6D-rotation decoder: `z` is `(..., 6)`, the concatenated raw coordinates `(a, b)`
        a single `nn.Linear(in, 6)` head would emit. Ill-conditioned when `a` is near zero, or
        `a` and `b` are nearly collinear; NaN where the rotation is undefined: `a` zero, or `b`
        parallel to it (see `SO3::from_gram_schmidt`)."""
        value, carrier = _manifold_apply("so3", "gram_schmidt", z, tangent_group=tangent_group)
        return SO3(value, carrier)

    @staticmethod
    def from_value(value) -> "SO3":
        """A constant rotation: no gradient flows through it."""
        torch = _require_torch()
        _check_manifold_value(torch, value, "value", 4)
        return SO3(value, torch.zeros(*value.shape[:-1], 3, dtype=value.dtype, device=value.device))

    def compose(self, other: "SO3", *, tangent_group: "int | None" = None) -> "SO3":
        value, carrier = _manifold_apply("so3", "compose", self.value, self.carrier,
                                         other.value, other.carrier, tangent_group=tangent_group)
        return SO3(value, carrier)

    __matmul__ = compose

    def integrate(self, xi, *, tangent_group: "int | None" = None) -> "SO3":
        """`self @ SO3.exp(xi)`, as one autograd node instead of two (the same values and
        gradients; `xi` has the batch shape of `self`)."""
        value, carrier = _manifold_apply("so3", "integrate", self.value, self.carrier, xi,
                                         tangent_group=tangent_group)
        return SO3(value, carrier)

    def inverse(self, *, tangent_group: "int | None" = None) -> "SO3":
        value, carrier = _manifold_apply("so3", "inverse", self.value, self.carrier,
                                         tangent_group=tangent_group)
        return SO3(value, carrier)

    def act(self, point, *, tangent_group: "int | None" = None):
        return _manifold_apply("so3", "act", self.value, self.carrier, point,
                               tangent_group=tangent_group)


def log3(p: SO3, other: "SO3 | None" = None, *, tangent_group: "int | None" = None):
    """The SO(3) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (log3(p) == log3(p, identity)), the three-dimensional residual between two rotations."""
    torch = _require_torch()
    if other is None:
        # The identity quaternion first. Built from p.value, not written into it with a scalar: a
        # traced scalar write becomes a CPU tensor constant, which keeps a compiled CUDA graph
        # from being captured as a CUDA graph.
        identity_value = torch.cat(
            [torch.ones_like(p.value[..., :1]), torch.zeros_like(p.value[..., 1:])], dim=-1)
        other = SO3.from_value(identity_value)
    return _manifold_apply("so3", "log", p.value, p.carrier, other.value, other.carrier,
                           tangent_group=tangent_group)


@dataclass(frozen=True, slots=True)
class SE2:
    """A differentiable SE(2) (planar) pose: a `(..., 3)` `(angle, translation[2])` value plus a
    `(..., 3)` angular-first `(angular, linear[2])` autograd carrier -- the same carrier mechanism
    as `SE3`, in the plane. `.exp(xi)` is the exponential-coordinate decoder; `.compose`/`@`,
    `.inverse()` and `.act()` operate on `SE2`s; `se2_log()` is the SE(2) logarithm."""

    value: Any
    carrier: Any

    @property
    def device(self):
        """The device of the pose's tensors."""
        return self.value.device

    def to(self, *args, **kwargs) -> "SE2":
        """The pose moved or cast with `Tensor.to(*args, **kwargs)` (a device, a dtype, or both):
        the way to move a pose between the CPU and CUDA, which no op does by itself. The
        gradient flows back to the original pose."""
        return SE2(self.value.to(*args, **kwargs), self.carrier.to(*args, **kwargs))

    @staticmethod
    def exp(xi, *, tangent_group: "int | None" = None) -> "SE2":
        value, carrier = _manifold_apply("se2", "exp", xi, tangent_group=tangent_group)
        return SE2(value, carrier)

    @staticmethod
    def from_gram_schmidt(z, *, tangent_group: "int | None" = None) -> "SE2":
        """The direction-plus-translation decoder: `z` is `(..., 4)`, the concatenated raw
        coordinates `(a, t)` a single `nn.Linear(in, 4)` head would emit. Ill-conditioned only when
        `a` is near zero; NaN for `a` zero (see `SE2::from_gram_schmidt`)."""
        value, carrier = _manifold_apply("se2", "gram_schmidt", z, tangent_group=tangent_group)
        return SE2(value, carrier)

    @staticmethod
    def from_value(value) -> "SE2":
        """A constant pose: no gradient flows through it."""
        torch = _require_torch()
        _check_manifold_value(torch, value, "value", 3)
        return SE2(value, torch.zeros_like(value))

    def compose(self, other: "SE2", *, tangent_group: "int | None" = None) -> "SE2":
        value, carrier = _manifold_apply("se2", "compose", self.value, self.carrier,
                                         other.value, other.carrier, tangent_group=tangent_group)
        return SE2(value, carrier)

    __matmul__ = compose

    def integrate(self, xi, *, tangent_group: "int | None" = None) -> "SE2":
        """`self @ SE2.exp(xi)`, as one autograd node instead of two (the same values and
        gradients; `xi` has the batch shape of `self`)."""
        value, carrier = _manifold_apply("se2", "integrate", self.value, self.carrier, xi,
                                         tangent_group=tangent_group)
        return SE2(value, carrier)

    def inverse(self, *, tangent_group: "int | None" = None) -> "SE2":
        value, carrier = _manifold_apply("se2", "inverse", self.value, self.carrier,
                                         tangent_group=tangent_group)
        return SE2(value, carrier)

    def act(self, point, *, tangent_group: "int | None" = None):
        return _manifold_apply("se2", "act", self.value, self.carrier, point,
                               tangent_group=tangent_group)


def se2_log(p: SE2, other: "SE2 | None" = None, *, tangent_group: "int | None" = None):
    """The SE(2) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (se2_log(p) == se2_log(p, identity)), the three-dimensional residual between two poses."""
    torch = _require_torch()
    if other is None:
        other = SE2.from_value(torch.zeros_like(p.value))
    return _manifold_apply("se2", "log", p.value, p.carrier, other.value, other.carrier,
                           tangent_group=tangent_group)


# Joint kinds whose ambient (nq) and tangent (nv) coordinates coincide 1:1: a plain tensor is a
# correct carrier for them (SE3Joint/SO3Joint/SE2Joint are the only ones excluded -- they need
# the carrier-based SE3/SO3/SE2 wrapper, below).
_TRIVIAL_JOINT_KINDS = frozenset({
    "fixed", "revolute", "continuous", "prismatic", "translation3", "screw", "cylindrical", "so2",
})


# Each manifold joint kind's required wrapper type.
_MANIFOLD_JOINT_KINDS = {"se3": SE3, "so3": SO3, "se2": SE2}


@dataclass(frozen=True, slots=True)
class _Layout:
    """What the ops need from a model, read once per model (traced code reads it, not the model's
    nanobind properties, which `torch.compile` cannot trace): `bodies` is
    [(body, kind, q_offset, nq_i, v_offset, nv_i), ...], one entry per body that owns coordinates
    (skipping fixed and mimic bodies, whose q_index is -1), and `segments` the blocks of
    `Configuration.from_blocks`: [(wrapper or None, q_offset, nq, v_offset, nv), ...], each
    manifold joint on its own and each run of consecutive trivial joints merged."""

    bodies: tuple
    segments: tuple
    names: tuple
    requires_configuration: bool
    nq: int
    nv: int
    num_bodies: int
    num_frames: int


def _model_layout(model: Any) -> _Layout:
    cached = _LAYOUT_CACHE.get(id(model))
    if cached is not None and cached[0] is model and cached[2] == model._topology:
        return cached[1]
    kinds = list(model.joint_kinds)
    q_index = [int(index) for index in model.q_index]
    v_index = [int(index) for index in model.v_index]
    owning = [body for body in range(len(kinds)) if q_index[body] >= 0]
    bodies = []
    for position, body in enumerate(owning):
        has_next = position + 1 < len(owning)
        next_q = q_index[owning[position + 1]] if has_next else model.nq
        next_v = v_index[owning[position + 1]] if has_next else model.nv
        bodies.append((body, kinds[body], q_index[body], next_q - q_index[body], v_index[body],
            next_v - v_index[body]))
    segments = []
    for _body, kind, q_offset, nq_i, v_offset, nv_i in bodies:
        wrapper = _MANIFOLD_JOINT_KINDS.get(kind)
        if wrapper is None and segments and segments[-1][0] is None:
            _, first_q, nq, first_v, nv = segments[-1]
            segments[-1] = (None, first_q, nq + nq_i, first_v, nv + nv_i)
        else:
            segments.append((wrapper, q_offset, nq_i, v_offset, nv_i))
    layout = _Layout(tuple(bodies), tuple(segments), tuple(model.body_names),
                     any(kind in _MANIFOLD_JOINT_KINDS for kind in kinds), int(model.nq),
                     int(model.nv), int(model.num_bodies), int(model.num_frames))
    _LAYOUT_CACHE[id(model)] = (model, layout, model._topology)
    return layout


class Configuration:
    """A model's configuration `q`, assembled from per-body blocks without the caller doing any
    ambient-vs-tangent bookkeeping: an `se3`/`so3`/`se2` joint's block is an `SE3`/`SO3`/`SE2`
    (so its carrier threads back into whatever produced it); every other joint kind takes a
    plain `(batch, nv_i)` tensor (ambient and tangent coincide 1:1 for all of them).

    ```python
    config = Configuration(model)
    config[1] = at.SE3.exp(xi)          # body 1 (e.g. "base"): an se3 (floating-base) joint
    config[2] = angle                   # body 2: a revolute joint, plain (batch, 1) tensor
    a = at.aba(model, config, v, tau)
    ```

    Bodies may be indexed by number or by name. Every joint-owning body must be assigned before
    `aba`/`rnea`/`mass_matvec`/`inverse_mass_matvec` read it (via `.assemble()`).

    `Configuration.from_blocks(model, base, joints)` builds the same `q` from whole blocks
    instead, a floating base's `SE3` and one `(batch, nq - 7)` tensor of every other joint, which
    is cheaper (one concatenation of two tensors, one node in the backward pass); see
    `from_blocks`. `step` and `constrained_step` return their configurations assembled, and
    `.blocks()` gives the blocks back.
    """

    __slots__ = ("model", "_layout", "_values", "_parts", "_checked", "_device_id")

    def __init__(self, model: Any):
        self.model = model
        self._layout = _model_layout(model)
        # Per-body blocks, or (values, carriers): the tensors whose concatenations are q's value
        # and carrier, one pair per block of from_blocks, or a single assembled pair.
        self._values: "dict[int, Any] | None" = {}
        self._parts: "tuple[tuple, tuple] | None" = None
        self._checked = False
        self._device_id: "int | None" = None   # Tensor.get_device() of every block, once known

    @classmethod
    def from_blocks(cls, model: Any, *blocks: Any) -> "Configuration":
        """`q` from whole blocks, in coordinate order: each `se3`/`so3`/`se2` joint is an
        `SE3`/`SO3`/`SE2` of its own, and each run of consecutive other joints one plain tensor
        of their coordinates. For a floating-base robot with 1-dof joints that is
        `Configuration.from_blocks(model, base, joints)`, `base` an `SE3` and `joints` a
        `(batch, nq - 7)` tensor; for a model without manifold joints, one `(batch, nq)` tensor.
        Gradients reach the blocks exactly as through the per-body form."""
        config = cls(model)
        segments = config._layout.segments
        if len(blocks) != len(segments):
            raise ValueError(f"this model's configuration has {len(segments)} blocks "
                             f"({_describe_segments(segments)}); got {len(blocks)}")
        torch = _require_torch()
        values, carriers = [], []
        for index, ((wrapper, _q_offset, _nq, _v_offset, nv), block) in enumerate(
                zip(segments, blocks)):
            if wrapper is not None:
                if not isinstance(block, wrapper):
                    raise TypeError(f"block {index} is a {wrapper.__name__} joint; expected "
                                    f"{wrapper.__name__}, got {type(block).__name__}")
                values.append(block.value)
                carriers.append(block.carrier)
            else:
                _check_configuration_block(torch, block, f"block {index}", nv)
                values.append(block)
                carriers.append(block)
        config._values = None
        config._parts = (tuple(values), tuple(carriers))
        config._device_index()   # raises for blocks on several devices
        config._checked = True
        return config

    @classmethod
    def _assembled(cls, model: Any, value: Any, carrier: Any) -> "Configuration":
        """A Configuration of an already assembled (value, carrier), whose carrier holds every
        trivial joint's own coordinates (the native step writes them there)."""
        config = cls(model)
        config._values = None
        config._parts = ((value,), (carrier,))
        config._checked = True
        return config

    def _resolve(self, body: Any) -> int:
        return self.model.body_index(body) if isinstance(body, str) else int(body)

    @property
    def device(self):
        """The device of every block (one for all of them); None before any block is set."""
        index = self._device_index()
        if index is None:
            return None
        torch = _require_torch()
        return torch.device("cpu") if index < 0 else torch.device("cuda", index)

    def _device_index(self) -> "int | None":
        """`Tensor.get_device()` of every block (-1 on the CPU), checked to be one, and cached."""
        if self._device_id is not None:
            return self._device_id
        if self._parts is not None:
            tensors = self._parts[0] + self._parts[1]
        else:
            tensors = [tensor for block in self._values.values() for tensor in
                       ((block.value, block.carrier) if hasattr(block, "carrier") else (block,))]
        if not tensors:
            return None
        indices = {tensor.get_device() for tensor in tensors}
        if len(indices) > 1:
            raise ValueError(f"a Configuration's blocks must all be on one device; got blocks on "
                             f"{', '.join(sorted(map(_device_name, indices)))}: move them with "
                             ".to(device) first")
        self._device_id = indices.pop()
        return self._device_id

    def to(self, *args, **kwargs) -> "Configuration":
        """This configuration with every block moved or cast with `Tensor.to(*args, **kwargs)` (a
        device, a dtype, or both): the way to move one between the CPU and CUDA, which no op
        does by itself. Gradients flow back to the original blocks."""
        return Configuration.from_blocks(
            self.model, *(block.to(*args, **kwargs) for block in self.blocks()))

    def _per_body(self) -> dict:
        """The per-body blocks, sliced out of the assembled q for a Configuration built whole."""
        if self._values is None:
            value, carrier = self.assemble()
            values = {}
            for body, kind, q_offset, nq_i, v_offset, nv_i in self._layout.bodies:
                wrapper = _MANIFOLD_JOINT_KINDS.get(kind)
                part = carrier[..., v_offset:v_offset + nv_i]
                values[body] = part if wrapper is None else wrapper(
                    value[..., q_offset:q_offset + nq_i], part)
            self._values, self._parts = values, None
        return self._values

    def __setitem__(self, body: Any, value: Any) -> None:
        self._per_body()[self._resolve(body)] = value
        self._checked = False
        self._device_id = None

    def __getitem__(self, body: Any) -> Any:
        if self._values is not None:
            return self._values[self._resolve(body)]
        body = self._resolve(body)
        for owner, kind, q_offset, nq_i, v_offset, nv_i in self._layout.bodies:
            if owner == body:
                value, carrier = self.assemble()
                part = carrier[..., v_offset:v_offset + nv_i]
                wrapper = _MANIFOLD_JOINT_KINDS.get(kind)
                return part if wrapper is None else wrapper(value[..., q_offset:q_offset + nq_i],
                                                            part)
        raise KeyError(body)

    def blocks(self) -> tuple:
        """The blocks of `from_blocks`: for a floating-base robot, `(base, joints)`."""
        if self._parts is not None and len(self._parts[0]) == len(self._layout.segments):
            values, carriers = self._parts
            return tuple(carrier if wrapper is None else wrapper(value, carrier)
                         for (wrapper, *_), value, carrier in
                         zip(self._layout.segments, values, carriers))
        value, carrier = self.assemble()
        blocks = []
        for wrapper, q_offset, nq, v_offset, nv in self._layout.segments:
            part = carrier[..., v_offset:v_offset + nv]
            blocks.append(part if wrapper is None else
                          wrapper(value[..., q_offset:q_offset + nq], part))
        return tuple(blocks)

    def select(self, index: int) -> "Configuration":
        """Entry `index` of the first dimension of a configuration with two batch dimensions
        (`(steps, batch, ...)` blocks): `q_seq.select(-1)` is the last one."""
        value, carrier = self.assemble()
        return Configuration._assembled(self.model, value[index], carrier[index])

    def _check(self) -> None:
        torch = _require_torch()
        for body, kind, _q_offset, _nq_i, _v_offset, nv_i in self._layout.bodies:
            if body not in self._values:
                raise ValueError(
                    f"Configuration is missing a value for body {body} "
                    f"({self._layout.names[body]!r}, a {kind!r} joint)")
            block = self._values[body]
            wrapper = _MANIFOLD_JOINT_KINDS.get(kind)
            if wrapper is not None:
                if not isinstance(block, wrapper):
                    raise TypeError(
                        f"body {body} ({self._layout.names[body]!r}) is a {kind!r} joint; "
                        f"expected {wrapper.__name__}, got {type(block).__name__}")
            else:
                assert kind in _TRIVIAL_JOINT_KINDS
                _check_configuration_block(torch, block, f"body {body}", nv_i)
        self._device_index()   # raises for blocks on several devices
        self._checked = True

    def assemble(self) -> tuple[Any, Any]:
        """-> (value, carrier), each `(batch, nq)` / `(batch, nv)`, ready for aba/rnea/etc."""
        torch = _require_torch()
        if self._parts is not None:
            values, carriers = self._parts
            if len(values) == 1:
                return values[0], carriers[0]
            return torch.cat(values, dim=-1), torch.cat(carriers, dim=-1)
        if not self._checked:
            self._check()
        values, carriers = [], []
        for body, kind, *_ in self._layout.bodies:
            block = self._values[body]
            if kind in _MANIFOLD_JOINT_KINDS:
                values.append(block.value)
                carriers.append(block.carrier)
            else:
                values.append(block)
                carriers.append(block)
        return torch.cat(values, dim=-1), torch.cat(carriers, dim=-1)


def _describe_segments(segments) -> str:
    return ", ".join(f"an {wrapper.__name__}" if wrapper is not None else f"a (batch, {nq}) tensor"
                     for wrapper, _q_offset, nq, _v_offset, _nv in segments)


def _assemble_configuration(model: Any, q: "Configuration") -> tuple[Any, Any]:
    """`Configuration`'s own model-check + `.assemble()`: `(value, carrier)` on the blocks' device."""
    if q.model is not model:
        raise ValueError("q's Configuration was built for a different model")
    value, carrier = q.assemble()
    if value.ndim != 2:
        raise ValueError(f"Configuration's blocks must be (batch, dims); got batch shape "
            f"{tuple(value.shape[:-1])}")
    return value, carrier


def _resolve_q(model: Any, q: Any) -> tuple[Any, Any]:
    """(value, carrier) of `q`, a `Configuration` or a plain (batch, nv) tensor on either device,
    which is both."""
    if isinstance(q, Configuration):
        return _assemble_configuration(model, q)
    layout = _model_layout(model)
    if layout.requires_configuration:
        raise TypeError(
            "this model has an so3/se2/se3 joint; q must be an articulus.torch.Configuration, "
            "not a plain tensor (a plain tensor would silently give the wrong gradient for that "
            "joint)")
    _check_state(_require_torch(), q, "q", layout.nv, q)
    return q, q


def _device_name(index: int) -> str:
    return "cpu" if index < 0 else f"cuda:{index}"


def _no_device(_value: Any) -> None:
    return None


def _sequence_device(value: Any) -> "int | None":
    indices = {index for index in map(_device_id, value) if index is not None}
    if len(indices) > 1:
        raise ValueError("a sequence argument has tensors on "
                         f"{', '.join(sorted(map(_device_name, indices)))}")
    return next(iter(indices), None)


def _device_handler(kind: type):
    """How `_device_id` reads the device of an argument of type `kind`."""
    torch = _require_torch()
    if issubclass(kind, torch.Tensor):
        return kind.get_device
    if issubclass(kind, (SE3, SO3, SE2)):
        return lambda pose: pose.value.get_device()
    if issubclass(kind, Configuration):
        return Configuration._device_index
    if issubclass(kind, np.ndarray):
        return lambda _array: -1
    if issubclass(kind, (tuple, list)):
        return _sequence_device
    return _no_device


# type -> the function giving an argument's device (_device_handler), filled on first sight.
_DEVICE_HANDLERS: dict = {}


def _device_id(value: Any) -> "int | None":
    """The device of a call argument as `Tensor.get_device()` gives it (-1 on the CPU, the CUDA
    index otherwise) -- a tensor, a pose, a Configuration, or a tuple or list of them -- and None
    for one without a device (a model, a number, a contact set, ...)."""
    kind = type(value)
    handler = _DEVICE_HANDLERS.get(kind)
    if handler is None:
        handler = _DEVICE_HANDLERS[kind] = _device_handler(kind)
    return handler(value)


def _one_device(function):
    """`function`, whose arguments must all be on one device: nothing is moved between the CPU and
    CUDA implicitly (the CPU path reads host memory, the CUDA bindings take CUDA arrays only, so
    a mixed call fails rather than copies). The arguments' devices are read only when the call
    raises, to replace that error with one that names them: no cost on the success path."""
    names = list(inspect.signature(function).parameters)

    @functools.wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            found = []
            for name, value in itertools.chain(zip(names, args), kwargs.items()):
                try:
                    index = _device_id(value)
                except ValueError:      # a sequence or Configuration spanning devices
                    index = None
                if index is not None:
                    found.append((name, index))
            if len({index for _, index in found}) > 1:
                listed = ", ".join(f"{name} on {_device_name(index)}" for name, index in found)
                raise ValueError(
                    f"{function.__name__}: every argument must be on one device; got {listed}. "
                    "Nothing is moved between the CPU and CUDA implicitly: move them first with "
                    ".to(device) (tensors, SE3/SO3/SE2 and Configuration all have it)") from error
            raise

    return checked


def _q_and_spec(model, q, threads, threads_per_block, workspace):
    """(q_value, q_carrier, spec) of a call: `spec` is the CPU's `threads` or CUDA's
    `threads_per_block`, or the caller's own `workspace`."""
    q_value, q_carrier = _resolve_q(model, q)
    if workspace is not None:
        return q_value, q_carrier, workspace
    return q_value, q_carrier, threads_per_block if q_value.is_cuda else threads


def _external_wrenches(torch, model: Any, wrenches: Any, like: Any) -> Any:
    """`external_forces`, checked to be (batch, num_bodies, 6) body-local wrenches (moment, force)
    on `like`'s device, or None."""
    if wrenches is None:
        return None
    shape = (like.shape[0], _model_layout(model).num_bodies, 6)
    if tuple(wrenches.shape) != shape:
        raise ValueError(f"external_forces must have shape {shape}; got {tuple(wrenches.shape)}")
    if wrenches.device != like.device or wrenches.dtype != like.dtype:
        raise ValueError("external_forces must have the device and dtype of the other tensors")
    return wrenches


def _contact_inputs(torch, model, q, v, x, contacts, threads, threads_per_block, workspace,
                    name="tau"):
    """(q_value, q_carrier, spec) of a contact call, with v and x checked."""
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, q_value)
    _check_state(torch, x, name, nv, q_value)
    return q_value, q_carrier, spec


# ---- semi-implicit Euler steps ------------------------------------------------------------------
# step and constrained_step: (q, v, tau) -> (q_next, v_next[, lambda]) as one autograd node. q_next
# leaves as (value, carrier) like any Configuration: the value is the native q_next, the carrier
# its tangent-shaped stand-in, holding the trivial joints' own coordinates, so that it is q_next
# itself for a model without manifold joints.
def _step_carrier(torch, model, q_next):
    """The carrier of the (batch, nq) q_next: each run of trivial joints' coordinates, and zeros
    for the manifold joints (whose carriers are never read)."""
    parts = [q_next[:, q_offset:q_offset + nq] if wrapper is None else
             q_next.new_zeros(q_next.shape[0], nv)
             for wrapper, q_offset, nq, v_offset, nv in _model_layout(model).segments]
    return parts[0].contiguous() if len(parts) == 1 else torch.cat(parts, dim=1)


def _step_result(model, q, value, carrier):
    if isinstance(q, Configuration):
        return Configuration._assembled(model, value, carrier)
    return carrier


def _requires_grad(item) -> bool:
    torch = _require_torch()
    if isinstance(item, torch.Tensor):
        return item.requires_grad
    if isinstance(item, (SE3, SO3, SE2)):
        return item.value.requires_grad or item.carrier.requires_grad
    if isinstance(item, Configuration):
        if item._parts is not None:
            return _requires_grad(item._parts)
        return any(_requires_grad(value) for value in item._values.values())
    if isinstance(item, (tuple, list)):
        return any(_requires_grad(entry) for entry in item)
    if isinstance(item, dict):
        return any(_requires_grad(entry) for entry in item.values())
    return False


def _write_out(name: str, result, out):
    """`out` holding `result`: the same tensor when the op wrote into it, else a copy."""
    torch = _require_torch()
    if isinstance(result, torch.Tensor):
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"{name}(): out= must be a tensor")
        if result is out:
            return out
        if out.shape != result.shape or out.dtype != result.dtype or out.device != result.device:
            raise ValueError(
                f"{name}(): out= must be a {result.dtype} tensor of shape {tuple(result.shape)} on "
                f"{result.device}; got {out.dtype} {tuple(out.shape)} on {out.device}")
        return out.copy_(result)
    if isinstance(result, tuple):
        if not isinstance(out, (tuple, list)) or len(out) != len(result):
            raise TypeError(f"{name}(): out= must be a sequence of {len(result)} entries "
                            "(None for an output to allocate)")
        return tuple(entry if given is None else _write_out(name, entry, given)
                     for entry, given in zip(result, out))
    raise TypeError(f"{name}() returns {type(result).__name__}, which out= does not support")


def _with_out(function):
    """`function` with an `out=`: a tensor, or a sequence (None entries allocate) for an op with
    several outputs. As in PyTorch, an op with out= is not differentiated: it refuses arguments
    that require grad while grad mode is on."""

    # No op calls another with an out= pending, so a call without out= goes straight to the op.
    @functools.wraps(function)
    def call(*args, out=None, **kwargs):
        if out is None:
            return function(*args, **kwargs)
        torch = _require_torch()
        if torch.is_grad_enabled() and _requires_grad((args, kwargs)):
            raise RuntimeError(
                f"{function.__name__}(): out= does not support automatic differentiation, but an "
                "argument requires grad (call it under torch.no_grad(), or detach the arguments)")
        if _compiling():   # Dynamo cannot set a ContextVar: the result is copied in
            return _write_out(function.__name__, function(*args, **kwargs), out)
        token = _PENDING_OUT.set(out if isinstance(out, torch.Tensor) else None)
        try:
            result = function(*args, **kwargs)
        finally:
            _PENDING_OUT.reset(token)
        return _write_out(function.__name__, result, out)

    signature = inspect.signature(function)
    call.__signature__ = signature.replace(parameters=[*signature.parameters.values(),
        inspect.Parameter("out", inspect.Parameter.KEYWORD_ONLY, default=None)])
    return call
