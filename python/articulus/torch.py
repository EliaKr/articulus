"""articulus.torch -- differentiable SE(3) poses for PyTorch.

The `SE3`/`SO3`/`SE2` manifold types run on CPU and CUDA tensors, built on `articulus.manifold`'s
and `articulus.cuda`'s batched primal operations and their analytic, matrix-free JVPs/VJPs (see
`include/articulus/manifold/se3.hpp` and the "Derivation of the SE(3) exponential and its
Jacobians" and "Differentiating geometric operations" sections of `docs/articulus_math.pdf`). `aba`/`rnea`/`mass_matvec`/`inverse_mass_matvec` are not: each also has a CUDA path
(see their own paragraph below and `docs/python.md`'s "Differentiable dynamics (PyTorch)").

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

`aba`/`rnea`/`mass_matvec`/`inverse_mass_matvec` are `articulus.batch`'s dynamics, differentiable
the same way: `q`'s gradient is, in general, the wrong *shape* for a plain tensor whenever a model
has a floating base or a ball joint (`model.nq != model.nv` for that joint: the quaternion's four
ambient numbers have no four-dimensional cotangent, only the three-dimensional body-angular-
velocity one). `Configuration` is the carrier-aware `q`: it knows each body's joint kind
(`model.joint_kinds`) and automatically treats an `se3`/`so3`/`se2` joint's block as the matching
`SE3`/`SO3`/`SE2` (so its carrier threads straight back into whatever `.exp`/`.from_gram_schmidt`/
`.compose` produced it) and every other kind as a plain tensor (ambient and tangent coincide 1:1
for all of them) -- callers never slice `q` by hand. For a model with no `se3`/`so3`/`se2` joint
at all, a plain `(batch, nq)` tensor works directly in place of a `Configuration`.

Each of the four dynamics ops also has a CUDA path: pass CUDA tensors for `q`/`v`/`tau`/etc. and
the call is enqueued on PyTorch's own current CUDA stream (`torch.cuda.current_stream()`), the
same correctness contract any other custom CUDA PyTorch op follows -- it is only correctly
ordered against work on *that* stream, so crossing streams without synchronizing first is the
caller's responsibility, same as anywhere else in CUDA. For a plain tensor `q` this is entirely
device-resident, no host round trip at all, ever. `Configuration` (manifold joints,
`se3`/`so3`/`se2`) also dispatches to CUDA -- decided from the call's *other* tensors' device
(`v`/`tau`/`x`), since a `Configuration`'s own device cannot be inspected before it is assembled
the way a plain tensor's can. `SE3`/`SO3`/`SE2`'s own manifold math (`.exp()`,
`.from_gram_schmidt()`) also has a CUDA path (see their own classes below), so
`Configuration.assemble()` itself produces genuinely CUDA-resident `(value, carrier)` -- with no
host round trip at all, exactly like the plain-tensor case -- whenever every one of its blocks
happens to be CUDA (every manifold block built via `.exp`/`.from_gram_schmidt` on a CUDA input,
every trivial block already a CUDA tensor). Only when some block was built on CPU (e.g. a
`Configuration` mixing CPU-built manifold blocks with CUDA `v`/`tau`/`x`) does the bounded
exception to "no host round trip" apply: the assembled `q` is uploaded to the GPU once per call
(`O(batch*nq)`, not the per-robot dynamics cost) and the dynamics' own `q_bar` is downloaded back
to CPU once per `backward()`, so it can flow through `q_carrier`'s ordinary CPU-side autograd
graph into the manifold op's own CPU backward. `v`/`tau`/`a`/`x` are never touched by either case
and stay fully CUDA-resident throughout. A plain tensor `q` for a model that needs a
`Configuration` still raises `TypeError` regardless of device -- that is a model/`q` mismatch,
not a CUDA limitation. `threads` (CPU, `0` = PyTorch's own threads, `N` = a pool of `N` threads
of our own) and `threads_per_block` (CUDA, `0` = occupancy-based) each only affect their own
backend.

Like the rest of Articulus's PyTorch support, `torch` is imported lazily: the rest of the
package does not need it installed.
"""
from __future__ import annotations

import atexit
import contextvars
import ctypes
import functools
import inspect
import itertools
import math
import sys
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import ReferenceFrame
from . import batch as _batch
from . import cuda as _cuda
from . import manifold as _manifold

if TYPE_CHECKING:
    import torch as _torch_module

__all__ = [
    "SE3", "log6", "SO3", "log3", "SE2", "se2_log",
    "Configuration", "aba", "rnea", "mass_matvec", "inverse_mass_matvec",
    "make_workspace", "upload_inertias", "upload_gravity", "upload_armature", "upload_damping",
    "upload_friction", "frame_pose", "frame_placement", "frame_velocity", "frame_acceleration",
    "frame_kinematics", "frame_jacobian", "body_jacobian", "center_of_mass", "center_of_mass_jacobian",
    "nonlinear_effects", "generalized_gravity", "potential_energy", "kinetic_energy",
    "coriolis_matrix", "coriolis_matvec", "coriolis_transpose_matvec",
    "centroidal_momentum", "centroidal_momentum_time_variation", "centroidal_map",
    "centroidal_map_matvec", "centroidal_map_transpose_matvec", "centroidal_map_time_variation",
    "centroidal_map_time_variation_matvec", "centroidal_map_time_variation_transpose_matvec",
    "contact_acceleration", "contact_jacobian_transpose_matvec",
    "constrained_aba", "impulse_dynamics", "step", "constrained_step", "cuda_graph", "CudaGraph",
]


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
    if dtype is torch.float64:
        return np.float64
    if dtype is torch.float32:
        return np.float32
    raise TypeError(f"expected a float32 or float64 tensor; got {dtype}")


def _check_tensor(torch, tensor: Any, name: str, last_dim: int) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if not tensor.is_cpu:
        raise ValueError(f"{name} must be a CPU tensor here (the other arguments of this call are "
                         f"on the CPU; for aba/rnea/mass_matvec/inverse_mass_matvec, either pass "
                         f"CUDA tensors for every argument to use the CUDA path, or CPU tensors "
                         f"for all of them)")
    _native_dtype(torch, tensor.dtype)
    if tensor.ndim == 0 or tensor.shape[-1] != last_dim:
        raise ValueError(f"{name} must have last dimension {last_dim}; got shape {tuple(tensor.shape)}")


def _check_configuration_block(torch, tensor: Any, name: str, last_dim: int) -> None:
    """Shape/dtype check for one of `Configuration`'s trivial-joint blocks -- like `_check_tensor`
    minus its CPU-only restriction: a trivial block may be CPU or CUDA, matching whatever device
    the Configuration's other blocks (and the dynamics call's companion tensors) are on. There is
    no cross-block device-consistency check here; mixing CPU and CUDA blocks within one
    Configuration surfaces as `torch.cat`'s own "Expected all tensors to be on the same device"
    error in `Configuration.assemble()`."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    _native_dtype(torch, tensor.dtype)
    if tensor.ndim == 0 or tensor.shape[-1] != last_dim:
        raise ValueError(f"{name} must have last dimension {last_dim}; got shape {tuple(tensor.shape)}")


def _check_cuda_tensor(torch, tensor: Any, name: str, last_dim: int) -> None:
    """The CUDA counterpart of `_check_tensor`, for the four dynamics ops' CUDA path."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    _native_dtype(torch, tensor.dtype)
    if tensor.ndim != 2 or tensor.shape[-1] != last_dim:
        raise ValueError(
            f"{name} must have shape (batch, {last_dim}); got shape {tuple(tensor.shape)}")


def _check_cuda_manifold_tensor(torch, tensor: Any, name: str, last_dim: int) -> None:
    """The CUDA counterpart of `_check_tensor` for the manifold ops (`SE3.exp` etc.): like
    `_check_cuda_tensor`, but tolerates any leading batch shape `(..., last_dim)` (not just
    exactly 2D), matching `_check_tensor`'s own tolerance -- the CUDA native calls only accept
    `(batch, dims)`, so the `_Cuda*Impl` classes `.reshape(-1, dims)` before calling and reshape
    the result back, a free, zero-copy operation on an already-contiguous CUDA tensor."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    _native_dtype(torch, tensor.dtype)
    if tensor.ndim == 0 or tensor.shape[-1] != last_dim:
        raise ValueError(
            f"{name} must have last dimension {last_dim}; got shape {tuple(tensor.shape)}")


def _flatten(tensor) -> tuple[np.ndarray, tuple[int, ...]]:
    """(*batch, dims) torch tensor -> (contiguous (-1, dims) numpy array, batch shape)."""
    shape = tensor.shape
    if len(shape) == 2:
        # The common (batch, dims) case: no reshape, which costs as much as the native op.
        return np.ascontiguousarray(tensor.detach().numpy()), (shape[0],)
    flat = tensor.detach().reshape(-1, shape[-1]).numpy()
    return np.ascontiguousarray(flat), tuple(shape[:-1])


def _unflatten(torch, array: np.ndarray, batch_shape: tuple[int, ...], dtype) -> "_torch_module.Tensor":
    result = torch.from_numpy(np.ascontiguousarray(array))
    if result.dtype != dtype:
        result = result.to(dtype=dtype)
    if len(batch_shape) == 1:
        return result
    return result.reshape(*batch_shape, array.shape[-1])


def _check_manifold_value(torch, tensor: Any, name: str, last_dim: int) -> None:
    check = _check_cuda_manifold_tensor if getattr(tensor, "is_cuda", False) else _check_tensor
    check(torch, tensor, name, last_dim)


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


class _CudaExpImpl:
    """The CUDA counterpart of _ExpImpl: calls se3_exp_cuda/se3_exp_vjp_cuda directly, with no
    host round trip at all -- `.contiguous()`/`.reshape` (free on an already-CUDA, already-
    contiguous tensor) replace `_flatten`/`_unflatten`'s host-side `.numpy()` round trip."""

    @staticmethod
    def forward(ctx, xi):
        torch = _require_torch()
        _check_cuda_manifold_tensor(torch, xi, "xi", 6)
        batch_shape = tuple(xi.shape[:-1])
        xi_flat = xi.detach().contiguous().reshape(-1, 6)
        ctx.xi_flat = xi_flat
        ctx.batch_shape = batch_shape
        ctx.stream = _current_stream_handle(torch, xi.device.index)
        value_flat = _cuda.se3_exp_cuda(xi_flat, stream=ctx.stream)
        value = value_flat.reshape(*batch_shape, 7)
        carrier = torch.empty_like(xi)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        grad_carrier_flat = grad_carrier.contiguous().reshape(-1, 6)
        grad_xi_flat = _cuda.se3_exp_vjp_cuda(ctx.xi_flat, grad_carrier_flat, stream=ctx.stream)
        return grad_xi_flat.reshape(*ctx.batch_shape, 6)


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


class _CudaGramSchmidtImpl:
    """The CUDA counterpart of _GramSchmidtImpl; see _CudaExpImpl for why this has no host round
    trip at all."""

    @staticmethod
    def forward(ctx, z):
        torch = _require_torch()
        _check_cuda_manifold_tensor(torch, z, "z", 9)
        batch_shape = tuple(z.shape[:-1])
        z_flat = z.detach().contiguous().reshape(-1, 9)
        ctx.z_flat = z_flat
        ctx.batch_shape = batch_shape
        ctx.stream = _current_stream_handle(torch, z.device.index)
        value_flat = _cuda.se3_gram_schmidt_cuda(z_flat, stream=ctx.stream)
        value = value_flat.reshape(*batch_shape, 7)
        carrier = torch.empty(*batch_shape, 6, dtype=z.dtype, device=z.device)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        grad_carrier_flat = grad_carrier.contiguous().reshape(-1, 6)
        grad_z_flat = _cuda.se3_gram_schmidt_vjp_cuda(
            ctx.z_flat, grad_carrier_flat, stream=ctx.stream)
        return grad_z_flat.reshape(*ctx.batch_shape, 9)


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


class _SO3ExpImpl:
    """exp_ad(xi) -> (value, carrier): the only differentiable input is xi."""

    @staticmethod
    def forward(ctx, xi):
        torch = _require_torch()
        _check_tensor(torch, xi, "xi", 3)
        xi_native, batch_shape = _flatten(xi)
        ctx.xi_native = xi_native
        ctx.batch_shape = batch_shape
        ctx.dtype = xi.dtype
        value_native = _manifold.so3_exp(xi_native)
        value = _unflatten(torch, value_native, batch_shape, xi.dtype)
        carrier = torch.empty_like(xi)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_xi_native = _manifold.so3_exp_vjp(ctx.xi_native, grad_carrier_native)
        return _unflatten(torch, grad_xi_native, ctx.batch_shape, ctx.dtype)


class _CudaSO3ExpImpl:
    """The CUDA counterpart of _SO3ExpImpl; see _CudaExpImpl for why this has no host round trip
    at all."""

    @staticmethod
    def forward(ctx, xi):
        torch = _require_torch()
        _check_cuda_manifold_tensor(torch, xi, "xi", 3)
        batch_shape = tuple(xi.shape[:-1])
        xi_flat = xi.detach().contiguous().reshape(-1, 3)
        ctx.xi_flat = xi_flat
        ctx.batch_shape = batch_shape
        ctx.stream = _current_stream_handle(torch, xi.device.index)
        value_flat = _cuda.so3_exp_cuda(xi_flat, stream=ctx.stream)
        value = value_flat.reshape(*batch_shape, 4)
        carrier = torch.empty_like(xi)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        grad_carrier_flat = grad_carrier.contiguous().reshape(-1, 3)
        grad_xi_flat = _cuda.so3_exp_vjp_cuda(ctx.xi_flat, grad_carrier_flat, stream=ctx.stream)
        return grad_xi_flat.reshape(*ctx.batch_shape, 3)


class _SO3GramSchmidtImpl:
    """gram_schmidt_ad(z) -> (value, carrier): the only differentiable input is z (the six raw
    coordinates (a, b), concatenated the way a single nn.Linear(in, 6) head would emit them)."""

    @staticmethod
    def forward(ctx, z):
        torch = _require_torch()
        _check_tensor(torch, z, "z", 6)
        z_native, batch_shape = _flatten(z)
        ctx.z_native = z_native
        ctx.batch_shape = batch_shape
        ctx.dtype = z.dtype
        value_native = _manifold.so3_gram_schmidt(z_native)
        value = _unflatten(torch, value_native, batch_shape, z.dtype)
        carrier = torch.empty(*batch_shape, 3, dtype=z.dtype)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_z_native = _manifold.so3_gram_schmidt_vjp(ctx.z_native, grad_carrier_native)
        return _unflatten(torch, grad_z_native, ctx.batch_shape, ctx.dtype)


class _CudaSO3GramSchmidtImpl:
    """The CUDA counterpart of _SO3GramSchmidtImpl; see _CudaExpImpl for why this has no host
    round trip at all."""

    @staticmethod
    def forward(ctx, z):
        torch = _require_torch()
        _check_cuda_manifold_tensor(torch, z, "z", 6)
        batch_shape = tuple(z.shape[:-1])
        z_flat = z.detach().contiguous().reshape(-1, 6)
        ctx.z_flat = z_flat
        ctx.batch_shape = batch_shape
        ctx.stream = _current_stream_handle(torch, z.device.index)
        value_flat = _cuda.so3_gram_schmidt_cuda(z_flat, stream=ctx.stream)
        value = value_flat.reshape(*batch_shape, 4)
        carrier = torch.empty(*batch_shape, 3, dtype=z.dtype, device=z.device)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        grad_carrier_flat = grad_carrier.contiguous().reshape(-1, 3)
        grad_z_flat = _cuda.so3_gram_schmidt_vjp_cuda(
            ctx.z_flat, grad_carrier_flat, stream=ctx.stream)
        return grad_z_flat.reshape(*ctx.batch_shape, 6)


class _SO3ComposeImpl:
    """compose_ad(av, ac, bv, bc) -> (cv, cc): depends only on av, bv; ac, bc only carry the
    autograd edge back to whatever produced a and b."""

    @staticmethod
    def forward(ctx, av, ac, bv, bc):
        torch = _require_torch()
        _check_tensor(torch, av, "a.value", 4)
        _check_tensor(torch, bv, "b.value", 4)
        av_native, batch_shape = _flatten(av)
        bv_native, _ = _flatten(bv)
        ctx.bv_native = bv_native
        ctx.batch_shape = batch_shape
        ctx.dtype = av.dtype
        cv_native = _manifold.so3_compose(av_native, bv_native)
        cv = _unflatten(torch, cv_native, batch_shape, av.dtype)
        cc = torch.empty_like(ac)
        ctx.mark_non_differentiable(cv)
        return cv, cc

    @staticmethod
    def backward(ctx, grad_cv, grad_cc):
        torch = _require_torch()
        grad_cc_native, _ = _flatten(grad_cc)
        da_native, db_native = _manifold.so3_compose_vjp(ctx.bv_native, grad_cc_native)
        da = _unflatten(torch, da_native, ctx.batch_shape, ctx.dtype)
        db = _unflatten(torch, db_native, ctx.batch_shape, ctx.dtype)
        return None, da, None, db


class _SO3InverseImpl:
    @staticmethod
    def forward(ctx, value, carrier):
        torch = _require_torch()
        _check_tensor(torch, value, "value", 4)
        value_native, batch_shape = _flatten(value)
        ctx.value_native = value_native
        ctx.batch_shape = batch_shape
        ctx.dtype = value.dtype
        out_native = _manifold.so3_inverse(value_native)
        out_value = _unflatten(torch, out_native, batch_shape, value.dtype)
        out_carrier = torch.empty_like(carrier)
        ctx.mark_non_differentiable(out_value)
        return out_value, out_carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_tau_native = _manifold.so3_inverse_vjp(ctx.value_native, grad_carrier_native)
        return None, _unflatten(torch, grad_tau_native, ctx.batch_shape, ctx.dtype)


class _SO3ActImpl:
    """act_ad(value, carrier, point) -> point: the output is already an ordinary point, so it
    needs no carrier of its own."""

    @staticmethod
    def forward(ctx, value, carrier, point):
        torch = _require_torch()
        _check_tensor(torch, value, "pose.value", 4)
        _check_tensor(torch, point, "point", 3)
        value_native, batch_shape = _flatten(value)
        point_native, _ = _flatten(point)
        ctx.value_native = value_native
        ctx.point_native = point_native
        ctx.batch_shape = batch_shape
        ctx.dtype = value.dtype
        out_native = _manifold.so3_act(value_native, point_native)
        return _unflatten(torch, out_native, batch_shape, value.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        torch = _require_torch()
        grad_out_native, _ = _flatten(grad_out)
        tau_bar_native, point_bar_native = _manifold.so3_act_vjp(
            ctx.value_native, ctx.point_native, grad_out_native)
        tau_bar = _unflatten(torch, tau_bar_native, ctx.batch_shape, ctx.dtype)
        point_bar = _unflatten(torch, point_bar_native, ctx.batch_shape, ctx.dtype)
        return None, tau_bar, point_bar


class _SO3Log3Impl:
    """log3_ad(pv, pc, qv, qc) -> r: the residual is already an ordinary R^3 vector, so it needs
    no carrier of its own."""

    @staticmethod
    def forward(ctx, pv, pc, qv, qc):
        torch = _require_torch()
        _check_tensor(torch, pv, "p.value", 4)
        _check_tensor(torch, qv, "q.value", 4)
        pv_native, batch_shape = _flatten(pv)
        qv_native, _ = _flatten(qv)
        ctx.pv_native = pv_native
        ctx.qv_native = qv_native
        ctx.batch_shape = batch_shape
        ctx.dtype = pv.dtype
        r_native = _manifold.so3_log3(pv_native, qv_native)
        return _unflatten(torch, r_native, batch_shape, pv.dtype)

    @staticmethod
    def backward(ctx, grad_r):
        torch = _require_torch()
        grad_r_native, _ = _flatten(grad_r)
        dp_native, dq_native = _manifold.so3_log3_vjp(ctx.pv_native, ctx.qv_native, grad_r_native)
        dp = _unflatten(torch, dp_native, ctx.batch_shape, ctx.dtype)
        dq = _unflatten(torch, dq_native, ctx.batch_shape, ctx.dtype)
        return None, dp, None, dq


class _SE2ExpImpl:
    """exp_ad(xi) -> (value, carrier): the only differentiable input is xi."""

    @staticmethod
    def forward(ctx, xi):
        torch = _require_torch()
        _check_tensor(torch, xi, "xi", 3)
        xi_native, batch_shape = _flatten(xi)
        ctx.xi_native = xi_native
        ctx.batch_shape = batch_shape
        ctx.dtype = xi.dtype
        value_native = _manifold.se2_exp(xi_native)
        value = _unflatten(torch, value_native, batch_shape, xi.dtype)
        carrier = torch.empty_like(xi)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_xi_native = _manifold.se2_exp_vjp(ctx.xi_native, grad_carrier_native)
        return _unflatten(torch, grad_xi_native, ctx.batch_shape, ctx.dtype)


class _CudaSE2ExpImpl:
    """The CUDA counterpart of _SE2ExpImpl; see _CudaExpImpl for why this has no host round trip
    at all."""

    @staticmethod
    def forward(ctx, xi):
        torch = _require_torch()
        _check_cuda_manifold_tensor(torch, xi, "xi", 3)
        batch_shape = tuple(xi.shape[:-1])
        xi_flat = xi.detach().contiguous().reshape(-1, 3)
        ctx.xi_flat = xi_flat
        ctx.batch_shape = batch_shape
        ctx.stream = _current_stream_handle(torch, xi.device.index)
        value_flat = _cuda.se2_exp_cuda(xi_flat, stream=ctx.stream)
        value = value_flat.reshape(*batch_shape, 3)
        carrier = torch.empty_like(xi)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        grad_carrier_flat = grad_carrier.contiguous().reshape(-1, 3)
        grad_xi_flat = _cuda.se2_exp_vjp_cuda(ctx.xi_flat, grad_carrier_flat, stream=ctx.stream)
        return grad_xi_flat.reshape(*ctx.batch_shape, 3)


class _SE2GramSchmidtImpl:
    """gram_schmidt_ad(z) -> (value, carrier): the only differentiable input is z (the four raw
    coordinates (a, t), concatenated the way a single nn.Linear(in, 4) head would emit them)."""

    @staticmethod
    def forward(ctx, z):
        torch = _require_torch()
        _check_tensor(torch, z, "z", 4)
        z_native, batch_shape = _flatten(z)
        ctx.z_native = z_native
        ctx.batch_shape = batch_shape
        ctx.dtype = z.dtype
        value_native = _manifold.se2_gram_schmidt(z_native)
        value = _unflatten(torch, value_native, batch_shape, z.dtype)
        carrier = torch.empty(*batch_shape, 3, dtype=z.dtype)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_z_native = _manifold.se2_gram_schmidt_vjp(ctx.z_native, grad_carrier_native)
        return _unflatten(torch, grad_z_native, ctx.batch_shape, ctx.dtype)


class _CudaSE2GramSchmidtImpl:
    """The CUDA counterpart of _SE2GramSchmidtImpl; see _CudaExpImpl for why this has no host
    round trip at all."""

    @staticmethod
    def forward(ctx, z):
        torch = _require_torch()
        _check_cuda_manifold_tensor(torch, z, "z", 4)
        batch_shape = tuple(z.shape[:-1])
        z_flat = z.detach().contiguous().reshape(-1, 4)
        ctx.z_flat = z_flat
        ctx.batch_shape = batch_shape
        ctx.stream = _current_stream_handle(torch, z.device.index)
        value_flat = _cuda.se2_gram_schmidt_cuda(z_flat, stream=ctx.stream)
        value = value_flat.reshape(*batch_shape, 3)
        carrier = torch.empty(*batch_shape, 3, dtype=z.dtype, device=z.device)
        ctx.mark_non_differentiable(value)
        return value, carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        grad_carrier_flat = grad_carrier.contiguous().reshape(-1, 3)
        grad_z_flat = _cuda.se2_gram_schmidt_vjp_cuda(
            ctx.z_flat, grad_carrier_flat, stream=ctx.stream)
        return grad_z_flat.reshape(*ctx.batch_shape, 4)


class _SE2ComposeImpl:
    """compose_ad(av, ac, bv, bc) -> (cv, cc): depends only on av, bv; ac, bc only carry the
    autograd edge back to whatever produced a and b."""

    @staticmethod
    def forward(ctx, av, ac, bv, bc):
        torch = _require_torch()
        _check_tensor(torch, av, "a.value", 3)
        _check_tensor(torch, bv, "b.value", 3)
        av_native, batch_shape = _flatten(av)
        bv_native, _ = _flatten(bv)
        ctx.bv_native = bv_native
        ctx.batch_shape = batch_shape
        ctx.dtype = av.dtype
        cv_native = _manifold.se2_compose(av_native, bv_native)
        cv = _unflatten(torch, cv_native, batch_shape, av.dtype)
        cc = torch.empty_like(ac)
        ctx.mark_non_differentiable(cv)
        return cv, cc

    @staticmethod
    def backward(ctx, grad_cv, grad_cc):
        torch = _require_torch()
        grad_cc_native, _ = _flatten(grad_cc)
        da_native, db_native = _manifold.se2_compose_vjp(ctx.bv_native, grad_cc_native)
        da = _unflatten(torch, da_native, ctx.batch_shape, ctx.dtype)
        db = _unflatten(torch, db_native, ctx.batch_shape, ctx.dtype)
        return None, da, None, db


class _SE2InverseImpl:
    @staticmethod
    def forward(ctx, value, carrier):
        torch = _require_torch()
        _check_tensor(torch, value, "value", 3)
        value_native, batch_shape = _flatten(value)
        ctx.value_native = value_native
        ctx.batch_shape = batch_shape
        ctx.dtype = value.dtype
        out_native = _manifold.se2_inverse(value_native)
        out_value = _unflatten(torch, out_native, batch_shape, value.dtype)
        out_carrier = torch.empty_like(carrier)
        ctx.mark_non_differentiable(out_value)
        return out_value, out_carrier

    @staticmethod
    def backward(ctx, grad_value, grad_carrier):
        torch = _require_torch()
        grad_carrier_native, _ = _flatten(grad_carrier)
        grad_tau_native = _manifold.se2_inverse_vjp(ctx.value_native, grad_carrier_native)
        return None, _unflatten(torch, grad_tau_native, ctx.batch_shape, ctx.dtype)


class _SE2ActImpl:
    """act_ad(value, carrier, point) -> point: the output is already an ordinary point, so it
    needs no carrier of its own."""

    @staticmethod
    def forward(ctx, value, carrier, point):
        torch = _require_torch()
        _check_tensor(torch, value, "pose.value", 3)
        _check_tensor(torch, point, "point", 2)
        value_native, batch_shape = _flatten(value)
        point_native, _ = _flatten(point)
        ctx.value_native = value_native
        ctx.point_native = point_native
        ctx.batch_shape = batch_shape
        ctx.dtype = value.dtype
        out_native = _manifold.se2_act(value_native, point_native)
        return _unflatten(torch, out_native, batch_shape, value.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        torch = _require_torch()
        grad_out_native, _ = _flatten(grad_out)
        tau_bar_native, point_bar_native = _manifold.se2_act_vjp(
            ctx.value_native, ctx.point_native, grad_out_native)
        tau_bar = _unflatten(torch, tau_bar_native, ctx.batch_shape, ctx.dtype)
        point_bar = _unflatten(torch, point_bar_native, ctx.batch_shape, ctx.dtype)
        return None, tau_bar, point_bar


class _SE2LogImpl:
    """log_ad(pv, pc, qv, qc) -> r: the residual is already an ordinary R^3 vector, so it needs
    no carrier of its own."""

    @staticmethod
    def forward(ctx, pv, pc, qv, qc):
        torch = _require_torch()
        _check_tensor(torch, pv, "p.value", 3)
        _check_tensor(torch, qv, "q.value", 3)
        pv_native, batch_shape = _flatten(pv)
        qv_native, _ = _flatten(qv)
        ctx.pv_native = pv_native
        ctx.qv_native = qv_native
        ctx.batch_shape = batch_shape
        ctx.dtype = pv.dtype
        r_native = _manifold.se2_log(pv_native, qv_native)
        return _unflatten(torch, r_native, batch_shape, pv.dtype)

    @staticmethod
    def backward(ctx, grad_r):
        torch = _require_torch()
        grad_r_native, _ = _flatten(grad_r)
        dp_native, dq_native = _manifold.se2_log_vjp(ctx.pv_native, ctx.qv_native, grad_r_native)
        dp = _unflatten(torch, dp_native, ctx.batch_shape, ctx.dtype)
        dq = _unflatten(torch, dq_native, ctx.batch_shape, ctx.dtype)
        return None, dp, None, dq


_FUNCTION_CACHE: dict[str, Any] = {}


def _get_function(torch, impl):
    name = impl.__name__
    cached = _FUNCTION_CACHE.get(name)
    if cached is not None:
        return cached
    members = {
        "forward": staticmethod(impl.forward),
        "backward": staticmethod(impl.backward),
    }
    if hasattr(impl, "jvp"):
        members["jvp"] = staticmethod(impl.jvp)
    cls = type(name.lstrip("_"), (torch.autograd.Function,), members)
    _FUNCTION_CACHE[name] = cls
    return cls


# Forward mode for the manifold operations: `torch.autograd.forward_ad` calls these closed-form JVPs.
def _attach_manifold_jvps():
    def native_dtype_of(ctx):
        return np.float32 if ctx.dtype == _require_torch().float32 else np.float64

    def decoder(jvp_name, input_attr, dims, tangent_dims):
        def hook(ctx, dz):
            torch = _require_torch()
            result = getattr(_manifold, jvp_name)(getattr(ctx, input_attr), _flatten(dz)[0])
            return None, _unflatten(torch, result, ctx.batch_shape, ctx.dtype)
        return staticmethod(hook)

    def cuda_decoder(jvp_name, input_attr, dims):
        def hook(ctx, dz):
            result = getattr(_cuda, jvp_name)(getattr(ctx, input_attr), dz.contiguous().reshape(-1, dims),
                                              stream=ctx.stream)
            tangent_dims = result.shape[-1]
            return None, result.reshape(*ctx.batch_shape, tangent_dims)
        return staticmethod(hook)

    def zeros(dims, ctx, tangent):
        if tangent is not None:
            return _flatten(tangent)[0]
        return np.zeros((int(np.prod(ctx.batch_shape)), dims), dtype=native_dtype_of(ctx))

    def compose(name, dims):
        def hook(ctx, _av, dac, _bv, dbc):
            torch = _require_torch()
            result = getattr(_manifold, f"{name}_compose_jvp")(ctx.bv_native, zeros(dims, ctx, dac),
                                                               zeros(dims, ctx, dbc))
            return None, _unflatten(torch, result, ctx.batch_shape, ctx.dtype)
        return staticmethod(hook)

    def inverse(name, dims):
        def hook(ctx, _value, dc):
            torch = _require_torch()
            result = getattr(_manifold, f"{name}_inverse_jvp")(ctx.value_native, zeros(dims, ctx, dc))
            return None, _unflatten(torch, result, ctx.batch_shape, ctx.dtype)
        return staticmethod(hook)

    def act(name, dims, point_dims):
        def hook(ctx, _value, dc, dp):
            torch = _require_torch()
            result = getattr(_manifold, f"{name}_act_jvp")(ctx.value_native, ctx.point_native,
                                                           zeros(dims, ctx, dc), zeros(point_dims, ctx, dp))
            return _unflatten(torch, result, ctx.batch_shape, ctx.dtype)
        return staticmethod(hook)

    def log(native, dims):
        def hook(ctx, _pv, dpc, _qv, dqc):
            torch = _require_torch()
            result = getattr(_manifold, f"{native}_jvp")(ctx.pv_native, ctx.qv_native, zeros(dims, ctx, dpc),
                                                         zeros(dims, ctx, dqc))
            return _unflatten(torch, result, ctx.batch_shape, ctx.dtype)
        return staticmethod(hook)

    for prefix, name, dims, point_dims, log_impl, log_native, z_dims in (
            ("", "se3", 6, 3, _Log6Impl, "se3_log6", 9),
            ("SO3", "so3", 3, 3, _SO3Log3Impl, "so3_log3", 6),
            ("SE2", "se2", 3, 2, _SE2LogImpl, "se2_log", 4)):
        table = globals()
        table[f"_{prefix}ExpImpl"].jvp = decoder(f"{name}_exp_jvp", "xi_native", dims, dims)
        table[f"_{prefix}GramSchmidtImpl"].jvp = decoder(f"{name}_gram_schmidt_jvp", "z_native", z_dims, dims)
        table[f"_Cuda{prefix}ExpImpl"].jvp = cuda_decoder(f"{name}_exp_jvp_cuda", "xi_flat", dims)
        table[f"_Cuda{prefix}GramSchmidtImpl"].jvp = cuda_decoder(f"{name}_gram_schmidt_jvp_cuda", "z_flat", z_dims)
        table[f"_{prefix}ComposeImpl"].jvp = compose(name, dims)
        table[f"_{prefix}InverseImpl"].jvp = inverse(name, dims)
        table[f"_{prefix}ActImpl"].jvp = act(name, dims, point_dims)
        log_impl.jvp = log(log_native, dims)


_attach_manifold_jvps()

# The CUDA manifold operations, one class per (group, operation) with no host round trip.
_MANIFOLD_DIMS = {"se3": (7, 6, 3, "log6"), "so3": (4, 3, 3, "log3"), "se2": (3, 3, 2, "log")}
_CUDA_MANIFOLD_IMPLS: dict[tuple[str, str], Any] = {}


def _cuda_or(cpu_impl, group: str, operation: str, value):
    """`cpu_impl`, or the CUDA implementation of the operation when `value` is a CUDA tensor."""
    if not getattr(value, "is_cuda", False):
        return cpu_impl
    key = (group, operation)
    if key not in _CUDA_MANIFOLD_IMPLS:
        _CUDA_MANIFOLD_IMPLS[key] = _make_cuda_manifold_impl(group, operation)
    return _CUDA_MANIFOLD_IMPLS[key]


def _make_cuda_manifold_impl(group: str, operation: str):
    V, D, P, log_name = _MANIFOLD_DIMS[group]
    native = log_name if operation == "log" else operation
    primal = getattr(_cuda, f"{group}_{native}_cuda")
    jvp_native = getattr(_cuda, f"{group}_{native}_jvp_cuda", None)
    vjp_native = getattr(_cuda, f"{group}_{native}_vjp_cuda", None)

    def flat(tensor, dims):
        return tensor.contiguous().reshape(-1, dims)

    def begin(ctx, tensor):
        torch = _require_torch()
        ctx.batch_shape = tuple(tensor.shape[:-1])
        ctx.stream = _current_stream_handle(torch, tensor.device.index)

    def zeros_or(tangent, like, dims):
        return flat(tangent, dims) if tangent is not None else like.new_zeros(like.shape[0], dims)

    def unflat(ctx, tensor):
        return tensor.reshape(*ctx.batch_shape, tensor.shape[-1])

    class Impl:
        pass

    if operation == "compose":
        def forward(ctx, av, ac, bv, bc):
            begin(ctx, av)
            ctx.b_flat = flat(bv, V)
            value = unflat(ctx, primal(flat(av, V), ctx.b_flat, stream=ctx.stream))
            ctx.mark_non_differentiable(value)
            return value, _require_torch().empty_like(ac)

        def backward(ctx, _grad_value, grad_carrier):
            da, db = vjp_native(ctx.b_flat, flat(grad_carrier, D), stream=ctx.stream)
            return None, unflat(ctx, da), None, unflat(ctx, db)

        def jvp(ctx, _av, dac, _bv, dbc):
            return None, unflat(ctx, jvp_native(ctx.b_flat, zeros_or(dac, ctx.b_flat, D),
                                                zeros_or(dbc, ctx.b_flat, D), stream=ctx.stream))
    elif operation == "inverse":
        def forward(ctx, value_in, carrier):
            begin(ctx, value_in)
            ctx.value_flat = flat(value_in, V)
            value = unflat(ctx, primal(ctx.value_flat, stream=ctx.stream))
            ctx.mark_non_differentiable(value)
            return value, _require_torch().empty_like(carrier)

        def backward(ctx, _grad_value, grad_carrier):
            return None, unflat(ctx, vjp_native(ctx.value_flat, flat(grad_carrier, D), stream=ctx.stream))

        def jvp(ctx, _value, dc):
            return None, unflat(ctx, jvp_native(ctx.value_flat, zeros_or(dc, ctx.value_flat, D),
                                                stream=ctx.stream))
    elif operation == "act":
        def forward(ctx, value_in, carrier, point):
            begin(ctx, value_in)
            ctx.value_flat, ctx.point_flat = flat(value_in, V), flat(point, P)
            return unflat(ctx, primal(ctx.value_flat, ctx.point_flat, stream=ctx.stream))

        def backward(ctx, grad_out):
            tau_bar, point_bar = vjp_native(ctx.value_flat, ctx.point_flat, flat(grad_out, P),
                                            stream=ctx.stream)
            return None, unflat(ctx, tau_bar), unflat(ctx, point_bar)

        def jvp(ctx, _value, dc, dp):
            return unflat(ctx, jvp_native(ctx.value_flat, ctx.point_flat, zeros_or(dc, ctx.value_flat, D),
                                          zeros_or(dp, ctx.value_flat, P), stream=ctx.stream))
    else:
        def forward(ctx, pv, pc, qv, qc):
            begin(ctx, pv)
            ctx.p_flat, ctx.q_flat = flat(pv, V), flat(qv, V)
            return unflat(ctx, primal(ctx.p_flat, ctx.q_flat, stream=ctx.stream))

        def backward(ctx, grad_r):
            dp, dq = vjp_native(ctx.p_flat, ctx.q_flat, flat(grad_r, D), stream=ctx.stream)
            return None, unflat(ctx, dp), None, unflat(ctx, dq)

        def jvp(ctx, _pv, dpc, _qv, dqc):
            return unflat(ctx, jvp_native(ctx.p_flat, ctx.q_flat, zeros_or(dpc, ctx.p_flat, D),
                                          zeros_or(dqc, ctx.p_flat, D), stream=ctx.stream))
    Impl.forward, Impl.backward, Impl.jvp = staticmethod(forward), staticmethod(backward), staticmethod(jvp)
    Impl.__name__ = f"_Cuda_{group}_{operation}_Impl"
    return Impl


_INTEGRATE_IMPLS: dict[tuple[str, bool], Any] = {}


def _integrate_impl(group: str, value):
    """The Function of `p.integrate(xi)` = `p @ exp(xi)`: both natives in one autograd node."""
    cuda = bool(getattr(value, "is_cuda", False))
    key = (group, cuda)
    if key not in _INTEGRATE_IMPLS:
        _INTEGRATE_IMPLS[key] = _make_integrate_impl(group, cuda)
    return _INTEGRATE_IMPLS[key]


def _make_integrate_impl(group: str, cuda: bool):
    V, D, _P, _log_name = _MANIFOLD_DIMS[group]
    natives = _cuda if cuda else _manifold
    suffix = "_cuda" if cuda else ""
    exp, exp_jvp, exp_vjp, compose, compose_jvp, compose_vjp = (
        getattr(natives, f"{group}_{name}{suffix}") for name in
        ("exp", "exp_jvp", "exp_vjp", "compose", "compose_jvp", "compose_vjp"))
    check = _check_cuda_manifold_tensor if cuda else _check_tensor

    if cuda:
        def call(ctx, function, *args):
            return function(*args, stream=ctx.stream)

        def flat(ctx, tensor, dims):
            return tensor.detach().contiguous().reshape(-1, dims)

        def unflat(ctx, result):
            return result.reshape(*ctx.batch_shape, result.shape[-1])

        def zeros(ctx, dims):
            return ctx.xi_native.new_zeros(ctx.xi_native.shape[0], dims)
    else:
        def call(ctx, function, *args):
            return function(*args)

        def flat(ctx, tensor, dims):
            return _flatten(tensor)[0]

        def unflat(ctx, result):
            return _unflatten(_require_torch(), result, ctx.batch_shape, ctx.dtype)

        def zeros(ctx, dims):
            return np.zeros((ctx.xi_native.shape[0], dims), dtype=ctx.xi_native.dtype)

    def forward(ctx, av, ac, xi):
        torch = _require_torch()
        check(torch, av, "p.value", V)
        check(torch, xi, "xi", D)
        if tuple(av.shape[:-1]) != tuple(xi.shape[:-1]):
            raise ValueError(f"p and xi must have the same batch shape; got {tuple(av.shape[:-1])} "
                             f"and {tuple(xi.shape[:-1])}")
        ctx.batch_shape, ctx.dtype = tuple(xi.shape[:-1]), xi.dtype
        if cuda:
            ctx.stream = _current_stream_handle(torch, xi.device.index)
        ctx.xi_native = flat(ctx, xi, D)
        ctx.step_native = call(ctx, exp, ctx.xi_native)
        value = unflat(ctx, call(ctx, compose, flat(ctx, av, V), ctx.step_native))
        ctx.mark_non_differentiable(value)
        return value, torch.empty_like(ac)

    def backward(ctx, _grad_value, grad_carrier):
        da, db = call(ctx, compose_vjp, ctx.step_native, flat(ctx, grad_carrier, D))
        return None, unflat(ctx, da), unflat(ctx, call(ctx, exp_vjp, ctx.xi_native, db))

    def jvp(ctx, _av, dac, dxi):
        da = zeros(ctx, D) if dac is None else flat(ctx, dac, D)
        db = zeros(ctx, D) if dxi is None else call(ctx, exp_jvp, ctx.xi_native, flat(ctx, dxi, D))
        return None, unflat(ctx, call(ctx, compose_jvp, ctx.step_native, da, db))

    class Impl:
        pass

    Impl.forward, Impl.backward, Impl.jvp = staticmethod(forward), staticmethod(backward), staticmethod(jvp)
    Impl.__name__ = f"_{'Cuda_' if cuda else ''}{group}_integrate_Impl"
    return Impl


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
        impl = _CudaExpImpl if getattr(xi, "is_cuda", False) else _ExpImpl
        value, carrier = _get_function(torch, impl).apply(xi)
        return SE3(value, carrier)

    @staticmethod
    def from_gram_schmidt(z) -> "SE3":
        """The 6D-rotation-plus-translation decoder: `z` is `(..., 9)`, the concatenated raw
        coordinates `(a, b, t)` a single `nn.Linear(in, 9)` head would emit. Degenerate when `a`
        is near zero, or `a` and `b` are nearly collinear (see `SE3::from_gram_schmidt`)."""
        torch = _require_torch()
        impl = _CudaGramSchmidtImpl if getattr(z, "is_cuda", False) else _GramSchmidtImpl
        value, carrier = _get_function(torch, impl).apply(z)
        return SE3(value, carrier)

    @staticmethod
    def from_value(value) -> "SE3":
        """A constant pose: no gradient flows through it (its carrier is an all-zero, non-leaf
        tensor, not connected to anything upstream)."""
        torch = _require_torch()
        _check_manifold_value(torch, value, "value", 7)
        return SE3(value, torch.zeros(*value.shape[:-1], 6, dtype=value.dtype, device=value.device))

    def compose(self, other: "SE3") -> "SE3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _cuda_or(_ComposeImpl, "se3", "compose", self.value)).apply(
            self.value, self.carrier, other.value, other.carrier)
        return SE3(value, carrier)

    __matmul__ = compose

    def integrate(self, xi) -> "SE3":
        """`self @ SE3.exp(xi)`, as one autograd node instead of two (the same values and
        gradients; `xi` has the batch shape of `self`)."""
        torch = _require_torch()
        value, carrier = _get_function(torch, _integrate_impl("se3", self.value)).apply(
            self.value, self.carrier, xi)
        return SE3(value, carrier)

    def inverse(self) -> "SE3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _cuda_or(_InverseImpl, "se3", "inverse", self.value)).apply(self.value, self.carrier)
        return SE3(value, carrier)

    def act(self, point):
        torch = _require_torch()
        return _get_function(torch, _cuda_or(_ActImpl, "se3", "act", self.value)).apply(self.value, self.carrier, point)


def log6(p: SE3, other: "SE3 | None" = None):
    """The SE(3) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (log6(p) == log6(p, identity)), the six-dimensional residual between two poses."""
    torch = _require_torch()
    if other is None:
        identity_value = torch.zeros_like(p.value)
        identity_value[..., 0] = 1.0
        other = SE3.from_value(identity_value)
    return _get_function(torch, _cuda_or(_Log6Impl, "se3", "log", p.value)).apply(p.value, p.carrier, other.value, other.carrier)


@dataclass(frozen=True, slots=True)
class SO3:
    """A differentiable SO(3) rotation: a `(..., 4)` quaternion value plus a `(..., 3)` autograd
    carrier -- the same carrier mechanism as `SE3`, with no translation. `.exp(xi)` is the
    exponential-coordinate decoder; `.compose`/`@`, `.inverse()` and `.act()` operate on `SO3`s;
    `log3()` is the SO(3) logarithm (3 numbers -- "log3"/"log6" is Pinocchio's own convention for
    SO(3) vs. SE(3), and the only place it applies here, since SO(3) is the rotation-only case)."""

    value: Any
    carrier: Any

    @staticmethod
    def exp(xi) -> "SO3":
        torch = _require_torch()
        impl = _CudaSO3ExpImpl if getattr(xi, "is_cuda", False) else _SO3ExpImpl
        value, carrier = _get_function(torch, impl).apply(xi)
        return SO3(value, carrier)

    @staticmethod
    def from_gram_schmidt(z) -> "SO3":
        """The 6D-rotation decoder: `z` is `(..., 6)`, the concatenated raw coordinates `(a, b)`
        a single `nn.Linear(in, 6)` head would emit. Degenerate when `a` is near zero, or `a` and
        `b` are nearly collinear (see `SO3::from_gram_schmidt`)."""
        torch = _require_torch()
        impl = _CudaSO3GramSchmidtImpl if getattr(z, "is_cuda", False) else _SO3GramSchmidtImpl
        value, carrier = _get_function(torch, impl).apply(z)
        return SO3(value, carrier)

    @staticmethod
    def from_value(value) -> "SO3":
        """A constant rotation: no gradient flows through it."""
        torch = _require_torch()
        _check_manifold_value(torch, value, "value", 4)
        return SO3(value, torch.zeros(*value.shape[:-1], 3, dtype=value.dtype, device=value.device))

    def compose(self, other: "SO3") -> "SO3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _cuda_or(_SO3ComposeImpl, "so3", "compose", self.value)).apply(
            self.value, self.carrier, other.value, other.carrier)
        return SO3(value, carrier)

    __matmul__ = compose

    def integrate(self, xi) -> "SO3":
        """`self @ SO3.exp(xi)`, as one autograd node instead of two (the same values and
        gradients; `xi` has the batch shape of `self`)."""
        torch = _require_torch()
        value, carrier = _get_function(torch, _integrate_impl("so3", self.value)).apply(
            self.value, self.carrier, xi)
        return SO3(value, carrier)

    def inverse(self) -> "SO3":
        torch = _require_torch()
        value, carrier = _get_function(torch, _cuda_or(_SO3InverseImpl, "so3", "inverse", self.value)).apply(self.value, self.carrier)
        return SO3(value, carrier)

    def act(self, point):
        torch = _require_torch()
        return _get_function(torch, _cuda_or(_SO3ActImpl, "so3", "act", self.value)).apply(self.value, self.carrier, point)


def log3(p: SO3, other: "SO3 | None" = None):
    """The SO(3) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (log3(p) == log3(p, identity)), the three-dimensional residual between two rotations."""
    torch = _require_torch()
    if other is None:
        identity_value = torch.zeros_like(p.value)
        identity_value[..., 0] = 1.0
        other = SO3.from_value(identity_value)
    return _get_function(torch, _cuda_or(_SO3Log3Impl, "so3", "log", p.value)).apply(p.value, p.carrier, other.value, other.carrier)


@dataclass(frozen=True, slots=True)
class SE2:
    """A differentiable SE(2) (planar) pose: a `(..., 3)` `(angle, translation[2])` value plus a
    `(..., 3)` angular-first `(angular, linear[2])` autograd carrier -- the same carrier mechanism
    as `SE3`, in the plane. `.exp(xi)` is the exponential-coordinate decoder; `.compose`/`@`,
    `.inverse()` and `.act()` operate on `SE2`s; `se2_log()` is the SE(2) logarithm."""

    value: Any
    carrier: Any

    @staticmethod
    def exp(xi) -> "SE2":
        torch = _require_torch()
        impl = _CudaSE2ExpImpl if getattr(xi, "is_cuda", False) else _SE2ExpImpl
        value, carrier = _get_function(torch, impl).apply(xi)
        return SE2(value, carrier)

    @staticmethod
    def from_gram_schmidt(z) -> "SE2":
        """The direction-plus-translation decoder: `z` is `(..., 4)`, the concatenated raw
        coordinates `(a, t)` a single `nn.Linear(in, 4)` head would emit. Degenerate only when
        `a` is near zero (see `SE2::from_gram_schmidt`)."""
        torch = _require_torch()
        impl = _CudaSE2GramSchmidtImpl if getattr(z, "is_cuda", False) else _SE2GramSchmidtImpl
        value, carrier = _get_function(torch, impl).apply(z)
        return SE2(value, carrier)

    @staticmethod
    def from_value(value) -> "SE2":
        """A constant pose: no gradient flows through it."""
        torch = _require_torch()
        _check_manifold_value(torch, value, "value", 3)
        return SE2(value, torch.zeros_like(value))

    def compose(self, other: "SE2") -> "SE2":
        torch = _require_torch()
        value, carrier = _get_function(torch, _cuda_or(_SE2ComposeImpl, "se2", "compose", self.value)).apply(
            self.value, self.carrier, other.value, other.carrier)
        return SE2(value, carrier)

    __matmul__ = compose

    def integrate(self, xi) -> "SE2":
        """`self @ SE2.exp(xi)`, as one autograd node instead of two (the same values and
        gradients; `xi` has the batch shape of `self`)."""
        torch = _require_torch()
        value, carrier = _get_function(torch, _integrate_impl("se2", self.value)).apply(
            self.value, self.carrier, xi)
        return SE2(value, carrier)

    def inverse(self) -> "SE2":
        torch = _require_torch()
        value, carrier = _get_function(torch, _cuda_or(_SE2InverseImpl, "se2", "inverse", self.value)).apply(self.value, self.carrier)
        return SE2(value, carrier)

    def act(self, point):
        torch = _require_torch()
        return _get_function(torch, _cuda_or(_SE2ActImpl, "se2", "act", self.value)).apply(self.value, self.carrier, point)


def se2_log(p: SE2, other: "SE2 | None" = None):
    """The SE(2) logarithm of p; with `other`, the relative logarithm log(other^-1 p) instead
    (se2_log(p) == se2_log(p, identity)), the three-dimensional residual between two poses."""
    torch = _require_torch()
    if other is None:
        other = SE2.from_value(torch.zeros_like(p.value))
    return _get_function(torch, _cuda_or(_SE2LogImpl, "se2", "log", p.value)).apply(p.value, p.carrier, other.value, other.carrier)


# ============================================================================================
# Dynamics: aba, rnea, mass_matvec, inverse_mass_matvec, and the Configuration type that
# removes the ambient-vs-tangent bookkeeping from q.
# ============================================================================================

_WORKSPACE_CACHE: dict[tuple[int, int, int], tuple[Any, Any]] = {}


# The context of every dynamics call whose graph is alive. A result tensor still alive at exit, such
# as a module-level one, keeps its graph: PyTorch never frees it, so the context's references to the
# native objects would outlive the interpreter, and nanobind would report them as leaks.
_LIVE_CONTEXTS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _clear_workspace_cache() -> None:
    import gc
    for context in list(_LIVE_CONTEXTS):
        for name in ("model", "workspace", "device_model", "cuda_batch", "external_batch"):
            context.__dict__.pop(name, None)
    _WORKSPACE_CACHE.clear()
    gc.collect()


atexit.register(_clear_workspace_cache)


def _is_float32(model: Any) -> bool:
    return type(model).__name__ == "Model32"


def _workspace(model: Any, batch_size: int, threads: Any):
    """The cached workspace for `threads`, or the caller's own when `threads` is one (the
    `workspace=` of the dynamics ops, passed in its place: every argument of a custom Function
    needs a gradient slot in backward, so this adds none)."""
    if not isinstance(threads, int):
        _check_workspace(threads, (_batch.BatchWorkspace, _batch.BatchWorkspace32), model,
                         batch_size, "a CPU call needs a make_workspace(device='cpu') workspace")
        return threads
    team = _thread_team(_require_torch()) if threads == 0 else None
    # A team of N and a pool of N are different workspaces, so a team's key is negative.
    key = (id(model), batch_size, threads if team is None else -team[1])
    cached = _WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0] is model:
        return cached[1]
    _release_unused_workspaces()
    workspace = _new_workspace(model, batch_size, threads, team)
    _WORKSPACE_CACHE[key] = (model, workspace)
    return workspace


def _new_workspace(model: Any, batch_size: int, threads: int, team: "tuple[int, int] | None"):
    workspace_type = _batch.BatchWorkspace32 if _is_float32(model) else _batch.BatchWorkspace
    if team is None:
        return workspace_type(model, batch_size, threads=threads)
    return workspace_type(model, batch_size, threads=team[1], openmp_parallel=team[0])


_OPENMP_PARALLEL: "tuple[int | None, str] | None" = None


def _find_openmp_parallel(torch) -> "tuple[int | None, str]":
    """The `GOMP_parallel` PyTorch itself runs on, or None and why not. Looking the symbol up
    through libtorch searches libtorch's own dependencies, so another OpenMP runtime loaded into
    this process by some other package cannot be picked by mistake."""
    if "parallel backend: OpenMP" not in torch.__config__.parallel_info():
        return None, "this PyTorch does not use OpenMP"
    directory = Path(torch.__file__).parent / "lib"
    libraries = sorted(directory.glob("libtorch_cpu.*")) + sorted(directory.glob("libtorch.*"))
    if not libraries:
        return None, f"no libtorch found in {directory}"
    for library in libraries:
        try:
            parallel = ctypes.CDLL(str(library)).GOMP_parallel
        except (OSError, AttributeError):
            continue
        return ctypes.cast(parallel, ctypes.c_void_p).value, ""
    return None, f"{libraries[0].name} does not reach a GOMP_parallel"


def _thread_team(torch) -> "tuple[int, int] | None":
    """What `threads=0` runs on: (the GOMP_parallel of PyTorch, its thread count). None, after
    one warning per process, when PyTorch's threads cannot be used."""
    global _OPENMP_PARALLEL
    if _OPENMP_PARALLEL is None:
        _OPENMP_PARALLEL = _find_openmp_parallel(torch)
        if _OPENMP_PARALLEL[0] is None:
            warnings.warn(
                f"articulus.torch cannot run on PyTorch's threads ({_OPENMP_PARALLEL[1]}), so "
                "threads=0 uses a thread pool of its own, which can compete with PyTorch's "
                "threads and slow both down; see 'PyTorch's threads' in docs/python.md",
                RuntimeWarning, stacklevel=2)
    parallel = _OPENMP_PARALLEL[0]
    return None if parallel is None else (parallel, torch.get_num_threads())


# The CUDA counterpart of _WORKSPACE_CACHE/_workspace: same shape (a plain dict, cleared eagerly
# via atexit, looked up fresh inside every _Cuda*Impl.forward rather than closed over at class-
# definition time) to avoid repeating the nanobind refcount-leak hazard this exact caching
# pattern already hit once at script scope (see examples/python/16_pytorch_policy_training.py's
# main()-wrapping fix). Keyed by device index too, in addition to the CPU key's (model,
# batch_size, threads): a `cu.Batch` is built against one CUDA device and must not be reused
# across devices.
_CUDA_WORKSPACE_CACHE: dict[tuple[int, int, int, int], tuple[Any, Any, Any]] = {}


def _clear_cuda_workspace_cache() -> None:
    import gc
    _CUDA_WORKSPACE_CACHE.clear()
    gc.collect()


atexit.register(_clear_cuda_workspace_cache)


def _check_workspace(workspace: Any, types: tuple, model: Any, batch_size: int,
                     wrong_type: str) -> None:
    if not isinstance(workspace, types):
        raise TypeError(f"{wrong_type}; got {type(workspace).__name__}")
    if not workspace.uses_model(model):
        raise ValueError("workspace was built for another model")
    if workspace.batch_size != batch_size:
        raise ValueError(
            f"workspace has {workspace.batch_size} robots, but the tensors have {batch_size}")


def _cuda_workspace(model: Any, batch_size: int, threads_per_block: Any, device_index: int):
    """See `_workspace`: `threads_per_block` may be the caller's own `cu.Batch`."""
    if not isinstance(threads_per_block, int):
        _check_workspace(threads_per_block, (_cuda.Batch, _cuda.Batch32), model, batch_size,
                         "a CUDA call needs a make_workspace(device='cuda') workspace")
        if threads_per_block.device_index != device_index:
            raise ValueError(f"workspace is on CUDA device {threads_per_block.device_index}, "
                             f"but the tensors are on {device_index}")
        return None, threads_per_block
    key = (id(model), batch_size, threads_per_block, device_index)
    cached = _CUDA_WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0] is model:
        return cached[1], cached[2]
    _release_unused_workspaces()
    torch = _require_torch()
    device_model_type = _cuda.DeviceModel32 if _is_float32(model) else _cuda.DeviceModel
    batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
    # DeviceModel/Batch each record whatever CUDA's "current device" is at construction time
    # (PyDeviceModel's own device_id, in python/src/cuda.cpp) and allocate there; torch.cuda.device
    # makes that `device_index`, so a cache entry for device N actually lives on device N even on
    # a multi-GPU box, regardless of what the caller's ambient current device happened to be.
    with torch.cuda.device(device_index):
        device_model = device_model_type(model)
        cuda_batch = batch_type(device_model, model, batch_size, threads_per_block)
    _CUDA_WORKSPACE_CACHE[key] = (model, device_model, cuda_batch)
    return device_model, cuda_batch


def _unreferenced(entries) -> set:
    """The ids of the objects in `entries`, an iterator of (object, references the caches hold
    to it) pairs, that nothing but the caches holds. An iterator, not a list: a list of the pairs
    would hold every object once more."""
    held: dict[int, list] = {}
    item = None
    for item, references in entries:
        held.setdefault(id(item), [item, 0])[1] += references
    del item
    # Beyond the caches' own references: `held`'s list and getrefcount's argument.
    return {item_id for item_id, record in held.items()
            if sys.getrefcount(record[0]) - 2 <= record[1]}


def _release_unused_workspaces() -> None:
    """Drop the cached workspaces of every model, and the contact batches of every contact set,
    that nothing but the caches holds any more.

    An entry holds its model twice: in the entry itself, and through its workspace (a
    `BatchWorkspace` or `cu.Batch` keeps its model alive), so a dropped model could never be
    collected while the caches hold its workspaces, and a process that keeps loading models,
    one per experiment or per benchmark cell, would fill the host or device memory with them.
    A model whose reference count is exactly what the caches account for is held by nothing
    else. Dropping an entry is always safe: a graph still using its workspace holds the
    workspace, which keeps the model alive. Run on every cache miss, before building the new
    workspace, so a run that alternates between models finds the old ones gone."""
    models = _unreferenced(itertools.chain(
        ((entry[0], 2) for cache in (_WORKSPACE_CACHE, _CUDA_WORKSPACE_CACHE, _CUDA_CONTACT_CACHE)
         for entry in cache.values()),
        ((entry[0], 1) for entry in _LAYOUT_CACHE.values())))
    contact_sets = _unreferenced((entry[1], 1) for entry in _CUDA_CONTACT_CACHE.values())
    for cache in (_WORKSPACE_CACHE, _CUDA_WORKSPACE_CACHE):
        for key in [key for key in cache if key[0] in models]:
            del cache[key]
    for key in [key for key in _LAYOUT_CACHE if key in models]:
        del _LAYOUT_CACHE[key]
    for key in [key for key in _CUDA_CONTACT_CACHE if key[0] in models or key[1] in contact_sets]:
        del _CUDA_CONTACT_CACHE[key]


def _current_stream_handle(torch, device_index: int) -> int:
    return torch.cuda.current_stream(device_index).cuda_stream


def _host_array(tensor) -> np.ndarray:
    """The memory of a (batch, dims) CPU tensor, which the robot-major algorithms read in place."""
    if tensor.ndim != 2:
        raise ValueError(
            f"expected a (batch, dims) tensor for the dynamics; got shape {tuple(tensor.shape)}")
    return tensor.detach().numpy()


def _gradient(torch, ctx: Any, index: int, array: np.ndarray) -> "_torch_module.Tensor | None":
    """The gradient of input `index` of a CPU dynamics function, None when it is not needed."""
    if not ctx.needs_input_grad[index]:
        return None
    result = torch.from_numpy(array)
    return result if result.dtype == ctx.dtype else result.to(dtype=ctx.dtype)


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
    """What `Configuration` needs from a model, read once per model: `bodies` is
    [(body, kind, q_offset, nq_i, v_offset, nv_i), ...], one entry per body that owns coordinates
    (skipping fixed and mimic bodies, whose q_index is -1), and `segments` the blocks of
    `Configuration.from_blocks`: [(wrapper or None, q_offset, nq, v_offset, nv), ...], each
    manifold joint on its own and each run of consecutive trivial joints merged."""

    bodies: tuple
    segments: tuple
    names: tuple
    requires_configuration: bool


# id(model) -> (model, layout); entries are released with the model's workspaces (see
# _release_unused_workspaces).
_LAYOUT_CACHE: dict[int, tuple[Any, _Layout]] = {}
atexit.register(_LAYOUT_CACHE.clear)


def _model_layout(model: Any) -> _Layout:
    cached = _LAYOUT_CACHE.get(id(model))
    if cached is not None and cached[0] is model:
        return cached[1]
    kinds = list(model.joint_kinds)
    q_index = list(model.q_index)
    v_index = list(model.v_index)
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
                     any(kind in _MANIFOLD_JOINT_KINDS for kind in kinds))
    _LAYOUT_CACHE[id(model)] = (model, layout)
    return layout


class Configuration:
    """A model's configuration `q`, assembled from per-body blocks without the caller doing any
    ambient-vs-tangent bookkeeping: an `se3`/`so3`/`se2` joint's block is an `SE3`/`SO3`/`SE2`
    (so its carrier threads back into whatever produced it); every other joint kind takes a
    plain `(batch, nv_i)` tensor (ambient and tangent coincide 1:1 for all of them).

    ```python
    config = Configuration(model)
    config[0] = at.SE3.exp(xi)          # body 0: an se3 (floating-base) joint
    config[1] = angle                   # body 1: a revolute joint, plain (batch, 1) tensor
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

    __slots__ = ("model", "_layout", "_values", "_parts", "_checked")

    def __init__(self, model: Any):
        self.model = model
        self._layout = _model_layout(model)
        # Per-body blocks, or (values, carriers): the tensors whose concatenations are q's value
        # and carrier, one pair per block of from_blocks, or a single assembled pair.
        self._values: "dict[int, Any] | None" = {}
        self._parts: "tuple[tuple, tuple] | None" = None
        self._checked = False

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


def _requires_configuration(model: Any) -> bool:
    return _model_layout(model).requires_configuration


def _assemble_configuration(model: Any, q: "Configuration") -> tuple[Any, Any]:
    """`Configuration`'s own model-check + `.assemble()`, shared by `_resolve_q`'s CPU branch and
    the CUDA-with-Configuration branch below. `assemble()`'s own `(value, carrier)` are CPU
    tensors unless every one of `q`'s blocks happens to already be CUDA (e.g. every manifold
    block built via `SE3.exp`/`SO3.exp`/`SE2.exp`/`.from_gram_schmidt` on a CUDA input, and every
    trivial block already a CUDA tensor) -- `torch.cat` of CUDA tensors stays CUDA, so there is
    nothing special to do here; the CUDA dispatch below (`_CudaConfiguration*Impl`) already
    treats an already-CUDA `q_value`/`q_carrier` as a genuine zero-copy fast path, not just the
    bounded `q`/`q_bar` round trip the mixed CPU-manifold/CUDA-companion case still pays."""
    if q.model is not model:
        raise ValueError("q's Configuration was built for a different model")
    value, carrier = q.assemble()
    if value.ndim != 2:
        raise ValueError(f"Configuration's blocks must be (batch, dims); got batch shape "
            f"{tuple(value.shape[:-1])}")
    return value, carrier


def _resolve_q(model: Any, q: Any) -> tuple[Any, Any]:
    if isinstance(q, Configuration):
        return _assemble_configuration(model, q)
    if _requires_configuration(model):
        raise TypeError(
            "this model has an so3/se2/se3 joint; q must be an articulus.torch.Configuration, "
            "not a plain tensor (a plain tensor would silently give the wrong gradient for that "
            "joint)")
    torch = _require_torch()
    _check_tensor(torch, q, "q", model.nv)
    if q.ndim != 2:
        raise ValueError(f"q must be (batch, nv); got shape {tuple(q.shape)}")
    return q, q


def _use_cuda_dynamics(model: Any, q: Any, *companions: Any) -> "int | None":
    """Decide CPU-vs-CUDA dispatch for one of the four dynamics ops: `None` for the CPU path, or
    the CUDA device index to dispatch to. `companions` are the call's other tensor arguments
    (v/tau for aba, v/a for rnea, x for mass_matvec/inverse_mass_matvec) -- never `q` itself when
    `q` is a `Configuration`: `Configuration.assemble()`'s value/carrier are CPU unless every one
    of `q`'s own blocks happens to already be CUDA (see `_assemble_configuration`'s docstring),
    so `q`'s own device cannot be inspected *before* assembling it the way a plain tensor's can
    -- the dispatch decision here is still made from the companions, and whatever device
    `assemble()` actually produces is handled downstream (`_CudaConfiguration*Impl` treats an
    already-CUDA `q_value` as a zero-copy fast path, a CPU one as the bounded round-trip path):

    - plain tensor `q`: CUDA iff `q.is_cuda`, device = `q`'s own (as before this function
      returned a bool). Raises `TypeError` up front if the model needs a `Configuration`
      (regardless of device -- a plain tensor is structurally wrong for such a model's gradient
      either way, not something only CUDA used to reject).
    - `Configuration`: CUDA iff any companion is a CUDA tensor, device = that companion's own;
      `None` (today's CPU path, unchanged) iff every companion is CPU.
    """
    if not isinstance(q, Configuration) and _requires_configuration(model):
        raise TypeError(
            "this model has an so3/se2/se3 joint; q must be an articulus.torch.Configuration, "
            "not a plain tensor (a plain tensor would silently give the wrong gradient for that "
            "joint)")
    if isinstance(q, Configuration):
        for companion in companions:
            if getattr(companion, "is_cuda", False):
                return companion.device.index
        return None
    return q.device.index if getattr(q, "is_cuda", False) else None


def _check_cuda_companions(
        torch, device: Any, *tensors_and_names: tuple[Any, str], nv: int) -> None:
    """Shape/device checks shared by every dynamics op's CUDA branch: every `(tensor, name)` in
    `tensors_and_names` must be a (batch, nv) CUDA tensor on `device` (the device
    `_use_cuda_dynamics` already decided on -- a plain tensor `q`'s own device, or a
    `Configuration`'s CUDA companion's device, since a `Configuration` itself has none)."""
    for tensor, name in tensors_and_names:
        _check_cuda_tensor(torch, tensor, name, nv)
        if tensor.device != device:
            raise ValueError(f"{name} must be on CUDA device {device}, like the rest of this call")


def _tracks_parameters(impl):
    """Makes `backward` refuse to run once the workspace's per-robot parameters changed since
    `forward`: it would otherwise silently differentiate through the new values."""
    forward, backward = impl.forward, impl.backward

    def workspace_of(ctx):
        return ctx.workspace if hasattr(ctx, "workspace") else ctx.cuda_batch

    def tracked_forward(ctx, *args):
        result = forward(ctx, *args)
        ctx.parameter_version = workspace_of(ctx).parameter_version
        _LIVE_CONTEXTS.add(ctx)
        return result

    def tracked_backward(ctx, *grads):
        if workspace_of(ctx).parameter_version != ctx.parameter_version:
            raise RuntimeError(
                "the workspace's per-robot parameters changed between forward and backward; "
                "run backward before uploading new ones")
        return backward(ctx, *grads)

    impl.forward = staticmethod(tracked_forward)
    impl.backward = staticmethod(tracked_backward)
    return impl


@_tracks_parameters
class _AbaImpl:
    """q is (value, carrier): value is this model's full ambient q (plain data, used for the
    native call); carrier is the full tangent-shaped q whose gradient -- aba_vjp's own q_bar,
    unchanged -- is handed straight back to it, exactly like SE3's own carrier."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, model, threads):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        _check_tensor(torch, tau, "tau", model.nv)
        ctx.model = model
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype = v.dtype
        ctx.save_for_backward(q_value, v, tau)
        ctx.save_for_forward(q_value, v, tau)
        a = _batch._aba_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(v), _host_array(tau))
        return torch.from_numpy(a).to(dtype=v.dtype)

    @staticmethod
    def backward(ctx, grad_a):
        torch = _require_torch()
        q_value, v, tau = ctx.saved_tensors
        _, tau_bar, q_bar, v_bar = _batch._aba_vjp_robot_major(ctx.workspace, _host_array(q_value),
            _host_array(v), _host_array(tau), _host_array(grad_a))
        return (
            None,
            _gradient(torch, ctx, 1, q_bar),
            _gradient(torch, ctx, 2, v_bar),
            _gradient(torch, ctx, 3, tau_bar),
            None, None,
        )


@_tracks_parameters
class _CudaAbaImpl:
    """The CUDA counterpart of _AbaImpl: q/v/tau are plain CUDA (batch, nv) tensors. Nothing here keeps the
    cached cu.Batch's own device buffers alive across forward/backward by relying on them still
    holding forward's values: q/v/tau are saved and re-uploaded in backward, because the cached
    batch is shared scratch another forward() call may have overwritten by the time backward()
    runs (e.g. several graphs kept alive before any of them call .backward())."""

    @staticmethod
    def forward(ctx, q, v, tau, model, threads_per_block):
        torch = _require_torch()
        _check_cuda_tensor(torch, v, "v", model.nv)
        _check_cuda_tensor(torch, tau, "tau", model.nv)
        device_index = q.device.index
        ctx.device_index = device_index
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, v.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        q_c, v_c, tau_c = q.contiguous(), v.contiguous(), tau.contiguous()
        ctx.save_for_backward(q_c, v_c, tau_c)
        ctx.save_for_forward(q_c, v_c, tau_c)
        ctx.cuda_batch.upload_cuda(q=q_c, v=v_c, tau=tau_c, stream=stream)
        return _cuda.aba_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_a):
        torch = _require_torch()
        q_c, v_c, tau_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=q_c, v=v_c, tau=tau_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(a_bar=grad_a.contiguous(), stream=stream)
        _, tau_bar, q_bar, v_bar = _cuda.aba_vjp_cuda(ctx.cuda_batch, stream=stream)
        return q_bar, v_bar, tau_bar, None, None


@_tracks_parameters
class _CudaConfigurationAbaImpl:
    """The Configuration-on-CUDA counterpart of _AbaImpl/_CudaAbaImpl: q_value/q_carrier are the
    Configuration's own assembled blocks -- CPU if any block was built on the CPU
    (SE3.exp etc. given a CPU xi), but already CUDA if every block happened to be CUDA (SE3
    .exp given a CUDA xi, or a plain CUDA tensor for a trivial joint) -- `torch.cat` of CUDA
    tensors stays CUDA, so `Configuration.assemble()` needs no special-casing for this; v/tau are
    CUDA either way. At most one copy each way across the CPU/GPU boundary per call, never two:
    forward's `.to(device=v.device)` is a documented no-op when q_value is already on that device
    (the all-CUDA case), so it only actually uploads when q_value started on CPU; either way the
    result (ctx.q_cuda) is kept alive for backward to reuse directly -- backward never converts
    q_value from CPU again. The cached cu.Batch's own scratch buffers are still re-uploaded into
    every call (forward AND backward), exactly like _CudaAbaImpl, because that cache is
    shared/reusable scratch another forward() call may have overwritten by the time backward()
    runs -- but since the *source* of that re-upload is now the saved, already-CUDA
    ctx.q_cuda/v/tau, it is a device-to-device copy, not a second host round trip. The dynamics'
    own q_bar must become q_carrier's gradient, so it has to match q_carrier's own device exactly
    (PyTorch's autograd rejects a mismatched-device gradient outright) -- downloaded to CPU in
    backward only when q_value started there; left on the GPU, untouched, when q_value was
    already CUDA (ctx.q_value_was_cuda). v/tau/a never cross the host boundary at all, exactly
    like the plain-tensor CUDA path."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, model, threads_per_block, device_index):
        torch = _require_torch()
        _check_cuda_tensor(torch, v, "v", model.nv)
        _check_cuda_tensor(torch, tau, "tau", model.nv)
        ctx.device_index = device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, v.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        v_c, tau_c = v.contiguous(), tau.contiguous()
        ctx.save_for_backward(v_c, tau_c)
        ctx.save_for_forward(v_c, tau_c)
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, tau=tau_c, stream=stream)
        return _cuda.aba_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_a):
        torch = _require_torch()
        v_c, tau_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, tau=tau_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(a_bar=grad_a.contiguous(), stream=stream)
        _, tau_bar, q_bar_cuda, v_bar = _cuda.aba_vjp_cuda(ctx.cuda_batch, stream=stream)
        q_bar = q_bar_cuda if ctx.q_value_was_cuda else q_bar_cuda.cpu()
        return None, q_bar, v_bar, tau_bar, None, None, None


def _rotation_to_quaternion(torch, rotation):
    """(..., 3, 3) rotation matrices to (..., 4) quaternions (w, x, y, z), w >= 0, from whichever
    of the four components is largest."""
    m00, m01, m02 = rotation[..., 0, 0], rotation[..., 0, 1], rotation[..., 0, 2]
    m10, m11, m12 = rotation[..., 1, 0], rotation[..., 1, 1], rotation[..., 1, 2]
    m20, m21, m22 = rotation[..., 2, 0], rotation[..., 2, 1], rotation[..., 2, 2]
    candidates = torch.stack([
        torch.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], dim=-1),
    ], dim=-2)
    best = torch.stack([candidates[..., i, i] for i in range(4)], dim=-1).argmax(dim=-1)
    index = best[..., None, None].expand(*best.shape, 1, 4)
    quaternion = candidates.gather(-2, index).squeeze(-2)
    quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    return torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)


# ---- motions in a reference frame -----------------------------------------------------------------
# The native frame kinematics and Jacobians express a local motion m = (w, u) of a frame with
# placement (R, p) as (R w, R u) for LOCAL_WORLD_ALIGNED, plus p x R w on the linear part for WORLD
# (express_motion). The derivatives of the expressed motion are those of m (the native local ones)
# and of the placement, whose tangent is the frame's body twist xi: dR = R [xi_angular]x and
# dp = R xi_linear. Every array is (..., 6) (or (..., 3, 3) and (..., 3) for R and p), broadcasting.
def _rotate(rotation, vector):
    return (rotation @ vector[..., None])[..., 0]


def _cross(torch, a, b):
    a, b = torch.broadcast_tensors(a, b)
    return torch.cross(a, b, dim=-1)


def _local_motion(torch, reference, rotation, translation, motion):
    """The local motion whose expression in `reference` is `motion`."""
    transpose = rotation.transpose(-1, -2)
    angular, linear = motion[..., :3], motion[..., 3:]
    if reference == ReferenceFrame.WORLD:
        linear = linear - _cross(torch, translation, angular)
    return torch.cat([_rotate(transpose, angular), _rotate(transpose, linear)], dim=-1)


def _expressed_tangent(torch, reference, rotation, translation, local, local_tangent, twist):
    """The tangent of the expressed motion, from the local one, its tangent and the twist."""
    turn = twist[..., :3]
    d_angular = _rotate(rotation, _cross(torch, turn, local[..., :3]) + local_tangent[..., :3])
    d_linear = _rotate(rotation, _cross(torch, turn, local[..., 3:]) + local_tangent[..., 3:])
    if reference == ReferenceFrame.WORLD:
        d_linear = (d_linear + _cross(torch, _rotate(rotation, twist[..., 3:]),
                                      _rotate(rotation, local[..., :3]))
                    + _cross(torch, translation, d_angular))
    return torch.cat([d_angular, d_linear], dim=-1)


def _expressed_cotangent(torch, reference, rotation, translation, local, grad):
    """(local_bar, rotation_bar, translation_bar) for the cotangent `grad` of the expressed motion,
    each the shape of local, rotation (broadcast to local's batch) and translation."""
    grad_angular, grad_linear = grad[..., :3], grad[..., 3:]
    translation_bar = None
    if reference == ReferenceFrame.WORLD:
        # linear += p x u with u = R w.
        grad_angular = grad_angular + _cross(torch, grad_linear, translation)
        translation_bar = _cross(torch, _rotate(rotation, local[..., :3]), grad_linear)
    transpose = rotation.transpose(-1, -2)
    local_bar = torch.cat([_rotate(transpose, grad_angular), _rotate(transpose, grad_linear)],
                          dim=-1)
    rotation_bar = (grad_angular[..., :, None] * local[..., None, :3]
                    + grad_linear[..., :, None] * local[..., None, 3:])
    return local_bar, rotation_bar, translation_bar


def _twist_cotangent(torch, rotation, rotation_bar, translation_bar):
    """The body twist's cotangent of a placement's cotangents (either may be None): a
    perturbation (theta, u) of the twist moves R by R [theta]x and p by R u."""
    parts = []
    if rotation_bar is not None:
        m = rotation.transpose(-1, -2) @ rotation_bar
        parts.append(torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                                  m[..., 1, 0] - m[..., 0, 1]], dim=-1))
    else:
        parts.append(torch.zeros_like(rotation[..., 0]))
    if translation_bar is not None:
        parts.append(_rotate(rotation.transpose(-1, -2), translation_bar))
    else:
        parts.append(torch.zeros_like(rotation[..., 0]))
    return torch.cat(parts, dim=-1)


def _frame_outputs(torch, ctx, outputs, batch, count, pose, velocity, acceleration):
    """The tensors of a frame call, from the native (batch, frames * entries) arrays."""
    results = []
    if "se3" in outputs or "placement" in outputs:
        entries = pose.reshape(batch, count, 12)
        rotation, translation = entries[..., :9].reshape(batch, count, 3, 3), entries[..., 9:]
        ctx.rotation = rotation
    if "se3" in outputs:
        value = torch.cat([_rotation_to_quaternion(torch, rotation), translation], dim=-1)
        ctx.mark_non_differentiable(value)
        results += [value, torch.empty_like(value[..., :6])]
    if "placement" in outputs:
        # Contiguous, as their tangents are (forward mode needs the layouts to match).
        results += [rotation.contiguous(), translation.contiguous()]
    if "velocity" in outputs:
        results.append(velocity.reshape(batch, count, 6))
    if "acceleration" in outputs:
        results.append(acceleration.reshape(batch, count, 6))
    return tuple(results)


def _frame_cotangents(torch, ctx, outputs, grads):
    """(pose_bar, velocity_bar, acceleration_bar), each flat (batch, frames * 6) or None, from the
    gradients of a frame call's outputs."""
    grads = list(grads)
    batch, count = ctx.frame_batch, len(ctx.frames)
    pose_bar = None

    def add(term):
        nonlocal pose_bar
        pose_bar = term if pose_bar is None else pose_bar + term
    if "se3" in outputs:
        grads.pop(0)
        carrier = grads.pop(0)
        if carrier is not None:
            add(carrier.reshape(batch, count, 6))
    if "placement" in outputs:
        rotation_bar, translation_bar = grads.pop(0), grads.pop(0)
        if rotation_bar is not None or translation_bar is not None:
            add(_twist_cotangent(torch, ctx.rotation, rotation_bar, translation_bar))
    velocity_bar = grads.pop(0) if "velocity" in outputs else None
    acceleration_bar = grads.pop(0) if "acceleration" in outputs else None
    if ctx.reference != ReferenceFrame.LOCAL:
        # The motions' cotangents are of their expressions: the local ones' and the placement's.
        locals_bar = []
        for bar, local in zip((velocity_bar, acceleration_bar), _local_motions(torch, ctx)):
            if bar is None:
                locals_bar.append(None)
                continue
            local_bar, rotation_bar, translation_bar = _expressed_cotangent(
                torch, ctx.reference, ctx.reference_rotation, ctx.reference_translation, local,
                bar.reshape(batch, count, 6))
            add(_twist_cotangent(torch, ctx.reference_rotation, rotation_bar, translation_bar))
            locals_bar.append(local_bar)
        velocity_bar, acceleration_bar = locals_bar
    flat = [None if bar is None else bar.reshape(batch, count * 6).contiguous()
            for bar in (pose_bar, velocity_bar, acceleration_bar)]
    return tuple(flat)


def _frame_tangents(torch, ctx, outputs, pose_tangent, velocity_tangent, acceleration_tangent):
    """The tangents of a frame call's outputs, from the native flat arrays."""
    batch, count = ctx.frame_batch, len(ctx.frames)
    results = []
    twist = pose_tangent.reshape(batch, count, 6)
    if "se3" in outputs:
        results += [None, twist]
    if "placement" in outputs:
        angular, linear = twist[..., :3], twist[..., 3:]
        x, y, z = angular[..., 0], angular[..., 1], angular[..., 2]
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(batch, count, 3, 3)
        results += [ctx.rotation @ skew, (ctx.rotation @ linear[..., None])[..., 0]]
    locals_ = (None, None) if ctx.reference == ReferenceFrame.LOCAL else _local_motions(torch, ctx)
    for name, tangent, local in (("velocity", velocity_tangent, locals_[0]),
                                 ("acceleration", acceleration_tangent, locals_[1])):
        if name not in outputs:
            continue
        tangent = tangent.reshape(batch, count, 6)
        if ctx.reference != ReferenceFrame.LOCAL:
            tangent = _expressed_tangent(torch, ctx.reference, ctx.reference_rotation,
                                         ctx.reference_translation, local, tangent, twist)
        results.append(tangent)
    return tuple(results)


def _keep_reference(torch, ctx, reference, batch, count, pose, velocity, acceleration):
    """For a reference other than LOCAL, keep what the derivatives need: the frames' placements
    and the native (expressed) motions, whose local ones _local_motions recovers when asked."""
    ctx.reference = reference
    if reference == ReferenceFrame.LOCAL:
        return
    entries = pose.reshape(batch, count, 12)
    ctx.reference_rotation = entries[..., :9].reshape(batch, count, 3, 3)
    ctx.reference_translation = entries[..., 9:]
    ctx.expressed = [None if motion is None else motion.reshape(batch, count, 6)
                     for motion in (velocity, acceleration)]


def _local_motions(torch, ctx):
    """The local velocity and acceleration (or None) of a call in a reference."""
    return [None if motion is None else _local_motion(
        torch, ctx.reference, ctx.reference_rotation, ctx.reference_translation, motion)
        for motion in ctx.expressed]


def _as_array(tensor):
    return None if tensor is None else _host_array(tensor)


@_tracks_parameters
class _FrameKinematicsImpl:
    """The frames' poses, velocities and accelerations, with analytical derivatives. `outputs` picks
    what is returned, in this order: "se3" (value, carrier), "placement" (R, t), "velocity",
    "acceleration"."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, threads, frames, outputs, reference):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.workspace = _workspace(model, batch, threads)
        ctx.dtype = q_value.dtype
        ctx.nv = model.nv
        ctx.frames, ctx.outputs, ctx.frame_batch = frames, outputs, batch
        ctx.has_v, ctx.has_a = v is not None, a is not None
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*[x for x in (q_value, v, a) if x is not None])
        ctx.save_for_forward(*[x for x in (q_value, v, a) if x is not None])
        pose, velocity, acceleration = _batch._frame_kinematics_robot_major(
            ctx.workspace, _host_array(q_value), frames, v=_as_array(v), a=_as_array(a),
            reference=reference)
        convert = lambda array: None if array is None else torch.from_numpy(array).to(dtype=ctx.dtype)
        pose, velocity, acceleration = convert(pose), convert(velocity), convert(acceleration)
        _keep_reference(torch, ctx, reference, batch, len(frames), pose, velocity, acceleration)
        return _frame_outputs(torch, ctx, outputs, batch, len(frames), pose, velocity,
                              acceleration)

    @staticmethod
    def _saved(ctx, saved):
        saved = list(saved)
        q_value = saved.pop(0)
        v = saved.pop(0) if ctx.has_v else None
        a = saved.pop(0) if ctx.has_a else None
        return q_value, v, a

    @staticmethod
    def backward(ctx, *grads):
        torch = _require_torch()
        q_value, v, a = _FrameKinematicsImpl_saved(ctx, ctx.saved_tensors)
        pose_bar, velocity_bar, acceleration_bar = _frame_cotangents(torch, ctx, ctx.outputs, grads)
        q_bar, v_bar, a_bar = _batch._frame_kinematics_vjp_robot_major(
            ctx.workspace, _host_array(q_value), ctx.frames, pose_bar=_as_array(pose_bar),
            velocity_bar=_as_array(velocity_bar), acceleration_bar=_as_array(acceleration_bar),
            v=_as_array(v), a=_as_array(a))
        return (None, _gradient(torch, ctx, 1, q_bar),
                _gradient(torch, ctx, 2, v_bar) if ctx.has_v else None,
                _gradient(torch, ctx, 3, a_bar) if ctx.has_a else None,
                None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        q_value, v, a = _FrameKinematicsImpl_saved(ctx, ctx.saved_tensors)
        zeros = lambda tensor, tangent: tangent if tangent is not None else torch.zeros_like(tensor)
        dq = dq if dq is not None else torch.zeros(ctx.frame_batch, ctx.nv, dtype=ctx.dtype)
        dv = None if v is None else zeros(v, dv)
        pose_t, velocity_t, acceleration_t = _batch._frame_kinematics_jvp_robot_major(
            ctx.workspace, _host_array(q_value), ctx.frames, _host_array(dq), v=_as_array(v),
            dv=_as_array(dv), a=_as_array(a), da=_as_array(da))
        convert = lambda array: None if array is None else torch.from_numpy(array).to(dtype=ctx.dtype)
        return _frame_tangents(torch, ctx, ctx.outputs, convert(pose_t), convert(velocity_t),
                               convert(acceleration_t))


_FrameKinematicsImpl_saved = _FrameKinematicsImpl._saved


@_tracks_parameters
class _CudaFrameKinematicsImpl:
    """The CUDA counterpart of _FrameKinematicsImpl. Like the other CUDA dynamics, q_value may be a
    CPU-built Configuration's, uploaded once, with q_bar downloaded once."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, threads_per_block, device_index, frames,
                outputs, reference):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.device_index = device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.nv = model.nv
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(model, batch, threads_per_block,
                                                           device_index)
        ctx.frames, ctx.outputs, ctx.frame_batch = frames, outputs, batch
        ctx.has_v, ctx.has_a = v is not None, a is not None
        ctx.set_materialize_grads(False)
        device = torch.device("cuda", device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=device, non_blocking=True)
        ctx.v_cuda = None if v is None else v.detach().contiguous()
        ctx.a_cuda = None if a is None else a.detach().contiguous()
        stream = _current_stream_handle(torch, device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=ctx.v_cuda, a=ctx.a_cuda, stream=stream)
        pose, velocity, acceleration = _cuda.frame_kinematics_cuda(
            ctx.cuda_batch, frames, velocity=v is not None, acceleration=a is not None,
            reference=reference, stream=stream)
        _keep_reference(torch, ctx, reference, batch, len(frames), pose, velocity, acceleration)
        return _frame_outputs(torch, ctx, outputs, batch, len(frames), pose, velocity, acceleration)

    @staticmethod
    def backward(ctx, *grads):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        pose_bar, velocity_bar, acceleration_bar = _frame_cotangents(torch, ctx, ctx.outputs, grads)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=ctx.v_cuda, a=ctx.a_cuda, stream=stream)
        q_bar, v_bar, a_bar = _cuda.frame_kinematics_vjp_cuda(
            ctx.cuda_batch, ctx.frames, pose_bar=pose_bar, velocity_bar=velocity_bar,
            acceleration_bar=acceleration_bar, stream=stream)
        return (None, q_bar if ctx.q_value_was_cuda else q_bar.cpu(), v_bar if ctx.has_v else None,
                a_bar if ctx.has_a else None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        device = ctx.q_cuda.device
        nv = ctx.nv
        zeros = lambda tangent: (torch.zeros(ctx.frame_batch, nv, dtype=ctx.q_cuda.dtype, device=device)
                                 if tangent is None else tangent.contiguous().to(device=device))
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=ctx.v_cuda, a=ctx.a_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dq=zeros(dq), dv=zeros(dv), da=zeros(da), stream=stream)
        pose_t, velocity_t, acceleration_t = _cuda.frame_kinematics_jvp_cuda(
            ctx.cuda_batch, ctx.frames, velocity=ctx.has_v, acceleration=ctx.has_a, stream=stream)
        return _frame_tangents(torch, ctx, ctx.outputs, pose_t, velocity_t, acceleration_t)


def _frame_call(model, q, v, a, frames, outputs, threads, threads_per_block, workspace,
                reference=ReferenceFrame.LOCAL):
    torch = _require_torch()
    single = isinstance(frames, (int, np.integer))
    frame_list = [int(frames)] if single else [int(frame) for frame in frames]
    if any(frame < 0 or frame >= model.num_frames for frame in frame_list):
        raise IndexError(f"frame index out of range for a model with {model.num_frames} frames")
    if workspace is not None:
        threads = threads_per_block = workspace
    companions = [tensor for tensor in (v, a) if tensor is not None]
    device_index = _use_cuda_dynamics(model, q, *companions)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        if device_index is None and q_value.is_cuda:
            device_index = q_value.device.index
    else:
        q_value, q_carrier = q, q
    if device_index is None:
        q_value, q_carrier = _resolve_q(model, q) if not isinstance(q, Configuration) else (q_value, q_carrier)
        for tensor, name in ((v, "v"), (a, "a")):
            if tensor is not None:
                _check_tensor(torch, tensor, name, model.nv)
        result = _get_function(torch, _FrameKinematicsImpl).apply(
            q_value, q_carrier, v, a, model, threads, frame_list, outputs, reference)
    else:
        device = torch.device("cuda", device_index)
        named = [(tensor, name) for tensor, name in ((v, "v"), (a, "a")) if tensor is not None]
        _check_cuda_companions(torch, device, *named, nv=model.nv)
        if not isinstance(q, Configuration):
            _check_cuda_tensor(torch, q, "q", model.nv)
        result = _get_function(torch, _CudaFrameKinematicsImpl).apply(
            q_value, q_carrier, v, a, model, threads_per_block, device_index, frame_list, outputs,
            reference)
    if single:
        result = tuple(tensor.squeeze(1) for tensor in result)
    return result


def frame_pose(model: Any, q: Any, frames: Any, *, threads: int = 0, threads_per_block: int = 0,
               workspace: Any = None) -> SE3:
    """World pose of one frame index, `(batch, ...)`, or of a list of them, `(batch, frames, ...)`,
    as a differentiable `SE3`. `q` is as for `aba`. Ask for several frames in one call: they share
    one pass over their ancestors. See `frame_placement` for plain tensors."""
    value, carrier = _frame_call(model, q, None, None, frames, ("se3",), threads, threads_per_block,
                                 workspace)
    return SE3(value, carrier)


def frame_placement(model: Any, q: Any, frames: Any, *, threads: int = 0,
                    threads_per_block: int = 0, workspace: Any = None):
    """World rotation `(batch, [frames,] 3, 3)` and position `(batch, [frames,] 3)` of frames, as
    plain differentiable tensors. `frames` and `q`: see `frame_pose`."""
    return _frame_call(model, q, None, None, frames, ("placement",), threads, threads_per_block,
                       workspace)


def _frame_motion(model, q, v, a, frames, name, reference, threads, threads_per_block, workspace):
    return _frame_call(model, q, v, a, frames, (name,), threads, threads_per_block, workspace,
                       reference)[0]


def frame_velocity(model: Any, q: Any, v: Any, frames: Any, *,
                   reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None):
    """Spatial velocity of frames, `(batch, [frames,] 6)`, angular first. `reference` is an
    `articulus.ReferenceFrame`: `LOCAL`, the frame's own axes; `LOCAL_WORLD_ALIGNED`, world axes at
    the frame's origin; `WORLD`, world axes at the world's origin."""
    return _frame_motion(model, q, v, None, frames, "velocity", reference, threads,
                         threads_per_block, workspace)


def frame_acceleration(model: Any, q: Any, v: Any, a: Any, frames: Any, *,
                       reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                       threads_per_block: int = 0, workspace: Any = None):
    """Spatial acceleration of frames, `(batch, [frames,] 6)`, angular first and without gravity;
    `reference` as for `frame_velocity`. The linear part is the spatial one: the classical
    acceleration of the frame's origin adds `angular velocity x linear velocity`."""
    return _frame_motion(model, q, v, a, frames, "acceleration", reference, threads,
                         threads_per_block, workspace)


def frame_kinematics(model: Any, q: Any, v: Any, a: Any, frames: Any, *,
                     reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                     threads_per_block: int = 0, workspace: Any = None):
    """`(SE3 pose, velocity, acceleration)` of frames in one pass over the tree, which costs less
    than asking for them separately; the motions in `reference`, as for `frame_velocity`."""
    value, carrier, velocity, acceleration = _frame_call(
        model, q, v, a, frames, ("se3", "velocity", "acceleration"), threads, threads_per_block,
        workspace, reference)
    return SE3(value, carrier), velocity, acceleration


# ---- frame Jacobians in a reference frame --------------------------------------------------------
# J_ref's columns are the expressions of J's (see "motions in a reference frame"), all with the
# frame's placement, whose twist along dq is J dq.
def _reference_jacobian_jvp(torch, reference, rotation, translation, jacobian, jacobian_tangent,
                            dq):
    """The tangent of J_ref along dq, from J, its local tangent dJ and (R, p), all (batch, ...)."""
    twist = torch.einsum("bij,bj->bi", jacobian, dq)
    tangent = _expressed_tangent(torch, reference, rotation[:, None], translation[:, None],
                                 jacobian.transpose(1, 2), jacobian_tangent.transpose(1, 2),
                                 twist[:, None])
    return tangent.transpose(1, 2).contiguous()


def _reference_jacobian_vjp(torch, reference, rotation, translation, jacobian, grad):
    """(J_bar, J^T xi_bar): the local Jacobian's cotangent, for the native VJP, and the q
    cotangent of the placement, for the cotangent `grad` of J_ref."""
    local_bar, rotation_bar, translation_bar = _expressed_cotangent(
        torch, reference, rotation[:, None], translation[:, None], jacobian.transpose(1, 2),
        grad.transpose(1, 2))
    twist_bar = _twist_cotangent(
        torch, rotation, rotation_bar.sum(dim=1),
        None if translation_bar is None else translation_bar.sum(dim=1))
    return local_bar.transpose(1, 2), torch.einsum("bij,bi->bj", jacobian, twist_bar)


def _placement_of(pose):
    """(R, p) from frame_kinematics' (batch, 12) poses (rotation row-major, then translation)."""
    return pose[:, :9].reshape(-1, 3, 3), pose[:, 9:12]


@_tracks_parameters
class _FrameJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads, frame, reference):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.workspace = _workspace(model, batch, threads)
        ctx.dtype, ctx.frame, ctx.nv, ctx.batch = q_value.dtype, frame, model.nv, batch
        ctx.reference = reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        if reference != ReferenceFrame.LOCAL:
            # The native Jacobian in `reference`, on the coordinate-major arrays.
            jacobian = _batch.frame_jacobian(
                ctx.workspace, np.ascontiguousarray(_host_array(q_value).T), frame, reference)
            # Contiguous, as its tangent is (forward mode needs the layouts to match).
            return torch.from_numpy(jacobian).to(dtype=ctx.dtype).permute(2, 0, 1).contiguous()
        jacobian, _ = _batch._frame_jacobian_robot_major(ctx.workspace, _host_array(q_value), frame)
        return torch.from_numpy(jacobian).to(dtype=ctx.dtype).reshape(batch, model.nv, 6).transpose(1, 2)

    @staticmethod
    def _local(ctx, q, dq=None):
        """(J, dJ, R, p) at q: the local Jacobian, its tangent along dq and the placement."""
        torch = _require_torch()
        jacobian, tangent = _batch._frame_jacobian_robot_major(
            ctx.workspace, q, ctx.frame, None if dq is None else _host_array(dq))
        pose, _, _ = _batch._frame_kinematics_robot_major(ctx.workspace, q, [ctx.frame])
        shape = lambda array: torch.from_numpy(array).to(dtype=ctx.dtype).reshape(  # noqa: E731
            ctx.batch, ctx.nv, 6).transpose(1, 2)
        rotation, translation = _placement_of(torch.from_numpy(pose).to(dtype=ctx.dtype))
        return (shape(jacobian), None if tangent is None else shape(tangent), rotation,
                translation)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        q = _host_array(q_value)
        placement_q_bar = None
        if ctx.reference != ReferenceFrame.LOCAL:
            jacobian, _, rotation, translation = _FrameJacobianImpl._local(ctx, q)
            grad, placement_q_bar = _reference_jacobian_vjp(
                torch, ctx.reference, rotation, translation, jacobian, grad)
        q_bar = _batch._frame_jacobian_vjp_robot_major(
            ctx.workspace, q, ctx.frame,
            np.ascontiguousarray(grad.detach().transpose(1, 2).reshape(ctx.batch, ctx.nv * 6).numpy()))
        q_bar = _gradient(torch, ctx, 1, q_bar)
        if q_bar is not None and placement_q_bar is not None:
            q_bar = q_bar + placement_q_bar
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        q = _host_array(q_value)
        if ctx.reference != ReferenceFrame.LOCAL:
            jacobian, tangent, rotation, translation = _FrameJacobianImpl._local(ctx, q, dq)
            return _reference_jacobian_jvp(torch, ctx.reference, rotation, translation, jacobian,
                                           tangent, dq.to(dtype=ctx.dtype))
        _, tangent = _batch._frame_jacobian_robot_major(
            ctx.workspace, q, ctx.frame, _host_array(dq), jacobian=False)
        return torch.from_numpy(tangent).to(dtype=ctx.dtype).reshape(ctx.batch, ctx.nv, 6).transpose(1, 2)


@_tracks_parameters
class _CudaFrameJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads_per_block, device_index, frame, reference):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.device_index, ctx.frame, ctx.nv, ctx.batch = device_index, frame, model.nv, batch
        ctx.reference = reference
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(model, batch, threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=torch.device("cuda", device_index),
                                                      non_blocking=True)
        stream = _current_stream_handle(torch, device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        jacobian = _cuda.frame_jacobian_cuda(ctx.cuda_batch, frame, reference=reference,
                                             stream=stream)
        jacobian = jacobian.reshape(batch, model.nv, 6).transpose(1, 2)
        # Contiguous in a reference, as its tangent is (forward mode needs the layouts to match).
        return jacobian if reference == ReferenceFrame.LOCAL else jacobian.contiguous()

    @staticmethod
    def _local(ctx, stream, tangent=False):
        """(J, dJ, R, p) at the uploaded q (and dq): the local Jacobian, its tangent and the
        placement."""
        shape = lambda tensor: tensor.reshape(ctx.batch, ctx.nv, 6).transpose(1, 2)  # noqa: E731
        if tangent:
            jacobian, jacobian_tangent = _cuda.frame_jacobian_jvp_cuda(
                ctx.cuda_batch, ctx.frame, stream=stream)
        else:
            jacobian, jacobian_tangent = _cuda.frame_jacobian_cuda(
                ctx.cuda_batch, ctx.frame, stream=stream), None
        pose, _, _ = _cuda.frame_kinematics_cuda(ctx.cuda_batch, [ctx.frame], stream=stream)
        rotation, translation = _placement_of(pose)
        return (shape(jacobian), None if jacobian_tangent is None else shape(jacobian_tangent),
                rotation, translation)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        placement_q_bar = None
        if ctx.reference != ReferenceFrame.LOCAL:
            jacobian, _, rotation, translation = _CudaFrameJacobianImpl._local(ctx, stream)
            grad, placement_q_bar = _reference_jacobian_vjp(
                torch, ctx.reference, rotation, translation, jacobian, grad)
        q_bar = _cuda.frame_jacobian_vjp_cuda(
            ctx.cuda_batch, ctx.frame, grad.transpose(1, 2).reshape(ctx.batch, ctx.nv * 6).contiguous(),
            stream=stream)
        if placement_q_bar is not None:
            q_bar = q_bar + placement_q_bar
        return None, q_bar if ctx.q_value_was_cuda else q_bar.cpu(), None, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        dq = dq.contiguous().to(device=ctx.q_cuda.device)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dq=dq, stream=stream)
        if ctx.reference != ReferenceFrame.LOCAL:
            jacobian, tangent, rotation, translation = _CudaFrameJacobianImpl._local(
                ctx, stream, tangent=True)
            return _reference_jacobian_jvp(torch, ctx.reference, rotation, translation, jacobian,
                                           tangent, dq)
        _, tangent = _cuda.frame_jacobian_jvp_cuda(ctx.cuda_batch, ctx.frame, stream=stream)
        return tangent.reshape(ctx.batch, ctx.nv, 6).transpose(1, 2)


def frame_jacobian(model: Any, q: Any, frame: int, *, reference: ReferenceFrame = ReferenceFrame.LOCAL,
                   threads: int = 0, threads_per_block: int = 0, workspace: Any = None):
    """A frame's Jacobian, `(batch, 6, nv)`, angular first, itself differentiable in `q`, with
    closed-form JVPs and VJPs and no second-order tensor. `reference` as for `frame_velocity`."""
    torch = _require_torch()
    frame = int(frame)
    if frame < 0 or frame >= model.num_frames:
        raise IndexError(f"frame index out of range for a model with {model.num_frames} frames")
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        if q_value.is_cuda:
            device_index = q_value.device.index
    else:
        q_value, q_carrier = q, q
    if device_index is None:
        if not isinstance(q, Configuration):
            q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _FrameJacobianImpl).apply(
            q_value, q_carrier, model, threads, frame, reference)
    if not isinstance(q, Configuration):
        _check_cuda_tensor(torch, q, "q", model.nv)
    return _get_function(torch, _CudaFrameJacobianImpl).apply(
        q_value, q_carrier, model, threads_per_block, device_index, frame, reference)


@_tracks_parameters
class _BodyJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads, body):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.workspace = _workspace(model, batch, threads)
        ctx.dtype, ctx.body, ctx.nv, ctx.batch = q_value.dtype, body, model.nv, batch
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        jacobian, _ = _batch._body_jacobian_robot_major(ctx.workspace, _host_array(q_value), body)
        return torch.from_numpy(jacobian).to(dtype=ctx.dtype).reshape(batch, model.nv, 6).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        q_bar = _batch._body_jacobian_vjp_robot_major(
            ctx.workspace, _host_array(q_value), ctx.body,
            np.ascontiguousarray(grad.detach().transpose(1, 2).reshape(ctx.batch, ctx.nv * 6).numpy()))
        return None, _gradient(torch, ctx, 1, q_bar), None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _threads, _body):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        _, tangent = _batch._body_jacobian_robot_major(
            ctx.workspace, _host_array(q_value), ctx.body, _host_array(dq), jacobian=False)
        return torch.from_numpy(tangent).to(dtype=ctx.dtype).reshape(ctx.batch, ctx.nv, 6).transpose(1, 2)


@_tracks_parameters
class _CudaBodyJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads_per_block, device_index, body):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.device_index, ctx.body, ctx.nv, ctx.batch = device_index, body, model.nv, batch
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(model, batch, threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=torch.device("cuda", device_index),
                                                      non_blocking=True)
        stream = _current_stream_handle(torch, device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        jacobian = _cuda.body_jacobian_cuda(ctx.cuda_batch, body, stream=stream)
        return jacobian.reshape(batch, model.nv, 6).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        q_bar = _cuda.body_jacobian_vjp_cuda(
            ctx.cuda_batch, ctx.body, grad.transpose(1, 2).reshape(ctx.batch, ctx.nv * 6).contiguous(),
            stream=stream)
        return None, q_bar if ctx.q_value_was_cuda else q_bar.cpu(), None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _threads_per_block, _device_index, _body):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dq=dq.contiguous().to(device=ctx.q_cuda.device), stream=stream)
        _, tangent = _cuda.body_jacobian_jvp_cuda(ctx.cuda_batch, ctx.body, stream=stream)
        return tangent.reshape(ctx.batch, ctx.nv, 6).transpose(1, 2)


def body_jacobian(model: Any, q: Any, body: int, *, threads: int = 0, threads_per_block: int = 0,
                  workspace: Any = None):
    """A body's Jacobian in its own axes, `(batch, 6, nv)`, angular first, itself differentiable in
    `q`, with closed-form JVPs and VJPs and no second-order tensor. For other references, add a
    frame on the body and use `frame_jacobian`, which also has its differentiable placement."""
    torch = _require_torch()
    body = int(body)
    if body < 0 or body >= model.num_bodies:
        raise IndexError(f"body index out of range for a model with {model.num_bodies} bodies")
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        if q_value.is_cuda:
            device_index = q_value.device.index
    else:
        q_value, q_carrier = q, q
    if device_index is None:
        if not isinstance(q, Configuration):
            q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _BodyJacobianImpl).apply(q_value, q_carrier, model, threads, body)
    if not isinstance(q, Configuration):
        _check_cuda_tensor(torch, q, "q", model.nv)
    return _get_function(torch, _CudaBodyJacobianImpl).apply(
        q_value, q_carrier, model, threads_per_block, device_index, body)


@_tracks_parameters
class _CenterOfMassImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads):
        torch = _require_torch()
        ctx.workspace = _workspace(model, q_value.shape[0], threads)
        ctx.dtype = q_value.dtype
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        com, _ = _batch._center_of_mass_robot_major(ctx.workspace, _host_array(q_value))
        return torch.from_numpy(com).to(dtype=ctx.dtype)

    @staticmethod
    def backward(ctx, grad_com):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        q_bar = _batch._center_of_mass_vjp_robot_major(ctx.workspace, _host_array(q_value),
                                                        _host_array(grad_com))
        return None, _gradient(torch, ctx, 1, q_bar), None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _threads):
        # J_com dq is the center-of-mass velocity at v = dq.
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        _, tangent = _batch._center_of_mass_robot_major(ctx.workspace, _host_array(q_value),
                                                        _host_array(dq))
        return torch.from_numpy(tangent).to(dtype=ctx.dtype)


@_tracks_parameters
class _CudaCenterOfMassImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads_per_block, device_index):
        torch = _require_torch()
        ctx.device_index = device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(model, q_value.shape[0],
                                                           threads_per_block, device_index)
        device = torch.device("cuda", device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=device, non_blocking=True)
        stream = _current_stream_handle(torch, device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        return _cuda.center_of_mass_cuda(ctx.cuda_batch, stream=stream)

    @staticmethod
    def backward(ctx, grad_com):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        q_bar = _cuda.center_of_mass_vjp_cuda(ctx.cuda_batch, grad_com.contiguous(), stream=stream)
        return None, q_bar if ctx.q_value_was_cuda else q_bar.cpu(), None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _threads_per_block, _device_index):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dq=dq.contiguous().to(device=ctx.q_cuda.device),
                                            stream=stream)
        return _cuda.center_of_mass_jvp_cuda(ctx.cuda_batch, stream=stream)[1]


def _center_motion_impl(inputs):
    """(com, velocity[, acceleration]) of q, v[, a]: the velocity and the classical acceleration
    are the linear momentum and its rate over the mass, so their derivatives are the momentum's."""
    names = tuple(key for key, _ in inputs)

    def zeros_like(vector):
        torch = _require_torch()
        return torch.cat([torch.zeros_like(vector), vector], dim=1)

    def primal(run, **values):
        ctx = run.ctx
        if hasattr(ctx, "workspace"):
            torch = _require_torch()
            q = _host_array(run.q)
            com, _ = _batch._center_of_mass_robot_major(ctx.workspace, q)
            com = torch.from_numpy(com).to(dtype=ctx.dtype)
            _, inertia, momentum = _batch._centroidal_map_robot_major(
                ctx.workspace, q, np.ascontiguousarray(_host_array(values["v"])))
            mass = torch.from_numpy(inertia[:, 21:22]).to(dtype=ctx.dtype)
        else:
            torch = _require_torch()
            stream = _upload_map_state(run, values["v"])
            _, inertia, momentum = _cuda.centroidal_map_cuda(ctx.cuda_batch, velocity=True,
                                                             stream=stream)
            com = _cuda.center_of_mass_cuda(ctx.cuda_batch, stream=stream)
            mass = inertia[:, 21:22]
        ctx.mass = mass.detach()
        if hasattr(ctx, "workspace"):
            momentum = torch.from_numpy(momentum).to(dtype=ctx.dtype)
        result = [com, momentum[:, 3:] / mass]
        if "a" in names:
            _, rate = run("centroidal_momentum_time_variation", v=values["v"], a=values["a"])
            result.append(rate[:, 3:] / mass)
        return tuple(result)

    def cotangent(run, grads, **values):
        ctx = run.ctx
        com_bar, velocity_bar = grads[0], grads[1]
        if hasattr(ctx, "workspace"):
            torch = _require_torch()
            q_bar = torch.from_numpy(_batch._center_of_mass_vjp_robot_major(
                ctx.workspace, _host_array(run.q), _host_array(com_bar))).to(dtype=ctx.dtype)
        else:
            torch = _require_torch()
            stream = _current_stream_handle(torch, ctx.device_index)
            ctx.cuda_batch.upload_cuda(q=run.q.contiguous(), stream=stream)
            q_bar = _cuda.center_of_mass_vjp_cuda(ctx.cuda_batch, com_bar.contiguous(),
                                                  stream=stream)
        momentum = run("centroidal_momentum_vjp", v=values["v"],
                       h_bar=zeros_like(velocity_bar / ctx.mass))
        q_bar, v_bar = q_bar + momentum[0], momentum[1]
        if "a" not in names:
            return [q_bar, v_bar]
        rate = run("centroidal_momentum_time_variation_vjp", v=values["v"], a=values["a"],
                   dh_bar=zeros_like(grads[2] / ctx.mass))
        return [q_bar + rate[0], v_bar + rate[1], rate[2]]

    def tangent(run, dq, tangents, **values):
        ctx = run.ctx
        if hasattr(ctx, "workspace"):
            torch = _require_torch()
            _, dcom = _batch._center_of_mass_robot_major(ctx.workspace, _host_array(run.q),
                                                         _host_array(dq))
            dcom = torch.from_numpy(dcom).to(dtype=ctx.dtype)
        else:
            torch = _require_torch()
            stream = _current_stream_handle(torch, ctx.device_index)
            ctx.cuda_batch.upload_cuda(q=run.q.contiguous(), stream=stream)
            ctx.cuda_batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
            dcom = _cuda.center_of_mass_jvp_cuda(ctx.cuda_batch, stream=stream)[1]
        _, momentum = run("centroidal_momentum_jvp", v=values["v"], dq=dq, dv=tangents["v"])
        result = [dcom, momentum[:, 3:] / ctx.mass]
        if "a" in names:
            _, rate = run("centroidal_momentum_time_variation_jvp", v=values["v"], a=values["a"],
                          dq=dq, dv=tangents["v"], da=tangents["a"])
            result.append(rate[:, 3:] / ctx.mass)
        return tuple(result)

    return _product_impl("center_of_mass_" + "_".join(names), inputs, primal, cotangent, tangent)


def center_of_mass(model: Any, q: Any, v: Any = None, a: Any = None, *, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None):
    """World center of mass, `(batch, 3)`, differentiable in `q` through the analytical
    `J_com(q)^T c`, using each robot's own masses with a `workspace` that has them. With `v`,
    `(com, velocity)`, and with `a` as well `(com, velocity, classical acceleration)`, each
    `(batch, 3)` and one node, differentiable in every input through the centroidal momentum's
    closed forms."""
    torch = _require_torch()
    if a is not None and v is None:
        raise ValueError("center_of_mass needs v when a is given")
    if v is not None:
        inputs = [(v, "v", model.nv)] + ([(a, "a", model.nv)] if a is not None else [])
        impl = _CenterOfMassAccelerationImpl if a is not None else _CenterOfMassVelocityImpl
        return _apply_product(impl, model, q, inputs, threads, threads_per_block, workspace)
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        if q_value.is_cuda:
            device_index = q_value.device.index
    else:
        q_value, q_carrier = q, q
    if device_index is None:
        if not isinstance(q, Configuration):
            q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _CenterOfMassImpl).apply(q_value, q_carrier, model, threads)
    if not isinstance(q, Configuration):
        _check_cuda_tensor(torch, q, "q", model.nv)
    return _get_function(torch, _CudaCenterOfMassImpl).apply(
        q_value, q_carrier, model, threads_per_block, device_index)


@_tracks_parameters
class _CenterOfMassJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.workspace = _workspace(model, batch, threads)
        ctx.dtype, ctx.nv, ctx.batch = q_value.dtype, model.nv, batch
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        jacobian, _ = _batch._center_of_mass_jacobian_robot_major(ctx.workspace, _host_array(q_value))
        return torch.from_numpy(jacobian).to(dtype=ctx.dtype).reshape(batch, model.nv, 3).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        q_bar = _batch._center_of_mass_jacobian_vjp_robot_major(
            ctx.workspace, _host_array(q_value),
            np.ascontiguousarray(grad.detach().transpose(1, 2).reshape(ctx.batch, ctx.nv * 3).numpy()))
        return None, _gradient(torch, ctx, 1, q_bar), None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _threads):
        torch = _require_torch()
        q_value, = ctx.saved_tensors
        _, tangent = _batch._center_of_mass_jacobian_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(dq), jacobian=False)
        return torch.from_numpy(tangent).to(dtype=ctx.dtype).reshape(ctx.batch, ctx.nv, 3).transpose(1, 2)


@_tracks_parameters
class _CudaCenterOfMassJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, threads_per_block, device_index):
        torch = _require_torch()
        batch = q_value.shape[0]
        ctx.device_index, ctx.nv, ctx.batch = device_index, model.nv, batch
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(model, batch, threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=torch.device("cuda", device_index),
                                                      non_blocking=True)
        stream = _current_stream_handle(torch, device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        jacobian = _cuda.center_of_mass_jacobian_cuda(ctx.cuda_batch, stream=stream)
        return jacobian.reshape(batch, model.nv, 3).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        q_bar = _cuda.center_of_mass_jacobian_vjp_cuda(
            ctx.cuda_batch, grad.transpose(1, 2).reshape(ctx.batch, ctx.nv * 3).contiguous(), stream=stream)
        return None, q_bar if ctx.q_value_was_cuda else q_bar.cpu(), None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _threads_per_block, _device_index):
        torch = _require_torch()
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dq=dq.contiguous().to(device=ctx.q_cuda.device), stream=stream)
        _, tangent = _cuda.center_of_mass_jacobian_jvp_cuda(ctx.cuda_batch, stream=stream)
        return tangent.reshape(ctx.batch, ctx.nv, 3).transpose(1, 2)


def center_of_mass_jacobian(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                            workspace: Any = None):
    """The world center-of-mass Jacobian, `(batch, 3, nv)`, itself differentiable in `q`, with
    closed-form JVPs and VJPs and no second-order tensor, using each robot's own masses with a
    `workspace` that has them."""
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        if q_value.is_cuda:
            device_index = q_value.device.index
    else:
        q_value, q_carrier = q, q
    if device_index is None:
        if not isinstance(q, Configuration):
            q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _CenterOfMassJacobianImpl).apply(q_value, q_carrier, model, threads)
    if not isinstance(q, Configuration):
        _check_cuda_tensor(torch, q, "q", model.nv)
    return _get_function(torch, _CudaCenterOfMassJacobianImpl).apply(
        q_value, q_carrier, model, threads_per_block, device_index)


def make_workspace(model: Any, batch_size: int, *, device: Any = "cpu", threads: int = 0,
                   threads_per_block: int = 0):
    """A workspace of its own for per-robot parameters, to pass as `workspace=` to `aba`, `rnea`,
    `mass_matvec` and `inverse_mass_matvec`: a `BatchWorkspace` for a CPU `device`, a `cu.Batch` for
    a CUDA one. Those calls then ignore their `threads` and `threads_per_block`. `threads=0` is
    PyTorch's own threads at their current count, as for the dynamics ops."""
    torch = _require_torch()
    device = torch.device(device)
    if device.type == "cpu":
        return _new_workspace(model, batch_size, threads,
                              _thread_team(torch) if threads == 0 else None)
    if device.type != "cuda":
        raise ValueError(f"unsupported device {device}")
    device_index = torch.cuda.current_device() if device.index is None else device.index
    device_model_type = _cuda.DeviceModel32 if _is_float32(model) else _cuda.DeviceModel
    batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
    with torch.cuda.device(device_index):
        return batch_type(device_model_type(model), model, batch_size, threads_per_block)


def _upload_array(torch, workspace: Any, array: Any) -> np.ndarray:
    """A `(batch, ...)` tensor or array as the `(..., batch)` host array the uploads read."""
    dtype = np.float32 if type(workspace).__name__.endswith("32") else np.float64
    if isinstance(array, np.ndarray) and not array.flags.writeable:
        array = array.copy()
    tensor = torch.as_tensor(array).detach().cpu().movedim(0, -1)
    return np.ascontiguousarray(tensor.numpy(), dtype=dtype)


def _upload_robots(robots: Any) -> "list[int] | None":
    return None if robots is None else np.asarray(robots.cpu() if hasattr(robots, "cpu") else robots
                                                  ).ravel().tolist()


def upload_inertias(workspace: Any, mass: Any, com: Any, inertia_com: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own body inertias, with the batch first:
    `mass` is `(batch, num_bodies)`, `com` `(batch, num_bodies, 3)`, and `inertia_com`, about the
    center of mass, `(batch, num_bodies, 3, 3)`. With `robots`, batch is `len(robots)` and the
    other robots keep their values. Values on a CUDA device are copied to the host, where the
    derived values are computed. Run `backward` first for any graph that used this workspace."""
    torch = _require_torch()
    workspace.upload_inertias(_upload_array(torch, workspace, mass),
                              _upload_array(torch, workspace, com),
                              _upload_array(torch, workspace, inertia_com),
                              robots=_upload_robots(robots))


def upload_gravity(workspace: Any, gravity: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own gravity, `(batch, 3)`. `robots` and
    `backward`: see `upload_inertias`."""
    torch = _require_torch()
    workspace.upload_gravity(_upload_array(torch, workspace, gravity),
                             robots=_upload_robots(robots))


def upload_armature(workspace: Any, armature: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own armature, `(batch, nv)`. `robots` and
    `backward`: see `upload_inertias`. For the same values on all robots, use
    `model.with_armature`, which has no per-robot cost."""
    torch = _require_torch()
    workspace.upload_armature(_upload_array(torch, workspace, armature),
                              robots=_upload_robots(robots))


def upload_damping(workspace: Any, damping: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own damping, `(batch, nv)`. `robots` and
    `backward`: see `upload_inertias`. For the same values on all robots, use
    `model.with_damping`, which has no per-robot cost."""
    torch = _require_torch()
    workspace.upload_damping(_upload_array(torch, workspace, damping),
                             robots=_upload_robots(robots))


def upload_friction(workspace: Any, friction: Any, velocity_scale: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own joint friction and velocity scale,
    both `(batch, nv)`. `robots` and `backward`: see `upload_inertias`. For the same values on all
    robots, use `model.with_friction`, which has no per-robot cost."""
    torch = _require_torch()
    workspace.upload_friction(_upload_array(torch, workspace, friction),
                              _upload_array(torch, workspace, velocity_scale),
                              robots=_upload_robots(robots))


def _dynamics_jvp(kind: str, layout: str):
    """The hook that lets `torch.autograd.forward_ad` call the analytical JVP of a dynamics op.

    `aba` and `rnea` have the closed-form JVPs. `mass_matvec` and `inverse_mass_matvec` are `rnea`
    and `aba` at v = 0 minus the same at x = 0, which removes gravity, so their JVPs are too.
    `layout` is how the op's inputs arrive: "cpu" (q_value, q_carrier, ...), "cuda" (q, ...), or
    "cuda_configuration" (q_value, q_carrier, ...), with the assembled q kept on ctx."""
    first = kind in ("aba", "inverse_mass_matvec")
    pair = kind in ("mass_matvec", "inverse_mass_matvec")
    count = 1 if pair else 2

    def hook(ctx, *tangents):
        torch = _require_torch()
        saved = ctx.saved_tensors
        q, others = (ctx.q_cuda, saved) if layout == "cuda_configuration" else (saved[0], saved[1:])
        offset = 0 if layout == "cuda" else 1
        dq = tangents[offset]
        given = tangents[offset + 1:offset + 1 + count]
        zero = torch.zeros_like(others[0])
        if dq is None:
            dq = zero
        elif dq.device != zero.device:
            dq = dq.to(device=zero.device)
        given = [zero if tangent is None else tangent.contiguous() for tangent in given]

        def evaluate(v, x, dv, dx):
            if layout == "cpu":
                native = _batch._aba_jvp_robot_major if first else _batch._rnea_jvp_robot_major
                result = native(ctx.workspace, _host_array(q), _host_array(v), _host_array(x),
                                _host_array(dq), _host_array(dv), _host_array(dx))[1]
                return torch.from_numpy(result).to(dtype=zero.dtype)
            stream = _current_stream_handle(torch, ctx.device_index)
            name = "tau" if first else "a"
            tangent = "dtau" if first else "da"
            ctx.cuda_batch.upload_cuda(q=q, v=v, stream=stream, **{name: x})
            ctx.cuda_batch.upload_tangents_cuda(dq=dq.contiguous(), dv=dv, stream=stream,
                                                **{tangent: dx})
            kernel = _cuda.aba_jvp_cuda if first else _cuda.rnea_jvp_cuda
            return kernel(ctx.cuda_batch, stream=stream)

        if pair:
            return evaluate(zero, others[0], zero, given[0]) - evaluate(zero, zero, zero, zero)
        return evaluate(others[0], others[1], given[0], given[1])
    return staticmethod(hook)


def aba(model: Any, q: Any, v: Any, tau: Any, *, external_forces: Any = None, contacts: Any = None,
        contact_forces: Any = None, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None):
    """Forward dynamics: (q, v, tau) -> a. `q` is a `Configuration`, or a plain `(batch, nv)`
    tensor if `model` has no `so3`/`se2`/`se3` joint. CUDA dispatch follows `v`/`tau`'s device
    for a `Configuration` (its own device cannot be inspected before assembling it -- see the
    module docstring) or `q`'s own device for a plain tensor. A `Configuration` whose blocks are
    all CUDA-built gets the same zero-copy treatment as a plain CUDA tensor; one built from
    CPU blocks (mixed with CUDA `v`/`tau`) uploads the assembled `q` once (forward)
    and downloads the resulting `q_bar` once (backward) instead -- bounded by `q`'s own size, not
    by the per-robot dynamics cost. `v`/`tau`/`a` never leave the GPU either way. `threads` (CPU,
    0 = PyTorch's own threads, N = a pool of N threads of our own) and `threads_per_block` (CUDA,
    0 = occupancy-based) each only affect their own backend.

    `contacts` (an `articulus.ContactSet`) with `contact_forces` ((batch, force_dimension), zero
    when omitted) adds the contact forces: a = M^-1 (tau - h + Jc^T lambda), differentiable in the
    forces as well, forward and reverse mode. `external_forces` ((batch, num_bodies, 6), body-local
    wrenches, moment then force, as `articulus.aba`'s) add sum J_i^T f_i to tau, differentiable as
    well."""
    if contacts is not None or external_forces is not None:
        if contacts is None and contact_forces is not None:
            raise ValueError("contact_forces needs contacts=")
        return _contact_dynamics(model, q, v, tau, contacts, contact_forces, True, threads,
                                 threads_per_block, workspace, external_forces)
    if contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, tau)
    if device_index is None:
        q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _AbaImpl).apply(q_value, q_carrier, v, tau, model, threads)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        device = torch.device("cuda", device_index)
        _check_cuda_companions(torch, device, (v, "v"), (tau, "tau"), nv=model.nv)
        return _get_function(torch, _CudaConfigurationAbaImpl).apply(
            q_value, q_carrier, v, tau, model, threads_per_block, device_index)
    _check_cuda_tensor(torch, q, "q", model.nv)
    _check_cuda_companions(torch, q.device, (v, "v"), (tau, "tau"), nv=model.nv)
    return _get_function(torch, _CudaAbaImpl).apply(q, v, tau, model, threads_per_block)


@_tracks_parameters
class _RneaImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, threads):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        _check_tensor(torch, a, "a", model.nv)
        ctx.model = model
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype = v.dtype
        ctx.save_for_backward(q_value, v, a)
        ctx.save_for_forward(q_value, v, a)
        tau = _batch._rnea_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(v), _host_array(a))
        return torch.from_numpy(tau).to(dtype=v.dtype)

    @staticmethod
    def backward(ctx, grad_tau):
        torch = _require_torch()
        q_value, v, a = ctx.saved_tensors
        _, q_bar, v_bar, a_bar = _batch._rnea_vjp_robot_major(ctx.workspace, _host_array(q_value),
            _host_array(v), _host_array(a), _host_array(grad_tau))
        return (
            None,
            _gradient(torch, ctx, 1, q_bar),
            _gradient(torch, ctx, 2, v_bar),
            _gradient(torch, ctx, 3, a_bar),
            None, None,
        )


@_tracks_parameters
class _CudaRneaImpl:
    """The CUDA counterpart of _RneaImpl; see _CudaAbaImpl for why q/v/a are saved and
    re-uploaded in backward rather than trusting the cached batch's own buffers."""

    @staticmethod
    def forward(ctx, q, v, a, model, threads_per_block):
        torch = _require_torch()
        _check_cuda_tensor(torch, v, "v", model.nv)
        _check_cuda_tensor(torch, a, "a", model.nv)
        device_index = q.device.index
        ctx.device_index = device_index
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, v.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        q_c, v_c, a_c = q.contiguous(), v.contiguous(), a.contiguous()
        ctx.save_for_backward(q_c, v_c, a_c)
        ctx.save_for_forward(q_c, v_c, a_c)
        ctx.cuda_batch.upload_cuda(q=q_c, v=v_c, a=a_c, stream=stream)
        return _cuda.rnea_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_tau):
        torch = _require_torch()
        q_c, v_c, a_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=q_c, v=v_c, a=a_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(tau_bar=grad_tau.contiguous(), stream=stream)
        _, q_bar, v_bar, a_bar = _cuda.rnea_vjp_cuda(ctx.cuda_batch, stream=stream)
        return q_bar, v_bar, a_bar, None, None


@_tracks_parameters
class _CudaConfigurationRneaImpl:
    """The Configuration-on-CUDA counterpart of _RneaImpl/_CudaRneaImpl; see
    _CudaConfigurationAbaImpl for the exactly-one-copy-each-way discipline (q_value uploaded at
    most once in forward -- a no-op if it was already CUDA -- kept alive as ctx.q_cuda for
    backward to reuse; q_bar downloaded to CPU in backward only if q_value started there)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, threads_per_block, device_index):
        torch = _require_torch()
        _check_cuda_tensor(torch, v, "v", model.nv)
        _check_cuda_tensor(torch, a, "a", model.nv)
        ctx.device_index = device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, v.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        v_c, a_c = v.contiguous(), a.contiguous()
        ctx.save_for_backward(v_c, a_c)
        ctx.save_for_forward(v_c, a_c)
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, a=a_c, stream=stream)
        return _cuda.rnea_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_tau):
        torch = _require_torch()
        v_c, a_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, a=a_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(tau_bar=grad_tau.contiguous(), stream=stream)
        _, q_bar_cuda, v_bar, a_bar = _cuda.rnea_vjp_cuda(ctx.cuda_batch, stream=stream)
        q_bar = q_bar_cuda if ctx.q_value_was_cuda else q_bar_cuda.cpu()
        return None, q_bar, v_bar, a_bar, None, None, None


def rnea(model: Any, q: Any, v: Any, a: Any, *, external_forces: Any = None, contacts: Any = None,
        contact_forces: Any = None, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None):
    """Inverse dynamics: (q, v, a) -> tau. `q` is a `Configuration`, or a plain `(batch, nv)`
    tensor if `model` has no `so3`/`se2`/`se3` joint. CUDA dispatch, the host-round-trip
    exception for a `Configuration`, and `threads`/`threads_per_block`: see `aba`. With `contacts`
    and `contact_forces`: tau = M a + h - Jc^T lambda, differentiable in the forces as well, and
    with `external_forces` (body-local wrenches, as `aba`'s) tau - sum J_i^T f_i."""
    if contacts is not None or external_forces is not None:
        if contacts is None and contact_forces is not None:
            raise ValueError("contact_forces needs contacts=")
        return _contact_dynamics(model, q, v, a, contacts, contact_forces, False, threads,
                                 threads_per_block, workspace, external_forces)
    if contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, a)
    if device_index is None:
        q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _RneaImpl).apply(q_value, q_carrier, v, a, model, threads)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        device = torch.device("cuda", device_index)
        _check_cuda_companions(torch, device, (v, "v"), (a, "a"), nv=model.nv)
        return _get_function(torch, _CudaConfigurationRneaImpl).apply(
            q_value, q_carrier, v, a, model, threads_per_block, device_index)
    _check_cuda_tensor(torch, q, "q", model.nv)
    _check_cuda_companions(torch, q.device, (v, "v"), (a, "a"), nv=model.nv)
    return _get_function(torch, _CudaRneaImpl).apply(q, v, a, model, threads_per_block)


# ---- contacts ----------------------------------------------------------------------------------
# A contact set's forces are an input of the dynamics like v: (batch, force_dimension) tensors,
# differentiable as the others are. On CUDA the set is batch state, so the contact calls run on
# batches of their own, one per set, and the plain dynamics' batches never carry one; a caller's
# own `workspace=` gets the set for the call only.
_CUDA_CONTACT_CACHE: dict[tuple, tuple[Any, Any, Any, Any]] = {}
atexit.register(_CUDA_CONTACT_CACHE.clear)


def _cuda_contact_workspace(model: Any, contacts: Any, batch_size: int, threads_per_block: Any,
                            device_index: int) -> tuple[Any, bool]:
    """(batch, owned): a CUDA batch with `contacts` attached; `owned` is False for the caller's own
    workspace, which `_release_contacts` detaches again."""
    torch = _require_torch()
    if not isinstance(threads_per_block, int):
        _, batch = _cuda_workspace(model, batch_size, threads_per_block, device_index)
        with torch.cuda.device(device_index):
            batch.upload_contacts(contacts)
        return batch, False
    key = (id(model), id(contacts), batch_size, threads_per_block, device_index)
    cached = _CUDA_CONTACT_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[1] is contacts:
        return cached[3], True
    _release_unused_workspaces()
    device_model_type = _cuda.DeviceModel32 if _is_float32(model) else _cuda.DeviceModel
    batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
    with torch.cuda.device(device_index):
        device_model = device_model_type(model)
        batch = batch_type(device_model, model, batch_size, threads_per_block)
        batch.upload_contacts(contacts)
    _CUDA_CONTACT_CACHE[key] = (model, contacts, device_model, batch)
    return batch, True


def _attach_contacts(ctx) -> None:
    if not ctx.owned:
        ctx.cuda_batch.upload_contacts(ctx.contacts)


def _release_contacts(ctx) -> None:
    if not ctx.owned:
        ctx.cuda_batch.clear_contacts()


def _contact_forces(torch, contacts: Any, forces: Any, like: Any) -> Any:
    """`forces`, checked to be (batch, force_dimension) on `like`'s device, or zeros."""
    shape = (like.shape[0], contacts.force_dimension)
    if forces is None:
        return torch.zeros(shape, dtype=like.dtype, device=like.device)
    if tuple(forces.shape) != shape:
        raise ValueError(f"contact_forces must have shape {shape}; got {tuple(forces.shape)}")
    if forces.device != like.device:
        raise ValueError("contact_forces must be on the device of the other tensors")
    return forces


def _external_wrenches(torch, model: Any, wrenches: Any, like: Any) -> Any:
    """`external_forces`, checked to be (batch, num_bodies, 6) body-local wrenches (moment, force)
    on `like`'s device, or None."""
    if wrenches is None:
        return None
    shape = (like.shape[0], model.num_bodies, 6)
    if tuple(wrenches.shape) != shape:
        raise ValueError(f"external_forces must have shape {shape}; got {tuple(wrenches.shape)}")
    if wrenches.device != like.device or wrenches.dtype != like.dtype:
        raise ValueError("external_forces must have the device and dtype of the other tensors")
    return wrenches


def _native_wrenches(wrenches: Any) -> "np.ndarray | None":
    """CPU wrenches in the batch layout the native calls read, (num_bodies, 6, batch)."""
    if wrenches is None:
        return None
    return np.ascontiguousarray(wrenches.detach().permute(1, 2, 0).numpy())


def _upload_wrenches(batch: Any, wrenches: Any, tangents: Any, stream: int) -> None:
    """The CUDA batch's wrenches (and tangents), or none: every call that uploads clears them after."""
    flat = None if wrenches is None else wrenches.reshape(wrenches.shape[0], -1).contiguous()
    flat_tangents = (None if tangents is None
                     else tangents.reshape(tangents.shape[0], -1).contiguous())
    batch.upload_external_forces_cuda(flat, flat_tangents, stream=stream)


def _wrench_cotangent(torch, ctx: Any, q_value: Any, torque_bar: Any, scale: float) -> Any:
    """The cotangent of body-local wrenches entering as tau + sum J_i^T f_i (scale 1, ABA) or
    tau - sum J_i^T f_i (scale -1, RNEA): scale J_i(q) tau_bar, each body's local velocity at
    v = tau_bar. On CUDA the batch's q and v are overwritten."""
    if hasattr(ctx, "workspace"):
        twists = _batch.forward_velocities(
            ctx.workspace, np.ascontiguousarray(_host_array(q_value).T),
            np.ascontiguousarray(_host_array(torque_bar).T), ReferenceFrame.LOCAL)
        twists = torch.from_numpy(np.ascontiguousarray(twists.transpose(2, 0, 1)))
        return twists.to(dtype=ctx.dtype) * scale
    stream = _current_stream_handle(torch, ctx.device_index)
    ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=torque_bar.contiguous(), stream=stream)
    twists = _cuda.forward_velocities_cuda(ctx.cuda_batch, ReferenceFrame.LOCAL, stream=stream)
    return twists.reshape(twists.shape[0], -1, 6) * scale


def _contact_q(torch, model: Any, q: Any, device_index: "int | None") -> tuple[Any, Any]:
    if isinstance(q, Configuration):
        return _assemble_configuration(model, q)
    if device_index is None:
        return _resolve_q(model, q)
    _check_cuda_tensor(torch, q, "q", model.nv)
    return q, q


def _tangent(torch, tangent: Any, like: Any) -> Any:
    return torch.zeros_like(like) if tangent is None else tangent.contiguous().to(device=like.device)


@_tracks_parameters
class _ContactDynamicsImpl:
    """RNEA (first = False, x = a) or ABA (first = True, x = tau) with contact forces (None without
    contacts) and body-local wrenches (None without them), on the CPU."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, forces, wrenches, model, contacts, threads, first):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        _check_tensor(torch, x, "tau" if first else "a", model.nv)
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype, ctx.contacts, ctx.first = v.dtype, contacts, first
        ctx.save_for_backward(q_value, v, x, forces, wrenches)
        ctx.save_for_forward(q_value, v, x, forces, wrenches)
        native = _batch._aba_robot_major if first else _batch._rnea_robot_major
        result = native(ctx.workspace, _host_array(q_value), _host_array(v), _host_array(x),
                        contacts=contacts, contact_forces=_optional_host(torch, forces),
                        external_forces=_native_wrenches(wrenches))
        return torch.from_numpy(result).to(dtype=v.dtype)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        q_value, v, x, forces, wrenches = ctx.saved_tensors
        arrays = (_host_array(q_value), _host_array(v), _host_array(x), _host_array(grad))
        options = dict(contacts=ctx.contacts, contact_forces=_optional_host(torch, forces),
                       external_forces=_native_wrenches(wrenches))
        if ctx.first:
            result = _batch._aba_vjp_robot_major(ctx.workspace, *arrays, **options)
            x_bar, q_bar, v_bar = result[1:4]
            torque_bar = x_bar
        else:
            result = _batch._rnea_vjp_robot_major(ctx.workspace, *arrays, **options)
            q_bar, v_bar, x_bar = result[1:4]
            torque_bar = grad
        lambda_bar = result[4] if ctx.contacts is not None else None
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            if ctx.first:
                torque_bar = torch.from_numpy(torque_bar).to(dtype=ctx.dtype)
            wrench_bar = _wrench_cotangent(torch, ctx, q_value, torque_bar.detach(),
                                           1.0 if ctx.first else -1.0)
        return (None, _gradient(torch, ctx, 1, q_bar), _gradient(torch, ctx, 2, v_bar),
                _gradient(torch, ctx, 3, x_bar),
                None if lambda_bar is None else _gradient(torch, ctx, 4, lambda_bar),
                wrench_bar, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, x, forces, wrenches = ctx.saved_tensors
        native = _batch._aba_jvp_robot_major if ctx.first else _batch._rnea_jvp_robot_major
        force_tangents = (None if forces is None else
                          _host_array(_tangent(torch, dforces, forces)))
        wrench_tangents = (None if wrenches is None or dwrenches is None
                           else _native_wrenches(dwrenches))
        result = native(ctx.workspace, _host_array(q_value), _host_array(v), _host_array(x),
                        _host_array(_tangent(torch, dq, v)), _host_array(_tangent(torch, dv, v)),
                        _host_array(_tangent(torch, dx, x)), contacts=ctx.contacts,
                        contact_forces=_optional_host(torch, forces),
                        contact_force_tangents=force_tangents,
                        external_forces=_native_wrenches(wrenches),
                        external_force_tangents=wrench_tangents)[1]
        return torch.from_numpy(result).to(dtype=ctx.dtype)


@_tracks_parameters
class _CudaContactDynamicsImpl:
    """The CUDA counterpart of _ContactDynamicsImpl. q_value may be a CPU-built Configuration's,
    uploaded once, with q_bar downloaded once, as for the other CUDA dynamics."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, forces, wrenches, model, contacts,
                threads_per_block, device_index, first):
        torch = _require_torch()
        ctx.device_index, ctx.contacts, ctx.first = device_index, contacts, first
        ctx.dtype = v.dtype
        ctx.q_value_was_cuda = q_value.is_cuda
        if contacts is None:
            ctx.device_model, ctx.cuda_batch = _cuda_workspace(
                model, v.shape[0], threads_per_block, device_index)
            ctx.owned = True
        else:
            ctx.cuda_batch, ctx.owned = _cuda_contact_workspace(
                model, contacts, v.shape[0], threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        v_c, x_c = v.contiguous(), x.contiguous()
        f_c = None if forces is None else forces.contiguous()
        w_c = None if wrenches is None else wrenches.contiguous()
        ctx.save_for_backward(v_c, x_c, f_c, w_c)
        ctx.save_for_forward(v_c, x_c, f_c, w_c)
        stream = _current_stream_handle(torch, device_index)
        _CudaContactDynamicsImpl._upload(ctx, v_c, x_c, f_c, w_c, stream)
        result = (_cuda.aba_cuda if first else _cuda.rnea_cuda)(ctx.cuda_batch, stream=stream)
        _CudaContactDynamicsImpl._release(ctx, w_c, stream)
        return result

    @staticmethod
    def _upload(ctx, v, x, forces, wrenches, stream, tangents=None, wrench_tangents=None):
        if ctx.contacts is not None:
            _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v, stream=stream,
                                   **{"tau" if ctx.first else "a": x})
        if ctx.contacts is not None:
            ctx.cuda_batch.upload_contact_forces_cuda(forces=forces, tangents=tangents,
                                                      stream=stream)
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, wrenches, wrench_tangents, stream)

    @staticmethod
    def _release(ctx, wrenches, stream):
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, None, None, stream)
        if ctx.contacts is not None:
            _release_contacts(ctx)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        v_c, x_c, f_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _CudaContactDynamicsImpl._upload(ctx, v_c, x_c, f_c, w_c, stream)
        batch = ctx.cuda_batch
        if ctx.first:
            batch.upload_cotangents_cuda(a_bar=grad.contiguous(), stream=stream)
            _, x_bar, q_bar, v_bar = _cuda.aba_vjp_cuda(batch, stream=stream)
            torque_bar = x_bar
        else:
            batch.upload_cotangents_cuda(tau_bar=grad.contiguous(), stream=stream)
            _, q_bar, v_bar, x_bar = _cuda.rnea_vjp_cuda(batch, stream=stream)
            torque_bar = grad
        lambda_bar = (batch.contact_force_bar_cuda(stream=stream) if ctx.contacts is not None
                      else None)
        _CudaContactDynamicsImpl._release(ctx, w_c, stream)
        wrench_bar = None
        if w_c is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(torch, ctx, None, torque_bar.detach(),
                                           1.0 if ctx.first else -1.0)
        q_bar = q_bar if ctx.q_value_was_cuda else q_bar.cpu()
        return None, q_bar, v_bar, x_bar, lambda_bar, wrench_bar, None, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dforces, dwrenches, *_):
        torch = _require_torch()
        v_c, x_c, f_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        tangents = None if f_c is None else _tangent(torch, dforces, f_c)
        wrench_tangents = None if w_c is None else _tangent(torch, dwrenches, w_c)
        _CudaContactDynamicsImpl._upload(ctx, v_c, x_c, f_c, w_c, stream, tangents=tangents,
                                         wrench_tangents=wrench_tangents)
        batch = ctx.cuda_batch
        batch.upload_tangents_cuda(dq=_tangent(torch, dq, v_c), dv=_tangent(torch, dv, v_c),
                                   stream=stream,
                                   **{"dtau" if ctx.first else "da": _tangent(torch, dx, x_c)})
        result = (_cuda.aba_jvp_cuda if ctx.first else _cuda.rnea_jvp_cuda)(batch, stream=stream)
        if f_c is not None:
            batch.clear_contact_force_tangents()
        _CudaContactDynamicsImpl._release(ctx, w_c, stream)
        return result


def _contact_dynamics(model, q, v, x, contacts, forces, first, threads, threads_per_block,
                      workspace, wrenches=None):
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, x)
    q_value, q_carrier = _contact_q(torch, model, q, device_index)
    forces = None if contacts is None else _contact_forces(torch, contacts, forces, v)
    wrenches = _external_wrenches(torch, model, wrenches, v)
    if device_index is None:
        return _get_function(torch, _ContactDynamicsImpl).apply(
            q_value, q_carrier, v, x, forces, wrenches, model, contacts, threads, first)
    device = torch.device("cuda", device_index)
    _check_cuda_companions(torch, device, (v, "v"), (x, "tau" if first else "a"), nv=model.nv)
    return _get_function(torch, _CudaContactDynamicsImpl).apply(
        q_value, q_carrier, v, x, forces, wrenches, model, contacts, threads_per_block,
        device_index, first)


@_tracks_parameters
class _ContactAccelerationImpl:
    """The contact accelerations, on the CPU."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, contacts, threads):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        _check_tensor(torch, a, "a", model.nv)
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype, ctx.contacts = v.dtype, contacts
        ctx.save_for_backward(q_value, v, a)
        ctx.save_for_forward(q_value, v, a)
        r = _batch._contact_acceleration_robot_major(
            ctx.workspace, contacts, _host_array(q_value), _host_array(v), _host_array(a))
        return torch.from_numpy(r).to(dtype=v.dtype)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        q_value, v, a = ctx.saved_tensors
        _, q_bar, v_bar, a_bar = _batch._contact_acceleration_vjp_robot_major(
            ctx.workspace, ctx.contacts, _host_array(q_value), _host_array(v), _host_array(a),
            _host_array(grad.contiguous()))
        return (None, _gradient(torch, ctx, 1, q_bar), _gradient(torch, ctx, 2, v_bar),
                _gradient(torch, ctx, 3, a_bar), None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        q_value, v, a = ctx.saved_tensors
        _, dr = _batch._contact_acceleration_jvp_robot_major(
            ctx.workspace, ctx.contacts, _host_array(q_value), _host_array(v), _host_array(a),
            _host_array(_tangent(torch, dq, v)), _host_array(_tangent(torch, dv, v)),
            _host_array(_tangent(torch, da, a)))
        return torch.from_numpy(dr).to(dtype=ctx.dtype)


@_tracks_parameters
class _CudaContactAccelerationImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, contacts, threads_per_block, device_index):
        torch = _require_torch()
        ctx.device_index, ctx.contacts = device_index, contacts
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.cuda_batch, ctx.owned = _cuda_contact_workspace(
            model, contacts, v.shape[0], threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        v_c, a_c = v.contiguous(), a.contiguous()
        ctx.save_for_backward(v_c, a_c)
        ctx.save_for_forward(v_c, a_c)
        stream = _current_stream_handle(torch, device_index)
        _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, a=a_c, stream=stream)
        r = _cuda.contact_acceleration_cuda(ctx.cuda_batch, stream=stream)
        _release_contacts(ctx)
        return r

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        v_c, a_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, a=a_c, stream=stream)
        _, q_bar, v_bar, a_bar = _cuda.contact_acceleration_vjp_cuda(
            ctx.cuda_batch, grad.contiguous(), stream=stream)
        _release_contacts(ctx)
        q_bar = q_bar if ctx.q_value_was_cuda else q_bar.cpu()
        return None, q_bar, v_bar, a_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        v_c, a_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v_c, a=a_c, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dq=_tangent(torch, dq, v_c), dv=_tangent(torch, dv, v_c),
                                            da=_tangent(torch, da, a_c), stream=stream)
        _, dr = _cuda.contact_acceleration_jvp_cuda(ctx.cuda_batch, stream=stream)
        _release_contacts(ctx)
        return dr


@_tracks_parameters
class _ContactTransposeImpl:
    """Jc^T lambda, on the CPU."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, forces, model, contacts, threads):
        torch = _require_torch()
        ctx.workspace = _workspace(model, forces.shape[0], threads)
        ctx.dtype, ctx.contacts, ctx.nv = forces.dtype, contacts, model.nv
        ctx.save_for_backward(q_value, forces)
        ctx.save_for_forward(q_value, forces)
        y = _batch._contact_jacobian_transpose_matvec_robot_major(
            ctx.workspace, contacts, _host_array(q_value), _host_array(forces))
        return torch.from_numpy(y).to(dtype=forces.dtype)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        q_value, forces = ctx.saved_tensors
        _, q_bar, lambda_bar = _batch._contact_jacobian_transpose_matvec_vjp_robot_major(
            ctx.workspace, ctx.contacts, _host_array(q_value), _host_array(grad.contiguous()),
            _host_array(forces))
        return (None, _gradient(torch, ctx, 1, q_bar), _gradient(torch, ctx, 2, lambda_bar),
                None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dforces, *_):
        torch = _require_torch()
        q_value, forces = ctx.saved_tensors
        dq = dq if dq is not None else torch.zeros(forces.shape[0], ctx.nv, dtype=ctx.dtype)
        _, dy = _batch._contact_jacobian_transpose_matvec_jvp_robot_major(
            ctx.workspace, ctx.contacts, _host_array(q_value), _host_array(dq.contiguous()),
            _host_array(forces), contact_force_tangents=_host_array(_tangent(torch, dforces, forces)))
        return torch.from_numpy(dy).to(dtype=ctx.dtype)


@_tracks_parameters
class _CudaContactTransposeImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, forces, model, contacts, threads_per_block, device_index):
        torch = _require_torch()
        ctx.device_index, ctx.contacts, ctx.nv = device_index, contacts, model.nv
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.cuda_batch, ctx.owned = _cuda_contact_workspace(
            model, contacts, forces.shape[0], threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=forces.device, non_blocking=True)
        f_c = forces.contiguous()
        ctx.save_for_backward(f_c)
        ctx.save_for_forward(f_c)
        stream = _current_stream_handle(torch, device_index)
        _CudaContactTransposeImpl._upload(ctx, f_c, stream)
        y = _cuda.contact_jacobian_transpose_matvec_cuda(ctx.cuda_batch, stream=stream)
        _release_contacts(ctx)
        return y

    @staticmethod
    def _upload(ctx, forces, stream, tangents=None):
        _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_contact_forces_cuda(forces=forces, tangents=tangents, stream=stream)

    @staticmethod
    def backward(ctx, grad):
        torch = _require_torch()
        (f_c,) = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _CudaContactTransposeImpl._upload(ctx, f_c, stream)
        _, q_bar, lambda_bar = _cuda.contact_jacobian_transpose_matvec_vjp_cuda(
            ctx.cuda_batch, grad.contiguous(), stream=stream)
        _release_contacts(ctx)
        q_bar = q_bar if ctx.q_value_was_cuda else q_bar.cpu()
        return None, q_bar, lambda_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dforces, *_):
        torch = _require_torch()
        (f_c,) = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _CudaContactTransposeImpl._upload(ctx, f_c, stream, tangents=_tangent(torch, dforces, f_c))
        zero = torch.zeros(f_c.shape[0], ctx.nv, dtype=f_c.dtype, device=f_c.device)
        ctx.cuda_batch.upload_tangents_cuda(dq=_tangent(torch, dq, zero), stream=stream)
        _, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(ctx.cuda_batch, stream=stream)
        ctx.cuda_batch.clear_contact_force_tangents()
        _release_contacts(ctx)
        return dy


def contact_acceleration(model: Any, contacts: Any, q: Any, v: Any, a: Any, *, threads: int = 0,
                         threads_per_block: int = 0, workspace: Any = None):
    """The contact accelerations, (batch, force_dimension): the gravity-free classical acceleration of
    each point contact and the time derivative of each wrench contact's twist, in their coordinates;
    the residual that the inverse-dynamics formulations set to zero. It is Jc a + dJc v, except for
    a point contact in LOCAL axes, where the classical acceleration adds w x (Jc v), zero at rest.
    Differentiable in (q, v, a), forward and reverse mode. Dispatch as for `rnea`."""
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, a)
    q_value, q_carrier = _contact_q(torch, model, q, device_index)
    if device_index is None:
        return _get_function(torch, _ContactAccelerationImpl).apply(
            q_value, q_carrier, v, a, model, contacts, threads)
    _check_cuda_companions(torch, torch.device("cuda", device_index), (v, "v"), (a, "a"),
                           nv=model.nv)
    return _get_function(torch, _CudaContactAccelerationImpl).apply(
        q_value, q_carrier, v, a, model, contacts, threads_per_block, device_index)


def contact_jacobian_transpose_matvec(model: Any, contacts: Any, q: Any, contact_forces: Any, *,
                                      threads: int = 0, threads_per_block: int = 0,
                                      workspace: Any = None):
    """Jc^T lambda, (batch, nv): the generalized force of the contact forces (batch,
    force_dimension), without forming Jc. Differentiable in q and the forces. Dispatch as for
    `rnea`, from the forces' device for a `Configuration`."""
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, contact_forces)
    q_value, q_carrier = _contact_q(torch, model, q, device_index)
    forces = _contact_forces(torch, contacts, contact_forces, contact_forces)
    if device_index is None:
        _check_tensor(torch, forces, "contact_forces", contacts.force_dimension)
        return _get_function(torch, _ContactTransposeImpl).apply(
            q_value, q_carrier, forces, model, contacts, threads)
    return _get_function(torch, _CudaContactTransposeImpl).apply(
        q_value, q_carrier, forces, model, contacts, threads_per_block, device_index)


# ---- constrained dynamics ----------------------------------------------------------------------
# (a, lambda) of constrained_aba and (v_plus, impulse) of impulse_dynamics, two outputs of one
# autograd Function: the derivatives are those of the converged solve (implicit function theorem),
# with the references as constants. `first` selects constrained_aba (x = tau) over the impulses
# (x unused, `restitution` set).
def _constraint_references(torch, contacts: Any, references: Any, like: Any) -> Any:
    if references is None:
        return None
    shape = (like.shape[0], 7 * contacts.size)
    if tuple(references.shape) != shape:
        raise ValueError(f"references must have shape {shape}; got {tuple(references.shape)}")
    return references.detach().to(dtype=like.dtype, device=like.device).contiguous()


@_tracks_parameters
class _ConstrainedDynamicsImpl:
    """constrained_aba or impulse_dynamics on the CPU; wrenches are constrained_aba's body-local
    external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, wrenches, model, contacts, settings, references,
                restitution, threads, first, guess):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        if first:
            _check_tensor(torch, x, "tau", model.nv)
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype, ctx.contacts, ctx.first = v.dtype, contacts, first
        ctx.settings, ctx.restitution = settings, restitution
        ctx.references = None if references is None else _host_array(references)
        ctx.save_for_backward(q_value, v, x, wrenches)
        ctx.save_for_forward(q_value, v, x, wrenches)
        arrays = (_host_array(q_value), _host_array(v))
        guess = None if guess is None else _host_array(guess)
        if first:
            y, lam, _ = _batch._constrained_aba_robot_major(
                ctx.workspace, contacts, *arrays, _host_array(x), settings=settings,
                references=ctx.references, lambda_guess=guess,
                external_forces=_native_wrenches(wrenches))
        else:
            y, lam, _ = _batch._impulse_dynamics_robot_major(
                ctx.workspace, contacts, *arrays, restitution=restitution, settings=settings,
                impulse_guess=guess)
        # The derivatives start from these forces: the same solution, without refinements.
        ctx.forces = lam
        return torch.from_numpy(y).to(dtype=v.dtype), torch.from_numpy(lam).to(dtype=v.dtype)

    @staticmethod
    def backward(ctx, grad_y, grad_lambda):
        torch = _require_torch()
        q_value, v, x, wrenches = ctx.saved_tensors
        arrays = (_host_array(q_value), _host_array(v))
        lambda_bar = None if grad_lambda is None else _host_array(grad_lambda.contiguous())
        y_bar = _host_array(_tangent(torch, grad_y, v))
        wrench_bar = None
        if ctx.first:
            _, _, q_bar, v_bar, x_bar, _ = _batch._constrained_aba_vjp_robot_major(
                ctx.workspace, ctx.contacts, *arrays, _host_array(x), y_bar,
                lambda_bar=lambda_bar, settings=ctx.settings, references=ctx.references,
                lambda_guess=ctx.forces, external_forces=_native_wrenches(wrenches))
            if wrenches is not None and ctx.needs_input_grad[4]:
                wrench_bar = _wrench_cotangent(
                    torch, ctx, q_value, torch.from_numpy(x_bar).to(dtype=ctx.dtype), 1.0)
        else:
            _, _, q_bar, v_bar, _ = _batch._impulse_dynamics_vjp_robot_major(
                ctx.workspace, ctx.contacts, *arrays, y_bar, impulse_bar=lambda_bar,
                restitution=ctx.restitution, settings=ctx.settings, impulse_guess=ctx.forces)
            x_bar = None
        return (None, _gradient(torch, ctx, 1, q_bar), _gradient(torch, ctx, 2, v_bar),
                None if x_bar is None else _gradient(torch, ctx, 3, x_bar), wrench_bar,
                None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dwrenches, *_):
        torch = _require_torch()
        q_value, v, x, wrenches = ctx.saved_tensors
        arrays = (_host_array(q_value), _host_array(v))
        tangents = (_host_array(_tangent(torch, dq, v)), _host_array(_tangent(torch, dv, v)))
        if ctx.first:
            _, _, dy, dlam, _ = _batch._constrained_aba_jvp_robot_major(
                ctx.workspace, ctx.contacts, *arrays, _host_array(x), *tangents,
                _host_array(_tangent(torch, dx, x)), settings=ctx.settings,
                references=ctx.references, lambda_guess=ctx.forces,
                external_forces=_native_wrenches(wrenches),
                external_force_tangents=None if wrenches is None else _native_wrenches(dwrenches))
        else:
            _, _, dy, dlam, _ = _batch._impulse_dynamics_jvp_robot_major(
                ctx.workspace, ctx.contacts, *arrays, *tangents, restitution=ctx.restitution,
                settings=ctx.settings, impulse_guess=ctx.forces)
        return (torch.from_numpy(dy).to(dtype=ctx.dtype),
                torch.from_numpy(dlam).to(dtype=ctx.dtype))


@_tracks_parameters
class _CudaConstrainedDynamicsImpl:
    """The CUDA counterpart of _ConstrainedDynamicsImpl, on the set's batch."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, wrenches, model, contacts, settings, references,
                restitution, threads_per_block, device_index, first, guess):
        torch = _require_torch()
        ctx.device_index, ctx.contacts, ctx.first = device_index, contacts, first
        ctx.dtype = v.dtype
        ctx.settings, ctx.restitution, ctx.references = settings, restitution, references
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.cuda_batch, ctx.owned = _cuda_contact_workspace(
            model, contacts, v.shape[0], threads_per_block, device_index)
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        v_c, x_c = v.contiguous(), x.contiguous()
        w_c = None if wrenches is None else wrenches.contiguous()
        ctx.save_for_backward(v_c, x_c, w_c)
        ctx.save_for_forward(v_c, x_c, w_c)
        stream = _current_stream_handle(torch, device_index)
        _CudaConstrainedDynamicsImpl._upload(ctx, v_c, x_c, w_c, stream)
        guess = None if guess is None else guess.detach().contiguous()
        if first:
            result = _cuda.constrained_aba_cuda(ctx.cuda_batch, settings=settings,
                                                references=references, lambda_guess=guess,
                                                stream=stream)
        else:
            result = _cuda.impulse_dynamics_cuda(ctx.cuda_batch, restitution=restitution,
                                                 settings=settings, impulse_guess=guess,
                                                 stream=stream)
        _CudaConstrainedDynamicsImpl._release(ctx, w_c, stream)
        # The derivatives start from these forces: the same solution, without refinements.
        ctx.forces = result[1].detach()
        return result

    @staticmethod
    def _upload(ctx, v, x, wrenches, stream, wrench_tangents=None):
        _attach_contacts(ctx)
        if ctx.first:
            ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v, tau=x, stream=stream)
        else:
            ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v, stream=stream)
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, wrenches, wrench_tangents, stream)

    @staticmethod
    def _release(ctx, wrenches, stream):
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, None, None, stream)
        _release_contacts(ctx)

    @staticmethod
    def backward(ctx, grad_y, grad_lambda):
        torch = _require_torch()
        v_c, x_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _CudaConstrainedDynamicsImpl._upload(ctx, v_c, x_c, w_c, stream)
        y_bar = _tangent(torch, grad_y, v_c)
        lambda_bar = None if grad_lambda is None else grad_lambda.contiguous()
        if ctx.first:
            _, _, q_bar, v_bar, x_bar = _cuda.constrained_aba_vjp_cuda(
                ctx.cuda_batch, y_bar, lambda_bar=lambda_bar, settings=ctx.settings,
                references=ctx.references, lambda_guess=ctx.forces, stream=stream)
        else:
            _, _, q_bar, v_bar = _cuda.impulse_dynamics_vjp_cuda(
                ctx.cuda_batch, y_bar, impulse_bar=lambda_bar, restitution=ctx.restitution,
                settings=ctx.settings, impulse_guess=ctx.forces, stream=stream)
            x_bar = None
        _CudaConstrainedDynamicsImpl._release(ctx, w_c, stream)
        wrench_bar = None
        if w_c is not None and ctx.needs_input_grad[4]:
            wrench_bar = _wrench_cotangent(torch, ctx, None, x_bar.detach(), 1.0)
        q_bar = q_bar if ctx.q_value_was_cuda else q_bar.cpu()
        return (None, q_bar, v_bar, x_bar, wrench_bar,
                None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dwrenches, *_):
        torch = _require_torch()
        v_c, x_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _CudaConstrainedDynamicsImpl._upload(
            ctx, v_c, x_c, w_c, stream,
            wrench_tangents=None if w_c is None else _tangent(torch, dwrenches, w_c))
        batch = ctx.cuda_batch
        if ctx.first:
            batch.upload_tangents_cuda(dq=_tangent(torch, dq, v_c), dv=_tangent(torch, dv, v_c),
                                       dtau=_tangent(torch, dx, x_c), stream=stream)
            result = _cuda.constrained_aba_jvp_cuda(batch, settings=ctx.settings,
                                                    references=ctx.references,
                                                    lambda_guess=ctx.forces, stream=stream)
        else:
            batch.upload_tangents_cuda(dq=_tangent(torch, dq, v_c), dv=_tangent(torch, dv, v_c),
                                       stream=stream)
            result = _cuda.impulse_dynamics_jvp_cuda(batch, restitution=ctx.restitution,
                                                     settings=ctx.settings,
                                                     impulse_guess=ctx.forces, stream=stream)
        _CudaConstrainedDynamicsImpl._release(ctx, w_c, stream)
        return result[2], result[3]


def _constraint_guess(torch, contacts, guess, like, name):
    """The warm start's forces, (batch, force_dimension), a constant on `like`'s device."""
    if guess is None:
        return None
    if not torch.is_tensor(guess):
        guess = torch.as_tensor(guess)
    shape = (like.shape[0], contacts.force_dimension)
    if tuple(guess.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}; got {tuple(guess.shape)}")
    return guess.detach().to(dtype=like.dtype, device=like.device).contiguous()


def _constrained_dynamics(model, q, v, x, contacts, settings, references, restitution, first,
                          threads, threads_per_block, workspace, guess=None, wrenches=None):
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, x)
    q_value, q_carrier = _contact_q(torch, model, q, device_index)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, guess, v,
                              "lambda_guess" if first else "impulse_guess")
    wrenches = _external_wrenches(torch, model, wrenches, v)
    if device_index is None:
        return _get_function(torch, _ConstrainedDynamicsImpl).apply(
            q_value, q_carrier, v, x, wrenches, model, contacts, settings, references,
            restitution, threads, first, guess)
    device = torch.device("cuda", device_index)
    _check_cuda_companions(torch, device, (v, "v"), (x, "tau" if first else "v"), nv=model.nv)
    return _get_function(torch, _CudaConstrainedDynamicsImpl).apply(
        q_value, q_carrier, v, x, wrenches, model, contacts, settings, references, restitution,
        threads_per_block, device_index, first, guess)


def constrained_aba(model: Any, contacts: Any, q: Any, v: Any, tau: Any, *, settings: Any = None,
                    references: Any = None, lambda_guess: Any = None, external_forces: Any = None,
                    threads: int = 0, threads_per_block: int = 0, workspace: Any = None):
    """The forward dynamics under contacts: (a, lambda), (batch, nv) and (batch, force_dimension),
    with M a + h - Jc^T lambda = tau and contact_acceleration(a) (plus the Baumgarte terms of
    `settings`, an `articulus.ConstraintSettings`) zero. `references` ((batch, 7 * contacts): per
    contact a unit quaternion w, x, y, z and a position, as a free-flyer configuration) are the
    placements of the Kp term, constants for the derivatives. Differentiable in (q, v, tau), forward and reverse mode, through the converged
    solve; with redundant contacts lambda is the least-norm force and its cotangent is projected
    onto what can change it. Dispatch as for `aba`. The solve's status is not returned: see
    `articulus.batch.constrained_aba` (CPU) or `Batch.download_constraint_status` (CUDA).
    `lambda_guess` ((batch, force_dimension), a constant), for example the previous step's lambda,
    warm-starts the recursive solver; with redundant contacts lambda is then the solution nearest
    the guess instead of the least-norm one. `external_forces` ((batch, num_bodies, 6), body-local
    wrenches as `aba`'s) are differentiable as well."""
    return _constrained_dynamics(model, q, v, tau, contacts, settings, references, 0.0, True,
                                 threads, threads_per_block, workspace, lambda_guess,
                                 external_forces)


def impulse_dynamics(model: Any, contacts: Any, q: Any, v: Any, *, restitution: float = 0.0,
                     settings: Any = None, impulse_guess: Any = None, threads: int = 0,
                     threads_per_block: int = 0, workspace: Any = None):
    """The velocities after an impact and the impulses: (v_plus, impulse), with
    M (v_plus - v) = Jc^T impulse and Jc v_plus = -restitution Jc v. Differentiable in (q, v),
    forward and reverse mode. Dispatch as for `aba`. `impulse_guess` warm-starts the recursive
    solver as `lambda_guess` does for `constrained_aba`."""
    return _constrained_dynamics(model, q, v, v, contacts, settings, None, restitution, False,
                                 threads, threads_per_block, workspace, impulse_guess)


# ---- semi-implicit Euler steps ------------------------------------------------------------------
# step and constrained_step: (q, v, tau) -> (q_next, v_next[, lambda]) as one autograd node. q_next
# leaves as (value, carrier) like any Configuration: the value is the native q_next, the carrier
# its tangent-shaped stand-in, holding the trivial joints' own coordinates, so that it is q_next
# itself for a model without manifold joints.
def _step_carrier(torch, model, q_next: np.ndarray, dtype) -> Any:
    carrier = np.zeros((q_next.shape[0], model.nv), dtype=q_next.dtype)
    for wrapper, q_offset, nq, v_offset, nv in _model_layout(model).segments:
        if wrapper is None:
            carrier[:, v_offset:v_offset + nv] = q_next[:, q_offset:q_offset + nq]
    return _unflatten(torch, carrier, (carrier.shape[0],), dtype)


def _step_result(model, q, value, carrier):
    if isinstance(q, Configuration):
        return Configuration._assembled(model, value, carrier)
    return carrier


def _optional_host(torch, tensor):
    """A cotangent or tangent's memory, or None for a zero one."""
    if tensor is None:
        return None
    return _host_array(tensor.contiguous())


@_tracks_parameters
class _StepImpl:
    """step on the CPU: forces are the given contact forces (None without contacts), wrenches the
    body-local external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, threads):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        _check_tensor(torch, tau, "tau", model.nv)
        ctx.model, ctx.contacts, ctx.dt = model, contacts, dt
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype = v.dtype
        native_forces = None if contacts is None else _host_array(forces)
        q_next, v_next = _batch._step_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(v), _host_array(tau), dt,
            external_forces=_native_wrenches(wrenches), contacts=contacts,
            contact_forces=native_forces)
        ctx.v_next = v_next
        ctx.save_for_backward(q_value, v, tau, forces, wrenches)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches)
        value = _unflatten(torch, q_next, (q_next.shape[0],), v.dtype)
        ctx.mark_non_differentiable(value)
        return (value, _step_carrier(torch, model, q_next, v.dtype),
                _unflatten(torch, v_next, (v_next.shape[0],), v.dtype))

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches = ctx.saved_tensors
        native_forces = None if ctx.contacts is None else _host_array(forces)
        result = _batch._step_vjp_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(v), _host_array(tau), ctx.dt,
            ctx.v_next, q_next_bar=_optional_host(torch, grad_carrier),
            v_next_bar=_optional_host(torch, grad_v), external_forces=_native_wrenches(wrenches),
            contacts=ctx.contacts, contact_forces=native_forces)
        q_bar, v_bar, tau_bar = result[:3]
        forces_bar = result[3] if ctx.contacts is not None else None
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(
                torch, ctx, q_value, torch.from_numpy(tau_bar).to(dtype=ctx.dtype), 1.0)
        return (None, _gradient(torch, ctx, 1, q_bar), _gradient(torch, ctx, 2, v_bar),
                _gradient(torch, ctx, 3, tau_bar),
                None if forces_bar is None else _gradient(torch, ctx, 4, forces_bar),
                wrench_bar, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches = ctx.saved_tensors
        native_forces = None if ctx.contacts is None else _host_array(forces)
        force_tangents = (None if ctx.contacts is None or dforces is None
                          else _host_array(dforces.contiguous()))
        _, _, dq_next, dv_next = _batch._step_jvp_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(v), _host_array(tau),
            _host_array(_tangent(torch, dq, v)), _host_array(_tangent(torch, dv, v)),
            _host_array(_tangent(torch, dtau, tau)), ctx.dt,
            external_forces=_native_wrenches(wrenches),
            external_force_tangents=None if wrenches is None else _native_wrenches(dwrenches),
            contacts=ctx.contacts, contact_forces=native_forces,
            contact_force_tangents=force_tangents)
        return (None, torch.from_numpy(dq_next).to(dtype=ctx.dtype),
                torch.from_numpy(dv_next).to(dtype=ctx.dtype))


@_tracks_parameters
class _ConstrainedStepImpl:
    """constrained_step on the CPU: forces are the applied forces (None without them), wrenches the
    body-local external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings,
                references, guess, applied, dt, threads):
        torch = _require_torch()
        _check_tensor(torch, v, "v", model.nv)
        _check_tensor(torch, tau, "tau", model.nv)
        ctx.model, ctx.contacts, ctx.applied, ctx.dt = model, contacts, applied, dt
        ctx.settings = settings
        ctx.references = None if references is None else _host_array(references)
        ctx.workspace = _workspace(model, v.shape[0], threads)
        ctx.dtype = v.dtype
        native_forces = None if applied is None else _host_array(forces)
        q_next, v_next, lam, _ = _batch._constrained_step_robot_major(
            ctx.workspace, contacts, _host_array(q_value), _host_array(v), _host_array(tau), dt,
            settings=settings, references=ctx.references,
            lambda_guess=None if guess is None else _host_array(guess),
            external_forces=_native_wrenches(wrenches), applied=applied,
            applied_forces=native_forces)
        # The derivatives start from these forces, as constrained_aba's.
        ctx.forces, ctx.v_next = lam, v_next
        ctx.save_for_backward(q_value, v, tau, forces, wrenches)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches)
        value = _unflatten(torch, q_next, (q_next.shape[0],), v.dtype)
        ctx.mark_non_differentiable(value)
        return (value, _step_carrier(torch, model, q_next, v.dtype),
                _unflatten(torch, v_next, (v_next.shape[0],), v.dtype),
                _unflatten(torch, lam, (lam.shape[0],), v.dtype))

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v, grad_lambda):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches = ctx.saved_tensors
        native_forces = None if ctx.applied is None else _host_array(forces)
        result = _batch._constrained_step_vjp_robot_major(
            ctx.workspace, ctx.contacts, _host_array(q_value), _host_array(v), _host_array(tau),
            ctx.dt, ctx.v_next, q_next_bar=_optional_host(torch, grad_carrier),
            v_next_bar=_optional_host(torch, grad_v),
            lambda_bar=_optional_host(torch, grad_lambda), settings=ctx.settings,
            references=ctx.references, lambda_guess=ctx.forces,
            external_forces=_native_wrenches(wrenches), applied=ctx.applied,
            applied_forces=native_forces)
        q_bar, v_bar, tau_bar = result[1:4]
        forces_bar = result[4] if ctx.applied is not None else None
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(
                torch, ctx, q_value, torch.from_numpy(tau_bar).to(dtype=ctx.dtype), 1.0)
        return (None, _gradient(torch, ctx, 1, q_bar), _gradient(torch, ctx, 2, v_bar),
                _gradient(torch, ctx, 3, tau_bar),
                None if forces_bar is None else _gradient(torch, ctx, 4, forces_bar),
                wrench_bar, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches = ctx.saved_tensors
        native_forces = None if ctx.applied is None else _host_array(forces)
        force_tangents = (None if ctx.applied is None or dforces is None
                          else _host_array(dforces.contiguous()))
        result = _batch._constrained_step_jvp_robot_major(
            ctx.workspace, ctx.contacts, _host_array(q_value), _host_array(v), _host_array(tau),
            _host_array(_tangent(torch, dq, v)), _host_array(_tangent(torch, dv, v)),
            _host_array(_tangent(torch, dtau, tau)), ctx.dt, settings=ctx.settings,
            references=ctx.references, lambda_guess=ctx.forces,
            external_forces=_native_wrenches(wrenches),
            external_force_tangents=None if wrenches is None else _native_wrenches(dwrenches),
            applied=ctx.applied, applied_forces=native_forces,
            applied_force_tangents=force_tangents)
        dq_next, dv_next, dlam = result[3:6]
        return (None, torch.from_numpy(dq_next).to(dtype=ctx.dtype),
                torch.from_numpy(dv_next).to(dtype=ctx.dtype),
                torch.from_numpy(dlam).to(dtype=ctx.dtype))


def _step_cuda_carrier(torch, model, q_next):
    """The CUDA counterpart of _step_carrier, from the (batch, nq) device q_next."""
    carrier = torch.zeros(q_next.shape[0], model.nv, dtype=q_next.dtype, device=q_next.device)
    for wrapper, q_offset, nq, v_offset, nv in _model_layout(model).segments:
        if wrapper is None:
            carrier[:, v_offset:v_offset + nv] = q_next[:, q_offset:q_offset + nq]
    return carrier


class _ContactBatch:
    """A CUDA batch with a contact set attached, as _attach_contacts/_release_contacts use it."""

    __slots__ = ("cuda_batch", "owned", "contacts")

    def __init__(self, model, contacts, batch_size, threads_per_block, device_index):
        self.contacts = contacts
        self.cuda_batch, self.owned = _cuda_contact_workspace(
            model, contacts, batch_size, threads_per_block, device_index)


@_tracks_parameters
class _CudaStepImpl:
    """step on CUDA tensors; q_value may be a CPU-built Configuration's, uploaded once (q_bar
    downloaded once), as for the other CUDA dynamics. forces are the given contact forces."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt,
                threads_per_block, device_index):
        torch = _require_torch()
        ctx.model, ctx.contacts, ctx.dt, ctx.device_index = model, contacts, dt, device_index
        ctx.dtype = v.dtype
        ctx.q_value_was_cuda = q_value.is_cuda
        if contacts is None:
            ctx.device_model, ctx.cuda_batch = _cuda_workspace(
                model, v.shape[0], threads_per_block, device_index)
            ctx.owned = True
        else:
            holder = _ContactBatch(model, contacts, v.shape[0], threads_per_block, device_index)
            ctx.cuda_batch, ctx.owned = holder.cuda_batch, holder.owned
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        v_c, tau_c = v.contiguous(), tau.contiguous()
        f_c = None if forces is None else forces.contiguous()
        w_c = None if wrenches is None else wrenches.contiguous()
        ctx.save_for_backward(v_c, tau_c, f_c, w_c)
        ctx.save_for_forward(v_c, tau_c, f_c, w_c)
        stream = _current_stream_handle(torch, device_index)
        _CudaStepImpl._upload(ctx, v_c, tau_c, f_c, w_c, stream)
        q_next, v_next = _cuda.step_cuda(ctx.cuda_batch, dt, stream=stream)
        _CudaStepImpl._release(ctx, w_c, stream)
        # Detached: an output kept on ctx would close a cycle through its grad_fn.
        ctx.v_next = v_next.detach()
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_cuda_carrier(torch, model, q_next), v_next

    @staticmethod
    def _upload(ctx, v, tau, forces, wrenches, stream, tangents=None, wrench_tangents=None):
        if ctx.contacts is not None:
            _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v, tau=tau, stream=stream)
        if ctx.contacts is not None:
            ctx.cuda_batch.upload_contact_forces_cuda(forces=forces, tangents=tangents,
                                                      stream=stream)
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, wrenches, wrench_tangents, stream)

    @staticmethod
    def _release(ctx, wrenches, stream):
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, None, None, stream)
        if ctx.contacts is not None:
            _release_contacts(ctx)

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v):
        torch = _require_torch()
        v_c, tau_c, f_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        _CudaStepImpl._upload(ctx, v_c, tau_c, f_c, w_c, stream)
        q_bar, v_bar, tau_bar = _cuda.step_vjp_cuda(
            ctx.cuda_batch, ctx.dt, ctx.v_next,
            q_next_bar=None if grad_carrier is None else grad_carrier.contiguous(),
            v_next_bar=None if grad_v is None else grad_v.contiguous(), stream=stream)
        forces_bar = None
        if ctx.contacts is not None:
            forces_bar = ctx.cuda_batch.contact_force_bar_cuda(stream=stream)
        _CudaStepImpl._release(ctx, w_c, stream)
        wrench_bar = None
        if w_c is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(torch, ctx, None, tau_bar.detach(), 1.0)
        q_bar = q_bar if ctx.q_value_was_cuda else q_bar.cpu()
        return None, q_bar, v_bar, tau_bar, forces_bar, wrench_bar, None, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        v_c, tau_c, f_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        tangents = None if ctx.contacts is None else _tangent(torch, dforces, f_c)
        wrench_tangents = None if w_c is None else _tangent(torch, dwrenches, w_c)
        _CudaStepImpl._upload(ctx, v_c, tau_c, f_c, w_c, stream, tangents=tangents,
                              wrench_tangents=wrench_tangents)
        ctx.cuda_batch.upload_tangents_cuda(
            dq=_tangent(torch, dq, v_c), dv=_tangent(torch, dv, v_c),
            dtau=_tangent(torch, dtau, tau_c), stream=stream)
        _, _, dq_next, dv_next = _cuda.step_jvp_cuda(ctx.cuda_batch, ctx.dt, stream=stream)
        if ctx.contacts is not None:
            ctx.cuda_batch.clear_contact_force_tangents()
        _CudaStepImpl._release(ctx, w_c, stream)
        return None, dq_next, dv_next


@_tracks_parameters
class _CudaConstrainedStepImpl:
    """constrained_step on CUDA tensors. The applied forces' J_a^T f_a comes from a second batch,
    holding their set, and is added to tau before the step's batch reads it; the body-local
    wrenches are uploaded to the step's batch."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings,
                references, guess, applied, dt, threads_per_block, device_index):
        torch = _require_torch()
        ctx.model, ctx.contacts, ctx.applied, ctx.dt = model, contacts, applied, dt
        ctx.dtype = v.dtype
        ctx.settings, ctx.references, ctx.device_index = settings, references, device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        holder = _ContactBatch(model, contacts, v.shape[0], threads_per_block, device_index)
        ctx.cuda_batch, ctx.owned = holder.cuda_batch, holder.owned
        ctx.external_batch = (None if applied is None else
                              _ContactBatch(model, applied, v.shape[0], threads_per_block,
                                            device_index))
        ctx.q_cuda = q_value.detach().contiguous().to(device=v.device, non_blocking=True)
        v_c, tau_c = v.contiguous(), tau.contiguous()
        f_c = None if forces is None else forces.contiguous()
        w_c = None if wrenches is None else wrenches.contiguous()
        ctx.save_for_backward(v_c, tau_c, f_c, w_c)
        ctx.save_for_forward(v_c, tau_c, f_c, w_c)
        stream = _current_stream_handle(torch, device_index)
        effective = _CudaConstrainedStepImpl._effective_torque(ctx, tau_c, f_c, stream)
        _CudaConstrainedStepImpl._upload(ctx, v_c, effective, w_c, stream)
        q_next, v_next, lam = _cuda.constrained_step_cuda(
            ctx.cuda_batch, dt, settings=settings, references=references, lambda_guess=guess,
            stream=stream)
        _CudaConstrainedStepImpl._release(ctx, w_c, stream)
        # The derivatives start from these forces, as constrained_aba's (detached: an output
        # kept on ctx would close a cycle through its grad_fn).
        ctx.forces, ctx.v_next = lam.detach(), v_next.detach()
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_cuda_carrier(torch, model, q_next), v_next, lam

    @staticmethod
    def _effective_torque(ctx, tau, forces, stream, dq=None, dforces=None):
        """tau + J_a^T f_a, and with dq its tangent J_a^T df_a + d(J_a^T)[dq] f_a."""
        holder = ctx.external_batch
        if holder is None:
            return tau if dq is None else (tau, None)
        _attach_contacts(holder)
        batch = holder.cuda_batch
        batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        batch.upload_contact_forces_cuda(forces=forces, tangents=dforces, stream=stream)
        if dq is None:
            y = _cuda.contact_jacobian_transpose_matvec_cuda(batch, stream=stream)
            _release_contacts(holder)
            return tau + y
        batch.upload_tangents_cuda(dq=dq, stream=stream)
        y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(batch, stream=stream)
        batch.clear_contact_force_tangents()
        _release_contacts(holder)
        return tau + y, dy

    @staticmethod
    def _upload(ctx, v, tau, wrenches, stream, wrench_tangents=None):
        _attach_contacts(ctx)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, v=v, tau=tau, stream=stream)
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, wrenches, wrench_tangents, stream)

    @staticmethod
    def _release(ctx, wrenches, stream):
        if wrenches is not None:
            _upload_wrenches(ctx.cuda_batch, None, None, stream)
        _release_contacts(ctx)

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v, grad_lambda):
        torch = _require_torch()
        v_c, tau_c, f_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        effective = _CudaConstrainedStepImpl._effective_torque(ctx, tau_c, f_c, stream)
        _CudaConstrainedStepImpl._upload(ctx, v_c, effective, w_c, stream)
        _, q_bar, v_bar, tau_bar = _cuda.constrained_step_vjp_cuda(
            ctx.cuda_batch, ctx.dt, ctx.v_next,
            q_next_bar=None if grad_carrier is None else grad_carrier.contiguous(),
            v_next_bar=None if grad_v is None else grad_v.contiguous(),
            lambda_bar=None if grad_lambda is None else grad_lambda.contiguous(),
            settings=ctx.settings, references=ctx.references, lambda_guess=ctx.forces,
            stream=stream)
        _CudaConstrainedStepImpl._release(ctx, w_c, stream)
        forces_bar = None
        holder = ctx.external_batch
        if holder is not None:
            # tau_bar is also the cotangent of J_a^T f_a: its q_bar and f_bar.
            _attach_contacts(holder)
            holder.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
            holder.cuda_batch.upload_contact_forces_cuda(forces=f_c, stream=stream)
            _, applied_q_bar, forces_bar = _cuda.contact_jacobian_transpose_matvec_vjp_cuda(
                holder.cuda_batch, tau_bar.contiguous(), stream=stream)
            _release_contacts(holder)
            q_bar = q_bar + applied_q_bar
        wrench_bar = None
        if w_c is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(torch, ctx, None, tau_bar.detach(), 1.0)
        q_bar = q_bar if ctx.q_value_was_cuda else q_bar.cpu()
        return (None, q_bar, v_bar, tau_bar, forces_bar, wrench_bar,
                None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        v_c, tau_c, f_c, w_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        dq_c = _tangent(torch, dq, v_c)
        dtau_c = _tangent(torch, dtau, tau_c)
        if ctx.external_batch is None:
            effective = tau_c
        else:
            effective, dy = _CudaConstrainedStepImpl._effective_torque(
                ctx, tau_c, f_c, stream, dq=dq_c, dforces=_tangent(torch, dforces, f_c))
            dtau_c = dtau_c + dy
        _CudaConstrainedStepImpl._upload(
            ctx, v_c, effective, w_c, stream,
            wrench_tangents=None if w_c is None else _tangent(torch, dwrenches, w_c))
        ctx.cuda_batch.upload_tangents_cuda(dq=dq_c, dv=_tangent(torch, dv, v_c), dtau=dtau_c,
                                            stream=stream)
        result = _cuda.constrained_step_jvp_cuda(
            ctx.cuda_batch, ctx.dt, settings=ctx.settings, references=ctx.references,
            lambda_guess=ctx.forces, stream=stream)
        _CudaConstrainedStepImpl._release(ctx, w_c, stream)
        return None, result[3], result[4], result[5]


def _step_dt(dt) -> float:
    dt = float(dt)
    if not math.isfinite(dt):
        raise ValueError("dt must be finite")
    return dt


def step(model: Any, q: Any, v: Any, tau: Any, dt: float, *, external_forces: Any = None,
         contacts: Any = None, contact_forces: Any = None, threads: int = 0,
         threads_per_block: int = 0, workspace: Any = None):
    """One semi-implicit Euler step of the forward dynamics, as one autograd node:
    v_next = v + dt aba(q, v, tau) and q_next = integrate(q, v_next, dt) (the floating base on
    SE(3), every joint on its own group). -> (q_next, v_next): q_next is a `Configuration` when
    `q` is one (`q_next.blocks()` gives its blocks), else a `(batch, nv)` tensor. `contacts` with
    `contact_forces` adds given contact forces, and `external_forces` body-local wrenches
    ((batch, num_bodies, 6)), as for `aba`. Differentiable in q, v, tau and the forces, forward
    and reverse mode; `dt` is a constant."""
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    torch = _require_torch()
    dt = _step_dt(dt)
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, tau)
    q_value, q_carrier = _contact_q(torch, model, q, device_index)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    if device_index is None:
        value, carrier, v_next = _get_function(torch, _StepImpl).apply(
            q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, threads)
    else:
        device = torch.device("cuda", device_index)
        _check_cuda_companions(torch, device, (v, "v"), (tau, "tau"), nv=model.nv)
        if not isinstance(q, Configuration):
            _check_cuda_tensor(torch, q, "q", model.nv)
        value, carrier, v_next = _get_function(torch, _CudaStepImpl).apply(
            q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, threads_per_block,
            device_index)
    return _step_result(model, q, value, carrier), v_next


def constrained_step(model: Any, contacts: Any, q: Any, v: Any, tau: Any, dt: float, *,
                     settings: Any = None, references: Any = None, lambda_guess: Any = None,
                     external_forces: Any = None, applied: Any = None, applied_forces: Any = None,
                     threads: int = 0, threads_per_block: int = 0, workspace: Any = None):
    """One semi-implicit Euler step of the constrained dynamics, as one autograd node:
    (a, lambda) = constrained_aba(q, v, tau + J_a^T f_a; external_forces), v_next = v + dt a and
    q_next = integrate(q, v_next, dt). -> (q_next, v_next, lambda), q_next as for `step`.
    `contacts`, `settings`, `references` and `lambda_guess` are `constrained_aba`'s (pass the
    previous step's lambda as `lambda_guess` to warm-start the recursive solver);
    `external_forces` ((batch, num_bodies, 6)) are body-local wrenches, as `aba`'s, and `applied`
    (an `articulus.ContactSet`) with `applied_forces` ((batch, its force_dimension)) given forces
    at its contacts. Differentiable in q, v, tau and both kinds of forces, forward and reverse
    mode, through the converged solve; `dt` is a constant."""
    if applied is None and applied_forces is not None:
        raise ValueError("applied_forces needs applied=")
    torch = _require_torch()
    dt = _step_dt(dt)
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, v, tau)
    q_value, q_carrier = _contact_q(torch, model, q, device_index)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    forces = None if applied is None else _contact_forces(torch, applied, applied_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    if device_index is None:
        value, carrier, v_next, lam = _get_function(torch, _ConstrainedStepImpl).apply(
            q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings, references,
            guess, applied, dt, threads)
    else:
        device = torch.device("cuda", device_index)
        _check_cuda_companions(torch, device, (v, "v"), (tau, "tau"), nv=model.nv)
        if not isinstance(q, Configuration):
            _check_cuda_tensor(torch, q, "q", model.nv)
        value, carrier, v_next, lam = _get_function(torch, _CudaConstrainedStepImpl).apply(
            q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings, references,
            guess, applied, dt, threads_per_block, device_index)
    return _step_result(model, q, value, carrier), v_next, lam


@_tracks_parameters
class _MassMatvecImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, x, model, threads):
        torch = _require_torch()
        _check_tensor(torch, x, "x", model.nv)
        ctx.model = model
        ctx.workspace = _workspace(model, x.shape[0], threads)
        ctx.dtype = x.dtype
        ctx.save_for_backward(q_value, x)
        ctx.save_for_forward(q_value, x)
        y = _batch._mass_matvec_robot_major(ctx.workspace, _host_array(q_value), _host_array(x))
        return torch.from_numpy(y).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_y):
        torch = _require_torch()
        q_value, x = ctx.saved_tensors
        _, q_bar, x_bar = _batch._mass_matvec_vjp_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(x), _host_array(grad_y))
        return (
            None,
            _gradient(torch, ctx, 1, q_bar),
            _gradient(torch, ctx, 2, x_bar),
            None, None,
        )


@_tracks_parameters
class _CudaMassMatvecImpl:
    """The CUDA counterpart of _MassMatvecImpl; see _CudaAbaImpl for why q/x are saved and
    re-uploaded in backward."""

    @staticmethod
    def forward(ctx, q, x, model, threads_per_block):
        torch = _require_torch()
        _check_cuda_tensor(torch, x, "x", model.nv)
        device_index = q.device.index
        ctx.device_index = device_index
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, x.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        q_c, x_c = q.contiguous(), x.contiguous()
        ctx.save_for_backward(q_c, x_c)
        ctx.save_for_forward(q_c, x_c)
        ctx.cuda_batch.upload_cuda(q=q_c, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(da=x_c, stream=stream)
        return _cuda.mass_matvec_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_y):
        torch = _require_torch()
        q_c, x_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=q_c, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(da=x_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(y_bar=grad_y.contiguous(), stream=stream)
        _, q_bar, x_bar = _cuda.mass_matvec_vjp_cuda(ctx.cuda_batch, stream=stream)
        return q_bar, x_bar, None, None


@_tracks_parameters
class _CudaConfigurationMassMatvecImpl:
    """The Configuration-on-CUDA counterpart of _MassMatvecImpl/_CudaMassMatvecImpl; see
    _CudaConfigurationAbaImpl for the exactly-one-copy-each-way discipline."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, x, model, threads_per_block, device_index):
        torch = _require_torch()
        _check_cuda_tensor(torch, x, "x", model.nv)
        ctx.device_index = device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, x.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        x_c = x.contiguous()
        ctx.save_for_backward(x_c)
        ctx.save_for_forward(x_c)
        ctx.q_cuda = q_value.detach().contiguous().to(device=x.device, non_blocking=True)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(da=x_c, stream=stream)
        return _cuda.mass_matvec_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_y):
        torch = _require_torch()
        (x_c,) = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(da=x_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(y_bar=grad_y.contiguous(), stream=stream)
        _, q_bar_cuda, x_bar = _cuda.mass_matvec_vjp_cuda(ctx.cuda_batch, stream=stream)
        q_bar = q_bar_cuda if ctx.q_value_was_cuda else q_bar_cuda.cpu()
        return None, q_bar, x_bar, None, None, None


def mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None):
    """M(q) @ x, differentiable in both q and x. `q` is a `Configuration`, or a plain
    `(batch, nv)` tensor if `model` has no `so3`/`se2`/`se3` joint. CUDA dispatch, the
    host-round-trip exception for a `Configuration`, and `threads`/`threads_per_block`: see
    `aba`."""
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, x)
    if device_index is None:
        q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _MassMatvecImpl).apply(q_value, q_carrier, x, model, threads)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        device = torch.device("cuda", device_index)
        _check_cuda_companions(torch, device, (x, "x"), nv=model.nv)
        return _get_function(torch, _CudaConfigurationMassMatvecImpl).apply(
            q_value, q_carrier, x, model, threads_per_block, device_index)
    _check_cuda_tensor(torch, q, "q", model.nv)
    _check_cuda_companions(torch, q.device, (x, "x"), nv=model.nv)
    return _get_function(torch, _CudaMassMatvecImpl).apply(q, x, model, threads_per_block)


@_tracks_parameters
class _InverseMassMatvecImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, x, model, threads):
        torch = _require_torch()
        _check_tensor(torch, x, "x", model.nv)
        ctx.model = model
        ctx.workspace = _workspace(model, x.shape[0], threads)
        ctx.dtype = x.dtype
        ctx.save_for_backward(q_value, x)
        ctx.save_for_forward(q_value, x)
        z = _batch._inverse_mass_matvec_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(x))
        return torch.from_numpy(z).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, grad_z):
        torch = _require_torch()
        q_value, x = ctx.saved_tensors
        _, q_bar, x_bar = _batch._inverse_mass_matvec_vjp_robot_major(
            ctx.workspace, _host_array(q_value), _host_array(x), _host_array(grad_z))
        return (
            None,
            _gradient(torch, ctx, 1, q_bar),
            _gradient(torch, ctx, 2, x_bar),
            None, None,
        )


@_tracks_parameters
class _CudaInverseMassMatvecImpl:
    """The CUDA counterpart of _InverseMassMatvecImpl; see _CudaAbaImpl for why q/x are saved and
    re-uploaded in backward."""

    @staticmethod
    def forward(ctx, q, x, model, threads_per_block):
        torch = _require_torch()
        _check_cuda_tensor(torch, x, "x", model.nv)
        device_index = q.device.index
        ctx.device_index = device_index
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, x.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        q_c, x_c = q.contiguous(), x.contiguous()
        ctx.save_for_backward(q_c, x_c)
        ctx.save_for_forward(q_c, x_c)
        ctx.cuda_batch.upload_cuda(q=q_c, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dtau=x_c, stream=stream)
        return _cuda.inverse_mass_matvec_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_z):
        torch = _require_torch()
        q_c, x_c = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=q_c, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dtau=x_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(y_bar=grad_z.contiguous(), stream=stream)
        _, q_bar, x_bar = _cuda.inverse_mass_matvec_vjp_cuda(ctx.cuda_batch, stream=stream)
        return q_bar, x_bar, None, None


@_tracks_parameters
class _CudaConfigurationInverseMassMatvecImpl:
    """The Configuration-on-CUDA counterpart of _InverseMassMatvecImpl/_CudaInverseMassMatvecImpl;
    see _CudaConfigurationAbaImpl for the exactly-one-copy-each-way discipline."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, x, model, threads_per_block, device_index):
        torch = _require_torch()
        _check_cuda_tensor(torch, x, "x", model.nv)
        ctx.device_index = device_index
        ctx.q_value_was_cuda = q_value.is_cuda
        ctx.device_model, ctx.cuda_batch = _cuda_workspace(
            model, x.shape[0], threads_per_block, device_index)
        stream = _current_stream_handle(torch, device_index)
        x_c = x.contiguous()
        ctx.save_for_backward(x_c)
        ctx.save_for_forward(x_c)
        ctx.q_cuda = q_value.detach().contiguous().to(device=x.device, non_blocking=True)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dtau=x_c, stream=stream)
        return _cuda.inverse_mass_matvec_cuda(ctx.cuda_batch, stream=stream, out=_take_out())

    @staticmethod
    def backward(ctx, grad_z):
        torch = _require_torch()
        (x_c,) = ctx.saved_tensors
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=ctx.q_cuda, stream=stream)
        ctx.cuda_batch.upload_tangents_cuda(dtau=x_c, stream=stream)
        ctx.cuda_batch.upload_cotangents_cuda(y_bar=grad_z.contiguous(), stream=stream)
        _, q_bar_cuda, x_bar = _cuda.inverse_mass_matvec_vjp_cuda(ctx.cuda_batch, stream=stream)
        q_bar = q_bar_cuda if ctx.q_value_was_cuda else q_bar_cuda.cpu()
        return None, q_bar, x_bar, None, None, None


def inverse_mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 0,
                        threads_per_block: int = 0,
        workspace: Any = None):
    """M(q)^-1 @ x, differentiable in both q and x. `q` is a `Configuration`, or a plain
    `(batch, nv)` tensor if `model` has no `so3`/`se2`/`se3` joint. CUDA dispatch, the
    host-round-trip exception for a `Configuration`, and `threads`/`threads_per_block`: see
    `aba`."""
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, x)
    if device_index is None:
        q_value, q_carrier = _resolve_q(model, q)
        return _get_function(torch, _InverseMassMatvecImpl).apply(
            q_value, q_carrier, x, model, threads)
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        device = torch.device("cuda", device_index)
        _check_cuda_companions(torch, device, (x, "x"), nv=model.nv)
        return _get_function(torch, _CudaConfigurationInverseMassMatvecImpl).apply(
            q_value, q_carrier, x, model, threads_per_block, device_index)
    _check_cuda_tensor(torch, q, "q", model.nv)
    _check_cuda_companions(torch, q.device, (x, "x"), nv=model.nv)
    return _get_function(torch, _CudaInverseMassMatvecImpl).apply(q, x, model, threads_per_block)


# The batched products behind the differentiable ops below: the coordinate inputs and the 6-vector
# inputs of each native function, in order. On CUDA they travel in the batch's own arrays: `x` and
# `a` share `a`, `dx` and `da` share `da`, and `y_bar` is `tau_bar`.
_PRODUCT_ARGUMENTS = {
    "nonlinear_effects": (("v",), ()),
    "nonlinear_effects_jvp": (("v", "dq", "dv"), ()),
    "nonlinear_effects_vjp": (("v", "y_bar"), ()),
    "generalized_gravity": ((), ()),
    "generalized_gravity_jvp": (("dq",), ()),
    "generalized_gravity_vjp": (("y_bar",), ()),
    "potential_energy_vjp": ((), ()),
    "kinetic_energy_vjp": (("v",), ()),
    "coriolis_matvec": (("v", "x"), ()),
    "coriolis_transpose_matvec": (("v", "x"), ()),
    "coriolis_matvec_jvp": (("v", "x", "dq", "dv", "dx"), ()),
    "coriolis_transpose_matvec_jvp": (("v", "x", "dq", "dv", "dx"), ()),
    "coriolis_matvec_vjp": (("v", "x", "y_bar"), ()),
    "coriolis_transpose_matvec_vjp": (("v", "x", "y_bar"), ()),
    "centroidal_momentum": (("v",), ()),
    "centroidal_map_matvec": (("x",), ()),
    "centroidal_map_transpose_matvec": ((), ("f",)),
    "centroidal_momentum_jvp": (("v", "dq", "dv"), ()),
    "centroidal_map_matvec_jvp": (("x", "dq", "dx"), ()),
    "centroidal_momentum_vjp": (("v",), ("h_bar",)),
    "centroidal_map_matvec_vjp": (("x",), ("h_bar",)),
    "centroidal_map_transpose_matvec_jvp": (("dq",), ("f", "df")),
    "centroidal_map_transpose_matvec_vjp": (("y_bar",), ("f",)),
    "centroidal_momentum_time_variation": (("v", "a"), ()),
    "centroidal_momentum_time_variation_jvp": (("v", "a", "dq", "dv", "da"), ()),
    "centroidal_momentum_time_variation_vjp": (("v", "a"), ("dh_bar",)),
    "centroidal_map_time_variation_matvec": (("v", "x"), ()),
    "centroidal_map_time_variation_transpose_matvec": (("v",), ("f",)),
    "centroidal_map_time_variation_matvec_jvp": (("v", "x", "dq", "dv", "dx"), ()),
    "centroidal_map_time_variation_matvec_vjp": (("v", "x"), ("h_bar",)),
    "centroidal_map_time_variation_transpose_matvec_jvp": (("v", "dq", "dv"), ("f", "df")),
    "centroidal_map_time_variation_transpose_matvec_vjp": (("v", "y_bar"), ("f",)),
}


def _run_product(torch, ctx, name: str, q, _out=False, **arrays):
    """One native product with its results as tensors, on whichever device `ctx` runs on; with
    `_out` on CUDA, into the pending out= of the public call (see _with_out)."""
    coordinates, vectors = _PRODUCT_ARGUMENTS[name]
    if hasattr(ctx, "workspace"):
        result = getattr(_batch, f"_{name}_robot_major")(
            ctx.workspace, _host_array(q),
            *[np.ascontiguousarray(_host_array(arrays[key])) for key in coordinates + vectors])
        if isinstance(result, tuple):
            return tuple(torch.from_numpy(item).to(dtype=ctx.dtype) for item in result)
        return torch.from_numpy(result).to(dtype=ctx.dtype)
    stream = _current_stream_handle(torch, ctx.device_index)
    state = {"q": q.contiguous()}
    tangents = {}
    cotangents = {}
    for key in coordinates:
        value = arrays[key].contiguous()
        if key == "v":
            state["v"] = value
        elif key in ("x", "a"):
            state["a"] = value
        elif key in ("dq", "dv"):
            tangents[key] = value
        elif key in ("dx", "da"):
            tangents["da"] = value
        else:
            cotangents["tau_bar"] = value
    ctx.cuda_batch.upload_cuda(stream=stream, **state)
    if tangents:
        ctx.cuda_batch.upload_tangents_cuda(stream=stream, **tangents)
    if cotangents:
        ctx.cuda_batch.upload_cotangents_cuda(stream=stream, **cotangents)
    return getattr(_cuda, f"{name}_cuda")(
        ctx.cuda_batch, *[arrays[key].contiguous() for key in vectors], stream=stream,
        out=_take_out() if _out else None)


def _product_impl(name: str, inputs: "tuple[tuple[str, int], ...]", primal, cotangent, tangent):
    """A differentiable op from its closed forms. `apply` takes (q_value, q_carrier, *inputs, model,
    threads, device_index), device_index None on the CPU; q_value is what the algorithms read and
    q_carrier what the gradient goes to, as for the other dynamics ops. `primal(run, **inputs)`,
    `cotangent(run, grad, **inputs)` and `tangent(run, dq, tangents, **inputs)` call the native
    products through `run(name, **arrays)`, which already holds the configuration. A primal that
    returns a tuple gets a tuple of gradients in `cotangent`, and `tangent` returns one too."""
    names = tuple(key for key, _ in inputs)

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            torch = _require_torch()
            values, (model, threads, device_index) = rest[:len(names)], rest[len(names):]
            batch = q_value.shape[0]
            ctx.nv, ctx.batch, ctx.dtype = model.nv, batch, q_value.dtype
            if device_index is None:
                ctx.workspace = _workspace(model, batch, threads)
                ctx.save_for_backward(q_value, *values)
                ctx.save_for_forward(q_value, *values)
                ctx.q_is_saved = True
            else:
                ctx.device_index = device_index
                ctx.q_value_was_cuda = q_value.is_cuda
                ctx.device_model, ctx.cuda_batch = _cuda_workspace(
                    model, batch, threads, device_index)
                ctx.q_cuda = q_value.detach().contiguous().to(
                    device=torch.device("cuda", device_index), non_blocking=True)
                values = tuple(value.contiguous() for value in values)
                ctx.save_for_backward(*values)
                ctx.save_for_forward(*values)
                ctx.q_is_saved = False
            return primal(_runner(torch, ctx), **dict(zip(names, values)))

        @staticmethod
        def backward(ctx, *grads):
            torch = _require_torch()
            saved = _saved_inputs(ctx)
            grad = grads[0].detach() if len(grads) == 1 else tuple(g.detach() for g in grads)
            bars = cotangent(_runner(torch, ctx), grad, **dict(zip(names, saved)))
            q_bar = bars[0]
            if not ctx.q_is_saved and not ctx.q_value_was_cuda:
                q_bar = q_bar.cpu()
            return (None, q_bar, *bars[1:], None, None, None)

        @staticmethod
        def jvp(ctx, _q_value, dq, *rest):
            torch = _require_torch()
            saved = _saved_inputs(ctx)
            zero = torch.zeros(ctx.batch, ctx.nv, dtype=ctx.dtype,
                               device=torch.device("cuda", ctx.device_index)
                               if not ctx.q_is_saved else "cpu")
            dq = zero if dq is None else dq.to(device=zero.device)
            tangents = {key: torch.zeros_like(value) if given is None else given
                        for key, value, given in zip(names, saved, rest)}
            return tangent(_runner(torch, ctx), dq, tangents, **dict(zip(names, saved)))

    Impl.__name__ = f"_{name}_ProductImpl"
    return Impl


def _saved_inputs(ctx):
    return ctx.saved_tensors[1:] if ctx.q_is_saved else ctx.saved_tensors


def _runner(torch, ctx):
    q = ctx.saved_tensors[0] if ctx.q_is_saved else ctx.q_cuda

    def run(name, _out=False, **arrays):
        return _run_product(torch, ctx, name, q, _out=_out, **arrays)

    run.ctx = ctx
    run.q = q
    return run


def _apply_product(impl, model, q, inputs, threads, threads_per_block, workspace):
    """Device dispatch of a product op: as `center_of_mass_jacobian`, with `inputs` as (tensor,
    name, last dimension) triples."""
    torch = _require_torch()
    if workspace is not None:
        threads = threads_per_block = workspace
    device_index = _use_cuda_dynamics(model, q, *[value for value, _, _ in inputs])
    if isinstance(q, Configuration):
        q_value, q_carrier = _assemble_configuration(model, q)
        if q_value.is_cuda:
            device_index = q_value.device.index
    else:
        q_value, q_carrier = q, q
    values = [value for value, _, _ in inputs]
    if device_index is None:
        if not isinstance(q, Configuration):
            q_value, q_carrier = _resolve_q(model, q)
        for value, name, dimension in inputs:
            _check_tensor(torch, value, name, dimension)
        return _get_function(torch, impl).apply(q_value, q_carrier, *values, model, threads, None)
    if not isinstance(q, Configuration):
        _check_cuda_tensor(torch, q, "q", model.nv)
    for value, name, dimension in inputs:
        _check_cuda_tensor(torch, value, name, dimension)
    return _get_function(torch, impl).apply(
        q_value, q_carrier, *values, model, threads_per_block, device_index)


def _matvec_impl(name, inputs, primal_name, vjp_name, jvp_name, primal_index, vjp_indices, jvp_index,
                 bar_key, renames=None):
    """A product whose native functions take the same inputs for the primal, tangent and cotangent."""
    renames = renames or {}
    tangent_of = {"v": "dv", "x": "dx", "a": "da", "f": "df"}

    def rename(arrays):
        return {renames.get(key, key): value for key, value in arrays.items()}

    def pick(result, index):
        return result if index is None else result[index]

    def primal(run, **values):
        return pick(run(primal_name, _out=primal_index is None, **rename(values)), primal_index)

    def cotangent(run, grad, **values):
        result = run(vjp_name, **rename(values), **{bar_key: grad})
        return [result[index] for index in vjp_indices]

    def tangent(run, dq, tangents, **values):
        directions = {tangent_of[renames.get(key, key)]: given for key, given in tangents.items()}
        return run(jvp_name, **rename(values), dq=dq, **directions)[jvp_index]

    return _product_impl(name, inputs, primal, cotangent, tangent)


_NonlinearEffectsImpl = _matvec_impl(
    "nonlinear_effects", (("v", 0),), "nonlinear_effects", "nonlinear_effects_vjp",
    "nonlinear_effects_jvp", None, (1, 2), 1, "y_bar")
_GeneralizedGravityImpl = _matvec_impl(
    "generalized_gravity", (), "generalized_gravity", "generalized_gravity_vjp",
    "generalized_gravity_jvp", None, (1,), 1, "y_bar")


def _energy_impl(name: str, inputs: "tuple[tuple[str, int], ...]"):
    """A per-robot energy `(batch,)` from the native call that returns it with its gradients in q
    and in each input: reverse mode scales the gradients, forward mode pairs them with the tangents."""

    def primal(run, **values):
        return run(name, **values)[0].reshape(-1)

    def cotangent(run, grad, **values):
        scale = grad.reshape(-1, 1)
        return [part * scale for part in run(name, **values)[1:]]

    def tangent(run, dq, tangents, **values):
        gradients = run(name, **values)
        result = (gradients[1] * dq).sum(dim=1)
        for (key, _), part in zip(inputs, gradients[2:]):
            if tangents.get(key) is not None:
                result = result + (part * tangents[key]).sum(dim=1)
        return result

    return _product_impl(name, inputs, primal, cotangent, tangent)


_PotentialEnergyImpl = _energy_impl("potential_energy_vjp", ())
_KineticEnergyImpl = _energy_impl("kinetic_energy_vjp", (("v", 0),))
_CoriolisMatvecImpl = _matvec_impl(
    "coriolis_matvec", (("v", 0), ("x", 0)), "coriolis_matvec", "coriolis_matvec_vjp",
    "coriolis_matvec_jvp", None, (1, 2, 3), 1, "y_bar")
_CoriolisTransposeMatvecImpl = _matvec_impl(
    "coriolis_transpose_matvec", (("v", 0), ("x", 0)), "coriolis_transpose_matvec",
    "coriolis_transpose_matvec_vjp", "coriolis_transpose_matvec_jvp", None, (1, 2, 3), 1, "y_bar")
_CentroidalMomentumImpl = _matvec_impl(
    "centroidal_momentum", (("v", 0),), "centroidal_momentum", "centroidal_momentum_vjp",
    "centroidal_momentum_jvp", None, (0, 1), 1, "h_bar")
_CentroidalMapMatvecImpl = _matvec_impl(
    "centroidal_map_matvec", (("x", 0),), "centroidal_map_matvec", "centroidal_map_matvec_vjp",
    "centroidal_map_matvec_jvp", None, (0, 1), 1, "h_bar")
_CentroidalMapTransposeMatvecImpl = _matvec_impl(
    "centroidal_map_transpose_matvec", (("f", 0),), "centroidal_map_transpose_matvec",
    "centroidal_map_transpose_matvec_vjp", "centroidal_map_transpose_matvec_jvp", None, (1, 2), 1,
    "y_bar")
_CentroidalMomentumTimeVariationImpl = _matvec_impl(
    "centroidal_momentum_time_variation", (("v", 0), ("a", 0)), "centroidal_momentum_time_variation",
    "centroidal_momentum_time_variation_vjp", "centroidal_momentum_time_variation_jvp", 1, (0, 1, 2),
    1, "dh_bar")
_CentroidalMapRateMatvecImpl = _matvec_impl(
    "centroidal_map_time_variation_matvec", (("v", 0), ("x", 0)),
    "centroidal_map_time_variation_matvec", "centroidal_map_time_variation_matvec_vjp",
    "centroidal_map_time_variation_matvec_jvp", None, (0, 1, 2), 1, "h_bar")
_CentroidalMapRateTransposeMatvecImpl = _matvec_impl(
    "centroidal_map_time_variation_transpose_matvec", (("v", 0), ("f", 0)),
    "centroidal_map_time_variation_transpose_matvec",
    "centroidal_map_time_variation_transpose_matvec_vjp",
    "centroidal_map_time_variation_transpose_matvec_jvp", None, (1, 2, 3), 1, "y_bar")


def _coriolis_matrix_primal(run, v):
    torch = _require_torch()
    ctx = run.ctx
    if hasattr(ctx, "workspace"):
        C = _batch._coriolis_matrix_robot_major(ctx.workspace, _host_array(run.q), _host_array(v))
        C = torch.from_numpy(C).to(dtype=ctx.dtype)
    else:
        stream = _current_stream_handle(torch, ctx.device_index)
        ctx.cuda_batch.upload_cuda(q=run.q.contiguous(), v=v.contiguous(), stream=stream)
        C = _cuda.coriolis_matrix_cuda(ctx.cuda_batch, stream=stream)
    return C.reshape(ctx.batch, ctx.nv, ctx.nv)


def _dense(run, name, *, v=None, dq=None, dv=None, bar=None, cuda_name=None, **options):
    """One dense derivative in a single native pass, on whichever device `run` is on: the robot-major
    SIMD helper `_{name}_robot_major`, or on CUDA `{cuda_name or name}_cuda` after uploading q, v and
    the tangents. `bar` is the flat (batch, nv * nv) or (batch, nv * 6) cotangent."""
    torch = _require_torch()
    ctx = run.ctx
    if hasattr(ctx, "workspace"):
        arrays = [np.ascontiguousarray(_host_array(value)) for value in (v, dq, dv, bar)
                  if value is not None]
        result = getattr(_batch, f"_{name}_robot_major")(ctx.workspace, _host_array(run.q), *arrays)
        convert = lambda item: torch.from_numpy(item).to(dtype=ctx.dtype)  # noqa: E731
        return tuple(convert(item) for item in result) if isinstance(result, tuple) else convert(result)
    stream = _current_stream_handle(torch, ctx.device_index)
    state = {"q": run.q.contiguous()}
    if v is not None:
        state["v"] = v.contiguous()
    ctx.cuda_batch.upload_cuda(stream=stream, **state)
    tangents = {key: value.contiguous() for key, value in (("dq", dq), ("dv", dv)) if value is not None}
    if tangents:
        ctx.cuda_batch.upload_tangents_cuda(stream=stream, **tangents)
    arguments = [bar.contiguous()] if bar is not None else []
    return getattr(_cuda, f"{cuda_name or name}_cuda")(
        ctx.cuda_batch, *arguments, stream=stream, **options)


def _tangent_of(result):
    """The tangent of a native JVP: the CUDA ones return (primal, tangent), the robot-major helpers
    the tangent alone."""
    return result[1] if isinstance(result, tuple) else result


def _coriolis_matrix_cotangent(run, grad, v):
    ctx = run.ctx
    q_bar, v_bar = _dense(run, "coriolis_matrix_vjp", v=v,
                          bar=grad.reshape(ctx.batch, ctx.nv * ctx.nv))
    return [q_bar, v_bar]


def _coriolis_matrix_tangent(run, dq, tangents, v):
    ctx = run.ctx
    return _tangent_of(_dense(run, "coriolis_matrix_jvp", v=v, dq=dq, dv=tangents["v"])).reshape(
        ctx.batch, ctx.nv, ctx.nv)


def _map_primal(run, rate):
    """A_G, or with `rate` dA_G(q, rate), as (batch, 6, nv)."""
    torch = _require_torch()
    ctx = run.ctx
    if hasattr(ctx, "workspace"):
        q = _host_array(run.q)
        if rate is None:
            values = _batch._centroidal_map_robot_major(ctx.workspace, q)
        else:
            values = _batch._centroidal_map_time_variation_robot_major(
                ctx.workspace, q, np.ascontiguousarray(_host_array(rate)))
        values = torch.from_numpy(values).to(dtype=ctx.dtype)
    else:
        stream = _current_stream_handle(torch, ctx.device_index)
        if rate is None:
            ctx.cuda_batch.upload_cuda(q=run.q.contiguous(), stream=stream)
        else:
            ctx.cuda_batch.upload_cuda(q=run.q.contiguous(), v=rate.contiguous(), stream=stream)
        values = (_cuda.centroidal_map_cuda(ctx.cuda_batch, stream=stream) if rate is None
                  else _cuda.centroidal_map_time_variation_cuda(ctx.cuda_batch, stream=stream))
    return values.reshape(ctx.batch, ctx.nv, 6).transpose(1, 2).contiguous()


def _map_bar(run, grad):
    """A (batch, 6, nv) gradient as the native (batch, nv * 6) array, columns contiguous."""
    ctx = run.ctx
    return grad.transpose(1, 2).reshape(ctx.batch, ctx.nv * 6)


def _centroidal_map_cotangent(run, grad):
    return [_dense(run, "centroidal_map_vjp", bar=_map_bar(run, grad))]


def _centroidal_map_rate_cotangent(run, grad, v):
    q_bar, v_bar = _dense(run, "centroidal_map_time_variation_vjp", v=v, bar=_map_bar(run, grad))
    return [q_bar, v_bar]


def _centroidal_map_rate_tangent(run, dq, tangents, v):
    ctx = run.ctx
    rate = _tangent_of(_dense(run, "centroidal_map_time_variation_jvp", v=v, dq=dq, dv=tangents["v"]))
    return rate.reshape(ctx.batch, ctx.nv, 6).transpose(1, 2).contiguous()


_CoriolisMatrixImpl = _product_impl(
    "coriolis_matrix", (("v", 0),), _coriolis_matrix_primal, _coriolis_matrix_cotangent,
    _coriolis_matrix_tangent)
_CentroidalMapImpl = _product_impl(
    "centroidal_map", (), lambda run: _map_primal(run, None), _centroidal_map_cotangent,
    lambda run, dq, tangents: _map_primal(run, dq))
_CentroidalMapRateImpl = _product_impl(
    "centroidal_map_time_variation", (("v", 0),), lambda run, v: _map_primal(run, v),
    _centroidal_map_rate_cotangent, _centroidal_map_rate_tangent)


def _map_state(run, values):
    """(A_G, I_G, h) as (batch, 6, nv), (batch, 6, 6) and (batch, 6) from the native arrays."""
    torch = _require_torch()
    ctx = run.ctx
    if hasattr(ctx, "workspace"):
        values = tuple(torch.from_numpy(value).to(dtype=ctx.dtype) for value in values)
    A, inertia, momentum = values
    return (A.reshape(ctx.batch, ctx.nv, 6).transpose(1, 2).contiguous(),
            inertia.reshape(ctx.batch, 6, 6), momentum)


def _upload_map_state(run, v, dq=None, dv=None):
    torch = _require_torch()
    ctx = run.ctx
    stream = _current_stream_handle(torch, ctx.device_index)
    ctx.cuda_batch.upload_cuda(q=run.q.contiguous(), v=v.contiguous(), stream=stream)
    if dq is not None:
        ctx.cuda_batch.upload_tangents_cuda(dq=dq.contiguous(), dv=dv.contiguous(), stream=stream)
    return stream


def _centroidal_state_primal(run, v):
    ctx = run.ctx
    if hasattr(ctx, "workspace"):
        return _map_state(run, _batch._centroidal_map_robot_major(
            ctx.workspace, _host_array(run.q), np.ascontiguousarray(_host_array(v))))
    stream = _upload_map_state(run, v)
    return _map_state(run, _cuda.centroidal_map_cuda(ctx.cuda_batch, velocity=True, stream=stream))


def _centroidal_state_cotangent(run, grads, v):
    ctx = run.ctx
    map_bar, inertia_bar, momentum_bar = grads
    map_bar = _map_bar(run, map_bar).contiguous()
    inertia_bar = inertia_bar.reshape(ctx.batch, 36).contiguous()
    momentum_bar = momentum_bar.contiguous()
    if hasattr(ctx, "workspace"):
        torch = _require_torch()
        arrays = [np.ascontiguousarray(_host_array(value)) for value in (map_bar, v, inertia_bar,
                                                                         momentum_bar)]
        q_bar, v_bar = _batch._centroidal_map_vjp_robot_major(
            ctx.workspace, _host_array(run.q), arrays[0], arrays[1], inertia_bar=arrays[2],
            momentum_bar=arrays[3])
        return [torch.from_numpy(q_bar).to(dtype=ctx.dtype),
                torch.from_numpy(v_bar).to(dtype=ctx.dtype)]
    stream = _upload_map_state(run, v)
    return list(_cuda.centroidal_map_vjp_cuda(ctx.cuda_batch, map_bar, inertia_bar=inertia_bar,
                                              momentum_bar=momentum_bar, stream=stream))


def _centroidal_state_tangent(run, dq, tangents, v):
    ctx = run.ctx
    dv = tangents["v"]
    if hasattr(ctx, "workspace"):
        _, tangent = _batch._centroidal_map_jvp_robot_major(
            ctx.workspace, _host_array(run.q), *[np.ascontiguousarray(_host_array(value))
                                                 for value in (dq, v, dv)])
        return _map_state(run, tangent)
    stream = _upload_map_state(run, v, dq, dv)
    _, tangent = _cuda.centroidal_map_jvp_cuda(ctx.cuda_batch, velocity=True, stream=stream)
    return _map_state(run, tangent)


_CentroidalMapStateImpl = _product_impl(
    "centroidal_map_state", (("v", 0),), _centroidal_state_primal, _centroidal_state_cotangent,
    _centroidal_state_tangent)
_CenterOfMassVelocityImpl = _center_motion_impl((("v", 0),))
_CenterOfMassAccelerationImpl = _center_motion_impl((("v", 0), ("a", 0)))



def nonlinear_effects(model: Any, q: Any, v: Any, *, external_forces: Any = None,
                      contacts: Any = None, contact_forces: Any = None, threads: int = 0,
                      threads_per_block: int = 0, workspace: Any = None):
    """`rnea(model, q, v, 0)` without a tensor of zeros: C(q, v) v + g(q), with damping and friction
    if the model or workspace has them, `(batch, nv)`, differentiable in `q` and `v` through RNEA's
    closed forms. `q`, devices and `workspace`: see `rnea`. `external_forces`, `contacts` and
    `contact_forces` are `rnea`'s, and differentiable as there."""
    if contacts is not None or external_forces is not None or contact_forces is not None:
        torch = _require_torch()
        return rnea(model, q, v, torch.zeros_like(v), external_forces=external_forces,
                    contacts=contacts, contact_forces=contact_forces, threads=threads,
                    threads_per_block=threads_per_block, workspace=workspace)
    return _apply_product(_NonlinearEffectsImpl, model, q, [(v, "v", model.nv)], threads,
                          threads_per_block, workspace)


def generalized_gravity(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                        workspace: Any = None):
    """g(q) `(batch, nv)`, the torque that balances gravity, with each robot's gravity and masses in
    a `workspace` that has them; one pass, as are its derivatives. `q`, devices and `workspace`: see
    `rnea`."""
    return _apply_product(_GeneralizedGravityImpl, model, q, [], threads, threads_per_block,
                          workspace)


def potential_energy(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                     workspace: Any = None):
    """V(q) = -M g . c(q) `(batch,)`, whose gradient is `generalized_gravity`."""
    return _apply_product(_PotentialEnergyImpl, model, q, [], threads, threads_per_block,
                          workspace)


def kinetic_energy(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                   workspace: Any = None):
    """T(q, v) = 1/2 v^T M(q) v `(batch,)`, armature included, differentiable in `q` (at fixed joint
    velocities) and `v` (M v) in one pass each way."""
    return _apply_product(_KineticEnergyImpl, model, q, [(v, "v", model.nv)], threads,
                          threads_per_block, workspace)


def coriolis_matrix(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                    workspace: Any = None):
    """The Coriolis matrix `(batch, nv, nv)`, with dM/dt - 2C skew-symmetric. Both derivative modes
    are one forward and one backward pass of the dense assembly; a loss that needs only C x is still
    cheaper through `coriolis_matvec`."""
    return _apply_product(_CoriolisMatrixImpl, model, q, [(v, "v", model.nv)], threads,
                          threads_per_block, workspace)


def coriolis_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                    threads_per_block: int = 0, workspace: Any = None):
    """C(q, v) x `(batch, nv)` without forming C, differentiable in `q`, `v` and `x`."""
    return _apply_product(_CoriolisMatvecImpl, model, q, [(v, "v", model.nv), (x, "x", model.nv)],
                          threads, threads_per_block, workspace)


def coriolis_transpose_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                              threads_per_block: int = 0, workspace: Any = None):
    """C(q, v)^T x `(batch, nv)` without forming C, differentiable in `q`, `v` and `x`."""
    return _apply_product(_CoriolisTransposeMatvecImpl, model, q,
                          [(v, "v", model.nv), (x, "x", model.nv)], threads, threads_per_block,
                          workspace)


def centroidal_momentum(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                        workspace: Any = None):
    """The momentum about the center of mass in world axes, `(batch, 6)`, angular first,
    differentiable in `q` and `v`."""
    return _apply_product(_CentroidalMomentumImpl, model, q, [(v, "v", model.nv)], threads,
                          threads_per_block, workspace)


def centroidal_momentum_time_variation(model: Any, q: Any, v: Any, a: Any, *, threads: int = 0,
                                       threads_per_block: int = 0, workspace: Any = None):
    """dh/dt `(batch, 6)`, angular first, with no gravity, differentiable in `q`, `v` and `a`."""
    return _apply_product(_CentroidalMomentumTimeVariationImpl, model, q,
                          [(v, "v", model.nv), (a, "a", model.nv)], threads, threads_per_block,
                          workspace)


def centroidal_map(model: Any, q: Any, v: Any = None, *, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None):
    """A_G(q) `(batch, 6, nv)`, angular rows first; with `v`, `(A_G, I_G, h)`: the map, the
    `(batch, 6, 6)` inertia at the center of mass and the momentum `h = A_G v`, `(batch, 6)`, all
    one node. Forward mode is one pass (the tangent along dq is dA_G(q, dq)) and reverse mode one
    forward and one backward pass; a loss that needs only A_G x is still cheaper through
    `centroidal_map_matvec`."""
    if v is None:
        return _apply_product(_CentroidalMapImpl, model, q, [], threads, threads_per_block,
                              workspace)
    return _apply_product(_CentroidalMapStateImpl, model, q, [(v, "v", model.nv)], threads,
                          threads_per_block, workspace)


def centroidal_map_matvec(model: Any, q: Any, x: Any, *, threads: int = 0,
                          threads_per_block: int = 0, workspace: Any = None):
    """A_G(q) x `(batch, 6)` without forming A_G, differentiable in `q` and `x`."""
    return _apply_product(_CentroidalMapMatvecImpl, model, q, [(x, "x", model.nv)], threads,
                          threads_per_block, workspace)


def centroidal_map_transpose_matvec(model: Any, q: Any, f: Any, *, threads: int = 0,
                                    threads_per_block: int = 0, workspace: Any = None):
    """A_G(q)^T f `(batch, nv)` for an `f` of `(batch, 6)`, differentiable in `q` and `f`."""
    return _apply_product(_CentroidalMapTransposeMatvecImpl, model, q, [(f, "f", 6)], threads,
                          threads_per_block, workspace)


def centroidal_map_time_variation(model: Any, q: Any, v: Any, *, threads: int = 0,
                                  threads_per_block: int = 0, workspace: Any = None):
    """dA_G(q, v) `(batch, 6, nv)`, with dh/dt = A_G a + dA_G v. Both derivative modes are one forward
    and one backward pass of the dense assembly."""
    return _apply_product(_CentroidalMapRateImpl, model, q, [(v, "v", model.nv)], threads,
                          threads_per_block, workspace)


def centroidal_map_time_variation_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                                         threads_per_block: int = 0, workspace: Any = None):
    """dA_G(q, v) x `(batch, 6)` without forming dA_G, differentiable in `q`, `v` and `x`."""
    return _apply_product(_CentroidalMapRateMatvecImpl, model, q,
                          [(v, "v", model.nv), (x, "x", model.nv)], threads, threads_per_block,
                          workspace)


def centroidal_map_time_variation_transpose_matvec(model: Any, q: Any, v: Any, f: Any, *,
                                                   threads: int = 0, threads_per_block: int = 0,
                                                   workspace: Any = None):
    """dA_G(q, v)^T f `(batch, nv)` for an `f` of `(batch, 6)`, differentiable in `q`, `v` and `f`."""
    return _apply_product(_CentroidalMapRateTransposeMatvecImpl, model, q,
                          [(v, "v", model.nv), (f, "f", 6)], threads, threads_per_block, workspace)


for _kind, _impls in (("aba", (_AbaImpl, _CudaAbaImpl, _CudaConfigurationAbaImpl)),
                      ("rnea", (_RneaImpl, _CudaRneaImpl, _CudaConfigurationRneaImpl)),
                      ("mass_matvec", (_MassMatvecImpl, _CudaMassMatvecImpl,
                                       _CudaConfigurationMassMatvecImpl)),
                      ("inverse_mass_matvec", (_InverseMassMatvecImpl, _CudaInverseMassMatvecImpl,
                                               _CudaConfigurationInverseMassMatvecImpl))):
    for _layout, _impl in zip(("cpu", "cuda", "cuda_configuration"), _impls):
        _impl.jvp = _dynamics_jvp(_kind, _layout)


def _graph_flatten(torch, item, leaves):
    """`item`'s tensors appended to `leaves`, and a function rebuilding `item` from a list of
    tensors in that order: tensors, SE3/SO3/SE2 (their value and carrier), and tuples, lists and
    dicts of these; anything else is a constant."""
    if isinstance(item, torch.Tensor):
        index = len(leaves)
        leaves.append(item)
        return lambda tensors: tensors[index]
    if isinstance(item, (SE3, SO3, SE2)):
        kind, value, carrier = type(item), len(leaves), len(leaves) + 1
        leaves.extend([item.value, item.carrier])
        return lambda tensors: kind(tensors[value], tensors[carrier])
    if isinstance(item, (tuple, list)):
        parts = [_graph_flatten(torch, part, leaves) for part in item]
        kind = type(item)
        return lambda tensors: kind(part(tensors) for part in parts)
    if isinstance(item, dict):
        parts = {key: _graph_flatten(torch, part, leaves) for key, part in item.items()}
        return lambda tensors: {key: part(tensors) for key, part in parts.items()}
    return lambda tensors: item


class CudaGraph:
    """A function captured once as a CUDA graph by `cuda_graph`; calling it copies the new
    arguments into the graph's input tensors and replays it. See `cuda_graph`."""

    def __init__(self, fn: Any, example_args: tuple, warmup: int):
        torch = _require_torch()
        leaves: list = []
        rebuild = _graph_flatten(torch, tuple(example_args), leaves)
        for leaf in leaves:
            if not leaf.is_cuda:
                raise ValueError("cuda_graph: every tensor argument must be a CUDA tensor; got one on "
                                 f"{leaf.device}")
        self._static = [leaf.detach().clone() for leaf in leaves]
        static_args = rebuild(self._static)
        # The warm-up runs on a side stream, as PyTorch's capture requires; it also builds every
        # workspace, frame list and cuSOLVER/cuBLAS handle the calls need, none of which may be
        # allocated during the capture itself.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                fn(*static_args)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(self.graph):
                self._outputs = fn(*static_args)
        except Exception as error:
            raise RuntimeError(
                "cuda_graph: the function could not be captured. Inside it, nothing may copy "
                "between the host and the device, synchronize, or allocate outside PyTorch: no "
                "CPU tensors, .item()/.cpu()/print of a tensor, or Python control flow on tensor "
                "values. torch.linalg.solve checks for singular matrices with a host "
                "synchronization (use torch.linalg.solve_ex), and its 1-3 matrix path cannot be "
                "captured at all. A failed capture can leave the CUDA context unusable, so "
                f"restart the process before retrying. ({type(error).__name__}: {error})") from error

    def __call__(self, *args: Any) -> Any:
        torch = _require_torch()
        leaves: list = []
        _graph_flatten(torch, tuple(args), leaves)
        if len(leaves) != len(self._static):
            raise ValueError(f"cuda_graph: captured with {len(self._static)} tensors, called with "
                             f"{len(leaves)}")
        with torch.no_grad():
            for static, leaf in zip(self._static, leaves):
                if leaf.shape != static.shape or leaf.dtype != static.dtype:
                    raise ValueError(f"cuda_graph: captured a {tuple(static.shape)} {static.dtype} "
                                     f"tensor, called with {tuple(leaf.shape)} {leaf.dtype}")
                static.copy_(leaf)
        self.graph.replay()
        return self._outputs


def cuda_graph(fn: Any, *example_args: Any, warmup: int = 3) -> CudaGraph:
    """`fn(*example_args)` captured as one CUDA graph, for loops of many small calls (a rollout,
    a BPTT step, an IK solve) whose cost on the GPU is launching them, not running them.

    The returned `CudaGraph` is called with arguments of the same structure, shapes and dtypes:
    tensors, `SE3`/`SO3`/`SE2` poses, and tuples, lists and dicts of these (other arguments are
    constants, fixed at capture). Each call copies them into the graph's own inputs and replays
    every kernel `fn` launched, with no Python or dispatch cost. Everything `fn` does is captured,
    a `torch.autograd.grad` inside it included, so a whole training step can be one graph; the
    graph itself has no autograd connection to its arguments. Its outputs are the graph's own
    tensors, overwritten by the next call: `.clone()` what must outlive it.

    `fn` runs `warmup` times first (untimed, on a side stream) and must then run the same
    kernels on every call: no data-dependent Python control flow, no host transfers or
    synchronizations (see the error message for the usual culprits). The CUDA paths of the
    dynamics (`aba`, `rnea`, ...), the frame kinematics and Jacobians, `Configuration` and the
    SE3/SO3/SE2 maps capture, their backward passes included; `constrained_aba` does not (its
    solver reads a convergence flag on the host)."""
    return CudaGraph(fn, example_args, warmup)



# ============================================================================================
# out=: every public op can write its result into the caller's tensors, PyTorch's convention.
# ============================================================================================

# The out= tensor of the public call in progress. The CUDA paths whose native output is the
# public one (aba, rnea, mass_matvec, inverse_mass_matvec, the single-output products) pass it to
# their native call, which writes into it, so nothing is allocated; every other path computes its
# result and `_with_out` copies it in.
_PENDING_OUT: "contextvars.ContextVar[Any]" = contextvars.ContextVar("articulus_out", default=None)


def _take_out():
    """The pending out= tensor, once, when it can be a native (batch, dims) output; else None."""
    out = _PENDING_OUT.get()
    if out is None or out.dim() != 2:
        return None
    _PENDING_OUT.set(None)
    return out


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


_WITHOUT_OUT = {"SE3", "SO3", "SE2", "Configuration", "make_workspace", "upload_inertias",
                "upload_gravity", "upload_armature", "upload_damping", "upload_friction",
                "cuda_graph", "CudaGraph"}
for _name in __all__:
    if _name not in _WITHOUT_OUT and callable(globals()[_name]):
        globals()[_name] = _with_out(globals()[_name])
