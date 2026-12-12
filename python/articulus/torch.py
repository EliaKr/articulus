"""articulus.torch -- differentiable SE(3) poses for PyTorch.

The `SE3`/`SO3`/`SE2` manifold types and differentiable dynamics operators (`aba`, `rnea`,
`mass_matvec`, `inverse_mass_matvec`, kinematics, contacts, and simulation steps) run on both CPU
and CUDA tensors, built on `articulus.manifold`'s, `articulus.batch`'s, and `articulus.cuda`'s
batched primal operations and their analytic, matrix-free JVPs/VJPs (see
`include/articulus/manifold/se3.hpp`, `docs/guides/pytorch.md`, and `docs/articulus_math.pdf`).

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

Every op runs where its arguments are: CPU tensors (and poses and `Configuration`s built from them) on
the CPU, CUDA ones on CUDA, enqueued on PyTorch's own current CUDA stream
(`torch.cuda.current_stream()`) -- the same contract as any other custom CUDA PyTorch op: work is only
ordered against *that* stream, so crossing streams without synchronizing first is the caller's
responsibility. On CUDA, nothing goes through the host. Nothing is moved between devices either: a call
whose arguments are on more than one device raises `ValueError`, and `Tensor.to`, `SE3.to` (`SO3`,
`SE2`) and `Configuration.to` are the explicit, differentiable way across. A plain tensor `q` for a model
that needs a `Configuration` raises `TypeError` on any device. `threads` (CPU, `0` = PyTorch's own
threads, `N` = a pool of `N` threads of our own) and `threads_per_block` (CUDA, `0` = occupancy-based)
each only affect their own backend.

Every op also works inside `torch.compile(fn, fullgraph=True)`, on either device, with no graph
break: while compiling, each native call is an op of the `articulus` library
(`torch.ops.articulus.*`), and eager calls run the same code directly. Forward mode inside a
compiled function is not supported (PyTorch raises).

`torch` is optional: the rest of the package does not need it installed, and importing this
module without it succeeds (its ops then raise ImportError).
"""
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

from . import ConstraintSolver, ReferenceFrame, has_runtime_validation
from . import batch as _batch
from . import cuda as _cuda
from . import manifold as _manifold

if TYPE_CHECKING:
    import torch as _torch_module

__all__ = [
    "SE3", "log6", "SO3", "log3", "SE2", "se2_log",
    "Configuration", "aba", "rnea", "mass_matvec", "inverse_mass_matvec",
    "make_workspace", "upload_inertias", "upload_placements", "upload_gravity", "upload_armature", "upload_damping",
    "upload_friction", "clear_parameter_overrides", "clear_traced_objects_cache",
    "frame_pose", "frame_placement", "frame_velocity", "frame_acceleration",
    "frame_kinematics", "frame_jacobian", "body_jacobian", "center_of_mass", "center_of_mass_jacobian",
    "nonlinear_effects", "generalized_gravity", "potential_energy", "kinetic_energy",
    "coriolis_matrix", "coriolis_matvec", "coriolis_transpose_matvec",
    "centroidal_momentum", "centroidal_momentum_time_variation", "centroidal_map",
    "centroidal_map_matvec", "centroidal_map_transpose_matvec", "centroidal_map_time_variation",
    "centroidal_map_time_variation_matvec", "centroidal_map_time_variation_transpose_matvec",
    "contact_acceleration", "contact_jacobian_transpose_matvec",
    "constrained_aba", "impulse_dynamics", "step", "constrained_step", "integrate", "difference",
    "interpolate", "joint_torque_regressor", "rnea_gravity_jacobian", "rnea_joint_dynamics_jacobian",
    "log_cholesky_to_inertial_params", "inertial_params_to_log_cholesky",
    "tangent_group", "cuda_graph", "CudaGraph",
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
    minus its CPU-only restriction: a block may be CPU or CUDA (`Configuration.device` checks that
    they all agree)."""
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


def _host(tensor) -> np.ndarray:
    """A CPU tensor's memory as a contiguous NumPy array. A view (of a contiguous tensor) is kept on
    the tensor, so that the next native call that reads it -- the backward pass reading a saved
    input, or the next op reading a native result (see `_from_host`) -- does not convert it again;
    it shares the tensor's memory, and is checked against its data pointer and shape, which
    `.data =` or a resize changes, and against its contiguity, which an in-place transpose of a
    square tensor (`t_()`) changes alone. A tensor subclass without `__dict__` keeps nothing."""
    try:
        cached = tensor.__dict__.get("_articulus_host")
    except AttributeError:
        cached = False
    if (cached and cached[0] == tensor.data_ptr() and cached[1].shape == tensor.shape
            and tensor.is_contiguous()):
        return cached[1]
    array = tensor.detach().numpy()
    if not array.flags.c_contiguous:
        return np.ascontiguousarray(array)   # a copy: not kept
    if cached is not False:
        tensor._articulus_host = (tensor.data_ptr(), array)
    return array


def _flatten(tensor) -> tuple[np.ndarray, tuple[int, ...]]:
    """(*batch, dims) torch tensor -> (contiguous (-1, dims) numpy array, batch shape)."""
    shape = tensor.shape
    if len(shape) == 2:
        # The common (batch, dims) case: no reshape, which costs as much as the native op.
        return _host(tensor), (shape[0],)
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


def _check_same_batch(a: Any, b: Any, names: str) -> None:
    """The two operands of a binary manifold op share their batch shape, dtype and device (the
    native call pairs their rows one to one; there is no broadcasting). Checked only in a build
    with ARTICULUS_ENABLE_RUNTIME_VALIDATION, like the library's other per-call input checks."""
    if not has_runtime_validation:
        return
    if tuple(a.shape[:-1]) != tuple(b.shape[:-1]):
        raise ValueError(f"{names} must have the same batch shape; got {tuple(a.shape[:-1])} "
                         f"and {tuple(b.shape[:-1])}")
    if a.dtype != b.dtype:
        raise ValueError(f"{names} must have the same dtype; got {a.dtype} and {b.dtype}")
    if a.device != b.device:
        raise ValueError(f"{names} must be on the same device; got {a.device} and {b.device}")


# ---- native calls and torch.compile ------------------------------------------------------------
# Every native call of the differentiable ops goes through `_call(name, *args)`. In eager mode that
# is the plain function registered under `name` by `@_native`; while `torch.compile` traces, it is
# the op `torch.ops.articulus.<name>`, which runs the same function, so Dynamo sees an op whose
# outputs the registered `shape` function describes instead of NumPy and nanobind calls it cannot
# trace. A native takes and returns tensors on either device (each picks the CPU or CUDA binding
# from its inputs), contiguous outputs that alias nothing; non-tensor arguments (a model, a
# workspace, a contact set, ...) travel as `_handle`s.
_NATIVES: dict[str, tuple] = {}
_EAGER: dict[str, tuple] = {}   # name -> (the function, its first tensor argument), for `_call`


# A CUDA native uploads into its stream's cached batch, launches, and reads back or releases what it
# attached: one thread at a time, or another thread's uploads would land in between. Held only while
# the host enqueues the work; reentrant, as a native may call another.
_CUDA_CALL_LOCK = threading.RLock()


def _serialized_on_cuda(function, tensor_index: int):
    """`function`, holding `_CUDA_CALL_LOCK` when its argument `tensor_index` is a CUDA tensor."""
    @functools.wraps(function)
    def call(*args):
        if args[tensor_index].is_cuda:
            with _CUDA_CALL_LOCK:
                return function(*args)
        return function(*args)
    return call


def _native(schema: str, shape, kernel=None):
    """Registers the decorated function as the native `schema` (a `torch.library` schema, the name
    first). `shape(*args)` gives its outputs' shapes, dtypes and devices without computing them;
    `kernel`, when given, is what the registered op runs instead of the function itself."""
    def register(function):
        name, parameters = schema.split("(", 1)
        types = [parameter.split()[0] for parameter in parameters.split(")", 1)[0].split(",")]
        tensor_index = types.index("Tensor")   # the first argument that is never None
        _NATIVES[name] = (function, schema, shape,
                          _serialized_on_cuda(kernel or function, tensor_index))
        _EAGER[name] = (function, tensor_index)
        return function
    return register


def _compiling() -> bool:
    """`torch.compiler.is_compiling` once torch is imported (see `_register_natives`)."""
    return False


_forward_ad: Any = None   # torch.autograd.forward_ad, once torch is imported


def _call(name: str, *args: Any) -> Any:
    if _compiling():
        return getattr(_require_torch().ops.articulus, name)(*args)
    function, tensor_index = _EAGER[name]
    if args[tensor_index].is_cuda:   # as _serialized_on_cuda, without its frame
        with _CUDA_CALL_LOCK:
            return function(*args)
    return function(*args)


# id -> object for `_handle`; entries nothing else holds are dropped with the unused workspaces.
_OBJECTS: dict[int, Any] = {}
atexit.register(_OBJECTS.clear)
# The objects of handles a torch.compile trace took. The compiled graph keeps the handle, a
# constant, and not the object, so they stay for the process: never dropped from _OBJECTS, and
# their ids never reused by an object another call of the graph would then pass the guards with.
# Only the objects: the workspaces of a model nothing else holds are still released, and built
# again by the graph's next call.
_TRACED_OBJECTS: dict[int, Any] = {}
atexit.register(_TRACED_OBJECTS.clear)


def _handle(value: Any) -> int:
    """`value` as an int a native op can take (a constant to `torch.compile`)."""
    _OBJECTS[id(value)] = value
    if _compiling():
        _TRACED_OBJECTS[id(value)] = value
    return id(value)


def clear_traced_objects_cache() -> int:
    """Release strong references kept for `torch.compile`-traced handles and drop any cached
    workspaces or objects no longer referenced by caller code or active compiled graphs.

    Returns the number of traced entries cleared. Objects still referenced by user code or active
    compiled functions remain live in `_OBJECTS`, so active compiled graphs continue to work.
    Call `torch._dynamo.reset()` before `clear_traced_objects_cache()` when discarding compiled
    functions to reclaim all associated models and workspaces.
    """
    count = len(_TRACED_OBJECTS)
    _TRACED_OBJECTS.clear()
    _release_unused_workspaces()
    return count


def _register_natives() -> None:
    """Defines every `@_native` as an op of the `articulus` library, once torch can be imported."""
    global _compiling, _forward_ad, _handle, _model_layout, _contact_layout, _LIBRARY
    try:
        import torch
    except ImportError:
        return
    _compiling = torch.compiler.is_compiling
    _forward_ad = torch.autograd.forward_ad
    _handle = torch.compiler.assume_constant_result(_handle)
    _model_layout = torch.compiler.assume_constant_result(_model_layout)
    _contact_layout = torch.compiler.assume_constant_result(_contact_layout)
    # Every Function exists before a trace asks for it: Dynamo cannot trace building a class.
    impls = [value for value in globals().values()
             if isinstance(value, type) and value.__name__.endswith("Impl") and hasattr(value, "backward")]
    for impl in impls + list(_MANIFOLD_IMPLS.values()):
        _make_functions(torch, impl)
    try:
        library = torch.library.Library("articulus", "DEF")
    except RuntimeError:   # this module was imported again: the ops exist
        return
    for name, (_function, schema, shape, kernel) in _NATIVES.items():
        library.define(schema)
        library.impl(name, kernel, "CPU")
        library.impl(name, kernel, "CUDA")
        torch.library.register_fake(f"articulus::{name}", shape, lib=library)
    _LIBRARY = library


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
            value = _call(name, z)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(z) if dims == D else z.new_zeros(*z.shape[:-1], D)

        def backward(ctx, _grad_value, grad_carrier):
            return _call(f"{name}_vjp", ctx.saved_tensors[0], grad_carrier)

        def jvp(ctx, dz):
            if dz is None:
                return None, None
            return None, _call(f"{name}_jvp", ctx.saved_tensors[0], dz)
    elif operation == "compose":
        def forward(ctx, av, ac, bv, bc):
            torch = _require_torch()
            _check_manifold_value(torch, av, "a.value", V)
            _check_manifold_value(torch, bv, "b.value", V)
            _check_same_batch(av, bv, "a and b")
            save(ctx, bv)
            value = _call(name, av, bv)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(ac)

        def backward(ctx, _grad_value, grad_carrier):
            da, db = _call(f"{name}_vjp", ctx.saved_tensors[0], grad_carrier)
            return None, da, None, db

        def jvp(ctx, _av, dac, _bv, dbc):
            bv, = ctx.saved_tensors
            return None, _call(f"{name}_jvp", bv, zeros_or(dac, bv, D), zeros_or(dbc, bv, D))
    elif operation == "inverse":
        def forward(ctx, value_in, carrier):
            torch = _require_torch()
            _check_manifold_value(torch, value_in, "value", V)
            save(ctx, value_in)
            value = _call(name, value_in)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(carrier)

        def backward(ctx, _grad_value, grad_carrier):
            return None, _call(f"{name}_vjp", ctx.saved_tensors[0], grad_carrier)

        def jvp(ctx, _value, dc):
            value_in, = ctx.saved_tensors
            return None, _call(f"{name}_jvp", value_in, zeros_or(dc, value_in, D))
    elif operation == "act":
        def forward(ctx, value_in, carrier, point):
            torch = _require_torch()
            _check_manifold_value(torch, value_in, "pose.value", V)
            _check_manifold_value(torch, point, "point", P)
            _check_same_batch(value_in, point, "pose and point")
            save(ctx, value_in, point)
            return _call(name, value_in, point)

        def backward(ctx, grad_out):
            tau_bar, point_bar = _call(f"{name}_vjp", *ctx.saved_tensors, grad_out)
            return None, tau_bar, point_bar

        def jvp(ctx, _value, dc, dp):
            value_in, point = ctx.saved_tensors
            return _call(f"{name}_jvp", value_in, point, zeros_or(dc, value_in, D),
                         zeros_or(dp, value_in, P))
    elif operation == "log":
        def forward(ctx, pv, pc, qv, qc):
            torch = _require_torch()
            _check_manifold_value(torch, pv, "p.value", V)
            _check_manifold_value(torch, qv, "q.value", V)
            _check_same_batch(pv, qv, "p and q")
            save(ctx, pv, qv)
            return _call(name, pv, qv)

        def backward(ctx, grad_r):
            dp, dq = _call(f"{name}_vjp", *ctx.saved_tensors, grad_r)
            return None, dp, None, dq

        def jvp(ctx, _pv, dpc, _qv, dqc):
            pv, qv = ctx.saved_tensors
            return _call(f"{name}_jvp", pv, qv, zeros_or(dpc, pv, D), zeros_or(dqc, pv, D))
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
            step = _call(exp, xi)
            save(ctx, xi, step)
            value = _call(compose, av, step)
            ctx.mark_non_differentiable(value)
            return value, torch.zeros_like(ac)

        def backward(ctx, _grad_value, grad_carrier):
            xi, step = ctx.saved_tensors
            da, db = _call(f"{compose}_vjp", step, grad_carrier)
            return None, da, _call(f"{exp}_vjp", xi, db)

        def jvp(ctx, _av, dac, dxi):
            xi, step = ctx.saved_tensors
            db = zeros_or(None, xi, D) if dxi is None else _call(f"{exp}_jvp", xi, dxi)
            return None, _call(f"{compose}_jvp", step, zeros_or(dac, xi, D), db)

    class Impl:
        pass

    Impl.forward, Impl.backward, Impl.jvp = staticmethod(forward), staticmethod(backward), staticmethod(jvp)
    Impl.__name__ = f"_{group}_{operation}_Impl"
    return Impl


_MANIFOLD_IMPLS = {(group, operation): _make_manifold_impl(group, operation)
                   for group in _MANIFOLD_DIMS
                   for operation in ("exp", "gram_schmidt", "compose", "inverse", "act", "log",
                                     "integrate")}


_TANGENT_GROUP: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_articulus_tangent_group", default=1)


@contextlib.contextmanager
def tangent_group(count: int):
    """Set the default `tangent_group` for all `articulus.torch` ops (including `SE3`/`SO3`/`SE2`
    operators like `@`) within this block. An explicit `tangent_group=` keyword argument overrides
    the active context (for example, `tangent_group=1` opts out of the block)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"tangent_group must be >= 1; got {count}")
    token = _TANGENT_GROUP.set(count)
    try:
        yield
    finally:
        _TANGENT_GROUP.reset(token)


def _resolve_tangent_group(value: "int | None") -> int:
    count = _TANGENT_GROUP.get() if value is None else value
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"tangent_group must be >= 1; got {count}")
    return count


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


# impl name, compiling -> the autograd Function of an impl class (see `_get_function`).
_FUNCTION_CACHE: dict[tuple[str, bool], Any] = {}


class _DistinctInputs:
    """A Function's `apply` for `torch.compile`, which does not take one tensor as two inputs of a
    Function: each repeat is passed as a view of it (the same values; gradients reach it)."""

    __slots__ = ("function",)

    def __init__(self, function: Any):
        self.function = function

    def apply(self, *args: Any) -> Any:
        torch = _require_torch()
        seen: list = []
        distinct = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if any(arg is other for other in seen):
                    arg = arg.view_as(arg)
                seen.append(arg)
            distinct.append(arg)
        return self.function.apply(*distinct)


def _make_functions(torch, impl) -> None:
    """`impl`'s two autograd Functions: with its `jvp` (forward mode) for eager use, and without it
    for `torch.compile`, which does not trace a custom `jvp`."""
    name = impl.__name__
    members = {"forward": staticmethod(impl.forward), "backward": staticmethod(impl.backward)}
    _FUNCTION_CACHE[name, True] = _DistinctInputs(type(
        name.lstrip("_") + "Compiled", (torch.autograd.Function,), dict(members)))
    if hasattr(impl, "jvp"):
        members["jvp"] = staticmethod(impl.jvp)
    _FUNCTION_CACHE[name, False] = type(name.lstrip("_"), (torch.autograd.Function,), members)


def _get_function(torch, impl):
    compiling = _compiling()
    cached = _FUNCTION_CACHE.get((impl.__name__, compiling))
    if cached is None:   # built at import (see _register_natives), or here in eager mode
        _make_functions(torch, impl)
        cached = _FUNCTION_CACHE[impl.__name__, compiling]
    return cached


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


# ============================================================================================
# Dynamics: aba, rnea, mass_matvec, inverse_mass_matvec, and the Configuration type that
# removes the ambient-vs-tangent bookkeeping from q.
# ============================================================================================

_WORKSPACE_CACHE: dict[tuple[int, int, int], tuple[Any, Any, int]] = {}


# The context of every dynamics call whose graph is alive. A result tensor still alive at exit, such
# as a module-level one, keeps its graph: PyTorch never frees it, so the context's references to the
# native objects would outlive the interpreter, and nanobind would report them as leaks.
_LIVE_CONTEXTS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _clear_workspace_cache() -> None:
    import gc
    for context in list(_LIVE_CONTEXTS):
        for name in ("objects", "model", "workspace", "device_model", "cuda_batch", "external_batch"):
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
    if cached is not None and cached[0] is model and cached[2] == model._topology:
        return cached[1]
    _release_unused_workspaces()
    workspace = _new_workspace(model, batch_size, threads, team)
    _WORKSPACE_CACHE[key] = (model, workspace, model._topology)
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
                "threads and slow both down; see 'PyTorch's threads' in docs/guides/pytorch.md",
                RuntimeWarning, stacklevel=2)
    parallel = _OPENMP_PARALLEL[0]
    return None if parallel is None else (parallel, torch.get_num_threads())


# The CUDA counterpart of _WORKSPACE_CACHE/_workspace: same shape (a plain dict, cleared eagerly
# via atexit, looked up fresh inside every _Cuda*Impl.forward rather than closed over at class-
# definition time) to avoid repeating the nanobind refcount-leak hazard this exact caching
# pattern already hit once at script scope (see examples/python/16_pytorch_policy_training.py's
# main()-wrapping fix). Keyed by device index too, in addition to the CPU key's (model,
# batch_size, threads): a `cu.Batch` is built against one CUDA device and must not be reused
# across devices. And by PyTorch's current stream: a batch is the scratch of the calls in flight on
# one stream, which a call on another stream would overwrite while the first one's kernels still
# run. Threads share a stream's batch, one native call at a time (`_CUDA_CALL_LOCK`).
_CUDA_WORKSPACE_CACHE: dict[tuple[int, int, int, int, int], tuple[Any, Any, Any, int]] = {}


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


def _shared_device_model(model: Any, device_index: int) -> Any:
    """Reuse an existing DeviceModel for `(model, device_index, model._topology)` when one is
    already cached across the CUDA workspace caches, else build one on `device_index`."""
    topology = model._topology
    for key, entry in _CUDA_WORKSPACE_CACHE.items():
        if key[3] == device_index and entry[0] is model and entry[3] == topology:
            return entry[1]
    for key, entry in _CUDA_CONTACT_CACHE.items():
        if key[4] == device_index and entry[0] is model and entry[4] == topology:
            return entry[2]
    for key, entry in _PARAM_CUDA_CACHE.items():
        if key[4] == device_index and entry[0] is model and entry[5] == topology:
            return entry[2]
    device_model_type = _cuda.DeviceModel32 if _is_float32(model) else _cuda.DeviceModel
    return device_model_type(model)


def _cuda_workspace(model: Any, batch_size: int, threads_per_block: Any, device_index: int):
    """See `_workspace`: `threads_per_block` may be the caller's own `cu.Batch`."""
    if not isinstance(threads_per_block, int):
        _check_workspace(threads_per_block, (_cuda.Batch, _cuda.Batch32), model, batch_size,
                         "a CUDA call needs a make_workspace(device='cuda') workspace")
        if threads_per_block.device_index != device_index:
            raise ValueError(f"workspace is on CUDA device {threads_per_block.device_index}, "
                             f"but the tensors are on {device_index}")
        return None, threads_per_block
    torch = _require_torch()
    key = (id(model), batch_size, threads_per_block, device_index,
           _current_stream_handle(torch, device_index))
    cached = _CUDA_WORKSPACE_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[3] == model._topology:
        return cached[1], cached[2]
    _release_unused_workspaces()
    batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
    # DeviceModel/Batch each record whatever CUDA's "current device" is at construction time
    # (PyDeviceModel's own device_id, in python/src/cuda.cpp) and allocate there; torch.cuda.device
    # makes that `device_index`, so a cache entry for device N actually lives on device N even on
    # a multi-GPU box, regardless of what the caller's ambient current device happened to be.
    with torch.cuda.device(device_index):
        device_model = _shared_device_model(model, device_index)
        cuda_batch = batch_type(device_model, model, batch_size, threads_per_block)
    _CUDA_WORKSPACE_CACHE[key] = (model, device_model, cuda_batch, model._topology)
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
    unused = _unreferenced(itertools.chain(
        ((entry[0], 2) for cache in (_WORKSPACE_CACHE, _CUDA_WORKSPACE_CACHE, _CUDA_CONTACT_CACHE,
                                     _PARAM_CPU_CACHE, _PARAM_CUDA_CACHE)
         for entry in cache.values()),
        ((entry[0], 1) for entry in _LAYOUT_CACHE.values()),
        ((entry[0], 1) for entry in _NOMINAL_PARAM_CACHE.values()),
        ((entry[1], 1) for entry in _CUDA_CONTACT_CACHE.values()),
        ((entry[1], 1) for entry in _PARAM_CUDA_CACHE.values() if entry[1] is not None),
        ((value, 1) for value in _OBJECTS.values()),
        ((value, 1) for value in _TRACED_OBJECTS.values())))
    for cache in (_WORKSPACE_CACHE, _CUDA_WORKSPACE_CACHE, _PARAM_CPU_CACHE):
        for key in [key for key in cache if key[0] in unused]:
            del cache[key]
    for key in [key for key in _LAYOUT_CACHE if key in unused]:
        del _LAYOUT_CACHE[key]
    for key in [key for key in _NOMINAL_PARAM_CACHE if key[0] in unused]:
        del _NOMINAL_PARAM_CACHE[key]
    for key in [key for key in _OBJECTS if key in unused and key not in _TRACED_OBJECTS]:
        del _OBJECTS[key]
    for cache in (_CUDA_CONTACT_CACHE, _PARAM_CUDA_CACHE):
        for key in [key for key in cache if key[0] in unused or key[1] in unused]:
            del cache[key]


def _current_stream_handle(torch, device_index: int) -> int:
    """The handle of PyTorch's current stream on `device_index`; the raw lookup that Inductor's
    generated code uses costs a tenth of building the `torch.cuda.Stream`."""
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw is not None:
        return raw(device_index)
    return torch.cuda.current_stream(device_index).cuda_stream


def _host_array(tensor) -> np.ndarray:
    """The memory of a (batch, dims) CPU tensor, which the native algorithms read in place."""
    if tensor.ndim != 2:
        raise ValueError(
            f"expected a (batch, dims) tensor for the dynamics; got shape {tuple(tensor.shape)}")
    return _host(tensor)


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


# id(model) -> (model, layout); entries are released with the model's workspaces (see
# _release_unused_workspaces).
_LAYOUT_CACHE: dict[int, tuple[Any, _Layout, int]] = {}
atexit.register(_LAYOUT_CACHE.clear)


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


def _bind(ctx: Any, model: Any, spec: Any, *kept: Any) -> None:
    """Sets `ctx.native`, the handles of `model` and `spec` (`threads`, `threads_per_block` or the
    caller's workspace) for the native calls, and keeps both alive with the graph, with `kept`:
    the other objects whose handles the backward passes (a contact set, its settings), which
    `_release_unused_workspaces` would otherwise drop once the caller no longer holds them."""
    ctx.native = (_handle(model), _handle(spec))
    ctx.objects = (model, spec, *kept)
    if not _compiling():
        _LIVE_CONTEXTS.add(ctx)


def _call_workspace(model: int, spec: int, like: Any) -> Any:
    """The workspace of a native call on `like`'s device and batch: a `BatchWorkspace` on the CPU, a
    `cu.Batch` on CUDA. `model` and `spec` are handles; `spec` is the op's `threads` (CPU) or
    `threads_per_block` (CUDA), or the caller's own workspace."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    if like.is_cuda:
        return _cuda_workspace(model, like.shape[0], spec, like.device.index)[1]
    return _workspace(model, like.shape[0], spec)


def _stream(like: Any) -> int:
    return _current_stream_handle(_require_torch(), like.device.index)


def _columns_bar(bar: np.ndarray, rows: int) -> np.ndarray:
    """A (batch, nv * rows) columns cotangent as the (batch, rows, nv) view the native VJPs read in
    place."""
    return np.swapaxes(bar.reshape(bar.shape[0], -1, rows), 1, 2)


def _frames_columns_bar(bar: np.ndarray, frames: int, rows: int, nv: int = -1) -> np.ndarray:
    """A (batch, frames * nv * rows) columns cotangent as the (batch, frames, rows, nv) view the
    native multi-target VJPs read in place."""
    return np.swapaxes(bar.reshape(bar.shape[0], frames, nv, rows), 2, 3)


def _from_host(array: np.ndarray, like: Any) -> Any:
    """A native result as a tensor of `like`'s dtype, with its array kept for `_host`. A native
    Jacobian, a (batch, [frames,] rows, nv) view of column-major memory, becomes that memory: the
    C-contiguous (batch, [frames,] nv, rows) columns."""
    if array.ndim in (3, 4) and not array.flags.c_contiguous:
        columns = np.swapaxes(array, -2, -1)
        if columns.flags.c_contiguous:
            array = columns
    result = _require_torch().from_numpy(array)
    if result.dtype != like.dtype:
        return result.to(dtype=like.dtype)
    if array.flags.c_contiguous:
        result._articulus_host = (result.data_ptr(), array)
    return result


def _shaped(*shapes):
    """A native's `shape` function: `shapes[i](*args)` is output i's shape, every output with the
    dtype and device of the native's first argument."""
    def shape(*args):
        results = tuple(args[0].new_empty(make(*args)) for make in shapes)
        return results[0] if len(results) == 1 else results
    return shape


def _like(index: int):
    """The shape of argument `index`."""
    return lambda *args: tuple(args[index].shape)


def _rows(*dims):
    """A `_shaped` entry: (batch, *dims), each an int or "nv" (the model's, from the handle that
    is the call's `model` argument at `model_index`)."""
    def make(*args, model_index):
        nv = _OBJECTS[args[model_index]].nv
        return (args[0].shape[0], *(nv if dim == "nv" else dim for dim in dims))
    return make


def _model_shaped(model_index: int, *outputs):
    """`_shaped` for natives whose outputs' dimensions are (batch, ...) of the model's nv."""
    return _shaped(*(functools.partial(output, model_index=model_index) for output in outputs))


@_native("parameter_version(Tensor like, int model, int spec) -> Tensor",
         lambda like, model, spec: _require_torch().empty((), dtype=_require_torch().int64),
         kernel=lambda like, model, spec: _require_torch().tensor(
             _parameter_version(like, model, spec)))
def _parameter_version(like, model, spec):
    return _call_workspace(model, spec, like).parameter_version


@_native("checked_parameters(Tensor grad, Tensor version, int model, int spec) -> Tensor",
         lambda grad, version, model, spec: grad.new_empty(grad.shape),
         kernel=lambda grad, version, model, spec: _checked_parameters(
             grad, version, model, spec).clone(memory_format=_require_torch().contiguous_format))
def _checked_parameters(grad, version, model, spec):
    """`grad`, once the workspace's parameters are those of the forward pass (version `version`)."""
    if _call_workspace(model, spec, grad).parameter_version != int(version):
        raise RuntimeError(
            "the workspace's per-robot parameters changed between forward and backward; "
            "run backward before uploading new ones")
    return grad


def _tracks_parameters(impl):
    """Makes `backward` refuse to run once the workspace's per-robot parameters changed since
    `forward`: it would otherwise silently differentiate through the new values. The forward binds
    the call (`_bind`); only a caller's own workspace takes parameters, so the cached ones, of an
    integer `threads`/`threads_per_block`, are not checked. The first gradient passes through the
    check, which orders it before the backward's native calls under torch.compile."""
    forward, backward = impl.forward, impl.backward

    def tracked_forward(ctx, *args):
        result = forward(ctx, *args)
        # A kept-factor forward keeps the version with its factors, and its backward checks it.
        if isinstance(ctx.objects[1], int) or getattr(ctx, "kept", False):
            ctx.parameter_version = None
            return result
        like = result[0] if isinstance(result, tuple) else result
        ctx.parameter_version = _call("parameter_version", like, *ctx.native)
        return result

    def tracked_backward(ctx, *grads):
        if ctx.parameter_version is None:
            return backward(ctx, *grads)
        grads = list(grads)
        for index, grad in enumerate(grads):
            if grad is not None:
                grads[index] = _call("checked_parameters", grad, ctx.parameter_version,
                                     *ctx.native)
                break
        return backward(ctx, *grads)

    impl.forward = staticmethod(tracked_forward)
    impl.backward = staticmethod(tracked_backward)
    return impl


def _check_state(torch, tensor: Any, name: str, last_dim: int, like: Any) -> None:
    """`tensor` is a (batch, last_dim) float tensor on `like`'s device; in a build with
    ARTICULUS_ENABLE_RUNTIME_VALIDATION also with `like`'s batch and dtype (the native call reads
    `like`'s batch of rows from every input)."""
    if like.is_cuda:
        _check_cuda_tensor(torch, tensor, name, last_dim)
        if tensor.get_device() != like.get_device():
            raise ValueError(f"{name} must be on {like.device}, like the rest of this call")
    else:   # _check_tensor requires the CPU
        _check_tensor(torch, tensor, name, last_dim)
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be (batch, {last_dim}); got shape {tuple(tensor.shape)}")
    if not has_runtime_validation:
        return
    if tensor.shape[0] != like.shape[0]:
        raise ValueError(f"{name} has a batch of {tensor.shape[0]}; the rest of this call has "
                         f"{like.shape[0]}")
    if tensor.dtype != like.dtype:
        raise ValueError(f"{name} is {tensor.dtype}; the rest of this call is {like.dtype}")


# ---- aba, rnea, mass_matvec, inverse_mass_matvec ---------------------------------------------------
# Each native takes q and its inputs (batch, nv). On CUDA, aba and rnea (and their JVPs and VJPs)
# bind them and their outputs to the cached batch for the call (no copy in or out); the others
# upload them into the cached batch before the call: the batch is shared scratch another call may
# have overwritten since.
def _bound_call(call, batch, stream, inputs, outputs):
    """`call` on `batch`, reading `inputs` and writing `outputs` ({name: tensor}) in place."""
    inputs = {key: value.contiguous() for key, value in inputs.items()}
    try:
        batch.bind(**inputs, **outputs)
    except ValueError:  # inputs sharing memory (one tensor for v and a): uploaded instead
        batch.unbind()
        state = dict(inputs)
        tangents = {key: state.pop(key) for key in ("dq", "dv", "da", "dtau") if key in state}
        cotangents = {key: state.pop(key) for key in ("tau_bar", "a_bar") if key in state}
        _upload_state(batch, stream, state.pop("q"), tangents=tangents, cotangents=cotangents,
                      **state)
        out = tuple(outputs.values())
        return call(batch, stream=stream, out=out if len(out) > 1 else out[0])
    try:
        return call(batch, stream=stream)
    finally:
        batch.unbind()


def _distinct_storage(inputs: dict) -> dict:
    """`inputs` with a copy of each tensor whose storage an earlier one uses, so that `_bound_call`
    binds them all, writing every output it binds, rather than uploading them."""
    seen = set()
    for key, value in inputs.items():
        storage = value.untyped_storage().data_ptr()
        if storage in seen:
            inputs[key] = value.clone()
        seen.add(storage)
    return inputs


def _empty(like, count=1):
    return tuple(like.new_empty(like.shape) for _ in range(count))


def _upload_state(batch: Any, stream: int, q: Any, *, tangents=None, cotangents=None, **state):
    batch.upload_cuda(q=q.contiguous(), stream=stream,
                      **{key: value.contiguous() for key, value in state.items()})
    if tangents:
        batch.upload_tangents_cuda(stream=stream,
                                   **{key: value.contiguous() for key, value in tangents.items()})
    if cotangents:
        batch.upload_cotangents_cuda(stream=stream,
                                     **{key: value.contiguous() for key, value in cotangents.items()})


_NV = _like(1)


@_native("aba(Tensor q, Tensor v, Tensor tau, int model, int spec) -> Tensor", _shaped(_NV))
def _aba(q, v, tau, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        a = _take_out()
        return _bound_call(_cuda.aba_cuda, batch, stream, {"q": q, "v": v, "tau": tau},
                           {"a": _empty(v)[0] if a is None else a})
    return _from_host(_batch.aba(batch, _host_array(q), _host_array(v),
                                              _host_array(tau)), v)


@_native("aba_vjp(Tensor q, Tensor v, Tensor tau, Tensor a_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _aba_vjp(q, v, tau, a_bar, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        _, tau_bar, q_bar, v_bar = _bound_call(
            _cuda.aba_vjp_cuda, batch, stream, {"q": q, "v": v, "tau": tau, "a_bar": a_bar},
            dict(zip(("a", "aba_vjp_tau_bar", "aba_vjp_q_bar", "aba_vjp_v_bar"), _empty(v, 4))))
        return q_bar, v_bar, tau_bar
    _, tau_bar, q_bar, v_bar = _batch.aba_vjp(
        batch, _host_array(q), _host_array(v), _host_array(tau), _host_array(a_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(tau_bar, v)


# Whether the backwards of the ops in _KEPT_NATIVES start from what their forwards kept (False:
# they run the op again, the memory-light path).
_KEEP_FORWARD_STATE = True
# (op, on CUDA) -> (the forward that also returns what its backward needs, that backward).
_KEPT_NATIVES = {
    ("aba", False): ("aba_keep", "aba_vjp_kept"),
    ("aba", True): ("aba_keep_cuda", "aba_vjp_kept_cuda"),
    ("rnea", True): ("rnea_keep_cuda", "rnea_vjp_kept_cuda"),
    ("inverse_mass_matvec", False): ("inverse_mass_matvec_keep", "inverse_mass_matvec_vjp_kept"),
    ("inverse_mass_matvec", True): ("inverse_mass_matvec_keep_cuda",
                                    "inverse_mass_matvec_vjp_kept_cuda"),
    ("centroidal_momentum", False): ("centroidal_momentum_keep", "centroidal_momentum_vjp_kept"),
    ("centroidal_momentum", True): ("centroidal_momentum_keep_cuda",
                                    "centroidal_momentum_vjp_kept_cuda"),
    ("centroidal_map_matvec", False): ("centroidal_momentum_keep", "centroidal_momentum_vjp_kept"),
    ("centroidal_map_matvec", True): ("centroidal_momentum_keep_cuda",
                                      "centroidal_momentum_vjp_kept_cuda"),
    ("centroidal_map_transpose_matvec", False): ("centroidal_map_transpose_matvec_keep",
                                                 "centroidal_map_transpose_matvec_vjp_kept"),
    ("centroidal_map_transpose_matvec", True): ("centroidal_map_transpose_matvec_keep_cuda",
                                                "centroidal_map_transpose_matvec_vjp_kept_cuda"),
    ("nonlinear_effects", True): ("nonlinear_effects_keep_cuda",
                                  "nonlinear_effects_vjp_kept_cuda"),
    ("generalized_gravity", True): ("generalized_gravity_keep_cuda",
                                    "generalized_gravity_vjp_kept_cuda"),
    ("centroidal_momentum_time_variation", False): (
        "centroidal_momentum_time_variation_keep",
        "centroidal_momentum_time_variation_vjp_kept"),
    ("centroidal_momentum_time_variation", True): (
        "centroidal_momentum_time_variation_keep_cuda",
        "centroidal_momentum_time_variation_vjp_kept_cuda"),
}


def _aba_keep_shape(q, v, tau, model, spec):
    """`aba_keep`'s outputs. Its kept array holds the factors (a whole number of groups of the
    SIMD width, from the model's layout: the batch may be symbolic here), the batch's a, and the
    parameter version (8 bytes)."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    per_group, width = _batch._aba_factors_layout(spec if not isinstance(spec, int) else model)
    batch, nv = v.shape
    entries = per_group * ((batch + width - 1) // width) + batch * nv + 8 // v.element_size()
    return v.new_empty(v.shape), v.new_empty((entries,))


@_native("aba_keep(Tensor q, Tensor v, Tensor tau, int model, int spec) -> (Tensor, Tensor)",
         _aba_keep_shape)
def _aba_keep(q, v, tau, model, spec):
    """`aba` on the CPU, also returning what `aba_vjp_kept` needs: its factorization of M(q), a,
    and the workspace's parameter version, which is read in this op so that it is the forward's
    (a version op of its own would be free to move to the backward under torch.compile, as
    nothing in the forward uses it; see `_tracks_parameters`)."""
    a, kept = _batch._aba_keep_factors(_call_workspace(model, spec, v), _host_array(q),
                                       _host_array(v), _host_array(tau))
    return _from_host(a, v), _require_torch().from_numpy(kept)


@_native("aba_vjp_kept(Tensor q, Tensor v, Tensor tau, Tensor kept, Tensor a_bar, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _aba_vjp_kept(q, v, tau, kept, a_bar, model, spec):
    """`aba_vjp` on the CPU from what `aba_keep` returned for the same inputs (no second ABA)."""
    tau_bar, q_bar, v_bar = _batch._aba_vjp_from_factors(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host_array(tau),
        _host(kept), _host_array(a_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(tau_bar, v)


def _aba_keep_cuda_shape(q, v, tau, model, spec):
    """`aba_keep_cuda`'s outputs; the kept array grows linearly with the batch, which may be
    symbolic here."""
    torch = _require_torch()
    per_robot = _cuda._aba_kept_entries_cuda(_OBJECTS[model], 1)
    return (v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("aba_keep_cuda(Tensor q, Tensor v, Tensor tau, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _aba_keep_cuda_shape)
def _aba_keep_cuda(q, v, tau, model, spec):
    """`aba` on CUDA, also returning what `aba_vjp_kept_cuda` needs: its factorization of M(q)
    and a on the device, and the workspace's parameter version on the host (no synchronization to
    read it back; an output of this op, so that it is the forward's: see `_aba_keep`)."""
    batch = _call_workspace(model, spec, v)
    kept = v.new_empty((_cuda._aba_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._aba_keep_factors_cuda(batch, kept.data_ptr(), kept.numel(), stream=stream,
                                            out=out)

    a = _bound_call(keep, batch, _stream(v), {"q": q, "v": v, "tau": tau}, {"a": _empty(v)[0]})
    return a, kept, _require_torch().tensor(batch.parameter_version)


@_native("aba_vjp_kept_cuda(Tensor q, Tensor v, Tensor tau, Tensor kept, Tensor version, "
         "Tensor a_bar, int model, int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _aba_vjp_kept_cuda(q, v, tau, kept, version, a_bar, model, spec):
    """`aba_vjp` on CUDA from what `aba_keep_cuda` returned for the same inputs (no second ABA)."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(a_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._aba_vjp_from_factors_cuda(batch, kept.data_ptr(), kept.numel(),
                                                stream=stream, out=out)

    tau_bar, q_bar, v_bar = _bound_call(
        vjp, _call_workspace(model, spec, v), _stream(v),
        {"q": q, "v": v, "tau": tau, "a_bar": a_bar},
        dict(zip(("aba_vjp_tau_bar", "aba_vjp_q_bar", "aba_vjp_v_bar"), _empty(v, 3))))
    return q_bar, v_bar, tau_bar


@_native("aba_jvp(Tensor q, Tensor v, Tensor tau, Tensor dq, Tensor dv, Tensor dtau, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _aba_jvp(q, v, tau, dq, dv, dtau, model, spec):
    """(aba, its tangent)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        a, da = _empty(v, 2)
        _bound_call(_cuda.aba_jvp_cuda, batch, stream,
                    _distinct_storage(
                        {"q": q, "v": v, "tau": tau, "dq": dq, "dv": dv, "dtau": dtau}),
                    {"a": a, "aba_jvp_da": da})
        return a, da
    a, da = _batch.aba_jvp(batch, *(_host_array(x) for x in (q, v, tau, dq, dv, dtau)))
    return _from_host(a, v), _from_host(da, v)


@_native("rnea(Tensor q, Tensor v, Tensor a, int model, int spec) -> Tensor", _shaped(_NV))
def _rnea(q, v, a, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        tau = _take_out()
        return _bound_call(_cuda.rnea_cuda, batch, stream, {"q": q, "v": v, "a": a},
                           {"tau": _empty(v)[0] if tau is None else tau})
    return _from_host(_batch.rnea(batch, _host_array(q), _host_array(v),
                                               _host_array(a)), v)


@_native("rnea_vjp(Tensor q, Tensor v, Tensor a, Tensor tau_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _rnea_vjp(q, v, a, tau_bar, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        return _bound_call(
            _cuda.rnea_vjp_cuda, batch, stream, {"q": q, "v": v, "a": a, "tau_bar": tau_bar},
            dict(zip(("tau", "rnea_vjp_q_bar", "rnea_vjp_v_bar", "rnea_vjp_a_bar"),
                     _empty(v, 4))))[1:]
    _, q_bar, v_bar, a_bar = _batch.rnea_vjp(
        batch, _host_array(q), _host_array(v), _host_array(a), _host_array(tau_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(a_bar, v)


def _rnea_keep_cuda_shape(q, v, a, model, spec):
    """`rnea_keep_cuda`'s outputs; the kept array grows linearly with the batch, which may be
    symbolic here."""
    torch = _require_torch()
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1)
    return (v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("rnea_keep_cuda(Tensor q, Tensor v, Tensor a, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _rnea_keep_cuda_shape)
def _rnea_keep_cuda(q, v, a, model, spec):
    """`rnea` on CUDA, also returning what `rnea_vjp_kept_cuda` needs: its per-body state on the
    device, and the workspace's parameter version on the host (see `_aba_keep_cuda`)."""
    batch = _call_workspace(model, spec, v)
    kept = v.new_empty((_cuda._rnea_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._rnea_keep_state_cuda(batch, kept.data_ptr(), kept.numel(), stream=stream,
                                           out=out)

    tau = _bound_call(keep, batch, _stream(v), {"q": q, "v": v, "a": a}, {"tau": _empty(v)[0]})
    return tau, kept, _require_torch().tensor(batch.parameter_version)


@_native("rnea_vjp_kept_cuda(Tensor q, Tensor v, Tensor a, Tensor kept, Tensor version, "
         "Tensor tau_bar, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _shaped(_NV, _NV, _NV))
def _rnea_vjp_kept_cuda(q, v, a, kept, version, tau_bar, model, spec):
    """`rnea_vjp` on CUDA from what `rnea_keep_cuda` returned for the same inputs (no second
    RNEA)."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(tau_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._rnea_vjp_from_state_cuda(batch, kept.data_ptr(), kept.numel(),
                                               stream=stream, out=out)

    return _bound_call(
        vjp, _call_workspace(model, spec, v), _stream(v),
        {"q": q, "v": v, "a": a, "tau_bar": tau_bar},
        dict(zip(("rnea_vjp_q_bar", "rnea_vjp_v_bar", "rnea_vjp_a_bar"), _empty(v, 3))))


def _nonlinear_effects_keep_cuda_shape(q, v, model, spec):
    torch = _require_torch()
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1)
    return (v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("nonlinear_effects_keep_cuda(Tensor q, Tensor v, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _nonlinear_effects_keep_cuda_shape)
def _nonlinear_effects_keep_cuda(q, v, model, spec):
    """`nonlinear_effects` on CUDA, also returning its per-body state on the device and parameter
    version on the host (as `_rnea_keep_cuda`)."""
    batch = _call_workspace(model, spec, v)
    kept = v.new_empty((_cuda._rnea_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._nonlinear_effects_keep_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    tau = _bound_call(keep, batch, _stream(v), {"q": q, "v": v}, {"tau": _empty(v)[0]})
    return tau, kept, _require_torch().tensor(batch.parameter_version)


@_native("nonlinear_effects_vjp_kept_cuda(Tensor q, Tensor v, Tensor kept, Tensor version, "
         "Tensor y_bar, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _nonlinear_effects_vjp_kept_cuda(q, v, kept, version, y_bar, model, spec):
    """`nonlinear_effects_vjp` on CUDA from what `nonlinear_effects_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._nonlinear_effects_vjp_from_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    return _bound_call(
        vjp, _call_workspace(model, spec, v), _stream(v),
        {"q": q, "v": v, "tau_bar": y_bar},
        dict(zip(("rnea_vjp_q_bar", "rnea_vjp_v_bar"), _empty(v, 2))))


def _generalized_gravity_keep_cuda_shape(q, model, spec):
    torch = _require_torch()
    nv = _OBJECTS[model].nv
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1)
    return (q.new_empty((q.shape[0], nv)), q.new_empty((per_robot * q.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("generalized_gravity_keep_cuda(Tensor q, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _generalized_gravity_keep_cuda_shape)
def _generalized_gravity_keep_cuda(q, model, spec):
    """`generalized_gravity` on CUDA, also returning its per-body transforms and forces on the
    device and parameter version on the host."""
    batch = _call_workspace(model, spec, q)
    nv = _OBJECTS[model].nv
    kept = q.new_empty((_cuda._rnea_kept_entries_cuda(_OBJECTS[model], q.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._generalized_gravity_keep_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    y = _bound_call(keep, batch, _stream(q), {"q": q}, {"tau": q.new_empty((q.shape[0], nv))})
    return y, kept, _require_torch().tensor(batch.parameter_version)


@_native("generalized_gravity_vjp_kept_cuda(Tensor q, Tensor kept, Tensor version, "
         "Tensor y_bar, int model, int spec) -> Tensor",
         lambda q, kept, version, y_bar, model, spec: y_bar.new_empty(y_bar.shape))
def _generalized_gravity_vjp_kept_cuda(q, kept, version, y_bar, model, spec):
    """`generalized_gravity_vjp` on CUDA from what `generalized_gravity_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._generalized_gravity_vjp_from_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    return _bound_call(
        vjp, _call_workspace(model, spec, y_bar), _stream(y_bar),
        {"q": q, "tau_bar": y_bar}, {"rnea_vjp_q_bar": y_bar.new_empty(y_bar.shape)})


@_native("rnea_jvp(Tensor q, Tensor v, Tensor a, Tensor dq, Tensor dv, Tensor da, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _rnea_jvp(q, v, a, dq, dv, da, model, spec):
    """(rnea, its tangent)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        tau, dtau = _empty(v, 2)
        _bound_call(_cuda.rnea_jvp_cuda, batch, stream,
                    _distinct_storage({"q": q, "v": v, "a": a, "dq": dq, "dv": dv, "da": da}),
                    {"tau": tau, "rnea_jvp_dtau": dtau})
        return tau, dtau
    tau, dtau = _batch.rnea_jvp(batch, *(_host_array(x) for x in (q, v, a, dq, dv, da)))
    return _from_host(tau, v), _from_host(dtau, v)


@_native("mass_matvec(Tensor q, Tensor x, int model, int spec) -> Tensor", _shaped(_NV))
def _mass_matvec(q, x, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"da": x})
        return _cuda.mass_matvec_cuda(batch, stream=stream, out=_take_out())
    return _from_host(_batch.mass_matvec(batch, _host_array(q), _host_array(x)), x)


@_native("mass_matvec_vjp(Tensor q, Tensor x, Tensor y_bar, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _mass_matvec_vjp(q, x, y_bar, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"da": x}, cotangents={"y_bar": y_bar})
        return _cuda.mass_matvec_vjp_cuda(batch, stream=stream)[1:]
    _, q_bar, x_bar = _batch.mass_matvec_vjp(
        batch, _host_array(q), _host_array(x), _host_array(y_bar))
    return _from_host(q_bar, x), _from_host(x_bar, x)


@_native("mass_matvec_jvp(Tensor q, Tensor x, Tensor dq, Tensor dx, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _mass_matvec_jvp(q, x, dq, dx, model, spec):
    """(M(q) x, d(M(q) x)) in a single gravity-free pass."""
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        y, dy = _empty(x, 2)
        _bound_call(_cuda._mass_matvec_jvp_cuda, batch, stream,
                    _distinct_storage({"q": q, "a": x, "dq": dq, "da": dx}),
                    {"tau": y, "rnea_jvp_dtau": dy})
        return y, dy
    y, dy = _batch._mass_matvec_jvp(batch, *(_host_array(t) for t in (q, x, dq, dx)))
    return _from_host(y, x), _from_host(dy, x)


@_native("inverse_mass_matvec_jvp(Tensor q, Tensor x, Tensor dq, Tensor dx, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_jvp(q, x, dq, dx, model, spec):
    """(M(q)^-1 x, d(M(q)^-1 x)) in a single position-only factorization pass."""
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        z, dz = _empty(x, 2)
        _bound_call(_cuda._inverse_mass_matvec_jvp_cuda, batch, stream,
                    _distinct_storage({"q": q, "tau": x, "dq": dq, "dtau": dx}),
                    {"a": z, "aba_jvp_da": dz})
        return z, dz
    z, dz = _batch._inverse_mass_matvec_jvp(batch, *(_host_array(t) for t in (q, x, dq, dx)))
    return _from_host(z, x), _from_host(dz, x)


@_native("inverse_mass_matvec(Tensor q, Tensor x, int model, int spec) -> Tensor", _shaped(_NV))
def _inverse_mass_matvec(q, x, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"dtau": x})
        return _cuda.inverse_mass_matvec_cuda(batch, stream=stream, out=_take_out())
    return _from_host(_batch.inverse_mass_matvec(batch, _host_array(q),
                                                              _host_array(x)), x)


def _inverse_mass_matvec_keep_shape(q, x, model, spec):
    """`inverse_mass_matvec_keep`'s outputs; its kept array as `aba_keep`'s, with z for a."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    per_group, width = _batch._aba_factors_layout(spec if not isinstance(spec, int) else model)
    batch, nv = x.shape
    entries = per_group * ((batch + width - 1) // width) + batch * nv + 8 // x.element_size()
    return x.new_empty(x.shape), x.new_empty((entries,))


@_native("inverse_mass_matvec_keep(Tensor q, Tensor x, int model, int spec) -> (Tensor, Tensor)",
         _inverse_mass_matvec_keep_shape)
def _inverse_mass_matvec_keep(q, x, model, spec):
    """`inverse_mass_matvec` on the CPU, also returning what `inverse_mass_matvec_vjp_kept` needs:
    its factorization of M(q), z, and the workspace's parameter version (see `_aba_keep`)."""
    z, kept = _batch._inverse_mass_matvec_keep_factors(_call_workspace(model, spec, x),
                                                       _host_array(q), _host_array(x))
    return _from_host(z, x), _require_torch().from_numpy(kept)


@_native("inverse_mass_matvec_vjp_kept(Tensor q, Tensor x, Tensor kept, Tensor z_bar, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_vjp_kept(q, x, kept, z_bar, model, spec):
    """`inverse_mass_matvec_vjp` on the CPU from what `inverse_mass_matvec_keep` returned for the
    same inputs: no factorization (the plain one runs two)."""
    q_bar, x_bar = _batch._inverse_mass_matvec_vjp_from_factors(
        _call_workspace(model, spec, x), _host_array(q), _host(kept), _host_array(z_bar))
    return _from_host(q_bar, x), _from_host(x_bar, x)


def _inverse_mass_matvec_keep_cuda_shape(q, x, model, spec):
    """`inverse_mass_matvec_keep_cuda`'s outputs; the kept array as `aba_keep_cuda`'s."""
    torch = _require_torch()
    per_robot = _cuda._aba_kept_entries_cuda(_OBJECTS[model], 1)
    return (x.new_empty(x.shape), x.new_empty((per_robot * x.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("inverse_mass_matvec_keep_cuda(Tensor q, Tensor x, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _inverse_mass_matvec_keep_cuda_shape)
def _inverse_mass_matvec_keep_cuda(q, x, model, spec):
    """`inverse_mass_matvec` on CUDA, also returning what `inverse_mass_matvec_vjp_kept_cuda`
    needs: its factorization and z on the device, and the workspace's parameter version on the
    host (see `_aba_keep_cuda`)."""
    batch = _call_workspace(model, spec, x)
    stream = _stream(x)
    kept = x.new_empty((_cuda._aba_kept_entries_cuda(_OBJECTS[model], x.shape[0]),))
    _upload_state(batch, stream, q, tangents={"dtau": x})
    z = _cuda._inverse_mass_matvec_keep_factors_cuda(batch, kept.data_ptr(), kept.numel(),
                                                     stream=stream)
    return z, kept, _require_torch().tensor(batch.parameter_version)


@_native("inverse_mass_matvec_vjp_kept_cuda(Tensor q, Tensor x, Tensor kept, Tensor version, "
         "Tensor z_bar, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_vjp_kept_cuda(q, x, kept, version, z_bar, model, spec):
    """`inverse_mass_matvec_vjp` on CUDA from what `inverse_mass_matvec_keep_cuda` returned for the
    same inputs: no factorization."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(z_bar, version, model, spec)
    batch = _call_workspace(model, spec, x)
    stream = _stream(x)
    _upload_state(batch, stream, q, cotangents={"y_bar": z_bar})
    q_bar, x_bar = _cuda._inverse_mass_matvec_vjp_from_factors_cuda(
        batch, kept.data_ptr(), kept.numel(), stream=stream)
    return q_bar, x_bar


@_native("inverse_mass_matvec_vjp(Tensor q, Tensor x, Tensor y_bar, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_vjp(q, x, y_bar, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"dtau": x}, cotangents={"y_bar": y_bar})
        return _cuda.inverse_mass_matvec_vjp_cuda(batch, stream=stream)[1:]
    _, q_bar, x_bar = _batch.inverse_mass_matvec_vjp(
        batch, _host_array(q), _host_array(x), _host_array(y_bar))
    return _from_host(q_bar, x), _from_host(x_bar, x)


def _dynamics_jvp(kind: str):
    """The hook that lets `torch.autograd.forward_ad` call the analytical JVP of a dynamics op."""
    native = f"{kind}_jvp"
    count = 1 if kind in ("mass_matvec", "inverse_mass_matvec") else 2

    def hook(ctx, _q_value, dq, *tangents):
        torch = _require_torch()
        q, *others = ctx.saved_tensors
        zero = torch.zeros_like(others[0])
        dq = zero if dq is None else dq
        given = [zero if tangent is None else tangent for tangent in tangents[:count]]
        return _call(native, q, *others[:count], dq, *given, *ctx.native)[1]
    return staticmethod(hook)


def _make_dynamics_impl(kind: str, names: tuple) -> type:
    """The Function of `kind` (q, *names) -> (batch, nv), on either device. q is (value, carrier):
    value is this model's full ambient q (plain data, what the algorithms read); carrier is the
    full tangent-shaped q whose gradient -- the native VJP's own q_bar -- goes straight back to
    it, exactly like SE3's own carrier."""

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            torch = _require_torch()
            values, (model, spec) = rest[:len(names)], rest[len(names):]
            nv = _model_layout(model).nv
            for value, name in zip(values, names):
                _check_state(torch, value, name, nv, q_value)
            _bind(ctx, model, spec)
            ctx.save_for_forward(q_value, *values)
            # Where it has one, the op keeps what its backward needs, which then does not run the
            # op again (see _KEPT_NATIVES).
            ctx.kept = (_KEPT_NATIVES.get((kind, q_value.is_cuda))
                        if _KEEP_FORWARD_STATE and any(ctx.needs_input_grad) else None)
            if ctx.kept:
                result, *kept = _call(ctx.kept[0], q_value, *values, *ctx.native)
                ctx.save_for_backward(q_value, *values, *kept)
                return result
            ctx.save_for_backward(q_value, *values)
            return _call(kind, q_value, *values, *ctx.native)

        @staticmethod
        def backward(ctx, grad):
            native = ctx.kept[1] if ctx.kept else f"{kind}_vjp"
            bars = _call(native, *ctx.saved_tensors, grad, *ctx.native)
            return (None, *bars, None, None)

    Impl.jvp = _dynamics_jvp(kind)
    Impl.__name__ = "_" + "".join(part.title() for part in kind.split("_")) + "Impl"
    return Impl


_AbaImpl = _make_dynamics_impl("aba", ("v", "tau"))
_RneaImpl = _make_dynamics_impl("rnea", ("v", "a"))
_MassMatvecImpl = _make_dynamics_impl("mass_matvec", ("x",))
_InverseMassMatvecImpl = _make_dynamics_impl("inverse_mass_matvec", ("x",))


def _apply_dynamics(impl, model, q, values, threads, threads_per_block, workspace):
    """`impl` applied to (q, *values) on the device of q, with the CPU's `threads` or CUDA's
    `threads_per_block`, or the caller's own `workspace`."""
    torch = _require_torch()
    q_value, q_carrier = _resolve_q(model, q)
    if workspace is not None:
        spec = workspace
    else:
        spec = threads_per_block if q_value.is_cuda else threads
    fused = _fused_dynamics_jvp(torch, impl, model, spec, q_value, q_carrier, values)
    if fused is not None:
        return fused
    return _get_function(torch, impl).apply(q_value, q_carrier, *values, model, spec)


# The dynamics ops whose native JVP also returns the value: under forward mode alone, one call
# gives both, where the Function would run the op and then its JVP.
_FUSED_JVP_NATIVES = {"_AbaImpl": ("aba_jvp", ("v", "tau")),
                      "_RneaImpl": ("rnea_jvp", ("v", "a")),
                      "_MassMatvecImpl": ("mass_matvec_jvp", ("x",)),
                      "_InverseMassMatvecImpl": ("inverse_mass_matvec_jvp", ("x",))}


def _forward_only(torch, q_carrier, values):
    """The unpacked duals of (q_carrier, *values) when only forward mode needs this call: inside a
    forward-mode level, not compiling, some input with a tangent and none that reverse mode
    differentiates. None otherwise, when the op's Function runs."""
    if _forward_ad._current_level < 0 or _compiling():
        return None
    inputs = (q_carrier, *values)
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        return None
    unpacked = [_forward_ad.unpack_dual(x) for x in inputs]
    if all(x.tangent is None for x in unpacked):
        return None
    return unpacked


def _tangents(torch, unpacked):
    """The tangents of unpacked duals, zero where an input has none."""
    return [torch.zeros_like(x.primal) if x.tangent is None else x.tangent for x in unpacked]


def _tangent_group_unpack(torch, count, q_carrier, values, op_name):
    """Validate `tangent_group=count` and unpack forward-mode duals.
    Returns `None` when `count == 1`. For `count > 1`, returns `(unpacked, all_none_tangents)`
    where `unpacked` mirrors `(q_carrier, *values)` (preserving `None` entries)."""
    if count < 1:
        raise ValueError(f"tangent_group must be >= 1; got {count}")
    if count == 1:
        return None
    if _forward_ad._current_level < 0:
        raise ValueError(
            f"tangent_group > 1 is forward mode only: call {op_name} inside "
            "torch.autograd.forward_ad.dual_level()")
    inputs = [x for x in (q_carrier, *values) if x is not None]
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        raise ValueError(
            "tangent_group > 1 is forward mode only and does not support requires_grad=True")
    rows = q_carrier.shape[0]
    if rows % count != 0:
        raise ValueError(
            f"tangent_group={count} needs a batch that is a multiple of it; got {rows}")
    unpacked = [None if x is None else _forward_ad.unpack_dual(x) for x in (q_carrier, *values)]
    all_none = all(u is None or u.tangent is None for u in unpacked)
    return unpacked, all_none


def _lead_primal(tensor, count):
    return None if tensor is None else tensor[::count].contiguous()


def _group_tangent(torch, item):
    if item is None:
        return None
    return torch.zeros_like(item.primal) if item.tangent is None else item.tangent.contiguous()


def _optional_group_tangent(item):
    """Return contiguous tangent tensor if present, else None (skipping zero tangent work)."""
    if item is None or item.tangent is None:
        return None
    return item.tangent.contiguous()


def _flat_wrench_tangents(dw):
    return None if dw is None else dw.reshape(dw.shape[0], -1).contiguous()


def _dynamics_jvp_group(torch, op, model, q, v, x, contacts, contact_forces, external_forces,
                        threads, threads_per_block, workspace, count):
    """Shared multi-tangent JVP for aba (`op='aba'`) and rnea (`op='rnea'`)."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, x, contacts, threads,
                                               threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (v, x, forces, wrenches),
                                               op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    x_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        fn = aba if op == "aba" else rnea
        y = fn(model, q_lead, v_primal, x_primal, external_forces=w_primal, contacts=contacts,
               contact_forces=f_primal, threads=threads, threads_per_block=threads_per_block,
               workspace=workspace, tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dx = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dy = torch.empty_like(dq)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, x_primal, f_primal, w_primal,
                                  op == "aba", c_handle)
            fn_cu = _cuda.aba_jvp_group_cuda if op == "aba" else _cuda.rnea_jvp_group_cuda
            y = fn_cu(batch, count, dq, dv, dx, dy,
                      external_force_tangents=_flat_wrench_tangents(dw),
                      contact_force_tangents=df, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    fn_cpu = _batch.aba_jvp if op == "aba" else _batch.rnea_jvp
    y, dy = fn_cpu(batch, *(_host_array(t) for t in (q_primal, v_primal, x_primal, dq, dv, dx)),
                   external_forces=_native_wrenches(w_primal),
                   external_force_tangents=_native_wrenches(dw), contacts=contacts,
                   contact_forces=_as_array(f_primal), contact_force_tangents=_optional_host(df),
                   tangent_group=count)
    return _forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, v_primal))


def _matvec_jvp_group(torch, op, model, q, x, threads, threads_per_block, workspace, count):
    """Shared multi-tangent JVP for mass_matvec and inverse_mass_matvec."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    _check_state(torch, x, "x", nv, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (x,), op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    x_primal = _lead_primal(unpacked[1].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        fn = mass_matvec if op == "mass_matvec" else inverse_mass_matvec
        y = fn(model, q_lead, x_primal, threads=threads, threads_per_block=threads_per_block,
               workspace=workspace, tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dx = _group_tangent(torch, unpacked[1])
    batch = _call_workspace(_handle(model), _handle(spec), x_primal)
    if x_primal.is_cuda:
        stream = _stream(x_primal)
        dy = torch.empty_like(dq)
        if op == "mass_matvec":
            _upload_state(batch, stream, q_primal, a=x_primal)
            y = _cuda._mass_matvec_jvp_group_cuda(batch, count, dq, dx, dy, stream=stream)
        else:
            _upload_state(batch, stream, q_primal, tau=x_primal)
            y = _cuda._inverse_mass_matvec_jvp_group_cuda(batch, count, dq, dx, dy, stream=stream)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    fn_cpu = (_batch._mass_matvec_jvp if op == "mass_matvec"
              else _batch._inverse_mass_matvec_jvp)
    y, dy = fn_cpu(batch, *(_host_array(t) for t in (q_primal, x_primal, dq, dx)),
                   tangent_group=count)
    return _forward_ad.make_dual(_from_host(y, x_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, x_primal))


def _step_jvp_group(torch, model, q, v, tau, dt, contacts, contact_forces, external_forces,
                    threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for unconstrained step."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches), "step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        qn, vn = step(model, q_lead, v_primal, tau_primal, dt, external_forces=w_primal,
                      contacts=contacts, contact_forces=f_primal, threads=threads,
                      threads_per_block=threads_per_block, workspace=workspace, tangent_group=1)
        qn_val = (qn._value if isinstance(qn, Configuration) else qn).repeat_interleave(count, dim=0)
        vn = vn.repeat_interleave(count, dim=0)
        return _step_result(model, q, qn_val, _step_carrier(torch, model, qn_val)), vn
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dq_next = torch.empty_like(dq)
        dv_next = torch.empty_like(dv)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, tau_primal, f_primal, w_primal,
                                  True, c_handle)
            q_next, v_next = _cuda.step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau, dq_next, dv_next,
                external_force_tangents=_flat_wrench_tangents(dw),
                contact_force_tangents=df, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
    else:
        qn_h, vn_h, dqn_h, dvn_h = _batch.step_jvp(
            batch, *(_host_array(t) for t in (q_primal, v_primal, tau_primal, dq, dv, dtau)), dt,
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), contacts=contacts,
            contact_forces=_as_array(f_primal), contact_force_tangents=_optional_host(df),
            tangent_group=count)
        q_next = _from_host(qn_h, v_primal)
        v_next = _from_host(vn_h, v_primal)
        dq_next = _from_host(dqn_h, v_primal)
        dv_next = _from_host(dvn_h, v_primal)
    q_next = q_next.repeat_interleave(count, dim=0)
    v_next = v_next.repeat_interleave(count, dim=0)
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
    return _step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next)


def _nonlinear_effects_jvp_group(torch, model, q, v, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for nonlinear_effects (no external/contact forces)."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (v,), "nonlinear_effects")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        y = nonlinear_effects(model, q_lead, v_primal, threads=threads,
                              threads_per_block=threads_per_block, workspace=workspace,
                              tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    batch = _call_workspace(_handle(model), _handle(spec), v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dy = torch.empty_like(dq)
        _upload_state(batch, stream, q_primal, v=v_primal)
        y = _cuda.nonlinear_effects_jvp_group_cuda(batch, count, dq, dv, dy, stream=stream)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    y, dy = _batch.nonlinear_effects_jvp(
        batch, *(_host_array(t) for t in (q_primal, v_primal, dq, dv)), tangent_group=count)
    return _forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, v_primal))


def _generalized_gravity_jvp_group(torch, model, q, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for generalized_gravity."""
    q_value, q_carrier = _resolve_q(model, q)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (), "generalized_gravity")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        y = generalized_gravity(model, q_lead, threads=threads,
                                threads_per_block=threads_per_block, workspace=workspace,
                                tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    batch = _call_workspace(_handle(model), _handle(spec), q_primal)
    if q_primal.is_cuda:
        stream = _stream(q_primal)
        dg = torch.empty_like(dq)
        _upload_state(batch, stream, q_primal)
        g = _cuda.generalized_gravity_jvp_group_cuda(batch, count, dq, dg, stream=stream)
        return _forward_ad.make_dual(g.repeat_interleave(count, dim=0), dg)
    g, dg = _batch.generalized_gravity_jvp(
        batch, _host_array(q_primal), _host_array(dq), tangent_group=count)
    return _forward_ad.make_dual(_from_host(g, q_primal).repeat_interleave(count, dim=0),
                                 _from_host(dg, q_primal))


def _fused_dynamics_jvp(torch, impl, model, spec, q_value, q_carrier, values):
    """The dual output of `impl` on dual inputs from one native JVP call (see `_forward_only`),
    or None."""
    fused = _FUSED_JVP_NATIVES.get(impl.__name__)
    if fused is None:
        return None
    unpacked = _forward_only(torch, q_carrier, values)
    if unpacked is None:
        return None
    native, names = fused
    nv = _model_layout(model).nv
    for value, name in zip(values, names):
        _check_state(torch, value, name, nv, q_value)
    q_primal = _forward_ad.unpack_dual(q_value).primal
    value, tangent = _call(native, q_primal, *(x.primal for x in unpacked[1:]),
                           *_tangents(torch, unpacked), _handle(model), _handle(spec))
    return _forward_ad.make_dual(value, tangent)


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
    # Avoid PyTorch's cuBLAS batched 3x3 matmul path on CUDA (which wastes tiles and copies
    # broadcast rotations) and avoid broadcast-matmul overhead on CPU.
    if rotation.is_cuda:
        return (rotation * vector[..., None, :]).sum(dim=-1)
    return (rotation[..., :, 0] * vector[..., 0:1]
            + rotation[..., :, 1] * vector[..., 1:2]
            + rotation[..., :, 2] * vector[..., 2:3])


def _mat3_mul(a, b):
    if a.is_cuda:
        return (a[..., :, :, None] * b[..., None, :, :]).sum(dim=-2)
    return a @ b


def _cross(torch, a, b):
    a, b = torch.broadcast_tensors(a, b)
    return torch.cross(a, b, dim=-1)


def _express_motion(torch, reference, rotation, translation, local):
    """The local motion expressed in `reference`."""
    angular = _rotate(rotation, local[..., :3])
    linear = _rotate(rotation, local[..., 3:])
    if reference == ReferenceFrame.WORLD:
        linear = linear + _cross(torch, translation, angular)
    return torch.cat([angular, linear], dim=-1)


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


def _twist_cotangent(torch, rotation, rotation_bar, translation_bar):
    """The body twist's cotangent of a placement's cotangents (either may be None): a
    perturbation (theta, u) of the twist moves R by R [theta]x and p by R u."""
    parts = []
    if rotation_bar is not None:
        if rotation.is_cuda:
            # vee(R^T B - B^T R) = sum_k (B_k x R_k), avoiding transposed 3x3 cuBLAS bmm.
            rb, r = torch.broadcast_tensors(rotation_bar, rotation)
            parts.append(torch.linalg.cross(rb, r, dim=-1).sum(dim=-2))
        else:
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
    if "se3" in outputs:
        value = torch.cat([_rotation_to_quaternion(torch, rotation), translation], dim=-1)
        ctx.mark_non_differentiable(value)
        results += [value, torch.zeros_like(value[..., :6])]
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
        results += [_mat3_mul(ctx.rotation, skew), _rotate(ctx.rotation, linear)]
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


def _frame_kept(ctx, outputs, reference, pose, velocity, acceleration):
    """What the derivatives of a frame call need besides its inputs, to save with them: the
    frames' placements for an SE(3) or placement output or a reference other than LOCAL, and in
    such a reference the native (expressed) motions, whose local ones _local_motions recovers."""
    ctx.reference = reference
    ctx.keeps_pose = "se3" in outputs or "placement" in outputs or reference != ReferenceFrame.LOCAL
    kept = [pose] if ctx.keeps_pose else []
    if reference != ReferenceFrame.LOCAL:
        kept += [motion for motion in (velocity, acceleration) if motion is not None]
    return kept


def _restore_frame_kept(ctx, kept):
    """The views of a frame call's saved placements and motions (see _frame_kept) its derivatives
    read."""
    if not ctx.keeps_pose:
        return
    batch, count = ctx.frame_batch, len(ctx.frames)
    kept = list(kept)
    entries = kept.pop(0).reshape(batch, count, 12)
    ctx.rotation = ctx.reference_rotation = entries[..., :9].reshape(batch, count, 3, 3)
    ctx.reference_translation = entries[..., 9:]
    if ctx.reference != ReferenceFrame.LOCAL:
        ctx.expressed = [kept.pop(0).reshape(batch, count, 6) if present else None
                         for present in (ctx.has_v, ctx.has_a)]


def _local_motions(torch, ctx):
    """The local velocity and acceleration (or None) of a call in a reference."""
    return [None if motion is None else _local_motion(
        torch, ctx.reference, ctx.reference_rotation, ctx.reference_translation, motion)
        for motion in ctx.expressed]


def _as_array(tensor):
    return None if tensor is None else _host_array(tensor)


def _per_frame(tensor, frames):
    """A (batch, len(frames) * k) cotangent as the (batch, frames, k) array the native reads."""
    return None if tensor is None else _host_array(tensor).reshape(tensor.shape[0], len(frames), -1)


def _width(tensor, columns):
    """`columns` if `tensor` is given, else 0: the width of an optional native output."""
    return 0 if tensor is None else columns


def _optional(result, like):
    """An optional native output: `result`, or a (batch, 0) tensor in its place."""
    return like.new_empty(like.shape[0], 0) if result is None else result


@_native("frame_kinematics(Tensor q, Tensor? v, Tensor? a, int[] frames, int reference, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, a, frames, reference, model, spec: (
             q.new_empty(q.shape[0], 12 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames)))))
def _frame_kinematics(q, v, a, frames, reference, model, spec):
    """The frames' (batch, frames * 12) poses (rotation row-major, then translation) and, with v
    and a, their (batch, frames * 6) velocities and accelerations in `reference`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, **{key: value for key, value in (("v", v), ("a", a))
                                           if value is not None})
        pose, velocity, acceleration = _cuda.frame_kinematics_cuda(
            batch, frames, velocity=v is not None, acceleration=a is not None,
            reference=reference, stream=stream)
    else:
        pose, velocity, acceleration = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in _batch.frame_kinematics(
                batch, _host_array(q), frames, v=_as_array(v), a=_as_array(a),
                reference=reference))
    return pose, _optional(velocity, q), _optional(acceleration, q)


@_native("frame_kinematics_vjp(Tensor q, Tensor? v, Tensor? a, Tensor? pose_bar, "
         "Tensor? velocity_bar, Tensor? acceleration_bar, int[] frames, int reference, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, a, *rest: (
             q.new_empty(q.shape[0], _OBJECTS[rest[-2]].nv),
             q.new_empty(q.shape[0], _width(v, _OBJECTS[rest[-2]].nv)),
             q.new_empty(q.shape[0], _width(a, _OBJECTS[rest[-2]].nv))))
def _frame_kinematics_vjp(q, v, a, pose_bar, velocity_bar, acceleration_bar, frames, reference,
                          model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, **{key: value for key, value in (("v", v), ("a", a))
                                           if value is not None})
        q_bar, v_bar, a_bar = _cuda.frame_kinematics_vjp_cuda(
            batch, frames, pose_bar=pose_bar, velocity_bar=velocity_bar,
            acceleration_bar=acceleration_bar, reference=reference, stream=stream)
    else:
        q_bar, v_bar, a_bar = (
            None if array is None else _from_host(array, q)
            for array in _batch.frame_kinematics_vjp(
                batch, _host_array(q), frames, pose_bar=_per_frame(pose_bar, frames),
                velocity_bar=_per_frame(velocity_bar, frames),
                acceleration_bar=_per_frame(acceleration_bar, frames),
                v=_as_array(v), a=_as_array(a), reference=reference))
    return (q_bar, _optional(v_bar if v is not None else None, q),
            _optional(a_bar if a is not None else None, q))


@_native("frame_kinematics_jvp(Tensor q, Tensor dq, Tensor? v, Tensor? dv, Tensor? a, Tensor? da, "
         "int[] frames, int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, dq, v, dv, a, da, frames, model, spec: (
             q.new_empty(q.shape[0], 6 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames)))))
def _frame_kinematics_jvp(q, dq, v, dv, a, da, frames, model, spec):
    """The tangents of the frames' poses (body twists), velocities and accelerations (LOCAL)."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        tangents = {"dq": dq}
        if v is not None:
            tangents["dv"] = dq.new_zeros(dq.shape) if dv is None else dv
        if a is not None:
            tangents["da"] = dq.new_zeros(dq.shape) if da is None else da
        _upload_state(batch, stream, q, tangents=tangents,
                      **{key: value for key, value in (("v", v), ("a", a)) if value is not None})
        pose, velocity, acceleration = _cuda.frame_kinematics_jvp_cuda(
            batch, frames, velocity=v is not None, acceleration=a is not None, stream=stream)
    else:
        dv_in = dq.new_zeros(dq.shape) if (v is not None and dv is None) else dv
        da_in = dq.new_zeros(dq.shape) if (a is not None and da is None) else da
        pose, velocity, acceleration = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in _batch.frame_kinematics_jvp(
                batch, _host_array(q), frames, _host_array(dq), v=_as_array(v), dv=_as_array(dv_in),
                a=_as_array(a), da=_as_array(da_in)))
    return pose, _optional(velocity, q), _optional(acceleration, q)


@_native("frame_kinematics_fused_jvp(Tensor q, Tensor dq, Tensor? v, Tensor? dv, Tensor? a, "
         "Tensor? da, int[] frames, int reference, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, dq, v, dv, a, da, frames, reference, model, spec: (
             q.new_empty(q.shape[0], 12 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames))),
             q.new_empty(q.shape[0], 6 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames)))))
def _frame_kinematics_fused_jvp(q, dq, v, dv, a, da, frames, reference, model, spec):
    """Primal poses/velocities/accelerations and their tangents in `reference`, in one pass."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        tangents = {"dq": dq}
        if v is not None:
            tangents["dv"] = dq.new_zeros(dq.shape) if dv is None else dv
        if a is not None:
            tangents["da"] = dq.new_zeros(dq.shape) if da is None else da
        _upload_state(batch, stream, q, tangents=tangents,
                      **{key: value for key, value in (("v", v), ("a", a)) if value is not None})
        (pose, velocity, acceleration), (pose_t, velocity_t, acceleration_t) = (
            _cuda.frame_kinematics_jvp_cuda(
                batch, frames, velocity=v is not None, acceleration=a is not None, primals=True,
                reference=reference, stream=stream))
    else:
        dv_in = dq.new_zeros(dq.shape) if (v is not None and dv is None) else dv
        da_in = dq.new_zeros(dq.shape) if (a is not None and da is None) else da
        primals, tangents = _batch.frame_kinematics_jvp(
            batch, _host_array(q), frames, _host_array(dq), v=_as_array(v), dv=_as_array(dv_in),
            a=_as_array(a), da=_as_array(da_in), reference=reference, primals=True)
        pose, velocity, acceleration = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in primals)
        pose_t, velocity_t, acceleration_t = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in tangents)
    return (pose, _optional(velocity, q), _optional(acceleration, q),
            pose_t, _optional(velocity_t, q), _optional(acceleration_t, q))


@_native("frame_jacobian(Tensor q, int frame, int reference, int model, int spec) -> Tensor",
         _model_shaped(3, _rows("nv", 6)))
def _frame_jacobian(q, frame, reference, model, spec):
    """A frame's Jacobian in `reference` as (batch, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        jacobian = _cuda.frame_jacobian_cuda(batch, frame, reference=reference, stream=stream)
    else:
        jacobian = _from_host(_batch.frame_jacobian(batch, _host_array(q), frame, reference), q)
    return jacobian.reshape(q.shape[0], -1, 6)


@_native("frame_jacobian_jvp(Tensor q, Tensor dq, int frame, bool jacobian, int reference, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, dq, frame, jacobian, reference, model, spec: (
             q.new_empty(q.shape[0], _OBJECTS[model].nv if jacobian else 0, 6),
             q.new_empty(q.shape[0], _OBJECTS[model].nv, 6)))
def _frame_jacobian_jvp(q, dq, frame, jacobian, reference, model, spec):
    """(J, dJ) of a frame in `reference` along dq, (batch, nv, 6) each; J empty without
    `jacobian`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.frame_jacobian_jvp_cuda(
            batch, frame, reference=reference, stream=stream)
    else:
        values, tangent = _batch.frame_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), frame, reference=reference)
        values = _from_host(values, q)
        tangent = _from_host(tangent, q)
    shape = (q.shape[0], -1, 6)
    values = values.reshape(shape) if jacobian else q.new_empty(q.shape[0], 0, 6)
    return values, tangent.reshape(shape)


@_native("frame_jacobian_vjp(Tensor q, Tensor bar, int frame, int reference, int model, int spec) "
         "-> Tensor",
         _model_shaped(4, _rows("nv")))
def _frame_jacobian_vjp(q, bar, frame, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.frame_jacobian_vjp_cuda(
            batch, frame, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.frame_jacobian_vjp(
        batch, _host_array(q), frame, _columns_bar(_host_array(bar), 6), reference=reference), q)


@_native("frames_jacobian(Tensor q, int[] frames, int reference, int model, int spec) -> Tensor",
         lambda q, frames, reference, model, spec: q.new_empty(
             q.shape[0], len(frames), _OBJECTS[model].nv, 6))
def _frames_jacobian(q, frames, reference, model, spec):
    """Several frames' Jacobians in `reference` as (batch, frames, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        jacobian = _cuda.frame_jacobian_cuda(batch, frames, reference=reference, stream=stream)
    else:
        jacobian = _from_host(_batch.frame_jacobian(batch, _host_array(q), frames, reference), q)
    return jacobian.reshape(q.shape[0], len(frames), nv, 6)


@_native("frames_jacobian_jvp(Tensor q, Tensor dq, int[] frames, bool jacobian, int reference, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, dq, frames, jacobian, reference, model, spec: (
             q.new_empty(q.shape[0], len(frames) if jacobian else 0, _OBJECTS[model].nv, 6),
             q.new_empty(q.shape[0], len(frames), _OBJECTS[model].nv, 6)))
def _frames_jacobian_jvp(q, dq, frames, jacobian, reference, model, spec):
    """(J, dJ) of several frames in `reference` along dq, (batch, frames, nv, 6) each; J empty
    without `jacobian`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.frame_jacobian_jvp_cuda(
            batch, frames, reference=reference, stream=stream)
    else:
        values, tangent = _batch.frame_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), frames, reference=reference)
        values = _from_host(values, q)
        tangent = _from_host(tangent, q)
    shape = (q.shape[0], len(frames), nv, 6)
    values = values.reshape(shape) if jacobian else q.new_empty(q.shape[0], 0, nv, 6)
    return values, tangent.reshape(shape)


@_native("frames_jacobian_vjp(Tensor q, Tensor bar, int[] frames, int reference, int model, "
         "int spec) -> Tensor",
         _model_shaped(4, _rows("nv")))
def _frames_jacobian_vjp(q, bar, frames, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.frame_jacobian_vjp_cuda(
            batch, frames, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.frame_jacobian_vjp(
        batch, _host_array(q), frames,
        _frames_columns_bar(_host_array(bar), len(frames), 6, _OBJECTS[model].nv),
        reference=reference), q)


@_native("body_jacobian(Tensor q, int body, int reference, int model, int spec) -> Tensor",
         _model_shaped(3, _rows("nv", 6)))
def _body_jacobian(q, body, reference, model, spec):
    """A body's Jacobian in `reference` as (batch, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        result = _cuda.body_jacobian_cuda(batch, body, reference=reference, stream=stream)
    else:
        result = _from_host(_batch.body_jacobian(batch, _host_array(q), body, reference), q)
    return result.reshape(q.shape[0], -1, 6)


@_native("body_jacobian_jvp(Tensor q, Tensor dq, int body, int reference, int model, int spec) "
         "-> (Tensor, Tensor)",
         _model_shaped(4, _rows("nv", 6), _rows("nv", 6)))
def _body_jacobian_jvp(q, dq, body, reference, model, spec):
    """(J, dJ) of a body in `reference` along dq, (batch, nv, 6) each."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.body_jacobian_jvp_cuda(
            batch, body, reference=reference, stream=stream)
    else:
        values, tangent = _batch.body_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), body, reference=reference)
        values, tangent = _from_host(values, q), _from_host(tangent, q)
    shape = (q.shape[0], -1, 6)
    return values.reshape(shape), tangent.reshape(shape)


@_native("body_jacobian_vjp(Tensor q, Tensor bar, int body, int reference, int model, int spec) "
         "-> Tensor",
         _model_shaped(4, _rows("nv")))
def _body_jacobian_vjp(q, bar, body, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.body_jacobian_vjp_cuda(
            batch, body, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.body_jacobian_vjp(
        batch, _host_array(q), body, _columns_bar(_host_array(bar), 6), reference=reference), q)


@_native("bodies_jacobian(Tensor q, int[] bodies, int reference, int model, int spec) -> Tensor",
         lambda q, bodies, reference, model, spec: q.new_empty(
             q.shape[0], len(bodies), _OBJECTS[model].nv, 6))
def _bodies_jacobian(q, bodies, reference, model, spec):
    """Several bodies' Jacobians in `reference` as (batch, bodies, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        jacobian = _cuda.body_jacobian_cuda(batch, bodies, reference=reference, stream=stream)
    else:
        jacobian = _from_host(_batch.body_jacobian(batch, _host_array(q), bodies, reference), q)
    return jacobian.reshape(q.shape[0], len(bodies), nv, 6)


@_native("bodies_jacobian_jvp(Tensor q, Tensor dq, int[] bodies, bool jacobian, int reference, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, dq, bodies, jacobian, reference, model, spec: (
             q.new_empty(q.shape[0], len(bodies) if jacobian else 0, _OBJECTS[model].nv, 6),
             q.new_empty(q.shape[0], len(bodies), _OBJECTS[model].nv, 6)))
def _bodies_jacobian_jvp(q, dq, bodies, jacobian, reference, model, spec):
    """(J, dJ) of several bodies in `reference` along dq, (batch, bodies, nv, 6) each; J empty
    without `jacobian`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.body_jacobian_jvp_cuda(
            batch, bodies, reference=reference, stream=stream)
    else:
        values, tangent = _batch.body_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), bodies, reference=reference)
        values = _from_host(values, q)
        tangent = _from_host(tangent, q)
    shape = (q.shape[0], len(bodies), nv, 6)
    values = values.reshape(shape) if jacobian else q.new_empty(q.shape[0], 0, nv, 6)
    return values, tangent.reshape(shape)


@_native("bodies_jacobian_vjp(Tensor q, Tensor bar, int[] bodies, int reference, int model, "
         "int spec) -> Tensor",
         _model_shaped(4, _rows("nv")))
def _bodies_jacobian_vjp(q, bar, bodies, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.body_jacobian_vjp_cuda(
            batch, bodies, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.body_jacobian_vjp(
        batch, _host_array(q), bodies,
        _frames_columns_bar(_host_array(bar), len(bodies), 6, _OBJECTS[model].nv),
        reference=reference), q)


@_tracks_parameters
class _FrameKinematicsImpl:
    """The frames' poses, velocities and accelerations, with analytical derivatives. `outputs` picks
    what is returned, in this order: "se3" (value, carrier), "placement" (R, t), "velocity",
    "acceleration"."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, spec, frames, outputs, reference):
        batch = q_value.shape[0]
        _bind(ctx, model, spec)
        ctx.nv = _model_layout(model).nv
        ctx.frames, ctx.outputs, ctx.frame_batch = frames, outputs, batch
        ctx.has_v, ctx.has_a = v is not None, a is not None
        ctx.set_materialize_grads(False)
        pose, velocity, acceleration = _call("frame_kinematics", q_value, v, a, frames,
                                             _handle(reference), *ctx.native)
        velocity = velocity if ctx.has_v else None
        acceleration = acceleration if ctx.has_a else None
        saved = [x for x in (q_value, v, a) if x is not None]
        saved += _frame_kept(ctx, outputs, reference, pose, velocity, acceleration)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        return _frame_outputs(_require_torch(), ctx, outputs, batch, len(frames), pose, velocity,
                              acceleration)

    @staticmethod
    def _saved(ctx, saved):
        saved = list(saved)
        q_value = saved.pop(0)
        v = saved.pop(0) if ctx.has_v else None
        a = saved.pop(0) if ctx.has_a else None
        _restore_frame_kept(ctx, saved)
        return q_value, v, a

    @staticmethod
    def backward(ctx, *grads):
        torch = _require_torch()
        q_value, v, a = _FrameKinematicsImpl_saved(ctx, ctx.saved_tensors)
        pose_bar, velocity_bar, acceleration_bar = _frame_cotangents(torch, ctx, ctx.outputs, grads)
        q_bar, v_bar, a_bar = _call("frame_kinematics_vjp", q_value, v, a, pose_bar, velocity_bar,
                                    acceleration_bar, ctx.frames, _handle(ctx.reference),
                                    *ctx.native)
        return (None, q_bar, v_bar if ctx.has_v else None, a_bar if ctx.has_a else None,
                None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        q_value, v, a = _FrameKinematicsImpl_saved(ctx, ctx.saved_tensors)
        dq = q_value.new_zeros(ctx.frame_batch, ctx.nv) if dq is None else dq
        dv = None if v is None else (torch.zeros_like(v) if dv is None else dv)
        da = None if a is None else (torch.zeros_like(a) if da is None else da)
        pose_t, velocity_t, acceleration_t = _call("frame_kinematics_jvp", q_value, dq, v, dv, a,
                                                   da, ctx.frames, *ctx.native)
        return _frame_tangents(torch, ctx, ctx.outputs, pose_t, velocity_t, acceleration_t)


_FrameKinematicsImpl_saved = _FrameKinematicsImpl._saved


def _q_and_spec(model, q, threads, threads_per_block, workspace):
    """(q_value, q_carrier, spec) of a call: `spec` is the CPU's `threads` or CUDA's
    `threads_per_block`, or the caller's own `workspace`."""
    q_value, q_carrier = _resolve_q(model, q)
    if workspace is not None:
        return q_value, q_carrier, workspace
    return q_value, q_carrier, threads_per_block if q_value.is_cuda else threads


def _frame_fused_outputs(torch, outputs, batch, count, pose, velocity, acceleration,
                         pose_tangent, velocity_tangent, acceleration_tangent):
    """Dual outputs of a fused forward-mode frame call, from the native flat arrays."""
    results = []
    if "se3" in outputs or "placement" in outputs:
        entries = pose.reshape(batch, count, 12)
        rotation, translation = entries[..., :9].reshape(batch, count, 3, 3), entries[..., 9:]
        twist = pose_tangent.reshape(batch, count, 6)
    if "se3" in outputs:
        value = torch.cat([_rotation_to_quaternion(torch, rotation), translation], dim=-1)
        results += [value, _forward_ad.make_dual(torch.zeros_like(twist), twist)]
    if "placement" in outputs:
        angular, linear = twist[..., :3], twist[..., 3:]
        x, y, z = angular[..., 0], angular[..., 1], angular[..., 2]
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(
            batch, count, 3, 3)
        results += [_forward_ad.make_dual(rotation.contiguous(), _mat3_mul(rotation, skew)),
                    _forward_ad.make_dual(translation.contiguous(), _rotate(rotation, linear))]
    if "velocity" in outputs:
        results.append(_forward_ad.make_dual(
            velocity.reshape(batch, count, 6), velocity_tangent.reshape(batch, count, 6)))
    if "acceleration" in outputs:
        results.append(_forward_ad.make_dual(
            acceleration.reshape(batch, count, 6), acceleration_tangent.reshape(batch, count, 6)))
    return tuple(results)


def _frame_call(model, q, v, a, frames, outputs, threads, threads_per_block, workspace,
                reference=ReferenceFrame.LOCAL, tangent_group: "int | None" = None):
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    layout = _model_layout(model)
    single = isinstance(frames, (int, np.integer))
    frame_list = [int(frames)] if single else [int(frame) for frame in frames]
    if any(frame < 0 or frame >= layout.num_frames for frame in frame_list):
        raise IndexError(f"frame index out of range for a model with {layout.num_frames} frames")
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    for tensor, name in ((v, "v"), (a, "a")):
        if tensor is not None:
            _check_state(torch, tensor, name, layout.nv, q_value)
    present = [tensor for tensor in (v, a) if tensor is not None]
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, present, "frame_kinematics")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = dv = a_primal = da = None
        index = 0
        if v is not None:
            v_primal = _lead_primal(unpacked[1 + index].primal, tangent_group)
            dv = _group_tangent(torch, unpacked[1 + index])
            index += 1
        if a is not None:
            a_primal = _lead_primal(unpacked[1 + index].primal, tangent_group)
            da = _group_tangent(torch, unpacked[1 + index])
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            res = _frame_call(model, q_lead, v_primal, a_primal, frames, outputs, threads,
                              threads_per_block, workspace, reference, tangent_group=1)
            return tuple(t.repeat_interleave(tangent_group, dim=0) for t in res)
        dq = _group_tangent(torch, unpacked[0])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            values, tangents = _batch.frame_kinematics_jvp(
                batch, _host_array(q_primal), frame_list, _host_array(dq),
                v=None if v_primal is None else _host_array(v_primal),
                dv=None if dv is None else _host_array(dv),
                a=None if a_primal is None else _host_array(a_primal),
                da=None if da is None else _host_array(da),
                reference=reference, primals=True, tangent_group=tangent_group)
            pose = _from_host(values[0], q_primal)
            velocity = None if values[1] is None else _from_host(values[1], q_primal)
            acceleration = None if values[2] is None else _from_host(values[2], q_primal)
            pose_t = _from_host(tangents[0], q_primal)
            velocity_t = None if tangents[1] is None else _from_host(tangents[1], q_primal)
            acceleration_t = None if tangents[2] is None else _from_host(tangents[2], q_primal)
        else:
            stream = _stream(q_primal)
            state = {}
            if v_primal is not None:
                state["v"] = v_primal
            if a_primal is not None:
                state["a"] = a_primal
            _upload_state(batch, stream, q_primal, **state)
            (pose, velocity, acceleration), (pose_t, velocity_t, acceleration_t) = (
                _cuda.frame_kinematics_jvp_group_cuda(
                    batch, frame_list, dq.contiguous(),
                    None if dv is None else dv.contiguous(),
                    None if da is None else da.contiguous(),
                    tangent_group, velocity=v is not None, acceleration=a is not None,
                    primals=True, reference=reference, stream=stream))
        pose = pose.repeat_interleave(tangent_group, dim=0)
        if velocity is not None:
            velocity = velocity.repeat_interleave(tangent_group, dim=0)
        if acceleration is not None:
            acceleration = acceleration.repeat_interleave(tangent_group, dim=0)
        result = _frame_fused_outputs(
            torch, outputs, q_primal.shape[0] * tangent_group, len(frame_list),
            pose, velocity, acceleration, pose_t, velocity_t, acceleration_t)
        if single:
            result = tuple(tensor.squeeze(1) for tensor in result)
        return result
    unpacked = _forward_only(torch, q_carrier, present)
    if unpacked:
        dq, *tangents = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal = dv = a_primal = da = None
        index = 0
        if v is not None:
            v_primal, dv = unpacked[1 + index].primal, tangents[index]
            index += 1
        if a is not None:
            a_primal, da = unpacked[1 + index].primal, tangents[index]
        pose, velocity, acceleration, pose_t, velocity_t, acceleration_t = _call(
            "frame_kinematics_fused_jvp", q_primal, dq, v_primal, dv, a_primal, da,
            frame_list, _handle(reference), _handle(model), _handle(spec))
        result = _frame_fused_outputs(torch, outputs, q_primal.shape[0], len(frame_list),
                                      pose, velocity, acceleration,
                                      pose_t, velocity_t, acceleration_t)
    else:
        result = _get_function(torch, _FrameKinematicsImpl).apply(
            q_value, q_carrier, v, a, model, spec, frame_list, outputs, reference)
    if single:
        result = tuple(tensor.squeeze(1) for tensor in result)
    return result


def frame_pose(model: Any, q: Any, frames: Any, *, threads: int = 0, threads_per_block: int = 0,
               workspace: Any = None, tangent_group: "int | None" = None) -> SE3:
    """World pose of one frame index, `(batch, ...)`, or of a list of them, `(batch, frames, ...)`,
    as a differentiable `SE3`. `q` is as for `aba`. Ask for several frames in one call: they share
    one pass over their ancestors. See `frame_placement` for plain tensors."""
    value, carrier = _frame_call(model, q, None, None, frames, ("se3",), threads, threads_per_block,
                                 workspace, tangent_group=tangent_group)
    return SE3(value, carrier)


def frame_placement(model: Any, q: Any, frames: Any, *, threads: int = 0,
                    threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """World rotation `(batch, [frames,] 3, 3)` and position `(batch, [frames,] 3)` of frames, as
    plain differentiable tensors. `frames` and `q`: see `frame_pose`."""
    return _frame_call(model, q, None, None, frames, ("placement",), threads, threads_per_block,
                       workspace, tangent_group=tangent_group)


def _frame_motion(model, q, v, a, frames, name, reference, threads, threads_per_block, workspace,
                  tangent_group: "int | None" = None):
    return _frame_call(model, q, v, a, frames, (name,), threads, threads_per_block, workspace,
                       reference, tangent_group=tangent_group)[0]


def frame_velocity(model: Any, q: Any, v: Any, frames: Any, *,
                   reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """Spatial velocity of frames, `(batch, [frames,] 6)`, angular first. `reference` is an
    `articulus.ReferenceFrame`: `LOCAL`, the frame's own axes; `LOCAL_WORLD_ALIGNED`, world axes at
    the frame's origin; `WORLD`, world axes at the world's origin."""
    return _frame_motion(model, q, v, None, frames, "velocity", reference, threads,
                         threads_per_block, workspace, tangent_group=tangent_group)


def frame_acceleration(model: Any, q: Any, v: Any, a: Any, frames: Any, *,
                       reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                       threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """Spatial acceleration of frames, `(batch, [frames,] 6)`, angular first and without gravity;
    `reference` as for `frame_velocity`. The linear part is the spatial one: the classical
    acceleration of the frame's origin adds `angular velocity x linear velocity`."""
    return _frame_motion(model, q, v, a, frames, "acceleration", reference, threads,
                         threads_per_block, workspace, tangent_group=tangent_group)


def frame_kinematics(model: Any, q: Any, v: Any, a: Any, frames: Any, *,
                     reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                     threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """`(SE3 pose, velocity, acceleration)` of frames in one pass over the tree, which costs less
    than asking for them separately; the motions in `reference`, as for `frame_velocity`."""
    value, carrier, velocity, acceleration = _frame_call(
        model, q, v, a, frames, ("se3", "velocity", "acceleration"), threads, threads_per_block,
        workspace, reference, tangent_group=tangent_group)
    return SE3(value, carrier), velocity, acceleration


@_tracks_parameters
class _FrameJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, frame, reference):
        _bind(ctx, model, spec)
        ctx.frame, ctx.reference = frame, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _call("frame_jacobian", q_value, frame, _handle(reference),
                     *ctx.native).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _call("frame_jacobian_vjp", q_value, grad.transpose(1, 2).reshape(grad.shape[0], -1),
                      ctx.frame, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        _, tangent = _call("frame_jacobian_jvp", q_value, dq, ctx.frame, False,
                           _handle(ctx.reference), *ctx.native)
        return tangent.transpose(1, 2)


@_tracks_parameters
class _FramesJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, frames, reference):
        _bind(ctx, model, spec)
        ctx.frames, ctx.reference = frames, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _call("frames_jacobian", q_value, frames, _handle(reference),
                     *ctx.native).transpose(2, 3)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _call("frames_jacobian_vjp", q_value,
                      grad.transpose(2, 3).reshape(grad.shape[0], -1),
                      ctx.frames, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        _, tangent = _call("frames_jacobian_jvp", q_value, dq, ctx.frames, False,
                           _handle(ctx.reference), *ctx.native)
        return tangent.transpose(2, 3)


def frame_jacobian(model: Any, q: Any, frames: Any, *,
                   reference: ReferenceFrame = ReferenceFrame.LOCAL,
                   threads: int = 0, threads_per_block: int = 0, workspace: Any = None,
                   tangent_group: "int | None" = None):
    """Jacobian of one frame index, `(batch, 6, nv)`, or of a list of them, `(batch, frames, 6, nv)`,
    angular first, itself differentiable in `q`, with closed-form JVPs and VJPs and no second-order
    tensor. Ask for several frames in one call: they share one pass over their ancestors.
    `reference` as for `frame_velocity`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    layout = _model_layout(model)
    num_frames, nv = layout.num_frames, layout.nv
    single = isinstance(frames, (int, np.integer))
    if single:
        frame = int(frames)
        if frame < 0 or frame >= num_frames:
            raise IndexError(f"frame index out of range for a model with {num_frames} frames")
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        if tangent_group > 1:
            unpacked, all_none = _tangent_group_unpack(
                torch, tangent_group, q_carrier, (), "frame_jacobian")
            q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
            if all_none:
                q_lead = _step_result(
                    model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
                J = frame_jacobian(model, q_lead, frame, reference=reference, threads=threads,
                                   threads_per_block=threads_per_block, workspace=workspace,
                                   tangent_group=1)
                return J.repeat_interleave(tangent_group, dim=0)
            dq = _group_tangent(torch, unpacked[0])
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            if not q_primal.is_cuda:
                J, dJ = _batch.frame_jacobian_jvp(
                    batch, _host_array(q_primal), _host_array(dq), frame, reference=reference,
                    tangent_group=tangent_group)
                J = _from_host(J, q_primal).transpose(-2, -1)
                dJ = _from_host(dJ, q_primal).transpose(-2, -1)
            else:
                stream = _stream(q_primal)
                _upload_state(batch, stream, q_primal)
                J, dJ = _cuda.frame_jacobian_jvp_group_cuda(
                    batch, frame, dq.contiguous(), tangent_group, reference=reference,
                    stream=stream)
                J = J.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
                dJ = dJ.reshape(dq.shape[0], nv, 6).transpose(1, 2)
            return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
        unpacked = _forward_only(torch, q_carrier, ())
        if unpacked:
            dq, = _tangents(torch, unpacked)
            q_primal = _forward_ad.unpack_dual(q_value).primal
            jacobian, tangent = _call("frame_jacobian_jvp", q_primal, dq, frame, True,
                                      _handle(reference), _handle(model), _handle(spec))
            return _forward_ad.make_dual(jacobian.transpose(1, 2), tangent.transpose(1, 2))
        return _get_function(torch, _FrameJacobianImpl).apply(
            q_value, q_carrier, model, spec, frame, reference)
    frame_list = [int(frame) for frame in frames]
    if any(frame < 0 or frame >= num_frames for frame in frame_list):
        raise IndexError(f"frame index out of range for a model with {num_frames} frames")
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (), "frame_jacobian")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            J = frame_jacobian(model, q_lead, frame_list, reference=reference, threads=threads,
                               threads_per_block=threads_per_block, workspace=workspace,
                               tangent_group=1)
            return J.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            J, dJ = _batch.frame_jacobian_jvp(
                batch, _host_array(q_primal), _host_array(dq), frame_list, reference=reference,
                tangent_group=tangent_group)
            J = _from_host(J, q_primal).transpose(-2, -1)
            dJ = _from_host(dJ, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal)
            J, dJ = _cuda.frames_jacobian_jvp_group_cuda(
                batch, frame_list, dq.contiguous(), tangent_group, reference=reference,
                stream=stream)
            F = len(frame_list)
            J = J.reshape(q_primal.shape[0], F, nv, 6).transpose(2, 3)
            dJ = dJ.reshape(dq.shape[0], F, nv, 6).transpose(2, 3)
        return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        jacobian, tangent = _call("frames_jacobian_jvp", q_primal, dq, frame_list, True,
                                  _handle(reference), _handle(model), _handle(spec))
        return _forward_ad.make_dual(jacobian.transpose(2, 3), tangent.transpose(2, 3))
    return _get_function(torch, _FramesJacobianImpl).apply(
        q_value, q_carrier, model, spec, frame_list, reference)


@_tracks_parameters
class _BodyJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, body, reference):
        _bind(ctx, model, spec)
        ctx.body, ctx.reference = body, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _call("body_jacobian", q_value, body, _handle(reference),
                     *ctx.native).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _call("body_jacobian_vjp", q_value, grad.transpose(1, 2).reshape(grad.shape[0], -1),
                      ctx.body, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        return _call("body_jacobian_jvp", q_value, dq, ctx.body, _handle(ctx.reference),
                     *ctx.native)[1].transpose(1, 2)


@_tracks_parameters
class _BodiesJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, bodies, reference):
        _bind(ctx, model, spec)
        ctx.bodies, ctx.reference = bodies, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _call("bodies_jacobian", q_value, bodies, _handle(reference),
                     *ctx.native).transpose(2, 3)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _call("bodies_jacobian_vjp", q_value,
                      grad.transpose(2, 3).reshape(grad.shape[0], -1),
                      ctx.bodies, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        _, tangent = _call("bodies_jacobian_jvp", q_value, dq, ctx.bodies, False,
                           _handle(ctx.reference), *ctx.native)
        return tangent.transpose(2, 3)


def body_jacobian(model: Any, q: Any, bodies: Any, *,
                  reference: ReferenceFrame = ReferenceFrame.LOCAL,
                  threads: int = 0, threads_per_block: int = 0, workspace: Any = None,
                  tangent_group: "int | None" = None):
    """Jacobian of one body index, `(batch, 6, nv)`, or of a list of them, `(batch, bodies, 6, nv)`,
    angular first, itself differentiable in `q`, with closed-form JVPs and VJPs and no second-order
    tensor. Ask for several bodies in one call: they share one pass over their ancestors.
    `reference` as for `frame_velocity`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    layout = _model_layout(model)
    num_bodies, nv = layout.num_bodies, layout.nv
    single = isinstance(bodies, (int, np.integer))
    if single:
        body = int(bodies)
        if body < 0 or body >= num_bodies:
            raise IndexError(f"body index out of range for a model with {num_bodies} bodies")
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        if tangent_group > 1:
            unpacked, all_none = _tangent_group_unpack(
                torch, tangent_group, q_carrier, (), "body_jacobian")
            q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
            if all_none:
                q_lead = _step_result(
                    model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
                J = body_jacobian(model, q_lead, body, reference=reference, threads=threads,
                                  threads_per_block=threads_per_block, workspace=workspace,
                                  tangent_group=1)
                return J.repeat_interleave(tangent_group, dim=0)
            dq = _group_tangent(torch, unpacked[0])
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            if not q_primal.is_cuda:
                J, dJ = _batch.body_jacobian_jvp(
                    batch, _host_array(q_primal), _host_array(dq), body, reference=reference,
                    tangent_group=tangent_group)
                J = _from_host(J, q_primal).transpose(-2, -1)
                dJ = _from_host(dJ, q_primal).transpose(-2, -1)
            else:
                stream = _stream(q_primal)
                _upload_state(batch, stream, q_primal)
                J, dJ = _cuda.body_jacobian_jvp_group_cuda(
                    batch, body, dq.contiguous(), tangent_group, reference=reference,
                    stream=stream)
                J = J.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
                dJ = dJ.reshape(dq.shape[0], nv, 6).transpose(1, 2)
            return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
        unpacked = _forward_only(torch, q_carrier, ())
        if unpacked:
            dq, = _tangents(torch, unpacked)
            q_primal = _forward_ad.unpack_dual(q_value).primal
            jacobian, tangent = _call("body_jacobian_jvp", q_primal, dq, body, _handle(reference),
                                      _handle(model), _handle(spec))
            return _forward_ad.make_dual(jacobian.transpose(1, 2), tangent.transpose(1, 2))
        return _get_function(torch, _BodyJacobianImpl).apply(
            q_value, q_carrier, model, spec, body, reference)
    body_list = [int(body) for body in bodies]
    if any(body < 0 or body >= num_bodies for body in body_list):
        raise IndexError(f"body index out of range for a model with {num_bodies} bodies")
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (), "body_jacobian")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            J = body_jacobian(model, q_lead, body_list, reference=reference, threads=threads,
                              threads_per_block=threads_per_block, workspace=workspace,
                              tangent_group=1)
            return J.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            J, dJ = _batch.body_jacobian_jvp(
                batch, _host_array(q_primal), _host_array(dq), body_list, reference=reference,
                tangent_group=tangent_group)
            J = _from_host(J, q_primal).transpose(-2, -1)
            dJ = _from_host(dJ, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal)
            J, dJ = _cuda.bodies_jacobian_jvp_group_cuda(
                batch, body_list, dq.contiguous(), tangent_group, reference=reference,
                stream=stream)
            nb = len(body_list)
            J = J.reshape(q_primal.shape[0], nb, nv, 6).transpose(2, 3)
            dJ = dJ.reshape(dq.shape[0], nb, nv, 6).transpose(2, 3)
        return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        jacobian, tangent = _call("bodies_jacobian_jvp", q_primal, dq, body_list, True,
                                  _handle(reference), _handle(model), _handle(spec))
        return _forward_ad.make_dual(jacobian.transpose(2, 3), tangent.transpose(2, 3))
    return _get_function(torch, _BodiesJacobianImpl).apply(
        q_value, q_carrier, model, spec, body_list, reference)


@_tracks_parameters
class _CenterOfMassImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec):
        _bind(ctx, model, spec)
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _call("center_of_mass", q_value, *ctx.native)

    @staticmethod
    def backward(ctx, grad_com):
        q_value, = ctx.saved_tensors
        return None, _call("center_of_mass_vjp", q_value, grad_com, *ctx.native), None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _spec):
        if dq is None:
            return None
        # J_com dq is the center-of-mass velocity at v = dq.
        q_value, = ctx.saved_tensors
        return _call("center_of_mass_jvp", q_value, dq, *ctx.native)[1]


def _center_motion_impl(inputs):
    """(com, velocity[, acceleration]) of q, v[, a]: the velocity and the classical acceleration
    are the linear momentum and its rate over the mass, so their derivatives are the momentum's."""
    names = tuple(key for key, _ in inputs)

    def zeros_like(vector):
        torch = _require_torch()
        return torch.cat([torch.zeros_like(vector), vector], dim=1)

    def primal(run, **values):
        com = run.native("center_of_mass")
        _, inertia, momentum = run.native("centroidal_map_state", values["v"])
        mass = inertia[:, 3, 3:4]
        run.ctx.mass = mass.detach()
        result = [com, momentum[:, 3:] / mass]
        if "a" in names:
            _, rate = run("centroidal_momentum_time_variation", v=values["v"], a=values["a"])
            result.append(rate[:, 3:] / mass)
        return tuple(result)

    def cotangent(run, grads, **values):
        com_bar, velocity_bar = grads[0], grads[1]
        if "a" not in names:
            q_bar, v_bar = run.native("center_of_mass_velocity_vjp", values["v"],
                                      com_bar, velocity_bar)
            return [q_bar, v_bar]
        q_bar, v_bar, a_bar = run.native("center_of_mass_acceleration_vjp", values["v"],
                                         values["a"], com_bar, velocity_bar, grads[2])
        return [q_bar, v_bar, a_bar]

    def tangent(run, dq, tangents, **values):
        ctx = run.ctx
        dcom = run.native("center_of_mass_jvp", dq)[1]
        _, momentum = run("centroidal_momentum_jvp", v=values["v"], dq=dq, dv=tangents["v"])
        result = [dcom, momentum[:, 3:] / ctx.mass]
        if "a" in names:
            _, rate = run("centroidal_momentum_time_variation_jvp", v=values["v"], a=values["a"],
                          dq=dq, dv=tangents["v"], da=tangents["a"])
            result.append(rate[:, 3:] / ctx.mass)
        return tuple(result)

    def fused(run, dq, tangents, **values):
        com, dcom = run.native("center_of_mass_jvp", dq)
        _, inertia, momentum, _, _, dmomentum = run.native(
            "centroidal_map_state_jvp", values["v"], dq, tangents["v"])
        mass = inertia[:, 3, 3:4]
        primals = [com, momentum[:, 3:] / mass]
        diffs = [dcom, dmomentum[:, 3:] / mass]
        if "a" in names:
            rate, drate = run("centroidal_momentum_time_variation_jvp", v=values["v"],
                              a=values["a"], dq=dq, dv=tangents["v"], da=tangents["a"])
            primals.append(rate[:, 3:] / mass)
            diffs.append(drate[:, 3:] / mass)
        return tuple(primals), tuple(diffs)

    return _product_impl("center_of_mass_" + "_".join(names), inputs, primal, cotangent, tangent,
                         fused)


def center_of_mass(model: Any, q: Any, v: Any = None, a: Any = None, *, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """World center of mass, `(batch, 3)`, differentiable in `q` through the analytical
    `J_com(q)^T c`, using each robot's own masses with a `workspace` that has them. With `v`,
    `(com, velocity)`, and with `a` as well `(com, velocity, classical acceleration)`, each
    `(batch, 3)` and one node, differentiable in every input through the centroidal momentum's
    closed forms."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    if a is not None and v is None:
        raise ValueError("center_of_mass needs v when a is given")
    if tangent_group > 1:
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        present = []
        if v is not None:
            _check_state(torch, v, "v", nv, q_value)
            present.append(v)
        if a is not None:
            _check_state(torch, a, "a", nv, q_value)
            present.append(a)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, present, "center_of_mass")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        B = q_primal.shape[0]
        m_h, s_h = _handle(model), _handle(spec)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            v_lead = None if v is None else _lead_primal(unpacked[1].primal, tangent_group)
            a_lead = None if a is None else _lead_primal(unpacked[2].primal, tangent_group)
            out = center_of_mass(model, q_lead, v_lead, a_lead, threads=threads,
                                 threads_per_block=threads_per_block, workspace=workspace,
                                 tangent_group=1)
            if isinstance(out, tuple):
                return tuple(t.repeat_interleave(tangent_group, dim=0) for t in out)
            return out.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        v_primal = None if v is None else _lead_primal(unpacked[1].primal, tangent_group)
        a_primal = None if a is None else _lead_primal(unpacked[2].primal, tangent_group)
        dv = None if v is None else _group_tangent(torch, unpacked[1])
        da = None if a is None else _group_tangent(torch, unpacked[2])
        batch = _call_workspace(m_h, s_h, q_primal)
        if not q_primal.is_cuda:
            out = _batch.center_of_mass_jvp(
                batch, _host_array(q_primal), _host_array(dq),
                v=None if v_primal is None else _host_array(v_primal),
                a=None if a_primal is None else _host_array(a_primal),
                dv=None if dv is None else _host_array(dv),
                da=None if da is None else _host_array(da),
                tangent_group=tangent_group)
            if v is None:
                com, dcom = out
                return _forward_ad.make_dual(
                    _from_host(com, q_primal).repeat_interleave(tangent_group, dim=0),
                    _from_host(dcom, q_primal))
            primals, tangents = out
            return tuple(
                _forward_ad.make_dual(
                    _from_host(p, q_primal).repeat_interleave(tangent_group, dim=0),
                    _from_host(t, q_primal))
                for p, t in zip(primals, tangents))
        stream = _stream(q_primal)
        state = {}
        if v_primal is not None:
            state["v"] = v_primal
        if a_primal is not None:
            state["a"] = a_primal
        _upload_state(batch, stream, q_primal, **state)
        level = 2 if a is not None else (1 if v is not None else 0)
        out = _cuda.center_of_mass_jvp_group_cuda(
            batch, dq.contiguous(),
            None if dv is None else dv.contiguous(),
            None if da is None else da.contiguous(),
            tangent_group, level=level, stream=stream)
        if level == 0:
            com, dcom = out
            return _forward_ad.make_dual(com.repeat_interleave(tangent_group, dim=0), dcom)
        primals, tangents = out
        return tuple(
            _forward_ad.make_dual(p.repeat_interleave(tangent_group, dim=0), t)
            for p, t in zip(primals, tangents))
    if v is not None:
        nv = _model_layout(model).nv
        inputs = [(v, "v", nv)] + ([(a, "a", nv)] if a is not None else [])
        impl = _CenterOfMassAccelerationImpl if a is not None else _CenterOfMassVelocityImpl
        return _apply_product(impl, model, q, inputs, threads, threads_per_block, workspace)
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        com, dcom = _call("center_of_mass_jvp", _forward_ad.unpack_dual(q_value).primal, dq,
                          _handle(model), _handle(spec))
        return _forward_ad.make_dual(com, dcom)
    return _get_function(torch, _CenterOfMassImpl).apply(q_value, q_carrier, model, spec)


@_tracks_parameters
class _CenterOfMassJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec):
        _bind(ctx, model, spec)
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _call("center_of_mass_jacobian", q_value, *ctx.native).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _call("center_of_mass_jacobian_vjp", q_value,
                      grad.transpose(1, 2).reshape(grad.shape[0], -1), *ctx.native)
        return None, q_bar, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _spec):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        return _call("center_of_mass_jacobian_jvp", q_value, dq, *ctx.native)[1].transpose(1, 2)


def center_of_mass_jacobian(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                            workspace: Any = None, tangent_group: "int | None" = None):
    """The world center-of-mass Jacobian, `(batch, 3, nv)`, itself differentiable in `q`, with
    closed-form JVPs and VJPs and no second-order tensor, using each robot's own masses with a
    `workspace` that has them."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (), "center_of_mass_jacobian")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            J = center_of_mass_jacobian(model, q_lead, threads=threads,
                                        threads_per_block=threads_per_block, workspace=workspace,
                                        tangent_group=1)
            return J.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        nv = _model_layout(model).nv
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            J, dJ = _batch.center_of_mass_jacobian_jvp(
                batch, _host_array(q_primal), _host_array(dq), tangent_group=tangent_group)
            J = _from_host(J, q_primal).transpose(-2, -1)
            dJ = _from_host(dJ, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal)
            J, dJ = _cuda.center_of_mass_jacobian_jvp_group_cuda(
                batch, dq.contiguous(), tangent_group, stream=stream)
            J = J.reshape(q_primal.shape[0], nv, 3).transpose(1, 2)
            dJ = dJ.reshape(dq.shape[0], nv, 3).transpose(1, 2)
        return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        jacobian, tangent = _call("center_of_mass_jacobian_jvp",
                                  _forward_ad.unpack_dual(q_value).primal, dq,
                                  _handle(model), _handle(spec))
        return _forward_ad.make_dual(jacobian.transpose(1, 2), tangent.transpose(1, 2))
    return _get_function(torch, _CenterOfMassJacobianImpl).apply(q_value, q_carrier, model, spec)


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
    """A `(batch, ...)` tensor or array as the host array the uploads read."""
    dtype = np.float32 if type(workspace).__name__.endswith("32") else np.float64
    if isinstance(array, np.ndarray) and not array.flags.writeable:
        array = array.copy()
    return np.ascontiguousarray(torch.as_tensor(array).detach().cpu().numpy(), dtype=dtype)


def _upload_robots(robots: Any) -> "list[int] | None":
    if getattr(robots, "is_cuda", False):
        raise ValueError("robots is a CUDA tensor but the values are host values: put both on one "
                         "device")
    return None if robots is None else np.asarray(robots).ravel().tolist()


def _upload(workspace: Any, name: str, arrays: tuple, robots: Any) -> None:
    """A per-robot parameter upload, `(batch, ...)` arrays first. A CUDA workspace given CUDA
    tensors takes them on the device, enqueued on the current stream (no host round trip, no
    synchronization, the values unchecked); given host values (NumPy, CPU tensors) it uploads them,
    checked, as `arti.cuda`'s host uploads do. A CPU workspace takes host values only."""
    torch = _require_torch()
    on_cuda = [isinstance(array, torch.Tensor) and array.is_cuda for array in arrays]
    cuda_workspace = _cuda is not None and isinstance(workspace, (_cuda.Batch, _cuda.Batch32))
    if any(on_cuda) and not (cuda_workspace and all(on_cuda)):
        where = "a CUDA workspace" if cuda_workspace else "a CPU workspace"
        raise ValueError(f"{name}: {where} takes its values all on one device "
                         f"({'CUDA tensors, or host values' if cuda_workspace else 'host values'}); "
                         "nothing is moved between the CPU and CUDA implicitly: move them with "
                         ".to(device) first")
    if not any(on_cuda):
        getattr(workspace, name)(*(_upload_array(torch, workspace, array) for array in arrays),
                                 robots=_upload_robots(robots))
        return
    device = torch.device("cuda", workspace.device_index)
    if any(array.device != device for array in arrays):
        raise ValueError(f"{name}: the values must be on the workspace's device, {device}")
    dtype = torch.float32 if type(workspace).__name__.endswith("32") else torch.float64
    rows = [array.detach().to(dtype=dtype).reshape(array.shape[0], -1).contiguous()
            for array in arrays]
    indices = None if robots is None else torch.as_tensor(robots, dtype=torch.int32, device=device)
    getattr(workspace, f"{name}_cuda")(*rows, robots=indices,
                                       stream=_current_stream_handle(torch, device.index))


def upload_inertias(workspace: Any, mass: Any, com: Any, inertia_com: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own body inertias, with the batch first:
    `mass` is `(batch, num_bodies)`, `com` `(batch, num_bodies, 3)`, and `inertia_com`, about the
    center of mass, `(batch, num_bodies, 3, 3)`. With `robots`, batch is `len(robots)` and the
    other robots keep their values. On a CUDA workspace, CUDA tensors stay on the device: the
    upload is enqueued on the current stream with no host round trip or synchronization (and is
    not checked, like any other CUDA input); host values (NumPy, CPU tensors) are checked and
    uploaded. A CPU workspace takes host values. Run `backward` first for any graph that used
    this workspace."""
    _upload(workspace, "upload_inertias", (mass, com, inertia_com), robots)


def upload_placements(workspace: Any, placements: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own fixed body placements (`Xtree`),
    batch first: `placements` is an `SE3` of shape `(batch, num_bodies)`, a `(batch, num_bodies, 7)`
    tensor/array in `[qw, qx, qy, qz, tx, ty, tz]` order, or a `(batch, num_bodies, 3)`
    translation-only tensor/array (keeping current placement rotations). `robots`, devices, and
    `backward`: see `upload_inertias`."""
    if isinstance(placements, SE3):
        placements = placements.value
    shape = getattr(placements, "shape", None)
    if shape is None:
        placements = np.asarray(placements)
        shape = placements.shape
    if len(shape) != 3 or shape[2] not in (3, 7):
        raise ValueError(
            "upload_placements: placements must be SE3 or have shape "
            f"(batch, num_bodies, 7) or (batch, num_bodies, 3); got {tuple(shape)}")
    name = "upload_translations" if shape[2] == 3 else "upload_placements"
    _upload(workspace, name, (placements,), robots)


def upload_gravity(workspace: Any, gravity: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own gravity, `(batch, 3)`. `robots`, the
    devices and `backward`: see `upload_inertias`."""
    _upload(workspace, "upload_gravity", (gravity,), robots)


def upload_armature(workspace: Any, armature: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own armature, `(batch, nv)`. `robots`, the
    devices and `backward`: see `upload_inertias`. For the same values on all robots, use
    `model.with_armature`, which has no per-robot cost."""
    _upload(workspace, "upload_armature", (armature,), robots)


def upload_damping(workspace: Any, damping: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own damping, `(batch, nv)`. `robots`, the
    devices and `backward`: see `upload_inertias`. For the same values on all robots, use
    `model.with_damping`, which has no per-robot cost."""
    _upload(workspace, "upload_damping", (damping,), robots)


def upload_friction(workspace: Any, friction: Any, velocity_scale: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own joint friction and velocity scale,
    both `(batch, nv)`. `robots`, the devices and `backward`: see `upload_inertias`. For the same
    values on all robots, use `model.with_friction`, which has no per-robot cost."""
    _upload(workspace, "upload_friction", (friction, velocity_scale), robots)


def clear_parameter_overrides(workspace: Any) -> None:
    """Remove all per-robot parameter overrides previously uploaded to a `make_workspace`
    workspace, restoring the model's defaults, and advance its parameter version counter so
    mid-backward mutation checks stay consistent. Run `backward` first for any graph that used
    this workspace."""
    if not hasattr(workspace, "clear_parameter_overrides"):
        raise TypeError(
            "clear_parameter_overrides expects a workspace from make_workspace; "
            f"got {type(workspace).__name__}")
    workspace.clear_parameter_overrides()


def aba(model: Any, q: Any, v: Any, tau: Any, *, external_forces: Any = None, contacts: Any = None,
        contact_forces: Any = None, mass: Any = None, com: Any = None, inertia_com: Any = None,
        inertial_params: Any = None, placements: Any = None, gravity: Any = None,
        armature: Any = None, damping: Any = None, friction: Any = None,
        friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None, tangent_group: "int | None" = None):
    """Forward dynamics: (q, v, tau) -> a. `q` is a `Configuration`, or a plain `(batch, nv)`
    tensor if `model` has no `so3`/`se2`/`se3` joint. It runs on the device of its arguments, which
    must all be on one (CPU or CUDA; see the module docstring). `threads` (CPU,
    0 = PyTorch's own threads, N = a pool of N threads of our own) and `threads_per_block` (CUDA,
    0 = occupancy-based) each only affect their own backend.

    Optional differentiable model parameters (`mass`, `com`, `inertia_com` or `inertial_params`,
    `placements` as `SE3` or 3D link offsets, `gravity`, `armature`, `damping`, `friction`, plus
    optional `friction_velocity`) may be `(batch, ...)` or shared `(...)` tensors; both reverse-mode
    and forward-mode AD (including `tangent_group=k`) are supported.

    `contacts` (an `articulus.ContactSet`) with `contact_forces` ((batch, force_dimension), zero
    when omitted) adds the contact forces: a = M^-1 (tau - h + Jc^T lambda), differentiable in the
    forces as well, forward and reverse mode. `external_forces` ((batch, num_bodies, 6), body-local
    wrenches, moment then force, as `articulus.aba`'s) add sum J_i^T f_i to tau, differentiable as
    well."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_dynamics(
            model, q, v, tau, True, external_forces, contacts, contact_forces,
            mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _dynamics_jvp_group(_require_torch(), "aba", model, q, v, tau, contacts,
                                   contact_forces, external_forces, threads, threads_per_block,
                                   workspace, tangent_group)
    if contacts is not None or external_forces is not None:
        return _contact_dynamics(model, q, v, tau, contacts, contact_forces, True, threads,
                                 threads_per_block, workspace, external_forces)
    return _apply_dynamics(_AbaImpl, model, q, (v, tau), threads, threads_per_block, workspace)


def rnea(model: Any, q: Any, v: Any, a: Any, *, external_forces: Any = None, contacts: Any = None,
         contact_forces: Any = None, mass: Any = None, com: Any = None, inertia_com: Any = None,
         inertial_params: Any = None, placements: Any = None, gravity: Any = None,
         armature: Any = None, damping: Any = None, friction: Any = None,
         friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
         workspace: Any = None, tangent_group: "int | None" = None):
    """Inverse dynamics: (q, v, a) -> tau. `q` is a `Configuration`, or a plain `(batch, nv)`
    tensor if `model` has no `so3`/`se2`/`se3` joint. The device, differentiable model parameters,
    and `threads`/`threads_per_block`: see `aba`. With `contacts` and `contact_forces`:
    tau = M a + h - Jc^T lambda, differentiable in the forces as well, and with `external_forces`
    (body-local wrenches, as `aba`'s) tau - sum J_i^T f_i."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_dynamics(
            model, q, v, a, False, external_forces, contacts, contact_forces,
            mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _dynamics_jvp_group(_require_torch(), "rnea", model, q, v, a, contacts,
                                   contact_forces, external_forces, threads, threads_per_block,
                                   workspace, tangent_group)
    if contacts is not None or external_forces is not None:
        return _contact_dynamics(model, q, v, a, contacts, contact_forces, False, threads,
                                 threads_per_block, workspace, external_forces)
    return _apply_dynamics(_RneaImpl, model, q, (v, a), threads, threads_per_block, workspace)


# ---- contacts ----------------------------------------------------------------------------------
# A contact set's forces are an input of the dynamics like v: (batch, force_dimension) tensors,
# differentiable as the others are. On CUDA the set is batch state, so the contact calls run on
# batches of their own, one per set, and the plain dynamics' batches never carry one; a caller's
# own `workspace=` gets the set for the call only.
_CUDA_CONTACT_CACHE: dict[tuple, tuple[Any, Any, Any, Any, int]] = {}
atexit.register(_CUDA_CONTACT_CACHE.clear)


def _cuda_contact_workspace(model: Any, contacts: Any, batch_size: int, threads_per_block: Any,
                            device_index: int) -> tuple[Any, bool]:
    """(batch, owned): a CUDA batch with `contacts` attached, or (`owned` False) the caller's own
    workspace, to which the caller attaches them for the call (and `_detach_contacts` detaches
    them again)."""
    torch = _require_torch()
    if not isinstance(threads_per_block, int):
        _, batch = _cuda_workspace(model, batch_size, threads_per_block, device_index)
        return batch, False
    key = (id(model), id(contacts), batch_size, threads_per_block, device_index,
           _current_stream_handle(torch, device_index))
    cached = _CUDA_CONTACT_CACHE.get(key)
    if (cached is not None and cached[0] is model and cached[1] is contacts
            and cached[4] == model._topology):
        return cached[3], True
    _release_unused_workspaces()
    batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
    with torch.cuda.device(device_index):
        device_model = _shared_device_model(model, device_index)
        batch = batch_type(device_model, model, batch_size, threads_per_block)
        batch.upload_contacts(contacts)
    _CUDA_CONTACT_CACHE[key] = (model, contacts, device_model, batch, model._topology)
    return batch, True


def _contact_call_batch(model: int, contacts: int, spec: int, like: Any) -> tuple[Any, Any]:
    """(batch, attached) for a native call with a contact set on `like`'s device: the CPU
    workspace (the set travels with each call), or on CUDA a batch with the set attached;
    `attached` is the set to detach again after the call (a caller's own workspace), else None.
    Without a set, the plain workspace."""
    contact_set = _OBJECTS[contacts]
    if contact_set is None or not like.is_cuda:
        return _call_workspace(model, spec, like), None
    batch, owned = _cuda_contact_workspace(_OBJECTS[model], contact_set, like.shape[0],
                                           _OBJECTS[spec], like.device.index)
    if owned:
        return batch, None
    batch.upload_contacts(contact_set)
    return batch, contact_set


def _detach_contacts(batch: Any, attached: Any) -> None:
    if attached is not None:
        batch.clear_contacts()


def _native_wrenches(wrenches: Any) -> "np.ndarray | None":
    """CPU wrenches as the native calls read them, (batch, num_bodies, 6)."""
    if wrenches is None:
        return None
    return np.ascontiguousarray(wrenches.detach().numpy())


def _upload_wrenches(batch: Any, wrenches: Any, tangents: Any, stream: int) -> None:
    """The CUDA batch's wrenches (and tangents), or none: every call that uploads clears them after."""
    flat = None if wrenches is None else wrenches.reshape(wrenches.shape[0], -1).contiguous()
    flat_tangents = (None if tangents is None
                     else tangents.reshape(tangents.shape[0], -1).contiguous())
    batch.upload_external_forces_cuda(flat, flat_tangents, stream=stream)


def _optional_host(tensor):
    """A cotangent or tangent's memory, or None for a zero one."""
    return None if tensor is None else _host_array(tensor.contiguous())


def _force_dimension(contacts: int) -> int:
    contact_set = _OBJECTS[contacts]
    return 0 if contact_set is None else contact_set.force_dimension


def _nv_of(model: int) -> int:
    return _OBJECTS[model].nv


@_native("forward_velocities(Tensor q, Tensor v, int model, int spec) -> Tensor",
         lambda q, v, model, spec: q.new_empty(q.shape[0], _OBJECTS[model].num_bodies, 6))
def _forward_velocities(q, v, model, spec):
    """Each body's local velocity, (batch, num_bodies, 6)."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v)
        twists = _cuda.forward_velocities_cuda(batch, ReferenceFrame.LOCAL, stream=stream)
        return twists.reshape(q.shape[0], -1, 6)
    return _from_host(_batch.forward_velocities(batch, _host_array(q), _host_array(v),
                                                ReferenceFrame.LOCAL), q)


# ---- ABA and RNEA with contact forces and body-local wrenches ------------------------------------
# first: ABA (x = tau), else RNEA (x = a). forces: the contact forces (None without contacts).
def _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts,
                          force_tangents=None, wrench_tangents=None, **tangents):
    _upload_state(batch, stream, q, v=v, tangents=tangents, **{"tau" if first else "a": x})
    if _OBJECTS[contacts] is not None:
        batch.upload_contact_forces_cuda(
            forces=forces.contiguous(),
            tangents=None if force_tangents is None else force_tangents.contiguous(), stream=stream)
    if wrenches is not None:
        _upload_wrenches(batch, wrenches, wrench_tangents, stream)


def _release_contact_state(batch, attached, stream, wrenches):
    if wrenches is not None:
        _upload_wrenches(batch, None, None, stream)
    _detach_contacts(batch, attached)


@_native("contact_dynamics(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         "int contacts, bool first, int model, int spec) -> Tensor", _shaped(_NV))
def _contact_dynamics_native(q, v, x, forces, wrenches, contacts, first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            result = (_cuda.aba_cuda if first else _cuda.rnea_cuda)(batch, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result
    native = _batch.aba if first else _batch.rnea
    return _from_host(native(batch, _host_array(q), _host_array(v), _host_array(x),
                             contacts=_OBJECTS[contacts], contact_forces=_optional_host(forces),
                             external_forces=_native_wrenches(wrenches)), v)


@_native("contact_dynamics_vjp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         "Tensor grad, int contacts, bool first, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, x, forces, wrenches, grad, contacts, first, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _contact_dynamics_vjp(q, v, x, forces, wrenches, grad, contacts, first, model, spec):
    """(q_bar, v_bar, x_bar, lambda_bar), lambda_bar (batch, 0) without contacts."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            if first:
                batch.upload_cotangents_cuda(a_bar=grad.contiguous(), stream=stream)
                _, x_bar, q_bar, v_bar = _cuda.aba_vjp_cuda(batch, stream=stream)
            else:
                batch.upload_cotangents_cuda(tau_bar=grad.contiguous(), stream=stream)
                _, q_bar, v_bar, x_bar = _cuda.rnea_vjp_cuda(batch, stream=stream)
            lambda_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, x_bar, _optional(lambda_bar, v)
    arrays = (_host_array(q), _host_array(v), _host_array(x), _host_array(grad))
    options = dict(contacts=_OBJECTS[contacts], contact_forces=_optional_host(forces),
                   external_forces=_native_wrenches(wrenches))
    if first:
        result = _batch.aba_vjp(batch, *arrays, **options)
        x_bar, q_bar, v_bar = result[1:4]
    else:
        result = _batch.rnea_vjp(batch, *arrays, **options)
        q_bar, v_bar, x_bar = result[1:4]
    lambda_bar = _from_host(result[4], v) if with_contacts else None
    return (_from_host(q_bar, v), _from_host(v_bar, v), _from_host(x_bar, v),
            _optional(lambda_bar, v))


@_native("contact_dynamics_jvp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         "Tensor dq, Tensor dv, Tensor dx, Tensor? dforces, Tensor? dwrenches, int contacts, "
         "bool first, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _contact_dynamics_jvp(q, v, x, forces, wrenches, dq, dv, dx, dforces, dwrenches, contacts,
                          first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        y = v.new_empty(v.shape)
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts,
                                  force_tangents=dforces, wrench_tangents=dwrenches, dq=dq, dv=dv,
                                  **{"dtau" if first else "da": dx})
            batch.bind(**{"a" if first else "tau": y})
            dy = (_cuda.aba_jvp_cuda if first else _cuda.rnea_jvp_cuda)(batch, stream=stream)
        finally:
            batch.unbind()
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
        return y, dy
    native = _batch.aba_jvp if first else _batch.rnea_jvp
    y, dy = native(
        batch, *(_host_array(tensor) for tensor in (q, v, x, dq, dv, dx)),
        contacts=_OBJECTS[contacts], contact_forces=_optional_host(forces),
        contact_force_tangents=_optional_host(dforces),
        external_forces=_native_wrenches(wrenches),
        external_force_tangents=_native_wrenches(dwrenches))
    return _from_host(y, v), _from_host(dy, v)


# ---- the contact accelerations and Jc^T lambda -----------------------------------------------------
_FORCES = lambda *args: (args[0].shape[0], _force_dimension(args[-3]))  # noqa: E731


@_native("contact_acceleration(Tensor q, Tensor v, Tensor a, int contacts, int model, int spec) "
         "-> Tensor", _shaped(_FORCES))
def _contact_acceleration(q, v, a, contacts, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_state(batch, stream, q, v=v, a=a)
            result = _cuda.contact_acceleration_cuda(batch, stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return result
    return _from_host(_batch.contact_acceleration(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(a)), v)


@_native("contact_acceleration_vjp(Tensor q, Tensor v, Tensor a, Tensor grad, int contacts, "
         "int model, int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _contact_acceleration_vjp(q, v, a, grad, contacts, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_state(batch, stream, q, v=v, a=a)
            result = _cuda.contact_acceleration_vjp_cuda(batch, grad.contiguous(), stream=stream)[1:]
        finally:
            _detach_contacts(batch, attached)
        return result
    _, q_bar, v_bar, a_bar = _batch.contact_acceleration_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(a),
        _host_array(grad.contiguous()))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(a_bar, v)


@_native("contact_acceleration_jvp(Tensor q, Tensor v, Tensor a, Tensor dq, Tensor dv, Tensor da, "
         "int contacts, int model, int spec) -> (Tensor, Tensor)", _shaped(_FORCES, _FORCES))
def _contact_acceleration_jvp(q, v, a, dq, dv, da, contacts, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_state(batch, stream, q, v=v, a=a, tangents={"dq": dq, "dv": dv, "da": da})
            result = _cuda.contact_acceleration_jvp_cuda(batch, stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return result[0], result[1]
    val, tan = _batch.contact_acceleration_jvp(
        batch, _OBJECTS[contacts], *(_host_array(tensor) for tensor in (q, v, a, dq, dv, da)))
    return _from_host(val, v), _from_host(tan, v)


def _transpose_matvec_batch(q, forces, contacts, model, spec, tangents=None):
    """The CUDA batch of Jc^T lambda with q and the forces uploaded, and the set to detach."""
    batch, attached = _contact_call_batch(model, contacts, spec, forces)
    stream = _stream(forces)
    try:
        _upload_state(batch, stream, q)
        batch.upload_contact_forces_cuda(forces=forces.contiguous(), tangents=tangents,
                                         stream=stream)
    except BaseException:
        if tangents is not None:
            batch.clear_contact_force_tangents()
        _detach_contacts(batch, attached)
        raise
    return batch, attached, stream


@_native("contact_jacobian_transpose_matvec(Tensor q, Tensor forces, int contacts, int model, "
         "int spec) -> Tensor",
         lambda q, forces, contacts, model, spec: q.new_empty(q.shape[0], _nv_of(model)))
def _contact_jacobian_transpose_matvec(q, forces, contacts, model, spec):
    if forces.is_cuda:
        batch, attached, stream = _transpose_matvec_batch(q, forces, contacts, model, spec)
        try:
            result = _cuda.contact_jacobian_transpose_matvec_cuda(batch, stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return result
    batch = _call_workspace(model, spec, forces)
    return _from_host(_batch.contact_jacobian_transpose_matvec(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(forces)), forces)


@_native("contact_jacobian_transpose_matvec_vjp(Tensor q, Tensor forces, Tensor grad, int contacts, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, forces, grad, contacts, model, spec: (
             q.new_empty(q.shape[0], _nv_of(model)), forces.new_empty(forces.shape)))
def _contact_jacobian_transpose_matvec_vjp(q, forces, grad, contacts, model, spec):
    """(q_bar, lambda_bar)."""
    if forces.is_cuda:
        batch, attached, stream = _transpose_matvec_batch(q, forces, contacts, model, spec)
        try:
            _, q_bar, lambda_bar = _cuda.contact_jacobian_transpose_matvec_vjp_cuda(
                batch, grad.contiguous(), stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return q_bar, lambda_bar
    batch = _call_workspace(model, spec, forces)
    _, q_bar, lambda_bar = _batch.contact_jacobian_transpose_matvec_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(grad.contiguous()),
        _host_array(forces))
    return _from_host(q_bar, forces), _from_host(lambda_bar, forces)


@_native("contact_jacobian_transpose_matvec_jvp(Tensor q, Tensor forces, Tensor dq, Tensor dforces, "
         "int contacts, int model, int spec) -> (Tensor, Tensor)",
         lambda q, forces, dq, dforces, contacts, model, spec: (
             q.new_empty(q.shape[0], _nv_of(model)), q.new_empty(q.shape[0], _nv_of(model))))
def _contact_jacobian_transpose_matvec_jvp(q, forces, dq, dforces, contacts, model, spec):
    if forces.is_cuda:
        batch, attached, stream = _transpose_matvec_batch(q, forces, contacts, model, spec,
                                                          tangents=dforces.contiguous())
        try:
            batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
            y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(batch, stream=stream)
        finally:
            batch.clear_contact_force_tangents()
            _detach_contacts(batch, attached)
        return y, dy
    batch = _call_workspace(model, spec, forces)
    y, dy = _batch.contact_jacobian_transpose_matvec_jvp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(dq.contiguous()),
        _host_array(forces), contact_force_tangents=_host_array(dforces.contiguous()))
    return _from_host(y, forces), _from_host(dy, forces)


# ---- constrained dynamics ----------------------------------------------------------------------
# (a, lambda) of constrained_aba (first, x = tau) and (v_plus, impulse) of impulse_dynamics (x
# unused, `restitution` set). The derivatives are those of the converged solve (implicit function
# theorem), starting from the forward pass's forces, with the references as constants.
def _upload_constrained_state(batch, stream, q, v, x, wrenches, first, wrench_tangents=None,
                              **tangents):
    if first:
        _upload_state(batch, stream, q, v=v, tau=x, tangents=tangents)
    else:
        _upload_state(batch, stream, q, v=v, tangents=tangents)
    if wrenches is not None:
        _upload_wrenches(batch, wrenches, wrench_tangents, stream)


@_native("constrained_dynamics(Tensor q, Tensor v, Tensor x, Tensor? wrenches, Tensor? references, "
         "Tensor? guess, int contacts, int settings, float restitution, bool first, int model, "
         "int spec) -> (Tensor, Tensor)",
         lambda q, v, x, wrenches, references, guess, contacts, *rest: (
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_dynamics_native(q, v, x, wrenches, references, guess, contacts, settings,
                                 restitution, first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    settings = _OBJECTS[settings]
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            if first:
                result = _cuda.constrained_aba_cuda(batch, settings=settings, references=references,
                                                    lambda_guess=guess, stream=stream)
            else:
                result = _cuda.impulse_dynamics_cuda(batch, restitution=restitution,
                                                     settings=settings, impulse_guess=guess,
                                                     stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result[0], result[1]
    arrays = (_host_array(q), _host_array(v))
    if first:
        y, lam, _ = _batch.constrained_aba(
            batch, _OBJECTS[contacts], *arrays, _host_array(x), settings=settings,
            references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches))
    else:
        y, lam, _ = _batch.impulse_dynamics(
            batch, _OBJECTS[contacts], *arrays, restitution=restitution, settings=settings,
            impulse_guess=_as_array(guess))
    return _from_host(y, v), _from_host(lam, v)


@_native("constrained_dynamics_vjp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? forces, Tensor y_bar, Tensor? lambda_bar, int contacts, "
         "int settings, float restitution, bool first, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)",
         lambda q, v, x, wrenches, references, forces, y_bar, lambda_bar, contacts, settings,
         restitution, first, model, spec: (
             v.new_empty(v.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], v.shape[1] if first else 0)))
def _constrained_dynamics_vjp(q, v, x, wrenches, references, forces, y_bar, lambda_bar, contacts,
                              settings, restitution, first, model, spec):
    """(q_bar, v_bar, x_bar), x_bar (batch, 0) for the impulses."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    settings = _OBJECTS[settings]
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            lambda_bar = None if lambda_bar is None else lambda_bar.contiguous()
            if first:
                _, _, q_bar, v_bar, x_bar = _cuda.constrained_aba_vjp_cuda(
                    batch, y_bar.contiguous(), lambda_bar=lambda_bar, settings=settings,
                    references=references, lambda_guess=forces, stream=stream)
            else:
                _, _, q_bar, v_bar = _cuda.impulse_dynamics_vjp_cuda(
                    batch, y_bar.contiguous(), impulse_bar=lambda_bar, restitution=restitution,
                    settings=settings, impulse_guess=forces, stream=stream)
                x_bar = None
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, _optional(x_bar, v)
    arrays = (_host_array(q), _host_array(v))
    if first:
        _, _, q_bar, v_bar, x_bar, _ = _batch.constrained_aba_vjp(
            batch, _OBJECTS[contacts], *arrays, _host_array(x), _host_array(y_bar.contiguous()),
            lambda_bar=_optional_host(lambda_bar), settings=settings,
            references=_as_array(references), lambda_guess=_as_array(forces),
            external_forces=_native_wrenches(wrenches))
        x_bar = _from_host(x_bar, v)
    else:
        _, _, q_bar, v_bar, _ = _batch.impulse_dynamics_vjp(
            batch, _OBJECTS[contacts], *arrays, _host_array(y_bar.contiguous()),
            impulse_bar=_optional_host(lambda_bar), restitution=restitution, settings=settings,
            impulse_guess=_as_array(forces))
        x_bar = None
    return _from_host(q_bar, v), _from_host(v_bar, v), _optional(x_bar, v)


def _constrained_dynamics_keep_shape(q, v, x, wrenches, references, guess, contacts, settings,
                                     model, spec):
    """`constrained_dynamics_keep`'s outputs. The kept array holds the factors (recursive: ABA
    factors and each group's mu; direct: compact tree-sparse M factor, Jc, frames, Delassus
    factor and G_kept tail, a whole number of groups of the SIMD width), the batch's a, and the
    parameter version (8 bytes)."""
    model_object, spec_object = _OBJECTS[model], _OBJECTS[spec]
    target = spec_object if not isinstance(spec_object, int) else model_object
    if _recursive(_OBJECTS[settings]):
        per_group, width = _batch._aba_factors_layout(target)
        group_entries = per_group + width
    else:
        group_entries, width = _batch._direct_factors_layout(target, _OBJECTS[contacts])
    batch, nv = v.shape
    entries = (group_entries * ((batch + width - 1) // width) + batch * nv
               + 8 // v.element_size())
    return (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
            v.new_empty((entries,)))


@_native("constrained_dynamics_keep(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _constrained_dynamics_keep_shape)
def _constrained_dynamics_keep(q, v, x, wrenches, references, guess, contacts, settings, model,
                               spec):
    """`constrained_aba` on the CPU with the recursive solver, also returning what
    `constrained_dynamics_vjp_kept` needs: its factors of M + k J^T J and their mu, a, and the
    parameter version (as `_aba_keep`)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    y, lam, kept, _ = _batch._constrained_aba_keep_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
        settings=_OBJECTS[settings], references=_as_array(references),
        lambda_guess=_as_array(guess), external_forces=_native_wrenches(wrenches))
    return _from_host(y, v), _from_host(lam, v), _require_torch().from_numpy(kept)


@_native("constrained_dynamics_vjp_kept(Tensor q, Tensor v, Tensor? wrenches, Tensor? references, "
         "Tensor kept, Tensor forces, Tensor y_bar, Tensor? lambda_bar, int contacts, "
         "int settings, int model, int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _constrained_dynamics_vjp_kept(q, v, wrenches, references, kept, forces, y_bar, lambda_bar,
                                   contacts, settings, model, spec):
    """`constrained_dynamics_vjp` for constrained_aba on the CPU from what
    `constrained_dynamics_keep` returned for the same inputs (no second solve of the dynamics)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    q_bar, v_bar, x_bar = _batch._constrained_aba_vjp_from_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host(kept),
        _host_array(forces), _host_array(y_bar.contiguous()),
        lambda_bar=_optional_host(lambda_bar), settings=_OBJECTS[settings],
        references=_as_array(references), external_forces=_native_wrenches(wrenches))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(x_bar, v)


def _constrained_kept_entries_cuda(model, contacts, settings, robots):
    if _recursive(_OBJECTS[settings]):
        return _cuda._aba_kept_entries_cuda(_OBJECTS[model], robots) + robots
    return _cuda._direct_kept_entries_cuda(_OBJECTS[model], _OBJECTS[contacts], robots)


def _constrained_dynamics_keep_cuda_shape(q, v, x, wrenches, references, guess, contacts,
                                          settings, model, spec):
    """`constrained_dynamics_keep_cuda`'s outputs; the kept array grows linearly with the batch,
    which may be symbolic here."""
    torch = _require_torch()
    per_robot = _constrained_kept_entries_cuda(model, contacts, settings, 1)
    return (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
            v.new_empty((per_robot * v.shape[0],)), torch.empty((), dtype=torch.int64))


@_native("constrained_dynamics_keep_cuda(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)", _constrained_dynamics_keep_cuda_shape)
def _constrained_dynamics_keep_cuda(q, v, x, wrenches, references, guess, contacts, settings,
                                    model, spec):
    """`constrained_aba` on CUDA (recursive or direct), also returning its kept factors and a on
    the device, and the workspace's parameter version on the host (as `_aba_keep_cuda`)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        entries = _constrained_kept_entries_cuda(model, contacts, settings, v.shape[0])
        kept = v.new_empty((entries,))
        _upload_constrained_state(batch, stream, q, v, x, wrenches, True)
        y, lam = _cuda._constrained_aba_keep_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), settings=_OBJECTS[settings], references=references,
            lambda_guess=guess, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return y, lam, kept, _require_torch().tensor(batch.parameter_version)


@_native("constrained_dynamics_vjp_kept_cuda(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor kept, Tensor version, Tensor forces, Tensor y_bar, "
         "Tensor? lambda_bar, int contacts, int settings, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _constrained_dynamics_vjp_kept_cuda(q, v, x, wrenches, references, kept, version, forces,
                                        y_bar, lambda_bar, contacts, settings, model, spec):
    """`constrained_dynamics_vjp` for constrained_aba on CUDA from what
    `constrained_dynamics_keep_cuda` returned for the same inputs."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_constrained_state(batch, stream, q, v, x, wrenches, True)
        q_bar, v_bar, x_bar = _cuda._constrained_aba_vjp_from_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), forces.contiguous(), y_bar.contiguous(),
            lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
            settings=_OBJECTS[settings], references=references, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_bar, v_bar, x_bar


def _impulse_dynamics_keep_shape(q, v, guess, contacts, settings, restitution, model, spec):
    """`impulse_dynamics_keep`'s outputs (the kept array as `constrained_dynamics_keep`'s, the
    velocity jump in a's place)."""
    _, _, kept = _constrained_dynamics_keep_shape(q, v, v, None, None, guess, contacts, settings,
                                                  model, spec)
    return v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)), kept


@_native("impulse_dynamics_keep(Tensor q, Tensor v, Tensor? guess, int contacts, int settings, "
         "float restitution, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _impulse_dynamics_keep_shape)
def _impulse_dynamics_keep(q, v, guess, contacts, settings, restitution, model, spec):
    """`impulse_dynamics` on the CPU with the recursive solver, also returning what
    `impulse_dynamics_vjp_kept` needs (as `constrained_dynamics_keep`)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    v_plus, impulse, kept, _ = _batch._impulse_dynamics_keep_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), restitution=restitution,
        settings=_OBJECTS[settings], impulse_guess=_as_array(guess))
    return _from_host(v_plus, v), _from_host(impulse, v), _require_torch().from_numpy(kept)


@_native("impulse_dynamics_vjp_kept(Tensor q, Tensor v, Tensor kept, Tensor forces, "
         "Tensor y_bar, Tensor? lambda_bar, int contacts, int settings, float restitution, "
         "int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _impulse_dynamics_vjp_kept(q, v, kept, forces, y_bar, lambda_bar, contacts, settings,
                               restitution, model, spec):
    """`impulse_dynamics_vjp` on the CPU from what `impulse_dynamics_keep` returned."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    q_bar, v_bar = _batch._impulse_dynamics_vjp_from_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host(kept),
        _host_array(forces), _host_array(y_bar.contiguous()),
        impulse_bar=_optional_host(lambda_bar), restitution=restitution,
        settings=_OBJECTS[settings])
    return _from_host(q_bar, v), _from_host(v_bar, v)


def _impulse_dynamics_keep_cuda_shape(q, v, guess, contacts, settings, restitution, model, spec):
    _, _, kept, version = _constrained_dynamics_keep_cuda_shape(
        q, v, v, None, None, guess, contacts, settings, model, spec)
    return (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)), kept,
            version)


@_native("impulse_dynamics_keep_cuda(Tensor q, Tensor v, Tensor? guess, int contacts, "
         "int settings, float restitution, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         _impulse_dynamics_keep_cuda_shape)
def _impulse_dynamics_keep_cuda(q, v, guess, contacts, settings, restitution, model, spec):
    """`impulse_dynamics` on CUDA with the recursive solver, also returning its kept factors,
    mu and velocity jump on the device, and the parameter version on the host."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        kept = v.new_empty((_constrained_kept_entries_cuda(model, contacts, settings, v.shape[0]),))
        _upload_constrained_state(batch, stream, q, v, None, None, False)
        v_plus, impulse = _cuda._impulse_dynamics_keep_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), restitution=restitution,
            settings=_OBJECTS[settings], impulse_guess=guess, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, None)
    return v_plus, impulse, kept, _require_torch().tensor(batch.parameter_version)


@_native("impulse_dynamics_vjp_kept_cuda(Tensor q, Tensor v, Tensor kept, Tensor version, "
         "Tensor forces, Tensor y_bar, Tensor? lambda_bar, int contacts, int settings, "
         "float restitution, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _impulse_dynamics_vjp_kept_cuda(q, v, kept, version, forces, y_bar, lambda_bar, contacts,
                                    settings, restitution, model, spec):
    """`impulse_dynamics_vjp` on CUDA from what `impulse_dynamics_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_constrained_state(batch, stream, q, v, None, None, False)
        q_bar, v_bar = _cuda._impulse_dynamics_vjp_from_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), forces.contiguous(), y_bar.contiguous(),
            impulse_bar=None if lambda_bar is None else lambda_bar.contiguous(),
            restitution=restitution, settings=_OBJECTS[settings], stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, None)
    return q_bar, v_bar


@_native("constrained_dynamics_jvp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? forces, Tensor dq, Tensor dv, Tensor dx, Tensor? dwrenches, "
         "int contacts, int settings, float restitution, bool first, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, x, wrenches, references, forces, dq, dv, dx, dwrenches, contacts, *rest: (
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_dynamics_jvp(q, v, x, wrenches, references, forces, dq, dv, dx, dwrenches,
                              contacts, settings, restitution, first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    settings = _OBJECTS[settings]
    if v.is_cuda:
        stream = _stream(v)
        try:
            tangents = {"dq": dq, "dv": dv, **({"dtau": dx} if first else {})}
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first,
                                      wrench_tangents=dwrenches, **tangents)
            if first:
                result = _cuda.constrained_aba_jvp_cuda(batch, settings=settings,
                                                        references=references, lambda_guess=forces,
                                                        stream=stream)
            else:
                result = _cuda.impulse_dynamics_jvp_cuda(batch, restitution=restitution,
                                                         settings=settings, impulse_guess=forces,
                                                         stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result[0], result[1], result[2], result[3]
    arrays = (_host_array(q), _host_array(v))
    tangents = (_host_array(dq), _host_array(dv))
    if first:
        y, lam, dy, dlam, _ = _batch.constrained_aba_jvp(
            batch, _OBJECTS[contacts], *arrays, _host_array(x), *tangents, _host_array(dx),
            settings=settings, references=_as_array(references), lambda_guess=_as_array(forces),
            external_forces=_native_wrenches(wrenches),
            external_force_tangents=_native_wrenches(dwrenches))
    else:
        y, lam, dy, dlam, _ = _batch.impulse_dynamics_jvp(
            batch, _OBJECTS[contacts], *arrays, *tangents, restitution=restitution,
            settings=settings, impulse_guess=_as_array(forces))
    return _from_host(y, v), _from_host(lam, v), _from_host(dy, v), _from_host(dlam, v)


# ---- semi-implicit Euler steps -------------------------------------------------------------------
_STEP = lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape))  # noqa: E731


@_native("step(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, int contacts, "
         "float dt, int model, int spec) -> (Tensor, Tensor)", _STEP)
def _step_native(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """(q_next, v_next); forces are the given contact forces (None without contacts)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            q_next, v_next = _cuda.step_cuda(batch, dt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_next, v_next
    q_next, v_next = _batch.step(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt,
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    return _from_host(q_next, v), _from_host(v_next, v)


@_native("step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, Tensor v_next, "
         "Tensor? q_next_bar, Tensor? v_next_bar, int contacts, float dt, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, v_next, q_next_bar, v_next_bar, contacts, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _step_vjp(q, v, tau, forces, wrenches, v_next, q_next_bar, v_next_bar, contacts, dt, model,
              spec):
    """(q_bar, v_bar, tau_bar, forces_bar), forces_bar (batch, 0) without contacts."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            q_bar, v_bar, tau_bar = _cuda.step_vjp_cuda(
                batch, dt, v_next,
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(), stream=stream)
            forces_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, tau_bar, _optional(forces_bar, v)
    result = _batch.step_vjp(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt, _host_array(v_next),
        q_next_bar=_optional_host(q_next_bar), v_next_bar=_optional_host(v_next_bar),
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    forces_bar = _from_host(result[3], v) if with_contacts else None
    return (*(_from_host(array, v) for array in result[:3]), _optional(forces_bar, v))


def _step_keep_shape(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step_keep`'s outputs; its kept array as `aba_keep`'s."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    per_group, width = _batch._aba_factors_layout(spec if not isinstance(spec, int) else model)
    batch, nv = v.shape
    entries = per_group * ((batch + width - 1) // width) + batch * nv + 8 // v.element_size()
    return q.new_empty(q.shape), v.new_empty(v.shape), v.new_empty((entries,))


@_native("step_keep(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, int contacts, "
         "float dt, int model, int spec) -> (Tensor, Tensor, Tensor)", _step_keep_shape)
def _step_keep(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step` on the CPU, also returning what `step_vjp_kept` needs: the factorization of its ABA,
    a, and the workspace's parameter version (read in this op: see `_aba_keep`)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    q_next, v_next, kept = _batch._step_keep_factors(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt,
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    return _from_host(q_next, v), _from_host(v_next, v), _require_torch().from_numpy(kept)


@_native("step_vjp_kept(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor kept, Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, int contacts, "
         "float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, kept, v_next, q_next_bar, v_next_bar, contacts, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _step_vjp_kept(q, v, tau, forces, wrenches, kept, v_next, q_next_bar, v_next_bar, contacts, dt,
                   model, spec):
    """`step_vjp` on the CPU from what `step_keep` returned for the same inputs (no second ABA)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    result = _batch._step_vjp_from_factors(
        batch, _host_array(q), _host_array(v), _host_array(tau), _host(kept), dt,
        _host_array(v_next), q_next_bar=_optional_host(q_next_bar),
        v_next_bar=_optional_host(v_next_bar), external_forces=_native_wrenches(wrenches),
        contacts=_OBJECTS[contacts], contact_forces=_as_array(forces))
    forces_bar = _from_host(result[3], v) if _OBJECTS[contacts] is not None else None
    return (*(_from_host(array, v) for array in result[:3]), _optional(forces_bar, v))


def _step_keep_cuda_shape(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step_keep_cuda`'s outputs; its kept array as `aba_keep_cuda`'s."""
    torch = _require_torch()
    per_robot = _cuda._aba_kept_entries_cuda(_OBJECTS[model], 1)
    return (q.new_empty(q.shape), v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("step_keep_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "int contacts, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         _step_keep_cuda_shape)
def _step_keep_cuda(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step` on CUDA, also returning what `step_vjp_kept_cuda` needs: its ABA's factorization and
    a on the device, and the workspace's parameter version on the host (see `_aba_keep_cuda`)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        kept = v.new_empty((_cuda._aba_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))
        _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
        q_next, v_next = _cuda._step_keep_factors_cuda(batch, dt, kept.data_ptr(), kept.numel(),
                                                       stream=stream)
        version = _require_torch().tensor(batch.parameter_version)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_next, v_next, kept, version


@_native("step_vjp_kept_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor kept, Tensor version, Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, "
         "int contacts, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, kept, version, v_next, q_next_bar, v_next_bar,
         contacts, *rest: (*(v.new_empty(v.shape) for _ in range(3)),
                           v.new_empty(v.shape[0], _force_dimension(contacts))))
def _step_vjp_kept_cuda(q, v, tau, forces, wrenches, kept, version, v_next, q_next_bar,
                        v_next_bar, contacts, dt, model, spec):
    """`step_vjp` on CUDA from what `step_keep_cuda` returned for the same inputs (no second
    ABA)."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(v, version, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
        q_bar, v_bar, tau_bar = _cuda._step_vjp_from_factors_cuda(
            batch, dt, v_next, q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
            v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(), kept=kept.data_ptr(),
            entries=kept.numel(), stream=stream)
        forces_bar = (batch.contact_force_bar_cuda(stream=stream) if _OBJECTS[contacts] is not None
                      else None)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_bar, v_bar, tau_bar, _optional(forces_bar, v)


@_native("step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, Tensor dq, "
         "Tensor dv, Tensor dtau, Tensor? dforces, Tensor? dwrenches, int contacts, float dt, "
         "int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape),
                              v.new_empty(v.shape), v.new_empty(v.shape)))
def _step_jvp(q, v, tau, forces, wrenches, dq, dv, dtau, dforces, dwrenches, contacts, dt, model,
              spec):
    """(q_next, v_next, dq_next, dv_next), dq_next tangent-shaped (batch, nv)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts,
                                  force_tangents=dforces, wrench_tangents=dwrenches, dq=dq, dv=dv,
                                  dtau=dtau)
            q_next, v_next, dq_next, dv_next = _cuda.step_jvp_cuda(batch, dt, stream=stream)
        finally:
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
        return q_next, v_next, dq_next, dv_next
    q_next, v_next, dq_next, dv_next = _batch.step_jvp(
        batch, *(_host_array(tensor) for tensor in (q, v, tau, dq, dv, dtau)), dt,
        external_forces=_native_wrenches(wrenches),
        external_force_tangents=_native_wrenches(dwrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces), contact_force_tangents=_optional_host(dforces))
    return _from_host(q_next, v), _from_host(v_next, v), _from_host(dq_next, v), _from_host(dv_next, v)


def _applied_torque(q, tau, forces, applied, model, spec, dq=None, dforces=None):
    """On CUDA, tau + J_a^T f_a from the applied set's batch, and with dq its tangent
    J_a^T df_a + d(J_a^T)[dq] f_a (or tau, and None, without applied forces)."""
    if _OBJECTS[applied] is None:
        return tau if dq is None else (tau, None)
    if dq is None:
        return tau + _contact_jacobian_transpose_matvec(q, forces, applied, model, spec)
    batch, attached, stream = _transpose_matvec_batch(q, forces, applied, model, spec,
                                                      tangents=dforces.contiguous())
    try:
        batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
        y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(batch, stream=stream)
    finally:
        batch.clear_contact_force_tangents()
        _detach_contacts(batch, attached)
    return tau + y, dy


@_native("constrained_step(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int applied, float dt, "
         "int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, guess, contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_step_native(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                             applied, dt, model, spec):
    """(q_next, v_next, lambda); forces are the applied set's (None without it)."""
    settings = _OBJECTS[settings]
    if v.is_cuda:
        effective = _applied_torque(q, tau, forces, applied, model, spec)
        batch, attached = _contact_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            q_next, v_next, lam = _cuda.constrained_step_cuda(
                batch, dt, settings=settings, references=references, lambda_guess=guess,
                stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_next, v_next, lam
    batch = _call_workspace(model, spec, v)
    q_next, v_next, lam, _ = _batch.constrained_step(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        settings=settings, references=_as_array(references), lambda_guess=_as_array(guess),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces))
    return _from_host(q_next, v), _from_host(v_next, v), _from_host(lam, v)


@_native("constrained_step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? lam, Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, "
         "Tensor? lambda_bar, int contacts, int settings, int applied, float dt, int model, "
         "int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, lam, v_next, q_next_bar, v_next_bar,
         lambda_bar, contacts, settings, applied, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied))))
def _constrained_step_vjp(q, v, tau, forces, wrenches, references, lam, v_next, q_next_bar,
                          v_next_bar, lambda_bar, contacts, settings, applied, dt, model, spec):
    """(q_bar, v_bar, tau_bar, forces_bar), forces_bar (batch, 0) without applied forces."""
    settings = _OBJECTS[settings]
    with_applied = _OBJECTS[applied] is not None
    if v.is_cuda:
        effective = _applied_torque(q, tau, forces, applied, model, spec)
        batch, attached = _contact_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            _, q_bar, v_bar, tau_bar = _cuda.constrained_step_vjp_cuda(
                batch, dt, v_next,
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
                lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
                settings=settings, references=references, lambda_guess=lam, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        forces_bar = None
        if with_applied:
            # tau_bar is also the cotangent of J_a^T f_a: its q_bar and f_bar.
            applied_q_bar, forces_bar = _contact_jacobian_transpose_matvec_vjp(
                q, forces, tau_bar, applied, model, spec)
            q_bar = q_bar + applied_q_bar
        return q_bar, v_bar, tau_bar, _optional(forces_bar, v)
    batch = _call_workspace(model, spec, v)
    result = _batch.constrained_step_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        _host_array(v_next), q_next_bar=_optional_host(q_next_bar),
        v_next_bar=_optional_host(v_next_bar), lambda_bar=_optional_host(lambda_bar),
        settings=settings, references=_as_array(references), lambda_guess=_as_array(lam),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces))
    forces_bar = _from_host(result[4], v) if with_applied else None
    return (*(_from_host(array, v) for array in result[1:4]), _optional(forces_bar, v))


def _constrained_step_keep_shape(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                                 applied, dt, model, spec):
    """`constrained_step_keep`'s outputs (the kept array as `constrained_dynamics_keep`'s)."""
    _, _, kept = _constrained_dynamics_keep_shape(q, v, tau, wrenches, references, guess, contacts,
                                                  settings, model, spec)
    return (q.new_empty(q.shape), v.new_empty(v.shape),
            v.new_empty(v.shape[0], _force_dimension(contacts)), kept)


@_native("constrained_step_keep(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int applied, float dt, "
         "int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)", _constrained_step_keep_shape)
def _constrained_step_keep(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                           applied, dt, model, spec):
    """`constrained_step` on the CPU with the recursive solver, also returning what
    `constrained_step_vjp_kept` needs (as `constrained_dynamics_keep`)."""
    q_next, v_next, lam, kept, _ = _batch._constrained_step_keep_factors(
        _call_workspace(model, spec, v), _OBJECTS[contacts], _host_array(q), _host_array(v),
        _host_array(tau), dt, settings=_OBJECTS[settings], references=_as_array(references),
        lambda_guess=_as_array(guess), external_forces=_native_wrenches(wrenches),
        applied=_OBJECTS[applied], applied_forces=_as_array(forces))
    return (_from_host(q_next, v), _from_host(v_next, v), _from_host(lam, v),
            _require_torch().from_numpy(kept))


@_native("constrained_step_vjp_kept(Tensor q, Tensor v, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor kept, Tensor lam, Tensor v_next, Tensor? q_next_bar, "
         "Tensor? v_next_bar, Tensor? lambda_bar, int contacts, int settings, int applied, "
         "float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, forces, wrenches, references, kept, lam, v_next, q_next_bar, v_next_bar,
         lambda_bar, contacts, settings, applied, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied))))
def _constrained_step_vjp_kept(q, v, forces, wrenches, references, kept, lam, v_next, q_next_bar,
                               v_next_bar, lambda_bar, contacts, settings, applied, dt, model,
                               spec):
    """`constrained_step_vjp` on the CPU from what `constrained_step_keep` returned for the same
    inputs (no second solve of the dynamics)."""
    with_applied = _OBJECTS[applied] is not None
    result = _batch._constrained_step_vjp_from_factors(
        _call_workspace(model, spec, v), _OBJECTS[contacts], _host_array(q), _host_array(v),
        _host(kept), _host_array(lam), dt, _host_array(v_next),
        q_next_bar=_optional_host(q_next_bar), v_next_bar=_optional_host(v_next_bar),
        lambda_bar=_optional_host(lambda_bar), settings=_OBJECTS[settings],
        references=_as_array(references), external_forces=_native_wrenches(wrenches),
        applied=_OBJECTS[applied], applied_forces=_as_array(forces))
    forces_bar = _from_host(result[3], v) if with_applied else None
    return (*(_from_host(array, v) for array in result[:3]), _optional(forces_bar, v))


def _constrained_step_keep_cuda_shape(q, v, tau, forces, wrenches, references, guess, contacts,
                                      settings, applied, dt, model, spec):
    _, _, kept, version = _constrained_dynamics_keep_cuda_shape(
        q, v, tau, wrenches, references, guess, contacts, settings, model, spec)
    return (q.new_empty(q.shape), v.new_empty(v.shape),
            v.new_empty(v.shape[0], _force_dimension(contacts)), kept, version)


@_native("constrained_step_keep_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         "Tensor? wrenches, Tensor? references, Tensor? guess, int contacts, int settings, "
         "int applied, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
         _constrained_step_keep_cuda_shape)
def _constrained_step_keep_cuda(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                                applied, dt, model, spec):
    """`constrained_step` on CUDA with the recursive solver, also returning its dynamics' kept
    factors, mu and a on the device, and the parameter version on the host."""
    effective = _applied_torque(q, tau, forces, applied, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        kept = v.new_empty((_constrained_kept_entries_cuda(model, contacts, settings, v.shape[0]),))
        _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
        q_next, v_next, lam = _cuda._constrained_step_keep_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), dt, settings=_OBJECTS[settings],
            references=references, lambda_guess=guess, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_next, v_next, lam, kept, _require_torch().tensor(batch.parameter_version)


@_native("constrained_step_vjp_kept_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         "Tensor? wrenches, Tensor? references, Tensor kept, Tensor version, Tensor lam, "
         "Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, Tensor? lambda_bar, int contacts, "
         "int settings, int applied, float dt, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, kept, version, lam, v_next, q_next_bar,
         v_next_bar, lambda_bar, contacts, settings, applied, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied))))
def _constrained_step_vjp_kept_cuda(q, v, tau, forces, wrenches, references, kept, version, lam,
                                    v_next, q_next_bar, v_next_bar, lambda_bar, contacts,
                                    settings, applied, dt, model, spec):
    """`constrained_step_vjp` on CUDA from what `constrained_step_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(v_next, version, model, spec)
    effective = _applied_torque(q, tau, forces, applied, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
        q_bar, v_bar, tau_bar = _cuda._constrained_step_vjp_from_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), dt, v_next, lam.contiguous(),
            q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
            v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
            lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
            settings=_OBJECTS[settings], references=references, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    forces_bar = None
    if _OBJECTS[applied] is not None:
        # tau_bar is also the cotangent of J_a^T f_a: its q_bar and f_bar.
        applied_q_bar, forces_bar = _contact_jacobian_transpose_matvec_vjp(
            q, forces, tau_bar, applied, model, spec)
        q_bar = q_bar + applied_q_bar
    return q_bar, v_bar, tau_bar, _optional(forces_bar, v)


@_native("constrained_step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? lam, Tensor dq, Tensor dv, Tensor dtau, Tensor? dforces, "
         "Tensor? dwrenches, int contacts, int settings, int applied, float dt, int model, "
         "int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, lam, dq, dv, dtau, dforces, dwrenches,
         contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_step_jvp(q, v, tau, forces, wrenches, references, lam, dq, dv, dtau, dforces,
                          dwrenches, contacts, settings, applied, dt, model, spec):
    """(q_next, v_next, lam, dq_next, dv_next, dlambda)."""
    settings = _OBJECTS[settings]
    if v.is_cuda:
        effective, dy = _applied_torque(q, tau, forces, applied, model, spec, dq=dq,
                                        dforces=dforces)
        if dy is not None:
            dtau = dtau + dy
        batch, attached = _contact_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True,
                                      wrench_tangents=dwrenches, dq=dq, dv=dv, dtau=dtau)
            result = _cuda.constrained_step_jvp_cuda(batch, dt, settings=settings,
                                                     references=references, lambda_guess=lam,
                                                     stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result[0], result[1], result[2], result[3], result[4], result[5]
    batch = _call_workspace(model, spec, v)
    result = _batch.constrained_step_jvp(
        batch, _OBJECTS[contacts], *(_host_array(tensor) for tensor in (q, v, tau, dq, dv, dtau)),
        dt, settings=settings, references=_as_array(references), lambda_guess=_as_array(lam),
        external_forces=_native_wrenches(wrenches),
        external_force_tangents=_native_wrenches(dwrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces), applied_force_tangents=_optional_host(dforces))
    return tuple(_from_host(array, v) for array in result[:6])


def _constrained_aba_group(torch, model, contacts, q, v, tau, settings, references, lambda_guess,
                           external_forces, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for constrained_aba (CPU SIMD & CUDA)."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    wrenches = _external_wrenches(torch, model, external_forces, v)
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, wrenches), "constrained_aba")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    w_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    ref_primal = _lead_primal(references, count)
    guess_primal = _lead_primal(guess, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        a, lam = constrained_aba(model, contacts, q_lead, v_primal, tau_primal, settings=settings,
                                 references=ref_primal, lambda_guess=guess_primal,
                                 external_forces=w_primal, threads=threads,
                                 threads_per_block=threads_per_block, workspace=workspace,
                                 tangent_group=1)
        return a.repeat_interleave(count, dim=0), lam.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    dw = _optional_group_tangent(unpacked[3])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        da = torch.empty_like(dq)
        dlam = dq.new_empty(dq.shape[0], _force_dimension(c_handle))
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, tau_primal, w_primal, True)
            a, lam = _cuda.constrained_aba_jvp_group_cuda(
                batch, count, dq, dv, dtau, da, dlam, settings=settings, references=ref_primal,
                lambda_guess=guess_primal, external_force_tangents=_flat_wrench_tangents(dw),
                stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
    else:
        a_h, lam_h, da_h, dlam_h, _ = _batch.constrained_aba_jvp(
            batch, contacts, *(_host_array(t) for t in (q_primal, v_primal, tau_primal, dq, dv,
                                                        dtau)),
            settings=settings, references=_optional_host(ref_primal),
            lambda_guess=_optional_host(guess_primal),
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), tangent_group=count)
        a, lam = _from_host(a_h, v_primal), _from_host(lam_h, v_primal)
        da, dlam = _from_host(da_h, v_primal), _from_host(dlam_h, v_primal)
    return (_forward_ad.make_dual(a.repeat_interleave(count, dim=0), da),
            _forward_ad.make_dual(lam.repeat_interleave(count, dim=0), dlam))


def _impulse_dynamics_group(torch, model, contacts, q, v, restitution, settings, impulse_guess,
                            threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for impulse_dynamics (CPU SIMD & CUDA)."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, v, contacts, threads,
                                               threads_per_block, workspace)
    guess = _constraint_guess(torch, contacts, impulse_guess, v, "impulse_guess")
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v,), "impulse_dynamics")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    guess_primal = _lead_primal(guess, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        vp, imp = impulse_dynamics(model, contacts, q_lead, v_primal, restitution=restitution,
                                   settings=settings, impulse_guess=guess_primal, threads=threads,
                                   threads_per_block=threads_per_block, workspace=workspace,
                                   tangent_group=1)
        return vp.repeat_interleave(count, dim=0), imp.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dv_plus = torch.empty_like(dq)
        dimp = dq.new_empty(dq.shape[0], _force_dimension(c_handle))
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, v_primal, None, False)
            v_plus, imp = _cuda.impulse_dynamics_jvp_group_cuda(
                batch, restitution, count, dq, dv, dv_plus, dimp, settings=settings,
                impulse_guess=guess_primal, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, None)
    else:
        vp_h, imp_h, dvp_h, dimp_h, _ = _batch.impulse_dynamics_jvp(
            batch, contacts, *(_host_array(t) for t in (q_primal, v_primal, dq, dv)),
            restitution=restitution, settings=settings,
            impulse_guess=_optional_host(guess_primal), tangent_group=count)
        v_plus, imp = _from_host(vp_h, v_primal), _from_host(imp_h, v_primal)
        dv_plus, dimp = _from_host(dvp_h, v_primal), _from_host(dimp_h, v_primal)
    return (_forward_ad.make_dual(v_plus.repeat_interleave(count, dim=0), dv_plus),
            _forward_ad.make_dual(imp.repeat_interleave(count, dim=0), dimp))


def _constrained_step_group(torch, model, contacts, q, q_value, q_carrier, v, tau, references,
                            guess, forces, applied, wrenches, settings, dt, spec, threads,
                            threads_per_block, workspace, count):
    """Multi-tangent JVP for constrained_step (CPU SIMD & CUDA, with external & applied forces)."""
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches), "constrained_step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    ref_primal = _lead_primal(references, count)
    guess_primal = _lead_primal(guess, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        qn, vn, lam = constrained_step(
            model, contacts, q_lead, v_primal, tau_primal, dt, settings=settings,
            references=ref_primal, lambda_guess=guess_primal, external_forces=w_primal,
            applied=applied, applied_forces=f_primal, threads=threads,
            threads_per_block=threads_per_block, workspace=workspace, tangent_group=1)
        qn_val = (qn._value if isinstance(qn, Configuration) else qn).repeat_interleave(count, dim=0)
        vn = vn.repeat_interleave(count, dim=0)
        lam = lam.repeat_interleave(count, dim=0)
        return _step_result(model, q, qn_val, _step_carrier(torch, model, qn_val)), vn, lam
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        tau_eff = tau_primal
        dtau_eff = dtau
        if applied is not None:
            app_tau = contact_jacobian_transpose_matvec(
                model, applied, q, forces, threads=threads, threads_per_block=threads_per_block)
            app_p, app_t = _forward_ad.unpack_dual(app_tau)
            tau_eff = (tau_primal + _lead_primal(app_p, count)).contiguous()
            if app_t is not None:
                dtau_eff = (dtau + app_t).contiguous()
        stream = _stream(v_primal)
        da, dq_next, dv_next = (dq.new_empty(dq.shape) for _ in range(3))
        dlam = dq.new_empty(dq.shape[0], _force_dimension(c_handle))
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, tau_eff, w_primal, True)
            q_next, v_next, lam = _cuda.constrained_step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau_eff, da, dq_next, dv_next, dlam, settings=settings,
                references=ref_primal, lambda_guess=guess_primal,
                external_force_tangents=_flat_wrench_tangents(dw), stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
    else:
        qn_h, vn_h, lam_h, dqn_h, dvn_h, dlam_h, _ = _batch.constrained_step_jvp(
            batch, contacts, *(_host_array(t) for t in (q_primal, v_primal, tau_primal, dq, dv,
                                                        dtau)),
            dt, settings=settings, references=_optional_host(ref_primal),
            lambda_guess=_optional_host(guess_primal),
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), applied=applied,
            applied_forces=_as_array(f_primal), applied_force_tangents=_optional_host(df),
            tangent_group=count)
        q_next, v_next, lam = (_from_host(x, v_primal) for x in (qn_h, vn_h, lam_h))
        dq_next, dv_next, dlam = (_from_host(x, v_primal) for x in (dqn_h, dvn_h, dlam_h))
    q_next, v_next, lam = (x.repeat_interleave(count, dim=0) for x in (q_next, v_next, lam))
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
    return (_step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next),
            _forward_ad.make_dual(lam, dlam))


def _contact_layout(contacts: Any) -> tuple[int, int]:
    """(force_dimension, number of contacts) of a contact set: traced code reads these, not the
    set's nanobind properties, which `torch.compile` cannot trace."""
    return int(contacts.force_dimension), int(contacts.size)


def _contact_forces(torch, contacts: Any, forces: Any, like: Any) -> Any:
    """`forces`, checked to be (batch, force_dimension) on `like`'s device, or zeros."""
    shape = (like.shape[0], _contact_layout(contacts)[0])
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
    shape = (like.shape[0], _model_layout(model).num_bodies, 6)
    if tuple(wrenches.shape) != shape:
        raise ValueError(f"external_forces must have shape {shape}; got {tuple(wrenches.shape)}")
    if wrenches.device != like.device or wrenches.dtype != like.dtype:
        raise ValueError("external_forces must have the device and dtype of the other tensors")
    return wrenches


def _wrench_cotangent(ctx: Any, q_value: Any, torque_bar: Any, scale: float) -> Any:
    """The cotangent of body-local wrenches entering as tau + sum J_i^T f_i (scale 1, ABA) or
    tau - sum J_i^T f_i (scale -1, RNEA): scale J_i(q) tau_bar, each body's local velocity at
    v = tau_bar."""
    return _call("forward_velocities", q_value, torque_bar.detach(), *ctx.native) * scale


def _tangent(torch, tangent: Any, like: Any) -> Any:
    return torch.zeros_like(like) if tangent is None else tangent


def _optional_tangent(torch, tangent: Any, like: Any) -> Any:
    """The tangent of an optional input: None without the input, zeros for a zero tangent."""
    return None if like is None else _tangent(torch, tangent, like)


def _contact_inputs(torch, model, q, v, x, contacts, threads, threads_per_block, workspace,
                    name="tau"):
    """(q_value, q_carrier, spec) of a contact call, with v and x checked."""
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, q_value)
    _check_state(torch, x, name, nv, q_value)
    return q_value, q_carrier, spec


@_tracks_parameters
class _ContactDynamicsImpl:
    """RNEA (first = False, x = a) or ABA (first = True, x = tau) with contact forces (None without
    contacts) and body-local wrenches (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, forces, wrenches, model, contacts, spec, first):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.first = _handle(contacts), first
        ctx.save_for_backward(q_value, v, x, forces, wrenches)
        ctx.save_for_forward(q_value, v, x, forces, wrenches)
        return _call("contact_dynamics", q_value, v, x, forces, wrenches, ctx.contacts, first,
                     *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_value, v, x, forces, wrenches = ctx.saved_tensors
        q_bar, v_bar, x_bar, lambda_bar = _call("contact_dynamics_vjp", q_value, v, x, forces,
                                                wrenches, grad, ctx.contacts, ctx.first,
                                                *ctx.native)
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(ctx, q_value, x_bar if ctx.first else grad,
                                           1.0 if ctx.first else -1.0)
        return (None, q_bar, v_bar, x_bar, None if forces is None else lambda_bar, wrench_bar,
                None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, x, forces, wrenches = ctx.saved_tensors
        return _call("contact_dynamics_jvp", q_value, v, x, forces, wrenches, _tangent(torch, dq, v),
                     _tangent(torch, dv, v), _tangent(torch, dx, x),
                     _optional_tangent(torch, dforces, forces),
                     _optional_tangent(torch, dwrenches, wrenches), ctx.contacts, ctx.first,
                     *ctx.native)[1]


def _contact_dynamics(model, q, v, x, contacts, forces, first, threads, threads_per_block,
                      workspace, wrenches=None):
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, x, contacts, threads,
                                               threads_per_block, workspace,
                                               "tau" if first else "a")
    forces = None if contacts is None else _contact_forces(torch, contacts, forces, v)
    wrenches = _external_wrenches(torch, model, wrenches, v)
    extra = [t for t in (forces, wrenches) if t is not None]
    unpacked = _forward_only(torch, q_carrier, (v, x, *extra))
    if unpacked:
        dq, dv, dx, *rest = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, x_primal = unpacked[1].primal, unpacked[2].primal
        idx = 0
        f_primal = unpacked[3 + idx].primal if forces is not None else None
        df = rest[idx] if forces is not None else None
        if forces is not None:
            idx += 1
        w_primal = unpacked[3 + idx].primal if wrenches is not None else None
        dw = rest[idx] if wrenches is not None else None
        y, dy = _call("contact_dynamics_jvp", q_primal, v_primal, x_primal, f_primal, w_primal,
                      dq, dv, dx, df, dw, _handle(contacts), first, _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy)
    return _get_function(torch, _ContactDynamicsImpl).apply(
        q_value, q_carrier, v, x, forces, wrenches, model, contacts, spec, first)


@_tracks_parameters
class _ContactAccelerationImpl:
    """The contact accelerations."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, contacts, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts = _handle(contacts)
        ctx.save_for_backward(q_value, v, a)
        ctx.save_for_forward(q_value, v, a)
        return _call("contact_acceleration", q_value, v, a, ctx.contacts, *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_bar, v_bar, a_bar = _call("contact_acceleration_vjp", *ctx.saved_tensors, grad,
                                    ctx.contacts, *ctx.native)
        return None, q_bar, v_bar, a_bar, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        q_value, v, a = ctx.saved_tensors
        return _call("contact_acceleration_jvp", q_value, v, a, _tangent(torch, dq, v),
                     _tangent(torch, dv, v), _tangent(torch, da, a), ctx.contacts, *ctx.native)[1]


@_tracks_parameters
class _ContactTransposeImpl:
    """Jc^T lambda."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, forces, model, contacts, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.nv = _handle(contacts), _model_layout(model).nv
        ctx.save_for_backward(q_value, forces)
        ctx.save_for_forward(q_value, forces)
        return _call("contact_jacobian_transpose_matvec", q_value, forces, ctx.contacts,
                     *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_value, forces = ctx.saved_tensors
        q_bar, lambda_bar = _call("contact_jacobian_transpose_matvec_vjp", q_value, forces, grad,
                                  ctx.contacts, *ctx.native)
        return None, q_bar, lambda_bar, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dforces, *_):
        torch = _require_torch()
        q_value, forces = ctx.saved_tensors
        dq = forces.new_zeros(forces.shape[0], ctx.nv) if dq is None else dq
        return _call("contact_jacobian_transpose_matvec_jvp", q_value, forces, dq,
                     _tangent(torch, dforces, forces), ctx.contacts, *ctx.native)[1]


def contact_acceleration(model: Any, contacts: Any, q: Any, v: Any, a: Any, *, threads: int = 0,
                         threads_per_block: int = 0, workspace: Any = None,
                         tangent_group: "int | None" = None):
    """The contact accelerations, (batch, force_dimension): the gravity-free classical acceleration of
    each point contact and the time derivative of each wrench contact's twist, in their coordinates;
    the residual that the inverse-dynamics formulations set to zero. It is Jc a + dJc v, except for
    a point contact in LOCAL axes, where the classical acceleration adds w x (Jc v), zero at rest.
    Differentiable in (q, v, a), forward and reverse mode. Dispatch as for `rnea`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, a, contacts, threads,
                                               threads_per_block, workspace, "a")
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v, a), "contact_acceleration")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        a_primal = _lead_primal(unpacked[2].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            r = contact_acceleration(model, contacts, q_lead, v_primal, a_primal, threads=threads,
                                     threads_per_block=threads_per_block, workspace=workspace,
                                     tangent_group=1)
            return r.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        da = _group_tangent(torch, unpacked[2])
        if not q_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            r, dr = _batch.contact_acceleration_jvp(
                batch, contacts, _host_array(q_primal), _host_array(v_primal),
                _host_array(a_primal), _host_array(dq), _host_array(dv), _host_array(da),
                tangent_group=tangent_group)
            r, dr = _from_host(r, q_primal), _from_host(dr, q_primal)
        else:
            stream = _stream(q_primal)
            batch, attached = _contact_call_batch(
                _handle(model), _handle(contacts), _handle(spec), q_primal)
            try:
                _upload_state(batch, stream, q_primal, v=v_primal, a=a_primal)
                r, dr = _cuda.contact_acceleration_jvp_group_cuda(
                    batch, dq.contiguous(), dv.contiguous(), da.contiguous(), tangent_group,
                    stream=stream)
            finally:
                _detach_contacts(batch, attached)
        return _forward_ad.make_dual(r.repeat_interleave(tangent_group, dim=0), dr)
    unpacked = _forward_only(torch, q_carrier, (v, a))
    if unpacked:
        dq, dv, da = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        val, tan = _call("contact_acceleration_jvp", q_primal, unpacked[1].primal,
                         unpacked[2].primal, dq, dv, da, _handle(contacts),
                         _handle(model), _handle(spec))
        return _forward_ad.make_dual(val, tan)
    return _get_function(torch, _ContactAccelerationImpl).apply(
        q_value, q_carrier, v, a, model, contacts, spec)


def contact_jacobian_transpose_matvec(model: Any, contacts: Any, q: Any, contact_forces: Any, *,
                                      threads: int = 0, threads_per_block: int = 0,
                                      workspace: Any = None, tangent_group: "int | None" = None):
    """Jc^T lambda, (batch, nv): the generalized force of the contact forces (batch,
    force_dimension), without forming Jc. Differentiable in q and the forces. Dispatch as for
    `rnea`, from the forces' device for a `Configuration`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    forces = _contact_forces(torch, contacts, contact_forces, contact_forces)
    _check_state(torch, forces, "contact_forces", _contact_layout(contacts)[0], q_value)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (forces,), "contact_jacobian_transpose_matvec")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        f_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            y = contact_jacobian_transpose_matvec(
                model, contacts, q_lead, f_primal, threads=threads,
                threads_per_block=threads_per_block, workspace=workspace, tangent_group=1)
            return y.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        df = _group_tangent(torch, unpacked[1])
        if not q_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            y, dy = _batch.contact_jacobian_transpose_matvec_jvp(
                batch, contacts, _host_array(q_primal), _host_array(dq), _host_array(f_primal),
                contact_force_tangents=_host_array(df), tangent_group=tangent_group)
            y, dy = _from_host(y, q_primal), _from_host(dy, q_primal)
        else:
            stream = _stream(q_primal)
            batch, attached = _contact_call_batch(
                _handle(model), _handle(contacts), _handle(spec), q_primal)
            try:
                _upload_state(batch, stream, q_primal)
                batch.upload_contact_forces_cuda(f_primal.contiguous(), stream=stream)
                y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_group_cuda(
                    batch, dq.contiguous(), df.contiguous(), tangent_group, stream=stream)
            finally:
                _detach_contacts(batch, attached)
        return _forward_ad.make_dual(y.repeat_interleave(tangent_group, dim=0), dy)
    unpacked = _forward_only(torch, q_carrier, (forces,))
    if unpacked:
        dq, df = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        y, dy = _call("contact_jacobian_transpose_matvec_jvp", q_primal, unpacked[1].primal,
                      dq, df, _handle(contacts), _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy)
    return _get_function(torch, _ContactTransposeImpl).apply(
        q_value, q_carrier, forces, model, contacts, spec)


# ---- constrained dynamics ----------------------------------------------------------------------
def _constraint_references(torch, contacts: Any, references: Any, like: Any) -> Any:
    if references is None:
        return None
    shape = (like.shape[0], 7 * _contact_layout(contacts)[1])
    if tuple(references.shape) != shape:
        raise ValueError(f"references must have shape {shape}; got {tuple(references.shape)}")
    return references.detach().to(dtype=like.dtype, device=like.device).contiguous()


def _recursive(settings) -> bool:
    """Whether a call's constraint settings (None: the defaults) use the recursive solver."""
    settings = _OBJECTS[settings] if isinstance(settings, int) else settings
    return settings is None or settings.solver == ConstraintSolver.RECURSIVE


@_tracks_parameters
class _ConstrainedDynamicsImpl:
    """constrained_aba (first) or impulse_dynamics; wrenches are constrained_aba's body-local
    external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, wrenches, model, contacts, settings, references,
                restitution, spec, first, guess):
        _bind(ctx, model, spec, contacts, settings)
        ctx.contacts, ctx.settings = _handle(contacts), _handle(settings)
        ctx.restitution, ctx.first = restitution, first
        # Both solvers (recursive and direct) keep their factors for the backward
        # (constrained_aba's and the impulses'), which then does not solve the dynamics again.
        # For recursive warm starts, fall back to re-solving with the original guess so
        # redundant-contact derivatives use delta_lambda = lambda* - lambda_guess.
        ctx.kept = _KEEP_FORWARD_STATE and any(ctx.needs_input_grad) and (
            guess is None or not _recursive(settings))
        if ctx.kept:
            suffix = "_cuda" if q_value.is_cuda else ""
            if first:
                y, lam, *kept = _call("constrained_dynamics_keep" + suffix, q_value, v, x,
                                      wrenches, references, guess, ctx.contacts, ctx.settings,
                                      *ctx.native)
            else:
                y, lam, *kept = _call("impulse_dynamics_keep" + suffix, q_value, v, guess,
                                      ctx.contacts, ctx.settings, restitution, *ctx.native)
        else:
            kept = []
            y, lam = _call("constrained_dynamics", q_value, v, x, wrenches, references, guess,
                           ctx.contacts, ctx.settings, restitution, first, *ctx.native)
        # Kept-factor backward uses the solved forces `lam`; non-kept backward and JVP pass the
        # original `guess` (None for cold starts) to preserve exact cold/warm-start semantics.
        ctx.save_for_backward(q_value, v, x, wrenches, references, lam if ctx.kept else guess,
                              *kept)
        ctx.save_for_forward(q_value, v, x, wrenches, references, guess)
        return y, lam

    @staticmethod
    def backward(ctx, grad_y, grad_lambda):
        torch = _require_torch()
        q_value, v, x, wrenches, references, forces, *kept = ctx.saved_tensors
        if ctx.kept and not ctx.first:
            name = "impulse_dynamics_vjp_kept" + ("_cuda" if q_value.is_cuda else "")
            q_bar, v_bar = _call(name, q_value, v, *kept, forces, _tangent(torch, grad_y, v),
                                 grad_lambda, ctx.contacts, ctx.settings, ctx.restitution,
                                 *ctx.native)
            x_bar = None
        elif ctx.kept:
            y_bar = _tangent(torch, grad_y, v)
            if q_value.is_cuda:
                q_bar, v_bar, x_bar = _call("constrained_dynamics_vjp_kept_cuda", q_value, v, x,
                                            wrenches, references, *kept, forces, y_bar,
                                            grad_lambda, ctx.contacts, ctx.settings, *ctx.native)
            else:
                q_bar, v_bar, x_bar = _call("constrained_dynamics_vjp_kept", q_value, v, wrenches,
                                            references, *kept, forces, y_bar,
                                            grad_lambda, ctx.contacts, ctx.settings, *ctx.native)
        else:
            q_bar, v_bar, x_bar = _call("constrained_dynamics_vjp", q_value, v, x, wrenches,
                                        references, forces, _tangent(torch, grad_y, v),
                                        grad_lambda, ctx.contacts, ctx.settings, ctx.restitution,
                                        ctx.first, *ctx.native)
        wrench_bar = None
        if ctx.first and wrenches is not None and ctx.needs_input_grad[4]:
            wrench_bar = _wrench_cotangent(ctx, q_value, x_bar, 1.0)
        return (None, q_bar, v_bar, x_bar if ctx.first else None, wrench_bar,
                None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dwrenches, *_):
        torch = _require_torch()
        q_value, v, x, wrenches, references, forces = ctx.saved_tensors
        _, _, dy, dlam = _call("constrained_dynamics_jvp", q_value, v, x, wrenches, references,
                               forces, _tangent(torch, dq, v), _tangent(torch, dv, v),
                               _tangent(torch, dx, x), _optional_tangent(torch, dwrenches, wrenches),
                               ctx.contacts, ctx.settings, ctx.restitution, ctx.first, *ctx.native)
        return dy, dlam


def _constraint_guess(torch, contacts, guess, like, name):
    """The warm start's forces, (batch, force_dimension), a constant on `like`'s device."""
    if guess is None:
        return None
    if not torch.is_tensor(guess):
        guess = torch.as_tensor(guess)
    shape = (like.shape[0], _contact_layout(contacts)[0])
    if tuple(guess.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}; got {tuple(guess.shape)}")
    return guess.detach().to(dtype=like.dtype, device=like.device).contiguous()


def _constrained_dynamics(model, q, v, x, contacts, settings, references, restitution, first,
                          threads, threads_per_block, workspace, guess=None, wrenches=None):
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, x, contacts, threads,
                                               threads_per_block, workspace,
                                               "tau" if first else "v")
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, guess, v,
                              "lambda_guess" if first else "impulse_guess")
    wrenches = _external_wrenches(torch, model, wrenches, v)
    tracked = (v, x, *(() if wrenches is None else (wrenches,))) if first else (v,)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, dq, dv = unpacked[1].primal, tans[0], tans[1]
        if first:
            x_primal, dx = unpacked[2].primal, tans[2]
            w_primal = unpacked[3].primal if wrenches is not None else None
            dw = tans[3] if wrenches is not None else None
        else:
            x_primal, dx, w_primal, dw = v_primal, dv, None, None
        y, lam, dy, dlam = _call("constrained_dynamics_jvp", q_primal, v_primal, x_primal, w_primal,
                                 references, guess, dq, dv, dx, dw, _handle(contacts),
                                 _handle(settings), restitution, first, _handle(model),
                                 _handle(spec))
        return _forward_ad.make_dual(y, dy), _forward_ad.make_dual(lam, dlam)
    return _get_function(torch, _ConstrainedDynamicsImpl).apply(
        q_value, q_carrier, v, x, wrenches, model, contacts, settings, references, restitution,
        spec, first, guess)


def constrained_aba(model: Any, contacts: Any, q: Any, v: Any, tau: Any, *, settings: Any = None,
                    references: Any = None, lambda_guess: Any = None, external_forces: Any = None,
                    mass: Any = None, com: Any = None, inertia_com: Any = None,
                    inertial_params: Any = None, placements: Any = None, gravity: Any = None,
                    armature: Any = None, damping: Any = None, friction: Any = None,
                    friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
                    workspace: Any = None, tangent_group: "int | None" = None):
    """The forward dynamics under contacts: (a, lambda), (batch, nv) and (batch, force_dimension),
    with M a + h - Jc^T lambda = tau and contact_acceleration(a) (plus the Baumgarte terms of
    `settings`, an `articulus.ConstraintSettings`) zero. `references` ((batch, 7 * contacts): per
    contact a unit quaternion w, x, y, z and a position, as a free-flyer configuration) are the
    placements of the Kp term, constants for the derivatives. Differentiable in (q, v, tau),
    external_forces, and optional model parameters (see `aba`), forward and reverse mode."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_constrained(
            model, q, v, tau, contacts, settings, references, 0.0, True, lambda_guess,
            external_forces, mass, com, inertia_com, inertial_params, placements, gravity,
            armature, damping, friction, friction_velocity, threads, threads_per_block, workspace,
            tangent_group)
    if tangent_group > 1:
        return _constrained_aba_group(
            _require_torch(), model, contacts, q, v, tau, settings, references, lambda_guess,
            external_forces, threads, threads_per_block, workspace, tangent_group)
    return _constrained_dynamics(model, q, v, tau, contacts, settings, references, 0.0, True,
                                 threads, threads_per_block, workspace, lambda_guess,
                                 external_forces)


def impulse_dynamics(model: Any, contacts: Any, q: Any, v: Any, *, restitution: float = 0.0,
                     settings: Any = None, impulse_guess: Any = None, mass: Any = None,
                     com: Any = None, inertia_com: Any = None, inertial_params: Any = None,
                     placements: Any = None, gravity: Any = None, armature: Any = None,
                     damping: Any = None, friction: Any = None, friction_velocity: Any = None,
                     threads: int = 0, threads_per_block: int = 0, workspace: Any = None,
                     tangent_group: "int | None" = None):
    """The velocities after an impact and the impulses: (v_plus, impulse), with
    M (v_plus - v) = Jc^T impulse and Jc v_plus = -restitution Jc v. Differentiable in (q, v)
    and optional model parameters (inertias, placements, armature; see `aba`), forward and
    reverse mode."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_constrained(
            model, q, v, v, contacts, settings, None, float(restitution), False, impulse_guess,
            None, mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _impulse_dynamics_group(
            _require_torch(), model, contacts, q, v, float(restitution), settings, impulse_guess,
            threads, threads_per_block, workspace, tangent_group)
    return _constrained_dynamics(model, q, v, v, contacts, settings, None, float(restitution),
                                 False, threads, threads_per_block, workspace, impulse_guess)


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


@_tracks_parameters
class _StepImpl:
    """step: forces are the given contact forces (None without contacts), wrenches the body-local
    external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.dt = _handle(contacts), dt
        # The step keeps its ABA's factorization for the backward (see _step_keep and
        # _step_keep_cuda).
        ctx.kept = ((("step_keep_cuda", "step_vjp_kept_cuda") if q_value.is_cuda
                     else ("step_keep", "step_vjp_kept"))
                    if _KEEP_FORWARD_STATE and any(ctx.needs_input_grad) else None)
        if ctx.kept:
            q_next, v_next, *kept = _call(ctx.kept[0], q_value, v, tau, forces, wrenches,
                                          ctx.contacts, dt, *ctx.native)
        else:
            kept = []
            q_next, v_next = _call("step", q_value, v, tau, forces, wrenches, ctx.contacts, dt,
                                   *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, v_next, *kept)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v):
        q_value, v, tau, forces, wrenches, v_next, *kept = ctx.saved_tensors
        if ctx.kept:
            q_bar, v_bar, tau_bar, forces_bar = _call(
                ctx.kept[1], q_value, v, tau, forces, wrenches, *kept, v_next, grad_carrier,
                grad_v, ctx.contacts, ctx.dt, *ctx.native)
        else:
            q_bar, v_bar, tau_bar, forces_bar = _call(
                "step_vjp", q_value, v, tau, forces, wrenches, v_next, grad_carrier, grad_v,
                ctx.contacts, ctx.dt, *ctx.native)
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(ctx, q_value, tau_bar, 1.0)
        return (None, q_bar, v_bar, tau_bar, None if forces is None else forces_bar, wrench_bar,
                None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches = ctx.saved_tensors
        _, _, dq_next, dv_next = _call(
            "step_jvp", q_value, v, tau, forces, wrenches, _tangent(torch, dq, v),
            _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, dforces, forces),
            _optional_tangent(torch, dwrenches, wrenches), ctx.contacts, ctx.dt, *ctx.native)
        return None, dq_next, dv_next


@_tracks_parameters
class _ConstrainedStepImpl:
    """constrained_step: forces are the applied forces (None without them), wrenches the
    body-local external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings,
                references, guess, applied, dt, spec):
        _bind(ctx, model, spec, contacts, settings, applied)
        ctx.contacts, ctx.settings, ctx.applied = _handle(contacts), _handle(settings), _handle(applied)
        ctx.dt = dt
        # As constrained_aba's: both solvers keep their factors for the backward (except recursive
        # warm starts, which re-solve with the original guess for exact delta_lambda).
        ctx.kept = _KEEP_FORWARD_STATE and any(ctx.needs_input_grad) and (
            guess is None or not _recursive(settings))
        kept = []
        if ctx.kept:
            suffix = "_cuda" if q_value.is_cuda else ""
            q_next, v_next, lam, *kept = _call(
                "constrained_step_keep" + suffix, q_value, v, tau, forces, wrenches, references,
                guess, ctx.contacts, ctx.settings, ctx.applied, dt, *ctx.native)
        else:
            q_next, v_next, lam = _call("constrained_step", q_value, v, tau, forces, wrenches,
                                        references, guess, ctx.contacts, ctx.settings,
                                        ctx.applied, dt, *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, references,
                              lam if ctx.kept else guess, v_next, *kept)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches, references, guess)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next, lam

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v, grad_lambda):
        q_value, v, tau, forces, wrenches, references, lam, v_next, *kept = ctx.saved_tensors
        if ctx.kept and q_value.is_cuda:
            q_bar, v_bar, tau_bar, forces_bar = _call(
                "constrained_step_vjp_kept_cuda", q_value, v, tau, forces, wrenches,
                references, *kept, lam, v_next, grad_carrier, grad_v, grad_lambda,
                ctx.contacts, ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        elif ctx.kept:
            q_bar, v_bar, tau_bar, forces_bar = _call(
                "constrained_step_vjp_kept", q_value, v, forces, wrenches, references, *kept,
                lam, v_next, grad_carrier, grad_v, grad_lambda, ctx.contacts,
                ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        else:
            q_bar, v_bar, tau_bar, forces_bar = _call(
                "constrained_step_vjp", q_value, v, tau, forces, wrenches, references,
                lam, v_next, grad_carrier, grad_v, grad_lambda, ctx.contacts,
                ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(ctx, q_value, tau_bar, 1.0)
        return (None, q_bar, v_bar, tau_bar, None if forces is None else forces_bar, wrench_bar,
                None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches, references, lam = ctx.saved_tensors
        _, _, _, dq_next, dv_next, dlam = _call(
            "constrained_step_jvp", q_value, v, tau, forces, wrenches, references, lam,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, dforces, forces),
            _optional_tangent(torch, dwrenches, wrenches), ctx.contacts, ctx.settings,
            ctx.applied, ctx.dt, *ctx.native)
        return None, dq_next, dv_next, dlam


def _step_dt(dt) -> float:
    dt = float(dt)
    if not math.isfinite(dt):
        raise ValueError("dt must be finite")
    return dt


def step(model: Any, q: Any, v: Any, tau: Any, dt: float, *, external_forces: Any = None,
         contacts: Any = None, contact_forces: Any = None, mass: Any = None, com: Any = None,
         inertia_com: Any = None, inertial_params: Any = None, placements: Any = None,
         gravity: Any = None, armature: Any = None, damping: Any = None, friction: Any = None,
         friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
         workspace: Any = None, tangent_group: "int | None" = None):
    """One semi-implicit Euler step of the forward dynamics, as one autograd node:
    v_next = v + dt aba(q, v, tau) and q_next = integrate(q, v_next, dt) (the floating base on
    SE(3), every joint on its own group). -> (q_next, v_next): q_next is a `Configuration` when
    `q` is one (`q_next.blocks()` gives its blocks), else a `(batch, nv)` tensor. Differentiable
    in q, v, tau, forces, and optional model parameters (see `aba`), forward and reverse mode."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    torch = _require_torch()
    dt = _step_dt(dt)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_step(
            model, q, v, tau, dt, external_forces, contacts, contact_forces,
            mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _step_jvp_group(torch, model, q, v, tau, dt, contacts, contact_forces,
                               external_forces, threads, threads_per_block, workspace,
                               tangent_group)
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    extra = [t for t in (forces, wrenches) if t is not None]
    unpacked = _forward_only(torch, q_carrier, (v, tau, *extra))
    if unpacked:
        dq, dv, dtau, *rest = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 0
        f_primal = unpacked[3 + idx].primal if forces is not None else None
        df = rest[idx] if forces is not None else None
        if forces is not None:
            idx += 1
        w_primal = unpacked[3 + idx].primal if wrenches is not None else None
        dw = rest[idx] if wrenches is not None else None
        q_next, v_next, dq_next, dv_next = _call(
            "step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal, dq, dv, dtau, df, dw,
            _handle(contacts), dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return _step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next)
    value, carrier, v_next = _get_function(torch, _StepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, spec)
    return _step_result(model, q, value, carrier), v_next


def constrained_step(model: Any, contacts: Any, q: Any, v: Any, tau: Any, dt: float, *,
                     settings: Any = None, references: Any = None, lambda_guess: Any = None,
                     external_forces: Any = None, applied: Any = None, applied_forces: Any = None,
                     mass: Any = None, com: Any = None, inertia_com: Any = None,
                     inertial_params: Any = None, placements: Any = None, gravity: Any = None,
                     armature: Any = None, damping: Any = None, friction: Any = None,
                     friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
                     workspace: Any = None, tangent_group: "int | None" = None):
    """One semi-implicit Euler step of the constrained dynamics, as one autograd node:
    (a, lambda) = constrained_aba(q, v, tau + J_a^T f_a; external_forces), v_next = v + dt a and
    q_next = integrate(q, v_next, dt). -> (q_next, v_next, lambda). Differentiable in q, v, tau,
    forces, and optional model parameters (see `aba`), forward and reverse mode."""
    if applied is None and applied_forces is not None:
        raise ValueError("applied_forces needs applied=")
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    dt = _step_dt(dt)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_constrained_step(
            model, contacts, q, v, tau, dt, settings, references, lambda_guess, external_forces,
            applied, applied_forces, mass, com, inertia_com, inertial_params, placements, gravity,
            armature, damping, friction, friction_velocity, threads, threads_per_block, workspace,
            tangent_group)
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    forces = None if applied is None else _contact_forces(torch, applied, applied_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    if tangent_group > 1:
        return _constrained_step_group(
            torch, model, contacts, q, q_value, q_carrier, v, tau, references, guess, forces,
            applied, wrenches, settings, dt, spec, threads, threads_per_block, workspace,
            tangent_group)
    extra = [t for t in (forces, wrenches) if t is not None]
    unpacked = _forward_only(torch, q_carrier, (v, tau, *extra))
    if unpacked:
        dq, dv, dtau, *rest = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 0
        f_primal = unpacked[3 + idx].primal if forces is not None else None
        df = rest[idx] if forces is not None else None
        if forces is not None:
            idx += 1
        w_primal = unpacked[3 + idx].primal if wrenches is not None else None
        dw = rest[idx] if wrenches is not None else None
        q_next, v_next, lam, dq_next, dv_next, dlam = _call(
            "constrained_step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal,
            references, guess, dq, dv, dtau, df, dw, _handle(contacts), _handle(settings),
            _handle(applied), dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return (_step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next),
                _forward_ad.make_dual(lam, dlam))
    value, carrier, v_next, lam = _get_function(torch, _ConstrainedStepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings, references,
        guess, applied, dt, spec)
    return _step_result(model, q, value, carrier), v_next, lam


# ---- integrate, difference, interpolate --------------------------------------------------------
# q is (value, carrier) as for the dynamics: the natives read the (batch, nq) value, and the
# configuration tangents and cotangents are (batch, nv), each joint's body tangent. The outputs
# that are configurations come back as (value, carrier) like step's q_next.
_Q = _like(0)


@_native("integrate(Tensor q, Tensor v, float dt, int model, int spec) -> Tensor", _shaped(_Q))
def _integrate(q, v, dt, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        return _cuda.integrate_cuda(batch, q.contiguous(), v.contiguous(), dt, stream=_stream(v))
    return _from_host(_batch.integrate(batch, _host_array(q), _host_array(v), dt), v)


@_native("integrate_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, float dt, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_Q, _like(1)))
def _integrate_jvp(q, v, dq, dv, dt, model, spec):
    """(q_next, dq_next), dq_next tangent-shaped (batch, nv)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        return _cuda.integrate_jvp_cuda(batch, q.contiguous(), v.contiguous(), dt,
                                        dq.contiguous(), dv.contiguous(), stream=_stream(v))
    q_next, dq_next = _batch.integrate_jvp(
        batch, _host_array(q), _host_array(v), dt, _host_array(dq), _host_array(dv))
    return _from_host(q_next, v), _from_host(dq_next, v)


@_native("integrate_vjp(Tensor q, Tensor v, Tensor q_next_bar, float dt, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_like(1), _like(1)))
def _integrate_vjp(q, v, q_next_bar, dt, model, spec):
    """(q_bar, v_bar), both (batch, nv)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        return _cuda.integrate_vjp_cuda(batch, q.contiguous(), v.contiguous(), dt,
                                        q_next_bar.contiguous(), stream=_stream(v))
    q_bar, v_bar = _batch.integrate_vjp(batch, _host_array(q), _host_array(v), dt,
                                        _host_array(q_next_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v)


@_native("difference(Tensor q0, Tensor q1, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _difference(q0, q1, model, spec):
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.difference_cuda(batch, q0.contiguous(), q1.contiguous(), stream=_stream(q0))
    return _from_host(_batch.difference(batch, _host_array(q0), _host_array(q1)), q0)


@_native("difference_jvp(Tensor q0, Tensor q1, Tensor dq0, Tensor dq1, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_like(2), _like(2)))
def _difference_jvp(q0, q1, dq0, dq1, model, spec):
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.difference_jvp_cuda(batch, q0.contiguous(), q1.contiguous(),
                                         dq0.contiguous(), dq1.contiguous(),
                                         stream=_stream(q0))
    val, tan = _batch.difference_jvp(
        batch, _host_array(q0), _host_array(q1), _host_array(dq0), _host_array(dq1))
    return _from_host(val, q0), _from_host(tan, q0)


@_native("difference_vjp(Tensor q0, Tensor q1, Tensor v_bar, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_like(2), _like(2)))
def _difference_vjp(q0, q1, v_bar, model, spec):
    """(q0_bar, q1_bar), both (batch, nv)."""
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.difference_vjp_cuda(batch, q0.contiguous(), q1.contiguous(),
                                         v_bar.contiguous(), stream=_stream(q0))
    q0_bar, q1_bar = _batch.difference_vjp(
        batch, _host_array(q0), _host_array(q1), _host_array(v_bar))
    return _from_host(q0_bar, q0), _from_host(q1_bar, q0)


# alpha (and its tangent) is a 0-dim tensor, read on the host by the native: shared by the batch,
# as by the backends, and an input like any other to autograd and torch.compile.
@_native("interpolate(Tensor q0, Tensor q1, Tensor alpha, int model, int spec) -> Tensor",
         _shaped(_Q))
def _interpolate(q0, q1, alpha, model, spec):
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.interpolate_cuda(batch, q0.contiguous(), q1.contiguous(), float(alpha),
                                      stream=_stream(q0))
    return _from_host(_batch.interpolate(
        batch, _host_array(q0), _host_array(q1), float(alpha)), q0)


@_native("interpolate_jvp(Tensor q0, Tensor q1, Tensor alpha, Tensor dq0, Tensor dq1, "
         "Tensor dalpha, int model, int spec) -> (Tensor, Tensor)", _shaped(_Q, _like(3)))
def _interpolate_jvp(q0, q1, alpha, dq0, dq1, dalpha, model, spec):
    """(q, dq), dq tangent-shaped (batch, nv)."""
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.interpolate_jvp_cuda(batch, q0.contiguous(), q1.contiguous(), float(alpha),
                                          dq0.contiguous(), dq1.contiguous(), float(dalpha),
                                          stream=_stream(q0))
    val, tan = _batch.interpolate_jvp(
        batch, _host_array(q0), _host_array(q1), float(alpha), _host_array(dq0),
        _host_array(dq1), float(dalpha))
    return _from_host(val, q0), _from_host(tan, q0)


@_native("interpolate_vjp(Tensor q0, Tensor q1, Tensor alpha, Tensor q_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)",
         lambda q0, q1, alpha, q_bar, model, spec: (
             q_bar.new_empty(q_bar.shape), q_bar.new_empty(q_bar.shape),
             q_bar.new_empty(q_bar.shape[0])))
def _interpolate_vjp(q0, q1, alpha, q_bar, model, spec):
    """(q0_bar, q1_bar, alpha_bar): (batch, nv) twice and each robot's cotangent of alpha,
    (batch,)."""
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        q0_bar, q1_bar, alpha_bar = _cuda.interpolate_vjp_cuda(
            batch, q0.contiguous(), q1.contiguous(), float(alpha), q_bar.contiguous(),
            stream=_stream(q0))
        return q0_bar, q1_bar, alpha_bar.reshape(-1)
    q0_bar, q1_bar, alpha_bar = _batch.interpolate_vjp(
        batch, _host_array(q0), _host_array(q1), float(alpha), _host_array(q_bar))
    return _from_host(q0_bar, q0), _from_host(q1_bar, q0), _from_host(alpha_bar, q0)


class _IntegrateImpl:
    """integrate: (q, v) -> q_next = q Exp(v dt), dt a constant."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, model, dt, spec):
        _bind(ctx, model, spec)
        ctx.dt = dt
        q_next = _call("integrate", q_value, v, dt, *ctx.native)
        ctx.save_for_backward(q_value, v)
        ctx.save_for_forward(q_value, v)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next)

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier):
        q_value, v = ctx.saved_tensors
        q_bar, v_bar = _call("integrate_vjp", q_value, v, grad_carrier, ctx.dt, *ctx.native)
        return None, q_bar, v_bar, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, *_):
        torch = _require_torch()
        q_value, v = ctx.saved_tensors
        return None, _call("integrate_jvp", q_value, v, _tangent(torch, dq, v),
                           _tangent(torch, dv, v), ctx.dt, *ctx.native)[1]


class _DifferenceImpl:
    """difference: (q0, q1) -> Log(q0^-1 q1), each joint's body tangent."""

    @staticmethod
    def forward(ctx, q0_value, q0_carrier, q1_value, q1_carrier, model, spec):
        _bind(ctx, model, spec)
        ctx.save_for_backward(q0_value, q1_value)
        ctx.save_for_forward(q0_value, q1_value)
        return _call("difference", q0_value, q1_value, *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q0_value, q1_value = ctx.saved_tensors
        q0_bar, q1_bar = _call("difference_vjp", q0_value, q1_value, grad, *ctx.native)
        return None, q0_bar, None, q1_bar, None, None

    @staticmethod
    def jvp(ctx, _q0_value, dq0, _q1_value, dq1, *_):
        torch = _require_torch()
        q0_value, q1_value = ctx.saved_tensors
        like = q0_value.new_empty(q0_value.shape[0], _model_layout(ctx.objects[0]).nv)
        return _call("difference_jvp", q0_value, q1_value, _tangent(torch, dq0, like),
                     _tangent(torch, dq1, like), *ctx.native)[1]


class _InterpolateImpl:
    """interpolate: (q0, q1, alpha) -> q0 Exp(alpha Log(q0^-1 q1)), alpha a 0-dim tensor."""

    @staticmethod
    def forward(ctx, q0_value, q0_carrier, q1_value, q1_carrier, alpha, model, spec):
        _bind(ctx, model, spec)
        q = _call("interpolate", q0_value, q1_value, alpha, *ctx.native)
        ctx.save_for_backward(q0_value, q1_value, alpha)
        ctx.save_for_forward(q0_value, q1_value, alpha)
        ctx.mark_non_differentiable(q)
        return q, _step_carrier(_require_torch(), model, q)

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier):
        q0_value, q1_value, alpha = ctx.saved_tensors
        q0_bar, q1_bar, alpha_bar = _call("interpolate_vjp", q0_value, q1_value, alpha,
                                          grad_carrier, *ctx.native)
        alpha_grad = alpha_bar.sum().to(alpha) if ctx.needs_input_grad[4] else None
        return None, q0_bar, None, q1_bar, alpha_grad, None, None

    @staticmethod
    def jvp(ctx, _q0_value, dq0, _q1_value, dq1, dalpha, *_):
        torch = _require_torch()
        q0_value, q1_value, alpha = ctx.saved_tensors
        like = q0_value.new_empty(q0_value.shape[0], _model_layout(ctx.objects[0]).nv)
        return None, _call("interpolate_jvp", q0_value, q1_value, alpha,
                           _tangent(torch, dq0, like), _tangent(torch, dq1, like),
                           _tangent(torch, dalpha, alpha), *ctx.native)[1]


def _configuration_pair(model, q0, q1, threads, threads_per_block, workspace):
    """(q0_value, q0_carrier, q1_value, q1_carrier, spec) of a call on two configurations."""
    q0_value, q0_carrier, spec = _q_and_spec(model, q0, threads, threads_per_block, workspace)
    q1_value, q1_carrier = _resolve_q(model, q1)
    if q1_value.shape != q0_value.shape:
        raise ValueError(f"q0 and q1 must have the same shape; got {tuple(q0_value.shape)} and "
                         f"{tuple(q1_value.shape)}")
    return q0_value, q0_carrier, q1_value, q1_carrier, spec


def integrate(model: Any, q: Any, v: Any, dt: float = 1.0, *, threads: int = 0,
              threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """q integrated along v for a time dt on the manifold, q_next = q Exp(v dt) (each joint on its
    own group, the floating base on SE(3)), as one autograd node: the configuration update of a
    custom integrator. -> a `Configuration` when `q` is one, else a `(batch, nv)` tensor, as for
    `step`. Differentiable in q and v, forward and reverse mode; `dt` is a constant."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    dt = _step_dt(dt)
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    _check_state(torch, v, "v", _model_layout(model).nv, q_value)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v,), "integrate")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            out = integrate(model, q_lead, v_primal, dt, threads=threads,
                            threads_per_block=threads_per_block, workspace=workspace,
                            tangent_group=1)
            q_out = out.assemble().repeat_interleave(tangent_group, dim=0) if isinstance(
                out, Configuration) else out.repeat_interleave(tangent_group, dim=0)
            return _step_result(model, q, q_out, _step_carrier(torch, model, q_out))
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        if not q_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            q_next, dq_next = _batch.integrate_jvp(
                batch, _host_array(q_primal), _host_array(v_primal), dt, _host_array(dq),
                _host_array(dv), tangent_group=tangent_group)
            q_next = _from_host(q_next, q_primal).repeat_interleave(tangent_group, dim=0)
            dq_next = _from_host(dq_next, q_primal)
        else:
            q_next, dq_next = _call(
                "integrate_jvp", _forward_ad.unpack_dual(q_value).primal, unpacked[1].primal,
                dq, dv, dt, _handle(model), _handle(threads_per_block))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return _step_result(model, q, q_next, carrier)
    unpacked = _forward_only(torch, q_carrier, (v,))
    if unpacked:
        dq, dv = _tangents(torch, unpacked)
        q_next, dq_next = _call("integrate_jvp", _forward_ad.unpack_dual(q_value).primal,
                                unpacked[1].primal, dq, dv, dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return _step_result(model, q, q_next, carrier)
    value, carrier = _get_function(torch, _IntegrateImpl).apply(q_value, q_carrier, v, model, dt,
                                                                spec)
    return _step_result(model, q, value, carrier)


def difference(model: Any, q0: Any, q1: Any, *, threads: int = 0, threads_per_block: int = 0,
               workspace: Any = None, tangent_group: "int | None" = None):
    """The tangent v = Log(q0^-1 q1) with integrate(q0, v, 1) = q1, a `(batch, nv)` tensor in the
    layout of the velocities: the residual of IK and trajectory-optimization costs. Differentiable
    in both configurations, forward and reverse mode (each a `Configuration`, or a plain tensor as
    for `aba`)."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q0_value, q0_carrier, q1_value, q1_carrier, spec = _configuration_pair(
        model, q0, q1, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q0_carrier, (q1_carrier,), "difference")
        q0_primal = _lead_primal(_forward_ad.unpack_dual(q0_value).primal, tangent_group)
        q1_primal = _lead_primal(_forward_ad.unpack_dual(q1_value).primal, tangent_group)
        if all_none:
            q0_lead = _step_result(
                model, q0, q0_primal, _lead_primal(unpacked[0].primal, tangent_group))
            q1_lead = _step_result(
                model, q1, q1_primal, _lead_primal(unpacked[1].primal, tangent_group))
            v = difference(model, q0_lead, q1_lead, threads=threads,
                           threads_per_block=threads_per_block, workspace=workspace,
                           tangent_group=1)
            return v.repeat_interleave(tangent_group, dim=0)
        dq0 = _group_tangent(torch, unpacked[0])
        dq1 = _group_tangent(torch, unpacked[1])
        if not q0_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q0_primal)
            val, tan = _batch.difference_jvp(
                batch, _host_array(q0_primal), _host_array(q1_primal), _host_array(dq0),
                _host_array(dq1), tangent_group=tangent_group)
            val = _from_host(val, q0_primal).repeat_interleave(tangent_group, dim=0)
            tan = _from_host(tan, q0_primal)
        else:
            val, tan = _call(
                "difference_jvp", _forward_ad.unpack_dual(q0_value).primal,
                _forward_ad.unpack_dual(q1_value).primal, dq0, dq1,
                _handle(model), _handle(threads_per_block))
        return _forward_ad.make_dual(val, tan)
    unpacked = _forward_only(torch, q0_carrier, (q1_carrier,))
    if unpacked:
        dq0, dq1 = _tangents(torch, unpacked)
        val, tan = _call("difference_jvp", _forward_ad.unpack_dual(q0_value).primal,
                         _forward_ad.unpack_dual(q1_value).primal, dq0, dq1,
                         _handle(model), _handle(spec))
        return _forward_ad.make_dual(val, tan)
    return _get_function(torch, _DifferenceImpl).apply(q0_value, q0_carrier, q1_value,
                                                       q1_carrier, model, spec)


def interpolate(model: Any, q0: Any, q1: Any, alpha: Any, *, threads: int = 0,
                threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """The configuration a fraction alpha of the way from q0 to q1 along the geodesic,
    q0 Exp(alpha Log(q0^-1 q1)) (alpha outside [0, 1] extrapolates), as for `integrate`.
    `alpha` is a float or a 0-dim tensor shared by the batch; differentiable in q0, q1 and a
    tensor alpha (its gradient sums over the batch), forward and reverse mode. A CUDA `alpha`
    is read on the host."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q0_value, q0_carrier, q1_value, q1_carrier, spec = _configuration_pair(
        model, q0, q1, threads, threads_per_block, workspace)
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.tensor(float(alpha), dtype=q0_value.dtype)
    if alpha.numel() != 1:
        raise ValueError(f"alpha must be a number or a 0-dim tensor; got shape "
                         f"{tuple(alpha.shape)}")
    alpha = alpha.reshape(())
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q0_carrier, (q1_carrier, alpha), "interpolate")
        q0_primal = _lead_primal(_forward_ad.unpack_dual(q0_value).primal, tangent_group)
        q1_primal = _lead_primal(_forward_ad.unpack_dual(q1_value).primal, tangent_group)
        alpha_p = unpacked[2].primal
        if all_none:
            q0_lead = _step_result(
                model, q0, q0_primal, _lead_primal(unpacked[0].primal, tangent_group))
            q1_lead = _step_result(
                model, q1, q1_primal, _lead_primal(unpacked[1].primal, tangent_group))
            out = interpolate(model, q0_lead, q1_lead, alpha_p, threads=threads,
                              threads_per_block=threads_per_block, workspace=workspace,
                              tangent_group=1)
            q_out = out.assemble().repeat_interleave(tangent_group, dim=0) if isinstance(
                out, Configuration) else out.repeat_interleave(tangent_group, dim=0)
            return _step_result(model, q0, q_out, _step_carrier(torch, model, q_out))
        dq0 = _group_tangent(torch, unpacked[0])
        dq1 = _group_tangent(torch, unpacked[1])
        dalpha = _group_tangent(torch, unpacked[2])
        if not q0_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q0_primal)
            q_out, dq_out = _batch.interpolate_jvp(
                batch, _host_array(q0_primal), _host_array(q1_primal), float(alpha_p.item()),
                _host_array(dq0), _host_array(dq1), float(dalpha.item()),
                tangent_group=tangent_group)
            q_out = _from_host(q_out, q0_primal).repeat_interleave(tangent_group, dim=0)
            dq_out = _from_host(dq_out, q0_primal)
        else:
            q_out, dq_out = _call(
                "interpolate_jvp", _forward_ad.unpack_dual(q0_value).primal,
                _forward_ad.unpack_dual(q1_value).primal, alpha_p, dq0, dq1, dalpha,
                _handle(model), _handle(threads_per_block))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_out), dq_out)
        return _step_result(model, q0, q_out, carrier)
    unpacked = _forward_only(torch, q0_carrier, (q1_carrier, alpha))
    if unpacked:
        dq0, dq1, dalpha = _tangents(torch, unpacked)
        q_out, dq_out = _call("interpolate_jvp", _forward_ad.unpack_dual(q0_value).primal,
                              _forward_ad.unpack_dual(q1_value).primal, unpacked[2].primal,
                              dq0, dq1, dalpha, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_out), dq_out)
        return _step_result(model, q0, q_out, carrier)
    value, carrier = _get_function(torch, _InterpolateImpl).apply(
        q0_value, q0_carrier, q1_value, q1_carrier, alpha, model, spec)
    return _step_result(model, q0, value, carrier)


def mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None, tangent_group: "int | None" = None):
    """M(q) @ x, differentiable in both q and x. `q` is a `Configuration`, or a plain
    `(batch, nv)` tensor if `model` has no `so3`/`se2`/`se3` joint. The device and
    `threads`/`threads_per_block`: see `aba`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _matvec_jvp_group(_require_torch(), "mass_matvec", model, q, x, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_dynamics(_MassMatvecImpl, model, q, (x,), threads, threads_per_block, workspace)


def inverse_mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 0,
                        threads_per_block: int = 0,
        workspace: Any = None, tangent_group: "int | None" = None):
    """M(q)^-1 @ x, differentiable in both q and x. `q` is a `Configuration`, or a plain
    `(batch, nv)` tensor if `model` has no `so3`/`se2`/`se3` joint. The device and
    `threads`/`threads_per_block`: see `aba`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _matvec_jvp_group(_require_torch(), "inverse_mass_matvec", model, q, x, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_dynamics(_InverseMassMatvecImpl, model, q, (x,), threads, threads_per_block, workspace)


# The batched products behind the differentiable ops below: the coordinate inputs and the 6-vector
# inputs of each native function, in order, and the last dimensions of its outputs ("nv", "6", or
# None for an energy's (batch,)). On CUDA they travel in the batch's own arrays: `x` and `a` share
# `a`, `dx` and `da` share `da`, and `y_bar` is `tau_bar`.
_PRODUCT_ARGUMENTS = {
    "nonlinear_effects": (("v",), (), ("nv",)),
    "nonlinear_effects_jvp": (("v", "dq", "dv"), (), ("nv", "nv")),
    "nonlinear_effects_vjp": (("v", "y_bar"), (), ("nv", "nv", "nv")),
    "generalized_gravity": ((), (), ("nv",)),
    "generalized_gravity_jvp": (("dq",), (), ("nv", "nv")),
    "generalized_gravity_vjp": (("y_bar",), (), ("nv", "nv")),
    "potential_energy": ((), (), (None,)),
    "potential_energy_vjp": ((), (), (None, "nv")),
    "kinetic_energy": (("v",), (), (None,)),
    "kinetic_energy_vjp": (("v",), (), (None, "nv", "nv")),
    "coriolis_matvec": (("v", "x"), (), ("nv",)),
    "coriolis_transpose_matvec": (("v", "x"), (), ("nv",)),
    "coriolis_matvec_jvp": (("v", "x", "dq", "dv", "dx"), (), ("nv", "nv")),
    "coriolis_transpose_matvec_jvp": (("v", "x", "dq", "dv", "dx"), (), ("nv", "nv")),
    "coriolis_matvec_vjp": (("v", "x", "y_bar"), (), ("nv", "nv", "nv", "nv")),
    "coriolis_transpose_matvec_vjp": (("v", "x", "y_bar"), (), ("nv", "nv", "nv", "nv")),
    "centroidal_momentum": (("v",), (), ("6",)),
    "centroidal_map_matvec": (("x",), (), ("6",)),
    "centroidal_map_transpose_matvec": ((), ("f",), ("nv",)),
    "centroidal_momentum_jvp": (("v", "dq", "dv"), (), ("6", "6")),
    "centroidal_map_matvec_jvp": (("x", "dq", "dx"), (), ("6", "6")),
    "centroidal_momentum_vjp": (("v",), ("h_bar",), ("nv", "nv", "6")),
    "centroidal_map_matvec_vjp": (("x",), ("h_bar",), ("nv", "nv", "6")),
    "centroidal_map_transpose_matvec_jvp": (("dq",), ("f", "df"), ("nv", "nv")),
    "centroidal_map_transpose_matvec_vjp": (("y_bar",), ("f",), ("nv", "nv", "6")),
    "centroidal_momentum_time_variation": (("v", "a"), (), ("6", "6")),
    "centroidal_momentum_time_variation_jvp": (("v", "a", "dq", "dv", "da"), (), ("6", "6")),
    "centroidal_momentum_time_variation_vjp": (("v", "a"), ("dh_bar",), ("nv", "nv", "nv", "6")),
    "centroidal_map_time_variation_matvec": (("v", "x"), (), ("6",)),
    "centroidal_map_time_variation_transpose_matvec": (("v",), ("f",), ("nv",)),
    "centroidal_map_time_variation_matvec_jvp": (("v", "x", "dq", "dv", "dx"), (), ("6", "6")),
    "centroidal_map_time_variation_matvec_vjp": (("v", "x"), ("h_bar",), ("nv", "nv", "nv", "6")),
    "centroidal_map_time_variation_transpose_matvec_jvp": (("v", "dq", "dv"), ("f", "df"),
                                                           ("nv", "nv")),
    "centroidal_map_time_variation_transpose_matvec_vjp": (("v", "y_bar"), ("f",),
                                                           ("nv", "nv", "nv", "6")),
}


def _product_native(name: str) -> None:
    """The native product `name`: (q, *coordinates, *vectors, model, spec, out) -> its outputs,
    into the pending out= of the public call with `out` on CUDA (see _with_out)."""
    coordinates, vectors, outputs = _PRODUCT_ARGUMENTS[name]
    keys = coordinates + vectors

    def run(q, *rest):
        arrays, (model, spec, out) = rest[:len(keys)], rest[len(keys):]
        batch = _call_workspace(model, spec, q)
        if not q.is_cuda:
            result = getattr(_batch, name)(
                batch, _host_array(q), *[np.ascontiguousarray(_host_array(array))
                                         for array in arrays])
            result = (tuple(_from_host(item, q) for item in result) if isinstance(result, tuple)
                      else _from_host(result, q))
        else:
            stream = _stream(q)
            state, tangents, cotangents = {}, {}, {}
            for key, value in zip(coordinates, arrays):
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
            _upload_state(batch, stream, q, tangents=tangents, cotangents=cotangents, **state)
            result = getattr(_cuda, f"{name}_cuda")(
                batch, *[array.contiguous() for array in arrays[len(coordinates):]], stream=stream,
                out=_take_out() if out else None)
        if outputs[0] is None:   # an energy: (batch,) on either device
            result = (result.reshape(-1) if len(outputs) == 1
                      else (result[0].reshape(-1), *result[1:]))
        return result

    def shape(q, *rest):
        nv = _OBJECTS[rest[len(keys)]].nv
        results = tuple(q.new_empty((q.shape[0],) if dims is None else
                                    (q.shape[0], nv if dims == "nv" else 6)) for dims in outputs)
        return results[0] if len(results) == 1 else results

    parameters = "".join(f", Tensor {key}" for key in keys)
    returns = "Tensor" if len(outputs) == 1 else "(" + ", ".join(["Tensor"] * len(outputs)) + ")"
    _native(f"{name}(Tensor q{parameters}, int model, int spec, bool out) -> {returns}", shape)(run)


for _name in _PRODUCT_ARGUMENTS:
    _product_native(_name)
del _name


def _centroidal_momentum_keep_shape(q, v, model, spec):
    """`centroidal_momentum_keep`'s outputs: h, and the kept array of 6 entries per robot and the
    parameter version (8 bytes)."""
    return v.new_empty((v.shape[0], 6)), v.new_empty((v.shape[0] * 6 + 8 // v.element_size(),))


@_native("centroidal_momentum_keep(Tensor q, Tensor v, int model, int spec) -> (Tensor, Tensor)",
         _centroidal_momentum_keep_shape)
def _centroidal_momentum_keep(q, v, model, spec):
    """`centroidal_momentum` on the CPU, also returning what `centroidal_momentum_vjp_kept` needs:
    the center of mass and its velocity, and the parameter version (as `_aba_keep`)."""
    h, kept = _batch._centroidal_momentum_keep_center(_call_workspace(model, spec, v),
                                                      _host_array(q), _host_array(v))
    return _from_host(h, v), _require_torch().from_numpy(kept)


@_native("centroidal_momentum_vjp_kept(Tensor q, Tensor v, Tensor kept, Tensor h_bar, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _centroidal_momentum_vjp_kept(q, v, kept, h_bar, model, spec):
    """`centroidal_momentum_vjp` on the CPU from what `centroidal_momentum_keep` returned for the
    same inputs (no composite center or momentum sweeps)."""
    q_bar, v_bar = _batch._centroidal_momentum_vjp_from_center(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host(kept),
        _host_array(h_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v)


def _centroidal_momentum_keep_cuda_shape(q, v, model, spec):
    torch = _require_torch()
    return (v.new_empty((v.shape[0], 6)), v.new_empty((v.shape[0] * 6,)),
            torch.empty((), dtype=torch.int64))


@_native("centroidal_momentum_keep_cuda(Tensor q, Tensor v, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _centroidal_momentum_keep_cuda_shape)
def _centroidal_momentum_keep_cuda(q, v, model, spec):
    """`centroidal_momentum` on CUDA, also returning the center of mass and its velocity on the
    device, and the parameter version on the host (as `_aba_keep_cuda`)."""
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    kept = v.new_empty((v.shape[0] * 6,))
    _upload_state(batch, stream, q, v=v)
    h = _cuda._centroidal_momentum_keep_center_cuda(batch, kept.data_ptr(), kept.numel(),
                                                    stream=stream)
    return h, kept, _require_torch().tensor(batch.parameter_version)


@_native("centroidal_momentum_vjp_kept_cuda(Tensor q, Tensor v, Tensor kept, Tensor version, "
         "Tensor h_bar, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _centroidal_momentum_vjp_kept_cuda(q, v, kept, version, h_bar, model, spec):
    """`centroidal_momentum_vjp` on CUDA from what `centroidal_momentum_keep_cuda` returned for the
    same inputs."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(h_bar, version, model, spec)
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    _upload_state(batch, stream, q, v=v)
    return _cuda._centroidal_momentum_vjp_from_center_cuda(
        batch, kept.data_ptr(), kept.numel(), h_bar.contiguous(), stream=stream)


def _centroidal_map_transpose_matvec_keep_shape(q, f, model, spec):
    nv = _OBJECTS[model].nv
    return f.new_empty((f.shape[0], nv)), f.new_empty((f.shape[0] * 6 + 8 // f.element_size(),))


def _centroidal_map_transpose_matvec_vjp_shape(q, f, *rest):
    nv = _OBJECTS[rest[-2]].nv
    return f.new_empty((f.shape[0], nv)), f.new_empty((f.shape[0], 6))


@_native("centroidal_map_transpose_matvec_keep(Tensor q, Tensor f, int model, int spec) "
         "-> (Tensor, Tensor)", _centroidal_map_transpose_matvec_keep_shape)
def _centroidal_map_transpose_matvec_keep(q, f, model, spec):
    """`centroidal_map_transpose_matvec` on the CPU, also returning the center of mass, inverse
    mass, and parameter version."""
    y, kept = _batch._centroidal_map_transpose_matvec_keep_center(
        _call_workspace(model, spec, f), _host_array(q),
        np.ascontiguousarray(_host_array(f)))
    return _from_host(y, f), _require_torch().from_numpy(kept)


@_native("centroidal_map_transpose_matvec_vjp_kept(Tensor q, Tensor f, Tensor kept, Tensor y_bar, "
         "int model, int spec) -> (Tensor, Tensor)", _centroidal_map_transpose_matvec_vjp_shape)
def _centroidal_map_transpose_matvec_vjp_kept(q, f, kept, y_bar, model, spec):
    """`centroidal_map_transpose_matvec_vjp` on the CPU from what
    `centroidal_map_transpose_matvec_keep` returned for the same inputs."""
    q_bar, f_bar = _batch._centroidal_map_transpose_matvec_vjp_from_center(
        _call_workspace(model, spec, f), _host_array(q),
        np.ascontiguousarray(_host_array(f)), _host(kept), _host_array(y_bar))
    return _from_host(q_bar, f), _from_host(f_bar, f)


def _centroidal_map_transpose_matvec_keep_cuda_shape(q, f, model, spec):
    torch = _require_torch()
    nv = _OBJECTS[model].nv
    return (f.new_empty((f.shape[0], nv)), f.new_empty((f.shape[0] * 6,)),
            torch.empty((), dtype=torch.int64))


@_native("centroidal_map_transpose_matvec_keep_cuda(Tensor q, Tensor f, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _centroidal_map_transpose_matvec_keep_cuda_shape)
def _centroidal_map_transpose_matvec_keep_cuda(q, f, model, spec):
    """`centroidal_map_transpose_matvec` on CUDA, also returning the center of mass and inverse
    mass on the device, and the parameter version on the host."""
    batch = _call_workspace(model, spec, f)
    stream = _stream(f)
    kept = f.new_empty((f.shape[0] * 6,))
    _upload_state(batch, stream, q)
    y = _cuda._centroidal_map_transpose_matvec_keep_center_cuda(
        batch, f.contiguous(), kept.data_ptr(), kept.numel(), stream=stream)
    return y, kept, _require_torch().tensor(batch.parameter_version)


@_native("centroidal_map_transpose_matvec_vjp_kept_cuda(Tensor q, Tensor f, Tensor kept, "
         "Tensor version, Tensor y_bar, int model, int spec) -> (Tensor, Tensor)",
         _centroidal_map_transpose_matvec_vjp_shape)
def _centroidal_map_transpose_matvec_vjp_kept_cuda(q, f, kept, version, y_bar, model, spec):
    """`centroidal_map_transpose_matvec_vjp` on CUDA from what
    `centroidal_map_transpose_matvec_keep_cuda` returned for the same inputs."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)
    batch = _call_workspace(model, spec, f)
    stream = _stream(f)
    _upload_state(batch, stream, q, cotangents={"tau_bar": y_bar})
    return _cuda._centroidal_map_transpose_matvec_vjp_from_center_cuda(
        batch, kept.data_ptr(), kept.numel(), f.contiguous(), stream=stream)


def _centroidal_rate_keep_shape(q, v, a, model, spec):
    return v.new_empty((v.shape[0], 6)), v.new_empty((v.shape[0] * 6 + 8 // v.element_size(),))


@_native("centroidal_momentum_time_variation_keep(Tensor q, Tensor v, Tensor a, int model, "
         "int spec) -> (Tensor, Tensor)", _centroidal_rate_keep_shape)
def _centroidal_rate_keep(q, v, a, model, spec):
    """`centroidal_momentum_time_variation` (dh only) on the CPU, also returning (c, dl / M) and
    the parameter version."""
    dh, kept = _batch._centroidal_momentum_time_variation_keep_center(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host_array(a))
    return _from_host(dh, v), _require_torch().from_numpy(kept)


@_native("centroidal_momentum_time_variation_vjp_kept(Tensor q, Tensor v, Tensor a, Tensor kept, "
         "Tensor dh_bar, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _shaped(_NV, _NV, _NV))
def _centroidal_rate_vjp_kept(q, v, a, kept, dh_bar, model, spec):
    """`centroidal_momentum_time_variation_vjp` on the CPU from what
    `centroidal_momentum_time_variation_keep` returned."""
    q_bar, v_bar, a_bar = _batch._centroidal_momentum_time_variation_vjp_from_center(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host_array(a),
        _host(kept), _host_array(dh_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(a_bar, v)


def _centroidal_rate_keep_cuda_shape(q, v, a, model, spec):
    torch = _require_torch()
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1) + 6
    return (v.new_empty((v.shape[0], 6)), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("centroidal_momentum_time_variation_keep_cuda(Tensor q, Tensor v, Tensor a, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)", _centroidal_rate_keep_cuda_shape)
def _centroidal_rate_keep_cuda(q, v, a, model, spec):
    """`centroidal_momentum_time_variation` (dh only) on CUDA, also returning its per-body state
    and (c, dl / M) on the device, and parameter version on the host."""
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    entries = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], v.shape[0]) + v.shape[0] * 6
    kept = v.new_empty((entries,))
    _upload_state(batch, stream, q, v=v, a=a)
    dh = _cuda._centroidal_momentum_time_variation_keep_state_cuda(
        batch, kept.data_ptr(), kept.numel(), stream=stream)
    return dh, kept, _require_torch().tensor(batch.parameter_version)


@_native("centroidal_momentum_time_variation_vjp_kept_cuda(Tensor q, Tensor v, Tensor a, "
         "Tensor kept, Tensor version, Tensor dh_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _centroidal_rate_vjp_kept_cuda(q, v, a, kept, version, dh_bar, model, spec):
    """`centroidal_momentum_time_variation_vjp` on CUDA from what
    `centroidal_momentum_time_variation_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(dh_bar, version, model, spec)
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    _upload_state(batch, stream, q, v=v, a=a)
    return _cuda._centroidal_momentum_time_variation_vjp_from_state_cuda(
        batch, kept.data_ptr(), kept.numel(), dh_bar.contiguous(), stream=stream)


# ---- dense derivatives and the centroidal map ---------------------------------------------------
@_native("coriolis_matrix(Tensor q, Tensor v, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv", "nv")))
def _coriolis_matrix(q, v, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v)
        result = _cuda.coriolis_matrix_cuda(batch, stream=stream)
    else:
        result = _from_host(_batch.coriolis_matrix(batch, _host_array(q),
                                                                _host_array(v)), q)
    return result.reshape(q.shape[0], v.shape[1], v.shape[1])


@_native("coriolis_matrix_vjp(Tensor q, Tensor v, Tensor bar, int model, int spec) "
         "-> (Tensor, Tensor)", _model_shaped(3, _rows("nv"), _rows("nv")))
def _coriolis_matrix_vjp(q, v, bar, model, spec):
    return _dense_native(q, model, spec, "coriolis_matrix_vjp", v=v, bar=bar)


@_native("coriolis_matrix_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, int model, int spec) "
         "-> (Tensor, Tensor)", _model_shaped(4, _rows("nv", "nv"), _rows("nv", "nv")))
def _coriolis_matrix_jvp(q, v, dq, dv, model, spec):
    value, tangent = _dense_native(q, model, spec, "coriolis_matrix_jvp", v=v, dq=dq, dv=dv)
    shape = (q.shape[0], v.shape[1], v.shape[1])
    return value.reshape(shape), tangent.reshape(shape)


def _dense_native(q, model, spec, name, *, v=None, dq=None, dv=None, bar=None):
    """One dense derivative in a single native pass: the SIMD binding
    `{name}`, or on CUDA `{name}_cuda` after uploading q, v and the tangents. `bar` is
    the flat (batch, nv * nv) or (batch, nv * 6) cotangent."""
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        if bar is not None:
            bar = _host_array(bar.contiguous())
            bar = (bar.reshape(bar.shape[0], v.shape[1], v.shape[1])
                   if name.startswith("coriolis") else _columns_bar(bar, 6))
        arrays = [_host_array(value) for value in (v, dq, dv) if value is not None]
        result = getattr(_batch, name)(batch, _host_array(q), *arrays,
                                       *([] if bar is None else [bar]))
        return (tuple(_from_host(item, q) for item in result) if isinstance(result, tuple)
                else _from_host(result, q))
    stream = _stream(q)
    _upload_state(batch, stream, q, tangents={key: value for key, value in (("dq", dq), ("dv", dv))
                                              if value is not None},
                  **({} if v is None else {"v": v}))
    arguments = [bar.contiguous()] if bar is not None else []
    return getattr(_cuda, f"{name}_cuda")(batch, *arguments, stream=stream)


def _tangent_of(result):
    """The tangent of a native JVP's (primal, tangent)."""
    return result[1]


@_native("centroidal_map(Tensor q, Tensor? v, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv", 6)))
def _centroidal_map(q, v, model, spec):
    """A_G, or with `v` dA_G(q, v), as (batch, nv, 6): the native columns."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        if v is None:
            _upload_state(batch, stream, q)
            values = _cuda.centroidal_map_cuda(batch, stream=stream)
        else:
            _upload_state(batch, stream, q, v=v)
            values = _cuda.centroidal_map_time_variation_cuda(batch, stream=stream)
    elif v is None:
        values = _from_host(_batch.centroidal_map(batch, _host_array(q)), q)
    else:
        values = _from_host(_batch.centroidal_map_time_variation(
            batch, _host_array(q), np.ascontiguousarray(_host_array(v))), q)
    return values.reshape(q.shape[0], -1, 6)


@_native("centroidal_map_vjp(Tensor q, Tensor bar, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _centroidal_map_vjp(q, bar, model, spec):
    return _dense_native(q, model, spec, "centroidal_map_vjp", bar=bar)


@_native("centroidal_map_time_variation_vjp(Tensor q, Tensor v, Tensor bar, int model, int spec) "
         "-> (Tensor, Tensor)", _model_shaped(3, _rows("nv"), _rows("nv")))
def _centroidal_map_time_variation_vjp(q, v, bar, model, spec):
    return _dense_native(q, model, spec, "centroidal_map_time_variation_vjp", v=v, bar=bar)


@_native("centroidal_map_jvp(Tensor q, Tensor dq, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(2, _rows("nv", 6), _rows("nv", 6)))
def _centroidal_map_jvp(q, dq, model, spec):
    value, tangent = _dense_native(q, model, spec, "centroidal_map_jvp", dq=dq)
    shape = (q.shape[0], -1, 6)
    return value.reshape(shape), tangent.reshape(shape)


@_native("centroidal_map_time_variation_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, int model, "
         "int spec) -> (Tensor, Tensor)", _model_shaped(4, _rows("nv", 6), _rows("nv", 6)))
def _centroidal_map_time_variation_jvp(q, v, dq, dv, model, spec):
    value, rate = _dense_native(q, model, spec, "centroidal_map_time_variation_jvp", v=v,
                                dq=dq, dv=dv)
    shape = (q.shape[0], -1, 6)
    return value.reshape(shape), rate.reshape(shape)


_MAP_STATE = (_rows("nv", 6), _rows(6, 6), _rows(6))


def _map_state(q, values):
    """(A_G, I_G, h) as (batch, nv, 6), (batch, 6, 6) and (batch, 6) from the native arrays."""
    if not q.is_cuda:
        values = tuple(_from_host(value, q) for value in values)
    A, inertia, momentum = values
    return A.reshape(q.shape[0], -1, 6), inertia.reshape(q.shape[0], 6, 6), momentum


@_native("centroidal_map_state(Tensor q, Tensor v, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _model_shaped(2, *_MAP_STATE))
def _centroidal_map_state(q, v, model, spec):
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        return _map_state(q, _batch.centroidal_map(
            batch, _host_array(q), np.ascontiguousarray(_host_array(v))))
    stream = _stream(q)
    _upload_state(batch, stream, q, v=v)
    return _map_state(q, _cuda.centroidal_map_cuda(batch, velocity=True, stream=stream))


@_native("centroidal_map_state_vjp(Tensor q, Tensor v, Tensor map_bar, Tensor inertia_bar, "
         "Tensor momentum_bar, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(5, _rows("nv"), _rows("nv")))
def _centroidal_map_state_vjp(q, v, map_bar, inertia_bar, momentum_bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        q_bar, v_bar = _batch.centroidal_map_vjp(
            batch, _host_array(q), _columns_bar(_host_array(map_bar.contiguous()), 6),
            _host_array(v), inertia_bar=_host(inertia_bar.contiguous()).reshape(-1, 6, 6),
            momentum_bar=_host_array(momentum_bar.contiguous()))
        return _from_host(q_bar, q), _from_host(v_bar, q)
    stream = _stream(q)
    _upload_state(batch, stream, q, v=v)
    return _cuda.centroidal_map_vjp_cuda(batch, map_bar.contiguous(),
                                         inertia_bar=inertia_bar.contiguous(),
                                         momentum_bar=momentum_bar.contiguous(), stream=stream)


@_native("centroidal_map_state_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         _model_shaped(4, *_MAP_STATE, *_MAP_STATE))
def _centroidal_map_state_jvp(q, v, dq, dv, model, spec):
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        primal, tangent = _batch.centroidal_map_jvp(
            batch, _host_array(q), *[np.ascontiguousarray(_host_array(value))
                                     for value in (dq, v, dv)])
        return (*_map_state(q, primal), *_map_state(q, tangent))
    stream = _stream(q)
    _upload_state(batch, stream, q, v=v, tangents={"dq": dq, "dv": dv})
    primal, tangent = _cuda.centroidal_map_jvp_cuda(batch, velocity=True, stream=stream)
    return (*_map_state(q, primal), *_map_state(q, tangent))


# ---- the center of mass ----------------------------------------------------------------------------
@_native("center_of_mass(Tensor q, int model, int spec) -> Tensor", _model_shaped(1, _rows(3)))
def _center_of_mass(q, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.center_of_mass_cuda(batch, stream=stream)
    return _from_host(_batch.center_of_mass(batch, _host_array(q)), q)


@_native("center_of_mass_vjp(Tensor q, Tensor com_bar, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _center_of_mass_vjp(q, com_bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.center_of_mass_vjp_cuda(batch, com_bar.contiguous(), stream=stream)
    return _from_host(_batch.center_of_mass_vjp(batch, _host_array(q),
                                                             _host_array(com_bar)), q)


@_native("center_of_mass_velocity_vjp(Tensor q, Tensor v, Tensor com_bar, Tensor velocity_bar, "
         "int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(4, _rows("nv"), _rows("nv")))
def _center_of_mass_velocity_vjp(q, v, com_bar, velocity_bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v)
        return _cuda.center_of_mass_velocity_vjp_cuda(
            batch, com_bar.contiguous(), velocity_bar.contiguous(), stream=stream)
    q_bar, v_bar = _batch.center_of_mass_vjp(
        batch, _host_array(q), _host_array(v), _host_array(com_bar), _host_array(velocity_bar))
    return _from_host(q_bar, q), _from_host(v_bar, q)


@_native("center_of_mass_acceleration_vjp(Tensor q, Tensor v, Tensor a, Tensor com_bar, "
         "Tensor velocity_bar, Tensor acceleration_bar, int model, int spec) -> "
         "(Tensor, Tensor, Tensor)",
         _model_shaped(6, _rows("nv"), _rows("nv"), _rows("nv")))
def _center_of_mass_acceleration_vjp(q, v, a, com_bar, velocity_bar, acceleration_bar,
                                     model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v, a=a)
        return _cuda.center_of_mass_acceleration_vjp_cuda(
            batch, com_bar.contiguous(), velocity_bar.contiguous(),
            acceleration_bar.contiguous(), stream=stream)
    q_bar, v_bar, a_bar = _batch.center_of_mass_vjp(
        batch, _host_array(q), _host_array(v), _host_array(a),
        _host_array(com_bar), _host_array(velocity_bar), _host_array(acceleration_bar))
    return _from_host(q_bar, q), _from_host(v_bar, q), _from_host(a_bar, q)


@_native("center_of_mass_jvp(Tensor q, Tensor dq, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(2, _rows(3), _rows(3)))
def _center_of_mass_jvp(q, dq, model, spec):
    """(com, J_com dq): the center of mass and its velocity at v = dq."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        return _cuda.center_of_mass_jvp_cuda(batch, stream=stream)
    com, dcom = _batch.center_of_mass_jvp(batch, _host_array(q), _host_array(dq))
    return _from_host(com, q), _from_host(dcom, q)


@_native("center_of_mass_jacobian(Tensor q, int model, int spec) -> Tensor",
         _model_shaped(1, _rows("nv", 3)))
def _center_of_mass_jacobian(q, model, spec):
    """J_com as (batch, nv, 3), the native columns."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        result = _cuda.center_of_mass_jacobian_cuda(batch, stream=stream)
    else:
        result = _from_host(_batch.center_of_mass_jacobian(batch, _host_array(q)), q)
    return result.reshape(q.shape[0], -1, 3)


@_native("center_of_mass_jacobian_jvp(Tensor q, Tensor dq, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(2, _rows("nv", 3), _rows("nv", 3)))
def _center_of_mass_jacobian_jvp(q, dq, model, spec):
    """(J_com, dJ_com) as (batch, nv, 3) each."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.center_of_mass_jacobian_jvp_cuda(batch, stream=stream)
    else:
        values, tangent = _batch.center_of_mass_jacobian_jvp(batch, _host_array(q), _host_array(dq))
        values, tangent = _from_host(values, q), _from_host(tangent, q)
    shape = (q.shape[0], -1, 3)
    return values.reshape(shape), tangent.reshape(shape)


@_native("center_of_mass_jacobian_vjp(Tensor q, Tensor bar, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _center_of_mass_jacobian_vjp(q, bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.center_of_mass_jacobian_vjp_cuda(batch, bar.contiguous(), stream=stream)
    return _from_host(_batch.center_of_mass_jacobian_vjp(
        batch, _host_array(q), _columns_bar(_host_array(bar), 3)), q)


class _Runner:
    """`run(name, **arrays)`: the native product `name` at a call's configuration `q`, with the
    call's handles. `_out` sends the result to the pending out= of the public call on CUDA."""

    __slots__ = ("ctx", "q")

    def __init__(self, ctx: Any, q: Any):
        self.ctx, self.q = ctx, q

    def __call__(self, name: str, _out: bool = False, **arrays: Any) -> Any:
        coordinates, vectors, _ = _PRODUCT_ARGUMENTS[name]
        return _call(name, self.q, *(arrays[key] for key in coordinates + vectors),
                     *self.ctx.native, _out)

    def native(self, name: str, *args: Any) -> Any:
        """Any other native at this configuration: `name(q, *args, model, spec)`."""
        return _call(name, self.q, *args, *self.ctx.native)


def _product_impl(name: str, inputs: "tuple[tuple[str, int], ...]", primal, cotangent, tangent,
                  fused=None):
    """A differentiable op from its closed forms. `apply` takes (q_value, q_carrier, *inputs, model,
    spec), on either device; q_value is what the algorithms read and q_carrier what the gradient
    goes to, as for the other dynamics ops. `primal(run, **inputs)`, `cotangent(run, grad,
    **inputs)` and `tangent(run, dq, tangents, **inputs)` call the native products through
    `run(name, **arrays)` (a `_Runner`), which already holds the configuration. A primal that
    returns a tuple gets a tuple of gradients in `cotangent`, and `tangent` returns one too.
    `fused(run, dq, tangents, **inputs)`, when given, is (primal, tangent) from one native call,
    which forward mode alone runs instead of the Function (see `_apply_product`)."""
    names = tuple(key for key, _ in inputs)

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            values, (model, spec) = rest[:len(names)], rest[len(names):]
            ctx.nv = _model_layout(model).nv
            _bind(ctx, model, spec)
            ctx.save_for_forward(q_value, *values)
            # As for the dynamics ops: where the product has one, its forward keeps what its
            # backward needs (see _KEPT_NATIVES).
            ctx.kept = (_KEPT_NATIVES.get((name, q_value.is_cuda))
                        if _KEEP_FORWARD_STATE and any(ctx.needs_input_grad) else None)
            if ctx.kept:
                result, *kept = _call(ctx.kept[0], q_value, *values, *ctx.native)
                ctx.save_for_backward(q_value, *values, *kept)
                return result
            ctx.save_for_backward(q_value, *values)
            return primal(_Runner(ctx, q_value), **dict(zip(names, values)))

        @staticmethod
        def backward(ctx, *grads):
            if ctx.kept:
                bars = _call(ctx.kept[1], *ctx.saved_tensors, grads[0].detach(), *ctx.native)
                bars = bars if isinstance(bars, tuple) else (bars,)
                return (None, *bars, None, None)
            q_value, *saved = ctx.saved_tensors
            grad = grads[0].detach() if len(grads) == 1 else tuple(g.detach() for g in grads)
            bars = cotangent(_Runner(ctx, q_value), grad, **dict(zip(names, saved)))
            return (None, *bars, None, None)

        @staticmethod
        def jvp(ctx, _q_value, dq, *rest):
            torch = _require_torch()
            q_value, *saved = ctx.saved_tensors
            dq = q_value.new_zeros(q_value.shape[0], ctx.nv) if dq is None else dq
            tangents = {key: torch.zeros_like(value) if given is None else given
                        for key, value, given in zip(names, saved, rest)}
            return tangent(_Runner(ctx, q_value), dq, tangents, **dict(zip(names, saved)))

    if fused is not None:
        Impl.fused_jvp = staticmethod(fused)
    Impl.__name__ = f"_{name}_ProductImpl"
    return Impl


def _apply_product(impl, model, q, inputs, threads, threads_per_block, workspace):
    """A product op on the device of q, with `inputs` as (tensor, name, last dimension) triples; the
    CPU's `threads` or CUDA's `threads_per_block`, or the caller's own `workspace`."""
    torch = _require_torch()
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    for value, name, dimension in inputs:
        _check_state(torch, value, name, nv if dimension == "nv" else dimension, q_value)
    if workspace is not None:
        spec = workspace
    else:
        spec = threads_per_block if q_value.is_cuda else threads
    values = [value for value, _, _ in inputs]
    fused = getattr(impl, "fused_jvp", None)
    unpacked = fused and _forward_only(torch, q_carrier, values)
    if unpacked:
        dq, *tangents = _tangents(torch, unpacked)
        run = _Runner(_Handles((_handle(model), _handle(spec))),
                      _forward_ad.unpack_dual(q_value).primal)
        names = [name for _, name, _ in inputs]
        value, tangent = fused(run, dq, dict(zip(names, tangents)),
                               **{name: x.primal for name, x in zip(names, unpacked[1:])})
        if isinstance(value, tuple):
            return tuple(_forward_ad.make_dual(v, t) for v, t in zip(value, tangent))
        return _forward_ad.make_dual(value, tangent)
    return _get_function(torch, impl).apply(q_value, q_carrier, *values, model, spec)


class _Handles:
    """A `_Runner`'s context outside a Function: only the call's handles."""

    __slots__ = ("native",)

    def __init__(self, native: tuple):
        self.native = native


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

    # A JVP native returning (primal, tangent) gives forward mode both at once.
    fused = None
    if ((primal_index is None or jvp_name == "centroidal_momentum_time_variation_jvp")
            and jvp_index == 1 and len(_PRODUCT_ARGUMENTS[jvp_name][2]) == 2):
        def fused(run, dq, tangents, **values):
            directions = {tangent_of[renames.get(key, key)]: given
                          for key, given in tangents.items()}
            return tuple(run(jvp_name, **rename(values), dq=dq, **directions))

    return _product_impl(name, inputs, primal, cotangent, tangent, fused)


_NonlinearEffectsImpl = _matvec_impl(
    "nonlinear_effects", (("v", 0),), "nonlinear_effects", "nonlinear_effects_vjp",
    "nonlinear_effects_jvp", None, (1, 2), 1, "y_bar")
_GeneralizedGravityImpl = _matvec_impl(
    "generalized_gravity", (), "generalized_gravity", "generalized_gravity_vjp",
    "generalized_gravity_jvp", None, (1,), 1, "y_bar")


def _energy_impl(value_name: str, vjp_name: str, inputs: "tuple[tuple[str, int], ...]"):
    """A per-robot energy `(batch,)`: value-only when no gradient is needed (or when forward-state
    saving is off), and a single `*_vjp` call saving its gradients for backward when gradients are
    requested and `_KEEP_FORWARD_STATE` is enabled."""
    names = tuple(key for key, _ in inputs)

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            values, (model, spec) = rest[:len(names)], rest[len(names):]
            ctx.nv = _model_layout(model).nv
            _bind(ctx, model, spec)
            ctx.save_for_forward(q_value, *values)
            run = _Runner(ctx, q_value)
            ctx.saved_grads = _KEEP_FORWARD_STATE and any(ctx.needs_input_grad)
            if ctx.saved_grads:
                energy, *parts = run(vjp_name, **dict(zip(names, values)))
                ctx.save_for_backward(*parts)
                return energy.reshape(-1)
            ctx.save_for_backward(q_value, *values)
            return run(value_name, **dict(zip(names, values))).reshape(-1)

        @staticmethod
        def backward(ctx, grad):
            scale = grad.detach().reshape(-1, 1)
            if ctx.saved_grads:
                bars = [part * scale for part in ctx.saved_tensors]
            else:
                q_value, *saved = ctx.saved_tensors
                parts = _Runner(ctx, q_value)(vjp_name, **dict(zip(names, saved)))[1:]
                bars = [part * scale for part in parts]
            return (None, *bars, None, None)

        @staticmethod
        def jvp(ctx, _q_value, dq, *rest):
            torch = _require_torch()
            q_value, *saved = ctx.saved_tensors
            dq = q_value.new_zeros(q_value.shape[0], ctx.nv) if dq is None else dq
            tangents = {key: torch.zeros_like(value) if given is None else given
                        for key, value, given in zip(names, saved, rest)}
            gradients = _Runner(ctx, q_value)(vjp_name, **dict(zip(names, saved)))
            result = (gradients[1] * dq).sum(dim=1)
            for key, part in zip(names, gradients[2:]):
                if tangents.get(key) is not None:
                    result = result + (part * tangents[key]).sum(dim=1)
            return result

        @staticmethod
        def fused_jvp(run, dq, tangents, **values):
            gradients = run(vjp_name, **values)
            result = (gradients[1] * dq).sum(dim=1)
            for key, part in zip(names, gradients[2:]):
                if tangents.get(key) is not None:
                    result = result + (part * tangents[key]).sum(dim=1)
            return gradients[0].reshape(-1), result

    Impl.__name__ = f"_{value_name}_EnergyImpl"
    return Impl


_PotentialEnergyImpl = _energy_impl("potential_energy", "potential_energy_vjp", ())
_KineticEnergyImpl = _energy_impl("kinetic_energy", "kinetic_energy_vjp", (("v", 0),))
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
    return run.native("coriolis_matrix", v)


def _coriolis_matrix_cotangent(run, grad, v):
    return list(run.native("coriolis_matrix_vjp", v, grad.reshape(grad.shape[0], -1)))


def _coriolis_matrix_tangent(run, dq, tangents, v):
    return run.native("coriolis_matrix_jvp", v, dq, tangents["v"])[1]


def _coriolis_matrix_fused(run, dq, tangents, v):
    return run.native("coriolis_matrix_jvp", v, dq, tangents["v"])


def _map_primal(run, rate):
    """A_G, or with `rate` dA_G(q, rate), as (batch, 6, nv)."""
    return run.native("centroidal_map", rate).transpose(1, 2).contiguous()


def _map_bar(grad):
    """A (batch, 6, nv) gradient as the native (batch, nv * 6) array, columns contiguous."""
    return grad.transpose(1, 2).reshape(grad.shape[0], -1)


def _centroidal_map_cotangent(run, grad):
    return [run.native("centroidal_map_vjp", _map_bar(grad))]


def _centroidal_map_rate_cotangent(run, grad, v):
    return list(run.native("centroidal_map_time_variation_vjp", v, _map_bar(grad)))


def _centroidal_map_rate_tangent(run, dq, tangents, v):
    rate = run.native("centroidal_map_time_variation_jvp", v, dq, tangents["v"])[1]
    return rate.transpose(1, 2).contiguous()


def _centroidal_map_rate_fused(run, dq, tangents, v):
    value, rate = run.native("centroidal_map_time_variation_jvp", v, dq, tangents["v"])
    return value.transpose(1, 2).contiguous(), rate.transpose(1, 2).contiguous()


def _centroidal_map_fused(run, dq, tangents):
    value, tangent = run.native("centroidal_map_jvp", dq)
    return value.transpose(1, 2).contiguous(), tangent.transpose(1, 2).contiguous()


_CoriolisMatrixImpl = _product_impl(
    "coriolis_matrix", (("v", 0),), _coriolis_matrix_primal, _coriolis_matrix_cotangent,
    _coriolis_matrix_tangent, _coriolis_matrix_fused)
_CentroidalMapImpl = _product_impl(
    "centroidal_map", (), lambda run: _map_primal(run, None), _centroidal_map_cotangent,
    lambda run, dq, tangents: _map_primal(run, dq), _centroidal_map_fused)
_CentroidalMapRateImpl = _product_impl(
    "centroidal_map_time_variation", (("v", 0),), lambda run, v: _map_primal(run, v),
    _centroidal_map_rate_cotangent, _centroidal_map_rate_tangent, _centroidal_map_rate_fused)


def _centroidal_state_primal(run, v):
    A, inertia, momentum = run.native("centroidal_map_state", v)
    return A.transpose(1, 2).contiguous(), inertia, momentum


def _centroidal_state_cotangent(run, grads, v):
    map_bar, inertia_bar, momentum_bar = grads
    return list(run.native("centroidal_map_state_vjp", v, _map_bar(map_bar),
                           inertia_bar.reshape(inertia_bar.shape[0], 36), momentum_bar))


def _centroidal_state_tangent(run, dq, tangents, v):
    _, _, _, dA, dinertia, dmomentum = run.native("centroidal_map_state_jvp", v, dq, tangents["v"])
    return dA.transpose(1, 2).contiguous(), dinertia, dmomentum


def _centroidal_state_fused(run, dq, tangents, v):
    A, inertia, momentum, dA, dinertia, dmomentum = run.native(
        "centroidal_map_state_jvp", v, dq, tangents["v"])
    return ((A.transpose(1, 2).contiguous(), inertia, momentum),
            (dA.transpose(1, 2).contiguous(), dinertia, dmomentum))


_CentroidalMapStateImpl = _product_impl(
    "centroidal_map_state", (("v", 0),), _centroidal_state_primal, _centroidal_state_cotangent,
    _centroidal_state_tangent, _centroidal_state_fused)
_CenterOfMassVelocityImpl = _center_motion_impl((("v", 0),))
_CenterOfMassAccelerationImpl = _center_motion_impl((("v", 0), ("a", 0)))



def nonlinear_effects(model: Any, q: Any, v: Any, *, external_forces: Any = None,
                      contacts: Any = None, contact_forces: Any = None, threads: int = 0,
                      threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """`rnea(model, q, v, 0)` without a tensor of zeros: C(q, v) v + g(q), with damping and friction
    if the model or workspace has them, `(batch, nv)`, differentiable in `q` and `v` through RNEA's
    closed forms. `q`, devices and `workspace`: see `rnea`. `external_forces`, `contacts` and
    `contact_forces` are `rnea`'s, and differentiable as there."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is not None or external_forces is not None or contact_forces is not None:
        torch = _require_torch()
        return rnea(model, q, v, torch.zeros_like(v), external_forces=external_forces,
                    contacts=contacts, contact_forces=contact_forces, threads=threads,
                    threads_per_block=threads_per_block, workspace=workspace,
                    tangent_group=tangent_group)
    if tangent_group > 1:
        return _nonlinear_effects_jvp_group(_require_torch(), model, q, v, threads,
                                            threads_per_block, workspace, tangent_group)
    return _apply_product(_NonlinearEffectsImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def generalized_gravity(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                        workspace: Any = None, tangent_group: "int | None" = None):
    """g(q) `(batch, nv)`, the torque that balances gravity, with each robot's gravity and masses in
    a `workspace` that has them; one pass, as are its derivatives. `q`, devices and `workspace`: see
    `rnea`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _generalized_gravity_jvp_group(_require_torch(), model, q, threads,
                                              threads_per_block, workspace, tangent_group)
    return _apply_product(_GeneralizedGravityImpl, model, q, [], threads, threads_per_block,
                          workspace)


def _energy_jvp_group(torch, op, model, q, v, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for potential_energy / kinetic_energy via 1 VJP on B robots + batched dot."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    if v is not None:
        _check_state(torch, v, "v", nv, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    vals = () if v is None else (v,)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, vals, op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = None if v is None else _lead_primal(unpacked[1].primal, count)
    B = q_primal.shape[0]
    m_h, s_h = _handle(model), _handle(spec)
    if op == "potential_energy":
        e, q_bar = _call("potential_energy_vjp", q_primal, m_h, s_h, False)
        e_exp = e.repeat_interleave(count, dim=0)
        if all_none:
            return e_exp
        dq = _group_tangent(torch, unpacked[0])
        de = (q_bar.unsqueeze(1) * dq.reshape(B, count, nv)).sum(dim=-1).reshape(B * count)
        return _forward_ad.make_dual(e_exp, de)
    e, q_bar, v_bar = _call("kinetic_energy_vjp", q_primal, v_primal, m_h, s_h, False)
    e_exp = e.repeat_interleave(count, dim=0)
    if all_none:
        return e_exp
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    de = (q_bar.unsqueeze(1) * dq.reshape(B, count, nv)
          + v_bar.unsqueeze(1) * dv.reshape(B, count, nv)).sum(dim=-1).reshape(B * count)
    return _forward_ad.make_dual(e_exp, de)


def _product_jvp_group(torch, op, model, q, inputs, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for all 8 Coriolis & centroidal matvec products (CPU SIMD & CUDA)."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    for tensor, name, dim in inputs:
        _check_state(torch, tensor, name, nv if dim == "nv" else dim, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    vals = tuple(t for t, _, _ in inputs)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, vals, op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    primals = [_lead_primal(u.primal, count) for u in unpacked[1:]]
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        fn = globals()[op]
        y = fn(model, q_lead, *primals, threads=threads, threads_per_block=threads_per_block,
               workspace=workspace, tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    tangs = [_group_tangent(torch, u) for u in unpacked[1:]]
    batch = _call_workspace(_handle(model), _handle(spec), q_primal)
    if q_primal.is_cuda:
        stream = _stream(q_primal)
        if op in ("coriolis_matvec", "coriolis_transpose_matvec"):
            v_p, x_p = primals
            dv, dx = tangs
            dy = torch.empty_like(dq)
            _upload_state(batch, stream, q_primal, v=v_p, a=x_p)
            fn_cu = (_cuda.coriolis_matvec_jvp_group_cuda if op == "coriolis_matvec"
                     else _cuda.coriolis_transpose_matvec_jvp_group_cuda)
            y = fn_cu(batch, count, dq, dv, dx, dy, stream=stream)
        elif op == "centroidal_momentum":
            v_p, = primals
            dv, = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, v=v_p)
            y = _cuda.centroidal_momentum_jvp_group_cuda(batch, count, dq, dv, dy, stream=stream)
        elif op == "centroidal_map_matvec":
            x_p, = primals
            dx, = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, a=x_p)
            y = _cuda.centroidal_map_matvec_jvp_group_cuda(batch, count, dq, dx, dy, stream=stream)
        elif op == "centroidal_map_transpose_matvec":
            f_p, = primals
            df, = tangs
            dy = torch.empty_like(dq)
            _upload_state(batch, stream, q_primal)
            y = _cuda.centroidal_map_transpose_matvec_jvp_group_cuda(
                batch, count, f_p, dq, df, dy, stream=stream)
        elif op == "centroidal_momentum_time_variation":
            v_p, a_p = primals
            dv, da = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, v=v_p, a=a_p)
            y = _cuda.centroidal_momentum_time_variation_jvp_group_cuda(
                batch, count, dq, dv, da, dy, stream=stream)
        elif op == "centroidal_map_time_variation_matvec":
            v_p, x_p = primals
            dv, dx = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, v=v_p, a=x_p)
            y = _cuda.centroidal_map_time_variation_matvec_jvp_group_cuda(
                batch, count, dq, dv, dx, dy, stream=stream)
        else:
            v_p, f_p = primals
            dv, df = tangs
            dy = torch.empty_like(dq)
            _upload_state(batch, stream, q_primal, v=v_p)
            y = _cuda.centroidal_map_time_variation_transpose_matvec_jvp_group_cuda(
                batch, count, f_p, dq, dv, df, dy, stream=stream)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    if op == "centroidal_map_transpose_matvec":
        f_p, = primals
        df, = tangs
        y_h, dy_h = _batch.centroidal_map_transpose_matvec_jvp(
            batch, _host_array(q_primal), _host_array(dq), _host_array(f_p), _host_array(df),
            tangent_group=count)
    elif op == "centroidal_map_time_variation_transpose_matvec":
        v_p, f_p = primals
        dv, df = tangs
        y_h, dy_h = _batch.centroidal_map_time_variation_transpose_matvec_jvp(
            batch, _host_array(q_primal), _host_array(v_p), _host_array(dq), _host_array(dv),
            _host_array(f_p), _host_array(df), tangent_group=count)
    else:
        fn_cpu = getattr(_batch, f"{op}_jvp")
        y_h, dy_h = fn_cpu(
            batch, _host_array(q_primal), *(_host_array(t) for t in primals),
            _host_array(dq), *(_host_array(t) for t in tangs), tangent_group=count)
    return _forward_ad.make_dual(_from_host(y_h, q_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy_h, q_primal))


def potential_energy(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                     workspace: Any = None, tangent_group: "int | None" = None):
    """V(q) = -M g . c(q) `(batch,)`, whose gradient is `generalized_gravity`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _energy_jvp_group(_require_torch(), "potential_energy", model, q, None, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_product(_PotentialEnergyImpl, model, q, [], threads, threads_per_block,
                          workspace)


def kinetic_energy(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                   workspace: Any = None, tangent_group: "int | None" = None):
    """T(q, v) = 1/2 v^T M(q) v `(batch,)`, armature included, differentiable in `q` (at fixed joint
    velocities) and `v` (M v) in one pass each way."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _energy_jvp_group(_require_torch(), "kinetic_energy", model, q, v, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_product(_KineticEnergyImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def coriolis_matrix(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                    workspace: Any = None, tangent_group: "int | None" = None):
    """The Coriolis matrix `(batch, nv, nv)`, with dM/dt - 2C skew-symmetric. Both derivative modes
    are one forward and one backward pass of the dense assembly; a loss that needs only C x is still
    cheaper through `coriolis_matvec`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        torch = _require_torch()
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        _check_state(torch, v, "v", nv, q_value)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v,), "coriolis_matrix")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            C = coriolis_matrix(model, q_lead, v_primal, threads=threads,
                                threads_per_block=threads_per_block, workspace=workspace,
                                tangent_group=1)
            return C.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            C, dC = _batch.coriolis_matrix_jvp(
                batch, _host_array(q_primal), _host_array(v_primal), _host_array(dq),
                _host_array(dv), tangent_group=tangent_group)
            C, dC = _from_host(C, q_primal), _from_host(dC, q_primal)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal, v=v_primal)
            C, dC = _cuda.coriolis_matrix_jvp_group_cuda(
                batch, dq.contiguous(), dv.contiguous(), tangent_group, stream=stream)
            C = C.reshape(q_primal.shape[0], nv, nv)
            dC = dC.reshape(dq.shape[0], nv, nv)
        return _forward_ad.make_dual(C.repeat_interleave(tangent_group, dim=0), dC)
    return _apply_product(_CoriolisMatrixImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def coriolis_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                    threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """C(q, v) x `(batch, nv)` without forming C, differentiable in `q`, `v` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "coriolis_matvec", model, q,
                                  [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CoriolisMatvecImpl, model, q, [(v, "v", "nv"), (x, "x", "nv")],
                          threads, threads_per_block, workspace)


def coriolis_transpose_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                              threads_per_block: int = 0, workspace: Any = None,
                              tangent_group: "int | None" = None):
    """C(q, v)^T x `(batch, nv)` without forming C, differentiable in `q`, `v` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "coriolis_transpose_matvec", model, q,
                                  [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CoriolisTransposeMatvecImpl, model, q,
                          [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                          workspace)


def centroidal_momentum(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                        workspace: Any = None, tangent_group: "int | None" = None):
    """The momentum about the center of mass in world axes, `(batch, 6)`, angular first,
    differentiable in `q` and `v`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_momentum", model, q,
                                  [(v, "v", "nv")], threads, threads_per_block, workspace,
                                  tangent_group)
    return _apply_product(_CentroidalMomentumImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_momentum_time_variation(model: Any, q: Any, v: Any, a: Any, *, threads: int = 0,
                                       threads_per_block: int = 0, workspace: Any = None,
                                       tangent_group: "int | None" = None):
    """dh/dt `(batch, 6)`, angular first, with no gravity, differentiable in `q`, `v` and `a`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_momentum_time_variation", model, q,
                                  [(v, "v", "nv"), (a, "a", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CentroidalMomentumTimeVariationImpl, model, q,
                          [(v, "v", "nv"), (a, "a", "nv")], threads, threads_per_block,
                          workspace)


def centroidal_map(model: Any, q: Any, v: Any = None, *, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """A_G(q) `(batch, 6, nv)`, angular rows first; with `v`, `(A_G, I_G, h)`: the map, the
    `(batch, 6, 6)` inertia at the center of mass and the momentum `h = A_G v`, `(batch, 6)`, all
    one node. Forward mode is one pass (the tangent along dq is dA_G(q, dq)) and reverse mode one
    forward and one backward pass; a loss that needs only A_G x is still cheaper through
    `centroidal_map_matvec`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        torch = _require_torch()
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        present = ()
        if v is not None:
            _check_state(torch, v, "v", nv, q_value)
            present = (v,)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, present, "centroidal_map")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = None if v is None else _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            out = centroidal_map(model, q_lead, v_primal, threads=threads,
                                 threads_per_block=threads_per_block, workspace=workspace,
                                 tangent_group=1)
            if isinstance(out, tuple):
                return tuple(t.repeat_interleave(tangent_group, dim=0) for t in out)
            return out.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = None if v is None else _group_tangent(torch, unpacked[1])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            if v is None:
                A, dA = _batch.centroidal_map_jvp(
                    batch, _host_array(q_primal), _host_array(dq), tangent_group=tangent_group)
                A = _from_host(A, q_primal).transpose(-2, -1)
                dA = _from_host(dA, q_primal).transpose(-2, -1)
                return _forward_ad.make_dual(A.repeat_interleave(tangent_group, dim=0), dA)
            (A, I, h), (dA, dI, dh) = _batch.centroidal_map_jvp(
                batch, _host_array(q_primal), _host_array(dq), _host_array(v_primal),
                _host_array(dv), tangent_group=tangent_group)
            return (
                _forward_ad.make_dual(
                    _from_host(A, q_primal).transpose(-2, -1).repeat_interleave(tangent_group, dim=0),
                    _from_host(dA, q_primal).transpose(-2, -1)),
                _forward_ad.make_dual(_from_host(I, q_primal).repeat_interleave(tangent_group, dim=0),
                                      _from_host(dI, q_primal)),
                _forward_ad.make_dual(_from_host(h, q_primal).repeat_interleave(tangent_group, dim=0),
                                      _from_host(dh, q_primal)),
            )
        stream = _stream(q_primal)
        if v is None:
            _upload_state(batch, stream, q_primal)
            A, dA = _cuda.centroidal_map_jvp_group_cuda(
                batch, dq.contiguous(), None, tangent_group, state=False, stream=stream)
            A = A.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
            dA = dA.reshape(dq.shape[0], nv, 6).transpose(1, 2)
            return _forward_ad.make_dual(A.repeat_interleave(tangent_group, dim=0), dA)
        _upload_state(batch, stream, q_primal, v=v_primal)
        (A, I, h), (dA, dI, dh) = _cuda.centroidal_map_jvp_group_cuda(
            batch, dq.contiguous(), dv.contiguous(), tangent_group, state=True,
            stream=stream)
        A = A.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
        dA = dA.reshape(dq.shape[0], nv, 6).transpose(1, 2)
        I = I.reshape(q_primal.shape[0], 6, 6)
        dI = dI.reshape(dq.shape[0], 6, 6)
        return (
            _forward_ad.make_dual(A.repeat_interleave(tangent_group, dim=0), dA),
            _forward_ad.make_dual(I.repeat_interleave(tangent_group, dim=0), dI),
            _forward_ad.make_dual(h.repeat_interleave(tangent_group, dim=0), dh),
        )
    if v is None:
        return _apply_product(_CentroidalMapImpl, model, q, [], threads, threads_per_block,
                              workspace)
    return _apply_product(_CentroidalMapStateImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_map_matvec(model: Any, q: Any, x: Any, *, threads: int = 0,
                          threads_per_block: int = 0, workspace: Any = None,
                          tangent_group: "int | None" = None):
    """A_G(q) x `(batch, 6)` without forming A_G, differentiable in `q` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_map_matvec", model, q,
                                  [(x, "x", "nv")], threads, threads_per_block, workspace,
                                  tangent_group)
    return _apply_product(_CentroidalMapMatvecImpl, model, q, [(x, "x", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_map_transpose_matvec(model: Any, q: Any, f: Any, *, threads: int = 0,
                                    threads_per_block: int = 0, workspace: Any = None,
                                    tangent_group: "int | None" = None):
    """A_G(q)^T f `(batch, nv)` for an `f` of `(batch, 6)`, differentiable in `q` and `f`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_map_transpose_matvec", model, q,
                                  [(f, "f", 6)], threads, threads_per_block, workspace,
                                  tangent_group)
    return _apply_product(_CentroidalMapTransposeMatvecImpl, model, q, [(f, "f", 6)], threads,
                          threads_per_block, workspace)


def centroidal_map_time_variation(model: Any, q: Any, v: Any, *, threads: int = 0,
                                  threads_per_block: int = 0, workspace: Any = None,
                                  tangent_group: "int | None" = None):
    """dA_G(q, v) `(batch, 6, nv)`, with dh/dt = A_G a + dA_G v. Both derivative modes are one forward
    and one backward pass of the dense assembly."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        torch = _require_torch()
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        _check_state(torch, v, "v", nv, q_value)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v,), "centroidal_map_time_variation")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            R = centroidal_map_time_variation(model, q_lead, v_primal, threads=threads,
                                              threads_per_block=threads_per_block,
                                              workspace=workspace, tangent_group=1)
            return R.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            R, dR = _batch.centroidal_map_time_variation_jvp(
                batch, _host_array(q_primal), _host_array(v_primal), _host_array(dq),
                _host_array(dv), tangent_group=tangent_group)
            R = _from_host(R, q_primal).transpose(-2, -1)
            dR = _from_host(dR, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal, v=v_primal)
            R, dR = _cuda.centroidal_map_time_variation_jvp_group_cuda(
                batch, dq.contiguous(), dv.contiguous(), tangent_group, stream=stream)
            R = R.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
            dR = dR.reshape(dq.shape[0], nv, 6).transpose(1, 2)
        return _forward_ad.make_dual(R.repeat_interleave(tangent_group, dim=0), dR)
    return _apply_product(_CentroidalMapRateImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_map_time_variation_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                                         threads_per_block: int = 0, workspace: Any = None,
                                         tangent_group: "int | None" = None):
    """dA_G(q, v) x `(batch, 6)` without forming dA_G, differentiable in `q`, `v` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_map_time_variation_matvec", model,
                                  q, [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CentroidalMapRateMatvecImpl, model, q,
                          [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                          workspace)


def centroidal_map_time_variation_transpose_matvec(model: Any, q: Any, v: Any, f: Any, *,
                                                   threads: int = 0, threads_per_block: int = 0,
                                                   workspace: Any = None, tangent_group: "int | None" = None):
    """dA_G(q, v)^T f `(batch, nv)` for an `f` of `(batch, 6)`, differentiable in `q`, `v` and `f`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(
            _require_torch(), "centroidal_map_time_variation_transpose_matvec", model, q,
            [(v, "v", "nv"), (f, "f", 6)], threads, threads_per_block, workspace, tangent_group)
    return _apply_product(_CentroidalMapRateTransposeMatvecImpl, model, q,
                          [(v, "v", "nv"), (f, "f", 6)], threads, threads_per_block, workspace)


def _graph_flatten(torch, item, leaves):
    """`item`'s tensors appended to `leaves`, and a function rebuilding `item` from a list of
    tensors in that order: tensors, SE3/SO3/SE2 (their value and carrier), Configurations (their
    blocks), and tuples, lists and dicts of these; anything else is a constant."""
    if isinstance(item, torch.Tensor):
        index = len(leaves)
        leaves.append(item)
        return lambda tensors: tensors[index]
    if isinstance(item, (SE3, SO3, SE2)):
        kind, value, carrier = type(item), len(leaves), len(leaves) + 1
        leaves.extend([item.value, item.carrier])
        return lambda tensors: kind(tensors[value], tensors[carrier])
    if isinstance(item, Configuration):
        model, blocks = item.model, _graph_flatten(torch, item.blocks(), leaves)
        return lambda tensors: Configuration.from_blocks(model, *blocks(tensors))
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
        devices = {leaf.device for leaf in leaves}
        if len(devices) > 1:
            raise ValueError("cuda_graph: every tensor argument must be on one CUDA device; got "
                             f"{', '.join(sorted(map(str, devices)))}")
        device = devices.pop() if devices else torch.device("cuda", torch.cuda.current_device())
        self._device = device
        self._fn = fn
        self._stream = None
        self._pinned: tuple = ()
        self._closed = False
        # The graph's own inputs, which require grad where the arguments do, so that a
        # torch.autograd.grad inside fn can differentiate with respect to them.
        self._static = [leaf.detach().clone().requires_grad_(leaf.requires_grad)
                        for leaf in leaves]
        static_args = rebuild(self._static)
        # The warm-up runs on a side stream of the arguments' device, as PyTorch's capture
        # requires; it also builds every workspace, frame list and cuSOLVER/cuBLAS handle the
        # calls need, none of which may be allocated during the capture itself.
        with torch.cuda.device(device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    fn(*static_args)
            torch.cuda.current_stream().wait_stream(stream)
            self._capture(torch, fn, static_args, stream)
        # Pin the capture stream and every cached CUDA workspace / DeviceModel created on it so
        # `_release_unused_workspaces()` cannot free GPU addresses baked into `self.graph` and
        # CUDA cannot recycle `stream.cuda_stream` while this graph is alive.
        self._stream = stream
        stream_handle = stream.cuda_stream
        self._pinned = tuple(
            entry
            for cache in (_CUDA_WORKSPACE_CACHE, _CUDA_CONTACT_CACHE, _PARAM_CUDA_CACHE)
            for key, entry in cache.items()
            if key[-1] == stream_handle
        )

    def close(self) -> None:
        """Release the captured CUDA graph, its stream, and the pinned cache entries."""
        self._closed = True
        self._pinned = ()
        self._stream = None
        self._fn = None
        self._outputs = None
        self._static = []
        self.graph = None

    def _capture(self, torch, fn, static_args, stream):
        self.graph = torch.cuda.CUDAGraph()
        try:
            # On the warm-up's stream: the calls' cached workspaces are per stream.
            with torch.cuda.graph(self.graph, stream=stream):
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
        if self._closed:
            raise RuntimeError("cuda_graph: cannot replay a closed CudaGraph")
        torch = _require_torch()
        leaves: list = []
        _graph_flatten(torch, tuple(args), leaves)
        if len(leaves) != len(self._static):
            raise ValueError(f"cuda_graph: captured with {len(self._static)} tensors, called with "
                             f"{len(leaves)}")
        with torch.cuda.device(self._device):
            with torch.no_grad():
                for static, leaf in zip(self._static, leaves):
                    if (leaf.shape != static.shape or leaf.dtype != static.dtype
                            or leaf.device != static.device):
                        raise ValueError(
                            f"cuda_graph: captured a {tuple(static.shape)} {static.dtype} "
                            f"tensor on {static.device}, called with "
                            f"{tuple(leaf.shape)} {leaf.dtype} on {leaf.device}")
                    static.copy_(leaf)
            self.graph.replay()
        return self._outputs


def cuda_graph(fn: Any, *example_args: Any, warmup: int = 3) -> CudaGraph:
    """`fn(*example_args)` captured as one CUDA graph, for loops of many small calls (a rollout,
    a BPTT step, an IK solve) whose cost on the GPU is launching them, not running them.

    The returned `CudaGraph` is called with arguments of the same structure, shapes and dtypes:
    tensors, `SE3`/`SO3`/`SE2` poses, `Configuration`s, and tuples, lists and dicts of these
    (other arguments are constants, fixed at capture), all on one CUDA device. Each call copies them into the graph's own inputs and replays
    every kernel `fn` launched, with no Python or dispatch cost. Everything `fn` does is captured,
    a `torch.autograd.grad` inside it included, so a whole training step can be one graph: the
    graph's inputs require grad where the example arguments do, so `fn` may differentiate with
    respect to them. The graph itself has no autograd connection to its arguments. Its outputs are the graph's own
    tensors, overwritten by the next call: `.clone()` what must outlive it.

    `fn` runs `warmup` times first (untimed, on a side stream) and must then run the same
    kernels on every call: no data-dependent Python control flow, no host transfers or
    synchronizations (see the error message for the usual culprits). The CUDA paths of the
    dynamics (`aba`, `rnea`, ...), the frame kinematics and Jacobians, `Configuration` and the
    SE3/SO3/SE2 maps, `constrained_aba`, `impulse_dynamics` and the steps capture, their backward
    passes included."""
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
    if out is None or out.dim() != 2 or not out.is_contiguous():
        return None   # computed into a new tensor, then copied into out= (_write_out)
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


# ---- differentiable model parameters & dense RNEA regressors ------------------------------------
_PARAM_NAMES = (
    "mass", "com", "inertia_com", "inertial_params",
    "placements", "translations", "gravity", "armature", "damping", "friction",
)

# Dedicated parameter-call workspace caches (isolated from plain shared-parameter workspaces).
# Each entry keeps a mutable [active_mask] so repeated calls with the same active parameter subset
# never call clear_parameter_overrides() and stay 100% CUDA-graph capture safe.
_PARAM_CPU_CACHE: dict[tuple, tuple[Any, Any, list[int], int]] = {}
_PARAM_CUDA_CACHE: dict[tuple, tuple[Any, Any, Any, Any, list[int], int]] = {}
_NOMINAL_PARAM_CACHE: dict[tuple, tuple[Any, int, tuple]] = {}
atexit.register(_PARAM_CPU_CACHE.clear)
atexit.register(_PARAM_CUDA_CACHE.clear)
atexit.register(_NOMINAL_PARAM_CACHE.clear)


def _param_call_batch(model_handle: int, contacts_handle: int, spec_handle: int,
                      like: Any) -> tuple[Any, Any, "list[int] | None"]:
    """(batch, attached_contacts_or_None, mask_box_or_None) for a parameterized native call."""
    torch = _require_torch()
    model = _OBJECTS[model_handle]
    contacts = _OBJECTS[contacts_handle]
    spec = _OBJECTS[spec_handle]
    batch_size = like.shape[0]
    if not isinstance(spec, int):
        # Caller-owned workspace: use as-is (do not clear caller's other overrides).
        if like.is_cuda and contacts is not None:
            spec.upload_contacts(contacts)
            return spec, contacts, None
        return spec, None, None
    if like.is_cuda:
        device_index = like.device.index
        key = (id(model), id(contacts), batch_size, spec, device_index,
               _current_stream_handle(torch, device_index))
        cached = _PARAM_CUDA_CACHE.get(key)
        if (cached is not None and cached[0] is model and cached[1] is contacts
                and cached[5] == model._topology):
            return cached[3], None, cached[4]
        _release_unused_workspaces()
        batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
        with torch.cuda.device(device_index):
            dm = _shared_device_model(model, device_index)
            batch = batch_type(dm, model, batch_size, spec)
            if contacts is not None:
                batch.upload_contacts(contacts)
        mask_box = [0]
        _PARAM_CUDA_CACHE[key] = (model, contacts, dm, batch, mask_box, model._topology)
        return batch, None, mask_box
    key = (id(model), batch_size, spec)
    cached = _PARAM_CPU_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[3] == model._topology:
        return cached[1], None, cached[2]
    _release_unused_workspaces()
    team = _thread_team(torch) if spec == 0 else None
    ws = _new_workspace(model, batch_size, spec, team)
    mask_box = [0]
    _PARAM_CPU_CACHE[key] = (model, ws, mask_box, model._topology)
    return ws, None, mask_box


def _nominal_model_params(torch, model: Any, device: Any, dtype: Any) -> tuple:
    """Cached nominal (mass (1, nb), com (1, nb, 3), ic33 (1, nb, 3, 3), fvel (1, nv) or None)."""
    key = (id(model), device, dtype)
    cached = _NOMINAL_PARAM_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[1] == model._topology:
        return cached[2]
    _release_unused_workspaces()
    nb = model.num_bodies
    inertias = [model.inertia(i) for i in range(nb)]
    nom_mass = torch.tensor([i.mass for i in inertias], dtype=dtype, device=device).unsqueeze(0)
    nom_com = torch.tensor(np.asarray([i.com for i in inertias]),
                           dtype=dtype, device=device).unsqueeze(0)
    nom_ic33 = torch.tensor(np.asarray([i.inertia_com for i in inertias]),
                            dtype=dtype, device=device).unsqueeze(0)
    fvel_arr = np.asarray(model.friction_velocity)
    nom_fvel = (torch.tensor(fvel_arr, dtype=dtype, device=device).unsqueeze(0)
                if fvel_arr.size > 0 and np.all(fvel_arr > 0) else None)
    value = (nom_mass, nom_com, nom_ic33, nom_fvel)
    _NOMINAL_PARAM_CACHE[key] = (model, model._topology, value)
    return value


def _ic6_to_ic33(torch, ic6: Any) -> Any:
    xx, xy, xz, yy, yz, zz = (ic6[..., k] for k in range(6))
    return torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).reshape(*ic6.shape[:-1], 3, 3)


def _sym33_to_ic6(torch, ic33: Any) -> Any:
    return torch.stack([
        ic33[..., 0, 0],
        0.5 * (ic33[..., 0, 1] + ic33[..., 1, 0]),
        0.5 * (ic33[..., 0, 2] + ic33[..., 2, 0]),
        ic33[..., 1, 1],
        0.5 * (ic33[..., 1, 2] + ic33[..., 2, 1]),
        ic33[..., 2, 2],
    ], dim=-1)


def _inertial_params_to_physical(torch, pi: Any) -> tuple[Any, Any, Any]:
    """Standard barycentric (..., nb, 10) -> (mass (..., nb), com (..., nb, 3), ic33 (..., nb, 3, 3))."""
    m = pi[..., 0]
    safe_m = torch.where(m > 0, m, torch.ones_like(m))
    c = torch.where(m.unsqueeze(-1) > 0, pi[..., 1:4] / safe_m.unsqueeze(-1),
                    torch.zeros_like(pi[..., 1:4]))
    cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
    xx = pi[..., 4] - m * (cy * cy + cz * cz)
    xy = pi[..., 5] + m * cx * cy
    yy = pi[..., 6] - m * (cx * cx + cz * cz)
    xz = pi[..., 7] + m * cx * cz
    yz = pi[..., 8] + m * cy * cz
    zz = pi[..., 9] - m * (cx * cx + cy * cy)
    ic33 = torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).reshape(*m.shape, 3, 3)
    return m, c, ic33


def _host_nd(tensor) -> np.ndarray:
    """Contiguous NumPy view of an arbitrary-rank CPU tensor."""
    return tensor.detach().contiguous().numpy()


def _upload_call_parameters(batch: Any, model: Any, like: Any, stream: int,
                            p_mass: Any, p_com: Any, p_ic: Any, p_pi: Any,
                            p_pose7: Any, p_trans: Any, p_grav: Any,
                            p_arm: Any, p_damp: Any, p_fric: Any, p_fvel: Any,
                            mask_box: "list[int] | None") -> None:
    """Upload the active primal parameter tensors to `batch` (zero host copies on CUDA)."""
    torch = _require_torch()
    has_inertia = (p_pi is not None or p_mass is not None or p_com is not None or p_ic is not None)
    has_place = p_pose7 is not None
    has_trans = p_trans is not None
    has_grav = p_grav is not None
    has_arm = p_arm is not None
    has_damp = p_damp is not None
    has_fric = p_fric is not None or p_fvel is not None
    new_mask = (
        (1 if has_inertia else 0)
        | (2 if has_place else 0)
        | (4 if has_trans else 0)
        | (8 if has_grav else 0)
        | (16 if has_arm else 0)
        | (32 if has_damp else 0)
        | (64 if has_fric else 0)
    )
    if mask_box is not None and (mask_box[0] & ~new_mask) != 0:
        batch.clear_parameter_overrides()
    on_cuda = like.is_cuda
    B = like.shape[0]
    with torch.no_grad():
        if has_inertia:
            if p_pi is not None:
                m, c, ic33 = _inertial_params_to_physical(torch, p_pi.detach())
            else:
                nom_m, nom_c, nom_ic33, _ = _nominal_model_params(
                    torch, model, like.device, like.dtype)
                m = p_mass.detach() if p_mass is not None else nom_m.expand(B, -1)
                c = p_com.detach() if p_com is not None else nom_c.expand(B, -1, -1)
                ic33 = (_ic6_to_ic33(torch, p_ic.detach()) if p_ic is not None
                        else nom_ic33.expand(B, -1, -1, -1))
            if on_cuda:
                batch.upload_inertias_cuda(
                    m.contiguous(), c.reshape(B, -1).contiguous(),
                    ic33.reshape(B, -1).contiguous(), stream=stream)
            else:
                batch.upload_inertias(_host_nd(m), _host_nd(c), _host_nd(ic33))
        if has_place:
            pose7 = p_pose7.detach()
            if on_cuda:
                batch.upload_placements_cuda(pose7.reshape(B, -1).contiguous(), stream=stream)
            else:
                batch.upload_placements(_host_nd(pose7))
        elif has_trans:
            trans = p_trans.detach()
            if on_cuda:
                batch.upload_translations_cuda(trans.reshape(B, -1).contiguous(), stream=stream)
            else:
                batch.upload_translations(_host_nd(trans))
        if has_grav:
            g = p_grav.detach()
            if on_cuda:
                batch.upload_gravity_cuda(g.contiguous(), stream=stream)
            else:
                batch.upload_gravity(_host_nd(g))
        if has_arm:
            arm = p_arm.detach()
            if on_cuda:
                batch.upload_armature_cuda(arm.contiguous(), stream=stream)
            else:
                batch.upload_armature(_host_nd(arm))
        if has_damp:
            damp = p_damp.detach()
            if on_cuda:
                batch.upload_damping_cuda(damp.contiguous(), stream=stream)
            else:
                batch.upload_damping(_host_nd(damp))
        if has_fric:
            _, _, _, nom_fvel = _nominal_model_params(torch, model, like.device, like.dtype)
            if p_fric is not None:
                fric = p_fric.detach()
            else:
                fric = torch.tensor(np.asarray(model.friction),
                                    dtype=like.dtype, device=like.device).unsqueeze(0).expand(B, -1)
            if p_fvel is not None:
                fvel = p_fvel.detach()
            elif nom_fvel is not None:
                fvel = nom_fvel.expand(B, -1)
            else:
                raise ValueError(
                    "friction parameter requires friction_velocity > 0 on the model or call")
            if on_cuda:
                batch.upload_friction_cuda(fric.contiguous(), fvel.contiguous(), stream=stream)
            else:
                batch.upload_friction(_host_nd(fric), _host_nd(fvel))
    if mask_box is not None:
        mask_box[0] = new_mask


def _expand_param(torch, tensor: Any, name: str, tail: tuple, batch_rows: int, like: Any) -> Any:
    """Validate and expand a `(batch, *tail)` or shared `(*tail)` parameter tensor."""
    if tensor is None:
        return None
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor, dtype=like.dtype, device=like.device)
    if tensor.device != like.device:
        raise ValueError(
            f"{name} is on {tensor.device}, expected {like.device} (all arguments on one device)")
    if tensor.dtype != like.dtype:
        raise ValueError(f"{name} has dtype {tensor.dtype}, expected {like.dtype}")
    if tuple(tensor.shape) == tail:
        return tensor.unsqueeze(0).expand(batch_rows, *tail).contiguous()
    if tuple(tensor.shape) == (batch_rows, *tail):
        return tensor.contiguous()
    raise ValueError(
        f"{name} must have shape {(batch_rows, *tail)} or {tail}; got {tuple(tensor.shape)}")


def _prepare_params(torch, model: Any, like: Any, batch_rows: int,
                    mass: Any, com: Any, inertia_com: Any, inertial_params: Any,
                    placements: Any, gravity: Any, armature: Any, damping: Any,
                    friction: Any, friction_velocity: Any) -> tuple[tuple, Any, Any]:
    """Validate and normalize all parameter inputs into
    `(diff_params_10, p_pose7, p_fvel)` where `diff_params_10` matches `_PARAM_NAMES`."""
    if inertial_params is not None and (mass is not None or com is not None
                                        or inertia_com is not None):
        raise ValueError(
            "cannot pass both inertial_params and physical inertias (mass/com/inertia_com)")
    layout = _model_layout(model)
    nb, nv = layout.num_bodies, layout.nv
    p_mass = _expand_param(torch, mass, "mass", (nb,), batch_rows, like)
    p_com = _expand_param(torch, com, "com", (nb, 3), batch_rows, like)
    if inertia_com is not None:
        if not torch.is_tensor(inertia_com):
            inertia_com = torch.as_tensor(inertia_com, dtype=like.dtype, device=like.device)
        if inertia_com.shape[-2:] == (3, 3):
            inertia_com = _sym33_to_ic6(torch, inertia_com)
    p_ic = _expand_param(torch, inertia_com, "inertia_com", (nb, 6), batch_rows, like)
    p_pi = _expand_param(torch, inertial_params, "inertial_params", (nb, 10), batch_rows, like)

    p_pose7 = None
    p_place = None
    p_trans = None
    if placements is not None:
        if isinstance(placements, SE3):
            p_pose7 = _expand_param(torch, placements.value, "placements.value",
                                    (nb, 7), batch_rows, like)
            p_place = _expand_param(torch, placements.carrier, "placements.carrier",
                                    (nb, 6), batch_rows, like)
        else:
            if not torch.is_tensor(placements):
                placements = torch.as_tensor(placements, dtype=like.dtype, device=like.device)
            if placements.shape[-1] == 3:
                p_trans = _expand_param(torch, placements, "placements", (nb, 3), batch_rows, like)
            elif placements.shape[-1] == 7:
                if (placements.requires_grad
                        or _forward_ad.unpack_dual(placements).tangent is not None):
                    raise ValueError(
                        "differentiating with respect to 7D pose placements requires an SE3 "
                        "wrapper; raw (..., 7) tensors are primal-only")
                p_pose7 = _expand_param(torch, placements, "placements", (nb, 7), batch_rows, like)
            else:
                raise ValueError(
                    "placements must be SE3, (batch, nb, 3) translations, or (batch, nb, 7) poses; "
                    f"got shape {tuple(placements.shape)}")

    p_grav = _expand_param(torch, gravity, "gravity", (3,), batch_rows, like)
    p_arm = _expand_param(torch, armature, "armature", (nv,), batch_rows, like)
    p_damp = _expand_param(torch, damping, "damping", (nv,), batch_rows, like)
    p_fric = _expand_param(torch, friction, "friction", (nv,), batch_rows, like)
    p_fvel = _expand_param(torch, friction_velocity, "friction_velocity", (nv,), batch_rows, like)
    if p_fvel is not None:
        p_fvel = p_fvel.detach()
    diff_params = (p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric)
    return diff_params, p_pose7, p_fvel


def _param_grad_shapes(like: Any, model_handle: int, grad_mask: int) -> tuple:
    """Fake/output shapes for the 10 parameter gradient tensors given `grad_mask`."""
    layout = _model_layout(_OBJECTS[model_handle])
    B, nb, nv = like.shape[0], layout.num_bodies, layout.nv
    shapes = (
        (B, nb), (B, nb, 3), (B, nb, 6), (B, nb, 10),
        (B, nb, 6), (B, nb, 3), (B, 3), (B, nv), (B, nv), (B, nv),
    )
    return tuple(like.new_empty(shapes[i]) if (grad_mask & (1 << i)) else like.new_empty(0)
                 for i in range(10))


def _param_grad_keys(grad_mask: int) -> "list[str] | None":
    keys = [_PARAM_NAMES[i] for i in range(10) if (grad_mask & (1 << i))]
    return keys if keys else None


def _pack_param_grads(pg_dict: Any, grad_mask: int, like: Any, on_cuda: bool) -> tuple:
    out = []
    for i, name in enumerate(_PARAM_NAMES):
        if grad_mask & (1 << i):
            val = pg_dict[name]
            out.append(val if on_cuda else _from_host(val, like))
        else:
            out.append(like.new_empty(0))
    return tuple(out)


def _build_param_tangents_dict(dp_10: tuple, on_cuda: bool) -> "dict | None":
    d = {}
    for name, val in zip(_PARAM_NAMES, dp_10):
        if val is not None:
            d[name] = val.contiguous() if on_cuda else _host_nd(val)
    return d if d else None


def _param_wrench_cotangent(batch: Any, q: Any, torque_bar: Any, scale: float,
                            model: Any, stream: int) -> Any:
    """Compute scale * J_i(q) * torque_bar on `batch` (respecting uploaded placements)."""
    nb = _model_layout(model).num_bodies
    if q.is_cuda:
        batch.upload_cuda(q=q.contiguous(), v=torque_bar.detach().contiguous(), stream=stream)
        return _cuda.forward_velocities_cuda(batch, stream=stream).reshape(
            q.shape[0], nb, 6) * scale
    return _from_host(_batch.forward_velocities(
        batch, _host_array(q), _host_array(torque_bar.detach())), torque_bar).reshape(
            q.shape[0], nb, 6) * scale


# ---- Parameterized RNEA / ABA native ops & autograd Function ------------------------------------
_P11_SCHEMA = (
    "Tensor? p_mass, Tensor? p_com, Tensor? p_ic, Tensor? p_pi, Tensor? p_pose7, "
    "Tensor? p_trans, Tensor? p_grav, Tensor? p_arm, Tensor? p_damp, Tensor? p_fric, "
    "Tensor? p_fvel"
)
_DP10_SCHEMA = (
    "Tensor? dp_mass, Tensor? dp_com, Tensor? dp_ic, Tensor? dp_pi, Tensor? dp_place, "
    "Tensor? dp_trans, Tensor? dp_grav, Tensor? dp_arm, Tensor? dp_damp, Tensor? dp_fric"
)
_G10_RET = ", ".join(["Tensor"] * 10)


@_native(f"param_dynamics_fwd(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         f"{_P11_SCHEMA}, int contacts, bool first, int model, int spec) -> Tensor",
         lambda q, v, *rest: v.new_empty(v.shape))
def _param_dynamics_fwd_native(q, v, x, forces, wrenches,
                               p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                               p_grav, p_arm, p_damp, p_fric, p_fvel,
                               contacts, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            return (_cuda.aba_cuda if first else _cuda.rnea_cuda)(batch, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    fn = _batch.aba if first else _batch.rnea
    return _from_host(fn(batch, _host_array(q), _host_array(v), _host_array(x),
                         external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
                         contact_forces=_as_array(forces)), v)


@_native(f"param_dynamics_jvp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         f"Tensor dq, Tensor dv, Tensor dx, Tensor? df, Tensor? dw, {_P11_SCHEMA}, {_DP10_SCHEMA}, "
         f"int contacts, bool first, int model, int spec) -> (Tensor, Tensor)",
         lambda q, v, *rest: (v.new_empty(v.shape), v.new_empty(v.shape)))
def _param_dynamics_jvp_native(q, v, x, forces, wrenches, dq, dv, dx, df, dw,
                               p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                               p_grav, p_arm, p_damp, p_fric, p_fvel,
                               dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                               dp_grav, dp_arm, dp_damp, dp_fric,
                               contacts, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        y = v.new_empty(v.shape)
        try:
            tangents = {"dq": dq, "dv": dv, ("dtau" if first else "da"): dx}
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts,
                                  force_tangents=df, wrench_tangents=dw, **tangents)
            batch.bind(**{"a" if first else "tau": y})
            dy = (_cuda.aba_jvp_cuda if first else _cuda.rnea_jvp_cuda)(
                batch, param_tangents=pt, stream=stream)
            return y, dy
        finally:
            batch.unbind()
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
    fn = _batch.aba_jvp if first else _batch.rnea_jvp
    y, dy = fn(batch, _host_array(q), _host_array(v), _host_array(x),
               _host_array(dq), _host_array(dv), _host_array(dx),
               external_forces=_native_wrenches(wrenches),
               external_force_tangents=_native_wrenches(dw),
               contacts=_OBJECTS[contacts], contact_forces=_as_array(forces),
               contact_force_tangents=_optional_host(df), param_tangents=pt)
    return _from_host(y, v), _from_host(dy, v)


@_native(f"param_dynamics_vjp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         f"Tensor grad, {_P11_SCHEMA}, int grad_mask, bool want_wrenches, int contacts, "
         f"bool first, int model, int spec) "
         f"-> (Tensor, Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, x, forces, wrenches, grad, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, first, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_dynamics_vjp_native(q, v, x, forces, wrenches, grad,
                               p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                               p_grav, p_arm, p_damp, p_fric, p_fvel,
                               grad_mask, want_wrenches, contacts, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    keys = _param_grad_keys(grad_mask)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            if first:
                batch.upload_cotangents_cuda(a_bar=grad.contiguous(), stream=stream)
                res = _cuda.aba_vjp_cuda(batch, param_grads=keys, stream=stream)
                _, x_bar, q_bar, v_bar = res[:4]
                pg = res[4] if keys else None
            else:
                batch.upload_cotangents_cuda(tau_bar=grad.contiguous(), stream=stream)
                res = _cuda.rnea_vjp_cuda(batch, param_grads=keys, stream=stream)
                _, q_bar, v_bar, x_bar = res[:4]
                pg = res[4] if keys else None
            forces_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
            wrench_bar = (_param_wrench_cotangent(
                batch, q, x_bar if first else grad, 1.0 if first else -1.0, _OBJECTS[model], stream)
                if want_wrenches else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return (q_bar, v_bar, x_bar, _optional(forces_bar, v), wrench_bar,
                *_pack_param_grads(pg, grad_mask, v, True))
    fn = _batch.aba_vjp if first else _batch.rnea_vjp
    res = fn(batch, _host_array(q), _host_array(v), _host_array(x), _host_array(grad),
             external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
             contact_forces=_as_array(forces), param_grads=keys)
    if first:
        _, x_bar_h, q_bar_h, v_bar_h = res[:4]
    else:
        _, q_bar_h, v_bar_h, x_bar_h = res[:4]
    idx = 4
    forces_bar = _from_host(res[idx], v) if with_contacts else None
    if with_contacts:
        idx += 1
    pg = res[idx] if keys else None
    q_bar, v_bar, x_bar = _from_host(q_bar_h, v), _from_host(v_bar_h, v), _from_host(x_bar_h, v)
    wrench_bar = (_param_wrench_cotangent(
        batch, q, x_bar if first else grad, 1.0 if first else -1.0, _OBJECTS[model], 0)
        if want_wrenches else v.new_empty(0))
    return (q_bar, v_bar, x_bar, _optional(forces_bar, v), wrench_bar,
            *_pack_param_grads(pg, grad_mask, v, False))


class _ParamDynamicsImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, forces, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, first, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.first = _handle(contacts), first
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        ctx.save_for_backward(q_value, v, x, forces, wrenches, *p11)
        ctx.save_for_forward(q_value, v, x, forces, wrenches, *p11)
        return _call("param_dynamics_fwd", q_value, v, x, forces, wrenches, *p11,
                     ctx.contacts, first, *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_value, v, x, forces, wrenches, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[6 + i])
        want_wrenches = wrenches is not None and ctx.needs_input_grad[5]
        q_bar, v_bar, x_bar, forces_bar, wrench_bar, *p_bars = _call(
            "param_dynamics_vjp", q_value, v, x, forces, wrenches, grad, *p11,
            grad_mask, want_wrenches, ctx.contacts, ctx.first, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, x_bar,
                None if forces is None else forces_bar,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dx, df, dw, *rest):
        torch = _require_torch()
        q_value, v, x, forces, wrenches, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, dy = _call("param_dynamics_jvp", q_value, v, x, forces, wrenches,
                      _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dx, x),
                      _optional_tangent(torch, df, forces), _optional_tangent(torch, dw, wrenches),
                      *p11, *dp10, ctx.contacts, ctx.first, *ctx.native)
        return dy


def _param_dynamics(model, q, v, x, first, external_forces, contacts, contact_forces,
                    mass, com, inertia_com, inertial_params, placements, gravity,
                    armature, damping, friction, friction_velocity,
                    threads, threads_per_block, workspace, tangent_group):
    if workspace is not None:
        raise ValueError(
            "cannot pass a caller-owned workspace= together with per-call parameter arguments; "
            "either upload parameters onto the workspace or omit workspace=")
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, x, contacts, threads, threads_per_block, workspace,
        "tau" if first else "a")
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_dynamics_jvp_group(
            torch, first, model, q, q_value, q_carrier, v, x, forces, wrenches,
            diff_params, p_pose7, p_fvel, contacts, spec, tangent_group)
    p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric = diff_params
    p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
    tracked = tuple(t for t in (v, x, forces, wrenches, *diff_params) if t is not None)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq = tans[0]
        v_primal, dv = unpacked[1].primal, tans[1]
        x_primal, dx = unpacked[2].primal, tans[2]
        idx = 3
        f_primal, df = (unpacked[idx].primal, tans[idx]) if forces is not None else (None, None)
        if forces is not None:
            idx += 1
        w_primal, dw = (unpacked[idx].primal, tans[idx]) if wrenches is not None else (None, None)
        if wrenches is not None:
            idx += 1
        p_primals = []
        dp10 = []
        for t in diff_params:
            if t is not None:
                p_primals.append(unpacked[idx].primal)
                dp10.append(unpacked[idx].tangent)
                idx += 1
            else:
                p_primals.append(None)
                dp10.append(None)
        p_pose7_p = None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal
        p11_p = (p_primals[0], p_primals[1], p_primals[2], p_primals[3], p_pose7_p,
                 p_primals[5], p_primals[6], p_primals[7], p_primals[8], p_primals[9], p_fvel)
        y, dy = _call("param_dynamics_jvp", q_primal, v_primal, x_primal, f_primal, w_primal,
                      dq, dv, dx, df, dw, *p11_p, *dp10, _handle(contacts), first,
                      _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy)
    return _get_function(torch, _ParamDynamicsImpl).apply(
        q_value, q_carrier, v, x, forces, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, first, spec)


def _param_dynamics_jvp_group(torch, first, model, q, q_value, q_carrier, v, x, forces, wrenches,
                              diff_params, p_pose7, p_fvel, contacts, spec, count):
    op = "aba" if first else "rnea"
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, x, forces, wrenches, *diff_params), op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    x_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    p_primals = [_lead_primal(None if u is None else u.primal, count) for u in unpacked[5:]]
    p_pose7_p = _lead_primal(None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal,
                             count)
    p_fvel_p = _lead_primal(p_fvel, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dx = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    dp10 = tuple(None if u is None else u.tangent for u in unpacked[5:])
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream,
                            p_primals[0], p_primals[1], p_primals[2], p_primals[3],
                            p_pose7_p, p_primals[5], p_primals[6], p_primals[7],
                            p_primals[8], p_primals[9], p_fvel_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    if v_primal.is_cuda:
        dy = torch.empty_like(dq)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, x_primal, f_primal, w_primal,
                                  first, c_h)
            fn_cu = _cuda.aba_jvp_group_cuda if first else _cuda.rnea_jvp_group_cuda
            y = fn_cu(batch, count, dq, dv, dx, dy,
                      external_force_tangents=_flat_wrench_tangents(dw),
                      contact_force_tangents=df, param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    fn_cpu = _batch.aba_jvp if first else _batch.rnea_jvp
    y, dy = fn_cpu(batch, *(_host_array(t) for t in (q_primal, v_primal, x_primal, dq, dv, dx)),
                   external_forces=_native_wrenches(w_primal),
                   external_force_tangents=_native_wrenches(dw), contacts=contacts,
                   contact_forces=_as_array(f_primal), contact_force_tangents=_optional_host(df),
                   tangent_group=count, param_tangents=pt)
    return _forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, v_primal))


# ---- Parameterized constrained_aba / impulse_dynamics native ops & autograd Function ------------
@_native(f"param_constrained_fwd(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         f"Tensor? references, Tensor? guess, {_P11_SCHEMA}, int contacts, int settings, "
         f"float restitution, bool first, int model, int spec) -> (Tensor, Tensor)",
         lambda q, v, x, wrenches, references, guess, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         contacts, *rest: (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_fwd_native(q, v, x, wrenches, references, guess,
                                  p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                  p_grav, p_arm, p_damp, p_fric, p_fvel,
                                  contacts, settings, restitution, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    s = _OBJECTS[settings]
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            if first:
                return _cuda.constrained_aba_cuda(
                    batch, settings=s, references=references, lambda_guess=guess, stream=stream)
            return _cuda.impulse_dynamics_cuda(
                batch, restitution=restitution, settings=s, impulse_guess=guess, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    if first:
        y, lam, _ = _batch.constrained_aba(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
            settings=s, references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches))
    else:
        y, lam, _ = _batch.impulse_dynamics(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v),
            restitution=restitution, settings=s, impulse_guess=_as_array(guess))
    return _from_host(y, v), _from_host(lam, v)


@_native(f"param_constrained_jvp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         f"Tensor? references, Tensor? guess, Tensor dq, Tensor dv, Tensor dx, Tensor? dw, "
         f"{_P11_SCHEMA}, {_DP10_SCHEMA}, int contacts, int settings, float restitution, "
         f"bool first, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, x, wrenches, references, guess, dq, dv, dx, dw,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         dp0, dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, contacts, *rest: (
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_jvp_native(q, v, x, wrenches, references, guess, dq, dv, dx, dw,
                                  p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                  p_grav, p_arm, p_damp, p_fric, p_fvel,
                                  dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                                  dp_grav, dp_arm, dp_damp, dp_fric,
                                  contacts, settings, restitution, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    s = _OBJECTS[settings]
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        try:
            tangents = {"dq": dq, "dv": dv, **({"dtau": dx} if first else {})}
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first,
                                      wrench_tangents=dw, **tangents)
            if first:
                res = _cuda.constrained_aba_jvp_cuda(
                    batch, settings=s, references=references, lambda_guess=guess,
                    param_tangents=pt, stream=stream)
            else:
                res = _cuda.impulse_dynamics_jvp_cuda(
                    batch, restitution=restitution, settings=s, impulse_guess=guess,
                    param_tangents=pt, stream=stream)
            return res[0], res[1], res[2], res[3]
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    if first:
        y, lam, dy, dlam, _ = _batch.constrained_aba_jvp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
            _host_array(dq), _host_array(dv), _host_array(dx), settings=s,
            references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches),
            external_force_tangents=_native_wrenches(dw), param_tangents=pt)
    else:
        y, lam, dy, dlam, _ = _batch.impulse_dynamics_jvp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v),
            _host_array(dq), _host_array(dv), restitution=restitution, settings=s,
            impulse_guess=_as_array(guess), param_tangents=pt)
    return _from_host(y, v), _from_host(lam, v), _from_host(dy, v), _from_host(dlam, v)


@_native(f"param_constrained_vjp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         f"Tensor? references, Tensor? guess, Tensor y_bar, Tensor? lam_bar, {_P11_SCHEMA}, "
         f"int grad_mask, bool want_wrenches, int contacts, int settings, float restitution, "
         f"bool first, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, x, wrenches, references, guess, y_bar, lam_bar,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, settings, restitution, first, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_constrained_vjp_native(q, v, x, wrenches, references, guess, y_bar, lam_bar,
                                  p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                  p_grav, p_arm, p_damp, p_fric, p_fvel,
                                  grad_mask, want_wrenches, contacts, settings, restitution,
                                  first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    s = _OBJECTS[settings]
    keys = _param_grad_keys(grad_mask)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            if first:
                res = _cuda.constrained_aba_vjp_cuda(
                    batch, y_bar.contiguous(),
                    lambda_bar=None if lam_bar is None else lam_bar.contiguous(),
                    settings=s, references=references, lambda_guess=guess,
                    param_grads=keys, stream=stream)
                q_bar, v_bar, x_bar = res[2], res[3], res[4]
                pg = res[5] if keys else None
            else:
                res = _cuda.impulse_dynamics_vjp_cuda(
                    batch, y_bar.contiguous(),
                    impulse_bar=None if lam_bar is None else lam_bar.contiguous(),
                    restitution=restitution, settings=s, impulse_guess=guess,
                    param_grads=keys, stream=stream)
                q_bar, v_bar = res[2], res[3]
                x_bar = v.new_zeros(v.shape)
                pg = res[4] if keys else None
            wrench_bar = (_param_wrench_cotangent(batch, q, x_bar, 1.0, _OBJECTS[model], stream)
                          if (first and want_wrenches) else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, x_bar, wrench_bar, *_pack_param_grads(pg, grad_mask, v, True)
    if first:
        res = _batch.constrained_aba_vjp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
            _host_array(y_bar), lambda_bar=_optional_host(lam_bar), settings=s,
            references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches), param_grads=keys)
        q_bar, v_bar, x_bar = _from_host(res[2], v), _from_host(res[3], v), _from_host(res[4], v)
        pg = res[6] if keys else None
    else:
        res = _batch.impulse_dynamics_vjp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v),
            _host_array(y_bar), impulse_bar=_optional_host(lam_bar),
            restitution=restitution, settings=s, impulse_guess=_as_array(guess), param_grads=keys)
        q_bar, v_bar = _from_host(res[2], v), _from_host(res[3], v)
        x_bar = v.new_zeros(v.shape)
        pg = res[5] if keys else None
    wrench_bar = (_param_wrench_cotangent(batch, q, x_bar, 1.0, _OBJECTS[model], 0)
                  if (first and want_wrenches) else v.new_empty(0))
    return q_bar, v_bar, x_bar, wrench_bar, *_pack_param_grads(pg, grad_mask, v, False)


class _ParamConstrainedImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, settings, references, restitution, spec, first,
                guess):
        _bind(ctx, model, spec, contacts, settings)
        ctx.contacts, ctx.settings = _handle(contacts), _handle(settings)
        ctx.restitution, ctx.first = restitution, first
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        ctx.save_for_backward(q_value, v, x, wrenches, references, guess, *p11)
        ctx.save_for_forward(q_value, v, x, wrenches, references, guess, *p11)
        return _call("param_constrained_fwd", q_value, v, x, wrenches, references, guess, *p11,
                     ctx.contacts, ctx.settings, restitution, first, *ctx.native)

    @staticmethod
    def backward(ctx, grad_y, grad_lambda):
        torch = _require_torch()
        q_value, v, x, wrenches, references, guess, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[5 + i])
        want_wrenches = ctx.first and wrenches is not None and ctx.needs_input_grad[4]
        q_bar, v_bar, x_bar, wrench_bar, *p_bars = _call(
            "param_constrained_vjp", q_value, v, x, wrenches, references, guess,
            _tangent(torch, grad_y, v), grad_lambda, *p11, grad_mask, want_wrenches,
            ctx.contacts, ctx.settings, ctx.restitution, ctx.first, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, x_bar if ctx.first else None,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dx, dw, *rest):
        torch = _require_torch()
        q_value, v, x, wrenches, references, guess, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, _, dy, dlam = _call(
            "param_constrained_jvp", q_value, v, x, wrenches, references, guess,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dx, x),
            _optional_tangent(torch, dw, wrenches), *p11, *dp10,
            ctx.contacts, ctx.settings, ctx.restitution, ctx.first, *ctx.native)
        return dy, dlam


def _param_constrained(model, q, v, x, contacts, settings, references, restitution, first,
                       guess, wrenches, mass, com, inertia_com, inertial_params, placements,
                       gravity, armature, damping, friction, friction_velocity,
                       threads, threads_per_block, workspace, tangent_group):
    if workspace is not None:
        raise ValueError(
            "cannot pass a caller-owned workspace= together with per-call parameter arguments; "
            "either upload parameters onto the workspace or omit workspace=")
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, x, contacts, threads, threads_per_block, workspace,
        "tau" if first else "v")
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, guess, v,
                              "lambda_guess" if first else "impulse_guess")
    wrenches = _external_wrenches(torch, model, wrenches, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_constrained_jvp_group(
            torch, first, model, contacts, q_value, q_carrier, v, x, wrenches, references, guess,
            restitution, settings, diff_params, p_pose7, p_fvel, spec, tangent_group)
    tracked_base = (v, x, *(() if wrenches is None else (wrenches,))) if first else (v,)
    tracked = (*tracked_base, *(t for t in diff_params if t is not None))
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq = tans[0]
        v_primal, dv = unpacked[1].primal, tans[1]
        if first:
            x_primal, dx = unpacked[2].primal, tans[2]
            idx = 3
            w_primal, dw = ((unpacked[idx].primal, tans[idx])
                            if wrenches is not None else (None, None))
            if wrenches is not None:
                idx += 1
        else:
            x_primal, dx, w_primal, dw = v_primal, dv, None, None
            idx = 2
        p_primals, dp10 = [], []
        for t in diff_params:
            if t is not None:
                p_primals.append(unpacked[idx].primal)
                dp10.append(unpacked[idx].tangent)
                idx += 1
            else:
                p_primals.append(None)
                dp10.append(None)
        p_pose7_p = None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal
        p11_p = (p_primals[0], p_primals[1], p_primals[2], p_primals[3], p_pose7_p,
                 p_primals[5], p_primals[6], p_primals[7], p_primals[8], p_primals[9], p_fvel)
        y, lam, dy, dlam = _call(
            "param_constrained_jvp", q_primal, v_primal, x_primal, w_primal, references, guess,
            dq, dv, dx, dw, *p11_p, *dp10, _handle(contacts), _handle(settings), restitution,
            first, _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy), _forward_ad.make_dual(lam, dlam)
    return _get_function(torch, _ParamConstrainedImpl).apply(
        q_value, q_carrier, v, x, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, settings, references, restitution, spec, first, guess)


def _param_constrained_jvp_group(torch, first, model, contacts, q_value, q_carrier, v, x,
                                 wrenches, references, guess, restitution, settings,
                                 diff_params, p_pose7, p_fvel, spec, count):
    op = "constrained_aba" if first else "impulse_dynamics"
    vals = (v, x, wrenches, *diff_params) if first else (v, *diff_params)
    unpacked, _ = _tangent_group_unpack(torch, count, q_carrier, vals, op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    if first:
        x_primal = _lead_primal(unpacked[2].primal, count)
        w_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
        dx = _group_tangent(torch, unpacked[2])
        dw = _optional_group_tangent(unpacked[3])
        p_unpacked = unpacked[4:]
    else:
        x_primal, w_primal, dx, dw = v_primal, None, dv, None
        p_unpacked = unpacked[2:]
    refs_p = _lead_primal(references, count)
    guess_p = _lead_primal(guess, count)
    p_primals = [_lead_primal(None if u is None else u.primal, count) for u in p_unpacked]
    p_pose7_p = _lead_primal(None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal,
                             count)
    p_fvel_p = _lead_primal(p_fvel, count)
    dp10 = tuple(None if u is None else u.tangent for u in p_unpacked)
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream,
                            p_primals[0], p_primals[1], p_primals[2], p_primals[3],
                            p_pose7_p, p_primals[5], p_primals[6], p_primals[7],
                            p_primals[8], p_primals[9], p_fvel_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    fd = _contact_layout(contacts)[0]
    if v_primal.is_cuda:
        dy = torch.empty_like(dq)
        dlam = v_primal.new_empty(dq.shape[0], fd)
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, x_primal, w_primal, first)
            if first:
                y, lam = _cuda.constrained_aba_jvp_group_cuda(
                    batch, count, dq, dv, dx, dy, dlam, settings=settings,
                    references=refs_p, lambda_guess=guess_p,
                    external_force_tangents=_flat_wrench_tangents(dw),
                    param_tangents=pt, stream=stream)
            else:
                y, lam = _cuda.impulse_dynamics_jvp_group_cuda(
                    batch, restitution, count, dq, dv, dy, dlam, settings=settings,
                    impulse_guess=guess_p, param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        return (_forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy),
                _forward_ad.make_dual(lam.repeat_interleave(count, dim=0), dlam))
    if first:
        y, lam, dy, dlam, _ = _batch.constrained_aba_jvp(
            batch, contacts, _host_array(q_primal), _host_array(v_primal), _host_array(x_primal),
            _host_array(dq), _host_array(dv), _host_array(dx), settings=settings,
            references=_as_array(refs_p), lambda_guess=_as_array(guess_p),
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), tangent_group=count, param_tangents=pt)
    else:
        y, lam, dy, dlam, _ = _batch.impulse_dynamics_jvp(
            batch, contacts, _host_array(q_primal), _host_array(v_primal),
            _host_array(dq), _host_array(dv), restitution=restitution, settings=settings,
            impulse_guess=_as_array(guess_p), tangent_group=count, param_tangents=pt)
    return (_forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dy, v_primal)),
            _forward_ad.make_dual(_from_host(lam, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dlam, v_primal)))


# ---- Parameterized step / constrained_step native ops & autograd Functions ----------------------
@_native(f"param_step_fwd(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         f"{_P11_SCHEMA}, int contacts, float dt, int model, int spec) -> (Tensor, Tensor)",
         lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape)))
def _param_step_fwd_native(q, v, tau, forces, wrenches,
                           p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                           p_grav, p_arm, p_damp, p_fric, p_fvel,
                           contacts, dt, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            return _cuda.step_cuda(batch, dt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    qn, vn = _batch.step(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt,
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    return _from_host(qn, v), _from_host(vn, v)


@_native(f"param_step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         f"Tensor dq, Tensor dv, Tensor dtau, Tensor? df, Tensor? dw, {_P11_SCHEMA}, {_DP10_SCHEMA}, "
         f"int contacts, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape),
                              v.new_empty(v.shape), v.new_empty(v.shape)))
def _param_step_jvp_native(q, v, tau, forces, wrenches, dq, dv, dtau, df, dw,
                           p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                           p_grav, p_arm, p_damp, p_fric, p_fvel,
                           dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                           dp_grav, dp_arm, dp_damp, dp_fric,
                           contacts, dt, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts,
                                  force_tangents=df, wrench_tangents=dw, dq=dq, dv=dv, dtau=dtau)
            return _cuda.step_jvp_cuda(batch, dt, param_tangents=pt, stream=stream)
        finally:
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
    qn, vn, dqn, dvn = _batch.step_jvp(
        batch, _host_array(q), _host_array(v), _host_array(tau),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt,
        external_forces=_native_wrenches(wrenches), external_force_tangents=_native_wrenches(dw),
        contacts=_OBJECTS[contacts], contact_forces=_as_array(forces),
        contact_force_tangents=_optional_host(df), param_tangents=pt)
    return _from_host(qn, v), _from_host(vn, v), _from_host(dqn, v), _from_host(dvn, v)


@_native(f"param_step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         f"Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, {_P11_SCHEMA}, int grad_mask, "
         f"bool want_wrenches, int contacts, float dt, int model, int spec) "
         f"-> (Tensor, Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, tau, forces, wrenches, v_next, qnb, vnb,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, dt, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_step_vjp_native(q, v, tau, forces, wrenches, v_next, q_next_bar, v_next_bar,
                           p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                           p_grav, p_arm, p_damp, p_fric, p_fvel,
                           grad_mask, want_wrenches, contacts, dt, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    keys = _param_grad_keys(grad_mask)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            res = _cuda.step_vjp_cuda(
                batch, dt, v_next.contiguous(),
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
                param_grads=keys, stream=stream)
            q_bar, v_bar, tau_bar = res[:3]
            pg = res[3] if keys else None
            forces_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
            wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], stream)
                          if want_wrenches else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
                *_pack_param_grads(pg, grad_mask, v, True))
    res = _batch.step_vjp(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt, _host_array(v_next),
        q_next_bar=_optional_host(q_next_bar), v_next_bar=_optional_host(v_next_bar),
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces), param_grads=keys)
    q_bar, v_bar, tau_bar = _from_host(res[0], v), _from_host(res[1], v), _from_host(res[2], v)
    idx = 3
    forces_bar = _from_host(res[idx], v) if with_contacts else None
    if with_contacts:
        idx += 1
    pg = res[idx] if keys else None
    wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], 0)
                  if want_wrenches else v.new_empty(0))
    return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
            *_pack_param_grads(pg, grad_mask, v, False))


class _ParamStepImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, dt, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.dt = _handle(contacts), dt
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        q_next, v_next = _call("param_step_fwd", q_value, v, tau, forces, wrenches, *p11,
                               ctx.contacts, dt, *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, v_next, *p11)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches, *p11)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v):
        q_value, v, tau, forces, wrenches, v_next, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[6 + i])
        want_wrenches = wrenches is not None and ctx.needs_input_grad[5]
        q_bar, v_bar, tau_bar, forces_bar, wrench_bar, *p_bars = _call(
            "param_step_vjp", q_value, v, tau, forces, wrenches, v_next, grad_carrier, grad_v,
            *p11, grad_mask, want_wrenches, ctx.contacts, ctx.dt, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, tau_bar,
                None if forces is None else forces_bar,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dtau, df, dw, *rest):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, _, dq_next, dv_next = _call(
            "param_step_jvp", q_value, v, tau, forces, wrenches,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, df, forces), _optional_tangent(torch, dw, wrenches),
            *p11, *dp10, ctx.contacts, ctx.dt, *ctx.native)
        return None, dq_next, dv_next


def _param_step(model, q, v, tau, dt, external_forces, contacts, contact_forces,
                mass, com, inertia_com, inertial_params, placements, gravity,
                armature, damping, friction, friction_velocity,
                threads, threads_per_block, workspace, tangent_group):
    if workspace is not None:
        raise ValueError(
            "cannot pass a caller-owned workspace= together with per-call parameter arguments; "
            "either upload parameters onto the workspace or omit workspace=")
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, tau, contacts, threads, threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_step_jvp_group(
            torch, model, q, q_value, q_carrier, v, tau, dt, forces, wrenches,
            diff_params, p_pose7, p_fvel, contacts, spec, tangent_group)
    tracked = tuple(t for t in (v, tau, forces, wrenches, *diff_params) if t is not None)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq, dv, dtau = tans[0], tans[1], tans[2]
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 3
        f_primal, df = (unpacked[idx].primal, tans[idx]) if forces is not None else (None, None)
        if forces is not None:
            idx += 1
        w_primal, dw = (unpacked[idx].primal, tans[idx]) if wrenches is not None else (None, None)
        if wrenches is not None:
            idx += 1
        p_primals, dp10 = [], []
        for t in diff_params:
            if t is not None:
                p_primals.append(unpacked[idx].primal)
                dp10.append(unpacked[idx].tangent)
                idx += 1
            else:
                p_primals.append(None)
                dp10.append(None)
        p_pose7_p = None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal
        p11_p = (p_primals[0], p_primals[1], p_primals[2], p_primals[3], p_pose7_p,
                 p_primals[5], p_primals[6], p_primals[7], p_primals[8], p_primals[9], p_fvel)
        qn, vn, dqn, dvn = _call(
            "param_step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal,
            dq, dv, dtau, df, dw, *p11_p, *dp10, _handle(contacts), dt,
            _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn), dqn)
        return _step_result(model, q, qn, carrier), _forward_ad.make_dual(vn, dvn)
    value, carrier, v_next = _get_function(torch, _ParamStepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, dt, spec)
    return _step_result(model, q, value, carrier), v_next


def _param_step_jvp_group(torch, model, q, q_value, q_carrier, v, tau, dt, forces, wrenches,
                          diff_params, p_pose7, p_fvel, contacts, spec, count):
    unpacked, _ = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches, *diff_params), "step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    p_primals = [_lead_primal(None if u is None else u.primal, count) for u in unpacked[5:]]
    p_pose7_p = _lead_primal(None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal,
                             count)
    p_fvel_p = _lead_primal(p_fvel, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    dp10 = tuple(None if u is None else u.tangent for u in unpacked[5:])
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream,
                            p_primals[0], p_primals[1], p_primals[2], p_primals[3],
                            p_pose7_p, p_primals[5], p_primals[6], p_primals[7],
                            p_primals[8], p_primals[9], p_fvel_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    if v_primal.is_cuda:
        dq_next = torch.empty_like(dq)
        dv_next = torch.empty_like(dv)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, tau_primal, f_primal, w_primal,
                                  True, c_h)
            qn, vn = _cuda.step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau, dq_next, dv_next,
                external_force_tangents=_flat_wrench_tangents(dw),
                contact_force_tangents=df, param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        qn_rep = qn.repeat_interleave(count, dim=0)
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep), dq_next)
        return (_step_result(model, q, qn_rep, carrier),
                _forward_ad.make_dual(vn.repeat_interleave(count, dim=0), dv_next))
    qn, vn, dq_next, dv_next = _batch.step_jvp(
        batch, _host_array(q_primal), _host_array(v_primal), _host_array(tau_primal),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt,
        external_forces=_native_wrenches(w_primal), external_force_tangents=_native_wrenches(dw),
        contacts=contacts, contact_forces=_as_array(f_primal),
        contact_force_tangents=_optional_host(df), tangent_group=count, param_tangents=pt)
    qn_rep = _from_host(qn, v_primal).repeat_interleave(count, dim=0)
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep),
                                    _from_host(dq_next, v_primal))
    return (_step_result(model, q, qn_rep, carrier),
            _forward_ad.make_dual(_from_host(vn, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dv_next, v_primal)))


def _param_applied_torque_cuda(q, tau, forces, applied, model, spec,
                               p_pose7, p_trans, dq=None, dforces=None,
                               dp_place=None, dp_trans=None):
    """On CUDA, tau + J_a^T f_a (and optional tangent) respecting uploaded placements."""
    if _OBJECTS[applied] is None:
        return tau if dq is None else (tau, None)
    batch, attached, mask_box = _param_call_batch(model, applied, spec, tau)
    stream = _stream(tau)
    _upload_call_parameters(batch, _OBJECTS[model], tau, stream,
                            None, None, None, None, p_pose7, p_trans,
                            None, None, None, None, None, mask_box)
    try:
        batch.upload_cuda(q=q.contiguous(), stream=stream)
        batch.upload_contact_forces_cuda(
            forces.contiguous(),
            None if dforces is None else dforces.contiguous(), stream=stream)
        if dq is None:
            y = _cuda.contact_jacobian_transpose_matvec_cuda(batch, stream=stream)
            return tau + y
        batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
        pt = {}
        if dp_place is not None:
            pt["placements"] = dp_place.contiguous()
        if dp_trans is not None:
            pt["translations"] = dp_trans.contiguous()
        y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(
            batch, param_tangents=pt if pt else None, stream=stream)
        return tau + y, dy
    finally:
        batch.clear_contact_force_tangents()
        _detach_contacts(batch, attached)


@_native(f"param_constrained_step_fwd(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         f"Tensor? wrenches, Tensor? references, Tensor? guess, {_P11_SCHEMA}, int contacts, "
         f"int settings, int applied, float dt, int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, guess,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_step_fwd_native(q, v, tau, forces, wrenches, references, guess,
                                       p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                       p_grav, p_arm, p_damp, p_fric, p_fvel,
                                       contacts, settings, applied, dt, model, spec):
    s = _OBJECTS[settings]
    if v.is_cuda:
        effective = _param_applied_torque_cuda(
            q, tau, forces, applied, model, spec, p_pose7, p_trans)
        batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                                p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            return _cuda.constrained_step_cuda(
                batch, dt, settings=s, references=references, lambda_guess=guess, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    batch, _, mask_box = _param_call_batch(model, contacts, spec, v)
    _upload_call_parameters(batch, _OBJECTS[model], v, 0,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    qn, vn, lam, _ = _batch.constrained_step(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        settings=s, references=_as_array(references), lambda_guess=_as_array(guess),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces))
    return _from_host(qn, v), _from_host(vn, v), _from_host(lam, v)


@_native(f"param_constrained_step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         f"Tensor? wrenches, Tensor? references, Tensor? guess, Tensor dq, Tensor dv, Tensor dtau, "
         f"Tensor? df, Tensor? dw, {_P11_SCHEMA}, {_DP10_SCHEMA}, int contacts, int settings, "
         f"int applied, float dt, int model, int spec) "
         f"-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, guess, dq, dv, dtau, df, dw,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         dp0, dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_step_jvp_native(q, v, tau, forces, wrenches, references, guess,
                                       dq, dv, dtau, df, dw,
                                       p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                       p_grav, p_arm, p_damp, p_fric, p_fvel,
                                       dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                                       dp_grav, dp_arm, dp_damp, dp_fric,
                                       contacts, settings, applied, dt, model, spec):
    s = _OBJECTS[settings]
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        effective, d_eff = _param_applied_torque_cuda(
            q, tau, forces, applied, model, spec, p_pose7, p_trans,
            dq=dq, dforces=df, dp_place=dp_place, dp_trans=dp_trans)
        eff_dtau = dtau if d_eff is None else dtau + d_eff
        batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                                p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True,
                                      wrench_tangents=dw, dq=dq, dv=dv, dtau=eff_dtau)
            return _cuda.constrained_step_jvp_cuda(
                batch, dt, settings=s, references=references, lambda_guess=guess,
                param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    batch, _, mask_box = _param_call_batch(model, contacts, spec, v)
    _upload_call_parameters(batch, _OBJECTS[model], v, 0,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    qn, vn, lam, dqn, dvn, dlam, _ = _batch.constrained_step_jvp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt, settings=s,
        references=_as_array(references), lambda_guess=_as_array(guess),
        external_forces=_native_wrenches(wrenches), external_force_tangents=_native_wrenches(dw),
        applied=_OBJECTS[applied], applied_forces=_as_array(forces),
        applied_force_tangents=_optional_host(df), param_tangents=pt)
    return (_from_host(qn, v), _from_host(vn, v), _from_host(lam, v),
            _from_host(dqn, v), _from_host(dvn, v), _from_host(dlam, v))


@_native(f"param_constrained_step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         f"Tensor? wrenches, Tensor? references, Tensor? lam, Tensor v_next, Tensor? q_next_bar, "
         f"Tensor? v_next_bar, Tensor? lambda_bar, {_P11_SCHEMA}, int grad_mask, "
         f"bool want_wrenches, int contacts, int settings, int applied, float dt, int model, "
         f"int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, tau, forces, wrenches, references, lam, v_next, qnb, vnb, lb,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, settings, applied, dt, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_constrained_step_vjp_native(q, v, tau, forces, wrenches, references, lam, v_next,
                                       q_next_bar, v_next_bar, lambda_bar,
                                       p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                       p_grav, p_arm, p_damp, p_fric, p_fvel,
                                       grad_mask, want_wrenches, contacts, settings, applied,
                                       dt, model, spec):
    s = _OBJECTS[settings]
    with_applied = _OBJECTS[applied] is not None
    keys = _param_grad_keys(grad_mask)
    if v.is_cuda:
        effective = _param_applied_torque_cuda(
            q, tau, forces, applied, model, spec, p_pose7, p_trans)
        batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                                p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            res = _cuda.constrained_step_vjp_cuda(
                batch, dt, v_next.contiguous(),
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
                lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
                settings=s, references=references, lambda_guess=lam,
                param_grads=keys, stream=stream)
            q_bar, v_bar, tau_bar = res[1], res[2], res[3]
            pg = dict(res[4]) if keys else None
            wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], stream)
                          if want_wrenches else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        forces_bar = None
        if with_applied:
            app_batch, app_attached, app_mask = _param_call_batch(model, applied, spec, v)
            _upload_call_parameters(app_batch, _OBJECTS[model], v, stream,
                                    None, None, None, None, p_pose7, p_trans,
                                    None, None, None, None, None, app_mask)
            app_keys = [k for k in ("placements", "translations") if keys and k in keys]
            try:
                app_batch.upload_cuda(q=q.contiguous(), stream=stream)
                app_batch.upload_contact_forces_cuda(forces.contiguous(), stream=stream)
                app_res = _cuda.contact_jacobian_transpose_matvec_vjp_cuda(
                    app_batch, tau_bar.contiguous(),
                    param_grads=app_keys if app_keys else None, stream=stream)
                q_bar = q_bar + app_res[1]
                forces_bar = app_res[2]
                if app_keys:
                    for k in app_keys:
                        pg[k] = pg[k] + app_res[3][k]
            finally:
                _detach_contacts(app_batch, app_attached)
        return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
                *_pack_param_grads(pg, grad_mask, v, True))
    batch, _, mask_box = _param_call_batch(model, contacts, spec, v)
    _upload_call_parameters(batch, _OBJECTS[model], v, 0,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    res = _batch.constrained_step_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        _host_array(v_next), q_next_bar=_optional_host(q_next_bar),
        v_next_bar=_optional_host(v_next_bar), lambda_bar=_optional_host(lambda_bar),
        settings=s, references=_as_array(references), lambda_guess=_as_array(lam),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces), param_grads=keys)
    q_bar, v_bar, tau_bar = _from_host(res[1], v), _from_host(res[2], v), _from_host(res[3], v)
    idx = 4
    forces_bar = _from_host(res[idx], v) if with_applied else None
    if with_applied:
        idx += 1
    # res[idx] is PyConstraintResult
    idx += 1
    pg = res[idx] if keys else None
    wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], 0)
                  if want_wrenches else v.new_empty(0))
    return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
            *_pack_param_grads(pg, grad_mask, v, False))


class _ParamConstrainedStepImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, settings, references, guess, applied, dt, spec):
        _bind(ctx, model, spec, contacts, settings, applied)
        ctx.contacts, ctx.settings, ctx.applied = _handle(contacts), _handle(settings), _handle(applied)
        ctx.dt = dt
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        q_next, v_next, lam = _call(
            "param_constrained_step_fwd", q_value, v, tau, forces, wrenches, references, guess,
            *p11, ctx.contacts, ctx.settings, ctx.applied, dt, *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, references, guess, v_next, *p11)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches, references, guess, *p11)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next, lam

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v, grad_lambda):
        q_value, v, tau, forces, wrenches, references, guess, v_next, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[6 + i])
        want_wrenches = wrenches is not None and ctx.needs_input_grad[5]
        q_bar, v_bar, tau_bar, forces_bar, wrench_bar, *p_bars = _call(
            "param_constrained_step_vjp", q_value, v, tau, forces, wrenches, references, guess,
            v_next, grad_carrier, grad_v, grad_lambda, *p11, grad_mask, want_wrenches,
            ctx.contacts, ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, tau_bar,
                None if forces is None else forces_bar,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dtau, df, dw, *rest):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches, references, guess, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, _, _, dq_next, dv_next, dlam = _call(
            "param_constrained_step_jvp", q_value, v, tau, forces, wrenches, references, guess,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, df, forces), _optional_tangent(torch, dw, wrenches),
            *p11, *dp10, ctx.contacts, ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        return None, dq_next, dv_next, dlam


def _param_constrained_step(model, contacts, q, v, tau, dt, settings, references, lambda_guess,
                            external_forces, applied, applied_forces,
                            mass, com, inertia_com, inertial_params, placements, gravity,
                            armature, damping, friction, friction_velocity,
                            threads, threads_per_block, workspace, tangent_group):
    if workspace is not None:
        raise ValueError(
            "cannot pass a caller-owned workspace= together with per-call parameter arguments; "
            "either upload parameters onto the workspace or omit workspace=")
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, tau, contacts, threads, threads_per_block, workspace)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    forces = None if applied is None else _contact_forces(torch, applied, applied_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_constrained_step_jvp_group(
            torch, model, contacts, q, q_value, q_carrier, v, tau, dt, references, guess,
            forces, applied, wrenches, settings, diff_params, p_pose7, p_fvel, spec, tangent_group)
    tracked = tuple(t for t in (v, tau, forces, wrenches, *diff_params) if t is not None)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq, dv, dtau = tans[0], tans[1], tans[2]
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 3
        f_primal, df = (unpacked[idx].primal, tans[idx]) if forces is not None else (None, None)
        if forces is not None:
            idx += 1
        w_primal, dw = (unpacked[idx].primal, tans[idx]) if wrenches is not None else (None, None)
        if wrenches is not None:
            idx += 1
        p_primals, dp10 = [], []
        for t in diff_params:
            if t is not None:
                p_primals.append(unpacked[idx].primal)
                dp10.append(unpacked[idx].tangent)
                idx += 1
            else:
                p_primals.append(None)
                dp10.append(None)
        p_pose7_p = None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal
        p11_p = (p_primals[0], p_primals[1], p_primals[2], p_primals[3], p_pose7_p,
                 p_primals[5], p_primals[6], p_primals[7], p_primals[8], p_primals[9], p_fvel)
        qn, vn, lam, dqn, dvn, dlam = _call(
            "param_constrained_step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal,
            references, guess, dq, dv, dtau, df, dw, *p11_p, *dp10, _handle(contacts),
            _handle(settings), _handle(applied), dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn), dqn)
        return (_step_result(model, q, qn, carrier),
                _forward_ad.make_dual(vn, dvn),
                _forward_ad.make_dual(lam, dlam))
    value, carrier, v_next, lam = _get_function(torch, _ParamConstrainedStepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, settings, references, guess, applied, dt, spec)
    return _step_result(model, q, value, carrier), v_next, lam


def _param_constrained_step_jvp_group(torch, model, contacts, q, q_value, q_carrier, v, tau, dt,
                                      references, guess, forces, applied, wrenches, settings,
                                      diff_params, p_pose7, p_fvel, spec, count):
    unpacked, _ = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches, *diff_params), "constrained_step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    refs_p = _lead_primal(references, count)
    guess_p = _lead_primal(guess, count)
    p_primals = [_lead_primal(None if u is None else u.primal, count) for u in unpacked[5:]]
    p_pose7_p = _lead_primal(None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal,
                             count)
    p_fvel_p = _lead_primal(p_fvel, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    dp10 = tuple(None if u is None else u.tangent for u in unpacked[5:])
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream,
                            p_primals[0], p_primals[1], p_primals[2], p_primals[3],
                            p_pose7_p, p_primals[5], p_primals[6], p_primals[7],
                            p_primals[8], p_primals[9], p_fvel_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    fd = _contact_layout(contacts)[0]
    if v_primal.is_cuda:
        if applied is not None:
            raise ValueError("tangent_group > 1 on CUDA constrained_step does not support applied=")
        da = torch.empty_like(dq)
        dq_next = torch.empty_like(dq)
        dv_next = torch.empty_like(dv)
        dlam = v_primal.new_empty(dq.shape[0], fd)
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, tau_primal, w_primal, True)
            qn, vn, lam = _cuda.constrained_step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau, da, dq_next, dv_next, dlam,
                settings=settings, references=refs_p, lambda_guess=guess_p,
                external_force_tangents=_flat_wrench_tangents(dw),
                param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        qn_rep = qn.repeat_interleave(count, dim=0)
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep), dq_next)
        return (_step_result(model, q, qn_rep, carrier),
                _forward_ad.make_dual(vn.repeat_interleave(count, dim=0), dv_next),
                _forward_ad.make_dual(lam.repeat_interleave(count, dim=0), dlam))
    qn, vn, lam, dq_next, dv_next, dlam, _ = _batch.constrained_step_jvp(
        batch, contacts, _host_array(q_primal), _host_array(v_primal), _host_array(tau_primal),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt, settings=settings,
        references=_as_array(refs_p), lambda_guess=_as_array(guess_p),
        external_forces=_native_wrenches(w_primal), external_force_tangents=_native_wrenches(dw),
        applied=applied, applied_forces=_as_array(f_primal),
        applied_force_tangents=_optional_host(df), tangent_group=count, param_tangents=pt)
    qn_rep = _from_host(qn, v_primal).repeat_interleave(count, dim=0)
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep),
                                    _from_host(dq_next, v_primal))
    return (_step_result(model, q, qn_rep, carrier),
            _forward_ad.make_dual(_from_host(vn, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dv_next, v_primal)),
            _forward_ad.make_dual(_from_host(lam, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dlam, v_primal)))


# ---- Dense RNEA parameter regressors & Jacobians in articulus.torch -----------------------------
@_native("joint_torque_regressor_native(Tensor q, Tensor v, Tensor a, Tensor? wrenches, "
         "bool placements, bool gravity, bool armature, bool damping, bool friction, "
         "int model, int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, a, wrenches, placements, gravity, armature, damping, friction, model, spec: (
             v.new_empty(v.shape[0], v.shape[1], _model_layout(_OBJECTS[model]).num_bodies * 10),
             (v.new_empty(v.shape[0], v.shape[1], _model_layout(_OBJECTS[model]).num_bodies * 6)
              if placements else v.new_empty(0)),
             v.new_empty(v.shape[0], v.shape[1], 3) if gravity else v.new_empty(0),
             v.new_empty(v.shape) if armature else v.new_empty(0),
             v.new_empty(v.shape) if damping else v.new_empty(0),
             v.new_empty(v.shape) if friction else v.new_empty(0)))
def _joint_torque_regressor_native(q, v, a, wrenches, placements, gravity, armature, damping,
                                   friction, model, spec):
    batch = _call_workspace(model, spec, v)
    multi = placements or gravity or armature or damping or friction
    if v.is_cuda:
        stream = _stream(v)
        batch.upload_cuda(q=q.contiguous(), v=v.contiguous(), a=a.contiguous(), stream=stream)
        if wrenches is not None:
            batch.upload_external_forces_cuda(
                wrenches.reshape(wrenches.shape[0], -1).contiguous(), None, stream=stream)
        try:
            res = _cuda.joint_torque_regressor_cuda(
                batch, placements=placements, gravity=gravity, armature=armature,
                damping=damping, friction=friction, stream=stream)
        finally:
            if wrenches is not None:
                batch.clear_external_forces()
        if not multi:
            return (res, *(v.new_empty(0) for _ in range(5)))
        return (res["inertial_params"],
                res["placements"] if placements else v.new_empty(0),
                res["gravity"] if gravity else v.new_empty(0),
                res["armature"] if armature else v.new_empty(0),
                res["damping"] if damping else v.new_empty(0),
                res["friction"] if friction else v.new_empty(0))
    res = _batch.joint_torque_regressor(
        batch, _host_array(q), _host_array(v), _host_array(a),
        placements=placements, gravity=gravity, armature=armature,
        damping=damping, friction=friction, external_forces=_native_wrenches(wrenches))
    if not multi:
        return (_from_host(res, v), *(v.new_empty(0) for _ in range(5)))
    return (_from_host(res["inertial_params"], v),
            _from_host(res["placements"], v) if placements else v.new_empty(0),
            _from_host(res["gravity"], v) if gravity else v.new_empty(0),
            _from_host(res["armature"], v) if armature else v.new_empty(0),
            _from_host(res["damping"], v) if damping else v.new_empty(0),
            _from_host(res["friction"], v) if friction else v.new_empty(0))


@_native("rnea_gravity_jacobian_native(Tensor q, int model, int spec) -> Tensor",
         lambda q, model, spec: q.new_empty(q.shape[0], _model_layout(_OBJECTS[model]).nv, 3))
def _rnea_gravity_jacobian_native(q, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        batch.upload_cuda(q=q.contiguous(), stream=stream)
        return _cuda.rnea_gravity_jacobian_cuda(batch, stream=stream)
    return _from_host(_batch.rnea_gravity_jacobian(batch, _host_array(q)), q)


@_native("rnea_joint_dynamics_jacobian_native(Tensor v, Tensor a, bool armature, bool damping, "
         "bool friction, int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda v, a, armature, damping, friction, model, spec: (
             v.new_empty(v.shape) if armature else v.new_empty(0),
             v.new_empty(v.shape) if damping else v.new_empty(0),
             v.new_empty(v.shape) if friction else v.new_empty(0)))
def _rnea_joint_dynamics_jacobian_native(v, a, armature, damping, friction, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        batch.upload_cuda(v=v.contiguous(), a=a.contiguous(), stream=stream)
        oa, od, of = _cuda.rnea_joint_dynamics_jacobian_cuda(
            batch, armature=armature, damping=damping, friction=friction, stream=stream)
        return (oa if armature else v.new_empty(0),
                od if damping else v.new_empty(0),
                of if friction else v.new_empty(0))
    oa, od, of = _batch.rnea_joint_dynamics_jacobian(
        batch, _host_array(v), _host_array(a),
        armature=armature, damping=damping, friction=friction)
    return (_from_host(oa, v) if armature else v.new_empty(0),
            _from_host(od, v) if damping else v.new_empty(0),
            _from_host(of, v) if friction else v.new_empty(0))


def joint_torque_regressor(model: Any, q: Any, v: Any, a: Any, *, placements: bool = False,
                           gravity: bool = False, armature: bool = False, damping: bool = False,
                           friction: bool = False, joint_dynamics: bool = False,
                           external_forces: Any = None, threads: int = 0,
                           threads_per_block: int = 0, workspace: Any = None):
    """Batched dense RNEA inertial torque regressor Y(q, v, a) of shape `(batch, nv, 10 * nb)` on
    CPU or CUDA. When any optional Jacobian flag (`placements`, `gravity`, `armature`, `damping`,
    `friction`, `joint_dynamics`) is True, returns a dict containing `'inertial_params'` plus each
    requested Jacobian."""
    torch = _require_torch()
    if joint_dynamics:
        armature = damping = friction = True
    q_value, _, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, q_value)
    _check_state(torch, a, "a", nv, q_value)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    Y, P, G, A, D, F = _call(
        "joint_torque_regressor_native", q_value.detach(), v.detach(), a.detach(),
        None if wrenches is None else wrenches.detach(),
        placements, gravity, armature, damping, friction, _handle(model), _handle(spec))
    if not (placements or gravity or armature or damping or friction):
        return Y
    out = {"inertial_params": Y}
    if placements:
        out["placements"] = P
    if gravity:
        out["gravity"] = G
    if armature:
        out["armature"] = A
    if damping:
        out["damping"] = D
    if friction:
        out["friction"] = F
    return out


def rnea_gravity_jacobian(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                          workspace: Any = None):
    """Lightweight O(N_b) dense gravity Jacobian d(tau)/d(g) of shape `(batch, nv, 3)` on CPU or
    CUDA."""
    q_value, _, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    return _call("rnea_gravity_jacobian_native", q_value.detach(), _handle(model), _handle(spec))


def rnea_joint_dynamics_jacobian(model: Any, v: Any, a: Any, *, armature: bool = True,
                                 damping: bool = True, friction: bool = True, threads: int = 0,
                                 threads_per_block: int = 0, workspace: Any = None):
    """Standalone O(nv) joint-dynamics Jacobian diagonals `(d_armature, d_damping, d_friction)`,
    each `(batch, nv)` or None when disabled, on CPU or CUDA."""
    torch = _require_torch()
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, v)
    _check_state(torch, a, "a", nv, v)
    spec = workspace if workspace is not None else (threads_per_block if v.is_cuda else threads)
    oa, od, of = _call("rnea_joint_dynamics_jacobian_native", v.detach(), a.detach(),
                       armature, damping, friction, _handle(model), _handle(spec))
    return (oa if armature else None, od if damping else None, of if friction else None)


def log_cholesky_to_inertial_params(theta: Any):
    """Map unconstrained Log-Cholesky parameters `theta` of shape `(..., 10)` onto physically
    consistent standard barycentric inertial parameters `pi` of shape `(..., 10)` =
    `[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]` via the 4x4 SPD pseudo-inertia `J = L L^T`.
    Differentiable in reverse mode, forward_ad, `torch.compile`, and CUDA graphs."""
    torch = _require_torch()
    if theta.ndim < 1 or theta.shape[-1] != 10:
        raise ValueError(f"theta must have trailing dimension 10; got shape {tuple(theta.shape)}")
    d0 = torch.exp(theta[..., 0])
    d1 = torch.exp(theta[..., 1])
    d2 = torch.exp(theta[..., 2])
    d3 = torch.exp(theta[..., 3])
    l10, l20, l21, l30, l31, l32 = (theta[..., i] for i in range(4, 10))
    j00 = d0 * d0
    j10 = l10 * d0
    j11 = l10 * l10 + d1 * d1
    j20 = l20 * d0
    j21 = l20 * l10 + l21 * d1
    j22 = l20 * l20 + l21 * l21 + d2 * d2
    j30 = l30 * d0
    j31 = l30 * l10 + l31 * d1
    j32 = l30 * l20 + l31 * l21 + l32 * d2
    j33 = l30 * l30 + l31 * l31 + l32 * l32 + d3 * d3
    return torch.stack([
        j33, j30, j31, j32,
        j11 + j22, -j10, j00 + j22, -j20, -j21, j00 + j11,
    ], dim=-1)


def inertial_params_to_log_cholesky(pi: Any):
    """Inverse map from standard barycentric inertial parameters `pi` of shape `(..., 10)` to
    unconstrained Log-Cholesky parameters `theta` of shape `(..., 10)`. Raises a Cholesky error if
    any 4x4 pseudo-inertia `J(pi)` is not strictly positive definite."""
    torch = _require_torch()
    if pi.ndim < 1 or pi.shape[-1] != 10:
        raise ValueError(f"pi must have trailing dimension 10; got shape {tuple(pi.shape)}")
    m, hx, hy, hz = pi[..., 0], pi[..., 1], pi[..., 2], pi[..., 3]
    ixx, ixy, iyy, ixz, iyz, izz = (pi[..., i] for i in range(4, 10))
    j00 = 0.5 * (-ixx + iyy + izz)
    j11 = 0.5 * (ixx - iyy + izz)
    j22 = 0.5 * (ixx + iyy - izz)
    j10, j20, j21 = -ixy, -ixz, -iyz
    row0 = torch.stack([j00, j10, j20, hx], dim=-1)
    row1 = torch.stack([j10, j11, j21, hy], dim=-1)
    row2 = torch.stack([j20, j21, j22, hz], dim=-1)
    row3 = torch.stack([hx, hy, hz, m], dim=-1)
    J = torch.stack([row0, row1, row2, row3], dim=-2)
    L = torch.linalg.cholesky(J)
    return torch.stack([
        torch.log(L[..., 0, 0]), torch.log(L[..., 1, 1]),
        torch.log(L[..., 2, 2]), torch.log(L[..., 3, 3]),
        L[..., 1, 0], L[..., 2, 0], L[..., 2, 1],
        L[..., 3, 0], L[..., 3, 1], L[..., 3, 2],
    ], dim=-1)


_WITHOUT_OUT = {"SE3", "SO3", "SE2", "Configuration", "make_workspace", "upload_inertias",
                "upload_placements", "upload_gravity", "upload_armature", "upload_damping",
                "upload_friction", "joint_torque_regressor", "rnea_gravity_jacobian",
                "rnea_joint_dynamics_jacobian", "log_cholesky_to_inertial_params",
                "inertial_params_to_log_cholesky", "cuda_graph", "CudaGraph",
                "tangent_group", "clear_parameter_overrides", "clear_traced_objects_cache"}
for _name in __all__:
    if _name not in _WITHOUT_OUT and callable(globals()[_name]):
        globals()[_name] = _with_out(globals()[_name])


# Every public op takes its arguments on one device (see _one_device).
for _name in [name for name in __all__ if name not in {
        "SE3", "SO3", "SE2", "Configuration", "make_workspace", "upload_inertias", "upload_placements", "upload_gravity",
        "upload_armature", "upload_damping", "upload_friction", "cuda_graph", "CudaGraph",
        "tangent_group", "clear_parameter_overrides", "clear_traced_objects_cache"}]:
    globals()[_name] = _one_device(globals()[_name])
for _class in (SE3, SO3, SE2):
    for _name in ("compose", "integrate", "act"):
        setattr(_class, _name, _one_device(getattr(_class, _name)))
    _class.__matmul__ = _class.compose
del _name, _class

_register_natives()
