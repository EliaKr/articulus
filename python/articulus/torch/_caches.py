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


# id(model) -> (model, layout); entries are released with the model's workspaces (see
# _release_unused_workspaces).
_LAYOUT_CACHE: dict[int, tuple[Any, _Layout, int]] = {}


atexit.register(_LAYOUT_CACHE.clear)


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


def _as_array(tensor):
    return None if tensor is None else _host_array(tensor)


def _optional(result, like):
    """An optional native output: `result`, or a (batch, 0) tensor in its place."""
    return like.new_empty(like.shape[0], 0) if result is None else result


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


# ---- the contact accelerations and Jc^T lambda -----------------------------------------------------
_FORCES = lambda *args: (args[0].shape[0], _force_dimension(args[-3]))  # noqa: E731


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


# ---- semi-implicit Euler steps -------------------------------------------------------------------
_STEP = lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape))  # noqa: E731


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


def _step_dt(dt) -> float:
    dt = float(dt)
    if not math.isfinite(dt):
        raise ValueError("dt must be finite")
    return dt


# ---- integrate, difference, interpolate --------------------------------------------------------
# q is (value, carrier) as for the dynamics: the natives read the (batch, nq) value, and the
# configuration tangents and cotangents are (batch, nv), each joint's body tangent. The outputs
# that are configurations come back as (value, carrier) like step's q_next.
_Q = _like(0)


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


# Dedicated parameter-call workspace caches (isolated from plain shared-parameter workspaces).
# Each entry keeps a mutable [active_mask] so repeated calls with the same active parameter subset
# never call clear_parameter_overrides() and stay 100% CUDA-graph capture safe.
_PARAM_CPU_CACHE: dict[tuple, tuple[Any, Any, list[int], int]] = {}


_PARAM_CUDA_CACHE: dict[tuple, tuple[Any, Any, Any, Any, list[int], int]] = {}


_NOMINAL_PARAM_CACHE: dict[tuple, tuple[Any, int, tuple]] = {}


atexit.register(_PARAM_CPU_CACHE.clear)


atexit.register(_PARAM_CUDA_CACHE.clear)


atexit.register(_NOMINAL_PARAM_CACHE.clear)
