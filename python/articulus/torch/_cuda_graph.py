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
    _CUDA_CONTACT_CACHE,
    _CUDA_WORKSPACE_CACHE,
    _PARAM_CUDA_CACHE,
    _require_torch,
)
from ._manifold import (
    Configuration,
    SE2,
    SE3,
    SO3,
)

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
