"""Shared PyTorch test helpers for articulus Python tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import articulus as arti
import articulus.torch as at
from conftest import fixed_base_model, floating_base_model, sample_q

HAS_CUDA = arti.cuda is not None and arti.cuda.is_available() and torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(
    not HAS_CUDA,
    reason="no CUDA build or device available (for articulus, or for PyTorch)",
)
DEVICES = ["cpu", pytest.param("cuda", marks=needs_cuda)]
AVAILABLE_DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def leaf(
    shape,
    seed: int = 0,
    device="cpu",
    *,
    dtype=torch.float64,
    requires_grad: bool = True,
    bound: float = 1.0,
):
    """Create a deterministic uniform `[-bound, bound]` tensor leaf."""
    rng = np.random.default_rng(seed)
    return torch.tensor(
        rng.uniform(-bound, bound, shape),
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    )


def device_leaf(
    shape,
    device="cpu",
    seed: int = 0,
    dtype=torch.float64,
    *,
    requires_grad: bool = True,
    bound: float = 1.0,
):
    """Same as `leaf`, with `(shape, device, seed, dtype)` positional order."""
    return leaf(shape, seed, device, dtype=dtype, requires_grad=requires_grad, bound=bound)


def to_numpy(tensor):
    """Detach a PyTorch tensor, move it to CPU, and view it as a NumPy array."""
    return tensor.detach().cpu().numpy()


def per_robot(function, *tensors, outputs: int | None = None):
    """Apply a scalar `articulus` function to each robot (axis 0) of `tensors` and stack as torch tensors."""
    arrays = [to_numpy(t) for t in tensors]
    results = [function(*(a[i] for a in arrays)) for i in range(arrays[0].shape[0])]
    if outputs is not None:
        return [torch.tensor(np.stack([r[k] for r in results])) for k in range(outputs)]
    if isinstance(results[0], tuple):
        return tuple(torch.tensor(np.stack([r[k] for r in results])) for k in range(len(results[0])))
    return torch.tensor(np.stack(results))


def build_floating_config(model, xi, angles):
    """Build a floating-base `Configuration` with `SE3.exp(xi)` at body 1 and scalar angles at bodies `2..`."""
    config = at.Configuration(model)
    config[1] = at.SE3.exp(xi)
    for i, angle in enumerate(angles):
        config[2 + i] = angle
    return config


def torch_state(
    model,
    count: int,
    device="cpu",
    seed: int = 0,
    *,
    dtype=torch.float64,
    requires_grad: bool = False,
):
    """Sample `(q, v, x)` tensors for `count` robots on `device`."""
    rng = np.random.default_rng(seed)
    q = sample_q(model, count, seed=seed)
    make = lambda arr: torch.tensor(arr, dtype=dtype, device=device, requires_grad=requires_grad)  # noqa: E731
    return (
        make(q),
        make(rng.uniform(-1, 1, (count, model.nv))),
        make(rng.uniform(-1, 1, (count, model.nv))),
    )


__all__ = [
    "AVAILABLE_DEVICES",
    "DEVICES",
    "HAS_CUDA",
    "build_floating_config",
    "device_leaf",
    "fixed_base_model",
    "floating_base_model",
    "leaf",
    "needs_cuda",
    "per_robot",
    "sample_q",
    "to_numpy",
    "torch_state",
]
