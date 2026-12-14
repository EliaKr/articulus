"""articulus.jax -- XLA FFI rigid-body dynamics, kinematics, and analytical AD for JAX.

``jax`` is an optional dependency: importing ``articulus`` never imports ``jax``, and importing
``articulus.jax`` succeeds without ``jax`` installed (calling any op raises ``ImportError``).
"""

from __future__ import annotations

from ._dynamics import rnea
from ._ffi import clear_traced_objects_cache

__all__ = [
    "rnea",
    "clear_traced_objects_cache",
]

del annotations
