"""Differentiable rigid-body dynamics operations for JAX."""

from __future__ import annotations

from typing import Any

from . import _primitives
from ._ffi import _require_jax, dtype_suffix, get_model_ref


def _promote_float_dtype(*arrays):
    jax = _require_jax()
    import jax.numpy as jnp

    dtype = jnp.result_type(*[a.dtype for a in arrays if a is not None])
    dtype_suffix(dtype)
    return dtype


def rnea(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    *,
    external_forces: Any | None = None,
    threads: int = 1,
) -> Any:
    """Inverse dynamics via Recursive Newton-Euler Algorithm: ``tau = RNEA(q, v, a)``.

    Accepts unbatched ``(nq,)`` / ``(nv,)`` arrays or arbitrarily batched ``(*batch, nq)`` /
    ``(*batch, nv)`` JAX arrays in ``float32`` or ``float64``, on CPU or CUDA.
    """
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref = get_model_ref(model)

    q_arr = jnp.asarray(q)
    v_arr = jnp.asarray(v)
    a_arr = jnp.asarray(a)
    ext_arr = None if external_forces is None else jnp.asarray(external_forces)

    dtype = _promote_float_dtype(q_arr, v_arr, a_arr, ext_arr)
    q_arr = q_arr.astype(dtype)
    v_arr = v_arr.astype(dtype)
    a_arr = a_arr.astype(dtype)

    if q_arr.ndim == 0 or q_arr.shape[-1] != ref.nq:
        raise ValueError(f"rnea: q must have last dimension {ref.nq}, got shape {q_arr.shape}")
    batch_shape = q_arr.shape[:-1]
    if v_arr.shape != (*batch_shape, ref.nv):
        raise ValueError(
            f"rnea: v must have shape {(*batch_shape, ref.nv)}, got {v_arr.shape}"
        )
    if a_arr.shape != (*batch_shape, ref.nv):
        raise ValueError(
            f"rnea: a must have shape {(*batch_shape, ref.nv)}, got {a_arr.shape}"
        )

    batch_size = 1
    for dim in batch_shape:
        batch_size *= dim

    q_2d = q_arr.reshape(batch_size, ref.nq)
    v_2d = v_arr.reshape(batch_size, ref.nv)
    a_2d = a_arr.reshape(batch_size, ref.nv)

    if ext_arr is None:
        ext_3d = jnp.empty((0,), dtype=dtype)
    else:
        ext_arr = ext_arr.astype(dtype)
        expected_ext = (*batch_shape, ref.num_bodies, 6)
        if ext_arr.shape != expected_ext:
            raise ValueError(
                f"rnea: external_forces must have shape {expected_ext}, got {ext_arr.shape}"
            )
        ext_3d = ext_arr.reshape(batch_size, ref.num_bodies, 6)

    tau_2d = _primitives.rnea_p.bind(
        q_2d, v_2d, a_2d, ext_3d, model_ref=ref, threads=int(threads)
    )
    return tau_2d.reshape(*batch_shape, ref.nv)
