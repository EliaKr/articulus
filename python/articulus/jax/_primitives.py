"""JAX Primitive definitions for Articulus XLA FFI operations."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._ffi import ModelRef, _require_jax, dtype_suffix, ffi_lower

_PRIMITIVES_INITIALIZED = False
rnea_p: Any = None


def _ensure_primitives() -> None:
    """Lazily create and register JAX Primitives once JAX is imported."""
    global _PRIMITIVES_INITIALIZED, rnea_p
    if _PRIMITIVES_INITIALIZED:
        return
    jax = _require_jax()
    import jax.core as jax_core
    import jax.numpy as jnp
    from jax.extend import core as jcore
    from jax.interpreters import batching, mlir

    # ---- rnea_p ----------------------------------------------------------------
    rnea_p = jcore.Primitive("articulus_rnea")

    def _rnea_abstract_eval(q, v, a, ext, *, model_ref: ModelRef, threads: int):
        dtype = q.dtype
        dtype_suffix(dtype)
        if v.dtype != dtype or a.dtype != dtype or ext.dtype != dtype:
            raise TypeError(
                f"articulus.jax.rnea: dtype mismatch (q={q.dtype}, v={v.dtype}, "
                f"a={a.dtype}, external_forces={ext.dtype})"
            )
        if q.ndim != 2 or q.shape[1] != model_ref.nq:
            raise ValueError(f"rnea: q must have shape (B, {model_ref.nq}), got {q.shape}")
        batch = q.shape[0]
        if v.shape != (batch, model_ref.nv):
            raise ValueError(f"rnea: v must have shape ({batch}, {model_ref.nv}), got {v.shape}")
        if a.shape != (batch, model_ref.nv):
            raise ValueError(f"rnea: a must have shape ({batch}, {model_ref.nv}), got {a.shape}")
        if ext.shape != (0,) and ext.shape != (batch, model_ref.num_bodies, 6):
            raise ValueError(
                f"rnea: external_forces must have shape ({batch}, {model_ref.num_bodies}, 6) "
                f"or (0,), got {ext.shape}"
            )
        return jax_core.ShapedArray((batch, model_ref.nv), dtype)

    def _make_rnea_lowering(platform: str):
        def _lowering(ctx, q, v, a, ext, *, model_ref: ModelRef, threads: int):
            return ffi_lower(
                "articulus.rnea",
                ctx,
                (q, v, a, ext),
                platform=platform,
                model_ref=model_ref,
                extra_attrs={"threads": threads},
            )

        return _lowering

    def _rnea_batcher(vector_arg_values, batch_axes, *, model_ref: ModelRef, threads: int):
        q, v, a, ext = vector_arg_values
        bq, bv, ba, bext = batch_axes

        # Determine vmap leading dimension size from the first mapped argument.
        vmap_size = None
        for arr, bdim in zip(vector_arg_values, batch_axes):
            if bdim is not None:
                vmap_size = arr.shape[bdim]
                break
        assert vmap_size is not None

        def _prep_2d(x, bdim):
            if bdim is None:
                # (B, D) -> (vmap_size, B, D) -> (vmap_size * B, D)
                b_inner = x.shape[0]
                return jnp.broadcast_to(x[None, :, :], (vmap_size, b_inner, x.shape[1])).reshape(
                    vmap_size * b_inner, x.shape[1]
                ), b_inner
            x_moved = jnp.moveaxis(x, bdim, 0)  # (vmap_size, B, D)
            b_inner = x_moved.shape[1]
            return x_moved.reshape(vmap_size * b_inner, x_moved.shape[2]), b_inner

        q_flat, b_inner = _prep_2d(q, bq)
        v_flat, _ = _prep_2d(v, bv)
        a_flat, _ = _prep_2d(a, ba)

        if bext is None:
            if ext.shape == (0,):
                ext_flat = ext
            else:
                ext_flat = jnp.broadcast_to(
                    ext[None, :, :, :], (vmap_size, b_inner, model_ref.num_bodies, 6)
                ).reshape(vmap_size * b_inner, model_ref.num_bodies, 6)
        else:
            ext_moved = jnp.moveaxis(ext, bext, 0)
            ext_flat = ext_moved.reshape(vmap_size * b_inner, model_ref.num_bodies, 6)

        tau_flat = rnea_p.bind(q_flat, v_flat, a_flat, ext_flat, model_ref=model_ref, threads=threads)
        tau = tau_flat.reshape(vmap_size, b_inner, model_ref.nv)
        return tau, 0

    rnea_p.def_abstract_eval(_rnea_abstract_eval)
    mlir.register_lowering(rnea_p, _make_rnea_lowering("cpu"), platform="cpu")
    mlir.register_lowering(rnea_p, _make_rnea_lowering("cuda"), platform="cuda")
    batching.primitive_batchers[rnea_p] = _rnea_batcher

    _PRIMITIVES_INITIALIZED = True
