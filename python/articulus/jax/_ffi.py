"""XLA FFI target registration, opaque handle registry bridge, and lowering helpers."""

from __future__ import annotations

import atexit
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _core
from .. import cuda as _cuda

_LOCK = threading.RLock()
_REGISTERED_CPU = False
_REGISTERED_CUDA = False
_CLEANUP_REGISTERED = False

_NEXT_UID = 1
# Maps (id(model), topology) -> ModelRef, keeping strong refs in _TRACED_MODELS
_MODEL_REF_BY_ID: dict[tuple[int, int], "ModelRef"] = {}
_TRACED_MODELS: dict[int, Any] = {}
# Maps (uid, is_f32) -> (converted_model, cpu_handle, cuda_handle)
_MODEL_HANDLES: dict[tuple[int, bool], list[Any]] = {}


def _require_jax():
    try:
        import jax
    except ImportError as error:
        raise ImportError(
            "articulus.jax requires JAX (>= 0.4.35), which is not installed. "
            "Install it separately (e.g. `pip install articulus[jax]`); "
            "the rest of Articulus does not need it."
        ) from error
    return jax


@dataclass(frozen=True)
class ModelRef:
    """Hashable, immutable metadata handle for an Articulus Model used as a JAX primitive param."""

    uid: int
    nq: int
    nv: int
    num_bodies: int
    num_frames: int


def _is_model32(model: Any) -> bool:
    return type(model).__name__ == "Model32"


def get_model_ref(model: Any) -> ModelRef:
    """Return a hashable ModelRef for `model`, caching it until `clear_traced_objects_cache()`."""
    global _NEXT_UID
    topology = getattr(model, "_topology", 0)
    key = (id(model), topology)
    with _LOCK:
        cached = _MODEL_REF_BY_ID.get(key)
        if cached is not None and _TRACED_MODELS.get(cached.uid) is model:
            return cached
        uid = _NEXT_UID
        _NEXT_UID += 1
        ref = ModelRef(
            uid=uid,
            nq=int(model.nq),
            nv=int(model.nv),
            num_bodies=int(model.num_bodies),
            num_frames=int(model.num_frames),
        )
        _TRACED_MODELS[uid] = model
        _MODEL_REF_BY_ID[key] = ref
        return ref


def _get_precision_model(uid: int, is_f32: bool) -> Any:
    model = _TRACED_MODELS.get(uid)
    if model is None:
        raise RuntimeError(
            f"articulus.jax: model ref {uid} was cleared from cache; "
            "avoid calling clear_traced_objects_cache() while active JIT traces reference it."
        )
    if is_f32:
        return model if _is_model32(model) else model.to_float32()
    return model.to_float64() if _is_model32(model) else model


def get_cpu_model_handle(ref: ModelRef, is_f32: bool) -> int:
    """Return the C++ CPU HandleRegistry int64 handle for `(ref, is_f32)`."""
    ensure_registered()
    key = (ref.uid, is_f32)
    with _LOCK:
        entry = _MODEL_HANDLES.get(key)
        if entry is None:
            prec_model = _get_precision_model(ref.uid, is_f32)
            entry = [prec_model, None, None]
            _MODEL_HANDLES[key] = entry
        if entry[1] is None:
            entry[1] = int(_core._jax_ffi_register_model(entry[0]))
        return entry[1]


def get_cuda_model_handle(ref: ModelRef, is_f32: bool) -> int:
    """Return the C++ CUDA HandleRegistry int64 handle for `(ref, is_f32)`."""
    if _cuda is None or not hasattr(_cuda, "_jax_ffi_register_model"):
        raise RuntimeError(
            "articulus.jax: CUDA FFI targets are not available (Articulus was built without CUDA)."
        )
    ensure_registered()
    key = (ref.uid, is_f32)
    with _LOCK:
        entry = _MODEL_HANDLES.get(key)
        if entry is None:
            prec_model = _get_precision_model(ref.uid, is_f32)
            entry = [prec_model, None, None]
            _MODEL_HANDLES[key] = entry
        if entry[2] is None:
            entry[2] = int(_cuda._jax_ffi_register_model(entry[0]))
        return entry[2]


def _cleanup_registries() -> None:
    """Release C++ CPU and CUDA FFI registries before process/CUDA teardown."""
    with _LOCK:
        _MODEL_HANDLES.clear()
        _MODEL_REF_BY_ID.clear()
        _TRACED_MODELS.clear()
    if hasattr(_core, "_jax_ffi_clear_registry"):
        _core._jax_ffi_clear_registry()
    if _cuda is not None and hasattr(_cuda, "_jax_ffi_clear_registry"):
        _cuda._jax_ffi_clear_registry()


def clear_traced_objects_cache() -> int:
    """Release strong Python references and C++ FFI handles/workspaces for traced models.

    Returns the number of traced model entries cleared. Call `jax.clear_caches()` before
    clearing if you are discarding compiled JIT functions that still reference old handles.
    """
    with _LOCK:
        count = len(_TRACED_MODELS)
        for (_, is_f32), entry in list(_MODEL_HANDLES.items()):
            if entry[1] is not None and hasattr(_core, "_jax_ffi_unregister_model"):
                _core._jax_ffi_unregister_model(entry[1], is_f32)
            if entry[2] is not None and _cuda is not None and hasattr(_cuda, "_jax_ffi_unregister_model"):
                _cuda._jax_ffi_unregister_model(entry[2], is_f32)
        _MODEL_HANDLES.clear()
        _MODEL_REF_BY_ID.clear()
        _TRACED_MODELS.clear()
    return count


def ensure_registered() -> None:
    """Lazily register Articulus CPU and CUDA XLA FFI targets with JAX."""
    global _REGISTERED_CPU, _REGISTERED_CUDA, _CLEANUP_REGISTERED
    if _REGISTERED_CPU and (_REGISTERED_CUDA or _cuda is None):
        return
    jax = _require_jax()
    import jax.ffi as jffi

    with _LOCK:
        if not _CLEANUP_REGISTERED:
            atexit.register(_cleanup_registries)
            _CLEANUP_REGISTERED = True

        if not _REGISTERED_CPU:
            if not hasattr(_core, "_jax_ffi_targets"):
                raise RuntimeError(
                    "articulus._core was built without ARTICULUS_BUILD_JAX_FFI=ON."
                )
            for name, capsule in _core._jax_ffi_targets().items():
                jffi.register_ffi_target(name, capsule, platform="cpu", api_version=1)
            _REGISTERED_CPU = True

        if not _REGISTERED_CUDA and _cuda is not None and hasattr(_cuda, "_jax_ffi_targets"):
            kwargs: dict[str, Any] = {}
            try:
                from jaxlib import xla_client as _xc
                if hasattr(_xc, "CustomCallTargetTraits"):
                    kwargs["traits"] = _xc.CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE
            except Exception:
                pass
            for name, bundle in _cuda._jax_ffi_targets().items():
                jffi.register_ffi_target(name, bundle, platform="CUDA", api_version=1, **kwargs)
            _REGISTERED_CUDA = True


def dtype_suffix(dtype: Any) -> tuple[str, bool]:
    """Return `(suffix, is_f32)` for a JAX/NumPy float32 or float64 dtype."""
    np_dtype = np.dtype(dtype)
    if np_dtype == np.float32:
        return "f32", True
    if np_dtype == np.float64:
        return "f64", False
    raise TypeError(f"articulus.jax: expected float32 or float64, got {np_dtype}")


def row_major_layouts(avals) -> tuple[tuple[int, ...], ...]:
    """Minor-to-major row-major XLA layouts for a sequence of ShapedArrays."""
    return tuple(tuple(range(len(a.shape) - 1, -1, -1)) for a in avals)


def ffi_lower(
    target_base: str,
    ctx: Any,
    operands: tuple[Any, ...],
    *,
    platform: str,
    model_ref: ModelRef,
    extra_attrs: dict[str, Any] | None = None,
):
    """Emit an XLA FFI custom call with row-major layouts and precision-dispatched target."""
    _require_jax()
    import jax.ffi as jffi

    ensure_registered()
    suffix, is_f32 = dtype_suffix(ctx.avals_in[0].dtype)
    target_name = f"{target_base}.{suffix}"

    if platform == "cpu":
        model_handle = get_cpu_model_handle(model_ref, is_f32)
    elif platform == "cuda":
        model_handle = get_cuda_model_handle(model_ref, is_f32)
    else:
        raise ValueError(f"articulus.jax: unsupported platform {platform!r}")

    attrs: dict[str, Any] = {"model_handle": np.int64(model_handle)}
    if extra_attrs:
        for k, v in extra_attrs.items():
            attrs[k] = np.int64(v) if isinstance(v, int) and not isinstance(v, bool) else v

    rule = jffi.ffi_lowering(
        target_name,
        operand_layouts=row_major_layouts(ctx.avals_in),
        result_layouts=row_major_layouts(ctx.avals_out),
    )
    return rule(ctx, *operands, **attrs)
