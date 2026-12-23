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
_MODEL_REF_BY_ID: dict[tuple[int, int], "ModelRef"] = {}
_TRACED_MODELS: dict[int, Any] = {}
# Maps (uid, is_f32) -> [converted_model, cpu_handle, cuda_handle]
_MODEL_HANDLES: dict[tuple[int, bool], list[Any]] = {}

_CONTACT_REF_BY_ID: dict[tuple[int, int], "ContactRef"] = {}
# Maps contact_uid -> (model_ref, original_contacts)
_TRACED_CONTACTS: dict[int, tuple["ModelRef", Any]] = {}
# Maps (contact_uid, is_f32) -> [converted_contacts, cpu_handle, cuda_handle]
_CONTACT_HANDLES: dict[tuple[int, bool], list[Any]] = {}
# Maps (model_uid, is_f32) -> (mass_np, com_np, ic33_np, friction_np, fvel_np_or_None)
_NOMINAL_PARAMS: dict[tuple[int, bool], tuple[Any, ...]] = {}

_MANIFOLD_KIND_NAMES = frozenset({"se3", "so3", "se2"})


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


def concat_last(arrays: list[Any] | tuple[Any, ...]) -> Any:
    """Concatenate arrays along the last axis.

    On JAX < 0.7 (e.g. 0.6.2 on Python 3.10), XLA CPU's ``ConcatenateKernelEmitter`` aborts if an
    unfused ``kConcatenate`` shares a computation whose root is a typed FFI ``custom-call`` (it
    attempts to parse the root's MLIR DictionaryAttr backend_config as JSON). Building the output
    via slice updates avoids ``kConcatenate`` while remaining fully differentiable under ``jvp``,
    ``vjp``, and ``vmap``; JAX >= 0.7 uses plain ``jnp.concatenate``.
    """
    jax = _require_jax()
    import jax.numpy as jnp

    if len(arrays) == 1:
        return arrays[0]
    if getattr(jax, "__version_info__", (0, 7)) >= (0, 7):
        return jnp.concatenate(arrays, axis=-1)
    dtype = jnp.result_type(*arrays)
    lead = arrays[0].shape[:-1]
    total = sum(a.shape[-1] for a in arrays)
    out = jnp.zeros((*lead, total), dtype=dtype)
    offset = 0
    for a in arrays:
        width = a.shape[-1]
        out = out.at[..., offset : offset + width].set(a.astype(dtype))
        offset += width
    return out


def register_val_jvp_pe(prim: Any, pe_custom_rule: Any) -> None:
    """Register a fused val+JVP primitive's partial-eval rule across JAX 0.6 and 0.7+.

    Registers ``pe_custom_rule`` in ``partial_eval_jaxpr_custom_rules`` (used by ``remat`` and by
    ``lax.scan`` on JAX >= 0.7), and also adapts it into ``custom_partial_eval_rules`` when present
    (used by ``lax.scan`` on JAX 0.6.x via ``partial_eval_jaxpr_nounits`` / ``JaxprTrace``).
    """
    from jax._src import core as _src_core
    from jax._src.interpreters import partial_eval as _pe

    _pe.partial_eval_jaxpr_custom_rules[prim] = pe_custom_rule

    if not hasattr(_pe, "custom_partial_eval_rules"):
        return

    def _jaxpr_trace_rule(trace, *tracers, **params):
        unks_in = [not t.pval.is_known() for t in tracers]
        if not any(unks_in):
            consts = [t.pval.get_known() for t in tracers]
            res = prim.bind_with_trace(trace.parent_trace, consts, params)
            return (
                [trace.new_const(v) for v in res]
                if prim.multiple_results
                else trace.new_const(res)
            )

        invars = [_src_core.Var(t.aval) for t in tracers]
        out_avals = prim.abstract_eval(*(t.aval for t in tracers), **params)
        if (
            isinstance(out_avals, tuple)
            and len(out_avals) == 2
            and isinstance(out_avals[1], (set, frozenset))
        ):
            out_avals = out_avals[0]
        if not prim.multiple_results:
            out_avals = [out_avals]
        outvars = [_src_core.Var(a) for a in out_avals]
        eqn = _src_core.new_jaxpr_eqn(invars, outvars, prim, params, _src_core.no_effects)
        eqn1, eqn2, _unks_out, _inst_out, _res = pe_custom_rule(
            lambda *a, **kw: True, unks_in, [False] * len(unks_in), eqn
        )
        if eqn1 is None or eqn2 is None:
            return trace.default_process_primitive(prim, tracers, params)

        var_to_tracer = dict(zip(invars, tracers))
        eqn1_consts = [var_to_tracer[v].pval.get_known() for v in eqn1.invars]
        eqn1_vals = eqn1.primitive.bind_with_trace(trace.parent_trace, eqn1_consts, eqn1.params)
        if not eqn1.primitive.multiple_results:
            eqn1_vals = (eqn1_vals,)
        for v, val in zip(eqn1.outvars, eqn1_vals):
            var_to_tracer[v] = trace.new_const(val)

        eqn2_tracers = [var_to_tracer[v] for v in eqn2.invars]
        eqn2_out = trace.default_process_primitive(eqn2.primitive, eqn2_tracers, eqn2.params)
        if not eqn2.primitive.multiple_results:
            eqn2_out = (eqn2_out,)
        for v, tr in zip(eqn2.outvars, eqn2_out):
            var_to_tracer[v] = tr

        return [var_to_tracer[v] for v in outvars]

    _pe.custom_partial_eval_rules[prim] = _jaxpr_trace_rule


@dataclass(frozen=True)
class ModelLayout:
    """Hashable, immutable joint/segment layout extracted once per Model."""

    # Each entry: (body_idx, kind_str, q_offset, nq_i, v_offset, nv_i)
    bodies: tuple[tuple[int, str, int, int, int, int], ...]
    # Each entry: (kind_or_None, q_offset, nq_seg, v_offset, nv_seg)
    # kind_or_None is "se3" | "so3" | "se2" for manifold joints, None for merged trivial runs.
    segments: tuple[tuple[str | None, int, int, int, int], ...]
    body_names: tuple[str, ...]
    requires_configuration: bool
    nq: int
    nv: int
    num_bodies: int
    num_frames: int


@dataclass(frozen=True)
class ModelRef:
    """Hashable, immutable metadata handle for an Articulus Model used as a JAX primitive param."""

    uid: int
    nq: int
    nv: int
    num_bodies: int
    num_frames: int
    layout: ModelLayout
    aba_kept_stride: int = 0


@dataclass(frozen=True)
class ContactRef:
    """Hashable, immutable metadata handle for an Articulus ContactSet."""

    uid: int
    model_uid: int
    size: int
    force_dimension: int


def _build_layout(model: Any) -> ModelLayout:
    kinds = list(model.joint_kinds)
    q_index = [int(i) for i in model.q_index]
    v_index = [int(i) for i in model.v_index]
    owning = [b for b in range(len(kinds)) if q_index[b] >= 0]
    bodies = []
    for pos, body in enumerate(owning):
        has_next = pos + 1 < len(owning)
        next_q = q_index[owning[pos + 1]] if has_next else int(model.nq)
        next_v = v_index[owning[pos + 1]] if has_next else int(model.nv)
        bodies.append(
            (body, kinds[body], q_index[body], next_q - q_index[body], v_index[body], next_v - v_index[body])
        )
    segments: list[tuple[str | None, int, int, int, int]] = []
    for _body, kind, q_off, nq_i, v_off, nv_i in bodies:
        m_kind = kind if kind in _MANIFOLD_KIND_NAMES else None
        if m_kind is None and segments and segments[-1][0] is None:
            _, first_q, nq_s, first_v, nv_s = segments[-1]
            segments[-1] = (None, first_q, nq_s + nq_i, first_v, nv_s + nv_i)
        else:
            segments.append((m_kind, q_off, nq_i, v_off, nv_i))
    return ModelLayout(
        bodies=tuple(bodies),
        segments=tuple(segments),
        body_names=tuple(model.body_names),
        requires_configuration=any(k in _MANIFOLD_KIND_NAMES for k in kinds),
        nq=int(model.nq),
        nv=int(model.nv),
        num_bodies=int(model.num_bodies),
        num_frames=int(model.num_frames),
    )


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
        layout = _build_layout(model)
        kept_stride = int(_core._jax_ffi_aba_kept_stride(model))
        ref = ModelRef(
            uid=uid,
            nq=layout.nq,
            nv=layout.nv,
            num_bodies=layout.num_bodies,
            num_frames=layout.num_frames,
            layout=layout,
            aba_kept_stride=kept_stride,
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


def _is_contacts32(contacts: Any) -> bool:
    return type(contacts).__name__ == "ContactSet32"


def get_contact_ref(model_ref: ModelRef, contacts: Any) -> ContactRef:
    """Return a hashable ContactRef for `contacts`, caching it until cache clear."""
    global _NEXT_UID
    if isinstance(contacts, ContactRef):
        return contacts
    key = (model_ref.uid, id(contacts))
    with _LOCK:
        cached = _CONTACT_REF_BY_ID.get(key)
        if cached is not None:
            stored = _TRACED_CONTACTS.get(cached.uid)
            if stored is not None and stored[1] is contacts:
                return cached
        uid = _NEXT_UID
        _NEXT_UID += 1
        cref = ContactRef(
            uid=uid,
            model_uid=model_ref.uid,
            size=int(contacts.size),
            force_dimension=int(contacts.force_dimension),
        )
        _TRACED_CONTACTS[uid] = (model_ref, contacts)
        _CONTACT_REF_BY_ID[key] = cref
        return cref


def _get_precision_contacts(uid: int, is_f32: bool) -> Any:
    stored = _TRACED_CONTACTS.get(uid)
    if stored is None:
        raise RuntimeError(
            f"articulus.jax: contact ref {uid} was cleared from cache."
        )
    model_ref, contacts = stored
    if _is_contacts32(contacts) == is_f32:
        return contacts
    prec_model = _get_precision_model(model_ref.uid, is_f32)
    cls = _core.ContactSet32 if is_f32 else _core.ContactSet
    return cls(prec_model, contacts.contacts)


def get_cpu_contacts_handle(ref: ContactRef, is_f32: bool) -> int:
    """Return the C++ CPU HandleRegistry int64 handle for `(ref, is_f32)`."""
    ensure_registered()
    key = (ref.uid, is_f32)
    with _LOCK:
        entry = _CONTACT_HANDLES.get(key)
        if entry is None:
            prec_c = _get_precision_contacts(ref.uid, is_f32)
            entry = [prec_c, None, None]
            _CONTACT_HANDLES[key] = entry
        if entry[1] is None:
            entry[1] = int(_core._jax_ffi_register_contacts(entry[0]))
        return entry[1]


def get_cuda_contacts_handle(ref: ContactRef, is_f32: bool) -> int:
    """Return the C++ CUDA HandleRegistry int64 handle for `(ref, is_f32)`."""
    if _cuda is None or not hasattr(_cuda, "_jax_ffi_register_contacts"):
        raise RuntimeError(
            "articulus.jax: CUDA FFI targets are not available (Articulus was built without CUDA)."
        )
    ensure_registered()
    key = (ref.uid, is_f32)
    with _LOCK:
        entry = _CONTACT_HANDLES.get(key)
        if entry is None:
            prec_c = _get_precision_contacts(ref.uid, is_f32)
            entry = [prec_c, None, None]
            _CONTACT_HANDLES[key] = entry
        if entry[2] is None:
            entry[2] = int(_cuda._jax_ffi_register_contacts(entry[0]))
        return entry[2]


def get_nominal_model_params(ref: ModelRef, is_f32: bool) -> tuple[Any, ...]:
    """Return cached host numpy nominal arrays `(mass, com, ic33, friction, fvel_or_None)`."""
    key = (ref.uid, is_f32)
    with _LOCK:
        cached = _NOMINAL_PARAMS.get(key)
        if cached is not None:
            return cached
        model = _get_precision_model(ref.uid, is_f32)
        np_dt = np.float32 if is_f32 else np.float64
        nb = int(model.num_bodies)
        inertias = [model.inertia(i) for i in range(nb)]
        nom_mass = np.asarray([i.mass for i in inertias], dtype=np_dt)
        nom_com = np.asarray([i.com for i in inertias], dtype=np_dt)
        nom_ic33 = np.asarray([i.inertia_com for i in inertias], dtype=np_dt)
        nom_fric = np.asarray(model.friction, dtype=np_dt)
        if nom_fric.size == 0:
            nom_fric = np.zeros((ref.nv,), dtype=np_dt)
        fvel_arr = np.asarray(model.friction_velocity, dtype=np_dt)
        nom_fvel = fvel_arr if (fvel_arr.size > 0 and bool(np.all(fvel_arr > 0))) else None
        val = (nom_mass, nom_com, nom_ic33, nom_fric, nom_fvel)
        _NOMINAL_PARAMS[key] = val
        return val


def encode_constraint_settings(settings: Any, is_f32: bool) -> tuple[int, int, tuple[float, ...]]:
    """Return hashable `(solver_code, max_iterations, (mu, tol, mu_min, mu_dec, mu_stall, Kp, Kd))`."""
    from .. import ConstraintSolver

    def_mu = 1e-3 if is_f32 else 1e-4
    def_tol = 1e-5 if is_f32 else 1e-10
    def_mu_min = 1e-5 if is_f32 else 1e-9

    if settings is None:
        return (0, 50, (def_mu, def_tol, def_mu_min, 0.1, 0.5, 0.0, 0.0))
    solver_code = 1 if settings.solver == ConstraintSolver.DIRECT else 0
    return (
        solver_code,
        int(settings.max_iterations),
        (
            def_mu if settings.mu is None else float(settings.mu),
            def_tol if settings.tolerance is None else float(settings.tolerance),
            def_mu_min if settings.mu_min is None else float(settings.mu_min),
            float(settings.mu_decrease),
            float(settings.mu_stall),
            float(settings.Kp),
            float(settings.Kd),
        ),
    )


def _cleanup_registries() -> None:
    """Release C++ CPU and CUDA FFI registries before process/CUDA teardown."""
    import gc

    try:
        import jax
        jax.clear_caches()
    except Exception:
        pass
    with _LOCK:
        _MODEL_HANDLES.clear()
        _MODEL_REF_BY_ID.clear()
        _TRACED_MODELS.clear()
        _CONTACT_HANDLES.clear()
        _CONTACT_REF_BY_ID.clear()
        _TRACED_CONTACTS.clear()
        _NOMINAL_PARAMS.clear()
    gc.collect()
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
        for (_, is_f32), entry in list(_CONTACT_HANDLES.items()):
            if entry[1] is not None and hasattr(_core, "_jax_ffi_unregister_contacts"):
                _core._jax_ffi_unregister_contacts(entry[1], is_f32)
            if entry[2] is not None and _cuda is not None and hasattr(_cuda, "_jax_ffi_unregister_contacts"):
                _cuda._jax_ffi_unregister_contacts(entry[2], is_f32)
        _CONTACT_HANDLES.clear()
        _CONTACT_REF_BY_ID.clear()
        _TRACED_CONTACTS.clear()
        _NOMINAL_PARAMS.clear()
    return count


def ensure_registered() -> None:
    """Lazily register Articulus CPU and CUDA XLA FFI targets with JAX."""
    global _REGISTERED_CPU, _REGISTERED_CUDA, _CLEANUP_REGISTERED
    if _REGISTERED_CPU and (_REGISTERED_CUDA or _cuda is None):
        return
    _require_jax()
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


def encode_reference(reference: Any) -> int:
    """Convert an `articulus.ReferenceFrame` enum (or int) to FFI integer code (0/1/2)."""
    from .. import ReferenceFrame

    if reference == ReferenceFrame.LOCAL or reference == 0:
        return 0
    if reference == ReferenceFrame.LOCAL_WORLD_ALIGNED or reference == 1:
        return 1
    if reference == ReferenceFrame.WORLD or reference == 2:
        return 2
    raise ValueError(f"articulus.jax: invalid reference frame {reference!r}")


def row_major_layouts(avals) -> tuple[tuple[int, ...], ...]:
    """Minor-to-major row-major XLA layouts for a sequence of ShapedArrays."""
    return tuple(tuple(range(len(a.shape) - 1, -1, -1)) for a in avals)


def _normalize_attrs(extra_attrs: dict[str, Any] | None) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    if extra_attrs:
        for k, v in extra_attrs.items():
            if isinstance(v, bool):
                attrs[k] = v
            elif isinstance(v, int):
                attrs[k] = np.int64(v)
            elif isinstance(v, float):
                attrs[k] = np.float64(v)
            else:
                attrs[k] = v
    return attrs


def ffi_lower_stateless(
    target_base: str,
    ctx: Any,
    operands: tuple[Any, ...],
    *,
    platform: str,
    avals_in: tuple[Any, ...] | None = None,
    avals_out: tuple[Any, ...] | None = None,
    extra_attrs: dict[str, Any] | None = None,
):
    """Emit a stateless XLA FFI custom call (e.g. manifold ops, no model_handle)."""
    _require_jax()
    import jax.ffi as jffi

    ensure_registered()
    in_avals = ctx.avals_in if avals_in is None else avals_in
    out_avals = ctx.avals_out if avals_out is None else avals_out
    suffix, _ = dtype_suffix(in_avals[0].dtype)
    target_name = f"{target_base}.{suffix}"

    sub_ctx = ctx if (avals_in is None and avals_out is None) else ctx.replace(
        avals_in=list(in_avals), avals_out=list(out_avals)
    )
    attrs = _normalize_attrs(extra_attrs)
    rule = jffi.ffi_lowering(
        target_name,
        operand_layouts=row_major_layouts(in_avals),
        result_layouts=row_major_layouts(out_avals),
    )
    return rule(sub_ctx, *operands, **attrs)


def ffi_lower(
    target_base: str,
    ctx: Any,
    operands: tuple[Any, ...],
    *,
    platform: str,
    model_ref: ModelRef,
    contact_ref: ContactRef | None = None,
    settings: tuple[int, int, tuple[float, ...]] | None = None,
    avals_in: tuple[Any, ...] | None = None,
    avals_out: tuple[Any, ...] | None = None,
    extra_attrs: dict[str, Any] | None = None,
):
    """Emit an XLA FFI custom call with row-major layouts and precision-dispatched target."""
    _require_jax()
    import jax.ffi as jffi

    ensure_registered()
    in_avals = ctx.avals_in if avals_in is None else avals_in
    out_avals = ctx.avals_out if avals_out is None else avals_out
    suffix, is_f32 = dtype_suffix(in_avals[0].dtype)
    target_name = f"{target_base}.{suffix}"

    if platform == "cpu":
        model_handle = get_cpu_model_handle(model_ref, is_f32)
    elif platform == "cuda":
        model_handle = get_cuda_model_handle(model_ref, is_f32)
    else:
        raise ValueError(f"articulus.jax: unsupported platform {platform!r}")

    attrs: dict[str, Any] = {"model_handle": np.int64(model_handle)}
    if contact_ref is not None:
        ch = (
            get_cpu_contacts_handle(contact_ref, is_f32)
            if platform == "cpu"
            else get_cuda_contacts_handle(contact_ref, is_f32)
        )
        attrs["contacts_handle"] = np.int64(ch)
    if settings is not None:
        solver_code, max_iter, f64_vals = settings
        attrs["solver"] = np.int64(solver_code)
        attrs["max_iterations"] = np.int64(max_iter)
        attrs["settings_f64"] = np.asarray(f64_vals, dtype=np.float64)
    attrs.update(_normalize_attrs(extra_attrs))

    sub_ctx = ctx if (avals_in is None and avals_out is None) else ctx.replace(
        avals_in=list(in_avals), avals_out=list(out_avals)
    )
    rule = jffi.ffi_lowering(
        target_name,
        operand_layouts=row_major_layouts(in_avals),
        result_layouts=row_major_layouts(out_avals),
    )
    return rule(sub_ctx, *operands, **attrs)
