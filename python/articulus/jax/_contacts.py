"""Differentiable contact kinematics, constrained forward dynamics, impulse dynamics,
and constrained semi-implicit Euler stepping for JAX."""

from __future__ import annotations

from typing import Any

from . import _primitives, _primitives_contacts as _pc
from ._ffi import _require_jax, dtype_suffix, encode_constraint_settings, get_contact_ref
from ._manifold import SE3, _resolve_q, _step_result
from ._params import (
    PARAM_MASK_PLACEMENTS,
    PARAM_MASK_TRANSLATIONS,
    has_any_params,
    prepare_params,
)


def _promote(*arrays):
    _require_jax()
    import jax.numpy as jnp

    dtype = jnp.result_type(*[a.dtype for a in arrays if a is not None])
    dtype_suffix(dtype)
    return dtype


def _batch_size(batch_shape: tuple[int, ...]) -> int:
    b = 1
    for d in batch_shape:
        b *= d
    return b


def _check_2d(arr, name: str, batch_shape: tuple[int, ...], dim: int, dtype):
    import jax.numpy as jnp

    a = jnp.asarray(arr, dtype=dtype)
    expected = (*batch_shape, dim)
    if a.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {a.shape}")
    return a.reshape(_batch_size(batch_shape), dim)


def _check_ext(ext, batch_shape: tuple[int, ...], nb: int, dtype):
    import jax.numpy as jnp

    if ext is None:
        return jnp.zeros((0,), dtype=dtype)
    a = jnp.asarray(ext, dtype=dtype)
    expected = (*batch_shape, nb, 6)
    if a.shape != expected:
        raise ValueError(f"external_forces must have shape {expected}, got {a.shape}")
    return a.reshape(_batch_size(batch_shape), nb, 6)


def _check_refs(refs, batch_shape: tuple[int, ...], n_contacts: int, dtype):
    import jax.lax as lax
    import jax.numpy as jnp

    if refs is None:
        return jnp.zeros((0,), dtype=dtype)
    a = jnp.asarray(refs, dtype=dtype)
    B = _batch_size(batch_shape)
    if a.shape == (*batch_shape, n_contacts * 7):
        return lax.stop_gradient(a.reshape(B, n_contacts * 7))
    if a.shape == (*batch_shape, n_contacts, 7):
        return lax.stop_gradient(a.reshape(B, n_contacts * 7))
    raise ValueError(
        f"references must have shape {(*batch_shape, n_contacts, 7)} or {(*batch_shape, n_contacts * 7)}, got {a.shape}"
    )


def _check_guess(guess, name: str, batch_shape: tuple[int, ...], force_dim: int, dtype):
    import jax.lax as lax
    import jax.numpy as jnp

    if guess is None:
        return jnp.zeros((0,), dtype=dtype)
    a = jnp.asarray(guess, dtype=dtype)
    expected = (*batch_shape, force_dim)
    if a.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {a.shape}")
    return lax.stop_gradient(a.reshape(_batch_size(batch_shape), force_dim))


def contact_acceleration(
    model: Any,
    contacts: Any,
    q: Any,
    v: Any,
    a: Any,
    *,
    threads: int = 1,
) -> Any:
    """Contact accelerations ``J_c a + dJ_c v`` of shape ``(*batch, force_dimension)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    cref = get_contact_ref(ref, contacts)
    v_raw = jnp.asarray(v)
    a_raw = jnp.asarray(a)
    dtype = _promote(qv_2d, v_raw, a_raw)
    v_2d = _check_2d(v_raw, "v", batch_shape, ref.nv, dtype)
    a_2d = _check_2d(a_raw, "a", batch_shape, ref.nv, dtype)
    r_2d = _pc.contact_acceleration_p.bind(
        qv_2d.astype(dtype),
        qc_2d.astype(dtype),
        v_2d,
        a_2d,
        model_ref=ref,
        contact_ref=cref,
        threads=int(threads),
    )
    return r_2d.reshape(*batch_shape, cref.force_dimension)


def contact_jacobian_transpose_matvec(
    model: Any,
    contacts: Any,
    q: Any,
    contact_forces: Any,
    *,
    params: Any | None = None,
    placements: Any | None = None,
    threads: int = 1,
) -> Any:
    """Generalized force ``y = J_c(q)^T lambda`` of shape ``(*batch, nv)``."""
    _require_jax()
    import jax.lax as lax
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    cref = get_contact_ref(ref, contacts)
    f_raw = jnp.asarray(contact_forces)
    dtype = _promote(qv_2d, f_raw)
    f_2d = _check_2d(f_raw, "contact_forces", batch_shape, cref.force_dimension, dtype)

    if params is not None:
        if placements is not None:
            raise ValueError("cannot pass both `params` and `placements`")
        pmask, u8, d6 = prepare_params(ref, batch_shape, dtype, params=params, threads=threads)
        pl_mask = pmask & (PARAM_MASK_PLACEMENTS | PARAM_MASK_TRANSLATIONS)
        if pl_mask == 0:
            y_2d = _pc.contact_jt_mv_p.bind(
                qv_2d.astype(dtype),
                qc_2d.astype(dtype),
                f_2d,
                model_ref=ref,
                contact_ref=cref,
                threads=int(threads),
            )
            return y_2d.reshape(*batch_shape, ref.nv)
        p_xtree, pcar, tr = u8[1], d6[4], d6[5]
        y_2d = _pc.param_contact_jt_mv_p.bind(
            qv_2d.astype(dtype),
            qc_2d.astype(dtype),
            f_2d,
            p_xtree,
            pcar,
            tr,
            model_ref=ref,
            contact_ref=cref,
            param_mask=pl_mask,
            threads=int(threads),
        )
        return y_2d.reshape(*batch_shape, ref.nv)

    if placements is None:
        y_2d = _pc.contact_jt_mv_p.bind(
            qv_2d.astype(dtype),
            qc_2d.astype(dtype),
            f_2d,
            model_ref=ref,
            contact_ref=cref,
            threads=int(threads),
        )
        return y_2d.reshape(*batch_shape, ref.nv)

    B = _batch_size(batch_shape)
    nb = ref.num_bodies
    empty = jnp.zeros((0,), dtype=dtype)
    if isinstance(placements, SE3):
        pv = jnp.asarray(placements.value, dtype=dtype)
        pc = jnp.asarray(placements.carrier, dtype=dtype)
        if pv.shape == (nb, 7):
            pose7 = jnp.broadcast_to(pv[None, ...], (B, nb, 7))
            pcar = jnp.broadcast_to(pc[None, ...], (B, nb, 6))
        elif pv.shape == (*batch_shape, nb, 7):
            pose7 = pv.reshape(B, nb, 7)
            pcar = pc.reshape(B, nb, 6)
        else:
            raise ValueError(f"placements.value has invalid shape {pv.shape}")
        pose7 = lax.stop_gradient(pose7)
        tr = empty
        pmask = PARAM_MASK_PLACEMENTS
    else:
        pa = jnp.asarray(placements, dtype=dtype)
        if pa.ndim >= 1 and pa.shape[-1] == 3:
            if pa.shape == (nb, 3):
                tr = jnp.broadcast_to(pa[None, ...], (B, nb, 3))
            elif pa.shape == (*batch_shape, nb, 3):
                tr = pa.reshape(B, nb, 3)
            else:
                raise ValueError(f"placements has invalid shape {pa.shape}")
            pose7 = empty
            pcar = empty
            pmask = PARAM_MASK_TRANSLATIONS
        elif pa.ndim >= 1 and pa.shape[-1] == 7:
            if pa.shape == (nb, 7):
                pose7 = jnp.broadcast_to(pa[None, ...], (B, nb, 7))
            elif pa.shape == (*batch_shape, nb, 7):
                pose7 = pa.reshape(B, nb, 7)
            else:
                raise ValueError(f"placements has invalid shape {pa.shape}")
            pose7 = lax.stop_gradient(pose7)
            tr = empty
            pcar = empty
            pmask = PARAM_MASK_PLACEMENTS
        else:
            raise ValueError(f"placements must be SE3 or end in 3 or 7, got {pa.shape}")

    _, p_xtree, _ = _pc.pack_model_params_p.bind(
        empty,
        empty,
        empty,
        pose7,
        empty if tr.shape == (0,) else lax.stop_gradient(tr),
        model_ref=ref,
        want_ci=False,
        want_xtree=True,
        want_tol=False,
        threads=int(threads),
    )
    p_xtree = lax.stop_gradient(p_xtree)

    y_2d = _pc.param_contact_jt_mv_p.bind(
        qv_2d.astype(dtype),
        qc_2d.astype(dtype),
        f_2d,
        p_xtree,
        pcar,
        tr,
        model_ref=ref,
        contact_ref=cref,
        param_mask=pmask,
        threads=int(threads),
    )
    return y_2d.reshape(*batch_shape, ref.nv)


def constrained_aba(
    model: Any,
    contacts: Any,
    q: Any,
    v: Any,
    tau: Any,
    *,
    settings: Any = None,
    references: Any | None = None,
    lambda_guess: Any | None = None,
    external_forces: Any | None = None,
    params: Any | None = None,
    mass: Any | None = None,
    com: Any | None = None,
    inertia_com: Any | None = None,
    inertial_params: Any | None = None,
    inertias: Any | None = None,
    placements: Any | None = None,
    gravity: Any | None = None,
    armature: Any | None = None,
    damping: Any | None = None,
    friction: Any | None = None,
    friction_velocity: Any | None = None,
    threads: int = 1,
) -> tuple[Any, Any]:
    """Constrained forward dynamics ``(a, lambda)`` satisfying ``M a + h - J_c^T lambda = tau``
    and zero contact acceleration (with optional Baumgarte stabilization)."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    cref = get_contact_ref(ref, contacts)
    v_raw = jnp.asarray(v)
    tau_raw = jnp.asarray(tau)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote(qv_2d, v_raw, tau_raw, ext_raw)
    _, is_f32 = dtype_suffix(dtype)

    v_2d = _check_2d(v_raw, "v", batch_shape, ref.nv, dtype)
    tau_2d = _check_2d(tau_raw, "tau", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)
    refs_2d = _check_refs(references, batch_shape, cref.size, dtype)
    guess_2d = _check_guess(lambda_guess, "lambda_guess", batch_shape, cref.force_dimension, dtype)
    s_enc = encode_constraint_settings(settings, is_f32)

    if has_any_params(
        mass, com, inertia_com, inertial_params, inertias,
        placements, gravity, armature, damping, friction, friction_velocity,
        params=params,
    ):
        pmask, u8, d6 = prepare_params(
            ref, batch_shape, dtype,
            params=params,
            mass=mass, com=com, inertia_com=inertia_com,
            inertial_params=inertial_params, inertias=inertias,
            placements=placements, gravity=gravity,
            armature=armature, damping=damping,
            friction=friction, friction_velocity=friction_velocity,
            threads=threads,
        )
        a_2d, lam_2d = _pc.param_constrained_aba_p.bind(
            qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, tau_2d, ext_3d, refs_2d, guess_2d,
            *u8, *d6,
            model_ref=ref, contact_ref=cref, param_mask=pmask, settings=s_enc, threads=int(threads),
        )
    else:
        a_2d, lam_2d = _pc.constrained_aba_p.bind(
            qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, tau_2d, ext_3d, refs_2d, guess_2d,
            model_ref=ref, contact_ref=cref, settings=s_enc, threads=int(threads),
        )
    return a_2d.reshape(*batch_shape, ref.nv), lam_2d.reshape(*batch_shape, cref.force_dimension)


def impulse_dynamics(
    model: Any,
    contacts: Any,
    q: Any,
    v: Any,
    *,
    restitution: float = 0.0,
    settings: Any = None,
    impulse_guess: Any | None = None,
    params: Any | None = None,
    mass: Any | None = None,
    com: Any | None = None,
    inertia_com: Any | None = None,
    inertial_params: Any | None = None,
    inertias: Any | None = None,
    placements: Any | None = None,
    gravity: Any | None = None,
    armature: Any | None = None,
    damping: Any | None = None,
    friction: Any | None = None,
    friction_velocity: Any | None = None,
    threads: int = 1,
) -> tuple[Any, Any]:
    """Post-impact velocities and impulses ``(v_plus, impulse)`` satisfying
    ``M (v_plus - v) = J_c^T impulse`` and ``J_c v_plus = -restitution J_c v``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    cref = get_contact_ref(ref, contacts)
    v_raw = jnp.asarray(v)
    dtype = _promote(qv_2d, v_raw)
    _, is_f32 = dtype_suffix(dtype)

    v_2d = _check_2d(v_raw, "v", batch_shape, ref.nv, dtype)
    guess_2d = _check_guess(impulse_guess, "impulse_guess", batch_shape, cref.force_dimension, dtype)
    s_enc = encode_constraint_settings(settings, is_f32)

    if has_any_params(
        mass, com, inertia_com, inertial_params, inertias,
        placements, gravity, armature, damping, friction, friction_velocity,
        params=params,
    ):
        pmask, u8, d6 = prepare_params(
            ref, batch_shape, dtype,
            params=params,
            mass=mass, com=com, inertia_com=inertia_com,
            inertial_params=inertial_params, inertias=inertias,
            placements=placements, gravity=gravity,
            armature=armature, damping=damping,
            friction=friction, friction_velocity=friction_velocity,
            threads=threads,
        )
        vp_2d, imp_2d = _pc.param_impulse_dynamics_p.bind(
            qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, guess_2d, *u8, *d6,
            model_ref=ref, contact_ref=cref, param_mask=pmask, settings=s_enc,
            restitution=float(restitution), threads=int(threads),
        )
    else:
        vp_2d, imp_2d = _pc.impulse_dynamics_p.bind(
            qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, guess_2d,
            model_ref=ref, contact_ref=cref, settings=s_enc,
            restitution=float(restitution), threads=int(threads),
        )
    return vp_2d.reshape(*batch_shape, ref.nv), imp_2d.reshape(*batch_shape, cref.force_dimension)


def constrained_step(
    model: Any,
    contacts: Any,
    q: Any,
    v: Any,
    tau: Any,
    dt: float,
    *,
    settings: Any = None,
    references: Any | None = None,
    lambda_guess: Any | None = None,
    external_forces: Any | None = None,
    applied: Any | None = None,
    applied_forces: Any | None = None,
    params: Any | None = None,
    mass: Any | None = None,
    com: Any | None = None,
    inertia_com: Any | None = None,
    inertial_params: Any | None = None,
    inertias: Any | None = None,
    placements: Any | None = None,
    gravity: Any | None = None,
    armature: Any | None = None,
    damping: Any | None = None,
    friction: Any | None = None,
    friction_velocity: Any | None = None,
    threads: int = 1,
) -> tuple[Any, Any, Any]:
    """One semi-implicit Euler step of constrained dynamics: returns ``(q_next, v_next, lambda)``."""
    _require_jax()
    import jax.numpy as jnp

    if applied is None and applied_forces is not None:
        raise ValueError("applied_forces needs applied=")

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, is_cfg = _resolve_q(model, q)
    cref = get_contact_ref(ref, contacts)

    tau_eff = jnp.asarray(tau)
    if applied is not None:
        if applied_forces is None:
            a_ref = get_contact_ref(ref, applied)
            applied_forces = jnp.zeros((*batch_shape, a_ref.force_dimension), dtype=tau_eff.dtype)
        tau_eff = tau_eff + contact_jacobian_transpose_matvec(
            model, applied, q, applied_forces,
            params=params, placements=placements, threads=threads,
        )

    v_raw = jnp.asarray(v)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote(qv_2d, v_raw, tau_eff, ext_raw)
    _, is_f32 = dtype_suffix(dtype)

    v_2d = _check_2d(v_raw, "v", batch_shape, ref.nv, dtype)
    tau_2d = _check_2d(tau_eff, "tau", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)
    refs_2d = _check_refs(references, batch_shape, cref.size, dtype)
    guess_2d = _check_guess(lambda_guess, "lambda_guess", batch_shape, cref.force_dimension, dtype)
    s_enc = encode_constraint_settings(settings, is_f32)

    if has_any_params(
        mass, com, inertia_com, inertial_params, inertias,
        placements, gravity, armature, damping, friction, friction_velocity,
        params=params,
    ):
        pmask, u8, d6 = prepare_params(
            ref, batch_shape, dtype,
            params=params,
            mass=mass, com=com, inertia_com=inertia_com,
            inertial_params=inertial_params, inertias=inertias,
            placements=placements, gravity=gravity,
            armature=armature, damping=damping,
            friction=friction, friction_velocity=friction_velocity,
            threads=threads,
        )
        qn_val_2d, qn_car_2d, vn_2d, lam_2d = _pc.param_constrained_step_p.bind(
            qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, tau_2d, ext_3d, refs_2d, guess_2d,
            *u8, *d6,
            model_ref=ref, contact_ref=cref, param_mask=pmask, settings=s_enc, dt=float(dt),
            threads=int(threads),
        )
    else:
        qn_val_2d, qn_car_2d, vn_2d, lam_2d = _pc.constrained_step_p.bind(
            qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, tau_2d, ext_3d, refs_2d, guess_2d,
            model_ref=ref, contact_ref=cref, settings=s_enc, dt=float(dt), threads=int(threads),
        )
    q_next = _step_result(ref, is_cfg, qn_val_2d, qn_car_2d, batch_shape)
    return q_next, vn_2d.reshape(*batch_shape, ref.nv), lam_2d.reshape(*batch_shape, cref.force_dimension)
