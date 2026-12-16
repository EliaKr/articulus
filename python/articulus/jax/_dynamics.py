"""Differentiable rigid-body dynamics operations for JAX."""

from __future__ import annotations

from typing import Any

from . import _primitives, _primitives_contacts as _pc, _primitives_kinematics as _pk
from ._contacts import contact_jacobian_transpose_matvec
from ._ffi import _require_jax, dtype_suffix, get_contact_ref
from ._manifold import _resolve_q, _step_result
from ._params import has_any_params, prepare_params


def _promote_dtype(*arrays):
    _require_jax()
    import jax.numpy as jnp

    dtype = jnp.result_type(*[a.dtype for a in arrays if a is not None])
    dtype_suffix(dtype)
    return dtype


def _check_nv(arr, name: str, batch_shape: tuple[int, ...], nv: int, dtype):
    _require_jax()
    import jax.numpy as jnp

    a = jnp.asarray(arr, dtype=dtype)
    expected = (*batch_shape, nv)
    if a.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {a.shape}")
    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    return a.reshape(batch_size, nv)


def _check_ext(ext, batch_shape: tuple[int, ...], num_bodies: int, dtype):
    _require_jax()
    import jax.numpy as jnp

    if ext is None:
        return jnp.empty((0,), dtype=dtype)
    a = jnp.asarray(ext, dtype=dtype)
    expected = (*batch_shape, num_bodies, 6)
    if a.shape != expected:
        raise ValueError(f"external_forces must have shape {expected}, got {a.shape}")
    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    return a.reshape(batch_size, num_bodies, 6)


def rnea(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    *,
    external_forces: Any | None = None,
    contacts: Any | None = None,
    contact_forces: Any | None = None,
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
) -> Any:
    """Inverse dynamics via Recursive Newton-Euler Algorithm: ``tau = RNEA(q, v, a)``."""
    _require_jax()
    import jax.numpy as jnp

    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    a_raw = jnp.asarray(a)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote_dtype(qv_2d, v_raw, a_raw, ext_raw)

    qv_2d = qv_2d.astype(dtype)
    qc_2d = qc_2d.astype(dtype)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    a_2d = _check_nv(a_raw, "a", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)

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
        tau_2d = _pc.param_rnea_p.bind(
            qv_2d, qc_2d, v_2d, a_2d, ext_3d, *u8, *d6,
            model_ref=ref, param_mask=pmask, threads=int(threads),
        )
    else:
        tau_2d = _primitives.rnea_p.bind(
            qv_2d, qc_2d, v_2d, a_2d, ext_3d, model_ref=ref, threads=int(threads)
        )
    tau = tau_2d.reshape(*batch_shape, ref.nv)
    if contacts is not None:
        if contact_forces is None:
            cref = get_contact_ref(ref, contacts)
            contact_forces = jnp.zeros((*batch_shape, cref.force_dimension), dtype=dtype)
        tau = tau - contact_jacobian_transpose_matvec(
            model, contacts, q, contact_forces,
            params=params, placements=placements, threads=threads,
        )
    return tau


def aba(
    model: Any,
    q: Any,
    v: Any,
    tau: Any,
    *,
    external_forces: Any | None = None,
    contacts: Any | None = None,
    contact_forces: Any | None = None,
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
) -> Any:
    """Forward dynamics via Articulated-Body Algorithm: ``a = ABA(q, v, tau)``."""
    _require_jax()
    import jax.numpy as jnp

    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    tau_eff = jnp.asarray(tau)
    if contacts is not None:
        if contact_forces is None:
            cref = get_contact_ref(ref, contacts)
            contact_forces = jnp.zeros((*batch_shape, cref.force_dimension), dtype=tau_eff.dtype)
        tau_eff = tau_eff + contact_jacobian_transpose_matvec(
            model, contacts, q, contact_forces,
            params=params, placements=placements, threads=threads,
        )

    v_raw = jnp.asarray(v)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote_dtype(qv_2d, v_raw, tau_eff, ext_raw)

    qv_2d = qv_2d.astype(dtype)
    qc_2d = qc_2d.astype(dtype)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    tau_2d = _check_nv(tau_eff, "tau", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)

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
        a_2d = _pc.param_aba_p.bind(
            qv_2d, qc_2d, v_2d, tau_2d, ext_3d, *u8, *d6,
            model_ref=ref, param_mask=pmask, threads=int(threads),
        )
    else:
        a_2d = _primitives.aba_p.bind(
            qv_2d, qc_2d, v_2d, tau_2d, ext_3d, model_ref=ref, threads=int(threads)
        )
    return a_2d.reshape(*batch_shape, ref.nv)


def crba(model: Any, q: Any, *, threads: int = 1) -> Any:
    """Dense joint-space mass matrix ``M(q)`` of shape ``(*batch, nv, nv)`` via CRBA."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    M_3d = _primitives.crba_p.bind(qv_2d, qc_2d, model_ref=ref, threads=int(threads))
    return M_3d.reshape(*batch_shape, ref.nv, ref.nv)


def inverse_mass_matrix(model: Any, q: Any, *, threads: int = 1) -> Any:
    """Dense inverse joint-space mass matrix ``M(q)^{-1}`` of shape ``(*batch, nv, nv)``."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    Minv_3d = _primitives.inverse_mass_matrix_p.bind(
        qv_2d, qc_2d, model_ref=ref, threads=int(threads)
    )
    return Minv_3d.reshape(*batch_shape, ref.nv, ref.nv)


def aba_derivatives(
    model: Any,
    q: Any,
    v: Any,
    tau: Any,
    *,
    external_forces: Any | None = None,
    threads: int = 1,
) -> tuple[Any, Any, Any, Any]:
    """Analytical dense ABA derivatives ``(da/dq, da/dv, da/dtau, a)`` in one fused pass.

    Returns four arrays of shapes ``(*batch, nv, nv)``, ``(*batch, nv, nv)``,
    ``(*batch, nv, nv)`` (equal to ``M(q)^{-1}``), and ``(*batch, nv)``.
    """
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, _qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    tau_raw = jnp.asarray(tau)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote_dtype(qv_2d, v_raw, tau_raw, ext_raw)

    qv_2d = qv_2d.astype(dtype)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    tau_2d = _check_nv(tau_raw, "tau", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)

    da_dq, da_dv, da_dtau, a_out = _primitives.aba_derivatives_p.bind(
        qv_2d, v_2d, tau_2d, ext_3d, model_ref=ref, threads=int(threads)
    )
    nv = ref.nv
    return (
        da_dq.reshape(*batch_shape, nv, nv),
        da_dv.reshape(*batch_shape, nv, nv),
        da_dtau.reshape(*batch_shape, nv, nv),
        a_out.reshape(*batch_shape, nv),
    )


def rnea_derivatives(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    *,
    external_forces: Any | None = None,
    mass_matrix: bool = False,
    threads: int = 1,
) -> tuple[Any, ...]:
    """Analytical dense RNEA derivatives ``(dtau/dq, dtau/dv)``, or ``(dtau/dq, dtau/dv, M)``
    when ``mass_matrix=True``, each of shape ``(*batch, nv, nv)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, _qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    a_raw = jnp.asarray(a)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote_dtype(qv_2d, v_raw, a_raw, ext_raw)

    qv_2d = qv_2d.astype(dtype)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    a_2d = _check_nv(a_raw, "a", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)

    want_mass = bool(mass_matrix)
    dtau_dq, dtau_dv, mass = _primitives.rnea_derivatives_p.bind(
        qv_2d, v_2d, a_2d, ext_3d, model_ref=ref, threads=int(threads), want_mass=want_mass
    )
    nv = ref.nv
    if want_mass:
        return (
            dtau_dq.reshape(*batch_shape, nv, nv),
            dtau_dv.reshape(*batch_shape, nv, nv),
            mass.reshape(*batch_shape, nv, nv),
        )
    return (
        dtau_dq.reshape(*batch_shape, nv, nv),
        dtau_dv.reshape(*batch_shape, nv, nv),
    )


def mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 1) -> Any:
    """Matrix-free mass-matrix product ``y = M(q) x``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    x_raw = jnp.asarray(x)
    dtype = _promote_dtype(qv_2d, x_raw)
    x_2d = _check_nv(x_raw, "x", batch_shape, ref.nv, dtype)
    y_2d = _primitives.mass_matvec_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), x_2d, model_ref=ref, threads=int(threads)
    )
    return y_2d.reshape(*batch_shape, ref.nv)


def inverse_mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 1) -> Any:
    """Matrix-free inverse mass-matrix solve ``z = M(q)^{-1} x``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    x_raw = jnp.asarray(x)
    dtype = _promote_dtype(qv_2d, x_raw)
    x_2d = _check_nv(x_raw, "x", batch_shape, ref.nv, dtype)
    z_2d = _primitives.inverse_mass_matvec_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), x_2d, model_ref=ref, threads=int(threads)
    )
    return z_2d.reshape(*batch_shape, ref.nv)


def step(
    model: Any,
    q: Any,
    v: Any,
    tau: Any,
    dt: float,
    *,
    external_forces: Any | None = None,
    contacts: Any | None = None,
    contact_forces: Any | None = None,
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
    """Semi-implicit Euler step: ``v' = v + dt * aba(q, v, tau)``, ``q' = integrate(q, v' * dt)``."""
    _require_jax()
    import jax.numpy as jnp

    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, is_cfg = _resolve_q(model, q)
    tau_eff = jnp.asarray(tau)
    if contacts is not None:
        if contact_forces is None:
            cref = get_contact_ref(ref, contacts)
            contact_forces = jnp.zeros((*batch_shape, cref.force_dimension), dtype=tau_eff.dtype)
        tau_eff = tau_eff + contact_jacobian_transpose_matvec(
            model, contacts, q, contact_forces,
            params=params, placements=placements, threads=threads,
        )

    v_raw = jnp.asarray(v)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = _promote_dtype(qv_2d, v_raw, tau_eff, ext_raw)

    qv_2d = qv_2d.astype(dtype)
    qc_2d = qc_2d.astype(dtype)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    tau_2d = _check_nv(tau_eff, "tau", batch_shape, ref.nv, dtype)
    ext_3d = _check_ext(ext_raw, batch_shape, ref.num_bodies, dtype)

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
        qn_val_2d, qn_car_2d, vn_2d = _pc.param_step_p.bind(
            qv_2d, qc_2d, v_2d, tau_2d, ext_3d, *u8, *d6,
            model_ref=ref, param_mask=pmask, dt=float(dt), threads=int(threads),
        )
    else:
        qn_val_2d, qn_car_2d, vn_2d = _primitives.step_p.bind(
            qv_2d, qc_2d, v_2d, tau_2d, ext_3d, model_ref=ref, threads=int(threads), dt=float(dt)
        )
    q_next = _step_result(ref, is_cfg, qn_val_2d, qn_car_2d, batch_shape)
    return q_next, vn_2d.reshape(*batch_shape, ref.nv)


def nonlinear_effects(
    model: Any,
    q: Any,
    v: Any,
    *,
    external_forces: Any | None = None,
    contacts: Any | None = None,
    contact_forces: Any | None = None,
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
) -> Any:
    """Nonlinear effects ``h(q, v) = RNEA(q, v, 0)`` (Coriolis, centrifugal, gravity, damping, friction)."""
    _require_jax()
    import jax.numpy as jnp

    if (
        external_forces is not None
        or contacts is not None
        or contact_forces is not None
        or has_any_params(
            mass, com, inertia_com, inertial_params, inertias,
            placements, gravity, armature, damping, friction, friction_velocity,
            params=params,
        )
    ):
        v_arr = jnp.asarray(v)
        return rnea(
            model,
            q,
            v_arr,
            jnp.zeros_like(v_arr),
            external_forces=external_forces,
            contacts=contacts,
            contact_forces=contact_forces,
            params=params,
            mass=mass,
            com=com,
            inertia_com=inertia_com,
            inertial_params=inertial_params,
            inertias=inertias,
            placements=placements,
            gravity=gravity,
            armature=armature,
            damping=damping,
            friction=friction,
            friction_velocity=friction_velocity,
            threads=threads,
        )

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    dtype = _promote_dtype(qv_2d, v_raw)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    h_2d = _primitives.nonlinear_effects_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, model_ref=ref, threads=int(threads)
    )
    return h_2d.reshape(*batch_shape, ref.nv)


def generalized_gravity(
    model: Any,
    q: Any,
    *,
    params: Any | None = None,
    mass: Any | None = None,
    com: Any | None = None,
    inertia_com: Any | None = None,
    inertial_params: Any | None = None,
    inertias: Any | None = None,
    placements: Any | None = None,
    gravity: Any | None = None,
    threads: int = 1,
) -> Any:
    """Generalized gravity vector ``g(q) = dV/dq``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    if has_any_params(
        mass=mass, com=com, inertia_com=inertia_com,
        inertial_params=inertial_params, inertias=inertias,
        placements=placements, gravity=gravity,
        params=params,
    ):
        zeros = jnp.zeros((*batch_shape, ref.nv), dtype=qv_2d.dtype)
        return rnea(
            model, q, zeros, zeros,
            params=params,
            mass=mass, com=com, inertia_com=inertia_com,
            inertial_params=inertial_params, inertias=inertias,
            placements=placements, gravity=gravity,
            threads=threads,
        )
    g_2d = _primitives.generalized_gravity_p.bind(qv_2d, qc_2d, model_ref=ref, threads=int(threads))
    return g_2d.reshape(*batch_shape, ref.nv)


def coriolis_matrix(model: Any, q: Any, v: Any, *, threads: int = 1) -> Any:
    """Dense Coriolis matrix ``C(q, v)`` of shape ``(*batch, nv, nv)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    dtype = _promote_dtype(qv_2d, v_raw)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    C_3d = _primitives.coriolis_matrix_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, model_ref=ref, threads=int(threads)
    )
    return C_3d.reshape(*batch_shape, ref.nv, ref.nv)


def coriolis_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 1) -> Any:
    """Matrix-free Coriolis product ``y = C(q, v) x``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    x_raw = jnp.asarray(x)
    dtype = _promote_dtype(qv_2d, v_raw, x_raw)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    x_2d = _check_nv(x_raw, "x", batch_shape, ref.nv, dtype)
    y_2d = _primitives.coriolis_matvec_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, x_2d, model_ref=ref, threads=int(threads)
    )
    return y_2d.reshape(*batch_shape, ref.nv)


def coriolis_transpose_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 1) -> Any:
    """Matrix-free transpose Coriolis product ``y = C(q, v)^T x``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    x_raw = jnp.asarray(x)
    dtype = _promote_dtype(qv_2d, v_raw, x_raw)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    x_2d = _check_nv(x_raw, "x", batch_shape, ref.nv, dtype)
    y_2d = _primitives.coriolis_transpose_matvec_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, x_2d, model_ref=ref, threads=int(threads)
    )
    return y_2d.reshape(*batch_shape, ref.nv)


def potential_energy(model: Any, q: Any, *, threads: int = 1) -> Any:
    """Gravitational potential energy ``V(q)`` of shape ``(*batch,)``."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    e_1d = _primitives.potential_energy_p.bind(qv_2d, qc_2d, model_ref=ref, threads=int(threads))
    return e_1d.reshape(*batch_shape)


def kinetic_energy(model: Any, q: Any, v: Any, *, threads: int = 1) -> Any:
    """Kinetic energy ``T(q, v) = 0.5 * v^T M(q) v`` of shape ``(*batch,)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, qv_2d, qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    dtype = _promote_dtype(qv_2d, v_raw)
    v_2d = _check_nv(v_raw, "v", batch_shape, ref.nv, dtype)
    e_1d = _primitives.kinetic_energy_p.bind(
        qv_2d.astype(dtype), qc_2d.astype(dtype), v_2d, model_ref=ref, threads=int(threads)
    )
    return e_1d.reshape(*batch_shape)


# ==============================================================================================
# Centroidal Dynamics
# ==============================================================================================


def _check_dim(arr, name: str, batch_shape: tuple[int, ...], dim: int, dtype):
    _require_jax()
    import jax.numpy as jnp

    a = jnp.asarray(arr, dtype=dtype)
    expected = (*batch_shape, dim)
    if a.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {a.shape}")
    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    return a.reshape(batch_size, dim)


def centroidal_momentum(model: Any, q: Any, v: Any, *, threads: int = 1) -> Any:
    """Centroidal momentum ``h = A_G(q) v`` with shape ``(*batch, 6)`` (angular first)."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    v_arr = jnp.asarray(v)
    dtype = _promote_dtype(q_val, v_arr)
    v_2d = _check_nv(v_arr, "v", batch_shape, ref.nv, dtype)
    h = _pk.centroidal_momentum_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), v_2d, model_ref=ref, threads=int(threads)
    )
    return h.reshape(*batch_shape, 6)


def centroidal_momentum_time_variation(model: Any, q: Any, v: Any, a: Any, *, threads: int = 1) -> Any:
    """Centroidal momentum time variation ``dh/dt = A_G a + dA_G v`` with shape ``(*batch, 6)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    v_arr, a_arr = jnp.asarray(v), jnp.asarray(a)
    dtype = _promote_dtype(q_val, v_arr, a_arr)
    v_2d = _check_nv(v_arr, "v", batch_shape, ref.nv, dtype)
    a_2d = _check_nv(a_arr, "a", batch_shape, ref.nv, dtype)
    dh = _pk.centroidal_momentum_time_variation_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), v_2d, a_2d, model_ref=ref, threads=int(threads)
    )
    return dh.reshape(*batch_shape, 6)


def centroidal_map(model: Any, q: Any, v: Any = None, *, threads: int = 1) -> Any:
    """Centroidal momentum matrix ``A_G(q)`` ``(*batch, 6, nv)``, or ``(A_G, I_G, h)`` with ``v``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    if v is None:
        A_col = _pk.centroidal_map_p.bind(q_val, q_car, model_ref=ref, threads=int(threads))
        return A_col.swapaxes(-2, -1).reshape(*batch_shape, 6, ref.nv)
    v_arr = jnp.asarray(v)
    dtype = _promote_dtype(q_val, v_arr)
    v_2d = _check_nv(v_arr, "v", batch_shape, ref.nv, dtype)
    A_col, I_g, h = _pk.centroidal_map_state_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), v_2d, model_ref=ref, threads=int(threads)
    )
    return (
        A_col.swapaxes(-2, -1).reshape(*batch_shape, 6, ref.nv),
        I_g.reshape(*batch_shape, 6, 6),
        h.reshape(*batch_shape, 6),
    )


def centroidal_map_matvec(model: Any, q: Any, x: Any, *, threads: int = 1) -> Any:
    """Matrix-free centroidal map product ``A_G(q) x`` with shape ``(*batch, 6)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    x_arr = jnp.asarray(x)
    dtype = _promote_dtype(q_val, x_arr)
    x_2d = _check_nv(x_arr, "x", batch_shape, ref.nv, dtype)
    h = _pk.centroidal_map_matvec_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), x_2d, model_ref=ref, threads=int(threads)
    )
    return h.reshape(*batch_shape, 6)


def centroidal_map_transpose_matvec(model: Any, q: Any, f: Any, *, threads: int = 1) -> Any:
    """Matrix-free centroidal map transpose product ``A_G(q)^T f`` with shape ``(*batch, nv)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    f_arr = jnp.asarray(f)
    dtype = _promote_dtype(q_val, f_arr)
    f_2d = _check_dim(f_arr, "f", batch_shape, 6, dtype)
    y = _pk.centroidal_map_transpose_matvec_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), f_2d, model_ref=ref, threads=int(threads)
    )
    return y.reshape(*batch_shape, ref.nv)


def centroidal_map_time_variation(model: Any, q: Any, v: Any, *, threads: int = 1) -> Any:
    """Time variation of the centroidal momentum matrix ``dA_G(q, v)`` ``(*batch, 6, nv)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    v_arr = jnp.asarray(v)
    dtype = _promote_dtype(q_val, v_arr)
    v_2d = _check_nv(v_arr, "v", batch_shape, ref.nv, dtype)
    dA_col = _pk.centroidal_map_time_variation_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), v_2d, model_ref=ref, threads=int(threads)
    )
    return dA_col.swapaxes(-2, -1).reshape(*batch_shape, 6, ref.nv)


def centroidal_map_time_variation_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 1) -> Any:
    """Matrix-free product ``dA_G(q, v) x`` with shape ``(*batch, 6)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    v_arr, x_arr = jnp.asarray(v), jnp.asarray(x)
    dtype = _promote_dtype(q_val, v_arr, x_arr)
    v_2d = _check_nv(v_arr, "v", batch_shape, ref.nv, dtype)
    x_2d = _check_nv(x_arr, "x", batch_shape, ref.nv, dtype)
    h = _pk.centroidal_map_time_variation_matvec_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), v_2d, x_2d, model_ref=ref, threads=int(threads)
    )
    return h.reshape(*batch_shape, 6)


def centroidal_map_time_variation_transpose_matvec(
    model: Any, q: Any, v: Any, f: Any, *, threads: int = 1
) -> Any:
    """Matrix-free product ``dA_G(q, v)^T f`` with shape ``(*batch, nv)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    v_arr, f_arr = jnp.asarray(v), jnp.asarray(f)
    dtype = _promote_dtype(q_val, v_arr, f_arr)
    v_2d = _check_nv(v_arr, "v", batch_shape, ref.nv, dtype)
    f_2d = _check_dim(f_arr, "f", batch_shape, 6, dtype)
    y = _pk.centroidal_map_time_variation_transpose_matvec_p.bind(
        q_val.astype(dtype), q_car.astype(dtype), v_2d, f_2d, model_ref=ref, threads=int(threads)
    )
    return y.reshape(*batch_shape, ref.nv)
