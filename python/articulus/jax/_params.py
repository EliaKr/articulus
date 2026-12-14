"""Functional per-robot parameter preparation, dense RNEA parameter regressors,
and Log-Cholesky SPD pseudo-inertia parameterizations for JAX."""

from __future__ import annotations

from typing import Any

from . import _primitives, _primitives_contacts as _pc
from ._ffi import ModelRef, _require_jax, dtype_suffix, get_model_ref, get_nominal_model_params
from ._manifold import SE3, _resolve_q

PARAM_MASK_INERTIA = 1 << 0
PARAM_MASK_PLACEMENTS = 1 << 1
PARAM_MASK_TRANSLATIONS = 1 << 2
PARAM_MASK_GRAVITY = 1 << 3
PARAM_MASK_ARMATURE = 1 << 4
PARAM_MASK_DAMPING = 1 << 5
PARAM_MASK_FRICTION = 1 << 6

_PARAM_PYTREE_REGISTERED = False


class ModelParameters:
    """Immutable, differentiable JAX PyTree holding packed per-robot model parameters.

    Create once with :func:`pack_parameters` (for example before ``jax.lax.scan``) and pass
    as ``params=params`` to dynamics/contact ops so every step binds device pointers zero-copy.
    """

    __slots__ = ("u8", "d6", "model_uid", "param_mask")

    def __init__(
        self,
        u8: tuple[Any, ...],
        d6: tuple[Any, ...],
        model_uid: int,
        param_mask: int,
    ) -> None:
        self.u8 = u8
        self.d6 = d6
        self.model_uid = model_uid
        self.param_mask = param_mask


def _ensure_param_pytree() -> None:
    global _PARAM_PYTREE_REGISTERED
    if _PARAM_PYTREE_REGISTERED:
        return
    jax = _require_jax()
    jax.tree_util.register_pytree_node(
        ModelParameters,
        lambda p: ((*p.u8, *p.d6), (p.model_uid, p.param_mask)),
        lambda aux, children: ModelParameters(tuple(children[:8]), tuple(children[8:]), aux[0], aux[1]),
    )
    _PARAM_PYTREE_REGISTERED = True


def has_any_params(
    mass: Any = None,
    com: Any = None,
    inertia_com: Any = None,
    inertial_params: Any = None,
    inertias: Any = None,
    placements: Any = None,
    gravity: Any = None,
    armature: Any = None,
    damping: Any = None,
    friction: Any = None,
    friction_velocity: Any = None,
    params: Any = None,
) -> bool:
    return any(
        x is not None
        for x in (
            params,
            mass,
            com,
            inertia_com,
            inertial_params,
            inertias,
            placements,
            gravity,
            armature,
            damping,
            friction,
            friction_velocity,
        )
    )


def _ic6_to_ic33(jnp, ic6):
    xx, xy, xz, yy, yz, zz = (ic6[..., k] for k in range(6))
    return jnp.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], axis=-1).reshape(*ic6.shape[:-1], 3, 3)


def _sym33_to_ic6(jnp, ic33):
    return jnp.stack(
        [
            ic33[..., 0, 0],
            0.5 * (ic33[..., 0, 1] + ic33[..., 1, 0]),
            0.5 * (ic33[..., 0, 2] + ic33[..., 2, 0]),
            ic33[..., 1, 1],
            0.5 * (ic33[..., 1, 2] + ic33[..., 2, 1]),
            ic33[..., 2, 2],
        ],
        axis=-1,
    )


def _inertial_params_to_physical(jnp, pi):
    m = pi[..., 0]
    safe_m = jnp.where(m > 0, m, jnp.ones_like(m))
    c = jnp.where(m[..., None] > 0, pi[..., 1:4] / safe_m[..., None], jnp.zeros_like(pi[..., 1:4]))
    cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
    xx = pi[..., 4] - m * (cy * cy + cz * cz)
    xy = pi[..., 5] + m * cx * cy
    yy = pi[..., 6] - m * (cx * cx + cz * cz)
    xz = pi[..., 7] + m * cx * cz
    yz = pi[..., 8] + m * cy * cz
    zz = pi[..., 9] - m * (cx * cx + cy * cy)
    ic33 = jnp.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], axis=-1).reshape(*m.shape, 3, 3)
    return m, c, ic33


def _expand_param(jnp, arr, name: str, tail: tuple[int, ...], batch_shape: tuple[int, ...], batch_size: int, dtype):
    if arr is None:
        return None
    a = jnp.asarray(arr, dtype=dtype)
    if a.shape == tail:
        b = jnp.broadcast_to(a[None, ...], (batch_size, *tail))
        return b
    expected = (*batch_shape, *tail)
    if a.shape == expected:
        return a.reshape((batch_size, *tail))
    raise ValueError(f"{name} must have shape {expected} or {tail}, got {a.shape}")


def _fit_leaf(jnp, arr, tail: tuple[int, ...], batch_shape: tuple[int, ...], batch_size: int, dtype):
    if arr is None or arr.shape == (0,):
        return jnp.zeros((0,), dtype=dtype)
    a = arr if arr.dtype == dtype else arr.astype(dtype)
    if a.shape == tail:
        return jnp.broadcast_to(a[None, ...], (batch_size, *tail))
    expected = (*batch_shape, *tail)
    if a.shape == expected:
        return a.reshape((batch_size, *tail))
    if a.shape == (batch_size, *tail):
        return a
    raise ValueError(f"packed parameter leaf must have shape {expected} or {tail}, got {a.shape}")


def _pack_raw_params(
    ref: ModelRef,
    batch_shape: tuple[int, ...],
    dtype: Any,
    *,
    mass: Any = None,
    com: Any = None,
    inertia_com: Any = None,
    inertial_params: Any = None,
    inertias: Any = None,
    placements: Any = None,
    gravity: Any = None,
    armature: Any = None,
    damping: Any = None,
    friction: Any = None,
    friction_velocity: Any = None,
    threads: int = 1,
) -> tuple[int, tuple[Any, ...], tuple[Any, ...]]:
    """Pack raw parameter kwargs into `(param_mask, u8_flat, d6_flat)` with leading dim `batch_size`."""
    _require_jax()
    import jax.lax as lax
    import jax.numpy as jnp

    _primitives._ensure_primitives()

    if inertias is not None:
        if inertial_params is not None:
            raise ValueError("cannot pass both `inertias` and `inertial_params`")
        inertial_params = inertias

    if inertial_params is not None and (mass is not None or com is not None or inertia_com is not None):
        raise ValueError(
            "cannot pass both `inertial_params` (or `inertias`) and physical inertias (`mass`/`com`/`inertia_com`)"
        )

    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    nb, nv = ref.num_bodies, ref.nv
    _, is_f32 = dtype_suffix(dtype)
    empty = jnp.zeros((0,), dtype=dtype)

    d_mass = _expand_param(jnp, mass, "mass", (nb,), batch_shape, batch_size, dtype)
    d_com = _expand_param(jnp, com, "com", (nb, 3), batch_shape, batch_size, dtype)
    p_ic33_direct = None
    if inertia_com is not None:
        ic_arr = jnp.asarray(inertia_com, dtype=dtype)
        if ic_arr.ndim >= 2 and ic_arr.shape[-2:] == (3, 3):
            p_ic33_direct = lax.stop_gradient(
                _expand_param(jnp, ic_arr, "inertia_com", (nb, 3, 3), batch_shape, batch_size, dtype)
            )
            d_ic6 = _expand_param(jnp, _sym33_to_ic6(jnp, ic_arr), "inertia_com", (nb, 6), batch_shape, batch_size, dtype)
        else:
            d_ic6 = _expand_param(jnp, ic_arr, "inertia_com", (nb, 6), batch_shape, batch_size, dtype)
    else:
        d_ic6 = None
    d_pi = _expand_param(jnp, inertial_params, "inertial_params", (nb, 10), batch_shape, batch_size, dtype)

    p_pose7 = None
    d_place_car = None
    d_trans = None
    if placements is not None:
        if isinstance(placements, SE3):
            p_pose7 = lax.stop_gradient(
                _expand_param(jnp, placements.value, "placements.value", (nb, 7), batch_shape, batch_size, dtype)
            )
            d_place_car = _expand_param(
                jnp, placements.carrier, "placements.carrier", (nb, 6), batch_shape, batch_size, dtype
            )
        else:
            pl_arr = jnp.asarray(placements, dtype=dtype)
            if pl_arr.ndim >= 1 and pl_arr.shape[-1] == 3:
                d_trans = _expand_param(jnp, pl_arr, "placements", (nb, 3), batch_shape, batch_size, dtype)
            elif pl_arr.ndim >= 1 and pl_arr.shape[-1] == 7:
                p_pose7 = lax.stop_gradient(
                    _expand_param(jnp, pl_arr, "placements", (nb, 7), batch_shape, batch_size, dtype)
                )
            else:
                raise ValueError(
                    f"placements must be SE3 or have trailing dimension 3 or 7, got shape {pl_arr.shape}"
                )

    u_grav = _expand_param(jnp, gravity, "gravity", (3,), batch_shape, batch_size, dtype)
    u_arm = _expand_param(jnp, armature, "armature", (nv,), batch_shape, batch_size, dtype)
    u_damp = _expand_param(jnp, damping, "damping", (nv,), batch_shape, batch_size, dtype)
    u_fric = _expand_param(jnp, friction, "friction", (nv,), batch_shape, batch_size, dtype)
    p_fvel = _expand_param(jnp, friction_velocity, "friction_velocity", (nv,), batch_shape, batch_size, dtype)
    if p_fvel is not None:
        p_fvel = lax.stop_gradient(p_fvel)

    has_inertia = any(x is not None for x in (d_mass, d_com, d_ic6, d_pi))
    has_place = p_pose7 is not None
    has_trans = d_trans is not None
    has_grav = u_grav is not None
    has_arm = u_arm is not None
    has_damp = u_damp is not None
    has_fric = u_fric is not None or p_fvel is not None

    param_mask = (
        (PARAM_MASK_INERTIA if has_inertia else 0)
        | (PARAM_MASK_PLACEMENTS if has_place else 0)
        | (PARAM_MASK_TRANSLATIONS if has_trans else 0)
        | (PARAM_MASK_GRAVITY if has_grav else 0)
        | (PARAM_MASK_ARMATURE if has_arm else 0)
        | (PARAM_MASK_DAMPING if has_damp else 0)
        | (PARAM_MASK_FRICTION if has_fric else 0)
    )

    if has_inertia:
        if d_pi is not None:
            p_mass, p_com, p_ic33 = _inertial_params_to_physical(jnp, lax.stop_gradient(d_pi))
        else:
            nom_m, nom_c, nom_ic33, _, _ = get_nominal_model_params(ref, is_f32)
            p_mass = (
                lax.stop_gradient(d_mass)
                if d_mass is not None
                else jnp.broadcast_to(jnp.asarray(nom_m, dtype=dtype)[None, :], (batch_size, nb))
            )
            p_com = (
                lax.stop_gradient(d_com)
                if d_com is not None
                else jnp.broadcast_to(jnp.asarray(nom_c, dtype=dtype)[None, :, :], (batch_size, nb, 3))
            )
            if p_ic33_direct is not None:
                p_ic33 = p_ic33_direct
            elif d_ic6 is not None:
                p_ic33 = _ic6_to_ic33(jnp, lax.stop_gradient(d_ic6))
            else:
                p_ic33 = jnp.broadcast_to(
                    jnp.asarray(nom_ic33, dtype=dtype)[None, :, :, :], (batch_size, nb, 3, 3)
                )
    else:
        p_mass = p_com = p_ic33 = empty

    if has_inertia or has_place or has_trans:
        p_ci, p_xtree, p_tol = _pc.pack_model_params_p.bind(
            p_mass,
            p_com,
            p_ic33,
            empty if p_pose7 is None else p_pose7,
            empty if d_trans is None else lax.stop_gradient(d_trans),
            model_ref=ref,
            want_ci=has_inertia,
            want_xtree=(has_place or has_trans),
            want_tol=(has_inertia or has_place or has_trans),
            threads=int(threads),
        )
        p_ci = lax.stop_gradient(p_ci)
        p_xtree = lax.stop_gradient(p_xtree)
        p_tol = lax.stop_gradient(p_tol)
    else:
        p_ci = p_xtree = p_tol = empty

    if has_fric:
        _, _, _, nom_fric, nom_fvel = get_nominal_model_params(ref, is_f32)
        if u_fric is None:
            u_fric = jnp.broadcast_to(jnp.asarray(nom_fric, dtype=dtype)[None, :], (batch_size, nv))
        if p_fvel is None:
            if nom_fvel is None:
                raise ValueError(
                    "friction parameter requires `friction_velocity` > 0 on the model or call"
                )
            p_fvel = jnp.broadcast_to(jnp.asarray(nom_fvel, dtype=dtype)[None, :], (batch_size, nv))

    u8 = (
        p_ci,
        p_xtree,
        p_tol,
        empty if u_grav is None else u_grav,
        empty if u_arm is None else u_arm,
        empty if u_damp is None else u_damp,
        empty if u_fric is None else u_fric,
        empty if p_fvel is None else p_fvel,
    )
    d6 = (
        empty if d_mass is None else d_mass,
        empty if d_com is None else d_com,
        empty if d_ic6 is None else d_ic6,
        empty if d_pi is None else d_pi,
        empty if d_place_car is None else d_place_car,
        empty if d_trans is None else d_trans,
    )
    return param_mask, u8, d6


def pack_parameters(
    model: Any,
    *,
    mass: Any = None,
    com: Any = None,
    inertia_com: Any = None,
    inertial_params: Any = None,
    inertias: Any = None,
    placements: Any = None,
    gravity: Any = None,
    armature: Any = None,
    damping: Any = None,
    friction: Any = None,
    friction_velocity: Any = None,
    threads: int = 1,
) -> ModelParameters:
    """Pack per-robot parameter overrides once into an immutable, differentiable ``ModelParameters`` PyTree.

    Calling this before ``jax.lax.scan`` (and passing ``params=params`` to ``step``/``aba``/``rnea``/...)
    avoids re-packing inertias/placements and ABA tolerances on every rollout step.
    """
    _require_jax()
    import jax.numpy as jnp

    _ensure_param_pytree()
    ref = get_model_ref(model)
    nb, nv = ref.num_bodies, ref.nv

    # Infer common batch_shape and dtype from the provided parameter arrays.
    specs: list[tuple[Any, int]] = []
    if mass is not None:
        specs.append((jnp.asarray(mass), 1))
    if com is not None:
        specs.append((jnp.asarray(com), 2))
    if inertia_com is not None:
        ic_a = jnp.asarray(inertia_com)
        specs.append((ic_a, 3 if (ic_a.ndim >= 2 and ic_a.shape[-2:] == (3, 3)) else 2))
    ip_arg = inertias if inertias is not None else inertial_params
    if ip_arg is not None:
        specs.append((jnp.asarray(ip_arg), 2))
    if placements is not None:
        if isinstance(placements, SE3):
            specs.append((jnp.asarray(placements.value), 2))
        else:
            specs.append((jnp.asarray(placements), 2))
    if gravity is not None:
        specs.append((jnp.asarray(gravity), 1))
    for arr in (armature, damping, friction, friction_velocity):
        if arr is not None:
            specs.append((jnp.asarray(arr), 1))
    if not specs:
        raise ValueError("pack_parameters requires at least one parameter override")

    dtype = jnp.result_type(*[a.dtype for a, _ in specs])
    dtype_suffix(dtype)
    batch_shape: tuple[int, ...] = ()
    for a, tail_ndim in specs:
        b = a.shape[:-tail_ndim]
        if b and not batch_shape:
            batch_shape = b
        elif b and b != batch_shape:
            raise ValueError(f"inconsistent parameter batch shapes: {batch_shape} vs {b}")

    pmask, u8_flat, d6_flat = _pack_raw_params(
        ref,
        batch_shape,
        dtype,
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
    u8_tails = ((nb, 10), (nb, 12), (nb,), (3,), (nv,), (nv,), (nv,), (nv,))
    d6_tails = ((nb,), (nb, 3), (nb, 6), (nb, 10), (nb, 6), (nb, 3))
    u8 = tuple(
        None if a.shape == (0,) else a.reshape((*batch_shape, *t))
        for a, t in zip(u8_flat, u8_tails)
    )
    d6 = tuple(
        None if a.shape == (0,) else a.reshape((*batch_shape, *t))
        for a, t in zip(d6_flat, d6_tails)
    )
    return ModelParameters(u8, d6, ref.uid, pmask)


def prepare_params(
    ref: ModelRef,
    batch_shape: tuple[int, ...],
    dtype: Any,
    *,
    params: ModelParameters | None = None,
    mass: Any = None,
    com: Any = None,
    inertia_com: Any = None,
    inertial_params: Any = None,
    inertias: Any = None,
    placements: Any = None,
    gravity: Any = None,
    armature: Any = None,
    damping: Any = None,
    friction: Any = None,
    friction_velocity: Any = None,
    threads: int = 1,
) -> tuple[int, tuple[Any, ...], tuple[Any, ...]]:
    """Normalize optional functional parameters into `(param_mask, u8, d6)` for `param_*` primitives.

    `u8 = (p_ci, p_xtree, p_tol, grav, arm, damp, fric, p_fvel)`
    `d6 = (mass, com, ic6, pi, place_car, trans)`
    Unused entries are empty `(0,)` sentinel arrays.
    """
    _require_jax()
    import jax.numpy as jnp

    if params is not None:
        if has_any_params(
            mass, com, inertia_com, inertial_params, inertias,
            placements, gravity, armature, damping, friction, friction_velocity,
        ):
            raise ValueError("cannot pass both `params` and individual parameter override kwargs")
        if not isinstance(params, ModelParameters):
            raise TypeError(f"params must be a ModelParameters instance, got {type(params).__name__}")
        if params.model_uid != ref.uid:
            raise ValueError("params was packed for a different Model")
        batch_size = 1
        for d in batch_shape:
            batch_size *= d
        nb, nv = ref.num_bodies, ref.nv
        u8_tails = ((nb, 10), (nb, 12), (nb,), (3,), (nv,), (nv,), (nv,), (nv,))
        d6_tails = ((nb,), (nb, 3), (nb, 6), (nb, 10), (nb, 6), (nb, 3))
        u8 = tuple(
            _fit_leaf(jnp, a, t, batch_shape, batch_size, dtype)
            for a, t in zip(params.u8, u8_tails)
        )
        d6 = tuple(
            _fit_leaf(jnp, a, t, batch_shape, batch_size, dtype)
            for a, t in zip(params.d6, d6_tails)
        )
        return params.param_mask, u8, d6

    return _pack_raw_params(
        ref,
        batch_shape,
        dtype,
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


# ---- Dense RNEA Regressors & Jacobians -----------------------------------------------------


def joint_torque_regressor(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    *,
    placements: bool = False,
    gravity: bool = False,
    armature: bool = False,
    damping: bool = False,
    friction: bool = False,
    joint_dynamics: bool = False,
    external_forces: Any | None = None,
    threads: int = 1,
) -> Any:
    """Batched dense RNEA inertial torque regressor ``Y(q, v, a)`` of shape ``(*batch, nv, 10 * nb)``.

    When any optional Jacobian flag (`placements`, `gravity`, `armature`, `damping`, `friction`,
    `joint_dynamics`) is True, returns a dict with ``'inertial_params'`` plus each requested Jacobian.
    """
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    if joint_dynamics:
        armature = damping = friction = True
    ref, qv_2d, _qc_2d, batch_shape, _ = _resolve_q(model, q)
    v_raw = jnp.asarray(v)
    a_raw = jnp.asarray(a)
    ext_raw = None if external_forces is None else jnp.asarray(external_forces)
    dtype = jnp.result_type(*[x.dtype for x in (qv_2d, v_raw, a_raw, ext_raw) if x is not None])
    dtype_suffix(dtype)

    batch_size = 1
    for d in batch_shape:
        batch_size *= d

    v_arr = jnp.asarray(v_raw, dtype=dtype)
    a_arr = jnp.asarray(a_raw, dtype=dtype)
    expected_nv = (*batch_shape, ref.nv)
    if v_arr.shape != expected_nv:
        raise ValueError(f"v must have shape {expected_nv}, got {v_arr.shape}")
    if a_arr.shape != expected_nv:
        raise ValueError(f"a must have shape {expected_nv}, got {a_arr.shape}")
    if ext_raw is None:
        ext_3d = jnp.zeros((0,), dtype=dtype)
    else:
        ext_arr = jnp.asarray(ext_raw, dtype=dtype)
        expected_ext = (*batch_shape, ref.num_bodies, 6)
        if ext_arr.shape != expected_ext:
            raise ValueError(f"external_forces must have shape {expected_ext}, got {ext_arr.shape}")
        ext_3d = ext_arr.reshape(batch_size, ref.num_bodies, 6)

    Y, P, G, A, D, F = _pc.joint_torque_regressor_p.bind(
        qv_2d.astype(dtype),
        v_arr.reshape(batch_size, ref.nv),
        a_arr.reshape(batch_size, ref.nv),
        ext_3d,
        model_ref=ref,
        want_placements=bool(placements),
        want_gravity=bool(gravity),
        want_armature=bool(armature),
        want_damping=bool(damping),
        want_friction=bool(friction),
        threads=int(threads),
    )
    Y_out = Y.reshape(*batch_shape, ref.nv, ref.num_bodies * 10)
    if not (placements or gravity or armature or damping or friction):
        return Y_out
    out: dict[str, Any] = {"inertial_params": Y_out}
    if placements:
        out["placements"] = P.reshape(*batch_shape, ref.nv, ref.num_bodies * 6)
    if gravity:
        out["gravity"] = G.reshape(*batch_shape, ref.nv, 3)
    if armature:
        out["armature"] = A.reshape(*batch_shape, ref.nv)
    if damping:
        out["damping"] = D.reshape(*batch_shape, ref.nv)
    if friction:
        out["friction"] = F.reshape(*batch_shape, ref.nv)
    return out


def rnea_gravity_jacobian(model: Any, q: Any, *, threads: int = 1) -> Any:
    """Lightweight O(N_b) dense gravity Jacobian ``d(tau)/d(g)`` of shape ``(*batch, nv, 3)``."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, qv_2d, _qc_2d, batch_shape, _ = _resolve_q(model, q)
    G = _pc.rnea_gravity_jacobian_p.bind(qv_2d, model_ref=ref, threads=int(threads))
    return G.reshape(*batch_shape, ref.nv, 3)


def rnea_joint_dynamics_jacobian(
    model: Any,
    v: Any,
    a: Any,
    *,
    armature: bool = True,
    damping: bool = True,
    friction: bool = True,
    threads: int = 1,
) -> tuple[Any, Any, Any]:
    """Standalone O(nv) joint-dynamics Jacobian diagonals ``(d_armature, d_damping, d_friction)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref = get_model_ref(model)
    v_arr = jnp.asarray(v)
    a_arr = jnp.asarray(a)
    dtype = jnp.result_type(v_arr.dtype, a_arr.dtype)
    dtype_suffix(dtype)
    v_arr = v_arr.astype(dtype)
    a_arr = a_arr.astype(dtype)
    if v_arr.ndim == 0 or v_arr.shape[-1] != ref.nv:
        raise ValueError(f"v must have trailing dimension {ref.nv}, got shape {v_arr.shape}")
    if a_arr.shape != v_arr.shape:
        raise ValueError(f"a must have shape {v_arr.shape}, got {a_arr.shape}")
    batch_shape = v_arr.shape[:-1]
    batch_size = 1
    for d in batch_shape:
        batch_size *= d
    A, D, F = _pc.rnea_joint_dynamics_jacobian_p.bind(
        v_arr.reshape(batch_size, ref.nv),
        a_arr.reshape(batch_size, ref.nv),
        model_ref=ref,
        want_armature=bool(armature),
        want_damping=bool(damping),
        want_friction=bool(friction),
        threads=int(threads),
    )
    return (
        A.reshape(*batch_shape, ref.nv) if armature else None,
        D.reshape(*batch_shape, ref.nv) if damping else None,
        F.reshape(*batch_shape, ref.nv) if friction else None,
    )


# ---- Log-Cholesky SPD pseudo-inertia parameterization --------------------------------------


def log_cholesky_to_inertial_params(theta: Any) -> Any:
    """Map unconstrained Log-Cholesky parameters ``theta`` of shape ``(..., 10)`` onto physically
    consistent standard barycentric inertial parameters ``pi`` of shape ``(..., 10)`` =
    ``[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]`` via the 4x4 SPD pseudo-inertia ``J = L L^T``.
    """
    _require_jax()
    import jax.numpy as jnp

    th = jnp.asarray(theta)
    if th.ndim < 1 or th.shape[-1] != 10:
        raise ValueError(f"theta must have trailing dimension 10, got shape {th.shape}")
    d0 = jnp.exp(th[..., 0])
    d1 = jnp.exp(th[..., 1])
    d2 = jnp.exp(th[..., 2])
    d3 = jnp.exp(th[..., 3])
    l10, l20, l21, l30, l31, l32 = (th[..., i] for i in range(4, 10))
    j00 = d0 * d0
    j10 = l10 * d0
    j11 = l10 * l10 + d1 * d1
    j20 = l20 * d0
    j21 = l20 * l10 + l21 * d1
    j22 = l20 * l20 + l21 * l21 + d2 * d2
    j30 = l30 * d0
    j31 = l30 * l10 + l31 * d1
    j32 = l30 * l20 + l31 * l21 + l32 * d2
    j33 = l30 * l30 + l31 * l31 + l32 * l32 + d3 * d3
    return jnp.stack(
        [j33, j30, j31, j32, j11 + j22, -j10, j00 + j22, -j20, -j21, j00 + j11],
        axis=-1,
    )


def inertial_params_to_log_cholesky(pi: Any) -> Any:
    """Inverse map from standard barycentric inertial parameters ``pi`` of shape ``(..., 10)``
    to unconstrained Log-Cholesky parameters ``theta`` of shape ``(..., 10)``."""
    _require_jax()
    import jax.numpy as jnp

    p = jnp.asarray(pi)
    if p.ndim < 1 or p.shape[-1] != 10:
        raise ValueError(f"pi must have trailing dimension 10, got shape {p.shape}")
    m, hx, hy, hz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    ixx, ixy, iyy, ixz, iyz, izz = (p[..., i] for i in range(4, 10))
    j00 = 0.5 * (-ixx + iyy + izz)
    j11 = 0.5 * (ixx - iyy + izz)
    j22 = 0.5 * (ixx + iyy - izz)
    j10, j20, j21 = -ixy, -ixz, -iyz
    d0 = jnp.sqrt(j00)
    l10 = j10 / d0
    d1 = jnp.sqrt(j11 - l10 * l10)
    l20 = j20 / d0
    l21 = (j21 - l20 * l10) / d1
    d2 = jnp.sqrt(j22 - l20 * l20 - l21 * l21)
    l30 = hx / d0
    l31 = (hy - l30 * l10) / d1
    l32 = (hz - l30 * l20 - l31 * l21) / d2
    d3 = jnp.sqrt(m - l30 * l30 - l31 * l31 - l32 * l32)
    return jnp.stack(
        [jnp.log(d0), jnp.log(d1), jnp.log(d2), jnp.log(d3), l10, l20, l21, l30, l31, l32],
        axis=-1,
    )
