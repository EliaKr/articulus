"""Differentiable kinematics, Jacobians, center of mass, and configuration ops for JAX."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import ReferenceFrame
from . import _primitives, _primitives_kinematics as _pk
from ._ffi import _require_jax, concat_last, dtype_suffix, encode_reference
from ._manifold import SE3, _ensure_pytrees, _resolve_q, _step_result


def _rotation_to_quaternion(jnp, rotation):
    """Convert `(..., 3, 3)` rotation matrices to `(..., 4)` `(w, x, y, z)` quaternions (`w >= 0`)."""
    m00, m01, m02 = rotation[..., 0, 0], rotation[..., 0, 1], rotation[..., 0, 2]
    m10, m11, m12 = rotation[..., 1, 0], rotation[..., 1, 1], rotation[..., 1, 2]
    m20, m21, m22 = rotation[..., 2, 0], rotation[..., 2, 1], rotation[..., 2, 2]
    candidates = jnp.stack(
        [
            jnp.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], axis=-1),
            jnp.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], axis=-1),
            jnp.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], axis=-1),
            jnp.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], axis=-1),
        ],
        axis=-2,
    )
    diag = jnp.stack([candidates[..., i, i] for i in range(4)], axis=-1)
    best = jnp.argmax(diag, axis=-1)
    one_hot = jnp.eye(4, dtype=rotation.dtype)[best]
    quat = jnp.einsum("...k,...kj->...j", one_hot, candidates)
    norm = jnp.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / jnp.maximum(norm, jnp.asarray(1e-30, dtype=rotation.dtype))
    return jnp.where(quat[..., :1] < 0, -quat, quat)


_EXTRACT_PLACEMENT_FN = None


def _get_extract_placement():
    global _EXTRACT_PLACEMENT_FN
    if _EXTRACT_PLACEMENT_FN is not None:
        return _EXTRACT_PLACEMENT_FN
    jax = _require_jax()
    import jax.numpy as jnp

    @jax.custom_jvp
    def _extract_placement(pose_12, pose_car):
        del pose_car
        R = pose_12[..., :9].reshape(*pose_12.shape[:-1], 3, 3)
        t = pose_12[..., 9:]
        return R, t

    @_extract_placement.defjvp
    def _extract_placement_jvp(primals, tangents):
        pose_12, _pose_car = primals
        _dpose_12, twist = tangents
        R = pose_12[..., :9].reshape(*pose_12.shape[:-1], 3, 3)
        t = pose_12[..., 9:]
        w = twist[..., :3]
        u = twist[..., 3:]
        zero = jnp.zeros_like(w[..., 0])
        skew = jnp.stack(
            [
                zero, -w[..., 2], w[..., 1],
                w[..., 2], zero, -w[..., 0],
                -w[..., 1], w[..., 0], zero,
            ],
            axis=-1,
        ).reshape(*w.shape[:-1], 3, 3)
        dR = jnp.matmul(R, skew)
        dt = jnp.einsum("...ij,...j->...i", R, u)
        return (R, t), (dR, dt)

    _EXTRACT_PLACEMENT_FN = _extract_placement
    return _EXTRACT_PLACEMENT_FN


def _normalize_indices(indices: Any, limit: int, kind: str) -> tuple[tuple[int, ...], bool]:
    single = isinstance(indices, (int, np.integer))
    if single:
        idx = int(indices)
        if idx < 0 or idx >= limit:
            raise IndexError(f"{kind} index {idx} out of range for model with {limit} {kind}s")
        return (idx,), True
    idx_tuple = tuple(int(i) for i in indices)
    for idx in idx_tuple:
        if idx < 0 or idx >= limit:
            raise IndexError(f"{kind} index {idx} out of range for model with {limit} {kind}s")
    return idx_tuple, False


def _check_nv_vec(arr, name: str, batch_shape: tuple[int, ...], nv: int, dtype):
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


def _frame_call(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    frames: Any,
    *,
    reference: ReferenceFrame = ReferenceFrame.LOCAL,
    threads: int = 1,
):
    jax = _require_jax()
    import jax.numpy as jnp

    _ensure_pytrees()
    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    frame_tuple, single = _normalize_indices(frames, ref.num_frames, "frame")
    ref_code = encode_reference(reference)

    if a is not None and v is None:
        raise ValueError("v must be provided when a is provided")
    has_v = v is not None
    has_a = a is not None

    arrays = [q_val]
    if has_v:
        arrays.append(jnp.asarray(v))
    if has_a:
        arrays.append(jnp.asarray(a))
    dtype = jnp.result_type(*[x.dtype for x in arrays])
    dtype_suffix(dtype)

    q_val = q_val.astype(dtype)
    q_car = q_car.astype(dtype)
    v_2d = _check_nv_vec(v, "v", batch_shape, ref.nv, dtype) if has_v else jnp.empty((0,), dtype=dtype)
    a_2d = _check_nv_vec(a, "a", batch_shape, ref.nv, dtype) if has_a else jnp.empty((0,), dtype=dtype)

    pose_12, pose_car, vel, acc = _pk.frame_kinematics_p.bind(
        q_val, q_car, v_2d, a_2d,
        model_ref=ref,
        threads=int(threads),
        frames=frame_tuple,
        reference=ref_code,
        has_v=has_v,
        has_a=has_a,
    )
    F = len(frame_tuple)
    lead = batch_shape if single else (*batch_shape, F)
    pose_12 = pose_12.reshape(*lead, 12)
    pose_car = pose_car.reshape(*lead, 6)
    vel_out = vel.reshape(*lead, 6) if has_v else None
    acc_out = acc.reshape(*lead, 6) if has_a else None
    return pose_12, pose_car, vel_out, acc_out, jax, jnp


def _pose12_to_se3(jax, jnp, pose_12, pose_car) -> SE3:
    p12 = jax.lax.stop_gradient(pose_12)
    R = p12[..., :9].reshape(*p12.shape[:-1], 3, 3)
    t = p12[..., 9:]
    val = concat_last([_rotation_to_quaternion(jnp, R), t])
    return SE3(val, pose_car)


def frame_pose(model: Any, q: Any, frames: Any, *, threads: int = 1) -> SE3:
    """World pose of one frame index `(...,)` or a sequence `(..., F)` as a differentiable `SE3`."""
    pose_12, pose_car, _, _, jax, jnp = _frame_call(model, q, None, None, frames, threads=threads)
    return _pose12_to_se3(jax, jnp, pose_12, pose_car)


def frame_placement(model: Any, q: Any, frames: Any, *, threads: int = 1) -> tuple[Any, Any]:
    """World rotation `(..., [F,] 3, 3)` and position `(..., [F,] 3)` of frames."""
    pose_12, pose_car, _, _, _, _ = _frame_call(model, q, None, None, frames, threads=threads)
    return _get_extract_placement()(pose_12, pose_car)


def frame_velocity(
    model: Any,
    q: Any,
    v: Any,
    frames: Any,
    *,
    reference: ReferenceFrame = ReferenceFrame.LOCAL,
    threads: int = 1,
) -> Any:
    """Spatial velocity `(..., [F,] 6)` (angular first) of frames in `reference`."""
    _, _, vel, _, _, _ = _frame_call(
        model, q, v, None, frames, reference=reference, threads=threads
    )
    return vel


def frame_acceleration(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    frames: Any,
    *,
    reference: ReferenceFrame = ReferenceFrame.LOCAL,
    threads: int = 1,
) -> Any:
    """Spatial acceleration `(..., [F,] 6)` (angular first, without gravity) of frames."""
    _, _, _, acc, _, _ = _frame_call(
        model, q, v, a, frames, reference=reference, threads=threads
    )
    return acc


def frame_kinematics(
    model: Any,
    q: Any,
    v: Any,
    a: Any,
    frames: Any,
    *,
    reference: ReferenceFrame = ReferenceFrame.LOCAL,
    threads: int = 1,
) -> tuple[SE3, Any, Any]:
    """`(SE3 pose, velocity, acceleration)` of frames in a single tree pass."""
    pose_12, pose_car, vel, acc, jax, jnp = _frame_call(
        model, q, v, a, frames, reference=reference, threads=threads
    )
    return _pose12_to_se3(jax, jnp, pose_12, pose_car), vel, acc


def frame_jacobian(
    model: Any,
    q: Any,
    frames: Any,
    *,
    reference: ReferenceFrame = ReferenceFrame.LOCAL,
    threads: int = 1,
) -> Any:
    """Geometric Jacobian `(..., [F,] 6, nv)` of one or more frames in `reference`."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    frame_tuple, single = _normalize_indices(frames, ref.num_frames, "frame")
    ref_code = encode_reference(reference)
    # Native layout is (B, F, nv, 6); transpose last two axes to (..., [F,] 6, nv).
    J_col = _pk.frame_jacobian_p.bind(
        q_val, q_car,
        model_ref=ref, threads=int(threads), targets=frame_tuple, reference=ref_code,
    )
    J = J_col.swapaxes(-2, -1)
    if single:
        return J.reshape(*batch_shape, 6, ref.nv)
    return J.reshape(*batch_shape, len(frame_tuple), 6, ref.nv)


def body_jacobian(
    model: Any,
    q: Any,
    bodies: Any,
    *,
    reference: ReferenceFrame = ReferenceFrame.LOCAL,
    threads: int = 1,
) -> Any:
    """Geometric Jacobian `(..., [Nb,] 6, nv)` of one or more bodies in `reference`."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    body_tuple, single = _normalize_indices(bodies, ref.num_bodies, "body")
    ref_code = encode_reference(reference)
    J_col = _pk.body_jacobian_p.bind(
        q_val, q_car,
        model_ref=ref, threads=int(threads), targets=body_tuple, reference=ref_code,
    )
    J = J_col.swapaxes(-2, -1)
    if single:
        return J.reshape(*batch_shape, 6, ref.nv)
    return J.reshape(*batch_shape, len(body_tuple), 6, ref.nv)


def center_of_mass(
    model: Any,
    q: Any,
    v: Any = None,
    a: Any = None,
    *,
    threads: int = 1,
) -> Any:
    """World center of mass `(..., 3)`, or `(com, vel)` with `v`, or `(com, vel, acc)` with `v, a`."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    if a is not None and v is None:
        raise ValueError("center_of_mass needs v when a is given")
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    level = 2 if a is not None else (1 if v is not None else 0)
    arrays = [q_val]
    if level >= 1:
        arrays.append(jnp.asarray(v))
    if level >= 2:
        arrays.append(jnp.asarray(a))
    dtype = jnp.result_type(*[x.dtype for x in arrays])
    dtype_suffix(dtype)
    q_val = q_val.astype(dtype)
    q_car = q_car.astype(dtype)
    v_2d = _check_nv_vec(v, "v", batch_shape, ref.nv, dtype) if level >= 1 else jnp.empty((0,), dtype=dtype)
    a_2d = _check_nv_vec(a, "a", batch_shape, ref.nv, dtype) if level >= 2 else jnp.empty((0,), dtype=dtype)
    com, vel, acc = _pk.center_of_mass_p.bind(
        q_val, q_car, v_2d, a_2d, model_ref=ref, threads=int(threads), level=level
    )
    com_out = com.reshape(*batch_shape, 3)
    if level == 0:
        return com_out
    vel_out = vel.reshape(*batch_shape, 3)
    if level == 1:
        return com_out, vel_out
    return com_out, vel_out, acc.reshape(*batch_shape, 3)


def center_of_mass_jacobian(model: Any, q: Any, *, threads: int = 1) -> Any:
    """World center-of-mass Jacobian `(..., 3, nv)`."""
    _require_jax()
    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, _ = _resolve_q(model, q)
    J_col = _pk.center_of_mass_jacobian_p.bind(q_val, q_car, model_ref=ref, threads=int(threads))
    return J_col.swapaxes(-2, -1).reshape(*batch_shape, 3, ref.nv)


def integrate(model: Any, q: Any, v: Any, dt: float = 1.0, *, threads: int = 1) -> Any:
    """Manifold configuration integration ``q_next = q Exp(v * dt)``."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q_val, q_car, batch_shape, is_cfg = _resolve_q(model, q)
    v_arr = jnp.asarray(v)
    dtype = jnp.result_type(q_val.dtype, v_arr.dtype)
    dtype_suffix(dtype)
    q_val = q_val.astype(dtype)
    q_car = q_car.astype(dtype)
    v_2d = _check_nv_vec(v_arr, "v", batch_shape, ref.nv, dtype)
    qn_val, qn_car = _pk.integrate_p.bind(
        q_val, q_car, v_2d, model_ref=ref, threads=int(threads), dt=float(dt)
    )
    return _step_result(ref, is_cfg, qn_val, qn_car, batch_shape)


def difference(model: Any, q0: Any, q1: Any, *, threads: int = 1) -> Any:
    """Manifold configuration tangent ``v = Log(q0^-1 q1)`` with shape `(..., nv)`."""
    _require_jax()
    import jax.numpy as jnp

    _primitives._ensure_primitives()
    ref, q0_val, q0_car, batch_shape, _ = _resolve_q(model, q0)
    ref1, q1_val, q1_car, batch_shape1, _ = _resolve_q(model, q1)
    if ref1.layout != ref.layout:
        raise ValueError("q0 and q1 must belong to models with the same layout")
    if batch_shape != batch_shape1:
        raise ValueError(
            f"q0 and q1 must have the same batch shape; got {batch_shape} and {batch_shape1}"
        )
    dtype = jnp.result_type(q0_val.dtype, q1_val.dtype)
    dtype_suffix(dtype)
    v_2d = _pk.difference_p.bind(
        q0_val.astype(dtype),
        q0_car.astype(dtype),
        q1_val.astype(dtype),
        q1_car.astype(dtype),
        model_ref=ref,
        threads=int(threads),
    )
    return v_2d.reshape(*batch_shape, ref.nv)


def interpolate(model: Any, q0: Any, q1: Any, alpha: Any, *, threads: int = 1) -> Any:
    """Geodesic configuration interpolation ``q0 Exp(alpha * Log(q0^-1 q1))``.

    ``alpha`` may be a Python float, a traced 0-D JAX scalar, or a batched array broadcastable
    to the leading batch shape of ``q0``/``q1`` — fully differentiable in ``q0``, ``q1``, and
    ``alpha``, CUDA-graph compatible, and vmap-able over ``alpha``.
    """
    _require_jax()
    import jax.numpy as jnp

    v = difference(model, q0, q1, threads=threads)
    alpha_arr = jnp.asarray(alpha, dtype=v.dtype)
    if alpha_arr.ndim == 0:
        scaled = alpha_arr * v
    elif alpha_arr.shape == v.shape[:-1]:
        scaled = alpha_arr[..., None] * v
    elif alpha_arr.shape == (*v.shape[:-1], 1):
        scaled = alpha_arr * v
    else:
        raise ValueError(
            f"alpha must be a scalar or match batch shape {v.shape[:-1]}; got {alpha_arr.shape}"
        )
    return integrate(model, q0, scaled, dt=1.0, threads=threads)
