from __future__ import annotations

import atexit
import contextlib
import contextvars
import ctypes
import functools
import inspect
import itertools
import math
import sys
import threading
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import ConstraintSolver, ReferenceFrame, has_runtime_validation
from .. import batch as _batch
from .. import cuda as _cuda
from .. import manifold as _manifold

if TYPE_CHECKING:
    import torch as _torch_module
from . import _caches
from ._caches import (
    _OBJECTS,
    _Q,
    _as_array,
    _bind,
    _call_workspace,
    _check_state,
    _columns_bar,
    _forward_ad,
    _forward_only,
    _frames_columns_bar,
    _from_host,
    _get_function,
    _group_tangent,
    _handle,
    _host_array,
    _lead_primal,
    _like,
    _model_shaped,
    _native,
    _optional,
    _require_torch,
    _resolve_tangent_group,
    _rows,
    _shaped,
    _step_dt,
    _stream,
    _tangent,
    _tangent_group_unpack,
    _tangents,
    _tracks_parameters,
    _upload_state,
)
from ._manifold import (
    Configuration,
    SE3,
    _model_layout,
    _q_and_spec,
    _resolve_q,
    _step_carrier,
    _step_result,
)
from ._dynamics import (
    _apply_product,
    _product_impl,
)

def _rotation_to_quaternion(torch, rotation):
    """(..., 3, 3) rotation matrices to (..., 4) quaternions (w, x, y, z), w >= 0, from whichever
    of the four components is largest."""
    m00, m01, m02 = rotation[..., 0, 0], rotation[..., 0, 1], rotation[..., 0, 2]
    m10, m11, m12 = rotation[..., 1, 0], rotation[..., 1, 1], rotation[..., 1, 2]
    m20, m21, m22 = rotation[..., 2, 0], rotation[..., 2, 1], rotation[..., 2, 2]
    candidates = torch.stack([
        torch.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], dim=-1),
    ], dim=-2)
    best = torch.stack([candidates[..., i, i] for i in range(4)], dim=-1).argmax(dim=-1)
    index = best[..., None, None].expand(*best.shape, 1, 4)
    quaternion = candidates.gather(-2, index).squeeze(-2)
    quaternion = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    return torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)


# ---- motions in a reference frame -----------------------------------------------------------------
# The native frame kinematics and Jacobians express a local motion m = (w, u) of a frame with
# placement (R, p) as (R w, R u) for LOCAL_WORLD_ALIGNED, plus p x R w on the linear part for WORLD
# (express_motion). The derivatives of the expressed motion are those of m (the native local ones)
# and of the placement, whose tangent is the frame's body twist xi: dR = R [xi_angular]x and
# dp = R xi_linear. Every array is (..., 6) (or (..., 3, 3) and (..., 3) for R and p), broadcasting.
def _rotate(rotation, vector):
    # Avoid PyTorch's cuBLAS batched 3x3 matmul path on CUDA (which wastes tiles and copies
    # broadcast rotations) and avoid broadcast-matmul overhead on CPU.
    if rotation.is_cuda:
        return (rotation * vector[..., None, :]).sum(dim=-1)
    return (rotation[..., :, 0] * vector[..., 0:1]
            + rotation[..., :, 1] * vector[..., 1:2]
            + rotation[..., :, 2] * vector[..., 2:3])


def _mat3_mul(a, b):
    if a.is_cuda:
        return (a[..., :, :, None] * b[..., None, :, :]).sum(dim=-2)
    return a @ b


def _cross(torch, a, b):
    a, b = torch.broadcast_tensors(a, b)
    return torch.cross(a, b, dim=-1)


def _express_motion(torch, reference, rotation, translation, local):
    """The local motion expressed in `reference`."""
    angular = _rotate(rotation, local[..., :3])
    linear = _rotate(rotation, local[..., 3:])
    if reference == ReferenceFrame.WORLD:
        linear = linear + _cross(torch, translation, angular)
    return torch.cat([angular, linear], dim=-1)


def _local_motion(torch, reference, rotation, translation, motion):
    """The local motion whose expression in `reference` is `motion`."""
    transpose = rotation.transpose(-1, -2)
    angular, linear = motion[..., :3], motion[..., 3:]
    if reference == ReferenceFrame.WORLD:
        linear = linear - _cross(torch, translation, angular)
    return torch.cat([_rotate(transpose, angular), _rotate(transpose, linear)], dim=-1)


def _expressed_tangent(torch, reference, rotation, translation, local, local_tangent, twist):
    """The tangent of the expressed motion, from the local one, its tangent and the twist."""
    turn = twist[..., :3]
    d_angular = _rotate(rotation, _cross(torch, turn, local[..., :3]) + local_tangent[..., :3])
    d_linear = _rotate(rotation, _cross(torch, turn, local[..., 3:]) + local_tangent[..., 3:])
    if reference == ReferenceFrame.WORLD:
        d_linear = (d_linear + _cross(torch, _rotate(rotation, twist[..., 3:]),
                                      _rotate(rotation, local[..., :3]))
                    + _cross(torch, translation, d_angular))
    return torch.cat([d_angular, d_linear], dim=-1)


def _twist_cotangent(torch, rotation, rotation_bar, translation_bar):
    """The body twist's cotangent of a placement's cotangents (either may be None): a
    perturbation (theta, u) of the twist moves R by R [theta]x and p by R u."""
    parts = []
    if rotation_bar is not None:
        if rotation.is_cuda:
            # vee(R^T B - B^T R) = sum_k (B_k x R_k), avoiding transposed 3x3 cuBLAS bmm.
            rb, r = torch.broadcast_tensors(rotation_bar, rotation)
            parts.append(torch.linalg.cross(rb, r, dim=-1).sum(dim=-2))
        else:
            m = rotation.transpose(-1, -2) @ rotation_bar
            parts.append(torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                                      m[..., 1, 0] - m[..., 0, 1]], dim=-1))
    else:
        parts.append(torch.zeros_like(rotation[..., 0]))
    if translation_bar is not None:
        parts.append(_rotate(rotation.transpose(-1, -2), translation_bar))
    else:
        parts.append(torch.zeros_like(rotation[..., 0]))
    return torch.cat(parts, dim=-1)


def _frame_outputs(torch, ctx, outputs, batch, count, pose, velocity, acceleration):
    """The tensors of a frame call, from the native (batch, frames * entries) arrays."""
    results = []
    if "se3" in outputs or "placement" in outputs:
        entries = pose.reshape(batch, count, 12)
        rotation, translation = entries[..., :9].reshape(batch, count, 3, 3), entries[..., 9:]
    if "se3" in outputs:
        value = torch.cat([_rotation_to_quaternion(torch, rotation), translation], dim=-1)
        ctx.mark_non_differentiable(value)
        results += [value, torch.zeros_like(value[..., :6])]
    if "placement" in outputs:
        # Contiguous, as their tangents are (forward mode needs the layouts to match).
        results += [rotation.contiguous(), translation.contiguous()]
    if "velocity" in outputs:
        results.append(velocity.reshape(batch, count, 6))
    if "acceleration" in outputs:
        results.append(acceleration.reshape(batch, count, 6))
    return tuple(results)


def _frame_cotangents(torch, ctx, outputs, grads):
    """(pose_bar, velocity_bar, acceleration_bar), each flat (batch, frames * 6) or None, from the
    gradients of a frame call's outputs."""
    grads = list(grads)
    batch, count = ctx.frame_batch, len(ctx.frames)
    pose_bar = None

    def add(term):
        nonlocal pose_bar
        pose_bar = term if pose_bar is None else pose_bar + term
    if "se3" in outputs:
        grads.pop(0)
        carrier = grads.pop(0)
        if carrier is not None:
            add(carrier.reshape(batch, count, 6))
    if "placement" in outputs:
        rotation_bar, translation_bar = grads.pop(0), grads.pop(0)
        if rotation_bar is not None or translation_bar is not None:
            add(_twist_cotangent(torch, ctx.rotation, rotation_bar, translation_bar))
    velocity_bar = grads.pop(0) if "velocity" in outputs else None
    acceleration_bar = grads.pop(0) if "acceleration" in outputs else None
    flat = [None if bar is None else bar.reshape(batch, count * 6).contiguous()
            for bar in (pose_bar, velocity_bar, acceleration_bar)]
    return tuple(flat)


def _frame_tangents(torch, ctx, outputs, pose_tangent, velocity_tangent, acceleration_tangent):
    """The tangents of a frame call's outputs, from the native flat arrays."""
    batch, count = ctx.frame_batch, len(ctx.frames)
    results = []
    twist = pose_tangent.reshape(batch, count, 6)
    if "se3" in outputs:
        results += [None, twist]
    if "placement" in outputs:
        angular, linear = twist[..., :3], twist[..., 3:]
        x, y, z = angular[..., 0], angular[..., 1], angular[..., 2]
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(batch, count, 3, 3)
        results += [_mat3_mul(ctx.rotation, skew), _rotate(ctx.rotation, linear)]
    locals_ = (None, None) if ctx.reference == ReferenceFrame.LOCAL else _local_motions(torch, ctx)
    for name, tangent, local in (("velocity", velocity_tangent, locals_[0]),
                                 ("acceleration", acceleration_tangent, locals_[1])):
        if name not in outputs:
            continue
        tangent = tangent.reshape(batch, count, 6)
        if ctx.reference != ReferenceFrame.LOCAL:
            tangent = _expressed_tangent(torch, ctx.reference, ctx.reference_rotation,
                                         ctx.reference_translation, local, tangent, twist)
        results.append(tangent)
    return tuple(results)


def _frame_kept(ctx, outputs, reference, pose, velocity, acceleration):
    """What the derivatives of a frame call need besides its inputs, to save with them: the
    frames' placements for an SE(3) or placement output or a reference other than LOCAL, and in
    such a reference the native (expressed) motions, whose local ones _local_motions recovers."""
    ctx.reference = reference
    ctx.keeps_pose = "se3" in outputs or "placement" in outputs or reference != ReferenceFrame.LOCAL
    kept = [pose] if ctx.keeps_pose else []
    if reference != ReferenceFrame.LOCAL:
        kept += [motion for motion in (velocity, acceleration) if motion is not None]
    return kept


def _restore_frame_kept(ctx, kept):
    """The views of a frame call's saved placements and motions (see _frame_kept) its derivatives
    read."""
    if not ctx.keeps_pose:
        return
    batch, count = ctx.frame_batch, len(ctx.frames)
    kept = list(kept)
    entries = kept.pop(0).reshape(batch, count, 12)
    ctx.rotation = ctx.reference_rotation = entries[..., :9].reshape(batch, count, 3, 3)
    ctx.reference_translation = entries[..., 9:]
    if ctx.reference != ReferenceFrame.LOCAL:
        ctx.expressed = [kept.pop(0).reshape(batch, count, 6) if present else None
                         for present in (ctx.has_v, ctx.has_a)]


def _local_motions(torch, ctx):
    """The local velocity and acceleration (or None) of a call in a reference."""
    return [None if motion is None else _local_motion(
        torch, ctx.reference, ctx.reference_rotation, ctx.reference_translation, motion)
        for motion in ctx.expressed]


def _per_frame(tensor, frames):
    """A (batch, len(frames) * k) cotangent as the (batch, frames, k) array the native reads."""
    return None if tensor is None else _host_array(tensor).reshape(tensor.shape[0], len(frames), -1)


def _width(tensor, columns):
    """`columns` if `tensor` is given, else 0: the width of an optional native output."""
    return 0 if tensor is None else columns


@_native("frame_kinematics(Tensor q, Tensor? v, Tensor? a, int[] frames, int reference, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, a, frames, reference, model, spec: (
             q.new_empty(q.shape[0], 12 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames)))))
def _frame_kinematics(q, v, a, frames, reference, model, spec):
    """The frames' (batch, frames * 12) poses (rotation row-major, then translation) and, with v
    and a, their (batch, frames * 6) velocities and accelerations in `reference`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, **{key: value for key, value in (("v", v), ("a", a))
                                           if value is not None})
        pose, velocity, acceleration = _cuda.frame_kinematics_cuda(
            batch, frames, velocity=v is not None, acceleration=a is not None,
            reference=reference, stream=stream)
    else:
        pose, velocity, acceleration = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in _batch.frame_kinematics(
                batch, _host_array(q), frames, v=_as_array(v), a=_as_array(a),
                reference=reference))
    return pose, _optional(velocity, q), _optional(acceleration, q)


@_native("frame_kinematics_vjp(Tensor q, Tensor? v, Tensor? a, Tensor? pose_bar, "
         "Tensor? velocity_bar, Tensor? acceleration_bar, int[] frames, int reference, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, a, *rest: (
             q.new_empty(q.shape[0], _OBJECTS[rest[-2]].nv),
             q.new_empty(q.shape[0], _width(v, _OBJECTS[rest[-2]].nv)),
             q.new_empty(q.shape[0], _width(a, _OBJECTS[rest[-2]].nv))))
def _frame_kinematics_vjp(q, v, a, pose_bar, velocity_bar, acceleration_bar, frames, reference,
                          model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, **{key: value for key, value in (("v", v), ("a", a))
                                           if value is not None})
        q_bar, v_bar, a_bar = _cuda.frame_kinematics_vjp_cuda(
            batch, frames, pose_bar=pose_bar, velocity_bar=velocity_bar,
            acceleration_bar=acceleration_bar, reference=reference, stream=stream)
    else:
        q_bar, v_bar, a_bar = (
            None if array is None else _from_host(array, q)
            for array in _batch.frame_kinematics_vjp(
                batch, _host_array(q), frames, pose_bar=_per_frame(pose_bar, frames),
                velocity_bar=_per_frame(velocity_bar, frames),
                acceleration_bar=_per_frame(acceleration_bar, frames),
                v=_as_array(v), a=_as_array(a), reference=reference))
    return (q_bar, _optional(v_bar if v is not None else None, q),
            _optional(a_bar if a is not None else None, q))


@_native("frame_kinematics_jvp(Tensor q, Tensor dq, Tensor? v, Tensor? dv, Tensor? a, Tensor? da, "
         "int[] frames, int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, dq, v, dv, a, da, frames, model, spec: (
             q.new_empty(q.shape[0], 6 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames)))))
def _frame_kinematics_jvp(q, dq, v, dv, a, da, frames, model, spec):
    """The tangents of the frames' poses (body twists), velocities and accelerations (LOCAL)."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        tangents = {"dq": dq}
        if v is not None:
            tangents["dv"] = dq.new_zeros(dq.shape) if dv is None else dv
        if a is not None:
            tangents["da"] = dq.new_zeros(dq.shape) if da is None else da
        _upload_state(batch, stream, q, tangents=tangents,
                      **{key: value for key, value in (("v", v), ("a", a)) if value is not None})
        pose, velocity, acceleration = _cuda.frame_kinematics_jvp_cuda(
            batch, frames, velocity=v is not None, acceleration=a is not None, stream=stream)
    else:
        dv_in = dq.new_zeros(dq.shape) if (v is not None and dv is None) else dv
        da_in = dq.new_zeros(dq.shape) if (a is not None and da is None) else da
        pose, velocity, acceleration = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in _batch.frame_kinematics_jvp(
                batch, _host_array(q), frames, _host_array(dq), v=_as_array(v), dv=_as_array(dv_in),
                a=_as_array(a), da=_as_array(da_in)))
    return pose, _optional(velocity, q), _optional(acceleration, q)


@_native("frame_kinematics_fused_jvp(Tensor q, Tensor dq, Tensor? v, Tensor? dv, Tensor? a, "
         "Tensor? da, int[] frames, int reference, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, dq, v, dv, a, da, frames, reference, model, spec: (
             q.new_empty(q.shape[0], 12 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames))),
             q.new_empty(q.shape[0], 6 * len(frames)),
             q.new_empty(q.shape[0], _width(v, 6 * len(frames))),
             q.new_empty(q.shape[0], _width(a, 6 * len(frames)))))
def _frame_kinematics_fused_jvp(q, dq, v, dv, a, da, frames, reference, model, spec):
    """Primal poses/velocities/accelerations and their tangents in `reference`, in one pass."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        tangents = {"dq": dq}
        if v is not None:
            tangents["dv"] = dq.new_zeros(dq.shape) if dv is None else dv
        if a is not None:
            tangents["da"] = dq.new_zeros(dq.shape) if da is None else da
        _upload_state(batch, stream, q, tangents=tangents,
                      **{key: value for key, value in (("v", v), ("a", a)) if value is not None})
        (pose, velocity, acceleration), (pose_t, velocity_t, acceleration_t) = (
            _cuda.frame_kinematics_jvp_cuda(
                batch, frames, velocity=v is not None, acceleration=a is not None, primals=True,
                reference=reference, stream=stream))
    else:
        dv_in = dq.new_zeros(dq.shape) if (v is not None and dv is None) else dv
        da_in = dq.new_zeros(dq.shape) if (a is not None and da is None) else da
        primals, tangents = _batch.frame_kinematics_jvp(
            batch, _host_array(q), frames, _host_array(dq), v=_as_array(v), dv=_as_array(dv_in),
            a=_as_array(a), da=_as_array(da_in), reference=reference, primals=True)
        pose, velocity, acceleration = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in primals)
        pose_t, velocity_t, acceleration_t = (
            None if array is None else _from_host(array.reshape(array.shape[0], -1), q)
            for array in tangents)
    return (pose, _optional(velocity, q), _optional(acceleration, q),
            pose_t, _optional(velocity_t, q), _optional(acceleration_t, q))


@_native("frame_jacobian(Tensor q, int frame, int reference, int model, int spec) -> Tensor",
         _model_shaped(3, _rows("nv", 6)))
def _frame_jacobian(q, frame, reference, model, spec):
    """A frame's Jacobian in `reference` as (batch, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        jacobian = _cuda.frame_jacobian_cuda(batch, frame, reference=reference, stream=stream)
    else:
        jacobian = _from_host(_batch.frame_jacobian(batch, _host_array(q), frame, reference), q)
    return jacobian.reshape(q.shape[0], -1, 6)


@_native("frame_jacobian_jvp(Tensor q, Tensor dq, int frame, bool jacobian, int reference, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, dq, frame, jacobian, reference, model, spec: (
             q.new_empty(q.shape[0], _OBJECTS[model].nv if jacobian else 0, 6),
             q.new_empty(q.shape[0], _OBJECTS[model].nv, 6)))
def _frame_jacobian_jvp(q, dq, frame, jacobian, reference, model, spec):
    """(J, dJ) of a frame in `reference` along dq, (batch, nv, 6) each; J empty without
    `jacobian`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.frame_jacobian_jvp_cuda(
            batch, frame, reference=reference, stream=stream)
    else:
        values, tangent = _batch.frame_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), frame, reference=reference)
        values = _from_host(values, q)
        tangent = _from_host(tangent, q)
    shape = (q.shape[0], -1, 6)
    values = values.reshape(shape) if jacobian else q.new_empty(q.shape[0], 0, 6)
    return values, tangent.reshape(shape)


@_native("frame_jacobian_vjp(Tensor q, Tensor bar, int frame, int reference, int model, int spec) "
         "-> Tensor",
         _model_shaped(4, _rows("nv")))
def _frame_jacobian_vjp(q, bar, frame, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.frame_jacobian_vjp_cuda(
            batch, frame, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.frame_jacobian_vjp(
        batch, _host_array(q), frame, _columns_bar(_host_array(bar), 6), reference=reference), q)


@_native("frames_jacobian(Tensor q, int[] frames, int reference, int model, int spec) -> Tensor",
         lambda q, frames, reference, model, spec: q.new_empty(
             q.shape[0], len(frames), _OBJECTS[model].nv, 6))
def _frames_jacobian(q, frames, reference, model, spec):
    """Several frames' Jacobians in `reference` as (batch, frames, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        jacobian = _cuda.frame_jacobian_cuda(batch, frames, reference=reference, stream=stream)
    else:
        jacobian = _from_host(_batch.frame_jacobian(batch, _host_array(q), frames, reference), q)
    return jacobian.reshape(q.shape[0], len(frames), nv, 6)


@_native("frames_jacobian_jvp(Tensor q, Tensor dq, int[] frames, bool jacobian, int reference, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, dq, frames, jacobian, reference, model, spec: (
             q.new_empty(q.shape[0], len(frames) if jacobian else 0, _OBJECTS[model].nv, 6),
             q.new_empty(q.shape[0], len(frames), _OBJECTS[model].nv, 6)))
def _frames_jacobian_jvp(q, dq, frames, jacobian, reference, model, spec):
    """(J, dJ) of several frames in `reference` along dq, (batch, frames, nv, 6) each; J empty
    without `jacobian`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.frame_jacobian_jvp_cuda(
            batch, frames, reference=reference, stream=stream)
    else:
        values, tangent = _batch.frame_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), frames, reference=reference)
        values = _from_host(values, q)
        tangent = _from_host(tangent, q)
    shape = (q.shape[0], len(frames), nv, 6)
    values = values.reshape(shape) if jacobian else q.new_empty(q.shape[0], 0, nv, 6)
    return values, tangent.reshape(shape)


@_native("frames_jacobian_vjp(Tensor q, Tensor bar, int[] frames, int reference, int model, "
         "int spec) -> Tensor",
         _model_shaped(4, _rows("nv")))
def _frames_jacobian_vjp(q, bar, frames, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.frame_jacobian_vjp_cuda(
            batch, frames, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.frame_jacobian_vjp(
        batch, _host_array(q), frames,
        _frames_columns_bar(_host_array(bar), len(frames), 6, _OBJECTS[model].nv),
        reference=reference), q)


@_native("body_jacobian(Tensor q, int body, int reference, int model, int spec) -> Tensor",
         _model_shaped(3, _rows("nv", 6)))
def _body_jacobian(q, body, reference, model, spec):
    """A body's Jacobian in `reference` as (batch, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        result = _cuda.body_jacobian_cuda(batch, body, reference=reference, stream=stream)
    else:
        result = _from_host(_batch.body_jacobian(batch, _host_array(q), body, reference), q)
    return result.reshape(q.shape[0], -1, 6)


@_native("body_jacobian_jvp(Tensor q, Tensor dq, int body, int reference, int model, int spec) "
         "-> (Tensor, Tensor)",
         _model_shaped(4, _rows("nv", 6), _rows("nv", 6)))
def _body_jacobian_jvp(q, dq, body, reference, model, spec):
    """(J, dJ) of a body in `reference` along dq, (batch, nv, 6) each."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.body_jacobian_jvp_cuda(
            batch, body, reference=reference, stream=stream)
    else:
        values, tangent = _batch.body_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), body, reference=reference)
        values, tangent = _from_host(values, q), _from_host(tangent, q)
    shape = (q.shape[0], -1, 6)
    return values.reshape(shape), tangent.reshape(shape)


@_native("body_jacobian_vjp(Tensor q, Tensor bar, int body, int reference, int model, int spec) "
         "-> Tensor",
         _model_shaped(4, _rows("nv")))
def _body_jacobian_vjp(q, bar, body, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.body_jacobian_vjp_cuda(
            batch, body, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.body_jacobian_vjp(
        batch, _host_array(q), body, _columns_bar(_host_array(bar), 6), reference=reference), q)


@_native("bodies_jacobian(Tensor q, int[] bodies, int reference, int model, int spec) -> Tensor",
         lambda q, bodies, reference, model, spec: q.new_empty(
             q.shape[0], len(bodies), _OBJECTS[model].nv, 6))
def _bodies_jacobian(q, bodies, reference, model, spec):
    """Several bodies' Jacobians in `reference` as (batch, bodies, nv, 6), the native columns."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        jacobian = _cuda.body_jacobian_cuda(batch, bodies, reference=reference, stream=stream)
    else:
        jacobian = _from_host(_batch.body_jacobian(batch, _host_array(q), bodies, reference), q)
    return jacobian.reshape(q.shape[0], len(bodies), nv, 6)


@_native("bodies_jacobian_jvp(Tensor q, Tensor dq, int[] bodies, bool jacobian, int reference, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, dq, bodies, jacobian, reference, model, spec: (
             q.new_empty(q.shape[0], len(bodies) if jacobian else 0, _OBJECTS[model].nv, 6),
             q.new_empty(q.shape[0], len(bodies), _OBJECTS[model].nv, 6)))
def _bodies_jacobian_jvp(q, dq, bodies, jacobian, reference, model, spec):
    """(J, dJ) of several bodies in `reference` along dq, (batch, bodies, nv, 6) each; J empty
    without `jacobian`."""
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    nv = _OBJECTS[model].nv
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.body_jacobian_jvp_cuda(
            batch, bodies, reference=reference, stream=stream)
    else:
        values, tangent = _batch.body_jacobian_jvp(
            batch, _host_array(q), _host_array(dq), bodies, reference=reference)
        values = _from_host(values, q)
        tangent = _from_host(tangent, q)
    shape = (q.shape[0], len(bodies), nv, 6)
    values = values.reshape(shape) if jacobian else q.new_empty(q.shape[0], 0, nv, 6)
    return values, tangent.reshape(shape)


@_native("bodies_jacobian_vjp(Tensor q, Tensor bar, int[] bodies, int reference, int model, "
         "int spec) -> Tensor",
         _model_shaped(4, _rows("nv")))
def _bodies_jacobian_vjp(q, bar, bodies, reference, model, spec):
    batch = _call_workspace(model, spec, q)
    reference = _OBJECTS[reference]
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.body_jacobian_vjp_cuda(
            batch, bodies, bar.contiguous(), reference=reference, stream=stream)
    return _from_host(_batch.body_jacobian_vjp(
        batch, _host_array(q), bodies,
        _frames_columns_bar(_host_array(bar), len(bodies), 6, _OBJECTS[model].nv),
        reference=reference), q)


@_tracks_parameters
class _FrameKinematicsImpl:
    """The frames' poses, velocities and accelerations, with analytical derivatives. `outputs` picks
    what is returned, in this order: "se3" (value, carrier), "placement" (R, t), "velocity",
    "acceleration"."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, spec, frames, outputs, reference):
        batch = q_value.shape[0]
        _bind(ctx, model, spec)
        ctx.nv = _model_layout(model).nv
        ctx.frames, ctx.outputs, ctx.frame_batch = frames, outputs, batch
        ctx.has_v, ctx.has_a = v is not None, a is not None
        ctx.set_materialize_grads(False)
        pose, velocity, acceleration = _caches._call("frame_kinematics", q_value, v, a, frames,
                                             _handle(reference), *ctx.native)
        velocity = velocity if ctx.has_v else None
        acceleration = acceleration if ctx.has_a else None
        saved = [x for x in (q_value, v, a) if x is not None]
        saved += _frame_kept(ctx, outputs, reference, pose, velocity, acceleration)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)
        return _frame_outputs(_require_torch(), ctx, outputs, batch, len(frames), pose, velocity,
                              acceleration)

    @staticmethod
    def _saved(ctx, saved):
        saved = list(saved)
        q_value = saved.pop(0)
        v = saved.pop(0) if ctx.has_v else None
        a = saved.pop(0) if ctx.has_a else None
        _restore_frame_kept(ctx, saved)
        return q_value, v, a

    @staticmethod
    def backward(ctx, *grads):
        torch = _require_torch()
        q_value, v, a = _FrameKinematicsImpl_saved(ctx, ctx.saved_tensors)
        pose_bar, velocity_bar, acceleration_bar = _frame_cotangents(torch, ctx, ctx.outputs, grads)
        q_bar, v_bar, a_bar = _caches._call("frame_kinematics_vjp", q_value, v, a, pose_bar, velocity_bar,
                                    acceleration_bar, ctx.frames, _handle(ctx.reference),
                                    *ctx.native)
        return (None, q_bar, v_bar if ctx.has_v else None, a_bar if ctx.has_a else None,
                None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        q_value, v, a = _FrameKinematicsImpl_saved(ctx, ctx.saved_tensors)
        dq = q_value.new_zeros(ctx.frame_batch, ctx.nv) if dq is None else dq
        dv = None if v is None else (torch.zeros_like(v) if dv is None else dv)
        da = None if a is None else (torch.zeros_like(a) if da is None else da)
        pose_t, velocity_t, acceleration_t = _caches._call("frame_kinematics_jvp", q_value, dq, v, dv, a,
                                                   da, ctx.frames, *ctx.native)
        return _frame_tangents(torch, ctx, ctx.outputs, pose_t, velocity_t, acceleration_t)


_FrameKinematicsImpl_saved = _FrameKinematicsImpl._saved


def _frame_fused_outputs(torch, outputs, batch, count, pose, velocity, acceleration,
                         pose_tangent, velocity_tangent, acceleration_tangent):
    """Dual outputs of a fused forward-mode frame call, from the native flat arrays."""
    results = []
    if "se3" in outputs or "placement" in outputs:
        entries = pose.reshape(batch, count, 12)
        rotation, translation = entries[..., :9].reshape(batch, count, 3, 3), entries[..., 9:]
        twist = pose_tangent.reshape(batch, count, 6)
    if "se3" in outputs:
        value = torch.cat([_rotation_to_quaternion(torch, rotation), translation], dim=-1)
        results += [value, _forward_ad.make_dual(torch.zeros_like(twist), twist)]
    if "placement" in outputs:
        angular, linear = twist[..., :3], twist[..., 3:]
        x, y, z = angular[..., 0], angular[..., 1], angular[..., 2]
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(
            batch, count, 3, 3)
        results += [_forward_ad.make_dual(rotation.contiguous(), _mat3_mul(rotation, skew)),
                    _forward_ad.make_dual(translation.contiguous(), _rotate(rotation, linear))]
    if "velocity" in outputs:
        results.append(_forward_ad.make_dual(
            velocity.reshape(batch, count, 6), velocity_tangent.reshape(batch, count, 6)))
    if "acceleration" in outputs:
        results.append(_forward_ad.make_dual(
            acceleration.reshape(batch, count, 6), acceleration_tangent.reshape(batch, count, 6)))
    return tuple(results)


def _frame_call(model, q, v, a, frames, outputs, threads, threads_per_block, workspace,
                reference=ReferenceFrame.LOCAL, tangent_group: "int | None" = None):
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    layout = _model_layout(model)
    single = isinstance(frames, (int, np.integer))
    frame_list = [int(frames)] if single else [int(frame) for frame in frames]
    if any(frame < 0 or frame >= layout.num_frames for frame in frame_list):
        raise IndexError(f"frame index out of range for a model with {layout.num_frames} frames")
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    for tensor, name in ((v, "v"), (a, "a")):
        if tensor is not None:
            _check_state(torch, tensor, name, layout.nv, q_value)
    present = [tensor for tensor in (v, a) if tensor is not None]
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, present, "frame_kinematics")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = dv = a_primal = da = None
        index = 0
        if v is not None:
            v_primal = _lead_primal(unpacked[1 + index].primal, tangent_group)
            dv = _group_tangent(torch, unpacked[1 + index])
            index += 1
        if a is not None:
            a_primal = _lead_primal(unpacked[1 + index].primal, tangent_group)
            da = _group_tangent(torch, unpacked[1 + index])
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            res = _frame_call(model, q_lead, v_primal, a_primal, frames, outputs, threads,
                              threads_per_block, workspace, reference, tangent_group=1)
            return tuple(t.repeat_interleave(tangent_group, dim=0) for t in res)
        dq = _group_tangent(torch, unpacked[0])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            values, tangents = _batch.frame_kinematics_jvp(
                batch, _host_array(q_primal), frame_list, _host_array(dq),
                v=None if v_primal is None else _host_array(v_primal),
                dv=None if dv is None else _host_array(dv),
                a=None if a_primal is None else _host_array(a_primal),
                da=None if da is None else _host_array(da),
                reference=reference, primals=True, tangent_group=tangent_group)
            pose = _from_host(values[0], q_primal)
            velocity = None if values[1] is None else _from_host(values[1], q_primal)
            acceleration = None if values[2] is None else _from_host(values[2], q_primal)
            pose_t = _from_host(tangents[0], q_primal)
            velocity_t = None if tangents[1] is None else _from_host(tangents[1], q_primal)
            acceleration_t = None if tangents[2] is None else _from_host(tangents[2], q_primal)
        else:
            stream = _stream(q_primal)
            state = {}
            if v_primal is not None:
                state["v"] = v_primal
            if a_primal is not None:
                state["a"] = a_primal
            _upload_state(batch, stream, q_primal, **state)
            (pose, velocity, acceleration), (pose_t, velocity_t, acceleration_t) = (
                _cuda.frame_kinematics_jvp_group_cuda(
                    batch, frame_list, dq.contiguous(),
                    None if dv is None else dv.contiguous(),
                    None if da is None else da.contiguous(),
                    tangent_group, velocity=v is not None, acceleration=a is not None,
                    primals=True, reference=reference, stream=stream))
        pose = pose.repeat_interleave(tangent_group, dim=0)
        if velocity is not None:
            velocity = velocity.repeat_interleave(tangent_group, dim=0)
        if acceleration is not None:
            acceleration = acceleration.repeat_interleave(tangent_group, dim=0)
        result = _frame_fused_outputs(
            torch, outputs, q_primal.shape[0] * tangent_group, len(frame_list),
            pose, velocity, acceleration, pose_t, velocity_t, acceleration_t)
        if single:
            result = tuple(tensor.squeeze(1) for tensor in result)
        return result
    unpacked = _forward_only(torch, q_carrier, present)
    if unpacked:
        dq, *tangents = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal = dv = a_primal = da = None
        index = 0
        if v is not None:
            v_primal, dv = unpacked[1 + index].primal, tangents[index]
            index += 1
        if a is not None:
            a_primal, da = unpacked[1 + index].primal, tangents[index]
        pose, velocity, acceleration, pose_t, velocity_t, acceleration_t = _caches._call(
            "frame_kinematics_fused_jvp", q_primal, dq, v_primal, dv, a_primal, da,
            frame_list, _handle(reference), _handle(model), _handle(spec))
        result = _frame_fused_outputs(torch, outputs, q_primal.shape[0], len(frame_list),
                                      pose, velocity, acceleration,
                                      pose_t, velocity_t, acceleration_t)
    else:
        result = _get_function(torch, _FrameKinematicsImpl).apply(
            q_value, q_carrier, v, a, model, spec, frame_list, outputs, reference)
    if single:
        result = tuple(tensor.squeeze(1) for tensor in result)
    return result


def frame_pose(model: Any, q: Any, frames: Any, *, threads: int = 0, threads_per_block: int = 0,
               workspace: Any = None, tangent_group: "int | None" = None) -> SE3:
    """World pose of one frame index, `(batch, ...)`, or of a list of them, `(batch, frames, ...)`,
    as a differentiable `SE3`. `q` is as for `aba`. Ask for several frames in one call: they share
    one pass over their ancestors. See `frame_placement` for plain tensors."""
    value, carrier = _frame_call(model, q, None, None, frames, ("se3",), threads, threads_per_block,
                                 workspace, tangent_group=tangent_group)
    return SE3(value, carrier)


def frame_placement(model: Any, q: Any, frames: Any, *, threads: int = 0,
                    threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """World rotation `(batch, [frames,] 3, 3)` and position `(batch, [frames,] 3)` of frames, as
    plain differentiable tensors. `frames` and `q`: see `frame_pose`."""
    return _frame_call(model, q, None, None, frames, ("placement",), threads, threads_per_block,
                       workspace, tangent_group=tangent_group)


def _frame_motion(model, q, v, a, frames, name, reference, threads, threads_per_block, workspace,
                  tangent_group: "int | None" = None):
    return _frame_call(model, q, v, a, frames, (name,), threads, threads_per_block, workspace,
                       reference, tangent_group=tangent_group)[0]


def frame_velocity(model: Any, q: Any, v: Any, frames: Any, *,
                   reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """Spatial velocity of frames, `(batch, [frames,] 6)`, angular first. `reference` is an
    `articulus.ReferenceFrame`: `LOCAL`, the frame's own axes; `LOCAL_WORLD_ALIGNED`, world axes at
    the frame's origin; `WORLD`, world axes at the world's origin."""
    return _frame_motion(model, q, v, None, frames, "velocity", reference, threads,
                         threads_per_block, workspace, tangent_group=tangent_group)


def frame_acceleration(model: Any, q: Any, v: Any, a: Any, frames: Any, *,
                       reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                       threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """Spatial acceleration of frames, `(batch, [frames,] 6)`, angular first and without gravity;
    `reference` as for `frame_velocity`. The linear part is the spatial one: the classical
    acceleration of the frame's origin adds `angular velocity x linear velocity`."""
    return _frame_motion(model, q, v, a, frames, "acceleration", reference, threads,
                         threads_per_block, workspace, tangent_group=tangent_group)


def frame_kinematics(model: Any, q: Any, v: Any, a: Any, frames: Any, *,
                     reference: ReferenceFrame = ReferenceFrame.LOCAL, threads: int = 0,
                     threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """`(SE3 pose, velocity, acceleration)` of frames in one pass over the tree, which costs less
    than asking for them separately; the motions in `reference`, as for `frame_velocity`."""
    value, carrier, velocity, acceleration = _frame_call(
        model, q, v, a, frames, ("se3", "velocity", "acceleration"), threads, threads_per_block,
        workspace, reference, tangent_group=tangent_group)
    return SE3(value, carrier), velocity, acceleration


@_tracks_parameters
class _FrameJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, frame, reference):
        _bind(ctx, model, spec)
        ctx.frame, ctx.reference = frame, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _caches._call("frame_jacobian", q_value, frame, _handle(reference),
                     *ctx.native).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _caches._call("frame_jacobian_vjp", q_value, grad.transpose(1, 2).reshape(grad.shape[0], -1),
                      ctx.frame, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        _, tangent = _caches._call("frame_jacobian_jvp", q_value, dq, ctx.frame, False,
                           _handle(ctx.reference), *ctx.native)
        return tangent.transpose(1, 2)


@_tracks_parameters
class _FramesJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, frames, reference):
        _bind(ctx, model, spec)
        ctx.frames, ctx.reference = frames, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _caches._call("frames_jacobian", q_value, frames, _handle(reference),
                     *ctx.native).transpose(2, 3)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _caches._call("frames_jacobian_vjp", q_value,
                      grad.transpose(2, 3).reshape(grad.shape[0], -1),
                      ctx.frames, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        _, tangent = _caches._call("frames_jacobian_jvp", q_value, dq, ctx.frames, False,
                           _handle(ctx.reference), *ctx.native)
        return tangent.transpose(2, 3)


def frame_jacobian(model: Any, q: Any, frames: Any, *,
                   reference: ReferenceFrame = ReferenceFrame.LOCAL,
                   threads: int = 0, threads_per_block: int = 0, workspace: Any = None,
                   tangent_group: "int | None" = None):
    """Jacobian of one frame index, `(batch, 6, nv)`, or of a list of them, `(batch, frames, 6, nv)`,
    angular first, itself differentiable in `q`, with closed-form JVPs and VJPs and no second-order
    tensor. Ask for several frames in one call: they share one pass over their ancestors.
    `reference` as for `frame_velocity`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    layout = _model_layout(model)
    num_frames, nv = layout.num_frames, layout.nv
    single = isinstance(frames, (int, np.integer))
    if single:
        frame = int(frames)
        if frame < 0 or frame >= num_frames:
            raise IndexError(f"frame index out of range for a model with {num_frames} frames")
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        if tangent_group > 1:
            unpacked, all_none = _tangent_group_unpack(
                torch, tangent_group, q_carrier, (), "frame_jacobian")
            q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
            if all_none:
                q_lead = _step_result(
                    model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
                J = frame_jacobian(model, q_lead, frame, reference=reference, threads=threads,
                                   threads_per_block=threads_per_block, workspace=workspace,
                                   tangent_group=1)
                return J.repeat_interleave(tangent_group, dim=0)
            dq = _group_tangent(torch, unpacked[0])
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            if not q_primal.is_cuda:
                J, dJ = _batch.frame_jacobian_jvp(
                    batch, _host_array(q_primal), _host_array(dq), frame, reference=reference,
                    tangent_group=tangent_group)
                J = _from_host(J, q_primal).transpose(-2, -1)
                dJ = _from_host(dJ, q_primal).transpose(-2, -1)
            else:
                stream = _stream(q_primal)
                _upload_state(batch, stream, q_primal)
                J, dJ = _cuda.frame_jacobian_jvp_group_cuda(
                    batch, frame, dq.contiguous(), tangent_group, reference=reference,
                    stream=stream)
                J = J.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
                dJ = dJ.reshape(dq.shape[0], nv, 6).transpose(1, 2)
            return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
        unpacked = _forward_only(torch, q_carrier, ())
        if unpacked:
            dq, = _tangents(torch, unpacked)
            q_primal = _forward_ad.unpack_dual(q_value).primal
            jacobian, tangent = _caches._call("frame_jacobian_jvp", q_primal, dq, frame, True,
                                      _handle(reference), _handle(model), _handle(spec))
            return _forward_ad.make_dual(jacobian.transpose(1, 2), tangent.transpose(1, 2))
        return _get_function(torch, _FrameJacobianImpl).apply(
            q_value, q_carrier, model, spec, frame, reference)
    frame_list = [int(frame) for frame in frames]
    if any(frame < 0 or frame >= num_frames for frame in frame_list):
        raise IndexError(f"frame index out of range for a model with {num_frames} frames")
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (), "frame_jacobian")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            J = frame_jacobian(model, q_lead, frame_list, reference=reference, threads=threads,
                               threads_per_block=threads_per_block, workspace=workspace,
                               tangent_group=1)
            return J.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            J, dJ = _batch.frame_jacobian_jvp(
                batch, _host_array(q_primal), _host_array(dq), frame_list, reference=reference,
                tangent_group=tangent_group)
            J = _from_host(J, q_primal).transpose(-2, -1)
            dJ = _from_host(dJ, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal)
            J, dJ = _cuda.frames_jacobian_jvp_group_cuda(
                batch, frame_list, dq.contiguous(), tangent_group, reference=reference,
                stream=stream)
            F = len(frame_list)
            J = J.reshape(q_primal.shape[0], F, nv, 6).transpose(2, 3)
            dJ = dJ.reshape(dq.shape[0], F, nv, 6).transpose(2, 3)
        return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        jacobian, tangent = _caches._call("frames_jacobian_jvp", q_primal, dq, frame_list, True,
                                  _handle(reference), _handle(model), _handle(spec))
        return _forward_ad.make_dual(jacobian.transpose(2, 3), tangent.transpose(2, 3))
    return _get_function(torch, _FramesJacobianImpl).apply(
        q_value, q_carrier, model, spec, frame_list, reference)


@_tracks_parameters
class _BodyJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, body, reference):
        _bind(ctx, model, spec)
        ctx.body, ctx.reference = body, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _caches._call("body_jacobian", q_value, body, _handle(reference),
                     *ctx.native).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _caches._call("body_jacobian_vjp", q_value, grad.transpose(1, 2).reshape(grad.shape[0], -1),
                      ctx.body, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        return _caches._call("body_jacobian_jvp", q_value, dq, ctx.body, _handle(ctx.reference),
                     *ctx.native)[1].transpose(1, 2)


@_tracks_parameters
class _BodiesJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec, bodies, reference):
        _bind(ctx, model, spec)
        ctx.bodies, ctx.reference = bodies, reference
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _caches._call("bodies_jacobian", q_value, bodies, _handle(reference),
                     *ctx.native).transpose(2, 3)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _caches._call("bodies_jacobian_vjp", q_value,
                      grad.transpose(2, 3).reshape(grad.shape[0], -1),
                      ctx.bodies, _handle(ctx.reference), *ctx.native)
        return None, q_bar, None, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, *_):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        _, tangent = _caches._call("bodies_jacobian_jvp", q_value, dq, ctx.bodies, False,
                           _handle(ctx.reference), *ctx.native)
        return tangent.transpose(2, 3)


def body_jacobian(model: Any, q: Any, bodies: Any, *,
                  reference: ReferenceFrame = ReferenceFrame.LOCAL,
                  threads: int = 0, threads_per_block: int = 0, workspace: Any = None,
                  tangent_group: "int | None" = None):
    """Jacobian of one body index, `(batch, 6, nv)`, or of a list of them, `(batch, bodies, 6, nv)`,
    angular first, itself differentiable in `q`, with closed-form JVPs and VJPs and no second-order
    tensor. Ask for several bodies in one call: they share one pass over their ancestors.
    `reference` as for `frame_velocity`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    layout = _model_layout(model)
    num_bodies, nv = layout.num_bodies, layout.nv
    single = isinstance(bodies, (int, np.integer))
    if single:
        body = int(bodies)
        if body < 0 or body >= num_bodies:
            raise IndexError(f"body index out of range for a model with {num_bodies} bodies")
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        if tangent_group > 1:
            unpacked, all_none = _tangent_group_unpack(
                torch, tangent_group, q_carrier, (), "body_jacobian")
            q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
            if all_none:
                q_lead = _step_result(
                    model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
                J = body_jacobian(model, q_lead, body, reference=reference, threads=threads,
                                  threads_per_block=threads_per_block, workspace=workspace,
                                  tangent_group=1)
                return J.repeat_interleave(tangent_group, dim=0)
            dq = _group_tangent(torch, unpacked[0])
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            if not q_primal.is_cuda:
                J, dJ = _batch.body_jacobian_jvp(
                    batch, _host_array(q_primal), _host_array(dq), body, reference=reference,
                    tangent_group=tangent_group)
                J = _from_host(J, q_primal).transpose(-2, -1)
                dJ = _from_host(dJ, q_primal).transpose(-2, -1)
            else:
                stream = _stream(q_primal)
                _upload_state(batch, stream, q_primal)
                J, dJ = _cuda.body_jacobian_jvp_group_cuda(
                    batch, body, dq.contiguous(), tangent_group, reference=reference,
                    stream=stream)
                J = J.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
                dJ = dJ.reshape(dq.shape[0], nv, 6).transpose(1, 2)
            return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
        unpacked = _forward_only(torch, q_carrier, ())
        if unpacked:
            dq, = _tangents(torch, unpacked)
            q_primal = _forward_ad.unpack_dual(q_value).primal
            jacobian, tangent = _caches._call("body_jacobian_jvp", q_primal, dq, body, _handle(reference),
                                      _handle(model), _handle(spec))
            return _forward_ad.make_dual(jacobian.transpose(1, 2), tangent.transpose(1, 2))
        return _get_function(torch, _BodyJacobianImpl).apply(
            q_value, q_carrier, model, spec, body, reference)
    body_list = [int(body) for body in bodies]
    if any(body < 0 or body >= num_bodies for body in body_list):
        raise IndexError(f"body index out of range for a model with {num_bodies} bodies")
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (), "body_jacobian")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            J = body_jacobian(model, q_lead, body_list, reference=reference, threads=threads,
                              threads_per_block=threads_per_block, workspace=workspace,
                              tangent_group=1)
            return J.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            J, dJ = _batch.body_jacobian_jvp(
                batch, _host_array(q_primal), _host_array(dq), body_list, reference=reference,
                tangent_group=tangent_group)
            J = _from_host(J, q_primal).transpose(-2, -1)
            dJ = _from_host(dJ, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal)
            J, dJ = _cuda.bodies_jacobian_jvp_group_cuda(
                batch, body_list, dq.contiguous(), tangent_group, reference=reference,
                stream=stream)
            nb = len(body_list)
            J = J.reshape(q_primal.shape[0], nb, nv, 6).transpose(2, 3)
            dJ = dJ.reshape(dq.shape[0], nb, nv, 6).transpose(2, 3)
        return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        jacobian, tangent = _caches._call("bodies_jacobian_jvp", q_primal, dq, body_list, True,
                                  _handle(reference), _handle(model), _handle(spec))
        return _forward_ad.make_dual(jacobian.transpose(2, 3), tangent.transpose(2, 3))
    return _get_function(torch, _BodiesJacobianImpl).apply(
        q_value, q_carrier, model, spec, body_list, reference)


@_tracks_parameters
class _CenterOfMassImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec):
        _bind(ctx, model, spec)
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _caches._call("center_of_mass", q_value, *ctx.native)

    @staticmethod
    def backward(ctx, grad_com):
        q_value, = ctx.saved_tensors
        return None, _caches._call("center_of_mass_vjp", q_value, grad_com, *ctx.native), None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _spec):
        if dq is None:
            return None
        # J_com dq is the center-of-mass velocity at v = dq.
        q_value, = ctx.saved_tensors
        return _caches._call("center_of_mass_jvp", q_value, dq, *ctx.native)[1]


def _center_motion_impl(inputs):
    """(com, velocity[, acceleration]) of q, v[, a]: the velocity and the classical acceleration
    are the linear momentum and its rate over the mass, so their derivatives are the momentum's."""
    names = tuple(key for key, _ in inputs)

    def zeros_like(vector):
        torch = _require_torch()
        return torch.cat([torch.zeros_like(vector), vector], dim=1)

    def primal(run, **values):
        com = run.native("center_of_mass")
        _, inertia, momentum = run.native("centroidal_map_state", values["v"])
        mass = inertia[:, 3, 3:4]
        run.ctx.mass = mass.detach()
        result = [com, momentum[:, 3:] / mass]
        if "a" in names:
            _, rate = run("centroidal_momentum_time_variation", v=values["v"], a=values["a"])
            result.append(rate[:, 3:] / mass)
        return tuple(result)

    def cotangent(run, grads, **values):
        com_bar, velocity_bar = grads[0], grads[1]
        if "a" not in names:
            q_bar, v_bar = run.native("center_of_mass_velocity_vjp", values["v"],
                                      com_bar, velocity_bar)
            return [q_bar, v_bar]
        q_bar, v_bar, a_bar = run.native("center_of_mass_acceleration_vjp", values["v"],
                                         values["a"], com_bar, velocity_bar, grads[2])
        return [q_bar, v_bar, a_bar]

    def tangent(run, dq, tangents, **values):
        ctx = run.ctx
        dcom = run.native("center_of_mass_jvp", dq)[1]
        _, momentum = run("centroidal_momentum_jvp", v=values["v"], dq=dq, dv=tangents["v"])
        result = [dcom, momentum[:, 3:] / ctx.mass]
        if "a" in names:
            _, rate = run("centroidal_momentum_time_variation_jvp", v=values["v"], a=values["a"],
                          dq=dq, dv=tangents["v"], da=tangents["a"])
            result.append(rate[:, 3:] / ctx.mass)
        return tuple(result)

    def fused(run, dq, tangents, **values):
        com, dcom = run.native("center_of_mass_jvp", dq)
        _, inertia, momentum, _, _, dmomentum = run.native(
            "centroidal_map_state_jvp", values["v"], dq, tangents["v"])
        mass = inertia[:, 3, 3:4]
        primals = [com, momentum[:, 3:] / mass]
        diffs = [dcom, dmomentum[:, 3:] / mass]
        if "a" in names:
            rate, drate = run("centroidal_momentum_time_variation_jvp", v=values["v"],
                              a=values["a"], dq=dq, dv=tangents["v"], da=tangents["a"])
            primals.append(rate[:, 3:] / mass)
            diffs.append(drate[:, 3:] / mass)
        return tuple(primals), tuple(diffs)

    return _product_impl("center_of_mass_" + "_".join(names), inputs, primal, cotangent, tangent,
                         fused)


def center_of_mass(model: Any, q: Any, v: Any = None, a: Any = None, *, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """World center of mass, `(batch, 3)`, differentiable in `q` through the analytical
    `J_com(q)^T c`, using each robot's own masses with a `workspace` that has them. With `v`,
    `(com, velocity)`, and with `a` as well `(com, velocity, classical acceleration)`, each
    `(batch, 3)` and one node, differentiable in every input through the centroidal momentum's
    closed forms."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    if a is not None and v is None:
        raise ValueError("center_of_mass needs v when a is given")
    if tangent_group > 1:
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        present = []
        if v is not None:
            _check_state(torch, v, "v", nv, q_value)
            present.append(v)
        if a is not None:
            _check_state(torch, a, "a", nv, q_value)
            present.append(a)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, present, "center_of_mass")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        B = q_primal.shape[0]
        m_h, s_h = _handle(model), _handle(spec)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            v_lead = None if v is None else _lead_primal(unpacked[1].primal, tangent_group)
            a_lead = None if a is None else _lead_primal(unpacked[2].primal, tangent_group)
            out = center_of_mass(model, q_lead, v_lead, a_lead, threads=threads,
                                 threads_per_block=threads_per_block, workspace=workspace,
                                 tangent_group=1)
            if isinstance(out, tuple):
                return tuple(t.repeat_interleave(tangent_group, dim=0) for t in out)
            return out.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        v_primal = None if v is None else _lead_primal(unpacked[1].primal, tangent_group)
        a_primal = None if a is None else _lead_primal(unpacked[2].primal, tangent_group)
        dv = None if v is None else _group_tangent(torch, unpacked[1])
        da = None if a is None else _group_tangent(torch, unpacked[2])
        batch = _call_workspace(m_h, s_h, q_primal)
        if not q_primal.is_cuda:
            out = _batch.center_of_mass_jvp(
                batch, _host_array(q_primal), _host_array(dq),
                v=None if v_primal is None else _host_array(v_primal),
                a=None if a_primal is None else _host_array(a_primal),
                dv=None if dv is None else _host_array(dv),
                da=None if da is None else _host_array(da),
                tangent_group=tangent_group)
            if v is None:
                com, dcom = out
                return _forward_ad.make_dual(
                    _from_host(com, q_primal).repeat_interleave(tangent_group, dim=0),
                    _from_host(dcom, q_primal))
            primals, tangents = out
            return tuple(
                _forward_ad.make_dual(
                    _from_host(p, q_primal).repeat_interleave(tangent_group, dim=0),
                    _from_host(t, q_primal))
                for p, t in zip(primals, tangents))
        stream = _stream(q_primal)
        state = {}
        if v_primal is not None:
            state["v"] = v_primal
        if a_primal is not None:
            state["a"] = a_primal
        _upload_state(batch, stream, q_primal, **state)
        level = 2 if a is not None else (1 if v is not None else 0)
        out = _cuda.center_of_mass_jvp_group_cuda(
            batch, dq.contiguous(),
            None if dv is None else dv.contiguous(),
            None if da is None else da.contiguous(),
            tangent_group, level=level, stream=stream)
        if level == 0:
            com, dcom = out
            return _forward_ad.make_dual(com.repeat_interleave(tangent_group, dim=0), dcom)
        primals, tangents = out
        return tuple(
            _forward_ad.make_dual(p.repeat_interleave(tangent_group, dim=0), t)
            for p, t in zip(primals, tangents))
    if v is not None:
        nv = _model_layout(model).nv
        inputs = [(v, "v", nv)] + ([(a, "a", nv)] if a is not None else [])
        impl = _CenterOfMassAccelerationImpl if a is not None else _CenterOfMassVelocityImpl
        return _apply_product(impl, model, q, inputs, threads, threads_per_block, workspace)
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        com, dcom = _caches._call("center_of_mass_jvp", _forward_ad.unpack_dual(q_value).primal, dq,
                          _handle(model), _handle(spec))
        return _forward_ad.make_dual(com, dcom)
    return _get_function(torch, _CenterOfMassImpl).apply(q_value, q_carrier, model, spec)


@_tracks_parameters
class _CenterOfMassJacobianImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, model, spec):
        _bind(ctx, model, spec)
        ctx.save_for_backward(q_value)
        ctx.save_for_forward(q_value)
        return _caches._call("center_of_mass_jacobian", q_value, *ctx.native).transpose(1, 2)

    @staticmethod
    def backward(ctx, grad):
        q_value, = ctx.saved_tensors
        q_bar = _caches._call("center_of_mass_jacobian_vjp", q_value,
                      grad.transpose(1, 2).reshape(grad.shape[0], -1), *ctx.native)
        return None, q_bar, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, _model, _spec):
        if dq is None:
            return None
        q_value, = ctx.saved_tensors
        return _caches._call("center_of_mass_jacobian_jvp", q_value, dq, *ctx.native)[1].transpose(1, 2)


def center_of_mass_jacobian(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                            workspace: Any = None, tangent_group: "int | None" = None):
    """The world center-of-mass Jacobian, `(batch, 3, nv)`, itself differentiable in `q`, with
    closed-form JVPs and VJPs and no second-order tensor, using each robot's own masses with a
    `workspace` that has them."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (), "center_of_mass_jacobian")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            J = center_of_mass_jacobian(model, q_lead, threads=threads,
                                        threads_per_block=threads_per_block, workspace=workspace,
                                        tangent_group=1)
            return J.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        nv = _model_layout(model).nv
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            J, dJ = _batch.center_of_mass_jacobian_jvp(
                batch, _host_array(q_primal), _host_array(dq), tangent_group=tangent_group)
            J = _from_host(J, q_primal).transpose(-2, -1)
            dJ = _from_host(dJ, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal)
            J, dJ = _cuda.center_of_mass_jacobian_jvp_group_cuda(
                batch, dq.contiguous(), tangent_group, stream=stream)
            J = J.reshape(q_primal.shape[0], nv, 3).transpose(1, 2)
            dJ = dJ.reshape(dq.shape[0], nv, 3).transpose(1, 2)
        return _forward_ad.make_dual(J.repeat_interleave(tangent_group, dim=0), dJ)
    unpacked = _forward_only(torch, q_carrier, ())
    if unpacked:
        dq, = _tangents(torch, unpacked)
        jacobian, tangent = _caches._call("center_of_mass_jacobian_jvp",
                                  _forward_ad.unpack_dual(q_value).primal, dq,
                                  _handle(model), _handle(spec))
        return _forward_ad.make_dual(jacobian.transpose(1, 2), tangent.transpose(1, 2))
    return _get_function(torch, _CenterOfMassJacobianImpl).apply(q_value, q_carrier, model, spec)


@_native("integrate(Tensor q, Tensor v, float dt, int model, int spec) -> Tensor", _shaped(_Q))
def _integrate(q, v, dt, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        return _cuda.integrate_cuda(batch, q.contiguous(), v.contiguous(), dt, stream=_stream(v))
    return _from_host(_batch.integrate(batch, _host_array(q), _host_array(v), dt), v)


@_native("integrate_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, float dt, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_Q, _like(1)))
def _integrate_jvp(q, v, dq, dv, dt, model, spec):
    """(q_next, dq_next), dq_next tangent-shaped (batch, nv)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        return _cuda.integrate_jvp_cuda(batch, q.contiguous(), v.contiguous(), dt,
                                        dq.contiguous(), dv.contiguous(), stream=_stream(v))
    q_next, dq_next = _batch.integrate_jvp(
        batch, _host_array(q), _host_array(v), dt, _host_array(dq), _host_array(dv))
    return _from_host(q_next, v), _from_host(dq_next, v)


@_native("integrate_vjp(Tensor q, Tensor v, Tensor q_next_bar, float dt, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_like(1), _like(1)))
def _integrate_vjp(q, v, q_next_bar, dt, model, spec):
    """(q_bar, v_bar), both (batch, nv)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        return _cuda.integrate_vjp_cuda(batch, q.contiguous(), v.contiguous(), dt,
                                        q_next_bar.contiguous(), stream=_stream(v))
    q_bar, v_bar = _batch.integrate_vjp(batch, _host_array(q), _host_array(v), dt,
                                        _host_array(q_next_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v)


@_native("difference(Tensor q0, Tensor q1, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _difference(q0, q1, model, spec):
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.difference_cuda(batch, q0.contiguous(), q1.contiguous(), stream=_stream(q0))
    return _from_host(_batch.difference(batch, _host_array(q0), _host_array(q1)), q0)


@_native("difference_jvp(Tensor q0, Tensor q1, Tensor dq0, Tensor dq1, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_like(2), _like(2)))
def _difference_jvp(q0, q1, dq0, dq1, model, spec):
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.difference_jvp_cuda(batch, q0.contiguous(), q1.contiguous(),
                                         dq0.contiguous(), dq1.contiguous(),
                                         stream=_stream(q0))
    val, tan = _batch.difference_jvp(
        batch, _host_array(q0), _host_array(q1), _host_array(dq0), _host_array(dq1))
    return _from_host(val, q0), _from_host(tan, q0)


@_native("difference_vjp(Tensor q0, Tensor q1, Tensor v_bar, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_like(2), _like(2)))
def _difference_vjp(q0, q1, v_bar, model, spec):
    """(q0_bar, q1_bar), both (batch, nv)."""
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.difference_vjp_cuda(batch, q0.contiguous(), q1.contiguous(),
                                         v_bar.contiguous(), stream=_stream(q0))
    q0_bar, q1_bar = _batch.difference_vjp(
        batch, _host_array(q0), _host_array(q1), _host_array(v_bar))
    return _from_host(q0_bar, q0), _from_host(q1_bar, q0)


# alpha (and its tangent) is a 0-dim tensor, read on the host by the native: shared by the batch,
# as by the backends, and an input like any other to autograd and torch.compile.
@_native("interpolate(Tensor q0, Tensor q1, Tensor alpha, int model, int spec) -> Tensor",
         _shaped(_Q))
def _interpolate(q0, q1, alpha, model, spec):
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.interpolate_cuda(batch, q0.contiguous(), q1.contiguous(), float(alpha),
                                      stream=_stream(q0))
    return _from_host(_batch.interpolate(
        batch, _host_array(q0), _host_array(q1), float(alpha)), q0)


@_native("interpolate_jvp(Tensor q0, Tensor q1, Tensor alpha, Tensor dq0, Tensor dq1, "
         "Tensor dalpha, int model, int spec) -> (Tensor, Tensor)", _shaped(_Q, _like(3)))
def _interpolate_jvp(q0, q1, alpha, dq0, dq1, dalpha, model, spec):
    """(q, dq), dq tangent-shaped (batch, nv)."""
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        return _cuda.interpolate_jvp_cuda(batch, q0.contiguous(), q1.contiguous(), float(alpha),
                                          dq0.contiguous(), dq1.contiguous(), float(dalpha),
                                          stream=_stream(q0))
    val, tan = _batch.interpolate_jvp(
        batch, _host_array(q0), _host_array(q1), float(alpha), _host_array(dq0),
        _host_array(dq1), float(dalpha))
    return _from_host(val, q0), _from_host(tan, q0)


@_native("interpolate_vjp(Tensor q0, Tensor q1, Tensor alpha, Tensor q_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)",
         lambda q0, q1, alpha, q_bar, model, spec: (
             q_bar.new_empty(q_bar.shape), q_bar.new_empty(q_bar.shape),
             q_bar.new_empty(q_bar.shape[0])))
def _interpolate_vjp(q0, q1, alpha, q_bar, model, spec):
    """(q0_bar, q1_bar, alpha_bar): (batch, nv) twice and each robot's cotangent of alpha,
    (batch,)."""
    batch = _call_workspace(model, spec, q0)
    if q0.is_cuda:
        q0_bar, q1_bar, alpha_bar = _cuda.interpolate_vjp_cuda(
            batch, q0.contiguous(), q1.contiguous(), float(alpha), q_bar.contiguous(),
            stream=_stream(q0))
        return q0_bar, q1_bar, alpha_bar.reshape(-1)
    q0_bar, q1_bar, alpha_bar = _batch.interpolate_vjp(
        batch, _host_array(q0), _host_array(q1), float(alpha), _host_array(q_bar))
    return _from_host(q0_bar, q0), _from_host(q1_bar, q0), _from_host(alpha_bar, q0)


class _IntegrateImpl:
    """integrate: (q, v) -> q_next = q Exp(v dt), dt a constant."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, model, dt, spec):
        _bind(ctx, model, spec)
        ctx.dt = dt
        q_next = _caches._call("integrate", q_value, v, dt, *ctx.native)
        ctx.save_for_backward(q_value, v)
        ctx.save_for_forward(q_value, v)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next)

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier):
        q_value, v = ctx.saved_tensors
        q_bar, v_bar = _caches._call("integrate_vjp", q_value, v, grad_carrier, ctx.dt, *ctx.native)
        return None, q_bar, v_bar, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, *_):
        torch = _require_torch()
        q_value, v = ctx.saved_tensors
        return None, _caches._call("integrate_jvp", q_value, v, _tangent(torch, dq, v),
                           _tangent(torch, dv, v), ctx.dt, *ctx.native)[1]


class _DifferenceImpl:
    """difference: (q0, q1) -> Log(q0^-1 q1), each joint's body tangent."""

    @staticmethod
    def forward(ctx, q0_value, q0_carrier, q1_value, q1_carrier, model, spec):
        _bind(ctx, model, spec)
        ctx.save_for_backward(q0_value, q1_value)
        ctx.save_for_forward(q0_value, q1_value)
        return _caches._call("difference", q0_value, q1_value, *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q0_value, q1_value = ctx.saved_tensors
        q0_bar, q1_bar = _caches._call("difference_vjp", q0_value, q1_value, grad, *ctx.native)
        return None, q0_bar, None, q1_bar, None, None

    @staticmethod
    def jvp(ctx, _q0_value, dq0, _q1_value, dq1, *_):
        torch = _require_torch()
        q0_value, q1_value = ctx.saved_tensors
        like = q0_value.new_empty(q0_value.shape[0], _model_layout(ctx.objects[0]).nv)
        return _caches._call("difference_jvp", q0_value, q1_value, _tangent(torch, dq0, like),
                     _tangent(torch, dq1, like), *ctx.native)[1]


class _InterpolateImpl:
    """interpolate: (q0, q1, alpha) -> q0 Exp(alpha Log(q0^-1 q1)), alpha a 0-dim tensor."""

    @staticmethod
    def forward(ctx, q0_value, q0_carrier, q1_value, q1_carrier, alpha, model, spec):
        _bind(ctx, model, spec)
        q = _caches._call("interpolate", q0_value, q1_value, alpha, *ctx.native)
        ctx.save_for_backward(q0_value, q1_value, alpha)
        ctx.save_for_forward(q0_value, q1_value, alpha)
        ctx.mark_non_differentiable(q)
        return q, _step_carrier(_require_torch(), model, q)

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier):
        q0_value, q1_value, alpha = ctx.saved_tensors
        q0_bar, q1_bar, alpha_bar = _caches._call("interpolate_vjp", q0_value, q1_value, alpha,
                                          grad_carrier, *ctx.native)
        alpha_grad = alpha_bar.sum().to(alpha) if ctx.needs_input_grad[4] else None
        return None, q0_bar, None, q1_bar, alpha_grad, None, None

    @staticmethod
    def jvp(ctx, _q0_value, dq0, _q1_value, dq1, dalpha, *_):
        torch = _require_torch()
        q0_value, q1_value, alpha = ctx.saved_tensors
        like = q0_value.new_empty(q0_value.shape[0], _model_layout(ctx.objects[0]).nv)
        return None, _caches._call("interpolate_jvp", q0_value, q1_value, alpha,
                           _tangent(torch, dq0, like), _tangent(torch, dq1, like),
                           _tangent(torch, dalpha, alpha), *ctx.native)[1]


def _configuration_pair(model, q0, q1, threads, threads_per_block, workspace):
    """(q0_value, q0_carrier, q1_value, q1_carrier, spec) of a call on two configurations."""
    q0_value, q0_carrier, spec = _q_and_spec(model, q0, threads, threads_per_block, workspace)
    q1_value, q1_carrier = _resolve_q(model, q1)
    if q1_value.shape != q0_value.shape:
        raise ValueError(f"q0 and q1 must have the same shape; got {tuple(q0_value.shape)} and "
                         f"{tuple(q1_value.shape)}")
    return q0_value, q0_carrier, q1_value, q1_carrier, spec


def integrate(model: Any, q: Any, v: Any, dt: float = 1.0, *, threads: int = 0,
              threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """q integrated along v for a time dt on the manifold, q_next = q Exp(v dt) (each joint on its
    own group, the floating base on SE(3)), as one autograd node: the configuration update of a
    custom integrator. -> a `Configuration` when `q` is one, else a `(batch, nv)` tensor, as for
    `step`. Differentiable in q and v, forward and reverse mode; `dt` is a constant."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    dt = _step_dt(dt)
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    _check_state(torch, v, "v", _model_layout(model).nv, q_value)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v,), "integrate")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            out = integrate(model, q_lead, v_primal, dt, threads=threads,
                            threads_per_block=threads_per_block, workspace=workspace,
                            tangent_group=1)
            q_out = out.assemble().repeat_interleave(tangent_group, dim=0) if isinstance(
                out, Configuration) else out.repeat_interleave(tangent_group, dim=0)
            return _step_result(model, q, q_out, _step_carrier(torch, model, q_out))
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        if not q_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            q_next, dq_next = _batch.integrate_jvp(
                batch, _host_array(q_primal), _host_array(v_primal), dt, _host_array(dq),
                _host_array(dv), tangent_group=tangent_group)
            q_next = _from_host(q_next, q_primal).repeat_interleave(tangent_group, dim=0)
            dq_next = _from_host(dq_next, q_primal)
        else:
            q_next, dq_next = _caches._call(
                "integrate_jvp", _forward_ad.unpack_dual(q_value).primal, unpacked[1].primal,
                dq, dv, dt, _handle(model), _handle(threads_per_block))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return _step_result(model, q, q_next, carrier)
    unpacked = _forward_only(torch, q_carrier, (v,))
    if unpacked:
        dq, dv = _tangents(torch, unpacked)
        q_next, dq_next = _caches._call("integrate_jvp", _forward_ad.unpack_dual(q_value).primal,
                                unpacked[1].primal, dq, dv, dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return _step_result(model, q, q_next, carrier)
    value, carrier = _get_function(torch, _IntegrateImpl).apply(q_value, q_carrier, v, model, dt,
                                                                spec)
    return _step_result(model, q, value, carrier)


def difference(model: Any, q0: Any, q1: Any, *, threads: int = 0, threads_per_block: int = 0,
               workspace: Any = None, tangent_group: "int | None" = None):
    """The tangent v = Log(q0^-1 q1) with integrate(q0, v, 1) = q1, a `(batch, nv)` tensor in the
    layout of the velocities: the residual of IK and trajectory-optimization costs. Differentiable
    in both configurations, forward and reverse mode (each a `Configuration`, or a plain tensor as
    for `aba`)."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q0_value, q0_carrier, q1_value, q1_carrier, spec = _configuration_pair(
        model, q0, q1, threads, threads_per_block, workspace)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q0_carrier, (q1_carrier,), "difference")
        q0_primal = _lead_primal(_forward_ad.unpack_dual(q0_value).primal, tangent_group)
        q1_primal = _lead_primal(_forward_ad.unpack_dual(q1_value).primal, tangent_group)
        if all_none:
            q0_lead = _step_result(
                model, q0, q0_primal, _lead_primal(unpacked[0].primal, tangent_group))
            q1_lead = _step_result(
                model, q1, q1_primal, _lead_primal(unpacked[1].primal, tangent_group))
            v = difference(model, q0_lead, q1_lead, threads=threads,
                           threads_per_block=threads_per_block, workspace=workspace,
                           tangent_group=1)
            return v.repeat_interleave(tangent_group, dim=0)
        dq0 = _group_tangent(torch, unpacked[0])
        dq1 = _group_tangent(torch, unpacked[1])
        if not q0_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q0_primal)
            val, tan = _batch.difference_jvp(
                batch, _host_array(q0_primal), _host_array(q1_primal), _host_array(dq0),
                _host_array(dq1), tangent_group=tangent_group)
            val = _from_host(val, q0_primal).repeat_interleave(tangent_group, dim=0)
            tan = _from_host(tan, q0_primal)
        else:
            val, tan = _caches._call(
                "difference_jvp", _forward_ad.unpack_dual(q0_value).primal,
                _forward_ad.unpack_dual(q1_value).primal, dq0, dq1,
                _handle(model), _handle(threads_per_block))
        return _forward_ad.make_dual(val, tan)
    unpacked = _forward_only(torch, q0_carrier, (q1_carrier,))
    if unpacked:
        dq0, dq1 = _tangents(torch, unpacked)
        val, tan = _caches._call("difference_jvp", _forward_ad.unpack_dual(q0_value).primal,
                         _forward_ad.unpack_dual(q1_value).primal, dq0, dq1,
                         _handle(model), _handle(spec))
        return _forward_ad.make_dual(val, tan)
    return _get_function(torch, _DifferenceImpl).apply(q0_value, q0_carrier, q1_value,
                                                       q1_carrier, model, spec)


def interpolate(model: Any, q0: Any, q1: Any, alpha: Any, *, threads: int = 0,
                threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """The configuration a fraction alpha of the way from q0 to q1 along the geodesic,
    q0 Exp(alpha Log(q0^-1 q1)) (alpha outside [0, 1] extrapolates), as for `integrate`.
    `alpha` is a float or a 0-dim tensor shared by the batch; differentiable in q0, q1 and a
    tensor alpha (its gradient sums over the batch), forward and reverse mode. A CUDA `alpha`
    is read on the host."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q0_value, q0_carrier, q1_value, q1_carrier, spec = _configuration_pair(
        model, q0, q1, threads, threads_per_block, workspace)
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.tensor(float(alpha), dtype=q0_value.dtype)
    if alpha.numel() != 1:
        raise ValueError(f"alpha must be a number or a 0-dim tensor; got shape "
                         f"{tuple(alpha.shape)}")
    alpha = alpha.reshape(())
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q0_carrier, (q1_carrier, alpha), "interpolate")
        q0_primal = _lead_primal(_forward_ad.unpack_dual(q0_value).primal, tangent_group)
        q1_primal = _lead_primal(_forward_ad.unpack_dual(q1_value).primal, tangent_group)
        alpha_p = unpacked[2].primal
        if all_none:
            q0_lead = _step_result(
                model, q0, q0_primal, _lead_primal(unpacked[0].primal, tangent_group))
            q1_lead = _step_result(
                model, q1, q1_primal, _lead_primal(unpacked[1].primal, tangent_group))
            out = interpolate(model, q0_lead, q1_lead, alpha_p, threads=threads,
                              threads_per_block=threads_per_block, workspace=workspace,
                              tangent_group=1)
            q_out = out.assemble().repeat_interleave(tangent_group, dim=0) if isinstance(
                out, Configuration) else out.repeat_interleave(tangent_group, dim=0)
            return _step_result(model, q0, q_out, _step_carrier(torch, model, q_out))
        dq0 = _group_tangent(torch, unpacked[0])
        dq1 = _group_tangent(torch, unpacked[1])
        dalpha = _group_tangent(torch, unpacked[2])
        if not q0_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q0_primal)
            q_out, dq_out = _batch.interpolate_jvp(
                batch, _host_array(q0_primal), _host_array(q1_primal), float(alpha_p.item()),
                _host_array(dq0), _host_array(dq1), float(dalpha.item()),
                tangent_group=tangent_group)
            q_out = _from_host(q_out, q0_primal).repeat_interleave(tangent_group, dim=0)
            dq_out = _from_host(dq_out, q0_primal)
        else:
            q_out, dq_out = _caches._call(
                "interpolate_jvp", _forward_ad.unpack_dual(q0_value).primal,
                _forward_ad.unpack_dual(q1_value).primal, alpha_p, dq0, dq1, dalpha,
                _handle(model), _handle(threads_per_block))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_out), dq_out)
        return _step_result(model, q0, q_out, carrier)
    unpacked = _forward_only(torch, q0_carrier, (q1_carrier, alpha))
    if unpacked:
        dq0, dq1, dalpha = _tangents(torch, unpacked)
        q_out, dq_out = _caches._call("interpolate_jvp", _forward_ad.unpack_dual(q0_value).primal,
                              _forward_ad.unpack_dual(q1_value).primal, unpacked[2].primal,
                              dq0, dq1, dalpha, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_out), dq_out)
        return _step_result(model, q0, q_out, carrier)
    value, carrier = _get_function(torch, _InterpolateImpl).apply(
        q0_value, q0_carrier, q1_value, q1_carrier, alpha, model, spec)
    return _step_result(model, q0, value, carrier)


# ---- the center of mass ----------------------------------------------------------------------------
@_native("center_of_mass(Tensor q, int model, int spec) -> Tensor", _model_shaped(1, _rows(3)))
def _center_of_mass(q, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.center_of_mass_cuda(batch, stream=stream)
    return _from_host(_batch.center_of_mass(batch, _host_array(q)), q)


@_native("center_of_mass_vjp(Tensor q, Tensor com_bar, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _center_of_mass_vjp(q, com_bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.center_of_mass_vjp_cuda(batch, com_bar.contiguous(), stream=stream)
    return _from_host(_batch.center_of_mass_vjp(batch, _host_array(q),
                                                             _host_array(com_bar)), q)


@_native("center_of_mass_velocity_vjp(Tensor q, Tensor v, Tensor com_bar, Tensor velocity_bar, "
         "int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(4, _rows("nv"), _rows("nv")))
def _center_of_mass_velocity_vjp(q, v, com_bar, velocity_bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v)
        return _cuda.center_of_mass_velocity_vjp_cuda(
            batch, com_bar.contiguous(), velocity_bar.contiguous(), stream=stream)
    q_bar, v_bar = _batch.center_of_mass_vjp(
        batch, _host_array(q), _host_array(v), _host_array(com_bar), _host_array(velocity_bar))
    return _from_host(q_bar, q), _from_host(v_bar, q)


@_native("center_of_mass_acceleration_vjp(Tensor q, Tensor v, Tensor a, Tensor com_bar, "
         "Tensor velocity_bar, Tensor acceleration_bar, int model, int spec) -> "
         "(Tensor, Tensor, Tensor)",
         _model_shaped(6, _rows("nv"), _rows("nv"), _rows("nv")))
def _center_of_mass_acceleration_vjp(q, v, a, com_bar, velocity_bar, acceleration_bar,
                                     model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v, a=a)
        return _cuda.center_of_mass_acceleration_vjp_cuda(
            batch, com_bar.contiguous(), velocity_bar.contiguous(),
            acceleration_bar.contiguous(), stream=stream)
    q_bar, v_bar, a_bar = _batch.center_of_mass_vjp(
        batch, _host_array(q), _host_array(v), _host_array(a),
        _host_array(com_bar), _host_array(velocity_bar), _host_array(acceleration_bar))
    return _from_host(q_bar, q), _from_host(v_bar, q), _from_host(a_bar, q)


@_native("center_of_mass_jvp(Tensor q, Tensor dq, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(2, _rows(3), _rows(3)))
def _center_of_mass_jvp(q, dq, model, spec):
    """(com, J_com dq): the center of mass and its velocity at v = dq."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        return _cuda.center_of_mass_jvp_cuda(batch, stream=stream)
    com, dcom = _batch.center_of_mass_jvp(batch, _host_array(q), _host_array(dq))
    return _from_host(com, q), _from_host(dcom, q)


@_native("center_of_mass_jacobian(Tensor q, int model, int spec) -> Tensor",
         _model_shaped(1, _rows("nv", 3)))
def _center_of_mass_jacobian(q, model, spec):
    """J_com as (batch, nv, 3), the native columns."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        result = _cuda.center_of_mass_jacobian_cuda(batch, stream=stream)
    else:
        result = _from_host(_batch.center_of_mass_jacobian(batch, _host_array(q)), q)
    return result.reshape(q.shape[0], -1, 3)


@_native("center_of_mass_jacobian_jvp(Tensor q, Tensor dq, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(2, _rows("nv", 3), _rows("nv", 3)))
def _center_of_mass_jacobian_jvp(q, dq, model, spec):
    """(J_com, dJ_com) as (batch, nv, 3) each."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, tangents={"dq": dq})
        values, tangent = _cuda.center_of_mass_jacobian_jvp_cuda(batch, stream=stream)
    else:
        values, tangent = _batch.center_of_mass_jacobian_jvp(batch, _host_array(q), _host_array(dq))
        values, tangent = _from_host(values, q), _from_host(tangent, q)
    shape = (q.shape[0], -1, 3)
    return values.reshape(shape), tangent.reshape(shape)


@_native("center_of_mass_jacobian_vjp(Tensor q, Tensor bar, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _center_of_mass_jacobian_vjp(q, bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q)
        return _cuda.center_of_mass_jacobian_vjp_cuda(batch, bar.contiguous(), stream=stream)
    return _from_host(_batch.center_of_mass_jacobian_vjp(
        batch, _host_array(q), _columns_bar(_host_array(bar), 3)), q)


_CenterOfMassVelocityImpl = _center_motion_impl((("v", 0),))


_CenterOfMassAccelerationImpl = _center_motion_impl((("v", 0), ("a", 0)))
