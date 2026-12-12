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
    _FORCES,
    _NV,
    _OBJECTS,
    _as_array,
    _bind,
    _call_workspace,
    _check_state,
    _checked_parameters,
    _constraint_guess,
    _constraint_references,
    _contact_call_batch,
    _contact_forces,
    _contact_layout,
    _detach_contacts,
    _flat_wrench_tangents,
    _force_dimension,
    _forward_ad,
    _forward_only,
    _from_host,
    _get_function,
    _group_tangent,
    _handle,
    _host,
    _host_array,
    _lead_primal,
    _native,
    _native_wrenches,
    _nv_of,
    _optional,
    _optional_group_tangent,
    _optional_host,
    _optional_tangent,
    _recursive,
    _release_contact_state,
    _require_torch,
    _resolve_tangent_group,
    _shaped,
    _step_dt,
    _stream,
    _tangent,
    _tangent_group_unpack,
    _tangents,
    _tracks_parameters,
    _upload_constrained_state,
    _upload_contact_state,
    _upload_state,
    _wrench_cotangent,
)
from ._manifold import (
    Configuration,
    _contact_inputs,
    _external_wrenches,
    _model_layout,
    _q_and_spec,
    _step_carrier,
    _step_result,
)
from ._params import (
    _param_constrained,
    _param_constrained_step,
)

@_native("contact_dynamics(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         "int contacts, bool first, int model, int spec) -> Tensor", _shaped(_NV))
def _contact_dynamics_native(q, v, x, forces, wrenches, contacts, first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            result = (_cuda.aba_cuda if first else _cuda.rnea_cuda)(batch, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result
    native = _batch.aba if first else _batch.rnea
    return _from_host(native(batch, _host_array(q), _host_array(v), _host_array(x),
                             contacts=_OBJECTS[contacts], contact_forces=_optional_host(forces),
                             external_forces=_native_wrenches(wrenches)), v)


@_native("contact_dynamics_vjp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         "Tensor grad, int contacts, bool first, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, x, forces, wrenches, grad, contacts, first, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _contact_dynamics_vjp(q, v, x, forces, wrenches, grad, contacts, first, model, spec):
    """(q_bar, v_bar, x_bar, lambda_bar), lambda_bar (batch, 0) without contacts."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            if first:
                batch.upload_cotangents_cuda(a_bar=grad.contiguous(), stream=stream)
                _, x_bar, q_bar, v_bar = _cuda.aba_vjp_cuda(batch, stream=stream)
            else:
                batch.upload_cotangents_cuda(tau_bar=grad.contiguous(), stream=stream)
                _, q_bar, v_bar, x_bar = _cuda.rnea_vjp_cuda(batch, stream=stream)
            lambda_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, x_bar, _optional(lambda_bar, v)
    arrays = (_host_array(q), _host_array(v), _host_array(x), _host_array(grad))
    options = dict(contacts=_OBJECTS[contacts], contact_forces=_optional_host(forces),
                   external_forces=_native_wrenches(wrenches))
    if first:
        result = _batch.aba_vjp(batch, *arrays, **options)
        x_bar, q_bar, v_bar = result[1:4]
    else:
        result = _batch.rnea_vjp(batch, *arrays, **options)
        q_bar, v_bar, x_bar = result[1:4]
    lambda_bar = _from_host(result[4], v) if with_contacts else None
    return (_from_host(q_bar, v), _from_host(v_bar, v), _from_host(x_bar, v),
            _optional(lambda_bar, v))


@_native("contact_dynamics_jvp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         "Tensor dq, Tensor dv, Tensor dx, Tensor? dforces, Tensor? dwrenches, int contacts, "
         "bool first, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _contact_dynamics_jvp(q, v, x, forces, wrenches, dq, dv, dx, dforces, dwrenches, contacts,
                          first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        y = v.new_empty(v.shape)
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts,
                                  force_tangents=dforces, wrench_tangents=dwrenches, dq=dq, dv=dv,
                                  **{"dtau" if first else "da": dx})
            batch.bind(**{"a" if first else "tau": y})
            dy = (_cuda.aba_jvp_cuda if first else _cuda.rnea_jvp_cuda)(batch, stream=stream)
        finally:
            batch.unbind()
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
        return y, dy
    native = _batch.aba_jvp if first else _batch.rnea_jvp
    y, dy = native(
        batch, *(_host_array(tensor) for tensor in (q, v, x, dq, dv, dx)),
        contacts=_OBJECTS[contacts], contact_forces=_optional_host(forces),
        contact_force_tangents=_optional_host(dforces),
        external_forces=_native_wrenches(wrenches),
        external_force_tangents=_native_wrenches(dwrenches))
    return _from_host(y, v), _from_host(dy, v)


@_native("contact_acceleration(Tensor q, Tensor v, Tensor a, int contacts, int model, int spec) "
         "-> Tensor", _shaped(_FORCES))
def _contact_acceleration(q, v, a, contacts, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_state(batch, stream, q, v=v, a=a)
            result = _cuda.contact_acceleration_cuda(batch, stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return result
    return _from_host(_batch.contact_acceleration(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(a)), v)


@_native("contact_acceleration_vjp(Tensor q, Tensor v, Tensor a, Tensor grad, int contacts, "
         "int model, int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _contact_acceleration_vjp(q, v, a, grad, contacts, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_state(batch, stream, q, v=v, a=a)
            result = _cuda.contact_acceleration_vjp_cuda(batch, grad.contiguous(), stream=stream)[1:]
        finally:
            _detach_contacts(batch, attached)
        return result
    _, q_bar, v_bar, a_bar = _batch.contact_acceleration_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(a),
        _host_array(grad.contiguous()))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(a_bar, v)


@_native("contact_acceleration_jvp(Tensor q, Tensor v, Tensor a, Tensor dq, Tensor dv, Tensor da, "
         "int contacts, int model, int spec) -> (Tensor, Tensor)", _shaped(_FORCES, _FORCES))
def _contact_acceleration_jvp(q, v, a, dq, dv, da, contacts, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_state(batch, stream, q, v=v, a=a, tangents={"dq": dq, "dv": dv, "da": da})
            result = _cuda.contact_acceleration_jvp_cuda(batch, stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return result[0], result[1]
    val, tan = _batch.contact_acceleration_jvp(
        batch, _OBJECTS[contacts], *(_host_array(tensor) for tensor in (q, v, a, dq, dv, da)))
    return _from_host(val, v), _from_host(tan, v)


def _transpose_matvec_batch(q, forces, contacts, model, spec, tangents=None):
    """The CUDA batch of Jc^T lambda with q and the forces uploaded, and the set to detach."""
    batch, attached = _contact_call_batch(model, contacts, spec, forces)
    stream = _stream(forces)
    try:
        _upload_state(batch, stream, q)
        batch.upload_contact_forces_cuda(forces=forces.contiguous(), tangents=tangents,
                                         stream=stream)
    except BaseException:
        if tangents is not None:
            batch.clear_contact_force_tangents()
        _detach_contacts(batch, attached)
        raise
    return batch, attached, stream


@_native("contact_jacobian_transpose_matvec(Tensor q, Tensor forces, int contacts, int model, "
         "int spec) -> Tensor",
         lambda q, forces, contacts, model, spec: q.new_empty(q.shape[0], _nv_of(model)))
def _contact_jacobian_transpose_matvec(q, forces, contacts, model, spec):
    if forces.is_cuda:
        batch, attached, stream = _transpose_matvec_batch(q, forces, contacts, model, spec)
        try:
            result = _cuda.contact_jacobian_transpose_matvec_cuda(batch, stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return result
    batch = _call_workspace(model, spec, forces)
    return _from_host(_batch.contact_jacobian_transpose_matvec(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(forces)), forces)


@_native("contact_jacobian_transpose_matvec_vjp(Tensor q, Tensor forces, Tensor grad, int contacts, "
         "int model, int spec) -> (Tensor, Tensor)",
         lambda q, forces, grad, contacts, model, spec: (
             q.new_empty(q.shape[0], _nv_of(model)), forces.new_empty(forces.shape)))
def _contact_jacobian_transpose_matvec_vjp(q, forces, grad, contacts, model, spec):
    """(q_bar, lambda_bar)."""
    if forces.is_cuda:
        batch, attached, stream = _transpose_matvec_batch(q, forces, contacts, model, spec)
        try:
            _, q_bar, lambda_bar = _cuda.contact_jacobian_transpose_matvec_vjp_cuda(
                batch, grad.contiguous(), stream=stream)
        finally:
            _detach_contacts(batch, attached)
        return q_bar, lambda_bar
    batch = _call_workspace(model, spec, forces)
    _, q_bar, lambda_bar = _batch.contact_jacobian_transpose_matvec_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(grad.contiguous()),
        _host_array(forces))
    return _from_host(q_bar, forces), _from_host(lambda_bar, forces)


@_native("contact_jacobian_transpose_matvec_jvp(Tensor q, Tensor forces, Tensor dq, Tensor dforces, "
         "int contacts, int model, int spec) -> (Tensor, Tensor)",
         lambda q, forces, dq, dforces, contacts, model, spec: (
             q.new_empty(q.shape[0], _nv_of(model)), q.new_empty(q.shape[0], _nv_of(model))))
def _contact_jacobian_transpose_matvec_jvp(q, forces, dq, dforces, contacts, model, spec):
    if forces.is_cuda:
        batch, attached, stream = _transpose_matvec_batch(q, forces, contacts, model, spec,
                                                          tangents=dforces.contiguous())
        try:
            batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
            y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(batch, stream=stream)
        finally:
            batch.clear_contact_force_tangents()
            _detach_contacts(batch, attached)
        return y, dy
    batch = _call_workspace(model, spec, forces)
    y, dy = _batch.contact_jacobian_transpose_matvec_jvp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(dq.contiguous()),
        _host_array(forces), contact_force_tangents=_host_array(dforces.contiguous()))
    return _from_host(y, forces), _from_host(dy, forces)


@_native("constrained_dynamics(Tensor q, Tensor v, Tensor x, Tensor? wrenches, Tensor? references, "
         "Tensor? guess, int contacts, int settings, float restitution, bool first, int model, "
         "int spec) -> (Tensor, Tensor)",
         lambda q, v, x, wrenches, references, guess, contacts, *rest: (
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_dynamics_native(q, v, x, wrenches, references, guess, contacts, settings,
                                 restitution, first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    settings = _OBJECTS[settings]
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            if first:
                result = _cuda.constrained_aba_cuda(batch, settings=settings, references=references,
                                                    lambda_guess=guess, stream=stream)
            else:
                result = _cuda.impulse_dynamics_cuda(batch, restitution=restitution,
                                                     settings=settings, impulse_guess=guess,
                                                     stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result[0], result[1]
    arrays = (_host_array(q), _host_array(v))
    if first:
        y, lam, _ = _batch.constrained_aba(
            batch, _OBJECTS[contacts], *arrays, _host_array(x), settings=settings,
            references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches))
    else:
        y, lam, _ = _batch.impulse_dynamics(
            batch, _OBJECTS[contacts], *arrays, restitution=restitution, settings=settings,
            impulse_guess=_as_array(guess))
    return _from_host(y, v), _from_host(lam, v)


@_native("constrained_dynamics_vjp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? forces, Tensor y_bar, Tensor? lambda_bar, int contacts, "
         "int settings, float restitution, bool first, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)",
         lambda q, v, x, wrenches, references, forces, y_bar, lambda_bar, contacts, settings,
         restitution, first, model, spec: (
             v.new_empty(v.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], v.shape[1] if first else 0)))
def _constrained_dynamics_vjp(q, v, x, wrenches, references, forces, y_bar, lambda_bar, contacts,
                              settings, restitution, first, model, spec):
    """(q_bar, v_bar, x_bar), x_bar (batch, 0) for the impulses."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    settings = _OBJECTS[settings]
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            lambda_bar = None if lambda_bar is None else lambda_bar.contiguous()
            if first:
                _, _, q_bar, v_bar, x_bar = _cuda.constrained_aba_vjp_cuda(
                    batch, y_bar.contiguous(), lambda_bar=lambda_bar, settings=settings,
                    references=references, lambda_guess=forces, stream=stream)
            else:
                _, _, q_bar, v_bar = _cuda.impulse_dynamics_vjp_cuda(
                    batch, y_bar.contiguous(), impulse_bar=lambda_bar, restitution=restitution,
                    settings=settings, impulse_guess=forces, stream=stream)
                x_bar = None
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, _optional(x_bar, v)
    arrays = (_host_array(q), _host_array(v))
    if first:
        _, _, q_bar, v_bar, x_bar, _ = _batch.constrained_aba_vjp(
            batch, _OBJECTS[contacts], *arrays, _host_array(x), _host_array(y_bar.contiguous()),
            lambda_bar=_optional_host(lambda_bar), settings=settings,
            references=_as_array(references), lambda_guess=_as_array(forces),
            external_forces=_native_wrenches(wrenches))
        x_bar = _from_host(x_bar, v)
    else:
        _, _, q_bar, v_bar, _ = _batch.impulse_dynamics_vjp(
            batch, _OBJECTS[contacts], *arrays, _host_array(y_bar.contiguous()),
            impulse_bar=_optional_host(lambda_bar), restitution=restitution, settings=settings,
            impulse_guess=_as_array(forces))
        x_bar = None
    return _from_host(q_bar, v), _from_host(v_bar, v), _optional(x_bar, v)


def _constrained_dynamics_keep_shape(q, v, x, wrenches, references, guess, contacts, settings,
                                     model, spec):
    """`constrained_dynamics_keep`'s outputs. The kept array holds the factors (recursive: ABA
    factors and each group's mu; direct: compact tree-sparse M factor, Jc, frames, Delassus
    factor and G_kept tail, a whole number of groups of the SIMD width), the batch's a, and the
    parameter version (8 bytes)."""
    model_object, spec_object = _OBJECTS[model], _OBJECTS[spec]
    target = spec_object if not isinstance(spec_object, int) else model_object
    if _recursive(_OBJECTS[settings]):
        per_group, width = _batch._aba_factors_layout(target)
        group_entries = per_group + width
    else:
        group_entries, width = _batch._direct_factors_layout(target, _OBJECTS[contacts])
    batch, nv = v.shape
    entries = (group_entries * ((batch + width - 1) // width) + batch * nv
               + 8 // v.element_size())
    return (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
            v.new_empty((entries,)))


@_native("constrained_dynamics_keep(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _constrained_dynamics_keep_shape)
def _constrained_dynamics_keep(q, v, x, wrenches, references, guess, contacts, settings, model,
                               spec):
    """`constrained_aba` on the CPU with the recursive solver, also returning what
    `constrained_dynamics_vjp_kept` needs: its factors of M + k J^T J and their mu, a, and the
    parameter version (as `_aba_keep`)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    y, lam, kept, _ = _batch._constrained_aba_keep_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
        settings=_OBJECTS[settings], references=_as_array(references),
        lambda_guess=_as_array(guess), external_forces=_native_wrenches(wrenches))
    return _from_host(y, v), _from_host(lam, v), _require_torch().from_numpy(kept)


@_native("constrained_dynamics_vjp_kept(Tensor q, Tensor v, Tensor? wrenches, Tensor? references, "
         "Tensor kept, Tensor forces, Tensor y_bar, Tensor? lambda_bar, int contacts, "
         "int settings, int model, int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _constrained_dynamics_vjp_kept(q, v, wrenches, references, kept, forces, y_bar, lambda_bar,
                                   contacts, settings, model, spec):
    """`constrained_dynamics_vjp` for constrained_aba on the CPU from what
    `constrained_dynamics_keep` returned for the same inputs (no second solve of the dynamics)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    q_bar, v_bar, x_bar = _batch._constrained_aba_vjp_from_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host(kept),
        _host_array(forces), _host_array(y_bar.contiguous()),
        lambda_bar=_optional_host(lambda_bar), settings=_OBJECTS[settings],
        references=_as_array(references), external_forces=_native_wrenches(wrenches))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(x_bar, v)


def _constrained_kept_entries_cuda(model, contacts, settings, robots):
    if _recursive(_OBJECTS[settings]):
        return _cuda._aba_kept_entries_cuda(_OBJECTS[model], robots) + robots
    return _cuda._direct_kept_entries_cuda(_OBJECTS[model], _OBJECTS[contacts], robots)


def _constrained_dynamics_keep_cuda_shape(q, v, x, wrenches, references, guess, contacts,
                                          settings, model, spec):
    """`constrained_dynamics_keep_cuda`'s outputs; the kept array grows linearly with the batch,
    which may be symbolic here."""
    torch = _require_torch()
    per_robot = _constrained_kept_entries_cuda(model, contacts, settings, 1)
    return (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
            v.new_empty((per_robot * v.shape[0],)), torch.empty((), dtype=torch.int64))


@_native("constrained_dynamics_keep_cuda(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)", _constrained_dynamics_keep_cuda_shape)
def _constrained_dynamics_keep_cuda(q, v, x, wrenches, references, guess, contacts, settings,
                                    model, spec):
    """`constrained_aba` on CUDA (recursive or direct), also returning its kept factors and a on
    the device, and the workspace's parameter version on the host (as `_aba_keep_cuda`)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        entries = _constrained_kept_entries_cuda(model, contacts, settings, v.shape[0])
        kept = v.new_empty((entries,))
        _upload_constrained_state(batch, stream, q, v, x, wrenches, True)
        y, lam = _cuda._constrained_aba_keep_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), settings=_OBJECTS[settings], references=references,
            lambda_guess=guess, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return y, lam, kept, _require_torch().tensor(batch.parameter_version)


@_native("constrained_dynamics_vjp_kept_cuda(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor kept, Tensor version, Tensor forces, Tensor y_bar, "
         "Tensor? lambda_bar, int contacts, int settings, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _constrained_dynamics_vjp_kept_cuda(q, v, x, wrenches, references, kept, version, forces,
                                        y_bar, lambda_bar, contacts, settings, model, spec):
    """`constrained_dynamics_vjp` for constrained_aba on CUDA from what
    `constrained_dynamics_keep_cuda` returned for the same inputs."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_constrained_state(batch, stream, q, v, x, wrenches, True)
        q_bar, v_bar, x_bar = _cuda._constrained_aba_vjp_from_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), forces.contiguous(), y_bar.contiguous(),
            lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
            settings=_OBJECTS[settings], references=references, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_bar, v_bar, x_bar


def _impulse_dynamics_keep_shape(q, v, guess, contacts, settings, restitution, model, spec):
    """`impulse_dynamics_keep`'s outputs (the kept array as `constrained_dynamics_keep`'s, the
    velocity jump in a's place)."""
    _, _, kept = _constrained_dynamics_keep_shape(q, v, v, None, None, guess, contacts, settings,
                                                  model, spec)
    return v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)), kept


@_native("impulse_dynamics_keep(Tensor q, Tensor v, Tensor? guess, int contacts, int settings, "
         "float restitution, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _impulse_dynamics_keep_shape)
def _impulse_dynamics_keep(q, v, guess, contacts, settings, restitution, model, spec):
    """`impulse_dynamics` on the CPU with the recursive solver, also returning what
    `impulse_dynamics_vjp_kept` needs (as `constrained_dynamics_keep`)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    v_plus, impulse, kept, _ = _batch._impulse_dynamics_keep_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), restitution=restitution,
        settings=_OBJECTS[settings], impulse_guess=_as_array(guess))
    return _from_host(v_plus, v), _from_host(impulse, v), _require_torch().from_numpy(kept)


@_native("impulse_dynamics_vjp_kept(Tensor q, Tensor v, Tensor kept, Tensor forces, "
         "Tensor y_bar, Tensor? lambda_bar, int contacts, int settings, float restitution, "
         "int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _impulse_dynamics_vjp_kept(q, v, kept, forces, y_bar, lambda_bar, contacts, settings,
                               restitution, model, spec):
    """`impulse_dynamics_vjp` on the CPU from what `impulse_dynamics_keep` returned."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    q_bar, v_bar = _batch._impulse_dynamics_vjp_from_factors(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host(kept),
        _host_array(forces), _host_array(y_bar.contiguous()),
        impulse_bar=_optional_host(lambda_bar), restitution=restitution,
        settings=_OBJECTS[settings])
    return _from_host(q_bar, v), _from_host(v_bar, v)


def _impulse_dynamics_keep_cuda_shape(q, v, guess, contacts, settings, restitution, model, spec):
    _, _, kept, version = _constrained_dynamics_keep_cuda_shape(
        q, v, v, None, None, guess, contacts, settings, model, spec)
    return (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)), kept,
            version)


@_native("impulse_dynamics_keep_cuda(Tensor q, Tensor v, Tensor? guess, int contacts, "
         "int settings, float restitution, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         _impulse_dynamics_keep_cuda_shape)
def _impulse_dynamics_keep_cuda(q, v, guess, contacts, settings, restitution, model, spec):
    """`impulse_dynamics` on CUDA with the recursive solver, also returning its kept factors,
    mu and velocity jump on the device, and the parameter version on the host."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        kept = v.new_empty((_constrained_kept_entries_cuda(model, contacts, settings, v.shape[0]),))
        _upload_constrained_state(batch, stream, q, v, None, None, False)
        v_plus, impulse = _cuda._impulse_dynamics_keep_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), restitution=restitution,
            settings=_OBJECTS[settings], impulse_guess=guess, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, None)
    return v_plus, impulse, kept, _require_torch().tensor(batch.parameter_version)


@_native("impulse_dynamics_vjp_kept_cuda(Tensor q, Tensor v, Tensor kept, Tensor version, "
         "Tensor forces, Tensor y_bar, Tensor? lambda_bar, int contacts, int settings, "
         "float restitution, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _impulse_dynamics_vjp_kept_cuda(q, v, kept, version, forces, y_bar, lambda_bar, contacts,
                                    settings, restitution, model, spec):
    """`impulse_dynamics_vjp` on CUDA from what `impulse_dynamics_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_constrained_state(batch, stream, q, v, None, None, False)
        q_bar, v_bar = _cuda._impulse_dynamics_vjp_from_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), forces.contiguous(), y_bar.contiguous(),
            impulse_bar=None if lambda_bar is None else lambda_bar.contiguous(),
            restitution=restitution, settings=_OBJECTS[settings], stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, None)
    return q_bar, v_bar


@_native("constrained_dynamics_jvp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         "Tensor? references, Tensor? forces, Tensor dq, Tensor dv, Tensor dx, Tensor? dwrenches, "
         "int contacts, int settings, float restitution, bool first, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, x, wrenches, references, forces, dq, dv, dx, dwrenches, contacts, *rest: (
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_dynamics_jvp(q, v, x, wrenches, references, forces, dq, dv, dx, dwrenches,
                              contacts, settings, restitution, first, model, spec):
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    settings = _OBJECTS[settings]
    if v.is_cuda:
        stream = _stream(v)
        try:
            tangents = {"dq": dq, "dv": dv, **({"dtau": dx} if first else {})}
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first,
                                      wrench_tangents=dwrenches, **tangents)
            if first:
                result = _cuda.constrained_aba_jvp_cuda(batch, settings=settings,
                                                        references=references, lambda_guess=forces,
                                                        stream=stream)
            else:
                result = _cuda.impulse_dynamics_jvp_cuda(batch, restitution=restitution,
                                                         settings=settings, impulse_guess=forces,
                                                         stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result[0], result[1], result[2], result[3]
    arrays = (_host_array(q), _host_array(v))
    tangents = (_host_array(dq), _host_array(dv))
    if first:
        y, lam, dy, dlam, _ = _batch.constrained_aba_jvp(
            batch, _OBJECTS[contacts], *arrays, _host_array(x), *tangents, _host_array(dx),
            settings=settings, references=_as_array(references), lambda_guess=_as_array(forces),
            external_forces=_native_wrenches(wrenches),
            external_force_tangents=_native_wrenches(dwrenches))
    else:
        y, lam, dy, dlam, _ = _batch.impulse_dynamics_jvp(
            batch, _OBJECTS[contacts], *arrays, *tangents, restitution=restitution,
            settings=settings, impulse_guess=_as_array(forces))
    return _from_host(y, v), _from_host(lam, v), _from_host(dy, v), _from_host(dlam, v)


def _applied_torque(q, tau, forces, applied, model, spec, dq=None, dforces=None):
    """On CUDA, tau + J_a^T f_a from the applied set's batch, and with dq its tangent
    J_a^T df_a + d(J_a^T)[dq] f_a (or tau, and None, without applied forces)."""
    if _OBJECTS[applied] is None:
        return tau if dq is None else (tau, None)
    if dq is None:
        return tau + _contact_jacobian_transpose_matvec(q, forces, applied, model, spec)
    batch, attached, stream = _transpose_matvec_batch(q, forces, applied, model, spec,
                                                      tangents=dforces.contiguous())
    try:
        batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
        y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(batch, stream=stream)
    finally:
        batch.clear_contact_force_tangents()
        _detach_contacts(batch, attached)
    return tau + y, dy


@_native("constrained_step(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int applied, float dt, "
         "int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, guess, contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_step_native(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                             applied, dt, model, spec):
    """(q_next, v_next, lambda); forces are the applied set's (None without it)."""
    settings = _OBJECTS[settings]
    if v.is_cuda:
        effective = _applied_torque(q, tau, forces, applied, model, spec)
        batch, attached = _contact_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            q_next, v_next, lam = _cuda.constrained_step_cuda(
                batch, dt, settings=settings, references=references, lambda_guess=guess,
                stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_next, v_next, lam
    batch = _call_workspace(model, spec, v)
    q_next, v_next, lam, _ = _batch.constrained_step(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        settings=settings, references=_as_array(references), lambda_guess=_as_array(guess),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces))
    return _from_host(q_next, v), _from_host(v_next, v), _from_host(lam, v)


@_native("constrained_step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? lam, Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, "
         "Tensor? lambda_bar, int contacts, int settings, int applied, float dt, int model, "
         "int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, lam, v_next, q_next_bar, v_next_bar,
         lambda_bar, contacts, settings, applied, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied))))
def _constrained_step_vjp(q, v, tau, forces, wrenches, references, lam, v_next, q_next_bar,
                          v_next_bar, lambda_bar, contacts, settings, applied, dt, model, spec):
    """(q_bar, v_bar, tau_bar, forces_bar), forces_bar (batch, 0) without applied forces."""
    settings = _OBJECTS[settings]
    with_applied = _OBJECTS[applied] is not None
    if v.is_cuda:
        effective = _applied_torque(q, tau, forces, applied, model, spec)
        batch, attached = _contact_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            _, q_bar, v_bar, tau_bar = _cuda.constrained_step_vjp_cuda(
                batch, dt, v_next,
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
                lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
                settings=settings, references=references, lambda_guess=lam, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        forces_bar = None
        if with_applied:
            # tau_bar is also the cotangent of J_a^T f_a: its q_bar and f_bar.
            applied_q_bar, forces_bar = _contact_jacobian_transpose_matvec_vjp(
                q, forces, tau_bar, applied, model, spec)
            q_bar = q_bar + applied_q_bar
        return q_bar, v_bar, tau_bar, _optional(forces_bar, v)
    batch = _call_workspace(model, spec, v)
    result = _batch.constrained_step_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        _host_array(v_next), q_next_bar=_optional_host(q_next_bar),
        v_next_bar=_optional_host(v_next_bar), lambda_bar=_optional_host(lambda_bar),
        settings=settings, references=_as_array(references), lambda_guess=_as_array(lam),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces))
    forces_bar = _from_host(result[4], v) if with_applied else None
    return (*(_from_host(array, v) for array in result[1:4]), _optional(forces_bar, v))


def _constrained_step_keep_shape(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                                 applied, dt, model, spec):
    """`constrained_step_keep`'s outputs (the kept array as `constrained_dynamics_keep`'s)."""
    _, _, kept = _constrained_dynamics_keep_shape(q, v, tau, wrenches, references, guess, contacts,
                                                  settings, model, spec)
    return (q.new_empty(q.shape), v.new_empty(v.shape),
            v.new_empty(v.shape[0], _force_dimension(contacts)), kept)


@_native("constrained_step_keep(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? guess, int contacts, int settings, int applied, float dt, "
         "int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)", _constrained_step_keep_shape)
def _constrained_step_keep(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                           applied, dt, model, spec):
    """`constrained_step` on the CPU with the recursive solver, also returning what
    `constrained_step_vjp_kept` needs (as `constrained_dynamics_keep`)."""
    q_next, v_next, lam, kept, _ = _batch._constrained_step_keep_factors(
        _call_workspace(model, spec, v), _OBJECTS[contacts], _host_array(q), _host_array(v),
        _host_array(tau), dt, settings=_OBJECTS[settings], references=_as_array(references),
        lambda_guess=_as_array(guess), external_forces=_native_wrenches(wrenches),
        applied=_OBJECTS[applied], applied_forces=_as_array(forces))
    return (_from_host(q_next, v), _from_host(v_next, v), _from_host(lam, v),
            _require_torch().from_numpy(kept))


@_native("constrained_step_vjp_kept(Tensor q, Tensor v, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor kept, Tensor lam, Tensor v_next, Tensor? q_next_bar, "
         "Tensor? v_next_bar, Tensor? lambda_bar, int contacts, int settings, int applied, "
         "float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, forces, wrenches, references, kept, lam, v_next, q_next_bar, v_next_bar,
         lambda_bar, contacts, settings, applied, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied))))
def _constrained_step_vjp_kept(q, v, forces, wrenches, references, kept, lam, v_next, q_next_bar,
                               v_next_bar, lambda_bar, contacts, settings, applied, dt, model,
                               spec):
    """`constrained_step_vjp` on the CPU from what `constrained_step_keep` returned for the same
    inputs (no second solve of the dynamics)."""
    with_applied = _OBJECTS[applied] is not None
    result = _batch._constrained_step_vjp_from_factors(
        _call_workspace(model, spec, v), _OBJECTS[contacts], _host_array(q), _host_array(v),
        _host(kept), _host_array(lam), dt, _host_array(v_next),
        q_next_bar=_optional_host(q_next_bar), v_next_bar=_optional_host(v_next_bar),
        lambda_bar=_optional_host(lambda_bar), settings=_OBJECTS[settings],
        references=_as_array(references), external_forces=_native_wrenches(wrenches),
        applied=_OBJECTS[applied], applied_forces=_as_array(forces))
    forces_bar = _from_host(result[3], v) if with_applied else None
    return (*(_from_host(array, v) for array in result[:3]), _optional(forces_bar, v))


def _constrained_step_keep_cuda_shape(q, v, tau, forces, wrenches, references, guess, contacts,
                                      settings, applied, dt, model, spec):
    _, _, kept, version = _constrained_dynamics_keep_cuda_shape(
        q, v, tau, wrenches, references, guess, contacts, settings, model, spec)
    return (q.new_empty(q.shape), v.new_empty(v.shape),
            v.new_empty(v.shape[0], _force_dimension(contacts)), kept, version)


@_native("constrained_step_keep_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         "Tensor? wrenches, Tensor? references, Tensor? guess, int contacts, int settings, "
         "int applied, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
         _constrained_step_keep_cuda_shape)
def _constrained_step_keep_cuda(q, v, tau, forces, wrenches, references, guess, contacts, settings,
                                applied, dt, model, spec):
    """`constrained_step` on CUDA with the recursive solver, also returning its dynamics' kept
    factors, mu and a on the device, and the parameter version on the host."""
    effective = _applied_torque(q, tau, forces, applied, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        kept = v.new_empty((_constrained_kept_entries_cuda(model, contacts, settings, v.shape[0]),))
        _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
        q_next, v_next, lam = _cuda._constrained_step_keep_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), dt, settings=_OBJECTS[settings],
            references=references, lambda_guess=guess, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_next, v_next, lam, kept, _require_torch().tensor(batch.parameter_version)


@_native("constrained_step_vjp_kept_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         "Tensor? wrenches, Tensor? references, Tensor kept, Tensor version, Tensor lam, "
         "Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, Tensor? lambda_bar, int contacts, "
         "int settings, int applied, float dt, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, kept, version, lam, v_next, q_next_bar,
         v_next_bar, lambda_bar, contacts, settings, applied, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied))))
def _constrained_step_vjp_kept_cuda(q, v, tau, forces, wrenches, references, kept, version, lam,
                                    v_next, q_next_bar, v_next_bar, lambda_bar, contacts,
                                    settings, applied, dt, model, spec):
    """`constrained_step_vjp` on CUDA from what `constrained_step_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(v_next, version, model, spec)
    effective = _applied_torque(q, tau, forces, applied, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
        q_bar, v_bar, tau_bar = _cuda._constrained_step_vjp_from_factors_cuda(
            batch, kept.data_ptr(), kept.numel(), dt, v_next, lam.contiguous(),
            q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
            v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
            lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
            settings=_OBJECTS[settings], references=references, stream=stream)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    forces_bar = None
    if _OBJECTS[applied] is not None:
        # tau_bar is also the cotangent of J_a^T f_a: its q_bar and f_bar.
        applied_q_bar, forces_bar = _contact_jacobian_transpose_matvec_vjp(
            q, forces, tau_bar, applied, model, spec)
        q_bar = q_bar + applied_q_bar
    return q_bar, v_bar, tau_bar, _optional(forces_bar, v)


@_native("constrained_step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor? references, Tensor? lam, Tensor dq, Tensor dv, Tensor dtau, Tensor? dforces, "
         "Tensor? dwrenches, int contacts, int settings, int applied, float dt, int model, "
         "int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, lam, dq, dv, dtau, dforces, dwrenches,
         contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _constrained_step_jvp(q, v, tau, forces, wrenches, references, lam, dq, dv, dtau, dforces,
                          dwrenches, contacts, settings, applied, dt, model, spec):
    """(q_next, v_next, lam, dq_next, dv_next, dlambda)."""
    settings = _OBJECTS[settings]
    if v.is_cuda:
        effective, dy = _applied_torque(q, tau, forces, applied, model, spec, dq=dq,
                                        dforces=dforces)
        if dy is not None:
            dtau = dtau + dy
        batch, attached = _contact_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True,
                                      wrench_tangents=dwrenches, dq=dq, dv=dv, dtau=dtau)
            result = _cuda.constrained_step_jvp_cuda(batch, dt, settings=settings,
                                                     references=references, lambda_guess=lam,
                                                     stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return result[0], result[1], result[2], result[3], result[4], result[5]
    batch = _call_workspace(model, spec, v)
    result = _batch.constrained_step_jvp(
        batch, _OBJECTS[contacts], *(_host_array(tensor) for tensor in (q, v, tau, dq, dv, dtau)),
        dt, settings=settings, references=_as_array(references), lambda_guess=_as_array(lam),
        external_forces=_native_wrenches(wrenches),
        external_force_tangents=_native_wrenches(dwrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces), applied_force_tangents=_optional_host(dforces))
    return tuple(_from_host(array, v) for array in result[:6])


def _constrained_aba_group(torch, model, contacts, q, v, tau, settings, references, lambda_guess,
                           external_forces, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for constrained_aba (CPU SIMD & CUDA)."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    wrenches = _external_wrenches(torch, model, external_forces, v)
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, wrenches), "constrained_aba")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    w_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    ref_primal = _lead_primal(references, count)
    guess_primal = _lead_primal(guess, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        a, lam = constrained_aba(model, contacts, q_lead, v_primal, tau_primal, settings=settings,
                                 references=ref_primal, lambda_guess=guess_primal,
                                 external_forces=w_primal, threads=threads,
                                 threads_per_block=threads_per_block, workspace=workspace,
                                 tangent_group=1)
        return a.repeat_interleave(count, dim=0), lam.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    dw = _optional_group_tangent(unpacked[3])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        da = torch.empty_like(dq)
        dlam = dq.new_empty(dq.shape[0], _force_dimension(c_handle))
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, tau_primal, w_primal, True)
            a, lam = _cuda.constrained_aba_jvp_group_cuda(
                batch, count, dq, dv, dtau, da, dlam, settings=settings, references=ref_primal,
                lambda_guess=guess_primal, external_force_tangents=_flat_wrench_tangents(dw),
                stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
    else:
        a_h, lam_h, da_h, dlam_h, _ = _batch.constrained_aba_jvp(
            batch, contacts, *(_host_array(t) for t in (q_primal, v_primal, tau_primal, dq, dv,
                                                        dtau)),
            settings=settings, references=_optional_host(ref_primal),
            lambda_guess=_optional_host(guess_primal),
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), tangent_group=count)
        a, lam = _from_host(a_h, v_primal), _from_host(lam_h, v_primal)
        da, dlam = _from_host(da_h, v_primal), _from_host(dlam_h, v_primal)
    return (_forward_ad.make_dual(a.repeat_interleave(count, dim=0), da),
            _forward_ad.make_dual(lam.repeat_interleave(count, dim=0), dlam))


def _impulse_dynamics_group(torch, model, contacts, q, v, restitution, settings, impulse_guess,
                            threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for impulse_dynamics (CPU SIMD & CUDA)."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, v, contacts, threads,
                                               threads_per_block, workspace)
    guess = _constraint_guess(torch, contacts, impulse_guess, v, "impulse_guess")
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v,), "impulse_dynamics")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    guess_primal = _lead_primal(guess, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        vp, imp = impulse_dynamics(model, contacts, q_lead, v_primal, restitution=restitution,
                                   settings=settings, impulse_guess=guess_primal, threads=threads,
                                   threads_per_block=threads_per_block, workspace=workspace,
                                   tangent_group=1)
        return vp.repeat_interleave(count, dim=0), imp.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dv_plus = torch.empty_like(dq)
        dimp = dq.new_empty(dq.shape[0], _force_dimension(c_handle))
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, v_primal, None, False)
            v_plus, imp = _cuda.impulse_dynamics_jvp_group_cuda(
                batch, restitution, count, dq, dv, dv_plus, dimp, settings=settings,
                impulse_guess=guess_primal, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, None)
    else:
        vp_h, imp_h, dvp_h, dimp_h, _ = _batch.impulse_dynamics_jvp(
            batch, contacts, *(_host_array(t) for t in (q_primal, v_primal, dq, dv)),
            restitution=restitution, settings=settings,
            impulse_guess=_optional_host(guess_primal), tangent_group=count)
        v_plus, imp = _from_host(vp_h, v_primal), _from_host(imp_h, v_primal)
        dv_plus, dimp = _from_host(dvp_h, v_primal), _from_host(dimp_h, v_primal)
    return (_forward_ad.make_dual(v_plus.repeat_interleave(count, dim=0), dv_plus),
            _forward_ad.make_dual(imp.repeat_interleave(count, dim=0), dimp))


def _constrained_step_group(torch, model, contacts, q, q_value, q_carrier, v, tau, references,
                            guess, forces, applied, wrenches, settings, dt, spec, threads,
                            threads_per_block, workspace, count):
    """Multi-tangent JVP for constrained_step (CPU SIMD & CUDA, with external & applied forces)."""
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches), "constrained_step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    ref_primal = _lead_primal(references, count)
    guess_primal = _lead_primal(guess, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        qn, vn, lam = constrained_step(
            model, contacts, q_lead, v_primal, tau_primal, dt, settings=settings,
            references=ref_primal, lambda_guess=guess_primal, external_forces=w_primal,
            applied=applied, applied_forces=f_primal, threads=threads,
            threads_per_block=threads_per_block, workspace=workspace, tangent_group=1)
        qn_val = (qn._value if isinstance(qn, Configuration) else qn).repeat_interleave(count, dim=0)
        vn = vn.repeat_interleave(count, dim=0)
        lam = lam.repeat_interleave(count, dim=0)
        return _step_result(model, q, qn_val, _step_carrier(torch, model, qn_val)), vn, lam
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        tau_eff = tau_primal
        dtau_eff = dtau
        if applied is not None:
            app_tau = contact_jacobian_transpose_matvec(
                model, applied, q, forces, threads=threads, threads_per_block=threads_per_block)
            app_p, app_t = _forward_ad.unpack_dual(app_tau)
            tau_eff = (tau_primal + _lead_primal(app_p, count)).contiguous()
            if app_t is not None:
                dtau_eff = (dtau + app_t).contiguous()
        stream = _stream(v_primal)
        da, dq_next, dv_next = (dq.new_empty(dq.shape) for _ in range(3))
        dlam = dq.new_empty(dq.shape[0], _force_dimension(c_handle))
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, tau_eff, w_primal, True)
            q_next, v_next, lam = _cuda.constrained_step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau_eff, da, dq_next, dv_next, dlam, settings=settings,
                references=ref_primal, lambda_guess=guess_primal,
                external_force_tangents=_flat_wrench_tangents(dw), stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
    else:
        qn_h, vn_h, lam_h, dqn_h, dvn_h, dlam_h, _ = _batch.constrained_step_jvp(
            batch, contacts, *(_host_array(t) for t in (q_primal, v_primal, tau_primal, dq, dv,
                                                        dtau)),
            dt, settings=settings, references=_optional_host(ref_primal),
            lambda_guess=_optional_host(guess_primal),
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), applied=applied,
            applied_forces=_as_array(f_primal), applied_force_tangents=_optional_host(df),
            tangent_group=count)
        q_next, v_next, lam = (_from_host(x, v_primal) for x in (qn_h, vn_h, lam_h))
        dq_next, dv_next, dlam = (_from_host(x, v_primal) for x in (dqn_h, dvn_h, dlam_h))
    q_next, v_next, lam = (x.repeat_interleave(count, dim=0) for x in (q_next, v_next, lam))
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
    return (_step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next),
            _forward_ad.make_dual(lam, dlam))


@_tracks_parameters
class _ContactDynamicsImpl:
    """RNEA (first = False, x = a) or ABA (first = True, x = tau) with contact forces (None without
    contacts) and body-local wrenches (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, forces, wrenches, model, contacts, spec, first):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.first = _handle(contacts), first
        ctx.save_for_backward(q_value, v, x, forces, wrenches)
        ctx.save_for_forward(q_value, v, x, forces, wrenches)
        return _caches._call("contact_dynamics", q_value, v, x, forces, wrenches, ctx.contacts, first,
                     *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_value, v, x, forces, wrenches = ctx.saved_tensors
        q_bar, v_bar, x_bar, lambda_bar = _caches._call("contact_dynamics_vjp", q_value, v, x, forces,
                                                wrenches, grad, ctx.contacts, ctx.first,
                                                *ctx.native)
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(ctx, q_value, x_bar if ctx.first else grad,
                                           1.0 if ctx.first else -1.0)
        return (None, q_bar, v_bar, x_bar, None if forces is None else lambda_bar, wrench_bar,
                None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, x, forces, wrenches = ctx.saved_tensors
        return _caches._call("contact_dynamics_jvp", q_value, v, x, forces, wrenches, _tangent(torch, dq, v),
                     _tangent(torch, dv, v), _tangent(torch, dx, x),
                     _optional_tangent(torch, dforces, forces),
                     _optional_tangent(torch, dwrenches, wrenches), ctx.contacts, ctx.first,
                     *ctx.native)[1]


def _contact_dynamics(model, q, v, x, contacts, forces, first, threads, threads_per_block,
                      workspace, wrenches=None):
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, x, contacts, threads,
                                               threads_per_block, workspace,
                                               "tau" if first else "a")
    forces = None if contacts is None else _contact_forces(torch, contacts, forces, v)
    wrenches = _external_wrenches(torch, model, wrenches, v)
    extra = [t for t in (forces, wrenches) if t is not None]
    unpacked = _forward_only(torch, q_carrier, (v, x, *extra))
    if unpacked:
        dq, dv, dx, *rest = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, x_primal = unpacked[1].primal, unpacked[2].primal
        idx = 0
        f_primal = unpacked[3 + idx].primal if forces is not None else None
        df = rest[idx] if forces is not None else None
        if forces is not None:
            idx += 1
        w_primal = unpacked[3 + idx].primal if wrenches is not None else None
        dw = rest[idx] if wrenches is not None else None
        y, dy = _caches._call("contact_dynamics_jvp", q_primal, v_primal, x_primal, f_primal, w_primal,
                      dq, dv, dx, df, dw, _handle(contacts), first, _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy)
    return _get_function(torch, _ContactDynamicsImpl).apply(
        q_value, q_carrier, v, x, forces, wrenches, model, contacts, spec, first)


@_tracks_parameters
class _ContactAccelerationImpl:
    """The contact accelerations."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, a, model, contacts, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts = _handle(contacts)
        ctx.save_for_backward(q_value, v, a)
        ctx.save_for_forward(q_value, v, a)
        return _caches._call("contact_acceleration", q_value, v, a, ctx.contacts, *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_bar, v_bar, a_bar = _caches._call("contact_acceleration_vjp", *ctx.saved_tensors, grad,
                                    ctx.contacts, *ctx.native)
        return None, q_bar, v_bar, a_bar, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, da, *_):
        torch = _require_torch()
        q_value, v, a = ctx.saved_tensors
        return _caches._call("contact_acceleration_jvp", q_value, v, a, _tangent(torch, dq, v),
                     _tangent(torch, dv, v), _tangent(torch, da, a), ctx.contacts, *ctx.native)[1]


@_tracks_parameters
class _ContactTransposeImpl:
    """Jc^T lambda."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, forces, model, contacts, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.nv = _handle(contacts), _model_layout(model).nv
        ctx.save_for_backward(q_value, forces)
        ctx.save_for_forward(q_value, forces)
        return _caches._call("contact_jacobian_transpose_matvec", q_value, forces, ctx.contacts,
                     *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_value, forces = ctx.saved_tensors
        q_bar, lambda_bar = _caches._call("contact_jacobian_transpose_matvec_vjp", q_value, forces, grad,
                                  ctx.contacts, *ctx.native)
        return None, q_bar, lambda_bar, None, None, None

    @staticmethod
    def jvp(ctx, _q_value, dq, dforces, *_):
        torch = _require_torch()
        q_value, forces = ctx.saved_tensors
        dq = forces.new_zeros(forces.shape[0], ctx.nv) if dq is None else dq
        return _caches._call("contact_jacobian_transpose_matvec_jvp", q_value, forces, dq,
                     _tangent(torch, dforces, forces), ctx.contacts, *ctx.native)[1]


def contact_acceleration(model: Any, contacts: Any, q: Any, v: Any, a: Any, *, threads: int = 0,
                         threads_per_block: int = 0, workspace: Any = None,
                         tangent_group: "int | None" = None):
    """The contact accelerations, (batch, force_dimension): the gravity-free classical acceleration of
    each point contact and the time derivative of each wrench contact's twist, in their coordinates;
    the residual that the inverse-dynamics formulations set to zero. It is Jc a + dJc v, except for
    a point contact in LOCAL axes, where the classical acceleration adds w x (Jc v), zero at rest.
    Differentiable in (q, v, a), forward and reverse mode. Dispatch as for `rnea`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, a, contacts, threads,
                                               threads_per_block, workspace, "a")
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v, a), "contact_acceleration")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        a_primal = _lead_primal(unpacked[2].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            r = contact_acceleration(model, contacts, q_lead, v_primal, a_primal, threads=threads,
                                     threads_per_block=threads_per_block, workspace=workspace,
                                     tangent_group=1)
            return r.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        da = _group_tangent(torch, unpacked[2])
        if not q_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            r, dr = _batch.contact_acceleration_jvp(
                batch, contacts, _host_array(q_primal), _host_array(v_primal),
                _host_array(a_primal), _host_array(dq), _host_array(dv), _host_array(da),
                tangent_group=tangent_group)
            r, dr = _from_host(r, q_primal), _from_host(dr, q_primal)
        else:
            stream = _stream(q_primal)
            batch, attached = _contact_call_batch(
                _handle(model), _handle(contacts), _handle(spec), q_primal)
            try:
                _upload_state(batch, stream, q_primal, v=v_primal, a=a_primal)
                r, dr = _cuda.contact_acceleration_jvp_group_cuda(
                    batch, dq.contiguous(), dv.contiguous(), da.contiguous(), tangent_group,
                    stream=stream)
            finally:
                _detach_contacts(batch, attached)
        return _forward_ad.make_dual(r.repeat_interleave(tangent_group, dim=0), dr)
    unpacked = _forward_only(torch, q_carrier, (v, a))
    if unpacked:
        dq, dv, da = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        val, tan = _caches._call("contact_acceleration_jvp", q_primal, unpacked[1].primal,
                         unpacked[2].primal, dq, dv, da, _handle(contacts),
                         _handle(model), _handle(spec))
        return _forward_ad.make_dual(val, tan)
    return _get_function(torch, _ContactAccelerationImpl).apply(
        q_value, q_carrier, v, a, model, contacts, spec)


def contact_jacobian_transpose_matvec(model: Any, contacts: Any, q: Any, contact_forces: Any, *,
                                      threads: int = 0, threads_per_block: int = 0,
                                      workspace: Any = None, tangent_group: "int | None" = None):
    """Jc^T lambda, (batch, nv): the generalized force of the contact forces (batch,
    force_dimension), without forming Jc. Differentiable in q and the forces. Dispatch as for
    `rnea`, from the forces' device for a `Configuration`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    forces = _contact_forces(torch, contacts, contact_forces, contact_forces)
    _check_state(torch, forces, "contact_forces", _contact_layout(contacts)[0], q_value)
    if tangent_group > 1:
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (forces,), "contact_jacobian_transpose_matvec")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        f_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            y = contact_jacobian_transpose_matvec(
                model, contacts, q_lead, f_primal, threads=threads,
                threads_per_block=threads_per_block, workspace=workspace, tangent_group=1)
            return y.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        df = _group_tangent(torch, unpacked[1])
        if not q_primal.is_cuda:
            batch = _call_workspace(_handle(model), _handle(spec), q_primal)
            y, dy = _batch.contact_jacobian_transpose_matvec_jvp(
                batch, contacts, _host_array(q_primal), _host_array(dq), _host_array(f_primal),
                contact_force_tangents=_host_array(df), tangent_group=tangent_group)
            y, dy = _from_host(y, q_primal), _from_host(dy, q_primal)
        else:
            stream = _stream(q_primal)
            batch, attached = _contact_call_batch(
                _handle(model), _handle(contacts), _handle(spec), q_primal)
            try:
                _upload_state(batch, stream, q_primal)
                batch.upload_contact_forces_cuda(f_primal.contiguous(), stream=stream)
                y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_group_cuda(
                    batch, dq.contiguous(), df.contiguous(), tangent_group, stream=stream)
            finally:
                _detach_contacts(batch, attached)
        return _forward_ad.make_dual(y.repeat_interleave(tangent_group, dim=0), dy)
    unpacked = _forward_only(torch, q_carrier, (forces,))
    if unpacked:
        dq, df = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        y, dy = _caches._call("contact_jacobian_transpose_matvec_jvp", q_primal, unpacked[1].primal,
                      dq, df, _handle(contacts), _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy)
    return _get_function(torch, _ContactTransposeImpl).apply(
        q_value, q_carrier, forces, model, contacts, spec)


@_tracks_parameters
class _ConstrainedDynamicsImpl:
    """constrained_aba (first) or impulse_dynamics; wrenches are constrained_aba's body-local
    external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, wrenches, model, contacts, settings, references,
                restitution, spec, first, guess):
        _bind(ctx, model, spec, contacts, settings)
        ctx.contacts, ctx.settings = _handle(contacts), _handle(settings)
        ctx.restitution, ctx.first = restitution, first
        # Both solvers (recursive and direct) keep their factors for the backward
        # (constrained_aba's and the impulses'), which then does not solve the dynamics again.
        # For recursive warm starts, fall back to re-solving with the original guess so
        # redundant-contact derivatives use delta_lambda = lambda* - lambda_guess.
        ctx.kept = _caches._KEEP_FORWARD_STATE and any(ctx.needs_input_grad) and (
            guess is None or not _recursive(settings))
        if ctx.kept:
            suffix = "_cuda" if q_value.is_cuda else ""
            if first:
                y, lam, *kept = _caches._call("constrained_dynamics_keep" + suffix, q_value, v, x,
                                      wrenches, references, guess, ctx.contacts, ctx.settings,
                                      *ctx.native)
            else:
                y, lam, *kept = _caches._call("impulse_dynamics_keep" + suffix, q_value, v, guess,
                                      ctx.contacts, ctx.settings, restitution, *ctx.native)
        else:
            kept = []
            y, lam = _caches._call("constrained_dynamics", q_value, v, x, wrenches, references, guess,
                           ctx.contacts, ctx.settings, restitution, first, *ctx.native)
        # Kept-factor backward uses the solved forces `lam`; non-kept backward and JVP pass the
        # original `guess` (None for cold starts) to preserve exact cold/warm-start semantics.
        ctx.save_for_backward(q_value, v, x, wrenches, references, lam if ctx.kept else guess,
                              *kept)
        ctx.save_for_forward(q_value, v, x, wrenches, references, guess)
        return y, lam

    @staticmethod
    def backward(ctx, grad_y, grad_lambda):
        torch = _require_torch()
        q_value, v, x, wrenches, references, forces, *kept = ctx.saved_tensors
        if ctx.kept and not ctx.first:
            name = "impulse_dynamics_vjp_kept" + ("_cuda" if q_value.is_cuda else "")
            q_bar, v_bar = _caches._call(name, q_value, v, *kept, forces, _tangent(torch, grad_y, v),
                                 grad_lambda, ctx.contacts, ctx.settings, ctx.restitution,
                                 *ctx.native)
            x_bar = None
        elif ctx.kept:
            y_bar = _tangent(torch, grad_y, v)
            if q_value.is_cuda:
                q_bar, v_bar, x_bar = _caches._call("constrained_dynamics_vjp_kept_cuda", q_value, v, x,
                                            wrenches, references, *kept, forces, y_bar,
                                            grad_lambda, ctx.contacts, ctx.settings, *ctx.native)
            else:
                q_bar, v_bar, x_bar = _caches._call("constrained_dynamics_vjp_kept", q_value, v, wrenches,
                                            references, *kept, forces, y_bar,
                                            grad_lambda, ctx.contacts, ctx.settings, *ctx.native)
        else:
            q_bar, v_bar, x_bar = _caches._call("constrained_dynamics_vjp", q_value, v, x, wrenches,
                                        references, forces, _tangent(torch, grad_y, v),
                                        grad_lambda, ctx.contacts, ctx.settings, ctx.restitution,
                                        ctx.first, *ctx.native)
        wrench_bar = None
        if ctx.first and wrenches is not None and ctx.needs_input_grad[4]:
            wrench_bar = _wrench_cotangent(ctx, q_value, x_bar, 1.0)
        return (None, q_bar, v_bar, x_bar if ctx.first else None, wrench_bar,
                None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dx, dwrenches, *_):
        torch = _require_torch()
        q_value, v, x, wrenches, references, forces = ctx.saved_tensors
        _, _, dy, dlam = _caches._call("constrained_dynamics_jvp", q_value, v, x, wrenches, references,
                               forces, _tangent(torch, dq, v), _tangent(torch, dv, v),
                               _tangent(torch, dx, x), _optional_tangent(torch, dwrenches, wrenches),
                               ctx.contacts, ctx.settings, ctx.restitution, ctx.first, *ctx.native)
        return dy, dlam


def _constrained_dynamics(model, q, v, x, contacts, settings, references, restitution, first,
                          threads, threads_per_block, workspace, guess=None, wrenches=None):
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, x, contacts, threads,
                                               threads_per_block, workspace,
                                               "tau" if first else "v")
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, guess, v,
                              "lambda_guess" if first else "impulse_guess")
    wrenches = _external_wrenches(torch, model, wrenches, v)
    tracked = (v, x, *(() if wrenches is None else (wrenches,))) if first else (v,)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, dq, dv = unpacked[1].primal, tans[0], tans[1]
        if first:
            x_primal, dx = unpacked[2].primal, tans[2]
            w_primal = unpacked[3].primal if wrenches is not None else None
            dw = tans[3] if wrenches is not None else None
        else:
            x_primal, dx, w_primal, dw = v_primal, dv, None, None
        y, lam, dy, dlam = _caches._call("constrained_dynamics_jvp", q_primal, v_primal, x_primal, w_primal,
                                 references, guess, dq, dv, dx, dw, _handle(contacts),
                                 _handle(settings), restitution, first, _handle(model),
                                 _handle(spec))
        return _forward_ad.make_dual(y, dy), _forward_ad.make_dual(lam, dlam)
    return _get_function(torch, _ConstrainedDynamicsImpl).apply(
        q_value, q_carrier, v, x, wrenches, model, contacts, settings, references, restitution,
        spec, first, guess)


def constrained_aba(model: Any, contacts: Any, q: Any, v: Any, tau: Any, *, settings: Any = None,
                    references: Any = None, lambda_guess: Any = None, external_forces: Any = None,
                    mass: Any = None, com: Any = None, inertia_com: Any = None,
                    inertial_params: Any = None, placements: Any = None, gravity: Any = None,
                    armature: Any = None, damping: Any = None, friction: Any = None,
                    friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
                    workspace: Any = None, tangent_group: "int | None" = None):
    """The forward dynamics under contacts: (a, lambda), (batch, nv) and (batch, force_dimension),
    with M a + h - Jc^T lambda = tau and contact_acceleration(a) (plus the Baumgarte terms of
    `settings`, an `articulus.ConstraintSettings`) zero. `references` ((batch, 7 * contacts): per
    contact a unit quaternion w, x, y, z and a position, as a free-flyer configuration) are the
    placements of the Kp term, constants for the derivatives. Differentiable in (q, v, tau),
    external_forces, and optional model parameters (see `aba`), forward and reverse mode."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_constrained(
            model, q, v, tau, contacts, settings, references, 0.0, True, lambda_guess,
            external_forces, mass, com, inertia_com, inertial_params, placements, gravity,
            armature, damping, friction, friction_velocity, threads, threads_per_block, workspace,
            tangent_group)
    if tangent_group > 1:
        return _constrained_aba_group(
            _require_torch(), model, contacts, q, v, tau, settings, references, lambda_guess,
            external_forces, threads, threads_per_block, workspace, tangent_group)
    return _constrained_dynamics(model, q, v, tau, contacts, settings, references, 0.0, True,
                                 threads, threads_per_block, workspace, lambda_guess,
                                 external_forces)


def impulse_dynamics(model: Any, contacts: Any, q: Any, v: Any, *, restitution: float = 0.0,
                     settings: Any = None, impulse_guess: Any = None, mass: Any = None,
                     com: Any = None, inertia_com: Any = None, inertial_params: Any = None,
                     placements: Any = None, gravity: Any = None, armature: Any = None,
                     damping: Any = None, friction: Any = None, friction_velocity: Any = None,
                     threads: int = 0, threads_per_block: int = 0, workspace: Any = None,
                     tangent_group: "int | None" = None):
    """The velocities after an impact and the impulses: (v_plus, impulse), with
    M (v_plus - v) = Jc^T impulse and Jc v_plus = -restitution Jc v. Differentiable in (q, v)
    and optional model parameters (inertias, placements, armature; see `aba`), forward and
    reverse mode."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_constrained(
            model, q, v, v, contacts, settings, None, float(restitution), False, impulse_guess,
            None, mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _impulse_dynamics_group(
            _require_torch(), model, contacts, q, v, float(restitution), settings, impulse_guess,
            threads, threads_per_block, workspace, tangent_group)
    return _constrained_dynamics(model, q, v, v, contacts, settings, None, float(restitution),
                                 False, threads, threads_per_block, workspace, impulse_guess)


@_tracks_parameters
class _ConstrainedStepImpl:
    """constrained_step: forces are the applied forces (None without them), wrenches the
    body-local external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings,
                references, guess, applied, dt, spec):
        _bind(ctx, model, spec, contacts, settings, applied)
        ctx.contacts, ctx.settings, ctx.applied = _handle(contacts), _handle(settings), _handle(applied)
        ctx.dt = dt
        # As constrained_aba's: both solvers keep their factors for the backward (except recursive
        # warm starts, which re-solve with the original guess for exact delta_lambda).
        ctx.kept = _caches._KEEP_FORWARD_STATE and any(ctx.needs_input_grad) and (
            guess is None or not _recursive(settings))
        kept = []
        if ctx.kept:
            suffix = "_cuda" if q_value.is_cuda else ""
            q_next, v_next, lam, *kept = _caches._call(
                "constrained_step_keep" + suffix, q_value, v, tau, forces, wrenches, references,
                guess, ctx.contacts, ctx.settings, ctx.applied, dt, *ctx.native)
        else:
            q_next, v_next, lam = _caches._call("constrained_step", q_value, v, tau, forces, wrenches,
                                        references, guess, ctx.contacts, ctx.settings,
                                        ctx.applied, dt, *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, references,
                              lam if ctx.kept else guess, v_next, *kept)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches, references, guess)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next, lam

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v, grad_lambda):
        q_value, v, tau, forces, wrenches, references, lam, v_next, *kept = ctx.saved_tensors
        if ctx.kept and q_value.is_cuda:
            q_bar, v_bar, tau_bar, forces_bar = _caches._call(
                "constrained_step_vjp_kept_cuda", q_value, v, tau, forces, wrenches,
                references, *kept, lam, v_next, grad_carrier, grad_v, grad_lambda,
                ctx.contacts, ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        elif ctx.kept:
            q_bar, v_bar, tau_bar, forces_bar = _caches._call(
                "constrained_step_vjp_kept", q_value, v, forces, wrenches, references, *kept,
                lam, v_next, grad_carrier, grad_v, grad_lambda, ctx.contacts,
                ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        else:
            q_bar, v_bar, tau_bar, forces_bar = _caches._call(
                "constrained_step_vjp", q_value, v, tau, forces, wrenches, references,
                lam, v_next, grad_carrier, grad_v, grad_lambda, ctx.contacts,
                ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(ctx, q_value, tau_bar, 1.0)
        return (None, q_bar, v_bar, tau_bar, None if forces is None else forces_bar, wrench_bar,
                None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches, references, lam = ctx.saved_tensors
        _, _, _, dq_next, dv_next, dlam = _caches._call(
            "constrained_step_jvp", q_value, v, tau, forces, wrenches, references, lam,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, dforces, forces),
            _optional_tangent(torch, dwrenches, wrenches), ctx.contacts, ctx.settings,
            ctx.applied, ctx.dt, *ctx.native)
        return None, dq_next, dv_next, dlam


def constrained_step(model: Any, contacts: Any, q: Any, v: Any, tau: Any, dt: float, *,
                     settings: Any = None, references: Any = None, lambda_guess: Any = None,
                     external_forces: Any = None, applied: Any = None, applied_forces: Any = None,
                     mass: Any = None, com: Any = None, inertia_com: Any = None,
                     inertial_params: Any = None, placements: Any = None, gravity: Any = None,
                     armature: Any = None, damping: Any = None, friction: Any = None,
                     friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
                     workspace: Any = None, tangent_group: "int | None" = None):
    """One semi-implicit Euler step of the constrained dynamics, as one autograd node:
    (a, lambda) = constrained_aba(q, v, tau + J_a^T f_a; external_forces), v_next = v + dt a and
    q_next = integrate(q, v_next, dt). -> (q_next, v_next, lambda). Differentiable in q, v, tau,
    forces, and optional model parameters (see `aba`), forward and reverse mode."""
    if applied is None and applied_forces is not None:
        raise ValueError("applied_forces needs applied=")
    tangent_group = _resolve_tangent_group(tangent_group)
    torch = _require_torch()
    dt = _step_dt(dt)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_constrained_step(
            model, contacts, q, v, tau, dt, settings, references, lambda_guess, external_forces,
            applied, applied_forces, mass, com, inertia_com, inertial_params, placements, gravity,
            armature, damping, friction, friction_velocity, threads, threads_per_block, workspace,
            tangent_group)
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    forces = None if applied is None else _contact_forces(torch, applied, applied_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    if tangent_group > 1:
        return _constrained_step_group(
            torch, model, contacts, q, q_value, q_carrier, v, tau, references, guess, forces,
            applied, wrenches, settings, dt, spec, threads, threads_per_block, workspace,
            tangent_group)
    extra = [t for t in (forces, wrenches) if t is not None]
    unpacked = _forward_only(torch, q_carrier, (v, tau, *extra))
    if unpacked:
        dq, dv, dtau, *rest = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 0
        f_primal = unpacked[3 + idx].primal if forces is not None else None
        df = rest[idx] if forces is not None else None
        if forces is not None:
            idx += 1
        w_primal = unpacked[3 + idx].primal if wrenches is not None else None
        dw = rest[idx] if wrenches is not None else None
        q_next, v_next, lam, dq_next, dv_next, dlam = _caches._call(
            "constrained_step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal,
            references, guess, dq, dv, dtau, df, dw, _handle(contacts), _handle(settings),
            _handle(applied), dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return (_step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next),
                _forward_ad.make_dual(lam, dlam))
    value, carrier, v_next, lam = _get_function(torch, _ConstrainedStepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, model, contacts, settings, references,
        guess, applied, dt, spec)
    return _step_result(model, q, value, carrier), v_next, lam
