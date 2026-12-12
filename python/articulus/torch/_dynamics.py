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
    _FUSED_JVP_NATIVES,
    _KEPT_NATIVES,
    _NV,
    _OBJECTS,
    _PRODUCT_ARGUMENTS,
    _STEP,
    _as_array,
    _bind,
    _bound_call,
    _call_workspace,
    _check_state,
    _checked_parameters,
    _columns_bar,
    _contact_call_batch,
    _contact_forces,
    _current_stream_handle,
    _dense_native,
    _distinct_storage,
    _empty,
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
    _is_float32,
    _lead_primal,
    _model_shaped,
    _native,
    _native_wrenches,
    _new_workspace,
    _optional,
    _optional_group_tangent,
    _optional_host,
    _optional_tangent,
    _release_contact_state,
    _require_torch,
    _resolve_tangent_group,
    _rows,
    _shaped,
    _step_dt,
    _stream,
    _take_out,
    _tangent,
    _tangent_group_unpack,
    _tangents,
    _thread_team,
    _tracks_parameters,
    _upload_contact_state,
    _upload_state,
    _wrench_cotangent,
)
from ._manifold import (
    Configuration,
    SE3,
    _contact_inputs,
    _external_wrenches,
    _model_layout,
    _q_and_spec,
    _resolve_q,
    _step_carrier,
    _step_result,
)
from ._params import (
    _param_dynamics,
    _param_step,
)
from ._contacts import (
    _contact_dynamics,
)

@_native("aba(Tensor q, Tensor v, Tensor tau, int model, int spec) -> Tensor", _shaped(_NV))
def _aba(q, v, tau, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        a = _take_out()
        return _bound_call(_cuda.aba_cuda, batch, stream, {"q": q, "v": v, "tau": tau},
                           {"a": _empty(v)[0] if a is None else a})
    return _from_host(_batch.aba(batch, _host_array(q), _host_array(v),
                                              _host_array(tau)), v)


@_native("aba_vjp(Tensor q, Tensor v, Tensor tau, Tensor a_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _aba_vjp(q, v, tau, a_bar, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        _, tau_bar, q_bar, v_bar = _bound_call(
            _cuda.aba_vjp_cuda, batch, stream, {"q": q, "v": v, "tau": tau, "a_bar": a_bar},
            dict(zip(("a", "aba_vjp_tau_bar", "aba_vjp_q_bar", "aba_vjp_v_bar"), _empty(v, 4))))
        return q_bar, v_bar, tau_bar
    _, tau_bar, q_bar, v_bar = _batch.aba_vjp(
        batch, _host_array(q), _host_array(v), _host_array(tau), _host_array(a_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(tau_bar, v)


def _aba_keep_shape(q, v, tau, model, spec):
    """`aba_keep`'s outputs. Its kept array holds the factors (a whole number of groups of the
    SIMD width, from the model's layout: the batch may be symbolic here), the batch's a, and the
    parameter version (8 bytes)."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    per_group, width = _batch._aba_factors_layout(spec if not isinstance(spec, int) else model)
    batch, nv = v.shape
    entries = per_group * ((batch + width - 1) // width) + batch * nv + 8 // v.element_size()
    return v.new_empty(v.shape), v.new_empty((entries,))


@_native("aba_keep(Tensor q, Tensor v, Tensor tau, int model, int spec) -> (Tensor, Tensor)",
         _aba_keep_shape)
def _aba_keep(q, v, tau, model, spec):
    """`aba` on the CPU, also returning what `aba_vjp_kept` needs: its factorization of M(q), a,
    and the workspace's parameter version, which is read in this op so that it is the forward's
    (a version op of its own would be free to move to the backward under torch.compile, as
    nothing in the forward uses it; see `_tracks_parameters`)."""
    a, kept = _batch._aba_keep_factors(_call_workspace(model, spec, v), _host_array(q),
                                       _host_array(v), _host_array(tau))
    return _from_host(a, v), _require_torch().from_numpy(kept)


@_native("aba_vjp_kept(Tensor q, Tensor v, Tensor tau, Tensor kept, Tensor a_bar, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _aba_vjp_kept(q, v, tau, kept, a_bar, model, spec):
    """`aba_vjp` on the CPU from what `aba_keep` returned for the same inputs (no second ABA)."""
    tau_bar, q_bar, v_bar = _batch._aba_vjp_from_factors(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host_array(tau),
        _host(kept), _host_array(a_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(tau_bar, v)


def _aba_keep_cuda_shape(q, v, tau, model, spec):
    """`aba_keep_cuda`'s outputs; the kept array grows linearly with the batch, which may be
    symbolic here."""
    torch = _require_torch()
    per_robot = _cuda._aba_kept_entries_cuda(_OBJECTS[model], 1)
    return (v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("aba_keep_cuda(Tensor q, Tensor v, Tensor tau, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _aba_keep_cuda_shape)
def _aba_keep_cuda(q, v, tau, model, spec):
    """`aba` on CUDA, also returning what `aba_vjp_kept_cuda` needs: its factorization of M(q)
    and a on the device, and the workspace's parameter version on the host (no synchronization to
    read it back; an output of this op, so that it is the forward's: see `_aba_keep`)."""
    batch = _call_workspace(model, spec, v)
    kept = v.new_empty((_cuda._aba_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._aba_keep_factors_cuda(batch, kept.data_ptr(), kept.numel(), stream=stream,
                                            out=out)

    a = _bound_call(keep, batch, _stream(v), {"q": q, "v": v, "tau": tau}, {"a": _empty(v)[0]})
    return a, kept, _require_torch().tensor(batch.parameter_version)


@_native("aba_vjp_kept_cuda(Tensor q, Tensor v, Tensor tau, Tensor kept, Tensor version, "
         "Tensor a_bar, int model, int spec) -> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _aba_vjp_kept_cuda(q, v, tau, kept, version, a_bar, model, spec):
    """`aba_vjp` on CUDA from what `aba_keep_cuda` returned for the same inputs (no second ABA)."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(a_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._aba_vjp_from_factors_cuda(batch, kept.data_ptr(), kept.numel(),
                                                stream=stream, out=out)

    tau_bar, q_bar, v_bar = _bound_call(
        vjp, _call_workspace(model, spec, v), _stream(v),
        {"q": q, "v": v, "tau": tau, "a_bar": a_bar},
        dict(zip(("aba_vjp_tau_bar", "aba_vjp_q_bar", "aba_vjp_v_bar"), _empty(v, 3))))
    return q_bar, v_bar, tau_bar


@_native("aba_jvp(Tensor q, Tensor v, Tensor tau, Tensor dq, Tensor dv, Tensor dtau, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _aba_jvp(q, v, tau, dq, dv, dtau, model, spec):
    """(aba, its tangent)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        a, da = _empty(v, 2)
        _bound_call(_cuda.aba_jvp_cuda, batch, stream,
                    _distinct_storage(
                        {"q": q, "v": v, "tau": tau, "dq": dq, "dv": dv, "dtau": dtau}),
                    {"a": a, "aba_jvp_da": da})
        return a, da
    a, da = _batch.aba_jvp(batch, *(_host_array(x) for x in (q, v, tau, dq, dv, dtau)))
    return _from_host(a, v), _from_host(da, v)


@_native("rnea(Tensor q, Tensor v, Tensor a, int model, int spec) -> Tensor", _shaped(_NV))
def _rnea(q, v, a, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        tau = _take_out()
        return _bound_call(_cuda.rnea_cuda, batch, stream, {"q": q, "v": v, "a": a},
                           {"tau": _empty(v)[0] if tau is None else tau})
    return _from_host(_batch.rnea(batch, _host_array(q), _host_array(v),
                                               _host_array(a)), v)


@_native("rnea_vjp(Tensor q, Tensor v, Tensor a, Tensor tau_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _rnea_vjp(q, v, a, tau_bar, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        return _bound_call(
            _cuda.rnea_vjp_cuda, batch, stream, {"q": q, "v": v, "a": a, "tau_bar": tau_bar},
            dict(zip(("tau", "rnea_vjp_q_bar", "rnea_vjp_v_bar", "rnea_vjp_a_bar"),
                     _empty(v, 4))))[1:]
    _, q_bar, v_bar, a_bar = _batch.rnea_vjp(
        batch, _host_array(q), _host_array(v), _host_array(a), _host_array(tau_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(a_bar, v)


def _rnea_keep_cuda_shape(q, v, a, model, spec):
    """`rnea_keep_cuda`'s outputs; the kept array grows linearly with the batch, which may be
    symbolic here."""
    torch = _require_torch()
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1)
    return (v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("rnea_keep_cuda(Tensor q, Tensor v, Tensor a, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _rnea_keep_cuda_shape)
def _rnea_keep_cuda(q, v, a, model, spec):
    """`rnea` on CUDA, also returning what `rnea_vjp_kept_cuda` needs: its per-body state on the
    device, and the workspace's parameter version on the host (see `_aba_keep_cuda`)."""
    batch = _call_workspace(model, spec, v)
    kept = v.new_empty((_cuda._rnea_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._rnea_keep_state_cuda(batch, kept.data_ptr(), kept.numel(), stream=stream,
                                           out=out)

    tau = _bound_call(keep, batch, _stream(v), {"q": q, "v": v, "a": a}, {"tau": _empty(v)[0]})
    return tau, kept, _require_torch().tensor(batch.parameter_version)


@_native("rnea_vjp_kept_cuda(Tensor q, Tensor v, Tensor a, Tensor kept, Tensor version, "
         "Tensor tau_bar, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _shaped(_NV, _NV, _NV))
def _rnea_vjp_kept_cuda(q, v, a, kept, version, tau_bar, model, spec):
    """`rnea_vjp` on CUDA from what `rnea_keep_cuda` returned for the same inputs (no second
    RNEA)."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(tau_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._rnea_vjp_from_state_cuda(batch, kept.data_ptr(), kept.numel(),
                                               stream=stream, out=out)

    return _bound_call(
        vjp, _call_workspace(model, spec, v), _stream(v),
        {"q": q, "v": v, "a": a, "tau_bar": tau_bar},
        dict(zip(("rnea_vjp_q_bar", "rnea_vjp_v_bar", "rnea_vjp_a_bar"), _empty(v, 3))))


def _nonlinear_effects_keep_cuda_shape(q, v, model, spec):
    torch = _require_torch()
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1)
    return (v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("nonlinear_effects_keep_cuda(Tensor q, Tensor v, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _nonlinear_effects_keep_cuda_shape)
def _nonlinear_effects_keep_cuda(q, v, model, spec):
    """`nonlinear_effects` on CUDA, also returning its per-body state on the device and parameter
    version on the host (as `_rnea_keep_cuda`)."""
    batch = _call_workspace(model, spec, v)
    kept = v.new_empty((_cuda._rnea_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._nonlinear_effects_keep_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    tau = _bound_call(keep, batch, _stream(v), {"q": q, "v": v}, {"tau": _empty(v)[0]})
    return tau, kept, _require_torch().tensor(batch.parameter_version)


@_native("nonlinear_effects_vjp_kept_cuda(Tensor q, Tensor v, Tensor kept, Tensor version, "
         "Tensor y_bar, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _nonlinear_effects_vjp_kept_cuda(q, v, kept, version, y_bar, model, spec):
    """`nonlinear_effects_vjp` on CUDA from what `nonlinear_effects_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._nonlinear_effects_vjp_from_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    return _bound_call(
        vjp, _call_workspace(model, spec, v), _stream(v),
        {"q": q, "v": v, "tau_bar": y_bar},
        dict(zip(("rnea_vjp_q_bar", "rnea_vjp_v_bar"), _empty(v, 2))))


def _generalized_gravity_keep_cuda_shape(q, model, spec):
    torch = _require_torch()
    nv = _OBJECTS[model].nv
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1)
    return (q.new_empty((q.shape[0], nv)), q.new_empty((per_robot * q.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("generalized_gravity_keep_cuda(Tensor q, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _generalized_gravity_keep_cuda_shape)
def _generalized_gravity_keep_cuda(q, model, spec):
    """`generalized_gravity` on CUDA, also returning its per-body transforms and forces on the
    device and parameter version on the host."""
    batch = _call_workspace(model, spec, q)
    nv = _OBJECTS[model].nv
    kept = q.new_empty((_cuda._rnea_kept_entries_cuda(_OBJECTS[model], q.shape[0]),))

    def keep(batch, stream, out=None):
        return _cuda._generalized_gravity_keep_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    y = _bound_call(keep, batch, _stream(q), {"q": q}, {"tau": q.new_empty((q.shape[0], nv))})
    return y, kept, _require_torch().tensor(batch.parameter_version)


@_native("generalized_gravity_vjp_kept_cuda(Tensor q, Tensor kept, Tensor version, "
         "Tensor y_bar, int model, int spec) -> Tensor",
         lambda q, kept, version, y_bar, model, spec: y_bar.new_empty(y_bar.shape))
def _generalized_gravity_vjp_kept_cuda(q, kept, version, y_bar, model, spec):
    """`generalized_gravity_vjp` on CUDA from what `generalized_gravity_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)

    def vjp(batch, stream, out=None):
        return _cuda._generalized_gravity_vjp_from_state_cuda(
            batch, kept.data_ptr(), kept.numel(), stream=stream, out=out)

    return _bound_call(
        vjp, _call_workspace(model, spec, y_bar), _stream(y_bar),
        {"q": q, "tau_bar": y_bar}, {"rnea_vjp_q_bar": y_bar.new_empty(y_bar.shape)})


@_native("rnea_jvp(Tensor q, Tensor v, Tensor a, Tensor dq, Tensor dv, Tensor da, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _rnea_jvp(q, v, a, dq, dv, da, model, spec):
    """(rnea, its tangent)."""
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        tau, dtau = _empty(v, 2)
        _bound_call(_cuda.rnea_jvp_cuda, batch, stream,
                    _distinct_storage({"q": q, "v": v, "a": a, "dq": dq, "dv": dv, "da": da}),
                    {"tau": tau, "rnea_jvp_dtau": dtau})
        return tau, dtau
    tau, dtau = _batch.rnea_jvp(batch, *(_host_array(x) for x in (q, v, a, dq, dv, da)))
    return _from_host(tau, v), _from_host(dtau, v)


@_native("mass_matvec(Tensor q, Tensor x, int model, int spec) -> Tensor", _shaped(_NV))
def _mass_matvec(q, x, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"da": x})
        return _cuda.mass_matvec_cuda(batch, stream=stream, out=_take_out())
    return _from_host(_batch.mass_matvec(batch, _host_array(q), _host_array(x)), x)


@_native("mass_matvec_vjp(Tensor q, Tensor x, Tensor y_bar, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _mass_matvec_vjp(q, x, y_bar, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"da": x}, cotangents={"y_bar": y_bar})
        return _cuda.mass_matvec_vjp_cuda(batch, stream=stream)[1:]
    _, q_bar, x_bar = _batch.mass_matvec_vjp(
        batch, _host_array(q), _host_array(x), _host_array(y_bar))
    return _from_host(q_bar, x), _from_host(x_bar, x)


@_native("mass_matvec_jvp(Tensor q, Tensor x, Tensor dq, Tensor dx, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _mass_matvec_jvp(q, x, dq, dx, model, spec):
    """(M(q) x, d(M(q) x)) in a single gravity-free pass."""
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        y, dy = _empty(x, 2)
        _bound_call(_cuda._mass_matvec_jvp_cuda, batch, stream,
                    _distinct_storage({"q": q, "a": x, "dq": dq, "da": dx}),
                    {"tau": y, "rnea_jvp_dtau": dy})
        return y, dy
    y, dy = _batch._mass_matvec_jvp(batch, *(_host_array(t) for t in (q, x, dq, dx)))
    return _from_host(y, x), _from_host(dy, x)


@_native("inverse_mass_matvec_jvp(Tensor q, Tensor x, Tensor dq, Tensor dx, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_jvp(q, x, dq, dx, model, spec):
    """(M(q)^-1 x, d(M(q)^-1 x)) in a single position-only factorization pass."""
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        z, dz = _empty(x, 2)
        _bound_call(_cuda._inverse_mass_matvec_jvp_cuda, batch, stream,
                    _distinct_storage({"q": q, "tau": x, "dq": dq, "dtau": dx}),
                    {"a": z, "aba_jvp_da": dz})
        return z, dz
    z, dz = _batch._inverse_mass_matvec_jvp(batch, *(_host_array(t) for t in (q, x, dq, dx)))
    return _from_host(z, x), _from_host(dz, x)


@_native("inverse_mass_matvec(Tensor q, Tensor x, int model, int spec) -> Tensor", _shaped(_NV))
def _inverse_mass_matvec(q, x, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"dtau": x})
        return _cuda.inverse_mass_matvec_cuda(batch, stream=stream, out=_take_out())
    return _from_host(_batch.inverse_mass_matvec(batch, _host_array(q),
                                                              _host_array(x)), x)


def _inverse_mass_matvec_keep_shape(q, x, model, spec):
    """`inverse_mass_matvec_keep`'s outputs; its kept array as `aba_keep`'s, with z for a."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    per_group, width = _batch._aba_factors_layout(spec if not isinstance(spec, int) else model)
    batch, nv = x.shape
    entries = per_group * ((batch + width - 1) // width) + batch * nv + 8 // x.element_size()
    return x.new_empty(x.shape), x.new_empty((entries,))


@_native("inverse_mass_matvec_keep(Tensor q, Tensor x, int model, int spec) -> (Tensor, Tensor)",
         _inverse_mass_matvec_keep_shape)
def _inverse_mass_matvec_keep(q, x, model, spec):
    """`inverse_mass_matvec` on the CPU, also returning what `inverse_mass_matvec_vjp_kept` needs:
    its factorization of M(q), z, and the workspace's parameter version (see `_aba_keep`)."""
    z, kept = _batch._inverse_mass_matvec_keep_factors(_call_workspace(model, spec, x),
                                                       _host_array(q), _host_array(x))
    return _from_host(z, x), _require_torch().from_numpy(kept)


@_native("inverse_mass_matvec_vjp_kept(Tensor q, Tensor x, Tensor kept, Tensor z_bar, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_vjp_kept(q, x, kept, z_bar, model, spec):
    """`inverse_mass_matvec_vjp` on the CPU from what `inverse_mass_matvec_keep` returned for the
    same inputs: no factorization (the plain one runs two)."""
    q_bar, x_bar = _batch._inverse_mass_matvec_vjp_from_factors(
        _call_workspace(model, spec, x), _host_array(q), _host(kept), _host_array(z_bar))
    return _from_host(q_bar, x), _from_host(x_bar, x)


def _inverse_mass_matvec_keep_cuda_shape(q, x, model, spec):
    """`inverse_mass_matvec_keep_cuda`'s outputs; the kept array as `aba_keep_cuda`'s."""
    torch = _require_torch()
    per_robot = _cuda._aba_kept_entries_cuda(_OBJECTS[model], 1)
    return (x.new_empty(x.shape), x.new_empty((per_robot * x.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("inverse_mass_matvec_keep_cuda(Tensor q, Tensor x, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _inverse_mass_matvec_keep_cuda_shape)
def _inverse_mass_matvec_keep_cuda(q, x, model, spec):
    """`inverse_mass_matvec` on CUDA, also returning what `inverse_mass_matvec_vjp_kept_cuda`
    needs: its factorization and z on the device, and the workspace's parameter version on the
    host (see `_aba_keep_cuda`)."""
    batch = _call_workspace(model, spec, x)
    stream = _stream(x)
    kept = x.new_empty((_cuda._aba_kept_entries_cuda(_OBJECTS[model], x.shape[0]),))
    _upload_state(batch, stream, q, tangents={"dtau": x})
    z = _cuda._inverse_mass_matvec_keep_factors_cuda(batch, kept.data_ptr(), kept.numel(),
                                                     stream=stream)
    return z, kept, _require_torch().tensor(batch.parameter_version)


@_native("inverse_mass_matvec_vjp_kept_cuda(Tensor q, Tensor x, Tensor kept, Tensor version, "
         "Tensor z_bar, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_vjp_kept_cuda(q, x, kept, version, z_bar, model, spec):
    """`inverse_mass_matvec_vjp` on CUDA from what `inverse_mass_matvec_keep_cuda` returned for the
    same inputs: no factorization."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(z_bar, version, model, spec)
    batch = _call_workspace(model, spec, x)
    stream = _stream(x)
    _upload_state(batch, stream, q, cotangents={"y_bar": z_bar})
    q_bar, x_bar = _cuda._inverse_mass_matvec_vjp_from_factors_cuda(
        batch, kept.data_ptr(), kept.numel(), stream=stream)
    return q_bar, x_bar


@_native("inverse_mass_matvec_vjp(Tensor q, Tensor x, Tensor y_bar, int model, int spec) "
         "-> (Tensor, Tensor)", _shaped(_NV, _NV))
def _inverse_mass_matvec_vjp(q, x, y_bar, model, spec):
    batch = _call_workspace(model, spec, x)
    if x.is_cuda:
        stream = _stream(x)
        _upload_state(batch, stream, q, tangents={"dtau": x}, cotangents={"y_bar": y_bar})
        return _cuda.inverse_mass_matvec_vjp_cuda(batch, stream=stream)[1:]
    _, q_bar, x_bar = _batch.inverse_mass_matvec_vjp(
        batch, _host_array(q), _host_array(x), _host_array(y_bar))
    return _from_host(q_bar, x), _from_host(x_bar, x)


def _dynamics_jvp(kind: str):
    """The hook that lets `torch.autograd.forward_ad` call the analytical JVP of a dynamics op."""
    native = f"{kind}_jvp"
    count = 1 if kind in ("mass_matvec", "inverse_mass_matvec") else 2

    def hook(ctx, _q_value, dq, *tangents):
        torch = _require_torch()
        q, *others = ctx.saved_tensors
        zero = torch.zeros_like(others[0])
        dq = zero if dq is None else dq
        given = [zero if tangent is None else tangent for tangent in tangents[:count]]
        return _caches._call(native, q, *others[:count], dq, *given, *ctx.native)[1]
    return staticmethod(hook)


def _make_dynamics_impl(kind: str, names: tuple) -> type:
    """The Function of `kind` (q, *names) -> (batch, nv), on either device. q is (value, carrier):
    value is this model's full ambient q (plain data, what the algorithms read); carrier is the
    full tangent-shaped q whose gradient -- the native VJP's own q_bar -- goes straight back to
    it, exactly like SE3's own carrier."""

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            torch = _require_torch()
            values, (model, spec) = rest[:len(names)], rest[len(names):]
            nv = _model_layout(model).nv
            for value, name in zip(values, names):
                _check_state(torch, value, name, nv, q_value)
            _bind(ctx, model, spec)
            ctx.save_for_forward(q_value, *values)
            # Where it has one, the op keeps what its backward needs, which then does not run the
            # op again (see _KEPT_NATIVES).
            ctx.kept = (_KEPT_NATIVES.get((kind, q_value.is_cuda))
                        if _caches._KEEP_FORWARD_STATE and any(ctx.needs_input_grad) else None)
            if ctx.kept:
                result, *kept = _caches._call(ctx.kept[0], q_value, *values, *ctx.native)
                ctx.save_for_backward(q_value, *values, *kept)
                return result
            ctx.save_for_backward(q_value, *values)
            return _caches._call(kind, q_value, *values, *ctx.native)

        @staticmethod
        def backward(ctx, grad):
            native = ctx.kept[1] if ctx.kept else f"{kind}_vjp"
            bars = _caches._call(native, *ctx.saved_tensors, grad, *ctx.native)
            return (None, *bars, None, None)

    Impl.jvp = _dynamics_jvp(kind)
    Impl.__name__ = "_" + "".join(part.title() for part in kind.split("_")) + "Impl"
    return Impl


_AbaImpl = _make_dynamics_impl("aba", ("v", "tau"))


_RneaImpl = _make_dynamics_impl("rnea", ("v", "a"))


_MassMatvecImpl = _make_dynamics_impl("mass_matvec", ("x",))


_InverseMassMatvecImpl = _make_dynamics_impl("inverse_mass_matvec", ("x",))


def _apply_dynamics(impl, model, q, values, threads, threads_per_block, workspace):
    """`impl` applied to (q, *values) on the device of q, with the CPU's `threads` or CUDA's
    `threads_per_block`, or the caller's own `workspace`."""
    torch = _require_torch()
    q_value, q_carrier = _resolve_q(model, q)
    if workspace is not None:
        spec = workspace
    else:
        spec = threads_per_block if q_value.is_cuda else threads
    fused = _fused_dynamics_jvp(torch, impl, model, spec, q_value, q_carrier, values)
    if fused is not None:
        return fused
    return _get_function(torch, impl).apply(q_value, q_carrier, *values, model, spec)


def _dynamics_jvp_group(torch, op, model, q, v, x, contacts, contact_forces, external_forces,
                        threads, threads_per_block, workspace, count):
    """Shared multi-tangent JVP for aba (`op='aba'`) and rnea (`op='rnea'`)."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, x, contacts, threads,
                                               threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (v, x, forces, wrenches),
                                               op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    x_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        fn = aba if op == "aba" else rnea
        y = fn(model, q_lead, v_primal, x_primal, external_forces=w_primal, contacts=contacts,
               contact_forces=f_primal, threads=threads, threads_per_block=threads_per_block,
               workspace=workspace, tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dx = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dy = torch.empty_like(dq)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, x_primal, f_primal, w_primal,
                                  op == "aba", c_handle)
            fn_cu = _cuda.aba_jvp_group_cuda if op == "aba" else _cuda.rnea_jvp_group_cuda
            y = fn_cu(batch, count, dq, dv, dx, dy,
                      external_force_tangents=_flat_wrench_tangents(dw),
                      contact_force_tangents=df, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    fn_cpu = _batch.aba_jvp if op == "aba" else _batch.rnea_jvp
    y, dy = fn_cpu(batch, *(_host_array(t) for t in (q_primal, v_primal, x_primal, dq, dv, dx)),
                   external_forces=_native_wrenches(w_primal),
                   external_force_tangents=_native_wrenches(dw), contacts=contacts,
                   contact_forces=_as_array(f_primal), contact_force_tangents=_optional_host(df),
                   tangent_group=count)
    return _forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, v_primal))


def _matvec_jvp_group(torch, op, model, q, x, threads, threads_per_block, workspace, count):
    """Shared multi-tangent JVP for mass_matvec and inverse_mass_matvec."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    _check_state(torch, x, "x", nv, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (x,), op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    x_primal = _lead_primal(unpacked[1].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        fn = mass_matvec if op == "mass_matvec" else inverse_mass_matvec
        y = fn(model, q_lead, x_primal, threads=threads, threads_per_block=threads_per_block,
               workspace=workspace, tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dx = _group_tangent(torch, unpacked[1])
    batch = _call_workspace(_handle(model), _handle(spec), x_primal)
    if x_primal.is_cuda:
        stream = _stream(x_primal)
        dy = torch.empty_like(dq)
        if op == "mass_matvec":
            _upload_state(batch, stream, q_primal, a=x_primal)
            y = _cuda._mass_matvec_jvp_group_cuda(batch, count, dq, dx, dy, stream=stream)
        else:
            _upload_state(batch, stream, q_primal, tau=x_primal)
            y = _cuda._inverse_mass_matvec_jvp_group_cuda(batch, count, dq, dx, dy, stream=stream)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    fn_cpu = (_batch._mass_matvec_jvp if op == "mass_matvec"
              else _batch._inverse_mass_matvec_jvp)
    y, dy = fn_cpu(batch, *(_host_array(t) for t in (q_primal, x_primal, dq, dx)),
                   tangent_group=count)
    return _forward_ad.make_dual(_from_host(y, x_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, x_primal))


def _step_jvp_group(torch, model, q, v, tau, dt, contacts, contact_forces, external_forces,
                    threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for unconstrained step."""
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    unpacked, all_none = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches), "step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        qn, vn = step(model, q_lead, v_primal, tau_primal, dt, external_forces=w_primal,
                      contacts=contacts, contact_forces=f_primal, threads=threads,
                      threads_per_block=threads_per_block, workspace=workspace, tangent_group=1)
        qn_val = (qn._value if isinstance(qn, Configuration) else qn).repeat_interleave(count, dim=0)
        vn = vn.repeat_interleave(count, dim=0)
        return _step_result(model, q, qn_val, _step_carrier(torch, model, qn_val)), vn
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_handle, c_handle, s_handle = _handle(model), _handle(contacts), _handle(spec)
    batch, attached = _contact_call_batch(m_handle, c_handle, s_handle, v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dq_next = torch.empty_like(dq)
        dv_next = torch.empty_like(dv)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, tau_primal, f_primal, w_primal,
                                  True, c_handle)
            q_next, v_next = _cuda.step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau, dq_next, dv_next,
                external_force_tangents=_flat_wrench_tangents(dw),
                contact_force_tangents=df, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
    else:
        qn_h, vn_h, dqn_h, dvn_h = _batch.step_jvp(
            batch, *(_host_array(t) for t in (q_primal, v_primal, tau_primal, dq, dv, dtau)), dt,
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), contacts=contacts,
            contact_forces=_as_array(f_primal), contact_force_tangents=_optional_host(df),
            tangent_group=count)
        q_next = _from_host(qn_h, v_primal)
        v_next = _from_host(vn_h, v_primal)
        dq_next = _from_host(dqn_h, v_primal)
        dv_next = _from_host(dvn_h, v_primal)
    q_next = q_next.repeat_interleave(count, dim=0)
    v_next = v_next.repeat_interleave(count, dim=0)
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
    return _step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next)


def _nonlinear_effects_jvp_group(torch, model, q, v, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for nonlinear_effects (no external/contact forces)."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (v,), "nonlinear_effects")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        y = nonlinear_effects(model, q_lead, v_primal, threads=threads,
                              threads_per_block=threads_per_block, workspace=workspace,
                              tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    batch = _call_workspace(_handle(model), _handle(spec), v_primal)
    if v_primal.is_cuda:
        stream = _stream(v_primal)
        dy = torch.empty_like(dq)
        _upload_state(batch, stream, q_primal, v=v_primal)
        y = _cuda.nonlinear_effects_jvp_group_cuda(batch, count, dq, dv, dy, stream=stream)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    y, dy = _batch.nonlinear_effects_jvp(
        batch, *(_host_array(t) for t in (q_primal, v_primal, dq, dv)), tangent_group=count)
    return _forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, v_primal))


def _generalized_gravity_jvp_group(torch, model, q, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for generalized_gravity."""
    q_value, q_carrier = _resolve_q(model, q)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, (), "generalized_gravity")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        y = generalized_gravity(model, q_lead, threads=threads,
                                threads_per_block=threads_per_block, workspace=workspace,
                                tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    batch = _call_workspace(_handle(model), _handle(spec), q_primal)
    if q_primal.is_cuda:
        stream = _stream(q_primal)
        dg = torch.empty_like(dq)
        _upload_state(batch, stream, q_primal)
        g = _cuda.generalized_gravity_jvp_group_cuda(batch, count, dq, dg, stream=stream)
        return _forward_ad.make_dual(g.repeat_interleave(count, dim=0), dg)
    g, dg = _batch.generalized_gravity_jvp(
        batch, _host_array(q_primal), _host_array(dq), tangent_group=count)
    return _forward_ad.make_dual(_from_host(g, q_primal).repeat_interleave(count, dim=0),
                                 _from_host(dg, q_primal))


def _fused_dynamics_jvp(torch, impl, model, spec, q_value, q_carrier, values):
    """The dual output of `impl` on dual inputs from one native JVP call (see `_forward_only`),
    or None."""
    fused = _FUSED_JVP_NATIVES.get(impl.__name__)
    if fused is None:
        return None
    unpacked = _forward_only(torch, q_carrier, values)
    if unpacked is None:
        return None
    native, names = fused
    nv = _model_layout(model).nv
    for value, name in zip(values, names):
        _check_state(torch, value, name, nv, q_value)
    q_primal = _forward_ad.unpack_dual(q_value).primal
    value, tangent = _caches._call(native, q_primal, *(x.primal for x in unpacked[1:]),
                           *_tangents(torch, unpacked), _handle(model), _handle(spec))
    return _forward_ad.make_dual(value, tangent)


def make_workspace(model: Any, batch_size: int, *, device: Any = "cpu", threads: int = 0,
                   threads_per_block: int = 0):
    """A workspace of its own for per-robot parameters, to pass as `workspace=` to `aba`, `rnea`,
    `mass_matvec` and `inverse_mass_matvec`: a `BatchWorkspace` for a CPU `device`, a `cu.Batch` for
    a CUDA one. Those calls then ignore their `threads` and `threads_per_block`. `threads=0` is
    PyTorch's own threads at their current count, as for the dynamics ops."""
    torch = _require_torch()
    device = torch.device(device)
    if device.type == "cpu":
        return _new_workspace(model, batch_size, threads,
                              _thread_team(torch) if threads == 0 else None)
    if device.type != "cuda":
        raise ValueError(f"unsupported device {device}")
    device_index = torch.cuda.current_device() if device.index is None else device.index
    device_model_type = _cuda.DeviceModel32 if _is_float32(model) else _cuda.DeviceModel
    batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
    with torch.cuda.device(device_index):
        return batch_type(device_model_type(model), model, batch_size, threads_per_block)


def _upload_array(torch, workspace: Any, array: Any) -> np.ndarray:
    """A `(batch, ...)` tensor or array as the host array the uploads read."""
    dtype = np.float32 if type(workspace).__name__.endswith("32") else np.float64
    if isinstance(array, np.ndarray) and not array.flags.writeable:
        array = array.copy()
    return np.ascontiguousarray(torch.as_tensor(array).detach().cpu().numpy(), dtype=dtype)


def _upload_robots(robots: Any) -> "list[int] | None":
    if getattr(robots, "is_cuda", False):
        raise ValueError("robots is a CUDA tensor but the values are host values: put both on one "
                         "device")
    return None if robots is None else np.asarray(robots).ravel().tolist()


def _upload(workspace: Any, name: str, arrays: tuple, robots: Any) -> None:
    """A per-robot parameter upload, `(batch, ...)` arrays first. A CUDA workspace given CUDA
    tensors takes them on the device, enqueued on the current stream (no host round trip, no
    synchronization, the values unchecked); given host values (NumPy, CPU tensors) it uploads them,
    checked, as `arti.cuda`'s host uploads do. A CPU workspace takes host values only."""
    torch = _require_torch()
    on_cuda = [isinstance(array, torch.Tensor) and array.is_cuda for array in arrays]
    cuda_workspace = _cuda is not None and isinstance(workspace, (_cuda.Batch, _cuda.Batch32))
    if any(on_cuda) and not (cuda_workspace and all(on_cuda)):
        where = "a CUDA workspace" if cuda_workspace else "a CPU workspace"
        raise ValueError(f"{name}: {where} takes its values all on one device "
                         f"({'CUDA tensors, or host values' if cuda_workspace else 'host values'}); "
                         "nothing is moved between the CPU and CUDA implicitly: move them with "
                         ".to(device) first")
    if not any(on_cuda):
        getattr(workspace, name)(*(_upload_array(torch, workspace, array) for array in arrays),
                                 robots=_upload_robots(robots))
        return
    device = torch.device("cuda", workspace.device_index)
    if any(array.device != device for array in arrays):
        raise ValueError(f"{name}: the values must be on the workspace's device, {device}")
    dtype = torch.float32 if type(workspace).__name__.endswith("32") else torch.float64
    rows = [array.detach().to(dtype=dtype).reshape(array.shape[0], -1).contiguous()
            for array in arrays]
    indices = None if robots is None else torch.as_tensor(robots, dtype=torch.int32, device=device)
    getattr(workspace, f"{name}_cuda")(*rows, robots=indices,
                                       stream=_current_stream_handle(torch, device.index))


def upload_inertias(workspace: Any, mass: Any, com: Any, inertia_com: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own body inertias, with the batch first:
    `mass` is `(batch, num_bodies)`, `com` `(batch, num_bodies, 3)`, and `inertia_com`, about the
    center of mass, `(batch, num_bodies, 3, 3)`. With `robots`, batch is `len(robots)` and the
    other robots keep their values. On a CUDA workspace, CUDA tensors stay on the device: the
    upload is enqueued on the current stream with no host round trip or synchronization (and is
    not checked, like any other CUDA input); host values (NumPy, CPU tensors) are checked and
    uploaded. A CPU workspace takes host values. Run `backward` first for any graph that used
    this workspace."""
    _upload(workspace, "upload_inertias", (mass, com, inertia_com), robots)


def upload_placements(workspace: Any, placements: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own fixed body placements (`Xtree`),
    batch first: `placements` is an `SE3` of shape `(batch, num_bodies)`, a `(batch, num_bodies, 7)`
    tensor/array in `[qw, qx, qy, qz, tx, ty, tz]` order, or a `(batch, num_bodies, 3)`
    translation-only tensor/array (keeping current placement rotations). `robots`, devices, and
    `backward`: see `upload_inertias`."""
    if isinstance(placements, SE3):
        placements = placements.value
    shape = getattr(placements, "shape", None)
    if shape is None:
        placements = np.asarray(placements)
        shape = placements.shape
    if len(shape) != 3 or shape[2] not in (3, 7):
        raise ValueError(
            "upload_placements: placements must be SE3 or have shape "
            f"(batch, num_bodies, 7) or (batch, num_bodies, 3); got {tuple(shape)}")
    name = "upload_translations" if shape[2] == 3 else "upload_placements"
    _upload(workspace, name, (placements,), robots)


def upload_gravity(workspace: Any, gravity: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own gravity, `(batch, 3)`. `robots`, the
    devices and `backward`: see `upload_inertias`."""
    _upload(workspace, "upload_gravity", (gravity,), robots)


def upload_armature(workspace: Any, armature: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own armature, `(batch, nv)`. `robots`, the
    devices and `backward`: see `upload_inertias`. For the same values on all robots, use
    `model.with_armature`, which has no per-robot cost."""
    _upload(workspace, "upload_armature", (armature,), robots)


def upload_damping(workspace: Any, damping: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own damping, `(batch, nv)`. `robots`, the
    devices and `backward`: see `upload_inertias`. For the same values on all robots, use
    `model.with_damping`, which has no per-robot cost."""
    _upload(workspace, "upload_damping", (damping,), robots)


def upload_friction(workspace: Any, friction: Any, velocity_scale: Any, *, robots: Any = None):
    """Give each robot of a `make_workspace` workspace its own joint friction and velocity scale,
    both `(batch, nv)`. `robots`, the devices and `backward`: see `upload_inertias`. For the same
    values on all robots, use `model.with_friction`, which has no per-robot cost."""
    _upload(workspace, "upload_friction", (friction, velocity_scale), robots)


def clear_parameter_overrides(workspace: Any) -> None:
    """Remove all per-robot parameter overrides previously uploaded to a `make_workspace`
    workspace, restoring the model's defaults, and advance its parameter version counter so
    mid-backward mutation checks stay consistent. Run `backward` first for any graph that used
    this workspace."""
    if not hasattr(workspace, "clear_parameter_overrides"):
        raise TypeError(
            "clear_parameter_overrides expects a workspace from make_workspace; "
            f"got {type(workspace).__name__}")
    workspace.clear_parameter_overrides()


def aba(model: Any, q: Any, v: Any, tau: Any, *, external_forces: Any = None, contacts: Any = None,
        contact_forces: Any = None, mass: Any = None, com: Any = None, inertia_com: Any = None,
        inertial_params: Any = None, placements: Any = None, gravity: Any = None,
        armature: Any = None, damping: Any = None, friction: Any = None,
        friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None, tangent_group: "int | None" = None):
    """Forward dynamics: (q, v, tau) -> a. `q` is a `Configuration`, or a plain `(batch, nv)`
    tensor if `model` has no `so3`/`se2`/`se3` joint. It runs on the device of its arguments, which
    must all be on one (CPU or CUDA; see the module docstring). `threads` (CPU,
    0 = PyTorch's own threads, N = a pool of N threads of our own) and `threads_per_block` (CUDA,
    0 = occupancy-based) each only affect their own backend.

    Optional differentiable model parameters (`mass`, `com`, `inertia_com` or `inertial_params`,
    `placements` as `SE3` or 3D link offsets, `gravity`, `armature`, `damping`, `friction`, plus
    optional `friction_velocity`) may be `(batch, ...)` or shared `(...)` tensors; both reverse-mode
    and forward-mode AD (including `tangent_group=k`) are supported.

    `contacts` (an `articulus.ContactSet`) with `contact_forces` ((batch, force_dimension), zero
    when omitted) adds the contact forces: a = M^-1 (tau - h + Jc^T lambda), differentiable in the
    forces as well, forward and reverse mode. `external_forces` ((batch, num_bodies, 6), body-local
    wrenches, moment then force, as `articulus.aba`'s) add sum J_i^T f_i to tau, differentiable as
    well."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_dynamics(
            model, q, v, tau, True, external_forces, contacts, contact_forces,
            mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _dynamics_jvp_group(_require_torch(), "aba", model, q, v, tau, contacts,
                                   contact_forces, external_forces, threads, threads_per_block,
                                   workspace, tangent_group)
    if contacts is not None or external_forces is not None:
        return _contact_dynamics(model, q, v, tau, contacts, contact_forces, True, threads,
                                 threads_per_block, workspace, external_forces)
    return _apply_dynamics(_AbaImpl, model, q, (v, tau), threads, threads_per_block, workspace)


def rnea(model: Any, q: Any, v: Any, a: Any, *, external_forces: Any = None, contacts: Any = None,
         contact_forces: Any = None, mass: Any = None, com: Any = None, inertia_com: Any = None,
         inertial_params: Any = None, placements: Any = None, gravity: Any = None,
         armature: Any = None, damping: Any = None, friction: Any = None,
         friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
         workspace: Any = None, tangent_group: "int | None" = None):
    """Inverse dynamics: (q, v, a) -> tau. `q` is a `Configuration`, or a plain `(batch, nv)`
    tensor if `model` has no `so3`/`se2`/`se3` joint. The device, differentiable model parameters,
    and `threads`/`threads_per_block`: see `aba`. With `contacts` and `contact_forces`:
    tau = M a + h - Jc^T lambda, differentiable in the forces as well, and with `external_forces`
    (body-local wrenches, as `aba`'s) tau - sum J_i^T f_i."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_dynamics(
            model, q, v, a, False, external_forces, contacts, contact_forces,
            mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _dynamics_jvp_group(_require_torch(), "rnea", model, q, v, a, contacts,
                                   contact_forces, external_forces, threads, threads_per_block,
                                   workspace, tangent_group)
    if contacts is not None or external_forces is not None:
        return _contact_dynamics(model, q, v, a, contacts, contact_forces, False, threads,
                                 threads_per_block, workspace, external_forces)
    return _apply_dynamics(_RneaImpl, model, q, (v, a), threads, threads_per_block, workspace)


@_native("step(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, int contacts, "
         "float dt, int model, int spec) -> (Tensor, Tensor)", _STEP)
def _step_native(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """(q_next, v_next); forces are the given contact forces (None without contacts)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            q_next, v_next = _cuda.step_cuda(batch, dt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_next, v_next
    q_next, v_next = _batch.step(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt,
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    return _from_host(q_next, v), _from_host(v_next, v)


@_native("step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, Tensor v_next, "
         "Tensor? q_next_bar, Tensor? v_next_bar, int contacts, float dt, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, v_next, q_next_bar, v_next_bar, contacts, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _step_vjp(q, v, tau, forces, wrenches, v_next, q_next_bar, v_next_bar, contacts, dt, model,
              spec):
    """(q_bar, v_bar, tau_bar, forces_bar), forces_bar (batch, 0) without contacts."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            q_bar, v_bar, tau_bar = _cuda.step_vjp_cuda(
                batch, dt, v_next,
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(), stream=stream)
            forces_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, tau_bar, _optional(forces_bar, v)
    result = _batch.step_vjp(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt, _host_array(v_next),
        q_next_bar=_optional_host(q_next_bar), v_next_bar=_optional_host(v_next_bar),
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    forces_bar = _from_host(result[3], v) if with_contacts else None
    return (*(_from_host(array, v) for array in result[:3]), _optional(forces_bar, v))


def _step_keep_shape(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step_keep`'s outputs; its kept array as `aba_keep`'s."""
    model, spec = _OBJECTS[model], _OBJECTS[spec]
    per_group, width = _batch._aba_factors_layout(spec if not isinstance(spec, int) else model)
    batch, nv = v.shape
    entries = per_group * ((batch + width - 1) // width) + batch * nv + 8 // v.element_size()
    return q.new_empty(q.shape), v.new_empty(v.shape), v.new_empty((entries,))


@_native("step_keep(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, int contacts, "
         "float dt, int model, int spec) -> (Tensor, Tensor, Tensor)", _step_keep_shape)
def _step_keep(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step` on the CPU, also returning what `step_vjp_kept` needs: the factorization of its ABA,
    a, and the workspace's parameter version (read in this op: see `_aba_keep`)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    q_next, v_next, kept = _batch._step_keep_factors(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt,
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    return _from_host(q_next, v), _from_host(v_next, v), _require_torch().from_numpy(kept)


@_native("step_vjp_kept(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor kept, Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, int contacts, "
         "float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, kept, v_next, q_next_bar, v_next_bar, contacts, *rest: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _step_vjp_kept(q, v, tau, forces, wrenches, kept, v_next, q_next_bar, v_next_bar, contacts, dt,
                   model, spec):
    """`step_vjp` on the CPU from what `step_keep` returned for the same inputs (no second ABA)."""
    batch, _ = _contact_call_batch(model, contacts, spec, v)
    result = _batch._step_vjp_from_factors(
        batch, _host_array(q), _host_array(v), _host_array(tau), _host(kept), dt,
        _host_array(v_next), q_next_bar=_optional_host(q_next_bar),
        v_next_bar=_optional_host(v_next_bar), external_forces=_native_wrenches(wrenches),
        contacts=_OBJECTS[contacts], contact_forces=_as_array(forces))
    forces_bar = _from_host(result[3], v) if _OBJECTS[contacts] is not None else None
    return (*(_from_host(array, v) for array in result[:3]), _optional(forces_bar, v))


def _step_keep_cuda_shape(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step_keep_cuda`'s outputs; its kept array as `aba_keep_cuda`'s."""
    torch = _require_torch()
    per_robot = _cuda._aba_kept_entries_cuda(_OBJECTS[model], 1)
    return (q.new_empty(q.shape), v.new_empty(v.shape), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("step_keep_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "int contacts, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         _step_keep_cuda_shape)
def _step_keep_cuda(q, v, tau, forces, wrenches, contacts, dt, model, spec):
    """`step` on CUDA, also returning what `step_vjp_kept_cuda` needs: its ABA's factorization and
    a on the device, and the workspace's parameter version on the host (see `_aba_keep_cuda`)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        kept = v.new_empty((_cuda._aba_kept_entries_cuda(_OBJECTS[model], v.shape[0]),))
        _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
        q_next, v_next = _cuda._step_keep_factors_cuda(batch, dt, kept.data_ptr(), kept.numel(),
                                                       stream=stream)
        version = _require_torch().tensor(batch.parameter_version)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_next, v_next, kept, version


@_native("step_vjp_kept_cuda(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         "Tensor kept, Tensor version, Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, "
         "int contacts, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, kept, version, v_next, q_next_bar, v_next_bar,
         contacts, *rest: (*(v.new_empty(v.shape) for _ in range(3)),
                           v.new_empty(v.shape[0], _force_dimension(contacts))))
def _step_vjp_kept_cuda(q, v, tau, forces, wrenches, kept, version, v_next, q_next_bar,
                        v_next_bar, contacts, dt, model, spec):
    """`step_vjp` on CUDA from what `step_keep_cuda` returned for the same inputs (no second
    ABA)."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(v, version, model, spec)
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    stream = _stream(v)
    try:
        _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
        q_bar, v_bar, tau_bar = _cuda._step_vjp_from_factors_cuda(
            batch, dt, v_next, q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
            v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(), kept=kept.data_ptr(),
            entries=kept.numel(), stream=stream)
        forces_bar = (batch.contact_force_bar_cuda(stream=stream) if _OBJECTS[contacts] is not None
                      else None)
    finally:
        _release_contact_state(batch, attached, stream, wrenches)
    return q_bar, v_bar, tau_bar, _optional(forces_bar, v)


@_native("step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, Tensor dq, "
         "Tensor dv, Tensor dtau, Tensor? dforces, Tensor? dwrenches, int contacts, float dt, "
         "int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape),
                              v.new_empty(v.shape), v.new_empty(v.shape)))
def _step_jvp(q, v, tau, forces, wrenches, dq, dv, dtau, dforces, dwrenches, contacts, dt, model,
              spec):
    """(q_next, v_next, dq_next, dv_next), dq_next tangent-shaped (batch, nv)."""
    batch, attached = _contact_call_batch(model, contacts, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts,
                                  force_tangents=dforces, wrench_tangents=dwrenches, dq=dq, dv=dv,
                                  dtau=dtau)
            q_next, v_next, dq_next, dv_next = _cuda.step_jvp_cuda(batch, dt, stream=stream)
        finally:
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
        return q_next, v_next, dq_next, dv_next
    q_next, v_next, dq_next, dv_next = _batch.step_jvp(
        batch, *(_host_array(tensor) for tensor in (q, v, tau, dq, dv, dtau)), dt,
        external_forces=_native_wrenches(wrenches),
        external_force_tangents=_native_wrenches(dwrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces), contact_force_tangents=_optional_host(dforces))
    return _from_host(q_next, v), _from_host(v_next, v), _from_host(dq_next, v), _from_host(dv_next, v)


@_tracks_parameters
class _StepImpl:
    """step: forces are the given contact forces (None without contacts), wrenches the body-local
    external forces (None without them)."""

    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.dt = _handle(contacts), dt
        # The step keeps its ABA's factorization for the backward (see _step_keep and
        # _step_keep_cuda).
        ctx.kept = ((("step_keep_cuda", "step_vjp_kept_cuda") if q_value.is_cuda
                     else ("step_keep", "step_vjp_kept"))
                    if _caches._KEEP_FORWARD_STATE and any(ctx.needs_input_grad) else None)
        if ctx.kept:
            q_next, v_next, *kept = _caches._call(ctx.kept[0], q_value, v, tau, forces, wrenches,
                                          ctx.contacts, dt, *ctx.native)
        else:
            kept = []
            q_next, v_next = _caches._call("step", q_value, v, tau, forces, wrenches, ctx.contacts, dt,
                                   *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, v_next, *kept)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v):
        q_value, v, tau, forces, wrenches, v_next, *kept = ctx.saved_tensors
        if ctx.kept:
            q_bar, v_bar, tau_bar, forces_bar = _caches._call(
                ctx.kept[1], q_value, v, tau, forces, wrenches, *kept, v_next, grad_carrier,
                grad_v, ctx.contacts, ctx.dt, *ctx.native)
        else:
            q_bar, v_bar, tau_bar, forces_bar = _caches._call(
                "step_vjp", q_value, v, tau, forces, wrenches, v_next, grad_carrier, grad_v,
                ctx.contacts, ctx.dt, *ctx.native)
        wrench_bar = None
        if wrenches is not None and ctx.needs_input_grad[5]:
            wrench_bar = _wrench_cotangent(ctx, q_value, tau_bar, 1.0)
        return (None, q_bar, v_bar, tau_bar, None if forces is None else forces_bar, wrench_bar,
                None, None, None, None)

    @staticmethod
    def jvp(ctx, _q_value, dq, dv, dtau, dforces, dwrenches, *_):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches = ctx.saved_tensors
        _, _, dq_next, dv_next = _caches._call(
            "step_jvp", q_value, v, tau, forces, wrenches, _tangent(torch, dq, v),
            _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, dforces, forces),
            _optional_tangent(torch, dwrenches, wrenches), ctx.contacts, ctx.dt, *ctx.native)
        return None, dq_next, dv_next


def step(model: Any, q: Any, v: Any, tau: Any, dt: float, *, external_forces: Any = None,
         contacts: Any = None, contact_forces: Any = None, mass: Any = None, com: Any = None,
         inertia_com: Any = None, inertial_params: Any = None, placements: Any = None,
         gravity: Any = None, armature: Any = None, damping: Any = None, friction: Any = None,
         friction_velocity: Any = None, threads: int = 0, threads_per_block: int = 0,
         workspace: Any = None, tangent_group: "int | None" = None):
    """One semi-implicit Euler step of the forward dynamics, as one autograd node:
    v_next = v + dt aba(q, v, tau) and q_next = integrate(q, v_next, dt) (the floating base on
    SE(3), every joint on its own group). -> (q_next, v_next): q_next is a `Configuration` when
    `q` is one (`q_next.blocks()` gives its blocks), else a `(batch, nv)` tensor. Differentiable
    in q, v, tau, forces, and optional model parameters (see `aba`), forward and reverse mode."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is None and contact_forces is not None:
        raise ValueError("contact_forces needs contacts=")
    torch = _require_torch()
    dt = _step_dt(dt)
    if (mass is not None or com is not None or inertia_com is not None
            or inertial_params is not None or placements is not None or gravity is not None
            or armature is not None or damping is not None or friction is not None
            or friction_velocity is not None):
        return _param_step(
            model, q, v, tau, dt, external_forces, contacts, contact_forces,
            mass, com, inertia_com, inertial_params, placements, gravity, armature, damping,
            friction, friction_velocity, threads, threads_per_block, workspace, tangent_group)
    if tangent_group > 1:
        return _step_jvp_group(torch, model, q, v, tau, dt, contacts, contact_forces,
                               external_forces, threads, threads_per_block, workspace,
                               tangent_group)
    q_value, q_carrier, spec = _contact_inputs(torch, model, q, v, tau, contacts, threads,
                                               threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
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
        q_next, v_next, dq_next, dv_next = _caches._call(
            "step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal, dq, dv, dtau, df, dw,
            _handle(contacts), dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, q_next), dq_next)
        return _step_result(model, q, q_next, carrier), _forward_ad.make_dual(v_next, dv_next)
    value, carrier, v_next = _get_function(torch, _StepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, model, contacts, dt, spec)
    return _step_result(model, q, value, carrier), v_next


def mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 0, threads_per_block: int = 0,
        workspace: Any = None, tangent_group: "int | None" = None):
    """M(q) @ x, differentiable in both q and x. `q` is a `Configuration`, or a plain
    `(batch, nv)` tensor if `model` has no `so3`/`se2`/`se3` joint. The device and
    `threads`/`threads_per_block`: see `aba`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _matvec_jvp_group(_require_torch(), "mass_matvec", model, q, x, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_dynamics(_MassMatvecImpl, model, q, (x,), threads, threads_per_block, workspace)


def inverse_mass_matvec(model: Any, q: Any, x: Any, *, threads: int = 0,
                        threads_per_block: int = 0,
        workspace: Any = None, tangent_group: "int | None" = None):
    """M(q)^-1 @ x, differentiable in both q and x. `q` is a `Configuration`, or a plain
    `(batch, nv)` tensor if `model` has no `so3`/`se2`/`se3` joint. The device and
    `threads`/`threads_per_block`: see `aba`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _matvec_jvp_group(_require_torch(), "inverse_mass_matvec", model, q, x, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_dynamics(_InverseMassMatvecImpl, model, q, (x,), threads, threads_per_block, workspace)


def _centroidal_momentum_keep_shape(q, v, model, spec):
    """`centroidal_momentum_keep`'s outputs: h, and the kept array of 6 entries per robot and the
    parameter version (8 bytes)."""
    return v.new_empty((v.shape[0], 6)), v.new_empty((v.shape[0] * 6 + 8 // v.element_size(),))


@_native("centroidal_momentum_keep(Tensor q, Tensor v, int model, int spec) -> (Tensor, Tensor)",
         _centroidal_momentum_keep_shape)
def _centroidal_momentum_keep(q, v, model, spec):
    """`centroidal_momentum` on the CPU, also returning what `centroidal_momentum_vjp_kept` needs:
    the center of mass and its velocity, and the parameter version (as `_aba_keep`)."""
    h, kept = _batch._centroidal_momentum_keep_center(_call_workspace(model, spec, v),
                                                      _host_array(q), _host_array(v))
    return _from_host(h, v), _require_torch().from_numpy(kept)


@_native("centroidal_momentum_vjp_kept(Tensor q, Tensor v, Tensor kept, Tensor h_bar, int model, "
         "int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _centroidal_momentum_vjp_kept(q, v, kept, h_bar, model, spec):
    """`centroidal_momentum_vjp` on the CPU from what `centroidal_momentum_keep` returned for the
    same inputs (no composite center or momentum sweeps)."""
    q_bar, v_bar = _batch._centroidal_momentum_vjp_from_center(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host(kept),
        _host_array(h_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v)


def _centroidal_momentum_keep_cuda_shape(q, v, model, spec):
    torch = _require_torch()
    return (v.new_empty((v.shape[0], 6)), v.new_empty((v.shape[0] * 6,)),
            torch.empty((), dtype=torch.int64))


@_native("centroidal_momentum_keep_cuda(Tensor q, Tensor v, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _centroidal_momentum_keep_cuda_shape)
def _centroidal_momentum_keep_cuda(q, v, model, spec):
    """`centroidal_momentum` on CUDA, also returning the center of mass and its velocity on the
    device, and the parameter version on the host (as `_aba_keep_cuda`)."""
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    kept = v.new_empty((v.shape[0] * 6,))
    _upload_state(batch, stream, q, v=v)
    h = _cuda._centroidal_momentum_keep_center_cuda(batch, kept.data_ptr(), kept.numel(),
                                                    stream=stream)
    return h, kept, _require_torch().tensor(batch.parameter_version)


@_native("centroidal_momentum_vjp_kept_cuda(Tensor q, Tensor v, Tensor kept, Tensor version, "
         "Tensor h_bar, int model, int spec) -> (Tensor, Tensor)", _shaped(_NV, _NV))
def _centroidal_momentum_vjp_kept_cuda(q, v, kept, version, h_bar, model, spec):
    """`centroidal_momentum_vjp` on CUDA from what `centroidal_momentum_keep_cuda` returned for the
    same inputs."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(h_bar, version, model, spec)
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    _upload_state(batch, stream, q, v=v)
    return _cuda._centroidal_momentum_vjp_from_center_cuda(
        batch, kept.data_ptr(), kept.numel(), h_bar.contiguous(), stream=stream)


def _centroidal_map_transpose_matvec_keep_shape(q, f, model, spec):
    nv = _OBJECTS[model].nv
    return f.new_empty((f.shape[0], nv)), f.new_empty((f.shape[0] * 6 + 8 // f.element_size(),))


def _centroidal_map_transpose_matvec_vjp_shape(q, f, *rest):
    nv = _OBJECTS[rest[-2]].nv
    return f.new_empty((f.shape[0], nv)), f.new_empty((f.shape[0], 6))


@_native("centroidal_map_transpose_matvec_keep(Tensor q, Tensor f, int model, int spec) "
         "-> (Tensor, Tensor)", _centroidal_map_transpose_matvec_keep_shape)
def _centroidal_map_transpose_matvec_keep(q, f, model, spec):
    """`centroidal_map_transpose_matvec` on the CPU, also returning the center of mass, inverse
    mass, and parameter version."""
    y, kept = _batch._centroidal_map_transpose_matvec_keep_center(
        _call_workspace(model, spec, f), _host_array(q),
        np.ascontiguousarray(_host_array(f)))
    return _from_host(y, f), _require_torch().from_numpy(kept)


@_native("centroidal_map_transpose_matvec_vjp_kept(Tensor q, Tensor f, Tensor kept, Tensor y_bar, "
         "int model, int spec) -> (Tensor, Tensor)", _centroidal_map_transpose_matvec_vjp_shape)
def _centroidal_map_transpose_matvec_vjp_kept(q, f, kept, y_bar, model, spec):
    """`centroidal_map_transpose_matvec_vjp` on the CPU from what
    `centroidal_map_transpose_matvec_keep` returned for the same inputs."""
    q_bar, f_bar = _batch._centroidal_map_transpose_matvec_vjp_from_center(
        _call_workspace(model, spec, f), _host_array(q),
        np.ascontiguousarray(_host_array(f)), _host(kept), _host_array(y_bar))
    return _from_host(q_bar, f), _from_host(f_bar, f)


def _centroidal_map_transpose_matvec_keep_cuda_shape(q, f, model, spec):
    torch = _require_torch()
    nv = _OBJECTS[model].nv
    return (f.new_empty((f.shape[0], nv)), f.new_empty((f.shape[0] * 6,)),
            torch.empty((), dtype=torch.int64))


@_native("centroidal_map_transpose_matvec_keep_cuda(Tensor q, Tensor f, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _centroidal_map_transpose_matvec_keep_cuda_shape)
def _centroidal_map_transpose_matvec_keep_cuda(q, f, model, spec):
    """`centroidal_map_transpose_matvec` on CUDA, also returning the center of mass and inverse
    mass on the device, and the parameter version on the host."""
    batch = _call_workspace(model, spec, f)
    stream = _stream(f)
    kept = f.new_empty((f.shape[0] * 6,))
    _upload_state(batch, stream, q)
    y = _cuda._centroidal_map_transpose_matvec_keep_center_cuda(
        batch, f.contiguous(), kept.data_ptr(), kept.numel(), stream=stream)
    return y, kept, _require_torch().tensor(batch.parameter_version)


@_native("centroidal_map_transpose_matvec_vjp_kept_cuda(Tensor q, Tensor f, Tensor kept, "
         "Tensor version, Tensor y_bar, int model, int spec) -> (Tensor, Tensor)",
         _centroidal_map_transpose_matvec_vjp_shape)
def _centroidal_map_transpose_matvec_vjp_kept_cuda(q, f, kept, version, y_bar, model, spec):
    """`centroidal_map_transpose_matvec_vjp` on CUDA from what
    `centroidal_map_transpose_matvec_keep_cuda` returned for the same inputs."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(y_bar, version, model, spec)
    batch = _call_workspace(model, spec, f)
    stream = _stream(f)
    _upload_state(batch, stream, q, cotangents={"tau_bar": y_bar})
    return _cuda._centroidal_map_transpose_matvec_vjp_from_center_cuda(
        batch, kept.data_ptr(), kept.numel(), f.contiguous(), stream=stream)


def _centroidal_rate_keep_shape(q, v, a, model, spec):
    return v.new_empty((v.shape[0], 6)), v.new_empty((v.shape[0] * 6 + 8 // v.element_size(),))


@_native("centroidal_momentum_time_variation_keep(Tensor q, Tensor v, Tensor a, int model, "
         "int spec) -> (Tensor, Tensor)", _centroidal_rate_keep_shape)
def _centroidal_rate_keep(q, v, a, model, spec):
    """`centroidal_momentum_time_variation` (dh only) on the CPU, also returning (c, dl / M) and
    the parameter version."""
    dh, kept = _batch._centroidal_momentum_time_variation_keep_center(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host_array(a))
    return _from_host(dh, v), _require_torch().from_numpy(kept)


@_native("centroidal_momentum_time_variation_vjp_kept(Tensor q, Tensor v, Tensor a, Tensor kept, "
         "Tensor dh_bar, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _shaped(_NV, _NV, _NV))
def _centroidal_rate_vjp_kept(q, v, a, kept, dh_bar, model, spec):
    """`centroidal_momentum_time_variation_vjp` on the CPU from what
    `centroidal_momentum_time_variation_keep` returned."""
    q_bar, v_bar, a_bar = _batch._centroidal_momentum_time_variation_vjp_from_center(
        _call_workspace(model, spec, v), _host_array(q), _host_array(v), _host_array(a),
        _host(kept), _host_array(dh_bar))
    return _from_host(q_bar, v), _from_host(v_bar, v), _from_host(a_bar, v)


def _centroidal_rate_keep_cuda_shape(q, v, a, model, spec):
    torch = _require_torch()
    per_robot = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], 1) + 6
    return (v.new_empty((v.shape[0], 6)), v.new_empty((per_robot * v.shape[0],)),
            torch.empty((), dtype=torch.int64))


@_native("centroidal_momentum_time_variation_keep_cuda(Tensor q, Tensor v, Tensor a, int model, "
         "int spec) -> (Tensor, Tensor, Tensor)", _centroidal_rate_keep_cuda_shape)
def _centroidal_rate_keep_cuda(q, v, a, model, spec):
    """`centroidal_momentum_time_variation` (dh only) on CUDA, also returning its per-body state
    and (c, dl / M) on the device, and parameter version on the host."""
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    entries = _cuda._rnea_kept_entries_cuda(_OBJECTS[model], v.shape[0]) + v.shape[0] * 6
    kept = v.new_empty((entries,))
    _upload_state(batch, stream, q, v=v, a=a)
    dh = _cuda._centroidal_momentum_time_variation_keep_state_cuda(
        batch, kept.data_ptr(), kept.numel(), stream=stream)
    return dh, kept, _require_torch().tensor(batch.parameter_version)


@_native("centroidal_momentum_time_variation_vjp_kept_cuda(Tensor q, Tensor v, Tensor a, "
         "Tensor kept, Tensor version, Tensor dh_bar, int model, int spec) "
         "-> (Tensor, Tensor, Tensor)", _shaped(_NV, _NV, _NV))
def _centroidal_rate_vjp_kept_cuda(q, v, a, kept, version, dh_bar, model, spec):
    """`centroidal_momentum_time_variation_vjp` on CUDA from what
    `centroidal_momentum_time_variation_keep_cuda` returned."""
    if not isinstance(_OBJECTS[spec], int):
        _checked_parameters(dh_bar, version, model, spec)
    batch = _call_workspace(model, spec, v)
    stream = _stream(v)
    _upload_state(batch, stream, q, v=v, a=a)
    return _cuda._centroidal_momentum_time_variation_vjp_from_state_cuda(
        batch, kept.data_ptr(), kept.numel(), dh_bar.contiguous(), stream=stream)


# ---- dense derivatives and the centroidal map ---------------------------------------------------
@_native("coriolis_matrix(Tensor q, Tensor v, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv", "nv")))
def _coriolis_matrix(q, v, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        _upload_state(batch, stream, q, v=v)
        result = _cuda.coriolis_matrix_cuda(batch, stream=stream)
    else:
        result = _from_host(_batch.coriolis_matrix(batch, _host_array(q),
                                                                _host_array(v)), q)
    return result.reshape(q.shape[0], v.shape[1], v.shape[1])


@_native("coriolis_matrix_vjp(Tensor q, Tensor v, Tensor bar, int model, int spec) "
         "-> (Tensor, Tensor)", _model_shaped(3, _rows("nv"), _rows("nv")))
def _coriolis_matrix_vjp(q, v, bar, model, spec):
    return _dense_native(q, model, spec, "coriolis_matrix_vjp", v=v, bar=bar)


@_native("coriolis_matrix_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, int model, int spec) "
         "-> (Tensor, Tensor)", _model_shaped(4, _rows("nv", "nv"), _rows("nv", "nv")))
def _coriolis_matrix_jvp(q, v, dq, dv, model, spec):
    value, tangent = _dense_native(q, model, spec, "coriolis_matrix_jvp", v=v, dq=dq, dv=dv)
    shape = (q.shape[0], v.shape[1], v.shape[1])
    return value.reshape(shape), tangent.reshape(shape)


@_native("centroidal_map(Tensor q, Tensor? v, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv", 6)))
def _centroidal_map(q, v, model, spec):
    """A_G, or with `v` dA_G(q, v), as (batch, nv, 6): the native columns."""
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        if v is None:
            _upload_state(batch, stream, q)
            values = _cuda.centroidal_map_cuda(batch, stream=stream)
        else:
            _upload_state(batch, stream, q, v=v)
            values = _cuda.centroidal_map_time_variation_cuda(batch, stream=stream)
    elif v is None:
        values = _from_host(_batch.centroidal_map(batch, _host_array(q)), q)
    else:
        values = _from_host(_batch.centroidal_map_time_variation(
            batch, _host_array(q), np.ascontiguousarray(_host_array(v))), q)
    return values.reshape(q.shape[0], -1, 6)


@_native("centroidal_map_vjp(Tensor q, Tensor bar, int model, int spec) -> Tensor",
         _model_shaped(2, _rows("nv")))
def _centroidal_map_vjp(q, bar, model, spec):
    return _dense_native(q, model, spec, "centroidal_map_vjp", bar=bar)


@_native("centroidal_map_time_variation_vjp(Tensor q, Tensor v, Tensor bar, int model, int spec) "
         "-> (Tensor, Tensor)", _model_shaped(3, _rows("nv"), _rows("nv")))
def _centroidal_map_time_variation_vjp(q, v, bar, model, spec):
    return _dense_native(q, model, spec, "centroidal_map_time_variation_vjp", v=v, bar=bar)


@_native("centroidal_map_jvp(Tensor q, Tensor dq, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(2, _rows("nv", 6), _rows("nv", 6)))
def _centroidal_map_jvp(q, dq, model, spec):
    value, tangent = _dense_native(q, model, spec, "centroidal_map_jvp", dq=dq)
    shape = (q.shape[0], -1, 6)
    return value.reshape(shape), tangent.reshape(shape)


@_native("centroidal_map_time_variation_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, int model, "
         "int spec) -> (Tensor, Tensor)", _model_shaped(4, _rows("nv", 6), _rows("nv", 6)))
def _centroidal_map_time_variation_jvp(q, v, dq, dv, model, spec):
    value, rate = _dense_native(q, model, spec, "centroidal_map_time_variation_jvp", v=v,
                                dq=dq, dv=dv)
    shape = (q.shape[0], -1, 6)
    return value.reshape(shape), rate.reshape(shape)


_MAP_STATE = (_rows("nv", 6), _rows(6, 6), _rows(6))


def _map_state(q, values):
    """(A_G, I_G, h) as (batch, nv, 6), (batch, 6, 6) and (batch, 6) from the native arrays."""
    if not q.is_cuda:
        values = tuple(_from_host(value, q) for value in values)
    A, inertia, momentum = values
    return A.reshape(q.shape[0], -1, 6), inertia.reshape(q.shape[0], 6, 6), momentum


@_native("centroidal_map_state(Tensor q, Tensor v, int model, int spec) -> (Tensor, Tensor, Tensor)",
         _model_shaped(2, *_MAP_STATE))
def _centroidal_map_state(q, v, model, spec):
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        return _map_state(q, _batch.centroidal_map(
            batch, _host_array(q), np.ascontiguousarray(_host_array(v))))
    stream = _stream(q)
    _upload_state(batch, stream, q, v=v)
    return _map_state(q, _cuda.centroidal_map_cuda(batch, velocity=True, stream=stream))


@_native("centroidal_map_state_vjp(Tensor q, Tensor v, Tensor map_bar, Tensor inertia_bar, "
         "Tensor momentum_bar, int model, int spec) -> (Tensor, Tensor)",
         _model_shaped(5, _rows("nv"), _rows("nv")))
def _centroidal_map_state_vjp(q, v, map_bar, inertia_bar, momentum_bar, model, spec):
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        q_bar, v_bar = _batch.centroidal_map_vjp(
            batch, _host_array(q), _columns_bar(_host_array(map_bar.contiguous()), 6),
            _host_array(v), inertia_bar=_host(inertia_bar.contiguous()).reshape(-1, 6, 6),
            momentum_bar=_host_array(momentum_bar.contiguous()))
        return _from_host(q_bar, q), _from_host(v_bar, q)
    stream = _stream(q)
    _upload_state(batch, stream, q, v=v)
    return _cuda.centroidal_map_vjp_cuda(batch, map_bar.contiguous(),
                                         inertia_bar=inertia_bar.contiguous(),
                                         momentum_bar=momentum_bar.contiguous(), stream=stream)


@_native("centroidal_map_state_jvp(Tensor q, Tensor v, Tensor dq, Tensor dv, int model, int spec) "
         "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         _model_shaped(4, *_MAP_STATE, *_MAP_STATE))
def _centroidal_map_state_jvp(q, v, dq, dv, model, spec):
    batch = _call_workspace(model, spec, q)
    if not q.is_cuda:
        primal, tangent = _batch.centroidal_map_jvp(
            batch, _host_array(q), *[np.ascontiguousarray(_host_array(value))
                                     for value in (dq, v, dv)])
        return (*_map_state(q, primal), *_map_state(q, tangent))
    stream = _stream(q)
    _upload_state(batch, stream, q, v=v, tangents={"dq": dq, "dv": dv})
    primal, tangent = _cuda.centroidal_map_jvp_cuda(batch, velocity=True, stream=stream)
    return (*_map_state(q, primal), *_map_state(q, tangent))


class _Runner:
    """`run(name, **arrays)`: the native product `name` at a call's configuration `q`, with the
    call's handles. `_out` sends the result to the pending out= of the public call on CUDA."""

    __slots__ = ("ctx", "q")

    def __init__(self, ctx: Any, q: Any):
        self.ctx, self.q = ctx, q

    def __call__(self, name: str, _out: bool = False, **arrays: Any) -> Any:
        coordinates, vectors, _ = _PRODUCT_ARGUMENTS[name]
        return _caches._call(name, self.q, *(arrays[key] for key in coordinates + vectors),
                     *self.ctx.native, _out)

    def native(self, name: str, *args: Any) -> Any:
        """Any other native at this configuration: `name(q, *args, model, spec)`."""
        return _caches._call(name, self.q, *args, *self.ctx.native)


def _product_impl(name: str, inputs: "tuple[tuple[str, int], ...]", primal, cotangent, tangent,
                  fused=None):
    """A differentiable op from its closed forms. `apply` takes (q_value, q_carrier, *inputs, model,
    spec), on either device; q_value is what the algorithms read and q_carrier what the gradient
    goes to, as for the other dynamics ops. `primal(run, **inputs)`, `cotangent(run, grad,
    **inputs)` and `tangent(run, dq, tangents, **inputs)` call the native products through
    `run(name, **arrays)` (a `_Runner`), which already holds the configuration. A primal that
    returns a tuple gets a tuple of gradients in `cotangent`, and `tangent` returns one too.
    `fused(run, dq, tangents, **inputs)`, when given, is (primal, tangent) from one native call,
    which forward mode alone runs instead of the Function (see `_apply_product`)."""
    names = tuple(key for key, _ in inputs)

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            values, (model, spec) = rest[:len(names)], rest[len(names):]
            ctx.nv = _model_layout(model).nv
            _bind(ctx, model, spec)
            ctx.save_for_forward(q_value, *values)
            # As for the dynamics ops: where the product has one, its forward keeps what its
            # backward needs (see _KEPT_NATIVES).
            ctx.kept = (_KEPT_NATIVES.get((name, q_value.is_cuda))
                        if _caches._KEEP_FORWARD_STATE and any(ctx.needs_input_grad) else None)
            if ctx.kept:
                result, *kept = _caches._call(ctx.kept[0], q_value, *values, *ctx.native)
                ctx.save_for_backward(q_value, *values, *kept)
                return result
            ctx.save_for_backward(q_value, *values)
            return primal(_Runner(ctx, q_value), **dict(zip(names, values)))

        @staticmethod
        def backward(ctx, *grads):
            if ctx.kept:
                bars = _caches._call(ctx.kept[1], *ctx.saved_tensors, grads[0].detach(), *ctx.native)
                bars = bars if isinstance(bars, tuple) else (bars,)
                return (None, *bars, None, None)
            q_value, *saved = ctx.saved_tensors
            grad = grads[0].detach() if len(grads) == 1 else tuple(g.detach() for g in grads)
            bars = cotangent(_Runner(ctx, q_value), grad, **dict(zip(names, saved)))
            return (None, *bars, None, None)

        @staticmethod
        def jvp(ctx, _q_value, dq, *rest):
            torch = _require_torch()
            q_value, *saved = ctx.saved_tensors
            dq = q_value.new_zeros(q_value.shape[0], ctx.nv) if dq is None else dq
            tangents = {key: torch.zeros_like(value) if given is None else given
                        for key, value, given in zip(names, saved, rest)}
            return tangent(_Runner(ctx, q_value), dq, tangents, **dict(zip(names, saved)))

    if fused is not None:
        Impl.fused_jvp = staticmethod(fused)
    Impl.__name__ = f"_{name}_ProductImpl"
    return Impl


def _apply_product(impl, model, q, inputs, threads, threads_per_block, workspace):
    """A product op on the device of q, with `inputs` as (tensor, name, last dimension) triples; the
    CPU's `threads` or CUDA's `threads_per_block`, or the caller's own `workspace`."""
    torch = _require_torch()
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    for value, name, dimension in inputs:
        _check_state(torch, value, name, nv if dimension == "nv" else dimension, q_value)
    if workspace is not None:
        spec = workspace
    else:
        spec = threads_per_block if q_value.is_cuda else threads
    values = [value for value, _, _ in inputs]
    fused = getattr(impl, "fused_jvp", None)
    unpacked = fused and _forward_only(torch, q_carrier, values)
    if unpacked:
        dq, *tangents = _tangents(torch, unpacked)
        run = _Runner(_Handles((_handle(model), _handle(spec))),
                      _forward_ad.unpack_dual(q_value).primal)
        names = [name for _, name, _ in inputs]
        value, tangent = fused(run, dq, dict(zip(names, tangents)),
                               **{name: x.primal for name, x in zip(names, unpacked[1:])})
        if isinstance(value, tuple):
            return tuple(_forward_ad.make_dual(v, t) for v, t in zip(value, tangent))
        return _forward_ad.make_dual(value, tangent)
    return _get_function(torch, impl).apply(q_value, q_carrier, *values, model, spec)


class _Handles:
    """A `_Runner`'s context outside a Function: only the call's handles."""

    __slots__ = ("native",)

    def __init__(self, native: tuple):
        self.native = native


def _matvec_impl(name, inputs, primal_name, vjp_name, jvp_name, primal_index, vjp_indices, jvp_index,
                 bar_key, renames=None):
    """A product whose native functions take the same inputs for the primal, tangent and cotangent."""
    renames = renames or {}
    tangent_of = {"v": "dv", "x": "dx", "a": "da", "f": "df"}

    def rename(arrays):
        return {renames.get(key, key): value for key, value in arrays.items()}

    def pick(result, index):
        return result if index is None else result[index]

    def primal(run, **values):
        return pick(run(primal_name, _out=primal_index is None, **rename(values)), primal_index)

    def cotangent(run, grad, **values):
        result = run(vjp_name, **rename(values), **{bar_key: grad})
        return [result[index] for index in vjp_indices]

    def tangent(run, dq, tangents, **values):
        directions = {tangent_of[renames.get(key, key)]: given for key, given in tangents.items()}
        return run(jvp_name, **rename(values), dq=dq, **directions)[jvp_index]

    # A JVP native returning (primal, tangent) gives forward mode both at once.
    fused = None
    if ((primal_index is None or jvp_name == "centroidal_momentum_time_variation_jvp")
            and jvp_index == 1 and len(_PRODUCT_ARGUMENTS[jvp_name][2]) == 2):
        def fused(run, dq, tangents, **values):
            directions = {tangent_of[renames.get(key, key)]: given
                          for key, given in tangents.items()}
            return tuple(run(jvp_name, **rename(values), dq=dq, **directions))

    return _product_impl(name, inputs, primal, cotangent, tangent, fused)


_NonlinearEffectsImpl = _matvec_impl(
    "nonlinear_effects", (("v", 0),), "nonlinear_effects", "nonlinear_effects_vjp",
    "nonlinear_effects_jvp", None, (1, 2), 1, "y_bar")


_GeneralizedGravityImpl = _matvec_impl(
    "generalized_gravity", (), "generalized_gravity", "generalized_gravity_vjp",
    "generalized_gravity_jvp", None, (1,), 1, "y_bar")


def _energy_impl(value_name: str, vjp_name: str, inputs: "tuple[tuple[str, int], ...]"):
    """A per-robot energy `(batch,)`: value-only when no gradient is needed (or when forward-state
    saving is off), and a single `*_vjp` call saving its gradients for backward when gradients are
    requested and `_caches._KEEP_FORWARD_STATE` is enabled."""
    names = tuple(key for key, _ in inputs)

    @_tracks_parameters
    class Impl:
        @staticmethod
        def forward(ctx, q_value, q_carrier, *rest):
            values, (model, spec) = rest[:len(names)], rest[len(names):]
            ctx.nv = _model_layout(model).nv
            _bind(ctx, model, spec)
            ctx.save_for_forward(q_value, *values)
            run = _Runner(ctx, q_value)
            ctx.saved_grads = _caches._KEEP_FORWARD_STATE and any(ctx.needs_input_grad)
            if ctx.saved_grads:
                energy, *parts = run(vjp_name, **dict(zip(names, values)))
                ctx.save_for_backward(*parts)
                return energy.reshape(-1)
            ctx.save_for_backward(q_value, *values)
            return run(value_name, **dict(zip(names, values))).reshape(-1)

        @staticmethod
        def backward(ctx, grad):
            scale = grad.detach().reshape(-1, 1)
            if ctx.saved_grads:
                bars = [part * scale for part in ctx.saved_tensors]
            else:
                q_value, *saved = ctx.saved_tensors
                parts = _Runner(ctx, q_value)(vjp_name, **dict(zip(names, saved)))[1:]
                bars = [part * scale for part in parts]
            return (None, *bars, None, None)

        @staticmethod
        def jvp(ctx, _q_value, dq, *rest):
            torch = _require_torch()
            q_value, *saved = ctx.saved_tensors
            dq = q_value.new_zeros(q_value.shape[0], ctx.nv) if dq is None else dq
            tangents = {key: torch.zeros_like(value) if given is None else given
                        for key, value, given in zip(names, saved, rest)}
            gradients = _Runner(ctx, q_value)(vjp_name, **dict(zip(names, saved)))
            result = (gradients[1] * dq).sum(dim=1)
            for key, part in zip(names, gradients[2:]):
                if tangents.get(key) is not None:
                    result = result + (part * tangents[key]).sum(dim=1)
            return result

        @staticmethod
        def fused_jvp(run, dq, tangents, **values):
            gradients = run(vjp_name, **values)
            result = (gradients[1] * dq).sum(dim=1)
            for key, part in zip(names, gradients[2:]):
                if tangents.get(key) is not None:
                    result = result + (part * tangents[key]).sum(dim=1)
            return gradients[0].reshape(-1), result

    Impl.__name__ = f"_{value_name}_EnergyImpl"
    return Impl


_PotentialEnergyImpl = _energy_impl("potential_energy", "potential_energy_vjp", ())


_KineticEnergyImpl = _energy_impl("kinetic_energy", "kinetic_energy_vjp", (("v", 0),))


_CoriolisMatvecImpl = _matvec_impl(
    "coriolis_matvec", (("v", 0), ("x", 0)), "coriolis_matvec", "coriolis_matvec_vjp",
    "coriolis_matvec_jvp", None, (1, 2, 3), 1, "y_bar")


_CoriolisTransposeMatvecImpl = _matvec_impl(
    "coriolis_transpose_matvec", (("v", 0), ("x", 0)), "coriolis_transpose_matvec",
    "coriolis_transpose_matvec_vjp", "coriolis_transpose_matvec_jvp", None, (1, 2, 3), 1, "y_bar")


_CentroidalMomentumImpl = _matvec_impl(
    "centroidal_momentum", (("v", 0),), "centroidal_momentum", "centroidal_momentum_vjp",
    "centroidal_momentum_jvp", None, (0, 1), 1, "h_bar")


_CentroidalMapMatvecImpl = _matvec_impl(
    "centroidal_map_matvec", (("x", 0),), "centroidal_map_matvec", "centroidal_map_matvec_vjp",
    "centroidal_map_matvec_jvp", None, (0, 1), 1, "h_bar")


_CentroidalMapTransposeMatvecImpl = _matvec_impl(
    "centroidal_map_transpose_matvec", (("f", 0),), "centroidal_map_transpose_matvec",
    "centroidal_map_transpose_matvec_vjp", "centroidal_map_transpose_matvec_jvp", None, (1, 2), 1,
    "y_bar")


_CentroidalMomentumTimeVariationImpl = _matvec_impl(
    "centroidal_momentum_time_variation", (("v", 0), ("a", 0)), "centroidal_momentum_time_variation",
    "centroidal_momentum_time_variation_vjp", "centroidal_momentum_time_variation_jvp", 1, (0, 1, 2),
    1, "dh_bar")


_CentroidalMapRateMatvecImpl = _matvec_impl(
    "centroidal_map_time_variation_matvec", (("v", 0), ("x", 0)),
    "centroidal_map_time_variation_matvec", "centroidal_map_time_variation_matvec_vjp",
    "centroidal_map_time_variation_matvec_jvp", None, (0, 1, 2), 1, "h_bar")


_CentroidalMapRateTransposeMatvecImpl = _matvec_impl(
    "centroidal_map_time_variation_transpose_matvec", (("v", 0), ("f", 0)),
    "centroidal_map_time_variation_transpose_matvec",
    "centroidal_map_time_variation_transpose_matvec_vjp",
    "centroidal_map_time_variation_transpose_matvec_jvp", None, (1, 2, 3), 1, "y_bar")


def _coriolis_matrix_primal(run, v):
    return run.native("coriolis_matrix", v)


def _coriolis_matrix_cotangent(run, grad, v):
    return list(run.native("coriolis_matrix_vjp", v, grad.reshape(grad.shape[0], -1)))


def _coriolis_matrix_tangent(run, dq, tangents, v):
    return run.native("coriolis_matrix_jvp", v, dq, tangents["v"])[1]


def _coriolis_matrix_fused(run, dq, tangents, v):
    return run.native("coriolis_matrix_jvp", v, dq, tangents["v"])


def _map_primal(run, rate):
    """A_G, or with `rate` dA_G(q, rate), as (batch, 6, nv)."""
    return run.native("centroidal_map", rate).transpose(1, 2).contiguous()


def _map_bar(grad):
    """A (batch, 6, nv) gradient as the native (batch, nv * 6) array, columns contiguous."""
    return grad.transpose(1, 2).reshape(grad.shape[0], -1)


def _centroidal_map_cotangent(run, grad):
    return [run.native("centroidal_map_vjp", _map_bar(grad))]


def _centroidal_map_rate_cotangent(run, grad, v):
    return list(run.native("centroidal_map_time_variation_vjp", v, _map_bar(grad)))


def _centroidal_map_rate_tangent(run, dq, tangents, v):
    rate = run.native("centroidal_map_time_variation_jvp", v, dq, tangents["v"])[1]
    return rate.transpose(1, 2).contiguous()


def _centroidal_map_rate_fused(run, dq, tangents, v):
    value, rate = run.native("centroidal_map_time_variation_jvp", v, dq, tangents["v"])
    return value.transpose(1, 2).contiguous(), rate.transpose(1, 2).contiguous()


def _centroidal_map_fused(run, dq, tangents):
    value, tangent = run.native("centroidal_map_jvp", dq)
    return value.transpose(1, 2).contiguous(), tangent.transpose(1, 2).contiguous()


_CoriolisMatrixImpl = _product_impl(
    "coriolis_matrix", (("v", 0),), _coriolis_matrix_primal, _coriolis_matrix_cotangent,
    _coriolis_matrix_tangent, _coriolis_matrix_fused)


_CentroidalMapImpl = _product_impl(
    "centroidal_map", (), lambda run: _map_primal(run, None), _centroidal_map_cotangent,
    lambda run, dq, tangents: _map_primal(run, dq), _centroidal_map_fused)


_CentroidalMapRateImpl = _product_impl(
    "centroidal_map_time_variation", (("v", 0),), lambda run, v: _map_primal(run, v),
    _centroidal_map_rate_cotangent, _centroidal_map_rate_tangent, _centroidal_map_rate_fused)


def _centroidal_state_primal(run, v):
    A, inertia, momentum = run.native("centroidal_map_state", v)
    return A.transpose(1, 2).contiguous(), inertia, momentum


def _centroidal_state_cotangent(run, grads, v):
    map_bar, inertia_bar, momentum_bar = grads
    return list(run.native("centroidal_map_state_vjp", v, _map_bar(map_bar),
                           inertia_bar.reshape(inertia_bar.shape[0], 36), momentum_bar))


def _centroidal_state_tangent(run, dq, tangents, v):
    _, _, _, dA, dinertia, dmomentum = run.native("centroidal_map_state_jvp", v, dq, tangents["v"])
    return dA.transpose(1, 2).contiguous(), dinertia, dmomentum


def _centroidal_state_fused(run, dq, tangents, v):
    A, inertia, momentum, dA, dinertia, dmomentum = run.native(
        "centroidal_map_state_jvp", v, dq, tangents["v"])
    return ((A.transpose(1, 2).contiguous(), inertia, momentum),
            (dA.transpose(1, 2).contiguous(), dinertia, dmomentum))


_CentroidalMapStateImpl = _product_impl(
    "centroidal_map_state", (("v", 0),), _centroidal_state_primal, _centroidal_state_cotangent,
    _centroidal_state_tangent, _centroidal_state_fused)


def nonlinear_effects(model: Any, q: Any, v: Any, *, external_forces: Any = None,
                      contacts: Any = None, contact_forces: Any = None, threads: int = 0,
                      threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """`rnea(model, q, v, 0)` without a tensor of zeros: C(q, v) v + g(q), with damping and friction
    if the model or workspace has them, `(batch, nv)`, differentiable in `q` and `v` through RNEA's
    closed forms. `q`, devices and `workspace`: see `rnea`. `external_forces`, `contacts` and
    `contact_forces` are `rnea`'s, and differentiable as there."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if contacts is not None or external_forces is not None or contact_forces is not None:
        torch = _require_torch()
        return rnea(model, q, v, torch.zeros_like(v), external_forces=external_forces,
                    contacts=contacts, contact_forces=contact_forces, threads=threads,
                    threads_per_block=threads_per_block, workspace=workspace,
                    tangent_group=tangent_group)
    if tangent_group > 1:
        return _nonlinear_effects_jvp_group(_require_torch(), model, q, v, threads,
                                            threads_per_block, workspace, tangent_group)
    return _apply_product(_NonlinearEffectsImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def generalized_gravity(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                        workspace: Any = None, tangent_group: "int | None" = None):
    """g(q) `(batch, nv)`, the torque that balances gravity, with each robot's gravity and masses in
    a `workspace` that has them; one pass, as are its derivatives. `q`, devices and `workspace`: see
    `rnea`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _generalized_gravity_jvp_group(_require_torch(), model, q, threads,
                                              threads_per_block, workspace, tangent_group)
    return _apply_product(_GeneralizedGravityImpl, model, q, [], threads, threads_per_block,
                          workspace)


def _energy_jvp_group(torch, op, model, q, v, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for potential_energy / kinetic_energy via 1 VJP on B robots + batched dot."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    if v is not None:
        _check_state(torch, v, "v", nv, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    vals = () if v is None else (v,)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, vals, op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = None if v is None else _lead_primal(unpacked[1].primal, count)
    B = q_primal.shape[0]
    m_h, s_h = _handle(model), _handle(spec)
    if op == "potential_energy":
        e, q_bar = _caches._call("potential_energy_vjp", q_primal, m_h, s_h, False)
        e_exp = e.repeat_interleave(count, dim=0)
        if all_none:
            return e_exp
        dq = _group_tangent(torch, unpacked[0])
        de = (q_bar.unsqueeze(1) * dq.reshape(B, count, nv)).sum(dim=-1).reshape(B * count)
        return _forward_ad.make_dual(e_exp, de)
    e, q_bar, v_bar = _caches._call("kinetic_energy_vjp", q_primal, v_primal, m_h, s_h, False)
    e_exp = e.repeat_interleave(count, dim=0)
    if all_none:
        return e_exp
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    de = (q_bar.unsqueeze(1) * dq.reshape(B, count, nv)
          + v_bar.unsqueeze(1) * dv.reshape(B, count, nv)).sum(dim=-1).reshape(B * count)
    return _forward_ad.make_dual(e_exp, de)


def _product_jvp_group(torch, op, model, q, inputs, threads, threads_per_block, workspace, count):
    """Multi-tangent JVP for all 8 Coriolis & centroidal matvec products (CPU SIMD & CUDA)."""
    q_value, q_carrier = _resolve_q(model, q)
    nv = _model_layout(model).nv
    for tensor, name, dim in inputs:
        _check_state(torch, tensor, name, nv if dim == "nv" else dim, q_value)
    spec = workspace if workspace is not None else (threads_per_block if q_value.is_cuda else threads)
    vals = tuple(t for t, _, _ in inputs)
    unpacked, all_none = _tangent_group_unpack(torch, count, q_carrier, vals, op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    primals = [_lead_primal(u.primal, count) for u in unpacked[1:]]
    if all_none:
        q_lead = _step_result(model, q, q_primal, _lead_primal(unpacked[0].primal, count))
        fn = globals()[op]
        y = fn(model, q_lead, *primals, threads=threads, threads_per_block=threads_per_block,
               workspace=workspace, tangent_group=1)
        return y.repeat_interleave(count, dim=0)
    dq = _group_tangent(torch, unpacked[0])
    tangs = [_group_tangent(torch, u) for u in unpacked[1:]]
    batch = _call_workspace(_handle(model), _handle(spec), q_primal)
    if q_primal.is_cuda:
        stream = _stream(q_primal)
        if op in ("coriolis_matvec", "coriolis_transpose_matvec"):
            v_p, x_p = primals
            dv, dx = tangs
            dy = torch.empty_like(dq)
            _upload_state(batch, stream, q_primal, v=v_p, a=x_p)
            fn_cu = (_cuda.coriolis_matvec_jvp_group_cuda if op == "coriolis_matvec"
                     else _cuda.coriolis_transpose_matvec_jvp_group_cuda)
            y = fn_cu(batch, count, dq, dv, dx, dy, stream=stream)
        elif op == "centroidal_momentum":
            v_p, = primals
            dv, = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, v=v_p)
            y = _cuda.centroidal_momentum_jvp_group_cuda(batch, count, dq, dv, dy, stream=stream)
        elif op == "centroidal_map_matvec":
            x_p, = primals
            dx, = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, a=x_p)
            y = _cuda.centroidal_map_matvec_jvp_group_cuda(batch, count, dq, dx, dy, stream=stream)
        elif op == "centroidal_map_transpose_matvec":
            f_p, = primals
            df, = tangs
            dy = torch.empty_like(dq)
            _upload_state(batch, stream, q_primal)
            y = _cuda.centroidal_map_transpose_matvec_jvp_group_cuda(
                batch, count, f_p, dq, df, dy, stream=stream)
        elif op == "centroidal_momentum_time_variation":
            v_p, a_p = primals
            dv, da = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, v=v_p, a=a_p)
            y = _cuda.centroidal_momentum_time_variation_jvp_group_cuda(
                batch, count, dq, dv, da, dy, stream=stream)
        elif op == "centroidal_map_time_variation_matvec":
            v_p, x_p = primals
            dv, dx = tangs
            dy = dq.new_empty(dq.shape[0], 6)
            _upload_state(batch, stream, q_primal, v=v_p, a=x_p)
            y = _cuda.centroidal_map_time_variation_matvec_jvp_group_cuda(
                batch, count, dq, dv, dx, dy, stream=stream)
        else:
            v_p, f_p = primals
            dv, df = tangs
            dy = torch.empty_like(dq)
            _upload_state(batch, stream, q_primal, v=v_p)
            y = _cuda.centroidal_map_time_variation_transpose_matvec_jvp_group_cuda(
                batch, count, f_p, dq, dv, df, dy, stream=stream)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    if op == "centroidal_map_transpose_matvec":
        f_p, = primals
        df, = tangs
        y_h, dy_h = _batch.centroidal_map_transpose_matvec_jvp(
            batch, _host_array(q_primal), _host_array(dq), _host_array(f_p), _host_array(df),
            tangent_group=count)
    elif op == "centroidal_map_time_variation_transpose_matvec":
        v_p, f_p = primals
        dv, df = tangs
        y_h, dy_h = _batch.centroidal_map_time_variation_transpose_matvec_jvp(
            batch, _host_array(q_primal), _host_array(v_p), _host_array(dq), _host_array(dv),
            _host_array(f_p), _host_array(df), tangent_group=count)
    else:
        fn_cpu = getattr(_batch, f"{op}_jvp")
        y_h, dy_h = fn_cpu(
            batch, _host_array(q_primal), *(_host_array(t) for t in primals),
            _host_array(dq), *(_host_array(t) for t in tangs), tangent_group=count)
    return _forward_ad.make_dual(_from_host(y_h, q_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy_h, q_primal))


def potential_energy(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                     workspace: Any = None, tangent_group: "int | None" = None):
    """V(q) = -M g . c(q) `(batch,)`, whose gradient is `generalized_gravity`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _energy_jvp_group(_require_torch(), "potential_energy", model, q, None, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_product(_PotentialEnergyImpl, model, q, [], threads, threads_per_block,
                          workspace)


def kinetic_energy(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                   workspace: Any = None, tangent_group: "int | None" = None):
    """T(q, v) = 1/2 v^T M(q) v `(batch,)`, armature included, differentiable in `q` (at fixed joint
    velocities) and `v` (M v) in one pass each way."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _energy_jvp_group(_require_torch(), "kinetic_energy", model, q, v, threads,
                                 threads_per_block, workspace, tangent_group)
    return _apply_product(_KineticEnergyImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def coriolis_matrix(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                    workspace: Any = None, tangent_group: "int | None" = None):
    """The Coriolis matrix `(batch, nv, nv)`, with dM/dt - 2C skew-symmetric. Both derivative modes
    are one forward and one backward pass of the dense assembly; a loss that needs only C x is still
    cheaper through `coriolis_matvec`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        torch = _require_torch()
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        _check_state(torch, v, "v", nv, q_value)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v,), "coriolis_matrix")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            C = coriolis_matrix(model, q_lead, v_primal, threads=threads,
                                threads_per_block=threads_per_block, workspace=workspace,
                                tangent_group=1)
            return C.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            C, dC = _batch.coriolis_matrix_jvp(
                batch, _host_array(q_primal), _host_array(v_primal), _host_array(dq),
                _host_array(dv), tangent_group=tangent_group)
            C, dC = _from_host(C, q_primal), _from_host(dC, q_primal)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal, v=v_primal)
            C, dC = _cuda.coriolis_matrix_jvp_group_cuda(
                batch, dq.contiguous(), dv.contiguous(), tangent_group, stream=stream)
            C = C.reshape(q_primal.shape[0], nv, nv)
            dC = dC.reshape(dq.shape[0], nv, nv)
        return _forward_ad.make_dual(C.repeat_interleave(tangent_group, dim=0), dC)
    return _apply_product(_CoriolisMatrixImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def coriolis_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                    threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """C(q, v) x `(batch, nv)` without forming C, differentiable in `q`, `v` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "coriolis_matvec", model, q,
                                  [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CoriolisMatvecImpl, model, q, [(v, "v", "nv"), (x, "x", "nv")],
                          threads, threads_per_block, workspace)


def coriolis_transpose_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                              threads_per_block: int = 0, workspace: Any = None,
                              tangent_group: "int | None" = None):
    """C(q, v)^T x `(batch, nv)` without forming C, differentiable in `q`, `v` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "coriolis_transpose_matvec", model, q,
                                  [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CoriolisTransposeMatvecImpl, model, q,
                          [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                          workspace)


def centroidal_momentum(model: Any, q: Any, v: Any, *, threads: int = 0, threads_per_block: int = 0,
                        workspace: Any = None, tangent_group: "int | None" = None):
    """The momentum about the center of mass in world axes, `(batch, 6)`, angular first,
    differentiable in `q` and `v`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_momentum", model, q,
                                  [(v, "v", "nv")], threads, threads_per_block, workspace,
                                  tangent_group)
    return _apply_product(_CentroidalMomentumImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_momentum_time_variation(model: Any, q: Any, v: Any, a: Any, *, threads: int = 0,
                                       threads_per_block: int = 0, workspace: Any = None,
                                       tangent_group: "int | None" = None):
    """dh/dt `(batch, 6)`, angular first, with no gravity, differentiable in `q`, `v` and `a`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_momentum_time_variation", model, q,
                                  [(v, "v", "nv"), (a, "a", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CentroidalMomentumTimeVariationImpl, model, q,
                          [(v, "v", "nv"), (a, "a", "nv")], threads, threads_per_block,
                          workspace)


def centroidal_map(model: Any, q: Any, v: Any = None, *, threads: int = 0,
                   threads_per_block: int = 0, workspace: Any = None, tangent_group: "int | None" = None):
    """A_G(q) `(batch, 6, nv)`, angular rows first; with `v`, `(A_G, I_G, h)`: the map, the
    `(batch, 6, 6)` inertia at the center of mass and the momentum `h = A_G v`, `(batch, 6)`, all
    one node. Forward mode is one pass (the tangent along dq is dA_G(q, dq)) and reverse mode one
    forward and one backward pass; a loss that needs only A_G x is still cheaper through
    `centroidal_map_matvec`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        torch = _require_torch()
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        present = ()
        if v is not None:
            _check_state(torch, v, "v", nv, q_value)
            present = (v,)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, present, "centroidal_map")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = None if v is None else _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            out = centroidal_map(model, q_lead, v_primal, threads=threads,
                                 threads_per_block=threads_per_block, workspace=workspace,
                                 tangent_group=1)
            if isinstance(out, tuple):
                return tuple(t.repeat_interleave(tangent_group, dim=0) for t in out)
            return out.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = None if v is None else _group_tangent(torch, unpacked[1])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            if v is None:
                A, dA = _batch.centroidal_map_jvp(
                    batch, _host_array(q_primal), _host_array(dq), tangent_group=tangent_group)
                A = _from_host(A, q_primal).transpose(-2, -1)
                dA = _from_host(dA, q_primal).transpose(-2, -1)
                return _forward_ad.make_dual(A.repeat_interleave(tangent_group, dim=0), dA)
            (A, I, h), (dA, dI, dh) = _batch.centroidal_map_jvp(
                batch, _host_array(q_primal), _host_array(dq), _host_array(v_primal),
                _host_array(dv), tangent_group=tangent_group)
            return (
                _forward_ad.make_dual(
                    _from_host(A, q_primal).transpose(-2, -1).repeat_interleave(tangent_group, dim=0),
                    _from_host(dA, q_primal).transpose(-2, -1)),
                _forward_ad.make_dual(_from_host(I, q_primal).repeat_interleave(tangent_group, dim=0),
                                      _from_host(dI, q_primal)),
                _forward_ad.make_dual(_from_host(h, q_primal).repeat_interleave(tangent_group, dim=0),
                                      _from_host(dh, q_primal)),
            )
        stream = _stream(q_primal)
        if v is None:
            _upload_state(batch, stream, q_primal)
            A, dA = _cuda.centroidal_map_jvp_group_cuda(
                batch, dq.contiguous(), None, tangent_group, state=False, stream=stream)
            A = A.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
            dA = dA.reshape(dq.shape[0], nv, 6).transpose(1, 2)
            return _forward_ad.make_dual(A.repeat_interleave(tangent_group, dim=0), dA)
        _upload_state(batch, stream, q_primal, v=v_primal)
        (A, I, h), (dA, dI, dh) = _cuda.centroidal_map_jvp_group_cuda(
            batch, dq.contiguous(), dv.contiguous(), tangent_group, state=True,
            stream=stream)
        A = A.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
        dA = dA.reshape(dq.shape[0], nv, 6).transpose(1, 2)
        I = I.reshape(q_primal.shape[0], 6, 6)
        dI = dI.reshape(dq.shape[0], 6, 6)
        return (
            _forward_ad.make_dual(A.repeat_interleave(tangent_group, dim=0), dA),
            _forward_ad.make_dual(I.repeat_interleave(tangent_group, dim=0), dI),
            _forward_ad.make_dual(h.repeat_interleave(tangent_group, dim=0), dh),
        )
    if v is None:
        return _apply_product(_CentroidalMapImpl, model, q, [], threads, threads_per_block,
                              workspace)
    return _apply_product(_CentroidalMapStateImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_map_matvec(model: Any, q: Any, x: Any, *, threads: int = 0,
                          threads_per_block: int = 0, workspace: Any = None,
                          tangent_group: "int | None" = None):
    """A_G(q) x `(batch, 6)` without forming A_G, differentiable in `q` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_map_matvec", model, q,
                                  [(x, "x", "nv")], threads, threads_per_block, workspace,
                                  tangent_group)
    return _apply_product(_CentroidalMapMatvecImpl, model, q, [(x, "x", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_map_transpose_matvec(model: Any, q: Any, f: Any, *, threads: int = 0,
                                    threads_per_block: int = 0, workspace: Any = None,
                                    tangent_group: "int | None" = None):
    """A_G(q)^T f `(batch, nv)` for an `f` of `(batch, 6)`, differentiable in `q` and `f`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_map_transpose_matvec", model, q,
                                  [(f, "f", 6)], threads, threads_per_block, workspace,
                                  tangent_group)
    return _apply_product(_CentroidalMapTransposeMatvecImpl, model, q, [(f, "f", 6)], threads,
                          threads_per_block, workspace)


def centroidal_map_time_variation(model: Any, q: Any, v: Any, *, threads: int = 0,
                                  threads_per_block: int = 0, workspace: Any = None,
                                  tangent_group: "int | None" = None):
    """dA_G(q, v) `(batch, 6, nv)`, with dh/dt = A_G a + dA_G v. Both derivative modes are one forward
    and one backward pass of the dense assembly."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        torch = _require_torch()
        q_value, q_carrier, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
        nv = _model_layout(model).nv
        _check_state(torch, v, "v", nv, q_value)
        unpacked, all_none = _tangent_group_unpack(
            torch, tangent_group, q_carrier, (v,), "centroidal_map_time_variation")
        q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, tangent_group)
        v_primal = _lead_primal(unpacked[1].primal, tangent_group)
        if all_none:
            q_lead = _step_result(
                model, q, q_primal, _lead_primal(unpacked[0].primal, tangent_group))
            R = centroidal_map_time_variation(model, q_lead, v_primal, threads=threads,
                                              threads_per_block=threads_per_block,
                                              workspace=workspace, tangent_group=1)
            return R.repeat_interleave(tangent_group, dim=0)
        dq = _group_tangent(torch, unpacked[0])
        dv = _group_tangent(torch, unpacked[1])
        batch = _call_workspace(_handle(model), _handle(spec), q_primal)
        if not q_primal.is_cuda:
            R, dR = _batch.centroidal_map_time_variation_jvp(
                batch, _host_array(q_primal), _host_array(v_primal), _host_array(dq),
                _host_array(dv), tangent_group=tangent_group)
            R = _from_host(R, q_primal).transpose(-2, -1)
            dR = _from_host(dR, q_primal).transpose(-2, -1)
        else:
            stream = _stream(q_primal)
            _upload_state(batch, stream, q_primal, v=v_primal)
            R, dR = _cuda.centroidal_map_time_variation_jvp_group_cuda(
                batch, dq.contiguous(), dv.contiguous(), tangent_group, stream=stream)
            R = R.reshape(q_primal.shape[0], nv, 6).transpose(1, 2)
            dR = dR.reshape(dq.shape[0], nv, 6).transpose(1, 2)
        return _forward_ad.make_dual(R.repeat_interleave(tangent_group, dim=0), dR)
    return _apply_product(_CentroidalMapRateImpl, model, q, [(v, "v", "nv")], threads,
                          threads_per_block, workspace)


def centroidal_map_time_variation_matvec(model: Any, q: Any, v: Any, x: Any, *, threads: int = 0,
                                         threads_per_block: int = 0, workspace: Any = None,
                                         tangent_group: "int | None" = None):
    """dA_G(q, v) x `(batch, 6)` without forming dA_G, differentiable in `q`, `v` and `x`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(_require_torch(), "centroidal_map_time_variation_matvec", model,
                                  q, [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                                  workspace, tangent_group)
    return _apply_product(_CentroidalMapRateMatvecImpl, model, q,
                          [(v, "v", "nv"), (x, "x", "nv")], threads, threads_per_block,
                          workspace)


def centroidal_map_time_variation_transpose_matvec(model: Any, q: Any, v: Any, f: Any, *,
                                                   threads: int = 0, threads_per_block: int = 0,
                                                   workspace: Any = None, tangent_group: "int | None" = None):
    """dA_G(q, v)^T f `(batch, nv)` for an `f` of `(batch, 6)`, differentiable in `q`, `v` and `f`."""
    tangent_group = _resolve_tangent_group(tangent_group)
    if tangent_group > 1:
        return _product_jvp_group(
            _require_torch(), "centroidal_map_time_variation_transpose_matvec", model, q,
            [(v, "v", "nv"), (f, "f", 6)], threads, threads_per_block, workspace, tangent_group)
    return _apply_product(_CentroidalMapRateTransposeMatvecImpl, model, q,
                          [(v, "v", "nv"), (f, "f", 6)], threads, threads_per_block, workspace)
