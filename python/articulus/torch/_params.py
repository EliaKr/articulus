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
    _NOMINAL_PARAM_CACHE,
    _OBJECTS,
    _PARAM_CPU_CACHE,
    _PARAM_CUDA_CACHE,
    _as_array,
    _bind,
    _call_workspace,
    _check_state,
    _constraint_guess,
    _constraint_references,
    _contact_forces,
    _contact_layout,
    _current_stream_handle,
    _detach_contacts,
    _flat_wrench_tangents,
    _force_dimension,
    _forward_ad,
    _forward_only,
    _from_host,
    _get_function,
    _group_tangent,
    _handle,
    _host_array,
    _is_float32,
    _lead_primal,
    _native,
    _native_wrenches,
    _new_workspace,
    _optional,
    _optional_group_tangent,
    _optional_host,
    _optional_tangent,
    _release_contact_state,
    _release_unused_workspaces,
    _require_torch,
    _shared_device_model,
    _stream,
    _tangent,
    _tangent_group_unpack,
    _tangents,
    _thread_team,
    _upload_constrained_state,
    _upload_contact_state,
)
from ._manifold import (
    SE3,
    _contact_inputs,
    _external_wrenches,
    _model_layout,
    _q_and_spec,
    _step_carrier,
    _step_result,
)

# ---- differentiable model parameters & dense RNEA regressors ------------------------------------
_PARAM_SPECS = (
    ("mass", lambda nb, nv: (nb,)),
    ("com", lambda nb, nv: (nb, 3)),
    ("inertia_com", lambda nb, nv: (nb, 6)),
    ("inertial_params", lambda nb, nv: (nb, 10)),
    ("placements", lambda nb, nv: (nb, 6)),
    ("translations", lambda nb, nv: (nb, 3)),
    ("gravity", lambda nb, nv: (3,)),
    ("armature", lambda nb, nv: (nv,)),
    ("damping", lambda nb, nv: (nv,)),
    ("friction", lambda nb, nv: (nv,)),
)
_PARAM_NAMES = tuple(name for name, _ in _PARAM_SPECS)


def _require_no_workspace_with_params(workspace: Any) -> None:
    if workspace is not None:
        raise ValueError(
            "cannot pass a caller-owned workspace= together with per-call parameter arguments; "
            "either upload parameters onto the workspace or omit workspace=")


def _pack_p11(p_10: tuple, p_pose7: Any, p_fvel: Any) -> tuple:
    """Pack the 10-entry parameter tuple plus `(p_pose7, p_fvel)` into the 11-entry upload tuple."""
    return (p_10[0], p_10[1], p_10[2], p_10[3], p_pose7,
            p_10[5], p_10[6], p_10[7], p_10[8], p_10[9], p_fvel)


def _unpack_param_forward_only(unpacked: tuple, offset: int, diff_params: tuple,
                               p_pose7: Any, p_fvel: Any) -> tuple[tuple, tuple]:
    """Extract `(p11_primal, dp10)` from a `_forward_only` unpack starting at `offset`."""
    p_primals, dp10 = [], []
    idx = offset
    for t in diff_params:
        if t is not None:
            p_primals.append(unpacked[idx].primal)
            dp10.append(unpacked[idx].tangent)
            idx += 1
        else:
            p_primals.append(None)
            dp10.append(None)
    p_pose7_p = None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal
    return _pack_p11(tuple(p_primals), p_pose7_p, p_fvel), tuple(dp10)


def _unpack_param_group(p_unpacked: tuple, p_pose7: Any, p_fvel: Any,
                        count: int) -> tuple[tuple, tuple]:
    """Extract `(p11_lead, dp10)` from the parameter slice of `_tangent_group_unpack`."""
    p_primals = tuple(_lead_primal(None if u is None else u.primal, count) for u in p_unpacked)
    p_pose7_p = _lead_primal(
        None if p_pose7 is None else _forward_ad.unpack_dual(p_pose7).primal, count)
    p_fvel_p = _lead_primal(p_fvel, count)
    dp10 = tuple(None if u is None else u.tangent for u in p_unpacked)
    return _pack_p11(p_primals, p_pose7_p, p_fvel_p), dp10


def _param_call_batch(model_handle: int, contacts_handle: int, spec_handle: int,
                      like: Any) -> tuple[Any, Any, "list[int] | None"]:
    """(batch, attached_contacts_or_None, mask_box_or_None) for a parameterized native call."""
    torch = _require_torch()
    model = _OBJECTS[model_handle]
    contacts = _OBJECTS[contacts_handle]
    spec = _OBJECTS[spec_handle]
    batch_size = like.shape[0]
    if not isinstance(spec, int):
        # Caller-owned workspace: use as-is (do not clear caller's other overrides).
        if like.is_cuda and contacts is not None:
            spec.upload_contacts(contacts)
            return spec, contacts, None
        return spec, None, None
    if like.is_cuda:
        device_index = like.device.index
        key = (id(model), id(contacts), batch_size, spec, device_index,
               _current_stream_handle(torch, device_index))
        cached = _PARAM_CUDA_CACHE.get(key)
        if (cached is not None and cached[0] is model and cached[1] is contacts
                and cached[5] == model._topology):
            return cached[3], None, cached[4]
        _release_unused_workspaces()
        batch_type = _cuda.Batch32 if _is_float32(model) else _cuda.Batch
        with torch.cuda.device(device_index):
            dm = _shared_device_model(model, device_index)
            batch = batch_type(dm, model, batch_size, spec)
            if contacts is not None:
                batch.upload_contacts(contacts)
        mask_box = [0]
        _PARAM_CUDA_CACHE[key] = (model, contacts, dm, batch, mask_box, model._topology)
        return batch, None, mask_box
    key = (id(model), batch_size, spec)
    cached = _PARAM_CPU_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[3] == model._topology:
        return cached[1], None, cached[2]
    _release_unused_workspaces()
    team = _thread_team(torch) if spec == 0 else None
    ws = _new_workspace(model, batch_size, spec, team)
    mask_box = [0]
    _PARAM_CPU_CACHE[key] = (model, ws, mask_box, model._topology)
    return ws, None, mask_box


def _nominal_model_params(torch, model: Any, device: Any, dtype: Any) -> tuple:
    """Cached nominal (mass (1, nb), com (1, nb, 3), ic33 (1, nb, 3, 3), fvel (1, nv) or None)."""
    key = (id(model), device, dtype)
    cached = _NOMINAL_PARAM_CACHE.get(key)
    if cached is not None and cached[0] is model and cached[1] == model._topology:
        return cached[2]
    _release_unused_workspaces()
    nb = model.num_bodies
    inertias = [model.inertia(i) for i in range(nb)]
    nom_mass = torch.tensor([i.mass for i in inertias], dtype=dtype, device=device).unsqueeze(0)
    nom_com = torch.tensor(np.asarray([i.com for i in inertias]),
                           dtype=dtype, device=device).unsqueeze(0)
    nom_ic33 = torch.tensor(np.asarray([i.inertia_com for i in inertias]),
                            dtype=dtype, device=device).unsqueeze(0)
    fvel_arr = np.asarray(model.friction_velocity)
    nom_fvel = (torch.tensor(fvel_arr, dtype=dtype, device=device).unsqueeze(0)
                if fvel_arr.size > 0 and np.all(fvel_arr > 0) else None)
    value = (nom_mass, nom_com, nom_ic33, nom_fvel)
    _NOMINAL_PARAM_CACHE[key] = (model, model._topology, value)
    return value


def _ic6_to_ic33(torch, ic6: Any) -> Any:
    xx, xy, xz, yy, yz, zz = (ic6[..., k] for k in range(6))
    return torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).reshape(*ic6.shape[:-1], 3, 3)


def _sym33_to_ic6(torch, ic33: Any) -> Any:
    return torch.stack([
        ic33[..., 0, 0],
        0.5 * (ic33[..., 0, 1] + ic33[..., 1, 0]),
        0.5 * (ic33[..., 0, 2] + ic33[..., 2, 0]),
        ic33[..., 1, 1],
        0.5 * (ic33[..., 1, 2] + ic33[..., 2, 1]),
        ic33[..., 2, 2],
    ], dim=-1)


def _inertial_params_to_physical(torch, pi: Any) -> tuple[Any, Any, Any]:
    """Standard barycentric (..., nb, 10) -> (mass (..., nb), com (..., nb, 3), ic33 (..., nb, 3, 3))."""
    m = pi[..., 0]
    safe_m = torch.where(m > 0, m, torch.ones_like(m))
    c = torch.where(m.unsqueeze(-1) > 0, pi[..., 1:4] / safe_m.unsqueeze(-1),
                    torch.zeros_like(pi[..., 1:4]))
    cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
    xx = pi[..., 4] - m * (cy * cy + cz * cz)
    xy = pi[..., 5] + m * cx * cy
    yy = pi[..., 6] - m * (cx * cx + cz * cz)
    xz = pi[..., 7] + m * cx * cz
    yz = pi[..., 8] + m * cy * cz
    zz = pi[..., 9] - m * (cx * cx + cy * cy)
    ic33 = torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).reshape(*m.shape, 3, 3)
    return m, c, ic33


def _host_nd(tensor) -> np.ndarray:
    """Contiguous NumPy view of an arbitrary-rank CPU tensor."""
    return tensor.detach().contiguous().numpy()


def _upload_call_parameters(batch: Any, model: Any, like: Any, stream: int,
                            p_mass: Any, p_com: Any, p_ic: Any, p_pi: Any,
                            p_pose7: Any, p_trans: Any, p_grav: Any,
                            p_arm: Any, p_damp: Any, p_fric: Any, p_fvel: Any,
                            mask_box: "list[int] | None") -> None:
    """Upload the active primal parameter tensors to `batch` (zero host copies on CUDA)."""
    torch = _require_torch()
    has_inertia = (p_pi is not None or p_mass is not None or p_com is not None or p_ic is not None)
    has_place = p_pose7 is not None
    has_trans = p_trans is not None
    has_grav = p_grav is not None
    has_arm = p_arm is not None
    has_damp = p_damp is not None
    has_fric = p_fric is not None or p_fvel is not None
    new_mask = (
        (1 if has_inertia else 0)
        | (2 if has_place else 0)
        | (4 if has_trans else 0)
        | (8 if has_grav else 0)
        | (16 if has_arm else 0)
        | (32 if has_damp else 0)
        | (64 if has_fric else 0)
    )
    if mask_box is not None and (mask_box[0] & ~new_mask) != 0:
        batch.clear_parameter_overrides()
    on_cuda = like.is_cuda
    B = like.shape[0]
    with torch.no_grad():
        if has_inertia:
            if p_pi is not None:
                m, c, ic33 = _inertial_params_to_physical(torch, p_pi.detach())
            else:
                nom_m, nom_c, nom_ic33, _ = _nominal_model_params(
                    torch, model, like.device, like.dtype)
                m = p_mass.detach() if p_mass is not None else nom_m.expand(B, -1)
                c = p_com.detach() if p_com is not None else nom_c.expand(B, -1, -1)
                ic33 = (_ic6_to_ic33(torch, p_ic.detach()) if p_ic is not None
                        else nom_ic33.expand(B, -1, -1, -1))
            if on_cuda:
                batch.upload_inertias_cuda(
                    m.contiguous(), c.reshape(B, -1).contiguous(),
                    ic33.reshape(B, -1).contiguous(), stream=stream)
            else:
                batch.upload_inertias(_host_nd(m), _host_nd(c), _host_nd(ic33))
        if has_place:
            pose7 = p_pose7.detach()
            if on_cuda:
                batch.upload_placements_cuda(pose7.reshape(B, -1).contiguous(), stream=stream)
            else:
                batch.upload_placements(_host_nd(pose7))
        elif has_trans:
            trans = p_trans.detach()
            if on_cuda:
                batch.upload_translations_cuda(trans.reshape(B, -1).contiguous(), stream=stream)
            else:
                batch.upload_translations(_host_nd(trans))
        if has_grav:
            g = p_grav.detach()
            if on_cuda:
                batch.upload_gravity_cuda(g.contiguous(), stream=stream)
            else:
                batch.upload_gravity(_host_nd(g))
        if has_arm:
            arm = p_arm.detach()
            if on_cuda:
                batch.upload_armature_cuda(arm.contiguous(), stream=stream)
            else:
                batch.upload_armature(_host_nd(arm))
        if has_damp:
            damp = p_damp.detach()
            if on_cuda:
                batch.upload_damping_cuda(damp.contiguous(), stream=stream)
            else:
                batch.upload_damping(_host_nd(damp))
        if has_fric:
            _, _, _, nom_fvel = _nominal_model_params(torch, model, like.device, like.dtype)
            if p_fric is not None:
                fric = p_fric.detach()
            else:
                fric = torch.tensor(np.asarray(model.friction),
                                    dtype=like.dtype, device=like.device).unsqueeze(0).expand(B, -1)
            if p_fvel is not None:
                fvel = p_fvel.detach()
            elif nom_fvel is not None:
                fvel = nom_fvel.expand(B, -1)
            else:
                raise ValueError(
                    "friction parameter requires friction_velocity > 0 on the model or call")
            if on_cuda:
                batch.upload_friction_cuda(fric.contiguous(), fvel.contiguous(), stream=stream)
            else:
                batch.upload_friction(_host_nd(fric), _host_nd(fvel))
    if mask_box is not None:
        mask_box[0] = new_mask


def _expand_param(torch, tensor: Any, name: str, tail: tuple, batch_rows: int, like: Any) -> Any:
    """Validate and expand a `(batch, *tail)` or shared `(*tail)` parameter tensor."""
    if tensor is None:
        return None
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor, dtype=like.dtype, device=like.device)
    if tensor.device != like.device:
        raise ValueError(
            f"{name} is on {tensor.device}, expected {like.device} (all arguments on one device)")
    if tensor.dtype != like.dtype:
        raise ValueError(f"{name} has dtype {tensor.dtype}, expected {like.dtype}")
    if tuple(tensor.shape) == tail:
        return tensor.unsqueeze(0).expand(batch_rows, *tail).contiguous()
    if tuple(tensor.shape) == (batch_rows, *tail):
        return tensor.contiguous()
    raise ValueError(
        f"{name} must have shape {(batch_rows, *tail)} or {tail}; got {tuple(tensor.shape)}")


def _prepare_params(torch, model: Any, like: Any, batch_rows: int,
                    mass: Any, com: Any, inertia_com: Any, inertial_params: Any,
                    placements: Any, gravity: Any, armature: Any, damping: Any,
                    friction: Any, friction_velocity: Any) -> tuple[tuple, Any, Any]:
    """Validate and normalize all parameter inputs into
    `(diff_params_10, p_pose7, p_fvel)` where `diff_params_10` matches `_PARAM_NAMES`."""
    if inertial_params is not None and (mass is not None or com is not None
                                        or inertia_com is not None):
        raise ValueError(
            "cannot pass both inertial_params and physical inertias (mass/com/inertia_com)")
    layout = _model_layout(model)
    nb, nv = layout.num_bodies, layout.nv
    p_mass = _expand_param(torch, mass, "mass", (nb,), batch_rows, like)
    p_com = _expand_param(torch, com, "com", (nb, 3), batch_rows, like)
    if inertia_com is not None:
        if not torch.is_tensor(inertia_com):
            inertia_com = torch.as_tensor(inertia_com, dtype=like.dtype, device=like.device)
        if inertia_com.shape[-2:] == (3, 3):
            inertia_com = _sym33_to_ic6(torch, inertia_com)
    p_ic = _expand_param(torch, inertia_com, "inertia_com", (nb, 6), batch_rows, like)
    p_pi = _expand_param(torch, inertial_params, "inertial_params", (nb, 10), batch_rows, like)

    p_pose7 = None
    p_place = None
    p_trans = None
    if placements is not None:
        if isinstance(placements, SE3):
            p_pose7 = _expand_param(torch, placements.value, "placements.value",
                                    (nb, 7), batch_rows, like)
            p_place = _expand_param(torch, placements.carrier, "placements.carrier",
                                    (nb, 6), batch_rows, like)
        else:
            if not torch.is_tensor(placements):
                placements = torch.as_tensor(placements, dtype=like.dtype, device=like.device)
            if placements.shape[-1] == 3:
                p_trans = _expand_param(torch, placements, "placements", (nb, 3), batch_rows, like)
            elif placements.shape[-1] == 7:
                if (placements.requires_grad
                        or _forward_ad.unpack_dual(placements).tangent is not None):
                    raise ValueError(
                        "differentiating with respect to 7D pose placements requires an SE3 "
                        "wrapper; raw (..., 7) tensors are primal-only")
                p_pose7 = _expand_param(torch, placements, "placements", (nb, 7), batch_rows, like)
            else:
                raise ValueError(
                    "placements must be SE3, (batch, nb, 3) translations, or (batch, nb, 7) poses; "
                    f"got shape {tuple(placements.shape)}")

    p_grav = _expand_param(torch, gravity, "gravity", (3,), batch_rows, like)
    p_arm = _expand_param(torch, armature, "armature", (nv,), batch_rows, like)
    p_damp = _expand_param(torch, damping, "damping", (nv,), batch_rows, like)
    p_fric = _expand_param(torch, friction, "friction", (nv,), batch_rows, like)
    p_fvel = _expand_param(torch, friction_velocity, "friction_velocity", (nv,), batch_rows, like)
    if p_fvel is not None:
        p_fvel = p_fvel.detach()
    diff_params = (p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric)
    return diff_params, p_pose7, p_fvel


def _param_grad_shapes(like: Any, model_handle: int, grad_mask: int) -> tuple:
    """Fake/output shapes for the 10 parameter gradient tensors given `grad_mask`."""
    layout = _model_layout(_OBJECTS[model_handle])
    B, nb, nv = like.shape[0], layout.num_bodies, layout.nv
    return tuple(like.new_empty((B, *tail(nb, nv))) if (grad_mask & (1 << i)) else like.new_empty(0)
                 for i, (_, tail) in enumerate(_PARAM_SPECS))


def _param_grad_keys(grad_mask: int) -> "list[str] | None":
    keys = [_PARAM_NAMES[i] for i in range(10) if (grad_mask & (1 << i))]
    return keys if keys else None


def _pack_param_grads(pg_dict: Any, grad_mask: int, like: Any, on_cuda: bool) -> tuple:
    out = []
    for i, name in enumerate(_PARAM_NAMES):
        if grad_mask & (1 << i):
            val = pg_dict[name]
            out.append(val if on_cuda else _from_host(val, like))
        else:
            out.append(like.new_empty(0))
    return tuple(out)


def _build_param_tangents_dict(dp_10: tuple, on_cuda: bool) -> "dict | None":
    d = {}
    for name, val in zip(_PARAM_NAMES, dp_10):
        if val is not None:
            d[name] = val.contiguous() if on_cuda else _host_nd(val)
    return d if d else None


def _param_wrench_cotangent(batch: Any, q: Any, torque_bar: Any, scale: float,
                            model: Any, stream: int) -> Any:
    """Compute scale * J_i(q) * torque_bar on `batch` (respecting uploaded placements)."""
    nb = _model_layout(model).num_bodies
    if q.is_cuda:
        batch.upload_cuda(q=q.contiguous(), v=torque_bar.detach().contiguous(), stream=stream)
        return _cuda.forward_velocities_cuda(batch, stream=stream).reshape(
            q.shape[0], nb, 6) * scale
    return _from_host(_batch.forward_velocities(
        batch, _host_array(q), _host_array(torque_bar.detach())), torque_bar).reshape(
            q.shape[0], nb, 6) * scale


# ---- Parameterized RNEA / ABA native ops & autograd Function ------------------------------------
_P11_SCHEMA = (
    "Tensor? p_mass, Tensor? p_com, Tensor? p_ic, Tensor? p_pi, Tensor? p_pose7, "
    "Tensor? p_trans, Tensor? p_grav, Tensor? p_arm, Tensor? p_damp, Tensor? p_fric, "
    "Tensor? p_fvel"
)


_DP10_SCHEMA = (
    "Tensor? dp_mass, Tensor? dp_com, Tensor? dp_ic, Tensor? dp_pi, Tensor? dp_place, "
    "Tensor? dp_trans, Tensor? dp_grav, Tensor? dp_arm, Tensor? dp_damp, Tensor? dp_fric"
)


_G10_RET = ", ".join(["Tensor"] * 10)


@_native(f"param_dynamics_fwd(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         f"{_P11_SCHEMA}, int contacts, bool first, int model, int spec) -> Tensor",
         lambda q, v, *rest: v.new_empty(v.shape))
def _param_dynamics_fwd_native(q, v, x, forces, wrenches,
                               p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                               p_grav, p_arm, p_damp, p_fric, p_fvel,
                               contacts, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            return (_cuda.aba_cuda if first else _cuda.rnea_cuda)(batch, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    fn = _batch.aba if first else _batch.rnea
    return _from_host(fn(batch, _host_array(q), _host_array(v), _host_array(x),
                         external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
                         contact_forces=_as_array(forces)), v)


@_native(f"param_dynamics_jvp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         f"Tensor dq, Tensor dv, Tensor dx, Tensor? df, Tensor? dw, {_P11_SCHEMA}, {_DP10_SCHEMA}, "
         f"int contacts, bool first, int model, int spec) -> (Tensor, Tensor)",
         lambda q, v, *rest: (v.new_empty(v.shape), v.new_empty(v.shape)))
def _param_dynamics_jvp_native(q, v, x, forces, wrenches, dq, dv, dx, df, dw,
                               p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                               p_grav, p_arm, p_damp, p_fric, p_fvel,
                               dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                               dp_grav, dp_arm, dp_damp, dp_fric,
                               contacts, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        y = v.new_empty(v.shape)
        try:
            tangents = {"dq": dq, "dv": dv, ("dtau" if first else "da"): dx}
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts,
                                  force_tangents=df, wrench_tangents=dw, **tangents)
            batch.bind(**{"a" if first else "tau": y})
            dy = (_cuda.aba_jvp_cuda if first else _cuda.rnea_jvp_cuda)(
                batch, param_tangents=pt, stream=stream)
            return y, dy
        finally:
            batch.unbind()
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
    fn = _batch.aba_jvp if first else _batch.rnea_jvp
    y, dy = fn(batch, _host_array(q), _host_array(v), _host_array(x),
               _host_array(dq), _host_array(dv), _host_array(dx),
               external_forces=_native_wrenches(wrenches),
               external_force_tangents=_native_wrenches(dw),
               contacts=_OBJECTS[contacts], contact_forces=_as_array(forces),
               contact_force_tangents=_optional_host(df), param_tangents=pt)
    return _from_host(y, v), _from_host(dy, v)


@_native(f"param_dynamics_vjp(Tensor q, Tensor v, Tensor x, Tensor? forces, Tensor? wrenches, "
         f"Tensor grad, {_P11_SCHEMA}, int grad_mask, bool want_wrenches, int contacts, "
         f"bool first, int model, int spec) "
         f"-> (Tensor, Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, x, forces, wrenches, grad, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, first, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_dynamics_vjp_native(q, v, x, forces, wrenches, grad,
                               p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                               p_grav, p_arm, p_damp, p_fric, p_fvel,
                               grad_mask, want_wrenches, contacts, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    keys = _param_grad_keys(grad_mask)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, x, forces, wrenches, first, contacts)
            if first:
                batch.upload_cotangents_cuda(a_bar=grad.contiguous(), stream=stream)
                res = _cuda.aba_vjp_cuda(batch, param_grads=keys, stream=stream)
                _, x_bar, q_bar, v_bar = res[:4]
                pg = res[4] if keys else None
            else:
                batch.upload_cotangents_cuda(tau_bar=grad.contiguous(), stream=stream)
                res = _cuda.rnea_vjp_cuda(batch, param_grads=keys, stream=stream)
                _, q_bar, v_bar, x_bar = res[:4]
                pg = res[4] if keys else None
            forces_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
            wrench_bar = (_param_wrench_cotangent(
                batch, q, x_bar if first else grad, 1.0 if first else -1.0, _OBJECTS[model], stream)
                if want_wrenches else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return (q_bar, v_bar, x_bar, _optional(forces_bar, v), wrench_bar,
                *_pack_param_grads(pg, grad_mask, v, True))
    fn = _batch.aba_vjp if first else _batch.rnea_vjp
    res = fn(batch, _host_array(q), _host_array(v), _host_array(x), _host_array(grad),
             external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
             contact_forces=_as_array(forces), param_grads=keys)
    if first:
        _, x_bar_h, q_bar_h, v_bar_h = res[:4]
    else:
        _, q_bar_h, v_bar_h, x_bar_h = res[:4]
    idx = 4
    forces_bar = _from_host(res[idx], v) if with_contacts else None
    if with_contacts:
        idx += 1
    pg = res[idx] if keys else None
    q_bar, v_bar, x_bar = _from_host(q_bar_h, v), _from_host(v_bar_h, v), _from_host(x_bar_h, v)
    wrench_bar = (_param_wrench_cotangent(
        batch, q, x_bar if first else grad, 1.0 if first else -1.0, _OBJECTS[model], 0)
        if want_wrenches else v.new_empty(0))
    return (q_bar, v_bar, x_bar, _optional(forces_bar, v), wrench_bar,
            *_pack_param_grads(pg, grad_mask, v, False))


class _ParamDynamicsImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, forces, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, first, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.first = _handle(contacts), first
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        ctx.save_for_backward(q_value, v, x, forces, wrenches, *p11)
        ctx.save_for_forward(q_value, v, x, forces, wrenches, *p11)
        return _caches._call("param_dynamics_fwd", q_value, v, x, forces, wrenches, *p11,
                     ctx.contacts, first, *ctx.native)

    @staticmethod
    def backward(ctx, grad):
        q_value, v, x, forces, wrenches, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[6 + i])
        want_wrenches = wrenches is not None and ctx.needs_input_grad[5]
        q_bar, v_bar, x_bar, forces_bar, wrench_bar, *p_bars = _caches._call(
            "param_dynamics_vjp", q_value, v, x, forces, wrenches, grad, *p11,
            grad_mask, want_wrenches, ctx.contacts, ctx.first, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, x_bar,
                None if forces is None else forces_bar,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dx, df, dw, *rest):
        torch = _require_torch()
        q_value, v, x, forces, wrenches, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, dy = _caches._call("param_dynamics_jvp", q_value, v, x, forces, wrenches,
                      _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dx, x),
                      _optional_tangent(torch, df, forces), _optional_tangent(torch, dw, wrenches),
                      *p11, *dp10, ctx.contacts, ctx.first, *ctx.native)
        return dy


def _param_dynamics(model, q, v, x, first, external_forces, contacts, contact_forces,
                    mass, com, inertia_com, inertial_params, placements, gravity,
                    armature, damping, friction, friction_velocity,
                    threads, threads_per_block, workspace, tangent_group):
    _require_no_workspace_with_params(workspace)
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, x, contacts, threads, threads_per_block, workspace,
        "tau" if first else "a")
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_dynamics_jvp_group(
            torch, first, model, q, q_value, q_carrier, v, x, forces, wrenches,
            diff_params, p_pose7, p_fvel, contacts, spec, tangent_group)
    tracked = tuple(t for t in (v, x, forces, wrenches, *diff_params) if t is not None)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq = tans[0]
        v_primal, dv = unpacked[1].primal, tans[1]
        x_primal, dx = unpacked[2].primal, tans[2]
        idx = 3
        f_primal, df = (unpacked[idx].primal, tans[idx]) if forces is not None else (None, None)
        if forces is not None:
            idx += 1
        w_primal, dw = (unpacked[idx].primal, tans[idx]) if wrenches is not None else (None, None)
        if wrenches is not None:
            idx += 1
        p11_p, dp10 = _unpack_param_forward_only(unpacked, idx, diff_params, p_pose7, p_fvel)
        y, dy = _caches._call("param_dynamics_jvp", q_primal, v_primal, x_primal, f_primal, w_primal,
                      dq, dv, dx, df, dw, *p11_p, *dp10, _handle(contacts), first,
                      _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy)
    return _get_function(torch, _ParamDynamicsImpl).apply(
        q_value, q_carrier, v, x, forces, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, first, spec)


def _param_dynamics_jvp_group(torch, first, model, q, q_value, q_carrier, v, x, forces, wrenches,
                              diff_params, p_pose7, p_fvel, contacts, spec, count):
    op = "aba" if first else "rnea"
    unpacked, _ = _tangent_group_unpack(
        torch, count, q_carrier, (v, x, forces, wrenches, *diff_params), op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    x_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    p11_p, dp10 = _unpack_param_group(unpacked[5:], p_pose7, p_fvel, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dx = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream, *p11_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    if v_primal.is_cuda:
        dy = torch.empty_like(dq)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, x_primal, f_primal, w_primal,
                                  first, c_h)
            fn_cu = _cuda.aba_jvp_group_cuda if first else _cuda.rnea_jvp_group_cuda
            y = fn_cu(batch, count, dq, dv, dx, dy,
                      external_force_tangents=_flat_wrench_tangents(dw),
                      contact_force_tangents=df, param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        return _forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy)
    fn_cpu = _batch.aba_jvp if first else _batch.rnea_jvp
    y, dy = fn_cpu(batch, *(_host_array(t) for t in (q_primal, v_primal, x_primal, dq, dv, dx)),
                   external_forces=_native_wrenches(w_primal),
                   external_force_tangents=_native_wrenches(dw), contacts=contacts,
                   contact_forces=_as_array(f_primal), contact_force_tangents=_optional_host(df),
                   tangent_group=count, param_tangents=pt)
    return _forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                 _from_host(dy, v_primal))


# ---- Parameterized constrained_aba / impulse_dynamics native ops & autograd Function ------------
@_native(f"param_constrained_fwd(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         f"Tensor? references, Tensor? guess, {_P11_SCHEMA}, int contacts, int settings, "
         f"float restitution, bool first, int model, int spec) -> (Tensor, Tensor)",
         lambda q, v, x, wrenches, references, guess, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         contacts, *rest: (v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_fwd_native(q, v, x, wrenches, references, guess,
                                  p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                  p_grav, p_arm, p_damp, p_fric, p_fvel,
                                  contacts, settings, restitution, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    s = _OBJECTS[settings]
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            if first:
                return _cuda.constrained_aba_cuda(
                    batch, settings=s, references=references, lambda_guess=guess, stream=stream)
            return _cuda.impulse_dynamics_cuda(
                batch, restitution=restitution, settings=s, impulse_guess=guess, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    if first:
        y, lam, _ = _batch.constrained_aba(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
            settings=s, references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches))
    else:
        y, lam, _ = _batch.impulse_dynamics(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v),
            restitution=restitution, settings=s, impulse_guess=_as_array(guess))
    return _from_host(y, v), _from_host(lam, v)


@_native(f"param_constrained_jvp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         f"Tensor? references, Tensor? guess, Tensor dq, Tensor dv, Tensor dx, Tensor? dw, "
         f"{_P11_SCHEMA}, {_DP10_SCHEMA}, int contacts, int settings, float restitution, "
         f"bool first, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, x, wrenches, references, guess, dq, dv, dx, dw,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         dp0, dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, contacts, *rest: (
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_jvp_native(q, v, x, wrenches, references, guess, dq, dv, dx, dw,
                                  p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                  p_grav, p_arm, p_damp, p_fric, p_fvel,
                                  dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                                  dp_grav, dp_arm, dp_damp, dp_fric,
                                  contacts, settings, restitution, first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    s = _OBJECTS[settings]
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        try:
            tangents = {"dq": dq, "dv": dv, **({"dtau": dx} if first else {})}
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first,
                                      wrench_tangents=dw, **tangents)
            if first:
                res = _cuda.constrained_aba_jvp_cuda(
                    batch, settings=s, references=references, lambda_guess=guess,
                    param_tangents=pt, stream=stream)
            else:
                res = _cuda.impulse_dynamics_jvp_cuda(
                    batch, restitution=restitution, settings=s, impulse_guess=guess,
                    param_tangents=pt, stream=stream)
            return res[0], res[1], res[2], res[3]
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    if first:
        y, lam, dy, dlam, _ = _batch.constrained_aba_jvp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
            _host_array(dq), _host_array(dv), _host_array(dx), settings=s,
            references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches),
            external_force_tangents=_native_wrenches(dw), param_tangents=pt)
    else:
        y, lam, dy, dlam, _ = _batch.impulse_dynamics_jvp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v),
            _host_array(dq), _host_array(dv), restitution=restitution, settings=s,
            impulse_guess=_as_array(guess), param_tangents=pt)
    return _from_host(y, v), _from_host(lam, v), _from_host(dy, v), _from_host(dlam, v)


@_native(f"param_constrained_vjp(Tensor q, Tensor v, Tensor x, Tensor? wrenches, "
         f"Tensor? references, Tensor? guess, Tensor y_bar, Tensor? lam_bar, {_P11_SCHEMA}, "
         f"int grad_mask, bool want_wrenches, int contacts, int settings, float restitution, "
         f"bool first, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, x, wrenches, references, guess, y_bar, lam_bar,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, settings, restitution, first, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_constrained_vjp_native(q, v, x, wrenches, references, guess, y_bar, lam_bar,
                                  p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                  p_grav, p_arm, p_damp, p_fric, p_fvel,
                                  grad_mask, want_wrenches, contacts, settings, restitution,
                                  first, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    s = _OBJECTS[settings]
    keys = _param_grad_keys(grad_mask)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_constrained_state(batch, stream, q, v, x, wrenches, first)
            if first:
                res = _cuda.constrained_aba_vjp_cuda(
                    batch, y_bar.contiguous(),
                    lambda_bar=None if lam_bar is None else lam_bar.contiguous(),
                    settings=s, references=references, lambda_guess=guess,
                    param_grads=keys, stream=stream)
                q_bar, v_bar, x_bar = res[2], res[3], res[4]
                pg = res[5] if keys else None
            else:
                res = _cuda.impulse_dynamics_vjp_cuda(
                    batch, y_bar.contiguous(),
                    impulse_bar=None if lam_bar is None else lam_bar.contiguous(),
                    restitution=restitution, settings=s, impulse_guess=guess,
                    param_grads=keys, stream=stream)
                q_bar, v_bar = res[2], res[3]
                x_bar = v.new_zeros(v.shape)
                pg = res[4] if keys else None
            wrench_bar = (_param_wrench_cotangent(batch, q, x_bar, 1.0, _OBJECTS[model], stream)
                          if (first and want_wrenches) else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return q_bar, v_bar, x_bar, wrench_bar, *_pack_param_grads(pg, grad_mask, v, True)
    if first:
        res = _batch.constrained_aba_vjp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(x),
            _host_array(y_bar), lambda_bar=_optional_host(lam_bar), settings=s,
            references=_as_array(references), lambda_guess=_as_array(guess),
            external_forces=_native_wrenches(wrenches), param_grads=keys)
        q_bar, v_bar, x_bar = _from_host(res[2], v), _from_host(res[3], v), _from_host(res[4], v)
        pg = res[6] if keys else None
    else:
        res = _batch.impulse_dynamics_vjp(
            batch, _OBJECTS[contacts], _host_array(q), _host_array(v),
            _host_array(y_bar), impulse_bar=_optional_host(lam_bar),
            restitution=restitution, settings=s, impulse_guess=_as_array(guess), param_grads=keys)
        q_bar, v_bar = _from_host(res[2], v), _from_host(res[3], v)
        x_bar = v.new_zeros(v.shape)
        pg = res[5] if keys else None
    wrench_bar = (_param_wrench_cotangent(batch, q, x_bar, 1.0, _OBJECTS[model], 0)
                  if (first and want_wrenches) else v.new_empty(0))
    return q_bar, v_bar, x_bar, wrench_bar, *_pack_param_grads(pg, grad_mask, v, False)


class _ParamConstrainedImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, x, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, settings, references, restitution, spec, first,
                guess):
        _bind(ctx, model, spec, contacts, settings)
        ctx.contacts, ctx.settings = _handle(contacts), _handle(settings)
        ctx.restitution, ctx.first = restitution, first
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        ctx.save_for_backward(q_value, v, x, wrenches, references, guess, *p11)
        ctx.save_for_forward(q_value, v, x, wrenches, references, guess, *p11)
        return _caches._call("param_constrained_fwd", q_value, v, x, wrenches, references, guess, *p11,
                     ctx.contacts, ctx.settings, restitution, first, *ctx.native)

    @staticmethod
    def backward(ctx, grad_y, grad_lambda):
        torch = _require_torch()
        q_value, v, x, wrenches, references, guess, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[5 + i])
        want_wrenches = ctx.first and wrenches is not None and ctx.needs_input_grad[4]
        q_bar, v_bar, x_bar, wrench_bar, *p_bars = _caches._call(
            "param_constrained_vjp", q_value, v, x, wrenches, references, guess,
            _tangent(torch, grad_y, v), grad_lambda, *p11, grad_mask, want_wrenches,
            ctx.contacts, ctx.settings, ctx.restitution, ctx.first, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, x_bar if ctx.first else None,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dx, dw, *rest):
        torch = _require_torch()
        q_value, v, x, wrenches, references, guess, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, _, dy, dlam = _caches._call(
            "param_constrained_jvp", q_value, v, x, wrenches, references, guess,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dx, x),
            _optional_tangent(torch, dw, wrenches), *p11, *dp10,
            ctx.contacts, ctx.settings, ctx.restitution, ctx.first, *ctx.native)
        return dy, dlam


def _param_constrained(model, q, v, x, contacts, settings, references, restitution, first,
                       guess, wrenches, mass, com, inertia_com, inertial_params, placements,
                       gravity, armature, damping, friction, friction_velocity,
                       threads, threads_per_block, workspace, tangent_group):
    _require_no_workspace_with_params(workspace)
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, x, contacts, threads, threads_per_block, workspace,
        "tau" if first else "v")
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, guess, v,
                              "lambda_guess" if first else "impulse_guess")
    wrenches = _external_wrenches(torch, model, wrenches, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_constrained_jvp_group(
            torch, first, model, contacts, q_value, q_carrier, v, x, wrenches, references, guess,
            restitution, settings, diff_params, p_pose7, p_fvel, spec, tangent_group)
    tracked_base = (v, x, *(() if wrenches is None else (wrenches,))) if first else (v,)
    tracked = (*tracked_base, *(t for t in diff_params if t is not None))
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq = tans[0]
        v_primal, dv = unpacked[1].primal, tans[1]
        if first:
            x_primal, dx = unpacked[2].primal, tans[2]
            idx = 3
            w_primal, dw = ((unpacked[idx].primal, tans[idx])
                            if wrenches is not None else (None, None))
            if wrenches is not None:
                idx += 1
        else:
            x_primal, dx, w_primal, dw = v_primal, dv, None, None
            idx = 2
        p11_p, dp10 = _unpack_param_forward_only(unpacked, idx, diff_params, p_pose7, p_fvel)
        y, lam, dy, dlam = _caches._call(
            "param_constrained_jvp", q_primal, v_primal, x_primal, w_primal, references, guess,
            dq, dv, dx, dw, *p11_p, *dp10, _handle(contacts), _handle(settings), restitution,
            first, _handle(model), _handle(spec))
        return _forward_ad.make_dual(y, dy), _forward_ad.make_dual(lam, dlam)
    return _get_function(torch, _ParamConstrainedImpl).apply(
        q_value, q_carrier, v, x, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, settings, references, restitution, spec, first, guess)


def _param_constrained_jvp_group(torch, first, model, contacts, q_value, q_carrier, v, x,
                                 wrenches, references, guess, restitution, settings,
                                 diff_params, p_pose7, p_fvel, spec, count):
    op = "constrained_aba" if first else "impulse_dynamics"
    vals = (v, x, wrenches, *diff_params) if first else (v, *diff_params)
    unpacked, _ = _tangent_group_unpack(torch, count, q_carrier, vals, op)
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    if first:
        x_primal = _lead_primal(unpacked[2].primal, count)
        w_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
        dx = _group_tangent(torch, unpacked[2])
        dw = _optional_group_tangent(unpacked[3])
        p_unpacked = unpacked[4:]
    else:
        x_primal, w_primal, dx, dw = v_primal, None, dv, None
        p_unpacked = unpacked[2:]
    refs_p = _lead_primal(references, count)
    guess_p = _lead_primal(guess, count)
    p11_p, dp10 = _unpack_param_group(p_unpacked, p_pose7, p_fvel, count)
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream, *p11_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    fd = _contact_layout(contacts)[0]
    if v_primal.is_cuda:
        dy = torch.empty_like(dq)
        dlam = v_primal.new_empty(dq.shape[0], fd)
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, x_primal, w_primal, first)
            if first:
                y, lam = _cuda.constrained_aba_jvp_group_cuda(
                    batch, count, dq, dv, dx, dy, dlam, settings=settings,
                    references=refs_p, lambda_guess=guess_p,
                    external_force_tangents=_flat_wrench_tangents(dw),
                    param_tangents=pt, stream=stream)
            else:
                y, lam = _cuda.impulse_dynamics_jvp_group_cuda(
                    batch, restitution, count, dq, dv, dy, dlam, settings=settings,
                    impulse_guess=guess_p, param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        return (_forward_ad.make_dual(y.repeat_interleave(count, dim=0), dy),
                _forward_ad.make_dual(lam.repeat_interleave(count, dim=0), dlam))
    if first:
        y, lam, dy, dlam, _ = _batch.constrained_aba_jvp(
            batch, contacts, _host_array(q_primal), _host_array(v_primal), _host_array(x_primal),
            _host_array(dq), _host_array(dv), _host_array(dx), settings=settings,
            references=_as_array(refs_p), lambda_guess=_as_array(guess_p),
            external_forces=_native_wrenches(w_primal),
            external_force_tangents=_native_wrenches(dw), tangent_group=count, param_tangents=pt)
    else:
        y, lam, dy, dlam, _ = _batch.impulse_dynamics_jvp(
            batch, contacts, _host_array(q_primal), _host_array(v_primal),
            _host_array(dq), _host_array(dv), restitution=restitution, settings=settings,
            impulse_guess=_as_array(guess_p), tangent_group=count, param_tangents=pt)
    return (_forward_ad.make_dual(_from_host(y, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dy, v_primal)),
            _forward_ad.make_dual(_from_host(lam, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dlam, v_primal)))


# ---- Parameterized step / constrained_step native ops & autograd Functions ----------------------
@_native(f"param_step_fwd(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         f"{_P11_SCHEMA}, int contacts, float dt, int model, int spec) -> (Tensor, Tensor)",
         lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape)))
def _param_step_fwd_native(q, v, tau, forces, wrenches,
                           p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                           p_grav, p_arm, p_damp, p_fric, p_fvel,
                           contacts, dt, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            return _cuda.step_cuda(batch, dt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    qn, vn = _batch.step(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt,
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces))
    return _from_host(qn, v), _from_host(vn, v)


@_native(f"param_step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         f"Tensor dq, Tensor dv, Tensor dtau, Tensor? df, Tensor? dw, {_P11_SCHEMA}, {_DP10_SCHEMA}, "
         f"int contacts, float dt, int model, int spec) -> (Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, *rest: (q.new_empty(q.shape), v.new_empty(v.shape),
                              v.new_empty(v.shape), v.new_empty(v.shape)))
def _param_step_jvp_native(q, v, tau, forces, wrenches, dq, dv, dtau, df, dw,
                           p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                           p_grav, p_arm, p_damp, p_fric, p_fvel,
                           dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                           dp_grav, dp_arm, dp_damp, dp_fric,
                           contacts, dt, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts,
                                  force_tangents=df, wrench_tangents=dw, dq=dq, dv=dv, dtau=dtau)
            return _cuda.step_jvp_cuda(batch, dt, param_tangents=pt, stream=stream)
        finally:
            if forces is not None:
                batch.clear_contact_force_tangents()
            _release_contact_state(batch, attached, stream, wrenches)
    qn, vn, dqn, dvn = _batch.step_jvp(
        batch, _host_array(q), _host_array(v), _host_array(tau),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt,
        external_forces=_native_wrenches(wrenches), external_force_tangents=_native_wrenches(dw),
        contacts=_OBJECTS[contacts], contact_forces=_as_array(forces),
        contact_force_tangents=_optional_host(df), param_tangents=pt)
    return _from_host(qn, v), _from_host(vn, v), _from_host(dqn, v), _from_host(dvn, v)


@_native(f"param_step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, Tensor? wrenches, "
         f"Tensor v_next, Tensor? q_next_bar, Tensor? v_next_bar, {_P11_SCHEMA}, int grad_mask, "
         f"bool want_wrenches, int contacts, float dt, int model, int spec) "
         f"-> (Tensor, Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, tau, forces, wrenches, v_next, qnb, vnb,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, dt, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_step_vjp_native(q, v, tau, forces, wrenches, v_next, q_next_bar, v_next_bar,
                           p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                           p_grav, p_arm, p_damp, p_fric, p_fvel,
                           grad_mask, want_wrenches, contacts, dt, model, spec):
    batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
    with_contacts = _OBJECTS[contacts] is not None
    keys = _param_grad_keys(grad_mask)
    stream = _stream(v) if v.is_cuda else 0
    _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    if v.is_cuda:
        try:
            _upload_contact_state(batch, stream, q, v, tau, forces, wrenches, True, contacts)
            res = _cuda.step_vjp_cuda(
                batch, dt, v_next.contiguous(),
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
                param_grads=keys, stream=stream)
            q_bar, v_bar, tau_bar = res[:3]
            pg = res[3] if keys else None
            forces_bar = batch.contact_force_bar_cuda(stream=stream) if with_contacts else None
            wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], stream)
                          if want_wrenches else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
                *_pack_param_grads(pg, grad_mask, v, True))
    res = _batch.step_vjp(
        batch, _host_array(q), _host_array(v), _host_array(tau), dt, _host_array(v_next),
        q_next_bar=_optional_host(q_next_bar), v_next_bar=_optional_host(v_next_bar),
        external_forces=_native_wrenches(wrenches), contacts=_OBJECTS[contacts],
        contact_forces=_as_array(forces), param_grads=keys)
    q_bar, v_bar, tau_bar = _from_host(res[0], v), _from_host(res[1], v), _from_host(res[2], v)
    idx = 3
    forces_bar = _from_host(res[idx], v) if with_contacts else None
    if with_contacts:
        idx += 1
    pg = res[idx] if keys else None
    wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], 0)
                  if want_wrenches else v.new_empty(0))
    return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
            *_pack_param_grads(pg, grad_mask, v, False))


class _ParamStepImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, dt, spec):
        _bind(ctx, model, spec, contacts)
        ctx.contacts, ctx.dt = _handle(contacts), dt
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        q_next, v_next = _caches._call("param_step_fwd", q_value, v, tau, forces, wrenches, *p11,
                               ctx.contacts, dt, *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, v_next, *p11)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches, *p11)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v):
        q_value, v, tau, forces, wrenches, v_next, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[6 + i])
        want_wrenches = wrenches is not None and ctx.needs_input_grad[5]
        q_bar, v_bar, tau_bar, forces_bar, wrench_bar, *p_bars = _caches._call(
            "param_step_vjp", q_value, v, tau, forces, wrenches, v_next, grad_carrier, grad_v,
            *p11, grad_mask, want_wrenches, ctx.contacts, ctx.dt, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, tau_bar,
                None if forces is None else forces_bar,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dtau, df, dw, *rest):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, _, dq_next, dv_next = _caches._call(
            "param_step_jvp", q_value, v, tau, forces, wrenches,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, df, forces), _optional_tangent(torch, dw, wrenches),
            *p11, *dp10, ctx.contacts, ctx.dt, *ctx.native)
        return None, dq_next, dv_next


def _param_step(model, q, v, tau, dt, external_forces, contacts, contact_forces,
                mass, com, inertia_com, inertial_params, placements, gravity,
                armature, damping, friction, friction_velocity,
                threads, threads_per_block, workspace, tangent_group):
    _require_no_workspace_with_params(workspace)
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, tau, contacts, threads, threads_per_block, workspace)
    forces = None if contacts is None else _contact_forces(torch, contacts, contact_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_step_jvp_group(
            torch, model, q, q_value, q_carrier, v, tau, dt, forces, wrenches,
            diff_params, p_pose7, p_fvel, contacts, spec, tangent_group)
    tracked = tuple(t for t in (v, tau, forces, wrenches, *diff_params) if t is not None)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq, dv, dtau = tans[0], tans[1], tans[2]
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 3
        f_primal, df = (unpacked[idx].primal, tans[idx]) if forces is not None else (None, None)
        if forces is not None:
            idx += 1
        w_primal, dw = (unpacked[idx].primal, tans[idx]) if wrenches is not None else (None, None)
        if wrenches is not None:
            idx += 1
        p11_p, dp10 = _unpack_param_forward_only(unpacked, idx, diff_params, p_pose7, p_fvel)
        qn, vn, dqn, dvn = _caches._call(
            "param_step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal,
            dq, dv, dtau, df, dw, *p11_p, *dp10, _handle(contacts), dt,
            _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn), dqn)
        return _step_result(model, q, qn, carrier), _forward_ad.make_dual(vn, dvn)
    value, carrier, v_next = _get_function(torch, _ParamStepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, dt, spec)
    return _step_result(model, q, value, carrier), v_next


def _param_step_jvp_group(torch, model, q, q_value, q_carrier, v, tau, dt, forces, wrenches,
                          diff_params, p_pose7, p_fvel, contacts, spec, count):
    unpacked, _ = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches, *diff_params), "step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    p11_p, dp10 = _unpack_param_group(unpacked[5:], p_pose7, p_fvel, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream, *p11_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    if v_primal.is_cuda:
        dq_next = torch.empty_like(dq)
        dv_next = torch.empty_like(dv)
        try:
            _upload_contact_state(batch, stream, q_primal, v_primal, tau_primal, f_primal, w_primal,
                                  True, c_h)
            qn, vn = _cuda.step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau, dq_next, dv_next,
                external_force_tangents=_flat_wrench_tangents(dw),
                contact_force_tangents=df, param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        qn_rep = qn.repeat_interleave(count, dim=0)
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep), dq_next)
        return (_step_result(model, q, qn_rep, carrier),
                _forward_ad.make_dual(vn.repeat_interleave(count, dim=0), dv_next))
    qn, vn, dq_next, dv_next = _batch.step_jvp(
        batch, _host_array(q_primal), _host_array(v_primal), _host_array(tau_primal),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt,
        external_forces=_native_wrenches(w_primal), external_force_tangents=_native_wrenches(dw),
        contacts=contacts, contact_forces=_as_array(f_primal),
        contact_force_tangents=_optional_host(df), tangent_group=count, param_tangents=pt)
    qn_rep = _from_host(qn, v_primal).repeat_interleave(count, dim=0)
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep),
                                    _from_host(dq_next, v_primal))
    return (_step_result(model, q, qn_rep, carrier),
            _forward_ad.make_dual(_from_host(vn, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dv_next, v_primal)))


def _param_applied_torque_cuda(q, tau, forces, applied, model, spec,
                               p_pose7, p_trans, dq=None, dforces=None,
                               dp_place=None, dp_trans=None):
    """On CUDA, tau + J_a^T f_a (and optional tangent) respecting uploaded placements."""
    if _OBJECTS[applied] is None:
        return tau if dq is None else (tau, None)
    batch, attached, mask_box = _param_call_batch(model, applied, spec, tau)
    stream = _stream(tau)
    _upload_call_parameters(batch, _OBJECTS[model], tau, stream,
                            None, None, None, None, p_pose7, p_trans,
                            None, None, None, None, None, mask_box)
    try:
        batch.upload_cuda(q=q.contiguous(), stream=stream)
        batch.upload_contact_forces_cuda(
            forces.contiguous(),
            None if dforces is None else dforces.contiguous(), stream=stream)
        if dq is None:
            y = _cuda.contact_jacobian_transpose_matvec_cuda(batch, stream=stream)
            return tau + y
        batch.upload_tangents_cuda(dq=dq.contiguous(), stream=stream)
        pt = {}
        if dp_place is not None:
            pt["placements"] = dp_place.contiguous()
        if dp_trans is not None:
            pt["translations"] = dp_trans.contiguous()
        y, dy = _cuda.contact_jacobian_transpose_matvec_jvp_cuda(
            batch, param_tangents=pt if pt else None, stream=stream)
        return tau + y, dy
    finally:
        batch.clear_contact_force_tangents()
        _detach_contacts(batch, attached)


@_native(f"param_constrained_step_fwd(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         f"Tensor? wrenches, Tensor? references, Tensor? guess, {_P11_SCHEMA}, int contacts, "
         f"int settings, int applied, float dt, int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, guess,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_step_fwd_native(q, v, tau, forces, wrenches, references, guess,
                                       p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                       p_grav, p_arm, p_damp, p_fric, p_fvel,
                                       contacts, settings, applied, dt, model, spec):
    s = _OBJECTS[settings]
    if v.is_cuda:
        effective = _param_applied_torque_cuda(
            q, tau, forces, applied, model, spec, p_pose7, p_trans)
        batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                                p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            return _cuda.constrained_step_cuda(
                batch, dt, settings=s, references=references, lambda_guess=guess, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    batch, _, mask_box = _param_call_batch(model, contacts, spec, v)
    _upload_call_parameters(batch, _OBJECTS[model], v, 0,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    qn, vn, lam, _ = _batch.constrained_step(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        settings=s, references=_as_array(references), lambda_guess=_as_array(guess),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces))
    return _from_host(qn, v), _from_host(vn, v), _from_host(lam, v)


@_native(f"param_constrained_step_jvp(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         f"Tensor? wrenches, Tensor? references, Tensor? guess, Tensor dq, Tensor dv, Tensor dtau, "
         f"Tensor? df, Tensor? dw, {_P11_SCHEMA}, {_DP10_SCHEMA}, int contacts, int settings, "
         f"int applied, float dt, int model, int spec) "
         f"-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, tau, forces, wrenches, references, guess, dq, dv, dtau, df, dw,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         dp0, dp1, dp2, dp3, dp4, dp5, dp6, dp7, dp8, dp9, contacts, *rest: (
             q.new_empty(q.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts)),
             v.new_empty(v.shape), v.new_empty(v.shape),
             v.new_empty(v.shape[0], _force_dimension(contacts))))
def _param_constrained_step_jvp_native(q, v, tau, forces, wrenches, references, guess,
                                       dq, dv, dtau, df, dw,
                                       p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                       p_grav, p_arm, p_damp, p_fric, p_fvel,
                                       dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans,
                                       dp_grav, dp_arm, dp_damp, dp_fric,
                                       contacts, settings, applied, dt, model, spec):
    s = _OBJECTS[settings]
    pt = _build_param_tangents_dict(
        (dp_mass, dp_com, dp_ic, dp_pi, dp_place, dp_trans, dp_grav, dp_arm, dp_damp, dp_fric),
        v.is_cuda)
    if v.is_cuda:
        effective, d_eff = _param_applied_torque_cuda(
            q, tau, forces, applied, model, spec, p_pose7, p_trans,
            dq=dq, dforces=df, dp_place=dp_place, dp_trans=dp_trans)
        eff_dtau = dtau if d_eff is None else dtau + d_eff
        batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                                p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True,
                                      wrench_tangents=dw, dq=dq, dv=dv, dtau=eff_dtau)
            return _cuda.constrained_step_jvp_cuda(
                batch, dt, settings=s, references=references, lambda_guess=guess,
                param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
    batch, _, mask_box = _param_call_batch(model, contacts, spec, v)
    _upload_call_parameters(batch, _OBJECTS[model], v, 0,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    qn, vn, lam, dqn, dvn, dlam, _ = _batch.constrained_step_jvp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt, settings=s,
        references=_as_array(references), lambda_guess=_as_array(guess),
        external_forces=_native_wrenches(wrenches), external_force_tangents=_native_wrenches(dw),
        applied=_OBJECTS[applied], applied_forces=_as_array(forces),
        applied_force_tangents=_optional_host(df), param_tangents=pt)
    return (_from_host(qn, v), _from_host(vn, v), _from_host(lam, v),
            _from_host(dqn, v), _from_host(dvn, v), _from_host(dlam, v))


@_native(f"param_constrained_step_vjp(Tensor q, Tensor v, Tensor tau, Tensor? forces, "
         f"Tensor? wrenches, Tensor? references, Tensor? lam, Tensor v_next, Tensor? q_next_bar, "
         f"Tensor? v_next_bar, Tensor? lambda_bar, {_P11_SCHEMA}, int grad_mask, "
         f"bool want_wrenches, int contacts, int settings, int applied, float dt, int model, "
         f"int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor, {_G10_RET})",
         lambda q, v, tau, forces, wrenches, references, lam, v_next, qnb, vnb, lb,
         p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10,
         grad_mask, want_wrenches, contacts, settings, applied, dt, model, spec: (
             *(v.new_empty(v.shape) for _ in range(3)),
             v.new_empty(v.shape[0], _force_dimension(applied)),
             (v.new_empty(v.shape[0], _model_layout(_OBJECTS[model]).num_bodies, 6)
              if want_wrenches else v.new_empty(0)),
             *_param_grad_shapes(v, model, grad_mask)))
def _param_constrained_step_vjp_native(q, v, tau, forces, wrenches, references, lam, v_next,
                                       q_next_bar, v_next_bar, lambda_bar,
                                       p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                       p_grav, p_arm, p_damp, p_fric, p_fvel,
                                       grad_mask, want_wrenches, contacts, settings, applied,
                                       dt, model, spec):
    s = _OBJECTS[settings]
    with_applied = _OBJECTS[applied] is not None
    keys = _param_grad_keys(grad_mask)
    if v.is_cuda:
        effective = _param_applied_torque_cuda(
            q, tau, forces, applied, model, spec, p_pose7, p_trans)
        batch, attached, mask_box = _param_call_batch(model, contacts, spec, v)
        stream = _stream(v)
        _upload_call_parameters(batch, _OBJECTS[model], v, stream,
                                p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                                p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
        try:
            _upload_constrained_state(batch, stream, q, v, effective, wrenches, True)
            res = _cuda.constrained_step_vjp_cuda(
                batch, dt, v_next.contiguous(),
                q_next_bar=None if q_next_bar is None else q_next_bar.contiguous(),
                v_next_bar=None if v_next_bar is None else v_next_bar.contiguous(),
                lambda_bar=None if lambda_bar is None else lambda_bar.contiguous(),
                settings=s, references=references, lambda_guess=lam,
                param_grads=keys, stream=stream)
            q_bar, v_bar, tau_bar = res[1], res[2], res[3]
            pg = dict(res[4]) if keys else None
            wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], stream)
                          if want_wrenches else v.new_empty(0))
        finally:
            _release_contact_state(batch, attached, stream, wrenches)
        forces_bar = None
        if with_applied:
            app_batch, app_attached, app_mask = _param_call_batch(model, applied, spec, v)
            _upload_call_parameters(app_batch, _OBJECTS[model], v, stream,
                                    None, None, None, None, p_pose7, p_trans,
                                    None, None, None, None, None, app_mask)
            app_keys = [k for k in ("placements", "translations") if keys and k in keys]
            try:
                app_batch.upload_cuda(q=q.contiguous(), stream=stream)
                app_batch.upload_contact_forces_cuda(forces.contiguous(), stream=stream)
                app_res = _cuda.contact_jacobian_transpose_matvec_vjp_cuda(
                    app_batch, tau_bar.contiguous(),
                    param_grads=app_keys if app_keys else None, stream=stream)
                q_bar = q_bar + app_res[1]
                forces_bar = app_res[2]
                if app_keys:
                    for k in app_keys:
                        pg[k] = pg[k] + app_res[3][k]
            finally:
                _detach_contacts(app_batch, app_attached)
        return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
                *_pack_param_grads(pg, grad_mask, v, True))
    batch, _, mask_box = _param_call_batch(model, contacts, spec, v)
    _upload_call_parameters(batch, _OBJECTS[model], v, 0,
                            p_mass, p_com, p_ic, p_pi, p_pose7, p_trans,
                            p_grav, p_arm, p_damp, p_fric, p_fvel, mask_box)
    res = _batch.constrained_step_vjp(
        batch, _OBJECTS[contacts], _host_array(q), _host_array(v), _host_array(tau), dt,
        _host_array(v_next), q_next_bar=_optional_host(q_next_bar),
        v_next_bar=_optional_host(v_next_bar), lambda_bar=_optional_host(lambda_bar),
        settings=s, references=_as_array(references), lambda_guess=_as_array(lam),
        external_forces=_native_wrenches(wrenches), applied=_OBJECTS[applied],
        applied_forces=_as_array(forces), param_grads=keys)
    q_bar, v_bar, tau_bar = _from_host(res[1], v), _from_host(res[2], v), _from_host(res[3], v)
    idx = 4
    forces_bar = _from_host(res[idx], v) if with_applied else None
    if with_applied:
        idx += 1
    # res[idx] is PyConstraintResult
    idx += 1
    pg = res[idx] if keys else None
    wrench_bar = (_param_wrench_cotangent(batch, q, tau_bar, 1.0, _OBJECTS[model], 0)
                  if want_wrenches else v.new_empty(0))
    return (q_bar, v_bar, tau_bar, _optional(forces_bar, v), wrench_bar,
            *_pack_param_grads(pg, grad_mask, v, False))


class _ParamConstrainedStepImpl:
    @staticmethod
    def forward(ctx, q_value, q_carrier, v, tau, forces, wrenches,
                p_mass, p_com, p_ic, p_pi, p_place, p_trans, p_grav, p_arm, p_damp, p_fric,
                p_pose7, p_fvel, model, contacts, settings, references, guess, applied, dt, spec):
        _bind(ctx, model, spec, contacts, settings, applied)
        ctx.contacts, ctx.settings, ctx.applied = _handle(contacts), _handle(settings), _handle(applied)
        ctx.dt = dt
        p11 = (p_mass, p_com, p_ic, p_pi, p_pose7, p_trans, p_grav, p_arm, p_damp, p_fric, p_fvel)
        q_next, v_next, lam = _caches._call(
            "param_constrained_step_fwd", q_value, v, tau, forces, wrenches, references, guess,
            *p11, ctx.contacts, ctx.settings, ctx.applied, dt, *ctx.native)
        ctx.save_for_backward(q_value, v, tau, forces, wrenches, references, guess, v_next, *p11)
        ctx.save_for_forward(q_value, v, tau, forces, wrenches, references, guess, *p11)
        ctx.mark_non_differentiable(q_next)
        return q_next, _step_carrier(_require_torch(), model, q_next), v_next, lam

    @staticmethod
    def backward(ctx, _grad_value, grad_carrier, grad_v, grad_lambda):
        q_value, v, tau, forces, wrenches, references, guess, v_next, *p11 = ctx.saved_tensors
        grad_mask = sum((1 << i) for i in range(10) if ctx.needs_input_grad[6 + i])
        want_wrenches = wrenches is not None and ctx.needs_input_grad[5]
        q_bar, v_bar, tau_bar, forces_bar, wrench_bar, *p_bars = _caches._call(
            "param_constrained_step_vjp", q_value, v, tau, forces, wrenches, references, guess,
            v_next, grad_carrier, grad_v, grad_lambda, *p11, grad_mask, want_wrenches,
            ctx.contacts, ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        out_p = tuple(p_bars[i] if (grad_mask & (1 << i)) else None for i in range(10))
        return (None, q_bar, v_bar, tau_bar,
                None if forces is None else forces_bar,
                wrench_bar if want_wrenches else None,
                *out_p, None, None, None, None, None, None, None, None, None, None)

    @staticmethod
    def jvp(ctx, _dq_val, dq, dv, dtau, df, dw, *rest):
        torch = _require_torch()
        q_value, v, tau, forces, wrenches, references, guess, *p11 = ctx.saved_tensors
        dp10 = rest[:10]
        _, _, _, dq_next, dv_next, dlam = _caches._call(
            "param_constrained_step_jvp", q_value, v, tau, forces, wrenches, references, guess,
            _tangent(torch, dq, v), _tangent(torch, dv, v), _tangent(torch, dtau, tau),
            _optional_tangent(torch, df, forces), _optional_tangent(torch, dw, wrenches),
            *p11, *dp10, ctx.contacts, ctx.settings, ctx.applied, ctx.dt, *ctx.native)
        return None, dq_next, dv_next, dlam


def _param_constrained_step(model, contacts, q, v, tau, dt, settings, references, lambda_guess,
                            external_forces, applied, applied_forces,
                            mass, com, inertia_com, inertial_params, placements, gravity,
                            armature, damping, friction, friction_velocity,
                            threads, threads_per_block, workspace, tangent_group):
    _require_no_workspace_with_params(workspace)
    torch = _require_torch()
    q_value, q_carrier, spec = _contact_inputs(
        torch, model, q, v, tau, contacts, threads, threads_per_block, workspace)
    references = _constraint_references(torch, contacts, references, v)
    guess = _constraint_guess(torch, contacts, lambda_guess, v, "lambda_guess")
    forces = None if applied is None else _contact_forces(torch, applied, applied_forces, v)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    diff_params, p_pose7, p_fvel = _prepare_params(
        torch, model, v, v.shape[0], mass, com, inertia_com, inertial_params,
        placements, gravity, armature, damping, friction, friction_velocity)
    if tangent_group > 1:
        return _param_constrained_step_jvp_group(
            torch, model, contacts, q, q_value, q_carrier, v, tau, dt, references, guess,
            forces, applied, wrenches, settings, diff_params, p_pose7, p_fvel, spec, tangent_group)
    tracked = tuple(t for t in (v, tau, forces, wrenches, *diff_params) if t is not None)
    unpacked = _forward_only(torch, q_carrier, tracked)
    if unpacked:
        tans = _tangents(torch, unpacked)
        q_primal = _forward_ad.unpack_dual(q_value).primal
        dq, dv, dtau = tans[0], tans[1], tans[2]
        v_primal, tau_primal = unpacked[1].primal, unpacked[2].primal
        idx = 3
        f_primal, df = (unpacked[idx].primal, tans[idx]) if forces is not None else (None, None)
        if forces is not None:
            idx += 1
        w_primal, dw = (unpacked[idx].primal, tans[idx]) if wrenches is not None else (None, None)
        if wrenches is not None:
            idx += 1
        p11_p, dp10 = _unpack_param_forward_only(unpacked, idx, diff_params, p_pose7, p_fvel)
        qn, vn, lam, dqn, dvn, dlam = _caches._call(
            "param_constrained_step_jvp", q_primal, v_primal, tau_primal, f_primal, w_primal,
            references, guess, dq, dv, dtau, df, dw, *p11_p, *dp10, _handle(contacts),
            _handle(settings), _handle(applied), dt, _handle(model), _handle(spec))
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn), dqn)
        return (_step_result(model, q, qn, carrier),
                _forward_ad.make_dual(vn, dvn),
                _forward_ad.make_dual(lam, dlam))
    value, carrier, v_next, lam = _get_function(torch, _ParamConstrainedStepImpl).apply(
        q_value, q_carrier, v, tau, forces, wrenches, *diff_params, p_pose7, p_fvel,
        model, contacts, settings, references, guess, applied, dt, spec)
    return _step_result(model, q, value, carrier), v_next, lam


def _param_constrained_step_jvp_group(torch, model, contacts, q, q_value, q_carrier, v, tau, dt,
                                      references, guess, forces, applied, wrenches, settings,
                                      diff_params, p_pose7, p_fvel, spec, count):
    unpacked, _ = _tangent_group_unpack(
        torch, count, q_carrier, (v, tau, forces, wrenches, *diff_params), "constrained_step")
    q_primal = _lead_primal(_forward_ad.unpack_dual(q_value).primal, count)
    v_primal = _lead_primal(unpacked[1].primal, count)
    tau_primal = _lead_primal(unpacked[2].primal, count)
    f_primal = _lead_primal(None if unpacked[3] is None else unpacked[3].primal, count)
    w_primal = _lead_primal(None if unpacked[4] is None else unpacked[4].primal, count)
    refs_p = _lead_primal(references, count)
    guess_p = _lead_primal(guess, count)
    p11_p, dp10 = _unpack_param_group(unpacked[5:], p_pose7, p_fvel, count)
    dq = _group_tangent(torch, unpacked[0])
    dv = _group_tangent(torch, unpacked[1])
    dtau = _group_tangent(torch, unpacked[2])
    df = _optional_group_tangent(unpacked[3])
    dw = _optional_group_tangent(unpacked[4])
    m_h, c_h, s_h = _handle(model), _handle(contacts), _handle(spec)
    batch, attached, mask_box = _param_call_batch(m_h, c_h, s_h, v_primal)
    stream = _stream(v_primal) if v_primal.is_cuda else 0
    _upload_call_parameters(batch, model, v_primal, stream, *p11_p, mask_box)
    pt = _build_param_tangents_dict(dp10, v_primal.is_cuda)
    fd = _contact_layout(contacts)[0]
    if v_primal.is_cuda:
        if applied is not None:
            raise ValueError("tangent_group > 1 on CUDA constrained_step does not support applied=")
        da = torch.empty_like(dq)
        dq_next = torch.empty_like(dq)
        dv_next = torch.empty_like(dv)
        dlam = v_primal.new_empty(dq.shape[0], fd)
        try:
            _upload_constrained_state(batch, stream, q_primal, v_primal, tau_primal, w_primal, True)
            qn, vn, lam = _cuda.constrained_step_jvp_group_cuda(
                batch, dt, count, dq, dv, dtau, da, dq_next, dv_next, dlam,
                settings=settings, references=refs_p, lambda_guess=guess_p,
                external_force_tangents=_flat_wrench_tangents(dw),
                param_tangents=pt, stream=stream)
        finally:
            _release_contact_state(batch, attached, stream, w_primal)
        qn_rep = qn.repeat_interleave(count, dim=0)
        carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep), dq_next)
        return (_step_result(model, q, qn_rep, carrier),
                _forward_ad.make_dual(vn.repeat_interleave(count, dim=0), dv_next),
                _forward_ad.make_dual(lam.repeat_interleave(count, dim=0), dlam))
    qn, vn, lam, dq_next, dv_next, dlam, _ = _batch.constrained_step_jvp(
        batch, contacts, _host_array(q_primal), _host_array(v_primal), _host_array(tau_primal),
        _host_array(dq), _host_array(dv), _host_array(dtau), dt, settings=settings,
        references=_as_array(refs_p), lambda_guess=_as_array(guess_p),
        external_forces=_native_wrenches(w_primal), external_force_tangents=_native_wrenches(dw),
        applied=applied, applied_forces=_as_array(f_primal),
        applied_force_tangents=_optional_host(df), tangent_group=count, param_tangents=pt)
    qn_rep = _from_host(qn, v_primal).repeat_interleave(count, dim=0)
    carrier = _forward_ad.make_dual(_step_carrier(torch, model, qn_rep),
                                    _from_host(dq_next, v_primal))
    return (_step_result(model, q, qn_rep, carrier),
            _forward_ad.make_dual(_from_host(vn, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dv_next, v_primal)),
            _forward_ad.make_dual(_from_host(lam, v_primal).repeat_interleave(count, dim=0),
                                  _from_host(dlam, v_primal)))


# ---- Dense RNEA parameter regressors & Jacobians in articulus.torch -----------------------------
@_native("joint_torque_regressor_native(Tensor q, Tensor v, Tensor a, Tensor? wrenches, "
         "bool placements, bool gravity, bool armature, bool damping, bool friction, "
         "int model, int spec) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)",
         lambda q, v, a, wrenches, placements, gravity, armature, damping, friction, model, spec: (
             v.new_empty(v.shape[0], v.shape[1], _model_layout(_OBJECTS[model]).num_bodies * 10),
             (v.new_empty(v.shape[0], v.shape[1], _model_layout(_OBJECTS[model]).num_bodies * 6)
              if placements else v.new_empty(0)),
             v.new_empty(v.shape[0], v.shape[1], 3) if gravity else v.new_empty(0),
             v.new_empty(v.shape) if armature else v.new_empty(0),
             v.new_empty(v.shape) if damping else v.new_empty(0),
             v.new_empty(v.shape) if friction else v.new_empty(0)))
def _joint_torque_regressor_native(q, v, a, wrenches, placements, gravity, armature, damping,
                                   friction, model, spec):
    batch = _call_workspace(model, spec, v)
    multi = placements or gravity or armature or damping or friction
    if v.is_cuda:
        stream = _stream(v)
        batch.upload_cuda(q=q.contiguous(), v=v.contiguous(), a=a.contiguous(), stream=stream)
        if wrenches is not None:
            batch.upload_external_forces_cuda(
                wrenches.reshape(wrenches.shape[0], -1).contiguous(), None, stream=stream)
        try:
            res = _cuda.joint_torque_regressor_cuda(
                batch, placements=placements, gravity=gravity, armature=armature,
                damping=damping, friction=friction, stream=stream)
        finally:
            if wrenches is not None:
                batch.clear_external_forces()
        if not multi:
            return (res, *(v.new_empty(0) for _ in range(5)))
        return (res["inertial_params"],
                res["placements"] if placements else v.new_empty(0),
                res["gravity"] if gravity else v.new_empty(0),
                res["armature"] if armature else v.new_empty(0),
                res["damping"] if damping else v.new_empty(0),
                res["friction"] if friction else v.new_empty(0))
    res = _batch.joint_torque_regressor(
        batch, _host_array(q), _host_array(v), _host_array(a),
        placements=placements, gravity=gravity, armature=armature,
        damping=damping, friction=friction, external_forces=_native_wrenches(wrenches))
    if not multi:
        return (_from_host(res, v), *(v.new_empty(0) for _ in range(5)))
    return (_from_host(res["inertial_params"], v),
            _from_host(res["placements"], v) if placements else v.new_empty(0),
            _from_host(res["gravity"], v) if gravity else v.new_empty(0),
            _from_host(res["armature"], v) if armature else v.new_empty(0),
            _from_host(res["damping"], v) if damping else v.new_empty(0),
            _from_host(res["friction"], v) if friction else v.new_empty(0))


@_native("rnea_gravity_jacobian_native(Tensor q, int model, int spec) -> Tensor",
         lambda q, model, spec: q.new_empty(q.shape[0], _model_layout(_OBJECTS[model]).nv, 3))
def _rnea_gravity_jacobian_native(q, model, spec):
    batch = _call_workspace(model, spec, q)
    if q.is_cuda:
        stream = _stream(q)
        batch.upload_cuda(q=q.contiguous(), stream=stream)
        return _cuda.rnea_gravity_jacobian_cuda(batch, stream=stream)
    return _from_host(_batch.rnea_gravity_jacobian(batch, _host_array(q)), q)


@_native("rnea_joint_dynamics_jacobian_native(Tensor v, Tensor a, bool armature, bool damping, "
         "bool friction, int model, int spec) -> (Tensor, Tensor, Tensor)",
         lambda v, a, armature, damping, friction, model, spec: (
             v.new_empty(v.shape) if armature else v.new_empty(0),
             v.new_empty(v.shape) if damping else v.new_empty(0),
             v.new_empty(v.shape) if friction else v.new_empty(0)))
def _rnea_joint_dynamics_jacobian_native(v, a, armature, damping, friction, model, spec):
    batch = _call_workspace(model, spec, v)
    if v.is_cuda:
        stream = _stream(v)
        batch.upload_cuda(v=v.contiguous(), a=a.contiguous(), stream=stream)
        oa, od, of = _cuda.rnea_joint_dynamics_jacobian_cuda(
            batch, armature=armature, damping=damping, friction=friction, stream=stream)
        return (oa if armature else v.new_empty(0),
                od if damping else v.new_empty(0),
                of if friction else v.new_empty(0))
    oa, od, of = _batch.rnea_joint_dynamics_jacobian(
        batch, _host_array(v), _host_array(a),
        armature=armature, damping=damping, friction=friction)
    return (_from_host(oa, v) if armature else v.new_empty(0),
            _from_host(od, v) if damping else v.new_empty(0),
            _from_host(of, v) if friction else v.new_empty(0))


def joint_torque_regressor(model: Any, q: Any, v: Any, a: Any, *, placements: bool = False,
                           gravity: bool = False, armature: bool = False, damping: bool = False,
                           friction: bool = False, joint_dynamics: bool = False,
                           external_forces: Any = None, threads: int = 0,
                           threads_per_block: int = 0, workspace: Any = None):
    """Batched dense RNEA inertial torque regressor Y(q, v, a) of shape `(batch, nv, 10 * nb)` on
    CPU or CUDA. When any optional Jacobian flag (`placements`, `gravity`, `armature`, `damping`,
    `friction`, `joint_dynamics`) is True, returns a dict containing `'inertial_params'` plus each
    requested Jacobian."""
    torch = _require_torch()
    if joint_dynamics:
        armature = damping = friction = True
    q_value, _, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, q_value)
    _check_state(torch, a, "a", nv, q_value)
    wrenches = _external_wrenches(torch, model, external_forces, v)
    Y, P, G, A, D, F = _caches._call(
        "joint_torque_regressor_native", q_value.detach(), v.detach(), a.detach(),
        None if wrenches is None else wrenches.detach(),
        placements, gravity, armature, damping, friction, _handle(model), _handle(spec))
    if not (placements or gravity or armature or damping or friction):
        return Y
    out = {"inertial_params": Y}
    if placements:
        out["placements"] = P
    if gravity:
        out["gravity"] = G
    if armature:
        out["armature"] = A
    if damping:
        out["damping"] = D
    if friction:
        out["friction"] = F
    return out


def rnea_gravity_jacobian(model: Any, q: Any, *, threads: int = 0, threads_per_block: int = 0,
                          workspace: Any = None):
    """Lightweight O(N_b) dense gravity Jacobian d(tau)/d(g) of shape `(batch, nv, 3)` on CPU or
    CUDA."""
    q_value, _, spec = _q_and_spec(model, q, threads, threads_per_block, workspace)
    return _caches._call("rnea_gravity_jacobian_native", q_value.detach(), _handle(model), _handle(spec))


def rnea_joint_dynamics_jacobian(model: Any, v: Any, a: Any, *, armature: bool = True,
                                 damping: bool = True, friction: bool = True, threads: int = 0,
                                 threads_per_block: int = 0, workspace: Any = None):
    """Standalone O(nv) joint-dynamics Jacobian diagonals `(d_armature, d_damping, d_friction)`,
    each `(batch, nv)` or None when disabled, on CPU or CUDA."""
    torch = _require_torch()
    nv = _model_layout(model).nv
    _check_state(torch, v, "v", nv, v)
    _check_state(torch, a, "a", nv, v)
    spec = workspace if workspace is not None else (threads_per_block if v.is_cuda else threads)
    oa, od, of = _caches._call("rnea_joint_dynamics_jacobian_native", v.detach(), a.detach(),
                       armature, damping, friction, _handle(model), _handle(spec))
    return (oa if armature else None, od if damping else None, of if friction else None)


def log_cholesky_to_inertial_params(theta: Any):
    """Map unconstrained Log-Cholesky parameters `theta` of shape `(..., 10)` onto physically
    consistent standard barycentric inertial parameters `pi` of shape `(..., 10)` =
    `[m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz]` via the 4x4 SPD pseudo-inertia `J = L L^T`.
    Differentiable in reverse mode, forward_ad, `torch.compile`, and CUDA graphs."""
    torch = _require_torch()
    if theta.ndim < 1 or theta.shape[-1] != 10:
        raise ValueError(f"theta must have trailing dimension 10; got shape {tuple(theta.shape)}")
    d0 = torch.exp(theta[..., 0])
    d1 = torch.exp(theta[..., 1])
    d2 = torch.exp(theta[..., 2])
    d3 = torch.exp(theta[..., 3])
    l10, l20, l21, l30, l31, l32 = (theta[..., i] for i in range(4, 10))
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
    return torch.stack([
        j33, j30, j31, j32,
        j11 + j22, -j10, j00 + j22, -j20, -j21, j00 + j11,
    ], dim=-1)


def inertial_params_to_log_cholesky(pi: Any):
    """Inverse map from standard barycentric inertial parameters `pi` of shape `(..., 10)` to
    unconstrained Log-Cholesky parameters `theta` of shape `(..., 10)`. Raises a Cholesky error if
    any 4x4 pseudo-inertia `J(pi)` is not strictly positive definite."""
    torch = _require_torch()
    if pi.ndim < 1 or pi.shape[-1] != 10:
        raise ValueError(f"pi must have trailing dimension 10; got shape {tuple(pi.shape)}")
    m, hx, hy, hz = pi[..., 0], pi[..., 1], pi[..., 2], pi[..., 3]
    ixx, ixy, iyy, ixz, iyz, izz = (pi[..., i] for i in range(4, 10))
    j00 = 0.5 * (-ixx + iyy + izz)
    j11 = 0.5 * (ixx - iyy + izz)
    j22 = 0.5 * (ixx + iyy - izz)
    j10, j20, j21 = -ixy, -ixz, -iyz
    row0 = torch.stack([j00, j10, j20, hx], dim=-1)
    row1 = torch.stack([j10, j11, j21, hy], dim=-1)
    row2 = torch.stack([j20, j21, j22, hz], dim=-1)
    row3 = torch.stack([hx, hy, hz, m], dim=-1)
    J = torch.stack([row0, row1, row2, row3], dim=-2)
    L = torch.linalg.cholesky(J)
    return torch.stack([
        torch.log(L[..., 0, 0]), torch.log(L[..., 1, 1]),
        torch.log(L[..., 2, 2]), torch.log(L[..., 3, 3]),
        L[..., 1, 0], L[..., 2, 0], L[..., 2, 1],
        L[..., 3, 0], L[..., 3, 1], L[..., 3, 2],
    ], dim=-1)
