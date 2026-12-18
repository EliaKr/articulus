"""articulus.torch -- differentiable SE(3) poses for PyTorch.

The `SE3`/`SO3`/`SE2` manifold types and differentiable dynamics operators (`aba`, `rnea`,
`mass_matvec`, `inverse_mass_matvec`, kinematics, contacts, and simulation steps) run on both CPU
and CUDA tensors, built on `articulus.manifold`'s, `articulus.batch`'s, and `articulus.cuda`'s
batched primal operations and their analytic, matrix-free JVPs/VJPs (see
`include/articulus/manifold/se3.hpp`, `docs/guides/pytorch.md`, and `docs/articulus_math.pdf`).

The central design question for a pose-valued PyTorch layer is: a pose's persistent storage
`(quaternion, translation) in R^7` and its intrinsic local perturbation `R^6` have different
dimensions, so giving the storage tensor an ordinary PyTorch gradient is the wrong object (a
seven-dimensional "gradient" of a redundant quaternion). The fix used throughout this module is
the *autograd carrier*: an `SE3` is a pair

    value:   (..., 7) plain data (quaternion, translation); PyTorch never computes a gradient
             for it (every op marks it `ctx.mark_non_differentiable`).
    carrier: (..., 6) tensor whose only purpose is to give PyTorch a same-shaped, correctly
             wired autograd edge. Its own forward numerical contents are never read by any
             operation here; during `loss.backward()`, the gradient PyTorch computes *for* a
             carrier is exactly the pose's intrinsic body-tangent cotangent.

This means ordinary code

    a = f1(x1)          # SE3, from SE3.exp(xi) on some NN output xi
    b = f2(x2)          # SE3
    r = articulus.torch.log6(a @ b, c)
    r.square().sum().backward()

propagates six-dimensional Lie-group cotangents end to end, through PyTorch's native
`loss.backward()`, without ever differentiating the quaternion storage or needing a "pullback".

`SE3.exp` (the exponential-coordinate decoder) and `SE3.from_gram_schmidt` (the 6D-rotation
decoder) each produce an `SE3` from an unconstrained NN output; `.compose`/`@`, `.inverse()`,
`.act()` and `log6()` operate on `SE3`s. `log6(p)` is the plain SE(3) logarithm; `log6(p, other)`
is the relative logarithm `log(other^-1 p)` (`log6(p) == log6(p, identity)`). `SE3.from_value`
wraps a plain, non-differentiable pose (a constant, or a value computed outside this module) for
use as an operand.

`aba`/`rnea`/`mass_matvec`/`inverse_mass_matvec` are `articulus.batch`'s dynamics, differentiable
the same way: `q`'s gradient is, in general, the wrong *shape* for a plain tensor whenever a model
has a floating base or a ball joint (`model.nq != model.nv` for that joint: the quaternion's four
ambient numbers have no four-dimensional cotangent, only the three-dimensional body-angular-
velocity one). `Configuration` is the carrier-aware `q`: it knows each body's joint kind
(`model.joint_kinds`) and automatically treats an `se3`/`so3`/`se2` joint's block as the matching
`SE3`/`SO3`/`SE2` (so its carrier threads straight back into whatever `.exp`/`.from_gram_schmidt`/
`.compose` produced it) and every other kind as a plain tensor (ambient and tangent coincide 1:1
for all of them) -- callers never slice `q` by hand. For a model with no `se3`/`so3`/`se2` joint
at all, a plain `(batch, nq)` tensor works directly in place of a `Configuration`.

Every op runs where its arguments are: CPU tensors (and poses and `Configuration`s built from them) on
the CPU, CUDA ones on CUDA, enqueued on PyTorch's own current CUDA stream
(`torch.cuda.current_stream()`) -- the same contract as any other custom CUDA PyTorch op: work is only
ordered against *that* stream, so crossing streams without synchronizing first is the caller's
responsibility. On CUDA, nothing goes through the host. Nothing is moved between devices either: a call
whose arguments are on more than one device raises `ValueError`, and `Tensor.to`, `SE3.to` (`SO3`,
`SE2`) and `Configuration.to` are the explicit, differentiable way across. A plain tensor `q` for a model
that needs a `Configuration` raises `TypeError` on any device. `threads` (CPU, `0` = PyTorch's own
threads, `N` = a pool of `N` threads of our own) and `threads_per_block` (CUDA, `0` = occupancy-based)
each only affect their own backend.

Every op also works inside `torch.compile(fn, fullgraph=True)`, on either device, with no graph
break: while compiling, each native call is an op of the `articulus` library
(`torch.ops.articulus.*`), and eager calls run the same code directly. Forward mode inside a
compiled function is not supported (PyTorch raises).

`torch` is optional: the rest of the package does not need it installed, and importing this
module without it succeeds (its ops then raise ImportError).
"""

from __future__ import annotations

import sys as _sys
import types as _types

from .. import batch as _batch
from .. import cuda as _cuda
from .. import manifold as _manifold
from . import _caches, _contacts, _cuda_graph, _dynamics, _kinematics, _manifold as _manifold_mod, _params
from ._caches import (
    _CUDA_CONTACT_CACHE,
    _CUDA_WORKSPACE_CACHE,
    _EAGER,
    _NATIVES,
    _NOMINAL_PARAM_CACHE,
    _OBJECTS,
    _PARAM_CPU_CACHE,
    _PARAM_CUDA_CACHE,
    _TRACED_OBJECTS,
    _WORKSPACE_CACHE,
    _find_openmp_parallel,
    _require_torch,
    _workspace,
    clear_traced_objects_cache,
    tangent_group,
)
from ._manifold import (
    Configuration,
    SE2,
    SE3,
    SO3,
    _MANIFOLD_IMPLS,
    _one_device,
    _resolve_q,
    _with_out,
    log3,
    log6,
    se2_log,
)
from ._params import (
    inertial_params_to_log_cholesky,
    joint_torque_regressor,
    log_cholesky_to_inertial_params,
    rnea_gravity_jacobian,
    rnea_joint_dynamics_jacobian,
)
from ._contacts import (
    constrained_aba,
    constrained_step,
    contact_acceleration,
    contact_jacobian_transpose_matvec,
    impulse_dynamics,
)
from ._dynamics import (
    aba,
    centroidal_map,
    centroidal_map_matvec,
    centroidal_map_time_variation,
    centroidal_map_time_variation_matvec,
    centroidal_map_time_variation_transpose_matvec,
    centroidal_map_transpose_matvec,
    centroidal_momentum,
    centroidal_momentum_time_variation,
    clear_parameter_overrides,
    coriolis_matrix,
    coriolis_matvec,
    coriolis_transpose_matvec,
    generalized_gravity,
    inverse_mass_matvec,
    kinetic_energy,
    make_workspace,
    mass_matvec,
    nonlinear_effects,
    potential_energy,
    rnea,
    step,
    upload_armature,
    upload_damping,
    upload_friction,
    upload_gravity,
    upload_inertias,
    upload_placements,
)
from ._kinematics import (
    _frame_call,
    body_jacobian,
    center_of_mass,
    center_of_mass_jacobian,
    difference,
    frame_acceleration,
    frame_jacobian,
    frame_kinematics,
    frame_placement,
    frame_pose,
    frame_velocity,
    integrate,
    interpolate,
)
from ._cuda_graph import (
    CudaGraph,
    cuda_graph,
)

__all__ = [
    "SE3", "log6", "SO3", "log3", "SE2", "se2_log",
    "Configuration", "aba", "rnea", "mass_matvec", "inverse_mass_matvec",
    "make_workspace", "upload_inertias", "upload_placements", "upload_gravity", "upload_armature", "upload_damping",
    "upload_friction", "clear_parameter_overrides", "clear_traced_objects_cache",
    "frame_pose", "frame_placement", "frame_velocity", "frame_acceleration",
    "frame_kinematics", "frame_jacobian", "body_jacobian", "center_of_mass", "center_of_mass_jacobian",
    "nonlinear_effects", "generalized_gravity", "potential_energy", "kinetic_energy",
    "coriolis_matrix", "coriolis_matvec", "coriolis_transpose_matvec",
    "centroidal_momentum", "centroidal_momentum_time_variation", "centroidal_map",
    "centroidal_map_matvec", "centroidal_map_transpose_matvec", "centroidal_map_time_variation",
    "centroidal_map_time_variation_matvec", "centroidal_map_time_variation_transpose_matvec",
    "contact_acceleration", "contact_jacobian_transpose_matvec",
    "constrained_aba", "impulse_dynamics", "step", "constrained_step", "integrate", "difference",
    "interpolate", "joint_torque_regressor", "rnea_gravity_jacobian", "rnea_joint_dynamics_jacobian",
    "log_cholesky_to_inertial_params", "inertial_params_to_log_cholesky",
    "tangent_group", "cuda_graph", "CudaGraph",
    "set_cuda_regime", "get_cuda_regime", "reset_cuda_regime",
]


def _require_cuda_module():
    if _cuda is None:
        raise RuntimeError("Articulus was built without CUDA support")
    return _cuda


def set_cuda_regime(
    regime: str = "auto",
    cooperative_batch_limit: int = 0,
    cooperative_block_threads: int = 0,
) -> None:
    """Configure the default CUDA multi-regime policy for PyTorch CUDA ops on the fly."""
    _require_cuda_module().set_regime_config(
        regime=regime,
        cooperative_batch_limit=cooperative_batch_limit,
        cooperative_block_threads=cooperative_block_threads,
    )


def get_cuda_regime() -> dict[str, object]:
    """Return the active default CUDA multi-regime policy."""
    return _require_cuda_module().get_regime_config()


def reset_cuda_regime() -> None:
    """Reset the default CUDA multi-regime policy to automatic."""
    _require_cuda_module().reset_regime_config()


_SUBMODULES = (_caches, _manifold_mod, _params, _contacts, _dynamics, _kinematics, _cuda_graph)


def _register_natives() -> None:
    """Defines every `@_native` as an op of the `articulus` library, once torch can be imported."""
    global _LIBRARY
    try:
        import torch
    except ImportError:
        return
    updates = {
        "_compiling": torch.compiler.is_compiling,
        "_forward_ad": torch.autograd.forward_ad,
        "_handle": torch.compiler.assume_constant_result(_caches._handle),
        "_model_layout": torch.compiler.assume_constant_result(_manifold_mod._model_layout),
        "_contact_layout": torch.compiler.assume_constant_result(_caches._contact_layout),
        "_recursive": torch.compiler.assume_constant_result(_caches._recursive),
    }
    for mod in _SUBMODULES:
        for attr, value in updates.items():
            if hasattr(mod, attr):
                setattr(mod, attr, value)
    # Every Function exists before a trace asks for it: Dynamo cannot trace building a class.
    seen: set[type] = set()
    impls = []
    for mod in _SUBMODULES:
        for value in vars(mod).values():
            if (isinstance(value, type) and value.__name__.endswith("Impl")
                    and hasattr(value, "backward") and value not in seen):
                seen.add(value)
                impls.append(value)
    for impl in impls + list(_MANIFOLD_IMPLS.values()):
        _caches._make_functions(torch, impl)
    try:
        library = torch.library.Library("articulus", "DEF")
    except RuntimeError:   # this module was imported again: the ops exist
        return
    for name, (_function, schema, shape, kernel) in _NATIVES.items():
        library.define(schema)
        library.impl(name, kernel, "CPU")
        library.impl(name, kernel, "CUDA")
        torch.library.register_fake(f"articulus::{name}", shape, lib=library)
    _LIBRARY = library


_WITHOUT_OUT = {"SE3", "SO3", "SE2", "Configuration", "make_workspace", "upload_inertias",
                "upload_placements", "upload_gravity", "upload_armature", "upload_damping",
                "upload_friction", "joint_torque_regressor", "rnea_gravity_jacobian",
                "rnea_joint_dynamics_jacobian", "log_cholesky_to_inertial_params",
                "inertial_params_to_log_cholesky", "cuda_graph", "CudaGraph",
                "tangent_group", "clear_parameter_overrides", "clear_traced_objects_cache",
                "set_cuda_regime", "get_cuda_regime", "reset_cuda_regime"}
for _name in __all__:
    if _name not in _WITHOUT_OUT and callable(globals()[_name]):
        globals()[_name] = _with_out(globals()[_name])
# Every public op takes its arguments on one device (see _one_device).
for _name in [name for name in __all__ if name not in {
        "SE3", "SO3", "SE2", "Configuration", "make_workspace", "upload_inertias", "upload_placements", "upload_gravity",
        "upload_armature", "upload_damping", "upload_friction", "cuda_graph", "CudaGraph",
        "tangent_group", "clear_parameter_overrides", "clear_traced_objects_cache",
        "set_cuda_regime", "get_cuda_regime", "reset_cuda_regime"}]:
    globals()[_name] = _one_device(globals()[_name])
for _class in (SE3, SO3, SE2):
    for _name in ("compose", "integrate", "act"):
        setattr(_class, _name, _one_device(getattr(_class, _name)))
    _class.__matmul__ = _class.compose
del _name, _class
_register_natives()


_call = _caches._call
_KEEP_FORWARD_STATE = _caches._KEEP_FORWARD_STATE
_OPENMP_PARALLEL = _caches._OPENMP_PARALLEL


class _TorchModule(_types.ModuleType):
    """Forward mutable module globals to `_caches` so test monkeypatches apply everywhere."""

    _PROXIED = frozenset(
        {"_call", "_KEEP_FORWARD_STATE", "_OPENMP_PARALLEL", "_find_openmp_parallel"})

    def __getattribute__(self, name: str):
        if name in _TorchModule._PROXIED:
            return getattr(_caches, name)
        return super().__getattribute__(name)

    def __setattr__(self, name: str, value) -> None:
        if name in _TorchModule._PROXIED:
            setattr(_caches, name, value)
        super().__setattr__(name, value)


_sys.modules[__name__].__class__ = _TorchModule

# `from __future__ import annotations` binds `annotations` here; it is not part of the API.
del annotations
