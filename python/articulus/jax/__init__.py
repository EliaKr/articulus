"""articulus.jax -- XLA FFI rigid-body dynamics, kinematics, and analytical AD for JAX.

``jax`` is an optional dependency: importing ``articulus`` never imports ``jax``, and importing
``articulus.jax`` succeeds without ``jax`` installed (calling any op raises ``ImportError``).
"""

from __future__ import annotations

from ._contacts import (
    constrained_aba,
    constrained_step,
    contact_acceleration,
    contact_jacobian_transpose_matvec,
    impulse_dynamics,
)
from ._dynamics import (
    aba,
    aba_derivatives,
    centroidal_map,
    centroidal_map_matvec,
    centroidal_map_time_variation,
    centroidal_map_time_variation_matvec,
    centroidal_map_time_variation_transpose_matvec,
    centroidal_map_transpose_matvec,
    centroidal_momentum,
    centroidal_momentum_time_variation,
    coriolis_matrix,
    coriolis_matvec,
    coriolis_transpose_matvec,
    crba,
    generalized_gravity,
    inverse_mass_matrix,
    inverse_mass_matvec,
    kinetic_energy,
    mass_matvec,
    nonlinear_effects,
    potential_energy,
    rnea,
    rnea_derivatives,
    step,
)
from ._ffi import clear_traced_objects_cache
from ._kinematics import (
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
from ._manifold import (
    Configuration,
    SE2,
    SE3,
    SO3,
    log3,
    log6,
    se2_log,
)
from ._params import (
    ModelParameters,
    inertial_params_to_log_cholesky,
    joint_torque_regressor,
    log_cholesky_to_inertial_params,
    pack_parameters,
    rnea_gravity_jacobian,
    rnea_joint_dynamics_jacobian,
)

__all__ = [
    "SE3",
    "SO3",
    "SE2",
    "Configuration",
    "log6",
    "log3",
    "se2_log",
    "rnea",
    "rnea_derivatives",
    "aba",
    "aba_derivatives",
    "crba",
    "inverse_mass_matrix",
    "mass_matvec",
    "inverse_mass_matvec",
    "step",
    "nonlinear_effects",
    "generalized_gravity",
    "coriolis_matrix",
    "coriolis_matvec",
    "coriolis_transpose_matvec",
    "kinetic_energy",
    "potential_energy",
    "centroidal_momentum",
    "centroidal_momentum_time_variation",
    "centroidal_map",
    "centroidal_map_matvec",
    "centroidal_map_transpose_matvec",
    "centroidal_map_time_variation",
    "centroidal_map_time_variation_matvec",
    "centroidal_map_time_variation_transpose_matvec",
    "frame_pose",
    "frame_placement",
    "frame_velocity",
    "frame_acceleration",
    "frame_kinematics",
    "frame_jacobian",
    "body_jacobian",
    "center_of_mass",
    "center_of_mass_jacobian",
    "integrate",
    "difference",
    "interpolate",
    "contact_acceleration",
    "contact_jacobian_transpose_matvec",
    "constrained_aba",
    "impulse_dynamics",
    "constrained_step",
    "ModelParameters",
    "pack_parameters",
    "joint_torque_regressor",
    "rnea_gravity_jacobian",
    "rnea_joint_dynamics_jacobian",
    "log_cholesky_to_inertial_params",
    "inertial_params_to_log_cholesky",
    "clear_traced_objects_cache",
    "set_cuda_regime",
    "get_cuda_regime",
    "reset_cuda_regime",
]


def _require_cuda_module():
    from .. import cuda as _cuda

    if _cuda is None:
        raise RuntimeError("Articulus was built without CUDA support")
    return _cuda


def set_cuda_regime(
    regime: str = "auto",
    cooperative_batch_limit: int = 0,
    cooperative_block_threads: int = 0,
) -> None:
    """Configure the default CUDA multi-regime policy for JAX CUDA ops on the fly."""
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

del annotations
