"""articulus.jax -- XLA FFI rigid-body dynamics, kinematics, and analytical AD for JAX.

``jax`` is an optional dependency: importing ``articulus`` never imports ``jax``, and importing
``articulus.jax`` succeeds without ``jax`` installed (calling any op raises ``ImportError``).
"""

from __future__ import annotations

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
    coriolis_matrix,
    coriolis_matvec,
    coriolis_transpose_matvec,
    crba,
    generalized_gravity,
    inverse_mass_matvec,
    kinetic_energy,
    mass_matvec,
    nonlinear_effects,
    potential_energy,
    rnea,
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

__all__ = [
    "SE3",
    "SO3",
    "SE2",
    "Configuration",
    "log6",
    "log3",
    "se2_log",
    "rnea",
    "aba",
    "crba",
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
    "clear_traced_objects_cache",
]

del annotations
