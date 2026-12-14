"""articulus.jax -- XLA FFI rigid-body dynamics, kinematics, and analytical AD for JAX.

``jax`` is an optional dependency: importing ``articulus`` never imports ``jax``, and importing
``articulus.jax`` succeeds without ``jax`` installed (calling any op raises ``ImportError``).
"""

from __future__ import annotations

from ._dynamics import (
    aba,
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
    "clear_traced_objects_cache",
]

del annotations
