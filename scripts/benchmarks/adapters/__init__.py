"""The libraries cross_library.py times: one module per library, each with an ``Adapter``.

``Adapter(args)`` imports and configures the library; ``supports(variant)`` says whether it can
load a model variant; ``load(variant, urdf, floating, model, max_robots)`` builds the library's
model (``model`` is Articulus's, for the joint order and dimensions) and returns an object whose
``operations(states)`` maps every row the library can produce to an ``Operation``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class Operation:
    compute: Callable[[], object]           # inputs and outputs where the library computes
    sync: Callable[[], None]                # waits for the last call
    end_to_end: Optional[Callable[[], object]] = None   # host arrays in, host arrays out (GPU)
    result: Optional[Callable[[], np.ndarray]] = None   # the checked output, Articulus layout


# Articulus's floating base: q = [qw qx qy qz, px py pz, joints], v = [angular; linear, joints].


def swap_base(x: np.ndarray) -> np.ndarray:
    """[angular; linear, ...] <-> [linear; angular, ...] along the last axis."""
    return np.concatenate([x[..., 3:6], x[..., 0:3], x[..., 6:]], axis=-1)


def swap_base_matrix(m: np.ndarray) -> np.ndarray:
    """The same reordering of the rows and columns of (..., nv, nv) matrices."""
    order = np.r_[3:6, 0:3, 6:m.shape[-1]]
    return m[..., order, :][..., :, order]
