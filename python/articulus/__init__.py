"""Articulus: rigid-body dynamics for robotics.

Models are float64 (`Model`) or float32 (`Model32`); every function accepts either and works in the
precision of its model. Arrays are numpy arrays; results are returned as new arrays, or written into
`out=` when given. `articulus.batch` evaluates many robots of one model at once with packed SIMD, and `articulus.cuda`
(when built with CUDA) on the GPU.
"""
import sys as _sys

from . import _core
from ._core import *  # noqa: F401,F403

batch = _core.batch
_sys.modules[__name__ + ".batch"] = batch  # so that `import articulus.batch` works

manifold = _core.manifold
_sys.modules[__name__ + ".manifold"] = manifold  # so that `import articulus.manifold` works

try:  # the CUDA extension exists only when the package was built with CUDA
    from . import _cuda as cuda

    _sys.modules[__name__ + ".cuda"] = cuda
except ImportError:  # pragma: no cover - depends on the build
    cuda = None

try:  # the viewer exists only when the package was built with ARTICULUS_BUILD_VIEWER
    from . import _viz as viz

    _sys.modules[__name__ + ".viz"] = viz
except ImportError:  # pragma: no cover - depends on the build
    viz = None

__all__ = [name for name in dir(_core) if not name.startswith("_")] + ["batch", "cuda", "viz"]
