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


def _import_cuda():
    """`_cuda` built into this package (a source build with CUDA), else from the plugin wheel of the
    newest CUDA (`pip install articulus[cuda13]` or `articulus[cuda12]`), else None."""
    import importlib
    import warnings

    for package in (__name__, "articulus_cuda13", "articulus_cuda12"):
        module = package + "._cuda"
        try:
            return importlib.import_module(module)
        except ImportError as error:  # pragma: no cover - depends on the build
            if not (isinstance(error, ModuleNotFoundError) and error.name in (package, module)):
                # Installed but broken, e.g. a plugin wheel of another articulus version.
                warnings.warn(f"articulus.cuda: could not import {module}: {error}", stacklevel=2)
    return None


cuda = _import_cuda()
if cuda is not None:
    _sys.modules[__name__ + ".cuda"] = cuda

try:  # the viewer exists only when the package was built with ARTICULUS_BUILD_VIEWER
    from . import _viz as viz

    _sys.modules[__name__ + ".viz"] = viz
except ImportError:  # pragma: no cover - depends on the build
    viz = None

__all__ = [name for name in dir(_core) if not name.startswith("_") and name != "batch"] + [
    "batch", "cuda", "viz"]
