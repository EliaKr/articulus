"""The CUDA extension of Articulus, for one CUDA major version; use it as `articulus.cuda`.

`articulus` imports `_cuda` from here when it was not built into the package itself. Importing `articulus`
first registers the types (`Model`, ...) that `_cuda` shares with `articulus._core`.
"""
import articulus  # noqa: F401
