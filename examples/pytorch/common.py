"""Shared helpers for examples/pytorch (loads examples/python/common.py directly)."""
import importlib.util
import pathlib

_COMMON_PATH = pathlib.Path(__file__).resolve().parents[1] / "python" / "common.py"
_spec = importlib.util.spec_from_file_location("_articulus_examples_common", _COMMON_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

for _name in dir(_mod):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_mod, _name)
