"""Shared helpers for examples/jax (loads examples/python/common.py directly)."""
import importlib.util
import pathlib

_COMMON_PATH = pathlib.Path(__file__).resolve().parents[1] / "python" / "common.py"
_spec = importlib.util.spec_from_file_location("_articulus_examples_common", _COMMON_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

for _name in dir(_mod):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_mod, _name)


def pick_jax_device(jax_mod, choice: str = "auto"):
    """Select a JAX CPU or GPU device according to `--device auto|cpu|gpu|cuda`."""
    try:
        gpus = jax_mod.devices("gpu")
    except RuntimeError:
        gpus = []
    cpus = jax_mod.devices("cpu")
    if choice in ("gpu", "cuda"):
        if not gpus:
            raise RuntimeError("No JAX GPU device available.")
        return gpus[0]
    if choice == "cpu":
        return cpus[0]
    if choice == "auto":
        return gpus[0] if gpus else cpus[0]
    raise ValueError(f"Unsupported JAX device choice {choice!r}; expected auto, cpu, gpu, or cuda.")
