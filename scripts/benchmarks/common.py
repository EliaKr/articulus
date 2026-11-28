"""Helpers shared by the Python benchmark scripts (cross_library.py and its adapters,
python_overhead.py, the problem benchmarks, strip_mimic.py): asset paths, the C++ CSV schema
and model loading.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = ROOT / "assets" / "urdf"
# panda and talos are the mimic-less copies (strip_mimic.py) every library loads, so no library
# adds or removes coordinates of its own; the -mimic variants enforce the original mimic joints.
URDFS = {
    "a1": ASSET_DIR / "a1" / "a1.urdf",
    "g1": ASSET_DIR / "g1" / "g1_23dof.urdf",
    "go2": ASSET_DIR / "go2" / "go2.urdf",
    "panda": ASSET_DIR / "panda" / "panda_no_mimic.urdf",
    "panda-mimic": ASSET_DIR / "panda" / "panda.urdf",
    "talos": ASSET_DIR / "talos" / "talos_no_mimic.urdf",
    "talos-mimic": ASSET_DIR / "talos" / "talos.urdf",
    "talos_reduced": ASSET_DIR / "talos" / "talos_reduced.urdf",
}
CSV_FIELDS = ("family", "model", "pose", "precision", "scenario", "backend", "robots",
              "algorithm", "mode", "ns_per_batch", "ns_per_robot", "checksum")


def import_articulus():
    try:
        import articulus
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "Articulus is not importable; set PYTHONPATH to the build's python directory"
        ) from error
    return articulus


def load_model(articulus, name: str, precision: str, merge_fixed: bool = True,
               floating_base: bool = False):
    model = articulus.load_urdf(str(URDFS[name]), merge_fixed_joints=merge_fixed,
                                free_floating_base=floating_base,
                                constrain_mimic_joints=name.endswith("-mimic"))
    return model if precision == "double" else model.to_float32()
