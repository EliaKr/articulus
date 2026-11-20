"""Helpers shared by the Python benchmark scripts (the Bard and GRiD comparisons and the
Python-overhead benchmark): asset paths, options, timing, output checks and result rows.

Every script prints one ``RESULT ...`` line per measurement and, with ``--csv PATH``, also
writes the rows in the CSV schema of the C++ benchmark executables (``--output csv``), so they
can be loaded with the same tools. Their checksum column is left empty: the cross-library
scripts draw their own random states, which make_tables.py must not compare with the C++ rows.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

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


def add_common_arguments(parser: argparse.ArgumentParser, models: Iterable[str],
                         robots: list[int], warmup: int, iterations: int,
                         precision: str = "float") -> None:
    """--models, --robots, --precision, --warmup, --iterations, --seed and --csv."""
    models = list(models)
    parser.add_argument("--models", nargs="+", choices=models, default=models)
    parser.add_argument("--robots", nargs="+", type=int, default=robots,
                        help="batch sizes to benchmark")
    parser.add_argument("--precision", choices=("float", "double", "both"), default=precision)
    parser.add_argument("--warmup", type=int, default=warmup)
    parser.add_argument("--iterations", type=int, default=iterations)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--csv", help="also write the result rows to this CSV file")


def check_options(args: argparse.Namespace, *thread_options: str) -> None:
    if any(value <= 0 for value in args.robots):
        raise SystemExit("all --robots values must be positive")
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("--warmup must be non-negative and --iterations must be positive")
    for name in thread_options:
        values = getattr(args, name)
        if any(value < 0 for value in (values if isinstance(values, list) else [values])):
            raise SystemExit(f"--{name.replace('_', '-')} values must be non-negative")


def import_articulus():
    try:
        import articulus
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "Articulus is not importable; set PYTHONPATH to the build's python directory"
        ) from error
    return articulus


def requested_precisions(name: str) -> tuple[str, ...]:
    return ("float", "double") if name == "both" else (name,)


def precision_dtype(name: str) -> np.dtype:
    return np.dtype(np.float32) if name == "float" else np.dtype(np.float64)


def load_model(articulus, name: str, precision: str, merge_fixed: bool = True,
               floating_base: bool = False):
    model = articulus.load_urdf(str(URDFS[name]), merge_fixed_joints=merge_fixed,
                                free_floating_base=floating_base,
                                constrain_mimic_joints=name.endswith("-mimic"))
    return model if precision == "double" else model.to_float32()


def random_states(articulus, model, robots: int, seed: int):
    """Batch-first float64 (q, v, a, tau): every robot at the neutral configuration, v, a and
    tau uniform in [-1, 1]. Each script converts them to its libraries' layouts, untimed."""
    rng = np.random.default_rng(seed + robots)
    q0 = np.asarray(articulus.neutral(model), dtype=np.float64)
    q = np.repeat(q0[None, :], robots, axis=0)
    v, a, tau = (rng.uniform(-1.0, 1.0, size=(robots, model.nv)) for _ in range(3))
    return q, v, a, tau


def time_operation(operation: Callable[[], object], warmup: int, iterations: int,
                   synchronize: Callable[[], None] = lambda: None) -> float:
    """Microseconds per call of `operation`, after `warmup` untimed calls."""
    for _ in range(warmup):
        operation()
    synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    synchronize()
    return 1.0e6 * (time.perf_counter() - start) / iterations


def checksum(array) -> float:
    """Sum of x + x^2 over every entry, like the C++ benchmarks."""
    values = np.asarray(array, dtype=np.float64)
    return float(np.sum(values + values * values, dtype=np.float64))


def compare_outputs(label: str, reference: str, expected: np.ndarray | None,
                    actual: np.ndarray, precision: str,
                    tolerances: dict[str, tuple[float, float]] | None = None) -> None:
    """Prints a CHECK line for `actual` and, given `expected` from the `reference` library,
    raises when they differ beyond (rtol, atol) for the precision."""
    tolerances = tolerances or {"float": (2.0e-4, 2.0e-3), "double": (1.0e-8, 1.0e-9)}
    actual = np.asarray(actual)
    if expected is None:
        print(f"CHECK {label} checksum={checksum(actual):.9g}")
        return
    expected = np.asarray(expected)
    if expected.shape != actual.shape:
        raise RuntimeError(f"{label}: {reference} shape {expected.shape} differs from "
                           f"Articulus shape {actual.shape}")
    difference = float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))
    rtol, atol = tolerances[precision]
    matches = np.allclose(expected, actual, rtol=rtol, atol=atol)
    print(f"CHECK {label} {reference.lower()}_checksum={checksum(expected):.9g} "
          f"articulus_checksum={checksum(actual):.9g} max_abs_diff={difference:.9g} "
          f"status={'ok' if matches else 'mismatch'}")
    if not matches:
        raise RuntimeError(f"{label}: {reference} and Articulus results differ "
                           f"(max_abs_diff={difference:g})")


class Results:
    """Prints RESULT lines and, when `csv_path` is set, writes the same rows as CSV."""

    def __init__(self, family: str, csv_path: str | None):
        self.family = family
        self.handle = open(csv_path, "w", newline="") if csv_path else None
        self.writer = csv.writer(self.handle) if self.handle else None
        if self.writer:
            self.writer.writerow(CSV_FIELDS)

    def record(self, model: str, backend: str, mode: str, precision: str, robots: int,
               nq: int, nv: int, operation: str, batch_us: float, **extra) -> None:
        fields = " ".join(f"{key}={value}" for key, value in extra.items())
        print(f"RESULT model={model} backend={backend} mode={mode} {fields + ' ' if fields else ''}"
              f"precision={precision} robots={robots} nq={nq} nv={nv} operation={operation} "
              f"batch_us={batch_us:.4f} per_robot_us={batch_us / robots:.6f}", flush=True)
        if self.writer:
            self.writer.writerow([self.family, model, "neutral", precision, "", backend, robots,
                                  operation, mode, f"{batch_us * 1e3:.10g}",
                                  f"{batch_us * 1e3 / robots:.10g}", ""])
            self.handle.flush()
