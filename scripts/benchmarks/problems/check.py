"""Compare the outputs problem_benchmark.py saved: every backend against Articulus (double).

Each cell's outputs are in the canonical layout. The reference of a (problem, model, robots)
is Articulus's double SIMD cell (any thread count: they are identical), else its double CUDA
cell; every other backend, in either precision, is compared with it at that precision's
tolerance. The error of an output is its largest absolute difference over the reference's
largest entry (at least 1), so that large accelerations and derivatives are judged relative to
their size.
"""

from __future__ import annotations

import collections
import glob
import os

import numpy as np

# Relative tolerances by problem and precision. Rollouts accumulate roundoff over their steps,
# BPTT and IK over their iterations as well, and the contact simulation also the iterative
# contact solver's tolerance (Articulus's default; Pinocchio solves exactly). In single
# precision, forward-dynamics derivatives inherit the conditioning of the mass matrix (Talos:
# accelerations up to 1e5; frax's float da/dq differs by 5e-3 where its double one agrees to
# 1e-11).
TOLERANCES = {
    "float": {"sim": 1e-3, "sim_dr": 1e-3, "sim_contacts": 1e-2, "trajopt_fd": 1e-2,
              "trajopt_id": 1e-3, "bptt": 1e-2, "ik": 1e-2},
    "double": {"sim": 1e-8, "sim_dr": 1e-8, "sim_contacts": 1e-5, "trajopt_fd": 1e-8,
               "trajopt_id": 1e-8, "bptt": 1e-6, "ik": 1e-6},
}


def _relative_error(reference: np.ndarray, other: np.ndarray, key: str) -> float:
    if key == "q" and reference.shape[-1] != other.shape[-1]:
        return float("inf")
    scale = max(1.0, float(np.max(np.abs(reference))))
    return float(np.max(np.abs(reference - other))) / scale


def _quaternion_aligned(reference: np.ndarray, other: np.ndarray, floating: bool) -> np.ndarray:
    """A unit quaternion and its negative are the same rotation."""
    if not floating:
        return other
    flip = np.sign(np.sum(reference[..., :4] * other[..., :4], axis=-1, keepdims=True))
    return np.concatenate([flip * other[..., :4], other[..., 4:]], axis=-1)


def _reference(backends: dict) -> str | None:
    for prefix in ("SIMD", "CPU", "CUDA-f64"):
        names = sorted(b for b in backends if b[1] == "double"
                       and (b[0] == prefix or b[0].startswith(prefix + "-")))
        if names:
            return names[0]
    return None


def check_directory(directory: str) -> int:
    from . import spec
    cells = collections.defaultdict(dict)
    paths = glob.glob(os.path.join(directory, "**", "*.npz"), recursive=True)
    for path in sorted(paths):
        problem, model, precision, robots, backend = os.path.basename(path)[:-4].split("-", 4)
        cells[(problem, model, int(robots))][(backend, precision)] = dict(np.load(path))
    failures = 0
    for (problem, model, robots), backends in sorted(cells.items()):
        reference_key = _reference(backends)
        if reference_key is None:
            print(f"NOREF {problem} {model} robots={robots}: {sorted(backends)}")
            continue
        reference = backends[reference_key]
        floating = spec.floating_base(problem, model)
        for (backend, precision), outputs in sorted(backends.items()):
            if (backend, precision) == reference_key:
                continue
            errors = {}
            for key in reference:
                if key in outputs:
                    other = outputs[key]
                    if key == "q":
                        other = _quaternion_aligned(reference[key], other, floating)
                    errors[key] = _relative_error(reference[key], other, key)
            worst = max(errors.values()) if errors else float("inf")
            status = "ok" if worst <= TOLERANCES[precision][problem] else "MISMATCH"
            failures += status != "ok"
            detail = " ".join(f"{k}={v:.2e}" for k, v in errors.items())
            print(f"CHECK {problem} {model} robots={robots} {backend} {precision} vs "
                  f"{reference_key[0]}: {detail} status={status}")
    print(f"{failures} mismatches")
    return 1 if failures else 0
