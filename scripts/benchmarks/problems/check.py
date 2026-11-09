"""Compare the outputs problem_benchmark.py saved: every backend against Articulus.

Each cell's outputs are in the canonical layout. The reference is Articulus's CPU (SIMD) cell
when there is one, else its CUDA cell. The error of an output is its largest absolute
difference over the reference's largest entry (at least 1), so that G1's large accelerations
and derivatives are judged relative to their size.
"""

from __future__ import annotations

import collections
import glob
import os

import numpy as np

# Relative tolerances by problem and precision. Rollouts accumulate roundoff over their steps,
# and BPTT and IK over their iterations as well.
TOLERANCES = {
    "float": {"sim": 1e-3, "sim_dr": 1e-3, "trajopt_fd": 1e-3, "trajopt_id": 1e-3,
              "bptt": 1e-2, "ik": 1e-2},
    "double": {"sim": 1e-8, "sim_dr": 1e-8, "trajopt_fd": 1e-8, "trajopt_id": 1e-8,
               "bptt": 1e-6, "ik": 1e-6},
}


def _relative_error(reference: np.ndarray, other: np.ndarray, key: str) -> float:
    if key == "q":
        # A unit quaternion and its negative are the same rotation.
        flip = np.sign(np.sum(reference[..., :4] * other[..., :4], axis=-1, keepdims=True))
        other = np.concatenate([flip * other[..., :4], other[..., 4:]], axis=-1)
    scale = max(1.0, float(np.max(np.abs(reference))))
    return float(np.max(np.abs(reference - other))) / scale


def check_directory(directory: str) -> int:
    cells = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(directory, "*.npz"))):
        problem, model, precision, robots, backend = os.path.basename(path)[:-4].split("-", 4)
        cells[(problem, model, precision, int(robots))][backend] = dict(np.load(path))
    failures = 0
    for (problem, model, precision, robots), backends in sorted(cells.items()):
        reference_name = next((b for b in ("Articulus-CPU", "Articulus-CUDA") if b in backends),
                              None)
        if reference_name is None:
            print(f"NOREF {problem} {model} {precision} {robots}: {sorted(backends)}")
            continue
        reference = backends[reference_name]
        tolerance = TOLERANCES[precision][problem]
        for backend, outputs in sorted(backends.items()):
            if backend == reference_name:
                continue
            errors = {key: _relative_error(reference[key], outputs[key], key)
                      for key in reference if key in outputs}
            worst = max(errors.values())
            status = "ok" if worst <= tolerance else "MISMATCH"
            failures += status != "ok"
            detail = " ".join(f"{k}={v:.2e}" for k, v in errors.items())
            print(f"CHECK {problem} {model} {precision} robots={robots} {backend} vs "
                  f"{reference_name}: {detail} status={status}")
    print(f"{failures} mismatches")
    return 1 if failures else 0
